"""Narrator-voiced impact words (BAM!, PEWW!...). LLM and providers mocked."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from backend.routers import process as proc
from backend.services import audio_tags
from backend.services.llm_background import Part
from backend.tests.test_llm_routing import _b, _panel, llm_env  # noqa: F401
from backend.tests.test_sfx_pipeline import router_env, _post  # noqa: F401

pytestmark = pytest.mark.unit


def _impact(text="BAM", tag=None, voice=True, kind="sfx"):
    return Part(text=text, kind=kind, sound_prompt="a hit", intensity="loud",
                voice_impact=voice, impact_tag=tag)


class TestImpactWord:
    @pytest.mark.parametrize("ocr, llm, want", [
        ("BAM!", "BAM", "BAM!"),
        ("bam", "Bam!", "BAM!"),
        ("BAAAAM!!", "BAAAAM", "BAAM!"),
        ("PEWWWWW", "PEWWWWW", "PEWW!"),
        ("WHAT A BAM", "BAM", "BAM!"),
        ("BAM", "ZAP", None),            # invented word
        ("BAMMM", "BAM", None),          # not the whole OCR token
        ("BAM2", "BAM", None),
        ("A" * 13, "A" * 13, None),      # too long (collapses to 2 letters? no: only runs of 3+)
        ("", "BAM", None),
        ("BAM", "", None),
    ])
    def test_cases(self, ocr, llm, want):
        if ocr == "A" * 13:
            assert audio_tags.impact_word(ocr, llm) == "AA!"
            return
        assert audio_tags.impact_word(ocr, llm) == want

    def test_length_cap(self):
        word = "ABCDEFGHIJKLM"
        assert audio_tags.impact_word(word, word) is None
        assert audio_tags.impact_word(word[:12], word[:12]) == word[:12] + "!"

    def test_non_string_safe(self):
        assert audio_tags.impact_word(None, "BAM") is None
        assert audio_tags.impact_word("BAM", None) is None


class TestPart:
    @pytest.mark.parametrize("tag", audio_tags.IMPACT_TAGS)
    def test_allowed_tags_kept(self, tag):
        assert _impact(tag=tag).impact_tag == tag

    @pytest.mark.parametrize("tag", ["[whispers]", "shouting", "", 5, None])
    def test_invalid_tag_dropped(self, tag):
        assert _impact(tag=tag).impact_tag is None
        assert audio_tags.impact_tag(_impact(tag=tag).impact_tag) == "[shouting]"

    def test_voice_impact_must_be_true(self):
        assert _impact(voice="yes").voice_impact is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize("kind", ["vocal", "silent_action", "scenery_text", "meta", "garbage"])
    async def test_ignored_on_non_sfx(self, llm_env, kind):
        llm_env.settings.IMPACT_VOICE_MAX_PER_CHAPTER = 15
        a = _b("BAM", 0)
        p = _panel([a], [], [0.1])
        llm_env.sort.return_value = {"0:0": [_impact(kind=kind)]}
        await proc._apply_llm_routing([p])
        assert "llm_impact" not in p


class TestRouting:
    @pytest.mark.asyncio
    async def test_recorded_not_in_sfx_lists(self, llm_env):
        llm_env.settings.IMPACT_VOICE_MAX_PER_CHAPTER = 15
        a, b = _b("BAAAM!", 0), _b("TSSS", 20)
        p = _panel([a, b], [], [0.1, 0.1])
        llm_env.sort.return_value = {"0:0": [_impact("BAAAM", "[loudly]")],
                                     "0:1": [_impact("TSSS", voice=False)]}
        await proc._apply_llm_routing([p])
        assert p["llm_impact"] == [(a, "BAAM!", "[loudly]")]
        assert all(x[0] is not a for x in p.get("llm_sfx", []))
        assert all(x[0] is not a for x in p.get("llm_placements", []))

    @pytest.mark.asyncio
    async def test_invalid_tag_falls_back_and_invented_word_ignored(self, llm_env):
        llm_env.settings.IMPACT_VOICE_MAX_PER_CHAPTER = 15
        a, b = _b("POW", 0), _b("KRAK", 20)
        p = _panel([a, b], [], [0.1, 0.1])
        llm_env.sort.return_value = {"0:0": [_impact("POW", "[whispers]")],
                                     "0:1": [_impact("BOOM")]}
        await proc._apply_llm_routing([p])
        assert p["llm_impact"] == [(a, "POW!", "[shouting]")]

    @pytest.mark.asyncio
    async def test_cap_zero_is_off(self, llm_env):
        llm_env.settings.IMPACT_VOICE_MAX_PER_CHAPTER = 0
        a = _b("BAM", 0)
        p = _panel([a], [], [0.1])
        llm_env.sort.return_value = {"0:0": [_impact()]}
        await proc._apply_llm_routing([p])
        assert "llm_impact" not in p


def _classifier_factory():
    def split(bs, w, h, image=None, return_probs=False):
        d = [b for b in bs if "BANG" not in b.text]
        g = [b for b in bs if "BANG" in b.text]
        return (d, g, [0.5] * len(bs)) if return_probs else (d, g)
    return SimpleNamespace(collect_ml_data=False,
                           ml_data_collector=SimpleNamespace(output_dir="u"), split_text_bubbles=split)


def _run(router_env, impact_boxes=1, cap=15, tags=True, sfx=False, llm=True):
    """Post a chapter whose BANG boxes (tops 100, 150) the fake LLM marks as impacts."""
    s = router_env.settings
    s.TTS_AUDIO_TAGS, s.SFX_ENABLED, s.AMBIENCE_ENABLED = tags, sfx, False
    s.IMPACT_VOICE_MAX_PER_CHAPTER, s.TTS_SENTENCE_CASE = cap, True
    s.LLM_MAX_CALLS_PER_REQUEST, s.LLM_MAX_ITEMS_PER_CALL = 3, 10

    async def fake_route(panels, *args, **kwargs):
        for p in panels:
            if p:
                p["llm_impact"] = [(b, "BANG!", "[shouting]") for b in p["background"]][:impact_boxes]
        return set()

    with patch.object(proc, "llm_available", return_value=llm), \
            patch.object(proc, "_apply_llm_routing", side_effect=fake_route), \
            patch.object(proc, "get_text_box_classifier", new=_classifier_factory):
        resp = _post()
    assert resp.status_code == 200
    return [r.text for r in router_env.captured["results"]]


class TestPipeline:
    def test_own_line_in_position_order_with_tag(self, router_env):
        # tops: Hello 10, BANG 100, BANG 150, Good bye 200
        assert _run(router_env, impact_boxes=1) == ["Hello there", "[shouting] Bang!", "Good bye"]

    def test_two_impacts_ordered(self, router_env):
        assert _run(router_env, impact_boxes=2) == [
            "Hello there", "[shouting] Bang!", "[shouting] Bang!", "Good bye"]

    def test_plain_word_without_audio_tags(self, router_env):
        assert _run(router_env, tags=False) == ["Hello there", "Bang!", "Good bye"]

    def test_cap_across_chapter(self, router_env):
        assert _run(router_env, impact_boxes=2, cap=1) == ["Hello there", "[shouting] Bang!", "Good bye"]

    def test_cap_zero_silent(self, router_env):
        assert _run(router_env, impact_boxes=2, cap=0) == ["Hello there", "Good bye"]

    def test_llm_off_silent(self, router_env):
        assert _run(router_env, llm=False) == ["Hello there", "Good bye"]

    def test_no_clip_for_voiced_word_when_sfx_enabled(self, router_env):
        texts = _run(router_env, impact_boxes=2, sfx=True)
        res = router_env.captured["results"]
        assert texts == ["Hello there", "[shouting] Bang!", "[shouting] Bang!", "Good bye"]
        assert not any(r.optional or r.overlays for r in res)
        router_env.sfx_cls.assert_not_called()


def test_preprocess_sentence_cases_word():
    with patch.object(proc.settings, "TTS_SENTENCE_CASE", True, create=True):
        assert proc.preprocess_text("BAM!") == "Bam!"
        assert audio_tags.apply_tags(proc.preprocess_text("PEWW!"), ["[shouting]"]) == "[shouting] Peww!"
