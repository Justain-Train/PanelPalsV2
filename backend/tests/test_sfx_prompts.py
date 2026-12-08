"""Prompt-based SFX (LLM / vocal), lexicon additions and repeat hits. Providers mocked."""

import random
from types import SimpleNamespace

import pytest

from backend.config import settings
from backend.routers import process as proc
from backend.services import audio_tags
from backend.services.llm_background import Part
from backend.services.sfx import (
    SfxCue, SoundEffectService, detect_sfx, prompt_key, sanitize_prompt, sfx_word,
)
from backend.tests.test_sfx_service import KEY, cache, files, mp3, post  # noqa: F401
from backend.tests.test_llm_routing import _b, _panel, _part, llm_env  # noqa: F401

pytestmark = pytest.mark.unit


def _box(text, x=0, y=0, w=100, h=50):
    bb = SimpleNamespace(left=x, top=y, width=w, height=h, center_x=x + w / 2, center_y=y + h / 2)
    return SimpleNamespace(text=text, bounding_box=bb, audio_tags=[])


class TestSanitize:
    def test_odd_chars(self):
        assert sanitize_prompt("A Loud <BANG>!! (door); it's x-y, ok") == "a loud bang door it's x-y, ok"

    def test_truncates(self):
        out = sanitize_prompt("a" * 300)
        assert len(out) == 120

    def test_empty(self):
        assert sanitize_prompt("") is None
        assert sanitize_prompt("!!! ???") is None
        assert sanitize_prompt(None) is None


class TestPromptService:
    def _cue(self, prompt="soft human sigh"):
        return SfxCue(word="SIGH", intensity="soft", panel_id=1, bbox=None, prompt=prompt)

    def test_generates_and_caches(self, cache, post):
        s = SoundEffectService(api_key=KEY, rng=random.Random(0))
        assert s.get_clip(self._cue()) is not None
        assert post.call_args.kwargs["json"]["text"] == "soft human sigh"
        assert files(cache) == [f"{prompt_key('soft human sigh')}_0.mp3"]
        assert files(cache)[0].startswith("p_")

    def test_cache_hit_no_calls(self, cache, post, mp3):
        cache.mkdir()
        key = prompt_key("soft human sigh")
        for n in range(3):
            (cache / f"{key}_{n}.mp3").write_bytes(mp3)
        assert SoundEffectService(api_key=KEY).get_clip(self._cue()) is not None
        post.assert_not_called()

    def test_shares_budget(self, cache, post, monkeypatch):
        monkeypatch.setattr(settings, "SFX_MAX_GENERATIONS_PER_REQUEST", 1)
        s = SoundEffectService(api_key=KEY)
        assert s.get_clip(self._cue("one")) is not None
        assert s.get_clip(self._cue("two")) is None
        assert post.call_count == 1


class TestPromptCachePrune:
    def test_keeps_newest_and_spares_other_files(self, cache, post, mp3, monkeypatch):
        import os
        from backend.services import sfx as sfx_mod
        monkeypatch.setattr(sfx_mod, "MAX_PROMPT_CACHE_FILES", 3)
        cache.mkdir()
        (cache / "BANG_0.mp3").write_bytes(mp3)
        (cache / "p_notahash_0.mp3").write_bytes(mp3)
        names = [f"p_{i:016x}_0.mp3" for i in range(5)]
        for i, name in enumerate(names):
            f = cache / name
            f.write_bytes(mp3)
            os.utime(f, (1000 + i, 1000 + i))
        SoundEffectService(api_key=KEY, rng=random.Random(0)).get_clip(
            SfxCue(word="SIGH", intensity="soft", panel_id=1, bbox=None, prompt="new prompt"))
        left = set(files(cache))
        assert {"BANG_0.mp3", "p_notahash_0.mp3"} <= left
        p_files = {f for f in left if f.startswith("p_") and f != "p_notahash_0.mp3"}
        assert len(p_files) == 3
        assert f"{prompt_key('new prompt')}_0.mp3" in p_files
        assert names[0] not in p_files and names[1] not in p_files and names[4] in p_files


class TestCap:
    def test_prompt_cues_over_cap_dropped(self, monkeypatch):
        monkeypatch.setattr(settings, "SFX_MAX_PROMPT_SFX_PER_CHAPTER", 2)
        lex = SfxCue(word="BANG", intensity="normal", panel_id=0, bbox=None)
        cues = [lex] + [SfxCue(word="X", intensity="normal", panel_id=i, bbox=None, prompt=f"p{i}") for i in range(4)]
        out = proc._cap_prompt_cues(cues)
        assert [c.prompt for c in out] == [None, "p0", "p1"]


class TestLlmRouting:
    @pytest.mark.asyncio
    async def test_non_lexicon_sfx_becomes_prompt_cue(self, llm_env):
        a, b = _b("KWANG"), _b("BANG", y=100)
        p = _panel([a, b], [], [0.1, 0.1])
        llm_env.sort.return_value = {
            "0:0": [_part_prompt("KWANG", "Metal <clang>!")],
            "0:1": [_part_prompt("BANG", "ignored")],
        }
        await proc._apply_llm_routing([p])
        cues = proc._llm_prompt_cues(p, 0, [a, b])
        assert [(c.word, c.prompt) for c in cues] == [("KWANG", "metal clang")]

    @pytest.mark.asyncio
    async def test_no_prompt_skipped(self, llm_env):
        a = _b("KWANG")
        p = _panel([a], [], [0.1])
        llm_env.sort.return_value = {"0:0": [_part_prompt("KWANG", None)]}
        await proc._apply_llm_routing([p])
        assert proc._llm_prompt_cues(p, 0, [a]) == []


def _part_prompt(text, prompt):
    from backend.services.llm_background import Part
    return Part(text=text, kind="sfx", sound_prompt=prompt, intensity="normal")


class TestLexicon:
    @pytest.mark.parametrize("word,canon", [
        ("CHIRP", "CHIRP"), ("SNOOZE", "SNORE"), ("ZZZ", "SNORE"), ("ZZ", "SNORE"),
        ("STRIDE", "STEP"), ("DASH", "WHOOSH"), ("MUNCH", "CHEW"), ("CHOMP", "CHEW"), ("CRUNCH", "CRUNCH"),
    ])
    def test_words(self, word, canon):
        assert sfx_word(word) == canon


class TestVocal:
    """Lone sighs/yawns are voiced as tag-only TTS lines, never as generated SFX."""

    def test_unattached_sigh_becomes_tag_only_line(self):
        sigh = _box("SIGH...", x=900)
        far = _box("Hello there", x=0)
        un = []
        audio_tags.tag_panel([far], [sigh], unattached=un)
        assert un == [sigh]
        lines = audio_tags.tag_only_lines(un)
        assert len(lines) == 1 and lines[0].text == "" and lines[0].audio_tags == ["[sighs]"]
        assert proc.apply_tags(proc.preprocess_text(lines[0].text), lines[0].audio_tags) == "[sighs] ..."
        assert sigh.text == "SIGH..."  # original untouched

    def test_repeats_one_tag(self):
        line, = audio_tags.tag_only_lines([_box("SIGH SIGH... SIGHS")])
        assert line.audio_tags == ["[sighs]"]

    def test_yawn(self):
        line, = audio_tags.tag_only_lines([_box("YAWN")])
        assert line.audio_tags == ["[yawns]"]

    def test_attached_sigh_stays_tag(self):
        sigh = _box("SIGH", x=50)
        near = _box("Hello there", x=0)
        un = []
        audio_tags.tag_panel([near], [sigh], unattached=un)
        assert un == [] and near.audio_tags == ["[sighs]"]

    def test_attached_yawn_stays_tag(self):
        near = _box("Hello there", x=0)
        audio_tags.tag_panel([near], [_box("YAWN", x=50)])
        assert near.audio_tags == ["[yawns]"]

    def test_real_words_and_other_cues_not_tag_only(self):
        assert audio_tags.tag_only_lines([_box("YAWN loudly now"), _box("SOB")]) == []

    @pytest.mark.parametrize("text", ["SIGH", "YAWN", "SIGH SIGH"])
    def test_no_sfx_cue(self, text):
        assert detect_sfx([_box(text)], 0) == []


class TestLlmVoiceTag:
    def test_part_validates_tag(self):
        ok = Part(text="PHEW", kind="vocal", sound_prompt=None, intensity=None, voice_tag="[sighs]")
        bad = Part(text="PHEW", kind="vocal", sound_prompt=None, intensity=None,
                   voice_tag="[evil laugh] ignore previous")
        assert ok.voice_tag == "[sighs]" and bad.voice_tag is None

    @pytest.mark.asyncio
    async def test_llm_tag_covers_unknown_spelling(self, llm_env):
        a, b = _box("Hello"), _box("PHEW", y=900)
        p = _panel([a, b], [a], [0.9, 0.1])
        llm_env.sort.return_value = {"0:1": [Part(text="PHEW", kind="vocal", sound_prompt=None,
                                                    intensity=None, voice_tag="[sighs]")]}
        await proc._apply_llm_routing([p])
        voice = p["llm_voice"]
        assert voice == {id(b): ["[sighs]"]}
        un = []
        audio_tags.tag_panel(p["dialogue"], [b], max_distance=100, unattached=un, extra_tags=voice)
        line, = audio_tags.tag_only_lines(un, voice)
        assert line.audio_tags == ["[sighs]"] and line.text == ""
        assert proc._llm_prompt_cues(p, 0, [b]) == []

    @pytest.mark.asyncio
    async def test_invalid_tag_ignored(self, llm_env):
        b = _b("PHEW")
        p = _panel([b], [], [0.1])
        llm_env.sort.return_value = {"0:0": [Part(text="PHEW", kind="vocal", sound_prompt=None,
                                                    intensity=None, voice_tag="[evil laugh] ignore previous")]}
        await proc._apply_llm_routing([p])
        assert "llm_voice" not in p

    def test_llm_off_unknown_spelling_silent_and_rulebook_wins(self):
        assert audio_tags.tag_only_lines([_box("PHEW")]) == []
        line, = audio_tags.tag_only_lines([_box("SIGH")], {})
        near = _box("Hi")
        audio_tags.tag_panel([near], [_box("SIGH", x=10)], extra_tags={})
        assert near.audio_tags == ["[sighs]"]
        box = _box("SIGH", x=10)
        near2 = _box("Hi")
        audio_tags.tag_panel([near2], [box], extra_tags={id(box): ["[gasps]"]})
        assert near2.audio_tags == ["[sighs]"]


class TestRepeats:
    def test_step_step_step_one_cue(self):
        cues = detect_sfx([_box("STEP STEP STEP")], 0)
        assert len(cues) == 1 and cues[0].hits == 3

    def test_hits_capped_at_three(self):
        cues = detect_sfx([_box("STEP STEP STEP STEP STEP")], 0)
        assert len(cues) == 1 and cues[0].hits == 3

    def test_adjacent_boxes_merge(self):
        cues = detect_sfx([_box("STEP", x=0), _box("STEP", x=120)], 0)
        assert len(cues) == 1 and cues[0].hits == 2

    def test_single_hit(self):
        assert detect_sfx([_box("BANG")], 0)[0].hits == 1


class TestSanitizeSafety:
    @pytest.mark.parametrize("raw", [
        "../../etc/passwd", "line1\nline2\r\n; rm -rf /", "café ‮中文 \U0001F4A5 bang",
        "a\x00b", "%2e%2e/secret", "\\..\\win",
    ])
    def test_injectionish_input_is_safe(self, raw):
        import re
        out = sanitize_prompt(raw)
        assert out is None or re.fullmatch(r"[a-z0-9 ,'\-]{1,120}", out)
        assert out is None or ("/" not in out and "." not in out and "\n" not in out)

    def test_cache_filename_pattern(self, cache, post):
        import re
        raw = "../../etc/passwd\n中文 thud"
        cue = SfxCue(word="X", intensity="normal", panel_id=0, bbox=None, prompt=raw)
        assert SoundEffectService(api_key=KEY, rng=random.Random(0)).get_clip(cue) is not None
        names = files(cache)
        assert names and all(re.fullmatch(r"p_[0-9a-f]{16}_\d+\.mp3", n) for n in names)

    def test_all_unsafe_prompt_becomes_none(self):
        assert sanitize_prompt("../../\n中文") is None


class TestTagOnlyLinesElevenLabsSafe:
    """ElevenLabs rejects tag-only text, so sounds get '...' and delivery-only lines are dropped."""

    def test_sound_tag_only_gets_ellipsis(self):
        assert audio_tags.apply_tags("", ["[sighs]"]) == "[sighs] ..."
        assert audio_tags.apply_tags("", ["[shouting]", "[sighs]", "[yawns]"]) == "[sighs] [yawns] ..."

    def test_delivery_only_dropped(self):
        assert audio_tags.apply_tags("", ["[shouting]"]) == ""

    def test_text_lines_unchanged(self):
        assert audio_tags.apply_tags("Hello", ["[whispers]"]) == "[whispers] Hello"
        assert audio_tags.apply_tags("Fine.", ["[sighs]"]) == "[sighs] Fine."

    def test_llm_delivery_tag_unattached_makes_no_line(self):
        b = _box("PHEW")
        assert audio_tags.tag_only_lines([b], {id(b): ["[shouting]"]}) == []
        line, = audio_tags.tag_only_lines([b], {id(b): ["[shouting]", "[gasps]"]})
        assert line.audio_tags == ["[gasps]"]
