"""Character voices: speaker labelling, continuity, router wiring. No network."""

import base64
import io
import logging
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from PIL import Image

from backend.routers import process as proc
from backend.services import llm_background, llm_dialogue_check, llm_speakers
from backend.services.llm_client import CallBudget
from backend.tests.test_sfx_pipeline import router_env, _post  # noqa: F401
from backend.tests.test_llm_routing import _b, _panel, TestRouterLlmWiring


def _item(panel, n=1, image="IMG"):
    return {"panel": panel, "image": image, "bubbles": [(i, f"t{i}") for i in range(n)]}


@pytest.mark.unit
class TestOutputModel:
    def test_valid_speakers_kept(self):
        for sp in llm_speakers.SPEAKERS:
            assert llm_speakers._Result(id="0:0", speaker=sp).speaker == sp

    def test_invalid_becomes_unknown(self):
        assert llm_speakers._Result(id="0:0", speaker="robot").speaker == "unknown"
        assert llm_speakers._Result(id="0:0", speaker=None).speaker == "unknown"

    def test_label_ignores_unknown_ids_and_invalid(self):
        out = llm_speakers._Out(results=[
            llm_speakers._Result(id="0:0", speaker="adult_male"),
            llm_speakers._Result(id="9:9", speaker="adult_male"),
            llm_speakers._Result(id="0:1", speaker="zzz"),
        ])
        with patch.object(llm_speakers.llm_client, "parse_many", return_value=[out]):
            res = llm_speakers.label_speakers([_item(0, 2)], CallBudget(1))
        assert res == {"0:0": "adult_male", "0:1": "unknown"}

    def test_failed_call_gives_no_labels(self):
        with patch.object(llm_speakers.llm_client, "parse_many", return_value=[None]):
            assert llm_speakers.label_speakers([_item(0)], CallBudget(1)) == {}

    def test_no_items_no_call(self):
        with patch.object(llm_speakers.llm_client, "parse_many") as pm:
            assert llm_speakers.label_speakers([], CallBudget(1)) == {}
        pm.assert_not_called()


@pytest.mark.unit
class TestGrouping:
    def test_max_images_per_call_follows_constant(self):
        n = llm_speakers.MAX_IMAGES_PER_CALL
        assert n == 8
        groups = llm_speakers.group_panels([_item(i) for i in range(n * 2 + 1)])
        assert [len(g) for g in groups] == [n, n, 1]
        assert [it["panel"] for g in groups for it in g] == list(range(n * 2 + 1))

    def test_max_bubbles_per_call(self):
        assert llm_speakers.MAX_BUBBLES_PER_CALL == 30
        groups = llm_speakers.group_panels([_item(0, 18), _item(1, 18), _item(2, 12)])
        assert [[it["panel"] for it in g] for g in groups] == [[0], [1, 2]]
        assert all(sum(len(it["bubbles"]) for it in g) <= 30 for g in groups)

    def test_single_panel_over_limit_truncated(self):
        groups = llm_speakers.group_panels([_item(0, 40)])
        assert len(groups) == 1 and len(groups[0][0]["bubbles"]) == 30

    def test_skips_panels_without_image_or_bubbles(self):
        assert llm_speakers.group_panels([_item(0, 1, image=None), _item(1, 0)]) == []

    def test_content_has_panel_label_text_before_image(self):
        blocks = llm_speakers._content([_item(3, 2)])
        assert blocks[0]["type"] == "text" and blocks[0]["text"].startswith("Panel 3\n0: ")
        assert blocks[1]["type"] == "image"

    def test_one_call_per_group_budget_cutoff(self):
        calls = []

        def fake_parse(system, content, model, budget=None, **kw):
            if not budget.take():
                return None
            calls.append(content)
            return llm_speakers._Out(results=[llm_speakers._Result(id="0:0", speaker="child_male")])

        items = [_item(i) for i in range(0, 12)]  # 3 groups
        with patch.object(llm_speakers.llm_client, "parse", side_effect=fake_parse), \
                patch.object(llm_speakers.llm_client, "llm_available", return_value=True):
            res = llm_speakers.label_speakers(items, CallBudget(1))
        assert len(calls) == 1
        assert set(res) <= {"0:0"}


@pytest.mark.unit
class TestCrop:
    def test_crop_size_and_format(self):
        img = Image.new("RGB", (800, 2000), "white")
        b64 = llm_speakers.make_panel_crop(img, [(0, (10, 10, 100, 50)), (1, (10, 500, 100, 50))])
        out = Image.open(io.BytesIO(base64.b64decode(b64)))
        assert out.format == "JPEG" and max(out.size) <= 512
        assert img.size == (800, 2000)


@pytest.mark.unit
class TestPauses:
    def test_pause_validator(self):
        R = llm_speakers._Result
        assert R(id="0:0", speaker="adult_male", pause="long").pause == "long"
        assert R(id="0:0", speaker="adult_male", pause="eternal").pause is None
        assert R(id="0:0", speaker="adult_male", pause=5).pause is None
        assert R(id="0:0", speaker="adult_male").pause is None

    def test_content_appends_hints(self):
        it = {**_item(0, 2), "hints": {0: "first", 1: "gap=0.12h"}}
        text = llm_speakers._content([it])[0]["text"]
        assert '0: "t0" (first)' in text and '1: "t1" (gap=0.12h)' in text

    def test_content_without_hints_unchanged(self):
        text = llm_speakers._content([_item(0, 1)])[0]["text"]
        assert text.endswith('0: "t0"')

    def test_content_hint_truncated(self):
        it = {**_item(0, 1), "hints": {0: "x" * 100}}
        text = llm_speakers._content([it])[0]["text"]
        assert text.endswith("(" + "x" * llm_speakers.MAX_HINT_CHARS + ")")

    def test_label_speakers_and_pauses(self):
        out = llm_speakers._Out(results=[
            llm_speakers._Result(id="0:0", speaker="adult_male", pause="long"),
            llm_speakers._Result(id="0:1", speaker="narrator", pause="bogus"),
            llm_speakers._Result(id="9:9", speaker="adult_male", pause="short"),
        ])
        with patch.object(llm_speakers.llm_client, "parse_many", return_value=[out]):
            spk, pz = llm_speakers.label_speakers_and_pauses([_item(0, 2)], CallBudget(1))
        assert spk == {"0:0": "adult_male", "0:1": "narrator"}
        assert pz == {"0:0": "long"}

    def test_failed_call_and_empty(self):
        with patch.object(llm_speakers.llm_client, "parse_many", return_value=[None]):
            assert llm_speakers.label_speakers_and_pauses([_item(0)], CallBudget(1)) == ({}, {})
        assert llm_speakers.label_speakers_and_pauses([], CallBudget(1)) == ({}, {})


def _real_b(text, top, h=10):
    bb = SimpleNamespace(left=0, top=top, width=20, height=h)
    return SimpleNamespace(text=text, bounding_box=bb)


@pytest.mark.unit
class TestBuildSpeakerItemHints:
    def _run(self, flag):
        a, b = _real_b("a", 10), _real_b("b", 60)
        img = Image.new("RGB", (100, 200), "white")
        with patch.object(proc, "settings", SimpleNamespace(AUDIO_DYNAMIC_PAUSES_ENABLED=flag)):
            return proc._build_speaker_item(img, 0, [a, b], [a, b], 200)

    def test_hints_on(self):
        item = self._run(True)
        assert item["hints"] == {0: "first", 1: "gap=0.20h"}

    def test_hints_off(self):
        assert "hints" not in self._run(False)

    def test_no_dialogue_returns_none(self):
        a = _real_b("a", 10)
        img = Image.new("RGB", (100, 200), "white")
        with patch.object(proc, "settings", SimpleNamespace(AUDIO_DYNAMIC_PAUSES_ENABLED=True)):
            assert proc._build_speaker_item(img, 0, [a], [], 200) is None


@pytest.mark.unit
class TestResolveSpeakers:
    def test_unknown_inherits_same_and_adjacent_panel(self):
        r = llm_speakers.resolve_speakers([("adult_male", 0), ("unknown", 0), ("unknown", 1)])
        assert r == ["adult_male"] * 3

    def test_not_inherited_from_distant_panel(self):
        assert llm_speakers.resolve_speakers([("adult_male", 0), ("unknown", 2)]) == ["adult_male", "narrator"]

    def test_leading_unknown_is_narrator(self):
        assert llm_speakers.resolve_speakers([("unknown", 0)]) == ["narrator"]

    def test_narrator_never_inherited_and_breaks_chain(self):
        r = llm_speakers.resolve_speakers([("narrator", 0), ("unknown", 0)])
        assert r == ["narrator", "narrator"]
        r = llm_speakers.resolve_speakers([("child_female", 0), ("narrator", 0), ("unknown", 0)])
        assert r == ["child_female", "narrator", "narrator"]

    def test_impact_is_narrator_and_keeps_chain(self):
        r = llm_speakers.resolve_speakers([("adult_female", 0), ("impact", 0), ("unknown", 0)])
        assert r == ["adult_female", "narrator", "adult_female"]

    def test_impact_never_takes_character(self):
        assert llm_speakers.resolve_speakers([("impact", 0)]) == ["narrator"]


@pytest.fixture
def spk_env():
    st = SimpleNamespace(LLM_MAX_CALLS_PER_REQUEST=5, LLM_TIMEOUT_SECONDS=1, LLM_MAX_SPEAKER_CALLS_PER_REQUEST=3,
                         CHARACTER_VOICES_ENABLED=True, AUDIO_DYNAMIC_PAUSES_ENABLED=False)
    with patch.object(proc, "settings", st), \
            patch.object(llm_dialogue_check, "check_and_clean", return_value=({}, {})), \
            patch.object(llm_background, "sort_background", return_value={}), \
            patch.object(llm_speakers, "label_speakers_and_pauses", return_value=({}, {})) as lab:
        yield SimpleNamespace(settings=st, label=lab)


@pytest.mark.unit
class TestRoutingSpeakers:
    @pytest.mark.asyncio
    async def test_assigned_to_final_dialogue_only(self, spk_env):
        a, b, c = _b("a", 0), _b("b", 20), _b("c", 40)
        p = _panel([a, b, c], [a, b], [0.9, 0.9, 0.9])
        p["speaker_item"] = _item(0, 3)
        a.speaker = b.speaker = c.speaker = "narrator"
        spk_env.label.return_value = ({"0:0": "adult_male", "0:1": "unknown", "0:2": "child_male", "5:5": "adult_male"}, {})
        await proc._apply_llm_routing([p])
        assert (a.speaker, b.speaker, c.speaker) == ("adult_male", "unknown", "narrator")

    @pytest.mark.asyncio
    async def test_unanswered_becomes_unknown(self, spk_env):
        a = _b("a", 0)
        a.speaker = "narrator"
        p = _panel([a], [a], [0.9])
        p["speaker_item"] = _item(0, 1)
        await proc._apply_llm_routing([p])
        assert a.speaker == "unknown"

    @pytest.mark.asyncio
    async def test_explicit_narrator_answer_kept(self, spk_env):
        a = _b("a", 0)
        p = _panel([a], [a], [0.9])
        p["speaker_item"] = _item(0, 1)
        spk_env.label.return_value = ({"0:0": "narrator"}, {})
        await proc._apply_llm_routing([p])
        assert a.speaker == "narrator"

    @pytest.mark.asyncio
    async def test_promoted_bubble_without_answer_is_unknown(self, spk_env):
        a, b = _b("a", 0), _b("b", 20)
        p = _panel([a, b], [a], [0.9, 0.9])
        p["speaker_item"] = _item(0, 1)
        b.speaker = "narrator"
        spk_env.label.return_value = ({"0:0": "adult_male"}, {})
        with patch.object(llm_dialogue_check, "check_and_clean", return_value=({"0:1": True}, {})):
            await proc._apply_llm_routing([p])
        assert a.speaker == "adult_male"

    @pytest.mark.asyncio
    async def test_llm_pause_set_on_dialogue(self, spk_env):
        a, b = _b("a", 0), _b("b", 20)
        p = _panel([a, b], [a, b], [0.9, 0.9])
        p["speaker_item"] = _item(0, 2)
        spk_env.label.return_value = ({"0:0": "adult_male"}, {"0:1": "long"})
        await proc._apply_llm_routing([p])
        assert getattr(a, "llm_pause", None) is None
        assert b.llm_pause == "long"

    @pytest.mark.asyncio
    async def test_pause_set_even_if_character_voices_off(self, spk_env):
        spk_env.settings.CHARACTER_VOICES_ENABLED = False
        a = _b("a", 0)
        a.speaker = "narrator"
        p = _panel([a], [a], [0.9])
        p["speaker_item"] = _item(0, 1)
        spk_env.label.return_value = ({"0:0": "adult_male"}, {"0:0": "short"})
        await proc._apply_llm_routing([p])
        assert a.speaker == "narrator" and a.llm_pause == "short"

    @pytest.mark.asyncio
    async def test_no_speaker_item_no_call(self, spk_env):
        p = _panel([_b("a")], [], [0.9])
        await proc._apply_llm_routing([p])
        spk_env.label.assert_not_called()

    @pytest.mark.asyncio
    async def test_own_budget(self, spk_env):
        a = _b("a")
        a.speaker = "narrator"
        p = _panel([a], [a], [0.9])
        p["speaker_item"] = _item(0, 1)
        await proc._apply_llm_routing([p])
        budget = spk_env.label.call_args[0][1]
        assert budget.remaining == 3

    @pytest.mark.asyncio
    async def test_llm_error_all_unknown_and_budget_exhausted(self, spk_env):
        a = _b("a")
        a.speaker = "narrator"
        p = _panel([a], [a], [0.9])
        p["speaker_item"] = _item(0, 1)
        spk_env.label.side_effect = RuntimeError("boom")
        await proc._apply_llm_routing([p])
        assert a.speaker == "unknown"

    @pytest.mark.asyncio
    async def test_timeout_exhausts_speaker_budget(self, spk_env):
        spk_env.settings.LLM_TIMEOUT_SECONDS = 0.05
        a = _b("a")
        a.speaker = "narrator"
        p = _panel([a], [a], [0.9])
        p["speaker_item"] = _item(0, 1)
        spk_env.label.side_effect = lambda items, budget: (time.sleep(0.4), ({"0:0": "adult_male"}, {}))[1]
        await proc._apply_llm_routing([p])
        budget = spk_env.label.call_args[0][1]
        assert budget.remaining == 0
        assert a.speaker == "unknown"


@pytest.mark.integration
class TestRouterVoiceIds:
    def _setup(self, router_env, enabled, llm):
        s = router_env.settings
        s.CHARACTER_VOICES_ENABLED = enabled
        s.VOICE_ADULT_FEMALE, s.VOICE_ADULT_MALE = "FEM", "MALE"
        s.VOICE_CHILD_MALE = s.VOICE_CHILD_FEMALE = ""
        s.LLM_MAX_SPEAKER_CALLS_PER_REQUEST = 4
        s.LLM_MAX_CALLS_PER_REQUEST = 3
        s.LLM_MAX_ITEMS_PER_CALL = 10
        s.LLM_TIMEOUT_SECONDS = 1
        s.AMBIENCE_ENABLED = False
        s.TTS_AUDIO_TAGS = False
        return patch.object(proc, "llm_available", return_value=llm)

    def _clf(self):
        return patch.object(proc, "get_text_box_classifier",
                            new=lambda: TestRouterLlmWiring()._classifier([], True))

    def test_flag_off_no_voice_ids(self, router_env):
        async def route(panels, *args, **kwargs):
            return set()

        with self._setup(router_env, False, True), self._clf(), \
                patch.object(proc, "_apply_llm_routing", side_effect=route):
            assert _post().status_code == 200
        assert "voice_ids" not in router_env.captured["tts_kwargs"]

    def test_pauses_flag_off_leaves_pause_before_none(self, router_env):
        with self._setup(router_env, False, False):
            router_env.settings.AUDIO_DYNAMIC_PAUSES_ENABLED = False
            assert _post().status_code == 200
        assert all(r.pause_before_ms is None for r in router_env.captured["results"])

    def test_llm_off_no_voice_ids(self, router_env):
        with self._setup(router_env, True, False):
            assert _post().status_code == 200
        assert "voice_ids" not in router_env.captured["tts_kwargs"]

    def _run(self, router_env, sp1, sp2, adult_male="MALE"):
        async def fake_route(panels, *args, **kwargs):
            for p in panels:
                if p:
                    assert p.get("speaker_item")
                    p["dialogue"][0].speaker = sp1
                    p["dialogue"][1].speaker = sp2
            return set()

        with self._setup(router_env, True, True), self._clf(), \
                patch.object(proc, "_apply_llm_routing", side_effect=fake_route):
            router_env.settings.VOICE_ADULT_MALE = adult_male
            assert _post().status_code == 200
        return router_env.captured["tts_kwargs"]["voice_ids"]

    def test_child_voices_fall_back_to_adult_of_same_gender(self, router_env, caplog):
        caplog.set_level(logging.INFO)
        assert self._run(router_env, "child_female", "child_male") == ["FEM", "MALE"]
        assert "Character voices per speaker" in caplog.text
        assert "Hello there" not in caplog.text

    def test_child_voice_used_when_set(self, router_env):
        router_env.settings.VOICE_CHILD_MALE = "KID"
        async def fake_route(panels, *args, **kwargs):
            for p in panels:
                if p:
                    p["dialogue"][0].speaker = "child_male"
                    p["dialogue"][1].speaker = "adult_female"
            return set()
        with self._setup(router_env, True, True), self._clf(), \
                patch.object(proc, "_apply_llm_routing", side_effect=fake_route):
            router_env.settings.VOICE_CHILD_MALE = "KID"
            assert _post().status_code == 200
        assert router_env.captured["tts_kwargs"]["voice_ids"] == ["KID", "FEM"]

    def test_child_falls_back_to_narrator_when_adult_also_empty(self, router_env):
        assert self._run(router_env, "adult_female", "child_male", adult_male="") == ["FEM", None]


@pytest.mark.unit
class TestInheritance:
    def test_no_answer_inherits_same_and_adjacent_panel(self):
        r = llm_speakers.resolve_speakers([("child_male", 3), ("unknown", 3), ("unknown", 4)])
        assert r == ["child_male"] * 3

    def test_explicit_narrator_breaks_chain(self):
        r = llm_speakers.resolve_speakers([("adult_male", 0), ("narrator", 0), ("unknown", 0)])
        assert r == ["adult_male", "narrator", "narrator"]
