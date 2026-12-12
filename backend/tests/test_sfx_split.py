"""Sound words OCR glued onto a dialogue line (bug 4B): validate_split, check_and_clean, routing, pipeline."""

from unittest.mock import patch

import pytest

from backend.routers import process as proc
from backend.services import llm_dialogue_check as ldc
from backend.services.llm_client import CallBudget
from backend.tests.test_impact_voice import _classifier_factory
from backend.tests.test_llm_routing import _b, _panel, llm_env  # noqa: F401
from backend.tests.test_sfx_pipeline import router_env, _post  # noqa: F401

pytestmark = pytest.mark.unit


def _sp(text, position="start", intensity="loud", tag="[shouting]"):
    return ldc._Split(text=text, position=position, intensity=intensity, impact_tag=tag)


class TestValidateSplit:
    def test_start_accepted(self):
        assert ldc.validate_split("SLAM, Justin wait", "Justin wait", _sp("SLAM")) == \
            ("SLAM!", "start", "[shouting]", "Justin wait")

    def test_end_accepted_punctuated(self):
        r = ldc.validate_split("...go now. BAM!", "...go now.", _sp("BAM!", "end"))
        assert r is not None and r[:3] == ("BAM!", "end", "[shouting]") and "go now." in r[3]

    def test_intensity_soft_and_normal_no_tag(self):
        assert ldc.validate_split("CLICK Justin wait", None, _sp("CLICK", intensity="soft"))[:3] == \
            ("CLICK.", "start", None)
        assert ldc.validate_split("CLICK Justin wait", None, _sp("CLICK", intensity="normal"))[:3] == \
            ("CLICK!", "start", None)

    @pytest.mark.parametrize("orig, split, cleaned", [
        ("SLAM Justin wait", _sp("SLAM", "end"), None),               # not at stated end
        ("Justin SLAM wait", _sp("SLAM"), None),                      # mid-line
        ("SLAM Justin wait", _sp("BOOM"), None),                      # invented word
        ("BAM POW BANG ZAP Justin", _sp("BAM POW BANG ZAP"), None),   # 4+ tokens
        ("Justin wait now", _sp("Justin"), None),                     # lowercase/title unpunctuated
        ("no NO", _sp("NO", "end"), None),                            # negation, would also empty rest
        ("NO Justin wait", _sp("NO"), None),                          # negation
        ("SLAM", _sp("SLAM"), None),                                  # remainder empty
        ("SLAM, Justin wait", _sp("SLAM"), "totally different"),      # cleaned mismatch
        ("SLAM Justin wait", _sp(""), None),                          # empty split
    ])
    def test_rejected(self, orig, split, cleaned):
        assert ldc.validate_split(orig, cleaned, split) is None


def _check(split, text="SLAM, Justin wait", cleaned="Justin wait", label="dialogue", is_dlg=True):
    out = ldc._Out(results=[ldc._Result(id="a", label=label, cleaned_text=cleaned, split_sfx=split)])
    item = {"id": "a", "text": text, "prev_text": "", "next_text": "", "panel_position": 0.5,
            "prob": 0.5, "is_dialogue": is_dlg}
    with patch.object(ldc.llm_client, "parse_many", return_value=iter([out])):
        return ldc.check_and_clean([item], CallBudget(2))


class TestCheckAndClean:
    def test_valid_split_recorded(self):
        _, cleaned = _check(_sp("SLAM"))
        assert cleaned == {"a": "Justin wait"}
        assert cleaned.splits == {"a": ("SLAM!", "start", "[shouting]")}

    def test_invalid_split_ignored_falls_back_to_cleanup(self):
        _, cleaned = _check(_sp("BOOM"), cleaned="SLAM Justin wait")
        assert cleaned.splits == {}
        assert "a" not in cleaned or cleaned["a"] != "Justin wait"

    def test_background_label_no_split(self):
        _, cleaned = _check(_sp("SLAM"), label="background", is_dlg=False)
        assert cleaned == {} and cleaned.splits == {}


def _routing_panel():
    d = _b("SLAM, Justin wait", 0)
    return d, _panel([d], [d], [0.9])


class TestRouting:
    @pytest.mark.asyncio
    async def test_split_registered_and_text_is_remainder(self, llm_env):
        d, p = _routing_panel()
        c = ldc._Cleaned()
        c["0:0"] = "Justin wait"
        c.splits["0:0"] = ("SLAM!", "start", "[shouting]")
        llm_env.check.return_value = ({}, c)
        await proc._apply_llm_routing([p])
        assert d.text == "Justin wait"
        assert p["llm_split"] == [(d, "SLAM!", "[shouting]", "start")]

    @pytest.mark.asyncio
    async def test_no_split_without_splits(self, llm_env):
        d, p = _routing_panel()
        llm_env.check.return_value = ({}, {"0:0": "Justin wait"})
        await proc._apply_llm_routing([p])
        assert d.text == "Justin wait" and "llm_split" not in p


def _run_split(router_env, position, tag="[shouting]", cap=15, background_box=False):
    s = router_env.settings
    s.TTS_AUDIO_TAGS, s.SFX_ENABLED, s.AMBIENCE_ENABLED = True, False, False
    s.IMPACT_VOICE_MAX_PER_CHAPTER, s.TTS_SENTENCE_CASE = cap, True
    s.LLM_MAX_CALLS_PER_REQUEST, s.LLM_MAX_ITEMS_PER_CALL = 3, 10

    async def fake_route(panels, *args, **kwargs):
        for p in panels:
            if p:
                d = p["dialogue"][0]
                d.text = "Hello"
                p["llm_split"] = [(d, "BANG!", tag, position)]
                if background_box:
                    p["llm_impact"] = [(b, "BANG!", tag) for b in p["background"]][:1]
        return set()

    with patch.object(proc, "llm_available", return_value=True), \
            patch.object(proc, "_apply_llm_routing", side_effect=fake_route), \
            patch.object(proc, "get_text_box_classifier", new=_classifier_factory):
        resp = _post()
    assert resp.status_code == 200
    return [r.text for r in router_env.captured["results"]]


class TestPipeline:
    # base boxes: dialogue "Hello there" top 10, BANG (background) 100/150, "Good bye" 200
    def test_start_before_dialogue(self, router_env):
        assert _run_split(router_env, "start")[:2] == ["[shouting] Bang!", "Hello"]

    def test_end_after_dialogue(self, router_env):
        assert _run_split(router_env, "end")[:2] == ["Hello", "[shouting] Bang!"]

    def test_soft_tag_none(self, router_env):
        assert _run_split(router_env, "end", tag=None)[:2] == ["Hello", "Bang!"]

    def test_cap_zero_drops_word_keeps_cleaned_dialogue(self, router_env):
        texts = _run_split(router_env, "end", cap=0)
        assert texts[0] == "Hello" and not any("Bang" in t for t in texts)

    def test_no_double_voice_with_background_box(self, router_env):
        texts = _run_split(router_env, "end", background_box=True)
        assert sum("Bang" in t for t in texts) == 1
