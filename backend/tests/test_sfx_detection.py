"""Unit tests for backend/services/sfx.py (synthetic strings only, no network)."""

from types import SimpleNamespace

import pytest

from backend.services import sfx
from backend.services.sfx import (
    INTENSITY_LOUD,
    INTENSITY_NORMAL,
    INTENSITY_SOFT,
    MAX_SFX_TOKENS,
    MERGE_DISTANCE,
    NOT_SFX,
    SFX_LEXICON,
    detect_sfx,
    sfx_prompts,
    sfx_word,
)
from backend.services.audio_tags import CUE_TAGS

pytestmark = pytest.mark.unit

IMAGE_AREA = 1_000_000


def box(text, w=100, h=100, cx=0, cy=0):
    bb = SimpleNamespace(width=w, height=h, center_x=cx, center_y=cy)
    return SimpleNamespace(text=text, bounding_box=bb)


def words(cues):
    return [c.word for c in cues]


@pytest.mark.parametrize("text,expected", [
    ("BANG !", ["BANG"]),
    ("KNOCK !!!", ["KNOCK"]),
    ("BBO ! BANG !", ["BANG"]),
    ("THUD THUD", ["THUD"]),
    ("BAAANG", ["BANG"]),
    ("STEP STEP", ["STEP"]),
])
def test_ocr_spellings_detected(text, expected):
    assert words(detect_sfx([box(text)], "p1")) == expected


def test_cue_carries_panel_id_and_bbox():
    b = box("THUD")
    cue = detect_sfx([b], "panel-7")[0]
    assert cue.panel_id == "panel-7"
    assert cue.bbox is b.bounding_box


@pytest.mark.parametrize("text", [
    "& 0 # @ !", "www .", "31A - B", "To be continued", "hello there", "", "   ",
])
def test_junk_rejected(text):
    assert detect_sfx([box(text)], "p1") == []


def test_mixed_sfx_and_dialogue_rejected():
    assert detect_sfx([box("BANG you are late")], "p1") == []


def test_none_text_and_missing_bbox_attr():
    assert detect_sfx([SimpleNamespace(text=None, bounding_box=None)], "p1") == []
    cue = detect_sfx([SimpleNamespace(text="THUD", bounding_box=None)], "p1")
    assert words(cue) == ["THUD"] and cue[0].intensity == INTENSITY_NORMAL


def test_token_limit():
    ok = " ".join(["BANG"] * MAX_SFX_TOKENS)
    too_many = " ".join(["BANG"] * (MAX_SFX_TOKENS + 1))
    assert words(detect_sfx([box(ok)], "p1")) == ["BANG"]
    assert detect_sfx([box(too_many)], "p1") == []


@pytest.mark.parametrize("word", ["SOB", "SIGH", "HAHA"])
def test_cue_tag_words_rejected(word):
    assert any(p.fullmatch(word) for p, _ in CUE_TAGS)
    assert sfx_word(word) is None
    assert detect_sfx([box(word)], "p1") == []


@pytest.mark.parametrize("word", sorted(NOT_SFX))
def test_not_sfx_words_rejected(word):
    assert sfx_word(word) is None
    assert detect_sfx([box(word)], "p1") == []


def test_not_sfx_word_poisons_box():
    assert detect_sfx([box("THUD GLANCE")], "p1") == []


def test_not_sfx_beats_lexicon_pattern(monkeypatch):
    monkeypatch.setattr(sfx, "NOT_SFX", frozenset({"THUD"}))
    assert sfx_word("THUD") is None


# --- intensity -------------------------------------------------------------

def _area_box(ratio, text="THUD", **kw):
    area = int(IMAGE_AREA * ratio)
    return box(text, w=area, h=1, **kw)


@pytest.mark.parametrize("ratio,text,expected", [
    (0.12, "THUD", INTENSITY_LOUD),          # at loud edge
    (0.1199, "THUD", INTENSITY_NORMAL),      # just under
    (0.02, "THUD", INTENSITY_NORMAL),        # at soft edge: not soft
    (0.0199, "THUD", INTENSITY_SOFT),        # just under
    (0.0199, "THUD !", INTENSITY_NORMAL),    # "!" cancels soft
    (0.05, "THUD !!", INTENSITY_NORMAL),     # 2 "!" not loud
    (0.05, "THUD !!!", INTENSITY_LOUD),      # 3 "!" loud
    (0.0199, "THUD !!!", INTENSITY_LOUD),    # loud beats soft
    (0.05, "BAAANG", INTENSITY_LOUD),        # stretched
])
def test_intensity_buckets(ratio, text, expected):
    cue = detect_sfx([_area_box(ratio, text)], "p1", image_area=IMAGE_AREA)[0]
    assert cue.intensity == expected


@pytest.mark.parametrize("text,expected", [
    ("THUD", INTENSITY_NORMAL),     # no area info: never soft
    ("THUD !!!", INTENSITY_LOUD),
    ("BAAANG", INTENSITY_LOUD),
])
def test_intensity_without_image_area(text, expected):
    huge = box(text, w=10_000, h=10_000)
    assert detect_sfx([huge], "p1", image_area=None)[0].intensity == expected


# --- collapse --------------------------------------------------------------

def test_same_word_within_distance_collapses_keeping_loudest():
    a = _area_box(0.01, "THUD", cx=0, cy=0)
    b = _area_box(0.2, "THUD", cx=MERGE_DISTANCE, cy=0)  # exactly at limit
    cues = detect_sfx([a, b], "p1", image_area=IMAGE_AREA)
    assert len(cues) == 1
    assert cues[0].intensity == INTENSITY_LOUD
    assert cues[0].bbox is b.bounding_box  # larger box kept


def test_same_word_beyond_distance_kept_separate():
    a = box("THUD", cx=0, cy=0)
    b = box("THUD", cx=MERGE_DISTANCE + 1, cy=0)
    assert len(detect_sfx([a, b], "p1")) == 2


def test_different_words_never_collapse():
    cues = detect_sfx([box("THUD", cx=0), box("KNOCK", cx=10)], "p1")
    assert sorted(words(cues)) == ["KNOCK", "THUD"]


def test_synonyms_collapse_to_canonical():
    cues = detect_sfx([box("STRIDE", cx=0), box("STEP", cx=50)], "p1")
    assert words(cues) == ["STEP"]


# --- prompts / lexicon -----------------------------------------------------

@pytest.mark.parametrize("canonical", ["BANG", "SLAM", "KNOCK", "BOOM"])
def test_ambiguous_prompts_name_no_cause(canonical):
    prompts = sfx_prompts(canonical)
    assert prompts
    for p in prompts:
        for cause in ("gun", "gunshot", "door", "explosion"):
            assert cause not in p.lower(), (canonical, p)


def test_every_lexicon_entry_has_prompts():
    for pattern, canonical, prompts in SFX_LEXICON:
        assert prompts, canonical
        assert all(isinstance(p, str) and p for p in prompts)
        assert sfx_prompts(canonical)


def test_unknown_canonical_has_no_prompts():
    assert sfx_prompts("NOPE") == []
    assert sfx_word("") is None
    assert sfx_word("HELLO") is None
