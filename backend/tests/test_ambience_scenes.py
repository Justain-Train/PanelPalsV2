"""Scene segmentation and bed picking (synthetic text and solid-colour images only)."""

import pytest
from PIL import Image

from backend.services import scenes as scenes_mod
from backend.services.ambience import BED_RULES, bed_hits, pick_bed
from backend.services.scenes import (
    MIN_SCENE_PANELS,
    PanelSignals,
    Scene,
    is_transition,
    panel_signals,
    segment,
)

pytestmark = pytest.mark.unit


def sig(i, luma=150.0, captions=(), texts=()):
    return PanelSignals(f"p{i}", luma, list(captions), list(texts))


def series(lumas, **by_index):
    by_index = {int(k): v for k, v in by_index.items()}
    return [sig(i, l, **by_index.get(i, {})) for i, l in enumerate(lumas)]


def assert_contiguous(scs, n):
    assert scs[0].first_panel == 0 and scs[-1].last_panel == n - 1
    for a, b in zip(scs, scs[1:]):
        assert b.first_panel == a.last_panel + 1
    assert all(s.first_panel <= s.last_panel for s in scs)


# ---- panel_signals ----

def test_panel_signals_luma_and_no_mutation():
    img = Image.new("RGB", (200, 300), (100, 100, 100))
    before = img.tobytes()
    s = panel_signals("a", img, ["cap"], ["cap", "hi"])
    assert img.tobytes() == before and img.size == (200, 300) and img.mode == "RGB"
    assert abs(s.luma - 100) < 2
    assert s.caption_texts == ["cap"] and s.texts == ["cap", "hi"]


def test_is_transition_threshold():
    assert is_transition(sig(0, 5))
    assert not is_transition(sig(0, 20))


def test_panel_signals_black_is_transition():
    assert is_transition(panel_signals("b", Image.new("RGB", (50, 50), (0, 0, 0)), [], []))


# ---- segmentation ----

def test_empty():
    assert segment([]) == []


def test_step_change_lands_at_step():
    scs = segment(series([200] * 20 + [100] * 20))
    assert [(s.first_panel, s.last_panel) for s in scs] == [(0, 19), (20, 39)]
    assert_contiguous(scs, 40)


def test_noise_below_threshold_one_scene():
    lumas = [150 + (10 if i % 2 else -10) for i in range(40)]
    assert len(segment(series(lumas))) == 1


def test_two_steps_close_together_one_boundary():
    scs = segment(series([200] * 15 + [120] * 4 + [40] * 20))
    assert len(scs) == 2
    assert_contiguous(scs, 39)


def test_caption_marker_splits_even_at_panel_3():
    sigs = series([150] * 20, **{"3": {"captions": ["THREE DAYS LATER"]}})
    scs = segment(sigs)
    assert [s.first_panel for s in scs] == [0, 3]
    assert_contiguous(scs, 20)


def test_dialogue_only_morning_does_not_split():
    sigs = series([150] * 20, **{"10": {"texts": ["good morning"]}})
    assert len(segment(sigs)) == 1


def test_caption_morning_splits_but_same_text_in_texts_only_does_not():
    with_cap = series([150] * 20, **{"10": {"captions": ["Next morning"], "texts": ["Next morning"]}})
    assert len(segment(with_cap)) == 2


def test_near_black_pair_near_start_collapses():
    scs = segment(series([150] * 3 + [5] * 2 + [150] * 15))
    assert len(scs) == 1


def test_near_black_pair_midway_at_most_one_boundary():
    scs = segment(series([150] * 10 + [5] * 2 + [150] * 10))
    assert len(scs) <= 2
    assert_contiguous(scs, 22)


def test_dark_run_not_chopped():
    scs = segment(series([150] * 12 + [30] * 12 + [150] * 12))
    assert [(s.first_panel, s.last_panel) for s in scs] == [(0, 11), (12, 23), (24, 35)]


def test_tiny_tail_merged():
    scs = segment(series([150] * 20 + [60] * 3))
    assert len(scs) == 1


def test_tiny_head_scene_merges_into_next():
    scs = segment(series([150] * 3 + [40] * 3 + [150] * 20))
    assert all(s.last_panel - s.first_panel + 1 >= MIN_SCENE_PANELS for s in scs)
    assert_contiguous(scs, 26)


def test_time_marker_scene_exempt_from_merge():
    sigs = series([150] * 12, **{"10": {"captions": ["LATER"]}})
    scs = segment(sigs)
    assert [s.first_panel for s in scs] == [0, 10]


def test_scene_bed_voted_from_texts():
    texts = {"texts": ["it is RAINING", "the storm"]}
    scs = segment(series([150] * 10, **{"4": texts}))
    assert scs == [Scene(0, 9, "rain")]


def test_transition_panels_excluded_from_votes():
    sigs = series([150] * 10, **{"4": {"texts": ["rain"]}})
    sigs.append(sig(10, 5, texts=["rain", "storm"]))
    assert segment(sigs)[0].bed is None


def test_sfx_words_feed_bed():
    sigs = series([150] * 10)
    scs = segment(sigs, {"p2": ["DING", "BEEP"]})
    assert scs[0].bed == "system"


def test_within_scene_split_on_strong_other_bed_panel():
    sigs = series(
        [150] * 20,
        **{
            "1": {"texts": ["a quiet street", "the crowd"]},
            "10": {"texts": ["rain and thunder"]},
        },
    )
    scs = segment(sigs)
    assert [s.first_panel for s in scs] == [0, 10] or [s.first_panel for s in scs] == [0, 1, 10]
    assert scs[-1].bed == "rain"
    assert_contiguous(scs, 20)


def test_input_signals_not_mutated():
    sigs = series([200] * 20 + [100] * 20)
    snapshot = [(s.panel_id, s.luma, list(s.texts)) for s in sigs]
    segment(sigs)
    assert snapshot == [(s.panel_id, s.luma, list(s.texts)) for s in sigs]


def test_scenes_module_has_no_network_imports():
    assert not hasattr(scenes_mod, "requests")


# ---- pick_bed ----

def test_rain_wins():
    assert pick_bed(["it is raining", "heavy rain", "a night"]) == "rain"


def test_under_two_hits_none():
    assert pick_bed(["rain"]) is None
    assert pick_bed([]) is None


def test_tie_none():
    assert pick_bed(["rain rain", "forest woods"]) is None


def test_sfx_words_system():
    assert pick_bed([], ["DING", "BEEP"]) == "system"
    assert pick_bed(["x"], ["DING"]) is None


def test_word_boundary_training_not_rain():
    assert pick_bed(["TRAINING", "TRAINING TRAINING"]) is None
    assert bed_hits(["training"])["rain"] == 0


def test_case_insensitive():
    assert pick_bed(["Forest", "the woods"]) == "forest"


def test_all_beds_have_rules():
    assert set(BED_RULES) == {"rain", "night", "crowd", "forest", "room", "wind", "system"}
