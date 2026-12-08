"""Unit tests for deterministic pause tiers."""

import pytest

from backend.services.pauses import pause_tier, tier_to_ms

PREV = (0, 0, 50, 100)  # bottom at 100


@pytest.mark.unit
class TestPauseTier:
    def test_no_prev_near_top_is_normal(self):
        assert pause_tier(None, (0, 100, 10, 10), 1000, False) == "normal"

    def test_panel_change_far_down_is_long(self):
        assert pause_tier(PREV, (0, 300, 10, 10), 1000, True) == "long"

    def test_panel_change_threshold_edge_is_normal(self):
        assert pause_tier(PREV, (0, 250, 10, 10), 1000, True) == "normal"

    def test_same_panel_short_edge(self):
        assert pause_tier(PREV, (0, 130, 10, 10), 1000, False) == "short"  # gap 0.03

    def test_same_panel_normal(self):
        assert pause_tier(PREV, (0, 200, 10, 10), 1000, False) == "normal"  # gap 0.10

    def test_same_panel_long_edge(self):
        assert pause_tier(PREV, (0, 300, 10, 10), 1000, False) == "normal"  # gap 0.20 exactly
        assert pause_tier(PREV, (0, 301, 10, 10), 1000, False) == "long"

    def test_overlap_negative_gap_is_short(self):
        assert pause_tier(PREV, (0, 50, 10, 10), 1000, False) == "short"

    def test_missing_box_is_normal(self):
        assert pause_tier(PREV, None, 1000, False) == "normal"
        assert pause_tier(None, None, 1000, True) == "normal"

    def test_zero_height_does_not_crash(self):
        assert pause_tier(PREV, (0, 500, 10, 10), 0, False) == "long"


@pytest.mark.unit
class TestTierToMs:
    def test_multipliers(self):
        assert [tier_to_ms(t, 500) for t in ("short", "normal", "long")] == [250, 500, 1000]

    def test_unknown_falls_back_to_base(self):
        assert tier_to_ms("weird", 500) == 500
