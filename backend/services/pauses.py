"""
Deterministic pause tiers for dynamic per-bubble pauses.

Pure helpers (no I/O). Boxes are (left, top, width, height) or None.
"""

from typing import Optional, Tuple

Box = Tuple[float, float, float, float]

PAUSE_TIERS = ("short", "normal", "long")

# Multipliers applied to AUDIO_PAUSE_DURATION_MS
TIER_MULTIPLIERS = {"short": 0.5, "normal": 1.0, "long": 2.0}

# Gap thresholds as a fraction of panel height
SAME_PANEL_SHORT_MAX = 0.03
SAME_PANEL_LONG_MIN = 0.20
PANEL_CHANGE_LONG_MIN = 0.25


def pause_tier(
    prev_box: Optional[Box],
    box: Optional[Box],
    panel_h: float,
    panel_changed: bool,
) -> str:
    """Pick a pause tier for the gap before `box`."""
    h = max(1, panel_h)

    if panel_changed or prev_box is None:
        # First bubble of a panel: text far down the panel follows a beat of art
        if box is not None and box[1] / h > PANEL_CHANGE_LONG_MIN:
            return "long"
        return "normal"

    if box is None:
        return "normal"

    gap = max(0.0, box[1] - (prev_box[1] + prev_box[3])) / h
    if gap <= SAME_PANEL_SHORT_MAX:
        return "short"
    if gap > SAME_PANEL_LONG_MIN:
        return "long"
    return "normal"


def tier_to_ms(tier: str, base_ms: int) -> int:
    """Convert a tier to milliseconds; unknown tier falls back to base_ms."""
    mult = TIER_MULTIPLIERS.get(tier)
    if mult is None:
        return base_ms
    return int(round(base_ms * mult))
