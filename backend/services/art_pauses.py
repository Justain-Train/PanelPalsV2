"""Silence for long stretches of art between two spoken lines.

The extension scrolls through the skipped art while the silence plays, so the
pause is proportional to how much art lies between the lines.
"""
from typing import Optional, Sequence, Tuple

from backend.config import settings


def _edge(box, name: str) -> Optional[float]:
    value = getattr(box, name, None) if box is not None else None
    return value if isinstance(value, (int, float)) else None


def art_gap_px(prev: Optional[Tuple[int, object]], cur: Optional[Tuple[int, object]],
               heights: Sequence[int]) -> float:
    """Vertical pixels of art between line A (prev) and line B (cur).

    Each line is (image_index, bbox). Across images: the rest of A's image below
    A's bottom + the full heights of images in between + B's top. Same image:
    B.top - A.bottom (never negative). A missing bbox or index gives 0.
    """
    if prev is None or cur is None:
        return 0.0
    (ia, box_a), (ib, box_b) = prev, cur
    bottom, top = _edge(box_a, "bottom"), _edge(box_b, "top")
    if bottom is None or top is None:
        return 0.0
    if ia == ib:
        return max(0.0, top - bottom)
    if not (0 <= ia < ib < len(heights)):
        return 0.0
    below = max(0.0, heights[ia] - bottom)
    between = sum(heights[ia + 1:ib])
    return below + between + max(0.0, top)


def art_screens(gap_px: float, width_px: int) -> float:
    """Gap in "screens". A screen is approximated as the image width times
    ART_PAUSE_SCREEN_ASPECT (a typical viewport height-to-width ratio), since the
    real viewport size is unknown to the server."""
    if gap_px <= 0 or not width_px or width_px <= 0:
        return 0.0
    return gap_px / (width_px * settings.ART_PAUSE_SCREEN_ASPECT)


def art_pause_ms(prev, cur, heights: Sequence[int], widths: Sequence[int]) -> int:
    """Silence (ms) for the art between prev and cur; 0 when disabled or below the minimum."""
    if not settings.ART_PAUSES_ENABLED or cur is None:
        return 0
    ib = cur[0]
    if not (0 <= ib < len(widths)):
        return 0
    screens = art_screens(art_gap_px(prev, cur, heights), widths[ib])
    if screens <= 0 or screens < settings.ART_PAUSE_MIN_SCREENS:
        return 0
    return int(min(settings.ART_PAUSE_MAX_SECONDS, screens * settings.ART_PAUSE_SECONDS_PER_SCREEN) * 1000)
