"""Chunk planning for streamed chapter audio."""
import logging
from itertools import groupby
from typing import Any, List

logger = logging.getLogger(__name__)


def plan_chunks(lines: List[Any], first_max: int, max_lines: int) -> List[List[int]]:
    """
    Group line indices into chunks, splitting only at image_index boundaries.

    Consecutive lines sharing an image_index form a panel. The first chunk
    holds whole panels up to `first_max` lines (a single larger panel becomes
    the first chunk whole). The cap ramps for chunk k as
    min(max_lines, first_max * 2**k), e.g. 3, 6, 12, 20, 20, ... so each chunk
    is synthesized while the previous one plays. A panel larger than the cap
    is its own chunk.

    Args:
        lines: Objects with an `image_index` attribute, in reading order
        first_max: Max lines in the first chunk
        max_lines: Ceiling for the ramped chunk cap

    Returns:
        List of chunks, each a list of indices into `lines`
    """
    first_max = max(1, int(first_max))
    max_lines = max(1, int(max_lines))

    panels = [
        [i for i, _ in group]
        for _, group in groupby(enumerate(lines), key=lambda p: p[1].image_index)
    ]

    chunks: List[List[int]] = []
    current: List[int] = []

    def cap() -> int:
        return min(max_lines, first_max * (2 ** min(len(chunks), 30)))

    for panel in panels:
        limit = cap()
        if current and len(current) + len(panel) > limit:
            chunks.append(current)
            current = []
            limit = cap()
        current = current + panel
        if len(current) >= limit:
            chunks.append(current)
            current = []
    if current:
        chunks.append(current)
    return chunks
