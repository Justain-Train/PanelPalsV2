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
    the first chunk whole); later chunks hold whole panels up to `max_lines`
    (a panel larger than that is its own chunk).

    Args:
        lines: Objects with an `image_index` attribute, in reading order
        first_max: Max lines in the first chunk
        max_lines: Max lines in every later chunk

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
    for panel in panels:
        limit = first_max if not chunks else max_lines
        if current and len(current) + len(panel) > limit:
            chunks.append(current)
            current = []
            limit = max_lines
        current = current + panel
        if len(current) >= limit:
            chunks.append(current)
            current = []
    if current:
        chunks.append(current)
    return chunks
