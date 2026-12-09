"""plan_chunks: panel-aligned chunk planning. No network."""
from types import SimpleNamespace

import pytest

from backend.services.streaming import plan_chunks


def _lines(panels):
    """panels: list of line counts per consecutive image_index."""
    return [SimpleNamespace(image_index=p) for p, n in enumerate(panels) for _ in range(n)]


def _panel_of(lines, i):
    return lines[i].image_index


@pytest.mark.unit
class TestPlanChunks:
    def test_empty(self):
        assert plan_chunks([], 3, 20) == []

    @pytest.mark.parametrize("panels", [[1, 1, 1, 1], [2, 3, 1, 4, 2], [5, 1], [30, 2, 1]])
    def test_covers_all_in_order_and_never_splits_panel(self, panels):
        lines = _lines(panels)
        chunks = plan_chunks(lines, 3, 6)
        flat = [i for c in chunks for i in c]
        assert flat == list(range(len(lines)))
        seen = set()
        for c in chunks:
            ps = {_panel_of(lines, i) for i in c}
            assert not (ps & seen)
            seen |= ps

    def test_size_limits(self):
        lines = _lines([2, 2, 2, 2, 2, 2, 2])
        chunks = plan_chunks(lines, 3, 5)
        assert len(chunks[0]) <= 3
        assert all(len(c) <= 5 for c in chunks[1:])

    def test_ramp_sequence_single_line_panels(self):
        chunks = plan_chunks(_lines([1] * 80), 3, 20)
        assert [len(c) for c in chunks] == [3, 6, 12, 20, 20, 19]

    def test_size_limits_follow_ramp(self):
        chunks = plan_chunks(_lines([1] * 30), 2, 5)
        assert [len(c) for c in chunks] == [2, 4, 5, 5, 5, 5, 4]

    def test_oversized_panel_stays_whole(self):
        lines = _lines([8, 1, 12])
        chunks = plan_chunks(lines, 3, 5)
        assert chunks[0] == list(range(8))
        assert any(len(c) == 12 for c in chunks)

    def test_first_max_one_single_line_panels(self):
        chunks = plan_chunks(_lines([1, 1, 1, 1]), 1, 2)
        assert chunks[0] == [0]
        assert [i for c in chunks for i in c] == [0, 1, 2, 3]
        assert all(len(c) <= 2 for c in chunks)

    def test_same_image_index_nonconsecutive_are_separate_panels(self):
        lines = [SimpleNamespace(image_index=i) for i in (0, 1, 0)]
        assert [i for c in plan_chunks(lines, 1, 1) for i in c] == [0, 1, 2]
