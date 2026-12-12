"""Streaming over several tail sections: lookahead, cancel, numbering, S=0 equivalence."""
import asyncio
import json

import pytest

from backend.config import settings
from backend.routers import process as proc
from backend.tests import test_sectioned_prepare as sp
from backend.tests.test_stream_split import _part, _req, _run_with, stream_cfg  # noqa: F401
from backend.tests.test_sectioned_prepare import cfg  # noqa: F401


def _lines(ev):
    return [ln["line_index"] for e in ev if e["type"] == "chunk" for ln in e["lines"]]


@pytest.mark.unit
class TestStreamSections:
    def test_lookahead_one_and_numbering(self, stream_cfg):
        started, finished = [], []
        gates = [asyncio.Event() for _ in range(3)]

        def make(i):
            async def f(prev):
                started.append(i)
                await gates[i].wait()
                finished.append(i)
                return _part(10 * (i + 1), 3)
            return f

        async def run():
            ev = []
            async for b in proc._stream_events(_req(), _part(0, 2), [make(0), make(1), make(2)], None):
                ev.append(json.loads(b))
                if ev[-1]["type"] == "chunk":
                    # at most the section after the one being voiced is in flight
                    assert max(started) <= len(finished) + 1
                    assert len(started) - len(finished) <= 1
                    for i, g in enumerate(gates):
                        if i in started:
                            g.set()
            return ev
        ev = asyncio.run(run())
        assert started == [0, 1, 2]
        assert _lines(ev) == list(range(1, 12))
        idx = [e["index"] for e in ev if e["type"] == "chunk"]
        assert idx == list(range(len(idx)))
        assert ev[-1]["type"] == "done" and ev[-1]["bubble_count"] == 11

    def test_disconnect_cancels_pending_section(self, stream_cfg):
        state = {}

        async def first(prev):
            return _part(5, 4)

        async def second(prev):
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                state["cancelled"] = True
                raise

        async def run():
            out = [b async for b in proc._stream_events(
                _req(disconnect_after=2), _part(0, 2), [first, second], None)]
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            return out
        asyncio.run(run())
        assert state.get("cancelled")

    def test_single_factory_still_works(self, stream_cfg):
        async def tail():
            return _part(2, 3)

        async def run():
            return [json.loads(b) async for b in proc._stream_events(_req(), _part(0, 4), tail, None)]
        assert _lines(asyncio.run(run())) == list(range(1, 8))

    @pytest.mark.parametrize("size", [3, 5])
    def test_sections_equal_single_tail(self, cfg, size, monkeypatch):
        async def stream(s):
            monkeypatch.setattr(settings, "STREAM_SECTION_IMAGES", s)
            ocr, t = sp._ocr(), proc.StageTimer()
            bh, bt = proc._head_tail_budgets(False, False, True)
            head = await proc._prepare_head(ocr, 2, bh, t)
            facs = proc._section_factories(ocr, 2, head, bt, proc.StageTimer())
            parts, prev = [], head
            for f in facs:
                prev = await f(prev)
                parts.append(prev)
            return len(facs), [l for p in [head] + parts for l in p.lines]

        async def go():
            return await stream(0), await stream(size)

        async def _noop_ocr(ocr, a, b, timer, lap="ocr"):
            return None

        monkeypatch.setattr(proc, "_ocr_range", _noop_ocr)
        (n0, l0), (n1, l1) = _run_with(sp._services(False), go)
        assert n0 == 1 and n1 > 1
        assert sp._sig(l0) == sp._sig(l1)



def test_section_size_floor_and_fingerprint():
    from backend.config import Settings, settings
    from backend.services import chapter_cache
    assert settings.model_validate({**settings.model_dump(), "STREAM_SECTION_IMAGES": 2}).STREAM_SECTION_IMAGES == 5
    assert settings.model_validate({**settings.model_dump(), "STREAM_SECTION_IMAGES": 0}).STREAM_SECTION_IMAGES == 0
    assert "STREAM_SECTION_IMAGES" in chapter_cache.FINGERPRINT_SETTINGS
