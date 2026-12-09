"""Client disconnect during stream prep cancels paid work. All providers mocked."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException
from fastapi.responses import StreamingResponse

from backend.config import settings
from backend.routers import process as proc


def _images(n):
    return [SimpleNamespace(filename=f"p{i}.png") for i in range(n)]


class _Req:
    def __init__(self, disconnect_after):
        self.calls = 0
        self.after = disconnect_after

    async def is_disconnected(self):
        self.calls += 1
        return self.after is not None and self.calls > self.after


@pytest.fixture
def prep(monkeypatch):
    monkeypatch.setattr(settings, "STREAM_ENABLED", True)
    monkeypatch.setattr(settings, "STREAM_HEAD_IMAGES", 1)
    monkeypatch.setattr(proc, "_validate_chapter_request", lambda c, i: MagicMock())
    monkeypatch.setattr(proc, "_read_images", AsyncMock(return_value=SimpleNamespace(image_bytes_list=[b""] * 4)))
    monkeypatch.setattr(proc, "llm_available", lambda: True)
    monkeypatch.setattr(proc, "_head_tail_budgets", lambda *a: (MagicMock(), MagicMock()))
    s = SimpleNamespace(cancelled=False, stream=MagicMock(), llm=AsyncMock())
    monkeypatch.setattr(proc, "_stream_events", s.stream)
    return s


async def _call(req):
    return await proc.process_chapter_stream(req, "c1", _images(4), None)


async def test_disconnect_during_head_ocr_skips_llm(prep, monkeypatch):
    async def slow_ocr(*a, **k):
        await asyncio.sleep(5)
    monkeypatch.setattr(proc, "_ocr_range", slow_ocr)
    monkeypatch.setattr(proc, "_prepare_head", prep.llm)
    resp = await _call(_Req(disconnect_after=1))
    assert not isinstance(resp, StreamingResponse)
    prep.llm.assert_not_called()
    prep.stream.assert_not_called()


async def test_disconnect_during_head_llm_cancels(prep, monkeypatch):
    monkeypatch.setattr(proc, "_ocr_range", AsyncMock())

    async def slow_head(*a, **k):
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            prep.cancelled = True
            raise
    monkeypatch.setattr(proc, "_prepare_head", slow_head)
    resp = await _call(_Req(disconnect_after=1))
    assert prep.cancelled
    assert not isinstance(resp, StreamingResponse)
    prep.stream.assert_not_called()


async def test_no_disconnect_unchanged(prep, monkeypatch):
    monkeypatch.setattr(proc, "_ocr_range", AsyncMock())
    monkeypatch.setattr(proc, "_prepare_head", AsyncMock(return_value=MagicMock()))
    resp = await _call(_Req(disconnect_after=None))
    assert isinstance(resp, StreamingResponse)
    prep.stream.assert_called_once()


async def test_non_split_disconnect(prep, monkeypatch):
    monkeypatch.setattr(settings, "STREAM_HEAD_IMAGES", 0)

    async def slow(*a, **k):
        await asyncio.sleep(5)
    monkeypatch.setattr(proc, "_prepare_chapter", slow)
    resp = await _call(_Req(disconnect_after=1))
    assert not isinstance(resp, StreamingResponse)


async def test_prep_http_exception_preserved(prep, monkeypatch):
    monkeypatch.setattr(settings, "STREAM_HEAD_IMAGES", 0)
    monkeypatch.setattr(proc, "_prepare_chapter",
                        AsyncMock(side_effect=HTTPException(status_code=422, detail="x")))
    with pytest.raises(HTTPException) as ei:
        await _call(_Req(disconnect_after=None))
    assert ei.value.status_code == 422


# --- _follow: tailing a build's .partial file -----------------------------------------

import json  # noqa: E402
import time  # noqa: E402

from backend.services import chapter_build as cb  # noqa: E402
from backend.services.chapter_cache import ChapterCache  # noqa: E402

KEY = f"{9:064x}"


def _line(**d):
    return (json.dumps(d, separators=(",", ":")) + "\n").encode()


@pytest.fixture
def fcache(tmp_path, monkeypatch):
    monkeypatch.setattr(proc, "FOLLOW_POLL_SECONDS", 0.01)
    cb._builds.clear()
    c = ChapterCache(str(tmp_path / "c"), max_bytes=10_000_000, ttl_days=30)
    yield c
    cb._builds.clear()
    c.close()


async def _collect(gen):
    return [x async for x in gen]


def _age(cache, seconds):
    cache._db.execute("UPDATE claims SET heartbeat_at = ? WHERE key = ?", (time.time() - seconds, KEY))
    cache._db.commit()


async def test_follow_buffers_partial_line(fcache):
    assert fcache.try_claim(KEY, "o")
    h = fcache.open_partial(KEY, "o")
    c0 = _line(type="chunk", i=0)
    done = _line(type="done", chunk_count=1)
    fcache.append(h, c0)
    h.write(done[:10])
    h.flush()
    got = []

    async def run():
        async for x in proc._follow(fcache, KEY, None):
            got.append(x)

    t = asyncio.ensure_future(run())
    await asyncio.sleep(0.1)
    assert got == [c0]  # half a line is never emitted
    h.write(done[10:])
    h.flush()
    await asyncio.wait_for(t, 5)
    assert got == [c0, done]
    h.close()


async def test_follow_promoted_before_open_replays_cache(fcache):
    assert fcache.try_claim(KEY, "o")
    evs = [{"type": "chunk", "i": 0}, {"type": "done", "chunk_count": 1}]
    assert fcache.put(KEY, evs, "o")
    out = await asyncio.wait_for(_collect(proc._follow(fcache, KEY, None)), 5)
    assert [json.loads(x) for x in out] == evs


async def test_follow_stale_claim_drains_then_errors(fcache):
    assert fcache.try_claim(KEY, "dead")
    h = fcache.open_partial(KEY, "dead")
    c0 = _line(type="chunk", i=0)
    fcache.append(h, c0)
    _age(fcache, 100)
    out = await asyncio.wait_for(_collect(proc._follow(fcache, KEY, None)), 5)
    h.close()
    assert out[0] == c0
    assert json.loads(out[-1]) == {"type": "error", "message": "Processing failed"}
    assert len(out) == 2


async def test_follow_stale_claim_no_file_errors(fcache):
    assert fcache.try_claim(KEY, "dead")
    _age(fcache, 100)
    out = await asyncio.wait_for(_collect(proc._follow(fcache, KEY, None)), 5)
    assert [json.loads(x)["type"] for x in out] == ["error"]


async def test_follower_disconnect_does_not_cancel_build(fcache):
    assert fcache.try_claim(KEY, "o")
    gate = asyncio.Event()

    async def make():
        async def gen():
            yield _line(type="chunk", i=0, audio_b64="x")
            await gate.wait()
            yield _line(type="done", chunk_count=1)
        return gen()

    task = cb.start_build(fcache, KEY, "o", make)
    out = await asyncio.wait_for(_collect(proc._follow(fcache, KEY, _Req(disconnect_after=1))), 5)
    assert [json.loads(x)["type"] for x in out] == ["chunk"]  # follower left
    assert not task.done() and not task.cancelled()
    gate.set()
    await asyncio.wait_for(task, 5)
    evs = fcache.get(KEY)
    assert evs is not None and evs[-1]["type"] == "done"
    assert fcache.claim_state(KEY) is None
