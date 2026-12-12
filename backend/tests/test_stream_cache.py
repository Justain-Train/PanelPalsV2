"""Chapter cache through POST /process/chapter/stream. All providers mocked; tmp CACHE_DIR."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest

from backend.config import settings
from backend.main import app
from backend.routers import process as proc
from backend.services import chapter_build as cb
from backend.services import tts
from backend.services.chapter_cache import reset_fingerprint
from backend.tests.test_stream_endpoint import _prepared, _events

URL = "/process/chapter/stream"


def _files(*payloads):
    return [("images", (f"p{i}.png", p, "image/png")) for i, p in enumerate(payloads)]


class Counters:
    def __init__(self):
        self.prep = 0
        self.tts = 0
        self.fail_n = 0
        self.delay = 0.0


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "STREAM_ENABLED", True)
    monkeypatch.setattr(settings, "STREAM_HEAD_IMAGES", 0)
    monkeypatch.setattr(settings, "STREAM_FIRST_CHUNK_LINES", 2)
    monkeypatch.setattr(settings, "STREAM_MAX_CHUNK_LINES", 2)
    monkeypatch.setattr(settings, "AUDIO_PAUSE_DURATION_MS", 0)
    monkeypatch.setattr(settings, "CACHE_ENABLED", True)
    monkeypatch.setattr(settings, "CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(proc, "_cache", None)
    monkeypatch.setattr(proc, "FOLLOW_POLL_SECONDS", 0.02)
    cb._builds.clear()
    reset_fingerprint()
    c = Counters()

    async def fake_read(chapter_id, images, timer):
        data = [await f.read() for f in images]
        return SimpleNamespace(chapter_id=chapter_id, image_bytes_list=data,
                               image_heights=[1] * len(data), ocr_results=[None] * len(data))

    async def fake_ocr(*a, **k):
        return None

    async def fake_prepare(ocr, timer):
        c.prep += 1
        if c.delay:
            await asyncio.sleep(c.delay)
        if c.prep <= c.fail_n:
            raise RuntimeError("boom")

        async def counted(texts, voice_id=None, limiter=None, **kw):
            c.tts += 1
            return [tts.TTSResult(text=t, audio_bytes=b"a", reading_order=i + 1, voice_id="v")
                    for i, t in enumerate(texts)]

        return _prepared(tts=counted)

    monkeypatch.setattr(proc, "_read_images", fake_read)
    monkeypatch.setattr(proc, "_ocr_range", fake_ocr)
    monkeypatch.setattr(proc, "_prepare_from_ocr", fake_prepare)
    yield c
    if proc._cache is not None:
        proc._cache.close()
    reset_fingerprint()


def _post(client, *payloads):
    return client.post(URL, data={"chapter_id": "c1"}, files=_files(*payloads))


@pytest.mark.integration
class TestStreamCache:
    def test_miss_stores_then_hit_replays_free(self, test_client, env):
        r1 = _post(test_client, b"\x89PNG-a", b"\x89PNG-b")
        assert r1.status_code == 200
        e1 = _events(r1)
        assert e1[-1]["type"] == "done" and "cached" not in e1[-1]
        assert env.prep == 1 and env.tts > 0
        tts_calls = env.tts

        r2 = _post(test_client, b"\x89PNG-a", b"\x89PNG-b")
        e2 = _events(r2)
        assert r2.headers["X-Chapter-ID"] == "c1"
        assert env.prep == 1 and env.tts == tts_calls
        assert e2[-1]["cached"] is True
        assert e2[:-1] == e1[:-1]
        assert {k: v for k, v in e2[-1].items() if k != "cached"} == e1[-1]

    def test_different_order_is_miss(self, test_client, env):
        _post(test_client, b"\x89PNG-a", b"\x89PNG-b")
        r = _post(test_client, b"\x89PNG-b", b"\x89PNG-a")
        assert env.prep == 2
        assert "cached" not in _events(r)[-1]

    def test_error_run_not_stored(self, test_client, env, monkeypatch):
        async def bad(texts, voice_id=None, limiter=None, **kw):
            return []
        monkeypatch.setattr(proc, "_prepare_from_ocr",
                            lambda ocr, timer: _async(_prepared(tts=bad)))
        r = _post(test_client, b"\x89PNG-a")
        assert _events(r)[-1]["type"] == "error"
        assert list(_cache_files()) == []

    def test_cache_off_writes_nothing(self, test_client, env, monkeypatch, tmp_path):
        monkeypatch.setattr(settings, "CACHE_ENABLED", False)
        monkeypatch.setattr(proc, "_prepare_chapter",
                            lambda cid, imgs, timer: _async(_prepared()))
        r = _post(test_client, b"\x89PNG-a")
        assert r.status_code == 200
        assert not (tmp_path / "cache").exists()

    async def test_disconnect_mid_stream_build_still_cached(self, env, monkeypatch):
        env.delay = 0.2

        class Req:
            async def is_disconnected(self):
                return True
        monkeypatch.setattr(proc, "_validate_chapter_request", lambda c, i: MagicMock())
        f = SimpleNamespace(read=_async_read(b"\x89PNG-a"), filename="p.png")
        resp = await proc.process_chapter_stream(Req(), "c1", [f], None)
        body = [x async for x in resp.body_iterator]
        assert not any(b'"type":"done"' in b for b in body)  # follower left early
        await _settle()
        key = proc._compute_cache_key([b"\x89PNG-a"])
        evs = proc._chapter_cache().get(key)
        assert evs is not None and evs[-1]["type"] == "done"
        assert env.prep == 1
        assert _claim_state(b"\x89PNG-a") is None

    async def test_concurrent_same_key_runs_once(self, env):
        env.delay = 0.3
        async with _client() as c:
            rs = await asyncio.gather(
                c.post(URL, data={"chapter_id": "c1"}, files=_files(b"\x89PNG-a")),
                c.post(URL, data={"chapter_id": "c1"}, files=_files(b"\x89PNG-a")),
            )
        await _settle()
        assert env.prep == 1
        assert rs[0].content == rs[1].content
        evs = _events(rs[0])
        assert evs[-1]["type"] == "done" and "cached" not in evs[-1]
        assert _claim_state(b"\x89PNG-a") is None

    async def test_failed_build_errors_followers_then_rebuilds(self, env):
        env.delay = 0.2
        env.fail_n = 2  # both attempts fail
        async with _client() as c:
            rs = await asyncio.gather(
                c.post(URL, data={"chapter_id": "c1"}, files=_files(b"\x89PNG-a")),
                c.post(URL, data={"chapter_id": "c1"}, files=_files(b"\x89PNG-a")),
            )
            await _settle()
            for r in rs:
                assert _events(r)[-1] == {"type": "error", "message": "Processing failed"}
            assert env.prep == 2  # shared build, bounded to one retry
            assert _claim_state(b"\x89PNG-a") is None
            assert list(_cache_files()) == []
            env.delay = 0
            r3 = await c.post(URL, data={"chapter_id": "c1"}, files=_files(b"\x89PNG-a"))
            await _settle()
        assert env.prep == 3
        assert _events(r3)[-1]["type"] == "done"
        assert len(list(_cache_files())) == 1

    async def test_first_attempt_fails_retry_succeeds(self, env):
        env.fail_n = 1
        async with _client() as c:
            r = await c.post(URL, data={"chapter_id": "c1"}, files=_files(b"\x89PNG-a"))
            await _settle()
        assert env.prep == 2
        assert _events(r)[-1]["type"] == "done"
        assert len(list(_cache_files())) == 1

    async def test_build_busy_503_retry_after(self, env, monkeypatch):
        def busy(*a, **k):
            raise proc.BuildBusy()
        monkeypatch.setattr(proc, "start_build", busy)
        async with _client() as c:
            r = await c.post(URL, data={"chapter_id": "c1"}, files=_files(b"\x89PNG-a"))
        assert r.status_code == 503
        assert r.headers["Retry-After"] == "5"
        assert env.prep == 0
        assert _claim_state(b"\x89PNG-a") is None  # claim released so next request can build

    async def test_prep_4xx_error_event_not_retryable(self, env, monkeypatch):
        from fastapi import HTTPException
        calls = []

        async def bad(ocr, timer):
            calls.append(1)
            await asyncio.sleep(0.2)  # let the follower attach before the build ends
            raise HTTPException(status_code=422, detail="no text")
        monkeypatch.setattr(proc, "_prepare_from_ocr", bad)
        async with _client() as c:
            r = await c.post(URL, data={"chapter_id": "c1"}, files=_files(b"\x89PNG-a"))
            await _settle()
        last = _events(r)[-1]
        assert last["type"] == "error" and last["retryable"] is False
        assert len(calls) == 1
        assert list(_cache_files()) == []
        assert _claim_state(b"\x89PNG-a") is None

    def test_tts_constants_unchanged(self):
        assert tts.TTS_MODEL_ID == "eleven_v4_turbo"
        assert tts.TTS_VOICE_SETTINGS == {"stability": 0.5, "similarity_boost": 0.75}
        assert tts.TTS_OUTPUT_FORMAT == "mp3_44100_128"
        assert "output_format=mp3_44100_128" in tts.ELEVENLABS_TTS_URL

    def test_fingerprint_covers_tts(self, monkeypatch):
        reset_fingerprint()
        from backend.services.chapter_cache import pipeline_fingerprint
        a = pipeline_fingerprint()
        monkeypatch.setattr(tts, "TTS_MODEL_ID", "other")
        reset_fingerprint()
        assert pipeline_fingerprint() != a
        reset_fingerprint()


def _client():
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


async def _async(v):
    return v


def _async_read(data):
    async def read(*a):
        return data
    return read


def _cache_files():
    import pathlib
    d = pathlib.Path(settings.CACHE_DIR)
    return [p for p in d.glob("*.ndjson")] if d.exists() else []


@pytest.mark.integration
class TestStreamCacheHardening:
    async def test_missing_lines_run_not_stored(self, env, monkeypatch):
        async def partial(texts, voice_id=None, limiter=None, **kw):
            await asyncio.sleep(0.2)  # let the follower attach before the build ends
            return [tts.TTSResult(text=texts[0], audio_bytes=b"a", reading_order=1, voice_id="v")]
        monkeypatch.setattr(proc, "_prepare_from_ocr",
                            lambda ocr, timer: _async(_prepared(tts=partial)))
        async with _client() as c:
            r = await c.post(URL, data={"chapter_id": "c1"}, files=_files(b"\x89PNG-a"))
            await _settle()
        last = _events(r)[-1]
        assert last["type"] == "done" and last["missing_lines"]
        assert list(_cache_files()) == []
        assert _claim_state(b"\x89PNG-a") is None

    async def test_stale_claim_taken_over(self, env):
        key = proc._compute_cache_key([b"\x89PNG-a"])
        cache = proc._chapter_cache()
        assert cache.try_claim(key, "dead")
        _age_claim(cache, key, 100)
        async with _client() as c:
            r = await asyncio.wait_for(
                c.post(URL, data={"chapter_id": "c1"}, files=_files(b"\x89PNG-a")), 10)
            await _settle()
        assert r.status_code == 200 and env.prep == 1
        assert _events(r)[-1]["type"] == "done"
        assert _claim_state(b"\x89PNG-a") is None
        assert cache.get(key) is not None


async def _settle():
    """Wait for detached builds (promote + claim release happen after the last line)."""
    tasks = list(cb._builds.values())
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


def _claim_state(payload):
    return proc._chapter_cache().claim_state(proc._compute_cache_key([payload]))


def _age_claim(cache, key, seconds):
    import time as _t
    cache._db.execute("UPDATE claims SET heartbeat_at = ? WHERE key = ?", (_t.time() - seconds, key))
    cache._db.commit()


@pytest.mark.integration
class TestHardening:
    async def test_client_busy_429_retry_after_and_client_passed(self, env, monkeypatch):
        seen = {}

        def busy(*a, **k):
            seen.update(k)
            raise proc.ClientBusy()
        monkeypatch.setattr(proc, "start_build", busy)
        async with _client() as c:
            r = await c.post(URL, data={"chapter_id": "c1"}, files=_files(b"\x89PNG-a"))
        assert r.status_code == 429
        assert r.headers["Retry-After"] == "5"
        assert _claim_state(b"\x89PNG-a") is None
        assert seen["client"] is None or seen["client"].startswith(("key:", "ip:"))

    async def test_follower_cap_503(self, env, monkeypatch):
        monkeypatch.setattr(proc, "_followers", proc.FOLLOW_MAX_CONCURRENT)
        with pytest.raises(proc.HTTPException) as ei:
            proc._follow_response("c1", proc._chapter_cache(), "0" * 64, None)
        assert ei.value.status_code == 503
        assert ei.value.headers["Retry-After"] == "5"

    async def test_follow_owner_change_drains_then_errors(self, env, monkeypatch):
        cache = proc._chapter_cache()
        key = "a" * 64
        assert cache.try_claim(key, "o1")
        h = cache.open_partial(key, "o1")
        h.write(b'{"type":"chunk","i":0}\n')
        h.flush()
        before = proc._followers
        gen = proc._follow(cache, key, None)
        first = await gen.__anext__()
        assert first.startswith(b'{"type":"chunk"')
        cache._db.execute("UPDATE claims SET owner = 'o2' WHERE key = ?", (key,))
        cache._db.commit()
        h.write(b'{"type":"chunk","i":1}\n')
        h.flush()
        rest = [x async for x in gen]
        h.close()
        assert rest[0].startswith(b'{"type":"chunk","i":1')  # drained before error
        assert b'"type":"error"' in rest[-1]
        assert proc._followers == before
