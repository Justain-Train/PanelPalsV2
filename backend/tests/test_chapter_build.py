import asyncio
import gc
import json

import pytest

from backend.config import settings
from backend.services import chapter_build as cb
from backend.services.chapter_cache import ChapterCache

KEY = f"{7:064x}"
OWNER = "w1"


def L(**d):
    return (json.dumps(d, separators=(",", ":")) + "\n").encode()


def chunk(i=0):
    return L(type="chunk", i=i, audio_b64="x")


DONE = L(type="done", chunk_count=1)


@pytest.fixture
def cache(tmp_path):
    c = ChapterCache(str(tmp_path / "c"), max_bytes=10_000_000, ttl_days=30)
    cb._builds.clear()
    yield c
    cb._builds.clear()
    c.close()


def factory(*attempts):
    """Each attempt: list of lines, or an Exception raised at start / mid-stream (('raise', lines, exc))."""
    calls = {"n": 0}

    async def make():
        i = calls["n"]
        calls["n"] += 1
        spec = attempts[min(i, len(attempts) - 1)]

        async def gen():
            if isinstance(spec, Exception):
                raise spec
            for line in spec:
                yield line
        return gen()
    make.calls = calls
    return make


def claim(cache):
    assert cache.try_claim(KEY, OWNER)


def partial_gone(cache):
    return not cache.partial_path(KEY).exists()


@pytest.mark.unit
async def test_clean_build_promoted(cache):
    claim(cache)
    await cb.start_build(cache, KEY, OWNER, factory([chunk(), DONE]))
    assert cache.get(KEY) == [json.loads(chunk()), json.loads(DONE)]
    assert cache.claim_state(KEY) is None
    assert cb._builds == {} and cb.active_build(KEY) is None


@pytest.mark.unit
async def test_build_continues_without_task_reference(cache):
    claim(cache)
    gate = asyncio.Event()

    async def make():
        async def gen():
            yield chunk()
            await gate.wait()
            yield DONE
        return gen()

    cb.start_build(cache, KEY, OWNER, make)  # reference dropped
    gc.collect()
    await asyncio.sleep(0.05)
    assert cb.active_build(KEY) is not None
    gate.set()
    for _ in range(100):
        if cb.active_build(KEY) is None:
            break
        await asyncio.sleep(0.02)
    assert cache.get(KEY) is not None
    assert cache.claim_state(KEY) is None


@pytest.mark.unit
async def test_error_after_chunk_no_retry(cache):
    claim(cache)
    make = factory([chunk(), L(type="error", message="boom")])
    await cb.start_build(cache, KEY, OWNER, make)
    assert make.calls["n"] == 1
    assert cache.get(KEY) is None
    assert partial_gone(cache)
    assert cache.claim_state(KEY) is None


@pytest.mark.unit
async def test_exception_before_chunk_retries_and_reader_follows(cache):
    claim(cache)
    readers = []
    calls = {"n": 0}

    async def make():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("secret-detail")

        # attempt 2: a reader opened now must see attempt-2 content on the same file
        readers.append(open(cache.partial_path(KEY), "rb"))

        async def gen():
            yield chunk(2)
            yield DONE
        return gen()

    await cb.start_build(cache, KEY, OWNER, make)
    assert calls["n"] == 2
    got = [json.loads(x) for x in readers[0].read().splitlines()]
    readers[0].close()
    assert got == [json.loads(chunk(2)), json.loads(DONE)]
    assert cache.get(KEY) == got


@pytest.mark.unit
async def test_reader_opened_before_retry_sees_attempt2_lines(cache):
    claim(cache)
    readers = []
    calls = {"n": 0}

    async def make():
        calls["n"] += 1
        if calls["n"] == 1:
            # reader opens the partial during attempt 1
            raise_after = open(cache.partial_path(KEY), "rb")
            readers.append(raise_after)
            raise RuntimeError("x")

        async def gen():
            yield chunk(9)
            yield DONE
        return gen()

    await cb.start_build(cache, KEY, OWNER, make)
    data = readers[0].read()
    readers[0].close()
    assert [json.loads(x)["type"] for x in data.splitlines()] == ["chunk", "done"]
    assert json.loads(data.splitlines()[0])["i"] == 9


@pytest.mark.unit
async def test_both_attempts_fail_single_error_line(cache):
    claim(cache)
    seen = []
    orig = cache.append
    cache.append = lambda h, line: (seen.append(line), orig(h, line))[1]
    make = factory(RuntimeError("secret-detail"), RuntimeError("secret-detail"))
    await cb.start_build(cache, KEY, OWNER, make)
    assert make.calls["n"] == 2
    assert seen == [cb._ERROR_LINE]
    assert b"secret-detail" not in b"".join(seen)
    assert cache.get(KEY) is None and partial_gone(cache)
    assert cache.claim_state(KEY) is None


@pytest.mark.unit
async def test_missing_lines_not_promoted(cache):
    claim(cache)
    done = L(type="done", chunk_count=1, missing_lines=[3])
    await cb.start_build(cache, KEY, OWNER, factory([chunk(), done]))
    assert cache.get(KEY) is None
    assert partial_gone(cache)
    assert cache.claim_state(KEY) is None


@pytest.mark.unit
async def test_zero_chunk_done_not_promoted(cache):
    claim(cache)
    await cb.start_build(cache, KEY, OWNER, factory([L(type="done", chunk_count=0)]))
    assert cache.get(KEY) is None
    assert cache.claim_state(KEY) is None


@pytest.mark.unit
async def test_oserror_on_append_handled(cache):
    claim(cache)

    def boom(handle, line):
        raise OSError("disk full secret-path")
    cache.append = boom
    make = factory([chunk(), DONE])
    await cb.start_build(cache, KEY, OWNER, make)  # must not raise
    assert cache.get(KEY) is None
    assert partial_gone(cache)
    assert cache.claim_state(KEY) is None
    assert cb._builds == {}


@pytest.mark.unit
async def test_build_busy_at_cap(cache, monkeypatch):
    monkeypatch.setattr(settings, "CHAPTER_BUILD_MAX_CONCURRENT", 1)
    claim(cache)
    gate = asyncio.Event()

    async def make():
        async def gen():
            await gate.wait()
            yield chunk()
            yield DONE
        return gen()

    t = cb.start_build(cache, KEY, OWNER, make)
    k2 = f"{8:064x}"
    assert cache.try_claim(k2, OWNER)
    with pytest.raises(cb.BuildBusy):
        cb.start_build(cache, k2, OWNER, factory([chunk(), DONE]))
    gate.set()
    await t
    assert cache.get(KEY) is not None


@pytest.mark.unit
async def test_exception_text_never_written(cache):
    claim(cache)
    seen = []
    orig = cache.append
    cache.append = lambda h, line: (seen.append(line), orig(h, line))[1]

    async def make():
        async def gen():
            yield chunk()
            raise RuntimeError("secret-detail")
        return gen()

    await cb.start_build(cache, KEY, OWNER, make)
    blob = b"".join(seen)
    assert b"secret-detail" not in blob
    assert seen[-1] == cb._ERROR_LINE
    assert cache.get(KEY) is None


@pytest.mark.unit
async def test_heartbeat_called(cache, monkeypatch):
    monkeypatch.setattr(cb, "HEARTBEAT_SECONDS", 0.01)
    claim(cache)
    beats = []
    orig = cache.heartbeat
    cache.heartbeat = lambda k, o: (beats.append(k), orig(k, o))[1]

    async def make():
        async def gen():
            yield chunk()
            await asyncio.sleep(0.15)
            yield DONE
        return gen()

    await cb.start_build(cache, KEY, OWNER, make)
    assert beats and set(beats) == {KEY}


@pytest.mark.unit
class TestLostClaimAndClientCap:
    async def test_heartbeat_loss_cancels_build_no_promote(self, cache, monkeypatch):
        monkeypatch.setattr(cb, "HEARTBEAT_SECONDS", 0.01)
        assert cache.try_claim(KEY, OWNER)
        stopped = {"after": False}
        started = asyncio.Event()

        async def make():
            async def gen():
                yield chunk(0)
                started.set()
                await asyncio.sleep(5)
                stopped["after"] = True
                yield DONE
            return gen()

        task = cb.start_build(cache, KEY, OWNER, make)
        await started.wait()
        cache._db.execute("UPDATE claims SET owner = 'other' WHERE key = ?", (KEY,))
        cache._db.commit()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 2)
        assert task.cancelled()
        assert stopped["after"] is False
        assert cache.get(KEY) is None
        assert cache.claim_info(KEY)[0] == "other"  # new owner's claim untouched

    async def test_per_client_cap(self, cache, monkeypatch):
        monkeypatch.setattr(settings, "CHAPTER_BUILD_MAX_PER_CLIENT", 1)
        monkeypatch.setattr(settings, "CHAPTER_BUILD_MAX_CONCURRENT", 10)
        cb._build_clients.clear()
        k2, k3 = f"{8:064x}", f"{9:064x}"
        for k in (KEY, k2, k3):
            assert cache.try_claim(k, OWNER)

        async def slow():
            async def gen():
                await asyncio.sleep(5)
                yield DONE
            return gen()

        t1 = cb.start_build(cache, KEY, OWNER, slow, client="key:a")
        with pytest.raises(cb.ClientBusy):
            cb.start_build(cache, k2, OWNER, slow, client="key:a")
        t3 = cb.start_build(cache, k3, OWNER, slow, client="key:b")
        for t in (t1, t3):
            t.cancel()
        await asyncio.gather(t1, t3, return_exceptions=True)
        await asyncio.sleep(0)
        assert not cb._build_clients
