import threading
import time

import pytest

from backend.services import chapter_cache as cc
from backend.services.chapter_cache import ChapterCache, cache_key, image_digests


def _events(n=1, pad="x"):
    return [{"type": "chunk", "i": i, "audio_b64": pad} for i in range(n)] + [{"type": "done"}]


@pytest.fixture
def cache(tmp_path):
    c = ChapterCache(str(tmp_path / "c"), max_bytes=10_000_000, ttl_days=30)
    yield c
    c.close()


def K(n):
    return f"{n:064x}"


@pytest.fixture(autouse=True)
def _reset():
    cc.reset_fingerprint()
    yield
    cc.reset_fingerprint()


def test_key_stable_and_order_sensitive():
    d = image_digests([b"a", b"b"])
    assert cache_key(d, "fp") == cache_key(image_digests([b"a", b"b"]), "fp")
    assert cache_key(d, "fp") != cache_key(list(reversed(d)), "fp")
    assert cache_key(d, "fp") != cache_key(d, "fp2")


def test_fingerprint_changes_with_setting_and_prompt(monkeypatch):
    base = cc.pipeline_fingerprint()
    assert cc.pipeline_fingerprint() == base
    orig = cc.settings.AUDIO_PAUSE_DURATION_MS
    monkeypatch.setattr(cc.settings, "AUDIO_PAUSE_DURATION_MS", orig + 1)
    cc.reset_fingerprint()
    assert cc.pipeline_fingerprint() != base
    monkeypatch.setattr(cc.settings, "AUDIO_PAUSE_DURATION_MS", orig)
    cc.reset_fingerprint()
    assert cc.pipeline_fingerprint() == base
    from backend.services import llm_speakers
    monkeypatch.setattr(llm_speakers, "SYSTEM", llm_speakers.SYSTEM + " x")
    cc.reset_fingerprint()
    assert cc.pipeline_fingerprint() != base


def test_fingerprint_ignores_keys_and_secrets_not_whitelisted():
    assert not any("KEY" in n or "CREDENTIALS" in n for n in cc.FINGERPRINT_SETTINGS)


def test_fingerprint_unaffected_by_api_keys(monkeypatch):
    from pydantic import SecretStr
    base = cc.pipeline_fingerprint()
    monkeypatch.setattr(cc.settings, "API_KEYS", [SecretStr("zzz")])
    monkeypatch.setattr(cc.settings, "ELEVENLABS_API_KEY", SecretStr("other"))
    cc.reset_fingerprint()
    assert cc.pipeline_fingerprint() == base


def test_round_trip(cache):
    ev = _events(3)
    assert cache.put(K(1), ev) is True
    assert cache.get(K(1)) == ev
    assert cache.get(K(2)) is None


def test_non_done_rejected(cache):
    assert cache.put(K(1), [{"type": "chunk"}]) is False
    assert cache.put(K(1), []) is False
    assert cache.get(K(1)) is None


def test_bad_key_rejected(cache):
    assert cache.put("../evil", _events()) is False
    assert cache.get("../evil") is None


def test_ttl_expiry(tmp_path):
    c = ChapterCache(str(tmp_path), max_bytes=10_000_000, ttl_days=1)
    c.put(K(1), _events())
    c._db.execute("UPDATE entries SET created_at = ?", (time.time() - 2 * 86400,))
    assert c.get(K(1)) is None
    assert not (tmp_path / f"{K(1)}.ndjson").exists()
    c.close()


def test_lru_eviction(tmp_path):
    ev = _events(1, pad="y" * 1000)
    c = ChapterCache(str(tmp_path), max_bytes=2500, ttl_days=30)
    c.put(K(1), ev)
    c.put(K(2), ev)
    assert c.get(K(1)) is not None  # K(2) is now least recently used
    c.put(K(3), ev)
    assert c.get(K(2)) is None
    assert c.get(K(1)) is not None and c.get(K(3)) is not None
    c.close()


def test_corrupted_file_is_miss(cache):
    cache.put(K(1), _events())
    (cache.dir / f"{K(1)}.ndjson").write_text("{not json")
    assert cache.get(K(1)) is None
    assert not (cache.dir / f"{K(1)}.ndjson").exists()
    assert cache.get(K(1)) is None


def test_missing_file_is_miss(cache):
    cache.put(K(1), _events())
    (cache.dir / f"{K(1)}.ndjson").unlink()
    assert cache.get(K(1)) is None


def test_concurrent_puts(cache):
    def work(i):
        cache.put(K(i), _events(2, pad=str(i)))

    ts = [threading.Thread(target=work, args=(i % 5,)) for i in range(20)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    for i in range(5):
        got = cache.get(K(i))
        assert got is not None and got[-1] == {"type": "done"}
    assert not list(cache.dir.glob("*.tmp"))


@pytest.mark.parametrize("name", [
    "OCR_MAX_WORDS_PER_IMAGE", "LLM_MAX_CALLS_PER_REQUEST", "LLM_MAX_SPEAKER_CALLS_PER_REQUEST",
])
def test_fingerprint_changes_with_new_settings(monkeypatch, name):
    base = cc.pipeline_fingerprint()
    monkeypatch.setattr(cc.settings, name, getattr(cc.settings, name) + 1)
    cc.reset_fingerprint()
    assert cc.pipeline_fingerprint() != base


def test_fingerprint_changes_with_llm_availability(monkeypatch):
    from backend.services import llm_client
    monkeypatch.setattr(llm_client, "llm_available", lambda: True)
    on = cc.pipeline_fingerprint()
    monkeypatch.setattr(llm_client, "llm_available", lambda: False)
    assert cc.pipeline_fingerprint() != on


def test_fingerprint_changes_with_ocr_fingerprint(monkeypatch):
    from backend.services import ocr_cache
    base = cc.pipeline_fingerprint()
    monkeypatch.setattr(ocr_cache, "ocr_fingerprint", lambda: "different")
    assert cc.pipeline_fingerprint() != base


def test_wal_mode_active(cache):
    assert cache._db.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    assert cache._db.execute("PRAGMA busy_timeout").fetchone()[0] == 5000


def test_two_instances_same_dir_concurrent(tmp_path):
    d = str(tmp_path / "shared")
    a = ChapterCache(d, max_bytes=10_000_000, ttl_days=30)
    b = ChapterCache(d, max_bytes=10_000_000, ttl_days=30)
    errors = []

    def work(c, base):
        try:
            for i in range(15):
                c.put(K(base + i), _events(1, pad=str(i)))
                c.get(K(base + i))
                c.get(K(i))
        except Exception as e:  # pragma: no cover
            errors.append(e)

    ts = [threading.Thread(target=work, args=(c, o)) for c, o in ((a, 0), (b, 100))]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert errors == []
    assert a.get(K(100)) is not None and b.get(K(0)) is not None
    a.close()
    b.close()


# ---- cross-worker DB claims -------------------------------------------------

def _age(c, key, seconds):
    c._db.execute("UPDATE claims SET heartbeat_at = ? WHERE key = ?", (time.time() - seconds, key))
    c._db.commit()


@pytest.mark.unit
def test_try_claim_race_two_instances_one_winner(tmp_path):
    d = str(tmp_path / "shared")
    a = ChapterCache(d, 10_000_000, 30)
    b = ChapterCache(d, 10_000_000, 30)
    try:
        for n in range(20):
            res, barrier = [], threading.Barrier(2)

            def go(c, name):
                barrier.wait()
                res.append(c.try_claim(K(n), name))
            ts = [threading.Thread(target=go, args=(a, "a")), threading.Thread(target=go, args=(b, "b"))]
            [t.start() for t in ts]
            [t.join() for t in ts]
            assert sorted(res) == [False, True]
    finally:
        a.close()
        b.close()


@pytest.mark.unit
def test_claim_state_and_bad_key(cache):
    assert cache.claim_state(K(1)) is None
    assert cache.try_claim(K(1), "o") is True
    st = cache.claim_state(K(1))
    assert st[0] == "building" and 0 <= st[1] < 5
    assert cache.try_claim("nothex", "o") is False
    assert cache.claim_state("nothex") is None


@pytest.mark.unit
def test_release_by_non_owner_is_noop(cache):
    cache.try_claim(K(1), "owner")
    cache.release_claim(K(1), "intruder")
    assert cache.claim_state(K(1)) is not None
    cache.release_claim(K(1), "owner")
    assert cache.claim_state(K(1)) is None
    assert cache.try_claim(K(1), "next") is True


@pytest.mark.unit
def test_put_with_owner_clears_claim(cache):
    cache.try_claim(K(1), "owner")
    assert cache.put(K(1), _events(), "owner")
    assert cache.claim_state(K(1)) is None
    assert cache.get(K(1)) is not None


@pytest.mark.unit
def test_put_by_non_owner_keeps_claim(cache):
    cache.try_claim(K(1), "owner")
    assert cache.put(K(1), _events(), "someone-else")
    assert cache.claim_state(K(1)) is not None


@pytest.mark.unit
def test_failed_put_keeps_claim(cache):
    cache.try_claim(K(1), "owner")
    assert cache.put(K(1), [{"type": "chunk"}], "owner") is False  # no done event
    assert cache.claim_state(K(1)) is not None


@pytest.mark.unit
def test_heartbeat_refreshes_and_requires_owner(cache):
    cache.try_claim(K(1), "owner")
    _age(cache, K(1), 20)
    assert cache.claim_state(K(1))[1] >= 19
    assert cache.heartbeat(K(1), "intruder") is False
    assert cache.claim_state(K(1))[1] >= 19
    assert cache.heartbeat(K(1), "owner") is True
    assert cache.claim_state(K(1))[1] < 2
    assert cache.heartbeat(K(2), "owner") is False


@pytest.mark.unit
def test_take_over_fresh_claim_refused(cache):
    cache.try_claim(K(1), "owner")
    assert cache.take_over_stale(K(1), "thief", 30) is False
    assert cache.heartbeat(K(1), "owner") is True


@pytest.mark.unit
def test_take_over_stale_exclusive_between_racers(tmp_path):
    d = str(tmp_path / "shared")
    a = ChapterCache(d, 10_000_000, 30)
    b = ChapterCache(d, 10_000_000, 30)
    try:
        for n in range(10):
            a.try_claim(K(n), "dead")
            _age(a, K(n), 100)
            res, barrier = [], threading.Barrier(2)

            def go(c, name):
                barrier.wait()
                res.append(c.take_over_stale(K(n), name, 30))
            ts = [threading.Thread(target=go, args=(a, "a")), threading.Thread(target=go, args=(b, "b"))]
            [t.start() for t in ts]
            [t.join() for t in ts]
            assert sorted(res) == [False, True]
            assert a.heartbeat(K(n), "dead") is False
    finally:
        a.close()
        b.close()


@pytest.mark.unit
def test_take_over_missing_claim_false(cache):
    assert cache.take_over_stale(K(9), "x", 30) is False


# ---- partial-file API (live background builds) ----

def _line(i):
    return b'{"type":"chunk","i":%d}' % i


@pytest.mark.unit
def test_open_partial_requires_owner(cache):
    assert cache.open_partial(K(1), "a") is None  # no claim
    assert cache.try_claim(K(1), "a")
    assert cache.open_partial(K(1), "b") is None  # wrong owner
    assert cache.open_partial("bad", "a") is None  # invalid key
    h = cache.open_partial(K(1), "a")
    assert h is not None
    h.close()


@pytest.mark.unit
def test_append_promote_get_clears_claim(cache):
    assert cache.try_claim(K(1), "a")
    h = cache.open_partial(K(1), "a")
    cache.append(h, _line(0))
    # flushed: a tailing reader sees the line before promote
    assert cache.partial_path(K(1)).read_bytes() == _line(0) + b"\n"
    cache.append(h, b'{"type":"done"}\n')
    h.close()
    assert cache.promote(K(1), "a") is True
    assert cache.get(K(1)) == [{"type": "chunk", "i": 0}, {"type": "done"}]
    assert cache.claim_state(K(1)) is None
    assert not cache.partial_path(K(1)).exists()


@pytest.mark.unit
def test_promote_empty_false_and_cleans_up(cache):
    cache.try_claim(K(1), "a")
    cache.open_partial(K(1), "a").close()
    assert cache.promote(K(1), "a") is False
    assert not cache.partial_path(K(1)).exists()
    assert cache.claim_state(K(1)) is None
    assert cache.get(K(1)) is None


@pytest.mark.unit
def test_promote_missing_partial_false(cache):
    cache.try_claim(K(1), "a")
    assert cache.promote(K(1), "a") is False
    assert cache.promote("bad", "a") is False


@pytest.mark.unit
def test_discard_partial_removes_file_and_claim(cache):
    cache.try_claim(K(1), "a")
    h = cache.open_partial(K(1), "a")
    cache.append(h, _line(0))
    h.close()
    cache.discard_partial(K(1), "a")
    assert not cache.partial_path(K(1)).exists()
    assert cache.claim_state(K(1)) is None


@pytest.mark.unit
def test_takeover_reader_keeps_old_bytes(cache):
    cache.try_claim(K(1), "a")
    h = cache.open_partial(K(1), "a")
    cache.append(h, _line(0))
    reader = open(cache.partial_path(K(1)), "rb")
    assert cache.take_over_stale(K(1), "b", -1)  # force stale
    h2 = cache.open_partial(K(1), "b")
    cache.append(h2, _line(9))
    assert reader.read() == _line(0) + b"\n"  # old inode intact
    assert cache.partial_path(K(1)).read_bytes() == _line(9) + b"\n"
    reader.close(); h.close(); h2.close()


@pytest.mark.unit
def test_evict_skips_claimed_key(tmp_path):
    c = ChapterCache(str(tmp_path / "e"), max_bytes=400, ttl_days=30)
    try:
        assert c.put(K(1), _events(1, "a" * 100))
        c.try_claim(K(1), "a")  # claimed (e.g. rebuild in progress)
        assert c.put(K(2), _events(1, "b" * 100))
        assert c.put(K(3), _events(1, "c" * 100))
        assert c.put(K(4), _events(1, "d" * 100))
        assert c.get(K(1)) is not None  # oldest, but protected
        assert c.get(K(2)) is None  # unclaimed older entry evicted instead
    finally:
        c.close()


@pytest.mark.unit
def test_init_sweep_partials(tmp_path):
    d = tmp_path / "s"
    c = ChapterCache(str(d), max_bytes=10_000_000, ttl_days=30)
    c.try_claim(K(1), "a")  # live
    c.try_claim(K(2), "a")  # stale
    c._db.execute("UPDATE claims SET heartbeat_at = ? WHERE key = ?", (time.time() - 3600, K(2)))
    c._db.commit()
    for n in (1, 2, 3):  # 3 = orphan, no claim
        (d / f"{K(n)}.partial").write_bytes(b"x\n")
    (d / "notakey.partial").write_bytes(b"x\n")
    c.close()
    c2 = ChapterCache(str(d), max_bytes=10_000_000, ttl_days=30)
    try:
        assert (d / f"{K(1)}.partial").exists()
        assert not (d / f"{K(2)}.partial").exists()
        assert not (d / f"{K(3)}.partial").exists()
        assert not (d / "notakey.partial").exists()
    finally:
        c2.close()


@pytest.mark.unit
class TestZombieOwner:
    def _takeover(self, cache, key):
        assert cache.try_claim(key, "old")
        h = cache.open_partial(key, "old")
        h.write(b'{"type":"chunk"}\n')
        h.flush()
        h.close()
        time.sleep(0.01)
        assert cache.take_over_stale(key, "new", 0.0)
        nh = cache.open_partial(key, "new")
        nh.write(b'{"type":"chunk","new":1}\n')
        nh.flush()
        return nh

    def test_old_owner_promote_after_takeover_is_noop(self, cache):
        key = K(21)
        nh = self._takeover(cache, key)
        assert cache.promote(key, "old") is False
        assert cache.get(key) is None
        assert cache.partial_path(key).read_bytes() == b'{"type":"chunk","new":1}\n'
        assert cache.claim_info(key)[0] == "new"
        nh.close()

    def test_old_owner_discard_leaves_new_partial(self, cache):
        key = K(22)
        nh = self._takeover(cache, key)
        assert cache.discard_partial(key, "old") is False
        assert cache.partial_path(key).exists()
        assert cache.claim_info(key)[0] == "new"
        nh.close()

    def test_claim_info_unclaimed_and_bad_key(self, cache):
        assert cache.claim_info(K(23)) is None
        assert cache.claim_info("bad") is None
        assert cache.promote(K(23), "x") is False
