"""POST /process/chapter/lookup: replay by image hashes. Providers mocked; tmp CACHE_DIR."""
import hashlib

import pytest

from backend.config import settings
from backend.tests.test_stream_cache import env, _post  # noqa: F401  (fixture reuse)
from backend.tests.test_stream_endpoint import _events

URL = "/process/chapter/lookup"
A, B = b"\x89PNG-a", b"\x89PNG-b"


def _h(*payloads):
    return [hashlib.sha256(p).hexdigest() for p in payloads]


def _lookup(client, hashes, chapter_id="c1"):
    return client.post(URL, json={"chapter_id": chapter_id, "image_hashes": hashes})


@pytest.mark.integration
class TestLookup:
    def test_hit_after_stream_stored(self, test_client, env):
        r1 = _post(test_client, A, B)
        e1 = _events(r1)
        prep = env.prep
        r2 = _lookup(test_client, _h(A, B))
        assert r2.status_code == 200
        e2 = _events(r2)
        assert e2[-1]["cached"] is True
        assert e2[:-1] == e1[:-1]
        assert env.prep == prep

    def test_miss_404(self, test_client, env):
        r = _lookup(test_client, _h(A))
        assert r.status_code == 404
        assert r.json() == {"detail": "Not cached"}

    def test_different_order_miss(self, test_client, env):
        _post(test_client, A, B)
        assert _lookup(test_client, _h(B, A)).status_code == 404

    @pytest.mark.parametrize("flag", ["STREAM_ENABLED", "CACHE_ENABLED"])
    def test_flags_off_404(self, test_client, env, monkeypatch, flag):
        monkeypatch.setattr(settings, flag, False)
        assert _lookup(test_client, _h(A)).status_code == 404

    @pytest.mark.parametrize("bad", ["abc", "A" * 64, "g" * 64, "a" * 63, "a" * 65])
    def test_bad_hash_422(self, test_client, env, bad):
        assert _lookup(test_client, [bad]).status_code == 422

    def test_bad_chapter_id_and_empty_422(self, test_client, env):
        assert _lookup(test_client, _h(A), chapter_id="../x").status_code == 422
        assert _lookup(test_client, []).status_code == 422

    def test_too_many_rejected(self, test_client, env, monkeypatch):
        monkeypatch.setattr(settings, "MAX_IMAGES_PER_REQUEST", 2)
        assert _lookup(test_client, _h(A, B, b"c")).status_code == 422


def _key(*payloads):
    from backend.services.chapter_cache import cache_key, pipeline_fingerprint
    return cache_key(_h(*payloads), pipeline_fingerprint())


@pytest.mark.integration
class TestLookupBuilding:
    async def test_follows_live_build_then_200_replay(self, env):
        import asyncio
        from backend.tests.test_stream_cache import _client, _files, _settle, URL as SURL
        env.delay = 0.4
        async with _client() as c:
            post = asyncio.ensure_future(
                c.post(SURL, data={"chapter_id": "c1"}, files=_files(A)))
            await asyncio.sleep(0.15)
            r = await c.post(URL, json={"chapter_id": "c1", "image_hashes": _h(A)})
            built = await post
            await _settle()
            assert r.status_code == 200
            assert r.content == built.content
            assert env.prep == 1
            r2 = await c.post(URL, json={"chapter_id": "c1", "image_hashes": _h(A)})
        assert r2.status_code == 200 and _events(r2)[-1]["cached"] is True
        assert _events(r2)[:-1] == _events(r)[:-1]

    def test_stale_claim_404(self, test_client, env):
        import time
        from backend.routers import process as proc
        cache = proc._chapter_cache()
        key = _key(B)
        cache.try_claim(key, "dead")
        cache._db.execute("UPDATE claims SET heartbeat_at = ? WHERE key = ?", (time.time() - 100, key))
        cache._db.commit()
        assert _lookup(test_client, _h(B)).status_code == 404

    def test_no_claim_404(self, test_client, env):
        assert _lookup(test_client, _h(A)).status_code == 404
