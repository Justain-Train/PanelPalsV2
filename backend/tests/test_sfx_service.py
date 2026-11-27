"""Unit tests for SoundEffectService (generation, cache, shaping). requests.post is always mocked."""

import logging
import random
from unittest.mock import MagicMock

import pytest
import requests
from pydantic import ValidationError
from pydub import AudioSegment
from pydub.generators import Sine

from backend.config import Settings, settings
from backend.services import sfx
from backend.services.sfx import SfxCue, SoundEffectService

pytestmark = pytest.mark.unit

KEY = "sk_test_SECRET_KEY_123"


def _mp3_bytes(ms=600):
    import io
    buf = io.BytesIO()
    Sine(440).to_audio_segment(duration=ms).apply_gain(-10).export(buf, format="mp3")
    return buf.getvalue()


@pytest.fixture(scope="module")
def mp3():
    return _mp3_bytes()


class FakeResponse:
    def __init__(self, body=b"", status=200, ctype="audio/mpeg"):
        self.status_code = status
        self.headers = {"Content-Type": ctype}
        self._body = body

    def iter_content(self, chunk_size=65536):
        for i in range(0, len(self._body), chunk_size):
            yield self._body[i:i + chunk_size]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture
def cache(tmp_path, monkeypatch):
    d = tmp_path / "sfx_cache"
    monkeypatch.setattr(settings, "SFX_CACHE_DIR", str(d))
    monkeypatch.setattr(settings, "SFX_VARIANTS_PER_WORD", 3)
    monkeypatch.setattr(settings, "SFX_MAX_GENERATIONS_PER_REQUEST", 8)
    monkeypatch.setattr(settings, "TTS_MAX_RETRIES", 2)
    monkeypatch.setattr("backend.services.sfx.time.sleep", lambda s: None)
    return d


@pytest.fixture
def post(monkeypatch, mp3):
    m = MagicMock(side_effect=lambda *a, **k: FakeResponse(mp3))
    monkeypatch.setattr("backend.services.sfx.requests.post", m)
    return m


def cue(word="BANG", intensity="normal"):
    return SfxCue(word=word, intensity=intensity, panel_id=1, bbox=None)


def svc(seed=0):
    return SoundEffectService(api_key=KEY, rng=random.Random(seed))


def files(d):
    return sorted(p.name for p in d.glob("*")) if d.exists() else []


def test_miss_generates_and_writes(cache, post):
    s = svc()
    clip = s.get_clip(cue())
    assert isinstance(clip, AudioSegment)
    assert post.call_count == 1
    assert files(cache) == ["BANG_0.mp3"]
    assert s.generations_used == 1
    kwargs = post.call_args.kwargs
    assert kwargs["allow_redirects"] is False
    assert kwargs["headers"]["xi-api-key"] == KEY


def test_cache_hit_no_post(cache, post, mp3):
    cache.mkdir()
    for n in range(3):
        (cache / f"BANG_{n}.mp3").write_bytes(mp3)
    assert svc().get_clip(cue()) is not None
    post.assert_not_called()


def test_pool_grows_then_stops(cache, post):
    s = svc()
    for _ in range(8):
        assert s.get_clip(cue()) is not None
    assert post.call_count == 3
    assert files(cache) == ["BANG_0.mp3", "BANG_1.mp3", "BANG_2.mp3"]


def test_no_back_to_back_variant(cache, post, mp3):
    cache.mkdir()
    for n in range(3):
        (cache / f"BANG_{n}.mp3").write_bytes(mp3)
    s = svc(3)
    prev = None
    for _ in range(30):
        s.get_clip(cue())
        cur = s.last_variant["BANG"]
        assert cur != prev
        prev = cur


def test_single_variant_still_plays(cache, post, monkeypatch):
    monkeypatch.setattr(settings, "SFX_VARIANTS_PER_WORD", 1)
    s = svc()
    assert s.get_clip(cue()) is not None
    assert s.get_clip(cue()) is not None
    assert post.call_count == 1


def test_budget_zero_no_cache_returns_none(cache, post, monkeypatch):
    monkeypatch.setattr(settings, "SFX_MAX_GENERATIONS_PER_REQUEST", 0)
    assert svc().get_clip(cue()) is None
    post.assert_not_called()


def test_budget_zero_uses_cache(cache, post, mp3, monkeypatch):
    monkeypatch.setattr(settings, "SFX_MAX_GENERATIONS_PER_REQUEST", 0)
    cache.mkdir()
    (cache / "BANG_0.mp3").write_bytes(mp3)
    assert svc().get_clip(cue()) is not None
    post.assert_not_called()


def test_budget_limits_generations(cache, post, monkeypatch):
    monkeypatch.setattr(settings, "SFX_MAX_GENERATIONS_PER_REQUEST", 2)
    s = svc()
    for _ in range(6):
        s.get_clip(cue())
    assert post.call_count == 2


@pytest.mark.parametrize("resp", [
    FakeResponse(b"not an mp3 at all", 200),
    FakeResponse(b"x", 200, ctype="text/html"),
    FakeResponse(b'{"detail": {"message": "bad", "status": "invalid_request"}}', 400, "application/json"),
    FakeResponse(b'{"detail": "nope"}', 404, "application/json"),
])
def test_bad_responses_return_none(cache, monkeypatch, resp):
    monkeypatch.setattr("backend.services.sfx.requests.post", MagicMock(return_value=resp))
    assert svc().get_clip(cue()) is None
    assert files(cache) == []


def test_oversized_response_none(cache, monkeypatch, mp3):
    monkeypatch.setattr(settings, "TTS_MAX_AUDIO_BYTES", 100)
    monkeypatch.setattr("backend.services.sfx.requests.post", MagicMock(return_value=FakeResponse(mp3)))
    assert svc().get_clip(cue()) is None
    assert files(cache) == []


def test_timeout_returns_none(cache, monkeypatch):
    m = MagicMock(side_effect=requests.exceptions.Timeout("slow"))
    monkeypatch.setattr("backend.services.sfx.requests.post", m)
    assert svc().get_clip(cue()) is None
    assert m.call_count == 3  # 1 + TTS_MAX_RETRIES
    assert files(cache) == []


def test_redirect_rejected(cache, monkeypatch):
    monkeypatch.setattr("backend.services.sfx.requests.post",
                        MagicMock(return_value=FakeResponse(b"", 302)))
    assert svc().get_clip(cue()) is None


def test_undecodable_mp3_not_cached(cache, monkeypatch):
    monkeypatch.setattr("backend.services.sfx.requests.post",
                        MagicMock(return_value=FakeResponse(b"ID3" + b"\x00" * 50)))
    assert svc().get_clip(cue()) is None
    assert files(cache) == []


def test_corrupt_cached_file_ignored(cache, post):
    cache.mkdir()
    (cache / "BANG_0.mp3").write_bytes(b"garbage data not mp3")
    assert svc().get_clip(cue()) is not None
    assert post.call_count >= 1
    assert (cache / "BANG_0.mp3").read_bytes()[:3] != b"gar"


@pytest.mark.parametrize("word", ["../X", "bang", "A" * 21, "", "BANG/..", "BA NG"])
def test_bad_word_none(cache, post, tmp_path, word):
    assert svc().get_clip(cue(word)) is None
    post.assert_not_called()
    assert not [p for p in tmp_path.rglob("*.mp3")]


def test_unknown_valid_word_none(cache, post):
    assert svc().get_clip(cue("ZZZZ")) is None
    post.assert_not_called()


def test_retry_then_success(cache, monkeypatch, mp3):
    m = MagicMock(side_effect=[requests.exceptions.ConnectionError("x"), FakeResponse(mp3)])
    monkeypatch.setattr("backend.services.sfx.requests.post", m)
    assert svc().get_clip(cue()) is not None
    assert m.call_count == 2
    assert files(cache) == ["BANG_0.mp3"]


def test_non_retryable_not_retried(cache, monkeypatch):
    m = MagicMock(return_value=FakeResponse(b'{"detail": {"message": "q", "status": "quota_exceeded"}}', 401, "application/json"))
    monkeypatch.setattr("backend.services.sfx.requests.post", m)
    assert svc().get_clip(cue()) is None
    assert m.call_count == 1


def test_no_api_key_no_post(cache, post, monkeypatch):
    monkeypatch.setattr(settings, "ELEVENLABS_API_KEY", "")
    s = SoundEffectService(api_key=None, rng=random.Random(0))
    assert s.get_clip(cue()) is None
    post.assert_not_called()


def test_api_key_not_logged(cache, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    err = requests.exceptions.ConnectionError(f"failed with {KEY}")
    monkeypatch.setattr("backend.services.sfx.requests.post", MagicMock(side_effect=err))
    svc().get_clip(cue())
    # outcome of the redaction check: the key must never be in log output
    assert KEY not in caplog.text


def test_loud_longer_no_intensity_gain(cache, mp3):
    cache.mkdir()
    for n in range(3):
        (cache / f"BANG_{n}.mp3").write_bytes(mp3)
    # same seed => same jitter for each intensity; level is set by the stitcher, not _shape
    normal = svc(5).get_clip(cue(intensity="normal"))
    soft = svc(5).get_clip(cue(intensity="soft"))
    loud = svc(5).get_clip(cue(intensity="loud"))
    assert soft.raw_data == normal.raw_data
    assert len(loud) > len(normal) * 1.2


def test_seeded_rng_deterministic(cache, mp3):
    cache.mkdir()
    for n in range(3):
        (cache / f"BANG_{n}.mp3").write_bytes(mp3)
    a = svc(42).get_clip(cue())
    b = svc(42).get_clip(cue())
    assert a.raw_data == b.raw_data


def test_get_clip_never_raises(cache, monkeypatch):
    monkeypatch.setattr(SoundEffectService, "_pick_base", MagicMock(side_effect=RuntimeError("boom")))
    assert svc().get_clip(cue()) is None


def test_write_failure_still_returns_clip(cache, post, monkeypatch):
    monkeypatch.setattr("backend.services.sfx.os.replace", MagicMock(side_effect=OSError("disk")))
    assert svc().get_clip(cue()) is not None
    assert [p for p in cache.glob("*")] == []  # tmp file cleaned up


_BASE = dict(GOOGLE_APPLICATION_CREDENTIALS="/mock/credentials.json",
             ELEVENLABS_API_KEY="k", ELEVENLABS_VOICE_ID="v")


@pytest.mark.parametrize("field,value", [
    ("SFX_VARIANTS_PER_WORD", 0), ("SFX_VARIANTS_PER_WORD", 6),
    ("SFX_MAX_GENERATIONS_PER_REQUEST", -1), ("SFX_MAX_CLIPS_PER_CHAPTER", -1),
    ("SFX_DURATION_SECONDS", 0.4), ("SFX_DURATION_SECONDS", 5.1),
])
def test_config_bounds_reject(field, value):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **_BASE, **{field: value})


def test_config_defaults_off():
    s = Settings(_env_file=None, **_BASE)
    assert s.SFX_ENABLED is False
    assert Settings(_env_file=None, **_BASE, SFX_DURATION_SECONDS=0.5, SFX_VARIANTS_PER_WORD=5).SFX_VARIANTS_PER_WORD == 5


def test_oversized_cached_clip_is_bounded(cache, monkeypatch):
    monkeypatch.setattr(settings, "SFX_DURATION_SECONDS", 0.5)
    cache.mkdir()
    path = cache / "BANG_0.mp3"
    path.write_bytes(_mp3_bytes(8000))
    clip = svc()._load_cached(path)
    assert clip is not None
    assert len(clip) <= (0.5 * sfx.DECODE_LENGTH_FACTOR + 1) * 1000 + 100


def test_concurrent_get_clip_respects_generation_budget(cache, monkeypatch, mp3):
    import threading
    import time as _time
    monkeypatch.setattr(settings, "SFX_MAX_GENERATIONS_PER_REQUEST", 2)

    def slow_post(*a, **k):
        _time.sleep(0.05)
        return FakeResponse(mp3)

    m = MagicMock(side_effect=slow_post)
    monkeypatch.setattr("backend.services.sfx.requests.post", m)
    s = svc()
    threads = [threading.Thread(target=s.get_clip, args=(cue(),)) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert m.call_count <= 2
    assert s.generations_used <= 2
