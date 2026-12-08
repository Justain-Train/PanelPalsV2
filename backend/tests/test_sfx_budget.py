"""SFX generation budget: first-clip priority, per-word race, exhaustion logging. requests.post is always mocked."""

import asyncio
import logging
import threading
from collections import Counter

import pytest

from backend.config import settings
from backend.routers.process import _fetch_sfx_clips
from backend.services.sfx import SfxCue, SoundEffectService
from backend.tests.test_sfx_service import KEY, FakeResponse, cue, files, svc  # noqa: F401
from backend.tests.test_sfx_service import cache, mp3, post  # noqa: F401  (fixtures)

pytestmark = pytest.mark.unit


def _seed(cache_dir, mp3, names):
    cache_dir.mkdir(parents=True, exist_ok=True)
    for n in names:
        (cache_dir / f"{n}.mp3").write_bytes(mp3)


def _posted_prompts(post):
    return [c.kwargs["json"]["text"] for c in post.call_args_list]


def test_live_replay_all_cues_get_clips(cache, post, mp3):
    _seed(cache, mp3, ["STEP_0", "STEP_1", "STEP_2", "WHOOSH_1"])
    cues = [cue("STEP") for _ in range(11)] + [cue("WHOOSH") for _ in range(4)] \
        + [cue("DING") for _ in range(5)] + [cue("SWISH")]
    service = svc()
    results = asyncio.run(_fetch_sfx_clips(service, cues))
    assert len(results) == 21
    assert post.call_count <= 8
    assert service.generations_used == post.call_count
    names = files(cache)
    assert any(n.startswith("SWISH_") for n in names)
    assert any(n.startswith("DING_") for n in names)


def test_race_same_word_generates_each_variant_once(cache, post):
    service = svc()
    barrier = threading.Barrier(12)
    out = []

    def work():
        barrier.wait()
        out.append(service.get_clip(cue("BOOM")))

    threads = [threading.Thread(target=work) for _ in range(12)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert all(c is not None for c in out)
    assert post.call_count <= settings.SFX_VARIANTS_PER_WORD
    assert len([n for n in files(cache) if n.startswith("BOOM_")]) == post.call_count


def test_priority_first_clip_beats_pool_growth(cache, post, monkeypatch):
    monkeypatch.setattr(settings, "SFX_MAX_GENERATIONS_PER_REQUEST", 2)
    service = svc()
    cues = [cue("BOOM"), cue("BOOM"), cue("BOOM"), cue("CRASH")]
    service.plan(cues)
    assert service._needs_first == {"BOOM", "CRASH"}
    got = [service.get_clip(c) for c in cues]
    assert all(g is not None for g in got)
    names = files(cache)
    assert names == ["BOOM_0.mp3", "CRASH_0.mp3"]
    assert post.call_count == 2
    assert service._needs_first == set()


def test_without_plan_still_works_and_no_race(cache, post):
    service = svc()
    results = asyncio.run(_fetch_sfx_clips(service, [cue("POW")] * 6))
    assert len(results) == 6
    threads = [threading.Thread(target=service.get_clip, args=(cue("ZAP"),)) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    zap = [n for n in files(cache) if n.startswith("ZAP_")]
    assert 1 <= post.call_count <= 3 + settings.SFX_VARIANTS_PER_WORD  # POW (<=3) + ZAP (<=3)
    assert len(zap) == len(set(zap))
    assert service._needs_first == set()


def test_exhaustion_warns_once_without_secrets(cache, post, monkeypatch, caplog):
    monkeypatch.setattr(settings, "SFX_MAX_GENERATIONS_PER_REQUEST", 1)
    service = svc()
    with caplog.at_level(logging.INFO, logger="backend.services.sfx"):
        assert service.get_clip(cue("BOOM")) is not None
        assert service.get_clip(cue("CRASH")) is None
        assert service.get_clip(cue("CRASH")) is None
        service.log_summary()
    warns = [r for r in caplog.records if r.levelno == logging.WARNING and "budget exhausted" in r.getMessage()]
    assert len(warns) == 1
    msg = warns[0].getMessage()
    assert "CRASH" in msg and "1/1" in msg and KEY not in msg
    assert any("SFX generations used: 1/1" in r.getMessage() for r in caplog.records if r.levelno == logging.INFO)
    assert KEY not in caplog.text
    assert post.call_count == 1


def test_plan_without_api_key_is_noop(cache, post, monkeypatch):
    monkeypatch.setattr(settings, "ELEVENLABS_API_KEY", "")
    service = SoundEffectService(api_key=None)
    service.plan([cue("BOOM"), cue("CRASH")])
    assert service._needs_first == set()
    assert service.get_clip(cue("BOOM")) is None
    assert post.call_count == 0


def test_plan_ignores_invalid_and_cached_words(cache, post, mp3):
    _seed(cache, mp3, ["BOOM_1"])
    service = svc()
    service.plan([cue("BOOM"), cue("bad word!"), cue("CCC"), SfxCue(word=None, intensity="normal", panel_id=1, bbox=None)])
    assert service._needs_first == {"CCC"}
