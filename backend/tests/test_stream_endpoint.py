"""POST /process/chapter/stream (NDJSON). All services mocked; no network."""
import asyncio
import base64
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.config import settings
from backend.routers import process as proc
from backend.routers.process import PreparedChapter, PreparedLine
from backend.services.tts import TTSResult

URL = "/process/chapter/stream"
FILES = lambda n=1: [("images", (f"p{i}.png", b"\x89PNG", "image/png")) for i in range(n)]


class FakeStitcher:
    def stitch_with_timeline(self, clips, fmt="mp3", ambience=None):
        t, tl = 0, []
        for _ in clips:
            tl.append((t, t + 100))
            t += 100
        return b"mp3-" + str(len(clips)).encode(), t, tl


def _prepared(n_panels=3, per_panel=2, tts=None):
    lines = [
        PreparedLine(text=f"t{p}{k}", voice_id=None, pause=None, image_index=p,
                     bbox=SimpleNamespace(left=1, top=2, right=3, bottom=4), kind="dialogue")
        for p in range(n_panels) for k in range(per_panel)
    ]

    async def ok_batch(texts, voice_id=None, limiter=None, **kw):
        return [TTSResult(text=t, audio_bytes=b"a", reading_order=i + 1, voice_id="v")
                for i, t in enumerate(texts)]

    return PreparedChapter(
        chapter_id="c1", timer=MagicMock(), lines=lines, speech_positions=[], final_speakers=None,
        sfx_cues=[], ambience_signals=[], ambience_sfx_words={}, n_images=n_panels,
        bubble_count=len(lines), use_pauses=False, pause_counts={}, text_box_classifier=MagicMock(),
        tts_service=SimpleNamespace(generate_speech_batch=tts or ok_batch),
        audio_stitcher=FakeStitcher(),
    )


@pytest.fixture
def stream_on(monkeypatch):
    monkeypatch.setattr(settings, "STREAM_ENABLED", True)
    monkeypatch.setattr(settings, "STREAM_FIRST_CHUNK_LINES", 2)
    monkeypatch.setattr(settings, "STREAM_MAX_CHUNK_LINES", 2)
    monkeypatch.setattr(settings, "AUDIO_PAUSE_DURATION_MS", 0)


def _events(resp):
    return [json.loads(l) for l in resp.text.splitlines() if l.strip()]


@pytest.mark.integration
class TestStreamEndpoint:
    def test_flag_off_404_and_no_work(self, test_client, monkeypatch):
        monkeypatch.setattr(settings, "STREAM_ENABLED", False)
        prep = AsyncMock()
        monkeypatch.setattr(proc, "_prepare_chapter", prep)
        ocr = MagicMock()
        monkeypatch.setattr(proc, "get_ocr_service", ocr)
        r = test_client.post(URL, data={"chapter_id": "c1"}, files=FILES())
        assert r.status_code == 404
        prep.assert_not_called()
        ocr.assert_not_called()

    def test_multi_chunk_stream(self, test_client, stream_on, monkeypatch):
        monkeypatch.setattr(proc, "_prepare_chapter", AsyncMock(return_value=_prepared()))
        r = test_client.post(URL, data={"chapter_id": "c1"}, files=FILES(3))
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("application/x-ndjson")
        ev = _events(r)
        chunks, done = ev[:-1], ev[-1]
        assert len(chunks) >= 2 and all(e["type"] == "chunk" for e in chunks)
        assert [e["index"] for e in chunks] == list(range(len(chunks)))
        seen = []
        for e in chunks:
            assert base64.b64decode(e["audio_b64"])
            for ln in e["lines"]:
                assert 0 <= ln["start_ms"] < ln["end_ms"] <= e["duration_ms"]
                assert ln["bbox"] == {"left": 1, "top": 2, "right": 3, "bottom": 4}
                seen.append(ln["line_index"])
        assert sorted(seen) == list(range(1, 7))
        assert done["type"] == "done" and done["chunk_count"] == len(chunks)
        assert done["missing_lines"] == []

    def test_prep_failure_keeps_http_status(self, test_client, stream_on):
        r = test_client.post(URL, data={"chapter_id": "bad id!"}, files=FILES())
        assert r.status_code == 400

    def test_prep_unexpected_error_is_500(self, test_client, stream_on, monkeypatch):
        monkeypatch.setattr(proc, "_prepare_chapter", AsyncMock(side_effect=RuntimeError("secret-boom")))
        monkeypatch.setattr(settings, "DEBUG", False)
        r = test_client.post(URL, data={"chapter_id": "c1"}, files=FILES())
        assert r.status_code == 500 and "secret-boom" not in r.text

    def test_partial_chunk_failure(self, test_client, stream_on, monkeypatch):
        async def flaky(texts, voice_id=None, limiter=None, **kw):
            if texts[0] == "t10":
                raise RuntimeError("tts down")
            return [TTSResult(text=t, audio_bytes=b"a", reading_order=i + 1, voice_id="v")
                    for i, t in enumerate(texts)]
        monkeypatch.setattr(proc, "_prepare_chapter", AsyncMock(return_value=_prepared(tts=flaky)))
        ev = _events(test_client.post(URL, data={"chapter_id": "c1"}, files=FILES(3)))
        assert [e["type"] for e in ev] == ["chunk", "chunk", "done"]
        assert ev[-1]["missing_lines"] == [3, 4]

    def test_all_chunks_fail_emits_error(self, test_client, stream_on, monkeypatch):
        async def boom(*a, **k):
            raise RuntimeError("Traceback secret")
        monkeypatch.setattr(proc, "_prepare_chapter", AsyncMock(return_value=_prepared(tts=boom)))
        r = test_client.post(URL, data={"chapter_id": "c1"}, files=FILES(3))
        ev = _events(r)
        assert ev == [{"type": "error", "message": "Processing failed"}]
        assert "Traceback" not in r.text and "secret" not in r.text


@pytest.mark.unit
class TestStreamDisconnect:
    def test_disconnect_stops_and_cancels(self, stream_on):
        started, cancelled = [], []

        async def tts(texts, voice_id=None, limiter=None, **kw):
            started.append(texts[0])
            if texts[0] != "t00":
                try:
                    await asyncio.sleep(30)
                except asyncio.CancelledError:
                    cancelled.append(texts[0])
                    raise
            return [TTSResult(text=t, audio_bytes=b"a", reading_order=i + 1, voice_id="v")
                    for i, t in enumerate(texts)]

        calls = {"n": 0}

        async def is_disc():
            calls["n"] += 1
            return calls["n"] > 1

        req = SimpleNamespace(is_disconnected=is_disc)

        async def run():
            out = [e async for e in proc._stream_events(req, _prepared(tts=tts))]
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            return out

        out = asyncio.run(run())
        types = [json.loads(b)["type"] for b in out]
        assert types == ["chunk"]
        assert len(cancelled) == 2


@pytest.mark.integration
class TestStreamCors:
    def test_preflight_x_api_key(self, test_client):
        origin = settings.ALLOWED_ORIGINS[0]
        r = test_client.options(URL, headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "X-API-Key",
        })
        assert r.status_code == 200
        assert r.headers["access-control-allow-origin"] == origin
        assert "x-api-key" in r.headers["access-control-allow-headers"].lower()
