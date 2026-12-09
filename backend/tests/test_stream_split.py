"""Head/tail split for POST /process/chapter/stream. All services mocked; no network."""
import asyncio
import io
import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException
from PIL import Image

from backend.config import settings
from backend.routers import process as proc
from backend.routers.process import PreparedChapter, PreparedLine
from backend.services import TextBubble
from backend.services.bubble_continuation import BubbleContinuationDetector
from backend.services.tts import TTSResult
from backend.tests.test_sfx_pipeline import _bb

URL = "/process/chapter/stream"
FILES = lambda n=1: [("images", (f"p{i}.png", b"\x89PNG", "image/png")) for i in range(n)]
N = 6


class FakeStitcher:
    def stitch_with_timeline(self, clips, fmt="mp3", ambience=None):
        t, tl = 0, []
        for _ in clips:
            tl.append((t, t + 100))
            t += 100
        return b"mp3", t, tl


async def _ok_batch(texts, voice_id=None, limiter=None, **kw):
    return [TTSResult(text=t, audio_bytes=b"a", reading_order=i + 1, voice_id="v")
            for i, t in enumerate(texts)]


def _part(first_image, n_lines):
    lines = [PreparedLine(text=f"t{first_image}{k}", voice_id=None, pause=None, image_index=first_image + k,
                          bbox=SimpleNamespace(left=1, top=2, right=3, bottom=4), kind="dialogue")
             for k in range(n_lines)]
    return PreparedChapter(
        chapter_id="c1", timer=MagicMock(total=0.0, stages={}), lines=lines, speech_positions=[],
        final_speakers=None, sfx_cues=[], ambience_signals=[], ambience_sfx_words={}, n_images=N,
        bubble_count=n_lines, use_pauses=False, pause_counts={}, text_box_classifier=MagicMock(),
        tts_service=SimpleNamespace(generate_speech_batch=_ok_batch), audio_stitcher=FakeStitcher())


@pytest.fixture
def stream_cfg(monkeypatch):
    monkeypatch.setattr(settings, "STREAM_ENABLED", True)
    monkeypatch.setattr(settings, "STREAM_FIRST_CHUNK_LINES", 2)
    monkeypatch.setattr(settings, "STREAM_MAX_CHUNK_LINES", 2)
    monkeypatch.setattr(settings, "AUDIO_PAUSE_DURATION_MS", 0)
    monkeypatch.setattr(settings, "STREAM_HEAD_IMAGES", 2)


def _events(resp):
    return [json.loads(l) for l in resp.text.splitlines() if l.strip()]


def _req(disconnect_after=None):
    calls = {"n": 0}

    async def is_disc():
        calls["n"] += 1
        return disconnect_after is not None and calls["n"] > disconnect_after
    return SimpleNamespace(is_disconnected=is_disc)


# ---------- equivalence ----------

def _ocr():
    png = io.BytesIO()
    Image.new("RGB", (200, 300), "white").save(png, "PNG")
    return proc.OcrData("c", [png.getvalue()] * N, [300] * N, [[1]] * N)


def _grouper(res, panel_id):
    out = [TextBubble(text=f"Line {panel_id} a", bounding_box=_bb(100), reading_order=0, panel_id=panel_id)]
    if panel_id == 3:  # continuation of image 2's bottom bubble
        out.insert(0, TextBubble(text="cont", bounding_box=_bb(0), reading_order=0, panel_id=3))
    if panel_id == 2:
        out.append(TextBubble(text="start", bounding_box=_bb(255), reading_order=0, panel_id=2))
    return out


def _patched_services(extra_llm=False):
    def split(b, w, h, image=None, return_probs=False):
        return (list(b), [], [0.5] * len(b)) if return_probs else (list(b), [])
    clf = SimpleNamespace(ml_data_collector=SimpleNamespace(output_dir="x"), split_text_bubbles=split)
    g = MagicMock()
    g.group_into_bubbles.side_effect = lambda r, panel_id: _grouper(r, panel_id)
    return [
        patch.object(proc, "get_text_box_classifier", lambda: clf),
        patch.object(proc, "get_text_grouper", lambda: g),
        patch.object(proc, "get_continuation_detector", lambda: BubbleContinuationDetector()),
        patch.object(proc, "get_tts_service"), patch.object(proc, "get_audio_stitcher"),
        patch.object(proc, "llm_available", lambda: extra_llm),
    ]


def _run_with(patches, coro_fn):
    from contextlib import ExitStack
    with ExitStack() as st:
        for p in patches:
            st.enter_context(p)
        return asyncio.run(coro_fn())


@pytest.mark.unit
class TestEquivalence:
    @pytest.mark.parametrize("k", [1, 2, 3, 4, 5])
    def test_head_plus_tail_equals_full(self, k):
        async def go():
            ocr, t = _ocr(), proc.StageTimer()
            full = await proc._prepare_range(
                ocr, 0, N, proc.ChapterBudgets.from_settings(False, False, False), timer=t)
            bh, bt = proc._head_tail_budgets(False, False, False)
            h = await proc._prepare_head(ocr, k, bh, t)
            tl = await proc._prepare_tail(ocr, k, h, bt, t)
            return ([(l.text, l.image_index) for l in full.lines],
                    [(l.text, l.image_index) for l in h.lines + tl.lines])
        full, split = _run_with(_patched_services(), go)
        assert full and full == split
        assert any(t.startswith("cont") or "cont" in t for t, _ in full)  # continuation present

    def test_budgets_head_capped_tail_full(self):
        bh, bt = proc._head_tail_budgets(True, True, True)
        assert bh.llm_calls <= proc.HEAD_LLM_CALLS
        assert bh.speaker_calls <= proc.HEAD_LLM_CALLS
        assert bt.llm_calls == settings.LLM_MAX_CALLS_PER_REQUEST
        assert bt.speaker_calls == settings.LLM_MAX_SPEAKER_CALLS_PER_REQUEST

    def test_llm_budget_seen_by_routing(self):
        seen = []

        async def spy(panels, budgets=None, **kw):
            seen.append(budgets.llm_calls)
            return set()

        async def go():
            ocr, t = _ocr(), proc.StageTimer()
            bh, bt = proc._head_tail_budgets(True, False, False)
            h = await proc._prepare_head(ocr, 2, bh, t)
            await proc._prepare_tail(ocr, 2, h, bt, t)
        with patch.object(proc, "_apply_llm_routing", spy):
            _run_with(_patched_services(extra_llm=True), go)
        assert len(seen) == 2
        assert seen[0] <= 3
        assert seen[1] == settings.LLM_MAX_CALLS_PER_REQUEST

    def test_tail_char_cap_raises_400(self, monkeypatch):
        monkeypatch.setattr(settings, "TTS_MAX_CHARS_PER_CHAPTER", 5)

        async def go():
            ocr, t = _ocr(), proc.StageTimer()
            bh, bt = proc._head_tail_budgets(False, False, False)
            h = await proc._prepare_head(ocr, 2, bh, t)
            h.chars_used = 999
            await proc._prepare_tail(ocr, 2, h, bt, t)
        with pytest.raises(HTTPException) as e:
            _run_with(_patched_services(), go)
        assert e.value.status_code == 400


# ---------- streaming ----------

@pytest.mark.unit
class TestSplitStreaming:
    def test_first_chunk_before_tail_finishes_and_numbering(self, stream_cfg):
        gate = asyncio.Event()
        tail_done = []

        async def tail():
            await gate.wait()
            tail_done.append(True)
            return _part(2, 3)

        async def run():
            head = _part(0, 4)
            out = []
            gen = proc._stream_events(_req(), head, tail, None)
            async for b in gen:
                out.append(json.loads(b))
                if len(out) == 1:
                    assert not tail_done
                    gate.set()
            return out
        ev = asyncio.run(run())
        chunks, done = ev[:-1], ev[-1]
        assert [e["index"] for e in chunks] == list(range(len(chunks)))
        idx = [ln["line_index"] for c in chunks for ln in c["lines"]]
        assert idx == list(range(1, 8))
        assert done["type"] == "done" and done["bubble_count"] == 7
        assert done["chunk_count"] == len(chunks) == 4
        assert done["missing_lines"] == []

    @pytest.mark.parametrize("exc", [RuntimeError("secret Traceback"),
                                     HTTPException(status_code=400, detail="Chapter text exceeds 5 characters")])
    def test_tail_failure_emits_error(self, stream_cfg, exc):
        async def bad():
            raise exc

        async def run():
            return [b async for b in proc._stream_events(_req(), _part(0, 2), bad, None)]
        out = asyncio.run(run())
        ev = [json.loads(b) for b in out]
        assert [e["type"] for e in ev] == ["chunk", "error"]
        assert ev[-1] == {"type": "error", "message": "Processing failed"}
        txt = b"".join(out).decode()
        assert "Traceback" not in txt and "secret" not in txt and "exceeds" not in txt

    def test_disconnect_after_first_chunk_cancels_tail(self, stream_cfg):
        state = {}

        async def tail():
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                state["cancelled"] = True
                raise

        async def run():
            out = [b async for b in proc._stream_events(_req(disconnect_after=1), _part(0, 4), tail, None)]
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            return out
        out = asyncio.run(run())
        assert [json.loads(b)["type"] for b in out] == ["chunk"]
        assert state.get("cancelled")


# ---------- endpoint wiring ----------

ocr_calls = []


def _patch_endpoint(monkeypatch, tail_fn):
    ocr_calls.clear()
    async def read(chapter_id, images, timer):
        return SimpleNamespace(image_bytes_list=[b""] * len(images))

    async def ocr_range(ocr, start, end, timer, lap="ocr"):
        ocr_calls.append((start, end))

    async def head(ocr, k, budgets, timer):
        return _part(0, 2)
    monkeypatch.setattr(proc, "_read_images", read)
    monkeypatch.setattr(proc, "_ocr_range", ocr_range)
    monkeypatch.setattr(proc, "_prepare_head", head)
    monkeypatch.setattr(proc, "_prepare_tail", tail_fn)
    monkeypatch.setattr(proc, "llm_available", lambda: False)


@pytest.mark.integration
class TestSplitEndpoint:
    def test_split_end_to_end(self, test_client, stream_cfg, monkeypatch):
        async def tail(ocr, k, head, budgets, timer):
            return _part(2, 2)
        _patch_endpoint(monkeypatch, tail)
        r = test_client.post(URL, data={"chapter_id": "c1"}, files=FILES(4))
        ev = _events(r)
        assert r.status_code == 200 and ev[-1]["type"] == "done" and ev[-1]["bubble_count"] == 4
        assert [ln["line_index"] for e in ev[:-1] for ln in e["lines"]] == [1, 2, 3, 4]

    def test_head_ocr_before_chunk0_tail_ocr_after(self, test_client, stream_cfg, monkeypatch):
        """Head slice [0, k+1) is OCR'd before the response starts; the tail slice [k+1, n) only in the tail task."""
        k = int(settings.STREAM_HEAD_IMAGES)
        seen_at_tail = []

        async def tail(ocr, k_, head, budgets, timer):
            seen_at_tail.append(list(ocr_calls))
            return _part(2, 2)
        _patch_endpoint(monkeypatch, tail)
        r = test_client.post(URL, data={"chapter_id": "c1"}, files=FILES(4))
        assert _events(r)[-1]["type"] == "done"
        assert ocr_calls == [(0, k + 1), (k + 1, 4)]
        assert seen_at_tail == [[(0, k + 1), (k + 1, 4)]]

    def test_tail_char_cap_becomes_error_event(self, test_client, stream_cfg, monkeypatch):
        async def tail(ocr, k, head, budgets, timer):
            raise HTTPException(status_code=400, detail="Chapter text exceeds 5 characters")
        _patch_endpoint(monkeypatch, tail)
        r = test_client.post(URL, data={"chapter_id": "c1"}, files=FILES(4))
        assert r.status_code == 200
        assert _events(r)[-1] == {"type": "error", "message": "Processing failed"}

    def test_split_off_uses_prepare_chapter(self, test_client, stream_cfg, monkeypatch):
        monkeypatch.setattr(settings, "STREAM_HEAD_IMAGES", 0)
        called = []

        async def full(chapter_id, images, timer):
            called.append(1)
            return _part(0, 2)

        async def boom(*a, **k):
            raise AssertionError("split path used")
        monkeypatch.setattr(proc, "_prepare_chapter", full)
        monkeypatch.setattr(proc, "_read_images", boom)
        monkeypatch.setattr(proc, "_prepare_tail", boom)
        r = test_client.post(URL, data={"chapter_id": "c1"}, files=FILES(4))
        assert called == [1] and _events(r)[-1]["type"] == "done"

    def test_head_ge_image_count_is_not_split(self, test_client, stream_cfg, monkeypatch):
        monkeypatch.setattr(settings, "STREAM_HEAD_IMAGES", 4)
        called = []

        async def full(chapter_id, images, timer):
            called.append(1)
            return _part(0, 2)
        monkeypatch.setattr(proc, "_prepare_chapter", full)
        test_client.post(URL, data={"chapter_id": "c1"}, files=FILES(4))
        assert called == [1]

    def test_never_iterated_generator_starts_no_tail(self, stream_cfg, monkeypatch):
        """The tail starts only when the generator is iterated, so an abandoned response costs nothing."""
        started = []

        async def tail(ocr, k, head, budgets, timer):
            started.append(True)
            await asyncio.sleep(30)

        async def run():
            _patch_endpoint(monkeypatch, tail)
            monkeypatch.setattr(proc, "_validate_chapter_request", lambda cid, imgs: proc.StageTimer())
            resp = await proc.process_chapter_stream(_req(), "c1", [object()] * 4, None)
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            return resp, [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        resp, alive = asyncio.run(run())
        assert started == [] and alive == []
