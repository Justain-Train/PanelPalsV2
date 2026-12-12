"""Art pauses: silence proportional to art skipped between two spoken lines. No network."""
import asyncio
import io
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydub import AudioSegment

from backend.config import settings
from backend.routers import process as proc
from backend.routers.process import PreparedChapter, PreparedLine
from backend.services import art_pauses as ap
from backend.services.chapter_cache import pipeline_fingerprint, reset_fingerprint
from backend.services.tts import TTSResult
from backend.tests.test_stream_endpoint import _events
from backend.tests.test_stream_split import (
    FILES, N, URL, _ok_batch, _patched_services, _run_with)

from PIL import Image


def B(top, bottom):
    return SimpleNamespace(top=top, bottom=bottom)


@pytest.fixture
def art_cfg(monkeypatch):
    monkeypatch.setattr(settings, "ART_PAUSES_ENABLED", True)
    monkeypatch.setattr(settings, "ART_PAUSE_SECONDS_PER_SCREEN", 1.5)
    monkeypatch.setattr(settings, "ART_PAUSE_MAX_SECONDS", 6)
    monkeypatch.setattr(settings, "ART_PAUSE_MIN_SCREENS", 1)
    monkeypatch.setattr(settings, "ART_PAUSE_SCREEN_ASPECT", 1.25)


@pytest.mark.unit
class TestGap:
    def test_same_image(self):
        assert ap.art_gap_px((0, B(0, 100)), (0, B(400, 450)), [1000]) == 300

    def test_same_image_overlap_never_negative(self):
        assert ap.art_gap_px((0, B(0, 500)), (0, B(100, 150)), [1000]) == 0

    def test_cross_image_with_between(self):
        # below A: 1000-900=100; between: 2000 + 500; top of B: 50
        gap = ap.art_gap_px((0, B(800, 900)), (3, B(50, 80)), [1000, 2000, 500, 700])
        assert gap == 100 + 2500 + 50

    def test_prev_below_cur_same_image_none(self):
        assert ap.art_gap_px((1, B(0, 0)), (0, B(0, 10)), [100, 100]) == 0

    @pytest.mark.parametrize("prev,cur", [
        (None, (0, B(1, 2))), ((0, B(1, 2)), None),
        ((0, None), (1, B(1, 2))), ((0, B(1, 2)), (1, SimpleNamespace())),
    ])
    def test_missing_bbox_or_line(self, prev, cur):
        assert ap.art_gap_px(prev, cur, [100, 100]) == 0

    def test_out_of_range_index(self):
        assert ap.art_gap_px((0, B(1, 2)), (5, B(1, 2)), [100, 100]) == 0
        assert ap.art_gap_px((-1, B(1, 2)), (1, B(1, 2)), [100, 100]) == 0


@pytest.mark.unit
class TestScreensAndMs:
    def test_screens(self, art_cfg):
        assert ap.art_screens(250, 200) == 1.0

    @pytest.mark.parametrize("w", [0, -5, None])
    def test_width_zero(self, art_cfg, w):
        assert ap.art_screens(500, w) == 0.0

    def test_proportional(self, art_cfg):
        # gap 500 px, width 200 -> 2 screens -> 3.0 s
        assert ap.art_pause_ms((0, B(0, 0)), (0, B(500, 510)), [2000], [200]) == 3000

    def test_below_min_is_zero(self, art_cfg):
        assert ap.art_pause_ms((0, B(0, 0)), (0, B(200, 210)), [2000], [200]) == 0  # 0.8 screens

    def test_cap(self, art_cfg):
        assert ap.art_pause_ms((0, B(0, 0)), (0, B(1900, 1910)), [2000], [200]) == 6000

    def test_disabled(self, art_cfg, monkeypatch):
        monkeypatch.setattr(settings, "ART_PAUSES_ENABLED", False)
        assert ap.art_pause_ms((0, B(0, 0)), (0, B(500, 510)), [2000], [200]) == 0

    def test_missing_width_index_and_cur(self, art_cfg):
        assert ap.art_pause_ms((0, B(0, 0)), (0, B(500, 510)), [2000], []) == 0
        assert ap.art_pause_ms((0, B(0, 0)), None, [2000], [200]) == 0


@pytest.mark.unit
def test_fingerprint_changes_with_seconds_per_screen(monkeypatch, art_cfg):
    reset_fingerprint()
    a = pipeline_fingerprint()
    monkeypatch.setattr(settings, "ART_PAUSE_SECONDS_PER_SCREEN", 2.5)
    reset_fingerprint()
    b = pipeline_fingerprint()
    reset_fingerprint()
    assert a != b


def _prep(art, use_pauses=False, pauses=None):
    lines = [PreparedLine(text=f"t{i}", voice_id=None, pause=(pauses[i] if pauses else None),
                          image_index=0, bbox=B(0, 1), kind="dialogue", art_pause_ms=a)
             for i, a in enumerate(art)]
    return PreparedChapter(
        chapter_id="c", timer=MagicMock(total=0.0, stages={}), lines=lines, speech_positions=[],
        final_speakers=None, sfx_cues=[], ambience_signals=[], ambience_sfx_words={}, n_images=1,
        bubble_count=len(lines), use_pauses=use_pauses, pause_counts={}, text_box_classifier=MagicMock(),
        tts_service=None, audio_stitcher=None)


def _res(n):
    return [TTSResult(text=f"t{i}", audio_bytes=b"a", reading_order=i + 1, voice_id="v") for i in range(n)]


@pytest.mark.unit
class TestApplyLinePauses:
    def test_max_not_additive(self, monkeypatch):
        monkeypatch.setattr(settings, "AUDIO_PAUSE_DURATION_MS", 500)
        out = proc._apply_line_pauses(_prep([3000, 100], use_pauses=True, pauses=[800, 900]), _res(2))
        assert [r.pause_before_ms for r in out] == [3000, 900]  # 3000 not 3800; 900 beats art 100

    def test_dynamic_pauses_off_uses_default_floor(self, monkeypatch):
        monkeypatch.setattr(settings, "AUDIO_PAUSE_DURATION_MS", 500)
        out = proc._apply_line_pauses(_prep([0, 3000, 100]), _res(3))
        assert [r.pause_before_ms for r in out] == [None, 3000, 500]

    def test_no_art_and_pauses_off_is_noop(self):
        res = _res(2)
        assert proc._apply_line_pauses(_prep([0, 0]), res) is res

    def test_optional_and_out_of_range_untouched(self):
        res = _res(1) + [TTSResult(text="s", audio_bytes=b"a", reading_order=1, voice_id="v", optional=True),
                         TTSResult(text="x", audio_bytes=b"a", reading_order=9, voice_id="v")]
        out = proc._apply_line_pauses(_prep([2000]), res)
        assert out[0].pause_before_ms == 2000
        assert out[1].pause_before_ms == res[1].pause_before_ms
        assert out[2].pause_before_ms == res[2].pause_before_ms


def _ocr_w():
    png = io.BytesIO()
    Image.new("RGB", (200, 300), "white").save(png, "PNG")
    return proc.OcrData("c", [png.getvalue()] * N, [300] * N, [[1]] * N, [200] * N)


@pytest.mark.unit
class TestHeadTailCarry:
    def test_tail_first_line_measured_from_last_head_line(self, art_cfg, monkeypatch):
        monkeypatch.setattr(settings, "ART_PAUSE_MIN_SCREENS", 0.01)
        from backend.tests.test_stream_split import _grouper
        k = 3

        async def go():
            ocr, t = _ocr_w(), proc.StageTimer()
            full = await proc._prepare_range(
                ocr, 0, N, proc.ChapterBudgets.from_settings(False, False, False), timer=t)
            bh, bt = proc._head_tail_budgets(False, False, False)
            h = await proc._prepare_head(ocr, k, bh, t)
            tl = await proc._prepare_tail(ocr, k, h, bt, t)
            return full, h, tl

        full, h, tl = _run_with(_patched_services(), go)
        assert h.lines and tl.lines
        split = [l.art_pause_ms for l in h.lines + tl.lines]
        assert [l.art_pause_ms for l in full.lines] == split
        assert tl.lines[0].art_pause_ms > 0  # boundary line measured from last head line
        assert h.lines[0].art_pause_ms == 0 or h.lines[0].image_index == 0

    def test_tail_without_head_lines_has_no_prev(self, art_cfg, monkeypatch):
        seen = {}

        async def fake_range(*a, **kw):
            seen.update(kw)
            return _prep([])
        monkeypatch.setattr(proc, "_prepare_range", fake_range)
        head = _prep([])
        head.lines = []
        asyncio.run(proc._prepare_tail(_ocr_w(), 1, head, proc.ChapterBudgets.from_settings(False, False, False),
                                       proc.StageTimer()))
        assert seen["prev_line_pos"] is None


class SilenceAwareStitcher:
    """Timeline = clip length: 100 ms per speech clip + its pause_before_ms; real length for silence."""
    def stitch_with_timeline(self, clips, fmt="mp3", ambience=None):
        t, tl = 0, []
        for c in clips:
            if c.reading_order == 0:
                dur = len(AudioSegment.from_file(io.BytesIO(c.audio_bytes), format="mp3"))
                tl.append((t, t + dur))
            else:
                dur = 100 + (c.pause_before_ms or 0)
                tl.append((t + (c.pause_before_ms or 0), t + dur))
            t += dur
        return b"mp3", t, tl


def _stream_prepared(art):
    p = _prep(art)
    p.n_images = 4
    for i, ln in enumerate(p.lines):
        ln.image_index = i
    p.tts_service = SimpleNamespace(generate_speech_batch=_ok_batch)
    p.audio_stitcher = SilenceAwareStitcher()
    return p


@pytest.mark.integration
class TestStreamArt:
    @pytest.fixture(autouse=True)
    def cfg(self, monkeypatch):
        monkeypatch.setattr(settings, "STREAM_ENABLED", True)
        monkeypatch.setattr(settings, "STREAM_FIRST_CHUNK_LINES", 2)
        monkeypatch.setattr(settings, "STREAM_MAX_CHUNK_LINES", 2)
        monkeypatch.setattr(settings, "AUDIO_PAUSE_DURATION_MS", 0)
        monkeypatch.setattr(settings, "STREAM_HEAD_IMAGES", 0)

    def test_art_gap_within_and_across_chunks(self, test_client, monkeypatch):
        from unittest.mock import AsyncMock
        monkeypatch.setattr(proc, "_prepare_chapter", AsyncMock(return_value=_stream_prepared([0, 2000, 3000, 0])))
        r = test_client.post(URL, data={"chapter_id": "c1"}, files=FILES(4))
        assert r.status_code == 200
        ev = _events(r)
        chunks = [e for e in ev if e["type"] == "chunk"]
        assert len(chunks) == 2
        lines = [ln for c in chunks for ln in c["lines"]]
        assert [ln["art_pause_ms"] for ln in lines] == [0, 2000, 3000, 0]
        # within chunk 0: line 2 starts >= art after line 1 ends
        a, b = chunks[0]["lines"]
        assert b["start_ms"] - a["end_ms"] >= 2000
        # across boundary: leading silence in chunk 1 is dropped from timeline but first line starts after it
        assert chunks[1]["lines"][0]["start_ms"] >= 3000
        assert chunks[1]["duration_ms"] >= 3000

    def test_no_art_events_report_zero(self, test_client, monkeypatch):
        from unittest.mock import AsyncMock
        monkeypatch.setattr(proc, "_prepare_chapter", AsyncMock(return_value=_stream_prepared([0, 0, 0, 0])))
        ev = _events(test_client.post(URL, data={"chapter_id": "c1"}, files=FILES(4)))
        assert all(ln["art_pause_ms"] == 0 for e in ev if e["type"] == "chunk" for ln in e["lines"])



@pytest.mark.unit
def test_chapter_total_art_budget_caps_and_carries(art_cfg, monkeypatch):
    """Security: total art silence per chapter is capped, across the head/tail split too."""
    monkeypatch.setattr(settings, "ART_PAUSE_MIN_SCREENS", 0.01)
    k = 3

    async def go(total):
        monkeypatch.setattr(settings, "ART_PAUSE_MAX_TOTAL_SECONDS", total)
        ocr, t = _ocr_w(), proc.StageTimer()
        full = await proc._prepare_range(ocr, 0, N, proc.ChapterBudgets.from_settings(False, False, False), timer=t)
        bh, bt = proc._head_tail_budgets(False, False, False)
        h = await proc._prepare_head(ocr, k, bh, t)
        tl = await proc._prepare_tail(ocr, k, h, bt, t)
        return full, h, tl

    uncapped, _, _ = _run_with(_patched_services(), lambda: go(600))
    per_line = [l.art_pause_ms for l in uncapped.lines]
    assert sum(1 for a in per_line if a > 0) >= 2
    budget_s = (sorted(a for a in per_line if a > 0)[0] + 1) / 1000  # less than the total
    full, h, tl = _run_with(_patched_services(), lambda: go(budget_s))
    split = [l.art_pause_ms for l in h.lines + tl.lines]
    assert sum(l.art_pause_ms for l in full.lines) <= budget_s * 1000
    assert sum(split) <= budget_s * 1000
    assert [l.art_pause_ms for l in full.lines] == split


def test_max_total_setting_in_fingerprint():
    from backend.services import chapter_cache
    assert "ART_PAUSE_MAX_TOTAL_SECONDS" in chapter_cache.FINGERPRINT_SETTINGS
