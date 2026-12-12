"""_prepare_section: sections of the chapter equal one whole-range prepare. All services mocked."""
import asyncio
import io
from unittest.mock import patch

import pytest
from PIL import Image

from backend.config import settings
from backend.routers import process as proc
from backend.services import TextBubble
from backend.tests.test_sfx_pipeline import _bb
from backend.tests import test_stream_split as split_tests
from backend.tests.test_stream_split import _part, _patched_services, _run_with

M = 14
CONT = {4, 9}      # these images start with the continuation of the previous image's bottom bubble
EMPTY = {6, 7}     # images without text (art gaps)
TBC_LAST = "TO BE CONTINUED"


LAST = {"i": M - 1}  # image carrying the closing "to be continued"


def _grouper(res, panel_id):
    if panel_id in EMPTY:
        return []
    out = [TextBubble(text=f"Line {panel_id} a", bounding_box=_bb(100), reading_order=0, panel_id=panel_id)]
    if panel_id in CONT:
        out.insert(0, TextBubble(text="cont", bounding_box=_bb(0), reading_order=0, panel_id=panel_id))
    if panel_id + 1 in CONT:
        out.append(TextBubble(text="start", bounding_box=_bb(255), reading_order=0, panel_id=panel_id))
    if panel_id == LAST["i"]:
        out.append(TextBubble(text=TBC_LAST, bounding_box=_bb(270), reading_order=0, panel_id=panel_id))
    return out


def _ocr(n=M):
    png = io.BytesIO()
    Image.new("RGB", (200, 300), "white").save(png, "PNG")
    return proc.OcrData("c", [png.getvalue()] * n, [300] * n, [[1]] * n, [200] * n)


@pytest.fixture
def cfg(monkeypatch):
    monkeypatch.setattr(settings, "ART_PAUSES_ENABLED", True)
    monkeypatch.setattr(settings, "ART_PAUSE_SECONDS_PER_SCREEN", 1.5)
    monkeypatch.setattr(settings, "ART_PAUSE_MAX_SECONDS", 6)
    monkeypatch.setattr(settings, "ART_PAUSE_MIN_SCREENS", 0.01)
    monkeypatch.setattr(settings, "ART_PAUSE_MAX_TOTAL_SECONDS", 7)  # cumulative cap must carry over sections
    monkeypatch.setattr(settings, "CHARACTER_VOICES_ENABLED", False)
    monkeypatch.setattr(settings, "AUDIO_DYNAMIC_PAUSES_ENABLED", True)
    monkeypatch.setattr(settings, "LLM_MAX_CALLS_PER_REQUEST", 10)
    monkeypatch.setattr(proc, "_build_panel_crops", lambda *a, **k: {})
    monkeypatch.setattr(split_tests, "_grouper", _grouper)
    monkeypatch.setitem(LAST, "i", M - 1)


def _services(llm):
    return _patched_services(extra_llm=llm)


class FakeRouting:
    """Stands in for the LLM: burns one call, removes TBC only for final sections."""
    def __init__(self):
        self.seen, self.finals = [], []

    async def __call__(self, panels, budgets=None, prev_ctx=None, next_ctx=None, final=True):
        self.seen.append(budgets.llm_calls)
        self.finals.append(final)
        budgets.llm_calls -= 1
        return proc._remove_tbc(panels) if final else set()


def _sig(lines):
    return [(l.text, l.image_index, (l.bbox.left, l.bbox.top, l.bbox.width, l.bbox.height),
             l.art_pause_ms, l.kind) for l in lines]


async def _sections(ocr, s, budgets, timer):
    n = len(ocr.image_bytes_list)
    bounds = sorted({i * n // s for i in range(s + 1)})
    state, out = _part(0, 0), []
    for i, (a, b) in enumerate(zip(bounds, bounds[1:])):
        state = await proc._prepare_section(
            ocr, a, b, state, budgets, i == len(bounds) - 2, timer, sections_left=len(bounds) - 1 - i)
        out.append(state)
    return out


@pytest.mark.unit
class TestSectioned:
    @pytest.mark.parametrize("s", [1, 3, 7])
    @pytest.mark.parametrize("llm", [False, True])
    def test_sectioned_equals_single_range(self, cfg, s, llm):
        routing = FakeRouting()

        async def go():
            ocr, t = _ocr(), proc.StageTimer()
            full = await proc._prepare_range(
                ocr, 0, M, proc.ChapterBudgets.from_settings(False, False, True), timer=t)
            secs = await _sections(ocr, s, proc.ChapterBudgets.from_settings(False, False, True), t)
            return full, secs
        with patch.object(proc, "_apply_llm_routing", routing):
            full, secs = _run_with(_services(llm), go)
        joined = [l for sec in secs for l in sec.lines]
        assert len(secs) == s
        assert _sig(joined) == _sig(full.lines)
        assert any(l.art_pause_ms for l in joined)
        assert any("cont" in l.text for l in joined)
        assert llm == all("continued" not in l.text.lower() for l in joined)

    def test_tbc_dropped_only_in_final_section(self, cfg):
        routing = FakeRouting()

        async def go():
            ocr, t = _ocr(6), proc.StageTimer()
            LAST["i"] = 5
            b = proc.ChapterBudgets.from_settings(False, False, False)
            keep = await proc._prepare_section(ocr, 3, 6, _part(0, 0), b, False, t)
            drop = await proc._prepare_section(ocr, 3, 6, _part(0, 0), b, True, t)
            return keep, drop
        with patch.object(proc, "_apply_llm_routing", routing):
            keep, drop = _run_with(_services(True), go)
        assert routing.finals == [False, True]
        assert any("CONTINUED" in l.text.upper() for l in keep.lines)
        assert not any("CONTINUED" in l.text.upper() for l in drop.lines)

    def test_llm_cap_per_section_and_restored(self, cfg):
        routing = FakeRouting()
        holder = {}

        async def go():
            ocr, t = _ocr(), proc.StageTimer()
            b = proc.ChapterBudgets.from_settings(True, False, False)
            holder["b"] = b
            await _sections(ocr, 3, b, t)
        with patch.object(proc, "_apply_llm_routing", routing):
            _run_with(_services(True), go)
        # pool 10: ceil(10/3)=4, one used -> 9: ceil(9/2)=5, one used -> 8: last takes all
        assert routing.seen == [4, 5, 8]
        assert routing.finals == [False, False, True]
        assert holder["b"].llm_calls == 7
