"""Per-image OCR cache. Vision mocked; tmp CACHE_DIR."""
import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from backend.config import settings
from backend.routers import process
from backend.services.ocr_cache import OcrCache, ocr_fingerprint
from backend.services.timing import StageTimer
from backend.services.vision import BoundingBox, OCRResult


def _res(text, x=0):
    verts = [{"x": x, "y": 0}, {"x": x + 10, "y": 0}, {"x": x + 10, "y": 7}, {"x": x, "y": 7}]
    return [OCRResult(text, BoundingBox(verts), 0.87)]


def _dump(results):
    return [[r.to_dict() for r in img] for img in results]


@pytest.fixture
def vision(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "CACHE_ENABLED", True)
    monkeypatch.setattr(settings, "CACHE_DIR", str(tmp_path / "oc"))
    svc = MagicMock()
    svc.detect_text_batch.side_effect = lambda imgs: [_res(i.decode(), len(i)) for i in imgs]
    monkeypatch.setattr(process, "get_ocr_service", lambda: svc)
    yield svc
    if process._ocr_cache is not None:
        process._ocr_cache.close()
        process._ocr_cache = None
        process._ocr_cache_dir = None


def _run(images):
    ocr = SimpleNamespace(chapter_id="c", image_bytes_list=images, ocr_results=[None] * len(images))
    asyncio.run(process._ocr_range(ocr, 0, len(images), StageTimer()))
    return ocr.ocr_results


def test_all_hit_skips_vision_and_roundtrips(vision):
    first = _run([b"a", b"bb"])
    vision.detect_text_batch.reset_mock()
    second = _run([b"a", b"bb"])
    vision.detect_text_batch.assert_not_called()
    assert _dump(second) == _dump(first)
    assert isinstance(second[0][0], OCRResult)


def test_partial_hits_only_misses_in_order(vision):
    _run([b"a", b"c"])
    vision.detect_text_batch.reset_mock()
    out = _run([b"x", b"a", b"y", b"c"])
    vision.detect_text_batch.assert_called_once_with([b"x", b"y"])
    assert [r[0].text for r in out] == ["x", "a", "y", "c"]


def test_voice_and_llm_change_still_hits(vision, monkeypatch):
    _run([b"a"])
    vision.detect_text_batch.reset_mock()
    monkeypatch.setattr(settings, "ELEVENLABS_VOICE_ID", "other-voice")
    monkeypatch.setattr(settings, "LLM_MODEL", "other-model")
    _run([b"a"])
    vision.detect_text_batch.assert_not_called()


def test_ocr_setting_change_misses(vision, monkeypatch):
    _run([b"a"])
    fp = ocr_fingerprint()
    monkeypatch.setattr(settings, "OCR_MAX_WORDS_PER_IMAGE", settings.OCR_MAX_WORDS_PER_IMAGE + 1)
    assert ocr_fingerprint() != fp
    vision.detect_text_batch.reset_mock()
    _run([b"a"])
    vision.detect_text_batch.assert_called_once()


def test_empty_results_not_cached(vision):
    vision.detect_text_batch.side_effect = lambda imgs: [[] if i == b"bad" else _res("ok") for i in imgs]
    _run([b"bad", b"good"])
    vision.detect_text_batch.reset_mock()
    _run([b"bad", b"good"])
    vision.detect_text_batch.assert_called_once_with([b"bad"])


def test_disabled_no_cache_writes(vision, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "CACHE_ENABLED", False)
    _run([b"a"])
    _run([b"a"])
    assert vision.detect_text_batch.call_count == 2
    assert not (tmp_path / "oc").exists()


def test_ttl_expiry_and_cap(tmp_path):
    c = OcrCache(str(tmp_path), max_bytes=400, ttl_days=1)  # cap = 100 bytes
    assert c.put("k" * 64, _res("hello")) is False  # too large for the cap
    c.close()
    c = OcrCache(str(tmp_path / "t"), max_bytes=10_000_000, ttl_days=1)
    c.put("a" * 64, _res("hi"))
    c._db.execute("UPDATE ocr SET created_at = created_at - 200000")
    assert c.get("a" * 64) is None
    c.close()


def test_ocr_wal_mode_active(tmp_path):
    c = OcrCache(str(tmp_path), max_bytes=10_000_000, ttl_days=1)
    assert c._db.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    assert c._db.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
    c.close()
