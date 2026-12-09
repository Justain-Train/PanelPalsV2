"""
Per-image OCR cache.

Key = sha256(image bytes) + ocr_fingerprint(). Lets a voice/LLM/model change (new chapter
cache key) reuse OCR so only LLM + TTS rerun. Lives in CACHE_DIR/ocr with its own sqlite
index, the same TTL as the chapter cache, and a separate cap of CACHE_MAX_BYTES // 4.
"""

import hashlib
import json
import logging
import sqlite3
import threading
import time
from pathlib import Path
from typing import List, Optional

from backend.config import settings
from backend.services.vision import BoundingBox, OCRResult

logger = logging.getLogger(__name__)

# Bump when OCR post-processing changes in a way the settings below don't capture
OCR_VERSION = 1

# OCR-affecting settings only (explicit whitelist). Never add secrets or timeouts.
OCR_FINGERPRINT_SETTINGS = (
    "OCR_STITCH_MAX_HEIGHT",
    "OCR_STITCH_JPEG_QUALITY",
    "OCR_MAX_WORDS_PER_IMAGE",
)

OCR_CAP_DIVISOR = 4


def ocr_fingerprint() -> str:
    parts = {
        "version": OCR_VERSION,
        "settings": {name: str(getattr(settings, name)) for name in OCR_FINGERPRINT_SETTINGS},
    }
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def ocr_key(image: bytes, fingerprint: str) -> str:
    return hashlib.sha256(fingerprint.encode() + b"|" + hashlib.sha256(image).hexdigest().encode()).hexdigest()


def result_from_dict(d: dict) -> OCRResult:
    return OCRResult(
        text=d["text"],
        bounding_box=BoundingBox(d["bounding_box"]["vertices"]),
        confidence=d["confidence"],
    )


def results_to_json(results: List[OCRResult]) -> str:
    return json.dumps([r.to_dict() for r in results], separators=(",", ":"))


def results_from_json(blob: str) -> List[OCRResult]:
    return [result_from_dict(d) for d in json.loads(blob)]


class OcrCache:
    """SQLite-backed per-image OCR cache (LRU, TTL, size cap)."""

    def __init__(self, directory: str, max_bytes: int, ttl_days: int):
        self.dir = Path(directory) / "ocr"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max(1, max_bytes // OCR_CAP_DIVISOR)
        self.ttl_seconds = ttl_days * 86400
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(self.dir / "ocr.sqlite"), check_same_thread=False, timeout=5.0)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA busy_timeout=5000")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS ocr ("
            "key TEXT PRIMARY KEY, data TEXT NOT NULL, size INTEGER NOT NULL, "
            "created_at REAL NOT NULL, last_access REAL NOT NULL)"
        )
        self._db.commit()

    def get(self, key: str) -> Optional[List[OCRResult]]:
        with self._lock:
            row = self._db.execute("SELECT data, created_at FROM ocr WHERE key = ?", (key,)).fetchone()
            if row is None:
                return None
            now = time.time()
            if now - row[1] > self.ttl_seconds:
                self._db.execute("DELETE FROM ocr WHERE key = ?", (key,))
                self._db.commit()
                return None
            try:
                results = results_from_json(row[0])
            except (ValueError, KeyError, TypeError) as e:
                logger.warning("OCR cache: dropping unreadable entry: %s", type(e).__name__)
                self._db.execute("DELETE FROM ocr WHERE key = ?", (key,))
                self._db.commit()
                return None
            self._db.execute("UPDATE ocr SET last_access = ? WHERE key = ?", (now, key))
            self._db.commit()
            return results

    def put(self, key: str, results: List[OCRResult]) -> bool:
        """Store results. Empty results are never cached (may be a failed image)."""
        if not results:
            return False
        data = results_to_json(results)
        size = len(data.encode("utf-8"))
        if size > self.max_bytes:
            return False
        now = time.time()
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO ocr (key, data, size, created_at, last_access) VALUES (?, ?, ?, ?, ?)",
                (key, data, size, now, now),
            )
            self._db.commit()
            self._evict(keep=key)
        return True

    def _evict(self, keep: str) -> None:
        total = self._db.execute("SELECT COALESCE(SUM(size), 0) FROM ocr").fetchone()[0]
        if total <= self.max_bytes:
            return
        rows = self._db.execute(
            "SELECT key, size FROM ocr WHERE key != ? ORDER BY last_access ASC", (keep,)
        ).fetchall()
        for key, size in rows:
            if total <= self.max_bytes:
                break
            self._db.execute("DELETE FROM ocr WHERE key = ?", (key,))
            total -= size
        self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()
