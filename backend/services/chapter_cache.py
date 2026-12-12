"""
Server-side chapter cache.

Stores the finished NDJSON event stream of a chapter so a replay costs nothing.
Key = sha256(ordered image digests + pipeline fingerprint); chapter_id and API keys
are never part of it (the cache is shared across callers by design).
"""

import hashlib
import json
import logging
import os
import sqlite3
import tempfile
import threading
import time
from pathlib import Path
from typing import BinaryIO, List, Optional, Tuple

from backend.config import settings

logger = logging.getLogger(__name__)

# Bump when pipeline logic changes in a way that alters output but isn't covered below
PIPELINE_VERSION = 2  # 2: SFX letter-size guard in bubble grouping

MAX_ENTRY_BYTES = 200 * 1024 * 1024

# Output-affecting settings only. NEVER add secrets/API keys, paths to credentials, or
# limits that don't change the output (timeouts, rate limits, parallelism).
FINGERPRINT_SETTINGS = (
    "ELEVENLABS_VOICE_ID",
    "TTS_MAX_AUDIO_BYTES",
    "TTS_MAX_CHARS_PER_CHAPTER",
    "TTS_SENTENCE_CASE",
    "TTS_AUDIO_TAGS",
    "TTS_NEIGHBOUR_CONTEXT",
    "CHARACTER_VOICES_ENABLED",
    "VOICE_ADULT_FEMALE",
    "VOICE_ADULT_MALE",
    "VOICE_CHILD_MALE",
    "VOICE_CHILD_FEMALE",
    "SFX_ENABLED",
    "SFX_VARIANTS_PER_WORD",
    "SFX_MAX_PROMPT_SFX_PER_CHAPTER",
    "SFX_MAX_CLIPS_PER_CHAPTER",
    "SFX_DURATION_SECONDS",
    "SFX_HIT_SPACING_MS",
    "SFX_OVERLAP_MIN_GAP_MS",
    "AMBIENCE_ENABLED",
    "AMBIENCE_OFFSET_DB",
    "AMBIENCE_DUCK_DB",
    "LLM_ROUTING_ENABLED",
    "LLM_MODEL",
    "LLM_MAX_ITEMS_PER_CALL",
    "IMPACT_VOICE_MAX_PER_CHAPTER",
    "STREAM_FIRST_CHUNK_LINES",
    "STREAM_MAX_CHUNK_LINES",
    "STREAM_HEAD_IMAGES",
    "STREAM_SECTION_IMAGES",
    "AUDIO_PAUSE_DURATION_MS",
    "AUDIO_DYNAMIC_PAUSES_ENABLED",
    "ART_PAUSES_ENABLED",
    "ART_PAUSE_SECONDS_PER_SCREEN",
    "ART_PAUSE_MAX_SECONDS",
    "ART_PAUSE_MAX_TOTAL_SECONDS",
    "ART_PAUSE_MIN_SCREENS",
    "ART_PAUSE_SCREEN_ASPECT",
    "AUDIO_OUTPUT_FORMAT",
    "AUDIO_SAMPLE_RATE",
    "BUBBLE_MAX_VERTICAL_GAP",
    "BUBBLE_MAX_CENTER_SHIFT",
    "CLASSIFIER_MODE",
    "ML_THRESHOLD",
    "OCR_STITCH_MAX_HEIGHT",
    "OCR_STITCH_JPEG_QUALITY",
    "OCR_MAX_WORDS_PER_IMAGE",
    "LLM_MAX_CALLS_PER_REQUEST",
    "LLM_MAX_SPEAKER_CALLS_PER_REQUEST",
)

_fingerprint: Optional[str] = None
_fingerprint_lock = threading.Lock()


def _file_sha256(path: Path) -> str:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()
    except OSError:
        return "missing"


def _prompts() -> List[str]:
    from backend.services import llm_background, llm_dialogue_check, llm_speakers

    return [llm_dialogue_check.SYSTEM, llm_background.SYSTEM, llm_speakers.SYSTEM]


def _tts_parts() -> dict:
    from backend.services import tts

    return {
        "model": tts.TTS_MODEL_ID,
        "voice_settings": tts.TTS_VOICE_SETTINGS,
        "output_format": tts.TTS_OUTPUT_FORMAT,
    }


def pipeline_fingerprint() -> str:
    """Hash of everything besides the images that shapes the output. Memoized per process."""
    global _fingerprint
    from backend.services.llm_client import llm_available
    from backend.services.ocr_cache import ocr_fingerprint

    with _fingerprint_lock:
        if _fingerprint is None:
            model_path = Path(settings.ML_MODEL_PATH)
            parts = {
                "version": PIPELINE_VERSION,
                "metadata": _file_sha256(model_path.parent / "model_metadata.json"),
                "model": _file_sha256(model_path),
                "tts": _tts_parts(),
                "prompts": [hashlib.sha256(p.encode()).hexdigest() for p in _prompts()],
                "settings": {name: str(getattr(settings, name)) for name in FINGERPRINT_SETTINGS},
            }
            blob = json.dumps(parts, sort_keys=True).encode()
            _fingerprint = hashlib.sha256(blob).hexdigest()
        base = _fingerprint
    # LLM availability (boolean only, never the key) and OCR settings are cheap; evaluate per call
    extra = json.dumps({"llm": bool(llm_available()), "ocr": ocr_fingerprint()}, sort_keys=True)
    return hashlib.sha256((base + extra).encode()).hexdigest()


def reset_fingerprint() -> None:
    """Forget the memoized fingerprint (tests)."""
    global _fingerprint
    with _fingerprint_lock:
        _fingerprint = None


def image_digests(images: List[bytes]) -> List[str]:
    return [hashlib.sha256(img).hexdigest() for img in images]


def cache_key(digests: List[str], fingerprint: str) -> str:
    h = hashlib.sha256()
    h.update(fingerprint.encode())
    for d in digests:
        h.update(b"|")
        h.update(d.encode())
    return h.hexdigest()


PARTIAL_STALE_SECONDS = 30.0  # claims older than this (no heartbeat) are dead; matches router CLAIM_STALE_SECONDS


class ChapterCache:
    """SQLite-indexed on-disk cache of finished chapter streams (LRU, TTL, size cap)."""

    def __init__(self, directory: str, max_bytes: int, ttl_days: int):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        self.ttl_seconds = ttl_days * 86400
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(self.dir / "index.sqlite"), check_same_thread=False, timeout=5.0)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA busy_timeout=5000")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS entries ("
            "key TEXT PRIMARY KEY, path TEXT NOT NULL, size INTEGER NOT NULL, "
            "created_at REAL NOT NULL, last_access REAL NOT NULL)"
        )
        # Cross-process "building" claims: one owner per key, kept alive by heartbeats
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS claims ("
            "key TEXT PRIMARY KEY, owner TEXT NOT NULL, "
            "started_at REAL NOT NULL, heartbeat_at REAL NOT NULL)"
        )
        self._db.commit()
        self._sweep_partials()

    def _sweep_partials(self) -> None:
        """Delete .partial files whose key has no live (non-stale) claim (crash leftovers)."""
        cutoff = time.time() - PARTIAL_STALE_SECONDS
        with self._lock:
            for path in self.dir.glob("*.partial"):
                key = path.stem
                row = self._db.execute(
                    "SELECT heartbeat_at FROM claims WHERE key = ?", (key,)
                ).fetchone() if self._valid_key(key) else None
                if row is None or row[0] < cutoff:
                    try:
                        path.unlink()
                    except OSError as e:
                        logger.warning("Cache: could not remove stale partial: %s", e)

    @staticmethod
    def _valid_key(key: str) -> bool:
        return len(key) == 64 and all(c in "0123456789abcdef" for c in key)

    def _path(self, key: str) -> Path:
        return self.dir / f"{key}.ndjson"

    def partial_path(self, key: str) -> Optional[Path]:
        """Path of the in-progress file for key (may not exist), or None for an invalid key."""
        if not self._valid_key(key):
            return None
        return self.dir / f"{key}.partial"

    def _delete(self, key: str) -> None:
        self._db.execute("DELETE FROM entries WHERE key = ?", (key,))
        self._db.commit()
        try:
            self._path(key).unlink()
        except FileNotFoundError:
            pass
        except OSError as e:
            logger.warning("Cache: could not remove entry file: %s", e)

    def get(self, key: str) -> Optional[List[dict]]:
        if not self._valid_key(key):
            return None
        with self._lock:
            row = self._db.execute(
                "SELECT created_at FROM entries WHERE key = ?", (key,)
            ).fetchone()
            if row is None:
                return None
            now = time.time()
            if now - row[0] > self.ttl_seconds:
                self._delete(key)
                return None
            try:
                with open(self._path(key), "r", encoding="utf-8") as f:
                    events = [json.loads(line) for line in f if line.strip()]
                if not events or events[-1].get("type") != "done":
                    raise ValueError("incomplete entry")
            except (OSError, ValueError) as e:
                logger.warning("Cache: dropping unreadable entry: %s", type(e).__name__)
                self._delete(key)
                return None
            self._db.execute("UPDATE entries SET last_access = ? WHERE key = ?", (now, key))
            self._db.commit()
            return events

    def try_claim(self, key: str, owner: str) -> bool:
        """Atomically claim a key for building. True only for the single winner."""
        if not self._valid_key(key):
            return False
        now = time.time()
        with self._lock:
            cur = self._db.execute(
                "INSERT OR IGNORE INTO claims (key, owner, started_at, heartbeat_at) VALUES (?, ?, ?, ?)",
                (key, owner, now, now),
            )
            self._db.commit()
            return cur.rowcount == 1

    def claim_state(self, key: str) -> Optional[Tuple[str, float]]:
        """None if unclaimed, else ("building", seconds since last heartbeat)."""
        if not self._valid_key(key):
            return None
        with self._lock:
            row = self._db.execute("SELECT heartbeat_at FROM claims WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        return ("building", max(0.0, time.time() - row[0]))

    def claim_info(self, key: str) -> Optional[Tuple[str, float]]:
        """None if unclaimed, else (owner, seconds since last heartbeat)."""
        if not self._valid_key(key):
            return None
        with self._lock:
            row = self._db.execute("SELECT owner, heartbeat_at FROM claims WHERE key = ?", (key,)).fetchone()
        if row is None:
            return None
        return (row[0], max(0.0, time.time() - row[1]))

    def heartbeat(self, key: str, owner: str) -> bool:
        with self._lock:
            cur = self._db.execute(
                "UPDATE claims SET heartbeat_at = ? WHERE key = ? AND owner = ?",
                (time.time(), key, owner),
            )
            self._db.commit()
            return cur.rowcount == 1

    def take_over_stale(self, key: str, owner: str, stale_after_s: float) -> bool:
        """Become owner if the current owner's heartbeat is older than stale_after_s. Exclusive."""
        now = time.time()
        with self._lock:
            cur = self._db.execute(
                "UPDATE claims SET owner = ?, started_at = ?, heartbeat_at = ? "
                "WHERE key = ? AND heartbeat_at < ?",
                (owner, now, now, key, now - stale_after_s),
            )
            self._db.commit()
            return cur.rowcount == 1

    def release_claim(self, key: str, owner: str) -> None:
        with self._lock:
            self._db.execute("DELETE FROM claims WHERE key = ? AND owner = ?", (key, owner))
            self._db.commit()

    def put(self, key: str, events: List[dict], owner: Optional[str] = None) -> bool:
        if not self._valid_key(key) or not events:
            return False
        if not isinstance(events[-1], dict) or events[-1].get("type") != "done":
            return False
        data = ("\n".join(json.dumps(e, separators=(",", ":")) for e in events) + "\n").encode("utf-8")
        if len(data) > MAX_ENTRY_BYTES or len(data) > self.max_bytes:
            logger.info("Cache: entry too large (%d bytes), not stored", len(data))
            return False
        with self._lock:
            fd, tmp = tempfile.mkstemp(dir=str(self.dir), suffix=".tmp")
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(data)
                os.replace(tmp, self._path(key))
            except OSError as e:
                logger.warning("Cache: write failed: %s", e)
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                return False
            now = time.time()
            self._db.execute(
                "INSERT OR REPLACE INTO entries (key, path, size, created_at, last_access) "
                "VALUES (?, ?, ?, ?, ?)",
                (key, self._path(key).name, len(data), now, now),
            )
            if owner is not None:
                self._db.execute("DELETE FROM claims WHERE key = ? AND owner = ?", (key, owner))
            self._db.commit()
            self._evict(keep=key)
            return True

    def open_partial(self, key: str, owner: str) -> Optional[BinaryIO]:
        """Open (truncating) the growing .partial file for a key this owner has claimed."""
        path = self.partial_path(key)
        if path is None:
            return None
        with self._lock:
            row = self._db.execute("SELECT owner FROM claims WHERE key = ?", (key,)).fetchone()
            if row is None or row[0] != owner:
                return None
            try:
                # Unlink rather than truncate: readers of a taken-over build keep their old inode intact
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    pass
                return open(path, "xb")
            except OSError as e:
                logger.warning("Cache: could not open partial: %s", e)
                return None

    @staticmethod
    def append(handle: BinaryIO, line: bytes) -> None:
        """Write one whole NDJSON line and flush so tailing readers see it."""
        if not line.endswith(b"\n"):
            line += b"\n"
        handle.write(line)
        handle.flush()

    def promote(self, key: str, owner: str) -> bool:
        """Rename .partial to the final entry and index it. Caller must have verified a clean done."""
        path = self.partial_path(key)
        if path is None:
            return False
        with self._lock:
            row = self._db.execute("SELECT owner FROM claims WHERE key = ?", (key,)).fetchone()
            if row is None or row[0] != owner:
                logger.info("Cache: promote skipped; claim no longer owned")
                return False
            try:
                size = path.stat().st_size
                if size == 0 or size > MAX_ENTRY_BYTES or size > self.max_bytes:
                    logger.info("Cache: partial not promotable (%d bytes)", size)
                    path.unlink(missing_ok=True)
                    self._db.execute("DELETE FROM claims WHERE key = ? AND owner = ?", (key, owner))
                    self._db.commit()
                    return False
                os.replace(path, self._path(key))
            except OSError as e:
                logger.warning("Cache: promote failed: %s", e)
                return False
            now = time.time()
            self._db.execute(
                "INSERT OR REPLACE INTO entries (key, path, size, created_at, last_access) "
                "VALUES (?, ?, ?, ?, ?)",
                (key, self._path(key).name, size, now, now),
            )
            self._db.execute("DELETE FROM claims WHERE key = ? AND owner = ?", (key, owner))
            self._db.commit()
            self._evict(keep=key)
            return True

    def discard_partial(self, key: str, owner: str) -> bool:
        """Remove the .partial file and release this owner's claim. No-op unless owner holds the claim."""
        path = self.partial_path(key)
        if path is None:
            return False
        with self._lock:
            row = self._db.execute("SELECT owner FROM claims WHERE key = ?", (key,)).fetchone()
            if row is None or row[0] != owner:
                return False
            try:
                path.unlink(missing_ok=True)
            except OSError as e:
                logger.warning("Cache: could not remove partial: %s", e)
            self._db.execute("DELETE FROM claims WHERE key = ? AND owner = ?", (key, owner))
            self._db.commit()
            return True

    def _evict(self, keep: str) -> None:
        total = self._db.execute("SELECT COALESCE(SUM(size), 0) FROM entries").fetchone()[0]
        if total <= self.max_bytes:
            return
        rows = self._db.execute(
            "SELECT key, size FROM entries WHERE key != ? "
            "AND key NOT IN (SELECT key FROM claims) ORDER BY last_access ASC", (keep,)
        ).fetchall()
        for key, size in rows:
            if total <= self.max_bytes:
                break
            self._delete(key)
            total -= size

    def close(self) -> None:
        with self._lock:
            self._db.close()
