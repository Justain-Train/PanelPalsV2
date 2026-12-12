"""Detached chapter builds: run to completion independent of any client, writing a growing .partial file.

Lives apart from routers/process.py (which would be a circular import); the router passes in
`make_events`, an async factory that does a fresh prep and returns the NDJSON line iterator.
"""
import asyncio
import json
import logging
from typing import AsyncIterator, Awaitable, Callable, Dict, Optional

from backend.config import settings
from backend.services.chapter_cache import ChapterCache

logger = logging.getLogger(__name__)

HEARTBEAT_SECONDS = 5.0
MAX_ATTEMPTS = 2  # one retry, only when nothing was written yet
_ERROR_LINE = (json.dumps({"type": "error", "message": "Processing failed"}, separators=(",", ":")) + "\n").encode()

_builds: Dict[str, "asyncio.Task"] = {}  # per worker: key -> running build
_build_clients: Dict[str, str] = {}  # key -> client id of the build's starter


class BuildBusy(Exception):
    """Too many concurrent builds on this worker."""


class ClientBusy(Exception):
    """This client already has its maximum concurrent builds on this worker."""


def active_build(key: str) -> Optional["asyncio.Task"]:
    task = _builds.get(key)
    return task if task is not None and not task.done() else None


async def _heartbeat(cache: ChapterCache, key: str, owner: str, build: Optional["asyncio.Task"] = None) -> None:
    try:
        while True:
            await asyncio.sleep(HEARTBEAT_SECONDS)
            try:
                alive = await asyncio.to_thread(cache.heartbeat, key, owner)
                if alive is False:
                    logger.warning("Build lost its claim; cancelling")
                    if build is not None:
                        build.cancel()
                    return
            except Exception as e:
                logger.warning("Build heartbeat failed: %s", type(e).__name__)
    except asyncio.CancelledError:
        pass


def start_build(
    cache: ChapterCache, key: str, owner: str,
    make_events: Callable[[], Awaitable[AsyncIterator[bytes]]],
    client: Optional[str] = None,
) -> "asyncio.Task":
    """Start a detached build for a key this owner has claimed. Raises BuildBusy at capacity.

    The caller must not release the claim afterwards; the build does that itself.
    """
    if len(_builds) >= max(1, int(settings.CHAPTER_BUILD_MAX_CONCURRENT)):
        raise BuildBusy()
    if client is not None:
        running = sum(1 for k, c in _build_clients.items() if c == client and k in _builds)
        if running >= max(1, int(settings.CHAPTER_BUILD_MAX_PER_CLIENT)):
            raise ClientBusy()
    task = asyncio.get_running_loop().create_task(_run(cache, key, owner, make_events))
    _builds[key] = task
    if client is not None:
        _build_clients[key] = client

    def _done(t: "asyncio.Task") -> None:
        if _builds.get(key) is t:
            del _builds[key]
            _build_clients.pop(key, None)

    task.add_done_callback(_done)
    return task


async def _run(cache, key, owner, make_events) -> None:
    hb = asyncio.ensure_future(_heartbeat(cache, key, owner, asyncio.current_task()))
    handle = None
    promoted = False
    try:
        handle = await asyncio.to_thread(cache.open_partial, key, owner)
        if handle is None:
            logger.warning("Chapter build: partial unavailable; aborting")
            return
        for attempt in range(MAX_ATTEMPTS):
            last = attempt == MAX_ATTEMPTS - 1
            outcome = await _attempt(cache, handle, make_events, last)
            if outcome == "retry":
                # Nothing was written; reuse the same file so followers that already opened it keep tailing it
                logger.warning("Chapter build failed before any chunk; retrying once")
                await asyncio.to_thread(_rewind, handle)
                continue
            if outcome == "clean":
                await asyncio.to_thread(handle.close)
                handle = None
                promoted = await asyncio.to_thread(cache.promote, key, owner)
            return
    except asyncio.CancelledError:
        logger.info("Chapter build cancelled")
        raise
    except Exception as e:
        logger.error("Chapter build crashed: %s", type(e).__name__)
    finally:
        hb.cancel()
        try:
            if handle is not None:
                try:
                    handle.close()
                except OSError:
                    pass
            if not promoted:
                await asyncio.shield(asyncio.to_thread(cache.discard_partial, key, owner))
        except BaseException as e:
            logger.warning("Chapter build cleanup failed: %s", type(e).__name__)
        try:
            await asyncio.shield(asyncio.to_thread(cache.release_claim, key, owner))
        except BaseException as e:
            logger.warning("Claim release failed: %s", type(e).__name__)


def _rewind(handle) -> None:
    handle.seek(0)
    handle.truncate()


async def _attempt(cache: ChapterCache, handle, make_events, last: bool) -> str:
    """Run one build into handle. Returns 'clean', 'failed' (terminal line written) or 'retry'."""
    wrote_chunk = False
    terminal = False  # a done/error line was written
    clean = False
    events = None
    try:
        events = await make_events()
        async for line in events:
            is_error = line.startswith(b'{"type":"error"')
            if is_error and not wrote_chunk and not last and b'"retryable":false' not in line:
                return "retry"
            await asyncio.to_thread(cache.append, handle, line)
            if is_error:
                terminal = True
                clean = False
            elif line.startswith(b'{"type":"chunk"'):
                wrote_chunk = True
            elif line.startswith(b'{"type":"done"'):
                terminal = True
                try:
                    done = json.loads(line)
                    clean = bool(done.get("chunk_count")) and not done.get("missing_lines") and not is_error
                except ValueError:
                    clean = False
        if not terminal:
            clean = False
    except asyncio.CancelledError:
        raise
    except Exception as e:
        logger.error("Chapter build attempt failed: %s", type(e).__name__)
        clean = False
        if not wrote_chunk and not last:
            return "retry"
    finally:
        aclose = getattr(events, "aclose", None)
        if aclose is not None:
            try:
                await aclose()
            except Exception:
                pass
    if clean:
        return "clean"
    if not terminal:
        try:
            await asyncio.to_thread(cache.append, handle, _ERROR_LINE)
        except OSError as e:
            logger.warning("Could not write error line: %s", type(e).__name__)
    return "failed"
