"""
ElevenLabs TTS Service

Section 8: Text-to-Speech (ElevenLabs)
Generates audio from text using ElevenLabs API with parallel processing.
"""

import logging
import asyncio
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Tuple
from dataclasses import dataclass

import requests
from elevenlabs import Voice, VoiceSettings
from elevenlabs.api.error import APIError, AuthorizationError, RateLimitError

from backend.config import settings

logger = logging.getLogger(__name__)

# Base delay for exponential backoff between retries (1s, 2s, 4s, ... plus jitter)
RETRY_BASE_DELAY_SECONDS = 1.0
# Concurrency-limit errors are retried on their own schedule (not TTS_MAX_RETRIES)
CONCURRENCY_MAX_EXTRA_RETRIES = 8
CONCURRENCY_BASE_DELAY_SECONDS = 2.0
CONCURRENCY_MAX_DELAY_SECONDS = 20.0
# Past this many seconds from batch start, concurrency errors stop being retried
CONCURRENCY_RETRY_WINDOW_SECONDS = 90.0

TTS_MODEL_ID = "eleven_v4_turbo"
TTS_VOICE_SETTINGS = {"stability": 0.5, "similarity_boost": 0.75}
TTS_OUTPUT_FORMAT = "mp3_44100_128"
ELEVENLABS_TTS_URL = "https://api.elevenlabs.io/v1/text-to-speech/{voice_id}?output_format=" + TTS_OUTPUT_FORMAT
VOICE_ID_PATTERN = re.compile(r"^[A-Za-z0-9]{1,64}$")
MAX_TEXT_CHARS_PER_LINE = 2000
MAX_ERROR_BODY_BYTES = 64_000
MAX_NEIGHBOUR_CONTEXT_CHARS = 300
_AUDIO_TAG_PATTERN = re.compile(r"\[[^\]]*\]")


def is_mp3(data: bytes) -> bool:
    """MP3 files start with an ID3 tag or an MPEG frame sync."""
    return data[:3] == b"ID3" or (len(data) > 1 and data[0] == 0xFF and data[1] & 0xE0 == 0xE0)


def _read_limited(response: requests.Response, limit: int) -> bytes:
    """Read a streamed body, failing once it passes `limit` bytes."""
    chunks, total = [], 0
    for chunk in response.iter_content(chunk_size=65536):
        total += len(chunk)
        if total > limit:
            raise APIError(f"Response larger than {limit} bytes", "response_too_large")
        chunks.append(chunk)
    return b"".join(chunks)


def _raise_api_error(response: requests.Response) -> None:
    """Raise the SDK's error types, parsed the same way the SDK does."""
    error = json.loads(_read_limited(response, MAX_ERROR_BODY_BYTES))  # JSONDecodeError is retryable
    detail = error.get("detail") if isinstance(error, dict) else None
    if isinstance(detail, dict):
        message, status = str(detail.get("message", "")), str(detail.get("status", ""))
    else:
        message, status = str(error)[:500], str(response.status_code)
    if response.status_code == 401 and status == "quota_exceeded":
        raise RateLimitError(message)
    if response.status_code == 401 and status == "needs_authorization":
        raise AuthorizationError(message)
    raise APIError(message, status)


def _clean_context(text: Optional[str], keep_end: bool) -> Optional[str]:
    """Strip [audio tags] and "..."-only leftovers; cap length. None when empty."""
    if not text:
        return None
    cleaned = " ".join(_AUDIO_TAG_PATTERN.sub(" ", text).split())
    if not re.sub(r"[.\u2026\s]", "", cleaned):
        return None
    if len(cleaned) > MAX_NEIGHBOUR_CONTEXT_CHARS:
        cleaned = cleaned[-MAX_NEIGHBOUR_CONTEXT_CHARS:] if keep_end else cleaned[:MAX_NEIGHBOUR_CONTEXT_CHARS]
    return cleaned


def generate(
    text: str,
    voice: Voice,
    model: str,
    api_key: str,
    previous_text: Optional[str] = None,
    next_text: Optional[str] = None,
) -> bytes:
    """
    Call ElevenLabs text-to-speech and return MP3 bytes.

    Used instead of the SDK's generate(), which has no timeout or size limit.
    The response is treated as untrusted: no redirects (the API key would be
    re-sent), bounded time and size, and it must actually be MP3 before
    ffmpeg ever decodes it.
    """
    if not VOICE_ID_PATTERN.match(voice.voice_id or ""):
        raise ValueError("Invalid ElevenLabs voice ID")
    if len(text) > MAX_TEXT_CHARS_PER_LINE:
        raise ValueError(f"Text longer than {MAX_TEXT_CHARS_PER_LINE} characters")

    payload = {
        "text": text,
        "model_id": model,
        "voice_settings": voice.settings.model_dump() if voice.settings else None,
    }
    if previous_text:
        payload["previous_text"] = previous_text
    if next_text:
        payload["next_text"] = next_text
    with requests.post(
        ELEVENLABS_TTS_URL.format(voice_id=voice.voice_id),
        headers={"xi-api-key": api_key, "Accept": "audio/mpeg"},
        json=payload,
        timeout=(5, settings.EXTERNAL_API_TIMEOUT_SECONDS),
        stream=True,
        allow_redirects=False,
    ) as response:
        if 300 <= response.status_code < 400:
            raise APIError("Unexpected redirect from ElevenLabs", "invalid_response")
        if response.status_code != 200:
            _raise_api_error(response)
        content_type = response.headers.get("Content-Type", "")
        if not content_type.startswith("audio/"):
            raise APIError(f"Unexpected content type {content_type!r}", "invalid_response")
        audio = _read_limited(response, settings.TTS_MAX_AUDIO_BYTES)

    if not is_mp3(audio):
        raise APIError("Response is not MP3 audio", "invalid_response")
    return audio


def _is_retryable(error: Exception) -> bool:
    """
    Whether a TTS failure is worth retrying.

    Retry: rate limiting / busy server / 5xx, network errors, and non-JSON
    error pages (the SDK fails parsing those with JSONDecodeError).
    Don't retry: quota exceeded (the SDK's RateLimitError is HTTP 401
    'quota_exceeded' - out of credits), authorization errors, and other API
    errors such as an invalid voice.

    ElevenLabs' exact status strings for "too many requests" aren't documented
    in this SDK version, so status text mentioning rate/concurrent/busy counts
    as retryable, as do numeric 429 and 5xx statuses.
    """
    if isinstance(error, (RateLimitError, AuthorizationError)):
        return False
    if isinstance(error, APIError):
        status = str(error.status).lower()
        if status.isdigit():
            return status == "429" or status.startswith("5")
        return any(word in status for word in ("rate", "concurrent", "busy"))
    return isinstance(error, (requests.exceptions.ConnectionError,
                              requests.exceptions.Timeout,
                              json.JSONDecodeError))


class Overlay(tuple):
    """(mp3_bytes, intensity) pair that also carries placement and hits.

    Still unpacks as a 2-tuple, so plain (data, intensity) overlays stay valid.
    """

    def __new__(cls, data: bytes, intensity: str = "normal", placement: Optional[str] = None, hits: int = 1):
        self = super().__new__(cls, (data, intensity))
        self.placement = placement
        self.hits = hits
        return self


@dataclass
class TTSResult:
    """
    Structured TTS result for a single text-to-speech conversion.
    
    Section 8.1: Each text bubble → individual audio clip
    """
    text: str
    audio_bytes: bytes
    reading_order: int
    voice_id: str
    optional: bool = False  # e.g. sound effects: skipped, not fatal, if they can't be decoded
    overlays: tuple = ()  # Overlay / (mp3_bytes, intensity) entries mixed around this line by the stitcher
    intensity: str = "normal"  # loudness tier for standalone optional (SFX) clips
    pause_before_ms: Optional[int] = None  # silence before this clip; None = stitcher default
    
    def __post_init__(self):
        """Validate audio bytes."""
        if not isinstance(self.audio_bytes, bytes):
            raise TypeError("audio_bytes must be bytes")


class ElevenLabsTTSService:
    """
    ElevenLabs TTS service.
    
    Section 8.1: TTS Strategy
    - Send text bubbles in parallel batches
    - Respect API rate limits
    - Each text bubble → individual audio clip
    """
    
    def __init__(self, api_key: Optional[str] = None, voice_id: Optional[str] = None):
        """
        Initialize ElevenLabs TTS service.
        
        Args:
            api_key: ElevenLabs API key (defaults to settings)
            voice_id: Default voice ID (defaults to settings)
        """
        configured = settings.ELEVENLABS_API_KEY
        # SecretStr in settings; plain str also accepted (tests, overrides)
        self.api_key = api_key or getattr(configured, "get_secret_value", lambda: configured)()
        self.voice_id = voice_id or settings.ELEVENLABS_VOICE_ID
        
        if not settings.ELEVENLABS_CONFIGURED:
            logger.warning(
                "ElevenLabs API not configured. "
                "Set ELEVENLABS_API_KEY and ELEVENLABS_VOICE_ID in .env"
            )
        else:
            logger.info(f"ElevenLabs TTS service initialized with voice: {self.voice_id}")
    
    def generate_speech(
        self,
        text: str,
        voice_id: Optional[str] = None,
        reading_order: int = 1,
        previous_text: Optional[str] = None,
        next_text: Optional[str] = None
    ) -> TTSResult:
        """
        Generate speech from text (synchronous).
        
        Section 8.1: Each text bubble → individual audio clip
        
        Args:
            text: Text to convert to speech
            voice_id: Voice ID (defaults to instance voice_id)
            reading_order: Reading order position
            previous_text: Unspoken context from the line before (continuity)
            next_text: Unspoken context from the line after (continuity)
            
        Returns:
            TTSResult with audio bytes
            
        Raises:
            ValueError: If TTS not configured or text is empty
        """
        if not self.api_key or not self.voice_id:
            raise ValueError(
                "ElevenLabs API not configured. "
                "Set ELEVENLABS_API_KEY and ELEVENLABS_VOICE_ID in .env"
            )
        
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")
        
        voice_id = voice_id or self.voice_id
        
        logger.info(f"Generating speech for: '{text[:50]}...' (order: {reading_order})")
        
        try:
            # Generate audio using ElevenLabs
            context = {}
            if previous_text:
                context["previous_text"] = previous_text
            if next_text:
                context["next_text"] = next_text
            audio_bytes = generate(
                text=text,
                voice=Voice(
                    voice_id=voice_id,
                    settings=VoiceSettings(**TTS_VOICE_SETTINGS)
                ),
                model=TTS_MODEL_ID,
                api_key=self.api_key,
                **context
            )
            
            # Convert generator to bytes if needed
            if not isinstance(audio_bytes, bytes):
                audio_bytes = b''.join(audio_bytes)
            
            logger.info(f"Generated {len(audio_bytes)} bytes of audio")
            
            return TTSResult(
                text=text,
                audio_bytes=audio_bytes,
                reading_order=reading_order,
                voice_id=voice_id
            )
            
        except Exception as e:
            logger.error(f"TTS generation failed for text '{text[:50]}...': {e}")
            raise
    
    async def generate_speech_async(
        self,
        text: str,
        voice_id: Optional[str] = None,
        reading_order: int = 1,
        executor: Optional[ThreadPoolExecutor] = None,
        previous_text: Optional[str] = None,
        next_text: Optional[str] = None
    ) -> TTSResult:
        """
        Generate speech asynchronously (for parallel processing).

        Args:
            text: Text to convert to speech
            voice_id: Voice ID (defaults to instance voice_id)
            reading_order: Reading order position
            executor: Thread pool to run the blocking SDK call in. Defaults to
                asyncio's shared pool, which only has min(32, CPUs + 4) threads.
            previous_text: Unspoken context from the line before
            next_text: Unspoken context from the line after

        Returns:
            TTSResult with audio bytes
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            executor,
            self.generate_speech,
            text,
            voice_id,
            reading_order,
            previous_text,
            next_text
        )

    async def generate_speech_batch(
        self,
        texts: List[str],
        voice_id: Optional[str] = None,
        max_parallel: Optional[int] = None,
        limiter: Optional[asyncio.Semaphore] = None,
        voice_ids: Optional[List[Optional[str]]] = None
    ) -> List[TTSResult]:
        """
        Generate speech for multiple texts in parallel.

        Section 8.1: Send text bubbles in parallel batches
        Section 8.1: Respect API rate limits

        Args:
            texts: List of text strings to convert (in reading order)
            voice_id: Voice ID (defaults to instance voice_id)
            max_parallel: Parallel request limit (defaults to the setting)
            limiter: Shared semaphore replacing the internal one
            voice_ids: Optional per-line voices (None entry = voice_id)

        Returns:
            List of TTSResult objects in reading order (failed clips omitted;
            use generate_speech_batch_detailed to find out which)

        Raises:
            ValueError: If TTS not configured
        """
        results, _ = await self.generate_speech_batch_detailed(
            texts, voice_id, max_parallel, limiter, voice_ids
        )
        return results

    async def generate_speech_batch_detailed(
        self,
        texts: List[str],
        voice_id: Optional[str] = None,
        max_parallel: Optional[int] = None,
        limiter: Optional[asyncio.Semaphore] = None,
        voice_ids: Optional[List[Optional[str]]] = None
    ) -> Tuple[List[TTSResult], List[int]]:
        """
        Generate speech for multiple texts in parallel, with retries.

        Runs up to ELEVENLABS_MAX_PARALLEL_REQUESTS calls at once on a
        dedicated thread pool of that size. Retryable failures (rate limit,
        busy, 5xx, network) are retried up to TTS_MAX_RETRIES times with
        exponential backoff; the parallel slot is released while waiting.

        Args:
            texts: List of text strings to convert (in reading order)
            voice_id: Voice ID (defaults to instance voice_id)
            max_parallel: Parallel request limit (defaults to the setting)
            limiter: Shared semaphore; when given it replaces the internal
                one and max_parallel only sizes the thread pool
            voice_ids: Optional per-line voices, same length as texts; a None
                or invalid entry uses voice_id

        Returns:
            (results in reading order, 1-based reading orders that still
            failed after retries)

        Raises:
            ValueError: If TTS not configured or voice_ids length differs from texts
        """
        if not self.api_key or not self.voice_id:
            raise ValueError("ElevenLabs API not configured")

        if voice_ids is not None and len(voice_ids) != len(texts):
            raise ValueError(
                f"voice_ids length ({len(voice_ids)}) does not match texts length ({len(texts)})"
            )

        if not texts:
            return [], []

        batch_voice = voice_id or self.voice_id
        line_voices: List[str] = []
        for idx in range(len(texts)):
            vid = voice_ids[idx] if voice_ids is not None else None
            if vid is None:
                line_voices.append(batch_voice)
            elif VOICE_ID_PATTERN.match(vid):
                line_voices.append(vid)
            else:
                logger.warning(f"Invalid voice id for line {idx + 1}; using batch voice")
                line_voices.append(batch_voice)

        max_parallel = max(1, settings.ELEVENLABS_MAX_PARALLEL_REQUESTS if max_parallel is None else max_parallel)
        max_retries = max(0, settings.TTS_MAX_RETRIES)
        logger.info(
            f"Generating speech for {len(texts)} text bubbles, "
            f"{max_parallel} in parallel, up to {max_retries} retries each"
        )

        use_context = settings.TTS_NEIGHBOUR_CONTEXT
        previous_texts: List[Optional[str]] = [None] * len(texts)
        next_texts: List[Optional[str]] = [None] * len(texts)
        if use_context:
            for idx in range(len(texts)):
                if idx > 0:
                    previous_texts[idx] = _clean_context(texts[idx - 1], keep_end=True)
                if idx + 1 < len(texts):
                    next_texts[idx] = _clean_context(texts[idx + 1], keep_end=False)

        semaphore = limiter if limiter is not None else asyncio.Semaphore(max_parallel)
        concurrency_deadline = time.monotonic() + CONCURRENCY_RETRY_WINDOW_SECONDS

        async def generate_with_retries(text: str, order: int, executor) -> TTSResult:
            attempt = 0
            concurrency_attempt = 0
            while True:
                async with semaphore:
                    try:
                        return await self.generate_speech_async(
                            text,
                            line_voices[order - 1],
                            order,
                            executor,
                            previous_texts[order - 1],
                            next_texts[order - 1],
                        )
                    except Exception as e:
                        if not _is_retryable(e):
                            raise
                        if "concurrent" in str(e).lower():
                            if (
                                concurrency_attempt >= CONCURRENCY_MAX_EXTRA_RETRIES
                                or time.monotonic() >= concurrency_deadline
                            ):
                                raise
                            delay = min(
                                CONCURRENCY_BASE_DELAY_SECONDS * (2 ** concurrency_attempt),
                                CONCURRENCY_MAX_DELAY_SECONDS,
                            ) + random.random()
                            concurrency_attempt += 1
                            n = concurrency_attempt
                        else:
                            if attempt >= max_retries:
                                raise
                            delay = RETRY_BASE_DELAY_SECONDS * (2 ** attempt) * (1 + random.random() * 0.5)
                            attempt += 1
                            n = attempt
                        error = e
                # Back off outside the semaphore so other lines keep using the slot
                logger.warning(
                    f"Text {order} attempt {n} failed ({error}); retrying in {delay:.1f}s"
                )
                await asyncio.sleep(delay)

        # Dedicated pool so the parallel setting is actually reachable on small machines
        with ThreadPoolExecutor(max_workers=max_parallel, thread_name_prefix="tts") as executor:
            results = await asyncio.gather(
                *(generate_with_retries(text, idx + 1, executor) for idx, text in enumerate(texts)),
                return_exceptions=True
            )

        valid_results, failed = [], []
        for idx, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"Text {idx + 1} failed: {result}")
                failed.append(idx + 1)
            else:
                valid_results.append(result)

        # Sort by reading order to ensure correct sequence
        valid_results.sort(key=lambda r: r.reading_order)

        logger.info(f"Successfully generated {len(valid_results)}/{len(texts)} audio clips")
        if failed:
            logger.warning(f"Missing audio for lines {failed} after retries")
        return valid_results, failed
    
    def generate_speech_batch_sync(
        self,
        texts: List[str],
        voice_id: Optional[str] = None
    ) -> List[TTSResult]:
        """
        Synchronous wrapper for batch generation.
        
        Args:
            texts: List of text strings to convert
            voice_id: Voice ID (defaults to instance voice_id)
            
        Returns:
            List of TTSResult objects in reading order
        """
        return asyncio.run(self.generate_speech_batch(texts, voice_id))
