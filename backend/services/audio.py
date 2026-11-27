"""
Audio Stitching Service

Section 9: Audio Stitching
Combines individual audio clips into a single MP3 file with pauses.
"""

import logging
import io
import os
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Tuple
from pydub import AudioSegment

from backend.config import settings
from backend.services.tts import TTSResult, is_mp3

logger = logging.getLogger(__name__)

# Each MP3 decode runs as its own ffmpeg process; threads just wait on it,
# so a small pool decodes several clips at once.
DECODE_WORKERS = min(8, os.cpu_count() or 1)

# Longest clip decoded; anything past this is cut off. A long line is ~40 s, so
# this only matters for a bad TTS response (keeps decoded PCM bounded).
MAX_CLIP_SECONDS = 180

# SFX level relative to the speech reference (mean dBFS of required clips)
SFX_OFFSET_DB = {"soft": -14, "normal": -8, "loud": -3}
SFX_PEAK_CEILING_DBFS = -1.0
DEFAULT_SPEECH_DBFS = -20.0
OVERLAY_LEAD_MS = 200  # overlay starts this long before its line
OVERLAY_SPACING_MS = 250  # extra overlays on the same line
OVERLAY_FADE_MS = 100  # fade-out when cut at the window end


class AudioStitchingTimeoutError(Exception):
    """Raised when audio stitching times out."""
    pass


class AudioStitcher:
    """
    Audio stitching engine for combining TTS clips.
    
    Section 9: Audio Stitching
    - Stitch all audio clips into one MP3 file
    - Insert pauses between text bubbles
    - Maintain original reading order
    """
    
    def __init__(self, pause_duration_ms: Optional[int] = None, output_format: Optional[str] = None):
        """
        Initialize audio stitcher.
        
        Args:
            pause_duration_ms: Pause duration between clips in milliseconds
            output_format: Output format (currently only 'mp3' supported)
        """
        self.pause_duration_ms = pause_duration_ms or settings.AUDIO_PAUSE_DURATION_MS
        self.output_format = output_format or settings.AUDIO_OUTPUT_FORMAT
        logger.info(f"AudioStitcher initialized with {self.pause_duration_ms}ms pause and {self.output_format} format")

    def stitch_audio_clips(
        self,
        tts_results: List[TTSResult],
        output_format: str = "mp3"
    ) -> bytes:
        """
        Stitch multiple TTS results into a single audio file.
        
        Section 9: Stitch all audio clips into one MP3 file
        Section 9: Insert pauses between text bubbles
        Section 9: Maintain original reading order
        
        Args:
            tts_results: List of TTSResult objects
            output_format: Output format ('mp3' only supported currently)
            
        Returns:
            Stitched audio as bytes

        Raises:
            ValueError: If tts_results is empty or invalid
        """
        output_bytes, _ = self.stitch_audio_clips_with_duration(tts_results, output_format)
        return output_bytes

    def stitch_audio_clips_with_duration(
        self,
        tts_results: List[TTSResult],
        output_format: str = "mp3"
    ) -> Tuple[bytes, int]:
        """
        Stitch TTS clips into one MP3 and return it with its duration.

        Each clip is decoded exactly once (in parallel, since every decode is
        an ffmpeg subprocess), converted to one common format, and joined in a
        single pass - repeated `+=` would copy the growing audio every time.

        Args:
            tts_results: List of TTSResult objects
            output_format: Output format ('mp3' only supported currently)

        Returns:
            (stitched audio bytes, duration in milliseconds including pauses)

        Raises:
            ValueError: If tts_results is empty or the format is unsupported
        """
        if not tts_results:
            raise ValueError("Cannot stitch empty list of TTS results")

        if output_format != "mp3":
            raise ValueError(f"Unsupported output format: {output_format}. Only 'mp3' is supported.")

        logger.info(f"Stitching {len(tts_results)} audio clips with {self.pause_duration_ms}ms pauses")

        # Sort by reading order to ensure correct sequence
        sorted_results = sorted(tts_results, key=lambda r: r.reading_order)

        def decode_clip(data, label, optional):
            try:
                if not is_mp3(data):
                    raise ValueError(f"{label} is not MP3 audio")
                return AudioSegment.from_file(io.BytesIO(data), format="mp3", duration=MAX_CLIP_SECONDS)
            except Exception as e:
                if optional:
                    logger.warning(f"Skipping optional {label}: {type(e).__name__}")
                    return None
                if not isinstance(e, ValueError):
                    logger.error(f"Failed to load audio for {label}: {e}")
                raise

        def decode(indexed_result):
            idx, result = indexed_result
            logger.debug(f"Decoding clip {idx + 1}/{len(sorted_results)}: order={result.reading_order}")
            return decode_clip(result.audio_bytes, f"clip {idx + 1}", getattr(result, "optional", False))

        def decode_overlay(job):
            idx, data, intensity = job
            return idx, decode_clip(data, f"overlay for clip {idx + 1}", True), intensity

        overlay_jobs = [
            (idx, data, intensity)
            for idx, result in enumerate(sorted_results)
            for data, intensity in (getattr(result, "overlays", ()) or ())
        ]

        # map() keeps input order; the first decode error propagates
        with ThreadPoolExecutor(max_workers=min(DECODE_WORKERS, len(sorted_results))) as pool:
            decoded = list(pool.map(decode, enumerate(sorted_results)))
            overlay_decoded = list(pool.map(decode_overlay, overlay_jobs)) if overlay_jobs else []

        kept = [(idx, seg) for idx, seg in enumerate(decoded) if seg is not None]
        if not kept:
            raise ValueError("No decodable audio clips to stitch")
        segments = [seg for _, seg in kept]

        # Common format (the first clip's) so raw frames can be joined directly
        first = segments[0]
        frame_rate, channels, sample_width = first.frame_rate, first.channels, first.sample_width

        def normalize(segment: AudioSegment) -> AudioSegment:
            if segment.frame_rate != frame_rate:
                segment = segment.set_frame_rate(frame_rate)
            if segment.channels != channels:
                segment = segment.set_channels(channels)
            if segment.sample_width != sample_width:
                segment = segment.set_sample_width(sample_width)
            return segment

        silence = normalize(AudioSegment.silent(duration=self.pause_duration_ms, frame_rate=frame_rate))

        has_sfx = any(sorted_results[idx].optional for idx, _ in kept) or any(
            seg is not None for _, seg, _ in overlay_decoded
        )
        speech_ref = DEFAULT_SPEECH_DBFS
        if has_sfx:
            speech_ref = self._speech_reference_dbfs(
                [seg for idx, seg in kept if not sorted_results[idx].optional]
            )

        def leveled(segment: AudioSegment, intensity: str) -> Optional[AudioSegment]:
            """Scale an SFX clip relative to speech, peak-capped; None if silent."""
            peak = segment.max_dBFS
            if segment.dBFS == float("-inf") or peak == float("-inf"):
                return None
            gain = speech_ref - segment.dBFS + SFX_OFFSET_DB.get(intensity, SFX_OFFSET_DB["normal"])
            gain = min(gain, SFX_PEAK_CEILING_DBFS - peak)
            return segment.apply_gain(gain)

        parts = []
        part_bounds = []  # (start_byte, end_byte) of each kept clip in the joined data
        offset = 0
        for pos, (idx, segment) in enumerate(kept):
            segment = normalize(segment)
            if sorted_results[idx].optional:
                segment = leveled(segment, getattr(sorted_results[idx], "intensity", "normal")) or segment
            raw = segment.raw_data
            parts.append(raw)
            part_bounds.append((offset, offset + len(raw)))
            offset += len(raw)
            if pos < len(kept) - 1:
                parts.append(silence.raw_data)
                offset += len(silence.raw_data)

        data = b"".join(parts)

        overlays_by_idx = {}
        for idx, seg, intensity in overlay_decoded:
            if seg is not None:
                overlays_by_idx.setdefault(idx, []).append((seg, intensity))

        if overlays_by_idx:
            buf = bytearray(data)
            frame_bytes = sample_width * channels
            pause_bytes = len(silence.raw_data)
            last_pos = len(kept) - 1
            for pos, (idx, _) in enumerate(kept):
                items = overlays_by_idx.get(idx)
                if not items:
                    continue
                start, end = part_bounds[pos]
                pre_bytes = pause_bytes if pos > 0 else 0
                post_bytes = pause_bytes if pos < last_pos else 0
                win_start, win_end = start - pre_bytes, end + post_bytes
                window = AudioSegment(
                    data=bytes(buf[win_start:win_end]),
                    sample_width=sample_width, frame_rate=frame_rate, channels=channels,
                )
                pre_ms = self.pause_duration_ms if pos > 0 else 0
                for n, (seg, intensity) in enumerate(items):
                    shaped = leveled(normalize(seg), intensity)
                    if shaped is None:
                        continue
                    at = max(0, pre_ms - OVERLAY_LEAD_MS) + n * OVERLAY_SPACING_MS
                    room = len(window) - at
                    if room <= 0:
                        continue
                    if len(shaped) > room:
                        shaped = shaped[:room].fade_out(min(OVERLAY_FADE_MS, room))
                    window = window.overlay(shaped, position=at)
                mixed = window.raw_data
                mixed = mixed[: win_end - win_start]
                mixed = mixed[: len(mixed) - len(mixed) % frame_bytes]
                buf[win_start:win_start + len(mixed)] = mixed
            data = bytes(buf)

        combined_audio = AudioSegment(
            data=data,
            sample_width=sample_width,
            frame_rate=frame_rate,
            channels=channels
        )

        # Export to MP3 bytes
        output_buffer = io.BytesIO()
        combined_audio.export(output_buffer, format=output_format)
        output_bytes = output_buffer.getvalue()

        duration_ms = len(combined_audio)  # pydub duration is in milliseconds
        logger.info(f"Stitched audio: {len(output_bytes)} bytes, duration: {duration_ms / 1000:.2f}s")

        return output_bytes, duration_ms
    
    @staticmethod
    def _speech_reference_dbfs(segments: List[AudioSegment]) -> float:
        """Length-weighted mean dBFS of the speech clips (fallback if none/silent)."""
        total = weighted = 0.0
        for segment in segments:
            level = segment.dBFS
            if level == float("-inf") or len(segment) <= 0:
                continue
            total += len(segment)
            weighted += level * len(segment)
        return weighted / total if total else DEFAULT_SPEECH_DBFS

    def stitch_audio_clips_to_file(
        self,
        tts_results: List[TTSResult],
        output_path: str,
        output_format: Optional[str] = None
    ) -> str:
        """
        Stitch audio clips and save to file.
        
        Args:
            tts_results: List of TTSResult objects
            output_path: Path to save the output file
            output_format: Output format (inferred from path if None)
            
        Returns:
            Path to the saved file
        """
        # Infer format from file extension if not provided
        if output_format is None:
            output_format = output_path.split('.')[-1].lower()
        
        audio_bytes = self.stitch_audio_clips(tts_results, output_format)
        
        with open(output_path, 'wb') as f:
            f.write(audio_bytes)
        
        logger.info(f"Saved stitched audio to: {output_path}")
        return output_path
    
    def get_total_duration_ms(self, tts_results: List[TTSResult]) -> int:
        """
        Calculate total duration of stitched audio.
        
        Args:
            tts_results: List of TTSResult objects
            
        Returns:
            Total duration in milliseconds (including pauses)
        """
        if not tts_results:
            return 0
        
        total_duration_ms = 0
        
        for idx, result in enumerate(tts_results):
            # Load audio to get duration
            audio_segment = AudioSegment.from_mp3(io.BytesIO(result.audio_bytes))
            total_duration_ms += len(audio_segment)  # pydub duration is in milliseconds
            
            # Add pause duration (except after last clip)
            if idx < len(tts_results) - 1:
                total_duration_ms += self.pause_duration_ms
        
        logger.info(f"Total duration: {total_duration_ms}ms for {len(tts_results)} clips")
        
        return total_duration_ms
