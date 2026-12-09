"""
Audio Stitching Service

Section 9: Audio Stitching
Combines individual audio clips into a single MP3 file with pauses.
"""

import logging
import io
import os
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Sequence, Tuple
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
OVERLAY_FADE_MS = 100  # fade-out when cut at the window end

# Ambience beds: level relative to the speech reference, dipped under speech
AMBIENCE_OFFSET_DB = -22
AMBIENCE_DUCK_DB = 4
AMBIENCE_MIN_BED_MS = 3000  # shorter beds loop too often to sound natural
AMBIENCE_LOOP_CROSSFADE_MS = 1500
AMBIENCE_FADE_MS = 2000  # scene fade in/out (clamped to a third of the scene)
AMBIENCE_DUCK_RAMP_MS = 150
AMBIENCE_RAMP_STEP_MS = 10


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
        output_format: str = "mp3",
        ambience: Optional[Sequence[Tuple[int, int, AudioSegment]]] = None,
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
        output_bytes, _ = self.stitch_audio_clips_with_duration(
            tts_results, output_format, ambience=ambience
        )
        return output_bytes

    def stitch_audio_clips_with_duration(
        self,
        tts_results: List[TTSResult],
        output_format: str = "mp3",
        ambience: Optional[Sequence[Tuple[int, int, AudioSegment]]] = None,
    ) -> Tuple[bytes, int]:
        """
        Stitch TTS clips into one MP3 and return it with its duration.

        Each clip is decoded exactly once (in parallel, since every decode is
        an ffmpeg subprocess), converted to one common format, and joined in a
        single pass - repeated `+=` would copy the growing audio every time.

        Args:
            tts_results: List of TTSResult objects
            output_format: Output format ('mp3' only supported currently)
            ambience: Optional (first_reading_order, last_reading_order, bed)
                per scene (inclusive); beds are looped, leveled, ducked under
                speech and mixed in without changing the total duration

        Returns:
            (stitched audio bytes, duration in milliseconds including pauses)

        Raises:
            ValueError: If tts_results is empty or the format is unsupported
        """
        output_bytes, duration_ms, _ = self.stitch_with_timeline(
            tts_results, output_format, ambience=ambience
        )
        return output_bytes, duration_ms

    def stitch_with_timeline(
        self,
        tts_results: List[TTSResult],
        output_format: str = "mp3",
        ambience: Optional[Sequence[Tuple[int, int, AudioSegment]]] = None,
    ) -> Tuple[bytes, int, List[Optional[Tuple[int, int]]]]:
        """
        Stitch like `stitch_audio_clips_with_duration` and also return a timeline.

        Returns:
            (audio bytes, duration in ms, timeline) where timeline has one entry
            per clip in reading-order-sorted order: (start_ms, end_ms) of the
            clip itself (excluding the pause before it), or None if an
            optional clip was skipped as undecodable.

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
            idx, data, intensity, placement, hits = job
            return idx, decode_clip(data, f"overlay for clip {idx + 1}", True), intensity, placement, hits

        overlay_jobs = [
            (idx, o[0], o[1], getattr(o, "placement", None), getattr(o, "hits", 1))
            for idx, result in enumerate(sorted_results)
            for o in (getattr(result, "overlays", ()) or ())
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

        silence_cache = {}

        def silence_for(duration_ms: int) -> AudioSegment:
            if duration_ms not in silence_cache:
                silence_cache[duration_ms] = normalize(
                    AudioSegment.silent(duration=duration_ms, frame_rate=frame_rate)
                )
            return silence_cache[duration_ms]

        # gap_ms[pos] = pause before kept clip pos (0 for the first); gap_ms[len(kept)] = 0 (after the last)
        gap_ms = [0]
        for idx, _ in kept[1:]:
            own = getattr(sorted_results[idx], "pause_before_ms", None)
            gap_ms.append(self.pause_duration_ms if own is None else max(0, int(own)))
        gap_ms.append(0)
        gap_bytes = [len(silence_for(ms).raw_data) if ms > 0 else 0 for ms in gap_ms]

        has_sfx = any(sorted_results[idx].optional for idx, _ in kept) or any(
            o[1] is not None for o in overlay_decoded
        )
        speech_ref = DEFAULT_SPEECH_DBFS
        if has_sfx or ambience:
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
                gap_raw = silence_for(gap_ms[pos + 1]).raw_data
                parts.append(gap_raw)
                offset += len(gap_raw)

        data = b"".join(parts)

        overlays_by_idx = {}
        for idx, seg, intensity, placement, hits in overlay_decoded:
            if seg is not None:
                overlays_by_idx.setdefault(idx, []).append((seg, intensity, placement, hits))

        if overlays_by_idx:
            buf = bytearray(data)
            frame_bytes = sample_width * channels
            for pos, (idx, _) in enumerate(kept):
                items = overlays_by_idx.get(idx)
                if not items:
                    continue
                start, end = part_bounds[pos]
                pre_bytes = gap_bytes[pos]
                post_bytes = gap_bytes[pos + 1]
                win_start, win_end = start - pre_bytes, end + post_bytes
                window = AudioSegment(
                    data=bytes(buf[win_start:win_end]),
                    sample_width=sample_width, frame_rate=frame_rate, channels=channels,
                )
                pre_ms = gap_ms[pos]
                line_ms = len(window) - pre_ms - gap_ms[pos + 1]
                min_gap_ms = int(settings.SFX_OVERLAP_MIN_GAP_MS)
                hit_ms = int(settings.SFX_HIT_SPACING_MS)
                prev_onset = None
                for seg, intensity, placement, hits in items:
                    shaped = leveled(normalize(seg), intensity)
                    if shaped is None:
                        continue
                    hits = max(1, int(hits or 1))
                    span = len(shaped) + (hits - 1) * hit_ms
                    # onset relative to the line start (negative = inside the preceding pause)
                    if placement == "before":
                        rel = -min(span, pre_ms)
                    elif placement == "under":
                        rel = int(line_ms * 0.3)
                    elif placement == "after":
                        rel = line_ms
                    else:
                        rel = -min(pre_ms, OVERLAY_LEAD_MS)
                    at = pre_ms + rel
                    if prev_onset is not None:
                        at = max(at, prev_onset + min_gap_ms)
                    for k in range(hits):
                        onset = at + k * hit_ms
                        room = len(window) - onset
                        if room <= 0:
                            break
                        piece = shaped
                        if len(piece) > room:
                            piece = piece[:room].fade_out(min(OVERLAY_FADE_MS, room))
                        window = window.overlay(piece, position=onset)
                        prev_onset = onset
                mixed = window.raw_data
                mixed = mixed[: win_end - win_start]
                mixed = mixed[: len(mixed) - len(mixed) % frame_bytes]
                buf[win_start:win_start + len(mixed)] = mixed
            data = bytes(buf)

        if ambience:
            data = self._mix_ambience(
                data, ambience, kept, sorted_results, part_bounds, gap_bytes,
                normalize, speech_ref, frame_rate, channels, sample_width,
            )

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

        bytes_per_ms = frame_rate * sample_width * channels / 1000
        timeline: List[Optional[Tuple[int, int]]] = [None] * len(sorted_results)
        for (idx, _), (b_start, b_end) in zip(kept, part_bounds):
            timeline[idx] = (round(b_start / bytes_per_ms), round(b_end / bytes_per_ms))

        return output_bytes, duration_ms, timeline
    
    @staticmethod
    def _mix_ambience(
        data, ambience, kept, sorted_results, part_bounds, gap_bytes,
        normalize, speech_ref, frame_rate, channels, sample_width,
    ) -> bytes:
        """Mix one ducked, looped bed per scene into the joined PCM data (same length)."""
        frame_bytes = sample_width * channels
        buf = bytearray(data)

        def ms_of(nbytes: int) -> int:
            return int(round(nbytes / frame_bytes / frame_rate * 1000))

        duck_db = float(settings.AMBIENCE_DUCK_DB)
        for first_order, last_order, bed in ambience:
            try:
                positions = [
                    pos for pos, (idx, _) in enumerate(kept)
                    if first_order <= sorted_results[idx].reading_order <= last_order
                ]
                if not positions or bed is None:
                    continue
                p0, p1 = positions[0], positions[-1]
                span_start = part_bounds[p0][0] - gap_bytes[p0]
                span_end = part_bounds[p1][1] + gap_bytes[p1 + 1]
                span_ms = ms_of(span_end - span_start)
                if span_ms <= 0 or len(bed) < AMBIENCE_MIN_BED_MS:
                    continue

                src = normalize(bed)
                peak = src.max_dBFS
                if src.dBFS == float("-inf") or peak == float("-inf"):
                    continue
                gain = speech_ref + float(settings.AMBIENCE_OFFSET_DB) - src.dBFS
                src = src.apply_gain(min(gain, SFX_PEAK_CEILING_DBFS - peak))

                # One seamless loop unit (tail crossfaded into head), repeated in a single join
                crossfade = min(AMBIENCE_LOOP_CROSSFADE_MS, len(src) // 2)
                if crossfade > 0:
                    blend = src[-crossfade:].append(src[:crossfade], crossfade=crossfade)
                    unit = blend + src[crossfade:len(src) - crossfade]
                else:
                    unit = src
                repeats = -(-span_ms // len(unit))
                looped = unit._spawn(unit._data * repeats)[:span_ms]

                fade = min(AMBIENCE_FADE_MS, span_ms // 3)
                if fade > 0:
                    looped = looped.fade_in(fade).fade_out(fade)

                # Gain pieces (start_ms, end_ms, dB): speech + short stepped ramps
                pieces = []
                steps = max(1, AMBIENCE_DUCK_RAMP_MS // AMBIENCE_RAMP_STEP_MS)
                for pos in positions:
                    s = ms_of(part_bounds[pos][0] - span_start)
                    e = ms_of(part_bounds[pos][1] - span_start)
                    for n in range(steps):
                        frac = (n + 1) / (steps + 1)
                        a = s - (steps - n) * AMBIENCE_RAMP_STEP_MS
                        pieces.append((a, a + AMBIENCE_RAMP_STEP_MS, -duck_db * frac))
                        b = e + n * AMBIENCE_RAMP_STEP_MS
                        pieces.append((b, b + AMBIENCE_RAMP_STEP_MS, -duck_db * (1 - frac)))
                    pieces.append((s, e, -duck_db))
                pieces.sort(key=lambda p: (p[0], p[2]))

                chunks = []
                cursor = 0
                for a, b, db in pieces:
                    a = max(a, cursor)
                    b = min(b, span_ms)
                    if b <= a:
                        continue
                    if a > cursor:
                        chunks.append(looped[cursor:a].raw_data)
                    chunks.append(looped[a:b].apply_gain(db).raw_data)
                    cursor = b
                if cursor < span_ms:
                    chunks.append(looped[cursor:].raw_data)

                ducked = b"".join(chunks)
                span_len = span_end - span_start
                ducked = ducked[:span_len]
                ducked = ducked[: len(ducked) - len(ducked) % frame_bytes]
                window = AudioSegment(
                    data=bytes(buf[span_start:span_end]),
                    sample_width=sample_width, frame_rate=frame_rate, channels=channels,
                )
                bed_seg = AudioSegment(
                    data=ducked, sample_width=sample_width,
                    frame_rate=frame_rate, channels=channels,
                )
                mixed = window.overlay(bed_seg).raw_data[:span_len]
                mixed = mixed[: len(mixed) - len(mixed) % frame_bytes]
                buf[span_start:span_start + len(mixed)] = mixed
            except Exception as e:
                logger.warning(f"Skipping ambience for scene: {type(e).__name__}")
        return bytes(buf)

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
                own = getattr(tts_results[idx + 1], "pause_before_ms", None)
                total_duration_ms += self.pause_duration_ms if own is None else max(0, int(own))
        
        logger.info(f"Total duration: {total_duration_ms}ms for {len(tts_results)} clips")
        
        return total_duration_ms
