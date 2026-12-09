"""
Chapter Processing API Endpoint

POST /process/chapter - Full OCR → TTS pipeline
"""

import base64
import json
import logging
import asyncio
import copy
import io
import re
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from typing import Awaitable, Callable, Dict, List, Optional
from PIL import Image
from pydub import AudioSegment
from fastapi import APIRouter, Depends, Request, UploadFile, File, Form, HTTPException, status
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from backend.config import settings
from backend.security import enforce_request_limits
from backend.services.audio_tags import (
    tag_panel, apply_tags, tag_only_lines, valid_voice_tag, impact_word, impact_tag, scene_phrase,
)
from backend.services.timing import StageTimer
from backend.services.streaming import plan_chunks
from backend.services import art_pauses
from backend.services.chapter_cache import (
    ChapterCache, PARTIAL_STALE_SECONDS, cache_key, image_digests, pipeline_fingerprint,
)
from backend.services.chapter_build import BuildBusy, ClientBusy, start_build
from backend.services.ocr_cache import OcrCache, ocr_fingerprint, ocr_key
from backend.services.sfx import (
    detect_sfx, strip_dialogue_sfx, sfx_word, SoundEffectService, SfxCue, sanitize_prompt,
)
from backend.services.ambience import AmbienceLibrary
from backend.services.llm_client import llm_available, CallBudget
from backend.services.scenes import panel_signals, segment
from backend.services.tts import Overlay, TTSResult
from backend.services import (
    GoogleVisionOCRService,
    TextBubbleGrouper,
    TextBoxClassifier,
    ElevenLabsTTSService,
    AudioStitcher,
    BubbleContinuationDetector,
    TextPreprocessor
)

logger = logging.getLogger(__name__)

SFX_FETCH_CONCURRENCY = 2
CONTEXT_NEIGHBOURS = 2  # nearest bubbles per side given to the checker
CONTEXT_MAX_CHARS = 300  # cap per joined previous/next string
MAX_PROMOTIONS_PER_REQUEST = 20  # LLM promotions of background text to dialogue, per request


def _build_panel_crops(img, bubbles: list, background: list, budget_left: int) -> dict:
    """{bubble index: base64 crop} for background bubbles, at most budget_left; never raises."""
    from backend.services import llm_background

    crops = {}
    for bi, b in enumerate(bubbles):
        if len(crops) >= budget_left:
            break
        if not any(b is x for x in background):
            continue
        bb = b.bounding_box
        try:
            crops[bi] = llm_background.make_crop(img, (bb.left, bb.top, bb.width, bb.height))
        except Exception as e:
            logger.warning(f"LLM crop failed: {type(e).__name__}")
    return crops


def _build_speaker_item(img, pi: int, bubbles: list, dialogue: list, panel_h: Optional[int] = None) -> Optional[dict]:
    """Speaker-labelling item for a panel's classifier-dialogue bubbles; None when none or on failure."""
    from backend.services import llm_speakers

    chosen = [(bi, b) for bi, b in enumerate(bubbles) if any(b is x for x in dialogue)]
    chosen = chosen[:llm_speakers.MAX_BUBBLES_PER_CALL]
    if not chosen:
        return None
    try:
        image = llm_speakers.make_panel_crop(
            img, [(bi, (b.bounding_box.left, b.bounding_box.top, b.bounding_box.width, b.bounding_box.height))
                  for bi, b in chosen])
    except Exception as e:
        logger.warning(f"LLM speaker crop failed: {type(e).__name__}")
        return None
    item = {"panel": pi, "image": image, "bubbles": [(bi, b.text) for bi, b in chosen]}
    if settings.AUDIO_DYNAMIC_PAUSES_ENABLED and panel_h:
        hints = {}
        prev_bottom = None
        for bi, b in chosen:  # numbers only, never comic text
            bb = b.bounding_box
            hints[bi] = "first" if prev_bottom is None else f"gap={max(0.0, bb.top - prev_bottom) / panel_h:.2f}h"
            prev_bottom = bb.top + bb.height
        item["hints"] = hints
    return item


def _remove_tbc(panels: list) -> set:
    """
    Deterministic "TO BE CONTINUED" removal from dialogue (whole-line, P < 0.85,
    in the last panel or after the last non-TBC dialogue). Run on the final
    dialogue state. Returns ids (id()) of removed bubbles.
    """
    from backend.services.llm_dialogue_check import is_tbc_line

    last_panel = max((pi for pi, panel in enumerate(panels) if panel is not None), default=-1)
    dlg, tbc = [], []
    for pi, panel in enumerate(panels):
        if panel is None:
            continue
        for bi, b in enumerate(panel["bubbles"]):
            if not any(b is x for x in panel["dialogue"]):
                continue
            prob = panel["probs"][bi] if bi < len(panel["probs"]) else None
            if is_tbc_line(b.text):
                if prob is not None and float(prob) < 0.85:
                    tbc.append((pi, bi, b))
            else:
                dlg.append((pi, bi))
    last_dlg = max(dlg, default=(-1, -1))
    hidden = set()
    for pi, bi, b in tbc:
        if pi == last_panel or (pi, bi) > last_dlg:
            panel = panels[pi]
            panel["dialogue"] = [x for x in panel["dialogue"] if x is not b]
            panel["background"].append(b)
            hidden.add(id(b))
    if hidden:
        logger.info(f"Removed {len(hidden)} 'to be continued' line(s) from dialogue")
    return hidden


HEAD_LLM_CALLS = 3  # extra LLM calls (checker/sorter and speakers) allowed for the stream head


@dataclass
class ChapterBudgets:
    """Per-chapter spend/limit counters shared by every range prepared for it."""
    llm_calls: int         # checker + sorter calls
    speaker_calls: int
    crops: int             # background-bubble crops still allowed
    speaker_images: int    # panel images still allowed for speaker labelling
    impacts_left: int
    chars_left: Optional[int]  # None = no TTS character cap

    @classmethod
    def from_settings(cls, use_llm: bool, use_speakers: bool, use_pauses: bool) -> "ChapterBudgets":
        from backend.services import llm_speakers
        cap = settings.TTS_MAX_CHARS_PER_CHAPTER
        return cls(
            llm_calls=settings.LLM_MAX_CALLS_PER_REQUEST,
            speaker_calls=settings.LLM_MAX_SPEAKER_CALLS_PER_REQUEST,
            crops=settings.LLM_MAX_CALLS_PER_REQUEST * settings.LLM_MAX_ITEMS_PER_CALL,
            speaker_images=(
                settings.LLM_MAX_SPEAKER_CALLS_PER_REQUEST * llm_speakers.MAX_IMAGES_PER_CALL
                if use_llm and (use_speakers or use_pauses) else 0
            ),
            impacts_left=settings.IMPACT_VOICE_MAX_PER_CHAPTER,
            chars_left=cap if cap > 0 else None,
        )


async def _apply_llm_routing(
    panels: list,
    budgets: Optional[ChapterBudgets] = None,
    prev_ctx: Optional[str] = None,
    next_ctx: Optional[str] = None,
    final: bool = True,
) -> set:
    """
    Let the LLM re-check uncertain dialogue calls and route background bubbles.

    Mutates each panel's "dialogue"/"background" lists (original order kept).
    Returns ids (id()) of background bubbles to hide from audio tags/SFX.
    Any failure falls back to the classifier's decisions.
    prev_ctx/next_ctx: neighbouring text for ranges (reserved, unused for now).
    TBC removal only runs when final=True.
    """
    if budgets is None:
        budgets = ChapterBudgets(
            llm_calls=settings.LLM_MAX_CALLS_PER_REQUEST,
            speaker_calls=getattr(settings, "LLM_MAX_SPEAKER_CALLS_PER_REQUEST", 0),
            crops=0, speaker_images=0, impacts_left=0, chars_left=None,
        )
    from backend.services import llm_dialogue_check, llm_background, llm_speakers

    speaker_items = [p["speaker_item"] for p in panels if p is not None and p.get("speaker_item")]
    use_speakers = getattr(settings, "CHARACTER_VOICES_ENABLED", False) is True
    check_items, sort_items, by_key = [], [], {}
    flat = []
    for pi, panel in enumerate(panels):
        if panel is None:
            continue
        for bi, b in enumerate(panel["bubbles"]):
            flat.append((pi, bi, b))
    def _context(lo: int, hi: int, keep_tail: bool) -> str:
        joined = " / ".join(x[2].text for x in flat[max(0, lo):max(0, hi)])
        return joined[-CONTEXT_MAX_CHARS:] if keep_tail else joined[:CONTEXT_MAX_CHARS]

    for n, (pi, bi, b) in enumerate(flat):
        panel = panels[pi]
        key = f"{pi}:{bi}"
        by_key[key] = (panel, b)
        prob = panel["probs"][bi] if bi < len(panel["probs"]) else None
        if prob is None:
            continue
        item = {
            "id": key,
            "text": b.text,
            "prev_text": _context(n - CONTEXT_NEIGHBOURS, n, True),
            "next_text": _context(n + 1, n + 1 + CONTEXT_NEIGHBOURS, False),
            "panel_position": round(b.bounding_box.center_y / max(1, panel["h"]), 2),
            "prob": float(prob),
            "is_dialogue": any(b is x for x in panel["dialogue"]),
        }
        check_items.append(item)
        if any(b is x for x in panel["background"]):
            crop = panel.get("crops", {}).get(bi)
            sort_items.append({**{k: v for k, v in item.items() if k not in ("prob", "is_dialogue")}, "image": crop})

    call_budgets = ()
    checks, cleaned, sorted_parts, speaker_labels, pause_labels = {}, {}, {}, {}, {}
    splits: Dict[str, tuple] = {}
    try:
        # Run concurrently with separate budgets; the checker has priority and
        # gets one call per chunk it will send, the sorter gets the remainder.
        n_checker_chunks = llm_dialogue_check.count_chunks(check_items)
        total = budgets.llm_calls
        checker_budget = CallBudget(min(total, n_checker_chunks))
        sorter_budget = CallBudget(max(0, total - checker_budget.remaining))
        call_budgets = (checker_budget, sorter_budget)
        tasks = [
            asyncio.to_thread(llm_dialogue_check.check_and_clean, check_items, checker_budget),
            asyncio.to_thread(llm_background.sort_background, sort_items, sorter_budget),
        ]
        if speaker_items:
            speaker_budget = CallBudget(budgets.speaker_calls)
            call_budgets += (speaker_budget,)
            tasks.append(asyncio.to_thread(llm_speakers.label_speakers_and_pauses, speaker_items, speaker_budget))
        results = await asyncio.wait_for(
            asyncio.gather(*tasks), timeout=settings.LLM_TIMEOUT_SECONDS * 2,
        )
        (checks, cleaned), sorted_parts = results[0], results[1]
        splits = getattr(cleaned, "splits", {})  # sound words OCR glued onto a dialogue line
        if speaker_items:
            speaker_labels, pause_labels = results[2]
    except asyncio.CancelledError:
        # Client left (stream cancelled): stop worker threads taking more calls
        for b_ in call_budgets:
            b_.exhaust()
        raise
    except Exception as e:
        for b_ in call_budgets:
            b_.exhaust()  # pending chunks stop taking calls
        logger.warning(f"LLM routing failed, using classifier: {type(e).__name__}")
        for panel in panels:
            if panel is not None and panel.get("speaker_item"):
                for b in panel["dialogue"]:
                    if use_speakers:
                        b.speaker = "unknown"  # no answer: may inherit the neighbouring speaker
        return _remove_tbc(panels) if final else set()

    promote, drop, flips = set(), set(), set()
    flips_to_dialogue = set()

    def _order(k):
        pi_, bi_ = k.split(":")
        return int(pi_), int(bi_)

    # Checker background->dialogue flips share the promotion cap (reading order; excess ignored)
    skipped_promotions = 0
    skipped_sorter_veto = 0
    for key in sorted((k for k in checks if k in by_key), key=_order):
        panel, b = by_key[key]
        was_dialogue = any(b is x for x in panel["dialogue"])
        if checks[key] == was_dialogue:
            continue
        if not was_dialogue:
            kinds = {p.kind for p in sorted_parts.get(key, [])}
            if kinds and kinds <= {"scenery_text", "garbage"}:
                skipped_sorter_veto += 1  # sorter says scenery/garbage: keep it background
                continue
            if len(promote) + len(flips_to_dialogue) >= MAX_PROMOTIONS_PER_REQUEST:
                skipped_promotions += 1
                continue
            flips_to_dialogue.add(key)
        flips.add(key)
    for key, parts in sorted(sorted_parts.items(), key=lambda kv: _order(kv[0]) if kv[0] in by_key else (1 << 30, 0)):
        if key not in by_key:
            continue
        action = llm_background.route(parts)
        if action == "promote":
            if len(promote) + len(flips_to_dialogue) < MAX_PROMOTIONS_PER_REQUEST:
                promote.add(key)
            else:
                skipped_promotions += 1
        elif action == "drop":
            drop.add(key)
        if action == "keep":
            panel, b = by_key[key]
            for p in parts:
                if p.kind == "vocal" and valid_voice_tag(p.voice_tag):
                    panel.setdefault("llm_voice", {}).setdefault(id(b), [p.voice_tag])
                if p.kind != "sfx" or not p.text.split():
                    continue
                if (p.voice_impact or p.scene_sound) and settings.IMPACT_VOICE_MAX_PER_CHAPTER > 0:
                    if p.voice_impact:  # loudness follows the scene: "[shouting] BAM!" / "Slam!" / "Slam."
                        word, tag = impact_word(b.text, p.text), impact_tag(p.impact_tag)
                        if word and p.intensity in ("soft", "normal"):
                            tag = None
                            if p.intensity == "soft":
                                word = word[:-1] + "."
                    else:  # scene-setting, said calmly: "Step... step... step..."
                        word, tag = scene_phrase(b.text, p.text), None
                    if word:  # narrator voices it; no clip for the same box
                        panel.setdefault("llm_impact", []).append((b, word, tag))
                        continue
                token = re.sub(r"[^A-Za-z]", "", p.text.split()[0]).upper()
                canon = sfx_word(token)
                if canon is not None:
                    if p.placement:  # lexicon words keep their clips; only placement is borrowed
                        panel.setdefault("llm_placements", []).append((b, canon, p.placement))
                    continue
                logger.debug(f"LLM found non-lexicon SFX word in panel {key}: {token}")
                prompt = sanitize_prompt(p.sound_prompt)
                if prompt is None or not 1 <= len(token) <= 20:
                    continue
                panel.setdefault("llm_sfx", []).append((b, token, prompt, p.intensity or "normal", p.placement))

    drop_ids = set()
    for pi, panel in enumerate(panels):
        if panel is None:
            continue
        dlg, bg = set(), set()
        for bi, b in enumerate(panel["bubbles"]):
            key = f"{pi}:{bi}"
            is_d = any(b is x for x in panel["dialogue"])
            if key in flips:
                is_d = not is_d
            elif key in promote and not is_d:
                is_d = True
            (dlg if is_d else bg).add(id(b))
            if not is_d and key in drop:
                drop_ids.add(id(b))
        panel["dialogue"] = [b for b in panel["bubbles"] if id(b) in dlg]
        panel["background"] = [b for b in panel["bubbles"] if id(b) in bg]
    # Apply validated cleanups to final dialogue bubbles; empty result drops the bubble
    n_cleaned = n_emptied = 0
    for key, text in cleaned.items():
        if key not in by_key:
            continue
        panel, b = by_key[key]
        if not any(b is x for x in panel["dialogue"]):
            continue
        if not text:
            panel["dialogue"] = [x for x in panel["dialogue"] if x is not b]
            panel["background"].append(b)
            drop_ids.add(id(b))
            n_emptied += 1
        else:
            b.text = text
            n_cleaned += 1
            if key in splits:
                word, position, tag = splits[key]
                panel.setdefault("llm_split", []).append((b, word, tag, position))
    if final:
        drop_ids |= _remove_tbc(panels)
    # Speakers: only for final dialogue; bubbles without an answer are "unknown" (may inherit)
    if speaker_items:
        n_dlg = n_lab = 0
        for panel in panels:
            if panel is None:
                continue
            for b in panel["dialogue"]:
                n_dlg += 1
                key = next((k for k, (pn, bb) in by_key.items() if bb is b), None)
                if key in speaker_labels:
                    if use_speakers:
                        b.speaker = speaker_labels[key]
                    n_lab += 1
                elif use_speakers:
                    b.speaker = "unknown"
                if key in pause_labels:
                    b.llm_pause = pause_labels[key]  # lost when continuation merges lines (falls back to geometry)
        groups = llm_speakers.group_panels(speaker_items)
        n_calls = min(len(groups), budgets.speaker_calls)
        n_unsent = sum(len(g) for g in groups[n_calls:])
        logger.info(
            f"speaker labels for {n_lab}/{n_dlg} dialogue bubbles in {n_calls} calls "
            f"({n_unsent} panels not sent)")
    logger.info(f"LLM cleanup applied to {n_cleaned} bubbles, {n_emptied} dropped from dialogue")
    logger.info(
        f"LLM routing: {len(flips)} dialogue flips, {len(promote)} promoted "
        f"({skipped_promotions} over cap, {skipped_sorter_veto} sorter-vetoed), {len(drop)} dropped"
    )
    return drop_ids


router = APIRouter(prefix="/process", tags=["processing"])


# Request/Response Models
class ProcessChapterResponse(BaseModel):
    """Response model for chapter processing."""
    
    chapter_id: str = Field(..., description="Chapter identifier")
    bubble_count: int = Field(..., description="Number of text bubbles processed")
    duration_ms: int = Field(..., description="Total audio duration in milliseconds")
    sample_rate: int = Field(..., description="Audio sample rate")
    format: str = Field(default="mp3", description="Audio format")


class ProcessingError(BaseModel):
    """Error response model."""
    
    error: str = Field(..., description="Error type")
    detail: str = Field(..., description="Error details")
    chapter_id: Optional[str] = Field(None, description="Chapter ID if available")


# Service initialization (lazy loaded on first request)
_ocr_service: Optional[GoogleVisionOCRService] = None
_text_grouper: Optional[TextBubbleGrouper] = None
_text_box_classifier: Optional[TextBoxClassifier] = None
_continuation_detector: Optional[BubbleContinuationDetector] = None
_tts_service: Optional[ElevenLabsTTSService] = None
_audio_stitcher: Optional[AudioStitcher] = None
_text_preprocessor: Optional[TextPreprocessor] = None


def get_ocr_service() -> GoogleVisionOCRService:
    """Lazy load OCR service."""
    global _ocr_service
    if _ocr_service is None:
        _ocr_service = GoogleVisionOCRService()
        logger.info("Initialized Google Vision OCR service")
    return _ocr_service


def get_text_grouper() -> TextBubbleGrouper:
    """Lazy load text bubble grouper."""
    global _text_grouper
    if _text_grouper is None:
        _text_grouper = TextBubbleGrouper()
        logger.info("Initialized text bubble grouper")
    return _text_grouper


def get_text_box_classifier() -> TextBoxClassifier:
    """Lazy load text box classifier."""
    global _text_box_classifier
    if _text_box_classifier is None:
        _text_box_classifier = TextBoxClassifier()
        logger.info("Initialized text box classifier")
    return _text_box_classifier


def get_continuation_detector() -> BubbleContinuationDetector:
    """Lazy load bubble continuation detector."""
    global _continuation_detector
    if _continuation_detector is None:
        _continuation_detector = BubbleContinuationDetector()
        logger.info("Initialized bubble continuation detector")
    return _continuation_detector


def get_tts_service() -> ElevenLabsTTSService:
    """Lazy load TTS service."""
    global _tts_service
    if _tts_service is None:
        _tts_service = ElevenLabsTTSService()
        logger.info("Initialized ElevenLabs TTS service")
    return _tts_service


def get_audio_stitcher() -> AudioStitcher:
    """Lazy load audio stitcher."""
    global _audio_stitcher
    if _audio_stitcher is None:
        _audio_stitcher = AudioStitcher()
        logger.info("Initialized audio stitcher")
    return _audio_stitcher


def get_text_preprocessor() -> TextPreprocessor:
    """Lazy load text preprocessor."""
    global _text_preprocessor
    if _text_preprocessor is None:
        _text_preprocessor = TextPreprocessor()
        logger.info("Initialized text preprocessor")
    return _text_preprocessor


ALLOWED_IMAGE_FORMATS = {"PNG", "JPEG", "WEBP"}
UPLOAD_CHUNK_BYTES = 1024 * 1024
# Used in response headers and filenames: keep it to safe characters
CHAPTER_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def client_error_detail(message: str, error: Exception) -> str:
    """Generic message for clients; the exception detail only in DEBUG (it's always logged)."""
    return f"{message}: {error}" if settings.DEBUG else message


async def read_upload_limited(upload: UploadFile, max_bytes: int) -> Optional[bytes]:
    """
    Read an upload in chunks, stopping once it exceeds max_bytes.

    Returns the bytes, or None if the file is larger than max_bytes.
    Note: Starlette has already buffered the request body by this point, so a
    total request-size cap still belongs at the reverse proxy; this keeps
    oversized files out of image decoding, OCR stitching and the Vision API.
    """
    chunks, total = [], 0
    while True:
        chunk = await upload.read(UPLOAD_CHUNK_BYTES)
        if not chunk:
            return b"".join(chunks)
        total += len(chunk)
        if total > max_bytes:
            return None
        chunks.append(chunk)


def preprocess_text(text: str) -> str:
    """Preprocess raw OCR text for TTS."""
    if not text:
        return ""
    
    preprocessor = get_text_preprocessor()
    return preprocessor.preprocess_for_tts(text, expressive=settings.TTS_SENTENCE_CASE)


def _position(panel_id: int, box) -> tuple:
    """(panel order, bbox top) used to place sound effects among dialogue."""
    return (panel_id, getattr(box, "top", 0) if box is not None else 0)


def _add_ambience_signals(signals: list, image_idx: int, image, caption_texts: list, texts: list) -> None:
    """Append one PanelSignals (bytes or PIL image); failures leave a gap and ambience is skipped later."""
    try:
        if isinstance(image, (bytes, bytearray)):
            image = Image.open(io.BytesIO(image))
        signals.append(panel_signals(str(image_idx), image, caption_texts, texts))
    except Exception as e:
        logger.warning(f"Ambience signals failed for panel {image_idx}: {type(e).__name__}")


def _llm_prompt_cues(panel: dict, image_idx: int, background_bubbles: list) -> list:
    """Prompt cues for LLM-found non-lexicon sounds in this panel's kept background bubbles."""
    cues, seen = [], set()
    for b, word, prompt, intensity, placement in panel.get("llm_sfx", []):
        if not any(b is x for x in background_bubbles) or prompt in seen:
            continue
        seen.add(prompt)
        cues.append(SfxCue(word=word, intensity=intensity, panel_id=image_idx,
                           bbox=getattr(b, "bounding_box", None), prompt=prompt, placement=placement))
        logger.info(f"💥 LLM SFX '{word}' in panel {image_idx}")
    return cues


def _apply_llm_placements(cues: list, panel: dict) -> None:
    """Copy the LLM's placement onto lexicon cues (same canonical word; same box preferred, else first unused)."""
    avail = list(panel.get("llm_placements", []))
    for cue in cues:
        if cue.prompt is not None or cue.placement is not None:
            continue
        match = next((a for a in avail if a[1] == cue.word and getattr(a[0], "bounding_box", None) is cue.bbox), None)
        if match is None:
            match = next((a for a in avail if a[1] == cue.word), None)
        if match is not None:
            avail.remove(match)
            cue.placement = match[2]


def _cap_prompt_cues(cues: list) -> list:
    """Keep at most SFX_MAX_PROMPT_SFX_PER_CHAPTER prompt cues (reading order); drop the rest."""
    limit = settings.SFX_MAX_PROMPT_SFX_PER_CHAPTER
    kept, used, dropped = [], 0, 0
    for cue in cues:
        if cue.prompt:
            if used >= limit:
                dropped += 1
                continue
            used += 1
        kept.append(cue)
    if dropped:
        logger.info(f"Dropped {dropped} prompt SFX over the per-chapter cap of {limit}")
    return kept


def _build_ambience(signals: list, sfx_words: dict, speech_positions: list, tts_results: list, n_images: int) -> list:
    """[(first_order, last_order, bed audio)] per scene; logs one summary, never raises."""
    try:
        if len(signals) != n_images:
            return []  # a panel failed to read; panel indices would be off
        scenes = segment(signals, sfx_words)
        library = AmbienceLibrary(settings.AMBIENCE_LIBRARY_DIR)
        spoken = {r.reading_order for r in tts_results}
        ambience, beds_used = [], []
        for scene in scenes:
            if scene.bed is None:
                continue
            orders = [
                i + 1 for i, (panel, _) in enumerate(speech_positions)
                if scene.first_panel <= panel <= scene.last_panel and (i + 1) in spoken
            ]
            if not orders:
                continue
            audio = library.get(scene.bed)
            if audio is None:
                continue
            ambience.append((min(orders), max(orders), audio))
            beds_used.append(scene.bed)
        logger.info(f"Ambience: {len(scenes)} scenes, {len(ambience)} beds used {beds_used}")
        return ambience
    except Exception as e:
        logger.warning(f"Ambience skipped: {type(e).__name__}")
        return []


async def _fetch_sfx_clips(
    service: SoundEffectService, cues: list, limiter: Optional[asyncio.Semaphore] = None
) -> list:
    """Fetch clips (2 at a time, off the event loop, each also holding the shared
    `limiter` if given). Returns [(cue, mp3 bytes)]; failures are dropped."""
    # Leave at least one shared slot for TTS when the API limit allows it
    inner = max(1, min(SFX_FETCH_CONCURRENCY, int(settings.ELEVENLABS_MAX_PARALLEL_REQUESTS) - 1))
    semaphore = asyncio.Semaphore(inner)
    try:
        service.plan(cues)
    except Exception as e:
        logger.warning(f"SFX planning failed: {type(e).__name__}")

    def render(cue) -> Optional[bytes]:
        clip = service.get_clip(cue)
        if clip is None:
            return None
        buffer = io.BytesIO()
        clip.export(buffer, format="mp3")
        return buffer.getvalue()

    async def fetch(cue):
        async with semaphore:
            try:
                if limiter is None:
                    data = await asyncio.to_thread(render, cue)
                else:
                    async with limiter:
                        data = await asyncio.to_thread(render, cue)
            except Exception as e:
                logger.warning(f"SFX clip failed: {type(e).__name__}")
                return None
        return (cue, data) if data else None

    results = await asyncio.gather(*(fetch(cue) for cue in cues), return_exceptions=True)
    try:
        service.log_summary()
    except Exception:
        pass
    return [r for r in results if isinstance(r, tuple)]


def _merge_sfx(tts_results: List[TTSResult], speech_positions: list, sfx_clips: list) -> List[TTSResult]:
    """Attach each effect to the first line at/after it (mixed under that line); trailing ones are appended."""
    if not sfx_clips:
        return tts_results
    speech = {r.reading_order: r for r in tts_results}
    attached = {}  # reading_order -> [(position, overlay)]
    trailing = []
    for cue, data in sfx_clips:
        key = _position(cue.panel_id, cue.bbox)
        slot = next((i for i, pos in enumerate(speech_positions) if pos >= key and (i + 1) in speech), None)
        if slot is None:
            trailing.append((key, data, cue.intensity))
        else:
            attached.setdefault(slot + 1, []).append((key, Overlay(data, cue.intensity, getattr(cue, "placement", None), getattr(cue, "hits", 1))))

    merged = []
    for result in tts_results:
        items = sorted(attached.get(result.reading_order, []), key=lambda item: item[0])
        if items:
            result = replace(result, overlays=result.overlays + tuple(o for _, o in items))
        merged.append(result)

    voice_id = tts_results[0].voice_id if tts_results else ""
    next_order = max((r.reading_order for r in tts_results), default=0) + 1
    for n, (_, data, intensity) in enumerate(sorted(trailing, key=lambda item: item[0]), start=next_order):
        merged.append(TTSResult(text="", audio_bytes=data, reading_order=n, voice_id=voice_id, optional=True, intensity=intensity))
    return merged


@dataclass
class PreparedLine:
    """One TTS line with the metadata later stages need."""
    text: str
    voice_id: Optional[str]  # None = narrator / single voice
    pause: Optional[int]  # ms of silence before the line (None = default)
    image_index: int
    bbox: object
    kind: str  # "dialogue" | "narration" | "impact"
    art_pause_ms: int = 0  # silence for the art skipped since the previous line


@dataclass
class PreparedChapter:
    """Everything decided before any TTS/SFX call is made."""
    chapter_id: str
    timer: StageTimer
    lines: List[PreparedLine]
    speech_positions: list
    final_speakers: Optional[list]
    sfx_cues: list
    ambience_signals: list
    ambience_sfx_words: dict
    n_images: int
    bubble_count: int
    use_pauses: bool
    pause_counts: dict
    text_box_classifier: object
    tts_service: object
    audio_stitcher: object
    # Head/tail split bookkeeping (defaults keep whole-chapter use unchanged)
    consumed: set = field(default_factory=set)  # raw indexes of the lookahead image's bubbles merged into committed lines
    last_texts: list = field(default_factory=list)  # last few committed line texts (neighbour context)
    last_chain: Optional[tuple] = None  # (speaker, panel) the speaker chain ended on
    chars_used: int = 0
    impacts_used: int = 0
    # Section carry (set by _prepare_section; cumulative over all sections so far)
    last_line_pos: Optional[tuple] = None  # (image_index, bbox) of the last committed line
    art_used_total: int = 0


@dataclass
class OcrData:
    """Validated image bytes/heights and OCR results for a chapter (all images).

    ocr_results holds None for images not OCR'd yet (see _ocr_range)."""
    chapter_id: str
    image_bytes_list: List[bytes]
    image_heights: List[int]
    ocr_results: list
    image_widths: List[int] = field(default_factory=list)


async def _read_images(chapter_id: str, images: List[UploadFile], timer: StageTimer) -> OcrData:
    """Check config and read/validate all images (no OCR yet).

    Raises HTTPException for every client/config error.
    """
    # Check service configuration
    if not settings.GOOGLE_VISION_CONFIGURED:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Google Vision API not configured. Set GOOGLE_APPLICATION_CREDENTIALS."
        )
    
    if not settings.ELEVENLABS_CONFIGURED:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="ElevenLabs API not configured. Set ELEVENLABS_API_KEY and ELEVENLABS_VOICE_ID."
        )
    timer.lap("init")

    logger.info(f"Reading {len(images)} images for chapter {chapter_id}")
    max_image_bytes = settings.MAX_IMAGE_SIZE_MB * 1024 * 1024
    image_bytes_list = []
    image_heights = []
    image_widths = []
    for idx, image_file in enumerate(images):
        try:
            image_bytes = await read_upload_limited(image_file, max_image_bytes)
            if image_bytes is None:
                raise HTTPException(
                    status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                    detail=f"Image {idx} exceeds {settings.MAX_IMAGE_SIZE_MB} MB"
                )
            if not image_bytes:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Image {idx} is empty"
                )

            # Validate the format and get the height for continuation detection
            img = Image.open(io.BytesIO(image_bytes))
            if img.format not in ALLOWED_IMAGE_FORMATS:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Image {idx} must be PNG, JPEG or WebP (got {img.format})"
                )
            if img.width * img.height > settings.MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Image {idx} is too large ({img.width}x{img.height} pixels)"
                )
            image_bytes_list.append(image_bytes)
            image_heights.append(img.height)
            image_widths.append(img.width)

        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Failed to read image {idx}: {e}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=client_error_detail(f"Failed to read image {idx}", e)
            )
    timer.lap("read")
    return OcrData(chapter_id, image_bytes_list, image_heights, [None] * len(image_bytes_list), image_widths)


_ocr_cache: Optional[OcrCache] = None
_ocr_cache_dir: Optional[str] = None
_ocr_cache_lock = threading.Lock()


def _get_ocr_cache() -> OcrCache:
    global _ocr_cache, _ocr_cache_dir
    with _ocr_cache_lock:
        if _ocr_cache is None or _ocr_cache_dir != settings.CACHE_DIR:
            if _ocr_cache is not None:
                _ocr_cache.close()
            _ocr_cache = OcrCache(settings.CACHE_DIR, settings.CACHE_MAX_BYTES, settings.CACHE_TTL_DAYS)
            _ocr_cache_dir = settings.CACHE_DIR
        return _ocr_cache


def _ocr_cache_lookup(images: List[bytes]) -> tuple:
    """Return (keys, cached results or None per image). Cache errors degrade to misses."""
    fp = ocr_fingerprint()
    keys = [ocr_key(img, fp) for img in images]
    try:
        cache = _get_ocr_cache()
        return keys, [cache.get(k) for k in keys]
    except Exception as e:
        logger.warning(f"OCR cache lookup failed: {type(e).__name__}")
        return keys, [None] * len(images)


def _ocr_cache_store(keys: List[str], results: list) -> None:
    try:
        cache = _get_ocr_cache()
        for k, r in zip(keys, results):
            cache.put(k, r)  # empty results are never stored
    except Exception as e:
        logger.warning(f"OCR cache store failed: {type(e).__name__}")


async def _ocr_range(ocr: OcrData, start: int, end: int, timer: StageTimer, lap: str = "ocr") -> None:
    """OCR images [start, end) and store the results in ocr.ocr_results. Raises HTTPException."""
    if start >= end:
        return
    ocr_service = get_ocr_service()
    images = ocr.image_bytes_list[start:end]
    use_cache = settings.CACHE_ENABLED is True
    keys: List[str] = []
    cached: list = [None] * len(images)
    if use_cache:
        keys, cached = await asyncio.to_thread(_ocr_cache_lookup, images)
    miss_idx = [i for i, c in enumerate(cached) if c is None]
    logger.info(
        f"Performing OCR on images [{start}, {end}) of {len(ocr.image_bytes_list)}"
        + (f" ({len(images) - len(miss_idx)} cached)" if use_cache else "")
    )
    fresh: list = []
    if miss_idx:
        try:
            # Off the event loop so other requests keep being served
            fresh = await asyncio.to_thread(ocr_service.detect_text_batch, [images[i] for i in miss_idx])
            timer.lap(lap)
        except Exception as e:
            logger.error(f"OCR failed for chapter {ocr.chapter_id}: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=client_error_detail("OCR processing failed", e)
            )

        if not fresh or len(fresh) != len(miss_idx):
            logger.warning(f"No text detected in chapter {ocr.chapter_id}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No text detected in images. Please verify images contain readable text."
            )
        if use_cache:
            await asyncio.to_thread(_ocr_cache_store, [keys[i] for i in miss_idx], fresh)
    else:
        timer.lap(lap)

    results = list(cached)
    for i, r in zip(miss_idx, fresh):
        results[i] = r
    ocr.ocr_results[start:end] = results


async def _read_and_ocr(chapter_id: str, images: List[UploadFile], timer: StageTimer) -> OcrData:
    """Read/validate the images and OCR them all."""
    ocr = await _read_images(chapter_id, images, timer)
    await _ocr_range(ocr, 0, len(ocr.image_bytes_list), timer)
    return ocr


async def _prepare_chapter(chapter_id: str, images: List[UploadFile], timer: StageTimer) -> PreparedChapter:
    """Validate, OCR, classify, route and preprocess a chapter into TTS lines.

    Raises HTTPException for every client/config error; makes no TTS or SFX calls.
    """
    ocr = await _read_and_ocr(chapter_id, images, timer)
    return await _prepare_from_ocr(ocr, timer)


async def _prepare_from_ocr(ocr: OcrData, timer: StageTimer) -> PreparedChapter:
    """Classify, route and preprocess a fully OCR'd chapter into TTS lines."""
    use_llm = llm_available()
    use_speakers = use_llm and settings.CHARACTER_VOICES_ENABLED is True
    use_pauses = settings.AUDIO_DYNAMIC_PAUSES_ENABLED is True
    budgets = ChapterBudgets.from_settings(use_llm, use_speakers, use_pauses)
    return await _prepare_range(ocr, 0, len(ocr.image_bytes_list), budgets, final=True, timer=timer)


async def _prepare_range(
    ocr: OcrData,
    start: int,
    end: int,
    budgets: ChapterBudgets,
    prev_ctx: Optional[str] = None,
    final: bool = True,
    line_offset: int = 0,
    *,
    timer: StageTimer,
    commit_before: Optional[int] = None,
    skip_first: Optional[set] = None,
    seed_chain: Optional[tuple] = None,
    prev_line_pos: Optional[tuple] = None,
    art_used_ms: int = 0,
) -> PreparedChapter:
    """Group, classify, route and preprocess images [start, end) into TTS lines.

    Panel/image indexes stay chapter-wide. budgets is shared across ranges and
    updated in place. Only final=True runs "to be continued" removal.
    line_offset is reserved for chapter-wide line numbering (unused for now).
    commit_before: keep only lines whose merged bubble starts before this image
    (the images from it on are lookahead); the lookahead bubbles merged into kept
    lines come back in .consumed. skip_first: raw bubble indexes of image `start`
    to drop (already read by the head). seed_chain: (speaker, panel) the previous
    range's speaker chain ended on.
    """
    allow_empty = commit_before is not None or start > 0
    impacts_by_image = {}
    chapter_id = ocr.chapter_id
    image_bytes_list = ocr.image_bytes_list[start:end]
    image_heights = ocr.image_heights[start:end]
    ocr_results = ocr.ocr_results[start:end]
    text_box_classifier = get_text_box_classifier()
    text_grouper = get_text_grouper()
    continuation_detector = get_continuation_detector()
    tts_service = get_tts_service()
    audio_stitcher = get_audio_stitcher()

    logger.info(f"🎓 ML data collection active: {text_box_classifier.ml_data_collector.output_dir}")

    logger.info(f"Detected text in {len(ocr_results)} images")
    bubble_groups = []
    
    for k, image_ocr_results in enumerate(ocr_results):
        image_idx = start + k
        if not image_ocr_results:
            logger.warning(f"No text detected in panel {image_idx}")
            bubble_groups.append([])
            continue
        
        logger.info(f"Grouping {len(image_ocr_results)} OCR results from panel {image_idx}")
        try:
            image_bubbles = text_grouper.group_into_bubbles(
                image_ocr_results,
                panel_id=image_idx
            )
            logger.info(f"Formed {len(image_bubbles)} text bubbles from panel {image_idx}")
            bubble_groups.append(image_bubbles)
        except Exception as e:
            logger.error(f"Text grouping failed for panel {image_idx}: {e}")
            bubble_groups.append([])
            continue
    
    logger.info(
        f"Grouped text into {len(bubble_groups)} image groups, "
        f"total {sum(len(g) for g in bubble_groups)} bubbles before continuation detection"
    )
    timer.lap("group")

    logger.info("Classifying text bubbles (dialogue vs background)")
    filtered_bubble_groups = []
    sfx_cues = []
    ambience_signals = []  # one per image (empty panels included) when ambience is on
    ambience_sfx_words = {}
    
    # Pass A: classifier split per panel
    use_llm = llm_available()
    panels = []
    use_speakers = use_llm and settings.CHARACTER_VOICES_ENABLED is True
    use_pauses = settings.AUDIO_DYNAMIC_PAUSES_ENABLED is True
    from backend.services import llm_speakers
    for k, image_bubbles in enumerate(bubble_groups):
        image_idx = start + k
        if not image_bubbles:
            panels.append(None)
            continue
        img = Image.open(io.BytesIO(image_bytes_list[k]))
        image_width, image_height = img.size
        if use_llm:
            dialogue, background, probs = text_box_classifier.split_text_bubbles(
                image_bubbles,
                image_width,
                image_height,
                image=img,  # background brightness features
                return_probs=True
            )
        else:
            dialogue, background = text_box_classifier.split_text_bubbles(
                image_bubbles,
                image_width,
                image_height,
                image=img  # background brightness features
            )
            probs = []
        crops = {}
        if use_llm and budgets.crops > 0:
            crops = await asyncio.to_thread(
                _build_panel_crops, img, image_bubbles, background, budgets.crops)
            budgets.crops -= len(crops)
        speaker_item = None
        if budgets.speaker_images > 0:
            speaker_item = await asyncio.to_thread(
                _build_speaker_item, img, image_idx, image_bubbles, dialogue, image_height)
            if speaker_item:
                budgets.speaker_images -= 1
        img.close()  # pass B reopens from bytes only if ambience needs it
        panels.append({
            "w": image_width, "h": image_height,
            "bubbles": image_bubbles, "dialogue": dialogue,
            "raw_idx": {id(b): i for i, b in enumerate(image_bubbles)},
            "background": background, "probs": probs, "crops": crops,
        })
        if speaker_item:
            panels[-1]["speaker_item"] = speaker_item

    # Optional LLM second opinion (uncertain dialogue + background routing)
    drop_ids = set()
    if use_llm:
        drop_ids = await _apply_llm_routing(panels, budgets, prev_ctx=prev_ctx, final=final)
        timer.lap("llm")

    for k, panel in enumerate(panels):
        image_idx = start + k
        if panel is None:
            filtered_bubble_groups.append([])
            if settings.AMBIENCE_ENABLED:
                _add_ambience_signals(ambience_signals, image_idx, image_bytes_list[k], [], [])
            continue

        image_bubbles = panel["bubbles"]
        image_width, image_height = panel["w"], panel["h"]
        filtered_bubbles = panel["dialogue"]
        ambience_background = panel["background"]
        background_bubbles = [b for b in ambience_background if id(b) not in drop_ids]

        # Impact words (BAM, PEWW...) the narrator voices: own line, capped per chapter
        voiced_ids = set()
        impact_lines = []
        for b, word, tag in panel.get("llm_impact", []):
            if budgets.impacts_left <= 0:
                break
            if id(b) in voiced_ids or not any(b is x for x in background_bubbles):
                continue
            line = copy.copy(b)
            line.text = word
            line.audio_tags = [tag] if tag and settings.TTS_AUDIO_TAGS else []
            line.standalone = True
            line.is_impact = True
            if use_speakers:
                line.speaker = "impact"
            impact_lines.append(line)
            voiced_ids.add(id(b))
            budgets.impacts_left -= 1
            impacts_by_image[image_idx] = impacts_by_image.get(image_idx, 0) + 1
            logger.info(f"🔊 Impact '{word}' voiced as its own line in panel {image_idx}")
        background_bubbles = [b for b in background_bubbles if id(b) not in voiced_ids]

        # Sound words (SOB, GIGGLE...) in or next to dialogue → audio tags.
        # Lone vocal sounds (SIGH, GASP...) with no neighbour are voiced as their own capped line.
        if settings.TTS_AUDIO_TAGS:
            unattached = []
            llm_voice = panel.get("llm_voice", {})
            tag_panel(filtered_bubbles, background_bubbles, unattached=unattached, extra_tags=llm_voice)
            for line in tag_only_lines(unattached, llm_voice):
                if budgets.impacts_left <= 0:
                    break
                budgets.impacts_left -= 1
                impacts_by_image[image_idx] = impacts_by_image.get(image_idx, 0) + 1
                line.standalone = True
                line.is_impact = True
                if use_speakers:
                    line.speaker = "impact"
                at = next((i for i, d in enumerate(filtered_bubbles)
                           if d.bounding_box.top > line.bounding_box.top), len(filtered_bubbles))
                filtered_bubbles.insert(at, line)

        # Physical sound effects (BANG, KNOCK...) become optional audio clips
        if settings.SFX_ENABLED:
            try:
                sfx_cues.extend(strip_dialogue_sfx(filtered_bubbles, image_idx))
                lex_cues = detect_sfx(background_bubbles, image_idx, image_width * image_height)
                _apply_llm_placements(lex_cues, panel)
                sfx_cues.extend(lex_cues)
                sfx_cues.extend(_llm_prompt_cues(panel, image_idx, background_bubbles))
            except Exception as e:
                logger.warning(f"SFX detection failed for panel {image_idx}: {type(e).__name__}")

        # Inserted after SFX stripping so the voiced word stays in its own line
        for line in impact_lines:
            at = next((i for i, d in enumerate(filtered_bubbles)
                       if d.bounding_box.top > line.bounding_box.top), len(filtered_bubbles))
            filtered_bubbles.insert(at, line)

        # Sound word OCR glued onto a dialogue line: own impact line right before/after it
        for b, word, tag, position in panel.get("llm_split", []):
            if budgets.impacts_left <= 0:
                break
            at = next((i for i, d in enumerate(filtered_bubbles) if d is b), None)
            letters = re.sub(r"[^a-z]", "", word.lower())
            if at is None or any(re.sub(r"[^a-z]", "", x.text.lower()) == letters for x in impact_lines):
                continue  # line gone, or the same word already voiced from its own box
            line = copy.copy(b)
            line.text = word
            line.audio_tags = [tag] if tag and settings.TTS_AUDIO_TAGS else []
            line.standalone = True
            line.is_impact = True
            if use_speakers:
                line.speaker = "impact"
            filtered_bubbles.insert(at if position == "start" else at + 1, line)
            impact_lines.append(line)
            budgets.impacts_left -= 1
            impacts_by_image[image_idx] = impacts_by_image.get(image_idx, 0) + 1
            logger.info(f"🔊 Impact '{word}' split from dialogue in panel {image_idx}")

        if skip_first and k == 0:
            filtered_bubbles[:] = [b for b in filtered_bubbles if panel["raw_idx"].get(id(b)) not in skip_first]

        if settings.AMBIENCE_ENABLED:
            _add_ambience_signals(
                ambience_signals, image_idx, image_bytes_list[k],
                [b.text for b in ambience_background], [b.text for b in filtered_bubbles],
            )
            try:
                words = [c.word for c in detect_sfx(ambience_background, image_idx, image_width * image_height)]
                if words:
                    ambience_sfx_words[str(image_idx)] = words
            except Exception as e:
                logger.warning(f"Ambience SFX words failed for panel {image_idx}: {type(e).__name__}")

        filtered_bubble_groups.append(filtered_bubbles)
        logger.info(
            f"Panel {image_idx}: {len(image_bubbles)} bubbles → "
            f"{len(filtered_bubbles)} dialogue (filtered {len(image_bubbles) - len(filtered_bubbles)} background)"
        )
    
    # Use filtered bubble groups
    bubble_groups = filtered_bubble_groups
    timer.lap("classify")

    logger.info("Detecting bubble continuations across images")

    try:
        logger.info("Heights of Images: " + ", ".join(str(h) for h in image_heights))
        text_bubbles = continuation_detector.detect_and_merge_continuations(bubble_groups, image_heights)
    except Exception as e:
        logger.error(f"Bubble continuation detection failed: {e}")
        text_bubbles = []
        for group in bubble_groups:
            text_bubbles.extend(group)
    timer.lap("merge")

    consumed = set()
    n_kept = len(image_bytes_list)
    if commit_before is not None:
        n_kept = max(0, min(commit_before - start, n_kept))
        look_group = filtered_bubble_groups[n_kept] if n_kept < len(filtered_bubble_groups) else []
        look_ids = {id(b) for b in look_group}
        kept_ids = {id(b) for b in text_bubbles}
        raw_idx = (panels[n_kept] or {}).get("raw_idx", {}) if n_kept < len(panels) else {}
        consumed = {raw_idx[id(b)] for b in look_group if id(b) in raw_idx and id(b) not in kept_ids}
        # A merged line keeps its end image's panel id, so spot lookahead lines by identity
        text_bubbles = [b for b in text_bubbles if id(b) not in look_ids]
        for img_i in range(commit_before, end):
            budgets.impacts_left += impacts_by_image.get(img_i, 0)
            impacts_by_image.pop(img_i, None)
        sfx_cues = [c for c in sfx_cues if not isinstance(c.panel_id, int) or c.panel_id < commit_before]
        ambience_signals = ambience_signals[:n_kept]
        ambience_sfx_words = {w: v for w, v in ambience_sfx_words.items() if int(w) < commit_before}

    if not text_bubbles and not allow_empty:
        logger.warning(f"No text bubbles formed for chapter {chapter_id}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No text bubbles could be formed from detected text."
        )
    
    logger.info(f"Formed {len(text_bubbles)} text bubbles")
    
    logger.info("Preprocessing text for TTS")
    preprocessed_texts = []
    speech_positions = []  # (panel, top) of each TTS line, for placing sound effects
    line_speakers = []  # (speaker, panel) per TTS line, for character voices
    line_pauses = []  # ms of silence before each TTS line (None = default)
    line_meta = []  # (image_index, bbox, kind) per TTS line
    prev_line = None  # (panel_id, bbox) of the previous TTS line
    pause_counts = {}
    panel_heights = {start + k: p["h"] for k, p in enumerate(panels) if p is not None}
    for bubble in text_bubbles:

        preprocessed = preprocess_text(bubble.text)
        # Tags go on after preprocessing, which would strip the brackets.
        # A bubble that was only a sound word ("HAHAHA") is sent as just its tag.
        if settings.TTS_AUDIO_TAGS and bubble.audio_tags:
            preprocessed = apply_tags(preprocessed, bubble.audio_tags)
        if preprocessed:  # Only include non-empty text
            preprocessed_texts.append(preprocessed)
            speech_positions.append(_position(bubble.panel_id, bubble.bounding_box))
            line_speakers.append((getattr(bubble, "speaker", "narrator"), bubble.panel_id))
            if getattr(bubble, "is_impact", False):
                kind = "impact"
            elif getattr(bubble, "speaker", "narrator") == "narrator":
                kind = "narration"
            else:
                kind = "dialogue"
            line_meta.append((bubble.panel_id, bubble.bounding_box, kind))
            if use_pauses:
                from backend.services import pauses
                bb = bubble.bounding_box
                box = (bb.left, bb.top, bb.width, bb.height) if bb is not None else None
                prev_box = prev_line[1] if prev_line else None
                tier = getattr(bubble, "llm_pause", None)
                if tier not in pauses.PAUSE_TIERS:
                    tier = pauses.pause_tier(
                        prev_box, box, panel_heights.get(bubble.panel_id, 1),
                        prev_line is None or prev_line[0] != bubble.panel_id)
                pause_counts[tier] = pause_counts.get(tier, 0) + 1
                line_pauses.append(pauses.tier_to_ms(tier, settings.AUDIO_PAUSE_DURATION_MS))
                prev_line = (bubble.panel_id, box)
            else:
                line_pauses.append(None)
    
    if not preprocessed_texts and not allow_empty:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No valid text after preprocessing."
        )
    
    logger.info(f"Preprocessed {len(preprocessed_texts)} text bubbles")
    timer.lap("preprocess")

    # Caps ElevenLabs spend per request, whatever OCR returned
    total_chars = sum(len(text) for text in preprocessed_texts)
    if budgets.chars_left is not None and budgets.chars_left < total_chars:
        logger.warning(f"Chapter {chapter_id} has {total_chars} characters of text; refusing TTS")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Chapter text exceeds {settings.TTS_MAX_CHARS_PER_CHAPTER} characters"
        )
    if budgets.chars_left is not None:
        budgets.chars_left -= total_chars

    # Per-line voices (None = narrator / single voice)
    final_speakers = None
    line_voices = [None] * len(preprocessed_texts)
    last_chain = seed_chain
    if use_speakers:
        if seed_chain is not None:
            # A leading stand-in line carries the previous range's speaker chain
            final_speakers = llm_speakers.resolve_speakers([seed_chain] + line_speakers)[1:]
        else:
            final_speakers = llm_speakers.resolve_speakers(line_speakers)
        for (raw, pnl) in line_speakers:
            if raw in llm_speakers.CHARACTER_SPEAKERS:
                last_chain = (raw, pnl)
            elif raw not in ("impact", "unknown"):
                last_chain = None
        voices = {
            "adult_female": settings.VOICE_ADULT_FEMALE, "adult_male": settings.VOICE_ADULT_MALE,
            "child_male": settings.VOICE_CHILD_MALE or settings.VOICE_ADULT_MALE,  # child voices optional
            "child_female": settings.VOICE_CHILD_FEMALE or settings.VOICE_ADULT_FEMALE,
        }
        line_voices = [voices.get(sp) or None for sp in final_speakers]

    art_ms = []
    art_prev = prev_line_pos  # (image_index, bbox) of the previous line; None for the chapter's first
    # Chapter-wide budget so many tall images can't add hours of silence
    art_left = max(0, int(settings.ART_PAUSE_MAX_TOTAL_SECONDS * 1000) - art_used_ms)
    for m in line_meta:
        a = art_pauses.art_pause_ms(art_prev, (m[0], m[1]), ocr.image_heights, ocr.image_widths)
        a = min(a, art_left)
        art_left -= a
        art_ms.append(a)
        art_prev = (m[0], m[1])

    return PreparedChapter(
        chapter_id=chapter_id,
        timer=timer,
        lines=[
            PreparedLine(text=t, voice_id=v, pause=p, image_index=m[0], bbox=m[1], kind=m[2], art_pause_ms=a)
            for t, v, p, m, a in zip(preprocessed_texts, line_voices, line_pauses, line_meta, art_ms)
        ],
        speech_positions=speech_positions,
        final_speakers=final_speakers,
        sfx_cues=sfx_cues,
        ambience_signals=ambience_signals,
        ambience_sfx_words=ambience_sfx_words,
        n_images=n_kept,
        bubble_count=len(text_bubbles),
        use_pauses=use_pauses,
        pause_counts=pause_counts,
        text_box_classifier=text_box_classifier,
        tts_service=tts_service,
        audio_stitcher=audio_stitcher,
        consumed=consumed,
        last_texts=preprocessed_texts[-3:],
        last_chain=last_chain if use_speakers else None,
        chars_used=total_chars,
        impacts_used=sum(impacts_by_image.values()),
    )


def _head_tail_budgets(use_llm: bool, use_speakers: bool, use_pauses: bool) -> tuple:
    """(head, tail) budgets: the head gets a few extra LLM calls, the tail a full set.

    chars/impacts are chapter-wide: the tail nets off what the head used.
    """
    from backend.services import llm_speakers
    head = ChapterBudgets.from_settings(use_llm, use_speakers, use_pauses)
    head.llm_calls = min(head.llm_calls, HEAD_LLM_CALLS)
    head.speaker_calls = min(head.speaker_calls, HEAD_LLM_CALLS)
    head.crops = min(head.crops, head.llm_calls * settings.LLM_MAX_ITEMS_PER_CALL)
    head.speaker_images = min(head.speaker_images, head.speaker_calls * llm_speakers.MAX_IMAGES_PER_CALL)
    tail = ChapterBudgets.from_settings(use_llm, use_speakers, use_pauses)
    return head, tail


async def _prepare_head(ocr: OcrData, k: int, budgets_head: ChapterBudgets, timer: StageTimer) -> PreparedChapter:
    """Prepare the lines of images [0, k). Image k is read as lookahead only.

    Its bubbles that merged into a head line are listed in .consumed.
    """
    n = len(ocr.image_bytes_list)
    # Only the head slice is OCR'd at this point; never look beyond the lookahead image
    assert all(r is not None for r in ocr.ocr_results[:min(k + 1, n)]), "head images not OCR'd"
    return await _prepare_range(
        ocr, 0, min(k + 1, n), budgets_head, final=False, timer=timer, commit_before=k)


async def _prepare_section(
    ocr: OcrData, start: int, end: int, prev_state: PreparedChapter, budgets: ChapterBudgets,
    final: bool, timer: StageTimer, sections_left: int = 1,
) -> PreparedChapter:
    """Prepare images [start, end) after prev_state (head or an earlier section).

    A non-final section also reads image `end` as lookahead (commit_before=end) and lists
    the bubbles it merged in .consumed; the final section reads to `end` (the chapter's
    end) and runs "to be continued" removal. budgets is shared across sections; this
    section may use at most ceil(remaining / sections_left) LLM and speaker calls and the
    unused part goes back to the pool. The result is usable as prev_state for the next section.
    """
    n = len(ocr.image_bytes_list)
    prev_pos = prev_state.last_line_pos
    if prev_pos is None and prev_state.lines:
        prev_pos = (prev_state.lines[-1].image_index, prev_state.lines[-1].bbox)
    art_used = max(prev_state.art_used_total, sum(line.art_pause_ms for line in prev_state.lines))

    sections_left = max(1, sections_left)
    pool_llm, pool_speaker = budgets.llm_calls, budgets.speaker_calls
    cap_llm, cap_speaker = -(-pool_llm // sections_left), -(-pool_speaker // sections_left)
    budgets.llm_calls, budgets.speaker_calls = cap_llm, cap_speaker
    try:
        prepared = await _prepare_range(
            ocr, start, min(end, n) if final else min(end + 1, n), budgets,
            prev_ctx=" ".join(prev_state.last_texts) or None, final=final,
            line_offset=len(prev_state.lines), timer=timer,
            commit_before=None if final else end,
            skip_first=prev_state.consumed, seed_chain=prev_state.last_chain,
            prev_line_pos=prev_pos, art_used_ms=art_used)
    finally:
        budgets.llm_calls += pool_llm - cap_llm
        budgets.speaker_calls += pool_speaker - cap_speaker
    if prepared.lines:
        prepared.last_line_pos = (prepared.lines[-1].image_index, prepared.lines[-1].bbox)
    else:
        prepared.last_line_pos = prev_pos
    if not prepared.last_texts:  # empty section: keep the neighbour context
        prepared.last_texts = list(prev_state.last_texts)
    prepared.art_used_total = art_used + sum(line.art_pause_ms for line in prepared.lines)
    return prepared


def _net_tail_budgets(head_state: PreparedChapter, budgets_tail: ChapterBudgets) -> None:
    """Subtract what the head used from the tail budgets. Raises HTTPException when the
    chapter text (head + tail) exceeds the TTS character cap. Call once, before the first tail section."""
    if budgets_tail.chars_left is not None:
        budgets_tail.chars_left -= head_state.chars_used
        if budgets_tail.chars_left < 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Chapter text exceeds {settings.TTS_MAX_CHARS_PER_CHAPTER} characters"
            )
    budgets_tail.impacts_left = max(0, budgets_tail.impacts_left - head_state.impacts_used)


async def _prepare_tail(
    ocr: OcrData, k: int, head_state: PreparedChapter, budgets_tail: ChapterBudgets, timer: StageTimer,
) -> PreparedChapter:
    """Prepare images [k, n) after the head as one section (see _net_tail_budgets)."""
    _net_tail_budgets(head_state, budgets_tail)
    return await _prepare_section(
        ocr, k, len(ocr.image_bytes_list), head_state, budgets_tail, True, timer)


def _section_factories(
    ocr: OcrData, k: int, head_state: PreparedChapter, budgets_tail: ChapterBudgets, timer: StageTimer,
) -> list:
    """Factories (prev part -> PreparedChapter) for the tail images [k, n), in sections of
    STREAM_SECTION_IMAGES images (0 = one section). Each OCRs its images plus one lookahead
    image. The first nets the head's usage out of budgets_tail."""
    n = len(ocr.image_bytes_list)
    size = int(settings.STREAM_SECTION_IMAGES)
    size = (n - k) if size <= 0 else size
    bounds = [(s0, min(s0 + size, n)) for s0 in range(k, n, size)]
    total = len(bounds)
    ocr_done = [k + 1]  # images [0, k] are already OCR'd

    def make(i: int, start: int, end: int):
        async def factory(prev: PreparedChapter) -> PreparedChapter:
            final = i == total - 1
            t0 = time.perf_counter()
            await _ocr_range(ocr, ocr_done[0], min(end + 1, n) if not final else n, timer,
                             lap="tail_ocr" if total == 1 else f"section_{i}_ocr")
            ocr_done[0] = max(ocr_done[0], end + 1)
            if total == 1:  # whole tail in one section
                result = await _prepare_tail(ocr, start, prev, budgets_tail, timer)
            else:
                if i == 0:
                    _net_tail_budgets(head_state, budgets_tail)
                result = await _prepare_section(
                    ocr, start, end, prev, budgets_tail, final, timer, sections_left=total - i)
            timer.lap(f"section_{i}_prep")
            logger.info(f"Section {i + 1}/{total}: images {start}-{end - 1} prepared in "
                        f"{time.perf_counter() - t0:.2f}s")
            return result
        return factory

    return [make(i, a, b) for i, (a, b) in enumerate(bounds)]


async def _tts_lines(prepared: PreparedChapter, start: int, end: int, limiter: asyncio.Semaphore) -> List[TTSResult]:
    """TTS for prepared.lines[start:end]; reading_order stays chapter-wide (1-based)."""
    lines = prepared.lines[start:end]
    tts_kwargs = {}
    if prepared.final_speakers is not None:
        tts_kwargs["voice_ids"] = [ln.voice_id for ln in lines]
    results = await prepared.tts_service.generate_speech_batch(
        [ln.text for ln in lines],
        voice_id = settings.ELEVENLABS_VOICE_ID,  # narrator / single voice
        limiter = limiter,
        **tts_kwargs
    )
    if start and results:
        results = [replace(r, reading_order=r.reading_order + start) for r in results]
    return results


def _apply_line_pauses(prepared: PreparedChapter, tts_results: List[TTSResult]) -> List[TTSResult]:
    """Give each speech clip its line's pause tier (no-op when pause tiers are off)."""
    if not prepared.use_pauses and not any(ln.art_pause_ms for ln in prepared.lines):
        return tts_results
    line_pauses = [ln.pause for ln in prepared.lines]
    art = [ln.art_pause_ms for ln in prepared.lines]

    def pause_for(i: int) -> Optional[int]:
        own = line_pauses[i] if prepared.use_pauses else None
        if not art[i]:
            return own
        # Art silence replaces the line's normal pause when longer; never added to it
        return max(settings.AUDIO_PAUSE_DURATION_MS if own is None else own, art[i])

    return [
        replace(r, pause_before_ms=pause_for(r.reading_order - 1))
        if not r.optional and 1 <= r.reading_order <= len(line_pauses) else r
        for r in tts_results
    ]


async def _render_lines(prepared: PreparedChapter) -> tuple:
    """TTS, SFX and stitching. Returns (mp3_bytes, duration_ms, missing_lines)."""
    chapter_id = prepared.chapter_id
    timer = prepared.timer
    tts_service = prepared.tts_service
    audio_stitcher = prepared.audio_stitcher
    sfx_cues = prepared.sfx_cues
    speech_positions = prepared.speech_positions
    preprocessed_texts = [ln.text for ln in prepared.lines]
    use_pauses = prepared.use_pauses
    final_speakers = prepared.final_speakers

    sfx_task = None
    # One limiter shared by TTS and SFX so freed slots go to whoever needs them
    api_limiter = asyncio.Semaphore(max(1, int(settings.ELEVENLABS_MAX_PARALLEL_REQUESTS)))
    try:
        if settings.SFX_ENABLED and sfx_cues and settings.SFX_MAX_CLIPS_PER_CHAPTER > 0:
            sfx_cues = _cap_prompt_cues(sfx_cues)[:settings.SFX_MAX_CLIPS_PER_CHAPTER]
            logger.info(f"Fetching {len(sfx_cues)} sound effects alongside TTS")
            try:
                sfx_task = asyncio.create_task(_fetch_sfx_clips(SoundEffectService(), sfx_cues, api_limiter))
            except Exception as e:
                logger.warning(f"Sound effects unavailable: {type(e).__name__}")

        logger.info(f"Generating TTS for {len(preprocessed_texts)} bubbles")
        if final_speakers is not None:
            counts = {sp: final_speakers.count(sp) for sp in sorted(set(final_speakers))}
            logger.info(f"Character voices per speaker: {counts}")
            for n, sp in enumerate(final_speakers, 1):
                logger.debug(f"Line {n} speaker: {sp}")

        try:
            tts_results = await _tts_lines(prepared, 0, len(prepared.lines), api_limiter)
            timer.lap("tts")
        except Exception as e:
            if sfx_task:
                sfx_task.cancel()
            logger.error(f"TTS generation failed for chapter {chapter_id}: {e}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=client_error_detail("TTS generation failed", e)
            )
    
        if not tts_results:
            logger.error(f"TTS generated no audio for chapter {chapter_id}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="TTS generation produced no audio. Please try again."
            )
    
        logger.info(f"Generated {len(tts_results)} audio clips")
        if use_pauses:
            logger.info(f"Pause tiers: {dict(sorted(prepared.pause_counts.items()))}")
            tts_results = _apply_line_pauses(prepared, tts_results)

        # Lines still without audio after retries (1-based reading order). The
        # chapter is returned without them rather than failing, but reported.
        returned_orders = {result.reading_order for result in tts_results if not result.optional}
        missing_lines = [n for n in range(1, len(preprocessed_texts) + 1) if n not in returned_orders]
        if missing_lines:
            logger.warning(
                f"Chapter {chapter_id} is missing audio for {len(missing_lines)}/"
                f"{len(preprocessed_texts)} lines: {missing_lines}"
            )
    
        if sfx_task:
            try:
                sfx_clips = await sfx_task
                tts_results = _merge_sfx(tts_results, speech_positions, sfx_clips)
                logger.info(f"Mixed {len(sfx_clips)} sound effects into chapter {chapter_id}")
            except Exception as e:
                logger.warning(f"Sound effects skipped for chapter {chapter_id}: {type(e).__name__}")
            timer.lap("sfx")
    finally:
        if sfx_task and not sfx_task.done():
            sfx_task.cancel()

    ambience = []
    if settings.AMBIENCE_ENABLED:
        ambience = await asyncio.to_thread(
            _build_ambience, prepared.ambience_signals, prepared.ambience_sfx_words, speech_positions,
            tts_results, prepared.n_images,
        )

    logger.info("Stitching audio clips")
    try:
        # One pass: the duration comes from the stitched audio, no second decode
        stitch_kwargs = {"ambience": ambience} if ambience else {}
        try:
            mp3_bytes, duration_ms = await asyncio.to_thread(
                audio_stitcher.stitch_audio_clips_with_duration, tts_results, output_format="mp3",
                **stitch_kwargs
            )
        except Exception as e:
            if not ambience:
                raise
            logger.warning(f"Stitching with ambience failed ({type(e).__name__}); retrying without")
            mp3_bytes, duration_ms = await asyncio.to_thread(
                audio_stitcher.stitch_audio_clips_with_duration, tts_results, output_format="mp3"
            )
        timer.lap("stitch")
    except Exception as e:
        logger.error(f"Audio stitching failed for chapter {chapter_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=client_error_detail("Audio stitching failed", e)
        )

    return mp3_bytes, duration_ms, missing_lines


def _validate_chapter_request(chapter_id: str, images: List[UploadFile]) -> StageTimer:
    """Shared input checks for the chapter endpoints; returns a fresh timer."""
    if not CHAPTER_ID_PATTERN.match(chapter_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="chapter_id must be 1-64 characters: letters, digits, '-' or '_'"
        )

    logger.info(f"Processing chapter {chapter_id} with {len(images)} images")
    timer = StageTimer()

    if not images:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No images provided"
        )

    if len(images) > settings.MAX_IMAGES_PER_REQUEST:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Too many images: {len(images)}. "
                f"Maximum is {settings.MAX_IMAGES_PER_REQUEST} per request."
            )
        )
    return timer


@router.post(
    "/chapter",
    responses={
        200: {"description": "Chapter processed successfully, MP3 file returned", "content": {"audio/mpeg": {}}},
        400: {"model": ProcessingError, "description": "Invalid request"},
        500: {"model": ProcessingError, "description": "Processing failed"},
        503: {"model": ProcessingError, "description": "Service not configured"}
    },
    summary="Process Webtoon Chapter",
    description="Full pipeline: OCR → Text Grouping → TTS → Audio Stitching",
    dependencies=[Depends(enforce_request_limits)]
)
async def process_chapter(
    chapter_id: str = Form(..., description="Unique chapter identifier"),
    images: List[UploadFile] = File(..., description="Ordered chapter images"),
    voice_id: Optional[str] = Form(None, description="Custom voice ID (optional)")
) -> StreamingResponse:
    """
    Process a complete Webtoon chapter through the full OCR → TTS pipeline.
    Returns an MP3 audio file.
    """
    timer = _validate_chapter_request(chapter_id, images)

    try:
        prepared = await _prepare_chapter(chapter_id, images, timer)
        mp3_bytes, duration_ms, missing_lines = await _render_lines(prepared)
        text_box_classifier = prepared.text_box_classifier

        logger.info(
            f"Successfully processed chapter {chapter_id}: "
            f"{prepared.bubble_count} bubbles, "
            f"{duration_ms}ms duration, "
            f"{len(mp3_bytes)} bytes"
        )
        
        if text_box_classifier.collect_ml_data and text_box_classifier.ml_data_collector:
            try:
                csv_path = text_box_classifier.ml_data_collector.save()
                if csv_path:
                    stats = text_box_classifier.ml_data_collector.get_stats()
                    logger.info(
                        f"💾 ML data saved to: {csv_path}\n"
                        f"   Total: {stats['total']}, "
                        f"Dialogue: {stats['dialogue']}, "
                        f"Background: {stats['background']}, "
                        f"Needs review: {stats['needs_review']}"
                    )
            except Exception as e:
                logger.warning(f"Failed to save ML data: {e}")
        timer.lap("ml_save")

        logger.info(
            f"⏱️ Chapter {chapter_id} timings ({len(images)} images, "
            f"{len(prepared.lines)} TTS lines): {timer.summary()}"
        )

        headers = {
            "Content-Disposition": f'attachment; filename="chapter_{chapter_id}.mp3"',
            "X-Chapter-ID": chapter_id,
            "X-Bubble-Count": str(prepared.bubble_count),
            "X-Duration-MS": str(duration_ms),
            "X-Format": "mp3",
            "Server-Timing": timer.server_timing_header()
        }
        if missing_lines:
            headers["X-Missing-Lines"] = ",".join(str(n) for n in missing_lines)

        return StreamingResponse(
            io.BytesIO(mp3_bytes),
            media_type="audio/mpeg",
            headers=headers
        )



    except HTTPException:
        logger.info(f"⏱️ Chapter {chapter_id} failed after: {timer.summary()}")
        raise
    except Exception as e:
        logger.info(f"⏱️ Chapter {chapter_id} failed after: {timer.summary()}")
        logger.error(f"Unexpected error processing chapter {chapter_id}: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected error: {str(e)}" if settings.DEBUG else "Processing failed"
        )


def _ndjson(event: dict) -> bytes:
    return (json.dumps(event, separators=(",", ":")) + "\n").encode("utf-8")


def _bbox_dict(box) -> Optional[dict]:
    if box is None:
        return None
    try:
        return {k: getattr(box, k) for k in ("left", "top", "right", "bottom")}
    except AttributeError:
        return None


async def _stream_events(
    request: Optional[Request], prepared: PreparedChapter,
    tail_factory=None,
    tail_timer: Optional[StageTimer] = None,
    check_disconnect: bool = True,
):
    """Yield NDJSON events: one per audio chunk, then done (or error).

    TTS for every line of a part starts at once on a shared limiter; chunks are
    awaited in order. tail_factory is one zero-argument factory (the whole tail) or a list of
    section factories, each called with the previous part and returning the next PreparedChapter.
    Prep of the first section starts when iteration begins; prep of section i+1 starts as section
    i's TTS begins (lookahead of exactly one). Chunk and line numbering continue across parts;
    the chunk ramp restarts per part. Sound effects and ambience are not mixed in stream mode.
    """
    chapter_id = prepared.chapter_id
    limiter = asyncio.Semaphore(max(1, int(settings.ELEVENLABS_MAX_PARALLEL_REQUESTS)))
    tasks: list = []
    missing_lines: List[int] = []
    emitted = 0
    total_ms = 0
    bubble_count = 0
    offset = 0  # lines in earlier parts
    first_chunk_ms: Optional[int] = None
    tail_task: Optional["asyncio.Task"] = None
    if tail_factory is None:
        factories: list = []
    elif isinstance(tail_factory, (list, tuple)):
        factories = list(tail_factory)
    else:
        single = tail_factory

        async def _single(_prev: PreparedChapter) -> PreparedChapter:
            return await single()
        factories = [_single]
    try:
        for stage in range(len(factories) + 1):
            if stage == 0:
                part = prepared
            else:
                part = await tail_task
                tail_task = None
                if tail_timer is not None:
                    prepared.timer.stages["tail_prep"] = tail_timer.total
            if stage < len(factories):
                tail_task = asyncio.create_task(factories[stage](part))
            lines = part.lines
            bubble_count += part.bubble_count
            plan = plan_chunks(lines, settings.STREAM_FIRST_CHUNK_LINES, settings.STREAM_MAX_CHUNK_LINES)
            part_tasks = [asyncio.create_task(_tts_lines(part, c[0], c[-1] + 1, limiter)) for c in plan]
            tasks.extend(part_tasks)
            if part.sfx_cues:
                logger.info("Stream mode: sound effects are not mixed in")
            for chunk, task in zip(plan, part_tasks):
                if check_disconnect and request is not None and await request.is_disconnected():
                    logger.info(f"Client disconnected from chapter {chapter_id} stream; stopping")
                    return
                try:
                    results = await task
                except Exception as e:
                    logger.error(f"TTS failed for a chunk of chapter {chapter_id}: {type(e).__name__}")
                    results = []
                results = _apply_line_pauses(part, results)
                returned = {r.reading_order for r in results}
                orders = [i + 1 for i in chunk]
                missing_lines.extend(n + offset for n in orders if n not in returned)
                if not results:
                    continue

                ordered = sorted(results, key=lambda r: r.reading_order)
                lead_ms = 0
                if emitted > 0:
                    first = ordered[0]
                    own = first.pause_before_ms
                    lead_ms = max(0, int(settings.AUDIO_PAUSE_DURATION_MS if own is None else own))
                clips = ordered
                if lead_ms > 0:
                    buf = io.BytesIO()
                    AudioSegment.silent(duration=lead_ms, frame_rate=44100).export(buf, format="mp3")
                    silence = TTSResult(text="", audio_bytes=buf.getvalue(), reading_order=0,
                                        voice_id=ordered[0].voice_id, optional=True)
                    clips = [silence, replace(ordered[0], pause_before_ms=0)] + ordered[1:]

                mp3_bytes, duration_ms, timeline = await asyncio.to_thread(
                    part.audio_stitcher.stitch_with_timeline, clips, "mp3", None
                )
                if lead_ms > 0:
                    timeline = timeline[1:]
                events = []
                for r, span in zip(ordered, timeline):
                    if span is None:
                        missing_lines.append(r.reading_order + offset)
                        continue
                    ln = lines[r.reading_order - 1]
                    events.append({
                        "line_index": r.reading_order + offset, "image_index": ln.image_index,
                        "bbox": _bbox_dict(ln.bbox), "kind": ln.kind,
                        "start_ms": span[0], "end_ms": span[1],
                        "art_pause_ms": ln.art_pause_ms,
                    })
                yield _ndjson({
                    "type": "chunk", "index": emitted,
                    "audio_b64": base64.b64encode(mp3_bytes).decode("ascii"),
                    "duration_ms": duration_ms, "lines": events,
                })
                if first_chunk_ms is None:
                    first_chunk_ms = int(prepared.timer.total * 1000)
                emitted += 1
                total_ms += duration_ms
            offset += len(lines)

        if emitted == 0:
            raise RuntimeError("no audio produced")
        logger.info(
            f"Stream timings for chapter {chapter_id}: {prepared.timer.summary()} "
            f"first_chunk_ms={first_chunk_ms} total_ms={int(prepared.timer.total * 1000)}"
        )
        yield _ndjson({
            "type": "done", "chunk_count": emitted, "duration_ms": total_ms,
            "bubble_count": bubble_count, "missing_lines": sorted(set(missing_lines)),
        })
    except Exception as e:
        logger.error(f"Stream for chapter {chapter_id} failed: {type(e).__name__}")
        logger.debug("Stream failure details", exc_info=True)
        yield _ndjson({"type": "error", "message": "Processing failed"})
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        if tail_task is not None and not tail_task.done():
            tail_task.cancel()


# Chapter cache (stream endpoint only) ------------------------------------------------

CLAIM_STALE_SECONDS = 30.0  # owner presumed dead after this long without a heartbeat
FOLLOW_POLL_SECONDS = 0.2
FOLLOW_MAX_SECONDS = 900.0  # hard cap on how long one follower tails a build
_cache: Optional[ChapterCache] = None
_cache_dir: Optional[str] = None


def _chapter_cache() -> ChapterCache:
    global _cache, _cache_dir
    if _cache is None or _cache_dir != settings.CACHE_DIR:
        if _cache is not None:
            _cache.close()
        # OCR cache takes CACHE_MAX_BYTES // 4; chapters get the rest so the total stays within the cap
        chapter_bytes = settings.CACHE_MAX_BYTES - settings.CACHE_MAX_BYTES // 4
        _cache = ChapterCache(settings.CACHE_DIR, chapter_bytes, settings.CACHE_TTL_DAYS)
        _cache_dir = settings.CACHE_DIR
    return _cache


def _compute_cache_key(image_bytes_list: List[bytes]) -> str:
    return cache_key(image_digests(image_bytes_list), pipeline_fingerprint())


async def _await_polling(request: Optional[Request], task: "asyncio.Future") -> bool:
    """Wait for task, polling for client disconnect. False (task cancelled) if the client left.
    With request None (detached build) there is no client: just wait."""
    if request is None:
        await asyncio.wait({task})
        return True
    while True:
        done, _ = await asyncio.wait({task}, timeout=0.25)
        if done:
            return True
        if await request.is_disconnected():
            task.cancel()
            try:
                await task
            except BaseException:
                pass
            return False


def _replay_response(chapter_id: str, events: List[dict]) -> StreamingResponse:
    events = list(events)
    events[-1] = {**events[-1], "cached": True}

    async def _replay():
        for ev in events:
            yield _ndjson(ev)

    return StreamingResponse(
        _replay(), media_type="application/x-ndjson", headers={"X-Chapter-ID": chapter_id},
    )


_NO_BYTES = b""
FOLLOW_MAX_CONCURRENT = 200  # per worker
_followers = 0


async def _follow(cache: ChapterCache, key: str, request: Optional[Request]):
    """Tail a live build's .partial file as NDJSON until its done/error line.

    Only this follower stops on client disconnect; the build keeps running."""
    deadline = time.monotonic() + FOLLOW_MAX_SECONDS
    err = _ndjson({"type": "error", "message": "Processing failed"})
    path = cache.partial_path(key)
    fh = None
    global _followers
    _followers += 1
    seen_owner: Optional[str] = None

    def _gone(info) -> bool:
        nonlocal seen_owner
        if info is None or info[1] > PARTIAL_STALE_SECONDS:
            return True
        if seen_owner is None:
            seen_owner = info[0]
        return info[0] != seen_owner  # taken over: this build is dead

    try:
        while fh is None and path is not None:
            try:
                fh = open(path, "rb")
            except FileNotFoundError:
                events = await asyncio.to_thread(cache.get, key)
                if events is not None:  # promoted before we opened it
                    for ev in events:
                        yield _ndjson(ev)
                    return
                state = await asyncio.to_thread(cache.claim_info, key)
                if _gone(state) or time.monotonic() >= deadline:
                    yield err
                    return
                if request is not None and await request.is_disconnected():
                    return
                await asyncio.sleep(FOLLOW_POLL_SECONDS)
        if fh is None:
            yield err
            return
        buf = _NO_BYTES
        dead = False
        while True:
            data = fh.read()
            if data:
                buf += data
                while True:
                    nl = buf.find(b"\n")
                    if nl < 0:
                        break
                    line, buf = buf[: nl + 1], buf[nl + 1:]
                    yield line
                    if line.startswith(b'{"type":"done"') or line.startswith(b'{"type":"error"'):
                        return
                continue
            if dead or time.monotonic() >= deadline:
                yield err
                return
            if request is not None and await request.is_disconnected():
                return
            state = await asyncio.to_thread(cache.claim_info, key)
            if _gone(state):
                dead = True  # one more read to drain what the build wrote before it ended
                continue
            await asyncio.sleep(FOLLOW_POLL_SECONDS)
    finally:
        _followers -= 1
        if fh is not None:
            fh.close()


def _follow_response(chapter_id: str, cache: ChapterCache, key: str, request: Optional[Request]) -> StreamingResponse:
    if _followers >= FOLLOW_MAX_CONCURRENT:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Server busy; retry shortly",
            headers={"Retry-After": "5"},
        )
    return StreamingResponse(
        _follow(cache, key, request), media_type="application/x-ndjson",
        headers={"X-Chapter-ID": chapter_id},
    )


_HASH_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class LookupRequest(BaseModel):
    chapter_id: str = Field(..., pattern=r"^[A-Za-z0-9_-]{1,64}$")
    image_hashes: List[str] = Field(..., min_length=1)

    @field_validator("image_hashes")
    @classmethod
    def _check_hashes(cls, v: List[str]) -> List[str]:
        if not all(_HASH_PATTERN.match(h) for h in v):
            raise ValueError("image_hashes must be lowercase 64-char sha256 hex")
        return v


@router.post(
    "/chapter/lookup",
    responses={
        200: {"description": "Cached NDJSON stream", "content": {"application/x-ndjson": {}}},
        
        404: {"description": "Not cached, or streaming/cache disabled"},
        422: {"description": "Invalid request"},
    },
    summary="Replay a cached chapter by image hashes (no upload, no provider calls)",
    dependencies=[Depends(enforce_request_limits)]
)
async def lookup_chapter_cache(body: LookupRequest, request: Request) -> Response:
    if settings.STREAM_ENABLED is not True or settings.CACHE_ENABLED is not True:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")
    if len(body.image_hashes) > settings.MAX_IMAGES_PER_REQUEST:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Too many images. Maximum is {settings.MAX_IMAGES_PER_REQUEST} per request.",
        )
    key = cache_key(body.image_hashes, pipeline_fingerprint())
    cache = _chapter_cache()
    events = await asyncio.to_thread(cache.get, key)
    if events is None:
        state = await asyncio.to_thread(cache.claim_state, key)
        if state is not None and state[1] <= CLAIM_STALE_SECONDS:
            return _follow_response(body.chapter_id, cache, key, request)
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not cached")
    logger.info("Chapter cache lookup hit for chapter %s (key %s)", body.chapter_id, key[:8])
    return _replay_response(body.chapter_id, events)


@router.post(
    "/chapter/stream",
    responses={
        200: {"description": "NDJSON stream of audio chunk events", "content": {"application/x-ndjson": {}}},
        400: {"model": ProcessingError, "description": "Invalid request"},
        404: {"description": "Streaming disabled"},
        500: {"model": ProcessingError, "description": "Processing failed"},
        503: {"model": ProcessingError, "description": "Service not configured"}
    },
    summary="Process Webtoon Chapter (chunked stream)",
    dependencies=[Depends(enforce_request_limits)]
)
async def process_chapter_stream(
    request: Request,
    chapter_id: str = Form(..., description="Unique chapter identifier"),
    images: List[UploadFile] = File(..., description="Ordered chapter images"),
    voice_id: Optional[str] = Form(None, description="Custom voice ID (optional)")
) -> Response:
    """Like /chapter, but returns NDJSON events with base64 MP3 chunks as they finish."""
    if settings.STREAM_ENABLED is not True:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")
    timer = _validate_chapter_request(chapter_id, images)
    cache = _chapter_cache() if settings.CACHE_ENABLED is True else None
    pre: dict = {}  # image bytes already read for the cache lookup

    async def _prep():
        tail_factory = None
        tail_timer = None
        k = int(settings.STREAM_HEAD_IMAGES)
        if 0 < k < len(images):
            ocr = pre.get("ocr") or await _read_images(chapter_id, images, timer)
            await _ocr_range(ocr, 0, min(k + 1, len(images)), timer)
            use_llm = llm_available()
            use_speakers = use_llm and settings.CHARACTER_VOICES_ENABLED is True
            use_pauses = settings.AUDIO_DYNAMIC_PAUSES_ENABLED is True
            budgets_head, budgets_tail = _head_tail_budgets(use_llm, use_speakers, use_pauses)
            prepared = await _prepare_head(ocr, k, budgets_head, timer)
            timer.lap("head_prep")
            tail_timer = StageTimer()
            tail_factory = _section_factories(ocr, k, prepared, budgets_tail, tail_timer)
        elif pre.get("ocr") is not None:
            ocr = pre["ocr"]
            await _ocr_range(ocr, 0, len(ocr.image_bytes_list), timer)
            prepared = await _prepare_from_ocr(ocr, timer)
        else:
            prepared = await _prepare_chapter(chapter_id, images, timer)
        return prepared, tail_factory, tail_timer

    if cache is None:
        return await _direct_stream(request, chapter_id, _prep)

    owner = uuid.uuid4().hex
    key: Optional[str] = None
    try:
        read_task = asyncio.ensure_future(_read_images(chapter_id, images, timer))
        try:
            if not await _await_polling(request, read_task):
                logger.info("client disconnected during prep")
                return Response(status_code=499)
        except asyncio.CancelledError:
            read_task.cancel()
            raise
        pre["ocr"] = read_task.result()
        key = await asyncio.to_thread(_compute_cache_key, pre["ocr"].image_bytes_list)

        events = await asyncio.to_thread(cache.get, key)
        if events is not None:
            logger.info("Chapter cache hit for chapter %s", chapter_id)
            return _replay_response(chapter_id, events)
        state = await asyncio.to_thread(cache.claim_state, key)
        if state is not None and state[1] <= CLAIM_STALE_SECONDS:
            return _follow_response(chapter_id, cache, key, request)
        claimed = await asyncio.to_thread(cache.try_claim, key, owner)
        if not claimed and state is not None:
            claimed = await asyncio.to_thread(cache.take_over_stale, key, owner, CLAIM_STALE_SECONDS)
            if claimed:
                logger.warning("Took over stale chapter claim")
        if not claimed:
            return _follow_response(chapter_id, cache, key, request)
        events = await asyncio.to_thread(cache.get, key)
        if events is not None:  # the previous owner finished between our get and claim
            await asyncio.to_thread(cache.release_claim, key, owner)
            return _replay_response(chapter_id, events)

        async def make_events():
            # Runs in the detached build: only pre["ocr"] bytes, never the UploadFiles (request may be gone)
            try:
                prepared, tail_factory, tail_timer = await _prep()
            except HTTPException as e:
                logger.error("Chapter build prep rejected (%s)", e.status_code)
                if 400 <= e.status_code < 500:
                    return _single_error(str(e.detail), retryable=False)
                return _single_error("Processing failed")
            except Exception as e:
                logger.error("Chapter build prep failed: %s", type(e).__name__)
                logger.debug("Prep failure details", exc_info=True)
                return _single_error("Processing failed")
            return _stream_events(None, prepared, tail_factory, tail_timer, check_disconnect=False)

        try:
            start_build(cache, key, owner, make_events, client=getattr(getattr(request, "state", None), "client_id", None))
        except ClientBusy:
            await asyncio.to_thread(cache.release_claim, key, owner)
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail="Too many concurrent builds; retry shortly",
                headers={"Retry-After": "5"},
            )
        except BuildBusy:
            await asyncio.to_thread(cache.release_claim, key, owner)
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Server busy; retry shortly",
                headers={"Retry-After": "5"},
            )
        return _follow_response(chapter_id, cache, key, request)
    except HTTPException:
        raise
    except asyncio.CancelledError:
        raise
    except Exception as e:
        logger.error(f"Unexpected error preparing chapter {chapter_id}: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected error: {str(e)}" if settings.DEBUG else "Processing failed"
        )


async def _single_error(message: str, retryable: Optional[bool] = None):
    ev = {"type": "error", "message": message}
    if retryable is not None:
        ev["retryable"] = retryable
    yield _ndjson(ev)


async def _direct_stream(request: Request, chapter_id: str, prep) -> Response:
    """Cache disabled: stream straight to this client; a disconnect cancels the work."""
    prep_task = None
    try:
        prep_task = asyncio.ensure_future(prep())
        if not await _await_polling(request, prep_task):
            logger.info("client disconnected during prep")
            return Response(status_code=499)
        prepared, tail_factory, tail_timer = prep_task.result()
        return StreamingResponse(
            _stream_events(request, prepared, tail_factory, tail_timer),
            media_type="application/x-ndjson",
            headers={"X-Chapter-ID": chapter_id},
        )
    except HTTPException:
        raise
    except asyncio.CancelledError:
        if prep_task is not None:
            prep_task.cancel()
        raise
    except Exception as e:
        logger.error(f"Unexpected error preparing chapter {chapter_id}: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected error: {str(e)}" if settings.DEBUG else "Processing failed"
        )
