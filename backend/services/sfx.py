"""
Sound-effect (SFX) detection for background text boxes.

Pure logic: no network, no config. Finds boxes made up entirely of physical
SFX words (BANG, KNOCK, THUD...) and turns them into SfxCue objects. Emotion
sounds (SOB, SIGH, HAHA...) are handled by audio_tags and are never SFX.
"""

import hashlib
import io
import logging
import os
import random
import re
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import requests
from elevenlabs.api.error import APIError
from pydub import AudioSegment

from backend.config import settings
from backend.services.audio_tags import CUE_TAGS
from backend.services.tts import (
    RETRY_BASE_DELAY_SECONDS,
    _is_retryable,
    _raise_api_error,
    _read_limited,
    is_mp3,
)

logger = logging.getLogger(__name__)

INTENSITY_SOFT = "soft"
INTENSITY_NORMAL = "normal"
INTENSITY_LOUD = "loud"

MAX_SFX_TOKENS = 6
MAX_PROMPT_CACHE_FILES = 500  # cap on cached p_<hash>_<n>.mp3 prompt clips
_PROMPT_CACHE_FILE = re.compile(r"^p_[0-9a-f]{16}_\d+\.mp3$")

# Decode limit = configured length x this + 1s, so a hostile/poisoned clip can't blow up memory
DECODE_LENGTH_FACTOR = 2


def _decode_limit_seconds() -> float:
    return settings.SFX_DURATION_SECONDS * DECODE_LENGTH_FACTOR + 1

# Box area / image area. Calibrated on real SFX boxes (% of image area):
# p10 0.69, p25 1.98, p50 4.94, p75 12.26, p90 23.36 → loud ≈ top quartile
# (>=12%), soft ≈ bottom quartile (<2%), the middle half is normal.
LOUD_AREA_RATIO = 0.12
SOFT_AREA_RATIO = 0.02

# "!" count in a box at or above this → loud
LOUD_EXCLAMATIONS = 3

# Same-word boxes in one panel within this centre distance (pixels) collapse
MERGE_DISTANCE = 400

_RANK = {INTENSITY_SOFT: 0, INTENSITY_NORMAL: 1, INTENSITY_LOUD: 2}


def _stretch(word: str) -> str:
    """'BANG' → 'B+A+N+G+' so stretched lettering (BAAANG) still matches."""
    return "".join(f"{c}+" for c in word)


def _entry(pattern: str, word: str, prompts: List[str], stretch: bool = True) -> Tuple[re.Pattern, str, List[str]]:
    regex = _stretch(pattern) if stretch else pattern
    return re.compile(regex), word, prompts


# Prompts describe the SOUND, not its cause, for ambiguous words (a BANG may
# be a gunshot, a door or a hit). Context-aware prompts (from nearby dialogue)
# are a planned follow-up.
# (whole-word regex on uppercase letters, canonical WORD, prompt variants)
SFX_LEXICON: List[Tuple[re.Pattern, str, List[str]]] = [
    # Impacts
    (re.compile(r"B+A+N+G+|B+B+O+"), "BANG", ["a sharp, loud bang, punchy comic sound effect", "a single short percussive bang", "a loud sudden bang with a quick decay"]),
    _entry("THUD", "THUD", ["a dull heavy thud", "a low muffled thud, short comic sound effect"]),
    _entry("THUMP", "THUMP", ["a dull thump", "a low soft thump, short comic sound effect"]),
    _entry("WHAM", "WHAM", ["a hard punchy impact", "a sharp loud wham, comic sound effect"]),
    _entry("SMACK", "SMACK", ["a sharp smack", "a short crisp smack, comic sound effect"]),
    _entry("SLAP", "SLAP", ["a sharp slap", "a short crisp slapping sound, comic sound effect"]),
    _entry("PUNCH", "PUNCH", ["a hard dull impact", "a short heavy punchy hit, comic sound effect"]),
    _entry("BAM", "BAM", ["a sudden sharp bam", "a short punchy bam, comic sound effect"]),
    _entry("POW", "POW", ["a punchy pow impact", "a sharp short pow, comic sound effect"]),
    _entry("WHACK", "WHACK", ["a sharp whack", "a short crisp whack, comic sound effect"]),
    # Gunshots / explosions
    _entry("BOOM", "BOOM", ["a deep booming impact", "a loud low boom with a long rumbling tail", "a big deep boom, cinematic sound effect"]),
    _entry("BLAM", "BLAM", ["a sharp, loud blam, punchy comic sound effect", "a single short percussive blam"]),
    _entry("BANGBANG", "BANG", ["a sharp, loud bang, punchy comic sound effect"], stretch=False),
    _entry("KABOOM", "KABOOM", ["a huge deep boom with a long rumbling tail", "a very loud booming blast, cinematic sound effect"]),
    _entry("CRACKLE", "CRACKLE", ["fire crackling", "electric crackling sparks"]),
    # Doors / knocks
    _entry("KNOCK", "KNOCK", ["a short hollow knock", "a few knocks on a wooden surface"]),
    _entry("TOK", "KNOCK", ["a short hollow knock", "a light hollow tap on wood"]),
    _entry("SLAM", "SLAM", ["a heavy slam", "a loud heavy slam with a short echo, comic sound effect"]),
    _entry("CREAK", "CREAK", ["a creaking wooden door", "a slow creak"]),
    _entry("CLICK", "CLICK", ["a small click", "a lock clicking"]),
    # Crashes / breaking
    _entry("CRASH", "CRASH", ["a loud crash", "something heavy crashing down"]),
    _entry("SMASH", "SMASH", ["a smashing impact", "something smashing apart"]),
    _entry("SHATTER", "SHATTER", ["glass shattering", "a window shattering"]),
    _entry("CLANG", "CLANG", ["a metallic clang", "a metal object clanging"]),
    _entry("CLINK", "CLINK", ["a glass clink", "metal clinking"]),
    # Footsteps
    _entry("STOMP", "STOMP", ["a heavy stomp", "a boot stomping the floor"]),
    _entry("STEP", "STEP", ["a single footstep", "a footstep on a hard floor"]),
    _entry("STRIDE", "STEP", ["a single footstep", "a footstep on a hard floor"]),
    _entry("TAP", "TAP", ["a light tap", "a finger tapping"]),
    _entry("CLOMP", "CLOMP", ["a heavy footstep", "a boot clomping"]),
    # Electronic
    _entry("DING", "DING", ["a bright ding", "a bell ding notification"]),
    _entry("BEEP", "BEEP", ["a short electronic beep", "a single beep"]),
    _entry("BUZZ", "BUZZ", ["a buzzer sound", "an electric buzz"]),
    _entry("RING", "RING", ["a phone ringing", "an old telephone ring"]),
    # Whooshes / rumbles
    _entry("WHOOSH", "WHOOSH", ["a fast whoosh", "air whooshing past"]),
    _entry("SWISH", "SWISH", ["a swish through the air", "a quick swish"]),
    _entry("SWOOSH", "WHOOSH", ["a fast whoosh", "air whooshing past"]),
    _entry("FWIP", "SWISH", ["a swish through the air", "a quick swish"]),
    _entry("SWING", "SWISH", ["a swish through the air", "a quick swing whoosh"]),
    _entry("DASH", "WHOOSH", ["a fast whoosh", "someone dashing past"]),
    _entry("RATTLE", "RATTLE", ["a short rattle", "objects rattling"]),
    _entry("RUSTLE", "RUSTLE", ["clothes rustling", "paper rustling"]),
    _entry("RUMBLE", "RUMBLE", ["a low rumble", "a deep rumbling"]),
    _entry("ROAR", "ROAR", ["a deep roar", "a loud roaring sound"]),
    # Liquids
    _entry("SPLASH", "SPLASH", ["a water splash", "something splashing into water"]),
    _entry("SPLAT", "SPLAT", ["a wet splat", "something wet hitting the floor"]),
    _entry("DRIP", "DRIP", ["a water drip", "a single water drop"]),
    _entry("GLURGH", "GLURGH", ["a wet gurgling gulp", "a thick liquid gurgle"]),
    _entry("GLUG", "GLUG", ["a liquid glug", "water being gulped"]),
    # Nature / sleep / eating
    _entry("CHIRP", "CHIRP", ["birds chirping", "small birds chirping in the morning"]),
    (re.compile(r"SNOOZE|SNORE|Z{2,}"), "SNORE", ["soft snoring", "a person sleeping and softly snoring"]),
    _entry("CHEW", "CHEW", ["a person chewing food", "soft chewing sounds"]),
    _entry("MUNCH", "CHEW", ["a person chewing food", "soft chewing sounds"]),
    _entry("CHOMP", "CHEW", ["a person chewing food", "soft chewing sounds"]),
    _entry("NOM", "CHEW", ["a person chewing food", "soft chewing sounds"]),
    _entry("CRUNCH", "CRUNCH", ["a crunchy bite", "crunching food"]),
]

# Silent action/expression descriptors that appear as background text. They
# are not sounds, so they must never become SFX even if a pattern drifts.
# Breath/voice words (PANT, HUFF, MURMUR, SIGH, GULP) belong to audio_tags.
NOT_SFX = frozenset({
    "GLANCE", "FLINCH", "SMILE", "STARE", "TURN", "GRIN", "SMIRK", "TILT",
    "GLARE", "CLENCH", "SQUEEZE", "JUMP", "PAUSE", "SHAKE", "TREMBLE",
    "PANT", "HUFF", "MURMUR", "SIGH", "GULP",
})


def _is_emotion_word(word: str) -> bool:
    """True if the word is an audio_tags emotion cue (SOB, SIGH, HAHA...)."""
    return any(pattern.fullmatch(word) for pattern, _ in CUE_TAGS)


def sfx_word(word: str) -> Optional[str]:
    """Canonical SFX word for an uppercase letters-only word, or None."""
    if not word or word in NOT_SFX or _is_emotion_word(word):
        return None
    for pattern, canonical, _ in SFX_LEXICON:
        if pattern.fullmatch(word):
            return canonical
    return None


def sfx_prompts(canonical: str) -> List[str]:
    """Prompt variants for a canonical SFX word (empty list if unknown)."""
    for _, name, prompts in SFX_LEXICON:
        if name == canonical:
            return list(prompts)
    return []


@dataclass
class SfxCue:
    """A detected sound effect in one panel."""
    word: str
    intensity: str
    panel_id: Any
    bbox: Any
    prompt: Optional[str] = None  # sanitized free-text prompt (LLM / vocal cues); None = lexicon word
    hits: int = 1  # repeats of the same sound in a row (1-3)
    placement: Optional[str] = None  # "before" | "under" | "after" relative to the line; None = legacy (line start)

    def __post_init__(self) -> None:
        if self.prompt is not None:
            self.prompt = sanitize_prompt(self.prompt)

    @property
    def key(self) -> str:
        """Cache key: the lexicon word, or p_<hash> for prompt cues."""
        return prompt_key(self.prompt) if self.prompt else self.word


MAX_HITS = 3
MAX_PROMPT_CHARS = 120
_PROMPT_DISALLOWED = re.compile(r"[^a-z0-9 ,'\-]")


def sanitize_prompt(text: Any) -> Optional[str]:
    """Lowercase, keep [a-z0-9 ,'-], collapse spaces, max 120 chars; None if nothing is left."""
    if not isinstance(text, str):
        return None
    cleaned = _PROMPT_DISALLOWED.sub(" ", text.lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()[:MAX_PROMPT_CHARS].strip()
    return cleaned or None


def prompt_key(prompt: str) -> str:
    return "p_" + hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


# Vocal sounds with no dialogue to tag become SFX (SNORE is a lexicon word)
VOCAL_SFX_PROMPTS = {
    "SIGH": "soft human sigh", "SIGHS": "soft human sigh",
    "YAWN": "a person yawning", "YAWNS": "a person yawning",
}


def vocal_sfx_cues(boxes: Sequence, panel_id: Any) -> List[SfxCue]:
    """Boxes made only of SIGH/YAWN words → prompt cues (caller passes only boxes left unattached)."""
    cues: List[SfxCue] = []
    for box in boxes:
        words = [w.upper() for w in re.findall(r"[A-Za-z]+", getattr(box, "text", "") or "")]
        if not words or len(words) > MAX_SFX_TOKENS or any(w not in VOCAL_SFX_PROMPTS for w in words):
            continue
        prompt = sanitize_prompt(VOCAL_SFX_PROMPTS[words[0]])
        word = "SIGH" if words[0].startswith("SIGH") else "YAWN"
        cues.append(SfxCue(word=word, intensity=INTENSITY_SOFT, panel_id=panel_id,
                           bbox=getattr(box, "bounding_box", None), prompt=prompt))
        logger.info(f"💨 Unattached vocal SFX '{word}' in panel {panel_id}")
    return cues


def _is_stretched(word: str) -> bool:
    return re.search(r"(.)\1\1", word) is not None


def _intensity(text: str, words: Sequence[str], bbox: Any, image_area: Optional[float]) -> str:
    """Loudest of the area, stretched-letter and '!' signals."""
    ratio = None
    if image_area and bbox is not None:
        ratio = (bbox.width * bbox.height) / image_area

    exclaims = text.count("!")
    stretched = any(_is_stretched(w) for w in words)

    if stretched or exclaims >= LOUD_EXCLAMATIONS or (ratio is not None and ratio >= LOUD_AREA_RATIO):
        return INTENSITY_LOUD
    if ratio is not None and ratio < SOFT_AREA_RATIO and exclaims == 0:
        return INTENSITY_SOFT
    return INTENSITY_NORMAL


def _area(bbox: Any) -> float:
    return (bbox.width * bbox.height) if bbox is not None else 0.0


def detect_sfx(background_boxes: Sequence, panel_id: Any, image_area: Optional[float] = None) -> List[SfxCue]:
    """
    Detect physical sound effects in a panel's background boxes.

    A box qualifies only if every letter-token in it is an SFX lexicon word
    (punctuation ignored, at most MAX_SFX_TOKENS tokens). Repeats in one box
    collapse to one cue per canonical word, and same-word boxes close together
    in the panel collapse too.

    Args:
        background_boxes: Background bubbles (TextBubble/OCRResult-like: text,
            bounding_box)
        panel_id: Panel identifier stored on each cue
        image_area: Panel image area in pixels; enables size-based intensity

    Returns:
        SfxCue list (one per canonical word per nearby cluster)
    """
    cues: List[SfxCue] = []

    for box in background_boxes:
        text = getattr(box, "text", "") or ""
        words = re.findall(r"[A-Za-z]+", text)
        words = [w.upper() for w in words]
        if not words or len(words) > MAX_SFX_TOKENS:
            continue

        canon = [sfx_word(w) for w in words]
        if any(c is None for c in canon):
            continue

        bbox = getattr(box, "bounding_box", None)
        intensity = _intensity(text, words, bbox, image_area)

        for name in dict.fromkeys(canon):
            count = canon.count(name)
            merged = False
            for cue in cues:
                if cue.word != name or cue.bbox is None or bbox is None:
                    continue
                dist = ((cue.bbox.center_x - bbox.center_x) ** 2 + (cue.bbox.center_y - bbox.center_y) ** 2) ** 0.5
                if dist <= MERGE_DISTANCE:
                    cue.hits = min(cue.hits + count, MAX_HITS)
                    if _RANK[intensity] > _RANK[cue.intensity]:
                        cue.intensity = intensity
                    if _area(bbox) > _area(cue.bbox):
                        cue.bbox = bbox
                    merged = True
                    break
            if not merged:
                cues.append(SfxCue(word=name, intensity=intensity, panel_id=panel_id, bbox=bbox,
                                   hits=min(count, MAX_HITS)))
                logger.info(f"💥 SFX '{name}' ({intensity}) in panel {panel_id}")

    return cues


MAX_EDGE_SFX = 2  # per edge of one bubble
EDGE_LEADING = "leading"
EDGE_TRAILING = "trailing"
EDGE_POSITION_OFFSET = 0.5  # sorts a cue just before/after its bubble's own line


class _OffsetBox:
    """Bounding-box proxy whose top is shifted so a cue sorts next to its bubble."""

    def __init__(self, box: Any, offset: float):
        self._box = box
        self.top = getattr(box, "top", 0) + offset

    def __getattr__(self, name: str) -> Any:
        return getattr(self._box, name)


def _token_letters(token: str) -> str:
    return re.sub(r"[^A-Za-z]", "", token).upper()


def _edge_intensity(tokens: Sequence[str], word: str) -> str:
    if _is_stretched(word) or any(t.count("!") >= 2 for t in tokens):
        return INTENSITY_LOUD
    return INTENSITY_NORMAL


def extract_edge_sfx(text: str) -> Tuple[str, List[Tuple[str, str, str]]]:
    """
    Strip SFX words from the start/end of a spoken bubble.

    "DING YOU EARNED 18 RP" -> ("YOU EARNED 18 RP", [("DING", "normal", "leading")])
    "THE DOOR WENT BANG LAST NIGHT" -> unchanged (mid-sentence)
    Known limitation: a name at the bubble start ("BANG IS MY NAME") is stripped.
    """
    tokens = (text or "").split()
    found: List[Tuple[str, str, str]] = []

    start = 0
    count = 0
    while start < len(tokens) and count < MAX_EDGE_SFX:
        letters = _token_letters(tokens[start])
        canon = sfx_word(letters) if letters else None
        if not canon:
            break
        found.append((canon, _edge_intensity([tokens[start]], letters), EDGE_LEADING))
        start += 1
        count += 1
    if count:  # punctuation that belonged to the cues ("DING !!")
        while start < len(tokens) and not _token_letters(tokens[start]):
            start += 1

    end = len(tokens)
    trailing: List[Tuple[str, str, str]] = []
    count = 0
    while end > start and count < MAX_EDGE_SFX:
        probe = end
        while probe > start and not _token_letters(tokens[probe - 1]):
            probe -= 1  # punctuation after the cue ("BANG !!")
        if probe <= start:
            break
        letters = _token_letters(tokens[probe - 1])
        canon = sfx_word(letters)
        if not canon:
            break
        # Only a bare word or one followed by "!" is an effect. Sentence
        # punctuation means it ends real speech: "EVERY SLAP ." keeps SLAP.
        suffix = tokens[probe - 1][tokens[probe - 1].upper().rfind(letters[-1]) + 1:]
        if (suffix + "".join(tokens[probe:end])).replace("!", ""):
            break
        trailing.insert(0, (canon, _edge_intensity(tokens[probe - 1:end], letters), EDGE_TRAILING))
        end = probe - 1
        count += 1

    return " ".join(tokens[start:end]), found + trailing


def strip_dialogue_sfx(bubbles: List, panel_id: Any) -> List[SfxCue]:
    """
    Turn SFX words at the edges of spoken bubbles into cues (mutates bubbles).

    Bubble text is updated in place; bubbles left with no text and no audio
    tags are removed from the list.
    """
    cues: List[SfxCue] = []
    for bubble in list(bubbles):
        text = getattr(bubble, "text", "") or ""
        remaining, found = extract_edge_sfx(text)
        if not found:
            continue
        bubble.text = remaining
        box = getattr(bubble, "bounding_box", None)
        for word, intensity, edge in found:
            offset = -EDGE_POSITION_OFFSET if edge == EDGE_LEADING else EDGE_POSITION_OFFSET
            cue_box = _OffsetBox(box, offset) if box is not None else None
            cues.append(SfxCue(word=word, intensity=intensity, panel_id=panel_id, bbox=cue_box))
            logger.info(f"💥 SFX '{word}' ({intensity}) at {edge} edge in panel {panel_id}")
        if not remaining.strip() and not getattr(bubble, "audio_tags", None):
            bubbles.remove(bubble)
    return cues


# ---------------------------------------------------------------------------
# Generation, caching and mixing prep
# ---------------------------------------------------------------------------

ELEVENLABS_SFX_URL = "https://api.elevenlabs.io/v1/sound-generation?output_format=mp3_44100_128"
WORD_PATTERN = re.compile(r"^(?:[A-Z]{1,20}|p_[0-9a-f]{16})$")

SILENCE_DBFS = -60.0  # clips quieter than this are treated as failed generations
LOUD_LENGTH_FACTOR = 1.3
TAIL_GAIN_DB = -10.0
MAX_PITCH_SEMITONES = 2.0
MAX_GAIN_JITTER_DB = 2.0


class SoundEffectService:
    """
    Per-request sound-effect source: cached ElevenLabs clips with variants.

    Create one per request (it tracks the generation budget and the last
    variant played per word). get_clip never raises; it returns None on any
    problem so the chapter simply goes without that effect.
    """

    def __init__(self, api_key: Optional[str] = None, rng: Optional[random.Random] = None):
        configured = settings.ELEVENLABS_API_KEY
        self.api_key = api_key or getattr(configured, "get_secret_value", lambda: configured)()
        self.rng = rng or random.Random()
        self.generations_used = 0
        self._budget_lock = threading.Lock()
        self._word_locks: Dict[str, threading.Lock] = {}
        self._word_locks_guard = threading.Lock()
        self._needs_first: set = set()
        self._exhausted_logged: set = set()
        self.last_variant: Dict[str, int] = {}

    def plan(self, cues: Sequence[SfxCue]) -> None:
        """Optional: note words with no cached clip so their first generation outranks growing other pools."""
        try:
            if not self.api_key:
                return
            words = {c.key for c in cues if isinstance(c.key, str) and WORD_PATTERN.match(c.key)}
            needs = {w for w in words if not any(self._path(w, n).is_file() for n in range(settings.SFX_VARIANTS_PER_WORD))}
            with self._budget_lock:
                self._needs_first = needs
        except Exception as e:
            logger.warning(f"SFX planning skipped: {type(e).__name__}")

    def log_summary(self) -> None:
        logger.info(f"SFX generations used: {self.generations_used}/{settings.SFX_MAX_GENERATIONS_PER_REQUEST}")

    def _word_lock(self, word: str) -> threading.Lock:
        with self._word_locks_guard:
            return self._word_locks.setdefault(word, threading.Lock())

    def get_clip(self, cue: SfxCue) -> Optional[AudioSegment]:
        """Return a ready-to-mix clip for the cue (jitter and loud tail applied; level is set by the stitcher), or None."""
        try:
            key = cue.key
            base, variant = self._pick_base(key, cue.prompt)
            if base is None:
                return None
            self.last_variant[key] = variant
            return self._shape(base, cue.intensity)
        except Exception as e:
            logger.warning(f"SFX clip for {getattr(cue, 'word', '?')!r} unavailable: {type(e).__name__}")
            return None

    # -- selection / cache ---------------------------------------------------

    def _path(self, word: str, n: int) -> Path:
        return Path(settings.SFX_CACHE_DIR) / f"{word}_{n}.mp3"

    def _load_cached(self, path: Path) -> Optional[AudioSegment]:
        try:
            if not path.is_file() or path.stat().st_size > settings.TTS_MAX_AUDIO_BYTES:
                return None
            data = path.read_bytes()
            if not is_mp3(data):
                return None
            clip = AudioSegment.from_file(io.BytesIO(data), format="mp3", duration=_decode_limit_seconds())
            if clip.dBFS < SILENCE_DBFS:
                logger.warning(f"Ignoring silent cached SFX {path.name}")
                return None
            return clip
        except Exception as e:
            logger.warning(f"Ignoring unreadable cached SFX {path.name}: {type(e).__name__}")
            return None

    def _pick_base(self, word: str, prompt: Optional[str] = None) -> Tuple[Optional[AudioSegment], int]:
        if not isinstance(word, str) or not WORD_PATTERN.match(word):
            return None, -1
        with self._word_lock(word):  # same word never generates concurrently; other words run in parallel
            base, n = self._pick_base_locked(word, prompt)
        if base is not None or word in self._needs_first:
            with self._budget_lock:
                self._needs_first.discard(word)
        return base, n

    def _pick_base_locked(self, word: str, prompt: Optional[str] = None) -> Tuple[Optional[AudioSegment], int]:
        variants = settings.SFX_VARIANTS_PER_WORD
        last = self.last_variant.get(word)
        loaded: Dict[int, AudioSegment] = {}
        for n in range(variants):
            clip = self._load_cached(self._path(word, n))
            if clip is not None:
                loaded[n] = clip

        candidates = [n for n in loaded if n != last]
        missing = [n for n in range(variants) if n not in loaded]
        # Grow the variant pool first; otherwise reuse a cached one that isn't the last played
        reserved = False
        if missing and self.api_key and (not candidates or len(loaded) < variants):
            cap = settings.SFX_MAX_GENERATIONS_PER_REQUEST
            with self._budget_lock:  # reserve before the network call; workers run concurrently
                # First clip for a word may use any budget; pool growth must leave room for unserved first clips
                pending = len(self._needs_first - {word})
                limit = cap if not loaded else cap - pending
                if self.generations_used < limit:
                    self.generations_used += 1
                    reserved = True
                elif not loaded and word not in self._exhausted_logged:
                    self._exhausted_logged.add(word)
                    logger.warning(f"SFX budget exhausted ({self.generations_used}/{cap}); no clip for {word}")
        if reserved:
            n = missing[0]
            clip = self._generate(word, n, prompt)
            if clip is not None:
                return clip, n
        if candidates:
            n = self.rng.choice(candidates)
            return loaded[n], n
        if loaded:  # only the last-played variant exists
            n = next(iter(loaded))
            return loaded[n], n
        return None, -1

    def _generate(self, word: str, n: int, free_prompt: Optional[str] = None) -> Optional[AudioSegment]:
        if free_prompt:
            prompt = free_prompt
        else:
            prompts = sfx_prompts(word)
            if not prompts:
                return None
            prompt = prompts[n % len(prompts)]
        max_retries = max(0, settings.TTS_MAX_RETRIES)
        audio = None
        for attempt in range(max_retries + 1):
            try:
                audio = self._request(prompt)
                break
            except Exception as e:
                if attempt == max_retries or not _is_retryable(e):
                    logger.warning(f"SFX generation for {word} failed: {type(e).__name__}")
                    return None
                delay = RETRY_BASE_DELAY_SECONDS * (2 ** attempt) * (1 + self.rng.random() * 0.5)
                logger.warning(f"SFX {word} attempt {attempt + 1} failed ({type(e).__name__}); retrying in {delay:.1f}s")
                time.sleep(delay)
        if audio is None:
            return None
        try:
            clip = AudioSegment.from_file(io.BytesIO(audio), format="mp3", duration=_decode_limit_seconds())
        except Exception as e:
            logger.warning(f"SFX {word} response could not be decoded: {type(e).__name__}")
            return None
        if clip.dBFS < SILENCE_DBFS:
            logger.warning(f"SFX {word} response was silent; not cached")
            return None
        self._write_atomic(self._path(word, n), audio)
        if word.startswith("p_"):
            self._prune_prompt_cache()
        return clip

    def _prune_prompt_cache(self) -> None:
        """Best effort: keep only the newest MAX_PROMPT_CACHE_FILES prompt clips (never lexicon files)."""
        try:
            entries = []
            for f in Path(settings.SFX_CACHE_DIR).iterdir():
                if _PROMPT_CACHE_FILE.match(f.name):
                    try:
                        entries.append((f.stat().st_mtime, f))
                    except OSError:
                        pass
            excess = len(entries) - MAX_PROMPT_CACHE_FILES
            if excess <= 0:
                return
            entries.sort(key=lambda e: e[0])
            for _, f in entries[:excess]:
                try:
                    f.unlink()
                except OSError:
                    pass
        except OSError:
            pass

    def _request(self, prompt: str) -> bytes:
        with requests.post(
            ELEVENLABS_SFX_URL,
            headers={"xi-api-key": self.api_key, "Accept": "audio/mpeg"},
            json={"text": prompt, "duration_seconds": float(settings.SFX_DURATION_SECONDS)},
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

    def _write_atomic(self, path: Path, data: bytes) -> None:
        tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_bytes(data)
            os.replace(tmp, path)
        except Exception as e:
            logger.warning(f"Could not cache SFX {path.name}: {type(e).__name__}")
            try:
                tmp.unlink()
            except OSError:
                pass

    # -- shaping -------------------------------------------------------------

    def _shape(self, clip: AudioSegment, intensity: str) -> AudioSegment:
        """Pitch/gain jitter, plus extra length for loud (the stitcher sets the level)."""
        semitones = self.rng.uniform(-MAX_PITCH_SEMITONES, MAX_PITCH_SEMITONES)
        rate = clip.frame_rate
        shifted = clip._spawn(clip.raw_data, overrides={"frame_rate": max(1000, int(rate * 2 ** (semitones / 12)))})
        out = shifted.set_frame_rate(rate)

        gain = self.rng.uniform(-MAX_GAIN_JITTER_DB, MAX_GAIN_JITTER_DB)
        if intensity == INTENSITY_LOUD:
            extra = int(len(out) * (LOUD_LENGTH_FACTOR - 1))
            if extra > 0:
                tail = out[-extra:].apply_gain(TAIL_GAIN_DB).fade_out(extra)
                out = out + tail
        return out.apply_gain(gain)
