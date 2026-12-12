"""
Configuration management for PanelPals V2 Backend

Handles environment variables, API keys, and application settings.
Section 5.2: Secure-by-default API design.
"""

import os
from typing import List
from pydantic_settings import BaseSettings
import re
from pydantic import Field, SecretStr, field_validator


class Settings(BaseSettings):
    """Application configuration using Pydantic BaseSettings."""
    
    # Application Settings
    DEBUG: bool = Field(default=False, description="Enable debug mode")
    ALLOWED_ORIGINS: List[str] = Field(
        default=["http://localhost:3000"],
        description="CORS allowed origins"
    )
    
    # Google Vision API
    GOOGLE_APPLICATION_CREDENTIALS: str = Field(
        default="",
        description="Path to Google Cloud credentials JSON"
    )
    GOOGLE_VISION_MAX_BATCH_SIZE: int = Field(
        default=16,
        description="Max images per Vision API batch request"
    )
    OCR_MAX_PARALLEL_REQUESTS: int = Field(
        default=10,
        description="Max concurrent Vision API calls per chapter (OCR is network-bound)"
    )
    OCR_STITCH_MAX_HEIGHT: int = Field(
        default=8000,
        description="Stack consecutive panels into strips up to this height (px) so each "
                    "Vision call covers several panels (~8x fewer billable units). 0 = one call per panel"
    )
    OCR_STITCH_JPEG_QUALITY: int = Field(
        default=85,
        description="JPEG quality for stitched strips (higher = bigger upload, no accuracy gain measured)"
    )

    # ElevenLabs API
    ELEVENLABS_API_KEY: SecretStr = Field(
        default=SecretStr(""),
        description="ElevenLabs API key (masked in logs and errors)"
    )
    ELEVENLABS_VOICE_ID: str = Field(
        default="EkK5I93UQWFDigLMpZcX",
        description="Default narrator voice ID for MVP"
    )
    ELEVENLABS_MAX_PARALLEL_REQUESTS: int = Field(
        default=5,
        description="Maximum parallel TTS requests - set to your ElevenLabs plan's concurrency limit"
    )
    TTS_MAX_RETRIES: int = Field(
        default=3,
        description="Retries per clip for rate-limit / busy / 5xx / network errors (exponential backoff)"
    )

    # Limits on third-party APIs (in case a provider is slow, misbehaving or compromised)
    EXTERNAL_API_TIMEOUT_SECONDS: float = Field(
        default=30.0,
        description="Timeout per Google Vision / ElevenLabs call"
    )
    OCR_MAX_WORDS_PER_IMAGE: int = Field(
        default=3000,
        description="Words kept from one Vision response; extras are dropped (a stitched strip has ~300)"
    )
    TTS_MAX_AUDIO_BYTES: int = Field(
        default=3_000_000,
        description="Largest audio clip accepted from ElevenLabs (~3 min of MP3; a long line is ~40 s)"
    )
    TTS_MAX_CHARS_PER_CHAPTER: int = Field(
        default=30_000,
        description="Max characters sent to TTS per chapter (caps credit spend; real chapters are under 10k). 0 disables"
    )

    # Character voices (per-speaker ElevenLabs voices; off by default, narrator voice otherwise)
    CHARACTER_VOICES_ENABLED: bool = Field(
        default=False,
        description="Voice each spoken line by speaker type; everything else keeps the narrator voice"
    )
    VOICE_ADULT_FEMALE: str = Field(default="", description="ElevenLabs voice ID for adult female speakers")
    VOICE_ADULT_MALE: str = Field(default="", description="ElevenLabs voice ID for adult male speakers")
    VOICE_CHILD_MALE: str = Field(default="", description="ElevenLabs voice ID for male child speakers")
    VOICE_CHILD_FEMALE: str = Field(default="", description="ElevenLabs voice ID for female child speakers")

    @field_validator("VOICE_ADULT_FEMALE", "VOICE_ADULT_MALE", "VOICE_CHILD_MALE", "VOICE_CHILD_FEMALE")
    @classmethod
    def _validate_voice_id(cls, v: str) -> str:
        v = (v or "").strip()
        # Same pattern as services.tts.VOICE_ID_PATTERN (duplicated to avoid an import cycle)
        if v and not re.match(r"^[A-Za-z0-9]{1,64}$", v):
            raise ValueError("voice ID must be 1-64 alphanumeric characters or empty")
        return v

    # Sound effects (generated with ElevenLabs sound-generation; off by default)
    SFX_ENABLED: bool = Field(
        default=False,
        description="Mix generated sound effects (BANG, KNOCK...) into the chapter audio"
    )
    SFX_CACHE_DIR: str = Field(
        default=".cache/sfx",
        description="Directory where generated sound-effect clips are cached"
    )
    SFX_VARIANTS_PER_WORD: int = Field(
        default=3, ge=1, le=5,
        description="Cached variants per SFX word; the same variant is not played twice in a row"
    )
    SFX_MAX_GENERATIONS_PER_REQUEST: int = Field(
        default=8, ge=0,
        description="Max new sound clips generated per request (cache misses only). 0 = cache only"
    )
    SFX_MAX_PROMPT_SFX_PER_CHAPTER: int = Field(
        default=6, ge=0, le=20,
        description="Max LLM-described (non-lexicon) sound effects per chapter; extras are dropped"
    )
    SFX_MAX_CLIPS_PER_CHAPTER: int = Field(
        default=40, ge=0,
        description="Max sound effects mixed into one chapter"
    )
    SFX_DURATION_SECONDS: float = Field(
        default=1.0, ge=0.5, le=5.0,
        description="Length of each generated sound effect"
    )

    SFX_HIT_SPACING_MS: int = Field(
        default=300, ge=100, le=2000,
        description="Gap between repeated hits of the same sound effect (onset to onset)"
    )
    SFX_OVERLAP_MIN_GAP_MS: int = Field(
        default=400, ge=0, le=3000,
        description="Minimum gap between onsets of different sound effects on the same line"
    )

    # Background ambience beds (pre-built local library; off by default)
    AMBIENCE_ENABLED: bool = Field(
        default=False,
        description="Mix quiet looping ambience beds (rain, night...) under the narration"
    )
    AMBIENCE_LIBRARY_DIR: str = Field(
        default=".cache/ambience",
        description="Directory with pre-built ambience beds (see backend/scripts/build_ambience_library.py)"
    )
    AMBIENCE_OFFSET_DB: float = Field(
        default=-22.0, ge=-40.0, le=-10.0,
        description="Ambience level relative to the narration"
    )
    AMBIENCE_DUCK_DB: float = Field(
        default=4.0, ge=0.0, le=12.0,
        description="Extra ambience reduction while a line is being spoken"
    )

    # LLM orchestration (dialogue checker + background routing; off by default)
    LLM_ROUTING_ENABLED: bool = Field(
        default=False,
        description="Let an LLM double-check uncertain dialogue/background decisions"
    )
    ANTHROPIC_API_KEY: SecretStr = Field(
        default=SecretStr(""),
        description="Anthropic API key (masked in logs and errors)"
    )
    LLM_MODEL: str = Field(
        default="claude-haiku-5-5",
        description="Anthropic model used for routing calls"
    )
    LLM_TIMEOUT_SECONDS: float = Field(
        default=8.0, gt=0, le=60,
        description="Timeout for each LLM call (failure falls back to the classifier)"
    )
    LLM_MAX_CALLS_PER_REQUEST: int = Field(
        default=10, ge=0, le=50,
        description="Max LLM calls per chapter request (cost cap)"
    )
    LLM_MAX_SPEAKER_CALLS_PER_REQUEST: int = Field(
        default=15, ge=0, le=30,
        description="Max LLM calls per chapter for character-voice speaker labelling (0 = none)"
    )
    LLM_MAX_ITEMS_PER_CALL: int = Field(
        default=40, ge=1, le=200,
        description="Max text items sent in one LLM call"
    )
    LLM_MAX_PARALLEL_CALLS: int = Field(
        default=6, ge=1, le=10,
        description="Max LLM calls run concurrently within one request"
    )

    # Chunked chapter streaming
    STREAM_ENABLED: bool = Field(
        default=False,
        description="Enable POST /process/chapter/stream (NDJSON audio chunks)"
    )
    STREAM_FIRST_CHUNK_LINES: int = Field(
        default=3, ge=1,
        description="Max lines in the first streamed chunk (a single larger panel stays whole)"
    )
    STREAM_MAX_CHUNK_LINES: int = Field(
        default=20, ge=1,
        description="Max lines per streamed chunk after the first (a larger panel is its own chunk)"
    )
    STREAM_HEAD_IMAGES: int = Field(
        default=10, ge=0,
        description="Images prepared first in stream mode so audio starts sooner (0 = prepare everything at once)"
    )
    STREAM_SECTION_IMAGES: int = Field(
        default=20, ge=0, le=200,
        description="Images per section when preparing the rest of a streamed chapter (0 = one section; 1-4 become 5)"
    )

    @field_validator("STREAM_SECTION_IMAGES")
    @classmethod
    def _min_section_size(cls, v: int) -> int:
        # Tiny sections send each lookahead image's text to the LLM again; keep sections meaningful
        return 5 if 0 < v < 5 else v

    # Chapter cache (finished stream results, replayed without any paid calls; off by default)
    CACHE_ENABLED: bool = Field(
        default=False,
        description="Cache finished chapter streams on disk, keyed by image content + pipeline fingerprint"
    )
    CACHE_DIR: str = Field(
        default="cache/chapters",
        description="Directory for the chapter cache (sqlite index + NDJSON entries)"
    )
    CACHE_MAX_BYTES: int = Field(
        default=2_147_483_648, ge=0,
        description="Max total size of cached chapters; least recently used entries are evicted"
    )
    CACHE_TTL_DAYS: int = Field(
        default=30, ge=1,
        description="Cached chapters unused for this long expire"
    )

    CHAPTER_BUILD_MAX_CONCURRENT: int = Field(
        default=4, ge=1,
        description="Max detached chapter builds running at once per worker; extra requests get 503"
    )

    CHAPTER_BUILD_MAX_PER_CLIENT: int = Field(
        default=1, ge=1,
        description="Max concurrent chapter builds per API key / IP per worker; extra requests get 429"
    )

    # Audio Processing
    AUDIO_PAUSE_DURATION_MS: int = Field(
        default=700,
        description="Pause duration between text bubbles in milliseconds"
    )
    AUDIO_DYNAMIC_PAUSES_ENABLED: bool = Field(
        default=False,
        description="Scale the pause before each bubble (short/normal/long) from layout gaps and LLM hints"
    )
    ART_PAUSES_ENABLED: bool = Field(
        default=True,
        description="Add silence between two spoken lines in proportion to the art between them"
    )
    ART_PAUSE_SECONDS_PER_SCREEN: float = Field(
        default=1.5, ge=0, le=10,
        description="Seconds of silence per screen of art skipped"
    )
    ART_PAUSE_MAX_SECONDS: float = Field(
        default=6.0, ge=0, le=30,
        description="Longest art pause in seconds"
    )
    ART_PAUSE_MAX_TOTAL_SECONDS: float = Field(
        default=120.0, ge=0, le=600,
        description="Total art-pause silence allowed per chapter; later gaps get none once spent"
    )
    ART_PAUSE_MIN_SCREENS: float = Field(
        default=1.0, ge=0,
        description="Art gaps shorter than this many screens add no pause"
    )
    ART_PAUSE_SCREEN_ASPECT: float = Field(
        default=1.25, gt=0,
        description="Assumed screen height / image width, used to turn art pixels into screens"
    )
    AUDIO_OUTPUT_FORMAT: str = Field(
        default="mp3",
        description="Output audio format"
    )
    AUDIO_SAMPLE_RATE: int = Field(
        default=44100,
        description="Audio sample rate in Hz"
    )
    AUDIO_FFMPEG_TIMEOUT_SECONDS: int = Field(
        default=30,
        description="Timeout for ffmpeg conversion operations in seconds"
    )
    AUDIO_STITCH_TOTAL_TIMEOUT_SECONDS: int = Field(
        default=120,
        description="Total timeout for entire audio stitching operation in seconds"
    )
    
    # Text Bubble Grouping
    BUBBLE_MAX_VERTICAL_GAP: int = Field(
        default=100,
        description="Maximum vertical gap (pixels) to group lines into same bubble"
    )
    BUBBLE_MAX_CENTER_SHIFT: int = Field(
        default=150,
        description="Maximum horizontal center shift for same bubble"
    )

    # Dialogue/Background Classifier
    CLASSIFIER_MODE: str = Field(
        default="heuristic",
        description="'model' uses the trained ML classifier, 'heuristic' the weighted formula"
    )
    ML_MODEL_PATH: str = Field(
        default="models/best_model.joblib",
        description="Trained classifier (model_metadata.json must sit next to it)"
    )
    ML_THRESHOLD: float = Field(
        default=0.4,
        description="Minimum model P(dialogue) to keep a bubble; below 0.5 favours keeping dialogue"
    )

    # ML training data collection
    ML_COLLECT_DATA: bool = Field(
        default=False,
        description="Save every classified bubble to backend/ml/ml_data/raw during requests. Off by default: "
                    "it stores users' text and fills the training folder with unreviewed rows. "
                    "backend.ml.collect_ml_data always collects regardless of this setting"
    )

    # Expressive TTS (ElevenLabs v3/v4)
    TTS_SENTENCE_CASE: bool = Field(
        default=True,
        description="Convert all-caps bubbles to sentence case and keep ellipses (caps read as shouting)"
    )
    TTS_AUDIO_TAGS: bool = Field(
        default=True,
        description="Turn sound words (SOB, GIGGLE, SIGH...) into audio tags like [crying] on nearby dialogue"
    )
    TTS_NEIGHBOUR_CONTEXT: bool = Field(
        default=True,
        description="Send the neighbouring lines to ElevenLabs as unspoken context so delivery flows between lines"
    )

    IMPACT_VOICE_MAX_PER_CHAPTER: int = Field(
        default=15, ge=0, le=100,
        description="Max impact words (BAM, PEWW...) the narrator speaks as their own short line per chapter (LLM routing required). 0 disables"
    )

    # Security & Rate Limiting
    MAX_IMAGE_SIZE_MB: int = Field(
        default=10,
        description="Maximum image upload size in megabytes"
    )
    MAX_IMAGES_PER_REQUEST: int = Field(
        default=200,
        description="Maximum images per request (a whole chapter; longest seen so far is 175 panels)"
    )
    RATE_LIMIT_PER_MINUTE: int = Field(
        default=10,
        description="API rate limit per client per minute (0 disables)"
    )
    API_KEYS: List[SecretStr] = Field(
        default=[],
        description='Accepted X-API-Key values, as a JSON list: ["key1","key2"]. Required unless DEBUG'
    )
    MAX_IMAGE_PIXELS: int = Field(
        default=40_000_000,
        description="Max width x height per uploaded image (guards against decompression bombs)"
    )
    
    @property
    def GOOGLE_VISION_CONFIGURED(self) -> bool:
        """Check if Google Vision API is configured."""
        return bool(self.GOOGLE_APPLICATION_CREDENTIALS and 
                os.path.exists(self.GOOGLE_APPLICATION_CREDENTIALS))
    
    @property
    def ELEVENLABS_CONFIGURED(self) -> bool:
        """Check if ElevenLabs API is configured."""
        return bool(self.ELEVENLABS_API_KEY.get_secret_value() and self.ELEVENLABS_VOICE_ID)
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = True


# Global settings instance
settings = Settings()
