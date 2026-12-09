
# PanelPals V2 - Backend

FastAPI backend that turns a Webtoon chapter (an ordered list of panel images) into a single narrated MP3.

This is the **backend only**. The frontend (Chrome extension) is maintained separately.
## Video Demo


https://github.com/user-attachments/assets/8d07c8c5-5465-4dc8-a677-6c273b8a01dc



## Architecture

## Pipeline

```
Panel images (one request per chapter)
   ↓  upload validation (count, size, format, pixel limit)
Google Vision OCR        - consecutive panels stitched into ≤8000px strips (~8x fewer billable calls),
   ↓                       up to 10 calls in parallel, non-Latin / junk tokens filtered
Text bubble grouping     - words → bubbles per panel
   ↓
Dialogue classifier      - trained model (random forest) with heuristic fallback;
   ↓                       sound effects, credits, signs etc. are dropped
Audio tags               - sound words (SOB, GIGGLE, SIGH...) become ElevenLabs tags ([crying], [chuckles]...)
   ↓
Page-break merging       - bubbles split across panels are joined
   ↓
TTS preprocessing        - all-caps → sentence case, ellipses and stammers kept
   ↓
ElevenLabs TTS           - parallel (plan's concurrency limit), retries with backoff
   ↓
Audio stitching          - one decode per clip, parallel, single-pass join
   ↓
MP3 response
```

A 166-panel chapter takes about 28 s end to end (OCR ~3-12 s depending on upload speed, TTS ~15 s, stitching ~4 s).

## Setup

### Docker

```bash
docker-compose up -d --build      # http://localhost:8000
make logs                         # other targets: build, up, down, shell, test, prod-build, prod-up
```

### Local

```bash
pip install -r requirements.txt
cp .env.example .env              # then fill in the values below
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

Required in `.env`:
- `GOOGLE_APPLICATION_CREDENTIALS` - path to a Google Cloud service account JSON with the Vision API enabled
- `ELEVENLABS_API_KEY`, `ELEVENLABS_VOICE_ID`
- `ELEVENLABS_MAX_PARALLEL_REQUESTS` - your ElevenLabs plan's concurrency limit (too high causes dropped lines)
- `API_KEYS` - required when `DEBUG=false` (see [Security](#security))

`.env` is validated strictly: unknown variables stop the app from starting.

## API

### `POST /process/chapter`

Multipart form:

| Field | Description |
|---|---|
| `chapter_id` | 1-64 characters: letters, digits, `-`, `_` |
| `images` | Panel images in reading order (PNG, JPEG or WebP) |

Header `X-API-Key: <key>` is required unless the server runs with `DEBUG=true` and no keys configured.

```bash
curl -X POST http://localhost:8000/process/chapter \
  -H "X-API-Key: $KEY" -F chapter_id=ep1 \
  -F images=@panel_1.jpg -F images=@panel_2.jpg -o ep1.mp3
```

Returns `audio/mpeg` with headers:

| Header | Meaning |
|---|---|
| `X-Bubble-Count`, `X-Duration-MS` | Lines read and audio length |
| `X-Missing-Lines` | Line numbers TTS couldn't produce after retries (absent when complete) |
| `Server-Timing` | Per-stage timings (ocr, classify, tts, stitch, ...) |

Errors: `400` invalid input, `401` bad API key, `413` image too large, `429` rate limited (`Retry-After`), `500` processing failed, `503` service not configured.

### `POST /chapter/stream` (opt-in)

Under `/process`. Same form fields, auth and errors as `/process/chapter`, but returns `application/x-ndjson` (header `X-Chapter-ID`) so playback can start after the first chunk. Disabled (404) unless `STREAM_ENABLED=true`; chunk sizes come from `STREAM_FIRST_CHUNK_LINES` and `STREAM_MAX_CHUNK_LINES`. Validation and OCR errors keep their normal status; later failures arrive as an `error` event. Sound effects and ambience are not mixed in stream mode.

One JSON object per line:

| Event | Fields |
|---|---|
| `chunk` | `index`, `audio_b64` (MP3), `duration_ms`, `lines`: `[{line_index (1-based), image_index, bbox, kind, start_ms, end_ms}]` (offsets relative to the chunk start) |
| `done` | `chunk_count`, `duration_ms`, `bubble_count`, `missing_lines` |
| `error` | `message` (generic) |

Concatenating the decoded chunks in order gives the chapter audio. Browsers calling the API may send `X-API-Key`; the `X-*` response headers are CORS-exposed.

### `GET /health`

Liveness check. Service configuration flags are only included when `DEBUG=true`. Swagger UI is at `/docs` in debug mode only.

## Configuration

All settings are in `backend/config.py` and documented in `.env.example`. The most important:

| Variable | Default | Description |
|---|---|---|
| `CLASSIFIER_MODE` | `heuristic` | `model` uses the trained classifier (falls back to the heuristic if missing) |
| `ML_MODEL_PATH` | `models/best_model.joblib` | `model_metadata.json` must sit next to it |
| `ML_THRESHOLD` | `0.4` | Min P(dialogue) to keep a line (below 0.5 favours keeping dialogue) |
| `OCR_MAX_PARALLEL_REQUESTS` | `10` | Concurrent Vision calls |
| `OCR_STITCH_MAX_HEIGHT` | `8000` | Panel strip height for OCR; `0` = one call per panel |
| `ELEVENLABS_MAX_PARALLEL_REQUESTS` | `5` | Concurrent TTS calls - match your plan |
| `TTS_MAX_RETRIES` | `3` | Retries for rate-limit / busy / 5xx / network errors |
| `TTS_SENTENCE_CASE` | `true` | Sentence case + ellipses for TTS (caps read as shouting) |
| `TTS_AUDIO_TAGS` | `true` | Sound words → ElevenLabs audio tags |
| `AUDIO_PAUSE_DURATION_MS` | `700` | Pause between lines |
| `MAX_IMAGES_PER_REQUEST` | `200` | Images per chapter request |
| `MAX_IMAGE_SIZE_MB` / `MAX_IMAGE_PIXELS` | `10` / `40000000` | Per-image limits |
| `RATE_LIMIT_PER_MINUTE` | `10` | Requests per client per minute (`0` disables) |
| `EXTERNAL_API_TIMEOUT_SECONDS` | `30` | Timeout per Vision / ElevenLabs call |
| `TTS_MAX_CHARS_PER_CHAPTER` | `30000` | Text sent to TTS per chapter (`0` disables); real chapters are under 10k |
| `TTS_MAX_AUDIO_BYTES` / `OCR_MAX_WORDS_PER_IMAGE` | `3000000` / `3000` | Caps on provider responses |
| `ML_COLLECT_DATA` | `false` | Save classified bubbles to `backend/ml/ml_data/raw` during requests |

## Sound effects (experimental)

Off by default. With `SFX_ENABLED=true`, physical sound words (BANG, KNOCK, CRASH...) become short ElevenLabs-generated clips mixed into the chapter audio. Each effect is overlaid *under* the next spoken line (not inserted as a gap), starting `OVERLAY_LEAD_MS` early; extra effects on one line are spaced `OVERLAY_SPACING_MS` apart and faded at the window end. Trailing effects with no later line are appended at the end. Clips are fetched in parallel with TTS; any failure just drops that effect and never fails the request.

- **Loudness**: gain is relative to the line's speech level plus `SFX_OFFSET_DB` per intensity (soft -14, normal -8, loud -3 dB), capped at `SFX_PEAK_CEILING_DBFS`. Intensity comes from bubble size, stretched letters and `!`. Clips quieter than -60 dBFS are rejected as failed generations. These constants live in `backend/services/audio.py`.
- **Edge words**: SFX words at the start or end of a spoken bubble ("DING YOU EARNED 18 RP", "BEEP SKILL LEVEL 1") are stripped from the dialogue and become cues placed just before/after that bubble's line (max 2 per edge). Mid-sentence words are never touched. A bubble that is only SFX words is dropped from speech.
- **Known limitations**: when a bubble has both an emotion word and an SFX word, the order of the two is not preserved; a character name at a bubble's start ("BANG IS MY NAME") is stripped as an effect.

| Variable | Default | Description |
|---|---|---|
| `SFX_ENABLED` | `false` | Master switch |
| `SFX_CACHE_DIR` | `.cache/sfx` | Generated clips are cached here and reused across requests |
| `SFX_VARIANTS_PER_WORD` | `3` | Cached variants per word; the same one is not played twice in a row |
| `SFX_MAX_GENERATIONS_PER_REQUEST` | `8` | Cap on new (paid) generations per request; `0` = cache only |
| `SFX_MAX_CLIPS_PER_CHAPTER` | `40` | Cap on effects mixed into one chapter |
| `SFX_DURATION_SECONDS` | `1.0` | Length of each effect |

Prompts are neutral (the word and loudness only, no story context). A possible follow-up is feeding panel context into the prompt.

## Impact sounds

When LLM routing is on, the LLM picks short, punchy impact words (BAM, POW, CRASH, PEWW) and the narrator says each as its own short line, e.g. "[shouting] Bam!" (the tag needs `TTS_AUDIO_TAGS=true`). The word must appear in the box's OCR text; stretched letters are shortened (BAAAM becomes BAAM). Ambient or soft sounds stay silent. `IMPACT_VOICE_MAX_PER_CHAPTER` (default 15, `0` = off) caps how many are voiced. Without the LLM nothing changes. Generated sound-effect clips are still off by default (`SFX_ENABLED=false`); a voiced word never also gets a clip.

## Character voices

With `CHARACTER_VOICES_ENABLED=true`, each spoken line is voiced by speaker type; narration, captions, impact words and anything unclear stay with the narrator. It needs LLM routing (`LLM_ROUTING_ENABLED=true` and an Anthropic key). The LLM sees each panel with its dialogue boxes outlined and numbered and says who speaks each one (`adult_female`, `adult_male`, `child_male`, `child_female`, `narrator`, `unknown`) from the bubble tail and nearest character. An `unknown` line (including a lone sigh) takes the previous line's character voice when it is in the same or an adjacent panel; otherwise it goes to the narrator.

Settings: `VOICE_ADULT_FEMALE`, `VOICE_ADULT_MALE`, `VOICE_CHILD_MALE`, `VOICE_CHILD_FEMALE` (ElevenLabs voice IDs; child voices are optional and fall back to the adult voice of the same gender; if that is empty too, the narrator voice is used) and `LLM_MAX_SPEAKER_CALLS_PER_REQUEST` (default 15, `0` = no labelling; each call covers up to 8 panels and 30 boxes). Tip: add voices to your ElevenLabs voice library first, then copy their IDs. Extra cost is roughly $0.05–0.08 per chapter. If labelling fails or times out, everything is read by the narrator.

## Security

- **API keys**: `X-API-Key` checked against `API_KEYS` (JSON list, e.g. `["key1","key2"]`) with a constant-time comparison. With no keys and `DEBUG=false` the endpoint returns 503 instead of running open. Generate keys with `openssl rand -hex 32`.
- **Rate limiting**: per API key (or IP), sliding one-minute window. In-memory per worker - use a shared store (Redis) when running multiple servers.
- **Input validation**: image count, file size, format and pixel dimensions are checked before any paid API call; `chapter_id` is restricted to safe characters.
- **Secrets**: `ELEVENLABS_API_KEY` and `API_KEYS` are `SecretStr` (masked in logs and errors).
- **Errors**: clients get generic messages; details go to the server log (and the response only in `DEBUG`).
- **Headers**: `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`; restrictive CORS (`ALLOWED_ORIGINS`).
- **Model file**: `joblib` model files can execute code when loaded - only load models you trained.
- **Third-party responses are untrusted** (in case Google Vision or ElevenLabs is compromised or misbehaves):
  - Both providers have a timeout (`EXTERNAL_API_TIMEOUT_SECONDS`).
  - ElevenLabs is called over fixed HTTPS with redirects refused (the key is never re-sent elsewhere), streamed with a size cap (`TTS_MAX_AUDIO_BYTES`), and must return `audio/*` that is actually MP3 before ffmpeg decodes it; decoding stops at 3 min per clip.
  - Vision responses are capped (`OCR_MAX_WORDS_PER_IMAGE`), words over 100 characters or outside Latin letters/digits/punctuation are dropped, and coordinates are clamped.
  - `TTS_MAX_CHARS_PER_CHAPTER` refuses a request before any TTS call if the text would cost more than any real chapter.

Not handled in the app (do at deployment):
- TLS, a total request-size cap at the reverse proxy, and dependency scanning (`pip-audit`); keep ffmpeg updated, since it parses provider audio.
- Least-privilege credentials: an ElevenLabs key restricted to text-to-speech with a monthly character limit, and a dedicated Google Cloud project for Vision with a quota cap and budget alert. The service account needs no IAM roles; keep its JSON out of the image and readable only by the app user.
- Rotate both keys if a provider reports a breach; optionally allow outbound traffic only to `api.elevenlabs.io` and `vision.googleapis.com`.

## ML classifier

The dialogue/background classifier is trained on labelled bubbles from several series (`backend/ml/ml_data/raw/collected_<series>_ep<N>.csv`).

```bash
# 1. Download an episode's panels (personal testing only - don't redistribute)
python backend/utilities/download_episode.py "<webtoons.com episode viewer URL>"

# 2. Collect features (OCR + classification, no TTS)
python -m backend.ml.collect_ml_data screenshots/<series>_ep<N>

# 3. Label: fill the `label` column with dialogue/background (see rules below)

# 4. Combine (dedupes replayed panels across episodes), prepare, train
python -m backend.ml.combine_ml_data backend/ml/ml_data/raw/*.csv --out backend/ml/ml_data/combined/combined.csv
python -m backend.ml.prepare_dataset backend/ml/ml_data/combined/combined.csv
python -m backend.ml.train_model backend/ml/ml_data/prepared        # writes models/best_model.joblib + metadata
```

File names determine the series used for de-duplication, so keep the `collected_<series>_ep<N>.csv` pattern. `backend/ml/ml_data/` is gitignored because the CSVs contain copyrighted webtoon text - back it up separately.

**Labelling rules** - read aloud (`dialogue`): speech, thoughts, narration and time/location captions, game/system messages and informative interface text, character name cards, story-relevant letters/texts/screens, translator notes. Not read (`background`): sound effects and action/feeling words, credits and titles, content warnings and "to be continued", signs and posters, interface chrome, timer digits, gibberish and OCR junk.

Evaluate with every series held out in turn (train on the others, test on the unseen one) - a random split overstates accuracy because panels from the same episode look alike.

## Testing

```bash
pytest                       # coverage threshold is set in pytest.ini
pytest --no-cov -m unit      # fast unit tests only
```

`backend/tests/test_live_pipeline.py` and `test_multi_panel_pipeline.py` are scripts that call a running server (paid API calls); pytest skips them - run them directly.

## Background ambience (experimental)

Off by default. With `AMBIENCE_ENABLED=true`, quiet looping beds (rain, night, crowd, forest, room, wind, system) play under the narration of a scene. Panels are grouped into scenes by caption time markers, brightness jumps and fade/blank panels; keyword rules on captions and dialogue (plus detected sound words) pick one bed per scene. Beds are looped with a crossfade, faded in/out, set `AMBIENCE_OFFSET_DB` below the speech level and dipped `AMBIENCE_DUCK_DB` further while a line is spoken. No network calls happen during a request: beds come from a pre-built local library, and any failure just means no ambience.

| Variable | Default | Description |
|---|---|---|
| `AMBIENCE_ENABLED` | `false` | Master switch |
| `AMBIENCE_LIBRARY_DIR` | `.cache/ambience` | Directory of pre-built `<bed>_<n>.mp3` files |
| `AMBIENCE_OFFSET_DB` | `-22` | Level vs narration (-40 to -10) |
| `AMBIENCE_DUCK_DB` | `4` | Extra dip under speech (0 to 12) |

**Building the library (one-off, you run it; it spends ElevenLabs credits):**

1. Dry run, no network: `python -m backend.scripts.build_ambience_library` (prints the planned files and call count).
2. Generate: `python -m backend.scripts.build_ambience_library --confirm`. Options: `--out`, `--variants` (1-5, default 3), `--seconds` (default 20), `--beds rain night`. Existing files are skipped, at most 30 calls per run, silent or invalid responses are not saved. The exit code is non-zero if any call failed.
3. Set `AMBIENCE_ENABLED=true`.

Silence is intentional: weak or conflicting keyword evidence, or a missing bed file, gives no ambience for that scene.

Limitations: keyword rules only (no image understanding); the maximum clip length of the sound-generation API is not verified, so the script keeps clips to 22 seconds or less; loops of generated audio can be audible on long scenes.

## Project structure

```
backend/
├── main.py                 # FastAPI app, middleware, /health
├── config.py               # Settings (.env)
├── security.py             # API keys, rate limiting
├── routers/process.py      # POST /process/chapter
├── services/
│   ├── vision.py           # OCR, panel stitching, noise filter
│   ├── text_grouping.py    # words → bubbles
│   ├── text_box_classifier.py, language_features.py   # dialogue classifier + features
│   ├── audio_tags.py       # sound words → audio tags
│   ├── ambience.py, scenes.py                         # ambience beds + scene segmentation
│   ├── bubble_continuation.py                         # page-break merging
│   ├── text_preprocessing.py, tts.py, audio.py        # TTS text, ElevenLabs, stitching
│   └── timing.py           # per-stage timings
├── ml/                     # data collection, combine/prepare/train
│   └── ml_data/            # labelled training data (gitignored - contains webtoon text)
├── scripts/                # build_ambience_library.py (one-off, paid)
├── utilities/              # download_episode.py (panel downloader), start_ml_collection.py
└── tests/
models/                     # trained classifier + metadata
```

## Next steps

- Distance-based pauses and a per-line timing map, so audio can follow the reader's scrolling
- Background jobs, object storage and a per-chapter result cache for scaling
- A second-stage check (vision LLM or review) for the ~10% of lines the classifier is unsure about
