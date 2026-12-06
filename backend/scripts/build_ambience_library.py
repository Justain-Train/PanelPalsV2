"""
One-off builder for the ambience bed library (paid ElevenLabs sound-generation calls).

    python -m backend.scripts.build_ambience_library              # dry run, no network
    python -m backend.scripts.build_ambience_library --confirm    # generate missing files

Files are written as `<bed>_<n>.mp3` (n starting at 1). Existing files are skipped.
"""

import argparse
import io
import os
import sys
import uuid
from pathlib import Path
from typing import List, Optional, Tuple

import requests
from elevenlabs.api.error import APIError
from pydub import AudioSegment

from backend.config import settings
from backend.services.ambience import BEDS, BED_PROMPTS
from backend.services.sfx import ELEVENLABS_SFX_URL, SILENCE_DBFS
from backend.services.tts import _raise_api_error, _read_limited, is_mp3

MAX_CALLS = 30  # hard cap per run
MAX_SECONDS = 22.0  # API maximum is not verified; stay conservative
MIN_SECONDS = 5.0
DEFAULT_SECONDS = 20.0


def plan_files(out: Path, beds: List[str], variants: int) -> List[Tuple[str, int, Path]]:
    return [(bed, n, out / f"{bed}_{n}.mp3") for bed in beds for n in range(1, variants + 1)]


def _request(api_key: str, prompt: str, seconds: float) -> bytes:
    with requests.post(
        ELEVENLABS_SFX_URL,
        headers={"xi-api-key": api_key, "Accept": "audio/mpeg"},
        json={"text": prompt, "duration_seconds": float(seconds)},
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
    segment = AudioSegment.from_file(io.BytesIO(audio), format="mp3")
    if len(segment) == 0 or segment.dBFS < SILENCE_DBFS:
        raise APIError("Generated clip is silent", "invalid_response")
    return audio


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(data)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build the ambience bed library (paid).")
    parser.add_argument("--out", default=settings.AMBIENCE_LIBRARY_DIR, help="output directory")
    parser.add_argument("--variants", type=int, default=3, choices=range(1, 6), metavar="1-5")
    parser.add_argument("--seconds", type=float, default=DEFAULT_SECONDS, help=f"clip length ({MIN_SECONDS:g}-{MAX_SECONDS:g})")
    parser.add_argument("--beds", nargs="+", choices=BEDS, default=list(BEDS))
    parser.add_argument("--confirm", action="store_true", help="actually call the API (default is a dry run)")
    args = parser.parse_args(argv)

    seconds = min(max(args.seconds, MIN_SECONDS), MAX_SECONDS)
    out = Path(args.out)
    planned = plan_files(out, list(dict.fromkeys(args.beds)), args.variants)
    missing = [p for p in planned if not p[2].exists()]

    print(f"Output directory: {out}")
    print(f"Clip length: {seconds:g}s")
    for bed, n, path in planned:
        print(f"  {'exists ' if path.exists() else 'planned'}  {path.name}")
    calls = len(missing)
    print(f"API calls needed: {calls} (cap {MAX_CALLS} per run)")

    if not args.confirm:
        print("Dry run: no network calls made. Re-run with --confirm to generate.")
        return 0

    if calls == 0:
        print("Nothing to do.")
        return 0
    configured = settings.ELEVENLABS_API_KEY
    api_key = getattr(configured, "get_secret_value", lambda: configured)()
    if not api_key:
        print("ELEVENLABS_API_KEY is not configured.", file=sys.stderr)
        return 1

    failures = 0
    for bed, n, path in missing[:MAX_CALLS]:
        prompts = BED_PROMPTS[bed]
        try:
            _write_atomic(path, _request(api_key, prompts[(n - 1) % len(prompts)], seconds))
            print(f"  wrote   {path.name}")
        except Exception as e:
            failures += 1
            print(f"  FAILED  {path.name}: {type(e).__name__}", file=sys.stderr)
    skipped = max(0, calls - MAX_CALLS)
    if skipped:
        print(f"Call cap reached: {skipped} file(s) left for the next run.")
    done = min(calls, MAX_CALLS) - failures
    print(f"Done: {done} written, {failures} failed, {skipped} deferred.")
    return 1 if failures or skipped else 0


if __name__ == "__main__":
    sys.exit(main())
