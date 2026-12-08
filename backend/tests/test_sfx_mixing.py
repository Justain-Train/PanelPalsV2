"""Unit tests for SFX overlay mixing / levelling in AudioStitcher and silent-SFX handling. No network."""

import io
import random
from unittest.mock import MagicMock

import pytest
from pydub import AudioSegment
from pydub.generators import Sine, Square

from backend.config import settings
from backend.services.audio import (
    DEFAULT_SPEECH_DBFS,
    SFX_OFFSET_DB,
    AudioStitcher,
)
from backend.services.sfx import SoundEffectService
from backend.services.tts import TTSResult

pytestmark = pytest.mark.unit

PAUSE = 500
SPEECH_MS = 1600


def _mp3(seg):
    buf = io.BytesIO()
    seg.export(buf, format="mp3")
    return buf.getvalue()


def _speech(lead_silence=0, db=-20):
    tone = Sine(440).to_audio_segment(duration=SPEECH_MS - lead_silence).apply_gain(db - (-3.0103))
    return AudioSegment.silent(duration=lead_silence) + tone if lead_silence else tone


def _sfx(ms=1000, db=-30, freq=880):
    return _mp3(Sine(freq).to_audio_segment(duration=ms).apply_gain(db - (-3.0103)))


def _res(order, seg, overlays=(), optional=False, intensity="normal"):
    data = seg if isinstance(seg, bytes) else _mp3(seg)
    return TTSResult(text="x", audio_bytes=data, reading_order=order, voice_id="v",
                     optional=optional, overlays=tuple(overlays), intensity=intensity)


def _stitch(results):
    out, dur = AudioStitcher(pause_duration_ms=PAUSE).stitch_audio_clips_with_duration(results)
    return AudioSegment.from_file(io.BytesIO(out), format="mp3"), dur


def _region(seg, a, b):
    return seg[a:b]


# line 1 occupies 0..1600, pause 1600..2100, line 2 starts at 2100
PAUSE_START, LINE2_START = SPEECH_MS, SPEECH_MS + PAUSE
# overlay for line 2 starts at pause start + (500-200) = 1900; measure the pure-pause part
OVERLAY_ZONE = (LINE2_START - 150, LINE2_START - 20)


def _two_lines(overlays=(), db=-20):
    return [_res(0, _speech(db=db)), _res(1, _speech(db=db), overlays)]


def _ref_dbfs():
    return AudioSegment.from_file(io.BytesIO(_mp3(_speech())), format="mp3").dBFS


@pytest.mark.parametrize("intensity", ["soft", "normal", "loud"])
def test_overlay_level_relative_to_speech(intensity):
    out, _ = _stitch(_two_lines([(_sfx(), intensity)]))
    level = _region(out, *OVERLAY_ZONE).dBFS
    assert level == pytest.approx(_ref_dbfs() + SFX_OFFSET_DB[intensity], abs=1.5)


def test_intensity_ordering():
    levels = [_region(_stitch(_two_lines([(_sfx(), i)]))[0], *OVERLAY_ZONE).dBFS for i in ("soft", "normal", "loud")]
    assert levels[0] < levels[1] < levels[2]


def test_duration_unchanged_with_overlays():
    _, base = _stitch(_two_lines())
    _, with_ov = _stitch(_two_lines([(_sfx(), "loud"), (_sfx(3000), "normal")]))
    assert with_ov == base


def test_no_overlay_matches_old_concat_reference():
    results = [_res(0, _speech()), _res(1, _speech(db=-24)), _res(2, _speech(db=-18))]
    out, _ = AudioStitcher(pause_duration_ms=PAUSE).stitch_audio_clips_with_duration(results)

    segs = [AudioSegment.from_file(io.BytesIO(r.audio_bytes), format="mp3") for r in results]
    silence = AudioSegment.silent(duration=PAUSE, frame_rate=segs[0].frame_rate)
    ref = segs[0]
    for s in segs[1:]:
        ref = ref + silence + s
    buf = io.BytesIO()
    ref.export(buf, format="mp3")
    got = AudioSegment.from_file(io.BytesIO(out), format="mp3")
    want = AudioSegment.from_file(io.BytesIO(buf.getvalue()), format="mp3")
    assert len(got) == len(want)
    assert got.dBFS == pytest.approx(want.dBFS, abs=0.2)


def test_peak_capped():
    # loud square speech => high reference; spiky SFX would need huge gain without the cap
    speech = Square(300).to_audio_segment(duration=SPEECH_MS).apply_gain(-2)
    spiky = Sine(880).to_audio_segment(duration=50).apply_gain(-3) + AudioSegment.silent(duration=950)
    out, _ = _stitch([_res(0, speech), _res(1, speech, [(_mp3(spiky), "loud")])])
    assert _region(out, PAUSE_START, LINE2_START).max_dBFS <= -1.0 + 1.5


def test_preroll_clamped_for_first_line():
    lead = [_res(0, _speech(lead_silence=600), [(_sfx(100), "loud")]), _res(1, _speech())]
    plain = [_res(0, _speech(lead_silence=600)), _res(1, _speech())]
    with_ov, d1 = _stitch(lead)
    without, d2 = _stitch(plain)
    assert d1 == d2
    assert _region(with_ov, 20, 90).dBFS > -45
    assert _region(without, 20, 90).dBFS < -60


def test_multiple_overlays_spaced():
    burst = _sfx(100, db=-25)
    res = [_res(0, _speech(lead_silence=900), [(burst, "loud"), (burst, "loud")]), _res(1, _speech())]
    out, _ = _stitch(res)
    assert _region(out, 20, 90).dBFS > -45        # first at 0
    assert _region(out, 150, 380).dBFS < -55      # gap
    assert _region(out, 420, 490).dBFS > -45      # second at +400 ms (SFX_OVERLAP_MIN_GAP_MS)


def test_overlay_longer_than_window_truncated():
    # line 1 window = clip + trailing pause; line 2 starts silent for 600 ms
    res = [_res(0, _speech(), [(_sfx(5000), "loud")]), _res(1, _speech(lead_silence=600))]
    out, dur = _stitch(res)
    assert dur == 2 * SPEECH_MS + PAUSE
    assert _region(out, LINE2_START + 60, LINE2_START + 400).dBFS < -55


def test_undecodable_overlay_skipped():
    _, base = _stitch(_two_lines())
    out, dur = _stitch(_two_lines([(b"not an mp3 at all", "normal"), (_sfx(), "normal")]))
    assert dur == base
    assert _region(out, *OVERLAY_ZONE).dBFS > -60  # the valid one still plays


def test_overlays_on_undecodable_line_dropped():
    results = [_res(0, _speech()),
               _res(1, b"junk", [(_sfx(), "loud")], optional=True),
               _res(2, _speech())]
    out, dur = _stitch(results)
    _, base = _stitch([_res(0, _speech()), _res(2, _speech())])
    assert dur == base
    assert _region(out, SPEECH_MS + 50, SPEECH_MS + PAUSE - 50).dBFS < -55


def test_required_undecodable_still_raises():
    with pytest.raises(Exception):
        _stitch([_res(0, _speech()), _res(1, b"junk")])


def test_standalone_optional_levelled_as_normal():
    loud_sfx = Sine(880).to_audio_segment(duration=1000).apply_gain(-3 - (-3.0103))
    results = [_res(0, _speech()), _res(1, loud_sfx, optional=True), _res(2, _speech())]
    out, _ = _stitch(results)
    start = SPEECH_MS + PAUSE
    level = _region(out, start + 100, start + 900).dBFS
    assert level == pytest.approx(_ref_dbfs() + SFX_OFFSET_DB["normal"], abs=1.5)


@pytest.mark.parametrize("intensity", ["soft", "loud"])
def test_standalone_optional_levelled_by_intensity(intensity):
    sfx = Sine(880).to_audio_segment(duration=1000).apply_gain(-6 - (-3.0103))
    results = [_res(0, _speech()), _res(1, sfx, optional=True, intensity=intensity), _res(2, _speech())]
    out, _ = _stitch(results)
    start = SPEECH_MS + PAUSE
    level = _region(out, start + 100, start + 900).dBFS
    assert level == pytest.approx(_ref_dbfs() + SFX_OFFSET_DB[intensity], abs=1.5)


def test_default_reference_when_no_speech():
    # only optional clips => reference falls back to DEFAULT_SPEECH_DBFS
    seg = Sine(880).to_audio_segment(duration=1000).apply_gain(-6)
    out, _ = _stitch([_res(0, seg, optional=True)])
    assert out.dBFS == pytest.approx(DEFAULT_SPEECH_DBFS + SFX_OFFSET_DB["normal"], abs=1.5)


# -- silent SFX generation / cache ---------------------------------------------

class _Resp:
    status_code = 200
    headers = {"Content-Type": "audio/mpeg"}

    def __init__(self, body):
        self._body = body

    def iter_content(self, chunk_size=65536):
        yield self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture
def sfx_cache(tmp_path, monkeypatch):
    d = tmp_path / "sfx_cache"
    d.mkdir()
    monkeypatch.setattr(settings, "SFX_CACHE_DIR", str(d))
    monkeypatch.setattr(settings, "SFX_VARIANTS_PER_WORD", 3)
    monkeypatch.setattr(settings, "TTS_MAX_RETRIES", 0)
    return d


def _svc():
    return SoundEffectService(api_key="sk_test_x", rng=random.Random(0))


def test_silent_generation_not_cached(sfx_cache, monkeypatch):
    silent = _mp3(Sine(440).to_audio_segment(duration=500).apply_gain(-84))
    monkeypatch.setattr("backend.services.sfx.requests.post", MagicMock(return_value=_Resp(silent)))
    assert _svc()._generate("BANG", 0) is None
    assert list(sfx_cache.glob("*")) == []


def test_audible_generation_cached(sfx_cache, monkeypatch):
    ok = _mp3(Sine(440).to_audio_segment(duration=500).apply_gain(-12))
    monkeypatch.setattr("backend.services.sfx.requests.post", MagicMock(return_value=_Resp(ok)))
    assert _svc()._generate("BANG", 0) is not None
    assert (sfx_cache / "BANG_0.mp3").exists()


def test_silent_cached_file_ignored(sfx_cache):
    path = sfx_cache / "BANG_0.mp3"
    path.write_bytes(_mp3(AudioSegment.silent(duration=500)))
    assert _svc()._load_cached(path) is None
