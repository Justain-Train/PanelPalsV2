"""Ambience bed mixing in AudioStitcher (synthetic audio only, no network)."""

import io
import time

import pytest
from pydub import AudioSegment
from pydub.generators import Sine, WhiteNoise

from backend.services.audio import AMBIENCE_OFFSET_DB, AudioStitcher
from backend.services.tts import TTSResult

pytestmark = pytest.mark.unit

PAUSE = 1000
LINE_MS = 2000
SPEECH_DB = -20


def _mp3(seg):
    buf = io.BytesIO()
    seg.export(buf, format="mp3")
    return buf.getvalue()


def _speech(ms=LINE_MS, silent=False):
    if silent:
        return AudioSegment.silent(duration=ms, frame_rate=44100)
    return Sine(440).to_audio_segment(duration=ms).apply_gain(SPEECH_DB + 3.0103)


def _results(n, silent=False, ms=LINE_MS):
    data = _mp3(_speech(ms, silent))
    return [TTSResult(text="x", audio_bytes=data, reading_order=i, voice_id="v") for i in range(n)]


def _bed(ms=5000, db=-30):
    return WhiteNoise().to_audio_segment(duration=ms).apply_gain(db)


def _run(results, **kw):
    out, dur = AudioStitcher(pause_duration_ms=PAUSE).stitch_audio_clips_with_duration(results, **kw)
    return AudioSegment.from_file(io.BytesIO(out), format="mp3"), dur


def _total(n, ms=LINE_MS):
    return n * ms + (n - 1) * PAUSE


# 3 lines: speech 0-2000, pause 2000-3000, speech 3000-5000, pause 5000-6000, speech 6000-8000
def test_duration_unchanged_one_scene():
    _, base = _run(_results(3))
    _, d = _run(_results(3), ambience=[(0, 2, _bed())])
    assert base == d == _total(3)


def test_duration_unchanged_two_adjacent_scenes():
    _, d = _run(_results(4), ambience=[(0, 1, _bed()), (2, 3, _bed(db=-25))])
    assert d == _total(4)


def test_bed_level_in_pause_near_speech_ref_offset():
    out, _ = _run(_results(3), ambience=[(0, 2, _bed(ms=12000))])
    pause = out[5150:5800]
    assert abs(pause.dBFS - (SPEECH_DB + AMBIENCE_OFFSET_DB)) <= 2


def test_bed_quieter_under_speech_than_in_pause():
    # silent speech isolates the bed
    out, _ = _run(_results(3, silent=True), ambience=[(0, 2, _bed(ms=12000))])
    under_speech = out[3300:4700].dBFS
    in_pause = out[5150:5800].dBFS
    assert in_pause - under_speech >= 3


def test_short_bed_loops_without_gap():
    n = 7  # 20s span
    out, d = _run(_results(n, silent=True), ambience=[(0, n - 1, _bed(ms=2000))])
    assert d == 20000
    for start in range(3000, 17000, 100):
        assert out[start:start + 100].dBFS > -80, f"gap at {start}ms"


def test_peak_capped():
    out, _ = _run(_results(3), ambience=[(0, 2, _bed(ms=6000, db=-1))])
    assert out.max_dBFS <= -1 + 1.5  # MP3 overshoot tolerance


def test_fade_in_at_scene_start():
    out, _ = _run(_results(3, silent=True), ambience=[(0, 2, _bed(ms=12000))])
    assert out[:200].dBFS < out[3300:3800].dBFS - 3


def test_two_scenes_both_present_and_no_loud_crossfade():
    out, _ = _run(_results(4, silent=True), ambience=[(0, 1, _bed(ms=12000)), (2, 3, _bed(ms=12000))])
    first, second = out[1500:2500].dBFS, out[6500:7500].dBFS
    assert first > -80 and second > -80
    boundary = out[4500:5500].dBFS  # scene boundary (fade out + fade in)
    assert boundary <= max(first, second) + 3


def test_scene_with_unknown_orders_skipped():
    base, _ = _run(_results(3))
    out, d = _run(_results(3), ambience=[(50, 60, _bed())])
    assert d == _total(3)
    assert abs(out.dBFS - base.dBFS) < 0.5


def test_raising_bed_skips_scene_keeps_others():
    class Bad(AudioSegment):
        def apply_gain(self, *a, **k):
            raise RuntimeError("boom")

    b = _bed()
    bad = Bad(data=b.raw_data, sample_width=b.sample_width, frame_rate=b.frame_rate, channels=b.channels)
    res = _results(4, silent=True)
    out, d = _run(res, ambience=[(0, 1, bad), (2, 3, _bed(ms=12000))])
    assert d == _total(4)
    assert out[1000:2000].dBFS < -80  # failed scene silent
    assert out[8500:9500].dBFS > -80  # good scene present


def test_none_empty_omitted_equal():
    base, _ = _run(_results(3))
    none, _ = _run(_results(3), ambience=None)
    empty, _ = _run(_results(3), ambience=[])
    assert base.raw_data == none.raw_data == empty.raw_data


def test_ambience_with_sfx_overlays_same_duration():
    ov = _mp3(Sine(880).to_audio_segment(duration=800).apply_gain(-30))
    res = _results(3)
    res[1] = TTSResult(text="x", audio_bytes=res[1].audio_bytes, reading_order=1, voice_id="v",
                       overlays=((ov, "normal"),))
    _, d = _run(res, ambience=[(0, 2, _bed())])
    assert d == _total(3)


def test_perf_100_lines():
    res = _results(100, ms=500)
    t = time.time()
    _, d = _run(res, ambience=[(0, 99, _bed(ms=10000))])
    assert d == _total(100, 500)
    assert time.time() - t < 10
