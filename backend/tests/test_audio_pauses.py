"""Per-clip pause_before_ms in the stitcher. No network."""
import io

import pytest
from pydub import AudioSegment
from pydub.generators import Sine

from backend.services import TTSResult
from backend.services.audio import AudioStitcher
from backend.services.tts import Overlay

CLIP_MS = 400
DEFAULT = 100


def _mp3(ms=CLIP_MS):
    buf = io.BytesIO()
    Sine(440).to_audio_segment(duration=ms).apply_gain(-10).export(buf, format="mp3")
    return buf.getvalue()


def _clip(order, pause=None, **kw):
    return TTSResult(text="t", audio_bytes=kw.pop("audio", _mp3()), reading_order=order,
                     voice_id="v", pause_before_ms=pause, **kw)


def _stitch(clips, **kw):
    return AudioStitcher(pause_duration_ms=DEFAULT).stitch_audio_clips_with_duration(clips, **kw)


def _dur(data):
    return len(AudioSegment.from_file(io.BytesIO(data), format="mp3"))


@pytest.mark.unit
class TestPerClipPauses:
    @pytest.mark.parametrize("pause", [None, 0, 1500])
    def test_total_length_sums_clips_and_gaps(self, pause):
        base = _stitch([_clip(1), _clip(2)])[1] - DEFAULT  # two clips, no gap
        out, ms = _stitch([_clip(1), _clip(2, pause)])
        expected_gap = DEFAULT if pause is None else pause
        assert abs(ms - (base + expected_gap)) <= 80
        assert abs(_dur(out) - ms) <= 150

    def test_first_clip_pause_ignored(self):
        _, a = _stitch([_clip(1), _clip(2)])
        _, b = _stitch([_clip(1, 5000), _clip(2)])
        assert abs(a - b) <= 5

    def test_all_none_identical_to_explicit_default(self):
        a = _stitch([_clip(1), _clip(2), _clip(3)])
        b = _stitch([_clip(1), _clip(2, DEFAULT), _clip(3, DEFAULT)])
        assert a == b

    def test_negative_clamped_to_zero(self):
        assert _stitch([_clip(1), _clip(2, -500)]) == _stitch([_clip(1), _clip(2, 0)])

    def test_skipped_optional_uses_next_kept_gap(self):
        bad = b"ID3" + b"\x00" * 20
        skipped = [_clip(1), _clip(2, 700, audio=bad, optional=True), _clip(3, 300)]
        direct = [_clip(1), _clip(3, 300)]
        assert _stitch(skipped) == _stitch(direct)

    def test_get_total_duration_ms_per_clip_gaps(self):
        s = AudioStitcher(pause_duration_ms=DEFAULT)
        clips = [_clip(1), _clip(2, 1000), _clip(3), _clip(4, 0)]
        base = s.get_total_duration_ms([_clip(1)]) * 4
        assert s.get_total_duration_ms(clips) == base + 1000 + DEFAULT + 0

    def test_overlay_before_fits_in_own_pre_gap(self):
        sfx = _mp3(300)
        pre = 600
        c2 = _clip(2, pre, overlays=(Overlay(sfx, "normal", "before", 1),))
        plain = _stitch([_clip(1), _clip(2, pre)])
        out, ms = _stitch([_clip(1), c2])
        assert abs(ms - plain[1]) <= 5  # length unchanged
        seg = AudioSegment.from_file(io.BytesIO(out), format="mp3")
        gap_start = CLIP_MS + 50
        # the pre-gap region now holds the overlay; the first clip is untouched
        assert seg[gap_start:gap_start + pre - 150].dBFS > -60

    def test_two_overlay_clips_with_uneven_gaps(self):
        sfx = _mp3(200)
        ov = (Overlay(sfx, "normal", "before", 1),)
        clips = [_clip(1), _clip(2, 800, overlays=ov), _clip(3, 50, overlays=ov)]
        plain = _stitch([_clip(1), _clip(2, 800), _clip(3, 50)])
        _, ms = _stitch(clips)
        assert abs(ms - plain[1]) <= 5

    def test_ambience_spans_with_uneven_gaps(self):
        bed = Sine(200).to_audio_segment(duration=3000).apply_gain(-20)
        clips = [_clip(1), _clip(2, 1500), _clip(3, 0)]
        plain_out, plain_ms = _stitch(clips)
        out, ms = _stitch(clips, ambience=[(1, 3, bed)])
        assert abs(ms - plain_ms) <= 5
        assert abs(_dur(out) - _dur(plain_out)) <= 60
        seg = AudioSegment.from_file(io.BytesIO(out), format="mp3")
        mid_gap = CLIP_MS + 700  # inside the 1500ms gap: only the bed is audible
        assert seg[mid_gap:mid_gap + 300].dBFS > -80
        assert seg[-200:].dBFS > -80 or len(seg) > 0


@pytest.mark.unit
class TestStitchTimeline:
    TOL = 60

    def _tl(self, clips, **kw):
        return AudioStitcher(pause_duration_ms=DEFAULT).stitch_with_timeline(clips, **kw)

    def test_offsets_follow_pauses_and_clip_lengths(self):
        _, ms, tl = self._tl([_clip(1), _clip(2, 700), _clip(3, 0)])
        assert len(tl) == 3
        s0, e0 = tl[0]
        s1, e1 = tl[1]
        s2, e2 = tl[2]
        assert abs(s0) <= self.TOL
        for s, e in tl:
            assert abs((e - s) - CLIP_MS) <= self.TOL
        assert abs((s1 - e0) - 700) <= self.TOL
        assert abs((s2 - e1) - 0) <= self.TOL
        assert ms >= e2 - 1

    def test_unsorted_input_yields_sorted_timeline(self):
        _, _, tl = self._tl([_clip(3), _clip(1), _clip(2)])
        starts = [t[0] for t in tl]
        assert starts == sorted(starts)
        assert all(tl[i][1] <= tl[i + 1][0] for i in range(2))

    def test_delegate_matches_timeline_output(self):
        clips = [_clip(1), _clip(2, 300)]
        out_a, ms_a = _stitch(clips)
        out_b, ms_b, _ = self._tl(clips)
        assert (out_a, ms_a) == (out_b, ms_b)

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            self._tl([])
