"""SFX placement/hits/spacing from real decoded durations, plus LLM placement validation. No network."""
import io

import pytest
from pydub import AudioSegment
from pydub.generators import Sine

from backend.services.audio import AudioStitcher
from backend.services.llm_background import Part
from backend.services.tts import Overlay, TTSResult

pytestmark = pytest.mark.unit

PAUSE = 1000
LINE = 2000
BURST = 100


def _mp3(seg):
    buf = io.BytesIO()
    seg.export(buf, format="mp3")
    return buf.getvalue()


def _speech():
    return Sine(440).to_audio_segment(duration=LINE).apply_gain(-20 + 3.0103)


def _burst():
    return _mp3(Sine(880).to_audio_segment(duration=BURST).apply_gain(-25 + 3.0103))


def _res(order, overlays=()):
    return TTSResult(text="x", audio_bytes=_mp3(_speech()), reading_order=order, voice_id="v",
                     overlays=tuple(overlays))


def _out(results):
    out, _ = AudioStitcher(pause_duration_ms=PAUSE).stitch_audio_clips_with_duration(results)
    return AudioSegment.from_file(io.BytesIO(out), format="mp3")


def _onsets(seg, a, b, step=20):
    """Start times (ms) of loud bursts inside the silent pause region [a, b)."""
    loud = [seg[t:t + step].dBFS > -50 for t in range(a, b, step)]
    return [a + i * step for i, v in enumerate(loud) if v and (i == 0 or not loud[i - 1])]


# line 1: 0..2000, pause 2000..3000, line 2: 3000..5000, pause after (if third line) 5000..6000
def _three(ov):
    return [_res(0), _res(1, [ov]), _res(2)]


def test_before_ends_at_line_start():
    got = _onsets(_out(_three(Overlay(_burst(), "loud", "before"))), 2000, 3000)
    assert len(got) == 1 and abs(got[0] - (3000 - BURST)) <= 60


def test_before_first_line_is_zero():
    with_ov = _out([_res(0, [Overlay(_burst(), "loud", "before")]), _res(1)])
    plain = _out([_res(0), _res(1)])
    assert len(with_ov) == len(plain)
    assert with_ov[40:BURST - 20].dBFS > plain[40:BURST - 20].dBFS + 0.5  # mixed at 0
    assert abs(with_ov[1000:1500].dBFS - plain[1000:1500].dBFS) < 0.5


def test_under_is_30_percent_in():
    seg = _out(_three(Overlay(_burst(), "loud", "under")))
    # speech tone is steady; check a level bump at 3000+600
    assert seg[3000 + 620:3000 + 680].dBFS > seg[3000 + 300:3000 + 360].dBFS + 0.5


def test_after_starts_at_line_end():
    got = _onsets(_out(_three(Overlay(_burst(), "loud", "after"))), 5000, 6000)
    assert len(got) == 1 and abs(got[0] - 5000) <= 60


def test_none_is_legacy_lead():
    got = _onsets(_out(_three(Overlay(_burst(), "loud", None))), 2000, 3000)
    assert len(got) == 1 and abs(got[0] - 2800) <= 60


def test_hits_three_spaced_300():
    got = _onsets(_out(_three(Overlay(_burst(), "loud", "after", 3))), 5000, 6000)
    assert len(got) == 3
    assert all(abs((b - a) - 300) <= 40 for a, b in zip(got, got[1:]))


def test_two_overlays_min_gap_400():
    ovs = [Overlay(_burst(), "loud", "after"), Overlay(_burst(), "loud", "after")]
    got = _onsets(_out([_res(0), _res(1, ovs), _res(2)]), 5000, 6000)
    assert len(got) == 2 and got[1] - got[0] >= 380


def test_plain_two_tuple_overlay_still_works():
    got = _onsets(_out(_three((_burst(), "loud"))), 2000, 3000)
    assert len(got) == 1


def test_overlay_never_extends_duration():
    base = AudioStitcher(pause_duration_ms=PAUSE).stitch_audio_clips_with_duration([_res(0), _res(1)])[1]
    got = AudioStitcher(pause_duration_ms=PAUSE).stitch_audio_clips_with_duration(
        [_res(0), _res(1, [Overlay(_burst(), "loud", "after", 3)])])[1]
    assert got == base


def test_overlay_unpacks_as_pair():
    data, intensity = Overlay(b"x", "soft", "under", 2)
    assert (data, intensity) == (b"x", "soft")


@pytest.mark.parametrize("raw,want", [("before", "before"), ("under", "under"), ("after", "after"),
                                      ("sideways", None), (None, None), (5, None)])
def test_part_placement_validation(raw, want):
    p = Part(text="BANG", kind="sfx", sound_prompt="a bang", intensity="loud", placement=raw)
    assert p.placement == want


def test_part_placement_defaults_none():
    assert Part(text="BANG", kind="sfx", sound_prompt=None, intensity=None).placement is None


def test_lexicon_cue_inherits_llm_placement():
    from types import SimpleNamespace as NS
    from backend.routers.process import _apply_llm_placements
    from backend.services.sfx import SfxCue
    box = NS(bounding_box=object())
    panel = {"llm_placements": [(box, "STEP", "under")]}
    hit, other = SfxCue("STEP", "normal", 0, box.bounding_box), SfxCue("DING", "normal", 0, None)
    _apply_llm_placements([hit, other], panel)
    assert hit.placement == "under"
    assert other.placement is None


def test_lexicon_cue_without_match_or_llm_off_stays_none():
    from backend.routers.process import _apply_llm_placements
    from backend.services.sfx import SfxCue
    cue = SfxCue("STEP", "normal", 0, None)
    _apply_llm_placements([cue], {})
    assert cue.placement is None


# ---- _apply_llm_placements edge cases, long clips, total duration

def test_placement_falls_back_to_reading_order_when_bbox_differs():
    from types import SimpleNamespace as NS
    from backend.routers.process import _apply_llm_placements
    from backend.services.sfx import SfxCue
    panel = {"llm_placements": [(NS(bounding_box=object()), "STEP", "after")]}
    cue = SfxCue("STEP", "normal", 0, object())  # different bbox
    _apply_llm_placements([cue], panel)
    assert cue.placement == "after"


def test_each_placement_entry_used_once():
    from types import SimpleNamespace as NS
    from backend.routers.process import _apply_llm_placements
    from backend.services.sfx import SfxCue
    panel = {"llm_placements": [(NS(bounding_box=None), "STEP", "under")]}
    first, second = SfxCue("STEP", "normal", 0, None), SfxCue("STEP", "normal", 0, None)
    _apply_llm_placements([first, second], panel)
    assert first.placement == "under"
    assert second.placement is None


def test_prompt_cue_and_preplaced_cue_untouched():
    from types import SimpleNamespace as NS
    from backend.routers.process import _apply_llm_placements
    from backend.services.sfx import SfxCue
    panel = {"llm_placements": [(NS(bounding_box=None), "STEP", "under")]}
    prompt_cue = SfxCue("STEP", "normal", 0, None, prompt="soft steps")
    placed = SfxCue("STEP", "normal", 0, None, placement="before")
    _apply_llm_placements([prompt_cue, placed], panel)
    assert prompt_cue.placement is None
    assert placed.placement == "before"


@pytest.mark.parametrize("placement", ["before", "under", "after", None])
def test_total_duration_unchanged_with_sfx(placement):
    plain = AudioStitcher(pause_duration_ms=PAUSE).stitch_audio_clips_with_duration(
        [_res(0), _res(1), _res(2)])[1]
    got = AudioStitcher(pause_duration_ms=PAUSE).stitch_audio_clips_with_duration(
        _three(Overlay(_burst(), "loud", placement, 3)))[1]
    assert got == plain


def test_long_clip_with_hits_is_clipped_not_error():
    long_clip = _mp3(Sine(880).to_audio_segment(duration=4000).apply_gain(-25))
    results = [_res(0), _res(1, [Overlay(long_clip, "loud", "after", 3)])]
    plain = AudioStitcher(pause_duration_ms=PAUSE).stitch_audio_clips_with_duration([_res(0), _res(1)])[1]
    out, dur = AudioStitcher(pause_duration_ms=PAUSE).stitch_audio_clips_with_duration(results)
    assert dur == plain
    assert len(AudioSegment.from_file(io.BytesIO(out), format="mp3")) == pytest.approx(
        AudioSegment.from_file(io.BytesIO(AudioStitcher(pause_duration_ms=PAUSE)
                                          .stitch_audio_clips_with_duration([_res(0), _res(1)])[0]),
                               format="mp3").duration_seconds * 1000, abs=60)
