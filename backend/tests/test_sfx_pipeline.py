"""SFX timeline wiring: _merge_sfx, _fetch_sfx_clips, stitcher skip, router flow. No network."""

import asyncio
import io
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from fastapi.testclient import TestClient
from pydub import AudioSegment
from pydub.generators import Sine

from backend.main import app
from backend.routers import process as proc
from backend.routers.process import _fetch_sfx_clips, _merge_sfx
from backend.services import BoundingBox, OCRResult, TextBubble, TTSResult
from backend.services.audio import AudioStitcher
from backend.services.sfx import SfxCue

from backend.tests.test_process_endpoint import _apply_real_limits, _png_bytes


def _mp3(ms=300):
    buf = io.BytesIO()
    Sine(440).to_audio_segment(duration=ms).apply_gain(-10).export(buf, format="mp3")
    return buf.getvalue()


def _cue(panel, top, word="BANG", intensity="normal"):
    return SfxCue(word=word, intensity=intensity, panel_id=panel, bbox=SimpleNamespace(top=top))


def _speech(n):
    return [TTSResult(text=f"line{i}", audio_bytes=b"s", reading_order=i, voice_id="v") for i in range(1, n + 1)]


def _labels(results):
    """One label per result: text (+ attached overlay data) or standalone 'sfx:<data>'."""
    out = []
    for r in results:
        if r.optional:
            out.append(f"sfx:{r.audio_bytes.decode()}")
        else:
            out.append(r.text + "".join(f"+{d.decode()}" for d, _ in r.overlays))
    return out


# ---------------------------------------------------------------- _merge_sfx

@pytest.mark.unit
class TestMergeSfx:
    POS = [(0, 10), (0, 200), (1, 50)]

    def test_no_cues_is_identity(self):
        speech = _speech(3)
        assert _merge_sfx(speech, self.POS, []) is speech

    def test_between_lines_same_panel(self):
        out = _merge_sfx(_speech(3), self.POS, [(_cue(0, 100), b"A")])
        assert _labels(out) == ["line1", "line2+A", "line3"]

    def test_across_panels(self):
        out = _merge_sfx(_speech(3), self.POS, [(_cue(1, 10), b"A")])
        assert _labels(out) == ["line1", "line2", "line3+A"]

    def test_after_last_line_goes_to_end(self):
        out = _merge_sfx(_speech(3), self.POS, [(_cue(5, 0), b"A")])
        assert _labels(out) == ["line1", "line2", "line3", "sfx:A"]

    def test_before_first_line(self):
        out = _merge_sfx(_speech(3), self.POS, [(_cue(0, 0), b"A")])
        assert _labels(out)[0] == "line1+A"
        assert len(out) == 3

    def test_multiple_cues_same_slot_sorted(self):
        clips = [(_cue(0, 150), b"B"), (_cue(0, 50), b"A")]
        out = _merge_sfx(_speech(3), self.POS, clips)
        assert _labels(out) == ["line1", "line2+A+B", "line3"]

    def test_renumbered_contiguous_and_optional_flags(self):
        out = _merge_sfx(_speech(3), self.POS, [(_cue(0, 100), b"A"), (_cue(9, 0), b"Z")])
        assert [r.reading_order for r in out] == [1, 2, 3, 4]
        assert [r.optional for r in out] == [False, False, False, True]
        assert out[1].overlays == ((b"A", "normal"),)
        assert out[3].text == ""

    def test_does_not_mutate_inputs(self):
        speech = _speech(3)
        _merge_sfx(speech, self.POS, [(_cue(0, 100), b"A")])
        assert [r.reading_order for r in speech] == [1, 2, 3]
        assert all(r.overlays == () for r in speech)

    def test_missing_line_positions_longer_than_results(self):
        # line 2 failed TTS: positions has 3 entries, results only 2
        speech = [_speech(3)[0], _speech(3)[2]]
        out = _merge_sfx(speech, self.POS, [(_cue(0, 100), b"A")])
        assert _labels(out) == ["line1", "line3+A"]
        assert [r.reading_order for r in out] == [1, 3]

    def test_cue_for_missing_line_attaches_to_next_available(self):
        speech = [_speech(3)[0], _speech(3)[2]]
        out = _merge_sfx(speech, self.POS, [(_cue(0, 150), b"A")])
        assert _labels(out) == ["line1", "line3+A"]

    def test_cue_without_bbox_sorts_first_in_panel(self):
        cue = SfxCue(word="BANG", intensity="normal", panel_id=0, bbox=None)
        out = _merge_sfx(_speech(3), self.POS, [(cue, b"A")])
        assert _labels(out)[0] == "line1+A"

    def test_overlay_carries_cue_intensity(self):
        out = _merge_sfx(_speech(3), self.POS, [(_cue(0, 100, intensity="loud"), b"A")])
        assert out[1].overlays == ((b"A", "loud"),)

    @pytest.mark.parametrize("intensity", ["soft", "loud"])
    def test_trailing_standalone_keeps_intensity(self, intensity):
        out = _merge_sfx(_speech(3), self.POS, [(_cue(5, 0, intensity=intensity), b"A")])
        assert out[-1].optional and out[-1].intensity == intensity
        assert out[-1].reading_order == 4

    def test_multiple_trailing_ordered_after_max_order(self):
        clips = [(_cue(7, 0), b"B"), (_cue(5, 0), b"A")]
        out = _merge_sfx(_speech(3), self.POS, clips)
        assert _labels(out)[3:] == ["sfx:A", "sfx:B"]
        assert [r.reading_order for r in out] == [1, 2, 3, 4, 5]

    def test_reading_order_unchanged_without_trailing(self):
        out = _merge_sfx(_speech(3), self.POS, [(_cue(0, 100), b"A"), (_cue(0, 5), b"B")])
        assert [r.reading_order for r in out] == [1, 2, 3]
        assert len(out) == 3

    def test_empty_results_all_trailing(self):
        out = _merge_sfx([], self.POS, [(_cue(0, 1), b"A")])
        assert len(out) == 1 and out[0].optional


# ------------------------------------------------------------ _fetch_sfx_clips

class _FakeClip:
    def __init__(self, data=b"mp3data"):
        self.data = data

    def export(self, buf, format):
        assert format == "mp3"
        buf.write(self.data)


@pytest.mark.unit
class TestFetchSfxClips:
    def test_drops_none_and_raising(self):
        def get_clip(cue):
            if cue.word == "NONE":
                return None
            if cue.word == "BOOM":
                raise RuntimeError("secret-key-xyz")
            return _FakeClip()

        service = SimpleNamespace(get_clip=get_clip)
        cues = [_cue(0, 1, "BANG"), _cue(0, 2, "NONE"), _cue(0, 3, "BOOM"), _cue(0, 4, "KNOCK")]
        out = asyncio.run(_fetch_sfx_clips(service, cues))
        assert [c.word for c, _ in out] == ["BANG", "KNOCK"]
        assert all(d == b"mp3data" for _, d in out)

    def test_empty_export_dropped(self):
        service = SimpleNamespace(get_clip=lambda cue: _FakeClip(b""))
        assert asyncio.run(_fetch_sfx_clips(service, [_cue(0, 1)])) == []

    def test_concurrency_capped_at_two(self):
        lock = threading.Lock()
        state = {"now": 0, "peak": 0}

        def get_clip(cue):
            with lock:
                state["now"] += 1
                state["peak"] = max(state["peak"], state["now"])
            time.sleep(0.05)
            with lock:
                state["now"] -= 1
            return _FakeClip()

        cues = [_cue(0, i) for i in range(8)]
        out = asyncio.run(_fetch_sfx_clips(SimpleNamespace(get_clip=get_clip), cues))
        assert len(out) == 8
        assert state["peak"] <= 2


# ------------------------------------------------------------------- stitcher

@pytest.mark.unit
class TestStitcherOptional:
    def test_skips_undecodable_optional_clip(self):
        good, bad = _mp3(400), b"ID3" + b"\x00" * 20  # passes is_mp3, fails decode
        clips = [
            TTSResult(text="a", audio_bytes=good, reading_order=1, voice_id="v"),
            TTSResult(text="", audio_bytes=bad, reading_order=2, voice_id="v", optional=True),
            TTSResult(text="", audio_bytes=b"notmp3", reading_order=3, voice_id="v", optional=True),
        ]
        out, ms = AudioStitcher(pause_duration_ms=100).stitch_audio_clips_with_duration(clips)
        assert 300 <= ms < 700  # only the good clip survived

    def test_required_undecodable_clip_still_fails(self):
        clips = [
            TTSResult(text="a", audio_bytes=_mp3(), reading_order=1, voice_id="v"),
            TTSResult(text="b", audio_bytes=b"ID3" + b"\x00" * 20, reading_order=2, voice_id="v"),
        ]
        with pytest.raises(Exception):
            AudioStitcher(pause_duration_ms=100).stitch_audio_clips_with_duration(clips)

    def test_required_non_mp3_still_fails(self):
        clips = [TTSResult(text="b", audio_bytes=b"notmp3", reading_order=1, voice_id="v")]
        with pytest.raises(ValueError):
            AudioStitcher().stitch_audio_clips_with_duration(clips)

    def test_all_optional_undecodable_raises(self):
        clips = [TTSResult(text="", audio_bytes=b"junk", reading_order=1, voice_id="v", optional=True)]
        with pytest.raises(ValueError):
            AudioStitcher().stitch_audio_clips_with_duration(clips)


# --------------------------------------------------------------------- router

def _bb(top, bottom=None):
    bottom = bottom if bottom is not None else top + 20
    return BoundingBox([{"x": 10, "y": top}, {"x": 90, "y": top}, {"x": 90, "y": bottom}, {"x": 10, "y": bottom}])


def _bubbles():
    return [
        TextBubble(text="Hello there", bounding_box=_bb(10), reading_order=1, panel_id=0),
        TextBubble(text="BANG !", bounding_box=_bb(100), reading_order=2, panel_id=0),
        TextBubble(text="BANG !", bounding_box=_bb(150, 170), reading_order=3, panel_id=0),
        TextBubble(text="Good bye", bounding_box=_bb(200), reading_order=4, panel_id=0),
    ]


def _classifier():
    def split(bubbles, w, h, image=None):
        dialogue = [b for b in bubbles if "BANG" not in b.text]
        return dialogue, [b for b in bubbles if "BANG" in b.text]
    return SimpleNamespace(
        collect_ml_data=False,
        ml_data_collector=SimpleNamespace(output_dir="unused"),
        split_text_bubbles=split,
    )


@pytest.fixture
def router_env():
    ocr = [[OCRResult(text="x", bounding_box=_bb(10), confidence=0.9)]]
    captured = {}

    async def tts(texts, voice_id=None, **kwargs):
        captured["tts_kwargs"] = kwargs
        return [TTSResult(text=t, audio_bytes=b"S", reading_order=i + 1, voice_id="v")
                for i, t in enumerate(texts)]

    def stitch(results, output_format="mp3"):
        captured["results"] = list(results)
        return b"final-mp3", 1000

    with patch.object(proc, "settings") as settings, \
            patch.object(proc, "get_ocr_service") as get_ocr, \
            patch.object(proc, "get_text_grouper") as get_grouper, \
            patch.object(proc, "get_tts_service") as get_tts, \
            patch.object(proc, "get_audio_stitcher") as get_stitcher, \
            patch.object(proc, "get_text_box_classifier", new=_classifier), \
            patch.object(proc, "SoundEffectService") as sfx_cls:
        settings.GOOGLE_VISION_CONFIGURED = True
        settings.ELEVENLABS_CONFIGURED = True
        settings.AUDIO_SAMPLE_RATE = 44100
        settings.DEBUG = False
        _apply_real_limits(settings)
        settings.SFX_ENABLED = False
        settings.ELEVENLABS_MAX_PARALLEL_REQUESTS = 10
        settings.SFX_MAX_CLIPS_PER_CHAPTER = 10
        get_ocr.return_value.detect_text_batch = Mock(return_value=ocr)
        get_grouper.return_value.group_into_bubbles.return_value = _bubbles()
        get_tts.return_value.generate_speech_batch = tts
        get_stitcher.return_value.stitch_audio_clips_with_duration = stitch
        sfx_cls.return_value.get_clip.side_effect = lambda cue: AudioSegment.silent(duration=200)
        yield SimpleNamespace(settings=settings, sfx_cls=sfx_cls, captured=captured,
                              get_tts=get_tts, get_grouper=get_grouper)


def _post():
    files = [("images", ("p.png", io.BytesIO(_png_bytes(120, 300)), "image/png"))]
    return TestClient(app).post("/process/chapter", data={"chapter_id": "c1"}, files=files)


@pytest.mark.integration
class TestRouterSfx:
    def test_disabled_never_constructs_service_and_output_unchanged(self, router_env):
        resp = _post()
        assert resp.status_code == 200
        assert resp.content == b"final-mp3"
        router_env.sfx_cls.assert_not_called()
        results = router_env.captured["results"]
        assert [r.text for r in results] == ["Hello there", "Good bye"]
        assert not any(r.optional for r in results)

    @pytest.mark.parametrize("sfx_enabled", [False, True])
    @pytest.mark.parametrize("setting, expected", [(10, 10), (3, 3), (0, 1)])
    def test_tts_gets_shared_limiter_sized_to_setting(self, router_env, sfx_enabled, setting, expected):
        router_env.settings.SFX_ENABLED = sfx_enabled
        router_env.settings.ELEVENLABS_MAX_PARALLEL_REQUESTS = setting
        assert _post().status_code == 200
        kwargs = router_env.captured["tts_kwargs"]
        assert "max_parallel" not in kwargs
        assert isinstance(kwargs["limiter"], asyncio.Semaphore)
        assert kwargs["limiter"]._value == expected

    def test_enabled_places_clip_between_neighbours(self, router_env):
        router_env.settings.SFX_ENABLED = True
        resp = _post()
        assert resp.status_code == 200
        results = router_env.captured["results"]
        assert [r.optional for r in results] == [False, False]
        assert [r.text for r in results] == ["Hello there", "Good bye"]
        assert [r.reading_order for r in results] == [1, 2]
        assert results[0].overlays == ()
        assert len(results[1].overlays) == 1
        assert results[1].overlays[0][1] == "normal"
        router_env.sfx_cls.assert_called_once()

    def test_cap_enforced(self, router_env):
        router_env.settings.SFX_ENABLED = True
        # two distinct cues: BANG and KNOCK
        bubbles = _bubbles()
        bubbles[2] = TextBubble(text="KNOCK !", bounding_box=_bb(400, 420), reading_order=3, panel_id=0)
        with patch.object(proc, "get_text_grouper") as g:
            g.return_value.group_into_bubbles.return_value = bubbles
            router_env.settings.SFX_MAX_CLIPS_PER_CHAPTER = 1
            # classifier treats KNOCK as dialogue unless told; widen it
            def split(bs, w, h, image=None):
                return ([b for b in bs if "BANG" not in b.text and "KNOCK" not in b.text],
                        [b for b in bs if "BANG" in b.text or "KNOCK" in b.text])
            with patch.object(proc, "get_text_box_classifier",
                              new=lambda: SimpleNamespace(collect_ml_data=False,
                                                          ml_data_collector=SimpleNamespace(output_dir="u"),
                                                          split_text_bubbles=split)):
                resp = _post()
        assert resp.status_code == 200
        results = router_env.captured["results"]
        assert sum(len(r.overlays) + r.optional for r in results) == 1
        assert router_env.sfx_cls.return_value.get_clip.call_count == 1

    def test_cap_zero_skips_service(self, router_env):
        router_env.settings.SFX_ENABLED = True
        router_env.settings.SFX_MAX_CLIPS_PER_CHAPTER = 0
        assert _post().status_code == 200
        router_env.sfx_cls.assert_not_called()

    def test_sfx_service_failure_still_200(self, router_env):
        router_env.settings.SFX_ENABLED = True
        router_env.sfx_cls.return_value.get_clip.side_effect = RuntimeError("boom")
        resp = _post()
        assert resp.status_code == 200
        assert not any(r.optional for r in router_env.captured["results"])

    def test_sfx_constructor_failure_still_200(self, router_env):
        router_env.settings.SFX_ENABLED = True
        router_env.sfx_cls.side_effect = RuntimeError("no key")
        resp = _post()
        assert resp.status_code == 200

    def test_sfx_task_cancelled_when_tts_returns_nothing(self, router_env):
        router_env.settings.SFX_ENABLED = True
        state = {}

        async def no_audio(texts, voice_id=None, **kwargs):
            await asyncio.sleep(0)
            return []

        async def slow_fetch(service, cues, limiter=None):
            state["started"] = True
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                state["cancelled"] = True
                raise

        router_env.get_tts.return_value.generate_speech_batch = no_audio
        with patch.object(proc, "_fetch_sfx_clips", new=slow_fetch):
            resp = _post()
        assert resp.status_code == 500
        assert state.get("cancelled") is True


@pytest.mark.integration
class TestRouterEdgeSfx:
    def _setup(self, router_env):
        bubbles = [TextBubble(text="DING HELLO", bounding_box=_bb(10), reading_order=1, panel_id=0)]
        router_env.get_tts  # fixture handle
        return bubbles

    def test_enabled_strips_edge_sfx_and_overlays(self, router_env):
        router_env.settings.SFX_ENABLED = True
        bubbles = self._setup(router_env)
        with patch.object(proc, "get_text_grouper") as g:
            g.return_value.group_into_bubbles.return_value = bubbles
            resp = _post()
        assert resp.status_code == 200
        results = router_env.captured["results"]
        assert [r.text for r in results] == ["HELLO"]
        assert len(results[0].overlays) == 1
        router_env.sfx_cls.return_value.get_clip.assert_called_once()
        assert router_env.sfx_cls.return_value.get_clip.call_args[0][0].word == "DING"

    def test_disabled_text_untouched(self, router_env):
        bubbles = self._setup(router_env)
        with patch.object(proc, "get_text_grouper") as g:
            g.return_value.group_into_bubbles.return_value = bubbles
            resp = _post()
        assert resp.status_code == 200
        results = router_env.captured["results"]
        assert [r.text for r in results] == ["DING HELLO"]
        assert results[0].overlays == ()
        router_env.sfx_cls.assert_not_called()


# ------------------------------------------------------------ shared limiter

def _tts_service():
    from backend.services.tts import ElevenLabsTTSService
    return ElevenLabsTTSService(api_key="k", voice_id="v")


def _track_tts(monkeypatch, state, hold=0.03):
    import threading, time
    from backend.services import tts as tts_module
    lock = threading.Lock()

    def slow_generate(*args, **kwargs):
        with lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
            state["total_peak"] = max(state["total_peak"], state["active"] + state["sfx_active"])
        time.sleep(hold)
        with lock:
            state["active"] -= 1
        return b"audio"
    monkeypatch.setattr(tts_module, "generate", slow_generate)
    return lock


def _new_state():
    return {"active": 0, "peak": 0, "sfx_active": 0, "total_peak": 0}


@pytest.mark.asyncio
async def test_shared_limiter_tts_uses_freed_slots(monkeypatch):
    state = _new_state()
    _track_tts(monkeypatch, state)
    limiter = asyncio.Semaphore(3)
    cue = _cue(0, 1)
    service = SimpleNamespace(get_clip=lambda c: None)
    assert await _fetch_sfx_clips(service, [cue], limiter) == []  # SFX done instantly

    results = await _tts_service().generate_speech_batch(
        [f"l{i}" for i in range(9)], limiter=limiter, max_parallel=3
    )
    assert len(results) == 9
    assert state["peak"] == 3


@pytest.mark.asyncio
async def test_shared_limiter_never_exceeds_cap(monkeypatch):
    import threading, time
    state = _new_state()
    lock = _track_tts(monkeypatch, state)
    limiter = asyncio.Semaphore(3)

    def get_clip(cue):
        with lock:
            state["sfx_active"] += 1
            state["total_peak"] = max(state["total_peak"], state["active"] + state["sfx_active"])
        time.sleep(0.03)
        with lock:
            state["sfx_active"] -= 1
        return None

    cues = [_cue(i, i + 1) for i in range(6)]
    sfx = asyncio.create_task(_fetch_sfx_clips(SimpleNamespace(get_clip=get_clip), cues, limiter))
    results = await _tts_service().generate_speech_batch(
        [f"l{i}" for i in range(9)], limiter=limiter, max_parallel=3
    )
    await sfx
    assert len(results) == 9
    assert 0 < state["total_peak"] <= 3


@pytest.mark.integration
class TestRouterLlmPromptSfx:
    def _run(self, router_env, parts_by_idx, n_sfx):
        from backend.services import llm_background, llm_dialogue_check
        words = [f"QZX{chr(65 + i) * 3}" for i in range(n_sfx)]
        bubbles = [TextBubble(text=w, bounding_box=_bb(10 + 40 * i), reading_order=1 + i, panel_id=0)
                   for i, w in enumerate(words)]
        bubbles.append(TextBubble(text="Hello there", bounding_box=_bb(900), reading_order=99, panel_id=0))

        def split(bs, w, h, image=None, return_probs=False):
            d, bg = [bs[-1]], list(bs[:-1])
            return (d, bg, [0.1] * len(bg) + [0.9]) if return_probs else (d, bg)

        s = router_env.settings
        s.LLM_MAX_CALLS_PER_REQUEST = 5
        s.LLM_MAX_ITEMS_PER_CALL = 0  # no crops
        s.LLM_TIMEOUT_SECONDS = 5
        s.SFX_ENABLED = True
        s.SFX_MAX_PROMPT_SFX_PER_CHAPTER = 6
        s.AMBIENCE_ENABLED = False
        sorted_parts = {f"0:{i}": [parts_by_idx(w)] for i, w in enumerate(words)}
        cls = SimpleNamespace(collect_ml_data=False, ml_data_collector=SimpleNamespace(output_dir="u"),
                              split_text_bubbles=split)
        with patch.object(proc, "get_text_grouper") as g, \
                patch.object(proc, "get_text_box_classifier", new=lambda: cls), \
                patch.object(proc, "llm_available", return_value=True), \
                patch.object(llm_dialogue_check, "check_and_clean", return_value=({}, {})), \
                patch.object(llm_background, "sort_background", return_value=sorted_parts):
            g.return_value.group_into_bubbles.return_value = bubbles
            resp = _post()
        return resp, words

    def test_prompt_cue_sanitized_fetched_and_placed(self, router_env):
        from backend.services.llm_background import Part
        resp, words = self._run(
            router_env,
            lambda w: Part(text=w, kind="sfx", sound_prompt="Birds chirping!!", intensity="soft",
                           placement="under"),
            1)
        assert resp.status_code == 200
        get_clip = router_env.sfx_cls.return_value.get_clip
        cue = get_clip.call_args[0][0]
        assert cue.prompt == "birds chirping" and cue.key.startswith("p_")
        results = router_env.captured["results"]
        ovs = [o for r in results for o in r.overlays]
        assert len(ovs) == 1 and ovs[0].placement == "under"

    def test_seven_prompt_parts_capped_at_six(self, router_env):
        from backend.services.llm_background import Part
        resp, words = self._run(
            router_env,
            lambda w: Part(text=w, kind="sfx", sound_prompt=f"sound {w.lower()}", intensity="normal",
                           placement="after"),
            7)
        assert resp.status_code == 200
        cues = [c.args[0] for c in router_env.sfx_cls.return_value.get_clip.call_args_list]
        assert len(cues) == 6
        assert sorted(c.word for c in cues) == sorted(words[:6])  # fetched concurrently: order varies


@pytest.mark.asyncio
async def test_sfx_leaves_a_slot_for_tts(monkeypatch):
    import time
    monkeypatch.setattr(proc.settings, "ELEVENLABS_MAX_PARALLEL_REQUESTS", 2)
    state = _new_state()
    lock = _track_tts(monkeypatch, state)
    limiter = asyncio.Semaphore(2)
    sfx_peak = {"now": 0, "peak": 0}

    def get_clip(cue):
        with lock:
            sfx_peak["now"] += 1
            sfx_peak["peak"] = max(sfx_peak["peak"], sfx_peak["now"])
        time.sleep(0.05)
        with lock:
            sfx_peak["now"] -= 1
        return None

    cues = [_cue(i, i + 1) for i in range(4)]
    sfx = asyncio.create_task(_fetch_sfx_clips(SimpleNamespace(get_clip=get_clip), cues, limiter))
    results = await _tts_service().generate_speech_batch(
        ["a", "b", "c"], limiter=limiter, max_parallel=2
    )
    await sfx
    assert len(results) == 3
    assert sfx_peak["peak"] == 1


@pytest.mark.integration
class TestRouterVocalTags:
    def _run(self, router_env, texts, tags_on=True):
        bubbles = [TextBubble(text=t, bounding_box=_bb(top), reading_order=i + 1, panel_id=0)
                   for i, (t, top) in enumerate(texts)]
        router_env.settings.TTS_AUDIO_TAGS = tags_on
        router_env.settings.SFX_ENABLED = True
        router_env.settings.IMPACT_VOICE_MAX_PER_CHAPTER = 5
        voc = ("SIGH", "YAWN")

        def split(bs, w, h, image=None):
            return ([b for b in bs if not any(v in b.text for v in voc)],
                    [b for b in bs if any(v in b.text for v in voc)])
        classifier = SimpleNamespace(collect_ml_data=False,
                                     ml_data_collector=SimpleNamespace(output_dir="unused"),
                                     split_text_bubbles=split)
        with patch.object(proc, "get_text_box_classifier", new=lambda: classifier):
            router_env.get_grouper.return_value.group_into_bubbles.return_value = bubbles
            assert _post().status_code == 200
        return [r.text for r in router_env.captured["results"]], router_env.sfx_cls

    @pytest.mark.parametrize("sigh,expected", [("SIGH", "[sighs] SIGH"), ("SIGH SIGH...", "[sighs] SIGH"), ("YAWN", "[exhales] YAWN")])
    def test_lone_vocal_is_tag_only_in_reading_position(self, router_env, sigh, expected):
        texts, sfx_cls = self._run(router_env, [("Hello there", 10), (sigh, 700), ("Good bye", 1500)])
        assert texts == ["Hello there", expected, "Good bye"]
        sfx_cls.return_value.get_clip.assert_not_called()

    def test_tags_off_is_silent(self, router_env):
        texts, sfx_cls = self._run(router_env, [("Hello there", 10), ("SIGH", 700), ("Good bye", 1500)], tags_on=False)
        assert texts == ["Hello there", "Good bye"]
        sfx_cls.return_value.get_clip.assert_not_called()
