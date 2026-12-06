"""Ambience wiring in the chapter router, plus config bounds. No network."""

import io
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from pydub.generators import Sine

from backend.config import Settings
from backend.main import app
from backend.routers import process as proc
from backend.services import OCRResult, TextBubble, TTSResult
from backend.tests.test_process_endpoint import _apply_real_limits, _png_bytes
from backend.tests.test_sfx_pipeline import _bb


def _mp3_bytes(ms=500):
    buf = io.BytesIO()
    Sine(300).to_audio_segment(duration=ms).apply_gain(-10).export(buf, format="mp3")
    return buf.getvalue()


def _bubbles():
    return [
        TextBubble(text="Hello there", bounding_box=_bb(10), reading_order=1, panel_id=0),
        TextBubble(text="RAIN", bounding_box=_bb(100), reading_order=2, panel_id=0),
        TextBubble(text="STORM", bounding_box=_bb(150), reading_order=3, panel_id=0),
        TextBubble(text="Good bye", bounding_box=_bb(200), reading_order=4, panel_id=0),
    ]


def _classifier():
    weather = ("RAIN", "STORM")

    def split(bubbles, w, h, image=None):
        return ([b for b in bubbles if b.text not in weather],
                [b for b in bubbles if b.text in weather])
    return SimpleNamespace(collect_ml_data=False,
                           ml_data_collector=SimpleNamespace(output_dir="unused"),
                           split_text_bubbles=split)


@pytest.fixture
def env(tmp_path):
    ocr = [[OCRResult(text="x", bounding_box=_bb(10), confidence=0.9)]]
    cap = {"calls": []}

    async def tts(texts, voice_id=None, **kwargs):
        return [TTSResult(text=t, audio_bytes=b"S", reading_order=i + 1, voice_id="v")
                for i, t in enumerate(texts)]

    def stitch(results, output_format="mp3", **kw):
        cap["calls"].append(kw)
        return b"final-mp3", 1000

    with patch.object(proc, "settings") as settings, \
            patch.object(proc, "get_ocr_service") as get_ocr, \
            patch.object(proc, "get_text_grouper") as get_grouper, \
            patch.object(proc, "get_tts_service") as get_tts, \
            patch.object(proc, "get_audio_stitcher") as get_stitcher, \
            patch.object(proc, "get_text_box_classifier", new=_classifier), \
            patch.object(proc, "AmbienceLibrary", wraps=proc.AmbienceLibrary) as lib_cls:
        settings.GOOGLE_VISION_CONFIGURED = True
        settings.ELEVENLABS_CONFIGURED = True
        settings.AUDIO_SAMPLE_RATE = 44100
        settings.DEBUG = False
        _apply_real_limits(settings)
        settings.SFX_ENABLED = False
        settings.AMBIENCE_ENABLED = False
        settings.AMBIENCE_LIBRARY_DIR = str(tmp_path)
        get_ocr.return_value.detect_text_batch = Mock(return_value=ocr)
        get_grouper.return_value.group_into_bubbles.return_value = _bubbles()
        get_tts.return_value.generate_speech_batch = tts
        stitcher = get_stitcher.return_value
        stitcher.stitch_audio_clips_with_duration = Mock(side_effect=stitch)
        yield SimpleNamespace(settings=settings, cap=cap, lib_cls=lib_cls, stitch=stitcher.stitch_audio_clips_with_duration,
                              dir=tmp_path)


def _post():
    files = [("images", ("p.png", io.BytesIO(_png_bytes(120, 300)), "image/png"))]
    return TestClient(app).post("/process/chapter", data={"chapter_id": "c1"}, files=files)


@pytest.mark.integration
class TestRouterAmbience:
    def test_flag_off_no_kwarg_no_library(self, env):
        assert _post().status_code == 200
        assert env.cap["calls"] == [{}]
        env.lib_cls.assert_not_called()

    def test_flag_on_empty_library_plain_stitch(self, env):
        env.settings.AMBIENCE_ENABLED = True
        assert _post().status_code == 200
        assert env.cap["calls"] == [{}]

    def test_flag_on_with_rain_bed(self, env):
        env.settings.AMBIENCE_ENABLED = True
        (env.dir / "rain_1.mp3").write_bytes(_mp3_bytes())
        resp = _post()
        assert resp.status_code == 200
        amb = env.cap["calls"][0]["ambience"]
        assert len(amb) == 1
        first, last, audio = amb[0]
        assert (first, last) == (1, 2)  # both dialogue lines of the panel
        assert len(audio) > 0

    def test_build_exception_plain_stitch(self, env):
        env.settings.AMBIENCE_ENABLED = True
        with patch.object(proc, "segment", side_effect=RuntimeError("boom")):
            resp = _post()
        assert resp.status_code == 200
        assert env.cap["calls"] == [{}]

    def test_stitch_with_ambience_failure_retried_without(self, env):
        env.settings.AMBIENCE_ENABLED = True
        (env.dir / "rain_1.mp3").write_bytes(_mp3_bytes())
        calls = []

        def stitch(results, output_format="mp3", **kw):
            calls.append(kw)
            if kw:
                raise RuntimeError("mix failed")
            return b"plain", 900

        env.stitch.side_effect = stitch
        resp = _post()
        assert resp.status_code == 200 and resp.content == b"plain"
        assert len(calls) == 2 and "ambience" in calls[0] and calls[1] == {}

    def test_stitch_failure_without_ambience_is_500(self, env):
        env.stitch.side_effect = RuntimeError("bad")
        assert _post().status_code == 500


@pytest.mark.unit
class TestBuildAmbience:
    def test_signal_count_mismatch_returns_empty(self):
        with patch.object(proc, "segment") as seg:
            assert proc._build_ambience([], {}, [(0, 0)], [], 2) == []
        seg.assert_not_called()

    def test_add_signals_failure_leaves_gap(self):
        signals = []
        proc._add_ambience_signals(signals, 0, b"not an image", [], [])
        assert signals == []


@pytest.mark.unit
class TestAmbienceConfig:
    def test_defaults(self):
        s = Settings()
        assert s.AMBIENCE_ENABLED is False
        assert s.AMBIENCE_OFFSET_DB == -22.0 and s.AMBIENCE_DUCK_DB == 4.0

    @pytest.mark.parametrize("field,value", [
        ("AMBIENCE_OFFSET_DB", -41), ("AMBIENCE_OFFSET_DB", -9),
        ("AMBIENCE_DUCK_DB", -1), ("AMBIENCE_DUCK_DB", 13),
    ])
    def test_out_of_range_rejected(self, field, value):
        with pytest.raises(ValidationError):
            Settings(**{field: value})

    @pytest.mark.parametrize("field,value", [
        ("AMBIENCE_OFFSET_DB", -40), ("AMBIENCE_OFFSET_DB", -10),
        ("AMBIENCE_DUCK_DB", 0), ("AMBIENCE_DUCK_DB", 12),
    ])
    def test_bounds_accepted(self, field, value):
        assert getattr(Settings(**{field: value}), field) == value
