"""AmbienceLibrary: local bed files only, hostile files rejected (no network)."""

import io
import random

import pytest
import requests
from pydub import AudioSegment

from backend.services import ambience
from backend.services.ambience import AmbienceLibrary

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def mp3_bytes():
    buf = io.BytesIO()
    AudioSegment.silent(duration=300).export(buf, format="mp3")
    return buf.getvalue()


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network used")

    monkeypatch.setattr(requests, "post", boom)
    monkeypatch.setattr(requests, "get", boom)


def test_loads_matching_file(tmp_path, mp3_bytes):
    (tmp_path / "rain_1.mp3").write_bytes(mp3_bytes)
    seg = AmbienceLibrary(tmp_path).get("rain")
    assert seg is not None and len(seg) > 0


def test_unknown_bed_and_none(tmp_path, mp3_bytes):
    (tmp_path / "lava_1.mp3").write_bytes(mp3_bytes)
    lib = AmbienceLibrary(tmp_path)
    assert lib.get("lava") is None
    assert lib.get(None) is None
    assert lib.get("../rain") is None


def test_missing_directory_none(tmp_path):
    assert AmbienceLibrary(tmp_path / "nope").get("rain") is None


@pytest.mark.parametrize("name", ["rain.mp3", "rain_x.mp3", "rain_1.wav", "xrain_1.mp3", "rain_1.mp3.bak", "rain_1_2.mp3", "RAIN_1.mp3", "night_1.mp3"])
def test_non_matching_names_ignored(tmp_path, mp3_bytes, name):
    (tmp_path / name).write_bytes(mp3_bytes)
    assert AmbienceLibrary(tmp_path).get("rain") is None


def test_subdirectory_with_matching_name_ignored(tmp_path):
    (tmp_path / "rain_1.mp3").mkdir()
    assert AmbienceLibrary(tmp_path).get("rain") is None


def test_non_mp3_content_rejected(tmp_path):
    (tmp_path / "rain_1.mp3").write_bytes(b"RIFF....WAVEfmt " + b"\x00" * 100)
    assert AmbienceLibrary(tmp_path).get("rain") is None


def test_corrupt_mp3_returns_none(tmp_path):
    (tmp_path / "rain_1.mp3").write_bytes(b"ID3" + b"\x00" * 50)
    assert AmbienceLibrary(tmp_path).get("rain") is None


def test_oversized_rejected(tmp_path, mp3_bytes, monkeypatch):
    monkeypatch.setattr(ambience, "MAX_AMBIENCE_BYTES", len(mp3_bytes) - 1)
    (tmp_path / "rain_1.mp3").write_bytes(mp3_bytes)
    assert AmbienceLibrary(tmp_path).get("rain") is None


def test_seeded_rng_picks_among_variants(tmp_path, mp3_bytes):
    for n in (1, 2, 3):
        (tmp_path / f"rain_{n}.mp3").write_bytes(mp3_bytes)
    picked = []
    lib = AmbienceLibrary(tmp_path, random.Random(0))
    orig = lib.rng.choice
    lib.rng.choice = lambda files: picked.append(orig(files).name) or orig(files[:1])
    for _ in range(12):
        lib.get("rain")
    assert set(picked) <= {"rain_1.mp3", "rain_2.mp3", "rain_3.mp3"} and len(set(picked)) > 1


def test_seeded_rng_deterministic(tmp_path, mp3_bytes):
    for n in (1, 2, 3):
        (tmp_path / f"rain_{n}.mp3").write_bytes(mp3_bytes)
    a = AmbienceLibrary(tmp_path, random.Random(5))
    b = AmbienceLibrary(tmp_path, random.Random(5))
    assert [a.rng.choice(a._candidates("rain")).name for _ in range(5)] == [b.rng.choice(b._candidates("rain")).name for _ in range(5)]


def test_no_requests_used(tmp_path, mp3_bytes):
    (tmp_path / "wind_2.mp3").write_bytes(mp3_bytes)
    assert AmbienceLibrary(tmp_path).get("wind") is not None
    assert not hasattr(ambience, "requests")
