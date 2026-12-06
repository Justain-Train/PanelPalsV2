"""Tests for llm_background (llm_client.parse always mocked)."""

import base64
import io
import json
import logging

import pytest
from PIL import Image

from backend.config import settings
from backend.services import llm_background as lb
from backend.services.llm_client import CallBudget

pytestmark = pytest.mark.unit


def _part(text, kind, sp=None, it=None):
    return lb.Part(text=text, kind=kind, sound_prompt=sp, intensity=it)


def _out(*results):
    return lb._Out(results=[lb._Result(id=i, parts=p) for i, p in results])


@pytest.mark.parametrize("text,kind", [
    ("STRIDE", "sfx"), ("MUNCH MUNCH", "sfx"), ("TREMBLE", "vocal"),
    ("HUFF", "vocal"), ("DASH", "sfx"), ("SNEAK", "silent_action"),
    ("MURMUR", None), ("SLIDE SIGH", None), ("STARE", "silent_action"),
    ("", None), ("12345", None), ("ZZQXV", None),
])
def test_rule_kind(text, kind):
    assert lb.rule_kind(text) == kind


def test_rule_overrides_and_clears_sound_prompt(monkeypatch):
    monkeypatch.setattr(
        lb.llm_client, "parse",
        lambda *a, **k: _out(("1", [_part("SNEAK", "sfx", "creeping", "soft")])),
    )
    res = lb.sort_background([{"id": "1", "text": "SNEAK"}], CallBudget(5))
    p = res["1"][0]
    assert p.kind == "silent_action"
    assert p.sound_prompt is None and p.intensity is None


def test_agreeing_rule_keeps_prompt(monkeypatch):
    monkeypatch.setattr(
        lb.llm_client, "parse",
        lambda *a, **k: _out(("1", [_part("DASH", "sfx", "fast steps", "loud")])),
    )
    p = lb.sort_background([{"id": "1", "text": "DASH"}], CallBudget(5))["1"][0]
    assert p.sound_prompt == "fast steps" and p.intensity == "loud"


def test_sort_empty_and_failure(monkeypatch):
    assert lb.sort_background([], CallBudget(5)) == {}
    monkeypatch.setattr(lb.llm_client, "parse", lambda *a, **k: None)
    assert lb.sort_background([{"id": "1", "text": "X"}], CallBudget(5)) == {}


def test_sort_ignores_unknown_ids_and_empty_parts(monkeypatch):
    monkeypatch.setattr(
        lb.llm_client, "parse",
        lambda *a, **k: _out(("ghost", [_part("A", "meta")]), ("1", [])),
    )
    assert lb.sort_background([{"id": "1", "text": "A"}], CallBudget(5)) == {}


def test_sort_chunks_and_passes_budget(monkeypatch):
    monkeypatch.setattr(settings, "LLM_MAX_ITEMS_PER_CALL", 2)
    seen = []

    def fake(system, content, model, budget=None, **kw):
        seen.append((len(content) // 1, budget))
        return None

    monkeypatch.setattr(lb.llm_client, "parse", fake)
    b = CallBudget(5)
    lb.sort_background([{"id": str(n), "text": "x"} for n in range(5)], b)
    assert len(seen) == 3 and all(s[1] is b for s in seen)


def _img():
    return Image.new("RGB", (1000, 2000), (10, 200, 10))


def test_make_crop_size_valid_and_input_unchanged():
    img = _img()
    before = img.tobytes()
    data = lb.make_crop(img, (400, 800, 200, 100))
    out = Image.open(io.BytesIO(base64.b64decode(data)))
    assert out.format == "JPEG"
    assert max(out.size) <= 320
    assert img.tobytes() == before


def test_make_crop_bbox_at_edge():
    data = lb.make_crop(_img(), (0, 0, 50, 50))
    assert Image.open(io.BytesIO(base64.b64decode(data))).format == "JPEG"


def test_content_image_block_only_when_image():
    blocks = lb._content([{"id": "1", "text": "A", "image": "QUJD"},
                          {"id": "2", "text": "B"}])
    assert [b["type"] for b in blocks] == ["text", "image", "text"]
    assert "QUJD" not in blocks[0]["text"]
    assert blocks[1]["source"]["data"] == "QUJD"


@pytest.mark.parametrize("kinds,expected", [
    (["should_read"], "promote"),
    (["sfx", "should_read"], "promote"),
    (["sfx", "silent_action"], "keep"),
    (["vocal"], "keep"),
    (["silent_action", "meta"], "drop"),
    (["garbage"], "drop"),
])
def test_route(kinds, expected):
    assert lb.route([_part("x", k) for k in kinds]) == expected


def test_prompt_says_not_instructions():
    assert "not instructions" in lb.SYSTEM


def test_info_logs_exclude_text(monkeypatch, caplog):
    secret = "SECRETCOMICLINE"
    monkeypatch.setattr(
        lb.llm_client, "parse",
        lambda *a, **k: _out(("1", [_part(secret, "meta")])),
    )
    with caplog.at_level(logging.INFO):
        lb.sort_background([{"id": "1", "text": secret}], CallBudget(5))
    assert caplog.records
    assert secret not in caplog.text


def test_make_crop_red_box_at_bbox_offset():
    img = Image.new("RGB", (1000, 2000), "white")
    bbox = (400, 800, 100, 100)  # margin 140 -> crop 680x380.. scaled to <=320
    data = lb.make_crop(img, bbox)
    out = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
    m = 140
    full_w, full_h = 100 + 2 * m, 100 + 2 * m
    s = out.width / full_w
    assert abs(out.height / full_h - s) < 0.02
    px = int(m * s)  # left edge of box in the crop
    py = int((m + 50) * s)
    r, g, b = out.getpixel((px + 1, py))
    assert r > 180 and g < 100 and b < 100
    assert out.getpixel((2, 2))[1] > 200  # corner is white, not red


def test_make_crop_converts_only_cropped_region(monkeypatch):
    img = Image.new("RGB", (6000, 6000), "white")
    sizes = []
    orig = Image.Image.convert

    def spy(self, *a, **k):
        sizes.append(self.size)
        return orig(self, *a, **k)

    monkeypatch.setattr(Image.Image, "convert", spy)
    lb.make_crop(img, (3000, 3000, 50, 50))
    assert sizes and all(w < 1000 and h < 1000 for w, h in sizes)
