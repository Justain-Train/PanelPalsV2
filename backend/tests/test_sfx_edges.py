"""Edge-of-bubble SFX stripping: extract_edge_sfx, strip_dialogue_sfx, _merge_sfx ordering."""

from types import SimpleNamespace

import pytest

from backend.routers.process import _merge_sfx
from backend.services import BoundingBox, TextBubble, TTSResult
from backend.services.sfx import MAX_EDGE_SFX, _OffsetBox, extract_edge_sfx, strip_dialogue_sfx


def _words(found):
    return [(w, e) for w, _, e in found]


@pytest.mark.unit
class TestExtractEdgeSfx:
    def test_leading_single(self):
        rem, found = extract_edge_sfx("DING NOTIFICATION")
        assert rem == "NOTIFICATION"
        assert _words(found) == [("DING", "leading")]

    def test_leading_keeps_numbers(self):
        rem, found = extract_edge_sfx("DING YOU EARNED 36 RP")
        assert rem == "YOU EARNED 36 RP"
        assert found[0][0] == "DING"

    def test_leading_attached_punctuation_consumed(self):
        rem, found = extract_edge_sfx("DING . CONGRATS")
        assert rem == "CONGRATS"
        assert len(found) == 1

    def test_two_leading_same_word(self):
        rem, found = extract_edge_sfx("STEP STEP WHO IS IT ?")
        assert rem == "WHO IS IT ?"
        assert _words(found) == [("STEP", "leading")] * 2

    def test_trailing_after_bang(self):
        rem, found = extract_edge_sfx("MONEY ! WHACK")
        assert rem == "MONEY !"
        assert _words(found) == [("WHACK", "trailing")]

    def test_two_trailing(self):
        rem, found = extract_edge_sfx("HI THUD WHACK")
        assert rem == "HI"
        assert _words(found) == [("THUD", "trailing"), ("WHACK", "trailing")]

    def test_trailing_with_exclamation(self):
        rem, found = extract_edge_sfx("HI BANG !")
        assert rem == "HI"
        assert _words(found) == [("BANG", "trailing")]

    @pytest.mark.parametrize("text", [
        "EVERY SLAP .",
        "IN A SINGLE PUNCH ?",
        "WHEN YOU SWING .",
        "FOR A SLAP--",
        "THE DOOR WENT BANG LAST NIGHT",
    ])
    def test_not_stripped(self, text):
        rem, found = extract_edge_sfx(text)
        assert found == []
        assert rem == text

    def test_max_edge_cap_leading(self):
        rem, found = extract_edge_sfx("BANG BANG BANG HELLO")
        assert len(found) == MAX_EDGE_SFX
        assert rem == "BANG HELLO"

    def test_max_edge_cap_trailing(self):
        rem, found = extract_edge_sfx("HELLO THUD THUD THUD")
        assert len(found) == MAX_EDGE_SFX
        assert rem == "HELLO THUD"

    def test_loud_stretched(self):
        _, found = extract_edge_sfx("DINGGG HELLO")
        assert found[0][1] == "loud"

    def test_loud_double_exclamation(self):
        _, found = extract_edge_sfx("HI BANG !!")
        assert found[0][1] == "loud"

    def test_normal_intensity(self):
        _, found = extract_edge_sfx("DING HELLO")
        assert found[0][1] == "normal"

    @pytest.mark.parametrize("text", ["SOB I MISS YOU", "I MISS YOU SIGH", "FLINCH WHAT", "OKAY FLINCH"])
    def test_emotion_and_not_sfx_words_untouched(self, text):
        rem, found = extract_edge_sfx(text)
        assert found == []
        assert rem == text

    def test_empty_and_none(self):
        assert extract_edge_sfx("") == ("", [])
        assert extract_edge_sfx(None) == ("", [])

    def test_sfx_only_text_fully_consumed(self):
        rem, found = extract_edge_sfx("DING")
        assert rem == ""
        assert len(found) == 1


def _bb(top):
    return BoundingBox([{"x": 10, "y": top}, {"x": 90, "y": top}, {"x": 90, "y": top + 10}, {"x": 10, "y": top + 10}])


def _bub(text, top=100, order=1, tags=None):
    b = TextBubble(text=text, bounding_box=_bb(top), reading_order=order, panel_id=0)
    if tags is not None:
        b.audio_tags = tags
    return b


@pytest.mark.unit
class TestStripDialogueSfx:
    def test_text_mutated_and_cues_returned(self):
        bubbles = [_bub("DING HELLO")]
        cues = strip_dialogue_sfx(bubbles, 3)
        assert bubbles[0].text == "HELLO"
        assert [(c.word, c.panel_id) for c in cues] == [("DING", 3)]

    def test_untouched_bubble_no_cues(self):
        bubbles = [_bub("JUST TALKING")]
        assert strip_dialogue_sfx(bubbles, 0) == []
        assert bubbles[0].text == "JUST TALKING"

    def test_sfx_only_bubble_removed(self):
        keep, drop = _bub("HELLO", order=1), _bub("DING", order=2)
        bubbles = [keep, drop]
        cues = strip_dialogue_sfx(bubbles, 0)
        assert bubbles == [keep]
        assert len(cues) == 1

    def test_sfx_only_bubble_with_audio_tags_kept(self):
        b = _bub("DING", tags=["[sighs]"])
        bubbles = [b]
        cues = strip_dialogue_sfx(bubbles, 0)
        assert bubbles == [b]
        assert b.text == ""
        assert len(cues) == 1

    def test_offset_box_leading_trailing(self):
        bubbles = [_bub("DING HELLO THUD", top=100)]
        base = bubbles[0].bounding_box.top
        lead, trail = strip_dialogue_sfx(bubbles, 0)
        assert lead.bbox.top == base - 0.5
        assert trail.bbox.top == base + 0.5

    def test_offset_box_passes_through_attrs(self):
        box = _bb(100)
        proxy = _OffsetBox(box, -0.5)
        assert proxy.top == box.top - 0.5
        assert proxy.bottom == box.bottom
        assert proxy.left == box.left
        with pytest.raises(AttributeError):
            proxy.no_such_attr

    def test_bubble_without_bbox_gives_none_bbox(self):
        b = SimpleNamespace(text="DING HI", bounding_box=None)
        cues = strip_dialogue_sfx([b], 0)
        assert cues[0].bbox is None
        assert b.text == "HI"

    def test_merge_order_leading_with_own_line_trailing_with_next(self):
        bubbles = [_bub("DING HELLO THUD", top=100, order=1), _bub("BYE", top=200, order=2)]
        cues = strip_dialogue_sfx(bubbles, 0)
        speech = [TTSResult(text=b.text, audio_bytes=b"s", reading_order=i + 1, voice_id="v")
                  for i, b in enumerate(bubbles)]
        positions = [(0, b.bounding_box.top) for b in bubbles]
        lead = next(c for c in cues if c.word == "DING")
        trail = next(c for c in cues if c.word == "THUD")
        out = _merge_sfx(speech, positions, [(lead, b"L"), (trail, b"T")])
        assert [(r.text, [d for d, _ in r.overlays]) for r in out] == [
            ("HELLO", [b"L"]),
            ("BYE", [b"T"]),
        ]
