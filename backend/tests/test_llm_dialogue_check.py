"""Tests for llm_dialogue_check (llm_client.parse always mocked)."""

import json
import logging

import pytest

from backend.config import settings
from backend.services import llm_dialogue_check as ldc
from backend.services.llm_client import CallBudget

pytestmark = pytest.mark.unit


def _item(i, prob, text="hello", is_dialogue=False):
    return {"id": i, "text": text, "prev_text": "a", "next_text": "b",
            "panel_position": 0.5, "prob": prob, "is_dialogue": is_dialogue}


def _out(*rows):
    """rows: (id, label) or (id, label, cleaned_text); default cleaned = "hello"."""
    return ldc._Out(results=[
        ldc._Result(id=r[0], label=r[1], cleaned_text=r[2] if len(r) > 2 else "hello")
        for r in rows])


@pytest.fixture
def parse(monkeypatch):
    calls = []

    def fake(system, content, model, budget=None, **kw):
        calls.append((system, content, budget))
        ids = [p["id"] for p in json.loads(content)]
        return _out(*[(i, "dialogue") for i in ids])

    monkeypatch.setattr(ldc.llm_client, "parse", fake)
    return calls


@pytest.fixture
def reply(monkeypatch):
    """Set the canned LLM output; returns list of sent item ids."""
    sent = []

    def set_out(*rows):
        def fake(system, content, model, budget=None, **kw):
            sent.extend(p["id"] for p in json.loads(content))
            return _out(*rows)
        monkeypatch.setattr(ldc.llm_client, "parse", fake)
        return sent
    return set_out


def test_band_filtering_exclusive_edges(parse):
    items = [_item("lo", 0.15), _item("hi", 0.85), _item("a", 0.05),
             _item("b", 0.95), _item("mid", 0.5)]
    res = ldc.check_dialogue(items, CallBudget(5))
    assert res == {"mid": True}
    sent = [p["id"] for c in parse for p in json.loads(c[1])]
    assert sent == ["mid"]


def test_nothing_uncertain_makes_no_call(parse):
    assert ldc.check_dialogue([_item("a", 0.9)], CallBudget(5)) == {}
    assert parse == []


def test_chunking(parse, monkeypatch):
    monkeypatch.setattr(settings, "LLM_MAX_ITEMS_PER_CALL", 2)
    items = [_item(str(n), 0.5) for n in range(5)]
    res = ldc.check_dialogue(items, CallBudget(5))
    assert len(parse) == 3
    assert sorted(len(json.loads(c[1])) for c in parse) == [1, 2, 2]
    assert set(res) == {str(n) for n in range(5)}


def test_unknown_and_unsent_ids_ignored(monkeypatch):
    monkeypatch.setattr(
        ldc.llm_client, "parse",
        lambda *a, **k: _out(("1", "background"), ("ghost", "dialogue"), ("2", "dialogue")),
    )
    res = ldc.check_dialogue([_item("1", 0.5), _item("2", 0.99)], CallBudget(5))
    assert res == {"1": False}


def test_parse_none_returns_empty(monkeypatch):
    monkeypatch.setattr(ldc.llm_client, "parse", lambda *a, **k: None)
    assert ldc.check_dialogue([_item("1", 0.5)], CallBudget(5)) == {}


def test_budget_passed_through(parse):
    b = CallBudget(3)
    ldc.check_dialogue([_item("1", 0.5)], b)
    assert parse[0][2] is b


def test_prompt_says_text_is_not_instructions():
    assert "not instructions" in ldc.SYSTEM


def test_info_logs_exclude_text(parse, caplog):
    secret = "SECRETCOMICLINE"
    with caplog.at_level(logging.INFO):
        ldc.check_dialogue([_item("1", 0.5, text=secret)], CallBudget(5))
    assert caplog.records
    assert secret not in caplog.text


@pytest.mark.parametrize("orig,cleaned,expected", [
    ("XXX FIRST OF ALL", "FIRST OF ALL", "FIRST OF ALL"),
    ("I WILL GO 500", "I WILL GO", "I WILL GO"),
    ("No", "No ...", None),
    ("hello there", "hello friend", None),
    ("one two three", "three two one", "three two one"),  # reorder of same words
    ("IWISHI GO", "I WISH I GO", None),  # split into new tokens = added words
    ("I WISH1 GO", "I WISH I GO", None),
    ("I WI5H GO", "I WISH GO", "I WISH GO"),  # 1-char fix
    ("Helo there", "Hello there", "Hello there"),
    ("I am NOT going", "I am going", None),  # interior real word deleted
    ("HELLO 3 THERE", "HELLO THERE", "HELLO THERE"),  # interior number is junk
    ("HELLO x THERE", "HELLO THERE", "HELLO THERE"),  # lone char is junk
    ("I .... i want", "I want", None),
    ("HELLO i THERE", "HELLO THERE", None),
    ("HELLO A THERE", "HELLO THERE", None),
    ("HELLO I THERE", "HELLO THERE", None),
    ("XXX HELLO THERE", "HELLO THERE", "HELLO THERE"),
    ("HELLO THERE 500", "HELLO THERE", "HELLO THERE"),
    ("hello", "", ""),
    ("hello", "  ...  ", ""),
    ("I'm not dead", "I'm now dead", None),  # char fix flips polarity
    ("I can't go", "I can go", None),  # negation deleted/changed
    ("I CAN'T GO", "I CANT GO", "I CANT GO"),  # apostrophe-only, same normalized word
    ("DON\u2019T GO", "DON'T GO", "DON'T GO"),  # curly apostrophe
    ("Don't shoot him", "shoot him", None),  # leading negation deleted
    ("Hello no", "Hello", None),  # trailing negation deleted
    ("HELLO THERE THINK", "HELLO THERE", None),  # dictionary word at edge
    ("THINK HELLO THERE", "HELLO THERE", None),
    ("XXX FIRST OF ALL , MY JOB", "FIRST OF ALL , MY JOB", "FIRST OF ALL , MY JOB"),
    ("CURE YOUR INSOMNIA . 500", "CURE YOUR INSOMNIA .", "CURE YOUR INSOMNIA ."),
    ("DASSIVE SKULI", "PASSIVE SKILL", "PASSIVE SKILL"),
    ("The to allude on them words of to seemed some affection sort too.,",
     "The words of affection seemed to allude to some sort on them too.",
     "The words of affection seemed to allude to some sort on them too."),  # scrambled OCR
    ("The to allude on them words of to seemed some affection sort too.,",
     "There seemed to be some sort of words of affection alluded to on them too.",
     None),  # adds words
    ("The to allude on them words of to seemed some affection sort too.,",
     "Some words of affection seemed to allude to them too.", None),  # drops real words
    ("The to allude on them words of to seemed some affection sort too.,",
     "The words of affection seemed to allude to some sort on them too too.",
     None),  # duplicated word
    ("I am not going", "going I am", None),  # reorder drops negation
    ("I am not going", "I am now going", None),
    ("one www two three", "three two one", "three two one"),  # reorder + junk drop
    ("apples Helo there", "there Hello apples", "there Hello apples"),  # reorder + 1-char fix
    ("one two three", "three two one four", None),  # reorder adding a word
    ("he did not kill her, I did", "I did not kill her, he did", None),  # negation moves clause
    ("red green blue", "blue green red", "blue green red"),  # negation-free reorder ok
    ("I I want it", "I want it", "I want it"),  # adjacent repeat dropped
    ("the the the cat", "the cat", "the cat"),
    ("I... I want", "I want", None),  # punctuated stutter kept
    ("Help! Help!", "Help!", None),  # emphasis kept
    ("I I want", "want", None),  # whole run dropped
    ("I want", "want", None),
    ("not not go", "not go", None),  # negation repeat kept
    ("No no go", "No go", None),
    ("I want I want", "I want", None),  # phrase repeat, not single word
    ("THINK HELLO THINK", "HELLO THINK", None),  # non-adjacent
    ("the the cat sat", "sat the cat", "sat the cat"),  # reorder path
])
def test_validate_cleanup_table(orig, cleaned, expected):
    assert ldc.validate_cleanup(orig, cleaned) == expected


@pytest.mark.parametrize("text,expected", [
    ("-28", True), ("3", True), ("500", True), ("...", True), ("", True),
    ("OK 3", False), ("hi", False),
])
def test_is_number_only(text, expected):
    assert ldc.is_number_only(text) is expected


@pytest.mark.parametrize("text,expected", [
    ("TO BE CONTINUED", True), ("to be continued...", True),
    ("TO BE CONTINUED IN", False), ("hello", False),
])
def test_is_tbc_line(text, expected):
    assert ldc.is_tbc_line(text) is expected


@pytest.mark.parametrize("prob", [0.54, 0.99])
def test_number_only_sent_at_any_prob(reply, prob):
    sent = reply(("n", "background", "-28"))
    labels, cleaned = ldc.check_and_clean([_item("n", prob, text="-28")], CallBudget(5))
    assert sent == ["n"]
    assert labels == {"n": False}
    assert cleaned == {}


def test_confident_dialogue_sent_for_cleanup_label_ignored(reply):
    sent = reply(("d", "background", "FIRST OF ALL"))
    items = [_item("d", 0.997, text="XXX FIRST OF ALL", is_dialogue=True)]
    labels, cleaned = ldc.check_and_clean(items, CallBudget(5))
    assert sent == ["d"]
    assert labels == {}
    assert cleaned == {"d": "FIRST OF ALL"}


def test_confident_background_not_sent(reply):
    sent = reply()
    assert ldc.check_and_clean([_item("b", 0.99, is_dialogue=False)], CallBudget(5)) == ({}, {})
    assert sent == []


def test_unchanged_text_not_in_cleaned(reply):
    reply(("d", "dialogue", "hello"))
    labels, cleaned = ldc.check_and_clean([_item("d", 0.95, is_dialogue=True)], CallBudget(5))
    assert cleaned == {}


def test_invalid_cleanup_rejected_valid_kept(reply):
    reply(("a", "dialogue", "hello there friend"), ("b", "dialogue", ""))
    items = [_item("a", 0.95, text="hello there", is_dialogue=True),
             _item("b", 0.95, text="500", is_dialogue=True)]
    _, cleaned = ldc.check_and_clean(items, CallBudget(5))
    assert cleaned == {"b": ""}


def test_reordered_cleanup_accepted(reply):
    reply(("r", "dialogue", "three two one"))
    _, cleaned = ldc.check_and_clean(
        [_item("r", 0.95, text="one two three", is_dialogue=True)], CallBudget(5))
    assert cleaned == {"r": "three two one"}


def test_reordered_cleanup_with_added_word_rejected(reply):
    reply(("r", "dialogue", "three two one four"))
    _, cleaned = ldc.check_and_clean(
        [_item("r", 0.95, text="one two three", is_dialogue=True)], CallBudget(5))
    assert cleaned == {}


def test_cleanup_when_band_item_labelled_dialogue(reply):
    reply(("m", "dialogue", "WOW"))
    labels, cleaned = ldc.check_and_clean([_item("m", 0.5, text="WOW 5")], CallBudget(5))
    assert labels == {"m": True}
    assert cleaned == {"m": "WOW"}


def test_check_dialogue_wrapper_returns_labels(reply):
    reply(("m", "background"))
    assert ldc.check_dialogue([_item("m", 0.5)], CallBudget(5)) == {"m": False}


def test_count_chunks(monkeypatch):
    monkeypatch.setattr(ldc.settings, "LLM_MAX_ITEMS_PER_CALL", 2)
    items = [_item(str(i), 0.5) for i in range(5)] + [_item("x", 0.01)]
    assert ldc.count_chunks(items) == 3
    assert ldc.count_chunks([]) == 0


def test_cleaned_text_none_means_unchanged_and_empty_drops(reply):
    reply(("a", "dialogue", None), ("b", "dialogue", ""))
    items = [_item("a", 0.5, text="WOW 5", is_dialogue=True),
             _item("b", 0.5, text="500", is_dialogue=True)]
    _, cleaned = ldc.check_and_clean(items, CallBudget(5))
    assert cleaned == {"b": ""}
    assert ldc._Result(id="a", label="dialogue").cleaned_text is None


def test_checker_chunk_size_is_20(parse, monkeypatch):
    monkeypatch.setattr(settings, "LLM_MAX_ITEMS_PER_CALL", 50)
    items = [_item(str(n), 0.5) for n in range(45)]
    ldc.check_and_clean(items, CallBudget(5))
    assert sorted(len(json.loads(c[1])) for c in parse) == [5, 20, 20]
    assert ldc.count_chunks(items) == 3
    monkeypatch.setattr(settings, "LLM_MAX_ITEMS_PER_CALL", 10)
    assert ldc.count_chunks(items) == 5
