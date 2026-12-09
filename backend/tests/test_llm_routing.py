"""Router LLM wiring: _apply_llm_routing and the classify section. No network."""

import io
import logging
import time
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.main import app
from backend.routers import process as proc
from backend.services import llm_background, llm_dialogue_check
from backend.services.llm_background import Part
from backend.tests.test_sfx_pipeline import router_env, _post, _bubbles  # noqa: F401


def _b(text, y=10):
    bb = SimpleNamespace(left=0, top=y, width=20, height=10, center_y=y + 5)
    return SimpleNamespace(text=text, bounding_box=bb)


def _panel(bubbles, dialogue, probs):
    return {
        "img": Image.new("RGB", (100, 100), "white"), "w": 100, "h": 100,
        "bubbles": bubbles, "dialogue": list(dialogue),
        "background": [b for b in bubbles if b not in dialogue], "probs": probs,
    }


@pytest.fixture
def llm_env():
    st = SimpleNamespace(LLM_MAX_CALLS_PER_REQUEST=5, LLM_TIMEOUT_SECONDS=1)
    with patch.object(proc, "settings", st), \
            patch.object(llm_dialogue_check, "check_and_clean", return_value=({}, {})) as chk, \
            patch.object(llm_background, "sort_background", return_value={}) as srt:
        yield SimpleNamespace(settings=st, check=chk, sort=srt)


def _part(kind, text="X"):
    return Part(text=text, kind=kind, sound_prompt=None, intensity=None)


@pytest.mark.unit
class TestApplyLlmRouting:
    @pytest.mark.asyncio
    async def test_checker_flips_dialogue_to_background(self, llm_env):
        a, b, c = _b("a", 0), _b("b", 20), _b("c", 40)
        p = _panel([a, b, c], [a, b, c], [0.5, 0.5, 0.9])
        llm_env.check.return_value = ({"0:1": False}, {})
        drop = await proc._apply_llm_routing([p])
        assert p["dialogue"] == [a, c] and p["background"] == [b]
        assert drop == set()

    @pytest.mark.asyncio
    async def test_checker_flips_background_to_dialogue_order_kept(self, llm_env):
        a, b, c = _b("a", 0), _b("b", 20), _b("c", 40)
        p = _panel([a, b, c], [a, c], [0.9, 0.5, 0.9])
        llm_env.check.return_value = ({"0:1": True}, {})
        await proc._apply_llm_routing([p])
        assert p["dialogue"] == [a, b, c] and p["background"] == []

    @pytest.mark.asyncio
    async def test_sorter_promote_moves_to_dialogue(self, llm_env):
        a, b, c = _b("a", 0), _b("b", 20), _b("c", 40)
        p = _panel([a, b, c], [a, c], [0.9, 0.2, 0.9])
        llm_env.sort.return_value = {"0:1": [_part("should_read")]}
        drop = await proc._apply_llm_routing([p])
        assert p["dialogue"] == [a, b, c]
        assert drop == set()
        sent = llm_env.sort.call_args[0][0]
        assert [i["id"] for i in sent] == ["0:1"]

    @pytest.mark.asyncio
    async def test_drop_returned_and_keep_not_dropped(self, llm_env):
        a, b, c = _b("a", 0), _b("b", 20), _b("c", 40)
        p = _panel([a, b, c], [a], [0.9, 0.2, 0.2])
        llm_env.sort.return_value = {"0:1": [_part("garbage")], "0:2": [_part("sfx", "BANG")]}
        drop = await proc._apply_llm_routing([p])
        assert drop == {id(b)}
        assert p["background"] == [b, c]  # still in background for ambience

    @pytest.mark.asyncio
    async def test_none_prob_not_sent(self, llm_env):
        a, b = _b("a", 0), _b("b", 20)
        p = _panel([a, b], [a], [None, 0.3])
        await proc._apply_llm_routing([p, None])
        sent = llm_env.check.call_args[0][0]
        assert [i["id"] for i in sent] == ["0:1"]
        assert "0:0" not in [i["id"] for i in llm_env.sort.call_args[0][0]]

    @pytest.mark.asyncio
    async def test_ids_unique_across_panels(self, llm_env):
        p0 = _panel([_b("a"), _b("b", 20)], [], [0.1, 0.1])
        p1 = _panel([_b("c"), _b("d", 20)], [], [0.1, 0.1])
        await proc._apply_llm_routing([p0, None, p1])
        ids = [i["id"] for i in llm_env.check.call_args[0][0]]
        assert ids == ["0:0", "0:1", "2:0", "2:1"]
        assert len(set(ids)) == len(ids)
        # neighbour context crosses panels
        assert llm_env.check.call_args[0][0][2]["prev_text"] == "a / b"

    @pytest.mark.asyncio
    async def test_context_two_per_side_joined_in_reading_order(self, llm_env):
        bs = [_b(t, i * 10) for i, t in enumerate("abcde")]
        p0, p1 = _panel(bs[:2], bs[:2], [0.5, 0.5]), _panel(bs[2:], bs[2:], [0.5] * 3)
        await proc._apply_llm_routing([p0, p1])
        items = llm_env.check.call_args[0][0]
        assert (items[0]["prev_text"], items[0]["next_text"]) == ("", "b / c")
        assert (items[2]["prev_text"], items[2]["next_text"]) == ("a / b", "d / e")
        assert (items[4]["prev_text"], items[4]["next_text"]) == ("c / d", "")

    @pytest.mark.asyncio
    async def test_context_sees_reacting_line_past_background_bubble(self, llm_env):
        a, bg, reply = _b("babble", 0), _b("rumble", 20), _b("What did you say?", 40)
        p = _panel([a, bg, reply], [reply], [0.5, 0.5, 0.9])
        await proc._apply_llm_routing([p])
        assert llm_env.check.call_args[0][0][0]["next_text"] == "rumble / What did you say?"

    @pytest.mark.asyncio
    async def test_context_cap_keeps_tail_of_prev_and_head_of_next(self, llm_env):
        cap = proc.CONTEXT_MAX_CHARS
        pre, post = _b("P" * cap + "pre-end", 0), _b("post-start" + "N" * cap, 20)
        mid = _b("mid", 10)
        p = _panel([pre, mid, post], [pre, mid, post], [0.5] * 3)
        await proc._apply_llm_routing([p])
        items = llm_env.check.call_args[0][0]
        assert len(items[1]["prev_text"]) == cap and items[1]["prev_text"].endswith("pre-end")
        assert len(items[1]["next_text"]) == cap and items[1]["next_text"].startswith("post-start")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("kind", ["garbage", "scenery_text"])
    async def test_sorter_veto_skips_background_to_dialogue_flip(self, llm_env, kind, caplog):
        a, b = _b("a", 0), _b("b", 20)
        p = _panel([a, b], [a], [0.9, 0.5])
        llm_env.check.return_value = ({"0:1": True}, {})
        llm_env.sort.return_value = {"0:1": [_part(kind)]}
        with caplog.at_level(logging.INFO):
            await proc._apply_llm_routing([p])
        assert p["dialogue"] == [a] and p["background"] == [b]

    @pytest.mark.asyncio
    async def test_sorter_veto_mixed_kinds_does_not_veto(self, llm_env):
        a, b = _b("a", 0), _b("b", 20)
        p = _panel([a, b], [a], [0.9, 0.5])
        llm_env.check.return_value = ({"0:1": True}, {})
        llm_env.sort.return_value = {"0:1": [_part("garbage"), _part("sfx")]}
        await proc._apply_llm_routing([p])
        assert b in p["dialogue"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("parts", [[_part("sfx")], [_part("vocal")], None])
    async def test_no_veto_for_sfx_vocal_or_no_parts(self, llm_env, parts):
        a, b = _b("a", 0), _b("b", 20)
        p = _panel([a, b], [a], [0.9, 0.5])
        llm_env.check.return_value = ({"0:1": True}, {})
        llm_env.sort.return_value = {"0:1": parts} if parts else {}
        await proc._apply_llm_routing([p])
        assert p["dialogue"] == [a, b]

    @pytest.mark.asyncio
    async def test_veto_does_not_block_dialogue_to_background(self, llm_env):
        a, b = _b("a", 0), _b("b", 20)
        p = _panel([a, b], [a, b], [0.5, 0.5])
        llm_env.check.return_value = ({"0:1": False}, {})
        llm_env.sort.return_value = {"0:1": [_part("garbage")]}
        await proc._apply_llm_routing([p])
        assert p["dialogue"] == [a]

    @pytest.mark.asyncio
    async def test_exception_falls_back_unchanged(self, llm_env):
        a, b = _b("a", 0), _b("b", 20)
        p = _panel([a, b], [a], [0.5, 0.5])
        llm_env.check.side_effect = RuntimeError("boom")
        assert await proc._apply_llm_routing([p]) == set()
        assert p["dialogue"] == [a] and p["background"] == [b]

    @pytest.mark.asyncio
    async def test_timeout_falls_back_unchanged(self, llm_env):
        llm_env.settings.LLM_TIMEOUT_SECONDS = 0.05
        a, b = _b("a", 0), _b("b", 20)
        p = _panel([a, b], [a], [0.5, 0.5])
        llm_env.check.side_effect = lambda *x: (time.sleep(0.5), ({"0:0": False}, {}))[1]
        assert await proc._apply_llm_routing([p]) == set()
        assert p["dialogue"] == [a] and p["background"] == [b]

    @pytest.mark.asyncio
    async def test_separate_budgets_checker_priority(self, llm_env):
        p = _panel([_b("a")], [], [0.5])  # 1 uncertain item -> 1 chunk
        await proc._apply_llm_routing([p])
        chk, srt = llm_env.check.call_args[0][1], llm_env.sort.call_args[0][1]
        assert chk is not srt
        assert chk.remaining == 1 and srt.remaining == 4

    @pytest.mark.asyncio
    async def test_total_one_sorter_gets_zero(self, llm_env):
        llm_env.settings.LLM_MAX_CALLS_PER_REQUEST = 1
        p = _panel([_b("a")], [], [0.5])
        await proc._apply_llm_routing([p])
        chk, srt = llm_env.check.call_args[0][1], llm_env.sort.call_args[0][1]
        assert chk.remaining == 1 and srt.remaining == 0

    @pytest.mark.asyncio
    async def test_checker_budget_capped_by_total(self, llm_env):
        llm_env.settings.LLM_MAX_CALLS_PER_REQUEST = 2
        with patch.object(llm_dialogue_check, "count_chunks", return_value=7):
            await proc._apply_llm_routing([_panel([_b("a")], [], [0.5])])
        chk, srt = llm_env.check.call_args[0][1], llm_env.sort.call_args[0][1]
        assert chk.remaining == 2 and srt.remaining == 0

    @pytest.mark.asyncio
    async def test_checker_and_sorter_overlap(self, llm_env):
        spans = {}

        def timed(name, ret):
            def f(*a):
                t0 = time.monotonic(); time.sleep(0.3); spans[name] = (t0, time.monotonic())
                return ret
            return f
        llm_env.check.side_effect = timed("c", ({}, {}))
        llm_env.sort.side_effect = timed("s", {})
        await proc._apply_llm_routing([_panel([_b("a")], [], [0.5])])
        assert spans["c"][0] < spans["s"][1] and spans["s"][0] < spans["c"][1]

    @pytest.mark.asyncio
    async def test_error_exhausts_both_budgets(self, llm_env):
        llm_env.check.side_effect = RuntimeError("boom")
        p = _panel([_b("a")], [], [0.5])
        assert await proc._apply_llm_routing([p]) == set()
        assert llm_env.check.call_args[0][1].remaining == 0
        assert llm_env.sort.call_args[0][1].remaining == 0

    @pytest.mark.asyncio
    async def test_non_lexicon_sfx_log_has_only_first_word(self, llm_env, caplog):
        secret = "ZZQQ these private words must not leak into logs"
        a = _b(secret)
        p = _panel([a], [], [0.1])
        llm_env.sort.return_value = {"0:0": [_part("sfx", secret)]}
        with caplog.at_level(logging.DEBUG, logger=proc.logger.name):
            await proc._apply_llm_routing([p])
        assert "ZZQQ" in caplog.text
        assert "private words" not in caplog.text


@pytest.mark.integration
class TestRouterLlmWiring:
    def _classifier(self, calls, with_probs):
        def split(bs, w, h, image=None, return_probs=False):
            calls.append(return_probs)
            d = [b for b in bs if "BANG" not in b.text]
            g = [b for b in bs if "BANG" in b.text]
            return (d, g, [0.5] * len(bs)) if return_probs else (d, g)
        return SimpleNamespace(collect_ml_data=False,
                               ml_data_collector=SimpleNamespace(output_dir="u"),
                               split_text_bubbles=split)

    def test_flag_off_llm_never_called(self, router_env):
        calls = []
        with patch.object(proc, "llm_available", return_value=False), \
                patch.object(proc, "_apply_llm_routing") as route, \
                patch.object(proc, "get_text_box_classifier", new=lambda: self._classifier(calls, False)):
            resp = _post()
        assert resp.status_code == 200
        route.assert_not_called()
        assert calls and all(c is False for c in calls)

    def test_flag_on_requests_probs_and_drop_hidden_from_tags_and_sfx(self, router_env):
        calls = []
        router_env.settings.TTS_AUDIO_TAGS = True
        router_env.settings.SFX_ENABLED = True
        router_env.settings.AMBIENCE_ENABLED = False

        async def fake_route(panels, *args, **kwargs):
            return {id(b) for p in panels if p for b in p["background"]}

        with patch.object(proc, "llm_available", return_value=True), \
                patch.object(proc.settings, "LLM_MAX_CALLS_PER_REQUEST", 3, create=True), \
                patch.object(proc.settings, "LLM_MAX_ITEMS_PER_CALL", 10, create=True), \
                patch.object(proc, "_apply_llm_routing", side_effect=fake_route) as route, \
                patch.object(proc, "tag_panel") as tag, \
                patch.object(proc, "detect_sfx", return_value=[]) as det, \
                patch.object(proc, "get_text_box_classifier", new=lambda: self._classifier(calls, True)):
            resp = _post()
        assert resp.status_code == 200
        route.assert_called_once()
        assert calls == [True]
        assert tag.call_args[0][1] == []
        assert det.call_args[0][0] == []

    def test_flag_on_routing_failure_still_200(self, router_env):
        calls = []
        with patch.object(proc, "llm_available", return_value=True), \
                patch.object(llm_dialogue_check, "check_and_clean", side_effect=RuntimeError("x")), \
                patch.object(llm_background, "sort_background", return_value={}), \
                patch.object(proc.settings, "LLM_MAX_CALLS_PER_REQUEST", 3, create=True), \
                patch.object(proc.settings, "LLM_MAX_ITEMS_PER_CALL", 10, create=True), \
                patch.object(proc.settings, "LLM_TIMEOUT_SECONDS", 1, create=True), \
                patch.object(proc, "get_text_box_classifier", new=lambda: self._classifier(calls, True)):
            resp = _post()
        assert resp.status_code == 200
        assert [r.text for r in router_env.captured["results"]] == ["Hello there", "Good bye"]


@pytest.mark.unit
class TestSecurityCaps:
    def test_crop_cap_exact_rest_absent(self):
        bubbles = [_b(f"t{i}", i * 12) for i in range(10)]
        img = Image.new("RGB", (100, 200), "white")
        with patch.object(llm_background, "make_crop", return_value="CROP"):
            crops = proc._build_panel_crops(img, bubbles, list(bubbles), 4)
        assert sorted(crops) == [0, 1, 2, 3]
        assert all(v == "CROP" for v in crops.values())
        assert crops.get(5) is None

    def test_crop_failure_skipped(self):
        bubbles = [_b("a", 0), _b("b", 20)]
        img = Image.new("RGB", (100, 100), "white")
        with patch.object(llm_background, "make_crop", side_effect=[ValueError("x"), "OK"]):
            crops = proc._build_panel_crops(img, bubbles, list(bubbles), 5)
        assert crops == {1: "OK"}

    @pytest.mark.asyncio
    async def test_promotion_cap_reading_order(self, llm_env):
        bs = [_b(f"w{i}", i * 12) for i in range(25)]
        p = _panel(bs, [], [0.1] * 25)
        # insertion order reversed so sorting must restore reading order
        llm_env.sort.return_value = {f"0:{i}": [_part("should_read")] for i in reversed(range(25))}
        await proc._apply_llm_routing([p])
        assert p["dialogue"] == bs[:20]
        assert p["background"] == bs[20:]

    @pytest.mark.asyncio
    async def test_non_lexicon_sfx_not_logged_at_info(self, llm_env, caplog):
        b = _b("zzqx", 0)
        p = _panel([b], [], [0.1])
        llm_env.sort.return_value = {"0:0": [_part("sfx", "ZZQXWORD")]}
        with caplog.at_level(logging.INFO, logger=proc.logger.name):
            await proc._apply_llm_routing([p])
        assert "ZZQXWORD" not in caplog.text

    def test_panels_hold_no_open_images_and_images_closed(self, router_env):
        seen, closed = [], []
        orig_close = Image.Image.close

        def spy_close(self):
            closed.append(self.size)
            return orig_close(self)

        async def fake_route(panels, *args, **kwargs):
            seen.extend(panels)
            return set()

        cls = TestRouterLlmWiring()
        with patch.object(proc, "llm_available", return_value=True), \
                patch.object(proc.settings, "LLM_MAX_CALLS_PER_REQUEST", 3, create=True), \
                patch.object(proc.settings, "LLM_MAX_ITEMS_PER_CALL", 10, create=True), \
                patch.object(Image.Image, "close", spy_close), \
                patch.object(proc, "_apply_llm_routing", side_effect=fake_route), \
                patch.object(proc, "get_text_box_classifier", new=lambda: cls._classifier([], True)):
            resp = _post()
        assert resp.status_code == 200
        assert seen and closed
        for panel in seen:
            assert not any(isinstance(v, Image.Image) for v in panel.values())


@pytest.mark.unit
class TestRoutingLimits:
    @pytest.mark.asyncio
    async def test_timeout_exhausts_budget_no_flips(self, llm_env):
        llm_env.settings.LLM_TIMEOUT_SECONDS = 0.05
        a, b = _b("a", 0), _b("b", 20)
        p = _panel([a, b], [a], [0.5, 0.5])
        seen = {}

        def slow(items, budget):
            seen["budget"] = budget
            time.sleep(0.4)
            return {"0:0": False, "0:1": True}, {}

        llm_env.check.side_effect = slow
        assert await proc._apply_llm_routing([p]) == set()
        assert seen["budget"].take() is False
        assert p["dialogue"] == [a] and p["background"] == [b]

    @pytest.mark.asyncio
    async def test_exception_exhausts_budget(self, llm_env):
        a = _b("a", 0)
        p = _panel([a], [a], [0.5])
        seen = {}

        def boom(items, budget):
            seen["budget"] = budget
            raise RuntimeError("x")

        llm_env.check.side_effect = boom
        assert await proc._apply_llm_routing([p]) == set()
        assert seen["budget"].take() is False

    @pytest.mark.asyncio
    async def test_shared_promotion_cap_reading_order(self, llm_env, monkeypatch):
        monkeypatch.setattr(proc, "MAX_PROMOTIONS_PER_REQUEST", 2)
        d = _b("d", 0)
        b1, b2, b3 = _b("b1", 20), _b("b2", 40), _b("b3", 60)
        p = _panel([d, b1, b2, b3], [d], [0.9, 0.3, 0.3, 0.3])
        llm_env.check.return_value = ({"0:1": True, "0:2": True}, {})
        llm_env.sort.return_value = {"0:3": [_part("should_read")]}
        await proc._apply_llm_routing([p])
        assert p["dialogue"] == [d, b1, b2]
        assert p["background"] == [b3]

    @pytest.mark.asyncio
    async def test_cap_does_not_limit_dialogue_to_background(self, llm_env, monkeypatch):
        monkeypatch.setattr(proc, "MAX_PROMOTIONS_PER_REQUEST", 1)
        d1, d2, d3 = _b("d1", 0), _b("d2", 20), _b("d3", 40)
        b1, b2 = _b("b1", 60), _b("b2", 80)
        p = _panel([d1, d2, d3, b1, b2], [d1, d2, d3], [0.5] * 5)
        llm_env.check.return_value = ({"0:0": False, "0:1": False, "0:2": False,
                                       "0:3": True, "0:4": True}, {})
        await proc._apply_llm_routing([p])
        assert p["dialogue"] == [b1]
        assert p["background"] == [d1, d2, d3, b2]


def _tbc_panels(prob, position):
    """position: 'last' (single/last panel) or 'mid' (dialogue follows in next panel)."""
    t = _b("TO BE CONTINUED", 0)
    if position == "last":
        bs = [_b("hi", 0), t]
        return [_panel(bs, bs, [0.9, prob])], t
    later = _b("later", 0)
    return [_panel([t], [t], [prob]), _panel([later], [later], [0.9])], t


@pytest.mark.unit
class TestCleanupAndTbc:
    @pytest.mark.asyncio
    async def test_cleanup_applied_and_empty_dropped(self, llm_env):
        a, b, c = _b("XXX FIRST OF ALL", 0), _b("500", 20), _b("keep", 40)
        p = _panel([a, b, c], [a, b, c], [0.99, 0.99, 0.99])
        llm_env.check.return_value = ({}, {"0:0": "FIRST OF ALL", "0:1": ""})
        drop = await proc._apply_llm_routing([p])
        assert a.text == "FIRST OF ALL"
        assert c.text == "keep"
        assert p["dialogue"] == [a, c]
        assert b in p["background"] and id(b) in drop

    @pytest.mark.asyncio
    async def test_cleanup_ignored_for_non_dialogue_after_flip(self, llm_env):
        a = _b("XXX hi", 0)
        p = _panel([a], [a], [0.5])
        llm_env.check.return_value = ({"0:0": False}, {"0:0": "hi"})
        await proc._apply_llm_routing([p])
        assert a.text == "XXX hi" and p["dialogue"] == []

    @pytest.mark.asyncio
    async def test_checker_runs_before_sorter(self, llm_env):
        order = []
        llm_env.check.side_effect = lambda i, b: (order.append("check"), ({}, {}))[1]
        llm_env.sort.side_effect = lambda i, b: (order.append("sort"), {})[1]
        await proc._apply_llm_routing([_panel([_b("a")], [], [0.1])])
        assert order == ["check", "sort"]

    @pytest.mark.asyncio
    async def test_sorter_failure_after_checker_falls_back(self, llm_env):
        a = _b("a", 0)
        p = _panel([a], [a], [0.5])
        llm_env.check.return_value = ({}, {"0:0": "b"})
        llm_env.sort.side_effect = RuntimeError("x")
        await proc._apply_llm_routing([p])
        assert a.text == "a" and p["dialogue"] == [a]

    @pytest.mark.asyncio
    async def test_tbc_removed_in_last_panel_low_prob(self, llm_env):
        panels, t = _tbc_panels(0.68, "last")
        drop = await proc._apply_llm_routing(panels)
        assert t not in panels[0]["dialogue"] and t in panels[0]["background"]
        assert id(t) in drop

    @pytest.mark.asyncio
    async def test_tbc_removed_when_following_credits_flipped_to_background(self, llm_env):
        t, cr = _b("TO BE CONTINUED .", 0), _b("Assistance by : Jini LQ COMICS", 0)
        a = _b("hi", 0)
        panels = [_panel([a], [a], [0.9]), _panel([t], [t], [0.68]), _panel([cr], [cr], [0.46])]
        llm_env.check.return_value = ({"2:0": False}, {})
        drop = await proc._apply_llm_routing(panels)
        assert panels[2]["dialogue"] == [] and panels[1]["dialogue"] == []
        assert t in panels[1]["background"] and id(t) in drop

    @pytest.mark.asyncio
    async def test_tbc_kept_when_following_dialogue_stays(self, llm_env):
        t, cr = _b("TO BE CONTINUED", 0), _b("real line", 0)
        panels = [_panel([t], [t], [0.68]), _panel([cr], [cr], [0.5])]
        drop = await proc._apply_llm_routing(panels)
        assert panels[0]["dialogue"] == [t] and id(t) not in drop

    @pytest.mark.asyncio
    async def test_tbc_removed_when_checker_fails(self, llm_env):
        panels, t = _tbc_panels(0.68, "last")
        llm_env.check.side_effect = RuntimeError("boom")
        drop = await proc._apply_llm_routing(panels)
        assert t in panels[0]["background"] and id(t) in drop

    @pytest.mark.asyncio
    async def test_tbc_kept_mid_episode(self, llm_env):
        panels, t = _tbc_panels(0.68, "mid")
        drop = await proc._apply_llm_routing(panels)
        assert panels[0]["dialogue"] == [t] and id(t) not in drop

    @pytest.mark.asyncio
    async def test_tbc_kept_at_high_prob(self, llm_env):
        panels, t = _tbc_panels(0.9, "last")
        drop = await proc._apply_llm_routing(panels)
        assert t in panels[0]["dialogue"] and id(t) not in drop

    @pytest.mark.asyncio
    async def test_tbc_removed_in_last_panel_when_dialogue_flag(self, llm_env):
        t = _b("To be continued...", 20)
        a = _b("hi", 0)
        p = _panel([a, t], [a, t], [0.9, 0.5])
        drop = await proc._apply_llm_routing([p])
        assert p["dialogue"] == [a] and id(t) in drop
