"""Tests for the Anthropic client wrapper. anthropic is always mocked."""

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from pydantic import SecretStr, ValidationError

from backend.config import Settings, settings
from backend.services import llm_client
from backend.services.llm_client import CallBudget, parse

SECRET = "sk-ant-test-SECRET-123"


class Out:
    pass


@pytest.fixture
def client(monkeypatch):
    """Enabled settings with a mocked client injected."""
    monkeypatch.setattr(settings, "LLM_ROUTING_ENABLED", True)
    monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", SecretStr(SECRET))
    mock = MagicMock()
    mock.messages.parse.return_value = SimpleNamespace(stop_reason="end_turn", parsed_output="OK")
    monkeypatch.setattr(llm_client, "_client", mock)
    return mock


@pytest.mark.unit
class TestParseGuards:

    def test_flag_off_returns_none_no_client(self, monkeypatch):
        monkeypatch.setattr(settings, "LLM_ROUTING_ENABLED", False)
        monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", SecretStr(SECRET))
        monkeypatch.setattr(llm_client, "_client", None)
        build = MagicMock()
        monkeypatch.setattr(llm_client, "_get_client", build)
        assert parse("s", "c", Out) is None
        build.assert_not_called()

    def test_empty_key_returns_none(self, monkeypatch):
        monkeypatch.setattr(settings, "LLM_ROUTING_ENABLED", True)
        monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", SecretStr(""))
        build = MagicMock()
        monkeypatch.setattr(llm_client, "_get_client", build)
        assert llm_client.llm_available() is False
        assert parse("s", "c", Out) is None
        build.assert_not_called()

    def test_budget_exhausted_no_api_call(self, client):
        budget = CallBudget(0)
        assert parse("s", "c", Out, budget=budget) is None
        client.messages.parse.assert_not_called()

    def test_budget_counts_down(self, client):
        budget = CallBudget(1)
        assert parse("s", "c", Out, budget=budget) == "OK"
        assert parse("s", "c", Out, budget=budget) is None
        assert client.messages.parse.call_count == 1

    def test_budget_default_from_settings(self, monkeypatch):
        monkeypatch.setattr(settings, "LLM_MAX_CALLS_PER_REQUEST", 2)
        b = CallBudget()
        assert [b.take(), b.take(), b.take()] == [True, True, False]


@pytest.mark.unit
class TestParseResults:

    @pytest.mark.parametrize("exc", [RuntimeError("boom"), TimeoutError("slow")])
    def test_exception_returns_none(self, client, exc):
        client.messages.parse.side_effect = exc
        assert parse("s", "c", Out) is None

    @pytest.mark.parametrize("reason", ["refusal", "max_tokens"])
    def test_bad_stop_reason_returns_none(self, client, reason):
        client.messages.parse.return_value = SimpleNamespace(stop_reason=reason, parsed_output="X")
        assert parse("s", "c", Out) is None

    def test_success_passes_expected_args(self, client, monkeypatch):
        monkeypatch.setattr(settings, "LLM_MODEL", "claude-haiku-5-5")
        assert parse("sys", "content", Out, max_tokens=123) == "OK"
        kwargs = client.messages.parse.call_args.kwargs
        assert kwargs["model"] == "claude-haiku-5-5"
        assert kwargs["output_config"] == {"effort": "low"}
        assert kwargs["output_format"] is Out
        assert kwargs["system"] == "sys"
        assert kwargs["max_tokens"] == 123
        assert kwargs["messages"] == [{"role": "user", "content": "content"}]

    def test_client_built_with_bounded_retries_and_timeout(self, monkeypatch):
        import sys
        fake = MagicMock()
        monkeypatch.setitem(sys.modules, "anthropic", fake)
        monkeypatch.setattr(llm_client, "_client", None)
        monkeypatch.setattr(settings, "ANTHROPIC_API_KEY", SecretStr(SECRET))
        monkeypatch.setattr(settings, "LLM_TIMEOUT_SECONDS", 5.0)
        built = llm_client._get_client()
        fake.Anthropic.assert_called_once_with(api_key=SECRET, max_retries=2, timeout=5.0)
        assert llm_client._get_client() is built  # cached
        monkeypatch.setattr(llm_client, "_client", None)

    def test_key_never_logged(self, client, caplog):
        client.messages.parse.side_effect = RuntimeError("boom")
        with caplog.at_level(logging.DEBUG):
            parse("s", "c", Out, budget=CallBudget(0))
            parse("s", "c", Out)
            client.messages.parse.return_value = SimpleNamespace(stop_reason="refusal", parsed_output=None)
            client.messages.parse.side_effect = None
            parse("s", "c", Out)
        assert SECRET not in caplog.text
        assert SECRET not in repr(settings.ANTHROPIC_API_KEY)


@pytest.mark.unit
class TestLLMSettings:

    def test_defaults(self, monkeypatch):
        for name in ("LLM_ROUTING_ENABLED", "LLM_MODEL", "ANTHROPIC_API_KEY"):
            monkeypatch.delenv(name, raising=False)
        s = Settings(_env_file=None)
        assert s.LLM_ROUTING_ENABLED is False
        assert s.LLM_MODEL == "claude-haiku-5-5"
        assert s.ANTHROPIC_API_KEY.get_secret_value() == ""

    @pytest.mark.parametrize("field,value", [
        ("LLM_TIMEOUT_SECONDS", 0),
        ("LLM_TIMEOUT_SECONDS", 61),
        ("LLM_MAX_CALLS_PER_REQUEST", -1),
        ("LLM_MAX_CALLS_PER_REQUEST", 51),
        ("LLM_MAX_ITEMS_PER_CALL", 0),
        ("LLM_MAX_ITEMS_PER_CALL", 201),
    ])
    def test_out_of_bounds_rejected(self, field, value):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, **{field: value})


def test_call_budget_concurrent_take_never_exceeds_cap():
    import threading
    budget = CallBudget(50)
    got, barrier = [], threading.Barrier(32)

    def worker():
        barrier.wait()
        for _ in range(20):
            got.append(budget.take())

    ts = [threading.Thread(target=worker) for _ in range(32)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert sum(got) == 50
    assert budget.remaining == 0


def test_call_budget_zero_refuses():
    assert CallBudget(0).take() is False


@pytest.mark.unit
class TestParseMany:

    def _fake(self, monkeypatch, fn):
        monkeypatch.setattr(llm_client, "parse", fn)

    def test_results_in_input_order(self, monkeypatch):
        monkeypatch.setattr(settings, "LLM_MAX_PARALLEL_CALLS", 4)
        import time as _t

        def fake(system, content, model, budget=None, **kw):
            _t.sleep(0.05 * (5 - content))  # earlier inputs finish last
            return f"r{content}"

        self._fake(monkeypatch, fake)
        assert llm_client.parse_many("s", [1, 2, 3, 4], Out) == ["r1", "r2", "r3", "r4"]

    def test_empty_contents(self):
        assert llm_client.parse_many("s", [], Out) == []

    def test_failed_chunk_is_none_others_intact(self, monkeypatch):
        monkeypatch.setattr(settings, "LLM_MAX_PARALLEL_CALLS", 3)
        self._fake(monkeypatch, lambda s, c, m, b=None, **kw: None if c == 2 else f"r{c}")
        assert llm_client.parse_many("s", [1, 2, 3], Out) == ["r1", None, "r3"]

    def test_runs_in_parallel(self, monkeypatch):
        import time as _t
        monkeypatch.setattr(settings, "LLM_MAX_PARALLEL_CALLS", 4)
        self._fake(monkeypatch, lambda s, c, m, b=None, **kw: (_t.sleep(0.5), c)[1])
        start = _t.monotonic()
        out = llm_client.parse_many("s", [1, 2, 3, 4], Out)
        assert out == [1, 2, 3, 4]
        assert _t.monotonic() - start < 1.2

    def test_max_parallel_one_is_sequential(self, monkeypatch):
        import threading
        import time as _t
        monkeypatch.setattr(settings, "LLM_MAX_PARALLEL_CALLS", 1)
        lock = threading.Lock()
        state = {"cur": 0, "peak": 0}

        def fake(s, c, m, b=None, **kw):
            with lock:
                state["cur"] += 1
                state["peak"] = max(state["peak"], state["cur"])
            _t.sleep(0.05)
            with lock:
                state["cur"] -= 1
            return c

        self._fake(monkeypatch, fake)
        assert llm_client.parse_many("s", [1, 2, 3], Out) == [1, 2, 3]
        assert state["peak"] == 1

    def test_max_workers_respects_setting(self, monkeypatch):
        import threading
        import time as _t
        monkeypatch.setattr(settings, "LLM_MAX_PARALLEL_CALLS", 2)
        lock = threading.Lock()
        state = {"cur": 0, "peak": 0}

        def fake(s, c, m, b=None, **kw):
            with lock:
                state["cur"] += 1
                state["peak"] = max(state["peak"], state["cur"])
            _t.sleep(0.05)
            with lock:
                state["cur"] -= 1
            return c

        self._fake(monkeypatch, fake)
        llm_client.parse_many("s", [1, 2, 3, 4, 5], Out)
        assert state["peak"] == 2

    def test_max_tokens_forwarded_only_when_set(self, monkeypatch):
        seen = []
        self._fake(monkeypatch, lambda s, c, m, b=None, **kw: seen.append(kw))
        llm_client.parse_many("s", [1], Out)
        llm_client.parse_many("s", [1], Out, max_tokens=99)
        assert seen == [{}, {"max_tokens": 99}]

    def test_exhausted_budget_gives_all_none(self, client):
        budget = CallBudget(5)
        budget.exhaust()
        assert llm_client.parse_many("s", ["a", "b"], Out, budget=budget) == [None, None]
        client.messages.parse.assert_not_called()


def test_call_budget_exhaust_blocks_take():
    budget = CallBudget(5)
    assert budget.take() is True
    budget.exhaust()
    assert budget.take() is False
    assert budget.remaining == 0
