"""
Thin Anthropic client for the LLM orchestration layer.

Every call is best-effort: any failure returns None so callers fall back to
the classifier's own decision. Calls are capped per request (cost control).
Never log the API key or comic text above DEBUG.
"""

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, List, Optional, Tuple, Type

from backend.config import settings

logger = logging.getLogger(__name__)

_client: Any = None


class CallBudget:
    """Per-request cap on the number of LLM calls."""

    def __init__(self, max_calls: Optional[int] = None):
        self.remaining = (
            settings.LLM_MAX_CALLS_PER_REQUEST if max_calls is None else max_calls
        )
        self._lock = threading.Lock()

    def take(self) -> bool:
        with self._lock:
            if self.remaining <= 0:
                return False
            self.remaining -= 1
            return True

    def exhaust(self) -> None:
        """Stop all further calls (e.g. after a request-level timeout)."""
        with self._lock:
            self.remaining = 0


def llm_available() -> bool:
    """True when routing is enabled and an API key is configured."""
    return bool(
        settings.LLM_ROUTING_ENABLED
        and settings.ANTHROPIC_API_KEY.get_secret_value()
    )


def _get_client():
    """Lazily build the Anthropic client (import deferred until first use)."""
    global _client
    if _client is None:
        import anthropic

        _client = anthropic.Anthropic(
            api_key=settings.ANTHROPIC_API_KEY.get_secret_value(),
            max_retries=0,
            timeout=settings.LLM_TIMEOUT_SECONDS,
        )
    return _client


def parse(
    system: str,
    content: str,
    output_model: Type,
    budget: Optional[CallBudget] = None,
    max_tokens: int = 16000,
):
    """
    Run one structured LLM call.

    Returns the parsed `output_model` instance, or None on any exception,
    timeout, refusal, non-"end_turn" stop, missing key, or exhausted budget.
    """
    if not llm_available():
        return None
    if budget is not None and not budget.take():
        logger.info("LLM call budget exhausted; using classifier decision")
        return None
    try:
        response = _get_client().messages.parse(
            model=settings.LLM_MODEL,
            max_tokens=max_tokens,
            output_config={"effort": "low"},
            system=system,
            messages=[{"role": "user", "content": content}],
            output_format=output_model,
        )
        if getattr(response, "stop_reason", None) != "end_turn":
            logger.warning(f"LLM call stopped early: {response.stop_reason}")
            return None
        return response.parsed_output
    except Exception as e:
        logger.warning(f"LLM call failed ({type(e).__name__}); using classifier decision")
        return None


def parse_many(
    system: str,
    contents: List[Any],
    output_model: Type,
    budget: Optional[CallBudget] = None,
    max_tokens: Optional[int] = None,
) -> List[Any]:
    """
    Run one structured call per content concurrently (settings.LLM_MAX_PARALLEL_CALLS).

    Results are returned in input order; a failed call is None.
    """
    if not contents:
        return []
    workers = max(1, min(settings.LLM_MAX_PARALLEL_CALLS, len(contents)))
    extra = {} if max_tokens is None else {"max_tokens": max_tokens}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(parse, system, c, output_model, budget, **extra)
            for c in contents
        ]
        return [f.result() for f in futures]
