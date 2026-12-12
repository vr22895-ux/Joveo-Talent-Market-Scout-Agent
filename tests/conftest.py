"""Shared pytest fixtures: blocks live HTTP calls and seeds DiskCache from saved JSON fixtures."""

import json
from pathlib import Path
from typing import Any

import pytest

from scout.sources.cache import CallBudget, DiskCache

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def block_live_adzuna_http(monkeypatch):
    """Safety net: forbid real network calls in pytest unless a test explicitly mocks requests.get."""

    def _forbid(*args, **kwargs):
        raise RuntimeError(
            "Live Adzuna HTTP call attempted during pytest! "
            "Use seeded_cache or mock requests.get."
        )

    monkeypatch.setattr("scout.sources.adzuna.requests.get", _forbid)


@pytest.fixture
def seeded_cache(tmp_path) -> DiskCache:
    """Create a temporary DiskCache preloaded with every saved JSON fixture."""
    cache = DiskCache(cache_dir=tmp_path / "cache")
    for fixture_path in sorted(FIXTURES_DIR.glob("*.json")):
        payload = json.loads(fixture_path.read_text(encoding="utf-8"))
        cache.set(payload["key"], payload["response"])
    return cache


@pytest.fixture
def test_budget(tmp_path) -> CallBudget:
    """Provide an isolated CallBudget inside tmp_path so tests never touch .cache/."""
    return CallBudget(run_cap=5, total_limit=17, cache_dir=tmp_path / "cache")


class FakeBoundLLM:
    """Minimal mock LLM helper supporting with_structured_output and bind_tools for offline tests."""

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[Any] = []

    def invoke(self, prompt_input: Any, **kwargs) -> Any:
        self.calls.append(prompt_input)
        if not self._responses:
            raise AssertionError("FakeBoundLLM ran out of scripted responses.")
        return self._responses.pop(0)

    def with_structured_output(self, schema: Any, **kwargs) -> "FakeBoundLLM":
        return self

    def bind_tools(self, tools: list[Any], **kwargs) -> "FakeBoundLLM":
        return self


@pytest.fixture
def make_mock_llm():
    """Factory fixture returning a FakeBoundLLM that replays scripted responses in order."""

    def _factory(*responses: Any) -> FakeBoundLLM:
        return FakeBoundLLM(list(responses))

    return _factory
