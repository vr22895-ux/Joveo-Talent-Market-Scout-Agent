"""Gemini LLM client factory and structured-output helper with bounded retries."""

import time
from typing import Any, TypeVar

from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

from scout.config import Settings, get_settings

T = TypeVar("T", bound=BaseModel)

# Every LLM call uses a 30s timeout and at most 2 retries (3 attempts total).
LLM_TIMEOUT_SECONDS = 30
LLM_MAX_RETRIES = 2


def get_llm(settings: Settings | None = None) -> ChatGoogleGenerativeAI:
    """Create a configured ChatGoogleGenerativeAI client using explicit .env settings."""
    cfg = settings or get_settings()
    api_key, model = cfg.require_gemini()
    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=api_key,
        temperature=0,
        timeout=LLM_TIMEOUT_SECONDS,
        # Disable hidden Google SDK retries (default 6; 0 triggers 5!) so invoke_structured owns retry count.
        max_retries=1,
    )


def invoke_structured(
    llm: Any,
    schema: type[T],
    prompt_input: Any,
    max_retries: int = LLM_MAX_RETRIES,
    backoff_seconds: float = 0.5,
) -> T:
    """Call llm.with_structured_output(schema) with up to max_retries on malformed output or timeout."""
    structured_llm = llm.with_structured_output(schema)
    last_exc: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            result = structured_llm.invoke(prompt_input)
            if result is None:
                raise ValueError(f"LLM returned None instead of {schema.__name__}")
            if isinstance(result, schema):
                return result
            # Handle mocks or providers returning raw dicts instead of model instances.
            return schema.model_validate(result)
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries and backoff_seconds > 0:
                time.sleep(backoff_seconds * (attempt + 1))

    assert last_exc is not None
    raise last_exc
