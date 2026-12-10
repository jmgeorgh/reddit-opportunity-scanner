from __future__ import annotations

import json
from typing import Any


class LLMCallError(RuntimeError):
    """Raised when an LLM call fails after exhausting retries."""


def _parse_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object, tolerating code fences or prose around it."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(text[start : end + 1])


def call_llm_for_json(
    client,
    model: str,
    system_prompt: str,
    user_content: str,
    max_retries: int = 2,
    max_tokens: int = 16000,
    effort: str | None = None,
) -> dict[str, Any]:
    request: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "system": system_prompt,
        "messages": [{"role": "user", "content": user_content}],
    }
    if effort:
        # Lower effort means less thinking: right for bulk classification-style calls.
        request["output_config"] = {"effort": effort}
    last_error: Exception | None = None
    for _ in range(max_retries + 1):
        try:
            response = client.messages.create(**request)
            # Current models think by default, so thinking blocks can precede the text.
            text = next(block.text for block in response.content if block.type == "text")
            return _parse_json_object(text)
        except Exception as exc:  # noqa: BLE001 - any failure triggers retry-then-skip
            last_error = exc
            continue
    raise LLMCallError(f"LLM call failed after {max_retries + 1} attempts: {last_error}")
