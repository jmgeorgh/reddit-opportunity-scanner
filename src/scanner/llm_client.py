from __future__ import annotations

import json
from typing import Any


class LLMCallError(RuntimeError):
    """Raised when an LLM call fails after exhausting retries."""


def call_llm_for_json(
    client,
    model: str,
    system_prompt: str,
    user_content: str,
    max_retries: int = 2,
) -> dict[str, Any]:
    last_error: Exception | None = None
    for _ in range(max_retries + 1):
        try:
            response = client.messages.create(
                model=model,
                max_tokens=1024,
                system=system_prompt,
                messages=[{"role": "user", "content": user_content}],
            )
            return json.loads(response.content[0].text)
        except Exception as exc:  # noqa: BLE001 - any failure triggers retry-then-skip
            last_error = exc
            continue
    raise LLMCallError(f"LLM call failed after {max_retries + 1} attempts: {last_error}")
