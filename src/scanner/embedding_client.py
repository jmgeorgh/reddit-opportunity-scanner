from __future__ import annotations

import logging
import time
from collections.abc import Callable

logger = logging.getLogger(__name__)

BATCH_SIZE = 128


def embed_texts(
    client,
    texts: list[str],
    model: str = "voyage-3-lite",
    sleep: Callable[[float], None] = time.sleep,
    max_retries: int = 4,
) -> list[list[float]]:
    embeddings: list[list[float]] = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        for attempt in range(max_retries + 1):
            try:
                result = client.embed(batch, model=model, input_type="document")
                break
            except Exception as exc:  # noqa: BLE001 - rate limits and network blips are retried
                if attempt == max_retries:
                    raise
                wait = 5.0 * 2**attempt
                logger.warning("Embedding batch failed (%s); retrying in %.0fs", exc, wait)
                sleep(wait)
        embeddings.extend(result.embeddings)
    return embeddings
