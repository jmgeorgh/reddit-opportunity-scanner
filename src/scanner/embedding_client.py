from __future__ import annotations


def embed_texts(client, texts: list[str], model: str = "voyage-3-lite") -> list[list[float]]:
    result = client.embed(texts, model=model, input_type="document")
    return result.embeddings
