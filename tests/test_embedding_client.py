import pytest

from scanner.embedding_client import embed_texts


class _Result:
    def __init__(self, n):
        self.embeddings = [[1.0]] * n


class _FlakyVoyage:
    def __init__(self, failures):
        self.failures = failures
        self.calls = 0

    def embed(self, texts, model, input_type):
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError("rate limited")
        return _Result(len(texts))


def test_embed_texts_retries_transient_errors():
    client = _FlakyVoyage(failures=2)

    assert len(embed_texts(client, ["a", "b"], sleep=lambda _: None)) == 2
    assert client.calls == 3


def test_embed_texts_gives_up_after_retries():
    with pytest.raises(RuntimeError):
        embed_texts(_FlakyVoyage(failures=10), ["a"], sleep=lambda _: None)
