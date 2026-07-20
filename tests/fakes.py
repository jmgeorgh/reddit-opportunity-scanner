from __future__ import annotations


class FakeTextBlock:
    def __init__(self, text: str) -> None:
        self.text = text


class FakeResponse:
    def __init__(self, text: str) -> None:
        self.content = [FakeTextBlock(text)]


class FakeMessages:
    def __init__(self, outer: "FakeAnthropicClient") -> None:
        self._outer = outer

    def create(self, **kwargs):
        self._outer.last_kwargs = kwargs
        if self._outer.calls >= len(self._outer.responses):
            raise RuntimeError("simulated API failure: no more canned responses")
        text = self._outer.responses[self._outer.calls]
        self._outer.calls += 1
        if text is None:
            raise RuntimeError("simulated API failure")
        return FakeResponse(text)


class FakeAnthropicClient:
    """Pass a list of canned JSON response strings; use None to simulate a
    failed call at that position (consumes one retry attempt)."""

    def __init__(self, responses: list[str | None]) -> None:
        self.responses = responses
        self.calls = 0
        self.last_kwargs: dict | None = None

    @property
    def messages(self) -> FakeMessages:
        return FakeMessages(self)


def make_fake_anthropic_client(responses: list[str | None]) -> FakeAnthropicClient:
    return FakeAnthropicClient(responses)
