from __future__ import annotations


class FakeTextBlock:
    type = "text"

    def __init__(self, text: str) -> None:
        self.text = text


class FakeThinkingBlock:
    """Mimics an adaptive-thinking block: type "thinking", no .text attribute."""

    type = "thinking"

    def __init__(self) -> None:
        self.thinking = ""


class FakeResponse:
    def __init__(self, text: str, leading_thinking: bool = False) -> None:
        self.content = [FakeTextBlock(text)]
        if leading_thinking:
            self.content.insert(0, FakeThinkingBlock())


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
        return FakeResponse(text, leading_thinking=self._outer.leading_thinking)


class FakeAnthropicClient:
    """Pass a list of canned JSON response strings; use None to simulate a
    failed call at that position (consumes one retry attempt)."""

    def __init__(self, responses: list[str | None], leading_thinking: bool = False) -> None:
        self.responses = responses
        self.leading_thinking = leading_thinking
        self.calls = 0
        self.last_kwargs: dict | None = None

    @property
    def messages(self) -> FakeMessages:
        return FakeMessages(self)


def make_fake_anthropic_client(
    responses: list[str | None], leading_thinking: bool = False
) -> FakeAnthropicClient:
    return FakeAnthropicClient(responses, leading_thinking=leading_thinking)


class RoutingAnthropicClient:
    """Answers each call with route(kwargs) -> JSON string; records every call."""

    def __init__(self, route) -> None:
        self._route = route
        self.requests: list[dict] = []

    @property
    def messages(self):
        outer = self

        class _Messages:
            def create(self, **kwargs):
                outer.requests.append(kwargs)
                return FakeResponse(outer._route(kwargs))

        return _Messages()
