import pytest

from scanner.llm_client import LLMCallError, call_llm_for_json
from tests.fakes import make_fake_anthropic_client


def test_call_llm_for_json_retries_then_succeeds():
    client = make_fake_anthropic_client([None, '{"key": "value"}'])

    result = call_llm_for_json(client, model="m", system_prompt="sys", user_content="user")

    assert result == {"key": "value"}
    assert client.calls == 2


def test_call_llm_for_json_raises_after_exhausting_retries():
    client = make_fake_anthropic_client([None, None])

    with pytest.raises(LLMCallError):
        call_llm_for_json(client, model="m", system_prompt="sys", user_content="user", max_retries=1)
