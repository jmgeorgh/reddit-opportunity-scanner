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


def test_call_llm_for_json_skips_leading_thinking_block():
    client = make_fake_anthropic_client(['{"key": "value"}'], leading_thinking=True)

    result = call_llm_for_json(client, model="m", system_prompt="sys", user_content="user")

    assert result == {"key": "value"}
    assert client.calls == 1


def test_call_llm_for_json_passes_effort_only_when_given():
    client = make_fake_anthropic_client(['{"a": 1}', '{"a": 1}'])

    call_llm_for_json(client, model="m", system_prompt="s", user_content="u")
    assert "output_config" not in client.last_kwargs

    call_llm_for_json(client, model="m", system_prompt="s", user_content="u", effort="low")
    assert client.last_kwargs["output_config"] == {"effort": "low"}


def test_call_llm_for_json_tolerates_code_fences_and_surrounding_text():
    client = make_fake_anthropic_client(['```json\n{"key": "value"}\n```'])
    assert call_llm_for_json(client, model="m", system_prompt="s", user_content="u") == {"key": "value"}

    client = make_fake_anthropic_client(['Here you go: {"a": {"b": 1}} hope that helps'])
    assert call_llm_for_json(client, model="m", system_prompt="s", user_content="u") == {"a": {"b": 1}}
