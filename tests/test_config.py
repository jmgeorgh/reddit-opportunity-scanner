import pytest

from scanner.config import MissingCredentialError, ScanConfig


def test_from_env_raises_on_missing_credentials(monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "VOYAGE_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    with pytest.raises(MissingCredentialError, match="ANTHROPIC_API_KEY"):
        ScanConfig.from_env(subreddits=["saas"])


def test_from_env_succeeds_with_all_credentials(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "key")
    monkeypatch.setenv("VOYAGE_API_KEY", "key")

    config = ScanConfig.from_env(subreddits=["saas"])

    assert config.subreddits == ["saas"]
    assert config.anthropic_api_key == "key"


def test_from_env_no_longer_needs_reddit_credentials(monkeypatch):
    for var in ("REDDIT_CLIENT_ID", "REDDIT_CLIENT_SECRET", "REDDIT_USER_AGENT"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "key")
    monkeypatch.setenv("VOYAGE_API_KEY", "key")

    ScanConfig.from_env(subreddits=["saas"])
