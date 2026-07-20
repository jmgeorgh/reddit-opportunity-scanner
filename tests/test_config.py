import pytest

from scanner.config import MissingCredentialError, ScanConfig


def test_from_env_raises_on_missing_credentials(monkeypatch):
    for var in (
        "REDDIT_CLIENT_ID",
        "REDDIT_CLIENT_SECRET",
        "REDDIT_USER_AGENT",
        "ANTHROPIC_API_KEY",
        "VOYAGE_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    with pytest.raises(MissingCredentialError, match="REDDIT_CLIENT_ID"):
        ScanConfig.from_env(subreddits=["saas"], search_terms=["wish there was"], limit=10)


def test_from_env_succeeds_with_all_credentials(monkeypatch):
    monkeypatch.setenv("REDDIT_CLIENT_ID", "id")
    monkeypatch.setenv("REDDIT_CLIENT_SECRET", "secret")
    monkeypatch.setenv("REDDIT_USER_AGENT", "scanner/0.1")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "key")
    monkeypatch.setenv("VOYAGE_API_KEY", "key")

    config = ScanConfig.from_env(subreddits=["saas"], search_terms=["wish there was"], limit=10)

    assert config.subreddits == ["saas"]
    assert config.reddit_client_id == "id"
