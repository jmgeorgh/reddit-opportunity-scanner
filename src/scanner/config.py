from __future__ import annotations

import os
from dataclasses import dataclass


class MissingCredentialError(RuntimeError):
    """Raised when a required API credential is missing from the environment."""


@dataclass
class ScanConfig:
    subreddits: list[str]
    anthropic_api_key: str
    voyage_api_key: str

    @classmethod
    def from_env(cls, subreddits: list[str]) -> "ScanConfig":
        required = {
            "ANTHROPIC_API_KEY": "anthropic_api_key",
            "VOYAGE_API_KEY": "voyage_api_key",
        }
        values: dict[str, str] = {}
        missing: list[str] = []
        for env_name, field_name in required.items():
            value = os.environ.get(env_name)
            if not value:
                missing.append(env_name)
            else:
                values[field_name] = value
        if missing:
            raise MissingCredentialError(
                f"Missing required environment variable(s): {', '.join(missing)}. "
                f"Copy .env.example to .env and fill them in."
            )
        return cls(
            subreddits=subreddits,
            **values,
        )
