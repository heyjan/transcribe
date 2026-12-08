from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True)

    data_dir: Path = Path("transcripts")
    source_dir: Path | None = None
    api_token: SecretStr
    openrouter_key: SecretStr = SecretStr("")
    max_duration_seconds: float = Field(default=5400, ge=1, le=14_400, allow_inf_nan=False)
    max_spend_usd: float = Field(default=30.0, gt=0, le=100, allow_inf_nan=False)
    daily_budget_usd: float = Field(default=60.0, gt=0, le=1000, allow_inf_nan=False)
    reserve_usd_per_minute: float = Field(default=0.25, ge=0.25, le=100, allow_inf_nan=False)
    max_source_bytes: int = Field(default=1_073_741_824, ge=1024, le=4_294_967_296)
    max_queue: int = Field(default=4, ge=1, le=32)
    max_records: int = Field(default=10_000, ge=1, le=100_000)
    max_videos: int = Field(default=1000, ge=1, le=1000)
    max_files: int = Field(default=1000, ge=1, le=1000)
    max_markdown_bytes: int = Field(default=2_000_000, ge=1024, le=2_000_000)
    command_timeout: int = Field(default=300, ge=5, le=900)
    network_timeout: int = Field(default=120, ge=1, le=180)
    requests_per_minute: int = Field(default=600, ge=10, le=10_000)

    @field_validator("api_token")
    @classmethod
    def strong_token(cls, value: SecretStr) -> SecretStr:
        token = value.get_secret_value()
        if len(token) < 32 or not token.isascii() or any(c.isspace() for c in token):
            raise ValueError(
                "TRANSCRIBE_API_TOKEN must be at least 32 non-whitespace ASCII characters"
            )
        return value

    @classmethod
    def from_env(cls) -> Settings:
        mapping = {
            "data_dir": "TRANSCRIBE_DATA_DIR",
            "source_dir": "TRANSCRIBE_SOURCE_DIR",
            "api_token": "TRANSCRIBE_API_TOKEN",
            "openrouter_key": "OPENROUTER_API_KEY",
            "max_duration_seconds": "TRANSCRIBE_MAX_DURATION_SECONDS",
            "max_spend_usd": "TRANSCRIBE_MAX_SPEND_USD",
            "daily_budget_usd": "TRANSCRIBE_DAILY_BUDGET_USD",
            "reserve_usd_per_minute": "TRANSCRIBE_RESERVE_USD_PER_MINUTE",
            "max_source_bytes": "TRANSCRIBE_MAX_SOURCE_BYTES",
            "max_queue": "TRANSCRIBE_MAX_QUEUE",
            "network_timeout": "TRANSCRIBE_NETWORK_TIMEOUT",
        }
        return cls(
            **{field: os.environ[key] for field, key in mapping.items() if os.environ.get(key)}
        )

    @property
    def configured(self) -> bool:
        return bool(self.openrouter_key.get_secret_value())
