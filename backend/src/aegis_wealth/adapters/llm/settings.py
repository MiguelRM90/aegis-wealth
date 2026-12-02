"""Environment-backed configuration for Google Gemini LLM & Embedding adapters (ADR-0006)."""

from __future__ import annotations

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class GeminiSettings(BaseSettings):
    """Typed configuration loaded from environment variables or a local `.env` file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: SecretStr = Field(default=SecretStr(""))
    gemini_model_name: str = Field(default="gemini-3.5-flash-lite")
    gemini_judge_model_name: str = Field(default="gemini-3.5-flash-lite")
    gemini_embedding_model_name: str = Field(default="gemini-embedding-001")
    gemini_embedding_dimension: int = Field(default=768)
    gemini_requests_per_minute: float = Field(default=10.0)
    gemini_max_retries: int = Field(default=4)
    gemini_timeout_seconds: float = Field(default=60.0)

    @model_validator(mode="after")
    def _validate_positive_limits(self) -> GeminiSettings:
        if not self.gemini_model_name.strip():
            raise ValueError("gemini_model_name cannot be empty.")
        if not self.gemini_judge_model_name.strip():
            raise ValueError("gemini_judge_model_name cannot be empty.")
        if not self.gemini_embedding_model_name.strip():
            raise ValueError("gemini_embedding_model_name cannot be empty.")
        if self.gemini_embedding_dimension <= 0:
            raise ValueError("gemini_embedding_dimension must be positive.")
        if self.gemini_requests_per_minute <= 0.0:
            raise ValueError("gemini_requests_per_minute must be positive.")
        if self.gemini_max_retries < 0:
            raise ValueError("gemini_max_retries cannot be negative.")
        if self.gemini_timeout_seconds <= 0.0:
            raise ValueError("gemini_timeout_seconds must be positive.")
        return self

    def require_api_key(self) -> str:
        """Return the raw API key string or raise if unconfigured for live execution."""
        raw = self.gemini_api_key.get_secret_value().strip()
        if not raw:
            raise ValueError(
                "GEMINI_API_KEY is missing or empty. Set GEMINI_API_KEY in backend/.env "
                "or environment variables before running in live Gemini mode."
            )
        return raw
