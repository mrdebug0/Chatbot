"""Application configuration via environment variables."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: Literal["gemini", "openrouter", "openai", "groq", "openai_compatible"] = "gemini"

    gemini_api_key: str = ""
    gemini_model: str = "gemini-helium"
    gemini_sql_model: str = "gemini-helium"

    openrouter_api_key: str = ""
    openrouter_model: str = "google/gemini-2.5-flash"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    llm_api_key: str = ""
    llm_model: str = ""
    llm_fallback_models: str = ""
    llm_base_url: str = ""

    database_url: str = ""

    sql_default_limit: int = 50
    sql_max_limit: int = 200
    sql_timeout_ms: int = 5000
    max_sql_steps: int = 4
    max_sql_retries: int = 2

    schema_cache_ttl_seconds: int = 600
    session_ttl_seconds: int = 3600
    session_max_turns: int = 10

    llm_timeout_seconds: float = 20.0
    chat_timeout_seconds: float = 26.0
    log_level: str = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
