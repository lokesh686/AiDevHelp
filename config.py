"""
DevCopilot Agent — Configuration
Reads settings from environment variables / .env file.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── LLM ─────────────────────────────────────────────────────────────────
    llm_provider: Literal["gemini", "openai", "anthropic"] = "gemini"
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")

    def get_llm_model(self) -> str:
        if self.llm_provider == "gemini":
            return "gemini-3.1-pro-preview"   # upgraded to gemini-3.1-pro-preview
        if self.llm_provider == "openai":
            return "gpt-4o-mini"
        return "claude-3-5-haiku-20241022"

    # ── GitHub ───────────────────────────────────────────────────────────────
    github_token: str = Field(default="", alias="GITHUB_TOKEN")

    # ── Agent ────────────────────────────────────────────────────────────────
    agent_max_iterations: int = 10
    max_tokens: int = 4096

    # ── Memory ───────────────────────────────────────────────────────────────
    vector_store: Literal["memory", "chroma", "faiss"] = "memory"

    # ── API server ───────────────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    log_level: str = "INFO"

    @property
    def is_dev(self) -> bool:
        return self.log_level.upper() == "DEBUG"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
