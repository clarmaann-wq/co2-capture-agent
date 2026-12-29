"""Application configuration, compute budgets, binary paths, and LLM pricing."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# Approximate USD per 1M tokens for real-time campaign budget guardrails.
LLM_PRICING_PER_MTOK: dict[str, tuple[float, float]] = {
    # (input_usd_per_1M, output_usd_per_1M)
    "claude-sonnet-4-5-20250929": (3.00, 15.00),
    "claude-opus-4-1-20250805": (15.00, 75.00),
    "claude-3-7-sonnet-latest": (3.00, 15.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o": (2.50, 10.00),
    "o3-mini": (1.10, 4.40),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.30, 2.50),
}


class Settings(BaseSettings):
    """Typed environment settings loaded from `.env` and environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Cloud LLM configuration
    llm_provider: Literal["anthropic", "openai", "gemini"] = "anthropic"
    llm_model: str = "claude-sonnet-4-5-20250929"
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    gemini_api_key: str | None = None

    # Compute & physics engine binaries
    max_cpu_cores: int = Field(default=8, ge=1, le=256)
    tier1_cores_per_job: int = Field(default=4, ge=1)
    tier2_cores_per_job: int = Field(default=4, ge=1)
    tier1_concurrency: int = Field(default=2, ge=1)
    tier2_concurrency: int = Field(default=1, ge=1)

    orca_bin: str = Field(default_factory=lambda: os.path.expanduser("~/software/orca/orca"))
    xtb_bin: str = "xtb"
    crest_bin: str = "crest"
    packmol_bin: str = "packmol"
    orca_maxcore_mb: int = Field(default=1500, ge=256)
    psi4_memory_gb: int = Field(default=6, ge=1)

    # Job timeouts (seconds)
    tier1_timeout_s: int = Field(default=900, ge=60)
    tier2_dft_timeout_s: int = Field(default=7200, ge=120)
    tier2_sapt_timeout_s: int = Field(default=5400, ge=120)
    tier2_md_timeout_s: int = Field(default=14400, ge=300)

    # Storage & server paths
    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parent.parent)
    data_dir: Path = Field(default=Path("data"))
    db_path: Path = Field(default=Path("data/co2_agent.db"))
    outputs_dir: Path = Field(default=Path("data/outputs"))
    cache_dir: Path = Field(default=Path("data/physics_cache"))
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    def resolve_path(self, path: Path) -> Path:
        if path.is_absolute():
            return path
        return (self.project_root / path).resolve()

    @property
    def resolved_db_path(self) -> Path:
        p = self.resolve_path(self.db_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def resolved_outputs_dir(self) -> Path:
        p = self.resolve_path(self.outputs_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def resolved_cache_dir(self) -> Path:
        p = self.resolve_path(self.cache_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def estimate_llm_cost_usd(self, model: str, input_tokens: int, output_tokens: int) -> float:
        in_rate, out_rate = LLM_PRICING_PER_MTOK.get(model, (3.00, 15.00))
        return round((input_tokens / 1_000_000) * in_rate + (output_tokens / 1_000_000) * out_rate, 6)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
