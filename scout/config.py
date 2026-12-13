"""Settings, read once from the environment."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

REQUIRED = ("OPENAI_API_KEY",)


class ConfigError(RuntimeError):
    """Raised when required environment variables are missing."""


@dataclass(frozen=True)
class Settings:
    openai_api_key: str
    adzuna_app_id: str
    adzuna_app_key: str
    model: str = "gpt-4o-mini"
    jobs_source: str = "auto"
    default_country: str = "us"
    target_postings: int = 40
    max_postings: int = 120
    batch_size: int = 20
    max_fetch_attempts: int = 3
    plan_approval: bool = False
    cache_path: Path = Path(".scout_cache.sqlite3")
    request_timeout: float = 20.0

    @classmethod
    def from_env(cls) -> "Settings":
        missing = [key for key in REQUIRED if not os.getenv(key)]
        if missing:
            raise ConfigError(
                "Missing environment variables: "
                + ", ".join(missing)
                + ". Copy .env.example to .env and fill it in."
            )
        return cls(
            openai_api_key=os.environ["OPENAI_API_KEY"],
            adzuna_app_id=os.getenv("ADZUNA_APP_ID", ""),
            adzuna_app_key=os.getenv("ADZUNA_APP_KEY", ""),
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            jobs_source=os.getenv("SCOUT_JOBS_SOURCE", "auto").lower(),
            default_country=os.getenv("SCOUT_DEFAULT_COUNTRY", "us").lower(),
            target_postings=int(os.getenv("SCOUT_TARGET_POSTINGS", "40")),
            max_postings=int(os.getenv("SCOUT_MAX_POSTINGS", "120")),
            batch_size=int(os.getenv("SCOUT_BATCH_SIZE", "20")),
            max_fetch_attempts=int(os.getenv("SCOUT_MAX_FETCH_ATTEMPTS", "3")),
            plan_approval=os.getenv("SCOUT_PLAN_APPROVAL", "0") == "1",
            cache_path=Path(os.getenv("SCOUT_CACHE_PATH", ".scout_cache.sqlite3")),
            request_timeout=float(os.getenv("SCOUT_REQUEST_TIMEOUT", "20")),
        )
