"""SQLite layer: a response cache and an audit trail of the postings behind a brief.

Two jobs, both worth having:
  * cache: repeated searches during a run (and a re-run after broadening) reuse the
    last response instead of spending API calls, which is what keeps us polite to a
    rate-limited free API.
  * evidence: every posting that fed a brief is written to disk, so any number in the
    brief can be traced back to the raw rows.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterable

from .schemas import Posting

SCHEMA = """
CREATE TABLE IF NOT EXISTS api_cache (
    cache_key  TEXT PRIMARY KEY,
    fetched_at REAL NOT NULL,
    payload    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    run_id      TEXT PRIMARY KEY,
    created_at  REAL NOT NULL,
    request     TEXT NOT NULL,
    plan        TEXT
);

CREATE TABLE IF NOT EXISTS postings (
    run_id      TEXT NOT NULL,
    posting_id  TEXT NOT NULL,
    title       TEXT NOT NULL,
    company     TEXT NOT NULL,
    location    TEXT NOT NULL,
    salary_min  REAL,
    salary_max  REAL,
    currency    TEXT,
    period      TEXT,
    posted_date TEXT,
    url         TEXT,
    source      TEXT,
    PRIMARY KEY (run_id, posting_id)
);

CREATE TABLE IF NOT EXISTS skills (
    run_id     TEXT NOT NULL,
    posting_id TEXT NOT NULL,
    skill      TEXT NOT NULL,
    PRIMARY KEY (run_id, posting_id, skill)
);
"""


class Store:
    def __init__(self, path: str | Path = ".scout_cache.sqlite3", ttl_seconds: int = 6 * 3600):
        self.path = Path(path)
        self.ttl_seconds = ttl_seconds
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # -- cache -------------------------------------------------------------

    @staticmethod
    def cache_key(**params: Any) -> str:
        blob = json.dumps(params, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def get_cached(self, key: str) -> dict | None:
        row = self._conn.execute(
            "SELECT fetched_at, payload FROM api_cache WHERE cache_key = ?", (key,)
        ).fetchone()
        if row is None:
            return None
        if time.time() - row["fetched_at"] > self.ttl_seconds:
            return None
        return json.loads(row["payload"])

    def put_cached(self, key: str, payload: dict) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO api_cache (cache_key, fetched_at, payload) VALUES (?, ?, ?)",
            (key, time.time(), json.dumps(payload)),
        )
        self._conn.commit()

    # -- evidence ----------------------------------------------------------

    def start_run(self, run_id: str, request: str) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO runs (run_id, created_at, request) VALUES (?, ?, ?)",
            (run_id, time.time(), request),
        )
        self._conn.commit()

    def save_plan(self, run_id: str, plan: dict) -> None:
        self._conn.execute(
            "UPDATE runs SET plan = ? WHERE run_id = ?", (json.dumps(plan), run_id)
        )
        self._conn.commit()

    def save_postings(self, run_id: str, postings: Iterable[Posting]) -> None:
        rows = [
            (
                run_id,
                p.id,
                p.title,
                p.company,
                p.location,
                p.salary_min,
                p.salary_max,
                p.salary_currency,
                p.salary_period,
                p.posted_date,
                p.url,
                p.source,
            )
            for p in postings
        ]
        self._conn.executemany(
            "INSERT OR REPLACE INTO postings (run_id, posting_id, title, company, location,"
            " salary_min, salary_max, currency, period, posted_date, url, source)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            rows,
        )
        self._conn.commit()

    def save_skills(self, run_id: str, posting_id: str, skills: list[str]) -> None:
        self._conn.executemany(
            "INSERT OR IGNORE INTO skills (run_id, posting_id, skill) VALUES (?, ?, ?)",
            [(run_id, posting_id, skill) for skill in skills],
        )
        self._conn.commit()

    def count_postings(self, run_id: str) -> int:
        row = self._conn.execute(
            "SELECT count(*) AS n FROM postings WHERE run_id = ?", (run_id,)
        ).fetchone()
        return int(row["n"])
