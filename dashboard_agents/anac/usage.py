"""Local usage history for the ANAC assistant."""

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

# GPT-6 Luna Standard rates in billionths of a US dollar per token.
# https://developers.openai.com/api/docs/models/gpt-6-luna
USD_SCALE = 1_000_000_000
INPUT_RATE = 100
CACHED_RATE = 10
CACHE_WRITE_RATE = 125
OUTPUT_RATE = 500


@dataclass
class TurnUsage:
    calls: int = 0
    reported_calls: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    cost: int = 0

    def add(self, usage: object) -> None:
        if not isinstance(usage, dict):
            return
        input_tokens = usage.get("input_tokens")
        output_tokens = usage.get("output_tokens")
        details = usage.get("input_tokens_details") or {}
        if not isinstance(details, dict):
            return
        cached = details.get("cached_tokens", 0)
        written = details.get("cache_write_tokens", 0)
        write_details = details.get("cache_write_tokens_details") or {}
        if not isinstance(write_details, dict):
            return
        long_writes = write_details.get("ttl_12h_tokens", 0)
        if any(type(count) is not int or count < 0
               for count in (input_tokens, output_tokens, cached, written, long_writes)):
            return
        if cached + written > input_tokens or long_writes > written:
            return

        ordinary = input_tokens - cached - written
        input_cost = ordinary * INPUT_RATE + cached * CACHED_RATE + (written + long_writes) * CACHE_WRITE_RATE
        output_cost = output_tokens * OUTPUT_RATE
        if input_tokens > 272_000:
            input_cost *= 2
            output_cost = output_cost * 3 // 2

        self.reported_calls += 1
        self.input_tokens += input_tokens
        self.cached_tokens += cached
        self.cache_write_tokens += written
        self.output_tokens += output_tokens
        self.cost += input_cost + output_cost


def save_usage(
    path: Path, started: datetime, model: str, completed: bool, usage: TurnUsage, *, view: str | None = None,
) -> None:
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""
            CREATE TABLE IF NOT EXISTS assistant_usage (
                id INTEGER PRIMARY KEY,
                started TEXT NOT NULL,
                model TEXT NOT NULL,
                completed INTEGER NOT NULL,
                calls INTEGER NOT NULL,
                reported_calls INTEGER NOT NULL,
                input_tokens INTEGER NOT NULL,
                cached_tokens INTEGER NOT NULL,
                cache_write_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL,
                cost INTEGER NOT NULL,
                view TEXT
            )
        """)
        if "view" not in {row[1] for row in db.execute("PRAGMA table_info(assistant_usage)")}:
            db.execute("ALTER TABLE assistant_usage ADD COLUMN view TEXT")
        db.execute("""
            INSERT INTO assistant_usage
                (started, model, completed, calls, reported_calls,
                 input_tokens, cached_tokens, cache_write_tokens, output_tokens, cost, view)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (started.isoformat(timespec="seconds"), model, completed, usage.calls, usage.reported_calls,
              usage.input_tokens, usage.cached_tokens, usage.cache_write_tokens, usage.output_tokens, usage.cost, view))


def usage_history(path: Path, *, view: str | None = None) -> tuple[sqlite3.Row | None, list[sqlite3.Row]]:
    if not path.exists():
        return None, []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'assistant_usage'").fetchone():
            return None, []
        has_view = "view" in {column[1] for column in db.execute("PRAGMA table_info(assistant_usage)")}
        if view is not None and not has_view:
            return None, []
        condition = " WHERE view = ?" if view is not None else ""
        params = (view,) if view is not None else ()
        summary = db.execute("""
            SELECT COUNT(*) AS requests, SUM(calls) AS calls, SUM(reported_calls) AS reported_calls,
                   SUM(input_tokens + output_tokens) AS tokens, SUM(cost) AS cost
            FROM assistant_usage
        """ + condition, params).fetchone()
        page_column = "" if has_view else ", NULL AS view"
        recent = db.execute(
            f"SELECT *{page_column} FROM assistant_usage{condition} ORDER BY id DESC LIMIT 25", params,
        ).fetchall()
    return summary, recent
