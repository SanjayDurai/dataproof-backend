"""Persistence — saves every run to a local SQLite file so history survives
server restarts."""
from __future__ import annotations

import json
import os
import sqlite3
from typing import Any

_DB_PATH = os.environ.get(
    "DQ_STORE_PATH",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dq_runs.db"),
)


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(_DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_store() -> None:
    with _conn() as c:
        c.execute("""
            CREATE TABLE IF NOT EXISTS runs (
                run_id        TEXT PRIMARY KEY,
                project       TEXT,
                source_label  TEXT,
                started_at    TEXT,
                quality_score INTEGER,
                status        TEXT,
                payload       TEXT
            )
        """)


def save_run(report: dict[str, Any]) -> None:
    with _conn() as c:
        c.execute(
            "INSERT OR REPLACE INTO runs "
            "(run_id, project, source_label, started_at, quality_score, status, payload) "
            "VALUES (?,?,?,?,?,?,?)",
            (
                report["run_id"], report["project"], report["source_label"],
                report["started_at"], report["quality_score"],
                report["overall_status"], json.dumps(report),
            ),
        )


def get_run(run_id: str) -> dict[str, Any] | None:
    with _conn() as c:
        row = c.execute("SELECT payload FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return json.loads(row["payload"]) if row else None


def list_runs(limit: int = 100) -> list[dict[str, Any]]:
    with _conn() as c:
        rows = c.execute(
            "SELECT run_id, project, source_label, started_at, quality_score, status "
            "FROM runs ORDER BY started_at DESC LIMIT ?", (limit,),
        ).fetchall()
        return [dict(r) for r in rows]