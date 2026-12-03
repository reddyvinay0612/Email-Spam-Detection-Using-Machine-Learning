"""SQLite feedback storage for misclassified email reports (minimal-data privacy design)."""

from __future__ import annotations

import hashlib
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import FEEDBACK_DB_PATH, PRIMARY_METADATA_COLS


def hash_email_text(raw_text: str) -> str:
    """Compute irreversible SHA-256 hash of raw email text."""
    return hashlib.sha256((raw_text or "").encode("utf-8", errors="replace")).hexdigest()


def init_feedback_db(db_path: Path = FEEDBACK_DB_PATH) -> None:
    """Initialize SQLite feedback table if it does not already exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email_hash TEXT NOT NULL,
                    model_tag TEXT NOT NULL,
                    predicted_label INTEGER NOT NULL,
                    corrected_label INTEGER NOT NULL,
                    clean_text TEXT,
                    url_count REAL DEFAULT 0.0,
                    email_count REAL DEFAULT 0.0,
                    digit_count REAL DEFAULT 0.0,
                    exclamation_count REAL DEFAULT 0.0,
                    dollar_count REAL DEFAULT 0.0,
                    hash_count REAL DEFAULT 0.0,
                    created_at_utc TEXT NOT NULL
                )
                """
            )


def log_feedback(
    email_hash: str,
    model_tag: str,
    predicted_label: int,
    corrected_label: int,
    clean_text: str = "",
    metadata: dict[str, float] | None = None,
    db_path: Path = FEEDBACK_DB_PATH,
) -> int:
    """Insert a user correction row into SQLite without storing raw email bodies or PII."""
    init_feedback_db(db_path)
    meta = metadata or {}
    now = datetime.now(timezone.utc).isoformat()
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            cur = conn.execute(
                """
                INSERT INTO feedback (
                    email_hash, model_tag, predicted_label, corrected_label, clean_text,
                    url_count, email_count, digit_count, exclamation_count, dollar_count, hash_count,
                    created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    email_hash,
                    model_tag,
                    int(predicted_label),
                    int(corrected_label),
                    clean_text,
                    *[float(meta.get(col, 0.0)) for col in PRIMARY_METADATA_COLS],
                    now,
                ),
            )
            return int(cur.lastrowid)


def get_feedback_summary(db_path: Path = FEEDBACK_DB_PATH) -> dict[str, Any]:
    """Return aggregate counts of stored feedback entries."""
    init_feedback_db(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        total = conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
        recent = conn.execute(
            "SELECT email_hash, model_tag, predicted_label, corrected_label, created_at_utc "
            "FROM feedback ORDER BY id DESC LIMIT 10"
        ).fetchall()
    return {
        "total_feedback": int(total),
        "recent": [
            {
                "email_hash": r[0][:12] + "...",
                "model_tag": r[1],
                "predicted_label": int(r[2]),
                "corrected_label": int(r[3]),
                "created_at_utc": r[4],
            }
            for r in recent
        ],
    }
