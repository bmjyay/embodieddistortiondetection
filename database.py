"""SQLite event log — records every utterance, classification, and buzz event.

After a session, export with:
    sqlite3 events.db ".mode csv" ".output session1.csv" "SELECT * FROM events;"
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING

from config import DB_PATH

if TYPE_CHECKING:
    from classifier import Classification
    from feature_extractor import Features


_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp             REAL    NOT NULL,
    utterance             TEXT    NOT NULL,
    distortion_type       TEXT    NOT NULL,
    confidence            REAL    NOT NULL,
    triggered             INTEGER NOT NULL,
    explanation           TEXT,
    absolutist_count      INTEGER,
    catastrophising_count INTEGER,
    mind_reading          INTEGER,
    fortune_telling       INTEGER,
    emotional_reasoning   INTEGER,
    self_labelling        INTEGER,
    word_count            INTEGER,
    sentence_count        INTEGER,
    personal_pronoun_ratio REAL
);
"""

_INSERT = """
INSERT INTO events (
    timestamp, utterance, distortion_type, confidence, triggered, explanation,
    absolutist_count, catastrophising_count, mind_reading, fortune_telling,
    emotional_reasoning, self_labelling, word_count, sentence_count,
    personal_pronoun_ratio
) VALUES (
    ?, ?, ?, ?, ?, ?,
    ?, ?, ?, ?,
    ?, ?, ?, ?,
    ?
)
"""


@contextmanager
def _connect():
    conn = sqlite3.connect(DB_PATH)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    """Create the events table if it does not already exist."""
    with _connect() as conn:
        conn.execute(_SCHEMA)


def log_event(utterance: str, classification: "Classification", features: "Features") -> int:
    """Insert a pipeline event and return the new row id.

    Parameters
    ----------
    utterance:
        The raw transcribed text.
    classification:
        The classifier output (distortion_type, confidence, triggered, …).
    features:
        The feature_extractor output (absolutist_count, …).

    Returns
    -------
    int
        The ``id`` of the newly inserted row.
    """
    with _connect() as conn:
        cursor = conn.execute(
            _INSERT,
            (
                time.time(),
                utterance,
                classification.distortion_type,
                classification.confidence,
                int(classification.triggered),
                classification.explanation,
                features.absolutist_count,
                features.catastrophising_count,
                int(features.mind_reading),
                int(features.fortune_telling),
                int(features.emotional_reasoning),
                int(features.self_labelling),
                features.word_count,
                features.sentence_count,
                features.personal_pronoun_ratio,
            ),
        )
        row_id = cursor.lastrowid
    print(f"[database] Event logged (id={row_id})")
    return row_id


def query_events(limit: int = 100) -> list[dict]:
    """Return the most recent *limit* events as a list of dicts."""
    with _connect() as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]
