from __future__ import annotations
import sqlite3
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING

from config import DB_PATH

if TYPE_CHECKING:
    from classifier import Classification
    from feature_extractor import Features

_SCHEMA = '\nCREATE TABLE IF NOT EXISTS events (\n    id                    INTEGER PRIMARY KEY AUTOINCREMENT,\n    timestamp             REAL    NOT NULL,\n    utterance             TEXT    NOT NULL,\n    distortion_type       TEXT    NOT NULL,\n    confidence            REAL    NOT NULL,\n    triggered             INTEGER NOT NULL,\n    explanation           TEXT,\n    absolutist_count      INTEGER,\n    catastrophising_count INTEGER,\n    mind_reading          INTEGER,\n    fortune_telling       INTEGER,\n    emotional_reasoning   INTEGER,\n    self_labelling        INTEGER,\n    word_count            INTEGER,\n    sentence_count        INTEGER,\n    personal_pronoun_ratio REAL\n);\n'
_INSERT = '\nINSERT INTO events (\n    timestamp, utterance, distortion_type, confidence, triggered, explanation,\n    absolutist_count, catastrophising_count, mind_reading, fortune_telling,\n    emotional_reasoning, self_labelling, word_count, sentence_count,\n    personal_pronoun_ratio\n) VALUES (\n    ?, ?, ?, ?, ?, ?,\n    ?, ?, ?, ?,\n    ?, ?, ?, ?,\n    ?\n)\n'

@contextmanager
def _connect():
    conn = sqlite3.connect(DB_PATH)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()

def init_db() -> None:
    with _connect() as conn:
        conn.execute(_SCHEMA)
def log_event(utterance: str, classification: "Classification", features: "Features") -> int:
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
    with _connect() as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]
