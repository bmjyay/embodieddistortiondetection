"""Unit tests for database.py — uses an in-memory SQLite path."""

import os
import sys
import tempfile
from unittest.mock import MagicMock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest


@pytest.fixture()
def tmp_db(monkeypatch, tmp_path):
    """Redirect DB_PATH to a temporary file for each test."""
    db_file = str(tmp_path / "test_events.db")
    monkeypatch.setattr("database.DB_PATH", db_file)
    return db_file


def _make_classification(distortion_type="catastrophising", confidence=0.80, triggered=True):
    c = MagicMock()
    c.distortion_type = distortion_type
    c.confidence = confidence
    c.triggered = triggered
    c.explanation = "Test explanation."
    return c


def _make_features():
    f = MagicMock()
    f.absolutist_count = 1
    f.catastrophising_count = 2
    f.mind_reading = False
    f.fortune_telling = True
    f.emotional_reasoning = False
    f.self_labelling = False
    f.word_count = 10
    f.sentence_count = 2
    f.personal_pronoun_ratio = 0.2
    return f


class TestInitDb:
    def test_creates_table(self, tmp_db):
        import database
        database.init_db()
        import sqlite3
        conn = sqlite3.connect(tmp_db)
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='events'"
        ).fetchall()
        conn.close()
        assert len(rows) == 1

    def test_idempotent(self, tmp_db):
        import database
        database.init_db()
        database.init_db()  # should not raise


class TestLogEvent:
    def test_returns_row_id(self, tmp_db):
        import database
        database.init_db()
        row_id = database.log_event("test utterance", _make_classification(), _make_features())
        assert isinstance(row_id, int)
        assert row_id >= 1

    def test_row_content(self, tmp_db):
        import database
        database.init_db()
        database.log_event("I always fail.", _make_classification(), _make_features())

        events = database.query_events(limit=1)
        assert len(events) == 1
        e = events[0]
        assert e["utterance"] == "I always fail."
        assert e["distortion_type"] == "catastrophising"
        assert e["confidence"] == pytest.approx(0.80)
        assert e["triggered"] == 1

    def test_multiple_events(self, tmp_db):
        import database
        database.init_db()
        for i in range(5):
            database.log_event(f"utterance {i}", _make_classification(), _make_features())

        events = database.query_events(limit=10)
        assert len(events) == 5


class TestQueryEvents:
    def test_respects_limit(self, tmp_db):
        import database
        database.init_db()
        for i in range(10):
            database.log_event(f"u{i}", _make_classification(), _make_features())

        events = database.query_events(limit=3)
        assert len(events) == 3
