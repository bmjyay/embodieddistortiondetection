"""Integration smoke-tests for pipeline.py.

All hardware and external API calls are mocked so the tests run on any
machine — no mic, no Claude API key, no Pi.
"""

import os
import sys
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Stub out hardware-only packages before any pipeline import
for _mod in ("pyaudio", "whisper", "board", "busio", "adafruit_drv2605"):
    sys.modules.setdefault(_mod, MagicMock())


def _make_mock_classification(triggered=True):
    c = MagicMock()
    c.distortion_type = "catastrophising"
    c.confidence = 0.80
    c.triggered = triggered
    c.explanation = "You may be catastrophising."
    return c


def _make_mock_features():
    f = MagicMock()
    f.absolutist_count = 0
    f.catastrophising_count = 1
    f.mind_reading = False
    f.fortune_telling = False
    f.emotional_reasoning = False
    f.self_labelling = False
    f.word_count = 6
    f.sentence_count = 1
    f.personal_pronoun_ratio = 0.1
    f.to_dict.return_value = {}
    return f


class TestRunOnce:
    def test_full_cycle_returns_true(self, monkeypatch, tmp_path):
        monkeypatch.setattr("database.DB_PATH", str(tmp_path / "test.db"))

        import database
        database.init_db()

        import pipeline

        with patch("pipeline.recorder.record_utterance", return_value=b"\x00" * 3200), \
             patch("pipeline.transcriber.transcribe", return_value="This is terrible."), \
             patch("pipeline.feature_extractor.extract_features", return_value=_make_mock_features()), \
             patch("pipeline.classifier.classify", return_value=_make_mock_classification()), \
             patch("pipeline.feedback.deliver_feedback"), \
             patch("pipeline.database.log_event", return_value=1):

            result = pipeline.run_once()

        assert result is True

    def test_short_utterance_returns_false(self, monkeypatch, tmp_path):
        monkeypatch.setattr("database.DB_PATH", str(tmp_path / "test.db"))

        import pipeline

        with patch("pipeline.recorder.record_utterance", return_value=None):
            result = pipeline.run_once()

        assert result is False

    def test_empty_transcript_returns_false(self, monkeypatch, tmp_path):
        monkeypatch.setattr("database.DB_PATH", str(tmp_path / "test.db"))

        import pipeline

        with patch("pipeline.recorder.record_utterance", return_value=b"\x00" * 3200), \
             patch("pipeline.transcriber.transcribe", return_value=""):
            result = pipeline.run_once()

        assert result is False
