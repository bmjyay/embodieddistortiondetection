"""Unit tests for classifier.py.

Uses unittest.mock to avoid real Claude API calls.  Tests cover both the
happy path (well-formed JSON response) and error fallbacks.
"""

import json
import sys
import os
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from feature_extractor import Features


def _make_features(**kwargs) -> Features:
    defaults = dict(
        text="test",
        absolutist_count=0,
        absolutist_terms=[],
        catastrophising_count=0,
        catastrophising_terms=[],
        mind_reading=False,
        fortune_telling=False,
        emotional_reasoning=False,
        self_labelling=False,
        labelling_terms=[],
        negation_present=False,
        personal_pronoun_ratio=0.0,
        sentence_count=1,
        word_count=5,
    )
    defaults.update(kwargs)
    return Features(**defaults)


class TestClassifyHappyPath:
    def test_returns_classification_from_api(self):
        api_response = json.dumps({
            "distortion_type": "catastrophising",
            "confidence": 0.82,
            "explanation": "You may be overestimating how badly this will go.",
        })
        mock_content = MagicMock()
        mock_content.text = api_response
        mock_message = MagicMock()
        mock_message.content = [mock_content]

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test"}):
            with patch("classifier.anthropic.Anthropic") as MockAnthropic:
                instance = MockAnthropic.return_value
                instance.messages.create.return_value = mock_message

                # Reset cached client
                import classifier
                classifier._client = None

                f = _make_features(catastrophising_count=1, catastrophising_terms=["terrible"])
                result = classifier.classify("This is going to be terrible.", f)

        assert result.distortion_type == "catastrophising"
        assert result.confidence == pytest.approx(0.82)
        assert result.triggered is True  # 0.82 >= 0.65

    def test_not_triggered_below_threshold(self):
        api_response = json.dumps({
            "distortion_type": "overgeneralisation",
            "confidence": 0.50,
            "explanation": "Drawing a broad conclusion from one event.",
        })
        mock_content = MagicMock()
        mock_content.text = api_response
        mock_message = MagicMock()
        mock_message.content = [mock_content]

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test"}):
            with patch("classifier.anthropic.Anthropic") as MockAnthropic:
                instance = MockAnthropic.return_value
                instance.messages.create.return_value = mock_message

                import classifier
                classifier._client = None

                result = classifier.classify("I always mess up.", _make_features())

        assert result.triggered is False  # 0.50 < 0.65

    def test_none_distortion_not_triggered(self):
        api_response = json.dumps({
            "distortion_type": "none",
            "confidence": 0.90,
            "explanation": "No distortion detected.",
        })
        mock_content = MagicMock()
        mock_content.text = api_response
        mock_message = MagicMock()
        mock_message.content = [mock_content]

        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-test"}):
            with patch("classifier.anthropic.Anthropic") as MockAnthropic:
                instance = MockAnthropic.return_value
                instance.messages.create.return_value = mock_message

                import classifier
                classifier._client = None

                result = classifier.classify("Today was a good day.", _make_features())

        assert result.triggered is False


class TestClassifyFallback:
    def test_heuristic_fires_on_absolutist_terms(self):
        import classifier
        classifier._client = None

        # No API key → EnvironmentError → heuristic
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("ANTHROPIC_API_KEY", None)
            f = _make_features(absolutist_count=2, absolutist_terms=["always", "never"])
            result = classifier.classify("I always fail and never succeed.", f)

        assert result.distortion_type == "all-or-nothing thinking"
        assert result.confidence == pytest.approx(0.70)

    def test_heuristic_fires_on_self_labelling(self):
        import classifier
        classifier._client = None

        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("ANTHROPIC_API_KEY", None)
            f = _make_features(self_labelling=True, labelling_terms=["loser"])
            result = classifier.classify("I am such a loser.", f)

        assert result.distortion_type == "labelling"

    def test_heuristic_returns_none_on_clean_text(self):
        import classifier
        classifier._client = None

        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("ANTHROPIC_API_KEY", None)
            result = classifier.classify("It was a pleasant afternoon.", _make_features())

        assert result.distortion_type == "none"
        assert result.triggered is False
