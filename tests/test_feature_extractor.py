"""Unit tests for feature_extractor.py.

These tests run without audio hardware, Whisper, or the Claude API.
They require only spaCy + en_core_web_sm.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from feature_extractor import extract_features


class TestAbsolutistTerms:
    def test_detects_always_never(self):
        f = extract_features("I always fail and I never do anything right.")
        assert f.absolutist_count >= 2
        assert "always" in f.absolutist_terms
        assert "never" in f.absolutist_terms

    def test_no_false_positives_on_clean_text(self):
        f = extract_features("I went to the shop and bought some bread.")
        assert f.absolutist_count == 0

    def test_word_boundary_respected(self):
        # "nevermore" should NOT match "never"
        f = extract_features("Quoth the raven nevermore.")
        assert "never" not in f.absolutist_terms


class TestCatastrophising:
    def test_detects_catastrophising_term(self):
        f = extract_features("This is absolutely terrible and a complete disaster.")
        assert f.catastrophising_count >= 1

    def test_no_match_on_neutral(self):
        f = extract_features("The meeting went reasonably well today.")
        assert f.catastrophising_count == 0


class TestMindReading:
    def test_detects_they_think(self):
        f = extract_features("I know they think I am incompetent.")
        assert f.mind_reading is True

    def test_no_match_on_neutral(self):
        f = extract_features("She mentioned that the project is on track.")
        assert f.mind_reading is False


class TestFortuneTelling:
    def test_detects_will_never(self):
        f = extract_features("I will never be good enough for this job.")
        assert f.fortune_telling is True

    def test_no_match_on_neutral(self):
        f = extract_features("I am going to try my best at the presentation.")
        assert f.fortune_telling is False


class TestSelfLabelling:
    def test_detects_loser(self):
        f = extract_features("I am such a loser and a complete failure.")
        assert f.self_labelling is True
        assert "loser" in f.labelling_terms
        assert "failure" in f.labelling_terms

    def test_no_match_on_neutral(self):
        f = extract_features("I made a mistake on the report but I learned from it.")
        assert f.self_labelling is False


class TestNegation:
    def test_detects_negation(self):
        f = extract_features("I cannot do anything correctly.")
        assert f.negation_present is True

    def test_no_negation(self):
        f = extract_features("I handled the situation well.")
        assert f.negation_present is False


class TestPersonalPronounRatio:
    def test_high_first_person(self):
        f = extract_features("I told myself that I need to do my best.")
        assert f.personal_pronoun_ratio > 0.0

    def test_low_first_person(self):
        f = extract_features("The team delivered the project on schedule yesterday.")
        assert f.personal_pronoun_ratio == pytest.approx(0.0)


class TestCounts:
    def test_word_and_sentence_count(self):
        f = extract_features("I always fail. Nothing ever works.")
        assert f.word_count > 0
        assert f.sentence_count >= 2
