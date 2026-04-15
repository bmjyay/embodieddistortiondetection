"""Scikit-learn baseline classifiers for distortion detection.

Provides logistic regression and SVM baselines that can be trained on a
labelled corpus and used as an offline alternative to the Claude API.
Useful for:
  - Validating the LLM classifier against a ground-truth dataset
  - Offline operation when WiFi is unavailable and the heuristic isn't enough
  - Calibration analysis (sklearn's CalibratedClassifierCV)

Usage:
    from baseline_classifier import BaselineClassifier
    clf = BaselineClassifier(model="lr")
    clf.train(texts, labels)
    prediction = clf.predict_single(text, features)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from feature_extractor import Features


# ── Feature vector builder ────────────────────────────────────────────────────

def _feature_vector(features: Features) -> list[float]:
    """Convert a Features object to a numeric vector for sklearn models."""
    return [
        features.absolutist_count,
        features.catastrophising_count,
        float(features.mind_reading),
        float(features.fortune_telling),
        float(features.emotional_reasoning),
        float(features.self_labelling),
        float(features.negation_present),
        features.personal_pronoun_ratio,
        features.word_count,
        features.sentence_count,
    ]


@dataclass
class BaselinePrediction:
    distortion_type: str
    confidence: float


class BaselineClassifier:
    """Thin wrapper around sklearn Pipeline (TF-IDF + LR/SVM)."""

    def __init__(self, model: Literal["lr", "svm"] = "lr") -> None:
        if model == "svm":
            base = LinearSVC(max_iter=2000)
            estimator = CalibratedClassifierCV(base)
        else:
            estimator = LogisticRegression(max_iter=1000, C=1.0)

        self._pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", estimator),
        ])
        self._classes: list[str] = []
        self._trained = False

    def train(self, texts: list[str], labels: list[str]) -> None:
        """Fit the classifier on a labelled corpus.

        Parameters
        ----------
        texts:
            Raw utterance strings.
        labels:
            Corresponding distortion-type labels (use 'none' for clean speech).
        """
        self._pipeline.fit(texts, labels)
        self._classes = list(self._pipeline.classes_)
        self._trained = True
        print(f"[baseline] Trained on {len(texts)} examples, {len(self._classes)} classes")

    def predict_single(self, text: str, features: Features | None = None) -> BaselinePrediction:
        """Return the top prediction and calibrated confidence for one utterance.

        ``features`` is accepted but currently unused — reserved for a future
        hybrid model that combines TF-IDF with the hand-crafted feature vector.
        """
        if not self._trained:
            raise RuntimeError("Call train() before predict_single()")

        proba = self._pipeline.predict_proba([text])[0]
        top_idx = int(np.argmax(proba))
        return BaselinePrediction(
            distortion_type=self._classes[top_idx],
            confidence=float(proba[top_idx]),
        )

    def evaluate(self, texts: list[str], labels: list[str]) -> dict:
        """Return accuracy and a per-class report dict."""
        from sklearn.metrics import classification_report

        preds = self._pipeline.predict(texts)
        report = classification_report(labels, preds, output_dict=True)
        accuracy = float(report.get("accuracy", 0.0))
        print(f"[baseline] Accuracy: {accuracy:.3f}")
        return report
