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


def _feature_vector(features: Features) -> list[float]:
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
        self._pipeline.fit(texts, labels)
        self._classes = list(self._pipeline.classes_)
        self._trained = True
        print(f"[baseline] Trained on {len(texts)} examples, {len(self._classes)} classes")

    def predict_single(self, text: str, features: Features | None = None) -> BaselinePrediction:
        if not self._trained:
            raise RuntimeError("Call train() before predict_single()")

        proba = self._pipeline.predict_proba([text])[0]
        top_idx = int(np.argmax(proba))
        return BaselinePrediction(
            distortion_type=self._classes[top_idx],
            confidence=float(proba[top_idx]),
        )

    def evaluate(self, texts: list[str], labels: list[str]) -> dict:
        from sklearn.metrics import classification_report

        preds = self._pipeline.predict(texts)
        report = classification_report(labels, preds, output_dict=True)
        accuracy = float(report.get("accuracy", 0.0))
        print(f"[baseline] Accuracy: {accuracy:.3f}")
        return report
