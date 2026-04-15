"""Stage 4: Classify cognitive distortions via Claude API.

Sends the utterance text and extracted linguistic features to Claude as
structured JSON.  Falls back to a rule-based heuristic if the API is
unavailable (e.g. no WiFi during a study session).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import anthropic

from config import CLAUDE_MODEL, CONFIDENCE_THRESHOLD
from feature_extractor import Features

_client: anthropic.Anthropic | None = None

# ── Prompt ────────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are an expert cognitive behavioural therapy (CBT) analyst.  Your task is \
to classify spoken utterances for cognitive distortions.

You will receive a JSON object with two keys:
  "utterance" — the transcribed speech
  "features"  — extracted linguistic signals (absolutist terms, catastrophising \
language, etc.)

Respond ONLY with a valid JSON object — no markdown fences, no preamble.
Schema:
{
  "distortion_type": "<type or 'none'>",
  "confidence": <float 0.0–1.0>,
  "explanation": "<1–2 sentence plain-English explanation suitable for the speaker>"
}

Distortion types and definitions:
- all-or-nothing thinking: seeing things in absolute, black-and-white terms
- catastrophising: blowing things out of proportion, assuming the worst
- mind reading: assuming you know what others think without evidence
- fortune telling: predicting a negative future as if it were certain fact
- emotional reasoning: treating feelings as objective facts about reality
- labelling: applying a sweeping negative label to self or others
- should statements: rigid rules about how you/others must behave
- overgeneralisation: broad conclusions drawn from a single event
- mental filter: focusing exclusively on negatives while ignoring positives
- disqualifying the positive: dismissing positive experiences as irrelevant
- magnification or minimisation: magnifying flaws or shrinking strengths
- personalisation: blaming yourself for events outside your control
- none: no clear cognitive distortion detected

Guidelines:
- Be conservative: prefer 'none' when evidence is weak or ambiguous
- Confidence should reflect genuine certainty, not be inflated
- Explanation should be empathetic and helpful, not clinical or judgmental
"""


# ── Public types ──────────────────────────────────────────────────────────────

@dataclass
class Classification:
    distortion_type: str
    confidence: float
    explanation: str
    triggered: bool  # True when confidence >= CONFIDENCE_THRESHOLD

    def to_dict(self) -> dict:
        return {
            "distortion_type": self.distortion_type,
            "confidence": self.confidence,
            "explanation": self.explanation,
            "triggered": self.triggered,
        }


# ── Internal helpers ──────────────────────────────────────────────────────────

def _get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "ANTHROPIC_API_KEY is not set.  Export it before running the pipeline."
            )
        _client = anthropic.Anthropic(api_key=api_key)
    return _client


def _heuristic_classify(features: Features) -> tuple[str, float, str]:
    """Simple rule-based fallback used when the Claude API is unavailable."""
    if features.absolutist_count >= 2:
        terms = ", ".join(features.absolutist_terms)
        return (
            "all-or-nothing thinking",
            0.70,
            f"Words like '{terms}' often signal black-and-white thinking.",
        )
    if features.catastrophising_count >= 1:
        terms = ", ".join(features.catastrophising_terms)
        return (
            "catastrophising",
            0.68,
            f"Language like '{terms}' may be blowing things out of proportion.",
        )
    if features.mind_reading:
        return (
            "mind reading",
            0.67,
            "You seem to be assuming what others are thinking — that's hard to know for sure.",
        )
    if features.fortune_telling:
        return (
            "fortune telling",
            0.66,
            "You're predicting a negative outcome as if it's certain — the future is uncertain.",
        )
    if features.self_labelling:
        labels = ", ".join(features.labelling_terms)
        return (
            "labelling",
            0.69,
            f"Calling yourself '{labels}' is a global label that doesn't capture the full picture.",
        )
    return "none", 0.0, ""


# ── Public API ────────────────────────────────────────────────────────────────

def classify(text: str, features: Features) -> Classification:
    """Send utterance + features to Claude and return a Classification.

    Falls back to the rule-based heuristic on any API or parse error.
    """
    user_message = json.dumps({"utterance": text, "features": features.to_dict()}, indent=2)

    distortion_type = "none"
    confidence = 0.0
    explanation = ""

    try:
        client = _get_client()
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=256,
            system=_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        )
        raw = response.content[0].text.strip()
        data = json.loads(raw)
        distortion_type = str(data.get("distortion_type", "none"))
        confidence = float(data.get("confidence", 0.0))
        explanation = str(data.get("explanation", ""))
    except EnvironmentError:
        # API key missing — fall back immediately
        distortion_type, confidence, explanation = _heuristic_classify(features)
    except (anthropic.APIError, json.JSONDecodeError, KeyError, IndexError) as exc:
        print(f"[classifier] API/parse error ({type(exc).__name__}) — using heuristic")
        distortion_type, confidence, explanation = _heuristic_classify(features)

    triggered = distortion_type != "none" and confidence >= CONFIDENCE_THRESHOLD

    result = Classification(
        distortion_type=distortion_type,
        confidence=confidence,
        explanation=explanation,
        triggered=triggered,
    )
    print(f"[classifier] {result.to_dict()}")
    return result
