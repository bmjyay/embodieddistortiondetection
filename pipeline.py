"""Main pipeline orchestrator.

Runs the 5-stage distortion-detection loop indefinitely until interrupted.
Each stage is a separate module so any stage can be swapped independently.

Usage:
    export ANTHROPIC_API_KEY=sk-...
    python3 pipeline.py
"""

from __future__ import annotations

import signal
import sys

import classifier
import database
import feature_extractor
import feedback
import recorder
import transcriber


def _setup_signals() -> None:
    def _handler(sig, frame):  # noqa: ANN001
        print("\n[pipeline] Signal received — shutting down cleanly")
        sys.exit(0)

    signal.signal(signal.SIGINT, _handler)
    signal.signal(signal.SIGTERM, _handler)


def run_once() -> bool:
    """Execute one full pipeline cycle.

    Returns
    -------
    bool
        True if an utterance was processed, False if the cycle was skipped
        (e.g. utterance too short).
    """
    # Stage 1: Voice capture
    pcm = recorder.record_utterance()
    if pcm is None:
        return False

    # Stage 2: Transcription
    text = transcriber.transcribe(pcm)
    if not text:
        print("[pipeline] Empty transcript — skipping")
        return False

    # Stage 3: Feature extraction
    features = feature_extractor.extract_features(text)

    # Stage 4: LLM classification
    result = classifier.classify(text, features)

    # Stage 5: Feedback delivery
    feedback.deliver_feedback(result)

    # Persistent log
    database.log_event(text, result, features)

    return True


def main() -> None:
    print("[pipeline] Embodied Distortion Detection — starting up")
    _setup_signals()
    database.init_db()
    print("[pipeline] Database initialised.  Listening for speech…\n")

    while True:
        try:
            run_once()
        except Exception as exc:  # keep the loop alive on unexpected errors
            print(f"[pipeline] Unhandled error in cycle: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
