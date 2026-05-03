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
    def _handler(sig, frame):
        print("\n[pipeline] Signal received — shutting down cleanly")
        sys.exit(0)

    signal.signal(signal.SIGINT, _handler)
    signal.signal(signal.SIGTERM, _handler)
def run_once() -> bool:

    pcm = recorder.record_utterance()
    if pcm is None:
        return False
    text = transcriber.transcribe(pcm)
    if not text:
        print("[pipeline] Empty transcript — skipping")
        return False

    features = feature_extractor.extract_features(text)

    result = classifier.classify(text, features)
    feedback.deliver_feedback(result)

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
        except Exception as exc:
            print(f"[pipeline] Unhandled error in cycle: {type(exc).__name__}: {exc}")

if __name__ == "__main__":
    main()
