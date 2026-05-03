from __future__ import annotations
import numpy as np
import whisper
from config import SAMPLE_RATE, WHISPER_MODEL

_model: whisper.Whisper | None = None
def _get_model() -> whisper.Whisper:
    global _model
    if _model is None:
        print(f"[transcriber] Loading Whisper '{WHISPER_MODEL}' model…")
        _model = whisper.load_model(WHISPER_MODEL)
        print("[transcriber] Model ready")
    return _model

def transcribe(pcm_bytes: bytes) -> str:
    model = _get_model()
    audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
    audio /= 32768.0

    result = model.transcribe(audio, language="en", fp16=False)
    text = result["text"].strip()
    print(f"[transcriber] Transcript: {text!r}")
    return text
