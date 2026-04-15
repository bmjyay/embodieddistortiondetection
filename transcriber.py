"""Stage 2: On-device speech-to-text via OpenAI Whisper.

Whisper runs entirely on the Raspberry Pi — no cloud call required.
The model is loaded once and cached for subsequent calls.
"""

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
    """Convert raw 16-bit mono PCM bytes to a text transcript.

    Parameters
    ----------
    pcm_bytes:
        Raw audio from recorder.py — 16-bit signed integers, mono, at
        SAMPLE_RATE Hz.

    Returns
    -------
    str
        Transcribed text, stripped of leading/trailing whitespace.
        Returns an empty string if Whisper produced no output.
    """
    model = _get_model()

    # whisper needs float32 in [-1.0, 1.0] at 16 kHz.
    audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
    audio /= 32768.0

    result = model.transcribe(audio, language="en", fp16=False)
    text = result["text"].strip()
    print(f"[transcriber] Transcript: {text!r}")
    return text
