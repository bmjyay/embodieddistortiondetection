"""Stage 1: PyAudio microphone capture with Voice Activity Detection (VAD).

Records audio until a period of silence follows speech, then returns the raw
PCM bytes for the transcription stage.
"""

import array
import math
import time

import pyaudio

from config import (
    CHANNELS,
    CHUNK_SIZE,
    MIC_DEVICE_INDEX,
    MIN_UTTERANCE_DURATION,
    SAMPLE_RATE,
    SILENCE_DURATION,
    SILENCE_THRESHOLD,
)


def _rms(data: bytes) -> float:
    """Return the RMS amplitude of a block of 16-bit signed PCM data."""
    samples = array.array("h", data)
    if not samples:
        return 0.0
    return math.sqrt(sum(s * s for s in samples) / len(samples))


def record_utterance() -> bytes | None:
    """Block until a complete utterance is captured, then return raw PCM bytes.

    Returns
    -------
    bytes | None
        Raw 16-bit mono PCM at SAMPLE_RATE Hz, or None if the captured audio
        was shorter than MIN_UTTERANCE_DURATION (treated as noise).
    """
    pa = pyaudio.PyAudio()
    stream = pa.open(
        format=pyaudio.paInt16,
        channels=CHANNELS,
        rate=SAMPLE_RATE,
        input=True,
        input_device_index=MIC_DEVICE_INDEX,
        frames_per_buffer=CHUNK_SIZE,
    )

    print("[recorder] Listening…")
    frames: list[bytes] = []
    silent_chunks = 0
    speaking = False
    start_time: float | None = None

    # Number of consecutive silent chunks that signals end of utterance.
    silence_chunk_limit = int(SILENCE_DURATION * SAMPLE_RATE / CHUNK_SIZE)

    try:
        while True:
            data = stream.read(CHUNK_SIZE, exception_on_overflow=False)
            amplitude = _rms(data)

            if amplitude > SILENCE_THRESHOLD:
                if not speaking:
                    speaking = True
                    start_time = time.time()
                    print("[recorder] Speech detected")
                silent_chunks = 0
                frames.append(data)
            elif speaking:
                silent_chunks += 1
                frames.append(data)  # include trailing silence for natural audio
                if silent_chunks >= silence_chunk_limit:
                    print("[recorder] Silence — end of utterance")
                    break
    finally:
        stream.stop_stream()
        stream.close()
        pa.terminate()

    if start_time is None:
        return None

    duration = time.time() - start_time
    if duration < MIN_UTTERANCE_DURATION:
        print(f"[recorder] Utterance too short ({duration:.2f}s) — discarding")
        return None

    return b"".join(frames)
