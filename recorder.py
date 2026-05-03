import array
import math
import subprocess
import time

from config import (
    CHANNELS,
    CHUNK_SIZE,
    MIC_ALSA_DEVICE,
    MIN_UTTERANCE_DURATION,
    SAMPLE_RATE,
    SILENCE_DURATION,
    SILENCE_THRESHOLD,
)
BYTES_PER_SAMPLE = 2
def _rms(data: bytes) -> float:
    samples = array.array("h", data)
    if not samples:
        return 0.0
    return math.sqrt(sum(s * s for s in samples) / len(samples))


def _open_arecord() -> subprocess.Popen[bytes]:
    command = [
        "arecord",
        "-q",
        "-D",
        MIC_ALSA_DEVICE,
        "-f",
        "S16_LE",
        "-r",
        str(SAMPLE_RATE),
        "-c",
        str(CHANNELS),
        "-t",
        "raw",
    ]
    return subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    )
def _read_arecord_chunk(process: subprocess.Popen[bytes], chunk_bytes: int) -> bytes:
    if process.stdout is None:
        raise RuntimeError("arecord stdout was not opened")
    data = bytearray()
    while len(data) < chunk_bytes:
        part = process.stdout.read(chunk_bytes - len(data))
        if part:
            data.extend(part)
            continue
        if process.poll() is not None:
            error = ""
            if process.stderr is not None:
                error = process.stderr.read().decode(errors="replace").strip()
            detail = f" exit={process.returncode}"
            if error:
                detail += f": {error}"
            raise RuntimeError(f"arecord stopped while listening ({detail})")
        time.sleep(0.01)

    return bytes(data)
def _close_arecord(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=1)

def record_utterance() -> bytes | None:
    print("[recorder] Listening…")
    frames: list[bytes] = []
    silent_chunks = 0
    speaking = False
    start_time: float | None = None
    silence_chunk_limit = int(SILENCE_DURATION * SAMPLE_RATE / CHUNK_SIZE)
    chunk_bytes = CHUNK_SIZE * CHANNELS * BYTES_PER_SAMPLE
    process = _open_arecord()

    try:
        while True:
            data = _read_arecord_chunk(process, chunk_bytes)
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
                frames.append(data)
                if silent_chunks >= silence_chunk_limit:
                    print("[recorder] Silence — end of utterance")
                    break
    finally:
        _close_arecord(process)
    if start_time is None:
        return None
    duration = time.time() - start_time
    if duration < MIN_UTTERANCE_DURATION:
        print(f"[recorder] Utterance too short ({duration:.2f}s) — discarding")
        return None
    return b"".join(frames)
