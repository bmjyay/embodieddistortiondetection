"""Stage 5: Deliver haptic and audio feedback to the user.

Hardware access is wrapped in try/except so the pipeline runs on non-Pi
machines (laptops, CI) without crashing — it just logs a warning instead.
"""

from __future__ import annotations

import os
import subprocess
import tempfile

from config import (
    DISPLAY_ENABLED,
    HAPTIC_EFFECT,
    PIPER_BINARY,
    PIPER_MODEL,
)


# ── Haptic ────────────────────────────────────────────────────────────────────

def buzz(effect: int = HAPTIC_EFFECT) -> None:
    """Trigger a single haptic waveform on the DRV2605L over I2C.

    Uses the Adafruit CircuitPython DRV2605 library.  The import is lazy so
    the module loads cleanly on non-Pi hardware.
    """
    try:
        import board  # type: ignore[import]
        import busio  # type: ignore[import]
        import adafruit_drv2605  # type: ignore[import]

        i2c = busio.I2C(board.SCL, board.SDA)
        drv = adafruit_drv2605.DRV2605(i2c)
        drv.sequence[0] = adafruit_drv2605.Effect(effect)
        drv.play()
        print(f"[feedback] Haptic effect {effect} triggered")
    except ImportError:
        print("[feedback] Adafruit DRV2605 library not installed — skipping haptic")
    except Exception as exc:
        print(f"[feedback] Haptic error: {exc}")


# ── Text-to-speech ────────────────────────────────────────────────────────────

def speak(text: str) -> None:
    """Synthesise speech via Piper TTS and play through ALSA (aplay).

    Piper writes a WAV file which aplay sends to the default output device.
    The temporary file is always cleaned up.
    """
    if not text:
        return

    tmp_fd, wav_path = tempfile.mkstemp(suffix=".wav")
    os.close(tmp_fd)

    try:
        subprocess.run(
            [PIPER_BINARY, "--model", PIPER_MODEL, "--output_file", wav_path],
            input=text.encode(),
            check=True,
            capture_output=True,
        )
        subprocess.run(["aplay", "-q", wav_path], check=True, capture_output=True)
        print(f"[feedback] Spoke: {text!r}")
    except FileNotFoundError:
        print("[feedback] piper or aplay not found — skipping TTS")
    except subprocess.CalledProcessError as exc:
        print(f"[feedback] TTS subprocess error: {exc.stderr.decode(errors='replace')}")
    finally:
        if os.path.exists(wav_path):
            os.unlink(wav_path)


# ── Display ───────────────────────────────────────────────────────────────────

def update_display(distortion_type: str, confidence: float, explanation: str) -> None:
    """Write a status card to the Waveshare 4.3" HDMI LCD.

    The display is driven as a standard framebuffer output — the terminal
    running on it will show this text.  Replace this stub with a pygame or
    tkinter UI for a graphical interface.
    """
    if not DISPLAY_ENABLED:
        return

    bar = "─" * 44
    print(
        f"\n{bar}\n"
        f"  Distortion : {distortion_type}\n"
        f"  Confidence : {confidence:.0%}\n"
        f"\n"
        f"  {explanation}\n"
        f"{bar}\n"
    )


# ── Orchestrator ──────────────────────────────────────────────────────────────

def deliver_feedback(classification) -> None:
    """Gate on confidence and dispatch haptic + audio feedback.

    Parameters
    ----------
    classification:
        A ``classifier.Classification`` instance.
    """
    update_display(
        classification.distortion_type,
        classification.confidence,
        classification.explanation,
    )

    if not classification.triggered:
        print("[feedback] Confidence below threshold — no haptic/audio feedback")
        return

    buzz()
    speak(classification.explanation)
