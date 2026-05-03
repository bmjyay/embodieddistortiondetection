from __future__ import annotations

import os
import json
import shutil
import struct
import subprocess
import tempfile
import textwrap
from pathlib import Path

from config import (
    AUDIO_FEEDBACK_MODE,
    AUDIO_OUTPUT_TARGET,
    AUDIO_OUTPUT_VOLUME,
    DISPLAY_ENABLED,
    DISPLAY_MODE,
    HAPTIC_EFFECT,
    PIPER_BINARY,
    PIPER_MODEL,
)
def buzz(effect: int = HAPTIC_EFFECT) -> None:
    try:
        import board
        import busio
        import adafruit_drv2605

        i2c = busio.I2C(board.SCL, board.SDA)
        drv = adafruit_drv2605.DRV2605(i2c)
        drv.sequence[0] = adafruit_drv2605.Effect(effect)
        drv.play()
        print(f"[feedback] Haptic effect {effect} triggered")
    except ImportError:
        print("[feedback] Adafruit DRV2605 library not installed - skipping haptic")
    except Exception as exc:
        print(f"[feedback] Haptic error: {exc}")
def _speak_with_piper(text: str, wav_path: str) -> bool:
    if not (Path(PIPER_BINARY).exists() and Path(PIPER_MODEL).exists()):
        return False

    subprocess.run(
        [PIPER_BINARY, "--model", PIPER_MODEL, "--output_file", wav_path],
        input=text.encode(),
        check=True,
        capture_output=True,
    )
    return True

def _speak_with_espeak(text: str, wav_path: str) -> bool:
    espeak = shutil.which("espeak-ng") or shutil.which("espeak")
    if not espeak:
        return False
    subprocess.run(
        [espeak, "-s", "155", "-w", wav_path, text],
        check=True,
        capture_output=True,
    )
    return True
def speak(text: str) -> None:
    text = " ".join(text.split())
    if not text:
        return
    tmp_fd, wav_path = tempfile.mkstemp(suffix=".wav")
    os.close(tmp_fd)

    try:
        if not _speak_with_piper(text, wav_path):
            if not _speak_with_espeak(text, wav_path):
                print("[feedback] No TTS engine found - skipping audio feedback")
                return
        _play_wav(wav_path)
        print(f"[feedback] Spoke: {text!r}")
    except FileNotFoundError:
        print("[feedback] aplay not found - skipping audio feedback")
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.decode(errors="replace") if exc.stderr else str(exc)
        print(f"[feedback] Audio feedback error: {stderr}")
    finally:
        if os.path.exists(wav_path):
            os.unlink(wav_path)
            
def _play_wav(wav_path: str) -> None:
    if shutil.which("wpctl"):
        subprocess.run(
            ["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "0"],
            check=False,
            capture_output=True,
        )
        subprocess.run(
            ["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", str(AUDIO_OUTPUT_VOLUME)],
            check=False,
            capture_output=True,
        )

    if shutil.which("pw-play"):
        command = ["pw-play", "--volume", str(AUDIO_OUTPUT_VOLUME)]
        if AUDIO_OUTPUT_TARGET:
            command.extend(["--target", AUDIO_OUTPUT_TARGET])
        command.append(wav_path)
        subprocess.run(command, check=True, capture_output=True)
        return
    subprocess.run(["aplay", "-q", wav_path], check=True, capture_output=True)

def _rgb565(red: int, green: int, blue: int) -> int:
    return ((red & 0xF8) << 8) | ((green & 0xFC) << 3) | (blue >> 3)

def _fb_info() -> tuple[int, int, int] | None:
    try:
        width_s, height_s = Path("/sys/class/graphics/fb0/virtual_size").read_text().strip().split(",")
        bpp = int(Path("/sys/class/graphics/fb0/bits_per_pixel").read_text().strip())
        return int(width_s), int(height_s), bpp
    except Exception:
        return None

def _draw_disc(buf: bytearray, width: int, height: int, cx: int, cy: int, radius: int, color: int) -> None:
    r2 = radius * radius
    for y in range(max(0, cy - radius), min(height, cy + radius + 1)):
        dy2 = (y - cy) * (y - cy)
        row = y * width * 2
        for x in range(max(0, cx - radius), min(width, cx + radius + 1)):
            if (x - cx) * (x - cx) + dy2 <= r2:
                offset = row + x * 2
                struct.pack_into("<H", buf, offset, color)

def _draw_mouth(
    buf: bytearray,
    width: int,
    height: int,
    cx: int,
    cy: int,
    radius: int,
    color: int,
    sad: bool,
) -> None:

    for x in range(cx - radius, cx + radius + 1):
        t = (x - cx) / radius
        curve = (1 - t * t) * radius * 0.35
        y = int(cy + radius * 0.55 - curve if sad else cy + radius * 0.35 + curve)
        for yy in range(y - 4, y + 5):
            for xx in range(x - 2, x + 3):
                if 0 <= xx < width and 0 <= yy < height:
                    struct.pack_into("<H", buf, (yy * width + xx) * 2, color)

def show_smiley(triggered: bool, confidence: float) -> None:
    if not DISPLAY_ENABLED:
        return
    if DISPLAY_MODE == "wayland":
        print("[display] Wayland display state updated")
        return
    info = _fb_info()
    if info is None:
        print("[display] Framebuffer not available - skipping smiley")
        return
    width, height, bpp = info
    if bpp != 16:
        print(f"[display] Unsupported framebuffer depth {bpp} - skipping smiley")
        return
    bg = _rgb565(18, 24, 32)
    face = _rgb565(255, 216, 76) if not triggered else _rgb565(255, 172, 76)
    ink = _rgb565(22, 24, 29)
    accent = _rgb565(84, 190, 120) if not triggered else _rgb565(238, 93, 80)
    buf = bytearray(struct.pack("<H", bg) * (width * height))
    cx, cy = width // 2, height // 2
    radius = min(width, height) // 4
    _draw_disc(buf, width, height, cx, cy, radius + 12, accent)
    _draw_disc(buf, width, height, cx, cy, radius, face)
    _draw_disc(buf, width, height, cx - radius // 3, cy - radius // 4, radius // 10, ink)
    _draw_disc(buf, width, height, cx + radius // 3, cy - radius // 4, radius // 10, ink)
    _draw_mouth(buf, width, height, cx, cy, radius // 2, ink, triggered)

    try:
        with open("/dev/fb0", "wb", buffering=0) as fb:
            fb.write(buf)
        print(f"[display] Smiley shown ({'distortion' if triggered else 'ok'}, confidence={confidence:.0%})")
    except PermissionError:
        print("[display] No permission to write /dev/fb0 - skipping smiley")
    except Exception as exc:
        print(f"[display] Smiley error: {exc}")

def update_display(distortion_type: str, confidence: float, explanation: str, triggered: bool = False) -> None:
    if not DISPLAY_ENABLED:
        return

    if DISPLAY_MODE == "wayland":
        _update_wayland_display(distortion_type, confidence, explanation, triggered)
    else:
        show_smiley(triggered, confidence)

    bar = "-" * 44
    wrapped = textwrap.fill(explanation, width=40, subsequent_indent="  ")
    print(
        f"\n{bar}\n"
        f"  Distortion : {distortion_type}\n"
        f"  Confidence : {confidence:.0%}\n"
        f"\n"
        f"  {wrapped}\n"
        f"{bar}\n"
    )
def _update_wayland_display(distortion_type: str, confidence: float, explanation: str, triggered: bool) -> None:
    state_path = Path(__file__).with_name(".display_state.json")
    state = {
        "distortion_type": distortion_type,
        "confidence": confidence,
        "explanation": explanation,
        "triggered": triggered,
    }
    try:
        state_path.write_text(json.dumps(state))
        _ensure_display_agent()
        print(f"[display] Wayland smiley updated ({'distortion' if triggered else 'ok'}, confidence={confidence:.0%})")
    except Exception as exc:
        print(f"[display] Wayland display error: {exc}")
def _ensure_display_agent() -> None:
    agent = Path(__file__).with_name("display_agent.py")
    if not agent.exists():
        print("[display] display_agent.py not found - skipping Wayland display")
        return
    check = subprocess.run(
        ["pgrep", "-f", str(agent)],
        check=False,
        capture_output=True,
        text=True,
    )
    if check.returncode == 0:
        return
    env = os.environ.copy()
    env.setdefault("XDG_RUNTIME_DIR", "/run/user/1000")
    env.setdefault("WAYLAND_DISPLAY", "wayland-0")
    env.setdefault("SDL_VIDEODRIVER", "wayland")
    log_path = Path(__file__).with_name("display_agent.log")
    log = log_path.open("ab")
    subprocess.Popen(
        ["python3", str(agent)],
        cwd=str(agent.parent),
        env=env,
        stdout=log,
        stderr=log,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
def _legacy_update_display(distortion_type: str, confidence: float, explanation: str, triggered: bool = False) -> None:
    show_smiley(triggered, confidence)

    bar = "-" * 44
    wrapped = textwrap.fill(explanation, width=40, subsequent_indent="  ")
    print(
        f"\n{bar}\n"
        f"  Distortion : {distortion_type}\n"
        f"  Confidence : {confidence:.0%}\n"
        f"\n"
        f"  {wrapped}\n"
        f"{bar}\n"
    )
def _audio_text(classification) -> str:
    if classification.triggered:
        return classification.explanation
    if AUDIO_FEEDBACK_MODE == "always":
        return classification.explanation or "No cognitive distortion detected."
    return ""

def deliver_feedback(classification) -> None:
    update_display(
        classification.distortion_type,
        classification.confidence,
        classification.explanation,
        classification.triggered,
    )
    audio_text = _audio_text(classification)
    if audio_text:
        speak(audio_text)

    if classification.triggered:
        buzz()
    else:
        print("[feedback] No distortion triggered - haptic feedback skipped")

