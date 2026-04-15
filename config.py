# config.py — Central configuration for Embodied Distortion Detection
# Edit these values to tune the system for your specific hardware and study.

# ── Microphone ───────────────────────────────────────────────────────────────
# Run `arecord -l` on the Pi, find the line for your Tonor mic, and put the
# card number (the digit before the colon) here.
MIC_DEVICE_INDEX = 1
SAMPLE_RATE = 16000   # Hz — Whisper expects 16 kHz mono audio
CHANNELS = 1
CHUNK_SIZE = 1024

# ── Voice Activity Detection ──────────────────────────────────────────────────
# RMS amplitude below which audio is treated as silence.
# Quiet room: ~500.  Noisy environment: raise to 800–1200.
SILENCE_THRESHOLD = 500
# Seconds of continuous silence that mark the end of an utterance.
SILENCE_DURATION = 1.5
# Utterances shorter than this are discarded as noise.
MIN_UTTERANCE_DURATION = 0.5

# ── Whisper ASR ───────────────────────────────────────────────────────────────
# "tiny" is fastest (~32x real-time on Pi 5); "base" is more accurate (~16x).
WHISPER_MODEL = "base"

# ── Classification ────────────────────────────────────────────────────────────
# The most important study parameter.  Below this confidence no haptic fires.
# Start at 0.65 and calibrate against your scripted corpus.
CONFIDENCE_THRESHOLD = 0.65
CLAUDE_MODEL = "claude-opus-4-6"

# ── Haptic Feedback ───────────────────────────────────────────────────────────
I2C_BUS = 1           # Pi's default I2C bus
DRV2605_ADDR = 0x5A   # Default I2C address for DRV2605L
# DRV2605 library waveform effect ID.  1 = Strong Click 100%.
# See Adafruit docs for the full 123-effect library.
HAPTIC_EFFECT = 1

# ── Piper TTS ─────────────────────────────────────────────────────────────────
PIPER_BINARY = "/usr/local/bin/piper"
PIPER_MODEL = "/home/pi/models/en_US-lessac-medium.onnx"

# ── Database ──────────────────────────────────────────────────────────────────
DB_PATH = "events.db"

# ── Display ───────────────────────────────────────────────────────────────────
DISPLAY_ENABLED = True
