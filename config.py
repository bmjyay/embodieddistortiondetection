# config.py — cntral configuration for Embodied Distortion Detection
# mic
# for setup later: will run `arecord -l` on the Pi, find the line for Tonor mic, and put the
# card number (the digit before the colon) here.

MIC_DEVICE_INDEX = 1
SAMPLE_RATE = 16000   # Hz (whisper expects 16 kHz mono audio)
CHANNELS = 1
CHUNK_SIZE = 1024

# voice
SILENCE_THRESHOLD = 500
# seconds of cont silence
SILENCE_DURATION = 1.5
# Utterances shorter than this are disvared (noise)
MIN_UTTERANCE_DURATION = 0.5

WHISPER_MODEL = "base"

# classification
CONFIDENCE_THRESHOLD = 0.65
CLAUDE_MODEL = "claude-opus-4-6"

# haptic feedback
I2C_BUS = 1           # default val for pi I2C bus
DRV2605_ADDR = 0x5A   # default I2C address for DRV2605L --> come back!
HAPTIC_EFFECT = 1

# TTS piper
PIPER_BINARY = "/usr/local/bin/piper"
PIPER_MODEL = "/home/pi/models/en_US-lessac-medium.onnx"

# DB

DB_PATH = "events.db"

# display 
DISPLAY_ENABLED = True
