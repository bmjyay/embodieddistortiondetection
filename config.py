MIC_DEVICE_INDEX = 1
MIC_ALSA_DEVICE = "plughw:CARD=Device,DEV=0"
SAMPLE_RATE = 16000
CHANNELS = 1
CHUNK_SIZE = 1024

SILENCE_THRESHOLD = 4000

SILENCE_DURATION = 0.7

MIN_UTTERANCE_DURATION = 0.5

WHISPER_MODEL = "base"
CONFIDENCE_THRESHOLD = 0.65
CLAUDE_MODEL = "claude-opus-4-6"
I2C_BUS = 1
DRV2605_ADDR = 0x5A
HAPTIC_EFFECT = 1
# eek so gona have to put  apause on haptic, drv2605
AUDIO_FEEDBACK_MODE = "always"
AUDIO_OUTPUT_TARGET = "alsa_output.platform-107c701400.hdmi.hdmi-stereo"
AUDIO_OUTPUT_VOLUME = 1.0

PIPER_BINARY = "/usr/local/bin/piper"
PIPER_MODEL = "/home/pi/models/en_US-lessac-medium.onnx"

DB_PATH = "events.db"

DISPLAY_ENABLED = True
DISPLAY_MODE = "wayland"

