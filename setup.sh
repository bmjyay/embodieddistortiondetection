#!/usr/bin/env bash
# setup.sh — Raspberry Pi 5 first-time setup for Embodied Distortion Detection
# Run once after a fresh Raspberry Pi OS install.
set -euo pipefail

echo "════════════════════════════════════════════════════════"
echo "  Embodied Distortion Detection — Pi 5 Setup"
echo "════════════════════════════════════════════════════════"

# ── System packages ───────────────────────────────────────────────────────────
sudo apt-get update -y
sudo apt-get install -y \
    python3-pip python3-dev python3-venv \
    portaudio19-dev \
    libsndfile1 \
    ffmpeg \
    alsa-utils \
    i2c-tools \
    sqlite3

# ── Enable I2C (for DRV2605L haptic driver) ───────────────────────────────────
echo "Enabling I2C interface…"
sudo raspi-config nonint do_i2c 0

# Verify device appears
echo "I2C devices found:"
sudo i2cdetect -y 1 || echo "(no I2C devices detected yet — check wiring)"

# ── Python virtual environment ────────────────────────────────────────────────
VENV_DIR="$HOME/venv/distortion"
python3 -m venv "$VENV_DIR"
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

pip install --upgrade pip wheel
pip install -r requirements.txt

# ── spaCy language model ──────────────────────────────────────────────────────
python3 -m spacy download en_core_web_sm

# ── NLTK data ─────────────────────────────────────────────────────────────────
python3 -c "
import nltk
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
nltk.download('stopwords')
"

# ── Adafruit CircuitPython libraries (haptic driver) ─────────────────────────
pip install adafruit-circuitpython-drv2605 adafruit-blinka

# ── Piper TTS ─────────────────────────────────────────────────────────────────
PIPER_VERSION="1.2.0"
PIPER_ARCH="arm64"
PIPER_TAR="piper_${PIPER_ARCH}.tar.gz"
PIPER_URL="https://github.com/rhasspy/piper/releases/download/v${PIPER_VERSION}/${PIPER_TAR}"

echo ""
echo "Download Piper TTS manually if the URL below fails (GitHub release):"
echo "  $PIPER_URL"
echo "Then run:"
echo "  sudo tar -xzf $PIPER_TAR -C /usr/local/"
echo "  mkdir -p /home/pi/models"
echo "  # Download a .onnx voice model from https://huggingface.co/rhasspy/piper-voices"
echo "  # e.g. en_US-lessac-medium.onnx → /home/pi/models/"
echo ""

# ── Waveshare 4.3" HDMI LCD ───────────────────────────────────────────────────
# The display works as a standard framebuffer — no driver install needed.
# If using HDMI: connect before boot.  Set resolution in /boot/config.txt:
#   hdmi_group=2
#   hdmi_mode=87
#   hdmi_cvt 800 480 60 6 0 0 0
echo "Waveshare display: edit /boot/config.txt if you need 800×480 @ 60Hz."
echo "  hdmi_group=2"
echo "  hdmi_mode=87"
echo "  hdmi_cvt 800 480 60 6 0 0 0"

# ── Microphone device index ───────────────────────────────────────────────────
echo ""
echo "── Microphone setup ──────────────────────────────────────"
echo "Run the following to find your Tonor mic card number:"
echo "  arecord -l"
echo "Look for 'Tonor' or your USB mic. Note the number before the colon."
echo "Set MIC_DEVICE_INDEX in config.py to that number."

# ── API key reminder ──────────────────────────────────────────────────────────
echo ""
echo "════════════════════════════════════════════════════════"
echo "  Setup complete!"
echo ""
echo "  Before running the pipeline, set your API key:"
echo "    export ANTHROPIC_API_KEY=sk-ant-..."
echo ""
echo "  Activate the venv and start the system:"
echo "    source $VENV_DIR/bin/activate"
echo "    python3 pipeline.py"
echo "════════════════════════════════════════════════════════"
