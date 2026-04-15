#!/usr/bin/env bash
set -euo pipefail

echo "════════════════════════════════════════════════════════"
echo "  Embodied Distortion Detection — Pi 5 Setup"
echo "════════════════════════════════════════════════════════"

# packages
sudo apt-get update -y
sudo apt-get install -y \
    python3-pip python3-dev python3-venv \
    portaudio19-dev \
    libsndfile1 \
    ffmpeg \
    alsa-utils \
    i2c-tools \
    sqlite3

#  enable the I2for DRV2605L haptic driver
echo "Enabling I2C interface…"
sudo raspi-config nonint do_i2c 0

# verifying that the device appears
echo "I2C devices found:"
sudo i2cdetect -y 1 || echo "(no I2C devices detected yet — check wiring)"

# py vir env
VENV_DIR="$HOME/venv/distortion"
python3 -m venv "$VENV_DIR"
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

pip install --upgrade pip wheel
pip install -r requirements.txt

#spaCy model for language
python3 -m spacy download en_core_web_sm

python3 -c "
import nltk
nltk.download('punkt')
nltk.download('averaged_perceptron_tagger')
nltk.download('stopwords')
"

# adafruit libraries for haptic driver
pip install adafruit-circuitpython-drv2605 adafruit-blinka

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

# waveshaer
echo "Waveshare display: edit /boot/config.txt if you need 800×480 @ 60Hz."
echo "  hdmi_group=2"
echo "  hdmi_mode=87"
echo "  hdmi_cvt 800 480 60 6 0 0 0"

echo ""
echo "── Microphone setup ──────────────────────────────────────"
echo "Run the following to find your Tonor mic card number:"
echo "  arecord -l"
echo "Look for 'Tonor' or your USB mic. Note the number before the colon."
echo "Set MIC_DEVICE_INDEX in config.py to that number."

# API ke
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
