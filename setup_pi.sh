#!/usr/bin/env bash
# setup_pi.sh - One-time lightweight setup on Raspberry Pi
set -euo pipefail
cd "$(dirname "$0")"

echo "==> 1/3 Installing OS packages (Pillow / camera / venv)"
sudo apt-get update
sudo apt-get install -y python3-venv python3-pip python3-pil python3-numpy libopenblas0

echo "==> 2/3 Creating .venv_pi"
python3 -m venv .venv_pi --system-site-packages
# shellcheck disable=SC1091
source .venv_pi/bin/activate
python -m pip install --upgrade pip

echo "==> 3/3 Installing TFLite runtime + Flask"
if ! pip install ai-edge-litert; then
    echo "ai-edge-litert wheel unavailable on this arch, falling back to tflite-runtime..."
    pip install tflite-runtime
fi
pip install flask pillow numpy

echo
echo "Raspberry Pi setup complete!"
echo "Test single image:  source .venv_pi/bin/activate && python deploy_pi.py --image sample.png"
echo "Start web UI:       source .venv_pi/bin/activate && python deploy_pi.py --web"
