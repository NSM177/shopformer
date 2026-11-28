#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${ROOT_DIR}/.venv-edge"
export PIP_NO_CACHE_DIR="${PIP_NO_CACHE_DIR:-1}"

if [[ "$(uname -m)" != "aarch64" ]]; then
    echo "Warning: Raspberry Pi OS 64-bit (aarch64) is recommended." >&2
fi

sudo apt-get update
sudo apt-get install -y ffmpeg python3-venv python3-dev libglib2.0-0 libgl1

python3 -m venv "${VENV_DIR}"
"${VENV_DIR}/bin/python" -m pip install --upgrade pip setuptools wheel
"${VENV_DIR}/bin/python" -m pip install \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple \
    "torch==2.9.1+cpu" \
    "torchvision==0.24.1"
"${VENV_DIR}/bin/python" -m pip install \
    --constraint "${ROOT_DIR}/edge/constraints-pi.txt" \
    -r "${ROOT_DIR}/edge/requirements-pi.txt"
"${VENV_DIR}/bin/python" -c "import cv2, numpy, requests, torch, ultralytics, yaml; assert torch.version.cuda is None, 'Expected CPU-only PyTorch'; print('Pi edge dependencies OK (CPU-only PyTorch)')"

echo
echo "Install complete. From the project directory, set the server and token, then run:"
echo "  export SERVER_URL=http://<SERVER-LAN-IP>:8001"
echo "  export EDGE_API_TOKEN='<same-token-as-server>'"
echo "  bash ${ROOT_DIR}/edge/run_pi_camera.sh"
