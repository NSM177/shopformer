#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -z "${SERVER_URL:-}" ]]; then
    echo "Set SERVER_URL to the pipeline server URL, for example http://192.168.1.20:8001." >&2
    exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
    echo "ffmpeg is required. Run bash edge/install_pi.sh first." >&2
    exit 1
fi

SERVER_HOST="$(python3 -c 'from urllib.parse import urlsplit; import sys; print(urlsplit(sys.argv[1]).hostname or "")' "$SERVER_URL")"
if [[ -z "$SERVER_HOST" ]]; then
    echo "Could not determine the server host from SERVER_URL." >&2
    exit 1
fi
case "$SERVER_HOST" in
    *:*) SERVER_HOST="[$SERVER_HOST]" ;;
esac

CAM_ID="${CAM_ID:-cam_01}"
CAMERA_DEVICE="${CAMERA_DEVICE:-/dev/video0}"
CAMERA_WIDTH="${CAMERA_WIDTH:-640}"
CAMERA_HEIGHT="${CAMERA_HEIGHT:-480}"
CAMERA_FPS="${CAMERA_FPS:-15}"
YOLO_IMGSZ="${YOLO_IMGSZ:-320}"
TORCH_THREADS="${TORCH_THREADS:-3}"
RTSP_URL="rtsp://${SERVER_HOST}:8555/${CAM_ID}"

echo "============================================================"
echo "Khởi động Pi Edge: YOLOv8 trên Pi + Vẽ Bounding Box trực tiếp"
echo "Camera source: $CAMERA_DEVICE"
echo "Camera size:   ${CAMERA_WIDTH}x${CAMERA_HEIGHT}"
echo "RTSP Stream:   $RTSP_URL"
echo "Pipeline API:  $SERVER_URL"
echo "YOLO imgsz:    $YOLO_IMGSZ | Torch threads: $TORCH_THREADS"
echo "============================================================"

exec "${ROOT_DIR}/.venv-edge/bin/python" "${ROOT_DIR}/edge/pi_edge.py" \
    --server "$SERVER_URL" \
    --source "$CAMERA_DEVICE" \
    --camera-width "$CAMERA_WIDTH" \
    --camera-height "$CAMERA_HEIGHT" \
    --rtsp-out "$RTSP_URL" \
    --stream-fps "$CAMERA_FPS" \
    --cam-id "$CAM_ID" \
    --store-id "${STORE_ID:-store_01}" \
    --preview-fps "${PREVIEW_FPS:-1}" \
    --imgsz "$YOLO_IMGSZ" \
    --torch-threads "$TORCH_THREADS" \
    "$@"