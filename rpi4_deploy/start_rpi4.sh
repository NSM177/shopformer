#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

PY="python3"
if [ -x ".venv_pi/bin/python3" ]; then
  PY=".venv_pi/bin/python3"
fi

# Tu dong export yolov8n sang NCNN (imgsz=320) lan dau de chay nhanh nhat tren Pi 4
if [ ! -d "yolov8n_ncnn_model" ]; then
  echo "[RPi4] Dang export yolov8n.pt sang NCNN (imgsz=320)..."
  "$PY" -c "from ultralytics import YOLO; YOLO('yolov8n.pt').export(format='ncnn', imgsz=320)"
fi

echo "[RPi4] Dang khoi chay node Camera + YOLO detect tai cong 8554..."
"$PY" rpi4_edge_camera.py --source 0 --model yolov8n.pt --imgsz 320 --stride 2 --port 8554
