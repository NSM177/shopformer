"""Tiện ích môi trường máy chủ: nhận diện Raspberry Pi/ARM và chọn nguồn webcam.

Dùng chung cho pipeline trộm cắp, luồng giỏ hàng trống và VideoMAE Predictor.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
import platform
import sys

import cv2

logger = logging.getLogger("hostenv")

# Cầu nối camera từ máy host (scripts/stream_usb_cam.py hoặc rpi4_edge_camera.py)
HOST_WEBCAM_BRIDGE_URLS: tuple[str, ...] = (
    "http://host.docker.internal:8554/stream.mjpg",
    "http://172.17.0.1:8554/stream.mjpg",
    "http://localhost:8554/stream.mjpg",
)


def is_rpi_or_arm() -> bool:
    """True nếu chạy trên Raspberry Pi / ARM hoặc bật biến môi trường RPI_MODE=1."""
    if os.environ.get("RPI_MODE", "").strip().lower() in ("1", "true", "yes"):
        return True
    if platform.machine().lower() in ("aarch64", "armv7l", "arm64"):
        return True
    try:
        dt = Path("/proc/device-tree/model")
        return dt.exists() and "raspberry pi" in dt.read_text(errors="ignore").lower()
    except Exception:
        return False


def _first_readable(candidates, backend=None):
    """Trả về nguồn đầu tiên đọc được 1 frame, hoặc None."""
    for src in candidates:
        try:
            cap = cv2.VideoCapture(src) if backend is None else cv2.VideoCapture(src, backend)
            ok = cap.isOpened() and cap.read()[0]
            cap.release()
            if ok:
                return src
        except Exception:
            continue
    return None


def detect_best_webcam() -> str | int:
    """Ưu tiên cầu nối host (8554) -> camera USB ngoài (1, 2) -> camera laptop (0)."""
    url = _first_readable(HOST_WEBCAM_BRIDGE_URLS)
    if url is not None:
        logger.info("[webcam] Đã kết nối luồng camera máy tính: %s", url)
        return url

    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
    idx = _first_readable((1, 2), backend)
    if idx is not None:
        logger.info("[webcam] Dùng Camera USB cắm ngoài (Index %d).", idx)
        return idx

    logger.info("[webcam] Dùng camera tích hợp laptop (Index 0).")
    return 0


def open_capture_with_fallback(source: str | int, source_type: str) -> cv2.VideoCapture:
    """Mở VideoCapture; nếu webcam lỗi thì thử các URL cầu nối host."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened() and (source_type == "webcam" or source in (0, "0")):
        for url in HOST_WEBCAM_BRIDGE_URLS:
            cap_fb = cv2.VideoCapture(url)
            if cap_fb.isOpened():
                logger.info("[capture] Nhận camera qua luồng host: %s", url)
                return cap_fb
    return cap
