#!/usr/bin/env python3
"""Standalone CLI demo for empty-cart / empty-shelf detection using best.pt."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from shoplift_iot.pipeline_service.cart_monitor import CartMonitorManager


def main() -> None:
    parser = argparse.ArgumentParser(description="Chay nhan dien gio hang trong bang model best.pt")
    parser.add_argument("--source", default="0", help="Index webcam (0, 1...), duong dan video/anh, hoac URL RTSP/HTTP")
    parser.add_argument("--model", default="models/empty_cart/best.pt", help="Duong dan file trong so YOLO (.pt)")
    parser.add_argument("--conf", type=float, default=0.35, help="Nguong tin cậy (mac dinh 0.35)")
    parser.add_argument("--show", action="store_true", help="Hien cua so video/anh")
    parser.add_argument("--max-frames", type=int, default=0, help="Gioi han so frame (0 = khong gioi han)")
    args = parser.parse_args()

    mgr = CartMonitorManager(project_root=PROJECT_ROOT, model_path=args.model, conf_threshold=args.conf)

    src: str | int = int(args.source) if str(args.source).isdigit() else args.source
    if isinstance(src, str) and Path(src).suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp"):
        frame = cv2.imread(src)
        if frame is None:
            raise FileNotFoundError(f"Khong doc duoc anh: {src}")
        annotated, detections, inf_ms = mgr.detect_frame(frame)
        print(f"Ket qua: is_empty={len(detections) > 0}, count={len(detections)}, inf_ms={inf_ms:.1f}")
        for d in detections:
            print(" ", d)
        if args.show:
            cv2.imshow("empty_cart", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Khong mo duoc nguon: {args.source}")

    idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            idx += 1
            annotated, detections, inf_ms = mgr.detect_frame(frame)
            print(f"[Frame {idx}] is_empty={len(detections) > 0} | count={len(detections)} | {inf_ms:.1f} ms")
            if args.show:
                cv2.imshow("empty_cart", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if args.max_frames > 0 and idx >= args.max_frames:
                break
    finally:
        cap.release()
        if args.show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
