#!/usr/bin/env python3
"""Node Edge tren Raspberry Pi 4 (toi uu do tre thap):
- Luong 1 (doc camera + phat MJPEG): chay doc lap, KHONG bao gio bi chan boi YOLO -> hinh muot 20-30 FPS.
- Luong 2 (YOLO detect nen): chay bat dong bo dinh ky (--detect-interval), cap nhat GET /edge/status.
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time

import cv2


def resolve_edge_model(model_arg: str) -> str:
    """Uu tien ban NCNN/ONNX neu co san de dat toc do cao nhat tren Pi 4."""
    p = Path(model_arg)
    ncnn_dir = p.parent / f"{p.stem}_ncnn_model"
    onnx_file = p.with_suffix(".onnx")
    if ncnn_dir.exists():
        return str(ncnn_dir)
    if onnx_file.exists():
        return str(onnx_file)
    return str(p)


class EdgeCameraNode:
    """Doc camera, phat MJPEG do tre thap va chay YOLO detect o luong rieng."""

    def __init__(
        self,
        source: str = "0",
        model_path: str = "models/yolov8n.pt",
        imgsz: int = 320,
        conf: float = 0.30,
        detect_interval: float = 0.5,
        enable_detect: bool = True,
        width: int = 640,
        height: int = 480,
        fps: int = 25,
        jpeg_quality: int = 55,
    ) -> None:
        self.source = int(source) if str(source).isdigit() else source
        self.model_path = resolve_edge_model(model_path)
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.detect_interval = max(0.05, float(detect_interval))
        self.enable_detect = bool(enable_detect)
        self.width = int(width)
        self.height = int(height)
        self.target_fps = int(fps)
        self.jpeg_quality = max(25, min(90, int(jpeg_quality)))

        self.running = False
        self.latest_jpeg: bytes | None = None
        self.latest_seq: int = 0
        self._latest_frame = None
        self._frame_lock = threading.Lock()
        self.cond = threading.Condition()
        self._cap_thread: threading.Thread | None = None
        self._det_thread: threading.Thread | None = None

        self.status_lock = threading.Lock()
        self.edge_status = {
            "people_count": 0,
            "person_present": False,
            "fps": 0.0,
            "det_ms": 0.0,
            "model": self.model_path if self.enable_detect else "disabled",
            "imgsz": self.imgsz,
        }

    def start(self) -> None:
        backend = cv2.CAP_V4L2 if sys.platform.startswith("linux") and isinstance(self.source, int) else cv2.CAP_ANY
        cap = cv2.VideoCapture(self.source, backend)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.source)
        # Tu dong do sang /dev/video1..4 neu cam USB doi chi so khi rut ra cam lai
        if not cap.isOpened() and isinstance(self.source, int):
            for alt_idx in (0, 1, 2, 3, 4):
                if alt_idx == self.source:
                    continue
                alt_cap = cv2.VideoCapture(alt_idx, backend)
                if alt_cap.isOpened():
                    ret, _ = alt_cap.read()
                    if ret:
                        print(f"[RPi4 Edge] Khong mo duoc index {self.source}, tu chuyen sang camera index {alt_idx}")
                        self.source = alt_idx
                        cap = alt_cap
                        break
                alt_cap.release()
        if not cap.isOpened():
            raise RuntimeError(f"Khong mo duoc camera/nguon video: {self.source}")

        if isinstance(self.source, int):
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.target_fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.running = True
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]

        def _capture_loop() -> None:
            fps_cnt = 0
            t_fps = time.monotonic()
            while self.running:
                ret, frame = cap.read()
                if not ret or frame is None:
                    if isinstance(self.source, str) and Path(self.source).exists():
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    time.sleep(0.01)
                    continue

                if self.enable_detect:
                    with self._frame_lock:
                        self._latest_frame = frame

                ok, buf = cv2.imencode(".jpg", frame, encode_params)
                if ok:
                    with self.cond:
                        self.latest_jpeg = buf.tobytes()
                        self.latest_seq += 1
                        self.cond.notify_all()

                fps_cnt += 1
                now = time.monotonic()
                if now - t_fps >= 1.0:
                    cur_fps = fps_cnt / (now - t_fps)
                    fps_cnt = 0
                    t_fps = now
                    with self.status_lock:
                        self.edge_status["fps"] = round(cur_fps, 1)

            cap.release()

        def _detect_loop() -> None:
            from ultralytics import YOLO

            model = YOLO(self.model_path)
            while self.running:
                t_start = time.monotonic()
                with self._frame_lock:
                    fr = None if self._latest_frame is None else self._latest_frame.copy()
                if fr is None:
                    time.sleep(0.05)
                    continue

                t0 = time.perf_counter()
                res = model.predict(
                    fr,
                    classes=[0],
                    conf=self.conf,
                    imgsz=self.imgsz,
                    verbose=False,
                )[0]
                det_ms = (time.perf_counter() - t0) * 1000.0
                people = int(len(res.boxes)) if res.boxes is not None else 0

                with self.status_lock:
                    self.edge_status["people_count"] = people
                    self.edge_status["person_present"] = people > 0
                    self.edge_status["det_ms"] = round(det_ms, 1)

                spare = self.detect_interval - (time.monotonic() - t_start)
                if spare > 0:
                    time.sleep(spare)

        self._cap_thread = threading.Thread(target=_capture_loop, daemon=True, name="rpi4-cap")
        self._cap_thread.start()
        if self.enable_detect:
            self._det_thread = threading.Thread(target=_detect_loop, daemon=True, name="rpi4-det")
            self._det_thread.start()

    def stop(self) -> None:
        self.running = False
        if self._cap_thread is not None:
            self._cap_thread.join(timeout=2.0)
        if self._det_thread is not None:
            self._det_thread.join(timeout=2.0)


class EdgeHTTPHandler(BaseHTTPRequestHandler):
    node: EdgeCameraNode | None = None

    def log_message(self, format: str, *args: object) -> None:
        pass

    def do_GET(self) -> None:
        node = self.node
        if node is None:
            self.send_error(503)
            return

        if self.path in ("/edge/status", "/status"):
            with node.status_lock:
                payload = json.dumps(node.edge_status).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        if self.path in ("/stream.mjpg", "/video", "/"):
            self.send_response(200)
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            last_seq = -1
            try:
                while node.running:
                    with node.cond:
                        if node.latest_seq == last_seq:
                            node.cond.wait(timeout=0.05)
                        if node.latest_seq == last_seq or not node.latest_jpeg:
                            continue
                        jpg = node.latest_jpeg
                        last_seq = node.latest_seq

                    part = (
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(jpg)).encode("ascii")
                        + b"\r\n\r\n"
                        + jpg
                        + b"\r\n"
                    )
                    self.wfile.write(part)
            except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
                pass
            return

        self.send_error(404)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chay YOLO detect (async) + MJPEG muot tren Raspberry Pi 4")
    parser.add_argument("--source", default="0", help="Index camera (0, 1...) hoac file video")
    parser.add_argument("--model", default="models/yolov8n.pt", help="Model YOLO detect tren Pi 4")
    parser.add_argument("--imgsz", type=int, default=320, help="Kich thuoc anh detect (320 cho Pi 4)")
    parser.add_argument("--conf", type=float, default=0.30, help="Nguong detect nguoi")
    parser.add_argument("--detect-interval", type=float, default=0.5, help="Chu ky chay YOLO nen (giay, mac dinh 0.5)")
    parser.add_argument("--stride", type=int, default=2, help="(Tuong thich cu, khong chan luong hinh)")
    parser.add_argument("--no-detect", action="store_true", help="Chi phat luong camera 25-30 FPS, tat YOLO tren Pi")
    parser.add_argument("--width", type=int, default=640, help="Chieu rong khung hinh (480 hoac 640)")
    parser.add_argument("--height", type=int, default=480, help="Chieu cao khung hinh (360 hoac 480)")
    parser.add_argument("--quality", type=int, default=55, help="Chat luong JPEG 25-90 (mac dinh 55 de giam lag)")
    parser.add_argument("--port", type=int, default=8554, help="Cong phat MJPEG ve Laptop")
    args = parser.parse_args()

    node = EdgeCameraNode(
        source=args.source,
        model_path=args.model,
        imgsz=args.imgsz,
        conf=args.conf,
        detect_interval=args.detect_interval,
        enable_detect=not args.no_detect,
        width=args.width,
        height=args.height,
        jpeg_quality=args.quality,
    )
    node.start()
    EdgeHTTPHandler.node = node
    server = ThreadingHTTPServer(("0.0.0.0", args.port), EdgeHTTPHandler)
    server.daemon_threads = True
    print(f"[RPi4 Edge] Dang phat luong MJPEG ({args.width}x{args.height}, q={args.quality}) tai http://0.0.0.0:{args.port}/stream.mjpg")
    print(f"[RPi4 Edge] Trang thai detect: http://0.0.0.0:{args.port}/edge/status")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        server.server_close()


if __name__ == "__main__":
    main()
