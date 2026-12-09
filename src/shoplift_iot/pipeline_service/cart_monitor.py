#!/usr/bin/env python3
"""Empty-cart / empty-shelf detection flow using custom YOLO model (best.pt)."""
from __future__ import annotations

import base64
import collections
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any

import cv2
import numpy as np

from shoplift_iot.pipeline_service.service import FreshFrameReader, create_placeholder_frame
from shoplift_iot.utils.hostenv import detect_best_webcam, is_rpi_or_arm, open_capture_with_fallback

logger = logging.getLogger("cart_monitor")


class CartMonitorManager:
    """Manage a dedicated video/image inference stream for empty cart/shelf detection."""

    def __init__(
        self,
        project_root: Path | str = ".",
        model_path: str | Path = "models/empty_cart/best.pt",
        conf_threshold: float | None = None,
        imgsz: int | None = None,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        mp = Path(model_path)
        if not mp.is_absolute():
            mp = self.project_root / mp
        if not mp.exists() and (self.project_root / "best.pt").exists():
            mp = self.project_root / "best.pt"
        # Tren Raspberry Pi / ARM, uu tien NCNN hoac ONNX neu da export san
        if is_rpi_or_arm():
            ncnn_dir = mp.parent / f"{mp.stem}_ncnn_model"
            onnx_file = mp.with_suffix(".onnx")
            if ncnn_dir.exists():
                mp = ncnn_dir
            elif onnx_file.exists():
                mp = onnx_file
        self.model_path = mp

        # Nap inference_config.json neu co (imgsz, conf, iou, augment)
        inf_cfg: dict[str, Any] = {}
        cfg_file = mp.parent / "inference_config.json"
        if cfg_file.exists():
            try:
                inf_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            except Exception:
                inf_cfg = {}

        default_conf = float(inf_cfg.get("conf", 0.259))
        self.conf_threshold = float(conf_threshold) if conf_threshold is not None else default_conf
        self.iou_threshold = float(inf_cfg.get("iou", 0.7))
        self.augment_image = bool(inf_cfg.get("augment", True))
        default_imgsz = 320 if is_rpi_or_arm() else int(inf_cfg.get("imgsz", 960))
        self.imgsz = int(imgsz) if imgsz is not None else default_imgsz

        self.model: Any | None = None
        self._model_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None

        self.is_running: bool = False
        self.state: str = "IDLE"  # IDLE, RUNNING, EMPTY_DETECTED, done, stopped, error
        self.source_info: dict[str, Any] = {}
        self.fps: float = 0.0
        self.inf_ms: float = 0.0
        self.is_empty: bool = False
        self.empty_count: int = 0
        self.max_conf: float = 0.0
        self.detections: list[dict[str, Any]] = []
        self.progress: float | None = None
        self.current_time_sec: float = 0.0
        self.duration_sec: float = 0.0
        self.loop: bool = True
        self.error_message: str | None = None

        self.latest_jpeg: bytes = create_placeholder_frame("Cho ket noi luong kiem tra gio hang...")
        self.history: collections.deque[dict[str, Any]] = collections.deque(maxlen=200)

    def _ensure_model_loaded(self) -> None:
        """Lazy-load the Ultralytics YOLO empty-cart model."""
        with self._model_lock:
            if self.model is not None:
                return
            if not self.model_path.exists():
                raise FileNotFoundError(f"Khong tim thay model gio hang trong: {self.model_path}")
            from ultralytics import YOLO

            logger.info("[cart] Dang nap model nhan dien gio hang trong tu %s...", self.model_path)
            self.model = YOLO(str(self.model_path))
            logger.info("[cart] Nap model thanh cong. Classes: %s", getattr(self.model, "names", {}))

    def detect_frame(
        self, frame: np.ndarray, augment: bool = False
    ) -> tuple[np.ndarray, list[dict[str, Any]], float]:
        """Run YOLO inference on one BGR frame and return (annotated_bgr, detections, inf_ms)."""
        self._ensure_model_loaded()
        t0 = time.perf_counter()
        results = self.model.predict(
            frame,
            imgsz=self.imgsz,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            augment=augment,
            verbose=False,
        )
        inf_ms = (time.perf_counter() - t0) * 1000.0

        annotated = frame.copy()
        detections: list[dict[str, Any]] = []
        names = getattr(self.model, "names", {0: "empty_shelf"}) or {0: "empty_shelf"}

        if results and len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            xyxy_list = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else np.asarray(boxes.xyxy)
            conf_list = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.asarray(boxes.conf)
            cls_list = boxes.cls.cpu().numpy() if hasattr(boxes.cls, "cpu") else np.asarray(boxes.cls)

            for box, conf_val, cls_val in zip(xyxy_list, conf_list, cls_list):
                x1, y1, x2, y2 = [int(round(v)) for v in box[:4]]
                conf_f = float(conf_val)
                cls_id = int(cls_val)
                raw_label = str(names.get(cls_id, "empty_shelf"))
                detections.append(
                    {
                        "bbox": [x1, y1, x2, y2],
                        "conf": round(conf_f, 4),
                        "class_id": cls_id,
                        "label": raw_label,
                    }
                )
                # Draw orange-red bounding box for empty cart/shelf
                color = (0, 120, 255)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                tag = f"TRONG ({conf_f:.2f})"
                (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                ty1 = max(0, y1 - th - 10)
                cv2.rectangle(annotated, (x1, ty1), (x1 + tw + 10, y1), color, -1)
                cv2.putText(
                    annotated,
                    tag,
                    (x1 + 5, max(14, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

        # Draw compact status badge on top-left
        is_empty = len(detections) > 0
        badge_bg = (0, 80, 220) if is_empty else (34, 139, 34)
        badge_text = (
            f"GIO TRONG: {len(detections)} vung" if is_empty else "CO HANG / BINH THUONG"
        )
        (bw, bh), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        cv2.rectangle(annotated, (12, 12), (28 + bw, 24 + bh), badge_bg, -1)
        cv2.putText(
            annotated,
            badge_text,
            (20, 18 + bh),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        return annotated, detections, inf_ms

    def detect_image_bytes(self, image_bytes: bytes) -> dict[str, Any]:
        """Run single-image empty cart detection and return JSON + base64 JPEG."""
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Khong the giai ma file anh. Hay chon anh .jpg, .png, .webp hop le.")

        annotated, detections, inf_ms = self.detect_frame(frame, augment=self.augment_image)
        ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        img_b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""

        empty_count = len(detections)
        max_conf = max((d["conf"] for d in detections), default=0.0)
        return {
            "is_empty": empty_count > 0,
            "empty_count": empty_count,
            "max_conf": round(max_conf, 4),
            "detections": detections,
            "inf_ms": round(inf_ms, 1),
            "image_b64": f"data:image/jpeg;base64,{img_b64}" if img_b64 else "",
        }

    def start_source(
        self,
        source_type: str,
        path: str | None = None,
        index: int | str | None = None,
        url: str | None = None,
        pace: bool = True,
        loop: bool = True,
    ) -> dict[str, Any]:
        """Start background empty-cart video stream processing."""
        self._ensure_model_loaded()
        self.stop_source()

        stype = source_type.lower().strip()
        resolved_source: str | int
        if stype == "webcam":
            if index is not None and str(index).lower() not in ("auto", "none", ""):
                resolved_source = int(index)
            else:
                resolved_source = detect_best_webcam()
        elif stype == "file":
            raw_path = str(path or url or "")
            p = Path(raw_path)
            if not p.is_absolute():
                p = self.project_root / p
            if not p.exists():
                raise FileNotFoundError(f"Khong tim thay file video: {raw_path}")
            resolved_source = str(p)
        elif stype == "rtsp":
            resolved_source = str(url or path or "")
            if not resolved_source:
                raise ValueError("Nguon RTSP/HTTP thieu URL.")
        else:
            raise ValueError(f"Loai nguon khong ho tro: {source_type}")

        self.loop = bool(loop)
        with self._state_lock:
            self.is_running = True
            self.state = "RUNNING"
            self.source_info = {
                "type": stype,
                "source": resolved_source,
                "pace": bool(pace),
                "loop": self.loop,
            }
            self.fps = 0.0
            self.is_empty = False
            self.empty_count = 0
            self.max_conf = 0.0
            self.detections = []
            self.progress = 0.0 if stype == "file" else None
            self.current_time_sec = 0.0
            self.duration_sec = 0.0
            self.error_message = None
            self.history.clear()
            self._stop_event.clear()

        self._worker_thread = threading.Thread(
            target=self._run_loop,
            args=(resolved_source, stype, pace),
            daemon=True,
            name="cart-monitor-worker",
        )
        self._worker_thread.start()
        return {
            "status": "started",
            "source_type": stype,
            "source": str(resolved_source),
            "loop": self.loop,
        }

    def stop_source(self) -> dict[str, Any]:
        """Stop current empty-cart stream gracefully."""
        self._stop_event.set()
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=3.0)
            self._worker_thread = None

        with self._state_lock:
            self.is_running = False
            if self.state not in ("done", "error"):
                self.state = "stopped"

        with self._frame_lock:
            self.latest_jpeg = create_placeholder_frame("Luong kiem tra gio hang da dung")

        return {"status": "stopped", "state": self.state}

    def update_config(self, conf_threshold: float | None = None) -> dict[str, Any]:
        """Update detection confidence threshold."""
        with self._state_lock:
            if conf_threshold is not None:
                self.conf_threshold = max(0.05, min(0.95, float(conf_threshold)))
            return {"conf_threshold": self.conf_threshold}

    def get_status(self) -> dict[str, Any]:
        """Return snapshot of empty-cart detection stream status."""
        with self._state_lock:
            source_raw = str(self.source_info.get("source", ""))
            return {
                "running": self.is_running,
                "state": self.state,
                "source": source_raw,
                "source_name": Path(source_raw).name if source_raw else "",
                "source_type": self.source_info.get("type", ""),
                "fps": round(self.fps, 1),
                "inf_ms": round(self.inf_ms, 1),
                "conf_threshold": round(self.conf_threshold, 2),
                "is_empty": self.is_empty,
                "empty_count": self.empty_count,
                "max_conf": round(self.max_conf, 3),
                "detections": list(self.detections),
                "progress": self.progress,
                "current_time_sec": round(self.current_time_sec, 1),
                "duration_sec": round(self.duration_sec, 1),
                "loop": self.loop,
                "model_loaded": self.model is not None,
                "model_path": str(self.model_path),
                "error": self.error_message,
                "history": list(self.history)[-60:],
            }

    def _run_loop(self, source: str | int, source_type: str, pace: bool) -> None:
        """Background capture and YOLO empty-cart inference loop."""
        cap = open_capture_with_fallback(source, source_type)

        if not cap.isOpened():
            with self._state_lock:
                self.state = "error"
                self.is_running = False
                if source_type == "webcam" or source in (0, "0"):
                    self.error_message = (
                        "Khong tim thay Camera USB. Hay chay 'python scripts/stream_usb_cam.py' "
                        "tren may tinh hoac nhap URL RTSP/HTTP."
                    )
                else:
                    self.error_message = f"Khong the mo nguon video: {source}"
            with self._frame_lock:
                self.latest_jpeg = create_placeholder_frame("Loi: Khong mo duoc nguon video")
            return

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        if fps <= 0 or fps > 120:
            fps = 24.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        is_file = source_type == "file"

        if not is_file:
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            cap = FreshFrameReader(cap)

        frame_idx = 0
        t_start = time.monotonic()
        t_last_fps = t_start
        fps_counter = 0

        try:
            while not self._stop_event.is_set():
                t_frame_start = time.monotonic()
                ret, frame = cap.read()
                if not ret or frame is None:
                    if is_file and self.loop and total_frames > 0:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        frame_idx = 0
                        continue
                    elif not is_file:
                        time.sleep(0.05)
                        continue
                    else:
                        break

                frame_idx += 1
                fps_counter += 1
                video_t = (frame_idx / fps) if is_file else (time.monotonic() - t_start)

                annotated, detections, inf_ms = self.detect_frame(frame, augment=self.augment_image)
                empty_count = len(detections)
                max_conf = max((d["conf"] for d in detections), default=0.0)
                is_empty = empty_count > 0

                ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok:
                    with self._frame_lock:
                        self.latest_jpeg = buf.tobytes()

                now_mono = time.monotonic()
                if now_mono - t_last_fps >= 1.0:
                    cur_fps = fps_counter / (now_mono - t_last_fps)
                    fps_counter = 0
                    t_last_fps = now_mono
                else:
                    cur_fps = self.fps

                with self._state_lock:
                    was_empty = self.is_empty
                    self.fps = cur_fps
                    self.inf_ms = inf_ms
                    self.is_empty = is_empty
                    self.empty_count = empty_count
                    self.max_conf = max_conf
                    self.detections = detections
                    self.state = "EMPTY_DETECTED" if is_empty else "RUNNING"
                if is_empty and not was_empty:
                    logger.info(
                        "[THÔNG BÁO NHÂN VIÊN] Giỏ/kệ hàng hết hàng, cần bổ sung! (so_vung=%d, max_conf=%.2f)",
                        empty_count,
                        max_conf,
                    )
                    self.current_time_sec = video_t
                    if is_file and total_frames > 0:
                        self.duration_sec = total_frames / fps
                        self.progress = min(1.0, frame_idx / total_frames)
                    self.history.append(
                        {
                            "t": round(video_t, 1),
                            "empty_count": empty_count,
                            "max_conf": round(max_conf, 3),
                        }
                    )

                if pace and is_file:
                    elapsed = time.monotonic() - t_frame_start
                    target_dt = 1.0 / fps
                    if elapsed < target_dt:
                        time.sleep(target_dt - elapsed)
                elif not is_file:
                    time.sleep(0.005)
        except Exception as exc:
            logger.exception("[cart] Loi trong vong lap nhan dien gio hang: %s", exc)
            with self._state_lock:
                self.state = "error"
                self.error_message = str(exc)
        finally:
            cap.release()
            with self._state_lock:
                self.is_running = False
                if self.state not in ("error", "stopped"):
                    self.state = "done"
