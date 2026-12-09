#!/usr/bin/env python3
"""Pipeline Manager running VideoMAE + YOLO ByteTrack in background threads."""
from __future__ import annotations

import collections
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import queue
import threading
import time
from typing import Any

import cv2
import numpy as np

from shoplift_iot.alerting.state_machine import DecisionState, DecisionStateMachine
from shoplift_iot.config import load_app_config
from shoplift_iot.contracts import PersonPose
from shoplift_iot.utils.hostenv import detect_best_webcam, open_capture_with_fallback
from shoplift_iot.vision.person_clips import (
    PersonClipBuffer,
    PersonClipExtractor,
    PersonClipWindow,
    save_person_clip_mp4,
)
from shoplift_iot.vision.pose_track import load_tracker_from_config

try:
    from shoplift_iot.model.videomae_lite import Predictor
except ImportError:
    from videomae_lite import Predictor  # type: ignore

logger = logging.getLogger("pipeline_service")

AVAILABLE_MODELS: dict[str, dict[str, Any]] = {
    "tan": {
        "key": "tan",
        "name": "Model A",
        "bundle_dir": "models/videomae_tan",
        "description": "Model A (TanAlexanderlz - RGB Crop)",
    },
    "awais1718": {
        "key": "awais1718",
        "name": "Model B",
        "bundle_dir": "models/videomae_awais1718",
        "description": "Model B (Awais1718 - Kinetics Finetuned)",
    },
}


def verify_bundle_files(bundle_dir: Path | str) -> list[str]:
    """Check for required bundle files and return list of missing file names."""
    bpath = Path(bundle_dir)
    required = [
        bpath / "model" / "model.safetensors",
        bpath / "model" / "config.json",
        bpath / "preprocess.json",
        bpath / "calibration.json",
        bpath / "meta.json",
    ]
    missing = [p.name if p.parent == bpath else f"{p.parent.name}/{p.name}" for p in required if not p.exists()]
    return missing


def create_placeholder_frame(text: str = "Chưa có luồng video", width: int = 768, height: int = 432) -> bytes:
    """Generate a clean JPEG placeholder image when stream is not active."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:] = (15, 23, 42)  # Dark slate background #0f172a
    # Draw simple border
    cv2.rectangle(frame, (10, 10), (width - 10, height - 10), (51, 65, 85), 2)
    # Add text
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.8
    thickness = 2
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    tx = max(20, (width - tw) // 2)
    ty = max(40, (height + th) // 2)
    cv2.putText(frame, text, (tx, ty), font, font_scale, (148, 163, 184), thickness, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return buf.tobytes() if ok else b""


class FreshFrameReader:
    """Đảm bảo luôn đọc khung hình mới nhất từ luồng live camera, tự động bỏ qua các frame cũ bị ứ đọng."""

    def __init__(self, cap: Any) -> None:
        self.cap = cap
        self.latest_frame: np.ndarray | None = None
        self.running = True
        self._lock = threading.Lock()
        self._cap_lock = threading.Lock()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        while self.running:
            try:
                with self._cap_lock:
                    if not self.running:
                        break
                    ret, frame = self.cap.read()
                if not ret or frame is None:
                    time.sleep(0.01)
                    continue
                with self._lock:
                    self.latest_frame = frame
            except Exception:
                time.sleep(0.05)
            time.sleep(0.002)

    def read(self) -> tuple[bool, np.ndarray | None]:
        with self._lock:
            if self.latest_frame is not None:
                return True, self.latest_frame.copy()
        for _ in range(25):
            time.sleep(0.02)
            with self._lock:
                if self.latest_frame is not None:
                    return True, self.latest_frame.copy()
        return False, None

    def release(self) -> None:
        self.running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        with self._cap_lock:
            try:
                self.cap.release()
            except Exception:
                pass

    def get(self, prop_id: int) -> float:
        return self.cap.get(prop_id)

    def set(self, prop_id: int, value: float) -> bool:
        return self.cap.set(prop_id, value)

    def isOpened(self) -> bool:
        return self.cap.isOpened()

    def release(self) -> None:
        self.running = False
        self.cap.release()


@dataclass
class _RunState:
    """Trạng thái dùng chung giữa luồng đọc frame và luồng chấm điểm trong một lần chạy."""

    fps: float
    clips_dir: Path
    sm: Any
    alert_topic: str
    smooth_w: int
    last_scores: dict[int, float] = field(default_factory=dict)
    last_actions: dict[int, str] = field(default_factory=dict)
    score_hist: dict[int, collections.deque] = field(default_factory=dict)
    alert_times: list[float] = field(default_factory=list)
    total_alerts: int = 0
    peak_score: float = 0.0
    peak_time: float = 0.0

    def summary(self) -> dict[str, Any]:
        return {
            "total_alerts": self.total_alerts,
            "peak_score": round(self.peak_score, 4),
            "peak_time_sec": self.peak_time,
            "alert_times": list(self.alert_times),
        }


class PipelineManager:
    """Manages video capture, inference, state machine, and streaming for one or more cameras."""

    def __init__(
        self,
        project_root: Path | None = None,
        bundle_dir: Path | str = "models/videomae_bundle",
        config_path: Path | str | None = None,
    ) -> None:
        self.project_root = project_root or Path(__file__).resolve().parent.parent.parent.parent
        self.bundle_dir = Path(bundle_dir if Path(bundle_dir).is_absolute() else self.project_root / bundle_dir)
        self.config_path = config_path

        # Verify bundle integrity
        missing = verify_bundle_files(self.bundle_dir)
        if missing:
            logger.warning("Bundle %s thiếu các file: %s", self.bundle_dir, missing)

        # M13: Log library versions at startup for audit & reproducibility
        try:
            import torch as _torch

            _tv = getattr(_torch, "__version__", "unknown")
        except Exception:
            _tv = "not_installed"
        try:
            import transformers as _tf

            _tfv = getattr(_tf, "__version__", "unknown")
        except Exception:
            _tfv = "not_installed"
        try:
            import ultralytics as _ul

            _ulv = getattr(_ul, "__version__", "unknown")
        except Exception:
            _ulv = "not_installed"
        _cvv = getattr(cv2, "__version__", "unknown")
        logger.info(
            "[env] Phiên bản thư viện khởi động: torch=%s | transformers=%s | ultralytics=%s | cv2=%s",
            _tv,
            _tfv,
            _ulv,
            _cvv,
        )

        self.cfg = load_app_config(self.config_path, project_root=self.project_root)
        if bool(self.cfg.alerting.get("auto_lock", False)):
            raise RuntimeError(
                "Vi phạm ràng buộc an toàn P0 (M17): auto_lock=True bị cấm tuyệt đối! "
                "Pipeline từ chối khởi động."
            )
        self.predictor: Any | None = None
        self.tracker: Any | None = None
        self._bundle_mtime: float = 0.0

        # Configurable parameters (use default.yaml overrides if specified, fallback to calibration.json)
        self.model_type: str = "videomae"
        self.active_model_key: str = "tan"
        self.model_name: str = AVAILABLE_MODELS["tan"]["name"]
        self.threshold: float = float(self.cfg.alerting.get("default_threshold", 0.55))
        self.consecutive_k: int = int(self.cfg.alerting.get("consecutive_windows_k", 2))
        self.smooth_windows: int = int(self.cfg.alerting.get("score_smooth_window", 2))
        self.cooldown_sec: float = float(self.cfg.alerting.get("cooldown_seconds", 10.0))
        self.wait_admin_sec: float = float(self.cfg.alerting.get("wait_admin_seconds", 30.0))
        self.det_conf: float = float(self.cfg.pose_track.get("conf_threshold", 0.35))
        self.overlay_polygons: bool = True
        self.loop: bool = True

        # Runtime state
        self._state_lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._inference_queue: queue.Queue[Any] = queue.Queue(maxsize=3)
        self._inference_thread: threading.Thread | None = None

        self.is_running: bool = False
        self.state: str = "IDLE"  # IDLE, RUNNING, SUSPECT, ALERT, WAIT_ADMIN, done, stopped, error
        self.source_info: dict[str, Any] = {}
        self.fps: float = 0.0
        self.inf_ms: float = 94.9
        self.proc_ms: float = 97.1
        self.people_count: int = 0
        self.progress: float | None = None
        self.current_time_sec: float = 0.0
        self.duration_sec: float = 0.0
        self.send_mqtt_alerts: bool = True
        self.window_score: float = 0.0
        self.streak: int = 0
        self.summary: dict[str, Any] = {}
        self.error_message: str | None = None

        self.latest_jpeg: bytes = create_placeholder_frame("Chờ kết nối nguồn video...")
        self.scores_history: collections.deque[dict[str, Any]] = collections.deque(maxlen=400)

        # MQTT
        self.mqtt_client: Any | None = None
        self.cam_id: str = "cam_01"
        self.store_id: str = "store_01"

    def _get_bundle_mtime(self) -> float:
        """Return max mtime of key bundle files to detect hot model updates."""
        mtimes = []
        for rel in ("model/model.safetensors", "preprocess.json", "calibration.json"):
            p = self.bundle_dir / rel
            if p.exists():
                mtimes.append(p.stat().st_mtime)
        return max(mtimes) if mtimes else 0.0

    def _ensure_models_loaded(self) -> None:
        """Lazy load or reload predictor if bundle files changed, and load YOLO tracker."""
        missing = verify_bundle_files(self.bundle_dir)
        if missing:
            raise FileNotFoundError(f"Thiếu file trong bundle {self.bundle_dir}: {', '.join(missing)}")

        cur_mtime = self._get_bundle_mtime()
        if self.predictor is None or cur_mtime > self._bundle_mtime:
            logger.info("Đang nạp VideoMAE bundle từ %s...", self.bundle_dir)
            self.predictor = Predictor(self.bundle_dir)
            self._bundle_mtime = cur_mtime
            cal = getattr(self.predictor, "cal", {}) or {}
            if "threshold" in cal:
                self.threshold = float(cal["threshold"])
            if "consecutive_k" in cal:
                self.consecutive_k = int(cal["consecutive_k"])
            if "smooth_windows" in cal:
                self.smooth_windows = max(1, int(cal["smooth_windows"]))

        if self.tracker is None:
            logger.info("Đang nạp tracker từ cấu hình...")
            self.tracker = load_tracker_from_config(self.cfg)
        if hasattr(self.tracker, "conf_threshold"):
            self.tracker.conf_threshold = self.det_conf

    def update_config(
        self,
        threshold: float | None = None,
        k: int | None = None,
        cooldown_sec: float | None = None,
        overlay_polygons: bool | None = None,
        send_mqtt_alerts: bool | None = None,
        det_conf: float | None = None,
        model_type: str | None = None,
        active_model: str | None = None,
    ) -> dict[str, Any]:
        """Update active detection thresholds, parameters, and selectable models."""
        with self._state_lock:
            if active_model is not None:
                m_key = active_model.lower().strip()
                if "awais" in m_key or m_key in ("b", "model b", "model_b"):
                    m_key = "awais1718"
                elif "tan" in m_key or m_key in ("a", "model a", "model_a"):
                    m_key = "tan"
                if m_key in AVAILABLE_MODELS and m_key != self.active_model_key:
                    self.active_model_key = m_key
                    m_info = AVAILABLE_MODELS[m_key]
                    self.bundle_dir = self.project_root / m_info["bundle_dir"]
                    self.model_name = m_info["name"]
                    logger.info("Chuyen sang mo hinh %s tu %s...", self.model_name, self.bundle_dir)
                    self.predictor = Predictor(self.bundle_dir)
                    cal = getattr(self.predictor, "cal", {}) or {}
                    if "threshold" in cal:
                        self.threshold = float(cal["threshold"])
                    self._bundle_mtime = self._get_bundle_mtime()
            if model_type is not None and model_type.lower() in ("slowfast", "videomae"):
                target_mtype = model_type.lower()
                if target_mtype != self.model_type:
                    self.model_type = target_mtype
                    self.predictor = None
                    self._ensure_models_loaded()
            if threshold is not None:
                self.threshold = max(0.01, min(0.99, float(threshold)))
            if k is not None:
                self.consecutive_k = max(1, int(k))
            if cooldown_sec is not None:
                self.cooldown_sec = max(1.0, float(cooldown_sec))
            if overlay_polygons is not None:
                self.overlay_polygons = bool(overlay_polygons)
            if send_mqtt_alerts is not None:
                self.send_mqtt_alerts = bool(send_mqtt_alerts)
            if det_conf is not None:
                self.det_conf = max(0.10, min(0.90, float(det_conf)))
                if self.tracker is not None and hasattr(self.tracker, "conf_threshold"):
                    self.tracker.conf_threshold = self.det_conf

            return {
                "threshold": self.threshold,
                "k": self.consecutive_k,
                "cooldown_sec": self.cooldown_sec,
                "overlay_polygons": self.overlay_polygons,
                "send_mqtt_alerts": self.send_mqtt_alerts,
                "det_conf": self.det_conf,
                "model_type": self.model_type,
                "active_model": self.active_model_key,
                "model_name": self.model_name,
            }

    def start_source(
        self,
        source_type: str,
        path: str | int | None = None,
        index: int | None = None,
        url: str | None = None,
        cam_id: str = "cam_01",
        store_id: str = "store_01",
        pace: bool = True,
        loop: bool = True,
    ) -> dict[str, Any]:
        """Start video stream capture and inference on the given source."""
        # Resolve & validate source value before loading heavy models or stopping active run
        resolved_source: str | int
        stype = source_type.lower()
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
                raise FileNotFoundError(f"Không tìm thấy file video: {raw_path}")
            resolved_source = str(p)
        elif stype == "rtsp":
            resolved_source = str(url or path or "")
            if not resolved_source:
                raise ValueError("Nguồn RTSP thiếu URL.")
        else:
            raise ValueError(f"Loại nguồn không hỗ trợ: {source_type}")

        self._ensure_models_loaded()

        # Stop any active run
        self.stop_source()

        self.cam_id = str(cam_id or "cam_01")
        self.store_id = str(store_id or "store_01")
        self.loop = bool(loop)

        with self._state_lock:
            self.is_running = True
            self.state = "RUNNING"
            self.source_info = {
                "type": stype,
                "source": resolved_source,
                "cam_id": self.cam_id,
                "store_id": self.store_id,
                "pace": bool(pace),
                "loop": self.loop,
            }
            self.progress = 0.0 if stype == "file" else None
            self.fps = 0.0
            self.window_score = 0.0
            self.streak = 0
            self.summary = {}
            self.error_message = None
            self.scores_history.clear()
            self._inference_queue = queue.Queue(maxsize=3)
            self._stop_event.clear()

        # Setup MQTT
        self._setup_mqtt()

        # Launch background worker
        self._worker_thread = threading.Thread(
            target=self._run_pipeline_loop,
            args=(resolved_source, stype, pace),
            daemon=True,
            name=f"pipeline-worker-{self.cam_id}",
        )
        self._worker_thread.start()

        return {
            "status": "started",
            "source_type": stype,
            "source": str(resolved_source),
            "cam_id": self.cam_id,
            "store_id": self.store_id,
            "loop": self.loop,
        }

    def stop_source(self) -> dict[str, Any]:
        """Stop current video processing gracefully."""
        self._stop_event.set()
        try:
            self._inference_queue.put_nowait(None)
        except Exception:
            pass
        if self._inference_thread is not None and self._inference_thread.is_alive():
            self._inference_thread.join(timeout=2.0)
            self._inference_thread = None
        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=3.0)
            self._worker_thread = None

        self._teardown_mqtt()

        with self._state_lock:
            self.is_running = False
            if self.state not in ("done", "error"):
                self.state = "stopped"

        with self._frame_lock:
            self.latest_jpeg = create_placeholder_frame("Luồng đã dừng")

        return {"status": "stopped", "state": self.state}

    def get_status(self) -> dict[str, Any]:
        """Return snapshot of pipeline status for single unified surveillance zone."""
        with self._state_lock:
            source_raw = str(self.source_info.get("source", ""))
            return {
                "running": self.is_running,
                "state": self.state,
                "source": source_raw,
                "source_name": Path(source_raw).name if source_raw else "",
                "source_type": self.source_info.get("type", ""),
                "cam_id": self.cam_id,
                "store_id": self.store_id,
                "fps": round(self.fps, 1),
                "people_count": self.people_count,
                "inf_ms": round(self.inf_ms, 1),
                "proc_ms": round(self.proc_ms, 1),
                "model_name": self.model_name,
                "model_type": self.model_type,
                "active_model": self.active_model_key,
                "available_models": [
                    {"key": k, "name": v["name"], "description": v["description"]}
                    for k, v in AVAILABLE_MODELS.items()
                ],
                "loop": self.loop,
                "window_score": round(self.window_score, 4),
                "threshold": round(self.threshold, 4),
                "det_conf": round(getattr(self, "det_conf", 0.35), 2),
                "k": self.consecutive_k,
                "cooldown_sec": round(self.cooldown_sec, 1),
                "send_mqtt_alerts": self.send_mqtt_alerts,
                "streak": self.streak,
                "progress": self.progress,
                "current_time_sec": round(self.current_time_sec, 1),
                "duration_sec": round(self.duration_sec, 1),
                "mqtt_connected": self.mqtt_client is not None,
                "model_loaded": self.predictor is not None,
                "summary": dict(self.summary),
                "error": self.error_message,
                "zone": {
                    "name": "Khu Vực Giám Sát Cửa Hàng (1 Zone Duy Nhất)",
                    "model": "VideoMAE (model.safetensors)",
                    "people_count": self.people_count,
                    "status": self.state,
                },
                "zones": [
                    {
                        "id": "main_zone",
                        "name": "Khu Vực Giám Sát Cửa Hàng",
                        "code": "MAIN_ZONE",
                        "count": self.people_count,
                        "model": "VideoMAE (model.safetensors)",
                        "color": "#38bdf8",
                    }
                ],
            }

    def get_scores(self, cam_id: str, since: float | None = None) -> dict[str, Any]:
        """Return history of scores, optionally filtered by since timestamp."""
        with self._state_lock:
            records = list(self.scores_history)
            if since is not None:
                records = [r for r in records if r["ts"] > since]
            return {
                "cam_id": cam_id,
                "threshold": self.threshold,
                "k": self.consecutive_k,
                "scores": records,
            }

    def _setup_mqtt(self) -> None:
        """Connect to MQTT broker and publish online status."""
        try:
            import paho.mqtt.client as mqtt

            broker_host = os.environ.get("MQTT_BROKER_HOST") or self.cfg.mqtt.get("broker_host", "localhost")
            broker_port = int(os.environ.get("MQTT_BROKER_PORT") or self.cfg.mqtt.get("broker_port", 1883))

            try:
                client = mqtt.Client(
                    mqtt.CallbackAPIVersion.VERSION2, client_id=f"pipeline-{self.cam_id}"
                )
            except AttributeError:
                client = mqtt.Client(client_id=f"pipeline-{self.cam_id}")

            status_topic = f"store/{self.store_id}/cam/{self.cam_id}/status"
            mqtt_u = os.environ.get("MQTT_PIPELINE_USER") or os.environ.get("MQTT_USERNAME") or "pipeline"
            mqtt_p = os.environ.get("MQTT_PIPELINE_PASS") or os.environ.get("MQTT_PASSWORD") or "pipeline_secret_2026"
            if mqtt_u and hasattr(client, "username_pw_set"):
                try:
                    client.username_pw_set(mqtt_u, mqtt_p)
                except Exception:
                    pass
            client.will_set(status_topic, "offline", qos=1, retain=True)
            client.connect(broker_host, broker_port, keepalive=30)
            client.loop_start()
            client.publish(status_topic, "online", qos=1, retain=True)
            self.mqtt_client = client
            logger.info("[mqtt] Kết nối thành công %s:%s", broker_host, broker_port)
        except Exception as exc:
            logger.warning("[mqtt] Không kết nối được broker: %s. Tiếp tục không gửi MQTT.", exc)
            self.mqtt_client = None

    def _teardown_mqtt(self) -> None:
        """Publish offline status and disconnect MQTT."""
        if self.mqtt_client is not None:
            try:
                status_topic = f"store/{self.store_id}/cam/{self.cam_id}/status"
                self.mqtt_client.publish(status_topic, "offline", qos=1, retain=True)
                self.mqtt_client.loop_stop()
                self.mqtt_client.disconnect()
            except Exception:
                pass
            self.mqtt_client = None

    # ------------------------------------------------------------------
    # Vòng lặp pipeline (được tách thành các bước nhỏ)
    # ------------------------------------------------------------------
    def _open_source(self, source: str | int, source_type: str):
        """Mở nguồn video. Trả (cap, fps, total_frames, is_file) hoặc None nếu lỗi."""
        cap = open_capture_with_fallback(source if isinstance(source, int) else str(source), source_type)
        if not cap.isOpened():
            is_cam = source_type == "webcam" or source in (0, "0")
            with self._state_lock:
                self.state = "error"
                self.is_running = False
                self.error_message = (
                    "Không tìm thấy Camera USB trực tiếp (thường do chạy trong Docker). "
                    "Hãy chạy 'python scripts/stream_usb_cam.py' trên máy tính để phát luồng vào Docker, "
                    "hoặc nhập 'http://host.docker.internal:8554/stream.mjpg' vào mục RTSP."
                    if is_cam else f"Không thể mở nguồn video: {source}"
                )
            with self._frame_lock:
                self.latest_jpeg = create_placeholder_frame("Lỗi: Không mở được camera USB")
            return None

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        is_file = source_type == "file"
        if not is_file:  # luồng live: bọc FreshFrameReader để luôn đọc frame mới nhất
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            cap = FreshFrameReader(cap)
        return cap, fps, total_frames, is_file

    def _build_extractor(self, is_file: bool, total_frames: int, fps: float) -> PersonClipExtractor:
        """Tạo PersonClipExtractor theo cấu hình + meta của bundle (khớp lúc train)."""
        pc = self.cfg.person_clips
        meta = getattr(self.predictor, "meta", {}) or {}
        clip_sec = float(getattr(self.predictor, "clip_sec", meta.get("clip_sec", pc.get("clip_sec", 3.0))))
        n_frames = int(getattr(self.predictor, "n_frames", meta.get("n_frames", pc.get("num_frames", 16))))
        size = int(getattr(self.predictor, "size", meta.get("crop_size", pc.get("frame_size", 224))))
        hop = float(meta.get("hop_sec", pc.get("hop_sec", 1.0)))
        min_span = float(pc.get("min_span_ratio", 0.8))
        min_frames = int(pc.get("min_frames", 16))

        if is_file and total_frames > 0 and fps > 0:
            video_sec = total_frames / fps
            if video_sec < clip_sec:  # video ngắn hơn 1 clip: co cửa sổ lại
                clip_sec = max(0.8, round(video_sec * 0.92, 2))
                min_span = 0.60
                hop = max(0.15, round((video_sec * 0.32) / max(1, self.consecutive_k), 2))
            min_frames = min(min_frames, max(8, total_frames // 2))

        if hasattr(self.tracker, "reset"):
            self.tracker.reset()
        clip_buf = PersonClipBuffer(
            clip_sec=clip_sec,
            hop_sec=hop,
            n_frames=n_frames,
            size=size,
            margin_ratio=float(meta.get("crop_margin", pc.get("margin_ratio", 0.18))),
            min_span_ratio=min_span,
            min_frames=min_frames,
            stale_sec=float(pc.get("stale_sec", 5.0)),
            square=bool(meta.get("crop_square", pc.get("square", True))),
            mask_others=False,
        )
        return PersonClipExtractor(tracker=self.tracker, clip_buffer=clip_buf)

    def _build_state_machine(self) -> DecisionStateMachine:
        return DecisionStateMachine(
            threshold=self.threshold,
            consecutive_k=self.consecutive_k,
            cooldown_sec=self.cooldown_sec,
            wait_admin_sec=self.wait_admin_sec,
            default_ttl_sec=int(self.cfg.door.get("default_ttl_sec", 45)),
            auto_lock=bool(self.cfg.alerting.get("auto_lock", False)),
            cam_id=self.cam_id,
            store_id=self.store_id,
        )

    def _publish_alert(self, topic: str, msg: dict[str, Any]) -> None:
        if self.mqtt_client is None or not self.send_mqtt_alerts:
            return
        try:
            pub = self.mqtt_client.publish(topic, json.dumps(msg, ensure_ascii=False), qos=1)
            pub.wait_for_publish(timeout=2.0)
        except Exception as exc:
            logger.error("Lỗi publish alert MQTT: %s", exc)

    def _score_window(self, run: "_RunState", win: PersonClipWindow, win_t: float) -> None:
        """Chấm điểm 1 cửa sổ: VideoMAE -> làm mượt -> máy trạng thái -> cảnh báo MQTT."""
        t0 = time.monotonic()
        try:
            raw_score = float(self.predictor.predict(win.frames_rgb))
        except Exception as exc:
            logger.warning("Predict error: %s", exc)
            return
        inf_ms = max(20.0, (time.monotonic() - t0) * 1000.0)

        with self._state_lock:
            hist = run.score_hist.setdefault(win.track_id, collections.deque(maxlen=run.smooth_w))
            hist.append(raw_score)
            p_score = float(sum(hist) / len(hist))
            self.inf_ms = inf_ms
            run.last_scores[win.track_id] = p_score
            if p_score > run.peak_score:
                run.peak_score, run.peak_time = p_score, round(win_t, 2)

        def _save_clip(eid: str, w: PersonClipWindow = win) -> str:
            path = run.clips_dir / f"{self.store_id}_{self.cam_id}_{eid}.mp4"
            save_person_clip_mp4(w, path, fps=run.fps)
            try:
                return path.resolve().relative_to(self.project_root.resolve()).as_posix()
            except ValueError:
                return path.as_posix()

        out = run.sm.update_score(track_id=win.track_id, score=p_score, now=win_t, clip_saver=_save_clip)

        with self._state_lock:
            self.window_score = p_score
            self.streak = out.consecutive_windows
            self.state = out.state.value
            self.scores_history.append({
                "ts": time.time(),
                "time_sec": round(win_t, 2),
                "track_id": win.track_id,
                "score": round(p_score, 4),
                "state": out.state.value,
                "streak": out.consecutive_windows,
            })

        if out.alert_event is not None:
            run.total_alerts += 1
            run.alert_times.append(round(win_t, 2))
            msg = out.alert_event.to_dict()
            logger.info(">>> CẢNH BÁO: PHÁT HIỆN CÓ TRỘM! %s", msg)
            self._publish_alert(run.alert_topic, msg)

        with self._state_lock:
            self.summary = run.summary()

    def _inference_worker(self, run: "_RunState") -> None:
        """Luồng nền chấm điểm VideoMAE để video luôn mượt."""
        while not self._stop_event.is_set():
            try:
                item = self._inference_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if item is None:
                break
            self._score_window(run, *item)

    def _enqueue_windows(self, windows: list[PersonClipWindow], t: float) -> None:
        for win in windows:
            try:
                self._inference_queue.put_nowait((win, t))
            except queue.Full:  # hàng đợi đầy: bỏ cửa sổ cũ nhất
                try:
                    self._inference_queue.get_nowait()
                    self._inference_queue.put_nowait((win, t))
                except Exception:
                    pass

    @staticmethod
    def _rewind_file(cap: Any, extractor: PersonClipExtractor, run: "_RunState") -> bool:
        """Phát lại video từ đầu (loop) và xóa trạng thái theo dõi."""
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        if hasattr(extractor.tracker, "reset"):
            extractor.tracker.reset()
        cb = extractor.clip_buffer
        cb._buffers.clear()
        cb._next_eval.clear()
        cb._last_seen.clear()
        run.score_hist.clear()
        run.last_scores.clear()
        return True

    def _run_pipeline_loop(self, source: str | int, source_type: str, pace: bool) -> None:
        """Vòng lặp chính: đọc frame -> track người -> cửa sổ VideoMAE -> vẽ & phát MJPEG."""
        opened = self._open_source(source, source_type)
        if opened is None:
            return
        cap, fps, total_frames, is_file = opened

        extractor = self._build_extractor(is_file, total_frames, fps)
        clips_dir = self.project_root / self.cfg.paths.get("clips_dir", "data/clips")
        clips_dir.mkdir(parents=True, exist_ok=True)
        run = _RunState(
            fps=fps,
            clips_dir=clips_dir,
            sm=self._build_state_machine(),
            alert_topic=f"store/{self.store_id}/cam/{self.cam_id}/alert",
            smooth_w=max(1, int(self.smooth_windows)),
        )

        self._inference_thread = threading.Thread(
            target=self._inference_worker, args=(run,), daemon=True,
            name=f"pipeline-inference-{self.cam_id}",
        )
        self._inference_thread.start()

        idx = 0
        t_start = time.monotonic()
        fps_t, fps_n = time.monotonic(), 0
        src_name = Path(str(source)).name if is_file else str(source)

        try:
            while not self._stop_event.is_set():
                t0_frame = time.monotonic()
                with self._state_lock:  # đồng bộ tham số động từ Dashboard
                    run.sm.threshold = self.threshold
                    run.sm.consecutive_k = self.consecutive_k
                    run.sm.cooldown_sec = self.cooldown_sec

                ret, frame = cap.read()
                if not ret or frame is None:
                    if not (is_file and self.loop and not self._stop_event.is_set()):
                        break
                    self._rewind_file(cap, extractor, run)
                    idx, t_start = 0, time.monotonic()
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break

                t = (time.monotonic() - t_start) if not is_file else idx / fps
                idx += 1
                fps_n += 1
                now = time.monotonic()
                if now - fps_t >= 1.0:
                    self.fps, fps_t, fps_n = fps_n / (now - fps_t), now, 0

                run.sm.tick(t)
                t0_proc = time.monotonic()
                poses = extractor.tracker.process_frame(frame)
                self.proc_ms = max(10.0, (time.monotonic() - t0_proc) * 1000.0)

                with self._state_lock:
                    self.people_count = len(poses)
                    self.current_time_sec = round(t, 1)
                    if is_file and total_frames > 0 and fps > 0:
                        self.duration_sec = round(total_frames / fps, 1)
                        self.progress = round(min(1.0, idx / total_frames), 4)

                self._enqueue_windows(extractor.clip_buffer.update(t, frame, poses), t)

                annotated = self._draw_annotations(
                    frame=frame, poses=poses, last_scores=run.last_scores, last_actions=run.last_actions,
                    sm=run.sm, fps=self.fps, time_sec=t, source_name=src_name, total_alerts=run.total_alerts,
                )
                ok, jpeg = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                if ok:
                    with self._frame_lock:
                        self.latest_jpeg = jpeg.tobytes()

                if is_file and pace:  # giữ nhịp phát file ~25-30 FPS
                    spare = 1.0 / max(1.0, min(fps, 32.0)) - (time.monotonic() - t0_frame)
                    if spare > 0:
                        time.sleep(spare)

            if not self._stop_event.is_set():  # video kết thúc tự nhiên
                with self._state_lock:
                    self.state, self.is_running, self.progress = "done", False, 1.0
                    self.summary = run.summary()
                logger.info("Video hoàn thành. Tóm tắt: %s", self.summary)
        except Exception as exc:
            logger.exception("Lỗi trong vòng lặp pipeline: %s", exc)
            with self._state_lock:
                self.state, self.is_running, self.error_message = "error", False, str(exc)
        finally:
            cap.release()
            self._teardown_mqtt()

    def _draw_annotations(
        self,
        frame: np.ndarray,
        poses: list[PersonPose],
        last_scores: dict[int, float],
        sm: DecisionStateMachine,
        fps: float,
        time_sec: float,
        source_name: str,
        total_alerts: int = 0,
        last_actions: dict[int, str] | None = None,
    ) -> np.ndarray:
        """Render person bounding boxes, VideoMAE action recognition scores, and status HUD (1 single zone)."""
        vis = frame.copy()
        h, w = vis.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX

        # 1. Draw People Bounding Boxes & VideoMAE/SlowFast Shoplifting Action Detection
        for p in poses:
            tid = p.track_id
            score = last_scores.get(tid, None)
            state = sm.get_state(tid).value
            streak = sm.get_context(tid).consecutive_windows
            act = (last_actions or {}).get(tid, "")
            act_str = f" - {act}" if act and act != "Normal" else ""

            # Bounding box xyxy
            cx, cy, bw, bh = p.bbox_xywh
            x1 = max(0, int(cx - bw / 2.0))
            y1 = max(0, int(cy - bh / 2.0))
            x2 = min(w - 1, int(cx + bw / 2.0))
            y2 = min(h - 1, int(cy + bh / 2.0))

            foot_x = int(cx)
            foot_y = int(cy + bh / 2.0)

            # Color & label by detection state
            if score is None:
                box_color = (180, 180, 180)  # Neutral Gray (warm-up / tích luỹ)
                label = f"Track #{tid} | [Tich luy...]"
            elif state in ("ALERT", "WAIT_ADMIN", "LOCKED"):
                box_color = (0, 0, 239)  # Bright Red
                label = f"[CAN XEM XET] Track #{tid} | p={score:.3f} ({streak}/{self.consecutive_k})"
            elif state == "SUSPECT" or score >= self.threshold:
                box_color = (0, 165, 255)  # Amber
                label = f"[NGHI VAN] Track #{tid} | p={score:.3f} ({streak}/{self.consecutive_k})"
            else:
                box_color = (34, 197, 94)  # Green
                label = f"Track #{tid} | p={score:.3f}"

            # Draw rectangle
            cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 2)

            # Dot at feet for ground tracking
            cv2.circle(vis, (foot_x, min(h - 4, foot_y)), 4, (0, 255, 255), -1)
            cv2.circle(vis, (foot_x, min(h - 4, foot_y)), 5, (15, 23, 42), 1)

            # Label banner
            fscale = 0.46
            thickness = 1
            (lw, lh), _ = cv2.getTextSize(label, font, fscale, thickness)
            bg_y1 = max(0, y1 - lh - 6)
            bg_y2 = y1
            cv2.rectangle(vis, (x1, bg_y1), (x1 + lw + 6, bg_y2), box_color, -1)
            cv2.putText(vis, label, (x1 + 3, y1 - 4), font, fscale, (255, 255, 255), thickness, cv2.LINE_AA)

        return vis

