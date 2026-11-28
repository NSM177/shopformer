#!/usr/bin/env python3
"""Pipeline Manager running VideoMAE + YOLO ByteTrack in background threads."""
from __future__ import annotations

import collections
import json
import logging
import os
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any, Callable

import cv2
import numpy as np

from shoplift_iot.alerting.state_machine import DecisionState, DecisionStateMachine
from shoplift_iot.config import load_app_config
from shoplift_iot.contracts import AlertEvent, PersonPose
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
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        while self.running:
            ret, frame = self.cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue
            with self._lock:
                self.latest_frame = frame
            time.sleep(0.002)

    def read(self) -> tuple[bool, np.ndarray | None]:
        with self._lock:
            if self.latest_frame is not None:
                return True, self.latest_frame.copy()
        return self.cap.read()

    def get(self, prop_id: int) -> float:
        return self.cap.get(prop_id)

    def set(self, prop_id: int, value: float) -> bool:
        return self.cap.set(prop_id, value)

    def isOpened(self) -> bool:
        return self.cap.isOpened()

    def release(self) -> None:
        self.running = False
        self.cap.release()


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

        self.cfg = load_app_config(self.config_path, project_root=self.project_root)
        self.predictor: Any | None = None
        self.tracker: Any | None = None
        self._bundle_mtime: float = 0.0

        # Configurable parameters (use default.yaml overrides if specified, fallback to calibration.json)
        self.threshold: float = float(self.cfg.alerting.get("default_threshold", 0.55))
        self.consecutive_k: int = int(self.cfg.alerting.get("consecutive_windows_k", 2))
        self.smooth_windows: int = int(self.cfg.alerting.get("score_smooth_window", 2))
        self.cooldown_sec: float = float(self.cfg.alerting.get("cooldown_seconds", 10.0))
        self.wait_admin_sec: float = float(self.cfg.alerting.get("wait_admin_seconds", 30.0))
        self.overlay_polygons: bool = True
        self.loop: bool = True

        # Runtime state
        self._state_lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._edge_lock = threading.Lock()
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
        self._edge_sessions: dict[tuple[str, str], dict[str, Any]] = {}
        self._edge_preview_sessions: dict[tuple[str, str], dict[str, Any]] = {}
        self._edge_detections: dict[tuple[str, str], dict[str, Any]] = {}
        self._edge_alert_states: dict[tuple[str, str], dict[str, Any]] = {}
        self._edge_publishers: dict[tuple[str, str], Any] = {}

    def _get_bundle_mtime(self) -> float:
        """Return max mtime of key bundle files to detect hot model updates."""
        mtimes = []
        for rel in ("model/model.safetensors", "preprocess.json", "calibration.json"):
            p = self.bundle_dir / rel
            if p.exists():
                mtimes.append(p.stat().st_mtime)
        return max(mtimes) if mtimes else 0.0

    def _ensure_models_loaded(self, load_tracker: bool = True) -> None:
        """Lazy load or reload predictor if bundle files changed, and optionally load YOLO."""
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

        if load_tracker and self.tracker is None:
            logger.info("Đang nạp tracker từ cấu hình...")
            self.tracker = load_tracker_from_config(self.cfg)

    def get_edge_contract(self) -> dict[str, Any]:
        """Return the input contract the edge camera must use for VideoMAE clips."""
        with self._edge_lock:
            self._ensure_models_loaded(load_tracker=False)
            meta = getattr(self.predictor, "meta", {}) or {}
            pc_cfg = self.cfg.person_clips
            return {
                "num_frames": int(self.predictor.n_frames),
                "frame_size": int(self.predictor.size),
                "clip_sec": float(getattr(self.predictor, "clip_sec", pc_cfg.get("clip_sec", 3.0))),
                "hop_sec": float(meta.get("hop_sec", pc_cfg.get("hop_sec", 1.0))),
                "target_fps": float(self.cfg.video.get("target_fps", 15)),
                "margin_ratio": float(meta.get("crop_margin", pc_cfg.get("margin_ratio", 0.18))),
                "square": bool(meta.get("crop_square", pc_cfg.get("square", True))),
                "mask_others": bool(meta.get("mask_others", pc_cfg.get("mask_others", True))),
                "min_span_ratio": float(pc_cfg.get("min_span_ratio", 0.8)),
                # The Pi only buffers frames for which YOLO completed inference.
                # Require two observations across the temporal window; the edge
                # buffer uniformly resamples them to the model's required length.
                "min_frames": min(2, max(1, int(pc_cfg.get("min_frames", 16)))),
                "stale_sec": float(pc_cfg.get("stale_sec", 5.0)),
            }

    def process_edge_clip(
        self,
        *,
        frames_rgb: np.ndarray,
        cam_id: str,
        store_id: str,
        track_id: int,
        session_id: str,
        window_id: str,
        start_ts: float,
        end_ts: float,
    ) -> dict[str, Any]:
        """Score one Pi-generated person clip and apply the existing alert state machine."""
        with self._edge_lock:
            self._ensure_models_loaded(load_tracker=False)
            expected_shape = (
                int(self.predictor.n_frames),
                int(self.predictor.size),
                int(self.predictor.size),
                3,
            )
            if frames_rgb.dtype != np.uint8 or frames_rgb.shape != expected_shape:
                raise ValueError(f"Clip must be uint8 RGB with shape {expected_shape}.")

            camera_key = (store_id, cam_id)
            session = self._edge_sessions.get(camera_key)
            if session is None or session["session_id"] != session_id:
                session = {
                    "session_id": session_id,
                    "last_seen": time.monotonic(),
                    "state_machine": DecisionStateMachine(
                        threshold=self.threshold,
                        consecutive_k=self.consecutive_k,
                        cooldown_sec=self.cooldown_sec,
                        wait_admin_sec=self.wait_admin_sec,
                        default_ttl_sec=int(self.cfg.door.get("default_ttl_sec", 45)),
                        auto_lock=bool(self.cfg.alerting.get("auto_lock", False)),
                        cam_id=cam_id,
                    ),
                    "score_history": {},
                    "seen_windows": collections.OrderedDict(),
                }
                self._edge_sessions[camera_key] = session
                self._get_edge_publisher(camera_key, store_id, cam_id)

            session["last_seen"] = time.monotonic()
            if camera_key not in self._edge_publishers:
                self._get_edge_publisher(camera_key, store_id, cam_id)
            seen_windows = session["seen_windows"]
            if window_id in seen_windows:
                return {**seen_windows[window_id], "duplicate": True}

            raw_score = float(self.predictor.predict(frames_rgb))
            score_history = session["score_history"]
            history = score_history.get(track_id)
            if history is None:
                history = collections.deque(maxlen=max(1, int(self.smooth_windows)))
                score_history[track_id] = history
            history.append(raw_score)
            score = float(sum(history) / len(history))
            now = time.monotonic()
            state_machine = session["state_machine"]
            state_machine.threshold = self.threshold
            state_machine.consecutive_k = self.consecutive_k
            state_machine.cooldown_sec = self.cooldown_sec

            def save_alert_clip(event_id: str) -> str:
                from shoplift_iot.vision.person_clips import PersonClipWindow, save_person_clip_mp4

                clips_dir = self.project_root / self.cfg.paths.get("clips_dir", "data/clips")
                clips_dir.mkdir(parents=True, exist_ok=True)
                clip_path = clips_dir / f"{store_id}_{cam_id}_{event_id}.mp4"
                window = PersonClipWindow(
                    track_id=track_id,
                    start_ts=start_ts,
                    end_ts=end_ts,
                    frames_rgb=frames_rgb,
                    bbox_xywh=np.zeros(4, dtype=np.float32),
                )
                save_person_clip_mp4(window, clip_path, fps=15.0, use_uniform_rgb=True)
                try:
                    return clip_path.resolve().relative_to(self.project_root.resolve()).as_posix()
                except ValueError:
                    return clip_path.as_posix()

            output = state_machine.update_score(
                track_id=track_id,
                score=score,
                now=now,
                clip_saver=save_alert_clip,
            )
            result: dict[str, Any] = {
                "status": "scored",
                "cam_id": cam_id,
                "track_id": track_id,
                "window_id": window_id,
                "score": round(score, 6),
                "threshold": round(self.threshold, 6),
                "state": output.state.value,
                "consecutive_windows": output.consecutive_windows,
                "alert": None,
                "duplicate": False,
            }

            if output.alert_event is not None:
                alert = output.alert_event.to_dict()
                result["alert"] = alert
                self._edge_alert_states[camera_key] = {
                    "event_id": output.alert_event.event_id,
                    "active": True,
                    "dismissed": False,
                }
                publisher = self._get_edge_publisher(camera_key, store_id, cam_id)
                if self.send_mqtt_alerts and not publisher.publish_event(output.alert_event):
                    logger.error("Không gửi được cảnh báo MQTT từ Pi camera %s.", cam_id)

            seen_windows[window_id] = result
            while len(seen_windows) > 256:
                seen_windows.popitem(last=False)

            with self._state_lock:
                self.cam_id = cam_id
                self.store_id = store_id
                self.is_running = True
                self.state = "RUNNING"
                self.error_message = None
                self.source_info = {
                    "type": "edge",
                    "source": "Raspberry Pi edge inference",
                    "cam_id": cam_id,
                    "store_id": store_id,
                }
                self.window_score = score
                self.streak = output.consecutive_windows
                self.scores_history.append(
                    {
                        "ts": time.time(),
                        "time_sec": round(end_ts, 2),
                        "track_id": track_id,
                        "cam_id": cam_id,
                        "score": round(score, 4),
                        "state": output.state.value,
                        "streak": output.consecutive_windows,
                    }
                )

            return result

    def update_edge_frame(
        self,
        *,
        frame_jpeg: bytes,
        cam_id: str,
        store_id: str,
        session_id: str,
        people_count: int,
        preview_fps: float,
        detections: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Publish the latest Pi preview frame and its detection overlay data."""
        camera_key = (store_id, cam_id)
        now = time.monotonic()
        with self._edge_lock:
            previous = self._edge_preview_sessions.get(camera_key)
            if previous is not None and previous["session_id"] != session_id:
                old_session = self._edge_sessions.get(camera_key)
                if old_session is not None and old_session["session_id"] == previous["session_id"]:
                    self._edge_sessions.pop(camera_key, None)
                self._edge_detections.pop(camera_key, None)
                old_publisher = self._edge_publishers.pop(camera_key, None)
                if old_publisher is not None:
                    old_publisher.close()

            self._edge_preview_sessions[camera_key] = {
                "session_id": session_id,
                "last_seen": now,
            }
            self._edge_detections[camera_key] = {
                "session_id": session_id,
                "updated_at": time.time(),
                "last_seen": now,
                "detections": [dict(item) for item in detections],
            }
            edge_session = self._edge_sessions.get(camera_key)
            if edge_session is not None and edge_session["session_id"] == session_id:
                edge_session["last_seen"] = now

            if camera_key not in self._edge_publishers:
                self._get_edge_publisher(camera_key, store_id, cam_id)

            with self._frame_lock:
                self.latest_jpeg = frame_jpeg

            with self._state_lock:
                self.cam_id = cam_id
                self.store_id = store_id
                self.is_running = True
                self.state = "RUNNING"
                self.error_message = None
                self.source_info = {
                    "type": "edge",
                    "source": "Raspberry Pi edge inference",
                    "cam_id": cam_id,
                    "store_id": store_id,
                }
                self.fps = preview_fps
                self.people_count = people_count

        return {
            "status": "preview_updated",
            "cam_id": cam_id,
            "people_count": people_count,
        }

    def acknowledge_edge_alert(
        self,
        store_id: str,
        cam_id: str,
        event_id: str,
    ) -> bool:
        """Acknowledge the active alert only when its event matches."""
        camera_key = (store_id, cam_id)
        with self._edge_lock:
            current = self._edge_alert_states.get(camera_key)
            if current is None or current["event_id"] != event_id or current["dismissed"]:
                return False
            current["active"] = False
            current["dismissed"] = True
            return True

    def get_edge_alert_status(self, store_id: str, cam_id: str) -> dict[str, Any]:
        """Return the current alert status for dashboard audio controls."""
        with self._edge_lock:
            current = self._edge_alert_states.get((store_id, cam_id))
            available = current is not None and not bool(current.get("dismissed", False))
            return {
                "store_id": store_id,
                "cam_id": cam_id,
                "event_id": current["event_id"] if available else None,
                "active": bool(current["active"]) if available else False,
                "available": available,
            }

    def get_edge_detections(
        self,
        store_id: str,
        cam_id: str,
        stale_after_sec: float = 2.0,
    ) -> dict[str, Any]:
        """Return recent normalized detection boxes for the WebRTC video overlay."""
        camera_key = (store_id, cam_id)
        with self._edge_lock:
            current = self._edge_detections.get(camera_key)
            if current is None or time.monotonic() - float(current["last_seen"]) > stale_after_sec:
                return {"store_id": store_id, "cam_id": cam_id, "detections": [], "updated_at": None}
            return {
                "store_id": store_id,
                "cam_id": cam_id,
                "detections": [dict(item) for item in current["detections"]],
                "updated_at": current["updated_at"],
            }

    def _get_edge_publisher(self, camera_key: tuple[str, str], store_id: str, cam_id: str) -> Any:
        """Create and cache an MQTT publisher for one edge camera."""
        publisher = self._edge_publishers.get(camera_key)
        if publisher is None:
            from shoplift_iot.messaging.mqtt_pub import MQTTPublisher

            mqtt_cfg = self.cfg.mqtt
            publisher = MQTTPublisher(
                broker_host=os.environ.get("MQTT_BROKER_HOST")
                or str(mqtt_cfg.get("broker_host", "localhost")),
                broker_port=int(os.environ.get("MQTT_BROKER_PORT") or mqtt_cfg.get("broker_port", 1883)),
                store_id=store_id,
                cam_id=cam_id,
                topic_template=str(mqtt_cfg.get("topic_template", "store/{store_id}/cam/{cam_id}/alert")),
                status_topic_template=str(
                    mqtt_cfg.get("status_topic_template", "store/{store_id}/cam/{cam_id}/status")
                ),
                keepalive=int(mqtt_cfg.get("keepalive", 60)),
            )
            self._edge_publishers[camera_key] = publisher
        return publisher

    def close_edge_publishers(self) -> None:
        """Publish offline status and close MQTT clients used by edge cameras."""
        with self._edge_lock:
            for publisher in self._edge_publishers.values():
                publisher.close()
            self._edge_publishers.clear()

    def expire_edge_sessions(self, stale_after_sec: float = 30.0) -> None:
        """Close edge camera MQTT status after clips stop arriving."""
        now = time.monotonic()
        with self._edge_lock:
            expired_previews = [
                key
                for key, preview in self._edge_preview_sessions.items()
                if now - float(preview["last_seen"]) > stale_after_sec
            ]
            for key in expired_previews:
                self._edge_preview_sessions.pop(key, None)
                self._edge_detections.pop(key, None)
            expired_sessions = [
                key
                for key, session in self._edge_sessions.items()
                if now - float(session["last_seen"]) > stale_after_sec
            ]
            for key in expired_sessions:
                self._edge_sessions.pop(key, None)
                if key in self._edge_preview_sessions:
                    continue
                publisher = self._edge_publishers.pop(key, None)
                if publisher is not None:
                    publisher.close()
            for key in expired_previews:
                if key in self._edge_sessions:
                    continue
                publisher = self._edge_publishers.pop(key, None)
                if publisher is not None:
                    publisher.close()
            any_active = bool(self._edge_sessions or self._edge_preview_sessions)

        if not any_active:
            with self._state_lock:
                if self.source_info.get("type") == "edge":
                    self.is_running = False
                    self.state = "stopped"
            with self._frame_lock:
                self.latest_jpeg = create_placeholder_frame("Pi camera preview offline")

    def mark_edge_offline(self, store_id: str, cam_id: str, session_id: str) -> bool:
        """Mark one matching edge-client session offline without affecting a newer session."""
        camera_key = (store_id, cam_id)
        with self._edge_lock:
            session = self._edge_sessions.get(camera_key)
            preview = self._edge_preview_sessions.get(camera_key)
            matching_session = session is not None and session["session_id"] == session_id
            matching_preview = preview is not None and preview["session_id"] == session_id
            if not matching_session and not matching_preview:
                return False
            if matching_session:
                self._edge_sessions.pop(camera_key, None)
            if matching_preview:
                self._edge_preview_sessions.pop(camera_key, None)
                self._edge_detections.pop(camera_key, None)
            publisher = self._edge_publishers.pop(camera_key, None)
            if publisher is not None:
                publisher.close()
            any_active = bool(self._edge_sessions or self._edge_preview_sessions)

        if not any_active:
            with self._state_lock:
                if (
                    self.source_info.get("type") == "edge"
                    and self.source_info.get("cam_id") == cam_id
                    and self.source_info.get("store_id") == store_id
                ):
                    self.is_running = False
                    self.state = "stopped"
        return True

    def update_config(
        self,
        threshold: float | None = None,
        k: int | None = None,
        cooldown_sec: float | None = None,
        overlay_polygons: bool | None = None,
        send_mqtt_alerts: bool | None = None,
    ) -> dict[str, Any]:
        """Update active detection thresholds and parameters."""
        with self._state_lock:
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

            return {
                "threshold": self.threshold,
                "k": self.consecutive_k,
                "cooldown_sec": self.cooldown_sec,
                "overlay_polygons": self.overlay_polygons,
                "send_mqtt_alerts": self.send_mqtt_alerts,
            }

    def _detect_best_webcam(self) -> str | int:
        """Tự động ưu tiên camera USB ngoài (index 1), nếu không có thì lấy camera laptop (index 0)."""
        # 1. Nếu có luồng camera host trên cổng 8554 (stream_usb_cam.py), ưu tiên kết nối
        host_urls = [
            "http://host.docker.internal:8554/stream.mjpg",
            "http://172.17.0.1:8554/stream.mjpg",
            "http://localhost:8554/stream.mjpg",
        ]
        for hurl in host_urls:
            try:
                cap_h = cv2.VideoCapture(hurl)
                if cap_h.isOpened():
                    ret, _ = cap_h.read()
                    cap_h.release()
                    if ret:
                        logger.info("[webcam] Đã tự động kết nối luồng camera máy tính: %s", hurl)
                        return hurl
            except Exception:
                pass

        # 2. Thử camera USB cắm ngoài cục bộ (index 1, 2)
        backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
        for ext_idx in [1, 2]:
            try:
                cap_ext = cv2.VideoCapture(ext_idx, backend)
                if cap_ext.isOpened():
                    ret, _ = cap_ext.read()
                    cap_ext.release()
                    if ret:
                        logger.info("[webcam] Phát hiện và ưu tiên sử dụng Camera USB cắm ngoài (Index %d).", ext_idx)
                        return ext_idx
            except Exception:
                pass

        # 3. Fallback về camera tích hợp của laptop (index 0)
        logger.info("[webcam] Sử dụng camera tích hợp laptop (Index 0).")
        return 0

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
        self._ensure_models_loaded()

        # Stop any active run
        self.stop_source()

        # Resolve source value
        resolved_source: str | int
        stype = source_type.lower()
        if stype == "webcam":
            if index is not None and str(index).lower() not in ("auto", "none", ""):
                resolved_source = int(index)
            else:
                resolved_source = self._detect_best_webcam()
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
                "model_name": "VideoMAE (model.safetensors)",
                "loop": self.loop,
                "window_score": round(self.window_score, 4),
                "threshold": round(self.threshold, 4),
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
            records = [r for r in records if r.get("cam_id", self.cam_id) == cam_id]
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

    def _run_pipeline_loop(self, source: str | int, source_type: str, pace: bool) -> None:
        """Main loop: frame acquisition, person tracking, VideoMAE windows, and MJPEG encoding."""
        cap = cv2.VideoCapture(source if isinstance(source, int) else str(source))
        if not cap.isOpened() and (source_type == "webcam" or source in (0, "0")):
            # Tự động bắt luồng từ máy chủ host nếu đang chạy trong Docker
            for fallback_url in [
                "http://host.docker.internal:8554/stream.mjpg",
                "http://172.17.0.1:8554/stream.mjpg",
                "http://localhost:8554/stream.mjpg",
            ]:
                cap_alt = cv2.VideoCapture(fallback_url)
                if cap_alt.isOpened():
                    cap = cap_alt
                    logger.info("[capture] Tự động nhận diện camera USB qua luồng host: %s", fallback_url)
                    break

        if not cap.isOpened():
            with self._state_lock:
                self.state = "error"
                self.is_running = False
                if source_type == "webcam" or source in (0, "0"):
                    self.error_message = (
                        "Không tìm thấy Camera USB trực tiếp (thường do chạy trong Docker). "
                        "Hãy chạy 'python scripts/stream_usb_cam.py' trên máy tính để phát luồng vào Docker, "
                        "hoặc nhập 'http://host.docker.internal:8554/stream.mjpg' vào mục RTSP."
                    )
                else:
                    self.error_message = f"Không thể mở nguồn video: {source}"
            with self._frame_lock:
                self.latest_jpeg = create_placeholder_frame("Lỗi: Không mở được camera USB")
            return

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        is_file = source_type == "file"

        # Nếu là luồng live (webcam/RTSP/HTTP), bọc FreshFrameReader để triệt tiêu hoàn toàn độ trễ lag
        if not is_file:
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass
            cap = FreshFrameReader(cap)

        # Initialize person clip buffer & state machine
        pc_cfg = self.cfg.person_clips
        pred_meta = getattr(self.predictor, "meta", {}) or {}
        eff_clip_sec = float(getattr(self.predictor, "clip_sec", pred_meta.get("clip_sec", pc_cfg.get("clip_sec", 3.0))))
        eff_n_frames = int(getattr(self.predictor, "n_frames", pred_meta.get("n_frames", pc_cfg.get("num_frames", 16))))
        eff_size = int(getattr(self.predictor, "size", pred_meta.get("crop_size", pc_cfg.get("frame_size", 224))))
        eff_hop = float(pred_meta.get("hop_sec", pc_cfg.get("hop_sec", 1.0)))
        eff_min_span = float(pc_cfg.get("min_span_ratio", 0.8))
        eff_margin = float(pred_meta.get("crop_margin", pc_cfg.get("margin_ratio", 0.18)))
        eff_square = bool(pred_meta.get("crop_square", pc_cfg.get("square", True)))
        eff_mask_others = bool(pred_meta.get("mask_others", True))

        if is_file and total_frames > 0 and fps > 0:
            video_sec = total_frames / fps
            if video_sec < eff_clip_sec:
                eff_clip_sec = max(0.8, round(video_sec * 0.92, 2))
                eff_min_span = 0.60
                eff_hop = max(0.15, round((video_sec * 0.32) / max(1, self.consecutive_k), 2))

        if hasattr(self.tracker, "reset"):
            self.tracker.reset()

        clip_buf = PersonClipBuffer(
            clip_sec=eff_clip_sec,
            hop_sec=eff_hop,
            n_frames=eff_n_frames,
            size=eff_size,
            margin_ratio=eff_margin,
            min_span_ratio=eff_min_span,
            min_frames=min(int(pc_cfg.get("min_frames", 16)), max(8, total_frames // 2)) if (is_file and total_frames > 0) else int(pc_cfg.get("min_frames", 16)),
            stale_sec=float(pc_cfg.get("stale_sec", 5.0)),
            square=eff_square,
            mask_others=eff_mask_others,
        )
        extractor = PersonClipExtractor(tracker=self.tracker, clip_buffer=clip_buf)

        sm = DecisionStateMachine(
            threshold=self.threshold,
            consecutive_k=self.consecutive_k,
            cooldown_sec=self.cooldown_sec,
            wait_admin_sec=self.wait_admin_sec,
            default_ttl_sec=int(self.cfg.door.get("default_ttl_sec", 45)),
            auto_lock=bool(self.cfg.alerting.get("auto_lock", False)),
            cam_id=self.cam_id,
        )

        clips_dir = self.project_root / self.cfg.paths.get("clips_dir", "data/clips")
        clips_dir.mkdir(parents=True, exist_ok=True)
        alert_topic = f"store/{self.store_id}/cam/{self.cam_id}/alert"

        # Summary tracking
        peak_score_ref = [0.0]
        peak_time_ref = [0.0]
        alert_times: list[float] = []
        total_alerts_ref = [0]

        idx = 0
        t_start_wall = time.monotonic()
        last_scores: dict[int, float] = {}
        track_score_hist: dict[int, collections.deque[float]] = {}
        smooth_w = max(1, int(self.smooth_windows))

        fps_calc_time = time.monotonic()
        fps_frame_count = 0

        # Background async inference worker (VideoMAE Transformer runs in separate thread so video stays 100% fluid)
        def _inference_worker() -> None:
            while not self._stop_event.is_set():
                try:
                    item = self._inference_queue.get(timeout=0.2)
                except queue.Empty:
                    continue
                if item is None:
                    break
                win, win_t = item
                t0_inf = time.monotonic()
                try:
                    raw_score = float(self.predictor.predict(win.frames_rgb))
                except Exception as iexc:
                    logger.warning("Predict error: %s", iexc)
                    continue
                inf_dur = max(20.0, (time.monotonic() - t0_inf) * 1000.0)

                with self._state_lock:
                    hist = track_score_hist.get(win.track_id)
                    if hist is None:
                        hist = collections.deque(maxlen=smooth_w)
                        track_score_hist[win.track_id] = hist
                    hist.append(raw_score)
                    p_score = float(sum(hist) / len(hist))
                    self.inf_ms = inf_dur
                    last_scores[win.track_id] = p_score
                    if p_score > peak_score_ref[0]:
                        peak_score_ref[0] = p_score
                        peak_time_ref[0] = round(win_t, 2)

                def _save_win_clip(eid: str, w: PersonClipWindow = win) -> str:
                    c_path = clips_dir / f"{self.store_id}_{self.cam_id}_{eid}.mp4"
                    save_person_clip_mp4(w, c_path, fps=fps)
                    try:
                        return c_path.resolve().relative_to(self.project_root.resolve()).as_posix()
                    except ValueError:
                        return c_path.as_posix()

                out = sm.update_score(
                    track_id=win.track_id,
                    score=p_score,
                    now=win_t,
                    clip_saver=_save_win_clip,
                )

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
                    total_alerts_ref[0] += 1
                    alert_times.append(round(win_t, 2))
                    msg = out.alert_event.to_dict()
                    logger.info(">>> CẢNH BÁO nghi vấn (async): %s", msg)
                    if self.mqtt_client is not None and self.send_mqtt_alerts:
                        try:
                            pub = self.mqtt_client.publish(
                                alert_topic, json.dumps(msg, ensure_ascii=False), qos=1
                            )
                            pub.wait_for_publish(timeout=2.0)
                        except Exception as mexc:
                            logger.error("Lỗi publish alert MQTT: %s", mexc)

                with self._state_lock:
                    self.summary = {
                        "total_alerts": total_alerts_ref[0],
                        "peak_score": round(peak_score_ref[0], 4),
                        "peak_time_sec": peak_time_ref[0],
                        "alert_times": list(alert_times),
                    }

        self._inference_thread = threading.Thread(
            target=_inference_worker,
            daemon=True,
            name=f"pipeline-inference-{self.cam_id}",
        )
        self._inference_thread.start()

        try:
            while not self._stop_event.is_set():
                t0_frame = time.monotonic()
                # Sync state machine config with dynamic settings
                with self._state_lock:
                    sm.threshold = self.threshold
                    sm.consecutive_k = self.consecutive_k
                    sm.cooldown_sec = self.cooldown_sec

                ret, frame = cap.read()
                if not ret or frame is None:
                    if is_file and self.loop and not self._stop_event.is_set():
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        idx = 0
                        t_start_wall = time.monotonic()
                        if hasattr(extractor.tracker, "reset"):
                            extractor.tracker.reset()
                        extractor.clip_buffer._buffers.clear()
                        extractor.clip_buffer._next_eval.clear()
                        extractor.clip_buffer._last_seen.clear()
                        with self._state_lock:
                            track_score_hist.clear()
                            last_scores.clear()
                        ret, frame = cap.read()
                        if not ret or frame is None:
                            break
                    else:
                        break

                t = (time.monotonic() - t_start_wall) if not is_file else idx / fps
                idx += 1
                fps_frame_count += 1

                # Calculate live FPS
                now_wall = time.monotonic()
                if now_wall - fps_calc_time >= 1.0:
                    self.fps = fps_frame_count / (now_wall - fps_calc_time)
                    fps_calc_time = now_wall
                    fps_frame_count = 0

                # Update state machine time
                sm.tick(t)

                # Process person poses
                t0_proc = time.monotonic()
                poses = extractor.tracker.process_frame(frame)
                self.proc_ms = max(10.0, (time.monotonic() - t0_proc) * 1000.0)

                # Zone calculations (1 Unified Monitoring Zone)
                with self._state_lock:
                    self.people_count = len(poses)
                    self.current_time_sec = round(t, 1)
                    if is_file and total_frames > 0 and fps > 0:
                        self.duration_sec = round(total_frames / fps, 1)
                        self.progress = round(min(1.0, idx / total_frames), 4)

                # Update clip buffer and push windows to async inference queue
                windows = extractor.clip_buffer.update(t, frame, poses)
                for win in windows:
                    try:
                        self._inference_queue.put_nowait((win, t))
                    except queue.Full:
                        try:
                            self._inference_queue.get_nowait()
                            self._inference_queue.put_nowait((win, t))
                        except Exception:
                            pass

                # Annotate frame for MJPEG streaming (runs at full speed, never blocked by VideoMAE)
                annotated = self._draw_annotations(
                    frame=frame,
                    poses=poses,
                    last_scores=last_scores,
                    sm=sm,
                    fps=self.fps,
                    time_sec=t,
                    source_name=Path(str(source)).name if is_file else str(source),
                    total_alerts=total_alerts_ref[0],
                )

                # Encode to JPEG (75% quality for ultra-low latency)
                ok, jpeg_bytes = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                if ok:
                    with self._frame_lock:
                        self.latest_jpeg = jpeg_bytes.tobytes()

                # Pacing for file playback (smooth 25-30 FPS)
                if is_file and pace:
                    t_frame_spent = time.monotonic() - t0_frame
                    target_delay = 1.0 / max(1.0, min(fps, 32.0))
                    if target_delay > t_frame_spent:
                        time.sleep(target_delay - t_frame_spent)

            # Video finished naturally
            if not self._stop_event.is_set():
                with self._state_lock:
                    self.state = "done"
                    self.is_running = False
                    self.progress = 1.0
                    self.summary = {
                        "total_alerts": total_alerts_ref[0],
                        "peak_score": round(peak_score_ref[0], 4),
                        "peak_time_sec": peak_time_ref[0],
                        "alert_times": alert_times,
                    }
                logger.info("Video hoàn thành. Tóm tắt: %s", self.summary)

        except Exception as exc:
            logger.exception("Lỗi trong vòng lặp pipeline: %s", exc)
            with self._state_lock:
                self.state = "error"
                self.is_running = False
                self.error_message = str(exc)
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
    ) -> np.ndarray:
        """Render person bounding boxes, VideoMAE action recognition scores, and status HUD (1 single zone)."""
        vis = frame.copy()
        h, w = vis.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX

        # 1. Draw People Bounding Boxes & VideoMAE Shoplifting Action Detection
        for p in poses:
            tid = p.track_id
            score = last_scores.get(tid, None)
            state = sm.get_state(tid).value
            streak = sm.get_context(tid).consecutive_windows

            # Bounding box xyxy
            cx, cy, bw, bh = p.bbox_xywh
            x1 = max(0, int(cx - bw / 2.0))
            y1 = max(0, int(cy - bh / 2.0))
            x2 = min(w - 1, int(cx + bw / 2.0))
            y2 = min(h - 1, int(cy + bh / 2.0))

            foot_x = int(cx)
            foot_y = int(cy + bh / 2.0)

            # Color & label by VideoMAE detection state
            if score is None:
                box_color = (180, 180, 180)  # Neutral Gray (warm-up / tích luỹ)
                label = f"Track #{tid} | [Tich luy...]"
            elif state in ("ALERT", "WAIT_ADMIN", "LOCKED"):
                box_color = (0, 0, 239)  # Bright Red
                label = f"[AN TROM!] Track #{tid} | p={score:.3f} ({streak}/{self.consecutive_k})"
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

