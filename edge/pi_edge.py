#!/usr/bin/env python3
"""Capture USB camera frames on a Raspberry Pi, run YOLO, and upload person clips."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from typing import Any
import uuid

import cv2
import numpy as np
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]

for path in (PROJECT_ROOT / "src", PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from shoplift_iot.capture.source import load_source_from_config  # noqa: E402
from shoplift_iot.config import load_app_config  # noqa: E402
from shoplift_iot.vision.person_clips import PersonClipBuffer, PersonClipExtractor  # noqa: E402
from shoplift_iot.vision.pose_track import PoseTracker  # noqa: E402

LOGGER = logging.getLogger("shopformer.pi_edge")
UPLOAD_QUEUE_SIZE = 4
PREVIEW_QUEUE_SIZE = 1
UPLOAD_RETRIES = 3


def _draw_annotations(frame_bgr: np.ndarray, poses: list[object]) -> np.ndarray:
    """Burn bounding boxes and track IDs directly into the video frame pixels."""
    annotated = frame_bgr.copy()
    height, width = annotated.shape[:2]
    for pose in poses:
        cx, cy, box_width, box_height = getattr(pose, "bbox_xywh", (0, 0, 0, 0))
        x1 = max(0, min(width - 1, int(cx - box_width / 2)))
        y1 = max(0, min(height - 1, int(cy - box_height / 2)))
        x2 = max(x1 + 1, min(width - 1, int(cx + box_width / 2)))
        y2 = max(y1 + 1, min(height - 1, int(cy + box_height / 2)))

        # Bounding box (màu xanh lá tươi sáng)
        color = (64, 220, 100)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        # Tag hiển thị ID với nền tối giúp đọc rõ ràng
        track_id = getattr(pose, "track_id", "?")
        label = f"ID {track_id}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.55
        thickness = 2
        (tw, th), _ = cv2.getTextSize(label, font, scale, thickness)
        tag_y1 = max(0, y1 - th - 8)
        tag_y2 = y1
        cv2.rectangle(annotated, (x1, tag_y1), (x1 + tw + 8, tag_y2), (7, 18, 10), -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 4, max(th + 2, y1 - 4)),
            font,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )
    return annotated


def _encode_preview(frame_bgr: np.ndarray, poses: list[object], max_width: int) -> bytes:
    preview = _draw_annotations(frame_bgr, poses)
    height, width = preview.shape[:2]
    scale = min(1.0, max_width / width, 720 / height)
    if scale < 1.0:
        preview = cv2.resize(
            preview,
            (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    ok, encoded = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 70])
    if not ok:
        raise RuntimeError("Không JPEG-encode được ảnh preview.")
    return encoded.tobytes()


def _rtsp_stream_worker(
    frame_holder: list[np.ndarray | None],
    frame_lock: threading.Lock,
    stop_event: threading.Event,
    *,
    rtsp_url: str,
    fps: int = 15,
) -> None:
    """Stream annotated video frames with burn-in bounding boxes to MediaMTX via RTSP."""
    width, height = None, None
    while not stop_event.is_set():
        with frame_lock:
            if frame_holder[0] is not None:
                height, width = frame_holder[0].shape[:2]
                break
        time.sleep(0.05)

    if stop_event.is_set() or width is None or height is None:
        return

    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "warning",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}",
        "-r", str(fps),
        # Timestamp theo đồng hồ thật: FFmpeg chậm cũng không bị trễ tích lũy.
        "-use_wallclock_as_timestamps", "1",
        "-i", "-",
        "-an",
        "-c:v", "libx264",
        "-preset", "ultrafast",
        "-tune", "zerolatency",
        "-profile:v", "baseline",
        "-pix_fmt", "yuv420p",
        "-bf", "0",
        "-g", str(fps),
        "-b:v", "1000k",
        "-maxrate", "1200k",
        "-bufsize", "600k",
        "-f", "rtsp",
        "-rtsp_transport", "tcp",
        rtsp_url,
    ]
    LOGGER.info("Khởi động FFmpeg RTSP streamer (%dx%d @ %d FPS) tới %s", width, height, fps, rtsp_url)
    proc = None
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    except Exception as exc:
        LOGGER.error("Không khởi động được FFmpeg streamer: %s", exc)
        return

    frame_interval = 1.0 / max(1, fps)
    last_frame_bytes = None
    try:
        while not stop_event.is_set():
            t_start = time.monotonic()
            with frame_lock:
                current_frame = frame_holder[0]
            if current_frame is not None:
                last_frame_bytes = current_frame.tobytes()

            if last_frame_bytes is not None and proc.stdin is not None:
                try:
                    proc.stdin.write(last_frame_bytes)
                except (BrokenPipeError, OSError) as exc:
                    LOGGER.warning("FFmpeg RTSP pipe bị ngắt: %s", exc)
                    break

            elapsed = time.monotonic() - t_start
            sleep_time = frame_interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
    finally:
        if proc is not None:
            if proc.stdin:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
            try:
                proc.wait(timeout=2.0)
            except Exception:
                proc.kill()


def _detection_payload(frame_bgr, poses) -> str:
    height, width = frame_bgr.shape[:2]
    detections = []
    for pose in poses:
        cx, cy, box_width, box_height = (float(value) for value in pose.bbox_xywh)
        x1 = max(0.0, min(float(width), cx - box_width / 2))
        y1 = max(0.0, min(float(height), cy - box_height / 2))
        x2 = max(x1, min(float(width), cx + box_width / 2))
        y2 = max(y1, min(float(height), cy + box_height / 2))
        if x1 >= x2 or y1 >= y2:
            continue
        detections.append(
            {
                "track_id": int(pose.track_id),
                "box": [x1 / width, y1 / height, x2 / width, y2 / height],
                "score": float(pose.score),
            }
        )
    return json.dumps(detections, separators=(",", ":"), allow_nan=False)


def _read_contract(server_url: str, api_token: str, timeout: float) -> dict[str, object]:
    response = requests.get(
        f"{server_url.rstrip('/')}/api/edge/config",
        headers={"X-API-Key": api_token},
        timeout=timeout,
    )
    response.raise_for_status()
    contract = response.json()
    if int(contract.get("num_frames", 0)) <= 0 or int(contract.get("frame_size", 0)) <= 0:
        raise ValueError("Server returned an invalid clip contract.")
    return contract


def _upload_worker(
    uploads: queue.Queue[object],
    stop_event: threading.Event,
    *,
    server_url: str,
    api_token: str,
    cam_id: str,
    store_id: str,
    session_id: str,
    timeout: float,
) -> None:
    endpoint = f"{server_url.rstrip('/')}/api/edge/clip"
    session = requests.Session()
    while not stop_event.is_set() or not uploads.empty():
        try:
            item = uploads.get(timeout=0.25)
        except queue.Empty:
            continue
        if item is None:
            uploads.task_done()
            break

        window, window_id = item
        files: list[tuple[str, tuple[str, bytes, str]]] = []
        encode_error = False
        for index, frame_rgb in enumerate(window.frames_rgb):
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            ok, encoded = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ok:
                LOGGER.error("Không JPEG-encode được frame %d của track %d.", index, window.track_id)
                encode_error = True
                break
            files.append(("frames", (f"frame_{index:02d}.jpg", encoded.tobytes(), "image/jpeg")))

        if not encode_error:
            data = {
                "cam_id": cam_id,
                "store_id": store_id,
                "track_id": str(window.track_id),
                "session_id": session_id,
                "window_id": window_id,
                "start_ts": str(window.start_ts),
                "end_ts": str(window.end_ts),
            }
            for attempt in range(UPLOAD_RETRIES):
                try:
                    response = session.post(
                        endpoint,
                        headers={"X-API-Key": api_token},
                        data=data,
                        files=files,
                        timeout=timeout,
                    )
                    response.raise_for_status()
                    result = response.json()
                    LOGGER.info(
                        "Track %s: score=%.4f state=%s%s",
                        window.track_id,
                        result["score"],
                        result["state"],
                        " ALERT" if result.get("alert") else "",
                    )
                    break
                except requests.HTTPError as exc:
                    status = exc.response.status_code if exc.response is not None else "?"
                    LOGGER.error("Server từ chối clip (HTTP %s): %s", status, exc)
                    break
                except (requests.RequestException, ValueError, KeyError) as exc:
                    if attempt + 1 == UPLOAD_RETRIES:
                        LOGGER.error("Không gửi được clip sau %d lần thử: %s", UPLOAD_RETRIES, exc)
                    else:
                        time.sleep(2**attempt)
        uploads.task_done()
    session.close()


def _preview_upload_worker(
    previews: queue.Queue[object],
    stop_event: threading.Event,
    *,
    server_url: str,
    api_token: str,
    cam_id: str,
    store_id: str,
    session_id: str,
    preview_fps: float,
    timeout: float,
) -> None:
    endpoint = f"{server_url.rstrip('/')}/api/edge/frame"
    session = requests.Session()
    while not stop_event.is_set() or not previews.empty():
        try:
            item = previews.get(timeout=0.25)
        except queue.Empty:
            continue
        if item is None:
            previews.task_done()
            break
        frame_jpeg, people_count, detections_json = item
        try:
            response = session.post(
                endpoint,
                headers={"X-API-Key": api_token},
                data={
                    "cam_id": cam_id,
                    "store_id": store_id,
                    "session_id": session_id,
                    "people_count": str(people_count),
                    "preview_fps": str(preview_fps),
                    "detections_json": detections_json,
                },
                files={"frame": ("preview.jpg", frame_jpeg, "image/jpeg")},
                timeout=min(timeout, 5.0),
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            LOGGER.warning("Không gửi được ảnh preview tới server: %s", exc)
        finally:
            previews.task_done()
    session.close()


class _LatestPacket:
    """Giữ duy nhất packet mới nhất. Packet cũ bị ghi đè nên không bao giờ dồn hàng đợi."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._packet = None
        self._seq = 0

    def put(self, packet) -> None:
        with self._cond:
            self._packet = packet
            self._seq += 1
            self._cond.notify()

    def get_new(self, last_seq: int, timeout: float = 0.5):
        with self._cond:
            if self._seq == last_seq:
                self._cond.wait(timeout)
            if self._seq == last_seq:
                return None, last_seq
            return self._packet, self._seq


def _inference_worker(
    extractor: PersonClipExtractor,
    latest: _LatestPacket,
    poses_holder: list,
    poses_lock: threading.Lock,
    uploads: queue.Queue[object],
    previews: queue.Queue[object],
    stop_event: threading.Event,
    *,
    preview_fps: float,
    preview_width: int,
) -> None:
    """Chạy YOLO + ByteTrack trên frame MỚI NHẤT, không chặn luồng đọc camera."""
    last_seq = 0
    next_preview_at = 0.0
    while not stop_event.is_set():
        packet, last_seq = latest.get_new(last_seq, timeout=0.5)
        if packet is None:
            continue
        try:
            poses, windows = extractor.process_frame(packet.timestamp, packet.frame)
        except Exception as exc:  # không để thread chết im lặng
            LOGGER.exception("Lỗi suy luận YOLO: %s", exc)
            continue

        with poses_lock:
            poses_holder[0] = poses

        now = time.monotonic()
        if now >= next_preview_at:
            try:
                preview_item = (
                    _encode_preview(packet.frame, poses, preview_width),
                    len(poses),
                    _detection_payload(packet.frame, poses),
                )
                try:
                    previews.put_nowait(preview_item)
                except queue.Full:
                    try:
                        previews.get_nowait()
                        previews.task_done()
                    except queue.Empty:
                        pass
                    previews.put_nowait(preview_item)
            except Exception as exc:
                LOGGER.warning("Không tạo được ảnh preview: %s", exc)
            next_preview_at = now + 1.0 / preview_fps

        for window in windows:
            item = (window, str(uuid.uuid4()))
            try:
                uploads.put_nowait(item)
            except queue.Full:
                try:
                    uploads.get_nowait()
                    uploads.task_done()
                except queue.Empty:
                    pass
                LOGGER.warning("Hàng đợi gửi đầy; bỏ clip cũ để tránh gửi dữ liệu trễ.")
                uploads.put_nowait(item)


def run(args: argparse.Namespace) -> None:
    if not args.api_token:
        raise ValueError("Thiếu API token. Đặt biến EDGE_API_TOKEN trước khi chạy.")

    # Chừa lại 1 nhân CPU cho FFmpeg encode, tránh FFmpeg bị YOLO làm đói CPU.
    try:
        import torch

        torch.set_num_threads(max(1, int(args.torch_threads)))
    except Exception as exc:
        LOGGER.warning("Không đặt được số luồng PyTorch: %s", exc)

    cfg = load_app_config(args.config)
    contract = _read_contract(args.server, args.api_token, args.timeout)
    LOGGER.info(
        "Server yêu cầu %d frame %dx%d; clip %.1fs, hop %.1fs",
        contract["num_frames"],
        contract["frame_size"],
        contract["frame_size"],
        contract["clip_sec"],
        contract["hop_sec"],
    )

    tracker_cfg = cfg.pose_track
    tracker = PoseTracker(
        model_name=args.yolo_model,
        tracker_config=str(tracker_cfg["tracker_config"]),
        conf_threshold=float(tracker_cfg["conf_threshold"]),
        iou_threshold=float(tracker_cfg["iou_threshold"]),
        device="cpu",
        max_coast_frames=int(tracker_cfg.get("max_coast_frames", 15)),
        imgsz=args.imgsz,
    )
    clip_buffer = PersonClipBuffer(
        clip_sec=float(contract["clip_sec"]),
        hop_sec=float(contract["hop_sec"]),
        n_frames=int(contract["num_frames"]),
        size=int(contract["frame_size"]),
        margin_ratio=float(contract["margin_ratio"]),
        min_span_ratio=float(contract["min_span_ratio"]),
        min_frames=int(contract["min_frames"]),
        stale_sec=float(contract["stale_sec"]),
        square=bool(contract["square"]),
        mask_others=bool(contract["mask_others"]),
    )
    extractor = PersonClipExtractor(tracker=tracker, clip_buffer=clip_buffer)
    source = load_source_from_config(
        args.config,
        args.source,
        resolution=(args.camera_width, args.camera_height),
    )
    session_id = str(uuid.uuid4())
    uploads: queue.Queue[object] = queue.Queue(maxsize=UPLOAD_QUEUE_SIZE)
    previews: queue.Queue[object] = queue.Queue(maxsize=PREVIEW_QUEUE_SIZE)
    stop_event = threading.Event()
    frame_holder: list[np.ndarray | None] = [None]
    frame_lock = threading.Lock()
    rtsp_thread = None
    if getattr(args, "rtsp_out", None):
        rtsp_thread = threading.Thread(
            target=_rtsp_stream_worker,
            kwargs={
                "frame_holder": frame_holder,
                "frame_lock": frame_lock,
                "stop_event": stop_event,
                "rtsp_url": args.rtsp_out,
                "fps": getattr(args, "stream_fps", 15),
            },
            daemon=True,
            name="edge-rtsp-streamer",
        )
        rtsp_thread.start()

    worker = threading.Thread(
        target=_upload_worker,
        kwargs={
            "uploads": uploads,
            "stop_event": stop_event,
            "server_url": args.server,
            "api_token": args.api_token,
            "cam_id": args.cam_id,
            "store_id": args.store_id,
            "session_id": session_id,
            "timeout": args.timeout,
        },
        daemon=True,
        name="edge-clip-uploader",
    )
    worker.start()
    preview_worker = threading.Thread(
        target=_preview_upload_worker,
        kwargs={
            "previews": previews,
            "stop_event": stop_event,
            "server_url": args.server,
            "api_token": args.api_token,
            "cam_id": args.cam_id,
            "store_id": args.store_id,
            "session_id": session_id,
            "preview_fps": args.preview_fps,
            "timeout": args.timeout,
        },
        daemon=True,
        name="edge-preview-uploader",
    )
    preview_worker.start()

    latest = _LatestPacket()
    poses_holder: list = [[]]
    poses_lock = threading.Lock()
    infer_thread = threading.Thread(
        target=_inference_worker,
        args=(extractor, latest, poses_holder, poses_lock, uploads, previews, stop_event),
        kwargs={"preview_fps": args.preview_fps, "preview_width": args.preview_width},
        daemon=True,
        name="edge-yolo-inference",
    )
    infer_thread.start()
    LOGGER.info(
        "Mở nguồn camera %s; YOLO=%s imgsz=%d; cam_id=%s",
        args.source,
        args.yolo_model,
        args.imgsz,
        args.cam_id,
    )

    try:
        with source:
            if (source.width, source.height) != (args.camera_width, args.camera_height):
                LOGGER.warning(
                    "Camera yêu cầu %dx%d nhưng đang cung cấp %dx%d.",
                    args.camera_width,
                    args.camera_height,
                    source.width,
                    source.height,
                )
            else:
                LOGGER.info("Độ phân giải camera: %dx%d", source.width, source.height)
            for packet in source:
                # Luồng này chỉ đọc camera + vẽ box lần detect gần nhất, không chờ YOLO.
                latest.put(packet)
                if args.rtsp_out:
                    with poses_lock:
                        poses = poses_holder[0]
                    annotated_frame = _draw_annotations(packet.frame, poses)
                    with frame_lock:
                        frame_holder[0] = annotated_frame
    finally:
        stop_event.set()
        infer_thread.join(timeout=5.0)
        try:
            uploads.put_nowait(None)
        except queue.Full:
            pass
        if rtsp_thread is not None:
            rtsp_thread.join(timeout=3.0)
        worker.join(timeout=max(5.0, args.timeout * UPLOAD_RETRIES))
        preview_worker.join(timeout=max(5.0, args.timeout))
        try:
            response = requests.post(
                f"{args.server.rstrip('/')}/api/edge/offline",
                headers={"X-API-Key": args.api_token},
                data={"cam_id": args.cam_id, "store_id": args.store_id, "session_id": session_id},
                timeout=args.timeout,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            LOGGER.warning("Không gửi được trạng thái offline tới server: %s", exc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pi USB camera + YOLO/ByteTrack edge client.")
    parser.add_argument("--server", default=os.environ.get("SERVER_URL"), help="Ví dụ: http://192.168.1.20:8001")
    parser.add_argument("--source", default=os.environ.get("CAMERA_SOURCE", "0"), help="Index USB camera hoặc URL")
    parser.add_argument(
        "--camera-width",
        type=int,
        default=int(os.environ.get("CAMERA_WIDTH", 640)),
        help="Chiều rộng camera (mặc định 640)",
    )
    parser.add_argument(
        "--camera-height",
        type=int,
        default=int(os.environ.get("CAMERA_HEIGHT", 480)),
        help="Chiều cao camera (mặc định 480)",
    )
    parser.add_argument("--cam-id", default=os.environ.get("CAM_ID", "cam_01"))
    parser.add_argument("--store-id", default=os.environ.get("STORE_ID", "store_01"))
    parser.add_argument("--yolo-model", default=os.environ.get("YOLO_MODEL", "yolov8n.pt"))
    parser.add_argument(
        "--imgsz",
        type=int,
        default=int(os.environ.get("YOLO_IMGSZ", 320)),
        help="Kích thước ảnh đầu vào YOLO (mặc định 320 cho Pi)",
    )
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=int(os.environ.get("TORCH_THREADS", 3)),
        help="Số luồng CPU cho PyTorch; chừa 1 nhân cho FFmpeg (mặc định 3)",
    )
    parser.add_argument("--api-token", default=os.environ.get("EDGE_API_TOKEN"))
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default.yaml"))
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--preview-fps", type=float, default=1.0)
    parser.add_argument("--preview-width", type=int, default=640)
    parser.add_argument(
        "--rtsp-out",
        default=os.environ.get("RTSP_URL"),
        help="URL RTSP để stream video đã vẽ Bounding Box tới MediaMTX (vd: rtsp://server:8555/cam_01)",
    )
    parser.add_argument(
        "--stream-fps",
        type=int,
        default=int(os.environ.get("CAMERA_FPS", 15)),
        help="Tốc độ FPS của luồng stream RTSP (mặc định 15)",
    )
    args = parser.parse_args()
    if not args.server:
        parser.error("Cần --server hoặc biến môi trường SERVER_URL.")
    if args.timeout <= 0:
        parser.error("--timeout phải lớn hơn 0.")
    if not 0 < args.preview_fps <= 5:
        parser.error("--preview-fps phải nằm trong khoảng (0, 5].")
    if not 160 <= args.preview_width <= 1280:
        parser.error("--preview-width phải nằm trong khoảng 160 đến 1280.")
    if args.imgsz < 32:
        parser.error("--imgsz phải >= 32.")
    if args.camera_width <= 0 or args.camera_height <= 0:
        parser.error("--camera-width và --camera-height phải lớn hơn 0.")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    run(args)


if __name__ == "__main__":
    main()