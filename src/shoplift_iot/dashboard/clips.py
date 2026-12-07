"""Router phát/tải clip cảnh báo (mp4, webm, mjpeg) của Dashboard."""
from __future__ import annotations

from pathlib import Path
import time
from typing import Iterator

import cv2
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
import numpy as np

MJPEG_MEDIA_TYPE = "multipart/x-mixed-replace; boundary=frame"


def _jpeg_part(jpg: bytes) -> bytes:
    return b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"


def ensure_webm_clip(mp4_file: Path) -> Path | None:
    """Chuyển mp4 -> webm (VP8) để mọi trình duyệt phát được; trả None nếu không chuyển được."""
    webm_file = mp4_file.with_suffix(".webm")
    if webm_file.exists() and webm_file.stat().st_mtime >= mp4_file.stat().st_mtime:
        return webm_file
    cap = cv2.VideoCapture(str(mp4_file))
    if not cap.isOpened():
        return None
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 224)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 224)
    writer = cv2.VideoWriter(str(webm_file), cv2.VideoWriter_fourcc(*"VP80"), fps, (w, h))
    if not writer.isOpened():
        cap.release()
        return None
    frames_written = 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        writer.write(frame)
        frames_written += 1
    cap.release()
    writer.release()
    return webm_file if (frames_written > 0 and webm_file.exists()) else None


def stream_mp4_as_mjpeg(clip_file: Path) -> Iterator[bytes]:
    """Đọc clip mp4 bằng OpenCV và phát dạng MJPEG multipart."""
    if not clip_file.exists():
        blank = np.zeros((270, 480, 3), dtype=np.uint8)
        cv2.putText(blank, "Clip not found", (130, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        ok, buf = cv2.imencode(".jpg", blank)
        if ok:
            yield _jpeg_part(buf.tobytes())
        return

    cap = cv2.VideoCapture(str(clip_file))
    fps = cap.get(cv2.CAP_PROP_FPS)
    delay = 1.0 / fps if (fps and fps > 1.0) else 1.0 / 15.0
    frames: list[bytes] = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok:
            frames.append(buf.tobytes())
    cap.release()

    if not frames:
        ok, buf = cv2.imencode(".jpg", np.zeros((270, 480, 3), dtype=np.uint8))
        if ok:
            yield _jpeg_part(buf.tobytes())
        return
    for jpg in frames:
        yield _jpeg_part(jpg)
        time.sleep(min(delay, 0.08))


def build_clips_router(clips_dir: Path) -> APIRouter:
    router = APIRouter()

    @router.get("/clips/{clip_name}")
    @router.get("/data/clips/{clip_name}")
    def get_clip_file(clip_name: str) -> FileResponse:
        safe_name = Path(clip_name).name
        target = clips_dir / safe_name
        if not target.exists():
            raise HTTPException(status_code=404, detail="Clip file not found")
        media_type = "video/webm" if safe_name.endswith(".webm") else "video/mp4"
        return FileResponse(path=str(target), media_type=media_type, filename=safe_name)

    @router.get("/api/clips/{clip_name}/webm")
    def get_clip_webm(clip_name: str) -> FileResponse:
        safe_name = Path(clip_name).name
        target_mp4 = clips_dir / safe_name
        if not target_mp4.exists():
            raise HTTPException(status_code=404, detail="Clip file not found")
        webm_path = ensure_webm_clip(target_mp4)
        if webm_path is None or not webm_path.exists():
            return FileResponse(path=str(target_mp4), media_type="video/mp4", filename=safe_name)
        return FileResponse(path=str(webm_path), media_type="video/webm", filename=webm_path.name)

    @router.get("/api/clips/{clip_name}/mjpeg")
    def stream_clip_mjpeg(clip_name: str) -> StreamingResponse:
        target = clips_dir / Path(clip_name).name
        return StreamingResponse(stream_mp4_as_mjpeg(target), media_type=MJPEG_MEDIA_TYPE)

    return router
