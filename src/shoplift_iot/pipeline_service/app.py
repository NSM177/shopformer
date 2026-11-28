#!/usr/bin/env python3
"""FastAPI Service for Video Analysis Pipeline (VideoMAE + YOLO ByteTrack) on port 8001."""
from __future__ import annotations

import argparse
import asyncio
import hmac
import json
import logging
import math
import os
from pathlib import Path
import re
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator

import cv2
import numpy as np
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
import uvicorn

from shoplift_iot.pipeline_service.service import PipelineManager, verify_bundle_files

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
)
logger = logging.getLogger("pipeline_app")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
EDGE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class StartSourceRequest(BaseModel):
    type: str = Field(..., description="Nguon: 'webcam', 'file', hoac 'rtsp'")
    path: str | None = Field(None, description="Duong dan file video")
    index: int | str | None = Field(None, description="Index webcam hoặc 'auto'")
    url: str | None = Field(None, description="URL RTSP")
    cam_id: str = Field("cam_01", description="ID camera")
    store_id: str = Field("store_01", description="ID cua hang")
    pace: bool = Field(True, description="Pace theo FPS video thuc hay chay toc do toi da")
    loop: bool = Field(True, description="Phat lap lai video nhu mot camera")


class UpdateConfigRequest(BaseModel):
    threshold: float | None = Field(None, description="Nguong phat hien VideoMAE (0.01 - 0.99)")
    k: int | None = Field(None, description="So cua so lien tiep de kich hoat ALERT (K >= 1)")
    cooldown_sec: float | None = Field(None, description="Thoi gian cooldown sau canh bao (giay)")
    overlay_polygons: bool | None = Field(None, description="Bat/tat lop phu Polygon cac khu vuc")
    send_mqtt_alerts: bool | None = Field(None, description="Bat/tat gui canh bao len MQTT")


class EdgeAlertAckRequest(BaseModel):
    store_id: str = Field(..., min_length=1, max_length=64)
    cam_id: str = Field(..., min_length=1, max_length=64)
    event_id: str = Field(..., min_length=1, max_length=128)


async def mjpeg_frame_generator(manager: PipelineManager, max_frames: int | None = None):
    """Generate MJPEG multipart chunks from latest_jpeg in manager."""
    count = 0
    while True:
        with manager._frame_lock:
            jpeg_bytes = manager.latest_jpeg
        if jpeg_bytes:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: " + str(len(jpeg_bytes)).encode("ascii") + b"\r\n\r\n"
                + jpeg_bytes
                + b"\r\n"
            )
            count += 1
            if max_frames is not None and count >= max_frames:
                break
        await asyncio.sleep(0.04)  # ~25 FPS stream delivery


def create_app(
    bundle_dir: str = "models/videomae_bundle",
    config_path: str | None = None,
    edge_api_token: str | None = None,
) -> FastAPI:
    """Create and configure FastAPI instance with PipelineManager."""
    manager = PipelineManager(
        project_root=PROJECT_ROOT,
        bundle_dir=bundle_dir,
        config_path=config_path,
    )
    expected_edge_token = edge_api_token or os.environ.get("EDGE_API_TOKEN")
    uploads_dir = PROJECT_ROOT / "data" / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        logger.info("Khoi dong Pipeline Service tren port 8001...")
        missing = verify_bundle_files(manager.bundle_dir)
        if missing:
            logger.warning("Canh bao: Bundle %s thieu file: %s", manager.bundle_dir, missing)
        else:
            logger.info("Bundle %s day du. San sang suy luan.", manager.bundle_dir)
        async def monitor_edge_sessions() -> None:
            while True:
                await asyncio.sleep(5.0)
                await run_in_threadpool(manager.expire_edge_sessions)

        edge_monitor = asyncio.create_task(monitor_edge_sessions())
        try:
            yield
        finally:
            edge_monitor.cancel()
            try:
                await edge_monitor
            except asyncio.CancelledError:
                pass
            logger.info("Dang tat Pipeline Service...")
            manager.close_edge_publishers()
            manager.stop_source()

    app = FastAPI(
        title="VideoMAE Shoplifting Pipeline Service",
        description="FastAPI service controlling YOLO ByteTrack + VideoMAE live detection & streaming.",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.manager = manager
    app.state.uploads_dir = uploads_dir

    async def require_edge_token(x_api_key: str | None = Header(default=None)) -> None:
        if not expected_edge_token:
            raise HTTPException(
                status_code=503,
                detail="Edge API chưa được cấu hình. Hãy đặt biến môi trường EDGE_API_TOKEN.",
            )
        if not x_api_key or not hmac.compare_digest(x_api_key, expected_edge_token):
            raise HTTPException(status_code=401, detail="API key không hợp lệ.")

    @app.get("/api/status")
    async def get_status() -> dict[str, Any]:
        """Return runtime state, progress, score, and summary."""
        return manager.get_status()

    @app.get("/api/edge/config", dependencies=[Depends(require_edge_token)])
    async def get_edge_config() -> dict[str, Any]:
        """Return the exact clip/crop contract expected by the server's VideoMAE bundle."""
        try:
            return await run_in_threadpool(manager.get_edge_contract)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Lỗi tải cấu hình edge: %s", exc)
            raise HTTPException(status_code=500, detail="Không thể tải cấu hình edge.") from exc

    @app.post("/api/edge/clip", dependencies=[Depends(require_edge_token)])
    async def receive_edge_clip(
        cam_id: str = Form(..., min_length=1, max_length=64),
        store_id: str = Form(..., min_length=1, max_length=64),
        track_id: int = Form(..., ge=0),
        session_id: str = Form(..., min_length=1, max_length=128),
        window_id: str = Form(..., min_length=1, max_length=128),
        start_ts: float = Form(...),
        end_ts: float = Form(...),
        frames: list[UploadFile] = File(...),
    ) -> dict[str, Any]:
        """Accept one Pi-generated person clip (JPEG frames) and run VideoMAE on the server."""
        if not EDGE_ID_PATTERN.fullmatch(cam_id):
            raise HTTPException(status_code=422, detail="cam_id chỉ được chứa chữ, số, '-' và '_'.")
        if not EDGE_ID_PATTERN.fullmatch(store_id):
            raise HTTPException(status_code=422, detail="store_id chỉ được chứa chữ, số, '-' và '_'.")
        if not math.isfinite(start_ts) or not math.isfinite(end_ts) or end_ts < start_ts:
            raise HTTPException(status_code=422, detail="Khoảng thời gian clip không hợp lệ.")
        if len(frames) > 64:
            raise HTTPException(status_code=413, detail="Clip có quá nhiều khung hình.")

        try:
            contract = await run_in_threadpool(manager.get_edge_contract)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        expected_count = int(contract["num_frames"])
        if len(frames) != expected_count:
            raise HTTPException(
                status_code=422,
                detail=f"Clip cần đúng {expected_count} khung hình JPEG.",
            )

        decoded: list[np.ndarray] = []
        expected_size = int(contract["frame_size"])
        for index, upload in enumerate(frames):
            if upload.content_type not in ("image/jpeg", "image/jpg"):
                raise HTTPException(status_code=415, detail=f"Khung {index} phải là JPEG.")
            encoded = await upload.read(512 * 1024 + 1)
            if len(encoded) > 512 * 1024:
                raise HTTPException(status_code=413, detail=f"Khung {index} vượt quá 512 KiB.")
            image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (expected_size, expected_size):
                raise HTTPException(
                    status_code=422,
                    detail=f"Khung {index} phải giải mã được và có kích thước {expected_size}x{expected_size}.",
                )
            decoded.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        frames_rgb = np.stack(decoded, axis=0).astype(np.uint8, copy=False)
        try:
            return await run_in_threadpool(
                manager.process_edge_clip,
                frames_rgb=frames_rgb,
                cam_id=cam_id,
                store_id=store_id,
                track_id=track_id,
                session_id=session_id,
                window_id=window_id,
                start_ts=start_ts,
                end_ts=end_ts,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Lỗi xử lý clip từ Pi: %s", exc)
            raise HTTPException(status_code=500, detail="Server không xử lý được clip.") from exc

    @app.post("/api/edge/frame", dependencies=[Depends(require_edge_token)])
    async def receive_edge_frame(
        cam_id: str = Form(..., min_length=1, max_length=64),
        store_id: str = Form(..., min_length=1, max_length=64),
        session_id: str = Form(..., min_length=1, max_length=128),
        people_count: int = Form(..., ge=0, le=128),
        preview_fps: float = Form(...),
        detections_json: str = Form("[]"),
        frame: UploadFile = File(...),
    ) -> dict[str, Any]:
        """Receive a Pi preview and normalized boxes used by the WebRTC overlay."""
        if not EDGE_ID_PATTERN.fullmatch(cam_id) or not EDGE_ID_PATTERN.fullmatch(store_id):
            raise HTTPException(status_code=422, detail="cam_id/store_id không hợp lệ.")
        if not math.isfinite(preview_fps) or not 0 < preview_fps <= 5:
            raise HTTPException(status_code=422, detail="preview_fps phải nằm trong khoảng (0, 5].")
        if frame.content_type not in ("image/jpeg", "image/jpg"):
            raise HTTPException(status_code=415, detail="Preview phải là ảnh JPEG.")
        if len(detections_json) > 65536:
            raise HTTPException(status_code=413, detail="Danh sách khung nhận diện quá lớn.")

        try:
            detections = json.loads(detections_json)
        except json.JSONDecodeError as exc:
            raise HTTPException(
                status_code=422,
                detail="Danh sách khung nhận diện không phải JSON hợp lệ.",
            ) from exc
        if not isinstance(detections, list) or len(detections) > 128:
            raise HTTPException(status_code=422, detail="Danh sách khung nhận diện không hợp lệ.")
        normalized_detections: list[dict[str, Any]] = []
        for detection in detections:
            if not isinstance(detection, dict) or isinstance(detection.get("track_id"), bool):
                raise HTTPException(status_code=422, detail="Thông tin khung nhận diện không hợp lệ.")
            track_id = detection.get("track_id")
            box = detection.get("box")
            score = detection.get("score")
            if not isinstance(track_id, int) or track_id < 0:
                raise HTTPException(status_code=422, detail="track_id không hợp lệ.")
            if not isinstance(box, list) or len(box) != 4:
                raise HTTPException(status_code=422, detail="Tọa độ khung nhận diện không hợp lệ.")
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise HTTPException(status_code=422, detail="Độ tin cậy nhận diện không hợp lệ.")
            if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in box):
                raise HTTPException(status_code=422, detail="Tọa độ khung phải nằm trong khoảng 0 đến 1.")
            try:
                x1, y1, x2, y2 = (float(value) for value in box)
                confidence = float(score)
            except (OverflowError, ValueError) as exc:
                raise HTTPException(
                    status_code=422,
                    detail="Tọa độ khung nhận diện không hợp lệ.",
                ) from exc
            if (
                any(
                    not math.isfinite(value) or value < 0 or value > 1
                    for value in (x1, y1, x2, y2)
                )
                or x1 >= x2
                or y1 >= y2
                or not math.isfinite(confidence)
                or not 0 <= confidence <= 1
            ):
                raise HTTPException(status_code=422, detail="Khung nhận diện hoặc độ tin cậy không hợp lệ.")
            normalized_detections.append(
                {"track_id": track_id, "box": [x1, y1, x2, y2], "score": confidence}
            )

        encoded = await frame.read(1024 * 1024 + 1)
        if len(encoded) > 1024 * 1024:
            raise HTTPException(status_code=413, detail="Preview vượt quá 1 MiB.")
        decoded = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            raise HTTPException(status_code=422, detail="Không giải mã được ảnh preview.")
        height, width = decoded.shape[:2]
        if width > 1280 or height > 720:
            raise HTTPException(status_code=422, detail="Preview tối đa 1280x720.")

        try:
            return await run_in_threadpool(
                manager.update_edge_frame,
                frame_jpeg=encoded,
                cam_id=cam_id,
                store_id=store_id,
                session_id=session_id,
                people_count=people_count,
                preview_fps=preview_fps,
                detections=normalized_detections,
            )
        except Exception as exc:
            logger.exception("Lỗi cập nhật preview từ Pi: %s", exc)
            raise HTTPException(status_code=500, detail="Server không cập nhật được preview.") from exc

    @app.get("/api/edge/detections/{store_id}/{cam_id}")
    async def get_edge_detections(store_id: str, cam_id: str) -> dict[str, Any]:
        """Return the most recent Pi detection boxes for the Dashboard overlay."""
        if not EDGE_ID_PATTERN.fullmatch(cam_id) or not EDGE_ID_PATTERN.fullmatch(store_id):
            raise HTTPException(status_code=422, detail="cam_id/store_id không hợp lệ.")
        return await run_in_threadpool(manager.get_edge_detections, store_id, cam_id)

    @app.get("/api/edge/alert/status", dependencies=[Depends(require_edge_token)])
    async def get_edge_alert_status(
        store_id: str = Query(..., min_length=1, max_length=64),
        cam_id: str = Query(..., min_length=1, max_length=64),
    ) -> dict[str, Any]:
        if not EDGE_ID_PATTERN.fullmatch(cam_id) or not EDGE_ID_PATTERN.fullmatch(store_id):
            raise HTTPException(status_code=422, detail="cam_id/store_id không hợp lệ.")
        return await run_in_threadpool(manager.get_edge_alert_status, store_id, cam_id)

    @app.post("/api/edge/alert/ack", dependencies=[Depends(require_edge_token)])
    async def acknowledge_edge_alert(req: EdgeAlertAckRequest) -> dict[str, Any]:
        if not EDGE_ID_PATTERN.fullmatch(req.cam_id) or not EDGE_ID_PATTERN.fullmatch(req.store_id):
            raise HTTPException(status_code=422, detail="cam_id/store_id không hợp lệ.")
        acknowledged = await run_in_threadpool(
            manager.acknowledge_edge_alert,
            req.store_id,
            req.cam_id,
            req.event_id,
        )
        if not acknowledged:
            raise HTTPException(status_code=409, detail="Cảnh báo đã được xử lý hoặc không còn hoạt động.")
        return {
            "status": "acknowledged",
            "event_id": req.event_id,
            "active": False,
            "available": False,
        }

    @app.post("/api/edge/offline", dependencies=[Depends(require_edge_token)])
    async def edge_client_offline(
        cam_id: str = Form(..., min_length=1, max_length=64),
        store_id: str = Form(..., min_length=1, max_length=64),
        session_id: str = Form(..., min_length=1, max_length=128),
    ) -> dict[str, Any]:
        """Mark a gracefully stopped Pi camera offline; stale clients are expired automatically."""
        if not EDGE_ID_PATTERN.fullmatch(cam_id) or not EDGE_ID_PATTERN.fullmatch(store_id):
            raise HTTPException(status_code=422, detail="cam_id/store_id không hợp lệ.")
        stopped = await run_in_threadpool(
            manager.mark_edge_offline,
            store_id,
            cam_id,
            session_id,
        )
        return {"status": "offline" if stopped else "session_not_found"}

    @app.post("/api/source/start")
    async def start_source(req: StartSourceRequest) -> dict[str, Any]:
        """Start video capture and inference pipeline."""
        try:
            res = manager.start_source(
                source_type=req.type,
                path=req.path,
                index=req.index,
                url=req.url,
                cam_id=req.cam_id,
                store_id=req.store_id,
                pace=req.pace,
                loop=req.loop,
            )
            return res
        except FileNotFoundError as fnf:
            raise HTTPException(status_code=400, detail=str(fnf)) from fnf
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=str(ve)) from ve
        except Exception as exc:
            logger.exception("Loi khi bat dau nguon: %s", exc)
            raise HTTPException(status_code=500, detail=f"Loi khoi dong pipeline: {exc}") from exc

    @app.post("/api/source/stop")
    async def stop_source() -> dict[str, Any]:
        """Stop active video capture and inference pipeline."""
        return manager.stop_source()

    @app.get("/api/scores/{cam_id}")
    async def get_scores(cam_id: str, since: float | None = Query(None)) -> dict[str, Any]:
        """Get time series of anomaly scores for plotting."""
        return manager.get_scores(cam_id=cam_id, since=since)

    @app.post("/api/config")
    async def update_config(req: UpdateConfigRequest) -> dict[str, Any]:
        """Update threshold, K, and cooldown dynamically."""
        return manager.update_config(
            threshold=req.threshold,
            k=req.k,
            cooldown_sec=req.cooldown_sec,
            overlay_polygons=req.overlay_polygons,
            send_mqtt_alerts=req.send_mqtt_alerts,
        )

    @app.post("/api/upload")
    async def upload_video(file: UploadFile = File(...)) -> dict[str, Any]:
        """Upload a video file to data/uploads/ for pipeline processing."""
        filename = Path(file.filename or "uploaded_video.mp4").name
        ext = Path(filename).suffix.lower()
        if ext not in (".mp4", ".avi", ".mov", ".mkv"):
            raise HTTPException(
                status_code=400,
                detail=f"Dinh dang file '{ext}' khong ho tro. Chi chap nhan .mp4, .avi, .mov, .mkv",
            )

        # Sanitize filename with timestamp to avoid collision
        stem = Path(filename).stem
        safe_name = f"{stem}_{int(time.time())}{ext}"
        target_path = uploads_dir / safe_name

        try:
            contents = await file.read()
            with open(target_path, "wb") as f:
                f.write(contents)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Loi luu file upload: {exc}") from exc

        rel_path = f"data/uploads/{safe_name}"
        logger.info("Da luu file upload: %s (%d bytes)", rel_path, len(contents))
        return {
            "status": "uploaded",
            "filename": safe_name,
            "path": rel_path,
            "size": len(contents),
        }

    @app.get("/stream/{cam_id}.mjpg")
    async def stream_mjpeg(cam_id: str) -> StreamingResponse:
        """Stream live MJPEG frames with annotated bounding boxes and scores."""
        return StreamingResponse(
            mjpeg_frame_generator(manager),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    return app


app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="Chay Pipeline Service VideoMAE tren port 8001")
    parser.add_argument("--host", default="0.0.0.0", help="Host bind (mac dinh 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8001, help="Port (mac dinh 8001)")
    parser.add_argument("--bundle", default="models/videomae_bundle", help="Thu muc bundle VideoMAE")
    parser.add_argument("--config", default="configs/default.yaml", help="File cau hinh")
    args = parser.parse_args()

    app_instance = create_app(bundle_dir=args.bundle, config_path=args.config)
    uvicorn.run(app_instance, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
