import io
from pathlib import Path
from types import SimpleNamespace
import pytest
from fastapi.testclient import TestClient
import cv2
import numpy as np

from shoplift_iot.pipeline_service.app import create_app
from shoplift_iot.pipeline_service.service import PipelineManager, create_placeholder_frame, verify_bundle_files
from shoplift_iot.vision.person_clips import PersonClipBuffer


@pytest.fixture
def client():
    app = create_app(bundle_dir="models/videomae_bundle", config_path="configs/default.yaml")
    return TestClient(app)


def test_verify_bundle_files_success():
    missing = verify_bundle_files("models/videomae_bundle")
    assert missing == [], f"Missing files in real bundle: {missing}"


def test_verify_bundle_files_missing(tmp_path):
    missing = verify_bundle_files(tmp_path)
    assert len(missing) == 5


def test_create_placeholder_frame():
    jpeg = create_placeholder_frame("Test")
    assert isinstance(jpeg, bytes)
    assert jpeg.startswith(b"\xff\xd8")  # JPEG SOI marker


def test_get_status_initial(client):
    res = client.get("/api/status")
    assert res.status_code == 200
    data = res.json()
    assert "running" in data
    assert "state" in data
    assert "threshold" in data
    assert "k" in data
    assert data["running"] is False


def test_update_config(client):
    res = client.post("/api/config", json={"threshold": 0.65, "k": 4, "cooldown_sec": 15.0})
    assert res.status_code == 200
    data = res.json()
    assert data["threshold"] == 0.65
    assert data["k"] == 4
    assert data["cooldown_sec"] == 15.0

    # Verify status reflects updated config
    status = client.get("/api/status").json()
    assert status["threshold"] == 0.65
    assert status["k"] == 4


def test_upload_invalid_file_extension(client):
    file_content = b"dummy text"
    res = client.post(
        "/api/upload",
        files={"file": ("test.txt", io.BytesIO(file_content), "text/plain")},
    )
    assert res.status_code == 400
    assert "khong ho tro" in res.json()["detail"]


def test_upload_valid_video(client):
    file_content = b"\x00\x00\x00\x18ftypmp42" + b"A" * 100
    res = client.post(
        "/api/upload",
        files={"file": ("sample_test.mp4", io.BytesIO(file_content), "video/mp4")},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "uploaded"
    assert "sample_test" in data["filename"]
    assert Path(data["path"]).exists()
    # Clean up uploaded test file
    Path(data["path"]).unlink(missing_ok=True)


def test_start_source_invalid_file(client):
    res = client.post(
        "/api/source/start",
        json={"type": "file", "path": "data/non_existent_video_12345.mp4"},
    )
    assert res.status_code == 400
    assert "Không tìm thấy file" in res.json()["detail"]


def test_start_source_invalid_type(client):
    res = client.post(
        "/api/source/start",
        json={"type": "unknown_type"},
    )
    assert res.status_code == 400


def test_stop_source(client):
    res = client.post("/api/source/stop")
    assert res.status_code == 200
    assert res.json()["status"] == "stopped"


def test_get_scores_empty(client):
    res = client.get("/api/scores/cam_01")
    assert res.status_code == 200
    data = res.json()
    assert data["cam_id"] == "cam_01"
    assert isinstance(data["scores"], list)


def test_edge_config_requires_api_token(monkeypatch):
    app = create_app(edge_api_token="edge-test-token")
    manager = app.state.manager
    monkeypatch.setattr(manager, "get_edge_contract", lambda: {"num_frames": 16, "frame_size": 224})
    client = TestClient(app)

    assert client.get("/api/edge/config").status_code == 401
    response = client.get("/api/edge/config", headers={"X-API-Key": "edge-test-token"})
    assert response.status_code == 200
    assert response.json()["num_frames"] == 16


def test_edge_alert_status_and_ack_require_matching_event():
    app = create_app(edge_api_token="edge-test-token")
    manager = app.state.manager
    key = ("store_01", "cam_pi")
    manager._edge_alert_states[key] = {
        "event_id": "event-1",
        "active": True,
        "dismissed": False,
    }
    client = TestClient(app)
    headers = {"X-API-Key": "edge-test-token"}

    status = client.get(
        "/api/edge/alert/status",
        params={"store_id": "store_01", "cam_id": "cam_pi"},
        headers=headers,
    )
    assert status.status_code == 200
    assert status.json()["active"] is True

    wrong_event = client.post(
        "/api/edge/alert/ack",
        headers=headers,
        json={"store_id": "store_01", "cam_id": "cam_pi", "event_id": "event-old"},
    )
    assert wrong_event.status_code == 409
    assert manager._edge_alert_states[key]["active"] is True

    acknowledged = client.post(
        "/api/edge/alert/ack",
        headers=headers,
        json={"store_id": "store_01", "cam_id": "cam_pi", "event_id": "event-1"},
    )
    assert acknowledged.status_code == 200
    assert acknowledged.json()["status"] == "acknowledged"

    status = client.get(
        "/api/edge/alert/status",
        params={"store_id": "store_01", "cam_id": "cam_pi"},
        headers=headers,
    )
    assert status.json()["active"] is False
    assert status.json()["available"] is False


def test_edge_clip_validates_frame_count(monkeypatch):
    app = create_app(edge_api_token="edge-test-token")
    manager = app.state.manager
    monkeypatch.setattr(manager, "get_edge_contract", lambda: {"num_frames": 2, "frame_size": 224})
    client = TestClient(app)
    ok, encoded = cv2.imencode(".jpg", np.zeros((224, 224, 3), dtype=np.uint8))
    assert ok

    response = client.post(
        "/api/edge/clip",
        headers={"X-API-Key": "edge-test-token"},
        data={
            "cam_id": "cam_pi",
            "store_id": "store_01",
            "track_id": "3",
            "session_id": "session-1",
            "window_id": "window-1",
            "start_ts": "1.0",
            "end_ts": "3.0",
        },
        files=[("frames", ("frame.jpg", encoded.tobytes(), "image/jpeg"))],
    )
    assert response.status_code == 422
    assert "đúng 2" in response.json()["detail"]


def test_edge_clip_decodes_jpegs_and_calls_server_inference(monkeypatch):
    app = create_app(edge_api_token="edge-test-token")
    manager = app.state.manager
    monkeypatch.setattr(manager, "get_edge_contract", lambda: {"num_frames": 2, "frame_size": 224})
    received = {}

    def process_edge_clip(**kwargs):
        received.update(kwargs)
        return {"status": "scored", "score": 0.9, "state": "SUSPECT", "alert": None}

    monkeypatch.setattr(manager, "process_edge_clip", process_edge_clip)
    client = TestClient(app)
    ok, encoded = cv2.imencode(".jpg", np.full((224, 224, 3), (0, 0, 255), dtype=np.uint8))
    assert ok

    response = client.post(
        "/api/edge/clip",
        headers={"X-API-Key": "edge-test-token"},
        data={
            "cam_id": "cam_pi",
            "store_id": "store_01",
            "track_id": "3",
            "session_id": "session-1",
            "window_id": "window-1",
            "start_ts": "1.0",
            "end_ts": "3.0",
        },
        files=[
            ("frames", ("frame_0.jpg", encoded.tobytes(), "image/jpeg")),
            ("frames", ("frame_1.jpg", encoded.tobytes(), "image/jpeg")),
        ],
    )
    assert response.status_code == 200
    assert received["frames_rgb"].shape == (2, 224, 224, 3)
    decoded_pixel = received["frames_rgb"][0, 100, 100]
    assert decoded_pixel[0] > 245 and decoded_pixel[1] < 10 and decoded_pixel[2] < 10
    assert received["window_id"] == "window-1"


def test_edge_contract_emits_clips_at_pi_inference_rate(monkeypatch, tmp_path):
    manager = PipelineManager(
        project_root=tmp_path,
        bundle_dir=tmp_path / "bundle",
        config_path=Path(__file__).resolve().parents[1] / "configs" / "default.yaml",
    )
    manager.predictor = SimpleNamespace(n_frames=16, size=224, clip_sec=3.0, meta={})
    monkeypatch.setattr(manager, "_ensure_models_loaded", lambda load_tracker=True: None)

    contract = manager.get_edge_contract()
    assert contract["min_frames"] == 2
    clip_buffer = PersonClipBuffer(
        clip_sec=contract["clip_sec"],
        hop_sec=contract["hop_sec"],
        n_frames=contract["num_frames"],
        size=contract["frame_size"],
        min_span_ratio=contract["min_span_ratio"],
        min_frames=contract["min_frames"],
        stale_sec=contract["stale_sec"],
        square=contract["square"],
        mask_others=contract["mask_others"],
    )
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    pose = SimpleNamespace(track_id=7, bbox_xywh=np.array([32, 32, 20, 30]), score=0.9)

    assert clip_buffer.update(0.0, frame, [pose]) == []
    windows = clip_buffer.update(3.0, frame, [pose])
    assert len(windows) == 1
    assert windows[0].frames_rgb.shape == (16, 224, 224, 3)


def test_edge_frame_updates_live_mjpeg_preview_and_status():
    app = create_app(edge_api_token="edge-test-token")
    manager = app.state.manager
    client = TestClient(app)
    manager._edge_publishers[("store_01", "cam_pi")] = SimpleNamespace(close=lambda: None)
    ok, encoded = cv2.imencode(".jpg", np.full((240, 320, 3), (0, 0, 255), dtype=np.uint8))
    assert ok

    response = client.post(
        "/api/edge/frame",
        headers={"X-API-Key": "edge-test-token"},
        data={
            "cam_id": "cam_pi",
            "store_id": "store_01",
            "session_id": "session-1",
            "people_count": "1",
            "preview_fps": "5.0",
            "detections_json": '[{"track_id":7,"box":[0.1,0.2,0.4,0.8],"score":0.93}]',
        },
        files={"frame": ("preview.jpg", encoded.tobytes(), "image/jpeg")},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "preview_updated"
    assert manager.latest_jpeg == encoded.tobytes()
    status = manager.get_status()
    assert status["running"] is True
    assert status["source_type"] == "edge"
    assert status["fps"] == 5.0
    assert status["people_count"] == 1
    assert status["error"] is None
    detections = client.get("/api/edge/detections/store_01/cam_pi")
    assert detections.status_code == 200
    assert detections.json()["detections"] == [
        {"track_id": 7, "box": [0.1, 0.2, 0.4, 0.8], "score": 0.93}
    ]


def test_edge_preview_does_not_replace_active_file_source():
    app = create_app(edge_api_token="edge-test-token")
    manager = app.state.manager
    old_frame = b"active-file-frame"
    edge_frame = b"edge-preview-frame"
    manager.latest_jpeg = old_frame
    manager.is_running = True
    manager.state = "RUNNING"
    manager.source_info = {"type": "file", "source": "sample.mp4"}
    manager._edge_publishers[("store_01", "cam_pi")] = SimpleNamespace(close=lambda: None)

    manager.update_edge_frame(
        frame_jpeg=edge_frame,
        cam_id="cam_pi",
        store_id="store_01",
        session_id="session-1",
        people_count=1,
        preview_fps=5.0,
        detections=[],
    )

    assert manager.latest_jpeg == old_frame
    status = manager.get_status()
    assert status["running"] is True
    assert status["source_type"] == "file"
    assert status["source_name"] == "sample.mp4"


def test_edge_frame_rejects_out_of_range_detection_boxes():
    app = create_app(edge_api_token="edge-test-token")
    client = TestClient(app)
    ok, encoded = cv2.imencode(".jpg", np.zeros((240, 320, 3), dtype=np.uint8))
    assert ok

    response = client.post(
        "/api/edge/frame",
        headers={"X-API-Key": "edge-test-token"},
        data={
            "cam_id": "cam_pi",
            "store_id": "store_01",
            "session_id": "session-1",
            "people_count": "1",
            "preview_fps": "5.0",
            "detections_json": '[{"track_id":7,"box":[-0.1,0.2,0.4,0.8],"score":0.93}]',
        },
        files={"frame": ("preview.jpg", encoded.tobytes(), "image/jpeg")},
    )

    assert response.status_code == 422


def test_edge_clip_is_scored_and_idempotent(tmp_path, monkeypatch):
    class _Predictor:
        n_frames = 16
        size = 224
        clip_sec = 3.0
        meta = {}

        def predict(self, frames_rgb):
            return 0.9

    class _Publisher:
        def __init__(self):
            self.events = []
            self.closed = False

        def publish_event(self, event):
            self.events.append(event)
            return True

        def close(self):
            self.closed = True

    manager = PipelineManager(
        project_root=tmp_path,
        bundle_dir=tmp_path / "bundle",
        config_path=Path(__file__).resolve().parents[1] / "configs" / "default.yaml",
    )
    manager.predictor = _Predictor()
    manager.threshold = 0.5
    manager.consecutive_k = 2
    manager.smooth_windows = 1
    monkeypatch.setattr(manager, "_ensure_models_loaded", lambda load_tracker=True: None)
    publisher = _Publisher()
    monkeypatch.setattr(manager, "_get_edge_publisher", lambda *args: publisher)
    manager._edge_publishers[("store_01", "cam_pi")] = publisher
    frames = np.zeros((16, 224, 224, 3), dtype=np.uint8)

    def submit(window_id):
        return manager.process_edge_clip(
            frames_rgb=frames,
            cam_id="cam_pi",
            store_id="store_01",
            track_id=7,
            session_id="session-1",
            window_id=window_id,
            start_ts=0.0,
            end_ts=3.0,
        )

    first = submit("window-1")
    assert first["state"] == "SUSPECT"
    assert first["alert"] is None
    second = submit("window-2")
    assert second["alert"] is not None
    assert len(publisher.events) == 1
    assert (tmp_path / second["alert"]["clip_path"]).exists()
    event_id = second["alert"]["event_id"]
    duplicate = submit("window-2")
    assert duplicate["duplicate"] is True
    assert len(publisher.events) == 1
    assert manager.mark_edge_offline("store_01", "cam_pi", "wrong-session") is False
    assert manager.mark_edge_offline("store_01", "cam_pi", "session-1") is True
    assert publisher.closed is True
    assert manager.get_edge_alert_status("store_01", "cam_pi")["active"] is True
    assert manager.acknowledge_edge_alert("store_01", "cam_pi", event_id) is True
    assert manager.get_edge_alert_status("store_01", "cam_pi")["active"] is False


@pytest.mark.asyncio
async def test_mjpeg_stream_generator():
    from shoplift_iot.pipeline_service.app import mjpeg_frame_generator
    from shoplift_iot.pipeline_service.service import PipelineManager

    mgr = PipelineManager(bundle_dir="models/videomae_bundle", config_path="configs/default.yaml")
    chunks = []
    async for chunk in mjpeg_frame_generator(mgr, max_frames=2):
        chunks.append(chunk)

    assert len(chunks) == 2
    assert b"--frame\r\n" in chunks[0]
    assert b"Content-Type: image/jpeg\r\n" in chunks[0]
