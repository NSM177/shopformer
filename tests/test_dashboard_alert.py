from pathlib import Path
import sys

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import shoplift_iot.dashboard.app as dashboard_module  # noqa: E402
from shoplift_iot.dashboard.app import create_app  # noqa: E402


def test_dashboard_decision_does_not_acknowledge_alert(monkeypatch, tmp_path: Path):
    calls = []

    class _Response:
        def raise_for_status(self):
            pass

    class _AsyncClient:
        def __init__(self, timeout):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return False

        async def post(self, url, *, headers, json):
            calls.append((url, headers, json))
            return _Response()

    monkeypatch.setattr(dashboard_module.httpx, "AsyncClient", _AsyncClient)
    monkeypatch.setenv("EDGE_API_TOKEN", "edge-test-token")
    monkeypatch.setenv("PIPELINE_SERVICE_URL", "http://pipeline:8001")
    app = create_app(
        db_path_override=tmp_path / "events.db",
        clips_dir_override=tmp_path / "clips",
        start_mqtt=False,
    )
    client = TestClient(app)
    event = {
        "event_id": "event-alert",
        "ts": "2026-11-07T16:10:00+00:00",
        "cam_id": "cam_pi",
        "track_id": 3,
        "score": 0.91,
        "threshold": 0.5,
        "clip_path": "event-alert.mp4",
    }

    assert client.post("/api/events", json=event).status_code == 200
    response = client.post(
        "/api/events/event-alert/decision",
        json={"decision": "confirmed"},
    )

    assert response.status_code == 200
    assert calls == []


def test_dashboard_exposes_alert_status_and_acknowledgement(monkeypatch, tmp_path: Path):
    calls = []

    class _Response:
        def __init__(self, data=None):
            self.data = data or {"active": True, "available": True, "event_id": "event-alert"}

        def raise_for_status(self):
            pass

        def json(self):
            return self.data

    class _AsyncClient:
        def __init__(self, timeout):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return False

        async def get(self, url, *, headers, params):
            calls.append(("GET", url, headers, params))
            return _Response()

        async def post(self, url, *, headers, json):
            calls.append(("POST", url, headers, json))
            acknowledged = url.endswith("/alert/ack")
            return _Response(
                {
                    "status": "acknowledged" if acknowledged else "updated",
                    "event_id": json["event_id"],
                    "active": False,
                    "available": False,
                }
            )

    monkeypatch.setattr(dashboard_module.httpx, "AsyncClient", _AsyncClient)
    monkeypatch.setenv("EDGE_API_TOKEN", "edge-test-token")
    monkeypatch.setenv("PIPELINE_SERVICE_URL", "http://pipeline:8001")
    app = create_app(
        db_path_override=tmp_path / "events.db",
        clips_dir_override=tmp_path / "clips",
        start_mqtt=False,
    )
    client = TestClient(app)
    event = {
        "event_id": "event-alert",
        "ts": "2026-11-07T16:10:00+00:00",
        "cam_id": "cam_pi",
        "track_id": 3,
        "score": 0.91,
        "threshold": 0.5,
        "clip_path": "event-alert.mp4",
    }
    assert client.post("/api/events", json=event).status_code == 200

    status = client.get("/api/alert/status?cam_id=cam_pi")
    assert status.status_code == 200
    assert status.json()["active"] is True

    control = client.post(
        "/api/alert/ack",
        json={"cam_id": "cam_pi", "event_id": "event-alert"},
    )
    assert control.status_code == 200
    assert control.json()["active"] is False
    assert calls == [
        (
            "GET",
            "http://pipeline:8001/api/edge/alert/status",
            {"X-API-Key": "edge-test-token"},
            {"store_id": "store_01", "cam_id": "cam_pi"},
        ),
        (
            "POST",
            "http://pipeline:8001/api/edge/alert/ack",
            {"X-API-Key": "edge-test-token"},
            {"store_id": "store_01", "cam_id": "cam_pi", "event_id": "event-alert"},
        ),
    ]
