"""Unit and API tests for empty-cart detection flow (CartMonitorManager + FastAPI)."""
from __future__ import annotations

from pathlib import Path
import sys

import cv2
from fastapi.testclient import TestClient
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from shoplift_iot.pipeline_service.app import create_app
from shoplift_iot.pipeline_service.cart_monitor import CartMonitorManager


def test_cart_monitor_detect_image_bytes() -> None:
    mgr = CartMonitorManager(project_root=PROJECT_ROOT, conf_threshold=0.35)
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    res = mgr.detect_image_bytes(buf.tobytes())
    assert "is_empty" in res
    assert isinstance(res["empty_count"], int)
    assert res["image_b64"].startswith("data:image/jpeg;base64,")


def test_cart_api_endpoints() -> None:
    app = create_app()
    client = TestClient(app)

    r_status = client.get("/api/cart/status")
    assert r_status.status_code == 200
    body = r_status.json()
    assert body["state"] == "IDLE"
    assert "conf_threshold" in body

    r_cfg = client.post("/api/cart/config", json={"conf_threshold": 0.45})
    assert r_cfg.status_code == 200
    assert r_cfg.json()["conf_threshold"] == 0.45

    img = np.zeros((320, 320, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    r_img = client.post(
        "/api/cart/detect_image",
        files={"file": ("test.jpg", buf.tobytes(), "image/jpeg")},
    )
    assert r_img.status_code == 200
    img_body = r_img.json()
    assert img_body["empty_count"] == 0
    assert img_body["is_empty"] is False
