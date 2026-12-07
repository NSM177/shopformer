"""FastAPI web dashboard, door command/status bridge, and background MQTT subscriber for anomaly alerts."""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import asynccontextmanager
import hmac
import json
import os
from pathlib import Path
import secrets
import time
from typing import Any, Mapping

DEFAULT_ADMIN_TOKEN = "shopformer-admin-secret-2026"

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
try:
    import httpx
except ImportError:
    httpx = None
import paho.mqtt.client as mqtt
from pydantic import BaseModel
import uvicorn

from shoplift_iot.actuators.door_controller import DoorController
from shoplift_iot.config import PROJECT_ROOT, AppConfig, load_app_config
from shoplift_iot.contracts import DoorCommand, DoorStatus, to_vn_iso
from shoplift_iot.dashboard.clips import build_clips_router
from shoplift_iot.dashboard.db import EventDatabase
from shoplift_iot.dashboard.events import build_events_router
from shoplift_iot.dashboard.pipeline_proxy import build_pipeline_router
from shoplift_iot.messaging.mqtt_pub import MQTTPublisher
from shoplift_iot.messaging.telegram_bot import TelegramAlertBot

TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "index.html"


class DoorCommandRequest(BaseModel):
    """Request body for issuing a lock/unlock door command from Admin Dashboard."""

    action: str  # "lock" | "unlock"
    reason: str = "admin_dashboard"
    event_id: str = ""
    ttl_sec: int = 45
    actor: str = "admin_dashboard"
    token: str | None = None


class AdminLoginRequest(BaseModel):
    """Request body for authenticating an Admin session."""

    password: str = ""
    token: str = ""


class MQTTEventSubscriber:
    """Background MQTT bridge listening for alerts, door status, and camera status, and publishing `door/cmd`."""

    def __init__(
        self,
        db: EventDatabase,
        broker_host: str = "localhost",
        broker_port: int = 1883,
        store_id: str = "store_01",
        topic_filter: str = "store/+/cam/+/alert",
        door_status_filter: str = "store/+/door/status",
        cam_status_filter: str = "store/+/cam/+/status",
        door_cmd_topic_template: str = "store/{store_id}/door/cmd",
        telegram_bot: TelegramAlertBot | None = None,
        clips_dir: Path | None = None,
        door_controller: DoorController | None = None,
    ) -> None:
        self.db = db
        self.broker_host = broker_host
        self.broker_port = int(broker_port)
        self.store_id = str(store_id)
        self.topic_filter = topic_filter
        self.door_status_filter = door_status_filter
        self.cam_status_filter = cam_status_filter
        self.door_cmd_topic = door_cmd_topic_template.format(store_id=self.store_id)
        self.telegram_bot = telegram_bot
        self.clips_dir = clips_dir
        self.door_controller = door_controller

        self.door_status: dict[str, Any] = DoorStatus.create(state="unlocked", event_id="").to_dict()
        self.cam_status: dict[str, str] = {}
        self.published_door_commands: list[dict[str, Any]] = []

        self._client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        mqtt_u = os.environ.get("MQTT_DASHBOARD_USER") or os.environ.get("MQTT_USERNAME") or "dashboard"
        mqtt_p = os.environ.get("MQTT_DASHBOARD_PASS") or os.environ.get("MQTT_PASSWORD") or "dashboard_secret_2026"
        if mqtt_u and hasattr(self._client, "username_pw_set"):
            try:
                self._client.username_pw_set(mqtt_u, mqtt_p)
            except Exception:
                pass
        self._client.on_connect = self._on_connect
        self._client.on_disconnect = self._on_disconnect
        self._client.on_message = self._on_message
        self._running = False

    def _on_connect(
        self,
        client: mqtt.Client,
        userdata: Any,
        flags: Any,
        reason_code: Any,
        properties: Any = None,
    ) -> None:
        client.subscribe(self.topic_filter, qos=1)
        client.subscribe(self.door_status_filter, qos=1)
        client.subscribe(self.cam_status_filter, qos=1)

    def _on_disconnect(self, *args: Any, **kwargs: Any) -> None:
        """Fail-safe: if MQTT broker disconnects, immediately reflect UNLOCKED door state."""
        if self.door_controller is not None:
            st = self.door_controller.fail_safe_unlock(reason="mqtt_broker_disconnected")
            self.door_status = st.to_dict()
        else:
            self.door_status = DoorStatus.create(state="unlocked", event_id="").to_dict()

    def _on_message(
        self,
        client: mqtt.Client,
        userdata: Any,
        msg: mqtt.MQTTMessage,
    ) -> None:
        topic = str(msg.topic or "")
        try:
            raw_text = msg.payload.decode("utf-8").strip()
            if topic.endswith("/door/status"):
                data = json.loads(raw_text)
                status = DoorStatus(
                    state=str(data.get("state", "unlocked")),
                    ts=to_vn_iso(str(data.get("ts", ""))),
                    event_id=str(data.get("event_id", "")),
                )
                self.door_status = status.to_dict()
                if self.door_controller is not None:
                    with self.door_controller._lock:
                        self.door_controller.state = status.state
                        self.door_controller.current_event_id = status.event_id
                        if status.state == "unlocked":
                            self.door_controller.lock_deadline = None
                return

            if topic.endswith("/status") and "/cam/" in topic:
                parts = topic.split("/")
                cam_id = parts[3] if len(parts) >= 4 else "cam_01"
                state_val = raw_text.strip('"').lower()
                if state_val in ("online", "offline"):
                    self.cam_status[cam_id] = state_val
                return

            payload = json.loads(raw_text)
            clean = MQTTPublisher.validate_payload(payload)
            clean["ts"] = to_vn_iso(str(clean["ts"]))
            saved = self.db.upsert_event(clean)
            if self.telegram_bot is not None and self.telegram_bot.is_enabled:
                clip_file = None
                if self.clips_dir is not None and saved.get("clip_path"):
                    clip_file = self.clips_dir / Path(str(saved["clip_path"])).name
                self.telegram_bot.send_alert(saved, clip_file=clip_file)
        except Exception as exc:
            print(f"[MQTTEventSubscriber] Invalid message on {topic}: {exc}")

    def publish_door_command(self, cmd: DoorCommand) -> dict[str, Any]:
        """Publish `DoorCommand` JSON to `store/{store_id}/door/cmd` with QoS 1."""
        payload_dict = cmd.to_dict()
        self.published_door_commands.append(payload_dict)
        if self._running:
            try:
                self._client.publish(
                    self.door_cmd_topic,
                    payload=json.dumps(payload_dict, ensure_ascii=False),
                    qos=1,
                    retain=False,
                )
            except Exception as exc:
                print(f"[MQTTEventSubscriber] Warning: Failed to publish door/cmd ({exc})")
        return payload_dict

    def start(self) -> bool:
        """Connect to broker and start background network loop."""
        try:
            self._client.connect_async(self.broker_host, self.broker_port, keepalive=60)
            self._client.loop_start()
            self._running = True
            return True
        except Exception as exc:
            print(f"[MQTTEventSubscriber] Warning: Could not start subscriber ({exc})")
            return False

    def stop(self) -> None:
        """Stop background MQTT subscriber loop."""
        if self._running:
            try:
                self._client.loop_stop()
                self._client.disconnect()
            except Exception:
                pass
            self._running = False


def create_app(
    config_path: Path | str | AppConfig | Mapping[str, Any] | None = None,
    db_path_override: Path | None = None,
    clips_dir_override: Path | None = None,
    audit_log_override: Path | None = None,
    start_mqtt: bool = True,
) -> FastAPI:
    """Create and configure the FastAPI dashboard application."""
    cfg = load_app_config(config_path, project_root=PROJECT_ROOT)

    db_path = db_path_override or cfg.resolve_path(cfg.paths["db_path"])
    clips_dir = clips_dir_override or cfg.resolve_path(cfg.paths["clips_dir"])
    clips_dir.mkdir(parents=True, exist_ok=True)

    door_cfg = cfg.door
    audit_log_path = audit_log_override or cfg.resolve_path(
        door_cfg.get("audit_log_path", "data/door_audit.log")
    )
    default_ttl_sec = int(door_cfg.get("default_ttl_sec", 45))
    max_ttl_sec = int(door_cfg.get("max_ttl_sec", 120))
    auto_lock = bool(cfg.alerting.get("auto_lock", False))
    if auto_lock:
        raise RuntimeError(
            "Vi phạm ràng buộc an toàn P0 (M17): auto_lock=True bị cấm tuyệt đối! "
            "Hệ thống từ chối khởi động. Chỉ Admin mới được phép khóa cửa."
        )

    def _get_admin_secret() -> str:
        return (
            os.environ.get("ADMIN_API_TOKEN")
            or os.environ.get("DASHBOARD_ADMIN_TOKEN")
            or os.environ.get("ADMIN_PASSWORD")
            or DEFAULT_ADMIN_TOKEN
        ).strip()

    admin_sessions: dict[str, float] = {}
    cmd_rate_timestamps: deque[float] = deque()
    rate_limit_max_per_min = int(os.environ.get("DOOR_CMD_RATE_LIMIT", "15"))

    def _verify_admin_auth(req_obj: Request, body_token: str | None = None) -> tuple[bool, str]:
        """Verify admin token/session in constant time using hmac.compare_digest."""
        secret = _get_admin_secret()
        candidates: list[tuple[str, str]] = []
        auth_hdr = req_obj.headers.get("authorization", "")
        if auth_hdr.lower().startswith("bearer "):
            candidates.append((auth_hdr[7:].strip(), "admin_bearer"))
        x_tok = req_obj.headers.get("x-admin-token", "").strip()
        if x_tok:
            candidates.append((x_tok, "admin_token"))
        cookie_tok = req_obj.cookies.get("admin_session", "").strip()
        if cookie_tok:
            candidates.append((cookie_tok, "admin_session"))
        if body_token and str(body_token).strip():
            candidates.append((str(body_token).strip(), "admin_body_token"))

        now_ts = time.monotonic()
        # Clean expired sessions
        for s_tok, exp in list(admin_sessions.items()):
            if now_ts > exp:
                admin_sessions.pop(s_tok, None)

        for cand, src_name in candidates:
            if not cand:
                continue
            if hmac.compare_digest(cand.encode("utf-8"), secret.encode("utf-8")):
                return True, src_name
            for s_tok in list(admin_sessions.keys()):
                if hmac.compare_digest(cand.encode("utf-8"), s_tok.encode("utf-8")):
                    return True, "admin_session"
        return False, "unauthenticated"

    broker_host = os.environ.get("MQTT_BROKER_HOST", str(cfg.mqtt["broker_host"]))
    broker_port = int(os.environ.get("MQTT_BROKER_PORT", cfg.mqtt["broker_port"]))
    store_id = os.environ.get("STORE_ID", str(cfg.mqtt.get("store_id", "store_01")))

    db = EventDatabase(db_path)

    # Local fail-safe DoorController mirror for TTL enforcement, audit logging, and offline/test mode
    door_controller = DoorController(
        store_id=store_id,
        broker_host=broker_host,
        broker_port=broker_port,
        default_ttl_sec=default_ttl_sec,
        max_ttl_sec=max_ttl_sec,
        audit_log_path=audit_log_path,
        auto_connect=False,
    )

    telegram_bot = TelegramAlertBot(
        default_ttl_sec=default_ttl_sec,
        max_ttl_sec=max_ttl_sec,
        audit_log_path=audit_log_path,
    )

    subscriber = MQTTEventSubscriber(
        db=db,
        broker_host=broker_host,
        broker_port=broker_port,
        store_id=store_id,
        topic_filter="store/+/cam/+/alert",
        telegram_bot=telegram_bot,
        clips_dir=clips_dir,
        door_controller=door_controller,
    )

    def _execute_door_command(cmd: DoorCommand, actor: str = "admin_dashboard") -> dict[str, Any]:
        log_row = db.log_door_command(
            action=cmd.action,
            reason=cmd.reason,
            event_id=cmd.event_id,
            ttl_sec=cmd.ttl_sec,
            actor=actor,
        )
        raw_cmd = cmd.to_dict()
        raw_cmd["actor"] = actor
        status = door_controller.handle_command(raw_cmd)
        subscriber.door_status = status.to_dict()
        subscriber.publish_door_command(cmd)
        return {
            "command": cmd.to_dict(),
            "door_status": subscriber.door_status,
            "remaining_ttl_sec": round(door_controller.remaining_ttl(), 1),
            "log": log_row,
        }

    telegram_bot.on_door_command = _execute_door_command

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if start_mqtt:
            subscriber.start()
        try:
            yield
        finally:
            subscriber.stop()

    app = FastAPI(title="Shopformer IoT Alert Dashboard", lifespan=lifespan)
    app.state.db = db
    app.state.clips_dir = clips_dir
    app.state.subscriber = subscriber
    app.state.door_controller = door_controller
    app.state.telegram_bot = telegram_bot

    static_assets_dir = Path(__file__).resolve().parent / "static" / "assets"
    if static_assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(static_assets_dir)), name="assets")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_content = TEMPLATE_PATH.read_text(encoding="utf-8")
        return HTMLResponse(content=html_content)

    app.include_router(build_events_router(db, telegram_bot, clips_dir))

    @app.get("/api/door/status")
    def get_door_status(limit_logs: int = 20) -> dict[str, Any]:
        expired = door_controller.tick()
        if expired is not None:
            subscriber.door_status = expired.to_dict()
        subscriber.door_status["ts"] = to_vn_iso(str(subscriber.door_status.get("ts", "")))
        return {
            "door_status": subscriber.door_status,
            "remaining_ttl_sec": round(door_controller.remaining_ttl(), 1),
            "cam_status": subscriber.cam_status,
            "mqtt_connected": subscriber._running,
            "store_id": store_id,
            "default_ttl_sec": default_ttl_sec,
            "max_ttl_sec": max_ttl_sec,
            "auto_lock": auto_lock,
            "logs": db.list_door_logs(limit=limit_logs),
        }

    @app.post("/api/auth/login")
    def admin_login(req: AdminLoginRequest, response: Response) -> dict[str, Any]:
        """Authenticate admin password/token in constant time and issue a session token."""
        secret = _get_admin_secret()
        provided = (req.password or req.token or "").strip()
        if not provided or not hmac.compare_digest(provided.encode("utf-8"), secret.encode("utf-8")):
            door_controller._write_audit_log(
                actor="unauthenticated",
                action="login_failed",
                reason="invalid_admin_credentials",
                event_id="",
                ttl_sec=0,
                resulting_state=door_controller.state,
            )
            raise HTTPException(status_code=401, detail="Sai mật khẩu hoặc token Admin (401 Unauthorized)")
        session_tok = secrets.token_hex(24)
        admin_sessions[session_tok] = time.monotonic() + 3600.0 * 8
        response.set_cookie(key="admin_session", value=session_tok, httponly=True, samesite="lax")
        door_controller._write_audit_log(
            actor="admin_session",
            action="login_success",
            reason="admin_login",
            event_id="",
            ttl_sec=0,
            resulting_state=door_controller.state,
        )
        return {"status": "authenticated", "token": session_tok}

    @app.post("/api/door/cmd")
    def send_door_command(req: DoorCommandRequest, request: Request) -> dict[str, Any]:
        action = str(req.action or "").strip().lower()
        ok_auth, auth_actor = _verify_admin_auth(request, body_token=req.token)
        if not ok_auth:
            door_controller._write_audit_log(
                actor="unauthenticated",
                action=f"rejected_{action or 'unknown'}",
                reason="unauthorized_401",
                event_id=str(req.event_id or ""),
                ttl_sec=0,
                resulting_state=door_controller.state,
            )
            db.log_door_command(
                action=f"rejected_{action or 'unknown'}",
                reason="unauthorized_401",
                event_id=str(req.event_id or ""),
                ttl_sec=0,
                actor="unauthenticated",
            )
            raise HTTPException(
                status_code=401,
                detail="Yêu cầu xác thực Admin (token/session) để điều khiển cửa (401 Unauthorized)",
            )

        # Rate limiting (sliding 60s window)
        now_m = time.monotonic()
        while cmd_rate_timestamps and (now_m - cmd_rate_timestamps[0]) > 60.0:
            cmd_rate_timestamps.popleft()
        if len(cmd_rate_timestamps) >= rate_limit_max_per_min:
            door_controller._write_audit_log(
                actor=auth_actor,
                action=f"rate_limited_{action}",
                reason="rate_limit_exceeded_429",
                event_id=str(req.event_id or ""),
                ttl_sec=0,
                resulting_state=door_controller.state,
            )
            raise HTTPException(
                status_code=429,
                detail="Quá giới hạn tần suất lệnh điều khiển cửa (429 Too Many Requests)",
            )
        cmd_rate_timestamps.append(now_m)

        if action not in ("lock", "unlock"):
            raise HTTPException(status_code=400, detail="Action must be 'lock' or 'unlock'")

        ttl_sec = int(req.ttl_sec) if action == "lock" else 0
        if action == "lock":
            if ttl_sec <= 0:
                raise HTTPException(status_code=400, detail="ttl_sec must be positive for 'lock'")
            ttl_sec = min(ttl_sec, max_ttl_sec)

        cmd = DoorCommand(
            action=action,
            reason=str(req.reason or f"admin_dashboard:{action}"),
            event_id=str(req.event_id or "manual_dashboard"),
            ttl_sec=ttl_sec if action == "lock" else 1,
        )
        # For unlock, preserve ttl_sec=0 in MQTT JSON contract
        if action == "unlock":
            object.__setattr__(cmd, "ttl_sec", 0)

        actor = str(req.actor or auth_actor or "admin_dashboard")
        return _execute_door_command(cmd, actor=actor)

    app.include_router(build_clips_router(clips_dir))
    app.include_router(
        build_pipeline_router(os.environ.get("PIPELINE_SERVICE_URL", "http://localhost:8001"))
    )

    return app


def main() -> None:
    """Run the FastAPI dashboard server."""
    parser = argparse.ArgumentParser(description="Start Shopformer IoT Dashboard server.")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--host", type=str, default=None, help="Bind host override.")
    parser.add_argument("--port", type=int, default=None, help="Bind port override.")
    args = parser.parse_args()

    cfg = load_app_config(args.config, project_root=PROJECT_ROOT)

    host = args.host or str(cfg.dashboard["host"])
    port = int(args.port or cfg.dashboard["port"])
    app = create_app(config_path=cfg, start_mqtt=True)
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
