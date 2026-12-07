"""GD5: Fail-safe IoT door controller subscribing to `door/cmd` and publishing retained `door/status`."""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Mapping

import paho.mqtt.client as mqtt

from shoplift_iot.config import PROJECT_ROOT, AppConfig, load_app_config
from shoplift_iot.contracts import DoorCommand, DoorStatus, to_vn_iso


class SimPin:
    """Mock GPIO pin compatible with gpiozero MockPin (`drive_low`, `drive_high`, `state`) for SIM=1 testing."""

    def __init__(self, number: int, initial_high: bool = True, on_low: Callable[[], None] | None = None) -> None:
        self.number = int(number)
        self.state: bool = bool(initial_high)
        self.on_low = on_low

    def drive_low(self) -> None:
        was_high = self.state
        self.state = False
        if was_high and self.on_low is not None:
            self.on_low()

    def drive_high(self) -> None:
        self.state = True


class DoorGPIOAdapter:
    """Unified GPIO hardware abstraction for Raspberry Pi Door Controller (M19, M24).

    Pin Map (BCM):
      - Servo PWM         : GPIO 18 (PiGPIOFactory on real Pi, MockFactory/SimPin when SIM=1)
      - Buzzer (2N2222)   : GPIO 23
      - LED Red (Locked)  : GPIO 24
      - LED Green (Open)  : GPIO 25
      - Emergency Button  : GPIO 17 (pull-up to GND; LOW = pressed -> immediate unlock)
      - Reed Switch       : GPIO 27 (pull-up to GND; LOW = door closed, HIGH = door open)
    """

    def __init__(
        self,
        servo_pin: int = 18,
        buzzer_pin: int = 23,
        led_red_pin: int = 24,
        led_green_pin: int = 25,
        emergency_btn_pin: int = 17,
        reed_switch_pin: int = 27,
        servo_open_angle: int = 0,
        servo_lock_angle: int = 90,
        sim_mode: bool | None = None,
        on_emergency: Callable[[], None] | None = None,
    ) -> None:
        self.servo_pin = int(servo_pin)
        self.buzzer_pin = int(buzzer_pin)
        self.led_red_pin = int(led_red_pin)
        self.led_green_pin = int(led_green_pin)
        self.emergency_btn_pin = int(emergency_btn_pin)
        self.reed_switch_pin = int(reed_switch_pin)
        self.servo_open_angle = int(servo_open_angle)
        self.servo_lock_angle = int(servo_lock_angle)
        self.on_emergency = on_emergency

        if sim_mode is None:
            sim_mode = os.environ.get("SIM", "1") == "1"
        self.sim_mode = bool(sim_mode)

        self.servo_angle: int = self.servo_open_angle
        self.servo_detached: bool = True
        self.led_red: bool = False
        self.led_green: bool = True
        self.led_red_blinking: bool = False
        self.buzzer_active: bool = False
        self.beep_history: list[int] = []
        self.total_beeps: int = 0

        # Simulated pins: GPIO 17 (HIGH = not pressed), GPIO 27 (LOW = door closed by default)
        self._pins: dict[int, SimPin] = {
            self.emergency_btn_pin: SimPin(self.emergency_btn_pin, initial_high=True, on_low=self._handle_emergency_low),
            self.reed_switch_pin: SimPin(self.reed_switch_pin, initial_high=False),
        }

        self._gpiozero_factory: Any = None
        self._servo_dev: Any = None
        self._buzzer_dev: Any = None
        self._led_red_dev: Any = None
        self._led_green_dev: Any = None
        self._btn_dev: Any = None
        self._reed_dev: Any = None

        self._init_gpiozero()
        self.apply_unlocked()

    def _init_gpiozero(self) -> None:
        try:
            from gpiozero import AngularServo, Button, DigitalOutputDevice, LED
            if self.sim_mode:
                from gpiozero.pins.mock import MockFactory
                self._gpiozero_factory = MockFactory()
            else:
                from gpiozero.pins.pigpio import PiGPIOFactory
                self._gpiozero_factory = PiGPIOFactory()

            self._servo_dev = AngularServo(
                self.servo_pin,
                min_angle=0,
                max_angle=180,
                min_pulse_width=0.0005,
                max_pulse_width=0.0025,
                pin_factory=self._gpiozero_factory,
            )
            self._buzzer_dev = DigitalOutputDevice(self.buzzer_pin, pin_factory=self._gpiozero_factory)
            self._led_red_dev = LED(self.led_red_pin, pin_factory=self._gpiozero_factory)
            self._led_green_dev = LED(self.led_green_pin, pin_factory=self._gpiozero_factory)
            self._btn_dev = Button(self.emergency_btn_pin, pull_up=True, pin_factory=self._gpiozero_factory)
            self._btn_dev.when_pressed = self._handle_emergency_low
            self._reed_dev = Button(self.reed_switch_pin, pull_up=True, pin_factory=self._gpiozero_factory)
            if self.sim_mode and self._gpiozero_factory is not None:
                # Default door closed (reed switch pulled low to GND)
                self._gpiozero_factory.pin(self.reed_switch_pin).drive_low()
        except Exception:
            self._gpiozero_factory = None

    def pin(self, pin_num: int) -> Any:
        """Return MockPin (from gpiozero MockFactory if loaded, or built-in SimPin)."""
        if self._gpiozero_factory is not None:
            return self._gpiozero_factory.pin(int(pin_num))
        return self._pins[int(pin_num)]

    def _handle_emergency_low(self) -> None:
        if self.on_emergency is not None:
            self.on_emergency()

    def press_emergency_button(self) -> None:
        """Simulate pressing emergency button GPIO 17 (pulling to GND)."""
        p = self.pin(self.emergency_btn_pin)
        p.drive_low()
        p.drive_high()

    def set_door_open(self, is_open: bool) -> None:
        """Set magnetic reed switch GPIO 27 state (open=HIGH, closed=LOW)."""
        p = self.pin(self.reed_switch_pin)
        if is_open:
            p.drive_high()
        else:
            p.drive_low()

    def is_reed_closed(self) -> bool:
        """Return True if reed switch (GPIO 27) indicates door is physically closed (pulled LOW to GND)."""
        if self._reed_dev is not None:
            return bool(self._reed_dev.is_pressed)
        return not self._pins[self.reed_switch_pin].state

    def set_servo_angle(self, angle: int) -> None:
        self.servo_angle = int(angle)
        self.servo_detached = False
        if self._servo_dev is not None:
            try:
                self._servo_dev.angle = float(self.servo_angle)
                if not self.sim_mode:
                    time.sleep(0.25)
                self._servo_dev.detach()
            except Exception:
                pass
        self.servo_detached = True

    def beep(self, count: int = 1, duration_sec: float = 0.08) -> None:
        c = max(1, int(count))
        self.beep_history.append(c)
        self.total_beeps += c
        if self._buzzer_dev is not None and not self.sim_mode:
            for _ in range(c):
                self._buzzer_dev.on()
                time.sleep(duration_sec)
                self._buzzer_dev.off()
                time.sleep(duration_sec)

    def apply_unlocked(self) -> None:
        """M24: Open door -> Servo 0 deg (then detach), Green LED ON, Red LED OFF."""
        self.set_servo_angle(self.servo_open_angle)
        self.led_green = True
        self.led_red = False
        self.led_red_blinking = False
        if self._led_green_dev is not None:
            self._led_green_dev.on()
        if self._led_red_dev is not None:
            self._led_red_dev.off()

    def apply_locked(self) -> None:
        """M24: Lock door -> Servo 90 deg (then detach), Red LED ON, Green LED OFF, 2 beeps."""
        self.set_servo_angle(self.servo_lock_angle)
        self.led_red = True
        self.led_green = False
        self.led_red_blinking = False
        if self._led_red_dev is not None:
            self._led_red_dev.on()
        if self._led_green_dev is not None:
            self._led_green_dev.off()
        self.beep(2)

    def indicate_camera_alert(self) -> None:
        """M24: Camera alert -> 1 light beep + Red LED blink (NEVER locks the door)."""
        self.led_red_blinking = True
        self.beep(1, duration_sec=0.05)


class DoorController:
    """Manage fail-safe door state ('unlocked' by default), TTL countdown, audit logging, and MQTT sync."""

    def __init__(
        self,
        store_id: str = "store_01",
        broker_host: str = "localhost",
        broker_port: int = 1883,
        default_ttl_sec: int = 45,
        max_ttl_sec: int = 120,
        cmd_topic_template: str = "store/{store_id}/door/cmd",
        status_topic_template: str = "store/{store_id}/door/status",
        audit_log_path: Path | str | None = None,
        mqtt_client: Any | None = None,
        auto_connect: bool = False,
        on_state_change: Callable[[DoorStatus, str], None] | None = None,
        mqtt_user: str | None = None,
        mqtt_password: str | None = None,
        max_cmd_age_sec: float = 10.0,
        nonce_ttl_sec: float = 120.0,
        reed_enabled: bool | None = None,
        watchdog_sec: float | None = None,
        sim_mode: bool | None = None,
        disconnect_respects_watchdog: bool = False,
    ) -> None:
        self.store_id = str(store_id)
        self.broker_host = str(broker_host)
        self.broker_port = int(broker_port)
        self.default_ttl_sec = max(1, int(default_ttl_sec))
        self.max_ttl_sec = max(self.default_ttl_sec, int(max_ttl_sec))
        self.cmd_topic = cmd_topic_template.format(store_id=self.store_id)
        self.status_topic = status_topic_template.format(store_id=self.store_id)
        self.alert_topic_filter = f"store/{self.store_id}/cam/+/alert"
        self.max_cmd_age_sec = float(max_cmd_age_sec)
        self.nonce_ttl_sec = float(nonce_ttl_sec)
        self._seen_nonces: dict[str, float] = {}

        if reed_enabled is None:
            reed_enabled = os.environ.get("REED", "1") != "0"
        self.reed_enabled: bool = bool(reed_enabled)

        if watchdog_sec is None:
            watchdog_sec = float(os.environ.get("WATCHDOG_S", "10.0"))
        self.watchdog_sec: float = float(watchdog_sec)
        self.disconnect_respects_watchdog: bool = bool(disconnect_respects_watchdog)
        self._disconnected_since: float | None = None
        self._ttl_warned: bool = False
        self.last_status_reason: str = ""

        self.audit_log_path = (
            Path(audit_log_path)
            if audit_log_path is not None
            else (PROJECT_ROOT / "data" / "door_audit.log")
        )
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.on_state_change = on_state_change

        # Safety Constraint #3: Fail-safe default state is ALWAYS "unlocked"
        self.state: str = "unlocked"
        self.current_event_id: str = ""
        self.lock_deadline: float | None = None
        self._lock = threading.RLock()

        self.audit_entries: list[dict[str, Any]] = []
        self.status_history: list[dict[str, Any]] = []

        self.hw = DoorGPIOAdapter(
            sim_mode=sim_mode,
            on_emergency=self._on_emergency_button,
        )

        self._client = mqtt_client or mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            client_id=f"door-{self.store_id}",
        )
        eff_user = mqtt_user if mqtt_user is not None else (os.environ.get("MQTT_DOOR_USER") or os.environ.get("MQTT_USERNAME") or "")
        eff_pass = mqtt_password if mqtt_password is not None else (os.environ.get("MQTT_DOOR_PASS") or os.environ.get("MQTT_PASSWORD") or "")
        if eff_user and hasattr(self._client, "username_pw_set"):
            try:
                self._client.username_pw_set(eff_user, eff_pass)
            except Exception:
                pass
        self._client.on_connect = self._on_connect
        self._client.on_disconnect = self._on_disconnect
        self._client.on_message = self._on_message

        # Configure MQTT Last Will: if door controller loses connection/power, broker sets status to "unlocked"
        lwt_payload = DoorStatus.create(state="unlocked", event_id="").to_dict()
        try:
            self._client.will_set(
                self.status_topic,
                payload=json.dumps(lwt_payload, ensure_ascii=False),
                qos=1,
                retain=True,
            )
        except Exception:
            pass

        self._connected = False
        if auto_connect:
            self.connect()

    @classmethod
    def from_config(
        cls,
        config_or_path: Path | str | AppConfig | Mapping[str, Any] | None = None,
        mqtt_client: Any | None = None,
        auto_connect: bool = False,
        on_state_change: Callable[[DoorStatus, str], None] | None = None,
    ) -> DoorController:
        """Instantiate `DoorController` from `configs/default.yaml` and environment variables."""
        cfg = load_app_config(config_or_path, project_root=PROJECT_ROOT)
        door_cfg = cfg.door
        mqtt_cfg = cfg.mqtt

        store_id = os.environ.get("STORE_ID", str(mqtt_cfg.get("store_id", "store_01")))
        broker_host = os.environ.get("MQTT_BROKER_HOST", str(mqtt_cfg.get("broker_host", "localhost")))
        broker_port = int(os.environ.get("MQTT_BROKER_PORT", mqtt_cfg.get("broker_port", 1883)))
        audit_rel = door_cfg.get("audit_log_path", "data/door_audit.log")

        return cls(
            store_id=store_id,
            broker_host=broker_host,
            broker_port=broker_port,
            default_ttl_sec=int(door_cfg.get("default_ttl_sec", 45)),
            max_ttl_sec=int(door_cfg.get("max_ttl_sec", 120)),
            cmd_topic_template=str(door_cfg.get("cmd_topic_template", "store/{store_id}/door/cmd")),
            status_topic_template=str(door_cfg.get("status_topic_template", "store/{store_id}/door/status")),
            audit_log_path=cfg.resolve_path(audit_rel),
            mqtt_client=mqtt_client,
            auto_connect=auto_connect,
            on_state_change=on_state_change,
        )

    def connect(self) -> bool:
        """Connect to MQTT broker, subscribe to `door/cmd`, and publish initial `unlocked` status."""
        try:
            self._client.connect(self.broker_host, self.broker_port, keepalive=30)
            self._client.loop_start()
            self._connected = True
            self._disconnected_since = None
            self._client.subscribe(self.cmd_topic, qos=1)
            self._client.subscribe(self.alert_topic_filter, qos=1)
            self.publish_status()
            return True
        except Exception as exc:
            self._connected = False
            self._disconnected_since = time.monotonic()
            self.fail_safe_unlock(reason=f"mqtt_connect_error:{exc}")
            return False

    def close(self) -> None:
        """Fail-safe unlock door, publish `unlocked` status, and disconnect cleanly."""
        self.fail_safe_unlock(reason="controller_shutdown")
        if self._connected:
            try:
                self._client.loop_stop()
                self._client.disconnect()
            except Exception:
                pass
            self._connected = False

    def _on_connect(
        self,
        client: Any,
        userdata: Any,
        flags: Any,
        reason_code: Any,
        properties: Any = None,
    ) -> None:
        self._connected = True
        self._disconnected_since = None
        client.subscribe(self.cmd_topic, qos=1)
        client.subscribe(self.alert_topic_filter, qos=1)
        self.publish_status()

    def _on_disconnect(self, *args: Any, **kwargs: Any) -> None:
        """Safety Constraint #3 & M19: On MQTT disconnect, record timestamp and fail-safe unlock."""
        now_val = kwargs.get("now")
        ts = time.monotonic() if now_val is None else float(now_val)
        self._connected = False
        self._disconnected_since = ts
        if not self.disconnect_respects_watchdog or self.watchdog_sec <= 0.0:
            self.fail_safe_unlock(reason="mqtt_disconnected", now=ts)

    def simulate_mqtt_disconnect(self, now: float) -> None:
        """Simulate MQTT drop at timestamp `now` to test WATCHDOG_S auto-unlock in `tick()`."""
        with self._lock:
            self._connected = False
            self._disconnected_since = float(now)

    def _on_emergency_button(self) -> None:
        """M19: Emergency button GPIO 17 pressed (pulled LOW to GND) -> immediate hardware unlock."""
        with self._lock:
            prev_state = self.state
            self.state = "unlocked"
            self.lock_deadline = None
            self._ttl_warned = False
            self.last_status_reason = "emergency_button"
            self.hw.apply_unlocked()
            self._write_audit_log(
                actor="emergency_button",
                action="unlock",
                reason="emergency_button",
                event_id=self.current_event_id,
                ttl_sec=0,
                resulting_state=self.state,
            )
            status = self.publish_status(reason="emergency_button")
            if self.on_state_change is not None and prev_state != self.state:
                self.on_state_change(status, "emergency_button")

    def press_emergency_button(self) -> DoorStatus:
        """Trigger emergency button GPIO 17 and return resulting unlocked `DoorStatus`."""
        self.hw.press_emergency_button()
        return DoorStatus.create(state=self.state, event_id=self.current_event_id, reason=self.last_status_reason)

    def set_door_open(self, is_open: bool) -> None:
        """Set physical door reed switch state (GPIO 27: True = door open, False = door closed)."""
        self.hw.set_door_open(is_open)

    def on_camera_alert(self, payload: Any = None) -> None:
        """M24 & M17: On camera alert, pulse buzzer gently + blink Red LED, NEVER lock the door."""
        with self._lock:
            self.hw.indicate_camera_alert()

    def _on_message(self, _client: Any, _userdata: Any, msg: Any) -> None:
        topic = str(getattr(msg, "topic", "") or "")
        if "/cam/" in topic and topic.endswith("/alert"):
            self.on_camera_alert(getattr(msg, "payload", None))
            return
        self.handle_command(msg.payload)

    @staticmethod
    def _extract_actor(reason: str) -> str:
        """Extract issuer identity from `reason` (e.g., 'admin:dashboard' -> 'admin:dashboard')."""
        r_clean = str(reason or "").strip()
        if not r_clean:
            return "unknown"
        if ":" in r_clean:
            return r_clean.split(":", 1)[0].strip()
        if "telegram" in r_clean.lower():
            return "admin_telegram"
        if "admin" in r_clean.lower() or "dashboard" in r_clean.lower():
            return "admin_dashboard"
        return r_clean

    def _write_audit_log(
        self,
        actor: str,
        action: str,
        reason: str,
        event_id: str,
        ttl_sec: int,
        resulting_state: str,
    ) -> dict[str, Any]:
        """Safety Constraint #4: Every door command/transition is logged with timestamp, actor, and event_id."""
        entry = {
            "ts": to_vn_iso(),
            "store_id": self.store_id,
            "actor": str(actor),
            "action": str(action),
            "reason": str(reason),
            "event_id": str(event_id),
            "ttl_sec": int(ttl_sec),
            "resulting_state": str(resulting_state),
        }
        self.audit_entries.append(entry)
        try:
            with open(self.audit_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception:
            pass
        return entry

    def publish_status(self, reason: str = "") -> DoorStatus:
        """Publish current `DoorStatus` (retained) to `store/{store_id}/door/status`."""
        status_obj = DoorStatus.create(state=self.state, event_id=self.current_event_id, reason=reason)
        payload_dict = status_obj.to_dict()
        self.status_history.append(payload_dict)

        if self._connected or self._client is not None:
            try:
                self._client.publish(
                    self.status_topic,
                    payload=json.dumps(payload_dict, ensure_ascii=False),
                    qos=1,
                    retain=True,
                )
            except Exception:
                pass
        return status_obj

    def fail_safe_unlock(
        self,
        reason: str = "fail_safe",
        now: float | None = None,
    ) -> DoorStatus:
        """Force the door into 'unlocked' state immediately (Safety Constraint #3)."""
        with self._lock:
            prev_state = self.state
            self.state = "unlocked"
            self.lock_deadline = None
            self._ttl_warned = False
            self.last_status_reason = reason
            self.hw.apply_unlocked()
            self._write_audit_log(
                actor="fail_safe",
                action="unlock",
                reason=reason,
                event_id=self.current_event_id,
                ttl_sec=0,
                resulting_state=self.state,
            )
            status = self.publish_status()
            if self.on_state_change is not None and prev_state != self.state:
                self.on_state_change(status, reason)
            return status

    def handle_command(
        self,
        payload: Mapping[str, Any] | DoorCommand | str | bytes,
        now: float | None = None,
    ) -> DoorStatus:
        """Process a `door/cmd` message (`unlock` always has priority; errors trigger fail-safe unlock)."""
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            try:
                if isinstance(payload, DoorCommand):
                    raw = payload.to_dict()
                elif isinstance(payload, (str, bytes)):
                    text = payload.decode("utf-8") if isinstance(payload, bytes) else payload
                    raw = json.loads(text)
                elif isinstance(payload, Mapping):
                    raw = dict(payload)
                else:
                    raise TypeError(f"Unsupported door command payload type: {type(payload)}")

                action = str(raw["action"]).strip().lower()
                if action not in ("lock", "unlock"):
                    raise ValueError(f"Invalid door action: {action}")

                reason = str(raw.get("reason", "admin_command"))
                event_id = str(raw.get("event_id", ""))
                actor = str(raw.get("actor") or self._extract_actor(reason))

                # Safety Constraint #2: Unlock always takes priority and opens the door immediately
                if action == "unlock":
                    self.state = "unlocked"
                    self.lock_deadline = None
                    self._ttl_warned = False
                    self.last_status_reason = reason
                    self.hw.apply_unlocked()
                    if event_id:
                        self.current_event_id = event_id
                    self._write_audit_log(
                        actor=actor,
                        action="unlock",
                        reason=reason,
                        event_id=self.current_event_id,
                        ttl_sec=0,
                        resulting_state=self.state,
                    )
                    status = self.publish_status()
                    if self.on_state_change is not None:
                        self.on_state_change(status, reason)
                    return status

                # Action == "lock": M20 Replay Protection (verify timestamp freshness & unique nonce)
                cmd_ts_raw = raw.get("ts")
                if cmd_ts_raw is not None:
                    cmd_ts_val = float(cmd_ts_raw)
                    wall_now = time.time()
                    fresh_wall = abs(wall_now - cmd_ts_val) <= self.max_cmd_age_sec
                    fresh_sim = (now is not None) and (abs(float(now) - cmd_ts_val) <= self.max_cmd_age_sec)
                    if not (fresh_wall or fresh_sim):
                        self.last_status_reason = "replay_rejected:expired_ts"
                        self._write_audit_log(
                            actor=actor,
                            action="rejected_lock",
                            reason="replay_rejected:expired_ts",
                            event_id=event_id,
                            ttl_sec=0,
                            resulting_state=self.state,
                        )
                        return self.publish_status(reason="replay_rejected:expired_ts")

                nonce = str(raw.get("nonce") or "").strip()
                # Evict nonces older than nonce_ttl_sec (120s)
                for old_n, seen_t in list(self._seen_nonces.items()):
                    if (ts - seen_t) > self.nonce_ttl_sec:
                        self._seen_nonces.pop(old_n, None)
                if nonce:
                    if nonce in self._seen_nonces:
                        self.last_status_reason = "replay_rejected"
                        self._write_audit_log(
                            actor=actor,
                            action="rejected_lock",
                            reason="replay_rejected",
                            event_id=event_id,
                            ttl_sec=0,
                            resulting_state=self.state,
                        )
                        return self.publish_status(reason="replay_rejected")
                    self._seen_nonces[nonce] = ts

                # M19 Reed Switch Check: Refuse lock if physical door is open (GPIO 27 HIGH)
                if self.reed_enabled and not self.hw.is_reed_closed():
                    self.state = "unlocked"
                    self.lock_deadline = None
                    self._ttl_warned = False
                    self.last_status_reason = "refused_door_open"
                    self.hw.apply_unlocked()
                    self._write_audit_log(
                        actor=actor,
                        action="rejected_lock",
                        reason="refused_door_open",
                        event_id=event_id,
                        ttl_sec=0,
                        resulting_state=self.state,
                    )
                    return self.publish_status(reason="refused_door_open")

                # Action == "lock": must have positive ttl_sec (default 45, clamped to max_ttl_sec)
                raw_ttl = raw.get("ttl_sec", self.default_ttl_sec)
                ttl_sec = int(raw_ttl) if raw_ttl is not None else self.default_ttl_sec
                if ttl_sec <= 0:
                    raise ValueError("ttl_sec must be > 0 for lock command")
                ttl_sec = min(ttl_sec, self.max_ttl_sec)

                self.state = "locked"
                self.current_event_id = event_id
                self.lock_deadline = ts + float(ttl_sec)
                self._ttl_warned = False
                self.last_status_reason = reason
                self.hw.apply_locked()
                self._write_audit_log(
                    actor=actor,
                    action="lock",
                    reason=reason,
                    event_id=self.current_event_id,
                    ttl_sec=ttl_sec,
                    resulting_state=self.state,
                )
                status = self.publish_status()
                if self.on_state_change is not None:
                    self.on_state_change(status, f"{reason} (ttl={ttl_sec}s)")
                return status

            except Exception as exc:
                # Safety Constraint #3: Software/validation error forces door to fail-safe UNLOCKED state
                return self.fail_safe_unlock(reason=f"command_error:{exc}", now=ts)

    def tick(self, now: float | None = None) -> DoorStatus | None:
        """Check MQTT watchdog, 5s TTL warning, and TTL expiration to automatically unlock door."""
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            # 1. M19 MQTT Watchdog: if locked and disconnected > watchdog_sec -> auto unlock
            if (
                self.state == "locked"
                and self._disconnected_since is not None
                and (ts - self._disconnected_since) >= self.watchdog_sec
            ):
                return self.fail_safe_unlock(reason="mqtt_watchdog_timeout", now=ts)

            # 2. M24 5-second TTL expiry warning -> 3 beeps
            if self.state == "locked" and self.lock_deadline is not None:
                rem = self.lock_deadline - ts
                if 0.0 < rem <= 5.0 and not self._ttl_warned:
                    self._ttl_warned = True
                    self.hw.beep(3)

            # 3. TTL expired -> auto unlock
            if (
                self.state == "locked"
                and self.lock_deadline is not None
                and ts >= self.lock_deadline
            ):
                self.state = "unlocked"
                self.lock_deadline = None
                self._ttl_warned = False
                self.last_status_reason = "ttl_expired"
                self.hw.apply_unlocked()
                self._write_audit_log(
                    actor="ttl_timer",
                    action="unlock",
                    reason="ttl_expired",
                    event_id=self.current_event_id,
                    ttl_sec=0,
                    resulting_state=self.state,
                )
                status = self.publish_status()
                if self.on_state_change is not None:
                    self.on_state_change(status, "ttl_expired")
                return status
        return None

    def remaining_ttl(self, now: float | None = None) -> float:
        """Return remaining seconds before automatic unlock (0.0 if unlocked)."""
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            if self.state != "locked" or self.lock_deadline is None:
                return 0.0
            return max(0.0, self.lock_deadline - ts)

