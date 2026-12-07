"""Shared data contracts exchanged between capture, inference, alerting, and publisher threads."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import time
from typing import Any
import uuid

import numpy as np

# Múi giờ Việt Nam (Asia/Ho_Chi_Minh, UTC+7)
VN_TZ = timezone(timedelta(hours=7), name="Asia/Ho_Chi_Minh")


def to_vn_iso(ts: str | datetime | None = None) -> str:
    """Chuẩn hóa thời gian sang định dạng ISO-8601 múi giờ Asia/Ho_Chi_Minh (+07:00)."""
    if ts is None or ts == "":
        return datetime.now(VN_TZ).isoformat(timespec="seconds")
    if isinstance(ts, datetime):
        dt = ts if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)
        return dt.astimezone(VN_TZ).isoformat(timespec="seconds")
    raw = str(ts).strip()
    try:
        norm = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
        dt = datetime.fromisoformat(norm)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=VN_TZ)
        else:
            dt = dt.astimezone(VN_TZ)
        return dt.isoformat(timespec="seconds")
    except Exception:
        return raw


@dataclass(slots=True)
class PersonPose:
    """Detected and tracked person with bounding box and 17 COCO keypoints."""

    track_id: int
    bbox_xywh: np.ndarray  # shape (4,) float32 [x_center, y_center, width, height]
    keypoints_xyc: np.ndarray  # shape (17, 3) float32 [x, y, conf]
    score: float


@dataclass(slots=True)
class FramePacket:
    """Single downsampled video frame emitted by the Capture thread."""

    frame_idx: int
    raw_frame_idx: int
    timestamp: float
    frame: np.ndarray
    width: int
    height: int
    fps: float


@dataclass(slots=True)
class PoseWindow:
    """A 12-frame sliding window of tracked poses for a single person ID."""

    track_id: int
    start_frame: int
    end_frame: int
    frame_to_kps: dict[int, np.ndarray]  # frame_idx -> (17, 3) float32 [x, y, conf]
    timestamp: float = 0.0
    vid_res: tuple[int, int] = (1920, 1080)


# Alias for backward compatibility with existing buffer tests
TrackWindow = PoseWindow


@dataclass(slots=True)
class ScoreEvent:
    """Window-level anomaly score emitted by the Inference thread to the Alerting thread."""

    frame_idx: int
    timestamp: float
    track_id: int
    raw_score: float
    threshold: float
    poses: list[PersonPose] = field(default_factory=list)
    annotated_frame: np.ndarray | None = None


@dataclass(slots=True)
class AlertEvent:
    """Confirmed anomaly alert event passed to the Outbox / MQTT Publisher thread."""

    event_id: str
    ts: str
    cam_id: str
    track_id: int
    score: float
    threshold: float
    clip_path: str
    store_id: str = "store_01"
    needs_review: bool = True
    version: str = "1.0"

    @classmethod
    def create(
        cls,
        cam_id: str,
        track_id: int,
        score: float,
        threshold: float,
        clip_path: str,
        event_id: str | None = None,
        ts: str | None = None,
        store_id: str = "store_01",
        needs_review: bool = True,
        version: str = "1.0",
    ) -> AlertEvent:
        """Create an AlertEvent with a standard UUID4 `event_id` and ISO-8601 UTC+7 timestamp."""
        return cls(
            event_id=event_id or str(uuid.uuid4()),
            ts=to_vn_iso(ts),
            cam_id=str(cam_id),
            track_id=int(track_id),
            score=float(score),
            threshold=float(threshold),
            clip_path=str(clip_path),
            store_id=str(store_id or "store_01"),
            needs_review=bool(needs_review),
            version=str(version or "1.0"),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize AlertEvent to the strict MQTT JSON payload dictionary (M16)."""
        thr_val = round(float(self.threshold), 6)
        return {
            "event_id": self.event_id,
            "ts": self.ts,
            "store_id": self.store_id,
            "cam_id": self.cam_id,
            "track_id": int(self.track_id),
            "score": round(float(self.score), 6),
            "threshold": thr_val,
            "thr": thr_val,
            "needs_review": bool(self.needs_review),
            "version": str(self.version),
            "clip_path": self.clip_path,
        }


@dataclass(slots=True)
class DoorCommand:
    """MQTT payload for `store/{store_id}/door/cmd`: `{action: 'lock'|'unlock', reason, event_id, ttl_sec, ts, nonce}`."""

    action: str  # "lock" | "unlock"
    reason: str
    event_id: str
    ttl_sec: int = 45
    ts: float = field(default_factory=lambda: round(time.time(), 3))
    nonce: str = field(default_factory=lambda: uuid.uuid4().hex)

    def __post_init__(self) -> None:
        if self.action not in ("lock", "unlock"):
            raise ValueError(f"Invalid door action '{self.action}'. Must be 'lock' or 'unlock'.")
        self.ttl_sec = int(self.ttl_sec)
        if self.action == "lock" and self.ttl_sec <= 0:
            raise ValueError("ttl_sec must be positive for 'lock' commands.")
        self.ts = float(self.ts) if self.ts is not None else round(time.time(), 3)
        self.nonce = str(self.nonce).strip() if self.nonce else uuid.uuid4().hex

    def to_dict(self) -> dict[str, Any]:
        """Serialize DoorCommand to the strict MQTT JSON contract with replay protection fields."""
        return {
            "action": self.action,
            "reason": str(self.reason),
            "event_id": str(self.event_id),
            "ttl_sec": int(self.ttl_sec),
            "ts": float(self.ts),
            "nonce": str(self.nonce),
        }


@dataclass(slots=True)
class DoorStatus:
    """MQTT payload for `store/{store_id}/door/status`: `{state: 'locked'|'unlocked', ts, event_id[, reason]}`."""

    state: str  # "locked" | "unlocked"
    ts: str
    event_id: str = ""
    reason: str = ""

    def __post_init__(self) -> None:
        if self.state not in ("locked", "unlocked"):
            raise ValueError(f"Invalid door state '{self.state}'. Must be 'locked' or 'unlocked'.")

    @classmethod
    def create(cls, state: str, event_id: str = "", ts: str | None = None, reason: str = "") -> DoorStatus:
        """Create a DoorStatus with ISO-8601 Asia/Ho_Chi_Minh (+07:00) timestamp."""
        return cls(
            state=state,
            ts=to_vn_iso(ts),
            event_id=str(event_id),
            reason=str(reason or ""),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize DoorStatus to the strict MQTT JSON contract."""
        out: dict[str, Any] = {
            "state": self.state,
            "ts": self.ts,
            "event_id": str(self.event_id),
        }
        if self.reason:
            out["reason"] = self.reason
        return out

