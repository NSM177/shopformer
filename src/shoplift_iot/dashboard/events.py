"""Router quản lý sự kiện cảnh báo (danh sách, tạo, xóa, quyết định) của Dashboard."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from shoplift_iot.contracts import to_vn_iso
from shoplift_iot.dashboard.db import EventDatabase
from shoplift_iot.messaging.telegram_bot import TelegramAlertBot


class DecisionRequest(BaseModel):
    """Request body for updating human review decision on an alert event."""

    decision: str


class EventCreateRequest(BaseModel):
    """Request body for registering an alert event via HTTP API."""

    event_id: str
    ts: str
    cam_id: str
    track_id: int
    score: float
    threshold: float
    clip_path: str


def build_events_router(db: EventDatabase, telegram_bot: TelegramAlertBot, clips_dir: Path) -> APIRouter:
    router = APIRouter()

    @router.get("/api/events")
    def list_events(limit: int = 100) -> dict[str, Any]:
        events = db.list_events(limit=limit)
        for ev in events:
            ev["ts"] = to_vn_iso(str(ev.get("ts", "")))
            if ev.get("decided_at"):
                ev["decided_at"] = to_vn_iso(str(ev["decided_at"]))
        return {"events": events}

    @router.post("/api/events")
    def create_event(req: EventCreateRequest) -> dict[str, Any]:
        data = req.model_dump()
        data["ts"] = to_vn_iso(str(data["ts"]))
        saved = db.upsert_event(data)
        if telegram_bot.is_enabled:
            clip_file = clips_dir / Path(str(saved["clip_path"])).name
            telegram_bot.send_alert(saved, clip_file=clip_file)
        return {"event": saved}

    @router.delete("/api/events")
    @router.post("/api/events/reset")
    def reset_events(delete_clips: bool = True) -> dict[str, int]:
        deleted_events = db.clear_events()
        deleted_clips = 0
        if delete_clips and clips_dir.exists():
            for clip_file in list(clips_dir.glob("*.mp4")) + list(clips_dir.glob("*.webm")):
                try:
                    clip_file.unlink()
                    deleted_clips += 1
                except OSError:
                    pass
        return {
            "deleted_events": deleted_events,
            "deleted_clips": deleted_clips,
        }

    @router.delete("/api/events/{event_id}")
    def delete_single_event(event_id: str) -> dict[str, Any]:
        ev = db.get_event(event_id)
        if ev is None:
            raise HTTPException(status_code=404, detail=f"Event '{event_id}' not found")
        clip_path = ev.get("clip_path")
        if clip_path:
            p = Path(clip_path)
            c_file = clips_dir / p.name
            w_file = clips_dir / f"{p.stem}.webm"
            for f in (c_file, w_file):
                try:
                    f.unlink(missing_ok=True)
                except OSError:
                    pass
        db.delete_event(event_id)
        return {"status": "deleted", "event_id": event_id}

    @router.post("/api/events/{event_id}/decision")
    def update_decision(event_id: str, req: DecisionRequest) -> dict[str, Any]:
        if req.decision not in ("confirmed", "ignored"):
            raise HTTPException(status_code=400, detail="Decision must be 'confirmed' or 'ignored'")
        updated = db.update_decision(event_id, req.decision)
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Event '{event_id}' not found")
        return {"event": updated}

    return router
