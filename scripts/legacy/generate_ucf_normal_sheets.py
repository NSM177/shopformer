#!/usr/bin/env python3
"""
Generate 8-frame summary sheets and heuristic auto-suggestions for all 150 UCF Normal videos.
Saves sheets to E:\Shopformer\dataset_build\tier_sheets\
Outputs suggestions JSON for the labeling tool UI.
"""

from __future__ import annotations

import csv
import datetime
import json
from pathlib import Path
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_BUILD_DIR = PROJECT_ROOT / "dataset_build"
SHEETS_DIR = DATASET_BUILD_DIR / "tier_sheets"
SHEETS_DIR.mkdir(parents=True, exist_ok=True)
INVENTORY_CSV = DATASET_BUILD_DIR / "inventory_step1.csv"
UCF_NORMAL_DIR = PROJECT_ROOT / "dataset" / "ufc-dataset" / "Normal"
LOG_FILE = DATASET_BUILD_DIR / "log.txt"
SUGGESTIONS_JSON = DATASET_BUILD_DIR / "tier_suggestions.json"


def log(msg: str) -> None:
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{now}] [TIER_PREP] {msg}"
    print(line)
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def sample_8_frames(path: Path) -> tuple[list[np.ndarray], int, float, int, int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return [], 0, 0.0, 0, 0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    frames = []
    if total > 0:
        idxs = np.linspace(0, max(total - 1, 0), 10)[1:-1].astype(int)
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, fr = cap.read()
            if ok and fr is not None:
                frames.append(fr)
    cap.release()
    return frames, total, fps, w, h


def create_sheet(path: Path, out_path: Path, tag: str = "UCF-NORMAL") -> dict:
    frames, total, fps, w, h = sample_8_frames(path)
    if not frames:
        return {"error": "unreadable"}

    dur = total / fps if fps > 0 else 0.0
    tiles = []
    tw = 320
    sky_scores = []
    bright_scores = []

    for k, f in enumerate(frames):
        th = int(tw * f.shape[0] / f.shape[1])
        t = cv2.resize(f, (tw, th))
        cv2.putText(t, f"{k + 1}/{len(frames)}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        tiles.append(t)

        # Heuristics: top region brightness (sky indicator)
        top_crop = f[:int(f.shape[0] * 0.35), :]
        top_gray = cv2.cvtColor(top_crop, cv2.COLOR_BGR2GRAY)
        top_bright = float(np.mean(top_gray))
        bright_scores.append(float(np.mean(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))))
        sky_scores.append(top_bright)

    hh = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, hh - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]
    img = np.vstack(rows)

    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(
        img,
        f"{tag} | {path.name} | {dur:.0f}s | {w}x{h}",
        (6, 19),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
    )
    cv2.imwrite(str(out_path), img)

    avg_top_bright = float(np.mean(sky_scores))
    avg_bright = float(np.mean(bright_scores))
    is_outdoor = bool(avg_top_bright > 165 and avg_top_bright > avg_bright + 25)

    return {
        "duration_s": round(dur, 1),
        "fps": round(fps, 1),
        "width": w,
        "height": h,
        "is_outdoor": is_outdoor,
        "avg_bright": round(avg_bright, 1),
        "avg_top_bright": round(avg_top_bright, 1),
    }


def main() -> None:
    log("=" * 70)
    log("BẮT ĐẦU TẠO ẢNH TỔNG HỢP 8 KHUNG VÀ GỢI Ý TIER CHO 150 VIDEO UCF NORMAL")

    # Load inventory info (persons_avg)
    p_map: dict[str, float] = {}
    if INVENTORY_CSV.exists():
        with open(INVENTORY_CSV, "r", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["dataset"] == "ucf" and r["label"] == "normal":
                    vname = r["video"]
                    p_str = r.get("persons_avg", "").strip()
                    p_map[vname] = float(p_str) if p_str else 0.0

    normal_videos = sorted([p for p in UCF_NORMAL_DIR.glob("*") if p.suffix.lower() in [".mp4", ".avi", ".mov", ".mkv"]])
    log(f"Tìm thấy {len(normal_videos)} video trong {UCF_NORMAL_DIR}")

    suggestions: dict[str, dict] = {}
    tier_counts = {"A": 0, "B": 0, "C": 0, "D": 0}

    for idx, vp in enumerate(normal_videos):
        sheet_path = SHEETS_DIR / f"{vp.stem}.jpg"
        meta = create_sheet(vp, sheet_path, tag="UCF-NORMAL")
        persons_avg = p_map.get(vp.name, 0.0)

        # Rule-based auto suggestion
        # D: persons_avg < 0.3 (or 937 duplicate)
        if vp.name == "Normal_Videos_937_x264.mp4":
            suggested_tier = "D"
            reason = "Trùng lặp với Normal_Videos_936"
        elif persons_avg < 0.3:
            suggested_tier = "D"
            reason = f"persons_avg = {persons_avg:.2f} < 0.3 (không có người / gần như tĩnh)"
        elif meta.get("is_outdoor", False):
            suggested_tier = "C"
            reason = f"Ngoài trời (độ sáng vòm trời {meta.get('avg_top_bright', 0):.0f})"
        elif persons_avg >= 1.5:
            suggested_tier = "A"
            reason = f"Trong nhà đông người (persons_avg = {persons_avg:.1f}), nghi cửa hàng/quầy thu ngân"
        else:
            suggested_tier = "B"
            reason = f"Trong nhà (persons_avg = {persons_avg:.1f})"

        tier_counts[suggested_tier] += 1
        suggestions[vp.name] = {
            "video": vp.name,
            "sheet_path": f"/tier_sheets/{vp.stem}.jpg",
            "video_path": f"/videos/{vp.name}",
            "duration_s": meta.get("duration_s", 0.0),
            "persons_avg": persons_avg,
            "suggested_tier": suggested_tier,
            "suggestion_reason": reason,
            "is_outdoor": meta.get("is_outdoor", False),
        }

        if (idx + 1) % 30 == 0 or (idx + 1) == len(normal_videos):
            log(f"  Đã tạo ảnh sheet và tính gợi ý: {idx + 1}/{len(normal_videos)} video")

    with open(SUGGESTIONS_JSON, "w", encoding="utf-8") as f:
        json.dump(suggestions, f, ensure_ascii=False, indent=2)

    log(f"Đã lưu gợi ý ra file: {SUGGESTIONS_JSON}")
    log(f"Thống kê gợi ý ban đầu: Tier A={tier_counts['A']}, Tier B={tier_counts['B']}, Tier C={tier_counts['C']}, Tier D={tier_counts['D']}")
    log(f"Thư mục ảnh sheets: {SHEETS_DIR} ({len(list(SHEETS_DIR.glob('*.jpg')))} ảnh)")
    log("=" * 70)


if __name__ == "__main__":
    main()
