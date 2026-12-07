#!/usr/bin/env python3
"""
Shopformer - Data Engineering Pipeline: Step 1 (Inventory and Integrity Check).
Runs YOLO person detection across ~30 frames per video.
Logs all details to E:\Shopformer\dataset_build\log.txt.
"""

from __future__ import annotations

import csv
import datetime
import random
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

# Global constants & seed
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_BUILD_DIR = PROJECT_ROOT / "dataset_build"
DATASET_BUILD_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = DATASET_BUILD_DIR / "log.txt"
INVENTORY_CSV = DATASET_BUILD_DIR / "inventory_step1.csv"
REPORT_CSV = PROJECT_ROOT / "check_out" / "report.csv"

KAGGLE_DIR = PROJECT_ROOT / "dataset" / "Shoplifting Video Dataset"
UCF_DIR = PROJECT_ROOT / "dataset" / "ufc-dataset"
EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
TEST_EXCLUDE_NAMES = {"theft_overhead_cctv.mp4", "demo.mp4"}


def log(msg: str) -> None:
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{now}] {msg}"
    print(line)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def sample_frames(path: Path, n: int = 30) -> tuple[list[np.ndarray], int, float, int, int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return [], 0, 0.0, 0, 0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    frames: list[np.ndarray] = []
    if total > 0:
        idxs = np.linspace(0, max(total - 1, 0), n + 2)[1:-1].astype(int)
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, fr = cap.read()
            if ok and fr is not None:
                frames.append(fr)
    cap.release()
    return frames, total, fps, w, h


def main() -> None:
    log("=" * 70)
    log("BẮT ĐẦU BƯỚC 1: KIỂM KÊ VÀ TOÀN VẸN DỮ LIỆU")
    log(f"Cấu hình Seed ngẫu nhiên: {SEED}")
    log(f"Thư mục đầu ra: {DATASET_BUILD_DIR}")
    log(f"Thư mục Kaggle: {KAGGLE_DIR}")
    log(f"Thư mục UCF-Crime: {UCF_DIR}")

    # 1. Quét danh sách file
    kaggle_paths = sorted([p for p in KAGGLE_DIR.rglob("*") if p.suffix.lower() in EXTENSIONS])
    ucf_paths = sorted([p for p in UCF_DIR.rglob("*") if p.suffix.lower() in EXTENSIONS])
    all_videos: list[tuple[str, str, Path]] = []

    # Kiểm tra video test bị cấm
    for p in kaggle_paths:
        if p.name.lower() in TEST_EXCLUDE_NAMES:
            log(f"CẢNH BÁO: Phát hiện video test {p.name} trong Kaggle! Loại bỏ ngay lập tức.")
            continue
        lbl = p.parent.name.lower()
        all_videos.append(("kaggle", lbl, p))

    for p in ucf_paths:
        if p.name.lower() in TEST_EXCLUDE_NAMES:
            log(f"CẢNH BÁO: Phát hiện video test {p.name} trong UCF! Loại bỏ ngay lập tức.")
            continue
        parts = [x.lower() for x in p.parts[:-1]]
        lbl = "normal" if any(x == "normal" for x in parts) else ("shoplifting" if any(x == "shoplifting" for x in parts) else "unknown")
        all_videos.append(("ucf", lbl, p))

    log(f"Tổng số video tìm thấy: {len(all_videos)} (Kaggle: {len(kaggle_paths)}, UCF: {len(ucf_paths)})")

    # 2. Kiểm tra tên file Kaggle khớp tên thư mục
    kaggle_mismatches = []
    for ds, lbl, p in all_videos:
        if ds == "kaggle":
            stem = p.stem.lower()
            if lbl == "normal" and not stem.startswith("normal"):
                kaggle_mismatches.append(p.name)
            elif lbl == "shoplifting" and not stem.startswith("shoplifting"):
                kaggle_mismatches.append(p.name)
    if kaggle_mismatches:
        log(f"CẢNH BÁO KAGGLE TÊN FILE KHÔNG KHỚP THƯ MỤC: {kaggle_mismatches}")
    else:
        log("Kiểm tra Kaggle: 100% tên file khớp thư mục nhãn (normal-xx / shoplifting-xx).")

    # 3. Tải model YOLOv8
    log("Tải mô hình YOLOv8 (yolov8s.pt) để đếm số người trung bình trên ~30 khung...")
    yolo = YOLO("yolov8s.pt")

    # 4. Duyệt mở từng video
    inventory_rows = []
    unreadable_videos = []
    zero_person_videos = []

    log("Bắt đầu xử lý từng video...")
    for idx, (ds, lbl, path) in enumerate(all_videos):
        frames, total_frames, fps, width, height = sample_frames(path, n=30)
        readable = bool(len(frames) > 0 and total_frames > 0)
        duration_s = round(total_frames / fps, 2) if (fps > 0 and total_frames > 0) else 0.0

        if not readable:
            unreadable_videos.append((ds, path.name))
            persons_avg_str = ""
            log(f"LỖI: Video không đọc được hoặc 0 khung: {path.name} ({ds})")
        else:
            # Chạy YOLO đếm người trên 30 khung
            try:
                results = yolo.predict(frames, classes=[0], conf=0.25, verbose=False, imgsz=320)
                counts = [len(r.boxes) for r in results]
                avg_p = float(np.mean(counts))
                persons_avg_str = f"{avg_p:.2f}"
                if avg_p == 0.0:
                    zero_person_videos.append((ds, lbl, path.name))
            except Exception as e:
                log(f"Lỗi khi chạy YOLO trên {path.name}: {e}")
                persons_avg_str = ""

        inventory_rows.append({
            "dataset": ds,
            "label": lbl,
            "video": path.name,
            "path": str(path),
            "readable": readable,
            "fps": round(fps, 2),
            "n_frames": total_frames,
            "duration_s": duration_s,
            "width": width,
            "height": height,
            "persons_avg": persons_avg_str,
        })

        if (idx + 1) % 50 == 0 or (idx + 1) == len(all_videos):
            log(f"  Đã kiểm tra và chạy YOLO: {idx + 1}/{len(all_videos)} video")

    # 5. Ghi file inventory_step1.csv
    fieldnames = ["dataset", "label", "video", "path", "readable", "fps", "n_frames", "duration_s", "width", "height", "persons_avg"]
    with open(INVENTORY_CSV, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(inventory_rows)
    log(f"Đã lưu kết quả kiểm kê ra file: {INVENTORY_CSV}")

    # 6. Cập nhật persons_avg vào check_out/report.csv nếu có
    if REPORT_CSV.exists():
        try:
            with open(REPORT_CSV, "r", encoding="utf-8-sig") as f:
                rep_reader = csv.DictReader(f)
                rep_rows = list(rep_reader)
                rep_fields = rep_reader.fieldnames or []

            p_map = {r["video"]: r["persons_avg"] for r in inventory_rows}
            for rr in rep_rows:
                vname = rr.get("video")
                if vname in p_map and p_map[vname] != "":
                    rr["persons_avg"] = p_map[vname]

            with open(REPORT_CSV, "w", newline="", encoding="utf-8-sig") as f:
                rep_writer = csv.DictWriter(f, fieldnames=rep_fields)
                rep_writer.writeheader()
                rep_writer.writerows(rep_rows)
            log(f"Đã cập nhật persons_avg vào: {REPORT_CSV}")
        except Exception as exc:
            log(f"Lưu ý khi cập nhật report.csv: {exc}")

    # 7. Tính toán số liệu thống kê
    log("=" * 70)
    log("TỔNG HỢP KẾT QUẢ BƯỚC 1:")

    # Phân loại dataset x nhãn
    counts_map: dict[tuple[str, str], int] = {}
    durations_map: dict[tuple[str, str], list[float]] = {}
    for r in inventory_rows:
        key = (r["dataset"], r["label"])
        counts_map[key] = counts_map.get(key, 0) + 1
        dur = float(r["duration_s"])
        if dur > 0:
            durations_map.setdefault(key, []).append(dur)

    for (ds, lbl), count in sorted(counts_map.items()):
        durs = durations_map.get((ds, lbl), [0.0])
        min_d = min(durs)
        max_d = max(durs)
        med_d = float(np.median(durs))
        mean_d = float(np.mean(durs))
        q25 = float(np.percentile(durs, 25))
        q75 = float(np.percentile(durs, 75))
        log(f"- Dataset {ds.upper():7s} | Nhãn {lbl:12s}: {count:3d} video | Thời lượng: Min={min_d:.1f}s, Q25={q25:.1f}s, Median={med_d:.1f}s, Q75={q75:.1f}s, Max={max_d:.1f}s, Mean={mean_d:.1f}s")

    log(f"\nSố video lỗi không đọc được: {len(unreadable_videos)}")
    for ds, vname in unreadable_videos:
        log(f"  * Lỗi: {vname} ({ds})")

    log(f"\nSố video không phát hiện người nào (persons_avg == 0.0): {len(zero_person_videos)}")
    for ds, lbl, vname in zero_person_videos:
        log(f"  * Không người: {vname} ({ds} - {lbl})")

    log("=" * 70)
    log("HOÀN TẤT BƯỚC 1. ĐÃ DỪNG LẠI TẠI ĐIỂM DỪNG 1 ĐỂ CHỜ NGƯỜI DUYỆT.")


if __name__ == "__main__":
    main()
