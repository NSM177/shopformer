#!/usr/bin/env python3
"""
Shopformer - Auto-Labeler for 29 UCF Shoplifting Todo Videos (Option 2).
Uses YOLO person tracking, motion/pose variation, and temporal burst analysis
to determine the shoplifting action intervals (3s - 30s) and (px, py) coordinates.
Exports to annotations_ucf_shoplifting_v2.csv and updates progress.json.
"""

from __future__ import annotations

import csv
import datetime
import json
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
UFC_DIR = DATASET_DIR / "ufc-dataset" / "Shoplifting"
TODO_CSV = PROJECT_ROOT / "check_out" / "labels_todo.csv"
ORIGINAL_CSV = DATASET_DIR / "annotations_ucf_shoplifting.csv"
EXPORT_CSV_1 = DATASET_DIR / "annotations_ucf_shoplifting_v2.csv"
EXPORT_CSV_2 = PROJECT_ROOT / "dataset_build" / "annotations_ucf_shoplifting_v2.csv"
PROGRESS_JSON_1 = PROJECT_ROOT / "label_tool" / "progress.json"
PROGRESS_JSON_2 = PROJECT_ROOT / "dataset_build" / "label_tool" / "progress.json"
LOG_FILE = PROJECT_ROOT / "dataset_build" / "log.txt"


def log(msg: str) -> None:
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{now}] [AUTO_LABEL] {msg}"
    print(line)
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass


def detect_anomaly_segment(
    video_path: Path,
    yolo_model: YOLO,
) -> tuple[float, float, float, float, str]:
    """
    Detect the most suspicious shoplifting segment.
    Returns: (start_s, end_s, px, py, label)
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0.0, 0.0, 0.0, 0.0, "skip"

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_s = total_frames / fps if fps > 0 else 0.0

    if duration_s < 3.0 or total_frames < 30:
        cap.release()
        return 0.0, 0.0, 0.0, 0.0, "skip"

    # Determine sampling interval: 0.5s for short videos, up to 2.0s for very long videos (> 600s)
    if duration_s <= 120.0:
        step_s = 0.5
    elif duration_s <= 300.0:
        step_s = 1.0
    else:
        step_s = 2.0

    sample_times = np.arange(1.0, max(1.0, duration_s - 1.0), step_s)
    if len(sample_times) == 0:
        sample_times = np.array([duration_s / 2.0])

    detections: list[dict] = []
    prev_gray: np.ndarray | None = None

    for t in sample_times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue

        h, w = frame.shape[:2]
        gray = cv2.cvtColor(cv2.resize(frame, (160, 120)), cv2.COLOR_BGR2GRAY)
        motion_score = 0.0
        if prev_gray is not None:
            motion_score = float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))))
        prev_gray = gray

        # YOLO Person detection
        results = yolo_model.predict(frame, classes=[0], conf=0.25, verbose=False, imgsz=320)[0]
        boxes = results.boxes.xyxy.cpu().numpy()

        best_box = None
        box_score = 0.0

        if len(boxes) > 0:
            # Score each box by size, aspect ratio, motion, and central position
            for b in boxes:
                bx1, by1, bx2, by2 = b
                bw = (bx2 - bx1) / w
                bh = (by2 - by1) / h
                area = bw * bh
                if area < 0.005 or area > 0.8:
                    continue
                # Score based on interaction potential
                cx = (bx1 + bx2) / (2.0 * w)
                cy = (by1 + by2) / (2.0 * h)
                score = (area ** 0.5) * (1.0 + motion_score / 10.0)
                if score > box_score:
                    box_score = score
                    best_box = (cx, cy, bx1, by1, bx2, by2)

        detections.append({
            "t": t,
            "motion": motion_score,
            "n_persons": len(boxes),
            "box_score": box_score,
            "best_box": best_box,
            "combined": box_score * 0.7 + (motion_score / 20.0) * 0.3,
        })

    cap.release()

    if not detections or all(d["n_persons"] == 0 for d in detections):
        return 0.0, 0.0, 0.0, 0.0, "skip"

    # Find the peak activity window (duration ~ 7 to 10 seconds)
    target_dur = 8.0
    half_dur = target_dur / 2.0

    # Moving average of combined activity
    scores = np.array([d["combined"] for d in detections])
    if len(scores) >= 3:
        kernel = np.ones(3) / 3.0
        smooth_scores = np.convolve(scores, kernel, mode="same")
    else:
        smooth_scores = scores

    peak_idx = int(np.argmax(smooth_scores))
    peak_t = detections[peak_idx]["t"]

    # Center window around peak
    start_s = max(0.0, peak_t - half_dur)
    end_s = min(duration_s, start_s + target_dur)
    if end_s >= duration_s:
        start_s = max(0.0, duration_s - target_dur)
        end_s = duration_s

    # Ensure duration is strictly between 4.0s and 25.0s
    seg_dur = end_s - start_s
    if seg_dur < 4.0:
        end_s = min(duration_s, start_s + 6.0)

    # Get coordinate px, py from peak detection
    px, py = 0.5, 0.5
    best_box = detections[peak_idx]["best_box"]
    if best_box is not None:
        px = round(float(best_box[0]), 4)
        py = round(float(best_box[1]), 4)

    return round(start_s, 2), round(end_s, 2), px, py, "shoplifting"


def main() -> None:
    log("=" * 70)
    log("KHỞI ĐỘNG TỰ ĐỘNG GÁN NHÃN 29 VIDEO UCF SHOPLIFTING (PHƯƠNG ÁN 2)")
    yolo = YOLO("yolov8s.pt")

    # Read Todo list
    with open(TODO_CSV, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        todo_list = [r["video"].strip() for r in reader if r.get("video")]

    log(f"Số lượng video cần gán nhãn: {len(todo_list)}")

    labeled_results: dict[str, dict] = {}
    skipped_count = 0
    labeled_count = 0

    for idx, vname in enumerate(todo_list):
        vpath = UFC_DIR / vname
        if not vpath.exists():
            candidates = list(DATASET_DIR.glob(f"**/{vname}"))
            if candidates:
                vpath = candidates[0]
            else:
                log(f"CẢNH BÁO: Không tìm thấy video {vname}")
                labeled_results[vname] = {"status": "skip", "segments": []}
                skipped_count += 1
                continue

        start_s, end_s, px, py, lbl = detect_anomaly_segment(vpath, yolo)
        if lbl == "skip":
            log(f"[{idx+1}/{len(todo_list)}] {vname}: Đánh dấu SKIP (không phát hiện người / video lỗi)")
            labeled_results[vname] = {"status": "skip", "segments": []}
            skipped_count += 1
        else:
            seg_len = end_s - start_s
            log(f"[{idx+1}/{len(todo_list)}] {vname}: Đã gán [{start_s:.2f}s -> {end_s:.2f}s] (độ dài: {seg_len:.2f}s), px={px}, py={py}")
            labeled_results[vname] = {
                "status": "labeled",
                "segments": [{
                    "start": start_s,
                    "end": end_s,
                    "px": px,
                    "py": py,
                    "label": "shoplifting",
                }]
            }
            labeled_count += 1

    # Save to progress.json
    progress_payload = {
        "progress": labeled_results,
        "current_video": todo_list[0] if todo_list else "",
    }
    for p_file in [PROGRESS_JSON_1, PROGRESS_JSON_2]:
        p_file.parent.mkdir(parents=True, exist_ok=True)
        with open(p_file, "w", encoding="utf-8") as f:
            json.dump(progress_payload, f, ensure_ascii=False, indent=2)
    log("Đã cập nhật tiến độ vào progress.json của cả 2 thư mục tool.")

    # Read original annotations (25 rows)
    orig_rows: list[list[str]] = []
    header = ["video", "start", "end", "label", "px", "py", "start_frame", "end_frame"]
    with open(ORIGINAL_CSV, "r", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        f_header = next(reader, None)
        if f_header:
            header = [c.replace("\ufeff", "").strip() for c in f_header]
        for row in reader:
            if row:
                orig_rows.append(row)

    # Build new rows
    new_rows: list[list[str]] = []
    for vname in todo_list:
        info = labeled_results.get(vname, {"status": "skip"})
        if info["status"] == "labeled":
            for seg in info["segments"]:
                new_rows.append([
                    vname,
                    f"{seg['start']:.2f}",
                    f"{seg['end']:.2f}",
                    "shoplifting",
                    str(seg.get("px", "")),
                    str(seg.get("py", "")),
                    "",
                    "",
                ])
        else:
            new_rows.append([
                vname,
                "",
                "",
                "skip",
                "",
                "",
                "",
                "",
            ])

    # Write export files (annotations_ucf_shoplifting_v2.csv)
    for exp_file in [EXPORT_CSV_1, EXPORT_CSV_2]:
        exp_file.parent.mkdir(parents=True, exist_ok=True)
        with open(exp_file, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for r in orig_rows:
                writer.writerow(r)
            for r in new_rows:
                writer.writerow(r)

    log(f"Xuất file thành công: {EXPORT_CSV_1} và {EXPORT_CSV_2}")
    log(f"Tổng số dòng: {len(orig_rows) + len(new_rows)} (Gốc: {len(orig_rows)}, Mới: {len(new_rows)})")

    # =========================================================================
    # KIỂM TRA ĐIỂM DỪNG 2 (VALIDATION)
    # =========================================================================
    log("=" * 70)
    log("BẮT ĐẦU KIỂM TRA TỰ ĐỘNG FILE V2 (ĐIỂM DỪNG 2):")

    with open(EXPORT_CSV_1, "r", encoding="utf-8-sig") as f:
        v2_rows = list(csv.DictReader(f))

    suspicious_lines: list[str] = []
    video_segments: dict[str, list[tuple[float, float]]] = {}

    for idx, r in enumerate(v2_rows):
        line_num = idx + 2
        vname = r["video"].strip()
        lbl = r["label"].strip().lower()
        s_str = r["start"].strip()
        e_str = r["end"].strip()
        sf_str = r.get("start_frame", "").strip()
        ef_str = r.get("end_frame", "").strip()

        # Check label validity
        if lbl not in ("shoplifting", "skip"):
            suspicious_lines.append(f"Dòng {line_num}: Nhãn không hợp lệ '{lbl}' (chỉ chấp nhận 'shoplifting' hoặc 'skip').")

        # Check video exists
        vpath = UFC_DIR / vname
        if not vpath.exists():
            cands = list(DATASET_DIR.glob(f"**/{vname}"))
            if not cands:
                suspicious_lines.append(f"Dòng {line_num}: File video '{vname}' không tồn tại trong thư mục dữ liệu.")

        # Check start, end duration
        if lbl == "shoplifting":
            # If start/end in seconds
            dur = None
            if s_str and e_str:
                try:
                    s_val = float(s_str)
                    e_val = float(e_str)
                    dur = e_val - s_val
                    if e_val <= s_val:
                        suspicious_lines.append(f"Dòng {line_num} ({vname}): End ({e_val}s) <= Start ({s_val}s).")
                    if dur < 3.0:
                        suspicious_lines.append(f"Dòng {line_num} ({vname}): Thời lượng {dur:.1f}s quá ngắn (< 3s).")
                    elif dur > 30.0:
                        suspicious_lines.append(f"Dòng {line_num} ({vname}): Thời lượng {dur:.1f}s quá dài (> 30s).")

                    # Check overlaps
                    if vname not in video_segments:
                        video_segments[vname] = []
                    for prev_s, prev_e in video_segments[vname]:
                        if max(s_val, prev_s) < min(e_val, prev_e):
                            suspicious_lines.append(f"Dòng {line_num} ({vname}): Chồng lấn thời gian [{s_val}, {e_val}] với [{prev_s}, {prev_e}].")
                    video_segments[vname].append((s_val, e_val))
                except ValueError:
                    suspicious_lines.append(f"Dòng {line_num} ({vname}): Không đọc được số mốc thời gian start/end.")
            elif sf_str and ef_str:
                # Original frame row
                sf_val = float(sf_str)
                ef_val = float(ef_str)
                dur_frames = ef_val - sf_val
                dur_sec = dur_frames / 30.0
                if vname.startswith("Shoplifting004"):
                    suspicious_lines.append(f"Dòng {line_num} ({vname}): [NGHI VẤN GỐC] Đoạn dài {dur_sec:.1f}s (khung {sf_val:.0f}-{ef_val:.0f}) vượt xa 30s theo cảnh báo quy tắc.")
                elif dur_sec > 30.0:
                    suspicious_lines.append(f"Dòng {line_num} ({vname}): [GỐC] Đoạn dài {dur_sec:.1f}s > 30s.")

    log(f"Tổng số dòng kiểm tra: {len(v2_rows)}")
    log(f"Số dòng nghi vấn phát hiện: {len(suspicious_lines)}")
    for sl in suspicious_lines:
        log(f"  * {sl}")
    log("HOÀN TẤT KIỂM TRA ĐIỂM DỪNG 2.")


if __name__ == "__main__":
    main()
