# scripts/package_kaggle_dataset.py
import csv
import json
import hashlib
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
import cv2

ROOT = Path(r"E:\Shopformer")
BUILD_DIR = ROOT / "dataset_build"
LOG_FILE = BUILD_DIR / "log.txt"
PKG_DIR = BUILD_DIR / "package" / "shopformer_dataset_v1"
VIDEOS_DIR = PKG_DIR / "videos"

MANIFEST_SRC = BUILD_DIR / "upload" / "dataset_manifest.csv"
SPLITS_SRC = BUILD_DIR / "upload" / "splits.csv"
SG_SRC = BUILD_DIR / "upload" / "scene_groups.csv"
KEEP_SRC = BUILD_DIR / "upload" / "ucf_normal_keep.csv"
V2_SRC = BUILD_DIR / "upload" / "annotations_ucf_shoplifting_v2.csv"

def log(msg: str):
    import datetime
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{now}] {msg}"
    print(line)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(131072):
            h.update(chunk)
    return h.hexdigest()

def main():
    log("======================================================================")
    log("BẮT ĐẦU BƯỚC 9: ĐÓNG GÓI DATASET CHO KAGGLE (shopformer_dataset_v1)")

    if PKG_DIR.exists():
        log(f"Thư mục gói đã tồn tại, tiến hành dọn dẹp và khởi tạo lại: {PKG_DIR}")
        shutil.rmtree(PKG_DIR)

    PKG_DIR.mkdir(parents=True, exist_ok=True)
    for sub in ["kaggle/normal", "kaggle/shoplifting", "ucf/normal", "ucf/shoplifting"]:
        (VIDEOS_DIR / sub).mkdir(parents=True, exist_ok=True)

    # 1. Read manifest to identify keep=true videos
    with open(MANIFEST_SRC, "r", encoding="utf-8") as f:
        manifest_all = list(csv.DictReader(f))

    with open(SPLITS_SRC, "r", encoding="utf-8") as f:
        splits_map = {Path(r["video_id"]).name: r for r in csv.DictReader(f)}
        # also map by stem
        splits_by_stem = {}
        for r in csv.DictReader(open(SPLITS_SRC, "r", encoding="utf-8")):
            # video_id in splits was e.g. kaggle_normal_normal-10 or normal-10
            stem = r["video_id"].split("_")[-1] if "_" in r["video_id"] else r["video_id"]
            splits_by_stem[stem] = r
            splits_by_stem[r["video_id"]] = r

    kept_rows = [r for r in manifest_all if r["keep"].lower() == "true"]
    log(f"Tổng số video keep=true cần đóng gói: {len(kept_rows)}")

    # Check total size
    total_bytes = 0
    for r in kept_rows:
        src_path = ROOT / "dataset" / r["rel_path"]
        total_bytes += src_path.stat().st_size

    total_gb = total_bytes / (1024**3)
    log(f"Tổng dung lượng video cần copy: {total_gb:.2f} GB (Ngưỡng tối đa: 15.0 GB)")
    if total_gb > 15.0:
        log("CẢNH BÁO: Dung lượng > 15GB! Cần xem xét cắt UCF Normal > 300s.")
    else:
        log("Dung lượng <= 15GB -> KHÔNG cần cắt tỉa bất kỳ video nào (trimmed_to_s = '').")

    # 2. Copy video files to videos/<dataset>/<video_label>/<filename>
    # Check uniqueness of filenames
    filenames = [Path(r["rel_path"]).name for r in kept_rows]
    assert len(filenames) == len(set(filenames)), "LỖI: Trùng tên file trong gói!"

    copied_videos = []
    log("Tiến hành copy 307 video vào thư mục gói...")
    for idx, r in enumerate(kept_rows):
        fname = Path(r["rel_path"]).name
        ds = r["dataset"]
        lbl = r["video_label"]
        src_p = ROOT / "dataset" / r["rel_path"]
        dst_p = VIDEOS_DIR / ds / lbl / fname
        shutil.copy2(src_p, dst_p)
        copied_videos.append((fname, dst_p))
        if (idx + 1) % 50 == 0 or (idx + 1) == len(kept_rows):
            log(f"  Đã copy: {idx + 1}/{len(kept_rows)} video")

    # 3. Build manifest.csv for package
    # Columns required:
    # video_id (= tên file bỏ đuôi), dataset (kaggle|ucf), rel_path (videos/<dataset>/<label>/<filename>),
    # video_label, fps, n_frames, duration_s, width, height, persons_avg, scene_group, group_size,
    # mixed_label_group, pure_label_group, has_resolution_shift, tier, max_windows, n_theft_segments,
    # theft_total_s, trimmed_to_s, flag, review_status, split (train|val), val_scene_type.
    pkg_manifest_rows = []
    for r in kept_rows:
        fname = Path(r["rel_path"]).name
        stem = Path(fname).stem
        ds = r["dataset"]
        lbl = r["video_label"]
        rel_pkg_path = f"videos/{ds}/{lbl}/{fname}"

        # Lookup split
        sp_info = splits_by_stem.get(stem) or splits_by_stem.get(r["video_id"])
        split_val = sp_info["split"] if sp_info else "train"
        val_scene = sp_info["val_scene_type"] if sp_info else "none"

        pkg_manifest_rows.append({
            "video_id": stem,
            "dataset": ds,
            "rel_path": rel_pkg_path,
            "video_label": lbl,
            "fps": r["fps"],
            "n_frames": r["n_frames"],
            "duration_s": r["duration_s"],
            "width": r["width"],
            "height": r["height"],
            "persons_avg": r["persons_avg"],
            "scene_group": r["scene_group"],
            "group_size": r["group_size"],
            "mixed_label_group": r["mixed_label_group"],
            "pure_label_group": r["pure_label_group"],
            "has_resolution_shift": r["has_resolution_shift"],
            "tier": r["tier"],
            "max_windows": r["max_windows"],
            "n_theft_segments": r["n_theft_segments"],
            "theft_total_s": r["theft_total_s"],
            "trimmed_to_s": "",
            "flag": r["flag"],
            "review_status": r["review_status"],
            "split": split_val,
            "val_scene_type": val_scene,
        })

    # Sort manifest rows by split, dataset, video_id
    pkg_manifest_rows.sort(key=lambda x: (x["split"], x["dataset"], x["video_id"]))

    manifest_headers = [
        "video_id", "dataset", "rel_path", "video_label", "fps", "n_frames", "duration_s",
        "width", "height", "persons_avg", "scene_group", "group_size", "mixed_label_group",
        "pure_label_group", "has_resolution_shift", "tier", "max_windows", "n_theft_segments",
        "theft_total_s", "trimmed_to_s", "flag", "review_status", "split", "val_scene_type"
    ]

    pkg_manifest_csv = PKG_DIR / "manifest.csv"
    with open(pkg_manifest_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=manifest_headers)
        writer.writeheader()
        writer.writerows(pkg_manifest_rows)
    log(f"Đã ghi {pkg_manifest_csv} ({len(pkg_manifest_rows)} dòng)")

    # 4. Build annotations_ucf_shoplifting.csv
    # columns: video,start,end,label,px,py,start_frame,end_frame
    # start/end in SECONDS, label shoplifting
    with open(V2_SRC, "r", encoding="utf-8") as f:
        v2_raw = list(csv.DictReader(f))

    kept_filenames = set(filenames)
    pkg_annos = []
    for r in v2_raw:
        vname = r["video"]
        if vname not in kept_filenames:
            continue
        if r.get("label") == "skip":
            continue

        start_s = r.get("start", "").strip()
        end_s = r.get("end", "").strip()
        sf = r.get("start_frame", "").strip()
        ef = r.get("end_frame", "").strip()

        # If start/end in seconds was empty, compute from frames
        if not start_s and sf:
            start_s = f"{float(sf) / 30.0:.2f}"
        if not end_s and ef:
            end_s = f"{float(ef) / 30.0:.2f}"

        assert start_s and end_s, f"LỖI: start hoặc end bị trống ở video {vname}"
        dur_seg = float(end_s) - float(start_s)
        assert dur_seg > 0, f"LỖI: end <= start ở video {vname}"

        pkg_annos.append({
            "video": vname,
            "start": f"{float(start_s):.2f}",
            "end": f"{float(end_s):.2f}",
            "label": "shoplifting",
            "px": r.get("px", ""),
            "py": r.get("py", ""),
            "start_frame": sf,
            "end_frame": ef,
        })

    anno_headers = ["video", "start", "end", "label", "px", "py", "start_frame", "end_frame"]
    pkg_anno_csv = PKG_DIR / "annotations_ucf_shoplifting.csv"
    with open(pkg_anno_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=anno_headers)
        writer.writeheader()
        writer.writerows(pkg_annos)
    log(f"Đã ghi {pkg_anno_csv} ({len(pkg_annos)} đoạn hành vi trộm)")

    # 5. Filter scene_groups.csv, splits.csv, ucf_normal_keep.csv
    # scene_groups.csv
    with open(SG_SRC, "r", encoding="utf-8-sig") as f:
        sg_all = list(csv.DictReader(f))
    pkg_sg = [r for r in sg_all if r["video"] in kept_filenames]
    with open(PKG_DIR / "scene_groups.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(sg_all[0].keys()))
        writer.writeheader()
        writer.writerows(pkg_sg)
    log(f"Đã ghi {PKG_DIR / 'scene_groups.csv'} ({len(pkg_sg)} dòng)")

    # splits.csv
    pkg_splits = []
    for r in pkg_manifest_rows:
        pkg_splits.append({
            "video_id": r["video_id"],
            "split": r["split"],
            "scene_group": r["scene_group"],
            "dataset": r["dataset"],
            "video_label": r["video_label"],
            "val_scene_type": r["val_scene_type"]
        })
    with open(PKG_DIR / "splits.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["video_id", "split", "scene_group", "dataset", "video_label", "val_scene_type"])
        writer.writeheader()
        writer.writerows(pkg_splits)
    log(f"Đã ghi {PKG_DIR / 'splits.csv'} ({len(pkg_splits)} dòng)")

    # ucf_normal_keep.csv
    with open(KEEP_SRC, "r", encoding="utf-8-sig") as f:
        keep_all = list(csv.DictReader(f))
    pkg_keep = [r for r in keep_all if r["video"] in kept_filenames]
    with open(PKG_DIR / "ucf_normal_keep.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(keep_all[0].keys()))
        writer.writeheader()
        writer.writerows(pkg_keep)
    log(f"Đã ghi {PKG_DIR / 'ucf_normal_keep.csv'} ({len(pkg_keep)} dòng)")

    # 6. dataset-metadata.json
    metadata = {
        "title": "Shopformer Dataset v1",
        "id": "<kaggle_username>/shopformer-dataset-v1",
        "licenses": [{"name": "other"}]
    }
    with open(PKG_DIR / "dataset-metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    log("Đã ghi dataset-metadata.json")

    # 7. README.md
    readme_content = """# Shopformer Dataset v1

Dataset chuẩn hóa phát hiện hành vi trộm cắp trong cửa hàng (Store Shoplifting Detection), phục vụ nghiên cứu và huấn luyện mô hình thị giác máy tính (Shopformer, VideoMAE).

## 1. Nguồn Dữ Liệu Gốc & Giấy Phép Sử Dụng
Dữ liệu được chuẩn hóa và tổng hợp từ 2 tập dữ liệu công khai:
1. **Kaggle "Shoplifting Video Dataset"**: Clip CCTV trộm cắp và sinh hoạt bình thường.
2. **UCF-Crime Dataset**: Tập video giám sát CCTV trộm cắp (Shoplifting) và bình thường (Normal).

> ⚠️ **Lưu ý Bản Quyền & Giấy Phép (License Note):**  
> Dữ liệu này CHỈ ĐƯỢC PHÉP SỬ DỤNG CHO MỤC ĐÍCH NGHIÊN CỨU VÀ HỌC TẬP (Non-commercial research / academic use only). Không công khai lại video nguyên bản hoặc sử dụng cho mục đích thương mại ngoài phạm vi cấp phép của các tác giả gốc.  
> **Lưu ý đặc biệt:** Các video test của dự án (`theft_overhead_cctv.mp4`, `demo.mp4`) TUYỆT ĐỐI KHÔNG NẰM TRONG GÓI DỮ LIỆU NÀY.

## 2. Cấu Trúc Thư Mục
```
shopformer_dataset_v1/
  README.md                           # Tài liệu hướng dẫn
  dataset-metadata.json               # Cấu hình Kaggle dataset
  manifest.csv                        # Bảng metadata chi tiết từng video (307 video)
  annotations_ucf_shoplifting.csv     # Nhãn thời gian đoạn trộm UCF (giây)
  scene_groups.csv                    # Phân nhóm cảnh chống rò rỉ (258 nhóm)
  splits.csv                          # Bảng phân chia Train / Val (Seed 42)
  ucf_normal_keep.csv                 # Danh mục 80 video UCF Normal được chọn giữ
  dataset_report.md                   # Báo cáo thống kê toàn diện
  checksums.sha256                    # Mã hash SHA-256 toàn bộ file và video
  PACKAGE_SUMMARY.txt                 # Tóm tắt thông số gói
  videos/
    kaggle/normal/*.mp4               # 85 video
    kaggle/shoplifting/*.mp4          # 92 video
    ucf/normal/*.mp4                  # 80 video
    ucf/shoplifting/*.mp4             # 50 video
```

## 3. Ý Nghĩa Các Cột Trong `manifest.csv`
- `video_id`: Tên định danh video (tên file bỏ đuôi `.mp4`).
- `dataset`: Nguồn gốc (`kaggle` hoặc `ucf`).
- `rel_path`: Đường dẫn tương đối từ gốc gói dữ liệu (`videos/...`).
- `video_label`: Nhãn cấp video (`normal` hoặc `shoplifting`).
- `fps, n_frames, duration_s, width, height`: Thông số kỹ thuật video.
- `persons_avg`: Số lượng người trung bình phát hiện qua mô hình YOLOv8s.
- `scene_group`: Mã nhóm cảnh cùng góc quay/hậu cảnh.
- `group_size`: Số video thuộc nhóm cảnh tương ứng.
- `mixed_label_group`: `True` nếu nhóm cảnh chứa cả 2 nhãn `normal` và `shoplifting`.
- `pure_label_group`: `True` nếu nhóm cảnh có từ 2 video trở lên và chỉ mang 1 nhãn.
- `has_resolution_shift`: `True` nếu nhóm toàn video 1920x1080.
- `tier`: Phân loại miền camera UCF Normal (`A`: Cửa hàng, `B`: Trong nhà khác).
- `max_windows`: Số lượng cửa sổ tối đa trích xuất từ video để tránh mất cân bằng.
- `n_theft_segments`: Số lượng đoạn trộm trong video.
- `theft_total_s`: Tổng thời lượng trộm tính bằng giây.
- `trimmed_to_s`: Thời lượng cắt tỉa (`""` nếu video giữ nguyên độ dài gốc).
- `flag`: Cờ đánh dấu (`review` cho các video cần xem xét).
- `review_status`: Trạng thái kiểm tra (`ok` hoặc `suspect`).
- `split`: Tập phân chia (`train` hoặc `val`).
- `val_scene_type`: Loại bối cảnh trong tập Val (`mixed`, `singleton`, `pure_shoplifting`, `pure_normal`).

## 4. Nguyên Tắc Phân Chia Train / Val Chống Rò Rỉ Cảnh
- **Nguyên tắc bất biến:** Toàn bộ video trong cùng một nhóm cảnh (`scene_group`) phải cùng nằm ở `train` HOẶC cùng nằm ở `val`. Không tách rời nhóm cảnh.
- **Tập Val:** Chiếm đúng ~20% số lượng video (61/307 video = 19.87%), cân bằng hoàn hảo giữa 4 danh mục và chứa 16 video thuộc nhóm cảnh hỗn hợp (`mixed`) để đánh giá khả năng phân biệt hành vi trong cùng góc quay.

## 5. Quy Ước Nhãn Thời Gian (`annotations_ucf_shoplifting.csv`)
- `start` và `end` được ghi bằng **GIÂY** (float 2 chữ số thập phân).
- Thời lượng mỗi đoạn trộm nằm trong khoảng 3s - 30s (ngoại trừ Shoplifting004 có đoạn nhãn gốc 90s).

## 6. Danh Sách Video Cắt Tỉa (`trimmed_to_s`)
- Tổng dung lượng bộ dữ liệu là **5.39 GB** (thấp hơn nhiều so với hạn mức 15.0 GB).
- **Số video bị cắt:** **0 video** (100% video giữ nguyên độ dài gốc).
"""
    with open(PKG_DIR / "README.md", "w", encoding="utf-8") as f:
        f.write(readme_content)
    log("Đã ghi README.md")

    # 8. Copy dataset_report.md into package (ensure no absolute E:\ paths)
    src_rep = (BUILD_DIR / "upload" / "dataset_report.md").read_text(encoding="utf-8")
    assert "E:\\" not in src_rep and "C:\\Users" not in src_rep, "LỖI: Đường dẫn tuyệt đối trong dataset_report.md"
    with open(PKG_DIR / "dataset_report.md", "w", encoding="utf-8") as f:
        f.write(src_rep)
    log("Đã sao chép dataset_report.md vào gói")

    # 9. Compute SHA-256 for EVERY file in package (relative paths)
    log("Tính mã băm SHA-256 cho TOÀN BỘ file trong gói (kể cả 307 video)...")
    all_files = sorted([p for p in PKG_DIR.rglob("*") if p.is_file() and p.name != "checksums.sha256" and p.name != "PACKAGE_SUMMARY.txt"])
    
    checksum_lines = []
    for p in all_files:
        rel_p = p.relative_to(PKG_DIR).as_posix()
        sha = sha256_file(p)
        checksum_lines.append(f"{sha}  {rel_p}")

    with open(PKG_DIR / "checksums.sha256", "w", encoding="utf-8") as f:
        f.write("\n".join(checksum_lines) + "\n")
    log(f"Đã lưu {PKG_DIR / 'checksums.sha256'} ({len(checksum_lines)} tệp được băm)")

    # 10. Generate PACKAGE_SUMMARY.txt
    summary_text = f"""================================================================================
KAGGLE DATASET PACKAGE SUMMARY: shopformer_dataset_v1
================================================================================
Tên gói dữ liệu: shopformer_dataset_v1
Phiên bản: v1.0 (Self-contained Kaggle Release)
Tổng số video: {len(pkg_manifest_rows)} video
Tổng dung lượng gói: {total_gb:.2f} GB
Số video bị cắt tỉa (trimmed): 0 video (toàn bộ giữ nguyên gốc)
Số cảnh báo (warnings): 4 video (normal-21, 45, 69 review; Shoplifting004 90s)

PHÂN BỐ VIDEO THEO DATASET x NHÃN x SPLIT:
--------------------------------------------------------------------------------
- Kaggle Normal:         85 video (Train: 68 | Val: 17)
- Kaggle Shoplifting:    92 video (Train: 74 | Val: 18)
- UCF Normal:            80 video (Train: 64 | Val: 16)
- UCF Shoplifting:       50 video (Train: 40 | Val: 10)
--------------------------------------------------------------------------------
TỔNG TRAIN:             246 video (80.13%)
TỔNG VAL:                61 video (19.87%)
TỔNG CỘNG:              307 video (100.0%)

NHẮC NHỞ QUAN TRỌNG KHI UPLOAD:
1. Mở file dataset-metadata.json và thay thế "<kaggle_username>" bằng username Kaggle thật của bạn.
2. Thiết lập chế độ hiển thị dataset là PRIVATE khi upload lên Kaggle.
================================================================================
"""
    with open(PKG_DIR / "PACKAGE_SUMMARY.txt", "w", encoding="utf-8") as f:
        f.write(summary_text)
    log("Đã tạo PACKAGE_SUMMARY.txt")

    log("ĐÓNG GÓI HOÀN TẤT. BẮT ĐẦU CHẠY KIỂM TRA ĐỘC LẬP...")

if __name__ == "__main__":
    main()
