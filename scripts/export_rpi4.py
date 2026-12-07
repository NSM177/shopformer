#!/usr/bin/env python3
"""Export YOLO models sang ONNX/NCNN (imgsz=320) va benchmark toc do toi uu cho Raspberry Pi 4."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def export_and_benchmark_yolo(pt_path: Path, fmt: str = "onnx", imgsz: int = 320) -> None:
    """Export mot model YOLO sang ONNX/NCNN va so sanh toc do suy luan."""
    from ultralytics import YOLO

    if not pt_path.exists():
        print(f"[SKIP] Khong tim thay {pt_path}")
        return

    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    m_pt = YOLO(str(pt_path))
    m_pt.predict(dummy, imgsz=640, verbose=False)  # warm-up
    t0 = time.perf_counter()
    for _ in range(5):
        m_pt.predict(dummy, imgsz=640, verbose=False)
    pt_ms = ((time.perf_counter() - t0) / 5.0) * 1000.0

    print(f"\n=== {pt_path} ===")
    print(f"  PyTorch (.pt, imgsz=640): {pt_ms:.1f} ms/frame")

    exported = m_pt.export(format=fmt, imgsz=imgsz, simplify=(fmt == "onnx"))
    exp_path = Path(str(exported))
    print(f"  Da export {fmt.upper()} (imgsz={imgsz}): {exp_path}")

    try:
        m_exp = YOLO(str(exp_path))
        m_exp.predict(dummy, imgsz=imgsz, verbose=False)
        t1 = time.perf_counter()
        for _ in range(5):
            m_exp.predict(dummy, imgsz=imgsz, verbose=False)
        exp_ms = ((time.perf_counter() - t1) / 5.0) * 1000.0
        print(f"  {fmt.upper()} (imgsz={imgsz}): {exp_ms:.1f} ms/frame (nhanh hon {pt_ms / max(0.1, exp_ms):.2f}x)")
    except Exception as exc:
        print(f"  [Info] Da export xong {exp_path}, bo qua benchmark tai may nay: {exc}")


def benchmark_videomae_int8(bundle_dir: Path) -> None:
    """So sanh toc do VideoMAE float32 vs INT8 dynamic quantization tren CPU."""
    from shoplift_iot.model.videomae_lite import Predictor

    if not (bundle_dir / "model" / "model.safetensors").exists():
        print(f"[SKIP] Khong tim thay bundle {bundle_dir}")
        return

    frames = np.zeros((16, 224, 224, 3), dtype=np.uint8)

    p32 = Predictor(bundle_dir, device="cpu", quantize_int8=False)
    p32.predict(frames)  # warm-up
    t0 = time.perf_counter()
    s32 = p32.predict(frames)
    ms32 = (time.perf_counter() - t0) * 1000.0

    p8 = Predictor(bundle_dir, device="cpu", quantize_int8=True)
    p8.predict(frames)  # warm-up
    t1 = time.perf_counter()
    s8 = p8.predict(frames)
    ms8 = (time.perf_counter() - t1) * 1000.0

    print("\n=== VideoMAE CPU Benchmark (float32 vs INT8 dynamic) ===")
    print(f"  float32: {ms32:.1f} ms/clip (score={s32:.4f})")
    print(f"  qint8  : {ms8:.1f} ms/clip (score={s8:.4f}) -> nhanh hon {ms32 / max(0.1, ms8):.2f}x")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export & benchmark model cho Raspberry Pi 4")
    parser.add_argument("--format", choices=["onnx", "ncnn"], default="onnx", help="Dinh dang export YOLO (mac dinh onnx, tren Pi 4 khuyen dung ncnn)")
    parser.add_argument("--imgsz", type=int, default=320, help="Kich thuoc anh export (mac dinh 320)")
    parser.add_argument("--skip-videomae", action="store_true", help="Bo qua benchmark VideoMAE")
    args = parser.parse_args()

    for rel in ("models/yolov8n.pt", "models/empty_cart/best.pt", "models/foduu_shelf/best.pt"):
        export_and_benchmark_yolo(PROJECT_ROOT / rel, fmt=args.format, imgsz=args.imgsz)

    if not args.skip_videomae:
        benchmark_videomae_int8(PROJECT_ROOT / "models/videomae_tan")


if __name__ == "__main__":
    main()
