#!/usr/bin/env python3
"""Dem san pham tren ke/ro hang theo tung vung ROI va canh bao het hang."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import cv2
import requests
from ultralytics import YOLO

ROIS_FILE = Path("rois.json")
DEFAULT_MODEL = Path("models/foduu_shelf/best.pt")
EMPTY_CONFIRM_SEC = 8.0  # Chi bao het hang khi trong lien tuc >= 8 giay
REMIND_COOLDOWN_SEC = 300.0  # Nhac lai sau 300 giay neu van chua do day


def send_telegram_photo(image_bgr, caption: str) -> None:
    """Gui anh canh bao qua Telegram neu da cau hinh bien moi truong."""
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return

    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return

    url = f"https://api.telegram.org/bot{token}/sendPhoto"
    try:
        resp = requests.post(
            url,
            data={"chat_id": chat_id, "caption": caption},
            files={"photo": ("shelf_alert.jpg", buf.tobytes(), "image/jpeg")},
            timeout=10,
        )
        if not resp.ok:
            print(f"[Telegram] Gui that bai ({resp.status_code}): {resp.text}")
    except Exception as exc:
        print(f"[Telegram] Loi ket noi: {exc}")


def load_or_select_rois(frame, rois_path: Path, force_select: bool, no_show: bool) -> list[list[int]]:
    """Tai ROI tu rois.json hoac cho nguoi dung chon bang chuot o frame dau tien."""
    if rois_path.exists() and not force_select:
        data = json.loads(rois_path.read_text(encoding="utf-8"))
        rois = [list(map(int, r)) for r in data if len(r) == 4 and r[2] > 0 and r[3] > 0]
        if rois:
            print(f"[ROI] Da tai {len(rois)} vung tu {rois_path}")
            return rois

    if no_show:
        raise RuntimeError(
            f"Khong tim thay {rois_path} khi chay --no-show. "
            "Hay bo --no-show de chon vung bang chuot lan dau."
        )

    # Chon nhieu ROI bang chuot: keo chon -> Enter/Space de xac nhan moi vung -> ESC khi xong
    win_name = "Chon vung ke/ro (Enter luu moi vung, ESC khi xong)"
    selected = cv2.selectROIs(win_name, frame, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(win_name)

    rois = [[int(x), int(y), int(w), int(h)] for (x, y, w, h) in selected if w > 0 and h > 0]
    if not rois:
        raise RuntimeError("Chua chon vung ROI nao.")

    rois_path.write_text(json.dumps(rois, indent=2), encoding="utf-8")
    print(f"[ROI] Da luu {len(rois)} vung vao {rois_path}")
    return rois


def resolve_product_class_id(model: YOLO) -> int:
    """Tim ID cua lop 'product' tu model.names (khong doan thu cong)."""
    names = getattr(model, "names", {}) or {}
    for cid, cname in names.items():
        if "product" in str(cname).lower():
            return int(cid)
    return 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Dem san pham tren ke/ro hang voi YOLOv8")
    parser.add_argument("--source", default="0", help="0 (webcam) hoac duong dan file video")
    parser.add_argument("--min-products", type=int, default=2, help="So san pham toi thieu de tinh la con hang")
    parser.add_argument("--conf", type=float, default=0.25, help="Nguong tin cay YOLO")
    parser.add_argument("--imgsz", type=int, default=640, help="Kich thuoc anh dau vao (320/416 cho Raspberry Pi 4)")
    parser.add_argument("--interval", type=float, default=1.0, help="Chu ky kiem tra moi ROI (giay)")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Duong dan trong so best.pt")
    parser.add_argument("--rois", default=str(ROIS_FILE), help="File luu toa do ROI")
    parser.add_argument("--select-rois", action="store_true", help="Chon lai vung ROI bang chuot")
    parser.add_argument("--no-show", action="store_true", help="Chay khong hien thi cua so")
    args = parser.parse_args()

    # Mo camera hoac file video
    src = int(args.source) if str(args.source).isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Khong the mo nguon video/camera: {args.source}")

    ret, first_frame = cap.read()
    if not ret or first_frame is None:
        cap.release()
        raise RuntimeError(f"Khong doc duoc frame dau tien tu: {args.source}")

    rois = load_or_select_rois(first_frame, Path(args.rois), args.select_rois, args.no_show)

    # Nap model nhan dien san pham
    model_path = args.model if Path(args.model).exists() else "foduucom/product-detection-in-shelf-yolov8"
    model = YOLO(model_path)
    product_cls_id = resolve_product_class_id(model)
    print(f"[Model] Da nap {model_path} | classes={model.names} | product_id={product_cls_id}")

    # Trang thai theo doi tung ke/ro
    states = [
        {
            "count": 0,
            "empty_since": None,       # Moc thoi gian bat dau thieu hang
            "last_alert_ts": None,     # Moc thoi gian gui canh bao gan nhat
            "alerted_while_empty": False,
        }
        for _ in rois
    ]

    last_infer_ts = 0.0
    frame = first_frame

    try:
        while True:
            now = time.monotonic()

            # Moi interval giay chay model tren tung ROI
            if now - last_infer_ts >= args.interval:
                last_infer_ts = now
                h_img, w_img = frame.shape[:2]

                for idx, (rx, ry, rw, rh) in enumerate(rois):
                    x1 = max(0, rx)
                    y1 = max(0, ry)
                    x2 = min(w_img, rx + rw)
                    y2 = min(h_img, ry + rh)
                    if x2 <= x1 or y2 <= y1:
                        continue

                    crop = frame[y1:y2, x1:x2]
                    res = model.predict(crop, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]

                    # Dem so box thuoc lop 'product'
                    count = 0
                    if res.boxes is not None and len(res.boxes) > 0:
                        cls_ids = res.boxes.cls.cpu().numpy().astype(int)
                        count = int((cls_ids == product_cls_id).sum())

                    st = states[idx]
                    st["count"] = count

                    if count < args.min_products:
                        if st["empty_since"] is None:
                            st["empty_since"] = now
                        empty_dur = now - st["empty_since"]

                        # Chi canh bao khi trong lien tuc >= 8 giay va het cooldown 300s (hoac moi het lai)
                        if empty_dur >= EMPTY_CONFIRM_SEC:
                            need_alert = (not st["alerted_while_empty"]) or (
                                st["last_alert_ts"] is not None
                                and (now - st["last_alert_ts"]) >= REMIND_COOLDOWN_SEC
                            )
                            if need_alert:
                                msg = f"Kệ {idx + 1} hết hàng, cần bổ sung"
                                print(f"[CANH BAO] {msg} (dem={count}, trong {empty_dur:.1f}s)")
                                st["last_alert_ts"] = now
                                st["alerted_while_empty"] = True

                                # Ve khung tam de gui anh Telegram neu co cau hinh
                                alert_img = frame.copy()
                                cv2.rectangle(alert_img, (x1, y1), (x2, y2), (0, 0, 255), 3)
                                cv2.putText(
                                    alert_img,
                                    f"Ke {idx + 1}: {count} sp [HET HANG]",
                                    (x1, max(22, y1 - 8)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.65,
                                    (0, 0, 255),
                                    2,
                                )
                                send_telegram_photo(alert_img, msg)
                    else:
                        # Ke da duoc do day -> reset trang thai cho lan het hang sau
                        st["empty_since"] = None
                        st["alerted_while_empty"] = False

            # Hien thi khung hinh neu khong bat --no-show
            if not args.no_show:
                vis = frame.copy()
                for idx, (rx, ry, rw, rh) in enumerate(rois):
                    st = states[idx]
                    is_ok = st["count"] >= args.min_products
                    color = (0, 200, 0) if is_ok else (0, 0, 255)
                    status_txt = "CON HANG" if is_ok else "HET HANG"
                    label = f"Ke {idx + 1}: {st['count']} sp [{status_txt}]"
                    cv2.rectangle(vis, (rx, ry), (rx + rw, ry + rh), color, 2)
                    cv2.putText(
                        vis,
                        label,
                        (rx, max(20, ry - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        color,
                        2,
                        cv2.LINE_AA,
                    )

                cv2.imshow("Shelf Product Count (nhan 'q' de thoat)", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            # Doc frame tiep theo
            ret, next_frame = cap.read()
            if not ret or next_frame is None:
                break
            frame = next_frame
    finally:
        cap.release()
        if not args.no_show:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
