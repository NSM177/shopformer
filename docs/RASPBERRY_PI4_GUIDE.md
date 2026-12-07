# Hướng dẫn tối ưu & chạy trên Raspberry Pi 4

## 1. Những tối ưu đã tích hợp sẵn trong code
1. **Cấu hình riêng cho Pi 4 ([configs/rpi4.yaml](../configs/rpi4.yaml))**:
   - Dùng `models/yolov8n.pt` (6.5 MB) thay cho `yolov8s.pt` (22.6 MB).
   - Giảm `imgsz: 320` (nhanh hơn **~2.6x** so với `640`), độ phân giải `640×480 @ 10 FPS`.
   - Tăng `hop_sec: 2.0` (giảm 50% số lần chạy VideoMAE trên CPU ARM).
2. **Tự động nhận diện ARM / Raspberry Pi (`RPI_MODE=1`)**:
   - [videomae_lite.py](../src/shoplift_iot/model/videomae_lite.py): Tự bật **INT8 Dynamic Quantization** (`qint8`) trên CPU để giảm ~50% RAM cho VideoMAE và dùng `torch.inference_mode()`.
   - [cart_monitor.py](../src/shoplift_iot/pipeline_service/cart_monitor.py): Tự động dùng `imgsz=320` và ưu tiên bản **NCNN** (`best_ncnn_model`) hoặc **ONNX** (`best.onnx`) nếu đã export.
   - [pose_track.py](../src/shoplift_iot/vision/pose_track.py): Hỗ trợ `imgsz` từ config.
   - [shelf_count.py](../shelf_count.py): Hỗ trợ `--imgsz 320`.

## 2. Bước export sang NCNN trực tiếp trên Raspberry Pi 4
Trên Raspberry Pi 4 (OS 64-bit `aarch64`), **NCNN** chạy nhanh hơn PyTorch `.pt` từ **3–5 lần**. Chạy 1 lần trên Pi 4:
```bash
pip install ncnn
python scripts/export_rpi4.py --format ncnn --imgsz 320
```
Lệnh này sẽ tạo:
- `models/yolov8n_ncnn_model/`
- `models/empty_cart/best_ncnn_model/`
- `models/foduu_shelf/best_ncnn_model/`

## 3. Chạy trên Raspberry Pi 4
- **Chạy luồng nhận diện trộm cắp**:
  ```bash
  RPI_MODE=1 python demo_videomae.py --config configs/rpi4.yaml --model a --source 0 --hop-sec 2.0
  ```
- **Chạy luồng đếm sản phẩm / giỏ trống**:
  ```bash
  python shelf_count.py --source 0 --imgsz 320 --interval 2.0 --model models/foduu_shelf/best_ncnn_model --no-show
  ```
- **Kiến trúc khuyến nghị (Edge Pi 4 + Laptop Server — mượt nhất)**:
  - **Trên Raspberry Pi 4**: Chỉ chạy camera + YOLO detect nhẹ (`yolov8n` / NCNN `imgsz=320`) + điều khiển cửa (`door_controller.py`):
    ```bash
    python scripts/rpi4_edge_camera.py --source 0 --model models/yolov8n.pt --imgsz 320 --stride 2 --port 8554
    ```
    Luồng MJPEG gốc sẽ được phát tại `http://<IP_CUA_PI4>:8554/stream.mjpg` (kèm trạng thái detect ở `/edge/status`).
  - **Trên Laptop**: Chạy Docker (`docker compose up -d`) với VideoMAE (ăn trộm) + `best.pt` (kệ hàng trống) + Dashboard (`http://localhost:8000`). Trên Dashboard, nhập `http://<IP_CUA_PI4>:8554/stream.mjpg` vào mục **RTSP / HTTP** ở cả tab **Giám sát** và tab **Giỏ hàng trống**.
  - *(Nếu Pi 4 cũng điều khiển khóa cửa qua MQTT, đặt `MQTT_BIND_IP=0.0.0.0` trong file `.env` trên Laptop để Pi 4 kết nối tới Mosquitto cổng `1883`.)*
