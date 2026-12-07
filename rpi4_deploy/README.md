# Gói triển khai tối giản cho Raspberry Pi 4

Thư mục này chỉ chứa đúng phần **Raspberry Pi 4 cần chạy** (~6.6 MB, không chứa VideoMAE hay dataset nặng).

## 1. Thành phần bên trong
- `rpi4_edge_camera.py`: Đọc camera trên Pi 4, chạy YOLO detect nhẹ (`yolov8n`) và phát luồng MJPEG sạch về Laptop ở cổng `8554`.
- `yolov8n.pt`: Trọng số YOLO bản nhẹ (tự động export sang `yolov8n_ncnn_model/` khi chạy `start_rpi4.sh`).
- `requirements_rpi4.txt`: Thư viện gọn nhẹ cho Pi 4.
- `start_rpi4.sh`: Script chạy 1 lệnh trên Pi 4.
- `door/`: Code điều khiển servo/còi/LED/nút khẩn cấp (`rpi_servo_door.py` + `README.md`) nếu Pi 4 kiêm luôn điều khiển cửa.

## 2. Cách cài & chạy trên Raspberry Pi 4 (OS 64-bit)
```bash
# 1. Copy thư mục rpi4_deploy lên Pi 4 rồi vào thư mục:
cd rpi4_deploy
python3 -m venv .venv_pi && source .venv_pi/bin/activate
pip install -r requirements_rpi4.txt

# 2. Chạy (lần đầu sẽ tự export NCNN imgsz=320):
chmod +x start_rpi4.sh
./start_rpi4.sh
```

## 3. Kết nối từ Laptop
- Trên Laptop giữ nguyên toàn bộ dự án (`docker compose up -d`).
- Mở Dashboard `http://localhost:8000` -> ở tab **Giám sát** hoặc **Giỏ hàng trống**, nhập URL:
  `http://<IP_CUA_PI4>:8554/stream.mjpg`
