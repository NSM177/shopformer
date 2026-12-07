# Hướng dẫn Đấu nối & Vận hành Bộ Điều khiển Cửa An toàn trên Raspberry Pi (M19, M24, M26)

Thư mục này chứa mã nguồn điều khiển phần cứng trên **Raspberry Pi (3, 4, hoặc 5)** tuân thủ nghiêm ngặt các ràng buộc an toàn thoát hiểm (Fail-safe) cho hệ thống Shopformer.

---

## 1. Bản đồ Chân GPIO Duy nhất (BCM Pinout — M24)

Toàn bộ hệ thống (trong `configs/default.yaml`, `door_controller.py`, và `rpi_servo_door.py`) sử dụng thống nhất một sơ đồ chân BCM duy nhất dưới đây:

| Thiết bị | Chân BCM | Chân vật lý (Header 40-Pin) | Cách đấu nối & Nguyên lý hoạt động |
| :--- | :---: | :---: | :--- |
| **Động cơ Servo (PWM)** | **GPIO 18** | Chân số **12** | Hardware PWM0 qua `pigpio` (`PiGPIOFactory`). Góc `0°` = Mở, `90°` = Khóa; tự ngắt xung (`detach`) sau 0.25s di chuyển. |
| **Còi báo (Buzzer)** | **GPIO 23** | Chân số **16** | Đấu qua điện trở **1 kΩ** vào cực B của transistor **NPN 2N2222** (cực E nối GND, cực C nối âm còi 5V). |
| **LED Đỏ (Báo KHÓA / Cảnh báo)** | **GPIO 24** | Chân số **18** | Qua trở hạn dòng 220–330 Ω về GND. Sáng tĩnh khi cửa đang khóa; nháy khi có alert từ camera. |
| **LED Xanh (Báo MỞ)** | **GPIO 25** | Chân số **22** | Qua trở hạn dòng 220–330 Ω về GND. Luôn sáng khi cửa ở trạng thái Mở (`unlocked`). |
| **Nút nhấn khẩn cấp (Emergency)** | **GPIO 17** | Chân số **11** | Nội trở **Pull-up**, nối xuống **GND**. Khi nhấn (`LOW`): **MỞ CỬA NGAY LẬP TỨC** và hủy bộ đếm TTL, không phụ thuộc mạng. |
| **Công tắc từ (Reed Switch)** | **GPIO 27** | Chân số **13** | Nội trở **Pull-up**, nối xuống **GND**. Khi cửa đóng khít = `LOW`; khi cánh cửa đang mở = `HIGH` (**từ chối lệnh khóa** với lý do `refused_door_open`). Đặt biến môi trường `REED=0` nếu chưa lắp công tắc từ. |

> ⚠️ **Lưu ý bắt buộc về nguồn điện Servo (M25):**
> - Động cơ Servo phải được cấp từ **nguồn 5V độc lập bên ngoài** (adapter 5V ≥ 2A), tuyệt đối không lấy nguồn tải nặng trực tiếp từ chân 5V của Raspberry Pi để tránh sụt áp làm treo Pi.
> - **Bắt buộc nối chung chân âm (GND)** của nguồn 5V ngoài với chân **GND** của Raspberry Pi.

---

## 2. Quy tắc Còi báo & Đèn chỉ thị (M24)

1. **Khi Mở cửa (`unlocked`)**: LED Xanh (GPIO 25) **BẬT**, LED Đỏ (GPIO 24) **TẮT**, Servo xoay về `0°` rồi nhả xung.
2. **Khi Khóa cửa (`locked` do Admin xác nhận)**: LED Đỏ (GPIO 24) **BẬT**, LED Xanh (GPIO 25) **TẮT**, Servo xoay `90°` rồi nhả xung + Còi (GPIO 23) kêu **2 tiếng bíp**.
3. **Khi còn 5 giây trước khi hết hạn TTL**: Còi (GPIO 23) kêu **3 tiếng bíp** báo hiệu sắp tự động mở khóa.
4. **Khi có cảnh báo nghi vấn từ Camera (`store/{id}/cam/{cam}/alert`)**: Còi kêu **1 tiếng bíp nhẹ** + LED Đỏ **nháy** để thu hút sự chú ý của nhân viên, **TUYỆT ĐỐI KHÔNG tự đóng/khóa cửa**.

---

## 3. Yêu cầu Cơ khí Bắt buộc (M26 — Không phần mềm nào thay thế được)

> 🚨 **CẢNH BÁO AN TOÀN THOÁT HIỂM & PCCC:**
> - Động cơ Servo có hộp số bánh răng ma sát giữ vị trí khi mất điện đột ngột. **Không một dòng code phần mềm nào có thể xoay Servo khi nguồn điện 5V bị đứt hoàn toàn.**
> - Vì vậy, kết cấu cơ khí của cửa demo **BẮT BUỘC** phải thỏa mãn 3 điều kiện sau:
>   1. **Lò xo hồi vị (Fail-safe Spring Return)**: Cơ cấu chốt phải có lò xo kéo chốt về vị trí **MỞ** ngay khi mất lực giữ hoặc mất nguồn điện; Servo chỉ đóng vai trò gài/giữ nhẹ, không dùng ngàm cứng khóa chết cánh cửa.
>   2. **Không phải khóa an toàn duy nhất**: Chỉ dùng cho mô hình demo cảnh báo; không dùng để giam giữ người.
>   3. **Mở cơ khí trực tiếp từ bên trong**: Phía bên trong cửa luôn phải có tay nắm/chốt vặn cơ khí độc lập (panic bar / thumbturn) để người bên trong luôn đẩy mở cửa thoát ra được bằng tay trong mọi tình huống khẩn cấp.

---

## 4. Cài đặt `pigpiod` và Thư viện trên Raspberry Pi

Mở terminal trên Raspberry Pi và chạy:

```bash
sudo apt update
sudo apt install -y pigpio python3-pigpio python3-gpiozero python3-paho-mqtt

# Bật dịch vụ pigpiod chạy nền để cấp xung Hardware PWM chính xác cho GPIO 18
sudo systemctl enable pigpiod
sudo systemctl start pigpiod
```

---

## 5. Chạy Thử nghiệm Giả lập (`SIM=1`) và Thực tế (`SIM=0`)

- **Chạy chế độ giả lập chân GPIO (trên PC hoặc Pi chưa nối mạch)**:
  ```bash
  SIM=1 REED=1 WATCHDOG_S=10 python3 firmware/raspberry_pi_door/rpi_servo_door.py --sim --mqtt-host 127.0.0.1 --store store_01
  ```
- **Chạy trên Raspberry Pi thật với `pigpiod`**:
  ```bash
  SIM=0 REED=1 WATCHDOG_S=10 MQTT_DOOR_USER=door MQTT_DOOR_PASS=door_secret_2026 python3 firmware/raspberry_pi_door/rpi_servo_door.py --mqtt-host 192.168.1.15 --store store_01
  ```
