#!/usr/bin/env python3
"""Điều khiển phần cứng cửa an toàn (Fail-safe) trên Raspberry Pi cho hệ thống Shopformer (M19, M20, M24).

Bản đồ chân GPIO chuẩn duy nhất (BCM):
  - Servo chốt cửa (PWM, pigpio) : GPIO 18 (Chân vật lý 12 - Hardware PWM0, PiGPIOFactory)
  - Còi báo Buzzer (qua 2N2222)  : GPIO 23 (Chân vật lý 16 - qua trở 1 kΩ vào cực B 2N2222)
  - LED Đỏ (Trạng thái KHÓA)     : GPIO 24 (Chân vật lý 18)
  - LED Xanh (Trạng thái MỞ)     : GPIO 25 (Chân vật lý 22)
  - Nút nhấn khẩn cấp (Pull-up)  : GPIO 17 (Chân vật lý 11 - nối GND: nhấn = MỞ NGAY)
  - Công tắc từ Reed (Pull-up)   : GPIO 27 (Chân vật lý 13 - nối GND: nhấn/LOW = cửa đóng, nhả/HIGH = cửa mở)

Biến môi trường hỗ trợ:
  - SIM=1          : Chạy chế độ giả lập chân GPIO (MockFactory / SimPin) để kiểm thử không cần Pi thật.
  - REED=0         : Tắt kiểm tra công tắc từ nếu chưa lắp phần cứng (mặc định REED=1).
  - WATCHDOG_S=10  : Số giây mất kết nối MQTT tối đa trước khi tự động mở cửa (mặc định 10s).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import signal
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from shoplift_iot.actuators.door_controller import DoorController, DoorGPIOAdapter  # noqa: E402


class RPiDoorController(DoorController):
    """Bộ điều khiển cửa Raspberry Pi tích hợp đầy đủ GPIO (18, 23, 24, 25, 17, 27), Fail-safe, và MQTT."""

    def __init__(
        self,
        gpio_pin: int = 18,
        buzzer_pin: int = 23,
        led_red_pin: int = 24,
        led_green_pin: int = 25,
        emergency_btn_pin: int = 17,
        reed_switch_pin: int = 27,
        store_id: str = "store_01",
        mqtt_host: str = "localhost",
        mqtt_port: int = 1883,
        default_ttl_sec: int = 45,
        max_ttl_sec: int = 120,
        sim_mode: bool | None = None,
        reed_enabled: bool | None = None,
        watchdog_sec: float | None = None,
    ) -> None:
        super().__init__(
            store_id=store_id,
            broker_host=mqtt_host,
            broker_port=mqtt_port,
            default_ttl_sec=default_ttl_sec,
            max_ttl_sec=max_ttl_sec,
            sim_mode=sim_mode,
            reed_enabled=reed_enabled,
            watchdog_sec=watchdog_sec,
        )
        self.hw = DoorGPIOAdapter(
            servo_pin=gpio_pin,
            buzzer_pin=buzzer_pin,
            led_red_pin=led_red_pin,
            led_green_pin=led_green_pin,
            emergency_btn_pin=emergency_btn_pin,
            reed_switch_pin=reed_switch_pin,
            sim_mode=sim_mode,
            on_emergency=self._on_emergency_button,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy bộ điều khiển cửa Fail-safe trên Raspberry Pi.")
    parser.add_argument("--pin", type=int, default=18, help="Chân GPIO BCM cho Servo (mặc định: 18).")
    parser.add_argument("--store", type=str, default="store_01", help="Mã cửa hàng store_id (mặc định: store_01).")
    parser.add_argument("--mqtt-host", type=str, default="localhost", help="Địa chỉ MQTT Broker.")
    parser.add_argument("--mqtt-port", type=int, default=1883, help="Cổng MQTT Broker (mặc định: 1883).")
    parser.add_argument("--ttl", type=int, default=45, help="Thời gian khóa tự động mở mặc định (giây).")
    parser.add_argument("--sim", action="store_true", help="Chạy chế độ giả lập GPIO (SIM=1).")
    args = parser.parse_args()

    ctrl = RPiDoorController(
        gpio_pin=args.pin,
        store_id=args.store,
        mqtt_host=args.mqtt_host,
        mqtt_port=args.mqtt_port,
        default_ttl_sec=args.ttl,
        sim_mode=True if args.sim else None,
    )

    running = True

    def _sig_handler(_sig: Any, _frame: Any) -> None:
        nonlocal running
        running = False
        ctrl.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    ctrl.connect()
    try:
        while running:
            ctrl.tick()
            time.sleep(0.2)
    finally:
        ctrl.close()


if __name__ == "__main__":
    main()
