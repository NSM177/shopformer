@echo off
chcp 65001 >nul
title Shopformer - Cầu Nối Camera USB vào Docker
cd /d "%~dp0\.."
echo ===================================================================
echo   SHOPFORMER - TỰ ĐỘNG QUÉT & KẾT NỐI CAMERA VÀO DOCKER
echo   - Ưu tiên: Camera USB cắm ngoài (Index 1, 2)
echo   - Dự phòng: Camera tích hợp của Laptop (Index 0)
echo ===================================================================
echo.
python scripts\stream_usb_cam.py
pause
