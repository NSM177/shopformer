Set WshShell = CreateObject("WScript.Shell")
WshShell.Run "cmd /c cd /d E:\Shopformer && python scripts\stream_usb_cam.py", 0, False
