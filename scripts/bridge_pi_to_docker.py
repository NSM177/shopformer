#!/usr/bin/env python3
"""Cau noi TCP nhe tren Windows: chuyen tiep cong 8554 sang Raspberry Pi 4
de Docker (WSL2) doc duoc luong Pi qua http://host.docker.internal:8554/stream.mjpg
ke ca khi dung hotspot 172.20.10.x (trung dai mang noi bo Docker).
"""
from __future__ import annotations

import argparse
import socket
import threading


def _pipe(src: socket.socket, dst: socket.socket) -> None:
    try:
        while True:
            data = src.recv(65536)
            if not data:
                break
            dst.sendall(data)
    except Exception:
        pass
    finally:
        try:
            src.close()
        except Exception:
            pass
        try:
            dst.close()
        except Exception:
            pass


def main() -> None:
    ap = argparse.ArgumentParser(description="Bridge Pi 4 MJPEG stream vao Docker qua host.docker.internal:8554")
    ap.add_argument("--pi-ip", default="172.20.10.2", help="IP cua Raspberry Pi 4")
    ap.add_argument("--pi-port", type=int, default=8554)
    ap.add_argument("--listen-port", type=int, default=8554)
    args = ap.parse_args()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("0.0.0.0", args.listen_port))
    srv.listen(32)
    print(f"[Bridge] 0.0.0.0:{args.listen_port} -> {args.pi_ip}:{args.pi_port}")
    print(f"[Bridge] Trong Docker / Dashboard dung: http://host.docker.internal:{args.listen_port}/stream.mjpg")

    while True:
        client, _ = srv.accept()
        try:
            upstream = socket.create_connection((args.pi_ip, args.pi_port), timeout=5.0)
        except Exception:
            client.close()
            continue
        threading.Thread(target=_pipe, args=(client, upstream), daemon=True).start()
        threading.Thread(target=_pipe, args=(upstream, client), daemon=True).start()


if __name__ == "__main__":
    main()

