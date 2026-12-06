"""
Test client for stream_server.py: plays a video file to the server the way the headset app will,
and reports round-trip time. Use it to check the server before the Unity side exists.

    python stream_client.py clip.mp4 --host 127.0.0.1 --save roundtrip.mp4
"""
import argparse
import socket
import struct
import time

import cv2
import numpy as np

from stream_server import recv_exact


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--quality", type=int, default=80, help="JPEG quality of sent frames.")
    parser.add_argument("--save", help="Write frames with the returned mask overlaid to this .mp4.")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {args.video}")
    writer = None
    rtts, segs, sizes = [], [], []

    with socket.create_connection((args.host, args.port)) as s:
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        t_start = time.time()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            _, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
            t0 = time.time()
            s.sendall(struct.pack("<I", len(jpg)) + jpg.tobytes())
            (n,) = struct.unpack("<I", recv_exact(s, 4))
            mask = cv2.imdecode(np.frombuffer(recv_exact(s, n), np.uint8), cv2.IMREAD_GRAYSCALE)
            (seg_ms,) = struct.unpack("<f", recv_exact(s, 4))
            rtts.append((time.time() - t0) * 1000)
            segs.append(seg_ms)
            sizes.append(len(jpg))

            assert mask.shape == frame.shape[:2], (mask.shape, frame.shape)
            if args.save:
                shown = frame.copy()
                hand = mask > 0
                shown[hand] = (shown[hand] * 0.5 + np.array([0, 255, 0]) * 0.5).astype(np.uint8)
                if writer is None:
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"),
                                             cap.get(cv2.CAP_PROP_FPS) or 30, shown.shape[1::-1])
                writer.write(shown)
        s.sendall(struct.pack("<I", 0))
        total = time.time() - t_start

    cap.release()
    if writer is not None:
        writer.release()
    if rtts:
        print(f"Frames: {len(rtts)}, sent {np.mean(sizes) / 1024:.0f} KB/frame on average")
        print(f"Segmentation on server: {np.mean(segs):.1f} ms/frame")
        print(f"Round trip: mean {np.mean(rtts):.1f} ms, 95th percentile {np.percentile(rtts, 95):.1f} ms")
        print(f"Throughput: {len(rtts) / total:.1f} FPS")


if __name__ == "__main__":
    main()
