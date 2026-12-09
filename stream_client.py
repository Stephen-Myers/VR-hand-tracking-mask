"""
Test client for stream_server.py: plays a video file to the server the way the headset app will,
and reports round-trip time. Use it to check the server before the Unity side exists.

    python stream_client.py clip.mp4 --host 127.0.0.1 --save roundtrip.mp4
    python stream_client.py clip.mp4 --kernel triangle --kernel-size 21
    python stream_client.py clip.mp4 --cycle 30      # step through every shape, 30 frames each
    python stream_client.py clip.mp4 --algorithm grabcut
"""
import argparse
import socket
import struct
import time

import cv2
import numpy as np

from stream_server import ALGORITHM_NAMES, KEEP, SHAPE_NAMES, recv_exact
from hand_segmentation import DEFAULT_KERNEL_SIZE, kernel_size_arg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--quality", type=int, default=80, help="JPEG quality of sent frames.")
    parser.add_argument("--save", help="Write frames with the returned mask overlaid to this .mp4.")
    parser.add_argument("--algorithm", choices=ALGORITHM_NAMES,
                        help="Ask the server for this algorithm (default: keep the server's own).")
    parser.add_argument("--kernel", choices=SHAPE_NAMES,
                        help="Ask the server for this kernel shape (default: keep the server's own).")
    parser.add_argument("--kernel-size", type=kernel_size_arg, default=DEFAULT_KERNEL_SIZE)
    parser.add_argument("--clean", choices=("on", "off"),
                        help="Ask the server to switch the mask cleanup on or off (default: keep the server's own).")
    parser.add_argument("--cycle", type=int, metavar="N",
                        help="Switch to the next kernel shape every N frames (tests switching).")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {args.video}")
    writer = None
    rtts, segs, sizes = [], [], []
    mismatches = 0
    per_kernel = {}   # algorithm, kernel and cleanup the server says it used -> frames

    with socket.create_connection((args.host, args.port)) as s:
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        t_start = time.time()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            algo = ALGORITHM_NAMES.index(args.algorithm) if args.algorithm else KEEP
            clean = {"on": 1, "off": 0}.get(args.clean, KEEP)
            if args.cycle:
                want = (algo, (len(rtts) // args.cycle) % len(SHAPE_NAMES), args.kernel_size, clean)
            elif args.kernel:
                want = (algo, SHAPE_NAMES.index(args.kernel), args.kernel_size, clean)
            else:
                want = (algo, KEEP, 0, clean)
            _, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
            t0 = time.time()
            s.sendall(struct.pack("<IBBBB", len(jpg), *want) + jpg.tobytes())
            (n,) = struct.unpack("<I", recv_exact(s, 4))
            mask = cv2.imdecode(np.frombuffer(recv_exact(s, n), np.uint8), cv2.IMREAD_GRAYSCALE)
            seg_ms, got_algo, got_shape, got_size, got_clean = struct.unpack("<fBBBB", recv_exact(s, 8))
            used = (ALGORITHM_NAMES[got_algo], SHAPE_NAMES[got_shape], got_size, "clean on" if got_clean else "clean off")
            per_kernel[used] = per_kernel.get(used, 0) + 1
            mismatches += (want[0] != KEEP and got_algo != want[0]) or \
                          (want[1] != KEEP and (got_shape, got_size) != want[1:3]) or \
                          (want[3] != KEEP and got_clean != want[3])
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
        print("Server used: " + ", ".join(f"{a} {k} {z} {c} ({n} frames)" for (a, k, z, c), n in per_kernel.items()))
        if mismatches:
            print(f"WARNING: {mismatches} masks came back with a different algorithm or kernel than requested")


if __name__ == "__main__":
    main()
