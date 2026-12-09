"""
PC-side server for the Quest prototype.

The headset sends camera frames over TCP; this server runs segment() on each one and sends the
hand mask back. One client at a time; frames are processed in the order they arrive.

Protocol (all integers little-endian, so C#'s BinaryReader/BinaryWriter read them directly):
  client -> server:  uint32 length, uint8 algorithm, uint8 kernel shape, uint8 kernel size,
                     uint8 mask cleanup, then `length` bytes of a JPEG or PNG image
  server -> client:  uint32 length, then `length` bytes of a PNG mask
                     (1 channel, same width/height as the frame, 255 = hand, 0 = background),
                     float32 segmentation time in milliseconds,
                     uint8 algorithm, uint8 kernel shape, uint8 kernel size, uint8 mask cleanup
                     (what made this mask)
A length of 0 from the client closes the connection (nothing follows it).

Algorithm is the index into hand_segmentation.ALGORITHMS (0 = paper, 1 = landmarks, 2 = skin,
3 = grabcut, 4 = mobilesam); kernel shape the index into KERNEL_SHAPES (0 = rect, ... 9 = tall); kernel size the
close/open size (odd, 3-99); mask cleanup 0 = off, 1 = on (hand_segmentation.clean_mask after the
kernels). 255 for the algorithm, the shape or the cleanup means "keep the server's current one" (set
with --algorithm / --kernel / --kernel-size / --clean at start). Unknown values are ignored, and the
returned bytes show what was actually used.
"""
import argparse
import socket
import struct
import time

import cv2
import mediapipe as mp
import numpy as np

import custom_drawing
import hand_segmentation as hs

MAX_FRAME_BYTES = 20 * 1024 * 1024


def recv_exact(conn, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("client closed the connection")
        buf += chunk
    return bytes(buf)


SHAPE_NAMES = list(hs.KERNEL_SHAPES)
ALGORITHM_NAMES = list(hs.ALGORITHMS)
KEEP_KERNEL = KEEP = 255


def apply_algorithm(algo_id, n_frames):
    """Switch algorithms if the client asked for a valid, different one."""
    if algo_id == KEEP:
        return
    if algo_id >= len(ALGORITHM_NAMES):
        print(f"frame {n_frames}: ignored unknown algorithm {algo_id}", flush=True)
        return
    if ALGORITHM_NAMES[algo_id] != hs.algorithm:
        try:
            hs.set_algorithm(ALGORITHM_NAMES[algo_id])
        except Exception as e:   # e.g. MobileSAM without PyTorch or its weights: keep the current one
            print(f"frame {n_frames}: could not switch to {ALGORITHM_NAMES[algo_id]}: {type(e).__name__}: {e}",
                  flush=True)
            return
        print(f"frame {n_frames}: algorithm -> {hs.algorithm}", flush=True)


def apply_clean(clean_id, n_frames):
    """Switch the mask cleanup on (1) or off (0); 255 keeps it, anything else is ignored."""
    if clean_id in (0, 1) and bool(clean_id) != hs.clean:
        hs.set_clean(clean_id)
        print(f"frame {n_frames}: mask clean -> {'on' if hs.clean else 'off'}", flush=True)


def apply_kernel(shape_id, size, n_frames):
    """Switch kernels if the client asked for a valid, different one. Bad requests keep the current one."""
    if shape_id == KEEP_KERNEL:
        return
    if shape_id >= len(SHAPE_NAMES) or size < 3 or size % 2 == 0:
        print(f"frame {n_frames}: ignored bad kernel request (shape {shape_id}, size {size})", flush=True)
        return
    shape = SHAPE_NAMES[shape_id]
    if (shape, size) != (hs.kernel_shape, hs.kernel_size):
        hs.set_kernels(shape, size)
        print(f"frame {n_frames}: kernel -> {shape} {size}", flush=True)


def serve_client(conn, show):
    n_frames = 0
    seg_total = 0.0
    per_kernel = {}   # (algorithm, shape, size) -> [frames, segmentation ms]
    t_first = t_last = None
    while True:
        (length,) = struct.unpack("<I", recv_exact(conn, 4))
        if length == 0:
            break
        if length > MAX_FRAME_BYTES:
            raise ValueError(f"frame of {length} bytes is too large")
        algo_id, shape_id, size, clean_id = recv_exact(conn, 4)
        apply_algorithm(algo_id, n_frames)
        apply_kernel(shape_id, size, n_frames)
        apply_clean(clean_id, n_frames)
        data = recv_exact(conn, length)
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("could not decode frame. If every frame fails, the headset app and this server "
                             "speak different protocol versions: restart the server and rebuild the app "
                             "with the current quest/HandSegClient.cs")

        t0 = time.time()
        mask, _, _, _ = hs.segment(frame)
        seg_ms = (time.time() - t0) * 1000
        n_frames += 1
        seg_total += seg_ms
        stats = per_kernel.setdefault((hs.algorithm, hs.kernel_shape, hs.kernel_size, hs.clean), [0, 0.0])
        stats[0] += 1
        stats[1] += seg_ms
        t_last = time.time()
        if t_first is None:
            t_first = t_last

        ok, png = cv2.imencode(".png", mask[:, :, 0])
        conn.sendall(struct.pack("<I", len(png)) + png.tobytes()
                     + struct.pack("<fBBBB", seg_ms, ALGORITHM_NAMES.index(hs.algorithm),
                                   SHAPE_NAMES.index(hs.kernel_shape), hs.kernel_size, int(hs.clean)))

        if show:
            shown = hs.overlay(frame, mask)
            hs._text(shown, f"{hs.algorithm} | kernel {hs.kernel_shape} {hs.kernel_size}"
                            f" | clean {'on' if hs.clean else 'off'}", (10, 25), 0.6)
            cv2.imshow("server: overlay", shown)
            cv2.waitKey(1)
    active = (t_last - t_first) if n_frames > 1 else 0.0
    return n_frames, seg_total, active, per_kernel


def main():
    parser = argparse.ArgumentParser(description="Hand segmentation server for the Quest prototype.")
    parser.add_argument("--host", default="0.0.0.0", help="Address to listen on (0.0.0.0 = all network cards).")
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--algorithm", choices=list(hs.ALGORITHMS), default="paper")
    parser.add_argument("--kernel", choices=list(hs.KERNEL_SHAPES), default="rect")
    parser.add_argument("--kernel-size", type=hs.kernel_size_arg, default=hs.DEFAULT_KERNEL_SIZE)
    parser.add_argument("--clean", action="store_true", help="Start with the extra mask cleanup on.")
    parser.add_argument("--show", action="store_true", help="Show what the server receives, with the mask.")
    args = parser.parse_args()

    hs.set_kernels(args.kernel, args.kernel_size)
    hs.set_algorithm(args.algorithm)
    hs.set_clean(args.clean)
    hs.mp_drawing = hs.mp_drawing_styles = custom_drawing

    with mp.solutions.hands.Hands(min_detection_confidence=0.6, min_tracking_confidence=0.6,
                                  max_num_hands=2, static_image_mode=False) as hands:
        hs.hands = hands
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((args.host, args.port))
            srv.listen(1)
            print(f"Listening on {args.host}:{args.port}  (Ctrl+C to stop)", flush=True)
            srv.settimeout(0.1)  # wake up regularly so the window stays responsive and Ctrl+C works
            try:
                while True:
                    try:
                        conn, addr = srv.accept()
                    except socket.timeout:
                        if args.show:
                            cv2.waitKey(1)
                        continue
                    conn.settimeout(None)
                    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    print(f"Client connected: {addr[0]}", flush=True)
                    n, per_kernel = 0, {}
                    try:
                        with conn:
                            n, seg, active, per_kernel = serve_client(conn, args.show)
                    except Exception as e:  # one bad client must not stop the server
                        print(f"Connection ended: {type(e).__name__}: {e}", flush=True)
                    if args.show:
                        cv2.destroyAllWindows()
                        cv2.waitKey(1)
                    if n:
                        fps = f", {(n - 1) / active:.1f} frames/s received" if active > 0 else ""
                        print(f"Client done: {n} frames, segmentation {seg / n:.1f} ms/frame{fps}", flush=True)
                        for (algo, shape, size, cl), (kn, kms) in per_kernel.items():
                            print(f"  {algo:10s} {shape:9s} {size:3d} clean {'on ' if cl else 'off'}: "
                                  f"{kn:5d} frames, {kms / kn:.1f} ms/frame",
                                  flush=True)
                    print("Waiting for the next connection...", flush=True)
            except KeyboardInterrupt:
                print("Server stopped (Ctrl+C).", flush=True)


if __name__ == "__main__":
    main()
