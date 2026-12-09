"""
PC-side server for the Quest prototype.

The headset sends camera frames over TCP; this server runs segment() on each one and sends the
hand mask back. One client at a time; frames are processed in the order they arrive.

Protocol (all integers little-endian, so C#'s BinaryReader/BinaryWriter read them directly):
  client -> server:  uint32 length, then `length` bytes of a JPEG or PNG image
  server -> client:  uint32 length, then `length` bytes of a PNG mask
                     (1 channel, same width/height as the frame, 255 = hand, 0 = background)
                     followed by float32 segmentation time in milliseconds
A length of 0 from the client closes the connection.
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


def serve_client(conn, show):
    n_frames = 0
    seg_total = 0.0
    t_first = t_last = None
    while True:
        (length,) = struct.unpack("<I", recv_exact(conn, 4))
        if length == 0:
            break
        if length > MAX_FRAME_BYTES:
            raise ValueError(f"frame of {length} bytes is too large")
        data = recv_exact(conn, length)
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("could not decode frame")

        t0 = time.time()
        mask, _, _, _ = hs.segment(frame)
        seg_ms = (time.time() - t0) * 1000
        n_frames += 1
        seg_total += seg_ms
        t_last = time.time()
        if t_first is None:
            t_first = t_last

        ok, png = cv2.imencode(".png", mask[:, :, 0])
        conn.sendall(struct.pack("<I", len(png)) + png.tobytes() + struct.pack("<f", seg_ms))

        if show:
            cv2.imshow("server: overlay", hs.overlay(frame, mask))
            cv2.waitKey(1)
    active = (t_last - t_first) if n_frames > 1 else 0.0
    return n_frames, seg_total, active


def main():
    parser = argparse.ArgumentParser(description="Hand segmentation server for the Quest prototype.")
    parser.add_argument("--host", default="0.0.0.0", help="Address to listen on (0.0.0.0 = all network cards).")
    parser.add_argument("--port", type=int, default=5005)
    parser.add_argument("--kernel", choices=list(hs.KERNEL_SHAPES), default="rect")
    parser.add_argument("--kernel-size", type=hs.kernel_size_arg, default=hs.DEFAULT_KERNEL_SIZE)
    parser.add_argument("--show", action="store_true", help="Show what the server receives, with the mask.")
    args = parser.parse_args()

    hs.set_kernels(args.kernel, args.kernel_size)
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
                    n = 0
                    try:
                        with conn:
                            n, seg, active = serve_client(conn, args.show)
                    except Exception as e:  # one bad client must not stop the server
                        print(f"Connection ended: {type(e).__name__}: {e}", flush=True)
                    if args.show:
                        cv2.destroyAllWindows()
                        cv2.waitKey(1)
                    if n:
                        fps = f", {(n - 1) / active:.1f} frames/s received" if active > 0 else ""
                        print(f"Client done: {n} frames, segmentation {seg / n:.1f} ms/frame{fps}", flush=True)
                    print("Waiting for the next connection...", flush=True)
            except KeyboardInterrupt:
                print("Server stopped (Ctrl+C).", flush=True)


if __name__ == "__main__":
    main()
