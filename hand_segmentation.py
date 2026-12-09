import argparse
import mediapipe as mp
import cv2
import time
import os
import tqdm
import numpy as np
import hands_connections
from sklearn.metrics import jaccard_score


def extract_hands(image):
    """
    :return: Tuple of:
    Black image with the skeleton drawn,
    Array with x, y position of all landmarks,
    Message with 21 * 4 + 2 elements where the two first elements can be "L", "R" or -100.
    These two first elements signal the order of the handedness in the following elements. The next
    84 elements are integers signaling the x,y coordinates in screen space (pixels) of each one
    of the 21 landmark points of each hand. For example, if the message is R, L, x1, y1, ...
    it means that the first 42 integers will correspond to the right hand while the last 42 will be
    the positions of the left hand landmarks.
    """
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    results = hands.process(image)

    black_canvas = np.zeros_like(image, dtype=np.uint8)
    out = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    # https://google.github.io/mediapipe/solutions/hands.html#output
    if results.multi_hand_landmarks:
        # Se almacena uno por cada mano: len(results.multi_hand_landmarks) = 1 o 2
        for hi, (handedness, hand) in enumerate(zip(results.multi_handedness, results.multi_hand_landmarks)):
            mp_drawing.draw_landmarks(
                black_canvas,
                hand,
                hands_connections.HAND_CONNECTIONS,
                mp_drawing_styles.get_custom_hand_connections_style())
            mp_drawing.draw_landmarks(out, hand, hands_connections.HAND_CONNECTIONS, mp_drawing_styles.get_custom_hand_connections_style())
    return black_canvas, out


def binaryMaskIOU(mask1, mask2):   # From the question.
    mask1_area = np.count_nonzero(mask1 == 1)
    mask2_area = np.count_nonzero(mask2 == 1)
    intersection = np.count_nonzero(np.logical_and( mask1==1,  mask2==1 ))
    iou = intersection/(mask1_area+mask2_area-intersection)
    return iou


def list_RGB2BGR(a):
    a[0], a[2] = a[2], a[0]
    return a


def draw_mask(image, mask, draw_zero=False, alpha=1.0, colors_dict=None):
    """
    colors_dict overwrites alpha if colors have 4 values and draw zero is a key "0" is in the dict.
    alpha can be overwritten by colors with 4 values.
    Add annotations
    """
    img = image.copy()
    # Case 1: Array of masks

    # Case 2: Image with a different pixel value for each mask
    assert image.shape
    unique_values = np.unique(mask)
    if True:
        # Convert colors to BGR and convert them to np.array
        colors_dict = {k: np.array(list_RGB2BGR(v)) for k, v in colors_dict.items()}
        if "0" in colors_dict:
            draw_zero = True
    for i, color in colors_dict.items():
        if draw_zero or i != 0:
            img_mask = mask[:, :, 0] == int(i)
            i_alpha = alpha
            if len(color) == 4:
                i_alpha = color[-1] / 255
            color = img[img_mask] * (1 - i_alpha) + color[:3] * i_alpha
            img[img_mask] = color
    return img


def _odd(n):
    """Round to the nearest odd number of at least 3, so a kernel has a centre pixel."""
    n = max(3, int(round(n)))
    return n if n % 2 else n + 1


def _cv_shape(morph):
    return lambda k: cv2.getStructuringElement(morph, (k, k))


def _diamond(k):
    r = k // 2
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return (np.abs(x) + np.abs(y) <= r).astype(np.uint8)


def _triangle(k):
    # Apex at the top centre, base along the bottom row. Not symmetric about the centre pixel.
    img = np.zeros((k, k), np.uint8)
    cv2.fillPoly(img, [np.array([[k // 2, 0], [0, k - 1], [k - 1, k - 1]], np.int32)], 1)
    return img


def _ring(k):
    # Ellipse with the middle cut out; the wall is about a quarter of the size thick.
    outer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    t = max(1, k // 4)
    inner = np.zeros_like(outer)
    inner[t:k - t, t:k - t] = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k - 2 * t, k - 2 * t))
    return outer & (1 - inner)


# Shapes for the edge-cleanup kernels. Each builder takes the size k (odd) and returns a 0/1 array.
# The ORDER matters: the desktop and headset menus number the shapes in this order, and the Quest
# client sends that number to stream_server.py. Add new shapes at the end only.
KERNEL_SHAPES = {
    "rect": _cv_shape(cv2.MORPH_RECT),
    "ellipse": _cv_shape(cv2.MORPH_ELLIPSE),
    "cross": _cv_shape(cv2.MORPH_CROSS),
    "diamond": _diamond,
    "triangle": _triangle,
    "ring": _ring,
    "hline": lambda k: np.ones((1, k), np.uint8),
    "vline": lambda k: np.ones((k, 1), np.uint8),
    "wide": lambda k: np.ones((_odd(k / 3), k), np.uint8),
    "tall": lambda k: np.ones((k, _odd(k / 3)), np.uint8),
}
# Size presets for the menus (size of the close/open kernel). 13 is the paper's value.
KERNEL_SIZES = (7, 13, 21)
DEFAULT_KERNEL_SIZE = 13

kernel_shape, kernel_size = None, None  # what set_kernels() last applied


def make_kernels(shape, size=DEFAULT_KERNEL_SIZE):
    """Return (close/open kernel, final dilation kernel) for a shape. The dilation kernel keeps the
    paper's 13:7 ratio to the close/open kernel (13 -> 7, 7 -> 5, 21 -> 11)."""
    if size < 3 or size % 2 == 0:
        raise ValueError(f"kernel size must be odd and at least 3, got {size}")
    build = KERNEL_SHAPES[shape]
    return build(size), build(_odd(size * 7 / 13))


def set_kernels(shape="rect", size=DEFAULT_KERNEL_SIZE):
    """Set the shape and size of the edge-cleanup kernels (closing/opening and final dilation).
    The hand-zone kernels stay rectangular and fixed so the zone, which also clips the ground truth
    during scoring, is the same for every shape and IoU stays comparable (see results.md)."""
    global kernel_dilation, kernel_dilation_mask, kernel_closing, kernel_dilation2, kernel_shape, kernel_size
    kernel_dilation = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 21))
    kernel_dilation_mask = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    kernel_closing, kernel_dilation2 = make_kernels(shape, size)
    kernel_shape, kernel_size = shape, size


def draw_kernel(kernel, cell=8, fg=(255, 255, 255), bg=(40, 40, 40)):
    """Picture of a kernel as a BGR image, one cell x cell square per element, for figures and menus."""
    img = np.where(kernel[:, :, None] > 0, np.array(fg, np.uint8), np.array(bg, np.uint8)).astype(np.uint8)
    return cv2.resize(img, (kernel.shape[1] * cell, kernel.shape[0] * cell), interpolation=cv2.INTER_NEAREST)


def kernel_size_arg(text):
    """argparse type for --kernel-size."""
    try:
        size = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}")
    if size < 3 or size % 2 == 0:
        raise argparse.ArgumentTypeError(f"must be odd and at least 3, got {size}")
    return size


set_kernels("rect")


def segment(image, timings=None):
    """
    Run the full segmentation pipeline on one BGR image.
    :param timings: optional dict; per-stage seconds are added to keys "mp", "cvt", "ranges", "morp".
    :return: (mask, mask_s2, out, ok) where mask is a 3-channel 0/255 hand mask, mask_s2 the 1-channel
    hand zone, out the image with landmarks drawn, and ok False when no hand was found.
    """
    if timings is None:
        timings = {}
    for k in ("mp", "cvt", "ranges", "morp"):
        timings.setdefault(k, 0.0)

    # Stage 1: Get landmark mask from Mediapipe
    t = time.time()
    skeleton, out = extract_hands(image)
    timings["mp"] += time.time() - t

    t = time.time()
    skeleton_gray = cv2.cvtColor(skeleton, cv2.COLOR_BGR2GRAY)
    _, skeleton_binary = cv2.threshold(skeleton_gray, 1, 255, cv2.THRESH_BINARY)
    timings["cvt"] += time.time() - t

    # Stage 2: Get hand zone
    t = time.time()
    skeleton_binary = cv2.dilate(skeleton_binary, kernel_dilation_mask, iterations=1)
    mask_s2 = cv2.dilate(skeleton_binary, kernel_dilation, iterations=2)
    timings["morp"] += time.time() - t

    try:
        # Stage 3: skin colour model in CIELab (a and b channels; L is ignored)
        t = time.time()
        lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        timings["cvt"] += time.time() - t

        t = time.time()
        landmark_px = np.where(skeleton_binary == 255)
        masked_a = lab_image[:, :, 1][landmark_px]
        masked_b = lab_image[:, :, 2][landmark_px]
        n_samples = 150
        q1a, q3a = np.percentile(np.random.choice(masked_a, n_samples), [25, 75])
        q1b, q3b = np.percentile(np.random.choice(masked_b, n_samples), [25, 75])

        factor_a = 0.025
        factor_b = 0.025
        mask_a = cv2.inRange(lab_image[:, :, 1], int(q1a * (1 - factor_a)), int(q3a * (1 + factor_a)))
        mask_b = cv2.inRange(lab_image[:, :, 2], int(q1b * (1 - factor_b)), int(q3b * (1 + factor_b)))
        mask = (mask_a & mask_b) | skeleton_binary
        mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        timings["ranges"] += time.time() - t

        # Stage 4: clean up edges and keep only the hand zone
        t = time.time()
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_closing, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_closing, iterations=1)
        mask = cv2.dilate(mask, kernel_dilation2, iterations=1)
        mask = mask & cv2.cvtColor(mask_s2, cv2.COLOR_GRAY2BGR)
        timings["morp"] += time.time() - t
        return mask, mask_s2, out, True
    except ValueError:
        # No landmark pixels (no hand detected): empty sample array
        return np.zeros_like(image), mask_s2, out, False


def overlay(image, mask, rgba=(0, 255, 0, 100)):
    # draw_mask converts the colour list in place, so pass a fresh copy each call
    return draw_mask(image, mask, draw_zero=False, alpha=0.5, colors_dict={"255": list(rgba)})


def run_stream(source, headless=False, save_path=None, width=None):
    """Live mode: source is a camera index (int) or a video file path."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {source!r}")
    is_file = isinstance(source, str)
    writer = None

    n_frames = 0
    n_no_hand = 0
    seg_time = 0.0
    t_start = time.time()
    seg_fps_avg = None
    if not headless:
        print("Press q or Esc in the video window to stop.")
    try:
        while True:
            ok, frame = cap.read()
            if ok and width and frame.shape[1] != width:
                frame = cv2.resize(frame, (width, round(frame.shape[0] * width / frame.shape[1])), interpolation=cv2.INTER_AREA)
            if not ok:
                if not is_file:
                    print("Camera returned no frame; stopping.")
                break

            t0 = time.time()
            mask, _, _, found = segment(frame)
            dt = time.time() - t0
            seg_time += dt
            n_frames += 1
            n_no_hand += not found

            # Smoothed on-screen FPS of the segmentation step
            fps_now = 1.0 / dt if dt > 0 else 0.0
            seg_fps_avg = fps_now if seg_fps_avg is None else 0.9 * seg_fps_avg + 0.1 * fps_now

            shown = overlay(frame, mask)
            cv2.putText(shown, f"seg {seg_fps_avg:5.1f} FPS", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
            cv2.putText(shown, f"seg {seg_fps_avg:5.1f} FPS", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            if save_path:
                if writer is None:
                    fps_out = cap.get(cv2.CAP_PROP_FPS) or 30
                    writer = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*"mp4v"), fps_out, shown.shape[1::-1])
                writer.write(shown)
            if not headless:
                cv2.imshow("Hand segmentation", shown)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()

    if n_frames:
        total = time.time() - t_start
        print(f"Frames: {n_frames}, no hand found in {n_no_hand} ({n_no_hand / n_frames:.1%})")
        print(f"Segmentation FPS: {n_frames / seg_time:.1f} ({seg_time / n_frames * 1000:.1f} ms/frame)")
        print(f"Overall FPS (incl. reading, overlay and display): {n_frames / total:.1f}")


def run_dataset(seqs, iters, show):
    ious = []
    for dir in [f"Ego2Hands_eval/eval_seq{i}_imgs/" for i in seqs]:
        dir_ious = []
        image_ious = []
        dir_t0 = time.time()
        n_frames = 0
        seg_time = 0.0  # time inside segmentation only (excludes loading, scoring, display)

        print(dir)

        for image_path in tqdm.tqdm([f for f in os.listdir(dir) if len(f) == 9]):
            image_path = dir + image_path
            mask_path = image_path[:-4] + "_seg.png"

            image = cv2.imread(image_path)
            ground_truth = cv2.imread(mask_path)
            _, ground_truth = cv2.threshold(ground_truth, 1, 255, cv2.THRESH_BINARY)

            timings = {}
            t0 = time.time()
            for _ in range(iters):
                mask, mask_s2, out, ok = segment(image, timings)
            end_t = time.time()
            seg_time += end_t - t0
            n_frames += 1

            if show or iters > 1:
                for k in ("mp", "morp", "cvt", "ranges"):
                    print(f"{k} ms: {timings[k] / iters * 1000:.2f}")
                print(f"total ms: {(end_t - t0) / iters * 1000:.2f}")

            ground_truth = ground_truth & cv2.cvtColor(mask_s2, cv2.COLOR_GRAY2BGR)
            if ok:
                js = jaccard_score(ground_truth.flatten(), mask.flatten(), pos_label=255, zero_division=0)
                ious.append(js)
                dir_ious.append(js)
                image_ious.append((image_path, js))

            if show:
                cv2.imshow("MP", out)
                cv2.imshow("Stage 2", mask_s2)
                cv2.imshow("masked", image & mask)
                cv2.imshow("mask a", mask)
                masked_gt = overlay(image, ground_truth, (0, 0, 255, 100))
                cv2.imwrite("test_mask.png", masked_gt)
                cv2.imshow("gt", masked_gt)
                masked_output = overlay(image, mask)
                cv2.imwrite("test.png", masked_output)
                cv2.imwrite("test_mp.png", out)
                cv2.imshow("output", masked_output)
                cv2.waitKey(0)

        if n_frames:
            # Segmentation-only FPS: comparable to the paper's figure
            print(f"Segmentation FPS: {n_frames * iters / seg_time:.1f} ({seg_time / (n_frames * iters) * 1000:.1f} ms/frame)")
        if not show:
            # Wall-clock FPS over the whole run (includes image loading and IoU scoring)
            print(f"Overall FPS: {n_frames * iters / (time.time() - dir_t0):.1f}")
        if dir_ious:
            print(f"Sequence IoU: mean {np.mean(dir_ious):.4f}, std {np.std(dir_ious):.4f}")
            print("Best 5:", sorted(image_ious, key=lambda x: x[1], reverse=True)[:5])
            print("Worst 5:", sorted(image_ious, key=lambda x: x[1])[:5])

    if ious:
        print(f"Overall IoU: mean {np.mean(ious):.4f}, std {np.std(ious):.4f} over {len(ious)} frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hand segmentation on Ego2Hands eval sequences or a live camera.")
    parser.add_argument("--video", help="Run live mode on a video file instead of the dataset.")
    parser.add_argument("--headless", action="store_true", help="Live mode: no window (for batch runs).")
    parser.add_argument("--save", help="Live mode: write the overlay video to this .mp4 path.")
    parser.add_argument("--width", type=int, help="Live mode: scale frames to this width first (Ego2Hands is 800).")
    parser.add_argument("--kernel", choices=list(KERNEL_SHAPES), default="rect", help="Shape of the edge-cleanup kernels.")
    parser.add_argument("--kernel-size", type=kernel_size_arg, default=DEFAULT_KERNEL_SIZE,
                        help="Size of the close/open kernel (odd, default 13); the final dilation scales with it.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for the colour sampling (repeatable runs).")
    parser.add_argument("--camera", type=int, nargs="?", const=0, default=None,
                        help="Run live on a camera (default index 0) instead of the dataset.")
    parser.add_argument("--show", action="store_true", help="Dataset mode: show windows and wait for a key on each frame.")
    parser.add_argument("--iters", type=int, default=1, help="Dataset mode: times to process each frame (timing only).")
    parser.add_argument("--seqs", type=int, nargs="+", default=[8], help="Dataset mode: Ego2Hands eval sequence numbers.")
    args = parser.parse_args()
    np.random.seed(args.seed)
    set_kernels(args.kernel, args.kernel_size)

    # Mediapipe settings
    mp_hands = mp.solutions.hands
    import custom_drawing
    mp_drawing = custom_drawing
    mp_drawing_styles = custom_drawing

    with mp_hands.Hands(min_detection_confidence=0.6, min_tracking_confidence=0.6, max_num_hands=2, static_image_mode=False) as hands:
        if args.video is not None:
            run_stream(args.video, args.headless, args.save, args.width)
        elif args.camera is not None:
            run_stream(args.camera, args.headless, args.save, args.width)
        else:
            run_dataset(args.seqs, args.iters, args.show)
