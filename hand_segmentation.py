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
    hands_px = []   # per detected hand: (21, 2) float array of landmark pixel positions (x, y)

    # https://google.github.io/mediapipe/solutions/hands.html#output
    if results.multi_hand_landmarks:
        h, w = image.shape[:2]
        # Se almacena uno por cada mano: len(results.multi_hand_landmarks) = 1 o 2
        for hi, (handedness, hand) in enumerate(zip(results.multi_handedness, results.multi_hand_landmarks)):
            mp_drawing.draw_landmarks(
                black_canvas,
                hand,
                hands_connections.HAND_CONNECTIONS,
                mp_drawing_styles.get_custom_hand_connections_style())
            mp_drawing.draw_landmarks(out, hand, hands_connections.HAND_CONNECTIONS, mp_drawing_styles.get_custom_hand_connections_style())
            hands_px.append(np.array([[lm.x * w, lm.y * h] for lm in hand.landmark], np.float32))
    return black_canvas, out, hands_px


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


# ---------------------------------------------------------------------------------------------
# Algorithms. Each one makes a rough 1-channel 0/255 hand mask; segment() then runs the same
# kernel cleanup on every one of them, so the kernel menu applies to all algorithms alike.
# A rough-mask function gets (image, lm, timings), where lm is the landmark stage's result
# (None for algorithms that don't use MediaPipe), and returns the rough mask, or None if it
# found no hand.
# ---------------------------------------------------------------------------------------------

def _rough_paper(image, lm, timings):
    """The paper's method: skin colour model in CIELab (a and b; L is ignored), sampled under the
    landmarks of this frame, OR the skeleton itself."""
    t = time.time()
    lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    timings["cvt"] += time.time() - t

    t = time.time()
    landmark_px = np.where(lm["skeleton"] == 255)
    masked_a = lab_image[:, :, 1][landmark_px]
    masked_b = lab_image[:, :, 2][landmark_px]
    n_samples = 150
    q1a, q3a = np.percentile(np.random.choice(masked_a, n_samples), [25, 75])
    q1b, q3b = np.percentile(np.random.choice(masked_b, n_samples), [25, 75])

    factor_a = 0.025
    factor_b = 0.025
    mask_a = cv2.inRange(lab_image[:, :, 1], int(q1a * (1 - factor_a)), int(q3a * (1 + factor_a)))
    mask_b = cv2.inRange(lab_image[:, :, 2], int(q1b * (1 - factor_b)), int(q3b * (1 + factor_b)))
    mask = (mask_a & mask_b) | lm["skeleton"]
    timings["ranges"] += time.time() - t
    return mask


# MediaPipe's standard 21-point hand connections (the repo's custom set changes the palm lines).
_MP_CONNECTIONS = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
                   (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
                   (17, 18), (18, 19), (19, 20))
_PALM = (0, 1, 5, 9, 13, 17)


def _rough_landmarks(image, lm, timings):
    """MediaPipe only, no colour: per hand, the filled palm (wrist, thumb base and finger bases) plus
    every bone drawn as a thick line. Line width scales with the hand: 0.22 x wrist-to-middle-knuckle
    distance, roughly a finger's width."""
    t = time.time()
    mask = np.zeros(image.shape[:2], np.uint8)
    for pts in lm["hands_px"]:
        p = np.round(pts).astype(np.int32)
        cv2.fillPoly(mask, [p[list(_PALM)]], 255)
        width = max(3, int(0.22 * np.linalg.norm(pts[9] - pts[0])))
        for a, b in _MP_CONNECTIONS:
            cv2.line(mask, tuple(map(int, p[a])), tuple(map(int, p[b])), 255, width, cv2.LINE_8)
        for q in p:
            cv2.circle(mask, tuple(map(int, q)), width // 2, 255, -1)
    mask |= lm["skeleton"]
    timings["ranges"] += time.time() - t
    return mask


def _rough_skin(image, lm, timings):
    """Fixed skin colour thresholds in YCrCb (Chai & Ngan 1999: Cr 133-173, Cb 77-127). No landmarks,
    so no hand zone: it marks skin-coloured pixels anywhere in the frame."""
    t = time.time()
    ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    timings["cvt"] += time.time() - t
    t = time.time()
    mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
    timings["ranges"] += time.time() - t
    return mask if mask.any() else None


def _rough_grabcut(image, lm, timings):
    """OpenCV GrabCut started from the landmarks: skeleton = sure hand, hand zone = probably hand,
    everything else = sure background. Runs on the zone's bounding box (plus a margin) only."""
    t = time.time()
    zone = lm["zone"]
    ys, xs = np.nonzero(zone)
    h, w = zone.shape
    m = 16
    y0, y1 = max(0, ys.min() - m), min(h, ys.max() + 1 + m)
    x0, x1 = max(0, xs.min() - m), min(w, xs.max() + 1 + m)
    gc = np.full((y1 - y0, x1 - x0), cv2.GC_BGD, np.uint8)
    gc[zone[y0:y1, x0:x1] > 0] = cv2.GC_PR_FGD
    gc[lm["skeleton"][y0:y1, x0:x1] > 0] = cv2.GC_FGD
    mask = np.zeros_like(zone)
    try:
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(np.ascontiguousarray(image[y0:y1, x0:x1]), gc, None, bgd, fgd, GRABCUT_ITERS,
                    cv2.GC_INIT_WITH_MASK)
        mask[y0:y1, x0:x1] = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    except cv2.error:
        # Too few background or hand pixels to fit the colour models (e.g. the zone fills the frame)
        mask = zone.copy()
    timings["ranges"] += time.time() - t
    return mask


GRABCUT_ITERS = 2

# MobileSAM (a small Segment Anything model). Needs PyTorch, timm and the mobile_sam package, plus the
# weights in models/mobile_sam.pt (see stephens_README.md). Loaded on first use, so the other
# algorithms don't need PyTorch.
MOBILESAM_WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "mobile_sam.pt")
_sam_predictor = None


def _load_mobilesam():
    global _sam_predictor
    if _sam_predictor is None:
        import torch
        from mobile_sam import SamPredictor, sam_model_registry
        if not os.path.exists(MOBILESAM_WEIGHTS):
            raise FileNotFoundError(f"MobileSAM weights not found at {MOBILESAM_WEIGHTS}")
        model = sam_model_registry["vit_t"](checkpoint=None)
        # weights_only: load tensors only, never run code stored in the file
        model.load_state_dict(torch.load(MOBILESAM_WEIGHTS, map_location="cpu", weights_only=True))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device).eval()
        predictor = SamPredictor(model)
        # Warm up (CUDA start-up, first-call allocations) so the first real frame is timed fairly
        dummy = np.zeros((448, 800, 3), np.uint8)
        predictor.set_image(dummy)
        predictor.predict(point_coords=np.array([[400.0, 224.0]]), point_labels=np.array([1]), multimask_output=False)
        _sam_predictor = predictor
        print(f"MobileSAM loaded on {device}", flush=True)
    return _sam_predictor


def _rough_mobilesam(image, lm, timings):
    """MobileSAM prompted with the landmarks: per hand, its 21 landmarks as "this is the object"
    points plus a box around them (15% margin). The image encoder runs once per frame."""
    predictor = _load_mobilesam()
    t = time.time()
    predictor.set_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    h, w = image.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    for pts in lm["hands_px"]:
        (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
        mx, my = 0.15 * (x1 - x0), 0.15 * (y1 - y0)
        box = np.array([max(0, x0 - mx), max(0, y0 - my), min(w - 1, x1 + mx), min(h - 1, y1 + my)])
        masks, _, _ = predictor.predict(point_coords=pts, point_labels=np.ones(len(pts)), box=box,
                                        multimask_output=False)
        mask[masks[0]] = 255
    timings["ranges"] += time.time() - t
    return mask

# name -> (rough-mask function, uses MediaPipe). The ORDER matters, as for KERNEL_SHAPES: the menus
# number the algorithms in this order and the Quest client sends that number. Add new ones at the end.
ALGORITHMS = {
    "paper": (_rough_paper, True),
    "landmarks": (_rough_landmarks, True),
    "skin": (_rough_skin, False),
    "grabcut": (_rough_grabcut, True),
    "mobilesam": (_rough_mobilesam, True),
}
algorithm = "paper"   # what set_algorithm() last applied; segment() uses it


def set_algorithm(name):
    global algorithm
    if name not in ALGORITHMS:
        raise ValueError(f"unknown algorithm {name!r}")
    if name == "mobilesam":
        _load_mobilesam()   # fails here, before switching, if PyTorch or the weights are missing
    algorithm = name


# Mask cleanup (the menu's mask toggle): an extra step after the kernels. Off = the kernels' mask as is.
clean = False
CLEAN_HOLE_SHARE = 0.05   # fill holes smaller than this share of the kept mask's area


def set_clean(on):
    global clean
    clean = bool(on)


def clean_mask(mask, lm):
    """Tidy a 1-channel 0/255 mask after the kernel step:
    1. keep only the pieces that touch a hand's skeleton (without landmarks: the two largest pieces),
    2. fill small holes inside them (gaps under CLEAN_HOLE_SHARE of the kept area; a large opening,
       such as the ring of an "OK" sign, or a gap open to the frame edge, stays open),
    3. smooth the outline with a median filter (removes jagged edges without growing the mask).
    Works on the box around the mask plus a margin, cut from the frame. Everything outside the box
    is background, so this gives the same mask as working on the whole frame, for less work."""
    h, w = mask.shape
    bx, by, bw, bh = cv2.boundingRect(mask)
    if bw == 0:
        return mask
    k = max(3, (w // 120) | 1)        # median size: 7 px for 800-wide frames
    pad = k // 2 + 1
    x0, y0 = max(0, bx - pad), max(0, by - pad)
    x1, y1 = min(w, bx + bw + pad), min(h, by + bh + pad)
    crop = mask[y0:y1, x0:x1]

    n, labels, stats, _ = cv2.connectedComponentsWithStats(crop, connectivity=8)
    if n <= 1:
        return mask
    if lm is not None:
        keep = np.unique(labels[lm["skeleton"][y0:y1, x0:x1] > 0])
        keep = keep[keep > 0]
    else:
        keep = 1 + np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1][:2]
    if keep.size == 0:
        return mask
    is_kept = np.zeros(n, bool)
    is_kept[keep] = True
    kept = np.where(is_kept[labels], 255, 0).astype(np.uint8)

    # Holes: background pieces that don't reach the crop's edge. That edge is either the frame edge
    # or the margin, which is background joined to everything outside the hand.
    hn, hlabels, hstats, _ = cv2.connectedComponentsWithStats(255 - kept, connectivity=4)
    ch, cw = kept.shape
    limit = CLEAN_HOLE_SHARE * np.count_nonzero(kept)
    x, y, hw_, hh_, area = hstats.T
    small = (area < limit) & (x > 0) & (y > 0) & (x + hw_ < cw) & (y + hh_ < ch)
    small[0] = False                  # label 0 is the hand itself
    kept[small[hlabels]] = 255

    kept = cv2.medianBlur(kept, k)
    out = np.zeros_like(mask)
    out[y0:y1, x0:x1] = kept
    if lm is not None:
        out &= lm["zone"]
    return out


def segment(image, timings=None):
    """
    Run the current algorithm (set_algorithm) and the kernel cleanup (set_kernels) on one BGR image.
    :param timings: optional dict; per-stage seconds are added to keys "mp", "cvt", "ranges", "morp"
    ("ranges" is the algorithm's rough-mask step).
    :return: (mask, mask_s2, out, ok) where mask is a 3-channel 0/255 hand mask, mask_s2 the 1-channel
    hand zone (the whole frame for algorithms without landmarks), out the image with landmarks drawn,
    and ok False when no hand was found.
    """
    if timings is None:
        timings = {}
    for k in ("mp", "cvt", "ranges", "morp"):
        timings.setdefault(k, 0.0)
    rough_fn, uses_landmarks = ALGORITHMS[algorithm]

    if uses_landmarks:
        # Stage 1: Get landmark mask from Mediapipe
        t = time.time()
        skeleton, out, hands_px = extract_hands(image)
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
        if not hands_px or not skeleton_binary.any():
            return np.zeros_like(image), mask_s2, out, False
        lm = {"skeleton": skeleton_binary, "zone": mask_s2, "hands_px": hands_px}
    else:
        out = image.copy()
        mask_s2 = np.full(image.shape[:2], 255, np.uint8)
        lm = None

    # Stage 3: the algorithm's rough hand mask
    mask = rough_fn(image, lm, timings)
    if mask is None:
        return np.zeros_like(image), mask_s2, out, False

    # Stage 4: clean up edges (same kernels for every algorithm) and keep only the hand zone
    t = time.time()
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_closing, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_closing, iterations=1)
    mask = cv2.dilate(mask, kernel_dilation2, iterations=1)
    if uses_landmarks:
        mask &= mask_s2
    if clean:   # Stage 5 (mask toggle): extra cleanup
        mask = clean_mask(mask, lm)
    mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    timings["morp"] += time.time() - t
    return mask, mask_s2, out, True


def overlay(image, mask, rgba=(0, 255, 0, 100)):
    # draw_mask converts the colour list in place, so pass a fresh copy each call
    return draw_mask(image, mask, draw_zero=False, alpha=0.5, colors_dict={"255": list(rgba)})


def show_mask(image, mask, view="overlay"):
    """The two mask views: "overlay" tints the hand green; "hands" keeps only the hand pixels and
    blacks out everything else (the original repo's "masked" window)."""
    return image & mask if view == "hands" else overlay(image, mask)


# Desktop menu (live mode with a window), in the same order as the headset's: algorithm, kernel
# shape and size, mask cleanup, view. Keys 1-9 and 0 pick the shapes in KERNEL_SHAPES order.
SHAPE_KEYS = "1234567890"
VIEWS = ("overlay", "hands")
MENU_HELP = "a algorithm  1-0 shape  [ ] size  m mask clean  v view  h hide  q quit"


def menu_key(key):
    """Apply one key press from the live window.
    :return: "quit", "toggle" (show/hide the menu), "view" (switch overlay / hands only),
    "clean" (mask cleanup switched), "changed" (algorithm or kernels changed) or None."""
    if key in (ord("q"), 27):
        return "quit"
    if key == ord("h"):
        return "toggle"
    if key == ord("v"):
        return "view"
    if key == ord("m"):
        set_clean(not clean)
        return "clean"
    if key == ord("a"):     # next algorithm, wrapping round; skips one that can't load (e.g. no PyTorch)
        names = list(ALGORITHMS)
        i = names.index(algorithm)
        for step in range(1, len(names)):
            name = names[(i + step) % len(names)]
            try:
                set_algorithm(name)
                return "changed"
            except Exception as e:
                print(f"skipping {name}: {type(e).__name__}: {e}")
        return None
    shape, size = kernel_shape, kernel_size
    if key in map(ord, SHAPE_KEYS):
        i = SHAPE_KEYS.index(chr(key))
        if i < len(KERNEL_SHAPES):
            shape = list(KERNEL_SHAPES)[i]
    elif key == ord("["):   # next smaller preset (works from any odd size given with --kernel-size)
        size = max([s for s in KERNEL_SIZES if s < size], default=size)
    elif key == ord("]"):   # next larger preset
        size = min([s for s in KERNEL_SIZES if s > size], default=size)
    if (shape, size) == (kernel_shape, kernel_size):
        return None
    set_kernels(shape, size)
    return "changed"


def _text(img, text, org, scale=0.5, color=(255, 255, 255), thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_menu(img, fps, show_menu=True, hint=True, view="overlay"):
    """Draw the FPS line and, when show_menu, the menu: algorithms, kernel shapes (with a picture of
    the current kernel), sizes, mask cleanup and the view. With the menu hidden one line still names
    the algorithm, kernel, cleanup and view, so recordings say what was used; hint adds how to bring
    the menu back (off for headless runs, which have no menu)."""
    _text(img, f"seg {fps:5.1f} FPS", (10, 30), 0.8, thick=2)
    if not show_menu:
        _text(img, f"{algorithm} | kernel {kernel_shape} {kernel_size} | clean {'on' if clean else 'off'} | {view}"
              + ("   (h: menu)" if hint else ""),
              (10, 55))
        return img
    line_h, x0, y0 = 16, 10, 48
    algos, shapes = list(ALGORITHMS), list(KERNEL_SHAPES)
    n_lines = 1 + len(algos) + len(shapes) + 4          # heading, algorithms, shapes, size, clean, view, help
    pic = draw_kernel(kernel_closing, max(2, 63 // max(kernel_closing.shape)), fg=(0, 255, 0), bg=(30, 30, 30))
    shapes_y = y0 + (1 + len(algos)) * line_h          # top of the shape list
    box_w = max(130 + pic.shape[1] + 10, 395)           # 395 fits the help line
    box_h = n_lines * line_h + 10
    if y0 + box_h <= img.shape[0] and x0 + box_w <= img.shape[1]:
        region = img[y0:y0 + box_h, x0:x0 + box_w]
        region[:] = (region * 0.45).astype(np.uint8)                 # darken behind the text
        py, px = shapes_y + 6, x0 + 130
        if py + pic.shape[0] <= img.shape[0]:
            img[py:py + pic.shape[0], px:px + pic.shape[1]] = pic
    _text(img, "algorithm (a):", (x0 + 4, y0 + line_h), 0.45, (200, 200, 200))
    for i, name in enumerate(algos):
        current = name == algorithm
        _text(img, f"{'>' if current else ' '} {name}", (x0 + 4, y0 + (i + 2) * line_h), 0.45,
              color=(0, 255, 255) if current else (220, 220, 220))
    for i, name in enumerate(shapes):
        current = name == kernel_shape
        _text(img, f"{'>' if current else ' '}{SHAPE_KEYS[i]} {name}", (x0 + 4, shapes_y + (i + 1) * line_h), 0.45,
              color=(0, 255, 255) if current else (220, 220, 220))
    y = shapes_y + (len(shapes) + 1) * line_h
    sizes = "  ".join(f"[{s}]" if s == kernel_size else str(s) for s in KERNEL_SIZES)
    if kernel_size not in KERNEL_SIZES:
        sizes += f"  ({kernel_size})"
    _text(img, f"size {sizes}", (x0 + 4, y), 0.45)
    _text(img, "mask clean  " + ("off  [on]" if clean else "[off]  on") + "  (m)", (x0 + 4, y + line_h), 0.45,
          color=(0, 255, 255) if clean else (255, 255, 255))
    _text(img, "view  " + "  ".join(f"[{v}]" if v == view else v for v in VIEWS) + "  (v)",
          (x0 + 4, y + 2 * line_h), 0.45)
    _text(img, MENU_HELP, (x0 + 4, y + 3 * line_h), 0.4, (200, 200, 200))
    return img


def run_stream(source, headless=False, save_path=None, width=None, view="overlay"):
    """Live mode: source is a camera index (int) or a video file path.
    With a window, keys change the algorithm, kernel and mask view while it runs (see MENU_HELP)."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {source!r}")
    is_file = isinstance(source, str)
    writer = None

    n_frames = 0
    n_no_hand = 0
    seg_time = 0.0
    per_kernel = {}           # (algorithm, shape, size, clean) -> [frames, frames with no hand, segmentation seconds]
    t_start = time.time()
    seg_fps_avg = None
    show_menu = not headless  # headless runs can't change the kernel; they only get the one-line label
    if not headless:
        print(f"Keys in the video window: {MENU_HELP}")
    print(f"frame 0: {algorithm}, kernel {kernel_shape} {kernel_size}, clean {'on' if clean else 'off'}, view {view}")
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
            stats = per_kernel.setdefault((algorithm, kernel_shape, kernel_size, clean), [0, 0, 0.0])
            stats[0] += 1
            stats[1] += not found
            stats[2] += dt

            # Smoothed on-screen FPS of the segmentation step
            fps_now = 1.0 / dt if dt > 0 else 0.0
            seg_fps_avg = fps_now if seg_fps_avg is None else 0.9 * seg_fps_avg + 0.1 * fps_now

            shown = draw_menu(show_mask(frame, mask, view), seg_fps_avg, show_menu, hint=not headless, view=view)
            if save_path:
                if writer is None:
                    fps_out = cap.get(cv2.CAP_PROP_FPS) or 30
                    writer = cv2.VideoWriter(save_path, cv2.VideoWriter_fourcc(*"mp4v"), fps_out, shown.shape[1::-1])
                writer.write(shown)
            if not headless:
                cv2.imshow("Hand segmentation", shown)
                action = menu_key(cv2.waitKey(1) & 0xFF)
                if action == "quit":
                    break
                if action == "toggle":
                    show_menu = not show_menu
                if action == "view":
                    view = VIEWS[(VIEWS.index(view) + 1) % len(VIEWS)]
                    print(f"frame {n_frames}: view -> {view}")
                if action == "clean":
                    print(f"frame {n_frames}: mask clean -> {'on' if clean else 'off'}")
                    seg_fps_avg = None
                if action == "changed":
                    print(f"frame {n_frames}: -> {algorithm}, kernel {kernel_shape} {kernel_size}")
                    seg_fps_avg = None   # restart the smoothed FPS for the new kernel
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
        print("Per algorithm and kernel (in the order first used):")
        print(f"  {'algorithm':10s} {'shape':9s} {'size':>4s} {'clean':>5s} {'frames':>6s} {'no hand':>8s} {'ms/frame':>8s}")
        for (algo, shape, size, cl), (n, miss, t) in per_kernel.items():
            print(f"  {algo:10s} {shape:9s} {size:4d} {'on' if cl else 'off':>5s} {n:6d} {miss / n:8.1%} {t / n * 1000:8.1f}")


def _iou(gt, mask):
    """IoU of two 0/255 masks (first channel); 0 when both are empty, like jaccard_score(zero_division=0)."""
    a, b = gt[:, :, 0] > 0, mask[:, :, 0] > 0
    union = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / union if union else 0.0


def run_dataset(seqs, iters, show):
    ious = []
    full_ious = []        # frames with a mask, scored against the full ground truth
    all_full_ious = []    # every frame against the full ground truth; a frame with no mask scores 0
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

            full_js = _iou(ground_truth, mask) if ok else 0.0
            all_full_ious.append(full_js)
            ground_truth = ground_truth & cv2.cvtColor(mask_s2, cv2.COLOR_GRAY2BGR)
            if ok:
                js = jaccard_score(ground_truth.flatten(), mask.flatten(), pos_label=255, zero_division=0)
                ious.append(js)
                full_ious.append(full_js)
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
        print(f"Full ground truth IoU: mean {np.mean(full_ious):.4f} over the same frames")
    if all_full_ious:
        print(f"Full ground truth IoU, all frames (no mask = 0): mean {np.mean(all_full_ious):.4f}; "
              f"mask in {len(ious)} of {len(all_full_ious)} frames ({len(ious) / len(all_full_ious):.1%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hand segmentation on Ego2Hands eval sequences or a live camera.")
    parser.add_argument("--video", help="Run live mode on a video file instead of the dataset.")
    parser.add_argument("--headless", action="store_true", help="Live mode: no window (for batch runs).")
    parser.add_argument("--save", help="Live mode: write the overlay video to this .mp4 path.")
    parser.add_argument("--width", type=int, help="Live mode: scale frames to this width first (Ego2Hands is 800).")
    parser.add_argument("--view", choices=VIEWS, default="overlay",
                        help="Live mode: starting mask view, green overlay or hands only (key v switches).")
    parser.add_argument("--algorithm", choices=list(ALGORITHMS), default="paper",
                        help="How the rough hand mask is made before the kernel cleanup (default: the paper's).")
    parser.add_argument("--kernel", choices=list(KERNEL_SHAPES), default="rect", help="Shape of the edge-cleanup kernels.")
    parser.add_argument("--kernel-size", type=kernel_size_arg, default=DEFAULT_KERNEL_SIZE,
                        help="Size of the close/open kernel (odd, default 13); the final dilation scales with it.")
    parser.add_argument("--clean", action="store_true",
                        help="Extra mask cleanup after the kernels (keep the hand pieces, fill holes, smooth).")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for the colour sampling (repeatable runs).")
    parser.add_argument("--camera", type=int, nargs="?", const=0, default=None,
                        help="Run live on a camera (default index 0) instead of the dataset.")
    parser.add_argument("--show", action="store_true", help="Dataset mode: show windows and wait for a key on each frame.")
    parser.add_argument("--iters", type=int, default=1, help="Dataset mode: times to process each frame (timing only).")
    parser.add_argument("--seqs", type=int, nargs="+", default=[8], help="Dataset mode: Ego2Hands eval sequence numbers.")
    args = parser.parse_args()
    np.random.seed(args.seed)
    set_kernels(args.kernel, args.kernel_size)
    set_algorithm(args.algorithm)
    set_clean(args.clean)

    # Mediapipe settings
    mp_hands = mp.solutions.hands
    import custom_drawing
    mp_drawing = custom_drawing
    mp_drawing_styles = custom_drawing

    with mp_hands.Hands(min_detection_confidence=0.6, min_tracking_confidence=0.6, max_num_hands=2, static_image_mode=False) as hands:
        if args.video is not None:
            run_stream(args.video, args.headless, args.save, args.width, args.view)
        elif args.camera is not None:
            run_stream(args.camera, args.headless, args.save, args.width, args.view)
        else:
            run_dataset(args.seqs, args.iters, args.show)
