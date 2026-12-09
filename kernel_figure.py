"""
Draw every edge-cleanup kernel shape at each menu size into one picture (figures/kernels.png).

    python kernel_figure.py [--out figures/kernels.png]

Columns are the shapes in menu order; rows are the close/open sizes, each followed by its smaller
final-dilation kernel. Black = part of the kernel, grey = the rest of its bounding box. All kernels
are drawn on the same pixel scale so their sizes can be compared directly.
"""
import argparse

import cv2
import numpy as np

import hand_segmentation as hs

CELL = 6          # pixels per kernel element
PAD = 12
LABEL_H = 22
FONT = cv2.FONT_HERSHEY_SIMPLEX


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="figures/kernels.png")
    args = parser.parse_args()

    shapes = list(hs.KERNEL_SHAPES)
    box = max(hs.KERNEL_SIZES) * CELL                      # every slot fits the largest kernel
    col_w = box + PAD
    left = 120                                             # room for the row labels
    rows = [(size, which) for size in hs.KERNEL_SIZES for which in ("close/open", "dilate")]
    h = LABEL_H + PAD + len(rows) * (box + PAD)
    w = left + len(shapes) * col_w
    canvas = np.full((h, w, 3), 255, np.uint8)

    for c, name in enumerate(shapes):
        x = left + c * col_w
        cv2.putText(canvas, f"{c + 1} {name}", (x, LABEL_H - 6), FONT, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    for r, (size, which) in enumerate(rows):
        y = LABEL_H + PAD + r * (box + PAD)
        k_close, k_dil = hs.make_kernels(shapes[0], size)
        k_shape = k_close if which == "close/open" else k_dil
        label = f"{size} {which}" if which == "close/open" else f"  -> {k_shape.shape[0]} dilate"
        cv2.putText(canvas, label, (8, y + box // 2), FONT, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        for c, name in enumerate(shapes):
            k = hs.make_kernels(name, size)[0 if which == "close/open" else 1]
            img = hs.draw_kernel(k, CELL, fg=(0, 0, 0), bg=(215, 215, 215))
            x = left + c * col_w
            cv2.rectangle(canvas, (x - 1, y - 1), (x + box, y + box), (200, 200, 200), 1)
            oy, ox = (box - img.shape[0]) // 2, (box - img.shape[1]) // 2   # centred in the slot
            canvas[y + oy:y + oy + img.shape[0], x + ox:x + ox + img.shape[1]] = img

    cv2.imwrite(args.out, canvas)
    print(f"Wrote {args.out} ({w}x{h})")


if __name__ == "__main__":
    main()
