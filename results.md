# Results

All runs: Ego2Hands eval sequence 8 (250 frames, 800×448), Python 3.11, `mediapipe==0.10.21`, CPU only.
IoU is the mean over the 209 frames where MediaPipe found a hand. In the other 41 frames no hand was found, and they aren't scored.
"Segmentation FPS" times only the segmentation steps (MediaPipe through the final mask). It doesn't include image loading, scoring or display.

## Baseline

```powershell
.\.venv\Scripts\python.exe hand_segmentation.py --seed 0
```

| Measure | Value |
|---|---|
| IoU (mean ± std) | 0.834 ± 0.056 |
| Segmentation FPS | 43.6 (22.9 ms per frame) |
| Paper's figures | IoU 0.869 on all of Ego2Hands, about 90 FPS |

Varying the seed changes the mean IoU by about ±0.001 (0.8335–0.8352 over seeds 0–2). A difference smaller than that is noise.

## Edge-cleanup kernel shape

`--kernel` sets the shape of the cleanup kernels (13×13 close/open and 7×7 dilation). The hand-zone kernels (3×3 and 21×21 dilation) stay square, so every shape uses the same zone.

| Shape | IoU seed 0 | IoU seed 1 | IoU seed 2 | Segmentation FPS |
|---|---|---|---|---|
| rect (original) | 0.8335 | 0.8347 | 0.8352 | 43.6 |
| ellipse | 0.8331 | 0.8355 | 0.8352 | 39.4 |
| cross | 0.8340 | 0.8352 | 0.8350 | 43.4 |

**Finding:** the shape of the cleanup kernels makes no difference to accuracy that can be measured. Ellipse is about 10% slower, so the square kernels in the paper are the right choice.

### Watch out: changing the zone kernels makes IoU look better than it is

My first version changed *all* kernels, including the hand zone. That seemed to improve IoU: ellipse 0.850 and cross 0.862, against 0.834 for rect. The gain doesn't hold up.

- Scoring follows the authors' code: the ground truth is cut down to the hand zone before IoU is computed. Ego2Hands labels the forearms and both hands, while the method only tries to segment hands MediaPipe detected.
- Ellipse and cross zone kernels make the zone smaller. That throws away more of the ground truth, so the leftover ground truth is easier to match.
- Scored against the full ground truth, the ranking reverses:

| Zone + cleanup shape | IoU, cut to zone | IoU, full ground truth | Share of ground truth inside zone |
|---|---|---|---|
| rect | 0.834 | 0.470 | 53.7% |
| ellipse | 0.850 | 0.457 | 51.8% |
| cross | 0.862 | 0.447 | 50.4% |

The low IoU against the full ground truth comes mostly from forearms and missed hands:

| Hands MediaPipe found | Frames | Share of ground truth inside zone |
|---|---|---|
| 0 | 39 | 0% |
| 1 | 134 | 45% |
| 2 | 77 | 68% |

Conclusion: the zone-cut IoU (the paper's measure) fits for comparing cleanup steps when the zone is fixed. It isn't valid when the zone itself changes, and it says nothing about missed hands. Report the detection rate alongside it.

## Video mode

```powershell
.\.venv\Scripts\python.exe hand_segmentation.py --video clip.mp4 --headless --save clip_overlay.mp4
```

On sequence 8 made into a 30 FPS clip: 250 frames, no hand found in 16.0%, 44.2 segmentation FPS, 31.7 FPS overall (including video decoding and drawing the overlay).
