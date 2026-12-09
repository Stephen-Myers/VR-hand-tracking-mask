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

### More shapes and sizes

Ten shapes (`--kernel`) at three sizes (`--kernel-size`, the close/open kernel; the final dilation scales with it: 7 → 5, 13 → 7, 21 → 11). The hand zone is unchanged, so the IoU values can be compared. Sequence 8, seed 0; at size 13 also seeds 1 and 2.

![Kernel shapes and sizes](figures/kernels.png)

| Shape | IoU, size 7 | IoU, size 13 (seeds 0 / 1 / 2) | IoU, size 21 | FPS 7 / 13 / 21 |
|---|---|---|---|---|
| rect | 0.826 | **0.8335 / 0.8347 / 0.8352** | 0.810 | 41.0 / 41.8 / 41.7 |
| ellipse | 0.819 | 0.8331 / 0.8355 / 0.8352 | 0.820 | 40.5 / 37.8 / 31.5 |
| cross | 0.815 | 0.8340 / 0.8352 / 0.8350 | **0.833** | 41.7 / 41.3 / 39.6 |
| diamond | 0.815 | 0.8311 / 0.8329 / 0.8326 | 0.826 | 41.2 / 38.0 / 34.0 |
| triangle | 0.808 | **0.7931 / 0.7946 / 0.7944** | **0.766** | 40.8 / 38.0 / 33.7 |
| ring | 0.818 | 0.8341 / 0.8362 / 0.8353 | 0.823 | 41.3 / 38.6 / 34.0 |
| hline | 0.795 | 0.8083 / 0.8100 / 0.8097 | 0.815 | 41.2 / 41.9 / 42.4 |
| vline | 0.798 | 0.8170 / 0.8186 / 0.8177 | 0.823 | 40.9 / 40.7 / 41.0 |
| wide (⅓ height) | 0.814 | 0.8252 / 0.8272 / 0.8265 | 0.825 | 42.4 / 41.8 / 42.4 |
| tall (⅓ width) | 0.815 | 0.8306 / 0.8320 / 0.8315 | 0.827 | 42.7 / 42.1 / 42.8 |

FPS is from the seed-0 runs and varies by about ±1 between runs.

**Findings**
- **Size matters more than shape.** At size 13 (the paper's value), rect, ellipse, cross and ring are within seed noise of each other (about ±0.001). Going down to 7 or up to 21 costs rect 0.01–0.02.
- **Thinner shapes need to be bigger.** Cross, the lines and wide/tall cover fewer pixels, and they all do better at 21 than at 13, the opposite of rect. Cross at 21 (0.833) matches rect at 13; the lines and wide/tall get closer but stay below it (0.815–0.827).
- **Lines are worse than solid shapes.** hline loses about 0.025 at size 13 and vline about 0.016. A one-pixel line only closes gaps along one direction. vline does better than hline, probably because the gaps between fingers mostly run up and down.
- **Speed:** rect, the lines and wide/tall stay at about 42 FPS at every size. OpenCV has a fast path for solid rectangles (lines are thin rectangles). Ellipse, diamond, triangle and ring slow down as they grow: ellipse at 21 is 25% slower (31.5 FPS).
- **Ring** (hollow ellipse) works as well as a solid ellipse at 13. A likely reason: for shapes larger than the kernel, only the kernel's outer edge decides where dilate and erode reach, and that edge is the same for both. Not checked further.

### The triangle shifts the mask

The triangle is the only shape that is clearly worse at every seed (0.794 against 0.834 for rect). It isn't symmetric about its centre pixel. OpenCV's dilate and erode don't mirror the kernel, so closing and opening with an uneven kernel **moves** the mask instead of only smoothing it.

Check: for each of the 209 scored frames, the mask was built with every shape from the same MediaPipe landmarks and the same colour samples. The table gives the mask's centre (centroid) compared with the rect mask's.

| Shape (size 13) | Centre shift x (px) | Centre shift y (px, + = down) | IoU |
|---|---|---|---|
| diamond (symmetric, similar area) | −0.4 | +1.3 | 0.831 |
| triangle (apex up) | −0.5 | **−3.0** | 0.793 |
| triangle upside down (apex down) | +0.3 | **+5.0** | 0.802 |

Every symmetric shape moves the centre down by 1–3 px compared with rect, because it fills less of the mask than a square does. The two triangles sit about 4 px either side of that, in opposite directions. Turning the kernel over reverses the shift, so the unevenness of the kernel causes it, not the triangle's outline. (Upside-down triangle: tested from a scratch script, not added to `--kernel`.)

So the triangle's lower IoU is a mask that sits about 4 px off, not a worse outline. If an uneven kernel is wanted, its anchor would have to be moved to its centroid, or the kernel mirrored for the erode step.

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

## Quest 3 passthrough recording

A 31-second passthrough recording from the Quest 3 (2064×1440, 29 FPS, 907 frames, desk scene, indoor light), run through video mode. There's no ground truth, so these are detection and speed numbers plus a visual check.

```powershell
.\.venv\Scripts\python.exe hand_segmentation.py --video quest_clip.mp4 --headless --width 800 --save quest_overlay.mp4
```

| Input width | No hand found | Segmentation FPS | Overall FPS |
|---|---|---|---|
| 2064 (full) | 18.0% | 19.6 (51.1 ms) | 7.7 |
| 800 (`--width 800`) | 17.8% | 45.5 (22.0 ms) | 25.8 |

![800 px (left) vs full resolution (right)](figures/quest_800_vs_full.jpg)

**Findings**
- **Scale frames down to 800 px wide.** It's 2.3× faster, and it gives *fuller* masks. At full resolution the fixed-size kernels (13×13, 7×7, 21×21) are small compared with the hand, so the mask has gaps and misses the edges. The kernel sizes were tuned for Ego2Hands at 800 px. On the headset, send frames at around 800 px rather than native resolution.
- At 800 px the mask covers both hands and fingers well. It has blocky edges, extends a little onto the wrist, and in some frames spills onto skin-coloured objects next to a hand.
- The Quest draws its own white hand outline into the passthrough recording. The method still finds those hands, and the line sits mostly inside the mask.
- About 18% of frames have no detected hand, about the same as Ego2Hands sequence 8 (16%). I haven't checked which frames these are; hands entering, leaving or cut off at the edge are the likely cause.

## Lighting (Quest 3 recordings)

Three passthrough recordings of the same desk scene, all run with `--width 800`. "Lightness" is the average CIELab L* (0 = black, 100 = white) over every 10th frame.

| Clip | Lightness L* | Frames | No hand found | Segmentation FPS |
|---|---|---|---|---|
| Dark (`nolightoculusvid`) | 12.2 | 578 | **100%** | 67.9 |
| Normal (`sidequest-stream-…`) | 27.9 | 907 | 17.8% | 45.5 |
| Bright (`brightlightoculusvid`) | 36.2 | 573 | 49.6% (about 36% once the first 4 s of menu are removed) | 52.5 |

![Lighting comparison](figures/lighting.jpg)

**Dark.** MediaPipe found no hands in any frame, so the method produces nothing. The colour model never runs, because it needs MediaPipe's landmarks first. Meanwhile **the Quest's own hand tracking still worked**: it draws its grey virtual hand in the same frames. It uses infrared-sensitive tracking cameras that don't need visible light. This is the strongest argument for the on-headset version (option B), which uses Quest hand tracking in place of MediaPipe. The colour step would still struggle at this light level, but the landmark step wouldn't fail.

**Bright.** Look at the raw miss rate per 2-second stretch before drawing conclusions:
- 0–4 s: the recording starts inside the Quest menu (VR, no passthrough), so there are no hands to find.
- 4–17 s, hands in view: hands found in about 76% of frames (38–100% per 2-second stretch). The misses cluster where the hands pass in front of a bright desk lamp.
- 17–20 s: the hands are mostly out of view.

When hands are found, the masks look as good as in normal light. Next to the lamp, the mask spills onto the brightly lit wall, which comes out close to skin colour. Ignoring lightness (L) doesn't prevent this, because glare also shifts the a and b colour channels.

**Speed** rises in the darker clips because MediaPipe finds fewer hands, which leaves less work for the later steps. These FPS figures measure how much work each clip needed, not how fast the method is in each lighting condition.

**Limits:** one clip per condition, no ground truth, and the start and end of each clip (menu, hands out of view) aren't trimmed. The miss rates combine lighting effects with frames that have no hands in them. Trimming the clips to the stretches with hands in view would make the comparison cleaner.

## Live Quest 3 prototype

Live run: the Quest 3 passthrough camera (Meta's CameraViewer sample plus `HandSegClient`) sends frames over university Wi-Fi to `stream_server.py` on the PC, and the mask is shown in the headset. Frames are sent 800 px wide as JPEG, quality 75. Server output for one session, about 82 s:

| Measure | Value |
|---|---|
| Frames processed | 1053 |
| Segmentation on PC | 26.3 ms/frame (about 38 FPS possible) |
| Live mask rate in headset | **12.8 FPS** (about 78 ms per frame) |

**Where the time goes.** The client keeps only one frame in flight, so each mask costs one full cycle of about 78 ms. Segmentation accounts for 26 ms of that. The other ~52 ms is split between the Wi-Fi round trip, JPEG encoding on the headset's main thread, PNG/JPEG decoding, and waiting for the next Unity frame. I haven't measured these parts separately; the client's `lastRoundTripMs` would split network time from headset time.

**Ways to speed it up (not tried):**
- Keep two frames in flight, so the network and the PC overlap.
- Read frames back with `AsyncGPUReadback` and encode them off the main thread.
- Send smaller frames (`Send Width` 640) or lower JPEG quality.
- Use a 5 GHz network or a phone hotspot in place of the university Wi-Fi.

**Limits:**
- The mask is shown on a floating camera panel, not lined up with the user's real hands.
- The connection to the PC adds delay.
- In this setup the headset is only a camera and a display.
- An on-headset version would run the colour model and cleanup steps on the Quest, using Quest hand tracking in place of MediaPipe. That removes the network trip and also works in the dark, where the Quest's tracking kept working (see Lighting).

## Algorithms

`--algorithm` picks how the rough hand mask is made (see `stephens_README.md`). The same kernel cleanup then runs on each, so the kernel results above can be compared across algorithms. Sequence 8, seed 0. Every algorithm except `skin` uses MediaPipe and clips to the same hand zone, so the zone-cut IoU is fair between them (the zone doesn't change). `skin` has no zone, so its three IoU figures are the same.

### At the paper's kernel (rect 13)

| Algorithm | IoU, cut to zone | IoU, full ground truth | Full ground truth, all frames | Frames with a mask | Segmentation FPS |
|---|---|---|---|---|---|
| `paper` | 0.8335 | 0.4703 | 0.3932 | 83.6% | 43.7 |
| `landmarks` | 0.7864 | 0.4422 | 0.3697 | 83.6% | 46.6 |
| `skin` | 0.2533 | 0.2533 | 0.2533 | 100% | ~1100 |
| `grabcut` | 0.8400 | 0.4782 | 0.3998 | 83.6% | 5.8 |
| `mobilesam` | **0.8906** | **0.4991** | **0.4172** | 83.6% | 20.2 (GPU) |

"All frames" counts a frame with no mask as 0. MobileSAM runs on the RTX 4080 SUPER; the others run on the CPU.

![The five algorithms, hands-only view](figures/algorithms.png)

Top row: an Ego2Hands frame where MediaPipe found no hand, so only `skin` shows anything. It marks the arms and also the wood panelling and the table. Bottom row: a Quest 3 frame. `skin` keeps the desk, the blinds and the monitor; GrabCut and `landmarks` leave bits of background between the fingers; MobileSAM has the cleanest edge.

### Kernel sensitivity per algorithm

| Algorithm | rect 3 | rect 7 | rect 13 | rect 21 | Best kernel tried | Spread over shapes at 13 (no triangle) | Triangle vs rect at 13 |
|---|---|---|---|---|---|---|---|
| `paper` | 0.7986 | 0.8256 | **0.8335** | 0.8100 | ring 13: 0.8341 | 0.026 | −0.040 |
| `landmarks` | 0.7638 | 0.7801 | 0.7864 | 0.7858 | cross 21: 0.7914 | 0.020 | −0.052 |
| `skin` | – | 0.2513 | 0.2533 | 0.2518 | wide 21: 0.2543 | 0.007 | +0.001 |
| `grabcut` | **0.8701** | 0.8547 | 0.8400 | 0.8144 | vline 7: 0.8702 | 0.023 | −0.050 |
| `mobilesam` | **0.9309** | 0.9123 | 0.8906 | 0.8522 | vline 3: **0.9365** | 0.031 | −0.044 |

Zone-cut IoU. Sizes 7/13/21 for all ten shapes; size 3 only for rect (and vline for MobileSAM). Size 3 uses a 3×3 dilation as well.

**Findings**
- **Ranking at the paper's kernel:** MobileSAM > GrabCut > paper > landmarks ≫ skin. All four MediaPipe algorithms find a hand in the same 83.6% of frames, so the gap against the full ground truth (about 0.47–0.50) is mostly missed hands and forearms, as before. The differences are inside the zone.
- **The colour step is worth about 0.05.** `landmarks` is the paper's method with the colour removed: 0.786 against 0.834.
- **The landmarks are worth far more.** Fixed skin thresholds with no landmarks score 0.25. `skin` is the only algorithm with a mask in every frame, but most of that mask is skin-coloured background.
- **The best kernel depends on the algorithm.** For `paper` and `landmarks` the kernel does real work: it fills the gaps in a rough mask, and going down to size 3 costs 0.035 and 0.023. For GrabCut and MobileSAM the IoU *falls* steadily as the kernel grows, and is highest at size 3. Their rough masks already follow the hand's edge, so the cleanup (mostly the final dilation, 3 → 5 → 7 → 11 px) only grows the mask past the edge.
- **Thin shapes are the best choice for good masks for the same reason.** For GrabCut and MobileSAM, rect is the worst non-triangle shape at every size and vline the best: a one-pixel line grows the mask least. vline beats hline for every algorithm, as it did for `paper`.
- **The paper's 13×13 suits the paper's own mask.** It is the best size for `paper`, but it costs MobileSAM 0.04 compared with size 3. Comparing algorithms at a single kernel favours the one that kernel was tuned for. The fairer comparison is each at its own best: MobileSAM 0.937, GrabCut 0.870, paper 0.834, landmarks 0.791.
- **Speed:** MobileSAM runs at 20 masks per second on the GPU, about half the paper's rate. GrabCut at 5.8 FPS on the CPU is too slow to be pleasant live. In the headset each runs with one frame in flight, so the mask rate drops to roughly these figures, less the network.

### Does the triangle shift every algorithm?

Same check as "The triangle shifts the mask": for each frame the rough mask is made once and cleaned up with rect, diamond and triangle (size 13), and the mask's centre is compared with the rect mask's.

| Algorithm | Diamond shift y (px) | Triangle shift y (px) | Triangle − diamond |
|---|---|---|---|
| `paper` | +1.3 | −3.0 | −4.3 |
| `landmarks` | +0.2 | −6.3 | −6.6 |
| `grabcut` | +0.4 | −5.0 | −5.3 |
| `mobilesam` | +0.6 | −3.3 | −3.9 |
| `skin` | −2.4 | −2.8 | −0.4 |

x shifts are all under 0.7 px. Every algorithm that uses the hand zone moves up by about 4–7 px with the triangle, so the shift comes from the kernel, not from one algorithm's mask. `skin` hardly moves, probably because its mask covers much of the frame and runs into the frame edges, where a shift can't move it. Not checked further.

### Mask cleanup (the mask toggle)

`--clean` (key `m`, headset **mask clean**) adds one step after the kernels:
1. Keep only the pieces of the mask that touch a hand's skeleton.
2. Fill holes under 5% of the hand's area.
3. Smooth the outline with a 7 px median filter.

The overlay stays green. Sequence 8, seed 0, zone-cut IoU:

| Algorithm and kernel | IoU, clean off | IoU, clean on | Segmentation FPS, off → on |
|---|---|---|---|
| `paper` rect 13 | 0.8335 | 0.8353 | 43.3 → 37.3 |
| `landmarks` rect 13 | 0.7864 | 0.7874 | 46.9 → 39.6 |
| `landmarks` cross 21 | 0.7914 | 0.7922 | 46.1 → 32.6\* |
| `skin` rect 13 | 0.2533 | 0.2521 | ~1050 → ~80\* |
| `grabcut` rect 13 | 0.8400 | 0.8400 | 5.9 → 5.6\* |
| `grabcut` vline 7 | 0.8702 | 0.8700 | 5.8 → 5.5\* |
| `mobilesam` rect 13 | 0.8906 | 0.8904 | 20.1 → 18.2 |
| `mobilesam` vline 3 | 0.9365 | 0.9363 | 20.2 → 17.1\* |

\* Measured before the cleanup was changed to work only on the box around the mask. That change gives exactly the same masks (checked pixel by pixel on all 459 masks for `paper` and `skin`), and it cut the step from 10.8 to 4.7 ms for `paper`. For `skin` it is still about 11 ms, because its mask covers most of the frame.

![Mask cleanup off and on](figures/mask_clean.png)

**Findings**
- **The cleanup is cosmetic on this sequence.** IoU moves by at most 0.002 for any algorithm. The pixels it changes (specks off the hand, small holes, a ragged edge) are a small share of a hand's area.
- **It shows most on the paper method and GrabCut.** In the picture, cleanup removes the stray patches above the fingers and fills the gaps near the fingertips. MobileSAM's mask is already in one clean piece, so there is little left to remove.
- **It doesn't help `skin`.** Keeping the two largest pieces keeps the background when the background pieces are the largest, so `skin` gets slightly worse.
- **Cost:** about 5 ms per frame for the MediaPipe algorithms, so the paper method drops from about 43 to 37 FPS.
