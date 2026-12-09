# Plan: kernel-shape menu on the Quest, more lighting videos, occlusion tests

Notes only. No code has been written for any of this yet.

## Where things stand now

- **Headset app** (`../Unity-PassthroughCameraApiSamples`, Meta's sample): the build includes 6 scenes. `StartScene` (a menu that launches each sample) comes first, then CameraViewer, CameraToWorld, BrightnessEstimation, MultiObjectDetection and ShaderSample. Our `HandSegClient` is only in the CameraViewer scene, so you have to go through Meta's menu to reach it.
- **PC server** (`stream_server.py`): calls `hs.segment()`. The kernel shape is fixed at start-up by `set_kernels()` (default rect), and the client can't change it.
- **Kernel shapes in code** (`hand_segmentation.py`, `KERNEL_SHAPES`): rect, ellipse and cross, all from `cv2.getStructuringElement`. Only the cleanup kernels change (13×13 close/open, 7×7 dilate). The hand-zone kernels (3×3, 21×21) stay square. Keep it that way, because results.md shows that changing the zone makes IoU look better than it is.
- **Protocol**: client sends `uint32 length + JPEG`, server returns `uint32 length + PNG mask + float32 ms`. There's no way to send settings.

## Part 1: strip the app down to the camera viewer

Goal: the app opens straight into the camera viewer, and none of the other Meta samples are left.

1. In Build Profiles → Scene List, untick StartScene, CameraToWorld, BrightnessEstimation, MultiObjectDetection and ShaderSample. Leave CameraViewer as the only scene (index 0).
2. Remove the "back to start scene" behaviour from the CameraViewer scene (`ReturnToStartScene.cs` is on an object there). With StartScene gone it would load a scene that doesn't exist.
3. Leave the sample folders on disk for now; unticking them is enough to keep them out of the build. Delete them later only if the build size matters.
4. Check: build and run, the camera panel appears right away, and the server prints `Client connected`.

Open question: should "remove what's there" also mean dropping Meta's debug text/panel in CameraViewer? I've assumed it stays, because it's harmless.

**Done (project files edited with the Editor closed; not yet built to the headset):**
- `ProjectSettings/EditorBuildSettings.asset`: only CameraViewer is ticked. The other five scenes are still listed but unticked, so they're easy to turn back on.
- `CameraViewer.unity`: removed the `ReturnToStartScene` prefab instance under `LeftHandAnchor`. With StartScene gone, its menu button would only have restarted CameraViewer, and its tooltip on the hand/controller would have shown up in recordings.
- `CameraViewer.unity`: turned on OVRManager's `requestPassthroughCameraAccessPermissionOnStartup`. Reason: Meta's `RequestPermissionsOnce.cs` requests the camera permission when a scene *other than StartScene* is loaded after startup. With CameraViewer as the first scene, that request may never happen on a fresh install, and the panel would say "No permission granted". The headset that already ran the prototype keeps its permission, so the problem would only show after an uninstall or on another headset.
- Not committed: the Unity project is Meta's repo with our earlier changes also uncommitted.

## Part 2: kernel-shape menu in the headset

### 2a. Which shapes and sizes

| Name | How to make it | Notes |
|---|---|---|
| rect, ellipse, cross | `cv2.getStructuringElement` (already there) | Baseline set |
| diamond | numpy, `|x|+|y| <= r` | Symmetric, cheap |
| triangle (up) | `cv2.fillPoly` on a k×k array | **Not symmetric**, see warning below |
| ring / donut | ellipse minus a smaller ellipse | Odd one; closing with a hollow kernel behaves very differently |
| horizontal line / vertical line | `np.ones((1,k))` / `np.ones((k,1))` | Extreme aspect ratio |
| wide / tall rectangles | e.g. 21×5 and 5×21 | The "weird sizes" |
| ~~star / plus-X~~ | ~~cross OR a diagonal cross~~ | Dropped: 10 shapes fit the desktop keys 1–9 and 0 |

The size is a separate setting: small / default / large (for example 7, 13, 21 for the close/open kernel, with the 7×7 dilate scaled to match). Shape and size are independent, so the menu has two rows.

**Warning on asymmetric kernels (triangle, wide/tall offsets):** OpenCV's dilate and erode don't flip the kernel, so a close or open with a non-symmetric kernel can **shift the mask** by a few pixels instead of only smoothing it. In the IoU numbers that looks like "worse accuracy" but it's really misalignment. Keep the anchor at the kernel centre and compare the mask centroid against rect to check for drift. Report it if it happens, because it's a real finding.

### 2b. Python side

- Generalise `set_kernels(shape, size)` so it uses a dict of kernel builders and not just `cv2.MORPH_*` constants. Every mode (`--kernel`, dataset, video, camera, server) then gets the new shapes for free.
- Add the new names to `--kernel` and a `--kernel-size` option, so offline runs can use exactly what the menu uses.
- Save a small picture of each kernel (`figures/kernels.png`) for the report.

**Done:** 10 shapes in `KERNEL_SHAPES` (order fixed for the menus), `make_kernels()`, `set_kernels(shape, size)`, `draw_kernel()` (for the 2e legend too), `--kernel-size` in `hand_segmentation.py` and `stream_server.py`, and `kernel_figure.py`. rect/ellipse/cross at 13 give exactly the old kernels, and the rect baseline still scores 0.8335. Every shape × size was run on sequence 8; results and the triangle drift check are in results.md. Not done: running the shapes over the Quest clips (no ground truth, and MediaPipe's detection doesn't depend on the kernel, so only a visual check would come out of it; easier with the 2e menu).

### 2c. Sending the choice from the headset to the PC

Recommended: add a small header to every frame, so no separate control channel is needed:

```
client -> server: uint8 shape_id, uint8 size_id, uint32 length, JPEG bytes
server -> client: uint32 length, PNG mask, float32 ms, uint8 shape_id_applied
```

- The server calls `set_kernels()` only when the id changes (building a kernel is cheap, but there's no reason to do it every frame).
- Echoing the applied id back lets the headset show which kernel produced the mask it's displaying. Without the echo, the label would be one frame ahead of the mask.
- `stream_client.py` has to send the same header (add a `--kernel` option) so the local round-trip test keeps working.
- Server log: add the kernel name to each line and print ms per frame **per kernel** at the end. You then get the timing comparison from one live session.

### 2d. Unity side

- Menu: a world-space panel next to the camera panel. Meta's `DebugUIBuilder` (in StartScene/Scripts) already makes radio buttons and works with the laser pointer, so reuse it and don't build a new UI. If it drags StartScene dependencies along, a plain Canvas with Toggle groups plus the Meta Interaction SDK ray works too.
- One row of shape buttons, one row of size buttons, and the current kernel shown in the status text ("kernel: triangle 13 | mask 12.8 FPS | …").
- `HandSegClient` gets two public fields, `kernelShape` and `kernelSize`, which the menu sets and `NetworkLoop` writes into the header. Copy the updated `HandSegClient.cs` back into `quest/` (the repo copy is the master).
- Also add a **"hide menu" button or controller shortcut**: the menu shouldn't sit in the recordings or block the hands.
- Input: the menu has to work with both hands and controllers, because Part 4 tests with controllers in hand.

**2c/2d done (not yet tried in the headset):**
- Protocol as above, with `uint32 length` first so `length 0` still closes, and shape 255 meaning "keep the server's kernel" (used by `stream_client.py` when no `--kernel` is given).
- Server: per-kernel summary and change lines.
- Test client: `--kernel`, `--kernel-size`, and `--cycle N` to switch shapes.
- `HandSegClient.cs` sends the kernel together with the frame it belongs to, and keeps the kernel the server reports.
- New `KernelMenu.cs`, added by `HandSegClient` at start (no scene edits needed). It has its own ray test against the panel, so there's no EventSystem setup. It uses Touch controllers only.
- Tested: server and client on this PC, including switching every 30 frames and ignoring bad requests. Both C# files compile with Unity's compiler against the project's assemblies.
- Tested on the Quest 3: the menu sits below the camera image (it was moved there because the panel is fixed to the head, and a menu to the side was partly out of view). Every shape and size switched in the headset and on the server.

### 2e. The same menu on the desktop viewer (decided: build both)

The desktop camera viewer (`--camera` / `--video` in `hand_segmentation.py`, the `run_stream` loop) gets the same menu as the headset, with the same shape and size lists.

- **Both menus read one list.** Put the shape names and sizes in one place in `hand_segmentation.py` (the kernel builder dict from 2b). The server maps the headset's `shape_id` to the same list by index. Then the Unity menu only needs the names in the same order. Note that order in a comment on both sides, because a mismatch would label the wrong kernel.
- **Controls:** keys `1`–`9` and `0` pick a shape, `[` and `]` change the size, `h` hides the on-screen menu text, `q`/Esc quit (as now). An OpenCV trackbar (`cv2.createTrackbar`) is the alternative if you'd rather click than type. It's a slider, not buttons, so keys are clearer.
- **On screen:** a small legend in a corner listing the shapes with the current one highlighted, the current size, and the segmentation FPS already shown. Draw a tiny picture of the current kernel next to it (scale the kernel array up and paste it in), which makes the shape obvious in screenshots and recordings.
- **With `--save`:** the saved video includes the legend, so each stretch of the recording shows which kernel was in use. Also print a line to the terminal on each change (`frame 412: kernel -> triangle 13`) so the switches can be found later.
- **Per-kernel timing:** at the end of a run, print segmentation ms per frame and the no-hand rate for each kernel used, the same as the server will (2c).
- **`--headless`** ignores the menu and uses `--kernel`/`--kernel-size` as now, so offline batch runs don't change.

This is also the fastest way to test every shape on the webcam before building to the Quest, so do it before the Unity work.

**Done:** `menu_key()` and `draw_menu()` in `hand_segmentation.py`, used by `run_stream`. Keys as above (`[`/`]` step through the presets from any odd start size), kernel picture in green next to the list, a one-line label when hidden, change lines in the terminal, and a per-kernel summary at the end. Tested with simulated key presses on a frame of the Quest clip and with a headless run of the whole clip; the dataset baseline still scores 0.8335. Not tested: pressing the keys by hand in a live window (needs you at the webcam).

## Part 3: recording in different lighting

**Key idea: record the raw camera frames once and compare the kernels offline.** If you record each kernel live in separate takes, the hands, motion and light differ between takes, and you can't tell whether a difference came from the kernel. The live menu is for demos and a first look; the numbers should come from re-running one clip with every kernel.

- Add a `--record DIR` option to `stream_server.py` that saves every received frame (the 800 px JPEG) plus the kernel used to a folder or .mp4. Then: `hand_segmentation.py --video raw.mp4 --kernel X` for every shape, the same way results.md was done.
- Lighting conditions (same as before, so the tables line up): dark (about L* 12), normal (about 28), bright (about 36, lamp in view). Maybe add **mixed/backlit** (window behind the hands); bright light was the interesting case last time.
- Trim each clip to the stretches with hands in view this time (results.md listed this as a limit). Write down the start and end times.
- Measure the L* of each clip the same way as before (average over every 10th frame).
- Expected: dark will still give 100% misses (MediaPipe needs visible light), so kernel shape can't matter there. Say that, and don't run kernels on it.

## Part 4: occlusion with controllers and gloves

What to expect, and why it's interesting:

- **The colour model recalibrates every frame from the landmarks.** It takes the a/b colour of the pixels under MediaPipe's skeleton. So with a glove, *if MediaPipe still finds the hand*, the model should learn the glove colour and segment the glove. The real question is whether MediaPipe finds gloved hands, and that depends on the glove.
- **Controllers:** the hand wraps around the controller, so fingers are hidden and the pose is unusual. Expect more misses. Where the hand is found, the mask should have a hole where the controller is (correct, because the controller is in front of the hand). The controllers are black and white, so they shouldn't pass the skin-colour test, but the cleanup dilation may still paint over small gaps between the fingers and the controller. Also, while the controllers are held the Quest switches to controller tracking, which doesn't matter for this pipeline (MediaPipe runs on the PC) but does matter for the "on-headset version using Quest hand tracking" idea in results.md. Note that.

Test matrix (one short clip each, normal light; repeat the most interesting ones in bright light):

| # | Condition | What to look for |
|---|---|---|
| 1 | Bare hands (control) | Same as before |
| 2 | Holding one controller, other hand bare | Detection rate per hand; does the mask cover the controller? |
| 3 | Holding both controllers | Detection rate |
| 4 | Skin-coloured glove (thin/beige) | Should behave like bare hands |
| 5 | Dark glove (black) | MediaPipe detection; does the colour model spill onto dark background? |
| 6 | Bright/odd-coloured glove (blue nitrile, white) | Colour model adapts? |
| 7 | One gloved hand, one bare | Two hands, two colours: the model mixes both hands' samples into one range, so expect one of them to segment badly |
| 8 | Hand partly behind an object (cup, desk edge) | Object occluding the hand |
| 9 | Hands overlapping each other | Self-occlusion, mentioned in the paper's overview |

Case 7 is worth special attention: `segment()` pools the landmark pixels of **both** hands into one colour range. That's a real limitation of the method that the gloves will show clearly.

Metrics: there's no ground truth, so use detection rate (share of frames with a hand), FPS, and screenshots of good and bad frames. Optionally hand-label about 10 frames per condition (any paint program, white = hand) to get a rough IoU. That's enough to say "works / partly / fails" with numbers behind it.

## Part 5: other algorithms, and a "hands only" mask view

Goal: see how different segmentation algorithms react to the same kernel cleanup, and look at the result two ways. Menu order (decided): **algorithm**, then **kernel shapes** (and sizes), then the **mask view toggle**.

**Done (not yet tested on the Quest).**
- Five algorithms: `paper`, `landmarks`, `skin`, `grabcut`, `mobilesam`. MobileSAM runs on the GPU with PyTorch 2.11 + CUDA 12.8; the weights are in `models/`, which git ignores.
- `--algorithm` works in every mode. The desktop menu has `a` (algorithm) and `m` (overlay / hands only), and the live-mode option `--view`.
- Protocol byte added; checked with `stream_client.py` against the server for all algorithms.
- Headset menu: an algorithm row, the shapes, then sizes plus a view toggle. The `MaskOverlay` shader has a `_HandsOnly` mode. Compiled with csc and copied to `Assets/HandSeg/`.
- Results are in results.md under "Algorithms". Main finding: the paper's 13×13 kernel suits the paper's own rough mask. GrabCut and MobileSAM do best with the smallest kernel, because the cleanup only grows their already-tight masks.

### 5a. The algorithms

Every algorithm makes a rough hand mask; then **the same cleanup** runs on it (close/open with the chosen kernel, final dilation). So the kernel menu works for all of them, and the comparison is about how each algorithm's rough mask responds to the kernels.

| # | Name | Rough mask | Uses MediaPipe | Clipped to hand zone | Expected speed |
|---|---|---|---|---|---|
| 1 | `paper` (now) | Adaptive CIELab skin model sampled under the landmarks, OR the skeleton | yes | yes | ~40 FPS |
| 2 | `landmarks` | MediaPipe only: per hand, the filled outline (convex hull) of the 21 landmarks joined to the thickened skeleton. No colour at all | yes | yes | ~45 FPS |
| 3 | `skin` | Fixed skin-colour thresholds in YCrCb (the classic Cr 133–173, Cb 77–127). No landmarks | no | no (nothing to clip to) | 100+ FPS |
| 4 | `grabcut` | OpenCV GrabCut, started from the landmarks: skeleton = sure hand, hand zone = maybe hand, outside = sure background. 2–3 iterations on the zone's bounding box only | yes | yes | likely 5–15 FPS |
| 5 | `mobilesam` (chosen, see 5b) | MobileSAM prompted per hand with its 21 landmarks and a box around them (15% margin) | yes | yes | 20 FPS on the GPU (measured) |

Notes:
- **`landmarks` shows what the paper's colour step adds.** It's the same zone and the same detection, with the colour removed.
- **`skin` shows what the landmarks add.** It will catch skin-coloured background (the wall near the lamp in the bright clip, wood, faces) and works even when MediaPipe misses the hand. It's the only one that can make a mask in frames with no detected hand.
- **`grabcut` is the slow, "careful" classic.** In the headset it'll show at a low mask rate (one frame in flight), which is a finding in itself.
- **Scoring:** results.md showed that cutting the ground truth to the hand zone flatters methods with a smaller zone. `skin` has no zone at all, so report **both** the zone-cut IoU (the paper's measure) and IoU against the full ground truth for every algorithm, plus the share of frames with a mask.

### 5b. Popular segmenter (your question)

The best-known general segmenter now is Meta's **Segment Anything (SAM)**. Its small versions can take points as prompts, so MediaPipe's landmarks can tell it where the hand is.

| Option | What it is | Cost | Fit here |
|---|---|---|---|
| **MobileSAM** or **SAM 2.1 tiny**, prompted with the landmarks | The SAM family; segments "the object under these points" | Needs PyTorch (a large install) and a model download (~40 MB). On a CPU, probably a few frames per second | Best "modern, popular" comparison. Fine for offline runs on recorded clips; too slow to be pleasant live |
| **MediaPipe selfie multiclass segmenter** | Google's small model that labels body skin, face, hair and clothes | Works with the MediaPipe we already have, plus a model file (~16 MB). Fast | Labels skin, not hands, so arms and face come with it. Cheap to add |

Both need a download from outside this project, so I'll ask before fetching anything. My suggestion: MobileSAM for the "popular segmenter" slot. It shows what a large learned model does with the same landmarks, which is the most interesting contrast with the paper. Add the selfie segmenter only if it's wanted as a fast learned baseline.

### 5c. Mask toggle (changed: cleanup off / on, still green)

**Changed after the first build.** The mask toggle is meant to be **cleanup off / on**: off is the kernels' mask as it is, on is a cleaned-up mask, still drawn green. Done:
- `clean_mask()` in `hand_segmentation.py`: keep the pieces touching a hand, fill small holes, median-smooth the outline.
- It runs on the server, so it adds one more byte to the protocol, both ways.
- Desktop key `m`; headset **mask clean** button on the bottom row; option `--clean`.
- On sequence 8 it changes IoU by at most 0.002 and costs about 5 ms per frame (results.md, "Mask cleanup").

The hands-only view below is kept as a separate option: desktop key `v`, headset **view** button.

### Hands-only view (first version of the toggle, kept as an extra)

- **Overlay** (now): the camera image with the mask tinted green.
- **Hands only** (the original repo's `masked` window): camera pixels where the mask is, black everywhere else. It makes misses and spill much easier to see than the tint does.
- This is display only, so it needs no protocol change. On the headset, the `MaskOverlay` shader gets a mode switch. On the desktop it's `image & mask`.

### 5d. Python changes

- Split `segment()` into "rough mask" (one function per algorithm, in an ordered `ALGORITHMS` dict, the same pattern as `KERNEL_SHAPES`) and a shared "cleanup" (the kernel steps, then clip to the zone when the algorithm has one).
- The `paper` path must give exactly the same masks as now (check: IoU 0.8335, seed 0).
- New option `--algorithm`, available in dataset, video, camera and server modes.
- `skin` skips MediaPipe completely, so its FPS is honest.

### 5e. Protocol and menus

- Protocol: add one byte for the algorithm, both ways: `uint32 length, uint8 algorithm, uint8 shape, uint8 size, image`, and the reply echoes all three. 255 = keep the server's current one, as for the shape now.
- **Desktop menu**, in the decided order: an algorithm list at the top (`a` = next algorithm, or `Shift+1`… if that reads better), then the shapes (keys `1`–`0` as now) and sizes (`[` `]`), then the mask view (`m` toggles overlay / hands only). `h` and `q` stay the same.
- **Headset menu**, in the same order: a row of algorithm buttons, the two rows of shapes, then a row with the sizes and a "Mask: overlay / hands only" toggle button. That's one row more than now (about 5 cm taller). Check it still fits in view below the image; if not, make the rows a little shorter.
- The top line becomes e.g. "paper · rect 13 · overlay", showing what the server actually used.

### 5f. How to compare

- Sequence 8, every algorithm × every shape at size 13, plus sizes 7/13/21 for the main shapes. Report zone-cut IoU, full-ground-truth IoU, frames with a mask, and FPS.
- **Kernel sensitivity per algorithm:** the spread of IoU across the kernel shapes. A small spread means the algorithm's rough mask is already clean and the kernel barely matters. A large spread means the kernel is doing real work (expected for `skin` and `landmarks`).
- **Triangle drift per algorithm:** does every algorithm shift the same ~4 px? The cleanup is the same, so it should, unless an algorithm's rough mask is very different.
- Quest clips (no ground truth): side-by-side "hands only" frames per algorithm, the same frame each time.

## Suggested order

1. ~~Part 1 (strip the app).~~ Done.
2. ~~Part 2b and 2e (shapes in Python + desktop menu).~~ Done.
3. ~~Part 2c and 2d (protocol + headset menu).~~ Done, tested on the Quest.
4. ~~**Part 5 (algorithms + mask view).**~~ Done; still to try in the headset (rebuild the APK, restart the server).
5. Add `--record` to the server (raw frames), then record lighting (Part 3) and occlusion (Part 4) clips in the same sessions. Recording raw frames once means every algorithm × kernel can be compared offline on the same footage.
6. Offline runs over every clip × algorithm × kernel, then new sections in results.md: "Algorithms", "Lighting (round 2)", "Occlusion: controllers and gloves".

## Open questions for you

- ~~Is the menu meant to be in the headset, on the desktop viewer, or both?~~ Decided: both (2d and 2e).
- Which gloves do you have? The colours decide which rows of Part 4 are possible.
- ~~Part 5b: MobileSAM, the MediaPipe selfie segmenter, both, or neither?~~ Decided: MobileSAM, with the GPU build of PyTorch.
- Should the menu also let you change the **zone** kernels? I'd advise against it (see results.md), unless the point is to show that effect live.
