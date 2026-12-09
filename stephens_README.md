# Running hand segmentation

The script reads still frames from Ego2Hands and opens the segmentation in several windows. It uses the old MediaPipe Hands API (`mp.solutions.hands`), which was removed in MediaPipe 0.10.30. Use Python 3.11 and `mediapipe==0.10.21`. The default `python` on this machine is Python 3.14 and cannot run the script.

## 1. Environment

From the project folder in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install mediapipe==0.10.21 opencv-python numpy tqdm scikit-learn matplotlib
```

`py -3.11` is the Windows Python launcher. There is no `python3.11` command on PATH. Use `opencv-python`, not the headless package, because the script opens windows with `cv2.imshow`.

A `.venv` for this machine is already created and is not part of the git repository. After a fresh clone, run the commands above before the run step.

## 2. Ego2Hands images

Download only the evaluation set. The training set is about 90 GB, and this script never uses it.

https://app.box.com/s/gd1uywmyeodpwcyyi3dnyfrb8oybe8nx

Unzipping that download produces four archives, `eval_0.tar` through `eval_3.tar`, not image folders. Sequence 8, the only sequence the script reads, is inside `eval_3.tar`. From the project folder:

```powershell
New-Item -ItemType Directory -Force -Path .\Ego2Hands_eval | Out-Null
tar -xf .\eval\eval_3.tar -C .\Ego2Hands_eval eval_seq8_imgs
```

Frames and masks then sit here:

```text
Ego2Hands_eval\eval_seq8_imgs\00000.png
Ego2Hands_eval\eval_seq8_imgs\00000_seg.png
```

The script keeps only filenames that are exactly 9 characters, such as `00000.png`, and loads the mask by adding `_seg.png`. The archives and the unpacked frames are listed in `.gitignore`. Ego2Hands is for scientific and non-commercial use.

## 3. Run it

From Git Bash, in the project folder:

```bash
cd ~/Homework/CS5680/Project/lightweight-hand-segmentation
./.venv/Scripts/python.exe hand_segmentation.py
```

The `./` is required. Without it, Bash uses `C:\Python314\python.exe` instead of the environment in `.venv`.

The first window is slow because each frame is segmented 100 times before anything is drawn. Press any key to move to the next frame. `Ctrl+C` in the terminal stops the run. Each frame overwrites `test.png`, `test_mp.png`, and `test_mask.png` in the project folder.

## Goals

- Add a live camera mode and measure frames per second against the paper's claim of about 90.
- Show the mask as an occlusion overlay on that video.
- Change the edge-cleanup kernels from rectangles to another shape and compare the results.
- Test the same program in dark, normal, and bright lighting.

## Options

| Option | Effect |
|---|---|
| (none) | Run sequence 8 with no windows and print IoU and FPS |
| `--show` | Show the old debug windows and wait for a key on each frame |
| `--seqs 8 9` | Ego2Hands sequences to run |
| `--iters N` | Process each frame N times (for the per-stage timing printout) |
| `--seed N` | Seed for the colour sampling. Runs with the same seed give the same result |
| `--algorithm paper\|landmarks\|skin\|grabcut\|mobilesam` | How the rough hand mask is made before the kernel cleanup (see below) |
| `--kernel rect\|ellipse\|cross\|diamond\|triangle\|ring\|hline\|vline\|wide\|tall` | Shape of the edge-cleanup kernels |
| `--kernel-size N` | Size of the close/open kernel (odd, default 13). The final dilation scales with it: 7 → 5, 13 → 7, 21 → 11 |
| `--clean` | Extra mask cleanup after the kernels (see "Mask cleanup" below) |
| `--video clip.mp4` | Live overlay on a video file |
| `--camera [index]` | Live overlay from a camera |
| `--headless` | Live mode without a window |
| `--save out.mp4` | Live mode: write the overlay video |
| `--view overlay\|hands` | Live mode: start with the green overlay or the hands-only view |

`stream_server.py` takes the same `--algorithm`, `--kernel`, `--kernel-size` and `--clean` options. They set what it starts with; the headset's menu changes them.

Dataset runs print three IoU figures: the paper's (ground truth cut to the hand zone, frames with a mask only), the same frames against the full ground truth, and the full ground truth over all frames with a missed frame counted as 0.

### Algorithms

Each algorithm makes a rough hand mask. The same kernel cleanup then runs on every one, so the kernel options and menus apply to all of them.

| Name | Rough mask | Uses MediaPipe |
|---|---|---|
| `paper` | The paper's adaptive CIELab skin model, sampled under the landmarks | yes |
| `landmarks` | MediaPipe only: filled palm plus thick lines along the bones, sized from the hand. No colour | yes |
| `skin` | Fixed YCrCb skin thresholds over the whole frame. No landmarks, no hand zone | no |
| `grabcut` | OpenCV GrabCut, started from the landmarks (skeleton = hand, zone = maybe hand) | yes |
| `mobilesam` | MobileSAM (small Segment Anything), prompted with the 21 landmarks and a box around them | yes |

**MobileSAM setup** (once; about 3 GB, mostly PyTorch):

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install timm git+https://github.com/ChaoningZhang/MobileSAM.git
New-Item -ItemType Directory -Force -Path .\models | Out-Null
curl.exe -L -o .\models\mobile_sam.pt https://github.com/ChaoningZhang/MobileSAM/raw/master/weights/mobile_sam.pt
```

The first command is the GPU (CUDA) build; it runs on the RTX 4080 SUPER. Keep NumPy at 1.26.4: MediaPipe 0.10.21 needs NumPy 1.x. `models/` is ignored by git. Without these, every other algorithm still works, and the menus skip MobileSAM with a message.

### Mask cleanup

An optional last step after the kernels, switched with `--clean`, the `m` key or the headset's **mask clean** button. Off gives the kernels' mask as it is. On:
1. Keeps only the pieces of the mask that touch a detected hand's skeleton. `skin` has no landmarks, so it keeps the two largest pieces instead.
2. Fills holes smaller than 5% of the hand's area. A big opening, such as the ring of an "OK" sign, stays open.
3. Smooths the outline with a 7 px median filter, which removes jagged edges without making the mask bigger.

The overlay stays green. It costs a few milliseconds per frame.

### Menu (live mode with a window)

With `--camera` or `--video` (without `--headless`), keys in the video window change these while it runs. The menu lists them in the same order as the headset's: algorithm, kernel shape and size, mask cleanup, view.

| Key | Effect |
|---|---|
| `a` | Next algorithm |
| `1`–`9`, `0` | Shape, in the order listed on screen (rect … tall) |
| `[` / `]` | Next smaller / larger size (7, 13, 21) |
| `m` | Mask cleanup off / on (still the green overlay) |
| `v` | View: green overlay or hands only (hand pixels kept, everything else black) |
| `h` | Hide or show the menu. Hidden, one line still names the algorithm, kernel, cleanup and view |
| `q` or Esc | Stop |

The menu draws a picture of the current kernel. With `--save` the menu is in the saved video, so each stretch shows what was used. The terminal prints a line at each change (`frame 412: -> grabcut, kernel triangle 13`), and at the end the frames, no-hand rate and ms per frame for each algorithm and kernel used. Headless runs use the command-line options and draw only the one-line label.

`kernel_figure.py` draws every shape at each menu size (7, 13, 21) into `figures/kernels.png`.

Results so far are in `results.md`.
