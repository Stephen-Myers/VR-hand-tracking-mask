# Quest 3 prototype

The headset sends passthrough camera frames over Wi-Fi to the PC. The PC runs the same `segment()` as `hand_segmentation.py` and sends the hand mask back. The headset then shows the camera image with the mask on a panel in front of you.

```
Quest 3 (Unity app)                         PC (Python)
passthrough camera -> JPEG  --- Wi-Fi --->  stream_server.py -> segment()
panel: camera + green mask  <--- Wi-Fi ---  PNG mask + server time
```

**What this prototype does not do:** the mask is shown on a flat panel, not lined up with your real hands. Lining it up (true occlusion) needs the camera's lens and pose data to project the mask into the scene. That belongs in future work.

## 1. PC server

```powershell
.\.venv\Scripts\python.exe stream_server.py --show
```

- It listens on port 5005 on all network cards. The first time, Windows Firewall asks whether to allow Python. Allow **Private networks** only.
- Find the PC's Wi-Fi address with `ipconfig` (the "IPv4 Address" line). The headset needs that address.
- `--show` opens a window with every frame the server receives, labelled with the kernel used. Use it to check that frames arrive upright.
- The headset picks the kernel (section 4). The server prints a line at each change (`frame 412: kernel -> triangle 13`) and, when the headset disconnects, the frames and ms per frame for each kernel used. `--kernel` / `--kernel-size` only set the kernel the server starts with.

Testing without the headset (already done; results below):

```powershell
.\.venv\Scripts\python.exe stream_client.py clip.mp4 --save roundtrip.mp4
```

`--kernel triangle --kernel-size 21` asks for a kernel the way the headset does, and `--cycle 30` switches to the next shape every 30 frames (to test switching).

**Protocol change:** each frame now carries the kernel shape and size, and each mask comes back with the kernel that made it. An older `HandSegClient.cs` can't talk to this server; copy the new one into Unity.

## 2. Unity app (Meta's CameraViewer sample)

The project is Meta's `Unity-PassthroughCameraApiSamples` (Unity 6000.0.66f2), cloned next to this repo. `HandSegClient.cs`, `KernelMenu.cs` and `MaskOverlay.shader` are copied into its `Assets/HandSeg/` folder. The copies in this repo are the master versions; copy them again after any change.

The build contains only the CameraViewer scene: the sample's start menu and its other samples are unticked in Build Profiles → Scene List, and its "return to start menu" object is removed from CameraViewer. OVRManager requests the camera permission at startup (its "Passthrough Camera Access" permission box), because the sample's own request only fires when a scene is loaded from the start menu.

1. **Build the sample unchanged first.** Open `Assets/PassthroughCameraApiSamples/CameraViewer/CameraViewer.unity`. Build and run it to the Quest (File → Build Profiles → Android → Build And Run), and check that the camera image appears. Don't continue until it does.
2. **Material:** in `Assets/HandSeg`, right-click → Create → Material, name it `MaskOverlay`, and set its Shader to `HandSeg/MaskOverlay`.
3. **Add the client:** in the CameraViewer scene, select the object with `CameraViewerManager` and click Add Component → `HandSegClient`. Then set:
   - **Server Host:** the PC's Wi-Fi IPv4 address (`ipconfig`)
   - **Camera Access:** drag in the same `PassthroughCameraAccess` that `CameraViewerManager` uses
   - **Raw Image:** drag in the same RawImage that `CameraViewerManager` uses
   - **Overlay Material:** the `MaskOverlay` material
   - **Status Text** (optional): any UI Text in the scene. Don't use the sample's debug text, which it overwrites every frame.
4. **Internet permission:** Edit → Project Settings → Player → Android → Other Settings → **Internet Access: Require**.
5. **Network:** the headset and PC must be on the same Wi-Fi network, and that network must allow devices to reach each other. University networks (10.x addresses) often block this. A phone hotspot that both devices join is the reliable fallback; check `ipconfig` again after switching, because the PC's address changes.
6. Start the server with `--show`, then build and run. The server should print `Client connected`. If its window shows the image upside down, tick **Flip Vertical**.

Note: the frame is read back and turned into a JPEG on Unity's main thread, which costs a few milliseconds per sent frame. If the headset stutters, lower **Send Width** or **Jpeg Quality**.

## 4. Menu in the headset

`HandSegClient` adds `KernelMenu` by itself at start (the **Show Kernel Menu** box, on by default), so there's nothing to set up in the scene. The menu appears just below the camera image, tilted up toward you, and moves with it. The sample's panel is fixed to your head, so the menu has to fit in view beside it: a menu to the side was partly out of view. `KernelMenu`'s **Placement**, **Gap** and **Tilt** change this; they can be set on the component while the app runs in the Editor.

**After changing the protocol or `HandSegClient.cs`, restart the server.** A server started before the change reads the new kernel bytes as part of the image and prints `could not decode frame` for every frame.

| Control | Effect |
|---|---|
| Point a Touch controller at the menu | Draws a ray; a yellow dot marks where it hits. The controller whose trigger you pressed last draws the ray |
| Trigger | Select the button under the ray (short buzz) |
| B or Y | Hide or show the menu. Hidden, only its top line stays |

From the top, the menu has:
- **Algorithm buttons:** paper, landmarks, skin, grabcut, mobilesam, in the same order as the server's `--algorithm` list. See `stephens_README.md` for what each does.
- **Ten shape buttons** (same order as `--kernel`).
- **Three size buttons** (7, 13, 21), then two toggles:
  - **mask clean:** the extra cleanup step on the server (keep the hand pieces, fill small holes, smooth the outline). The mask stays green. Off = the kernels' mask as it is.
  - **view:** green tint, or hands only (the camera image where the mask is, black elsewhere).

Blue = chosen. The view is drawn in the headset by the `MaskOverlay` shader, so it switches at once and doesn't involve the server. Mask clean is done on the server, so it changes from the next mask on.

- The top line shows the algorithm, kernel and cleanup the **newest mask** was made with, as reported by the server, plus the view. "(switching)" means the next mask will use the new choice. The right end of the top line has the controls.
- GrabCut and MobileSAM are slower on the PC, so the mask rate in the headset drops while they're selected. If the server can't load MobileSAM (no PyTorch or weights), it prints why and keeps the current algorithm.
- The status text, if set, also ends with the algorithm and kernel in use.
- The starting values are **Algorithm**, **Kernel Shape**, **Kernel Size**, **Clean Mask** and **Hands Only** on `HandSegClient`.
- There's no ray with hand tracking. For bare-hand or glove tests, pick the kernel first and then put the controllers down.

## 3. Results from the local round-trip test

Sequence 8 (800×448, JPEG quality 80), sent from client to server on the same PC:

| Measure | Value |
|---|---|
| Frame size sent | 38 KB |
| Server segmentation | 22.8 ms/frame |
| Round trip | 25.1 ms mean, 27.7 ms 95th percentile |
| Throughput | 33.6 FPS |

Over Wi-Fi, expect the round trip to grow by the network delay plus the time to send each frame. Measure it in the headset and report both numbers.
