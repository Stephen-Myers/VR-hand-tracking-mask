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
- `--show` opens a window with every frame the server receives. Use it to check that frames arrive upright.

Testing without the headset (already done; results below):

```powershell
.\.venv\Scripts\python.exe stream_client.py clip.mp4 --save roundtrip.mp4
```

## 2. Unity app (Meta's CameraViewer sample)

The project is Meta's `Unity-PassthroughCameraApiSamples` (Unity 6000.0.66f2), cloned next to this repo. `HandSegClient.cs` and `MaskOverlay.shader` are copied into its `Assets/HandSeg/` folder. The copies in this repo are the master versions; copy them again after any change.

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

## 3. Results from the local round-trip test

Sequence 8 (800×448, JPEG quality 80), sent from client to server on the same PC:

| Measure | Value |
|---|---|
| Frame size sent | 38 KB |
| Server segmentation | 22.8 ms/frame |
| Round trip | 25.1 ms mean, 27.7 ms 95th percentile |
| Throughput | 33.6 FPS |

Over Wi-Fi, expect the round trip to grow by the network delay plus the time to send each frame. Measure it in the headset and report both numbers.
