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

## 2. Unity app (do these yourself)

I couldn't check exact Meta menu names and package versions from here. Follow Meta's current Passthrough Camera API docs where they differ from these steps.

1. **Headset:** turn on developer mode in the Meta Horizon phone app and update to the latest Horizon OS. The Passthrough Camera API needs a 2025 or later version.
2. **Project:** start from Meta's Passthrough Camera API Unity samples (on GitHub), which already open the camera and handle the camera permission. Build one sample to the headset unchanged first, to confirm the camera works.
3. **Add the client:**
   - Copy `HandSegClient.cs` and `MaskOverlay.shader` into the project's `Assets` folder.
   - Make a Quad about 1 m in front of the camera rig. Give it a material that uses the `HandSeg/MaskOverlay` shader.
   - Add `HandSegClient` to any object. Set **Server Host** to the PC's address, **Display** to the Quad, and **Source** to the sample's camera texture.
   - The sample creates the camera texture in code, so you'll likely need one line where it does that, such as `client.source = <its texture>;`.
4. **Permissions:** make sure the Android manifest includes `android.permission.INTERNET`. It's usually there by default.
5. **Network:** the headset and PC must be on the same Wi-Fi network. Guest or university networks often block traffic between devices. A phone hotspot works as a fallback.
6. **Build and run.** The server prints `Client connected`. If the `--show` window shows the image upside down, tick **Flip Vertical** on the component.

`HandSegClient` exposes `lastServerMs`, `lastRoundTripMs` and `maskFps`. Show them on a UI text in the headset to get live numbers for the report.

## 3. Results from the local round-trip test

Sequence 8 (800×448, JPEG quality 80), sent from client to server on the same PC:

| Measure | Value |
|---|---|
| Frame size sent | 38 KB |
| Server segmentation | 22.8 ms/frame |
| Round trip | 25.1 ms mean, 27.7 ms 95th percentile |
| Throughput | 33.6 FPS |

Over Wi-Fi, expect the round trip to grow by the network delay plus the time to send each frame. Measure it in the headset and report both numbers.
