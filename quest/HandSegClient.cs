// Unity client for stream_server.py (Quest 3 prototype).
//
// Written for Meta's Unity-PassthroughCameraApiSamples, CameraViewer scene:
//   - cameraAccess: the scene's PassthroughCameraAccess component (the camera feed)
//   - rawImage:     the scene's RawImage that shows the feed
//   - overlayMaterial: a material using the HandSeg/MaskOverlay shader
// The script sends a downscaled JPEG of the camera image to the PC, receives the hand mask, and
// shows the frame with the mask tinted on top (_MainTex = camera, _MaskTex = mask).
// Alternatively set `source` to any camera Texture and `display` to a Renderer (e.g. a Quad).
//
// Networking runs on a background thread; only one frame is in flight at a time, so a slow
// network lowers the mask rate but never builds up a queue (latency stays bounded).
//
// The algorithm, kernel shape, kernel size and mask cleanup travel with every frame (see stream_server.py).
// KernelMenu, which this script adds at start when showKernelMenu is ticked, lets you change them
// and the mask view (green tint or hands only) with a controller.
//
// Protocol (little-endian): send uint32 length + uint8 algorithm + uint8 kernel shape + uint8 kernel
// size + uint8 mask cleanup (0/1) + JPEG; receive uint32 length + PNG mask + float32 ms + uint8
// algorithm + uint8 shape + uint8 size + uint8 cleanup (what the server actually used).
using System;
using System.IO;
using System.Net.Sockets;
using System.Threading;
using Meta.XR;
using UnityEngine;
using UnityEngine.UI;

public class HandSegClient : MonoBehaviour
{
    [Tooltip("PC's IP address on the same Wi-Fi network (run ipconfig on the PC).")]
    public string serverHost = "192.168.1.100";
    public int serverPort = 5005;

    [Tooltip("The scene's PassthroughCameraAccess component. Its texture is used as the source.")]
    public PassthroughCameraAccess cameraAccess;

    [Tooltip("The scene's RawImage that shows the camera feed; it will show the frame plus mask.")]
    public RawImage rawImage;

    [Tooltip("Material using the HandSeg/MaskOverlay shader (needed for rawImage).")]
    public Material overlayMaterial;

    [Tooltip("Optional text that shows timing in the headset.")]
    public Text statusText;

    [Tooltip("Other option: any camera texture. Filled from cameraAccess when that is set.")]
    public Texture source;

    [Tooltip("Other option: a Renderer (e.g. a Quad) whose material uses the MaskOverlay shader.")]
    public Renderer display;

    [Tooltip("Width frames are scaled to before sending. 800 matches the width the kernels were tuned for (see results.md).")]
    public int sendWidth = 800;

    [Range(10, 100)] public int jpegQuality = 75;

    [Tooltip("Tick if the server's --show window shows the image upside down.")]
    public bool flipVertical = false;

    // Algorithms and kernel shapes in the server's order (hand_segmentation.ALGORITHMS and
    // KERNEL_SHAPES). The lists must match: the index is what goes over the network.
    public static readonly string[] Algorithms = { "paper", "landmarks", "skin", "grabcut", "mobilesam" };
    public static readonly string[] KernelShapes =
        { "rect", "ellipse", "cross", "diamond", "triangle", "ring", "hline", "vline", "wide", "tall" };
    public static readonly int[] KernelSizes = { 7, 13, 21 };

    [Header("Algorithm, kernel and view (changed by the menu while running)")]
    [Tooltip("Index into Algorithms: 0 paper, 1 landmarks only, 2 fixed skin colour, 3 GrabCut, 4 MobileSAM.")]
    public int algorithm = 0;
    [Tooltip("Index into KernelShapes: 0 rect, 1 ellipse, 2 cross, 3 diamond, 4 triangle, 5 ring, 6 hline, 7 vline, 8 wide, 9 tall.")]
    [Range(0, 9)] public int kernelShape = 0;
    [Tooltip("Size of the close/open kernel. The menu offers 7, 13 and 21; the server ignores even sizes.")]
    public int kernelSize = 13;
    [Tooltip("Extra mask cleanup on the server after the kernels: keep the hand pieces, fill small holes, smooth the outline.")]
    public bool cleanMask = false;
    [Tooltip("Show only the hand pixels (black elsewhere) instead of the green tint.")]
    public bool handsOnly = false;
    [Tooltip("Add the controller-pointer menu next to the camera panel at start.")]
    public bool showKernelMenu = true;

    // Read by a UI text or the inspector while testing
    [NonSerialized] public float lastServerMs, lastRoundTripMs, maskFps;
    // Algorithm and kernel the newest mask was made with, as reported by the server (-1 = no mask yet)
    [NonSerialized] public int appliedAlgorithm = -1, appliedShape = -1, appliedSize;
    [NonSerialized] public bool appliedClean;

    public static string KernelName(int shape, int size) =>
        shape >= 0 && shape < KernelShapes.Length ? $"{KernelShapes[shape]} {size}" : "none";
    public static string AlgorithmName(int algo) =>
        algo >= 0 && algo < Algorithms.Length ? Algorithms[algo] : "none";

    RenderTexture scaled;
    Texture2D readback, maskTex, shownFrame;
    Thread worker;
    volatile bool running;
    readonly object gate = new object();
    byte[] pendingJpg;          // main -> worker
    int pendingAlgorithm, pendingShape, pendingSize;  // what was requested with pendingJpg
    bool pendingClean;
    byte[] pendingFrameJpg;     // the frame the newest mask belongs to
    byte[] resultPng;           // worker -> main
    bool busy;
    float serverMs, rttMs;
    int resultAlgorithm = -1, resultShape = -1, resultSize;   // what the server used for resultPng
    bool resultClean;
    int masksThisSecond; float fpsTimer;

    static HandSegClient active;   // only one client may talk to the server

    void Start()
    {
        if (cameraAccess == null && source == null)
        {
            Debug.LogWarning($"HandSegClient on '{name}' has no Camera Access or Source; disabling it.");
            enabled = false;
            return;
        }
        if (active != null && active != this)
        {
            Debug.LogWarning($"HandSegClient on '{name}' is a duplicate of the one on '{active.name}'; disabling it.");
            enabled = false;
            return;
        }
        active = this;

        maskTex = new Texture2D(2, 2, TextureFormat.R8, false);
        shownFrame = new Texture2D(2, 2, TextureFormat.RGB24, false);
        if (rawImage != null && overlayMaterial != null)
            rawImage.material = new Material(overlayMaterial);
        if (showKernelMenu)
        {
            var menu = GetComponent<KernelMenu>();
            if (menu == null) menu = gameObject.AddComponent<KernelMenu>();
            menu.client = this;
        }
        running = true;
        worker = new Thread(NetworkLoop) { IsBackground = true };
        worker.Start();
    }

    void Update()
    {
        if (source == null && cameraAccess != null && cameraAccess.IsPlaying)
            source = cameraAccess.GetTexture();

        // 1. Hand a new frame to the worker when it is idle.
        if (source != null && source.width > 16)
        {
            bool idle;
            lock (gate) idle = !busy;
            if (idle)
            {
                byte[] jpg = EncodeFrame();
                lock (gate)
                {
                    pendingJpg = jpg; pendingAlgorithm = algorithm;
                    pendingShape = kernelShape; pendingSize = kernelSize; pendingClean = cleanMask; busy = true;
                }
            }
        }

        // 2. Show the newest mask together with the frame it was computed from,
        //    so the overlay never drifts from the image underneath it.
        byte[] png = null, frameJpg = null;
        lock (gate)
        {
            if (resultPng != null)
            {
                png = resultPng; frameJpg = pendingFrameJpg; resultPng = null;
                appliedAlgorithm = resultAlgorithm; appliedShape = resultShape; appliedSize = resultSize;
                appliedClean = resultClean;
            }
            lastServerMs = serverMs; lastRoundTripMs = rttMs;
        }
        float handsOnlyValue = handsOnly ? 1f : 0f;
        if (rawImage != null && rawImage.material != null) rawImage.material.SetFloat("_HandsOnly", handsOnlyValue);
        if (display != null) display.material.SetFloat("_HandsOnly", handsOnlyValue);

        if (png != null)
        {
            maskTex.LoadImage(png);
            shownFrame.LoadImage(frameJpg);
            if (rawImage != null)
            {
                rawImage.texture = shownFrame;   // RawImage feeds this to the material as _MainTex
                rawImage.material.SetTexture("_MaskTex", maskTex);
                rawImage.SetMaterialDirty();
            }
            if (display != null)
            {
                display.material.SetTexture("_MaskTex", maskTex);
                display.material.SetTexture("_MainTex", shownFrame);
            }
            masksThisSecond++;
        }

        fpsTimer += Time.deltaTime;
        if (fpsTimer >= 1f)
        {
            maskFps = masksThisSecond / fpsTimer; masksThisSecond = 0; fpsTimer = 0;
            if (statusText != null)
                statusText.text = source == null ? "Waiting for camera..."
                    : $"mask {maskFps:0.0} FPS | server {lastServerMs:0.0} ms | round trip {lastRoundTripMs:0} ms"
                      + $" | {AlgorithmName(appliedAlgorithm)} | kernel {KernelName(appliedShape, appliedSize)}"
                      + (appliedClean ? " | cleaned" : "");
        }
    }

    byte[] EncodeFrame()
    {
        int w = sendWidth, h = Mathf.RoundToInt(sendWidth * (float)source.height / source.width);
        if (scaled == null || scaled.width != w || scaled.height != h)
        {
            if (scaled != null) scaled.Release();
            scaled = new RenderTexture(w, h, 0, RenderTextureFormat.ARGB32);
            readback = new Texture2D(w, h, TextureFormat.RGB24, false);
        }
        // GPU scale, then read back. Run stream_server.py with --show: if the image it receives
        // is upside down, tick flipVertical (camera textures differ between devices).
        if (flipVertical) Graphics.Blit(source, scaled, new Vector2(1, -1), new Vector2(0, 1));
        else Graphics.Blit(source, scaled);
        var prev = RenderTexture.active;
        RenderTexture.active = scaled;
        readback.ReadPixels(new Rect(0, 0, w, h), 0, 0);
        readback.Apply(false);
        RenderTexture.active = prev;
        return readback.EncodeToJPG(jpegQuality);
    }

    void NetworkLoop()
    {
        while (running)
        {
            try
            {
                using (var client = new TcpClient { NoDelay = true })
                {
                    client.Connect(serverHost, serverPort);
                    var stream = client.GetStream();
                    var reader = new BinaryReader(stream);
                    var writer = new BinaryWriter(stream);
                    Debug.Log($"HandSegClient: connected to {serverHost}:{serverPort}");

                    while (running)
                    {
                        byte[] jpg;
                        int algo, shape, size;
                        bool clean;
                        lock (gate)
                        {
                            jpg = pendingJpg; algo = pendingAlgorithm; shape = pendingShape; size = pendingSize;
                            clean = pendingClean;
                        }
                        if (jpg == null) { Thread.Sleep(1); continue; }

                        var t0 = DateTime.UtcNow;
                        writer.Write((uint)jpg.Length);   // BinaryWriter is little-endian
                        writer.Write((byte)Mathf.Clamp(algo, 0, 255));
                        writer.Write((byte)Mathf.Clamp(shape, 0, 255));
                        writer.Write((byte)Mathf.Clamp(size, 0, 255));
                        writer.Write((byte)(clean ? 1 : 0));
                        writer.Write(jpg);
                        writer.Flush();

                        uint n = reader.ReadUInt32();
                        byte[] png = reader.ReadBytes((int)n);
                        float ms = reader.ReadSingle();
                        int usedAlgorithm = reader.ReadByte();
                        int usedShape = reader.ReadByte();
                        int usedSize = reader.ReadByte();
                        bool usedClean = reader.ReadByte() == 1;

                        lock (gate)
                        {
                            resultPng = png;
                            pendingFrameJpg = jpg;
                            resultAlgorithm = usedAlgorithm; resultShape = usedShape; resultSize = usedSize;
                            resultClean = usedClean;
                            serverMs = ms;
                            rttMs = (float)(DateTime.UtcNow - t0).TotalMilliseconds;
                            pendingJpg = null;
                            busy = false;
                        }
                    }
                    writer.Write((uint)0);
                }
            }
            catch (Exception e)
            {
                Debug.LogWarning($"HandSegClient: {e.Message}; retrying in 1 s");
                lock (gate) { pendingJpg = null; busy = false; }
                Thread.Sleep(1000);
            }
        }
    }

    void OnDestroy()
    {
        if (active == this) active = null;
        running = false;
        worker?.Join(500);
        if (scaled != null) scaled.Release();
    }
}
