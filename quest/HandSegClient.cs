// Unity client for stream_server.py (Quest 3 prototype).
//
// Attach to any GameObject. Set `source` to the passthrough camera texture (in Meta's Passthrough
// Camera API Unity samples this is the WebCamTexture the sample creates), and `display` to a
// Renderer (e.g. a Quad in front of the user) whose material uses quest/MaskOverlay.shader.
// The script sends a downscaled JPEG of the camera image to the PC, receives the hand mask, and
// puts both on the display material (_MainTex = camera, _MaskTex = mask).
//
// Networking runs on a background thread; only one frame is in flight at a time, so a slow
// network lowers the mask rate but never builds up a queue (latency stays bounded).
//
// Protocol (little-endian): send uint32 length + JPEG; receive uint32 length + PNG mask + float32 ms.
using System;
using System.IO;
using System.Net.Sockets;
using System.Threading;
using UnityEngine;

public class HandSegClient : MonoBehaviour
{
    [Tooltip("PC's IP address on the same Wi-Fi network (run ipconfig on the PC).")]
    public string serverHost = "192.168.1.100";
    public int serverPort = 5005;

    [Tooltip("Camera texture to segment, e.g. the WebCamTexture from Meta's passthrough camera sample.")]
    public Texture source;

    [Tooltip("Renderer that shows the camera image with the mask (MaskOverlay shader).")]
    public Renderer display;

    [Tooltip("Width frames are scaled to before sending. 800 matches the width the kernels were tuned for (see results.md).")]
    public int sendWidth = 800;

    [Range(10, 100)] public int jpegQuality = 75;

    [Tooltip("Tick if the server's --show window shows the image upside down.")]
    public bool flipVertical = false;

    // Read by a UI text or the inspector while testing
    [NonSerialized] public float lastServerMs, lastRoundTripMs, maskFps;

    RenderTexture scaled;
    Texture2D readback, maskTex, shownFrame;
    Thread worker;
    volatile bool running;
    readonly object gate = new object();
    byte[] pendingJpg;          // main -> worker
    byte[] pendingFrameJpg;     // the frame the newest mask belongs to
    byte[] resultPng;           // worker -> main
    bool busy;
    float serverMs, rttMs;
    int masksThisSecond; float fpsTimer;

    void Start()
    {
        maskTex = new Texture2D(2, 2, TextureFormat.R8, false);
        shownFrame = new Texture2D(2, 2, TextureFormat.RGB24, false);
        running = true;
        worker = new Thread(NetworkLoop) { IsBackground = true };
        worker.Start();
    }

    void Update()
    {
        // 1. Hand a new frame to the worker when it is idle.
        if (source != null && source.width > 16)
        {
            bool idle;
            lock (gate) idle = !busy;
            if (idle)
            {
                byte[] jpg = EncodeFrame();
                lock (gate) { pendingJpg = jpg; busy = true; }
            }
        }

        // 2. Show the newest mask together with the frame it was computed from,
        //    so the overlay never drifts from the image underneath it.
        byte[] png = null, frameJpg = null;
        lock (gate)
        {
            if (resultPng != null) { png = resultPng; frameJpg = pendingFrameJpg; resultPng = null; }
            lastServerMs = serverMs; lastRoundTripMs = rttMs;
        }
        if (png != null && display != null)
        {
            maskTex.LoadImage(png);
            shownFrame.LoadImage(frameJpg);
            display.material.SetTexture("_MaskTex", maskTex);
            display.material.SetTexture("_MainTex", shownFrame);
            masksThisSecond++;
        }

        fpsTimer += Time.deltaTime;
        if (fpsTimer >= 1f) { maskFps = masksThisSecond / fpsTimer; masksThisSecond = 0; fpsTimer = 0; }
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
                        lock (gate) jpg = pendingJpg;
                        if (jpg == null) { Thread.Sleep(1); continue; }

                        var t0 = DateTime.UtcNow;
                        writer.Write((uint)jpg.Length);   // BinaryWriter is little-endian
                        writer.Write(jpg);
                        writer.Flush();

                        uint n = reader.ReadUInt32();
                        byte[] png = reader.ReadBytes((int)n);
                        float ms = reader.ReadSingle();

                        lock (gate)
                        {
                            resultPng = png;
                            pendingFrameJpg = jpg;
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
        running = false;
        worker?.Join(500);
        if (scaled != null) scaled.Release();
    }
}
