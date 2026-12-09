// Kernel menu for the Quest prototype: point at it with a Touch controller and pull the trigger.
//
// HandSegClient adds this component at start (its "Show Kernel Menu" box), so nothing has to be set
// up in the scene. The menu is built in code on the same world-space canvas as the camera image,
// just below it (or to its right) and tilted toward you, so it moves with the panel. The sample's
// panel is fixed to the head, so the menu has to fit in view next to it. From the top: one button
// per algorithm, one per kernel shape (both in the server's order), one per size, a mask cleanup
// toggle and a view toggle (green tint or hands only). A choice goes into HandSegClient.algorithm /
// kernelShape / kernelSize / cleanMask / handsOnly; all but the view are sent with every frame, and
// the menu's top line shows what the newest mask was actually made with.
//
// Controls:
//   - Aim with either controller. The one whose trigger you pressed last draws the ray.
//   - Trigger: select the button under the ray (with a short buzz).
//   - B or Y: hide or show the menu. Hidden, only the top line stays, so recordings show the kernel.
// The ray test is done here, so no EventSystem or pointer input module is needed. With hand tracking
// (controllers put down) there's no ray: pick the kernel first, then put the controllers down.
using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;

public class KernelMenu : MonoBehaviour
{
    public HandSegClient client;

    [Tooltip("Where the rays start. Empty = the camera rig's controller anchors.")]
    public Transform rightRayOrigin, leftRayOrigin;
    public float maxRayLength = 5f;

    public enum Placement { Below, Right }
    [Tooltip("Where the menu sits next to the camera image. Below: wide and short. Right: narrow and tall.")]
    public Placement placement = Placement.Below;
    [Tooltip("Gap between the camera image and the menu, in canvas units (mm on the sample's canvas).")]
    public float gap = 20f;
    [Tooltip("Tilt the menu toward the viewer by this many degrees (up for Below, sideways for Right).")]
    public float tilt = 20f;

    const float Pad = 14, RowH = 46, Spacing = 8, HeaderH = 44;

    static readonly Color PanelColor = new Color(0f, 0f, 0f, 0.65f);
    static readonly Color Normal = new Color(0.20f, 0.20f, 0.20f, 0.95f);
    static readonly Color Hover = new Color(0.38f, 0.38f, 0.38f, 0.95f);
    static readonly Color Chosen = new Color(0.10f, 0.45f, 0.85f, 0.95f);
    static readonly Color ChosenHover = new Color(0.25f, 0.60f, 1.00f, 0.95f);

    class MenuButton
    {
        public RectTransform rect;
        public Image bg;
        public Text label;
        public int algorithm = -1, shape = -1, size = -1;   // what selecting it sets (-1 = not this kind)
        public bool viewToggle;                             // switches tint / hands only
        public bool cleanToggle;                            // switches the server's mask cleanup
    }

    readonly List<MenuButton> buttons = new List<MenuButton>();
    RectTransform panel, body;
    Text header, headerHint;
    Image cursor;
    LineRenderer line;
    Font font;
    bool useLeft, visible = true;

    void Start()
    {
        if (client == null) client = GetComponent<HandSegClient>();
        if (client == null)
        {
            Debug.LogWarning("KernelMenu: no HandSegClient to control; disabling.");
            enabled = false;
            return;
        }
        if (rightRayOrigin == null || leftRayOrigin == null)
        {
            var rig = FindAnyObjectByType<OVRCameraRig>();
            if (rig != null)
            {
                if (rightRayOrigin == null) rightRayOrigin = rig.rightControllerAnchor;
                if (leftRayOrigin == null) leftRayOrigin = rig.leftControllerAnchor;
            }
            if (rightRayOrigin == null && leftRayOrigin == null)
                Debug.LogWarning("KernelMenu: no OVRCameraRig found and no ray origins set; the menu can't be pointed at.");
        }
        font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        BuildMenu();
        BuildRay();
    }

    // ---------- building the UI ----------

    void BuildMenu()
    {
        Canvas canvas = client.rawImage != null ? client.rawImage.canvas.rootCanvas : CreateOwnCanvas();

        bool below = placement == Placement.Below;

        // Below: a 5-column grid; the last row is the three sizes, the mask cleanup and the view (wide and
        // short, so it stays in view under a head-fixed panel), and the hint goes in the top line.
        // Right: 2 columns; the sizes, then cleanup + view, then the hint, each on a row of its own.
        int nAlgos = HandSegClient.Algorithms.Length;
        int nShapes = HandSegClient.KernelShapes.Length, nSizes = HandSegClient.KernelSizes.Length;
        int cols = below ? 5 : 2;
        float width = below ? 1100f : 440f;
        float colW = (width - 2 * Pad - (cols - 1) * Spacing) / cols;
        float GridH(int n) { int rows = (n + cols - 1) / cols; return rows * RowH + (rows - 1) * Spacing; }
        float algoY = Pad;
        float shapeY = algoY + GridH(nAlgos) + 2 * Spacing;
        float sizeY = shapeY + GridH(nShapes) + 2 * Spacing;
        float bodyH = sizeY + RowH + (below ? 0f : Spacing + RowH + Spacing + 32f) + Pad;   // Right: toggle row, then hint

        panel = NewRect("KernelMenu", canvas.transform, 0, 0, width, HeaderH + Spacing + bodyH);
        panel.anchorMin = panel.anchorMax = new Vector2(0.5f, 0.5f);
        var corners = new Vector3[4];   // bottom-left, top-left, top-right, bottom-right (image, canvas space)
        if (client.rawImage != null)
        {
            client.rawImage.rectTransform.GetWorldCorners(corners);
            for (int i = 0; i < 4; i++) corners[i] = canvas.transform.InverseTransformPoint(corners[i]);
        }
        if (below)
        {
            // Pivot at the top middle, hung under the image's bottom edge, bottom tilted toward you.
            panel.pivot = new Vector2(0.5f, 1f);
            panel.localPosition = (corners[0] + corners[3]) * 0.5f + new Vector3(0f, -gap, 0f);
            panel.localRotation = Quaternion.Euler(tilt, 0f, 0f);
        }
        else
        {
            // Pivot at the left middle, against the image's right edge, far side turned toward you.
            panel.pivot = new Vector2(0f, 0.5f);
            panel.localPosition = (corners[2] + corners[3]) * 0.5f + new Vector3(gap, 0f, 0f);
            panel.localRotation = Quaternion.Euler(0f, tilt, 0f);
        }

        // Header (always shown): the kernel the newest mask used.
        var headerRect = NewRect("Header", panel, 0, 0, width, HeaderH);
        headerRect.gameObject.AddComponent<Image>().color = PanelColor;
        header = NewText(headerRect, "Waiting for server", 26, TextAnchor.MiddleLeft);
        if (below)
        {
            headerHint = NewText(headerRect, "Trigger: select    B / Y: hide", 18, TextAnchor.MiddleRight);
            headerHint.color = new Color(0.8f, 0.8f, 0.8f);
        }

        // Body (hidden with B/Y): algorithms, shapes, then sizes + mask cleanup + view.
        body = NewRect("Body", panel, 0, HeaderH + Spacing, width, bodyH);
        body.gameObject.AddComponent<Image>().color = PanelColor;
        float ColX(int col) => Pad + col * (colW + Spacing);
        float RowY(float top, int i) => top + (i / cols) * (RowH + Spacing);
        for (int i = 0; i < nAlgos; i++)
            AddButton(HandSegClient.Algorithms[i], ColX(i % cols), RowY(algoY, i), colW).algorithm = i;
        for (int i = 0; i < nShapes; i++)
            AddButton(HandSegClient.KernelShapes[i], ColX(i % cols), RowY(shapeY, i), colW).shape = i;
        float sizeW = below ? colW : (width - 2 * Pad - (nSizes - 1) * Spacing) / nSizes;
        for (int i = 0; i < nSizes; i++)
        {
            int s = HandSegClient.KernelSizes[i];
            AddButton($"size {s}", Pad + i * (sizeW + Spacing), sizeY, sizeW).size = s;
        }
        if (below)
        {
            AddButton("mask clean", ColX(nSizes), sizeY, colW).cleanToggle = true;
            AddButton("view", ColX(nSizes + 1), sizeY, colW).viewToggle = true;
        }
        else
        {
            float toggleY = sizeY + RowH + Spacing;
            AddButton("mask clean", ColX(0), toggleY, colW).cleanToggle = true;
            AddButton("view", ColX(1), toggleY, colW).viewToggle = true;
            var hint = NewRect("Hint", body, Pad, toggleY + RowH + Spacing, width - 2 * Pad, 32);
            var hintText = NewText(hint, "Trigger: select     B / Y: hide menu", 22, TextAnchor.MiddleLeft);
            hintText.color = new Color(0.8f, 0.8f, 0.8f);
        }

        // Cursor dot where the ray meets the menu; added last so it draws on top.
        var cursorRect = NewRect("Cursor", panel, 0, 0, 14, 14);
        cursorRect.pivot = new Vector2(0.5f, 0.5f);
        cursor = cursorRect.gameObject.AddComponent<Image>();
        cursor.color = new Color(1f, 0.9f, 0.2f);
        cursor.raycastTarget = false;
        cursor.enabled = false;
    }

    Canvas CreateOwnCanvas()
    {
        // Only used when HandSegClient shows the mask on a Renderer instead of the RawImage.
        var go = new GameObject("KernelMenuCanvas");
        var cam = Camera.main != null ? Camera.main.transform : null;
        go.transform.SetParent(cam, false);
        go.transform.localPosition = new Vector3(0.1f, 0f, 1.0f);
        go.transform.localScale = Vector3.one * 0.001f;
        var canvas = go.AddComponent<Canvas>();
        canvas.renderMode = RenderMode.WorldSpace;
        return canvas;
    }

    MenuButton AddButton(string label, float x, float y, float w)
    {
        var rect = NewRect(label, body, x, y, w, RowH);
        var b = new MenuButton { rect = rect, bg = rect.gameObject.AddComponent<Image>() };
        b.bg.color = Normal;
        b.bg.raycastTarget = false;
        b.label = NewText(rect, label, 26, TextAnchor.MiddleCenter);
        buttons.Add(b);
        return b;
    }

    static RectTransform NewRect(string name, Transform parent, float x, float y, float w, float h)
    {
        // Positioned from the parent's top-left corner, y going down, in canvas units.
        var rect = new GameObject(name, typeof(RectTransform)).GetComponent<RectTransform>();
        rect.SetParent(parent, false);
        rect.anchorMin = rect.anchorMax = new Vector2(0f, 1f);
        rect.pivot = new Vector2(0f, 1f);
        rect.anchoredPosition = new Vector2(x, -y);
        rect.sizeDelta = new Vector2(w, h);
        return rect;
    }

    Text NewText(RectTransform parent, string s, int size, TextAnchor align)
    {
        var rect = NewRect("Text", parent, 0, 0, 0, 0);
        rect.anchorMin = Vector2.zero;
        rect.anchorMax = Vector2.one;
        rect.offsetMin = new Vector2(12f, 0f);
        rect.offsetMax = new Vector2(-12f, 0f);
        var t = rect.gameObject.AddComponent<Text>();
        t.font = font;
        t.fontSize = size;
        t.alignment = align;
        t.color = Color.white;
        t.raycastTarget = false;
        t.horizontalOverflow = HorizontalWrapMode.Overflow;
        t.text = s;
        return t;
    }

    void BuildRay()
    {
        var go = new GameObject("KernelMenuRay");
        line = go.AddComponent<LineRenderer>();
        line.useWorldSpace = true;
        line.positionCount = 2;
        line.startWidth = 0.004f;
        line.endWidth = 0.002f;
        line.material = Canvas.GetDefaultCanvasMaterial();   // plain unlit, vertex colour; always in builds
        line.startColor = new Color(1f, 1f, 1f, 0.9f);
        line.endColor = new Color(1f, 1f, 1f, 0.2f);
        line.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
        line.receiveShadows = false;
        line.enabled = false;
    }

    // ---------- every frame ----------

    void Update()
    {
        if (panel == null) return;

        if (OVRInput.GetDown(OVRInput.RawButton.B) || OVRInput.GetDown(OVRInput.RawButton.Y))
            SetVisible(!visible);
        if (OVRInput.GetDown(OVRInput.RawButton.LIndexTrigger)) useLeft = true;
        if (OVRInput.GetDown(OVRInput.RawButton.RIndexTrigger)) useLeft = false;

        header.text = HeaderText();
        if (headerHint != null) headerHint.enabled = visible;
        line.enabled = false;
        cursor.enabled = false;
        MenuButton hovered = null;

        if (visible && PickController(out Transform origin, out OVRInput.Controller controller))
        {
            var ray = new Ray(origin.position, origin.forward);
            float end = maxRayLength;
            var plane = new Plane(panel.forward, panel.position);
            if (plane.Raycast(ray, out float dist) && dist < maxRayLength)
            {
                Vector3 hit = ray.GetPoint(dist);
                Vector3 local = panel.InverseTransformPoint(hit);
                if (panel.rect.Contains(local))
                {
                    end = dist;
                    cursor.enabled = true;
                    cursor.rectTransform.localPosition = new Vector3(local.x, local.y, 0f);
                    foreach (var b in buttons)
                    {
                        Vector3 p = b.rect.InverseTransformPoint(hit);
                        if (b.rect.rect.Contains(p)) { hovered = b; break; }
                    }
                }
            }
            line.enabled = true;
            line.SetPosition(0, ray.origin);
            line.SetPosition(1, ray.GetPoint(end));

            if (hovered != null && OVRInput.GetDown(OVRInput.Button.PrimaryIndexTrigger, controller))
                Select(hovered, controller);
        }

        foreach (var b in buttons)
        {
            bool chosen = b.viewToggle ? client.handsOnly
                : b.cleanToggle ? client.cleanMask
                : b.algorithm >= 0 ? b.algorithm == client.algorithm
                : b.shape >= 0 ? b.shape == client.kernelShape
                : b.size == client.kernelSize;
            b.bg.color = chosen ? (b == hovered ? ChosenHover : Chosen) : (b == hovered ? Hover : Normal);
            if (b.viewToggle) b.label.text = client.handsOnly ? "view: hands only" : "view: tint";
            if (b.cleanToggle) b.label.text = client.cleanMask ? "mask clean: on" : "mask clean: off";
        }
    }

    bool PickController(out Transform origin, out OVRInput.Controller controller)
    {
        // The controller whose trigger was pressed last; the other one if that isn't connected.
        bool rightOk = rightRayOrigin != null && OVRInput.IsControllerConnected(OVRInput.Controller.RTouch);
        bool leftOk = leftRayOrigin != null && OVRInput.IsControllerConnected(OVRInput.Controller.LTouch);
        bool left = useLeft ? leftOk || !rightOk : !rightOk && leftOk;
        origin = left ? leftRayOrigin : rightRayOrigin;
        controller = left ? OVRInput.Controller.LTouch : OVRInput.Controller.RTouch;
        return left ? leftOk : rightOk;
    }

    string HeaderText()
    {
        string view = client.handsOnly ? "hands only" : "tint";
        string used = client.appliedShape >= 0
            ? $"{HandSegClient.AlgorithmName(client.appliedAlgorithm)} | "
              + $"{HandSegClient.KernelName(client.appliedShape, client.appliedSize)} | "
              + $"clean {(client.appliedClean ? "on" : "off")} | {view}"
            : "Waiting for server";
        bool pending = client.appliedShape >= 0
            && (client.appliedAlgorithm != client.algorithm || client.appliedClean != client.cleanMask
                || client.appliedShape != client.kernelShape || client.appliedSize != client.kernelSize);
        if (pending) used += "  (switching)";
        if (!visible) used += "   B/Y: menu";
        return used;
    }

    void Select(MenuButton b, OVRInput.Controller controller)
    {
        if (b.algorithm >= 0) client.algorithm = b.algorithm;
        if (b.shape >= 0) client.kernelShape = b.shape;
        if (b.size > 0) client.kernelSize = b.size;
        if (b.viewToggle) client.handsOnly = !client.handsOnly;
        if (b.cleanToggle) client.cleanMask = !client.cleanMask;
        StartCoroutine(Buzz(controller));
    }

    IEnumerator Buzz(OVRInput.Controller controller)
    {
        OVRInput.SetControllerVibration(0.5f, 0.3f, controller);
        yield return new WaitForSeconds(0.06f);
        OVRInput.SetControllerVibration(0f, 0f, controller);
    }

    void SetVisible(bool show)
    {
        visible = show;
        body.gameObject.SetActive(show);
    }

    void OnDestroy()
    {
        if (line != null) Destroy(line.gameObject);
    }
}
