// Shows the camera frame (_MainTex) with the hand mask (_MaskTex) tinted on top, or, with
// _HandsOnly = 1, only the hand pixels and black everywhere else (the original repo's "masked" view).
// Both textures come from HandSegClient. The JPEG/PNG were sent top-down and Unity's LoadImage
// loads them bottom-up, which matches normal UVs on a Quad, so no flip is needed here.
Shader "HandSeg/MaskOverlay"
{
    Properties
    {
        _MainTex ("Camera", 2D) = "black" {}
        _MaskTex ("Mask", 2D) = "black" {}
        _Tint ("Hand tint", Color) = (0, 1, 0, 0.5)
        _HandsOnly ("Hands only (0 = tint, 1 = hands only)", Range(0, 1)) = 0
    }
    SubShader
    {
        Tags { "RenderType"="Opaque" }
        Cull Off  // UI RawImage quads can face either way
        Pass
        {
            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"

            sampler2D _MainTex, _MaskTex;
            fixed4 _Tint;
            fixed _HandsOnly;

            struct v2f { float4 pos : SV_POSITION; float2 uv : TEXCOORD0; };

            v2f vert (appdata_base v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.uv = v.texcoord.xy;
                return o;
            }

            fixed4 frag (v2f i) : SV_Target
            {
                fixed4 cam = tex2D(_MainTex, i.uv);
                fixed m = tex2D(_MaskTex, i.uv).r;
                fixed4 tinted = lerp(cam, fixed4(_Tint.rgb, 1), m * _Tint.a);
                fixed4 handsOnly = fixed4(cam.rgb * step(0.5, m), 1);
                return _HandsOnly > 0.5 ? handsOnly : tinted;
            }
            ENDCG
        }
    }
}
