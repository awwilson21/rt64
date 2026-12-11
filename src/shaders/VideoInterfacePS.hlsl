//
// RT64
//

#include "shared/rt64_video_interface.h"

[[vk::push_constant]] ConstantBuffer<VideoInterfaceCB> gConstants : register(b0);
Texture2D<float4> gInput : register(t1);
SamplerState gSampler : register(s2);

// Limit texture sampling to the area the VI can sample of the texture.

float4 SampleInput(float2 uv) {
    const float2 LowerRight = gConstants.videoResolution / gConstants.textureResolution;
    const float2 HalfPixel = float2(0.5f, 0.5f) / gConstants.textureResolution;
    float2 outsideBorder = step(LowerRight, uv);
    float4 sampledColor = gInput.SampleLevel(gSampler, clamp(uv, HalfPixel, LowerRight - HalfPixel), 0);
    float4 gammaCorrectedColor = pow(sampledColor, gConstants.gamma);
    gammaCorrectedColor.rgb *= max(1.0f - outsideBorder.x - outsideBorder.y, 0.0f);
    gammaCorrectedColor.a = 1.0f;
    return gammaCorrectedColor;
}

//
// Sourced from https://www.shadertoy.com/view/csX3RH
//
float4 PixelAntialiasing(float2 uv) {
    float2 uvTexspace = uv * gConstants.videoResolution;
    float2 seam = floor(uvTexspace + 0.5f);
    uvTexspace = (uvTexspace - seam) / fwidth(uvTexspace) + seam;
    uvTexspace = clamp(uvTexspace, seam - 0.5f, seam + 0.5f);
    return SampleInput(uvTexspace / gConstants.textureResolution);
}

// [wcw crt] Box filter over the input texels covered by this output pixel. Builds the CRT filter's
// native-resolution source (e.g. 320x240) out of RT64's supersampled frame. Each bilinear tap
// averages a 2x2 texel quad, so n taps per axis cover 2n texels.
float4 BoxDownsample(float2 uv) {
    const float2 texelPos = uv * gConstants.videoResolution;
    const float2 footprint = max(fwidth(texelPos), 1.0f);
    const int2 taps = clamp(int2(ceil(footprint * 0.5f)), 1, 8);
    float4 sum = 0.0f;
    for (int y = 0; y < taps.y; y++) {
        for (int x = 0; x < taps.x; x++) {
            const float2 offset = ((float2(x, y) + 0.5f) / float2(taps) - 0.5f) * footprint;
            sum += SampleInput((texelPos + offset) / gConstants.textureResolution);
        }
    }

    return sum / float(taps.x * taps.y);
}

// [wcw hdr] sRGB-encoded SDR color to linear light, scaled to paper white for an scRGB swap chain.
float4 ToOutput(float4 color) {
    if (gConstants.hdrScale > 0.0f) {
        const float3 c = saturate(color.rgb);
        const float3 linearColor = lerp(pow((c + 0.055f) / 1.055f, 2.4f), c / 12.92f, step(c, 0.04045f));
        color.rgb = linearColor * gConstants.hdrScale;
    }

    return color;
}

float BicubicWeight(float x) {
    const float a = -0.5f; // Catmull-Rom
    x = abs(x);
    if (x < 1.0f) return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
    if (x < 2.0f) return (((x - 5.0f) * x + 8.0f) * x - 4.0f) * a;
    return 0.0f;
}

// [wcw] Catmull-Rom bicubic over raw texels (Load, no sampler filtering) plus an
// unsharp term against the 4-neighbour average. Sharper than bilinear when the
// internal render resolution is below the window's, without temporal artifacts.
float4 BicubicUpscale(float2 uv) {
    const float2 texPos = uv * gConstants.videoResolution - 0.5f;
    const int2 base = int2(floor(texPos));
    const float2 frac = texPos - float2(base);
    const int2 maxCoord = int2(gConstants.videoResolution) - int2(1, 1);
    float4 sum = 0.0f;
    for (int y = -1; y <= 2; y++) {
        for (int x = -1; x <= 2; x++) {
            const int2 coord = clamp(base + int2(x, y), int2(0, 0), maxCoord);
            const float w = BicubicWeight(float(x) - frac.x) * BicubicWeight(float(y) - frac.y);
            sum += gInput.Load(int3(coord, 0)) * w;
        }
    }
    float4 result = max(sum, 0.0f);
    if (gConstants.sharpen > 0.0f) {
        const int2 center = clamp(base + int2(frac.x > 0.5f ? 1 : 0, frac.y > 0.5f ? 1 : 0), int2(0, 0), maxCoord);
        float4 blur = gInput.Load(int3(clamp(center + int2(-1, 0), int2(0, 0), maxCoord), 0));
        blur += gInput.Load(int3(clamp(center + int2(1, 0), int2(0, 0), maxCoord), 0));
        blur += gInput.Load(int3(clamp(center + int2(0, -1), int2(0, 0), maxCoord), 0));
        blur += gInput.Load(int3(clamp(center + int2(0, 1), int2(0, 0), maxCoord), 0));
        blur *= 0.25f;
        result.rgb = max(result.rgb + gConstants.sharpen * (result.rgb - blur.rgb), 0.0f);
    }
    const float2 outsideBorder = step(float2(1.0f, 1.0f), uv);
    float4 gammaCorrectedColor = pow(result, gConstants.gamma);
    gammaCorrectedColor.rgb *= max(1.0f - outsideBorder.x - outsideBorder.y, 0.0f);
    gammaCorrectedColor.a = 1.0f;
    return gammaCorrectedColor;
}

float4 PSMain(in float4 pos : SV_Position, in float2 uv : TEXCOORD0) : SV_TARGET {
#if defined(BOX_DOWNSAMPLE)
    return BoxDownsample(uv);
#elif defined(BICUBIC_UPSCALE)
    return ToOutput(BicubicUpscale(uv));
#elif defined(HDR_COMPOSE)
    // [wcw hdr] Full-screen copy of an SDR image (e.g. the CRT filter's output) into the scRGB swap chain.
    return ToOutput(float4(gInput.SampleLevel(gSampler, uv, 0).rgb, 1.0f));
#elif defined(PIXEL_ANTIALIASING)
    return ToOutput(PixelAntialiasing(uv));
#else
    return ToOutput(SampleInput((uv / gConstants.textureResolution) * gConstants.videoResolution));
#endif
}