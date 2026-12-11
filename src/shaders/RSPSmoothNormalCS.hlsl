//
// RT64
//
// [wcw] Computes smoothed source normals by welding vertices with similar local
// position, averaging their normals. Runs before RSPProcessCS/RSPWorldCS read
// srcNorm, into a separate alt buffer (processors rebind to it for this frame),
// so raster lighting (baked from srcNorm) and RT worldNorm both see the
// smoothed normals. A deviation cap against each vertex's original normal
// keeps intended hard edges crisp.
//

#define GROUP_SIZE 64

struct RSPSmoothNormalCB {
    uint indexStart;
    uint indexCount;
};

[[vk::push_constant]] ConstantBuffer<RSPSmoothNormalCB> gConstants : register(b0);
Buffer<float> srcPos : register(t1);
Buffer<int> srcNorm : register(t2);
StructuredBuffer<uint> srcFaceIndices : register(t3);
RWBuffer<int> dstNormAlt : register(u4);

float3 LoadPos(uint vertexIndex) {
    const uint base = vertexIndex * 3;
    return float3(srcPos[base + 0], srcPos[base + 1], srcPos[base + 2]);
}

float3 LoadNorm(uint vertexIndex) {
    const uint base = vertexIndex * 4;
    return float3(srcNorm[base + 0] / 127.0f, srcNorm[base + 1] / 127.0f, srcNorm[base + 2] / 127.0f);
}

float3 ComputeSmoothNormal(uint vertexIndex) {
    const float PosDistSqr = 1.0f;
    const float3 vertexPos = LoadPos(vertexIndex);
    const float3 origNorm = LoadNorm(vertexIndex);
    if (length(origNorm) < 1e-6f) {
        return origNorm;
    }
    float3 vertexNorm = 0.0f;
    const uint triangleCount = gConstants.indexCount / 3;
    for (uint t = 0; t < triangleCount; t++) {
        for (uint j = 0; j < 3; j++) {
            const uint cmpIndex = srcFaceIndices[gConstants.indexStart + t * 3 + j];
            const float3 cmpPos = LoadPos(cmpIndex);
            const float3 posDelta = cmpPos - vertexPos;
            if (dot(posDelta, posDelta) <= PosDistSqr) {
                const float3 n = LoadNorm(cmpIndex);
                const float len = length(n);
                if (len > 1e-6f) {
                    vertexNorm += n / len;
                }
            }
        }
    }
    if (length(vertexNorm) < 1e-6f) {
        return origNorm;
    }
    const float3 smoothNorm = normalize(vertexNorm);
    // Hard-edge cap: deviating > ~40 degrees from the original normal keeps the original.
    return (dot(smoothNorm, normalize(origNorm)) >= 0.766f) ? smoothNorm : origNorm;
}

void StoreNorm(uint vertexIndex, float3 norm) {
    const uint base = vertexIndex * 4;
    const int3 q = clamp(int3(round(norm * 127.0f)), int3(-127, -127, -127), int3(127, 127, 127));
    dstNormAlt[base + 0] = q.x;
    dstNormAlt[base + 1] = q.y;
    dstNormAlt[base + 2] = q.z;
    dstNormAlt[base + 3] = 0;
}

[numthreads(GROUP_SIZE, 1, 1)]
void CSMain(uint triangleIndex : SV_DispatchThreadID) {
    if ((triangleIndex * 3) >= gConstants.indexCount) {
        return;
    }

    const uint baseIndex = gConstants.indexStart + triangleIndex * 3;
    const uint v0 = srcFaceIndices[baseIndex + 0];
    const uint v1 = srcFaceIndices[baseIndex + 1];
    const uint v2 = srcFaceIndices[baseIndex + 2];
    StoreNorm(v0, ComputeSmoothNormal(v0));
    StoreNorm(v1, ComputeSmoothNormal(v1));
    StoreNorm(v2, ComputeSmoothNormal(v2));
}
