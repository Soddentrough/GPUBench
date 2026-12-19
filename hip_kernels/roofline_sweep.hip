#include <hip/hip_runtime.h>
#include <stdint.h>

extern "C" __global__ void run_benchmark(
    const float4* __restrict__ inBuf,
    float4* __restrict__ outBuf,
    uint32_t numVec4,
    uint32_t fmaBlocks,
    uint32_t mode,
    float mult)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;

    for (uint32_t i = idx; i < numVec4; i += stride) {
        float4 v = inBuf[i];

        if (mode == 1u) {
            outBuf[i] = make_float4(
                fmaf(v.x, mult, v.x),
                fmaf(v.y, mult, v.y),
                fmaf(v.z, mult, v.z),
                fmaf(v.w, mult, v.w));
            continue;
        }
        if (mode == 2u) {
            float4 a0 = make_float4(
                fmaf(v.x, mult, v.x), fmaf(v.y, mult, v.y),
                fmaf(v.z, mult, v.z), fmaf(v.w, mult, v.w));
            float4 a1 = make_float4(
                fmaf(v.x + 0.125f, mult, v.x), fmaf(v.y + 0.125f, mult, v.y),
                fmaf(v.z + 0.125f, mult, v.z), fmaf(v.w + 0.125f, mult, v.w));
            outBuf[i] = make_float4(a0.x + a1.x, a0.y + a1.y, a0.z + a1.z, a0.w + a1.w);
            continue;
        }

        float4 a0 = v;
        float4 a1 = make_float4(v.x + 0.125f, v.y + 0.125f, v.z + 0.125f, v.w + 0.125f);
        float4 a2 = make_float4(v.x + 0.250f, v.y + 0.250f, v.z + 0.250f, v.w + 0.250f);
        float4 a3 = make_float4(v.x + 0.375f, v.y + 0.375f, v.z + 0.375f, v.w + 0.375f);

        for (uint32_t it = 0u; it < fmaBlocks; ++it) {
            a0.x = fmaf(a0.x, mult, v.x); a0.y = fmaf(a0.y, mult, v.y);
            a0.z = fmaf(a0.z, mult, v.z); a0.w = fmaf(a0.w, mult, v.w);
            a1.x = fmaf(a1.x, mult, v.x); a1.y = fmaf(a1.y, mult, v.y);
            a1.z = fmaf(a1.z, mult, v.z); a1.w = fmaf(a1.w, mult, v.w);
            a2.x = fmaf(a2.x, mult, v.x); a2.y = fmaf(a2.y, mult, v.y);
            a2.z = fmaf(a2.z, mult, v.z); a2.w = fmaf(a2.w, mult, v.w);
            a3.x = fmaf(a3.x, mult, v.x); a3.y = fmaf(a3.y, mult, v.y);
            a3.z = fmaf(a3.z, mult, v.z); a3.w = fmaf(a3.w, mult, v.w);
        }

        outBuf[i] = make_float4(
            (a0.x + a1.x) + (a2.x + a3.x),
            (a0.y + a1.y) + (a2.y + a3.y),
            (a0.z + a1.z) + (a2.z + a3.z),
            (a0.w + a1.w) + (a2.w + a3.w));
    }
}
