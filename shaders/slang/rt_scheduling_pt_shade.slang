import rt_types;
import rt_math;
import rt_scene;
import rt_pbr;

[[vk::constant_id(0)]] const uint SPECIALIZED_ARCHETYPE = 0xFFFFFFFFu;

[[vk::binding(0, 0)]] RaytracingAccelerationStructure topLevelAS;
[[vk::binding(1, 0)]] RWStructuredBuffer<Results> results;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint4> worklist;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> fb;
[[vk::binding(4, 0)]] StructuredBuffer<float> vbuf;
[[vk::binding(5, 0)]] StructuredBuffer<GltfMaterialGpu> matBuf;
[[vk::binding(6, 0)]] StructuredBuffer<uint> triMatBuf;
[[vk::binding(7, 0)]] StructuredBuffer<TextureHeaderGpu> texHeaders;
[[vk::binding(8, 0)]] StructuredBuffer<uint> texPixels;

struct PtShadePC {
    uint materialId;
    uint bounceIndex;
    uint seed;
    uint meta; // [7:0] sampleIdx, [15:8] spp, [16] dumpRenders, [24:17] bounceDepth
    uint width;
    uint height;
    uint sceneType;
    uint isGltf;
};

[[vk::push_constant]] PtShadePC pc;

[numthreads(32, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint threadIdx = gid.x;
    uint matId = pc.materialId & 7u;
    uint count = wlLoadSnapshot(worklist, matId);
    bool inRange = (threadIdx < count);

    uint sampleIdx = pc.meta & 0xFFu;
    uint spp = max(1u, (pc.meta >> 8u) & 0xFFu);
    uint dumpRenders = (pc.meta >> 16u) & 1u;
    uint bounceDepth = (pc.meta >> 17u) & 0xFFu;
    uint rayCount = pc.width * pc.height;

    bool survives = false;
    float3 nextOrigin = float3(0.0);
    float3 nextDir = float3(0.0, 1.0, 0.0);
    float3 nextTp = float3(0.0);
    uint pixelIdx = 0u;
    uint threadLum = 0u;

    if (inRange) {
        // Direct linear contiguous HitRecord load (zero index indirection!)
        uint4 hitRec = wlLoadRecordBits(worklist, (4u + matId) * rayCount + threadIdx);
        float hitT = asfloat(hitRec.x);
        uint primId = hitRec.y;
        float2 rawBary = (pc.isGltf != 0u) ? unpackUnorm2x16_spv(hitRec.z) : float2(0.0);
        bool hasPreNorm = (pc.isGltf == 0u);
        float3 preNorm = hasPreNorm ? octDecode(unpackSnorm2x16_spv(hitRec.z)) : float3(0.0, 1.0, 0.0);

        float3 curOrigin;
        float3 curDir;
        float3 throughput;
        uint rng;

        if (pc.bounceIndex == 0u) {
            pixelIdx = hitRec.w;
            uint px_u = pixelIdx % pc.width;
            uint py_u = pixelIdx / pc.width;
            rng = pixelIdx + pc.seed;
            float2 jitter = float2(0.0, 0.0);
            if (spp != 1u) {
                jitter.x = randFloat(rng) - 0.5;
                jitter.y = randFloat(rng) - 0.5;
            }
            Camera cam = getCamera(pc.sceneType, pc.isGltf);
            curOrigin = cam.pos;
            curDir = makePrimaryRayDir(cam, px_u, py_u, pc.width, pc.height, jitter);
            throughput = float3(1.0);
        } else {
            uint raySlot = hitRec.w;
            uint inBank = (pc.bounceIndex - 1u) & 1u;
            uint inBankBase = inBank * 2u * rayCount + raySlot * 2u;
            // Interleaved 32B RayPacket fetch (single cache line!)
            float4 geom = wlLoadRecord(worklist, inBankBase + 0u);
            uint4 state = wlLoadRecordBits(worklist, inBankBase + 1u);
            curOrigin = geom.xyz;
            curDir = octDecode(unpackSnorm2x16_spv(asuint(geom.w)));
            float2 tpXY = unpackHalf2x16_spv(state.x);
            float tpZ = unpackHalf2x16_spv(state.y).x;
            throughput = float3(tpXY, tpZ);
            pixelIdx = state.z;
            rng = pixelIdx + pc.seed + pc.bounceIndex * 1337u;
        }

        float3 hitPos = curOrigin + curDir * hitT;
        RayQuery<RAY_FLAG_NONE> rq;
        float3 directAndEmissive;
        float3 bsdfWeight;
        bool terminatePath;
        evalPathTraceHit(
            topLevelAS, rq, vbuf, matBuf, triMatBuf, texHeaders, texPixels,
            pc.sceneType, pc.isGltf, pc.bounceIndex, SPECIALIZED_ARCHETYPE,
            hitPos, primId, rawBary, curDir, rng,
            directAndEmissive, bsdfWeight, nextOrigin, nextDir, terminatePath,
            hasPreNorm, preNorm);

        float3 contrib = throughput * directAndEmissive;
        if (dumpRenders != 0u) {
            if (pc.bounceIndex == 0u && sampleIdx == 0u) {
                fb[pixelIdx] = float4(contrib, 1.0);
            } else {
                fb[pixelIdx] = fb[pixelIdx] + float4(contrib, 0.0);
            }
        } else {
            threadLum = luminanceToUint(contrib);
        }

        if (!terminatePath && pc.bounceIndex < bounceDepth) {
            survives = true;
            nextTp = quantizeFp16Rgb(throughput * bsdfWeight);
        }
    }

    // Subgroup-ballot compaction of surviving rays into interleaved 32B RayPacket bank (counter 8u)
    uint waveSurvive = WaveActiveCountBits(survives);
    if (waveSurvive > 0u) {
        uint4 sb = WaveActiveBallot(survives);
        uint sFirst = ballotFindLSB(sb);
        uint laneOff = WavePrefixCountBits(survives);
        uint base = 0u;
        if (WaveGetLaneIndex() == sFirst) {
            base = wlAtomicAddCounter(worklist, 8u, waveSurvive);
        }
        base = WaveReadLaneAt(base, sFirst);
        if (survives) {
            uint dst = base + laneOff;
            uint outBank = pc.bounceIndex & 1u;
            uint outBase = outBank * 2u * rayCount + dst * 2u;
            uint packedDir = packSnorm2x16_spv(octEncode(nextDir));
            wlStoreRecord(worklist, outBase + 0u, float4(nextOrigin, asfloat(packedDir)));
            uint pXY = packHalf2x16_spv(nextTp.xy);
            uint pZ0 = packHalf2x16_spv(float2(nextTp.z, 0.0));
            wlStoreRecordBits(worklist, outBase + 1u, uint4(pXY, pZ0, pixelIdx, 0u));
        }
    }

    if (dumpRenders == 0u) {
        addWaveLum(results, threadLum);
    }
}
