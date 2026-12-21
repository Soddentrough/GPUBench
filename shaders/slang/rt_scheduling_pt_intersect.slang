import rt_types;
import rt_math;
import rt_scene;
import rt_pbr;

[[vk::constant_id(0)]] const uint IS_SECONDARY = 0u;

[[vk::binding(0, 0)]] RaytracingAccelerationStructure topLevelAS;
[[vk::binding(1, 0)]] RWStructuredBuffer<Results> results;
[[vk::binding(2, 0)]] RWStructuredBuffer<uint4> worklist;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> fb;
[[vk::binding(4, 0)]] StructuredBuffer<float> vbuf;
[[vk::binding(5, 0)]] StructuredBuffer<GltfMaterialGpu> matBuf;
[[vk::binding(6, 0)]] StructuredBuffer<uint> triMatBuf;

struct PtIntersectPC {
    uint rayCount;
    uint bounceIndex;
    uint seed;
    uint meta; // [7:0] sampleIdx, [15:8] spp, [16] dumpRenders, [24:17] bounceDepth
    uint width;
    uint height;
    uint sceneType;
    uint isGltf;
};

[[vk::push_constant]] PtIntersectPC pc;

[numthreads(32, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID, uint gidx : SV_GroupIndex, uint3 wgid : SV_GroupID) {
    uint idx = wgid.x * 32u + gidx;
    if (IS_SECONDARY == 0u && wgid.x == 0u && gidx == 0u) {
        wlStoreSeed(worklist, pc.seed);
        wlStoreMeta(worklist, pc.meta);
    }

    uint sampleIdx = pc.meta & 0xFFu;
    uint spp = max(1u, (pc.meta >> 8u) & 0xFFu);
    uint dumpRenders = (pc.meta >> 16u) & 1u;

    uint activeCount = (IS_SECONDARY == 0u) ? pc.rayCount : wlLoadSnapshot(worklist, 8u);
    bool inRange = (idx < activeCount);

    uint threadRays = 0u;
    uint threadHits = 0u;
    uint threadLum = 0u;
    bool hitFound = false;
    uint arch = 0u;
    uint4 hitRec = uint4(0u, 0u, 0u, 0u);

    if (inRange) {
        float3 curOrigin;
        float3 curDir;
        uint pixelIdx = 0u;
        uint inBankBase = 0u;
        float tMin;
        float tMax;
        getPrimaryRayRange(pc.sceneType, pc.isGltf, tMin, tMax);
        float rayOffset = (pc.isGltf != 0u) ? 0.05 : 0.005;

        if (IS_SECONDARY == 0u) {
            Camera cam = getCamera(pc.sceneType, pc.isGltf);
            uint px_u, py_u;
            computePixelCoords(idx, wgid.x, gidx, 2u, pc.width, pc.height, pc.isGltf, px_u, py_u);
            pixelIdx = py_u * pc.width + px_u;
            uint ptRng = pixelIdx + pc.seed;
            float2 jitter = float2(0.0, 0.0);
            if (spp != 1u) {
                jitter.x = randFloat(ptRng) - 0.5;
                jitter.y = randFloat(ptRng) - 0.5;
            }
            curOrigin = cam.pos;
            curDir = makePrimaryRayDir(cam, px_u, py_u, pc.width, pc.height, jitter);
        } else {
            uint inBank = (pc.bounceIndex - 1u) & 1u;
            inBankBase = inBank * 2u * pc.rayCount;
            // Load ONLY RayGeom before traversal; RayState is fetched only on MISS.
            float4 geom = wlLoadRecord(worklist, inBankBase + idx * 2u);
            curOrigin = geom.xyz;
            curDir = octDecode(unpackSnorm2x16_spv(asuint(geom.w)));
            tMin = rayOffset;
        }

        threadRays = 1u;
        RayQuery<RAY_FLAG_NONE> rq;
        RayDesc ray = { curOrigin, tMin, curDir, tMax };
        rq.TraceRayInline(topLevelAS, RAY_FLAG_FORCE_OPAQUE, 0xFFu, ray);
        while (rq.Proceed()) {}

        if (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
            hitFound = true;
            threadHits = 1u;
            float hitT = rq.CommittedRayT();
            uint primId = rq.CommittedPrimitiveIndex();
            uint packedPayload;
            float3 normal = float3(0.0, 1.0, 0.0);

            if (pc.isGltf != 0u) {
                float2 rawBary = rq.CommittedTriangleBarycentrics();
                packedPayload = packUnorm2x16_spv(rawBary);
            } else {
                float3 hitPos = curOrigin + curDir * hitT;
                normal = quantizeOctDir(computeSmoothNormal(vbuf, pc.sceneType, 0u, primId, hitPos, curDir, float2(0.0)));
                packedPayload = packSnorm2x16_spv(octEncode(normal));
            }
            float3 hitPosForArch = curOrigin + curDir * hitT;
            arch = resolvePathTraceArchetype(pc.sceneType, pc.isGltf, primId, hitPosForArch, normal, triMatBuf, matBuf);
            hitRec = uint4(asuint(hitT), primId, packedPayload, (IS_SECONDARY == 0u) ? pixelIdx : idx);
        } else {
            float3 throughput = float3(1.0);
            if (IS_SECONDARY != 0u) {
                uint4 state = wlLoadRecordBits(worklist, inBankBase + idx * 2u + 1u);
                float2 tpXY = unpackHalf2x16_spv(state.x);
                float tpZ = unpackHalf2x16_spv(state.y).x;
                throughput = float3(tpXY, tpZ);
                pixelIdx = state.z;
            }
            float3 contrib = throughput * evalSky(pc.sceneType, curDir);
            if (dumpRenders != 0u) {
                if (IS_SECONDARY == 0u && sampleIdx == 0u) {
                    fb[pixelIdx] = float4(contrib, 1.0);
                } else {
                    fb[pixelIdx] = fb[pixelIdx] + float4(contrib, 0.0);
                }
            } else {
                threadLum = luminanceToUint(contrib);
            }
        }
    }

    // Wave-coalesced direct linear write into 8 material-binned HitRecord queues at [4*N .. 12*N)
    bool activeHit = inRange && hitFound;
    if (WaveActiveAnyTrue(activeHit)) {
        uint4 actBallot = WaveActiveBallot(activeHit);
        uint firstLane = ballotFindLSB(actBallot);
        uint firstArch = WaveReadLaneAt(arch, firstLane);
        uint actCount = WaveActiveCountBits(activeHit);
        uint matchFirstCount = WaveActiveCountBits(activeHit && (arch == firstArch));

        if (matchFirstCount == actCount) {
            uint laneOff = WavePrefixCountBits(activeHit);
            uint base = 0u;
            if (WaveGetLaneIndex() == firstLane) {
                base = wlAtomicAddCounter(worklist, firstArch, actCount);
            }
            base = WaveReadLaneAt(base, firstLane);
            if (activeHit) {
                wlStoreRecordBits(worklist, (4u + firstArch) * pc.rayCount + base + laneOff, hitRec);
            }
        } else {
            for (uint k = 0u; k < 8u; ++k) {
                bool isMatch = activeHit && (arch == k);
                uint cnt = WaveActiveCountBits(isMatch);
                if (cnt > 0u) {
                    uint4 kb = WaveActiveBallot(isMatch);
                    uint kFirst = ballotFindLSB(kb);
                    uint laneOff = WavePrefixCountBits(isMatch);
                    uint base = 0u;
                    if (WaveGetLaneIndex() == kFirst) {
                        base = wlAtomicAddCounter(worklist, k, cnt);
                    }
                    base = WaveReadLaneAt(base, kFirst);
                    if (isMatch) {
                        wlStoreRecordBits(worklist, (4u + k) * pc.rayCount + base + laneOff, hitRec);
                    }
                }
            }
        }
    }

    addWaveCounters(results, threadRays, threadHits, threadLum);
}
