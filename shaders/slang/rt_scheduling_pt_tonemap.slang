import rt_types;
import rt_math;

[[vk::binding(0, 0)]] RWStructuredBuffer<float4> fb;

struct PtTonemapPC {
    uint rayCount;
    uint spp;
    uint sceneType;
    uint pad;
};

[[vk::push_constant]] PtTonemapPC pc;

[numthreads(32, 1, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint idx = gid.x;
    if (idx >= pc.rayCount) return;
    float expGain = (pc.sceneType == SCENE_INDOOR_ATRIUM) ? 1.6 : 1.0;
    float3 avg = (fb[idx].rgb / float(max(1u, pc.spp))) * expGain;
    fb[idx] = float4(tonemapACES(avg), 1.0);
}
