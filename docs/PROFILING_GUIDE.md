# Performance Profiling & Hardware Pathway Verification Guide

**Target Architecture**: AMD RDNA 4 (GFX1201 / AMD Radeon AI PRO R9700 / Navi 4x)  
**Target Driver**: Mesa RADV 26.2+ / Vulkan 1.4 / SPIR-V 1.4  
**Host Platform**: AMD Ryzen Threadripper 3970X (80GB RAM), Fedora 45  
**Primary Target Device**: GPU 1 (`-d 1`). *(Note: GPU 0 is strictly reserved for external host display and background tasks)*.

---

## 1. Overview & Objectives

This document serves as the standard operational guide for profiling, verifying, and validating compute, ray tracing, and path tracing pipelines in GPUBench.

Specifically, it details how to:
1. **Verify Native Execution Pathways**: Prove that GPU workloads labeled as **Device-Generated Commands (DGC)** execute autonomously on the GPU Command Processor (CP) via `vkCmdExecuteGeneratedCommandsEXT`, rather than falling back to host-recorded CPU dispatches.
2. **Inspect Hardware Command Processor Packets**: Trace indirect buffers, DMA prefetch, pipeline register updates, and hardware predication using `RADV_DEBUG=dumpibs`.
3. **Analyze Shader ISA & Register Pressure**: Disassemble SPIR-V compute kernels targeting GFX1201 to evaluate VGPR/SGPR allocations, instruction sizes, scratch spills, and theoretical SIMD wave occupancy using **Radeon GPU Analyzer (RGA)**.
4. **Capture Live Compiler Telemetry**: Inspect ACO (AMD Compiler) live stats, including subgroup occupancy and dual-issue VOPD vector instructions, using `RADV_DEBUG=shaderstats`.
5. **Tune Wavefront Scheduling**: Evaluate Wave32 vs Wave64 trade-offs using `RADV_PERFTEST`.
6. **Ensure Analytical & Visual Parity**: Verify bit-exact parity (0 discrepant pixels, PSNR = 120 dB) against ground-truth megakernels.

---

## 2. Pre-Flight System Checks & SMI Telemetry

Before launching GPU-intensive benchmarks or profiling sessions, verify GPU 1 utilization, memory availability, and temperatures to prevent thermal throttling or VRAM exhaustion.

### 2.1 Querying GPU 1 with `amd-smi`
Always verify SMI tool availability:
- `amd-smi` (or `/opt/rocm/current/bin/amd-smi`)
- `amd-smi` is recommended; note that `rocm-smi` is deprecated

```bash
# Query GPU 1 utilization, power, and VRAM capacity
amd-smi metric --gpu 1
```

**Key Parameters to Verify:**
- `FREE_VRAM`: Ensure sufficient capacity (GFX1201 has 32,624 MB total).
- `GFX_ACTIVITY`: Ensure baseline is near 0% before starting.
- `HOTSPOT` / `EDGE` Temperature: Ensure < 60°C before running intensive path tracing.
- `THROTTLE_STATUS`: Must report `UNTHROTTLED`.

---

## 3. Profiling Toolchain & Environment Variables

### 3.1 Built-In ISA Disassembly & External Profiling Tools
GPUBench includes built-in hardware ISA disassembly (`--dump-isa`) via `VK_KHR_pipeline_executable_properties` (Vulkan) and `llvm-objdump` (ROCm), requiring zero external tool installation for register and instruction analysis.

For deep timeline and BVH visualization, external tools from the AMD Radeon Developer Tool Suite can also be used:
- `RadeonGPUProfiler` (RGP): Hardware wavefront timeline trace visualizer.
- `RadeonRaytracingAnalyzer` (RRA): BVH structure and traversal visualizer.
- `rga`: Radeon GPU Analyzer for offline ASIC cross-compilation.

### 3.2 Mesa RADV Driver Variables

| Variable | Values / Flags | Description |
|---|---|---|
| `RADV_DEBUG` | `shaderstats` | Prints compiler pipeline statistics (VGPRs, SGPRs, LDS, Code Size, Waves/SIMD, VOPD). |
| `RADV_DEBUG` | `dumpibs` | Dumps hardware command processor instruction packets (`INDIRECT_BUFFER`, `DISPATCH`, `SET_PREDICATION`). |
| `RADV_DEBUG` | `cs` | Logs compute shader pipeline submissions. |
| `RADV_PERFTEST` | `cswave32` | Forces compute shaders to execute in Wave32 mode. |
| `RADV_PERFTEST` | `rtwave64` | Forces ray tracing shaders to execute in Wave64 mode. |
| `MESA_VK_TRACE` | `rgp` or `rra` | Generates RGP execution trace or RRA ray tracing trace. |
| `MESA_VK_TRACE_PER_SUBMIT` | `1` | Forces trace capture on queue submit (essential for headless compute). |

### 3.3 GPUBench Native Profiling Flags

| CLI Flag | Purpose |
|---|---|
| `--dump-isa <target>` | Disassembles shader/kernel hardware ISA, instruction histograms, and VGPR/SGPR usage without running benchmarks. |
| `--full-isa` | Prints full unabridged shader ISA disassembly when used with `--dump-isa`. |
| `-d <index>` | Targets a specific GPU device index (check available devices with `--list-devices`). |
| `-c <index>` | Runs an isolated benchmark configuration (`0` to `20` for `RayScheduling`). |
| `-s <scene>` | Selects scene: `showroom`, `indoor` (Sponza GLTF), `outdoor`, `forest`. |
| `--profile-snapshot` | Sets 1 warmup pass and 1 timed submit for clean profiler traces. |
| `--no-dump` | Bypasses 4K frame dumping and image verification for fast throughput runs. |
| `--dump-renders` | Executes full analytical and visual verification (generates diff heatmaps & PSNR). |
| `--rra` | Enables RRA trace capture mode. |

---

## 4. Layer 1: Shader ISA & Register Analysis (`--dump-isa` & RGA)

GPUBench's native `--dump-isa` flag queries `VK_KHR_pipeline_executable_properties` directly from the active Vulkan driver (or disassembles ROCm `.co` code objects) to report VGPR/SGPR allocations, scratch spills, instruction category histograms, and hot-loop assembly.

### 4.1 Inspecting Shader ISA with `--dump-isa`
```bash
# Inspect ISA and register statistics for RayScheduling or BF16 shaders
./build/gpubench --dump-isa rayscheduling
./build/gpubench --dump-isa bf16 -c 0
./build/gpubench --dump-isa bf16 --full-isa
```

For offline cross-compilation targeting a specific ASIC (such as `gfx1201`) via Radeon GPU Analyzer (`rga`):
```bash
rga -s vk-spv-offline \
    -c gfx1201 \
    --isa resolve_isa.txt \
    -a resolve_stats.csv \
    --comp build/kernels/vulkan/rt_scheduling_resolve.comp.spv
```

### 4.2 GFX1201 Hardware Resource Profile

Compilation statistics for current Slang-compiled `rt_scheduling` compute kernels (`build/kernels/vulkan/rt_scheduling_*.spv`) queried via `--dump-isa rayscheduling -d 1` (Mesa 26.2 ACO):

| Shader Kernel | Pre-Sched / Alloc VGPRs | Pre-Sched / Alloc SGPRs | LDS (Bytes) | Binary Size | VGPR/SGPR Spills | SIMD Wave Occupancy |
|---|---|---|---|---|---|---|
| `rt_scheduling_device_generated_commands_shadow.comp` | **32 -> 96** | 29 -> 108 | 2,048 | 2,004 B | 0 / 0 | **16 waves / SIMD** |
| `rt_scheduling_device_generated_commands_light.comp` | **33 -> 96** | 22 -> 108 | 0 | 4,576 B | 0 / 0 | **16 waves / SIMD** |
| `rt_scheduling_device_generated_commands_bounce.comp` | **53 -> 96** | 56 -> 108 | 2,048 | 16,168 B | 0 / 0 | **16 waves / SIMD** |
| `rt_scheduling_device_generated_commands_classify.comp` | **63 -> 96** | 54 -> 108 | 2,048 | 84,796 B | 0 / 0 | **16 waves / SIMD** |
| `rt_scheduling_device_generated_commands_material.comp` | **63 -> 96** | 28 -> 108 | 0 | 116,164 B | 0 / 0 | **16 waves / SIMD** |
| **Traditional Megakernel** (`rt_scheduling_traditional_megakernel.comp`) | **80 -> 96** | **57 -> 108** | 2,048 | **298,684 B** | 0 / 0 | **16 waves / SIMD** *(dynamic)* |

### 4.3 Architectural Insights from Register & Cache Analysis
1. **Why the Megakernel Still Stalls Under Divergent Ray Tracing**:
   - RDNA 4 provides **1,536 Wave32 VGPRs per SIMD** (`192 KB`) with dynamic VGPR block allocation (so `<= 96 VGPRs` fits up to `16 waves/SIMD` without register spilling, `Scratch size: 0`).
   - Instead of static VGPR exhaustion, the monolithic megakernel suffers from severe **SIMD branch serialization** across divergent neighboring rays and an oversized **298.7 KB (`51,883`-instruction) binary footprint**.
2. **Micro-kernel Instruction Cache & Uniform Lane Utilization**:
   - Splitting traversal and shading via Device-Generated Commands (DGC) gives auxiliary kernels (`shadow`: `2.0 KB`, `light`: `4.6 KB`, `bounce`: `16.2 KB`) small L1I footprints while ensuring each `material` indirect wave runs 100% uniform BSDF lanes.

---

## 5. Layer 2: Live Driver Telemetry & Dual-Issue VOPD (`RADV_DEBUG=shaderstats`)

Executing with `RADV_DEBUG=shaderstats` provides telemetry directly from the Mesa ACO compiler during pipeline construction.

### 5.1 Running with Shader Stats
```bash
RADV_DEBUG=shaderstats ./build/gpubench \
    --benchmark rayscheduling \
    --scene indoor \
    -c 2 \
    -d 1 \
    --no-dump \
    --profile-snapshot
```

### 5.2 Key ACO Telemetry Output
```text
Compute Shader:
*** SHADER STATS ***
Driver pipeline hash: 16048176347099467867
SGPRs: 108
VGPRs: 96
Spilled SGPRs: 0
Spilled VGPRs: 0
Code size: 1736
LDS size: 0
Scratch size: 0
Subgroups per SIMD: 16
VALU: 54
SALU: 84
VMEM: 42
SMEM: 30
VOPD: 6
Pre-Sched SGPRs: 13
Pre-Sched VGPRs: 11
********************
```

### 5.3 Interpreting Live Metrics
- **Zero Spills (`Scratch size: 0`)**: Confirms all state fits entirely within registers without spilling to slow VRAM scratch memory.
- **RDNA 4 Dual-Issue VOPD (Vector Dual-issue Operations)**:
  - GFX1201 features dual-issue SIMD units capable of executing two vector ALU instructions in parallel per clock.
  - ACO automatically identifies dual-issue pairs:
    - Material Shading Kernels: up to **6,298 VOPD instructions** dual-issued.
    - Classify Kernel: **361 VOPD instructions**.
    - Bounce Traversal Kernel: **89 VOPD instructions**.
    - Shadow Traversal Kernel: **41 VOPD instructions**.
- **Pre-Scheduling Pressure**: In `rt_scheduling_resolve.comp`, pre-scheduling pressure is only **11 VGPRs and 13 SGPRs**, verifying zero register allocation bottlenecks in the DGC resolve stage.

---

## 6. Layer 3: Hardware Command Processor Packet Inspection (`RADV_DEBUG=dumpibs`)

To confirm that `vkCmdExecuteGeneratedCommandsEXT` executes natively on the GPU Command Processor without CPU intervention, inspect the command buffer packets.

### 6.1 Running Hardware Packet Capture
```bash
RADV_DEBUG=dumpibs ./build/gpubench \
    --benchmark rayscheduling \
    --scene indoor \
    -c 2 \
    -d 1 \
    --no-dump \
    --profile-snapshot > profiling/dumpibs_config2.log 2>&1
```

### 6.2 Key Hardware Packet Types
During execution, look for these packets emitted by the GPU Command Processor:
1. **`c0023f00 INDIRECT_BUFFER`**:
   - The GPU CP fetches and executes an indirect command buffer generated in GPU memory.
   ```text
   c0023f00 INDIRECT_BUFFER:
   00015000         IB_BASE_LO <- 0x00015000
   ffff8001         IB_BASE_HI <- 0xffff8001
   00000150         IB_CONTROL <- 336 (0x00000150)
   ```
2. **`c0022000 SET_PREDICATION`**:
   - Sets hardware condition evaluation. The CP evaluates whether to execute or skip subsequent dispatches based on GPU memory flags:
   ```text
   c0022000 SET_PREDICATION:
   00000000         PRED_BOOL <- DRAW_IF_NOT_VISIBLE_OR_OVERFLOW
   ```
3. **`c0031503 DISPATCH_DIRECT(predicated)`**:
   - Dispatches compute waves only if the predicate condition holds (i.e., non-empty queue count). If empty, the CP skips the dispatch in 0 cycles:
   ```text
   c0031503 DISPATCH_DIRECT(shader_type=compute)(predicated):
   00002045         COMPUTE_DISPATCH_INITIATOR <- 8261 (0x00002045)
   ```
4. **`c0027600 SET_SH_REG` / `c021ba04 SET_SH_REG_PAIRS`**:
   - Direct hardware shader register writes for pipeline switches and push constant updates.

### 6.3 Command Processor Packet Verification Across Core DGC Tests

Current `RayScheduling` exposes **21 configurations (`0..20`)**:
- Material Shading: `0` (Megakernel), `1` (Legacy Indirect), `2` (DGC ExecutionSet), `3` (RTP + SER)
- Path Tracing (N SPP): `4` (Megakernel), `5` (DGC), `6` (RTP + SER)
- Path Tracing (16 SPP): `7` (Megakernel), `8` (DGC)
- Primary Rays: `9` (Compute Megakernel), `10` (RTP), `11` (RTP + SER)
- Incoherent Diffuse GI: `12` (Megakernel), `13` (DGC)
- Multi-Light (128 Lights): `14` (Megakernel), `15` (DGC Light Binning)
- Traversal Divergence (Alpha Cutout): `16`
- Showroom-Only Microbenchmarks: `17` (1D Scanline), `18` (2D Morton 8×4), `19` (Queue Compaction 128B), `20` (Queue Compaction 16B Wave Ballot)

Historical `RADV_DEBUG=dumpibs` packet telemetry captured on RDNA 4 (`gfx1201`) across the DGC passes (mapping historical indices to current `0..20` indices where retained):

| Current Config | Historical Snapshot | Benchmark Test Name | `INDIRECT_BUFFER` Packets | Predicated Dispatches | Register Sets (`SET_SH_REG`) | Memory Barriers (`ACQUIRE`/`REL`) |
|---|---|---|---|---|---|---|
| **Config 2** | *(Config 2)* | Stage: Material Shading (DGC ExecutionSet) | 4 | 2 | 10 | 6 / 2 |
| **Config 5** | *(Config 5)* | Path Tracing (N SPP) (DGC) | 6 | 4 | 24 | 18 / 2 |
| **Config 13** | *(Config 8)* | Incoherent Diffuse GI (DGC) | 4 | 2 | 16 | 10 / 2 |
| **Config 8** | *(Config 24)* | Path Tracing (16 SPP) (DGC) | 96 | 64 | 384 | 288 / 32 |
| *(consolidated)* | *(Config 11/18/21/22)* | Earlier Full Frame / Primary DGC / Directional Shadows | 4 | 2 | 18 | 12 / 2 |

*(Note: Dedicated Hardware Ray Tracing Pipeline primary rays can be profiled via `Config 10` (`Primary Rays (RTP)`) and `Config 11` (`Primary Rays (RTP + SER)`), and 128-light DGC light binning via `Config 15`.)*

---

## 7. Layer 4: Wavefront Size Optimization (`RADV_PERFTEST`)

RDNA architectures support both Wave32 and Wave64 execution modes.

### 7.1 Comparing Wavefront Modes
To test the impact of wavefront size on path tracing throughput:
```bash
# Default (Native Wave32)
./build/gpubench --benchmark rayscheduling --scene indoor -c 5 -d 1 --no-dump --profile-snapshot

# Enforce Wave32
RADV_PERFTEST=cswave32 ./build/gpubench --benchmark rayscheduling --scene indoor -c 5 -d 1 --no-dump --profile-snapshot

# Enforce Wave64
RADV_PERFTEST=rtwave64 ./build/gpubench --benchmark rayscheduling --scene indoor -c 5 -d 1 --no-dump --profile-snapshot
```

### 7.2 Measured Performance Impact on GFX1201

| Mode | Throughput | Frame Rate | Relative Speed |
|---|---|---|---|
| **Default (Wave32)** | **1,369.50 MRays/s** | **165.1 FPS** | **100.0% (Optimal)** |
| **`RADV_PERFTEST=cswave32`** | 1,345.32 MRays/s | 162.2 FPS | 98.2% |
| **`RADV_PERFTEST=rtwave64`** | 1,299.59 MRays/s | 156.7 FPS | 94.9% (-5.1%) |

**Why Wave32 is Superior on RDNA 4 for Ray Tracing:**
- Wave64 groups 64 threads together. Under divergent ray conditions, branch divergence within the 64-thread wavefront is significantly worse than in a 32-thread wavefront.
- Wave64 doubles the register requirement per wave, cutting maximum wave occupancy in half and impairing the GPU's ability to hide BVH traversal latency.

---

## 8. Layer 5: End-to-End Performance Benchmarking & Parity Testing

### 8.1 Performance Results (GPU 1: AMD Radeon AI PRO R9700)
Reference snapshot across earlier 35-config baseline pairs at 4K resolution (3840x2160, 8.29M primary rays) in the Sponza Atrium scene, mapped to current `0..20` config indices where applicable:

| Benchmark Test | Current MK / DGC Configs | Historical Config Pair | Megakernel Throughput | DGC Throughput | Measured Speedup | Parity Match |
|---|---|---|---|---|---|---|
| **Material Shading** (Pure Shading Micro-kernel) | `0` vs `2` | Config 0 vs 2 | 232.50 MHits/s | **2,405.22 MHits/s** | **10.35x** | 100.00% (PSNR 120 dB) |
| **Full Scene Path Tracing** (1 SPP) | `4` vs `5` | Config 3 vs 5 | 116.81 MRays/s | **1,348.01 MRays/s** | **11.54x** | 100.00% (PSNR 120 dB) |
| **Incoherent Ray Tracing** (Diffuse GI) | `12` vs `13` | Config 6 vs 8 | 203.53 MRays/s | **1,807.70 MRays/s** | **8.88x** | 100.00% (PSNR 120 dB) |
| **Full Scene Path Tracing** (16 SPP Multi-Bounce) | `7` vs `8` | Config 23 vs 24 | 13.41 MRays/s | **101.24 MRays/s** | **7.55x** | 100.00% (PSNR 120 dB) |
| **Total Scene Render** *(historical standalone)* | — | Config 9 vs 11 | 101.90 MRays/s | **306.51 MRays/s** | **3.01x** | 100.00% (PSNR 120 dB) |
| **Primary Rays** *(historical DGC)* | (`9` MK vs `10` RTP) | Config 17 vs 18 | 113.47 MRays/s | **308.89 MRays/s** | **2.72x** | 100.00% (PSNR 120 dB) |
| **Directional Shadows** *(historical 1/3-light)* | (`14` vs `15` 128-light) | Config 19 vs 21/22 | 455.28 / 310.26 MRays/s | **2,257.62 / 2,331.30 MRays/s** | **4.96x / 7.51x** | 100.00% (PSNR 120 dB) |

### 8.2 Visual & Analytical Parity Verification
When `--dump-renders` is enabled, GPUBench compares the rendered 4K framebuffer outputs pixel-by-pixel between the Megakernel and Device-Generated Commands (DGC):
- **Max Color Delta**: 0.000000 (0 / 255)
- **Mean Absolute Error (MAE)**: 0.000000
- **Root Mean Squared Error (RMSE)**: 0.000000
- **Peak Signal-to-Noise Ratio (PSNR)**: 120.00 dB (numerical bit-exact limit)
- **Bit-Exact Pixels**: 8,294,400 / 8,294,400 (100.00%)
- **Discrepant Pixels (>1 LSB)**: 0 / 8,294,400 (PARITY VERIFIED)

---

## 9. Profiling Recipes & Quick-Start Playbook

### Recipe 1: Fast Throughput Check of a Single Configuration
To run a fast 2-second benchmark without image disk writes:
```bash
./build/gpubench \
    --benchmark rayscheduling \
    --scene indoor \
    -c 5 \
    -d 1 \
    --no-dump \
    --profile-snapshot
```

### Recipe 2: Inspect Shader ISA & Register Usage Across Shaders
```bash
# Built-in Vulkan / ROCm ISA inspection
./build/gpubench --dump-isa rayscheduling
./build/gpubench --dump-isa dualissue --full-isa
```

### Recipe 3: Verify Hardware Indirect Packets for Any Config
```bash
RADV_DEBUG=dumpibs ./build/gpubench \
    --benchmark rayscheduling \
    --scene indoor \
    -c <CONFIG_ID> \
    -d 0 \
    --no-dump \
    --profile-snapshot 2>&1 | grep -E "INDIRECT_BUFFER|DISPATCH_DIRECT|SET_PREDICATION"
```

### Recipe 4: Python Script to Benchmark All Current DGC vs Baseline Pairs
```python
import subprocess, re

# (DGC, Megakernel): Material Shading, Path Tracing 1 SPP, Path Tracing 16 SPP, Incoherent GI, Multi-Light 128
configs = [(2, 0), (5, 4), (8, 7), (13, 12), (15, 14)]

for dgc, base in configs:
    for cfg in [base, dgc]:
        cmd = ["./build/gpubench", "--benchmark", "rayscheduling", "--scene", "indoor", "-c", str(cfg), "-d", "0", "--no-dump", "--profile-snapshot"]
        out = subprocess.run(cmd, stdout=subprocess.PIPE, text=True).stdout
        for line in out.splitlines():
            clean = re.sub(r'\x1b\[[0-9;]*m', '', line)
            if "RayScheduling (Indoor Atrium)" in clean and "Vulkan |" in clean:
                print(f"Config {cfg:2d}: {clean.split('Vulkan |')[1].strip()}")
```

---

## 10. Rules of Thumb & Best Practices

1. **Verify Target GPU Device (`--list-devices`)**: On multi-GPU workstations, select the dedicated benchmark GPU (e.g. `-d 0` or `-d 1`) to avoid contention with active display compositors.
2. **Watch for ANSI Codes**: When parsing benchmark outputs in automation scripts, always strip ANSI escape sequences (`re.sub(r'\x1b\[[0-9;]*m', '', text)`).
3. **Use `--no-dump` for Pure Profiling**: Full image dumping and difference generation adds ~15–30 seconds per run; use `--no-dump` when doing rapid iterative profiling or hardware packet dumping.
4. **Inspect SGPR Budget First**: On RDNA, the SGPR budget is 106 registers. If a monolithic kernel approaches 106 SGPRs, wave occupancy collapses. Splitting into DGC micro-kernels is the primary architectural solution.
5. **Verify Zero Spills**: Check that `Scratch size: 0` in ACO shader stats or `--dump-isa`. Any spilling to scratch memory severely degrades ray tracing throughput.
