# Architectural Analysis: Ray Tracing Scheduling, Ray Accelerator v3 (RAv3), and Wavefront Compaction via DGC on AMD RDNA 4

**Author**: GPUBench Technical Architecture Team  
**Scope**: AMD RDNA 4 Architecture (Navi 48 / GFX1201 / Radeon AI PRO R9700 / RX 9000 Series), Vulkan 1.4 Ray Query, Dedicated Ray Tracing Pipelines, and Compute  
**Target Codebase**: `cpp_src/benchmarks/RaySchedulingBench.*`, `shaders/slang/rt_scheduling_*.slang`, `shaders/slang/modules/*.slang`, `kernels/vulkan/rt_scheduling_*.spv`  

> [!NOTE]
> **Vulkan Standardized Terminology & Hardware Feature Availability**:
> This whitepaper strictly implements and evaluates official Vulkan 1.4 specifications:
> - **Device-Generated Commands (DGC)**: `VK_EXT_device_generated_commands` utilizing Indirect Execution Sets (`VkIndirectExecutionSetEXT`) and Indirect Commands Layouts (`VkIndirectCommandsLayoutEXT`), paired with GPU-driven compute queue compaction.
> - **Ray Tracing Pipelines (RTP)**: `VK_KHR_ray_tracing_pipeline` utilizing Shader Binding Tables (SBT) and `vkCmdTraceRaysKHR`.
> - **Ray Queries**: `VK_KHR_ray_query` utilizing `rayQueryEXT` inside compute shaders.
> - **Shader Execution Reordering (SER)**: `VK_EXT_ray_tracing_invocation_reorder` / `GL_EXT_shader_invocation_reorder` utilizing Hit Objects (`hitObjectEXT`). **Hardware Note**: Hardware SER with dedicated thread sorting hardware is supported on **NVIDIA (Ada Lovelace / Blackwell)** and **Intel Arc Battlemage (Xe2) / Xe3** (Thread Sorting Unit). **AMD RDNA 4 does not feature hardware-level Shader Execution Reordering.** Consequently, ray and material sorting on RDNA 4 is achieved via software stream compaction (e.g. ballot-compacted queues and DGC).

---

## 1. Executive Summary: Architectural Transition

The transition from AMD RDNA 3 (Navi 31 / GFX1100) to **AMD RDNA 4 (Navi 48 / GFX1201)** introduces fundamental structural changes to AMD's ray tracing pipeline.

In RDNA 2 and RDNA 3, AMD implemented a **hybrid ray tracing model**: fixed-function Ray Accelerators (RAv1 and RAv2) evaluated ray-box and ray-triangle intersection math, while the **bounding volume hierarchy (BVH) traversal loop, traversal stack management, node fetching, and instance transforms were executed in shader instructions** via the `image_bvh_intersect_ray` instruction. 

While requiring less dedicated silicon area, this model imposed specific microarchitectural trade-offs:
1. **Vector Register (VGPR) & Occupancy Pressure**: Traversal stacks, hit candidate state, and ray descriptors competed for space in the Vector General Purpose Register (VGPR) file (1,536 Wave32 VGPRs/SIMD on RDNA 3; reaching `160–240 VGPRs` drops occupancy to `6–8 waves/SIMD`, or `37.5%–50%`, and lower under scratch/Wave64 pressure).
2. **Chiplet Interconnect Latency (Navi 31)**: On chiplet-based RDNA 3 hardware, memory accesses that missed the Graphics Compute Die's (GCD) 6MB L2 cache crossed the Infinity Fabric On-Package (IFOP) to the external Memory Cache Dies (MCDs), adding approximately **140–150 ns of round-trip latency**.
3. **Branch Divergence on Non-Uniform Rays**: When secondary rays scattered across diverse directions or hit different materials, SIMD32 wavefronts experienced lane masking, reducing active ALU utilization to **12.5%–25%**.

### The RDNA 4 Architectural Approach
AMD RDNA 4 alters this balance through major architectural enhancements in the **Ray Accelerator v3 (RAv3)** alongside a return to monolithic silicon:
1. **BVH8 Traversal & Dual Intersection Engines**: Upgraded from BVH4 to **BVH8**, allowing the Ray Accelerator to evaluate up to 8 bounding boxes simultaneously per instruction. Each CU houses two parallel intersection engines, doubling hardware test throughput to **8 ray-box or 2 ray-triangle tests per clock per CU**.
2. **Hardware LDS Traversal Stack Management**: Traversal stack push and pop operations are offloaded from shader VGPRs to Local Data Share (LDS) via dedicated hardware instructions (`ds_bvh_stack_push8_pop1_rtn_b32`), preventing register spilling without requiring black-box traversal hardware.
3. **Hardware Instance Transform Evaluation**: World-to-object space matrix multiplication is evaluated in dedicated silicon during TLAS-to-BLAS transitions, reducing shader VALU instruction overhead.
4. **Hardware Oriented Bounding Box (OBB) Intersections**: Native hardware acceleration for OBB intersections reduces empty volume and false-positive hits for non-axis-aligned geometry.
5. **Monolithic 4nm Topology & Increased Interconnect Bandwidth**: Navi 48 utilizes a single monolithic die, avoiding IFOP inter-die transit latency and increasing internal L1/L2 bandwidth.
6. **Wavefront Compaction via DGC**: Because RDNA 4 does not incorporate hardware Shader Execution Reordering (SER), decoupling ray traversal from shading via **Device-Generated Commands (DGC)** is the premier architecture for restoring 100% SIMD lane utilization in divergent path tracing.

Empirical benchmarks on the **AMD Radeon AI PRO R9700 (GFX1201)** demonstrate **1.76x to 2.26x total frame speedups** at 4K UHD across complex scenes and up to a **4.80x speedup (16,415 vs. 3,423 MHits/s)** in heterogeneous material shading using DGC stream compaction.

---

## 2. AMD RDNA 4 Microarchitecture Overview (GFX1201)

The following diagram illustrates the compute and ray tracing pipeline of the AMD RDNA 4 architecture (Navi 48 / GFX1201):

```
+-----------------------------------------------------------------------------------+
|                        RDNA 4 Workgroup Processor (WGP)                           |
|                                                                                   |
|  +-------------------------------------+   +------------------------------------+ |
|  |           Compute Unit 0            |   |           Compute Unit 1           | |
|  |  +-------------------------------+  |   |  +-------------------------------+ | |
|  |  |   SIMD32 Unit 0 (Dual-Issue)  |  |   |  |   SIMD32 Unit 0 (Dual-Issue)  | | |
|  |  +-------------------------------+  |   |  +-------------------------------+ | |
|  |  |   SIMD32 Unit 1 (Dual-Issue)  |  |   |  |   SIMD32 Unit 1 (Dual-Issue)  | | |
|  |  +-------------------------------+  |   |  +-------------------------------+ | |
|  |  | Ray Accelerator v3 (RAv3)     |  |   |  | Ray Accelerator v3 (RAv3)     | | |
|  |  | • Dual Intersect Engines      |  |   |  | • Dual Intersect Engines      | | |
|  |  | • BVH8 8-Box / 2-Tri per clock|  |   |  | • BVH8 8-Box / 2-Tri per clock| | |
|  |  | • HW Instance Transform Matrix|  |   | • HW Instance Transform Matrix | | |
|  |  | • Hardware OBB Intersection   |  |   | • Hardware OBB Intersection    | | |
|  |  +-------------------------------+  |   |  +-------------------------------+ | |
|  |  | Vector Register File (VGPR)   |  |   |  | Vector Register File (VGPR)   | | |
|  |  | (1536 Wave32 VGPRs / SIMD)    |  |   |  | (1536 Wave32 VGPRs / SIMD)    | | |
|  |  +-------------------------------+  |   |  +-------------------------------+ | |
|  +-------------------------------------+   +------------------------------------+ |
|                                                                                   |
|  [ Local Data Share (LDS): 128 KB / WGP (64 KB / CU) ] [ L0 Cache: 32 KB / WGP ]   |
|  (Houses Hardware BVH Stack)                                                      |
+-----------------------------------------------------------------------------------+
                                         |
                       [ Vector L1 Cache (GL1C): 256 KB ]
                                         |
                [ High-Bandwidth Internal Coherent Interconnect ]
                                         |
             [ Shared Monolithic L2 Cache (GL2C): 8 MB on Monolithic Die ]
                                         |
     ================== High-Speed Memory Controllers ===================
                                         |
                    [ 256-bit GDDR6 Memory Subsystem: 32 GB ]
```

### 2.1. Compute Unit Organization & Register File
- **Dual Compute Unit Architecture**: Each Workgroup Processor (WGP) contains two Compute Units (CUs), each equipped with two independent SIMD32 vector units capable of dual-issue VOPD ALU operation, plus **128 KB of LDS per WGP (64 KB per CU)**.
- **GFX1201 Scale (Radeon AI PRO R9700)**:
  - **32 WGPs / 64 Compute Units / 128 SIMD32 vector engines**.
  - **Physical VGPR Capacity**: 1,536 Wave32 registers (192 KB) per SIMD, with Dynamic VGPR allocation in block granularities (16 or 32 registers).
  - **Maximum Concurrent Waves**: Up to 16 Wave32s per SIMD (32 waves per CU, 64 waves per WGP).
  - **Theoretical Register-Limited Wave32 Occupancy** (subject to LDS and dynamic VGPR allocation granularity):
    - $\le 96\text{ VGPRs}$: $16\text{ waves per SIMD}$ ($100.0\%\text{ occupancy}$).
    - $97\text{–}128\text{ VGPRs}$: $12\text{ waves per SIMD}$ ($75.0\%\text{ occupancy}$).
    - $129\text{–}192\text{ VGPRs}$: $8\text{ waves per SIMD}$ ($50.0\%\text{ occupancy}$).
    - $193\text{–}256\text{ VGPRs}$: $6\text{ waves per SIMD}$ ($37.5\%\text{ occupancy}$).

### 2.2. Monolithic 4nm Silicon vs. RDNA 3 Chiplet Topology
A key operational difference between RDNA 3 and RDNA 4 is the physical die packaging:
- On RDNA 3 (Navi 31), memory accesses that missed the Graphics Compute Die's (GCD) 6MB L2 cache traveled over Infinity Fabric On-Package (IFOP) links to the external Memory Cache Dies (MCDs), adding approximately **140–150 ns of round-trip latency**.
- On RDNA 4 (Navi 48), the compute units, caches, ray tracing hardware, and memory interfaces reside on a **single monolithic 4nm die**.
- **Architectural Consequence**: Internal L1-to-L2 bandwidth is increased, and memory queue accesses operate with flat on-chip cache latency rather than inter-die fabric latency.

---

## 3. Third-Generation Ray Accelerator (RAv3) Architecture

The core of RDNA 4's ray tracing capability is the **Ray Accelerator v3 (RAv3)**, integrated alongside the texture and memory load-store units.

| Architectural Capability | RDNA 2 (RAv1) | RDNA 3 (RAv2) | AMD RDNA 4 (RAv3 / `gfx1201`) |
| :--- | :--- | :--- | :--- |
| **BVH Traversal Execution** | Software-driven in shader | Software-driven in shader | **Instruction-Driven BVH8 (`image_bvh8`)** |
| **Traversal Stack Storage** | Shader VGPRs / Scratch | Shader VGPRs / Scratch | **Hardware LDS Stack Instructions (`ds_bvh_stack`)** |
| **BVH Hierarchy Width** | BVH4 (4 children / node) | BVH4 (4 children / node) | **BVH8 (8 children / node)** |
| **Internal Intersect Engines**| 1 engine / CU | 1 engine / CU | **2 parallel engines / CU (Dual Engine)** |
| **Ray-Box Intersections** | 4 / clock / CU | 4 / clock / CU | **8 / clock / CU (Dual Engine)** |
| **Ray-Triangle Intersections** | 1 / clock / CU | 1 / clock / CU | **2 / clock / CU (Dual Engine)** |
| **Instance Transforms** | Software ALU matrix math | Software ALU matrix math | **Hardware Matrix Transform in Silicon** |
| **Oriented Bounding Box (OBB)** | Unsupported (AABB only) | Unsupported (AABB only) | **Hardware OBB Intersection Supported** |
| **Shader Execution Reordering** | Unsupported | Unsupported | **Unsupported in Hardware** (NV Ada+/Intel Xe2+ only; DGC used on RDNA) |

### 3.1. Instruction-Driven BVH8 Traversal & LDS Stack Acceleration
Unlike fixed-function black-box traversal architectures (such as NVIDIA RT Cores or Intel Xe), AMD RDNA architectures keep the traversal loop under driver/compiler control in shader instructions, while offloading math and stack operations to dedicated hardware units.

Disassembly of Vulkan ray query compute shaders targeting `gfx1201` via RGA reveals how RDNA 4 executes traversal:

```asm
; --- RDNA 4 Ray Traversal Inner Loop (ACO / GFX1201) ---
loop_traversal:
    ; 1. Hardware BVH8 node intersection (up to 8 bounding boxes tested in 1 cycle)
    image_bvh8_intersect_ray v[3:12], [v[21:22], v[19:20], v[13:15], v[16:18], v29], s[8:11]

    ; 2. Wait for asynchronous Ray Accelerator intersection completion
    s_wait_bvhcnt 0x0

    ; 3. Hardware LDS traversal stack push/pop in a single instruction
    ;    Pushes candidate child nodes sorted by distance and pops nearest into v3
    ds_bvh_stack_push8_pop1_rtn_b32 v3, v24, v27, v[3:10] offset:528

    ; 4. Test terminal condition and branch
    s_cmp_eq_u32 v3, 0xffffffff
    s_cbranch_scc0 loop_traversal
```

### 3.2. Microarchitectural Impact on Shader Occupancy
In RDNA 2 and RDNA 3, keeping the traversal stack in VGPRs led to severe register spilling whenever the traversal loop was combined with complex material evaluation.

In RDNA 4:
1. **LDS Offloading**: The dedicated `ds_bvh_stack_push8_pop1_rtn_b32` instruction offloads stack storage into Local Data Share (LDS). This preserves thread VGPRs for arithmetic and payload caching.
2. **BVH8 Multiplier**: Evaluating 8 child nodes per intersection instruction halves the number of traversal loop iterations and cache lookups required compared to BVH4.
3. **Hardware Matrix Transforms**: TLAS instance transforms execute directly inside RAv3, eliminating VALU matrix multiplication instruction sequences.

On RDNA 4 (GFX1201), compiler resource footprints from `VK_KHR_pipeline_executable_properties` (Mesa 26.2 ACO, Slang SPIR-V shaders) clarify where the megakernel bottleneck actually sits:

| Shader Configuration | Architecture | Pre-Sched / Alloc VGPRs | Code Size | LDS | Waves / SIMD | Dominant Bottleneck |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Monolithic Megakernel** (`rt_scheduling_traditional_megakernel.comp`) | RDNA 4 (GFX1201) | **80 / 96** (108 SGPRs) | **298.7 KB** | 2,048 B | 16 (ACO dynamic) | Divergent material lanes + L1I cache footprint (51,883 insts) |
| **DGC Classify Kernel** (`rt_scheduling_device_generated_commands_classify.comp`) | RDNA 4 (GFX1201) | **63 / 96** (108 SGPRs) | **84.8 KB** | 2,048 B | 16 | Inline traversal + wave ballot classification |
| **DGC Material Shading** (`rt_scheduling_device_generated_commands_material.comp`) | RDNA 4 (GFX1201) | **63 / 96** (108 SGPRs) | **116.2 KB** | 0 B | 16 | Homogeneous per-queue shading (zero traversal) |
| **DGC Bounce / Shadow / Light Micro-Kernels** | RDNA 4 (GFX1201) | **32–53 / 96** | **2.0–16.2 KB** | 0–2,048 B | 16 | Small L1I footprint + uniform wave execution |

---

## 4. Ray Reordering Architecture: Why Decoupled DGC Stream Compaction Is Essential on AMD RDNA 4

A frequent point of technical misunderstanding in modern ray tracing is **Shader Execution Reordering (SER)**. Standardized across APIs via `VK_EXT_ray_tracing_invocation_reorder` and DirectX 12 DXR 1.2 / Shader Model 6.9, SER is designed to mitigate SIMD divergence by dynamically regrouping threads prior to executing hit shaders.

```
+-----------------------------------------------------------------------------------+
|                        RAY REORDERING ARCHITECTURAL COMPARISON                    |
|                                                                                   |
|  Approach A: In-Pipeline Hardware SER (NVIDIA Ada+/Blackwell, Intel Battlemage Xe2+/Xe3) |
|     • Mechanism: Dedicated on-chip sorting / Thread Sorting Unit (TSU).              |
|     • Support: Exposed via VK_EXT_ray_tracing_invocation_reorder on NV/Intel GPUs.    |
|     • AMD RDNA 4 Status: UNSUPPORTED IN HARDWARE.                                     |
|                                                                                   |
|  Approach B: Decoupled GPU-Driven DGC (Vulkan Device-Generated Commands)          |
|     • Scope: General Compute Pipelines & Autonomous Workfront Schedulers.         |
|     • Mechanism: Wavefront ballot compaction (subgroupBallot) + append queues.    |
|     • Support: Native Vulkan 1.4 specification supported on AMD RDNA 3 / RDNA 4.  |
|     • Best For: Solving extreme material divergence without proprietary hardware. |
+-----------------------------------------------------------------------------------+
```

### 4.1. The Reality of SER on AMD RDNA 4
On architectures equipped with dedicated hardware SER (e.g., NVIDIA Ada Lovelace / Blackwell or Intel Arc Battlemage Xe2 / Xe3 with a Thread Sorting Unit), the Ray Tracing Pipeline provides `hitObjectTraceRayEXT` and `reorderThreadWithHitObjectEXT` primitives backed by physical sorting logic that pause divergent warps/waves and assemble coherent execution groups in silicon.

**AMD RDNA 4 does not feature dedicated hardware for dynamic thread reordering.**
- On AMD GPUs, `vContext->isSERSupported()` returns `false`, and `VK_EXT_ray_tracing_invocation_reorder` is not exposed by the driver.
- Shaders attempting to call `reorderThreadWithHitObjectEXT` cannot be dispatched on GFX1201 without falling back to no-op driver stubs or software emulation.

### 4.2. Why DGC Wavefront Compaction Is the Ideal Solution for AMD
Because RDNA 4 lacks hardware SER, relying on monolithic ray tracing pipelines (`vkCmdTraceRaysKHR` with mega-hit-shaders) causes severe wavefront divergence: when lanes in a Wave32 strike different materials, execution is serialized and ALU efficiency drops to 12.5%.

To achieve high performance on RDNA 4, applications must employ **software stream compaction via Device-Generated Commands (DGC)**:
1. **Ray Classification Pass**: Primary or secondary rays traverse the BVH using `rayQueryEXT`. Upon hit, the hit record and material ID are extracted.
2. **Subgroup Wave Ballot Compaction**: Invocations within each Wave32 execute `subgroupBallot` to count hits per material archetype, and leader lanes use `atomicAdd` to reserve queue slots.
3. **GPU-Driven Indirect Dispatch**: `vkCmdExecuteGeneratedCommandsEXT` dispatches specialized shading micro-kernels sized exactly to the number of active rays in each material queue.
4. **100% SIMD Lane Utilization**: Every lane in the indirect dispatch executes identical material instructions with zero branch divergence.

### 4.3. DGC vs. Hardware SER Architectural Comparison Matrix

| Architectural Metric | In-Pipeline Hardware SER (NVIDIA / Intel Xe2+) | Monolithic Megakernel (Cross-Platform) | Decoupled DGC Compaction (Native on RDNA 4) |
| :--- | :--- | :--- | :--- |
| **AMD RDNA 4 Support** | ❌ **Unsupported in Hardware** | ✅ Supported | ✅ **Fully Supported & Optimized** |
| **Pipeline Model** | `vkCmdTraceRaysKHR` + Hit Objects | `vkCmdDispatch` / Compute Megakernel | Indirect Compute (`vkCmdExecuteGeneratedCommandsEXT`)|
| **Reordering Engine** | Dedicated Hardware Sorting Silicon | None (Divergent SIMD execution) | Wave32 `subgroupBallot` + Atomic Queue Append |
| **Queue VRAM Traffic** | 0 MB (On-chip sorting buffers) | 0 MB (Register-bound) | **16–32 MB (L2 Cache-resident on 4nm die)** |
| **Pipeline Barriers** | None (Hardware managed) | None | 1 Compute-to-Indirect barrier |
| **SIMD Lane Utilization**| High (80%–95%) | Very Low (12.5%–25% on 8 materials) | **100% Uniform Execution** |
| **Material Scaling** | Limited by hit-shader compilation | Collapses exponentially with materials | **Linear scaling with N material shaders** |
| **Measured R9700 Speedup**| N/A (Unsupported on AMD) | 1.0x (Baseline) | **4.80x (+379.6% Throughput)** |

---

## 5. Empirical Performance Validation on AMD Radeon AI PRO R9700

All benchmarks were evaluated at native **4K UHD (3840×2160, 8,294,400 primary rays per frame)** using the Mesa RADV Vulkan driver, ACO compiler, and Vulkan 1.4 on the dual AMD Radeon AI PRO R9700 workstation (GPU 1 target).

### 5.1. 4K UHD Full-Frame Performance Matrix

| Scenario | Triangles | Megakernel Framerate | DGC Framerate | Speedup | Bit-Exact Match | PSNR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Showroom Studio** (`toycar.glb`) | 108,936 | 57.6 FPS (17.37 ms) | **101.3 FPS (9.87 ms)** | **1.76x (+75.9%)** | 8,294,400 / 8,294,400 | 120.0 dB |
| **Indoor Atrium** (`sponza.glb`) | 426,064 | 30.5 FPS (32.77 ms) | **68.0 FPS (14.70 ms)** | **2.23x (+123.0%)**| 8,294,400 / 8,294,400 | 120.0 dB |
| **Outdoor Landscape** (Procedural) | 46,016 | 185.8 FPS (5.38 ms) | **420.0 FPS (2.38 ms)** | **2.26x (+126.1%)**| 8,294,400 / 8,294,400 | 120.0 dB |
| **Open-World Forest** (Dense Nature) | 1,051,696| 27.0 FPS (37.00 ms) | **55.0 FPS (18.18 ms)** | **2.04x (+103.7%)**| 8,294,400 / 8,294,400 | 120.0 dB |

Across all four benchmark scenarios, decoupling the ray tracing pipeline with DGC cuts frame render times by **43% to 56%**, doubling interactive framerates while passing both LDR 8-bit and HDR FP32 analytical parity checks (`--verify-parity`).

---

### 5.2. Material Shading Divergence Benchmark (4.80x Speedup)

To isolate the cost of material divergence, GPUBench evaluates an isolated material shading benchmark mapping 8 heterogeneous production BSDF archetypes across scene geometry:
1. Standard Cook-Torrance GGX PBR (Metallic/Roughness)
2. Translucent Thin-Surface Subsurface Scattering (Backlit transmission)
3. Dielectric Glass (Fresnel transmission with Cauchy dispersion)
4. Velvet & Microfiber Sheen (Charlie grazing sheen model)
5. Weathered Anisotropic Conductor (Furrow anisotropic reflection)
6. Polished Marble & Stone (Multi-layer specular reflection)
7. Clearcoat Car Paint (Dual-lobe specular with metallic flakes)
8. Alpha-Tested Foliage Cutout

```
+-----------------------------------------------------------------------------+
|               MATERIAL SHADING THROUGHPUT (MHits/sec)                       |
|               AMD Radeon AI PRO R9700 (GFX1201 / 4K UHD)                    |
|                                                                             |
|  Traditional Megakernel : [===] 3,422.8 MHits/s                             |
|  Device-Generated Cmds  : [==============================] 16,414.8 MHits/s |
|                                                                             |
|  SPEEDUP: 4.80x Faster (+379.6% Throughput)                                 |
+-----------------------------------------------------------------------------+
```

- **Traditional Megakernel**: **3,422.78 MHits/s**. Because every 32-lane wave spans adjacent pixels hitting different materials, each wave must execute all 8 material branches serially, masking off inactive lanes. Effective ALU utilization is only **12.5%**.
- **Device-Generated Commands (DGC)**: **16,414.84 MHits/s**. The classification kernel groups hits by material into compacted queues. Each specialized indirect dispatch executes homogeneous Wave32 wavefronts with **100% SIMD lane utilization**. Even after paying the cost of queue writes and indirect command generation, throughput increases by **4.80x**.

---

### 5.3. Compiler Statistics & Kernel Footprint (ACO GFX1201, Slang SPIR-V)

Querying hardware executable properties natively (`gpubench --dump-isa rayscheduling -d 1` on Mesa 26.2 ACO) reveals how the monolithic megakernel differs from decoupled DGC stages:

```text
=== Traditional Megakernel (rt_scheduling_traditional_megakernel.comp.spv) ===
Code Size:        298,684 bytes (291.7 KB, 51,883 instructions)
Pre-Sched / Alloc: 80 -> 96 VGPRs / 57 -> 108 SGPRs
LDS Allocated:    2,048 bytes (Spilled VGPRs/SGPRs: 0)
Waves per SIMD:   16 waves (ACO dynamic VGPR allocation; throughput bottlenecked by SIMD divergence & L1I footprint)

=== DGC Classification Kernel (rt_scheduling_device_generated_commands_classify.comp.spv) ===
Code Size:        84,796 bytes (82.8 KB, 15,390 instructions)
Pre-Sched / Alloc: 63 -> 96 VGPRs / 54 -> 108 SGPRs
LDS Allocated:    2,048 bytes
Waves per SIMD:   16 waves

=== DGC Bounce / Shadow / Light Micro-Kernels ===
Code Size:        2,004 – 16,168 bytes (2.0 – 15.8 KB, fits cleanly in L1I cache)
Pre-Sched / Alloc: 32–53 -> 96 VGPRs / 22–56 -> 108 SGPRs
LDS Allocated:    0 – 2,048 bytes
Waves per SIMD:   16 waves

=== DGC Specialized Shading Kernel (rt_scheduling_device_generated_commands_material.comp.spv) ===
Code Size:        116,164 bytes (113.4 KB, Homogeneous ALU only, zero traversal)
Pre-Sched / Alloc: 63 -> 96 VGPRs / 28 -> 108 SGPRs
LDS Allocated:    0 bytes
Waves per SIMD:   16 waves (100% active SIMD lanes per material queue)
```

---

## 6. Comparative Synthesis: AMD RDNA 3 vs. AMD RDNA 4

The following table summarizes the architectural differences governing ray tracing between AMD RDNA 3 and RDNA 4:

| Feature / Metric | AMD RDNA 3 (Navi 31 / GFX1100) | AMD RDNA 4 (Navi 48 / GFX1201) |
| :--- | :--- | :--- |
| **Silicon Packaging** | Chiplet (1 GCD + 6 MCDs) | **Monolithic 4nm Die** |
| **Inter-Die Latency Penalty** | ~140–150 ns on L2 cache misses (IFOP) | **0 ns (Unified on-chip fabric)** |
| **Internal Interconnect Bandwidth**| Baseline | **2x L1/L2 internal throughput** |
| **Ray Accelerator Generation** | RAv2 | **RAv3** |
| **BVH Traversal Execution** | Software-driven in shader (`image_bvh`) | **Instruction-Driven BVH8 (`image_bvh8_intersect_ray`)** |
| **BVH Hierarchy Width** | BVH4 (4 children / node) | **BVH8 (8 children / node)** |
| **Internal Intersect Engines**| 1 engine / CU | **2 parallel engines / CU (Dual Engine)** |
| **Traversal Stack Location** | Shader VGPR registers / Scratch | **Hardware LDS Stack Instructions (`ds_bvh_stack`)** |
| **Ray-Box Intersections** | 4 per clock per CU | **8 per clock per CU (Dual-Engine BVH8)** |
| **Ray-Triangle Intersections** | 1 per clock per CU | **2 per clock per CU (Dual-Engine)** |
| **Instance Transform Math** | Software shader ALU instructions | **Dedicated hardware matrix transforms in silicon** |
| **Oriented Bounding Box (OBB)** | Software emulation | **Native hardware acceleration** |
| **Shader Execution Reordering** | Unsupported | **Unsupported in Hardware** (NVIDIA/Intel Xe2+ only; DGC used on RDNA) |
| **Command Processor (MEC)** | Standard asynchronous compute engine | **Next-gen low-latency autonomous MEC** |
| **Material Shading Speedup (DGC)** | ~2.86x–4.25x | **4.80x (up to 16.4 GHits/s)** |
| **Total 4K Scene Render Speedup** | +15% to +33% (1.15x–1.33x) | **+76% to +126% (1.76x–2.26x)** |

---

## 7. Production Best Practices for Ray Tracing on AMD RDNA 4

1. **Leverage BVH8 & LDS Stack Instructions to Shrink Ray Query Footprints**:
   In compute shaders, use `rayQueryEXT` with `gl_RayFlagsOpaqueEXT` and `gl_RayFlagsTerminateOnFirstHitEXT` for shadow and occlusion queries. On RDNA 4, RAv3 evaluates 8 bounding boxes per instruction, and the compiler automatically lowers stack management to dedicated LDS instructions (`ds_bvh_stack_push8_pop1_rtn_b32`), keeping VGPR usage low.
2. **Employ Software Stream Compaction via DGC for Divergent Workloads**:
   Because AMD RDNA 4 lacks hardware Shader Execution Reordering (SER), unified ray tracing pipelines suffer severe SIMD lane serialization under divergent secondary bounces. Use compute-driven ballot compaction (`subgroupBallot`) and Device-Generated Commands (`VK_EXT_device_generated_commands`) to sort and repack rays before dispatching shading micro-kernels.
3. **Use Decoupled DGC When Shading Heterogeneity Exceeds 4 BSDF Archetypes**:
   When rendering scenes with diverse material sets (e.g., foliage cutouts, clearcoats, hair, skin, glass, and metals), decompose the pipeline into DGC classification and specialized indirect shading kernels. DGC eliminates lane masking and delivers up to a 4.80x throughput increase.
4. **Maintain Compact Quantized Payloads**:
   Even with RDNA 4's doubled memory bandwidth, keep queue records compact:
   - Position: Quantized half-floats or scene-relative floats: 6–8 bytes.
   - Direction: Octahedral `snorm16x2`: 4 bytes.
   - Metadata / Pixel Index: 32-bit integer: 4 bytes.
   - **Total**: 16 bytes for material/octant worklist records (and 32 bytes / `2 × float4` for multi-bounce path-tracing bounce state). Keeping payloads compact maximizes cache line utilization, allowing ray queue segments to maintain high residency within the monolithic L2 cache and MALL.
5. **Zero User LDS in Ray Compaction Shaders**:
   Never allocate large user LDS arrays or use workgroup `barrier()` calls in ray compaction shaders. Use single-wave `subgroupBallot`, `subgroupExclusiveAdd`, and leader `atomicAdd` to maintain maximum WGP wave residency, while leaving LDS capacity available for the hardware traversal stack.
6. **Enforce 1:1 Wave32 Compute Mapping**:
   Configure 32-thread workgroups (`[numthreads(8, 4, 1)]` 2D Wave32 tiles for primary/classification passes and `[numthreads(32, 1, 1)]` for compacted queue stages). Each workgroup maps directly to one RDNA 4 SIMD32 wave slot, eliminating workgroup scheduling overhead and inter-wave synchronization.
