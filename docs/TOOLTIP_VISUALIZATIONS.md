# Benchmark Tooltip Visualizations — Implementation

GPUBench attaches visual previews and technical schematics to benchmark hover tooltips in the **Benchmark Suite** panel (`cpp_src/gui/GuiSuitePanel.cpp`), giving immediate spatial and microarchitectural context alongside the three-section workload explanation (**TESTS** / **PIPELINE & IMPACT** / **METHOD**).

---

## 1. Overview

Hovering a benchmark row in the **Benchmark Suite** panel invokes `GuiApp::renderBenchmarkTooltip(const BenchmarkItem&, const std::string& sceneOverride)` (`cpp_src/gui/GuiDiagramRenderer.cpp`):

```text
+-------------------------------------------------------------+
| Path Tracing (1 SPP) (DGC)                                  |
| Ray Tracing  |  Path Tracing  |  UNIT: MRays/s              |
|-------------------------------------------------------------|
| TESTS                                                       |
|   Multi-bounce Monte Carlo path tracing with DGC octant...  |
| PIPELINE & IMPACT                                           |
|   Quantifies bounce ray divergence recovery via ballot...   |
| METHOD                                                      |
|   Slang compute classification + octant-sorted DGC bounce...  |
|                                                             |
|  +-------------------------------------------------------+  |
|  |                                                       |  |
|  |          [ VISUALIZATION CANVAS  380 x 214 ]          |  |
|  |   (Tier 1 live/full render -> Tier 2 thumb -> Tier 3) |  |
|  |                                                       |  |
|  +-------------------------------------------------------+  |
|  Multi-Bounce Monte Carlo Path Tracing (Octant-Sorted DGC)  |
+-------------------------------------------------------------+
```

Visualization metadata covers **all benchmark domains** (Compute, Memory, System, Scheduling, Raster, and Ray Tracing), not just graphics workloads.

### Three-Tier Fallback Chain

Every `BenchmarkVisualization` resolves at render time through a strict three-tier fallback chain (`GuiDiagramRenderer.cpp`):

| Tier | Source (`BenchmarkVisualization` field) | Mechanism & Cost |
|:-----|:----------------------------------------|:-----------------|
| **1 — Live GPU VRAM / Full Render** | `assetPath` (e.g. `renders/render_{scene}_stage2_primary.png`) | Resolved first from the shared zero-disk Vulkan 1.4 VRAM preview cache (`SharedPreviewImage` populated by F3 RT Parity Viewport / live captures in `GuiApp::getOrLoadTexture()`), then from on-disk `renders/*.png` when present. |
| **2 — Shipped Static Thumbnail** | `fallbackAssetPath` (or static `assetPath`, e.g. `assets/thumbnails/thumb_{scene}_stage2_primary.png`) | Pre-rendered **400×225** (16:9) PNGs shipped in `assets/thumbnails/`, lazily decoded once via `stb_image` and cached as Vulkan descriptor sets (~30–160 KB on disk, ~360 KB VRAM each). |
| **3 — Procedural Vector Schematic** | `diagramId` (e.g. `dgc_wavefront_dispatch`, `coop_matrix_tile`, `cache_hierarchy`) | Crisp `ImDrawList` vector schematics scaled by `s()`, rendered when no image asset is configured or available (0 KB disk assets). |

If a `diagramId` is unrecognized, `renderProceduralDiagram()` renders an explicit `"UNKNOWN DIAGRAM: <id>"` diagnostic box instead of silently substituting another diagram.

---

## 2. Thumbnail Asset Pipeline

### 2.1 Thumbnail Generation (`scripts/make_thumbnails.py`)

`scripts/make_thumbnails.py` downsamples full-resolution renders and reference art to **400×225** (16:9, Lanczos) with Pillow:

```bash
python3 scripts/make_thumbnails.py            # regenerate all 48 thumbnails
python3 scripts/make_thumbnails.py --check    # CI-style staleness check
```

| Source | Output | Count |
|:-------|:-------|:------|
| `renders/render_<scene>_<stage>.png` (9 stages: `stage1_bvh`..`stage7_final`, `multilight_128_dgc`, `alpha_cutout`) | `assets/thumbnails/thumb_<scene>_<stage>.png` | 4 scenes × 9 = 36 |
| `renders/render_<scene>_pathtracing_{1,16}spp_worklist.png` | `assets/thumbnails/thumb_<scene>_pathtracing_{1,16}spp.png` | 4 scenes × 2 = 8 |
| `docs/images/geometry_showroom_wireframe.png` | `thumb_blas_wireframe.png` | 1 |
| `docs/images/geometry_alpha_layers.png` | `thumb_alpha_layers.png` | 1 |
| `docs/images/material_lineup.png` | `thumb_material_lineup.png` | 1 |
| `docs/images/realistic_scene_material_range.png` | `thumb_material_range.png` | 1 |

Total: **48 shipped PNG thumbnails** across `SCENES = ["showroom", "indoor", "forest", "outdoor"]`, verified by `DescriptionsAndThumbnails` CTest checks (`tests/test_descriptions_and_thumbnails.cpp`).

### 2.2 Scene-Relative Resolution

Scene-dependent paths contain a `{scene}` placeholder (e.g., `renders/render_{scene}_stage7_final.png`, `assets/thumbnails/thumb_{scene}_stage7_final.png`). At tooltip render time, `GuiApp::currentSceneTag()` resolves `{scene}` to the active scenario (`showroom`, `indoor`, `outdoor`, or `forest`, defaulting to `indoor` when `all` is selected and mapping `landscape` → `outdoor`).

### 2.3 Texture Loading & Caching

```text
getOrLoadTexture(relPath)              // GuiApp.cpp — m_textureCache keyed by path
  ├─ Check in-VRAM SharedPreviewImage  // Zero-disk-roundtrip GPU capture reuse
  └─ VulkanContext::loadTextureFromFile()   // stb_image decode + candidate path lookup
       └─ createTextureRgba()               // VkImage + sampler + ImGui descriptor set
```

Loading is lazy (first hover only) and deduplicated across tooltips and the F3 RT Parity Viewport.

---

## 3. Data Model

`cpp_src/gui/GuiApp.h`:

```cpp
struct BenchmarkVisualization {
    std::string assetPath;           // Live/full render or static thumbnail (may contain "{scene}")
    std::string fallbackAssetPath;   // Shipped 400x225 PNG fallback when live capture does not exist
    std::string diagramId;           // Procedural ImDrawList schematic ID
    std::string caption;             // One-line legend shown under the canvas
    float aspectRatio{16.0f / 9.0f}; // Canvas aspect (thumbnails are 16:9)

    bool hasVisualization() const {
        return !assetPath.empty() || !fallbackAssetPath.empty() || !diagramId.empty();
    }
};

struct BenchmarkItem {
    // ... workload identity, 3-section metadata (whatItTests / pipelineImpact / method), support flags ...
    BenchmarkVisualization viz;
};
```

---

## 4. Rule-Based Metadata Assignment

`GuiApp::applyVisualizationMetadata()` (`cpp_src/gui/GuiDiagramRenderer.cpp`) runs after `initializeBenchmarkCategories()` and assigns `BenchmarkVisualization` entries across all domains by matching `item.id` and `item.name`:

| Domain / Engine | Configs / Scope | Tier 1 (`assetPath`) | Tier 2 (`fallbackAssetPath`) | Tier 3 (`diagramId`) |
|:----------------|:----------------|:---------------------|:-----------------------------|:---------------------|
| `RayScheduling` (21 configs, `0..20`) | Material Shading (`0–3`) | `render_{scene}_{traditional_megakernel,worklist_dgc}.png` | `thumb_material_lineup.png` | `dgc_wavefront_dispatch` |
| `RayScheduling` | Path Tracing N SPP (`4–6`) | `render_{scene}_pathtracing_1spp_{traditional,worklist}.png` | `thumb_{scene}_pathtracing_1spp.png` | `dgc_wavefront_dispatch` / `cone_divergence` |
| `RayScheduling` | Path Tracing 16 SPP (`7–8`) | `render_{scene}_pathtracing_16spp_{traditional,worklist}.png` | `thumb_{scene}_pathtracing_16spp.png` | `dgc_wavefront_dispatch` / `cone_divergence` |
| `RayScheduling` | Primary Rays (`9–11`) | `render_{scene}_stage2_primary.png` | `thumb_{scene}_stage2_primary.png` | `bvh_rayquery` |
| `RayScheduling` | Incoherent Diffuse GI (`12–13`) | `render_{scene}_stage6_indirect.png` | `thumb_{scene}_stage6_indirect.png` | `dgc_wavefront_dispatch` / `cone_divergence` |
| `RayScheduling` | Multi-Light 128 (`14–15`) | `render_{scene}_multilight_128_{traditional,dgc}.png` | `thumb_{scene}_multilight_128_dgc.png` | `dgc_wavefront_dispatch` / `bvh_rayquery` |
| `RayScheduling` | Alpha Cutout (`16`) | `render_{scene}_alpha_cutout.png` | `thumb_{scene}_alpha_cutout.png` | `bvh_cutout_layers` |
| `RayScheduling` | BVH Traversal Scanline/Morton (`17–18`, Showroom) | `render_{scene}_stage1_bvh.png` | `thumb_{scene}_stage1_bvh.png` | `bvh_raw_traversal` |
| `RayScheduling` | Queue Compaction 128B/16B (`19–20`, Showroom) | — | — | `queue_compaction` |
| `RayASBuild` (4 configs, `0..3`) | BLAS (`0`), TLAS 20K/50K/200K (`1–3`) | `thumb_{blas_wireframe,indoor_stage1_bvh,forest_stage1_bvh,outdoor_stage1_bvh}.png` | — | `bvh_rayquery` |
| `RayAnyHit` | `0–1` | `thumb_alpha_layers.png` | — | `bvh_cutout_layers` |
| `Ray Tracing Opacity Micromap` (`RayOMM`) | `0–4` | — | — | `omm_micromap` |
| `RayProcedural` / `RayIntersect` / `RayRawTraversal` / `RayDivergence` / `RayPayload` | All configs | — | — | `bvh_procedural` / `bvh_rayquery` / `bvh_raw_traversal` / `cone_divergence` / `payload_registers` |
| `Pixel Fill Rate` | `0–2` | — | — | `raster_rop_fill` |
| `GPU-Driven Compute Dispatch` | Vulkan / ROCm | — | — | `indirect_dispatch` / `rocm_persistent_queue` |
| `Async Compute & Copy Overlap` | `0–1` (Gfx+ACE) / `2–3` (Compute+DMA) | — | — | `async_ace_overlap` / `async_compute_dma` |
| `WorkGraphsBench` *(opt-in)* | All configs | — | — | `workgraphs_dag` |
| `PCIe & Host-Device Interconnect` | Unified Memory (`4`) / PCIe+ReBAR+P2P (`0–3,5`) | — | — | `apu_unified_memory` / `pcie_interconnect` |
| `2:4 Structured Sparse Matrix` / `Cooperative Vector` | All configs | — | — | `sparse_2_4` / `coop_vector_mlp` |
| `FP16`/`BF16`/`FP8`/`FP6`/`FP4`/`INT8`/`INT4` Matrix | Matrix configs | — | — | `coop_matrix_tile` |
| `FP64`/`FP32`/`FP16`/`BF16`/`INT8` Vector & `ILP & Dual-Issue` | Vector / ILP configs | — | — | `simd_vector_alu` |
| `LDS Bank Conflicts` | `0–7` | — | — | `lds_banks` |
| `Device Memory Bandwidth` / `L0–L3 Cache` / `Cache Latency Curve` | All configs | — | — | `cache_hierarchy` |
| `System Memory Bandwidth` / `Latency` | All configs | — | — | `host_sysmem_dram` |

---

## 5. Procedural Vector Diagrams (`renderProceduralDiagram`)

`GuiApp::renderProceduralDiagram(diagramId, p0, p1)` renders oscilloscope-graticule `ImDrawList` schematics using the active bring-up palette (`amber`, `green`, `paper`). Currently implemented branches (21 `if/else if` branches handling 25 diagram ID strings):

| Diagram ID | Visual Schematic |
|:-----------|:-----------------|
| `sparse_2_4` | 4×4 dense matrix -> 50% 2:4 pruned values + 2-bit index metadata -> sparse tensor MAC |
| `coop_vector_mlp` | 16-wide thread-local vector -> `coopVecMatMulAddNV` 16×16 MLP weights -> bias + ReLU |
| `pcie_interconnect` *(alias: `interconnect_fabric`)* | Host pinned RAM <-> PCIe Root Complex <-> GPU VRAM / ReBAR / P2P link |
| `omm_micromap` | Triangle mesh with 2-state/4-state subdivided opacity micro-grid bypassing AnyHit |
| `workgraphs_dag` | Producer node -> GPU-autonomous work record queue -> Consumer node dispatch DAG |
| `async_compute_dma` | Dual parallel lanes showing Async Compute Queue (`ACE`) overlapping Copy/SDMA transfers |
| `async_ace_overlap` | Dual parallel lanes showing Graphics/RT Queue (`3D`) overlapping Async Compute (`ACE`) |
| `host_sysmem_dram` | Host CPU AVX-512/AVX2/NEON SIMD lanes streaming through L1/L2/L3 to Dual/Quad-Ch DDR |
| `apu_unified_memory` | CPU cores <-> Coherent Infinity/Fabric <-> GPU CUs sharing unified LPDDR5X pool |
| `raster_rop_fill` | Rasterizer tile scanlines feeding ROP color-blend & Z/stencil output buffers |
| `indirect_dispatch` / `dgc_wavefront_dispatch` | Wave32 `subgroupBallot` compaction -> `VkIndirectCommandsLayout` / DGC ExecutionSet |
| `rocm_persistent_queue` | ROCm persistent GPU work-queue ring buffer polled by resident compute waves |
| `bvh_rayquery` / `bvh_procedural` | BVH hierarchy root -> AABB nodes -> triangle or `.rint` procedural sphere intersection |
| `cone_divergence` | Surface hit point with normal and divergent secondary ray cone spread |
| `lds_banks` | 32-lane wavefront mapping into 32 LDS banks showing stride-1 conflict-free vs. bank collisions |
| `payload_registers` | VGPR register file occupancy bars across 16B, 128B, and 256B ray payloads |
| `coop_matrix_tile` *(alias: `wmma_matrix_core`)* | Tensor/Matrix Core $D = A \times B + C$ 16×16 tile block schematic |
| `simd_vector_alu` | SIMD32/64 vector lanes executing dual-issue VALU FMA/ALU pipes backed by VGPRs |
| `queue_compaction` | 32-lane sparse active mask -> wave ballot prefix scan -> dense compacted ray buffer |
| `bvh_raw_traversal` | Stratified multi-layer BVH slabs traversed by parallel coherent ray warps |
| `bvh_cutout_layers` | 4-stage pipeline (`TLAS INST` -> `BLAS BVH` -> `TRI/BOX HW` -> `AHS/HIT`) |
| `cache_hierarchy` | 5-tier memory pyramid (`L0 Vector` -> `L1 Shader` -> `L2 Shared` -> `L3/MALL` -> `VRAM`) |

---

## 6. Packaging & Verification

- `CMakeLists.txt` installs all 48 PNG thumbnails to `share/gpubench/assets/thumbnails/`.
- `VulkanContext::loadTextureFromFile()` probes relative to the binary (`../share/gpubench/...`), configured install prefix, and repo root, so Tier 2 thumbnails always resolve in installed packages (even when full-resolution `renders/` captures have not been generated yet).
- Automated checks:
  - `python3 scripts/make_thumbnails.py --check` validates all 48 thumbnails are up to date.
  - `DescriptionsAndThumbnails` (`tests/test_descriptions_and_thumbnails.cpp`) verifies all 48 PNG files exist on disk and validates the 3-section metadata catalog.
