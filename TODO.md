# GPUBench Roadmap & TODOs

## Completed in v1.0.0
- [x] **FP32 Dual-Issue SIMD32 Saturation**: Tuned `hip_kernels/fp32.hip` to 8 independent `float4` accumulators (32 scalar FMACs/iter), balancing dual-issue saturation with register occupancy on RDNA 4.
- [x] **FP16 & BF16 Packed Math Saturation**: Upgraded `shaders/fp16.comp` (16 `f16vec4` accumulators) and `shaders/bf16.comp` (16 `bf16vec4` + 16 `float` accumulators, 256 ops/iter) and corrected FLOP accounting in `Fp16Bench.cpp` / `Bf16Bench.cpp`.
- [x] **Memory Bandwidth Write-Mode Guard**: Eliminated redundant loads from `InputBuffer` in `shaders/membw_*.comp` during write-only sweeps to dedicate 100% of memory bus bandwidth to streaming stores.
- [x] **Ray Tracing Payload Register Pressure Integrity**: Initialized and accumulated all payload fields in `shaders/raypayload_*.rgen` before/after `traceRayEXT` to accurately test register pressure and spilling.
- [x] **Asynchronous Vulkan In-Flight Command Ring**: Decoupled per-dispatch synchronous `vkWaitForFences` stalls in `VulkanContext.cpp` with a 4-frame in-flight command buffer ring (`kMaxInFlight = 4`) and 30-second fence timeout watchdog.
- [x] **Pixel Fill Rate (ROP Throughput) Benchmark**: Built offscreen Vulkan rasterization pipeline measuring RGBA8, RGBA16F HDR, and Alpha Blending fill rates in GPixels/s.
- [x] **Real-time Hardware Telemetry HUD**: Added cross-platform hardware telemetry monitoring (Linux sysfs/hwmon/NVML and Windows DXGI/PDH/ADL2/NVML: temperatures, power draw, core/memory clocks, VRAM usage) in `gpubench-gui`.
- [x] **Benchmark Naming & Progress Bar Fixes**: Renamed `"Performance"` to `"Device Memory Bandwidth"`, fixed `Fp6Bench` naming, and fixed ROCm compilation progress bar rendering.
- [x] **4K UHD Default Render Dimensions**: Initialized default render target dimensions to 4K UHD (`3840 x 2160`, ~8.29M primary rays) for GPUs with $\ge 16$ GB VRAM (with automatic graceful tier down to 1440p/1080p for lower VRAM cards), plus CLI `-r`/`--resolution` and GUI resolution preset selection.
- [x] **Dynamic Multi-Scale GUI Layout & Results Visibility**: Engineered responsive ImGui table column sizing with dedicated score columns, preventing result clipping under UI scaling (1.0x to 2.5x).
- [x] **Dynamic Physical Hardware Device Detection**: Enumerated physical GPU devices dynamically, filtering out phantom/unconnected devices on single-GPU workstations.
- [x] **Compute API Diagnostics & Tooltips**: Added runtime capability probing with diagnostic status notes and hover tooltips for unsupported compute backends in the GUI and CLI (`--list-backends`).
- [x] **Console-Free WIN32 GUI Launch**: Configured Windows GUI build for the WIN32 subsystem (`-mwindows` / `WIN32_EXECUTABLE`), eliminating the persistent terminal console window when launching the GUI.

---

## Future Enhancements & TODOs

### Community Leaderboard & Cloud Verification (Target: v1.1.0)
- **Goal**: Enable opt-in submission of benchmark results to a community leaderboard for comparing GPU and system performance across operating systems, driver versions, and microarchitectures.
- **Payload Schema Specification**:
  ```json
  {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "GPUBenchSubmission",
    "type": "object",
    "required": ["version", "timestamp", "system_info", "gpu_info", "benchmark_results", "signature"],
    "properties": {
      "version": { "type": "string", "example": "1.0.0" },
      "timestamp": { "type": "string", "format": "date-time" },
      "system_info": {
        "type": "object",
        "properties": {
          "os": { "type": "string", "example": "Fedora 44" },
          "kernel": { "type": "string" },
          "cpu_model": { "type": "string", "example": "AMD Ryzen Threadripper 3970X" },
          "ram_gb": { "type": "number", "example": 80.0 }
        }
      },
      "gpu_info": {
        "type": "object",
        "properties": {
          "device_name": { "type": "string", "example": "AMD Radeon RX 9070 XT" },
          "driver_version": { "type": "string" },
          "rocm_version": { "type": "string" },
          "vulkan_api_version": { "type": "string" },
          "vram_size_bytes": { "type": "integer" }
        }
      },
      "benchmark_results": {
        "type": "array",
        "items": {
          "type": "object",
          "properties": {
            "component": { "type": "string" },
            "benchmark": { "type": "string" },
            "subcategory": { "type": "string" },
            "config": { "type": "string" },
            "metric": { "type": "string" },
            "score": { "type": "number" },
            "time_ms": { "type": "number" },
            "is_emulated": { "type": "boolean" }
          }
        }
      },
      "signature": { "type": "string", "description": "HMAC-SHA256 checksum / anti-cheat token" }
    }
  }
  ```
- **Backend Architecture**:
  - Cloudflare Worker or Actix-web server running Postgres/ClickHouse database.
  - Rate limiting, anti-cheat validation, and duplicate submission filtering.
  - Web UI for interactive filtering by GPU model, driver version, backend API, and date.

### Windows Packaging & Distribution Security
- **Windows Code Signing & Authenticode Certification**:
  - Integrate Authenticode digital signing for Windows binaries (`gpubench.exe`, `gpubench-gui.exe`) and installer (`GPUBench-*-win64.exe`) in `.github/workflows/release.yml`.
  - Configure SignPath.io (free for open-source GitHub projects) or a trusted code signing certificate with `signtool.exe` to establish reputation and prevent browser / SmartScreen warnings.
  - Establish persistent developer reputation across version releases to prevent SmartScreen "unrecognized app" / "uncommonly downloaded" download blocks.
- **Windows Defender False-Positive Triage & Submission**:
  - Maintain a proactive release workflow to submit newly generated release artifacts to Microsoft Security Intelligence (WDSI) upon publishing.
  - Explore Inno Setup or WiX Toolset (.msi) generator alternatives in CPack to reduce heuristic AV flags associated with NSIS self-extracting archive stubs.

### OpenCL 3.1+ & Mesa Rusticl Integration (SPIR-V Ingestion & FP8 Testing)
- **Background**:
  - OpenCL 3.1 mandates SPIR-V ingestion (`clCreateProgramWithIL`) in the core specification, and promotes subgroup operations and integer dot products to core.
  - Fedora 45 (and Rawhide) packages `opencl-headers-3.1+` and ships Mesa Rusticl (`mesa-libOpenCL` with `RUSTICL_ENABLE=radeonsi`) as the first conformant OpenCL 3.1 implementation on Linux.
- **Planned Tasks**:
  - **Dynamic Ingestion of SPIR-V**: Extend `OpenCLContext::createKernel` to detect OpenCL 3.1+ / `cl_khr_il_program` and load precompiled `.spv` binaries directly via `clCreateProgramWithIL`.
  - **Unified Compute Shader Pipeline**: Share precompiled SPIR-V binaries between Vulkan and OpenCL compute passes, eliminating redundant OpenCL C text kernels.
  - **Native FP8 Testing under OpenCL**: Ingest FP8 SPIR-V kernels (`SPV_KHR_float8` / `SPV_KHR_cooperative_matrix` compiled via Slang or Clang/LLVM) into OpenCL 3.1, enabling native FP8 matrix and vector throughput benchmarking on OpenCL for hardware with native FP8 tensor/vector units (e.g., AMD RDNA 4 / CDNA 3) without being blocked by OpenCL C language syntax limitations.
  - **Hardware Subgroup Reductions**: Implement `sub_group_reduce_add` in OpenCL matching the Vulkan atomic contention reductions.
  - **Command Buffer Replay (`cl_khr_command_buffer`)**: Leverage the OpenCL 3.1.2 finalized command-buffer extension to record and replay benchmark dispatch graphs, minimizing CPU submission overhead.

### Architectural Backlog (Best Practices)
- **Resource Management & RAII**: Transition remaining raw Vulkan/backend resource handles to full RAII semantics using C++ smart pointers with custom deleters or `Vulkan-Hpp` to guarantee leak-free teardowns.
- **Dynamic Workgroup Dispatch Scaling**: Further generalize dynamic CU/SM workgroup scaling across remaining legacy kernels for low-power IGPs and ultra-wide discrete GPUs alike.
- **Modular Execution Engine**: Decouple `BenchmarkRunner::run()` timing loops cleanly from terminal/GUI formatting callbacks.
- **Teardown Null-Safety**: Core compute benchmarks (`Int4Bench`, `DualIssueBench`, `Fp32Bench`, `Fp64Bench`, `Int8Bench`) now guard `context` in `Teardown()`; extend consistent null-guards across all remaining benchmark `Teardown()` routines if `Setup()` aborts early.
- **CI & Flatpak Packaging Parity**: Add CI compile coverage for ROCm/HIP headers (`hiprtc`/dynamic paths) and OpenCL headers, and bundle `slangc`, `glslc`, Vulkan 1.4 headers, and `SDL3` inside `packaging/linux/flatpak/io.github.soddentrough.gpubench.yml` for offline `flatpak-builder` sandboxes.
- **F4 Showcase CLI/JSON Integration**: Optionally expose F4 Showcase (`Naive` vs. `Legacy` vs. `Modern`) in `gpubench` CLI and unified v2.0 JSON reporting.

