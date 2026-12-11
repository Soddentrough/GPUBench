# OpenCL Compute Backend Support

GPUBench includes a cross-vendor **OpenCL Compute Backend** (`--backend opencl`), providing GPU compute and memory bandwidth benchmarking across AMD, Intel, NVIDIA, and mobile/embedded GPUs without requiring Vulkan 1.4 or ROCm/HIP drivers.

---

## 1. Architecture

The multi-backend architecture consists of:

1. **`IComputeContext` Interface**: Backend-agnostic abstract interface for memory buffers, kernel compilation, argument binding, execution dispatches, and device queries.
2. **`OpenCLContext` Implementation**: OpenCL driver interface utilizing dynamic loading (`libOpenCL.so.1` on Linux, `OpenCL.dll` on Windows) to avoid hard link-time package dependencies.
3. **`ComputeBackendFactory`**: Factory managing compile-time detection, runtime availability probes, and fallback backend selection (`Vulkan -> ROCm -> OpenCL`).
4. **`ShaderCache` Disk Binary Caching**: Automatic caching of compiled OpenCL program binaries (`clGetProgramInfo(CL_PROGRAM_BINARIES)`) for instant subsequent execution without re-compilation overhead.
5. **Cross-Vendor Portable OpenCL C Kernels**: High-throughput SIMD vector implementations written in standard OpenCL C 1.2+ for maximum cross-platform compatibility.

---

## 2. Benchmark Feature Matrix & Fallback Policy

GPUBench classifies tests cleanly into fully supported native workloads and transparent API limitations:

| Benchmark | OpenCL Status | Capability / Extension | Notes |
| :--- | :---: | :--- | :--- |
| **FP64 Compute** | ✅ **Supported** | `cl_khr_fp64` / `cl_amd_fp64` | Native double-precision floating-point throughput. |
| **FP32 Compute** | ✅ **Supported** | Standard OpenCL C 1.2+ `fma()` | Standard single-precision floating-point throughput. |
| **FP16 Compute** | ✅ **Supported** | `cl_khr_fp16` (`half` / `half2`) | Vector compute throughput. (Matrix mode requires cooperative matrix). |
| **BF16 Compute** | ⚠️ *API Limitation* | None (`cl_khr_bfloat16` not standard) | Reported as `UNSUPPORTED (API Limitation)` without error/crash. |
| **FP8 Compute** | ⚠️ *API Limitation* | None | Reported as `UNSUPPORTED (API Limitation)`. |
| **FP6 / FP4** | ⚠️ *API / Hardware Limitation* | None (OCP MXFP6/MXFP4 cooperative matrix not standardized in OpenCL C) | Reported as `UNSUPPORTED`. |
| **INT8 Compute** | ✅ **Supported** | Standard vector math (`char4` / `v_dot4_i32_i8`) | Vector throughput across all OpenCL vendors. (Matrix mode requires cooperative matrix). |
| **INT4 Compute** | ⚠️ *API Limitation* | ROCm-only (`iu4` WMMA) | Matrix-only benchmark; supported on ROCm (RDNA 3/4) and reported as `UNSUPPORTED (API Limitation)` on OpenCL and Vulkan. |
| **2:4 Structured Sparse Matrix** | ⚠️ *API Limitation* | ROCm-only (2:4 sparse tensor intrinsics) | Supported on ROCm (RDNA 4 / CDNA 3+); reported as `UNSUPPORTED` on OpenCL. |
| **Cooperative Vector** | ⚠️ *API Limitation* | `VK_NV_cooperative_vector` | Vulkan-only neural inference benchmark; reported as `UNSUPPORTED` on OpenCL. |
| **ILP & Concurrency** | ✅ **Supported** | Standard OpenCL C 1.2+ (`fma`, integer add/bitwise) | 7 configurations spanning FP32 Serialized/Moderate/Peak ILP, INT32 Serialized/Moderate/Peak ILP, and Concurrent Mixed FP32+INT32. |
| **LDS Bank Conflicts** | ✅ **Supported** | `__local` shared memory | 32-bank conflict sweep (`Stride 1`..`Stride 32`, plus `Stride 3`/`5`). |
| **Device Memory Bandwidth** | ✅ **Supported** | Standard OpenCL Buffers | 128, 256, and 1024 threads/group sweep modes (Read, Write, R/W). |
| **PCIe & Host-Device Interconnect** | ⚠️ *API Limitation* | Vulkan ReBAR / ROCm SDMA & P2P | Reported as `UNSUPPORTED (API Limitation)` on OpenCL. |
| **L0/L1/L2/L3 Cache Bandwidth** | ✅ **Supported** | Constant-offset `float4` streaming (`kernels/opencl/cache_bw_robust.cl`) | Working-set-resident cache bandwidth across L0, L1, L2, and L3/Infinity Cache tiers. |
| **Cache Latency & Curve** | ✅ **Supported** | Pointer-chasing buffer traversal | Single-workitem pointer chasing across L0/L1/L2/L3/VRAM hierarchy (4 KB to 256 MB). |
| **GPU-Driven Compute Dispatch** | ⚠️ *API Limitation* | Vulkan DGC / Indirect or ROCm persistent queue | Reported as `UNSUPPORTED (API Limitation)` on OpenCL. |
| **Async Compute & Copy Overlap** | ⚠️ *API Limitation* | Vulkan multi-queue / ROCm multi-stream | Reported as `UNSUPPORTED (API Limitation)` on OpenCL. |
| **Pixel Fill Rate (ROPs)** | ⚠️ *API Limitation* | Graphics pipeline required | Reported as `UNSUPPORTED (API Limitation)` (OpenCL lacks rasterizer/ROPs). |
| **Ray Tracing (All 9 Suites)** | ⚠️ *API Limitation* | `VK_KHR_ray_query` / RTP / OMM hardware BVH required | Reported as `UNSUPPORTED (API Limitation)` across `RayRawTraversal`, `RayASBuild`, `RayIntersect`, `RayAnyHit`, `RayOMM`, `RayProcedural`, `RayScheduling`, `RayDivergence`, and `RayPayload`. |
| **System Memory (BW & Latency)** | ✅ **Host CPU** | AVX-512 / AVX2 / NEON host SIMD | Backend-independent host CPU memory subsystem benchmarks. |

---

## 3. Building with OpenCL Support

### Prerequisites

Install OpenCL ICD loader development packages:

* **Fedora / RHEL:**
  ```bash
  sudo dnf install ocl-icd-devel opencl-headers
  ```
* **Ubuntu / Debian:**
  ```bash
  sudo apt-get install opencl-headers ocl-icd-opencl-dev
  ```
* **Arch Linux:**
  ```bash
  sudo pacman -S opencl-headers ocl-icd
  ```

### Build Steps

OpenCL support is soft-disabled by default; enable it explicitly at configure time with `-DGPUBENCH_ENABLE_OPENCL=ON`:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGPUBENCH_ENABLE_OPENCL=ON
cmake --build build --parallel 16
```

---

## 4. Command-Line Usage

```bash
# List all available backends and their runtime availability
./gpubench --list-backends

# List all OpenCL devices detected on the system
./gpubench --list-devices --backend opencl

# Run all benchmarks on OpenCL backend (automatic fallback for unsupported suites)
./gpubench --backend opencl

# Run specific compute and memory benchmarks on OpenCL device 0
./gpubench -k opencl -d 0 -b FP32,FP16,FP64,INT8,membw

# Export machine-readable results to JSON
./gpubench -k opencl -o results_opencl.json
```
