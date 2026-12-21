#include "benchmarks/RooflineSweepBench.h"
#ifdef HAVE_VULKAN
#include "core/VulkanContext.h"
#endif
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <stdexcept>

namespace {
constexpr uint32_t kBytesPerVec4ReadWrite = 32u; // 16 B read + 16 B write
} // namespace

RooflineSweepBench::RooflineSweepBench() {
  configs = {
      {"OI 0.25 FLOP/B",   0u,   1u, 8.0,     0.25},
      {"OI 0.50 FLOP/B",   0u,   2u, 16.0,    0.50},
      {"OI 1 FLOP/B",      1u,   0u, 32.0,    1.0},
      {"OI 2 FLOP/B",      2u,   0u, 64.0,    2.0},
      {"OI 4 FLOP/B",      4u,   0u, 128.0,   4.0},
      {"OI 8 FLOP/B",      8u,   0u, 256.0,   8.0},
      {"OI 16 FLOP/B",     16u,  0u, 512.0,   16.0},
      {"OI 32 FLOP/B",     32u,  0u, 1024.0,  32.0},
      {"OI 64 FLOP/B",     64u,  0u, 2048.0,  64.0},
      {"OI 128 FLOP/B",    128u, 0u, 4096.0,  128.0},
      {"OI 256 FLOP/B",    256u, 0u, 8192.0,  256.0},
      {"OI 512 FLOP/B",    512u, 0u, 16384.0, 512.0},
      {"OI 1024 FLOP/B",   1024u,0u, 32768.0, 1024.0},
  };
}

bool RooflineSweepBench::IsSupported(const DeviceInfo &info,
                                     IComputeContext *ctx) const {
  (void)info;
  if (!ctx) return false;
  return ctx->getBackend() == ComputeBackend::Vulkan ||
         ctx->getBackend() == ComputeBackend::ROCm;
}

std::string RooflineSweepBench::GetSupportNote(const DeviceInfo &info,
                                               IComputeContext *ctx) const {
  (void)info;
  if (ctx && ctx->getBackend() == ComputeBackend::OpenCL) {
    return "Roofline Sweep kernel is currently provided for Vulkan and ROCm backends";
  }
  return "";
}

std::string RooflineSweepBench::GetConfigName(uint32_t config_idx) const {
  if (config_idx < configs.size()) {
    return configs[config_idx].label;
  }
  return "";
}

const char *RooflineSweepBench::GetDescription(uint32_t config_idx) const {
  (void)config_idx;
  return GetDescription();
}

BenchmarkExplanation
RooflineSweepBench::GetExplanation(uint32_t config_idx) const {
  const std::string oiStr =
      (config_idx < configs.size()) ? configs[config_idx].label : "0.25..1024 FLOP/B";
  const uint64_t bufMb =
      (bufferBytes > 0) ? (bufferBytes / (1024ULL * 1024ULL)) : 256ULL;
  return {
      "Measures sustained FP32 throughput at " + oiStr +
          " while streaming through DRAM beyond L3 cache to trace the real roofline knee.",
      "Exposes the exact operational intensity where your GPU transitions from memory-bandwidth-bound to compute-bound—essential for diagnosing shader, lighting, and ML kernel bottlenecks.",
      "Coalesced vec4 read+write streaming shader (32 B/element) across " +
          std::to_string(bufMb) +
          " MB buffers with controlled independent FP32 FMA chains per element."};
}

double RooflineSweepBench::GetOperationalIntensity(uint32_t config_idx) const {
  if (config_idx < configs.size()) {
    return configs[config_idx].oiFlopPerByte;
  }
  return 0.0;
}

void RooflineSweepBench::Setup(IComputeContext &ctx,
                               const std::string &kernel_dir) {
  this->context = &ctx;
  const DeviceInfo devInfo = ctx.getCurrentDeviceInfo();
  const uint64_t availVram = (devInfo.dedicatedVramBytes > 0)
                                 ? devInfo.dedicatedVramBytes
                                 : devInfo.memorySize;

  // Choose a streaming working set safely larger than L3 / Infinity Cache.
  bufferBytes = 128ULL * 1024ULL * 1024ULL;
  if (availVram >= 4ULL * 1024ULL * 1024ULL * 1024ULL) {
    bufferBytes = 256ULL * 1024ULL * 1024ULL;
  }
  if (devInfo.l3CacheSize > 0 && bufferBytes < devInfo.l3CacheSize * 3ULL) {
    const uint64_t target = std::min<uint64_t>(
        512ULL * 1024ULL * 1024ULL, devInfo.l3CacheSize * 3ULL);
    if (availVram == 0 || target * 4ULL < availVram) {
      bufferBytes = static_cast<size_t>((target + 15ULL) & ~15ULL);
    }
  }
#ifdef HAVE_VULKAN
  if (ctx.getBackend() == ComputeBackend::Vulkan) {
    if (auto *vc = dynamic_cast<VulkanContext *>(&ctx)) {
      VkPhysicalDeviceProperties props{};
      vkGetPhysicalDeviceProperties(vc->getVulkanPhysicalDevice(), &props);
      while (bufferBytes > (64ULL * 1024ULL * 1024ULL) &&
             bufferBytes > static_cast<size_t>(props.limits.maxStorageBufferRange)) {
        bufferBytes /= 2ULL;
      }
    }
  }
#endif

  // Keep element count aligned to 256 * 16 B.
  constexpr size_t kAlignBytes = 256u * 16u;
  bufferBytes = (bufferBytes / kAlignBytes) * kAlignBytes;
  if (bufferBytes == 0) bufferBytes = 64ULL * 1024ULL * 1024ULL;
  numVec4 = static_cast<uint32_t>(bufferBytes / 16ULL);

  workgroupSize = std::min<uint32_t>(256u, devInfo.maxWorkGroupSize > 0
                                               ? devInfo.maxWorkGroupSize
                                               : 256u);
  const uint32_t maxGroupsForBuf = std::max(1u, numVec4 / workgroupSize);
  const uint32_t cus = std::max(16u, devInfo.computeUnits);
  numWorkgroups = std::clamp(cus * 64u, 256u, std::min(16384u, maxGroupsForBuf));

  inputBuffer = ctx.createBuffer(bufferBytes);
  outputBuffer = ctx.createBuffer(bufferBytes);

  // Initialize with slightly varied non-zero finite values to defeat uniform compression.
  constexpr size_t kChunkBytes = 32ULL * 1024ULL * 1024ULL;
  const size_t chunkFloats = std::min(bufferBytes, kChunkBytes) / sizeof(float);
  std::vector<float> inChunk(chunkFloats);
  std::vector<float> zeroChunk(chunkFloats, 0.0f);
  for (size_t i = 0; i < chunkFloats; ++i) {
    inChunk[i] = 1.0f + static_cast<float>(i & 63u) * 0.015625f;
  }
  for (size_t off = 0; off < bufferBytes; off += kChunkBytes) {
    const size_t cur = std::min(bufferBytes - off, kChunkBytes);
    ctx.writeBuffer(inputBuffer, off, cur, inChunk.data());
    ctx.writeBuffer(outputBuffer, off, cur, zeroChunk.data());
  }
  ctx.waitIdle();

  std::filesystem::path kdir(kernel_dir);
  std::filesystem::path kernelFile;
  std::string kernelFunc;
  if (ctx.getBackend() == ComputeBackend::ROCm) {
    kernelFile = kdir / "rocm" / "roofline_sweep.hip";
    kernelFunc = "run_benchmark";
  } else {
    kernelFile = kdir / "vulkan" / "roofline_sweep.comp";
    kernelFunc = "main";
  }
  kernel = ctx.createKernel(kernelFile.string(), kernelFunc, 2);
  ctx.setKernelArg(kernel, 0, inputBuffer);
  ctx.setKernelArg(kernel, 1, outputBuffer);
}

void RooflineSweepBench::Run(uint32_t config_idx) {
  if (!context || !kernel || config_idx >= configs.size()) {
    throw std::runtime_error("RooflineSweepBench::Run invalid state or config index");
  }
  const auto &cfg = configs[config_idx];
  struct PushConstants {
    uint32_t numVec4;
    uint32_t fmaBlocks;
    uint32_t mode;
    float mult;
  } pc = {numVec4, cfg.fmaBlocks, cfg.mode, kMult};

  if (context->getBackend() == ComputeBackend::Vulkan) {
    context->setKernelArg(kernel, 2, sizeof(pc), &pc);
  } else {
    context->setKernelArg(kernel, 2, sizeof(uint32_t), &pc.numVec4);
    context->setKernelArg(kernel, 3, sizeof(uint32_t), &pc.fmaBlocks);
    context->setKernelArg(kernel, 4, sizeof(uint32_t), &pc.mode);
    context->setKernelArg(kernel, 5, sizeof(float), &pc.mult);
  }
  context->dispatch(kernel, numWorkgroups, 1, 1, workgroupSize, 1, 1);
}

void RooflineSweepBench::Teardown() {
  if (context) {
    if (kernel) context->releaseKernel(kernel);
    if (inputBuffer) context->releaseBuffer(inputBuffer);
    if (outputBuffer) context->releaseBuffer(outputBuffer);
    context = nullptr;
  }
  kernel = nullptr;
  inputBuffer = nullptr;
  outputBuffer = nullptr;
}

BenchmarkResult RooflineSweepBench::GetResult(uint32_t config_idx) const {
  if (config_idx >= configs.size() || numVec4 == 0) {
    return {0, 0.0};
  }
  const uint64_t totalFlops =
      static_cast<uint64_t>(numVec4) *
      static_cast<uint64_t>(configs[config_idx].flopsPerVec4);
  return {totalFlops, 0.0};
}

bool RooflineSweepBench::ValidateResults(uint32_t config_idx) const {
  if (!context || !outputBuffer || config_idx >= configs.size() || numVec4 == 0) {
    return false;
  }
  const auto &cfg = configs[config_idx];
  auto evalExpected = [&](float v) -> float {
    if (cfg.mode == 1u) {
      return std::fma(v, kMult, v);
    }
    if (cfg.mode == 2u) {
      float a0 = std::fma(v, kMult, v);
      float a1 = std::fma(v + 0.125f, kMult, v);
      return a0 + a1;
    }
    float a0 = v;
    float a1 = v + 0.125f;
    float a2 = v + 0.250f;
    float a3 = v + 0.375f;
    for (uint32_t it = 0u; it < cfg.fmaBlocks; ++it) {
      a0 = std::fma(kMult, a0, a0);
      a1 = std::fma(kMult, a1, a1);
      a2 = std::fma(kMult, a2, a2);
      a3 = std::fma(kMult, a3, a3);
    }
    return (a0 + a1) + (a2 + a3);
  };

  try {
    // Spot-check both the head and tail of the output buffer.
    constexpr size_t kSampleFloats = 64u;
    std::vector<float> head(kSampleFloats, 0.0f);
    std::vector<float> tail(kSampleFloats, 0.0f);
    const size_t tailOffBytes = bufferBytes - kSampleFloats * sizeof(float);
    context->readBuffer(outputBuffer, 0, kSampleFloats * sizeof(float), head.data());
    context->readBuffer(outputBuffer, tailOffBytes, kSampleFloats * sizeof(float), tail.data());

    for (size_t i = 0; i < kSampleFloats; ++i) {
      const float vHead = 1.0f + static_cast<float>(i & 63u) * 0.015625f;
      const float expHead = evalExpected(vHead);
      if (!std::isfinite(head[i]) || std::fabs(head[i] - expHead) > 1e-3f) {
        return false;
      }
      const size_t tailIdx = (tailOffBytes / sizeof(float)) + i;
      const float vTail = 1.0f + static_cast<float>(tailIdx & 63u) * 0.015625f;
      const float expTail = evalExpected(vTail);
      if (!std::isfinite(tail[i]) || std::fabs(tail[i] - expTail) > 1e-3f) {
        return false;
      }
    }
    return true;
  } catch (...) {
    return false;
  }
}
