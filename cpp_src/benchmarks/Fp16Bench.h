#pragma once

#include "benchmarks/IBenchmark.h"
#include "core/IComputeContext.h"
#include <cstdint>

class Fp16Bench : public IBenchmark {
public:
  const char *GetName() const override { return "FP16"; }
  std::vector<std::string> GetAliases() const override {
    return {"f16", "half"};
  }
  bool IsSupported(const DeviceInfo &info,
                   IComputeContext *context = nullptr) const override;
  std::string GetSupportNote() const override {
    return "shaderFloat16 hardware feature not enabled (device does not support native 16-bit floating point)";
  }
  std::string GetSupportNote(const DeviceInfo &info,
                             IComputeContext *context = nullptr) const override {
    (void)info;
    if (context && context->getBackend() == ComputeBackend::ROCm) {
      return "Native FP16 (half-precision) compute not supported on this ROCm device";
    }
    if (context && context->getBackend() == ComputeBackend::OpenCL) {
      return "cl_khr_fp16 half-precision extension not supported on this OpenCL device";
    }
    return "shaderFloat16 hardware feature not enabled (device does not support native 16-bit floating point)";
  }
  SupportLimitation GetSupportLimitation() const override {
    return SupportLimitation::kHardware;
  }
  SupportLimitation GetSupportLimitation(const DeviceInfo &info,
                                         IComputeContext *context = nullptr) const override {
    (void)info;
    (void)context;
    return SupportLimitation::kHardware;
  }
  using IBenchmark::GetConfigSupportNote;
  std::string GetConfigSupportNote(uint32_t config_idx,
                                   const DeviceInfo &info,
                                   IComputeContext *context = nullptr) const override {
    if (config_idx == 1) {
      if (context && context->getBackend() == ComputeBackend::OpenCL) {
        return "Cooperative matrix / WMMA not supported in OpenCL API";
      }
      if (!info.cooperativeMatrixSupport) {
        if (context && context->getBackend() == ComputeBackend::ROCm) {
          return "ROCm FP16 WMMA / MFMA matrix instructions not supported on this GPU";
        }
        return "VK_KHR_cooperative_matrix extension not supported on this GPU/driver";
      }
    }
    return GetSupportNote(info, context);
  }
  SupportLimitation GetConfigSupportLimitation(uint32_t config_idx) const override {
    return GetSupportLimitation();
  }
  SupportLimitation GetConfigSupportLimitation(uint32_t config_idx,
                                               const DeviceInfo &info,
                                               IComputeContext *context = nullptr) const override {
    if (config_idx == 1) {
      if (context && context->getBackend() == ComputeBackend::OpenCL) return SupportLimitation::kApi;
      if (!info.cooperativeMatrixSupport) return SupportLimitation::kHardware;
    }
    return GetSupportLimitation(info, context);
  }
  bool IsConfigSupported(uint32_t config_idx) const override {
    if (config_idx == 0) return true;
    return matrixKernel != nullptr;
  }
  bool IsConfigSupported(uint32_t config_idx, const DeviceInfo &info,
                         IComputeContext *context = nullptr) const override {
    if (!IsSupported(info, context)) return false;
    if (config_idx == 0) return true;
    if (context && context->getBackend() == ComputeBackend::OpenCL) return false;
    return info.cooperativeMatrixSupport;
  }
  void Setup(IComputeContext &context, const std::string &kernel_dir) override;
  void Run(uint32_t config_idx = 0) override;
  void Teardown() override;
  bool SupportsWorkScaling(uint32_t config_idx = 0) const override { (void)config_idx; return true; }
  BenchmarkResult GetResult(uint32_t config_idx = 0) const override;
  bool ValidateResults(uint32_t config_idx = 0) const override;
  const char *GetComponent(uint32_t config_idx = 0) const override {
    return "Compute";
  }
  const char *GetSubCategory(uint32_t config_idx = 0) const override {
    return "FP16";
  }
  int GetSortWeight() const override { return 30; }
  uint32_t GetNumConfigs() const override { return 2; }
  virtual uint32_t GetExpectedKernelCount() const override { return 2; }
  using IBenchmark::GetConfigName;
  std::string GetConfigName(uint32_t config_idx) const override {
    return config_idx == 0 ? "Vector" : "Matrix";
  }
  using IBenchmark::GetDescription;
  const char *GetDescription() const override {
    return "Half-precision IEEE 754 binary16 throughput across packed f16vec2/f16vec4 VALU and Cooperative Matrix / WMMA / MFMA cores.";
  }
  const char *GetDescription(uint32_t config_idx) const override {
    return config_idx == 0
               ? "Half-precision IEEE 754 binary16 throughput across packed FP16 (f16vec4 / half2) VALU FMA instructions."
               : "Half-precision IEEE 754 binary16 matrix multiply-accumulate throughput across Cooperative Matrix / WMMA / MFMA cores.";
  }
  const char *GetDescription(uint32_t config_idx, const DeviceInfo &info,
                             IComputeContext *context = nullptr) const override {
    (void)info;
    if (context && context->getBackend() == ComputeBackend::ROCm) {
      return config_idx == 0
                 ? "Half-precision IEEE 754 binary16 throughput across packed half2 VALU FMA instructions."
                 : "Half-precision IEEE 754 binary16 matrix multiply-accumulate throughput across WMMA / MFMA matrix cores.";
    }
    if (context && context->getBackend() == ComputeBackend::Vulkan) {
      return config_idx == 0
                 ? "Half-precision IEEE 754 binary16 throughput across packed f16vec4 VALU FMA instructions."
                 : "Half-precision IEEE 754 binary16 matrix multiply-accumulate throughput via VK_KHR_cooperative_matrix.";
    }
    return GetDescription(config_idx);
  }
  using IBenchmark::GetExplanation;
  BenchmarkExplanation GetExplanation(uint32_t config_idx = 0) const override {
    if (config_idx == 0u) {
      return {
        "Peak 16-bit half-precision (FP16) packed vector ALU throughput inside standard shader cores.",
        "Modern games use FP16 rapid-packed math for post-processing, volumetric lighting, color grading, and mobile/console-ported shaders to double math rate and halve VGPR register pressure.",
        "Register-resident compute shader executing packed f16vec4 / half2 FMA chains across all CUs."
      };
    }
    return {
      "Peak FP16 tensor/matrix-core throughput (WMMA / MFMA / Cooperative Matrix) for dense 16x16 matrix multiplies.",
      "Drives AI upscalers (FSR, DLSS, XeSS), real-time ray-tracing denoisers, frame generation, and in-game neural inference.",
      "Subgroup-cooperative 16x16x16 FP16 matrix multiply-accumulate (D = A * B + C) loops in registers."
    };
  }
  BenchmarkExplanation GetExplanation(uint32_t config_idx, const DeviceInfo &info,
                                      IComputeContext *context = nullptr) const override {
    (void)info;
    BenchmarkExplanation e = GetExplanation(config_idx);
    if (context && context->getBackend() == ComputeBackend::ROCm) {
      e.method = (config_idx == 0u)
          ? "Register-resident HIP kernel executing packed half2 VALU FMA chains across all CUs."
          : "Register-resident HIP kernel executing native FP16 WMMA / MFMA matrix-core tiles.";
    } else if (context && context->getBackend() == ComputeBackend::Vulkan) {
      e.method = (config_idx == 0u)
          ? "Register-resident Vulkan compute shader executing packed f16vec4 FMA chains."
          : "Vulkan VK_KHR_cooperative_matrix compute shader executing 16x16x16 FP16 tensor tiles.";
    }
    return e;
  }
  double GetOperationalIntensity(uint32_t config_idx = 0) const override {
    if (config_idx == 0u) {
      const double iters = (context && context->getBackend() == ComputeBackend::OpenCL)
          ? 16384.0
          : 65536.0;
      return (iters * 128.0) / 16.0; // 8 B read + 8 B write = 16 B per thread
    }
    const double flops = 32768.0 * (2.0 * tileM * tileN * tileK);
    const double bytes = static_cast<double>(tileM * tileK + tileK * tileN) * 2.0 +
                         static_cast<double>(tileM * tileN) * 4.0;
    return (bytes > 0.0) ? (flops / bytes) : 0.0;
  }

private:
  template <typename Tag> friend struct ::gpubench::test::TestBody;
  IComputeContext *context = nullptr;
  ComputeKernel vectorKernel = nullptr;
  ComputeKernel matrixKernel = nullptr;
  ComputeBuffer buffer = nullptr;
  ComputeBuffer matrixInputBuffer = nullptr;
  ComputeBuffer matrixBuffer = nullptr;
  uint32_t tileM = 16;
  uint32_t tileN = 16;
  uint32_t tileK = 16;
  uint32_t matrixBlockX = 32;
};
