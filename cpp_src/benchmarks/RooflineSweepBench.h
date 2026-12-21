#pragma once

#include "IBenchmark.h"
#include <cstdint>
#include <string>
#include <vector>

class RooflineSweepBench : public IBenchmark {
public:
  RooflineSweepBench();
  ~RooflineSweepBench() override { Teardown(); }

  const char *GetName() const override { return "Roofline Sweep"; }
  std::vector<std::string> GetAliases() const override {
    return {"rooflinesweep", "roofline_sweep", "oisweep", "oi_sweep", "ridge"};
  }
  const char *GetMetric() const override { return "GFLOPS"; }
  const char *GetComponent(uint32_t /*config_idx*/ = 0) const override {
    return "Compute";
  }
  const char *GetSubCategory(uint32_t /*config_idx*/ = 0) const override {
    return "Empirical Roofline Sweep";
  }
  int GetSortWeight() const override { return 48; }
  uint32_t GetExpectedKernelCount() const override { return 1; }
  bool RequiresInterIterationBarrier(uint32_t /*config_idx*/ = 0) const override {
    return true;
  }

  bool IsSupported(const DeviceInfo &info,
                   IComputeContext *context = nullptr) const override;
  std::string GetSupportNote(const DeviceInfo &info,
                             IComputeContext *context = nullptr) const override;

  uint32_t GetNumConfigs() const override {
    return static_cast<uint32_t>(configs.size());
  }
  std::string GetConfigName(uint32_t config_idx) const override;
  const char *GetDescription() const override {
    return "Operational-intensity sweep (0.25 to 1024 FLOP/B) streaming beyond L3 cache to trace the empirical memory-to-compute roofline knee.";
  }
  const char *GetDescription(uint32_t config_idx) const override;
  BenchmarkExplanation GetExplanation(uint32_t config_idx = 0) const override;
  double GetOperationalIntensity(uint32_t config_idx = 0) const override;

  void Setup(IComputeContext &context, const std::string &kernel_dir) override;
  void Run(uint32_t config_idx = 0) override;
  void Teardown() override;
  BenchmarkResult GetResult(uint32_t config_idx = 0) const override;
  bool ValidateResults(uint32_t config_idx = 0) const override;

private:
  struct SweepConfig {
    std::string label;
    uint32_t fmaBlocks = 0; // loop iterations of 4x vec4 FMAs (32 FLOPs/iter)
    uint32_t mode = 0;      // 0 = loop fmaBlocks, 1 = 1 vec4 FMA (8 FLOPs), 2 = 2 vec4 FMAs (16 FLOPs)
    double flopsPerVec4 = 0.0;
    double oiFlopPerByte = 0.0;
  };

  IComputeContext *context = nullptr;
  ComputeKernel kernel = nullptr;
  ComputeBuffer inputBuffer = nullptr;
  ComputeBuffer outputBuffer = nullptr;
  uint32_t numVec4 = 0;
  uint32_t numWorkgroups = 0;
  uint32_t workgroupSize = 256;
  size_t bufferBytes = 0;
  std::vector<SweepConfig> configs;
  static constexpr float kMult = 1e-4f;
};
