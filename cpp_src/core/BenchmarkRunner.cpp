#include "core/BenchmarkRunner.h"
#include "benchmarks/CacheBench.h"
#include "benchmarks/Fp16Bench.h"
#include "benchmarks/Bf16Bench.h"
#include "benchmarks/Fp32Bench.h"
#include "benchmarks/DualIssueBench.h"
#include "benchmarks/Fp4Bench.h"
#include "benchmarks/Fp64Bench.h"
#include "benchmarks/Fp8Bench.h"
#include "benchmarks/Int4Bench.h"
#include "benchmarks/Int8Bench.h"
#include "benchmarks/MemBandwidthBench.h"
#include "benchmarks/PixelFillRateBench.h"
#include "benchmarks/RayAnyHitBench.h"
#include "benchmarks/RayASBuildBench.h"
#include "benchmarks/RayDivergenceBench.h"
#include "benchmarks/RayPayloadBench.h"
#include "benchmarks/RayProceduralBench.h"
#include "benchmarks/RayIntersectBench.h"
#include "benchmarks/RayRawTraversalBench.h"
#include "benchmarks/RaySchedulingBench.h"
#include "benchmarks/SysMemBandwidthBench.h"
#include "benchmarks/SysMemLatencyBench.h"
#include "benchmarks/CacheLatencyCurveBench.h"
#include "benchmarks/LdsBankConflictBench.h"
#include "benchmarks/InShaderIndirectBench.h"
#include "benchmarks/InterconnectBench.h"
#include "benchmarks/AsyncOverlapBench.h"
#include "benchmarks/SparseMatrixBench.h"
#include "benchmarks/CoopVectorBench.h"
#include "benchmarks/RooflineSweepBench.h"
#ifdef GPUBENCH_ENABLE_EXPERIMENTAL_WORKGRAPHS
#include "benchmarks/WorkGraphsBench.h"
#endif
#include "benchmarks/RayOMMBench.h"
#include "core/VulkanContext.h"
#include <iomanip>

static std::vector<int> g_targetConfigs;

void SetRunnerTargetConfigs(const std::vector<int> &configs) {
  g_targetConfigs = configs;
}
#include "core/ComputeBackendFactory.h"
#include "core/ResultFormatter.h"
#include "utils/KernelPath.h"
#include "utils/SleepInhibitor.h"
#include "utils/HardwareTelemetry.h"
#include "benchmarks/Fp6Bench.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <iostream>
#include <locale>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#ifdef _WIN32
#include <io.h>
#define isatty _isatty
#define fileno _fileno
#else
#include <unistd.h>
#endif

// Helper function to create a shuffled index array forming a single Hamiltonian cycle for pointer chasing
std::vector<uint32_t> create_shuffled_indices(size_t size) {
  if (size == 0) return {};
  if (size == 1) return {0};
  std::vector<uint32_t> perm(size);
  std::iota(perm.begin(), perm.end(), 0);
  std::mt19937 g(1337); // Use a fixed seed for reproducibility
  std::shuffle(perm.begin(), perm.end(), g);
  std::vector<uint32_t> indices(size);
  for (size_t i = 0; i < size - 1; ++i) {
    indices[perm[i]] = perm[i + 1];
  }
  indices[perm[size - 1]] = perm[0];
  return indices;
}

BenchmarkRunner::BenchmarkRunner(const std::vector<IComputeContext *> &contexts,
                                 bool verbose, bool debug, bool dumpGeometry,
                                 bool dumpRenders, const std::string &scene)
    : contexts(contexts), verbose(verbose), debug(debug),
      dumpGeometry(dumpGeometry), dumpRenders(dumpRenders), sceneName(scene) {
  for (auto *context : contexts) {
    context->setVerbose(verbose);
  }
  discoverBenchmarks();
  formatter = std::make_unique<ResultFormatter>();
}

BenchmarkRunner::~BenchmarkRunner() {}

void BenchmarkRunner::setBounceDepth(uint32_t b) {
  bounceDepth = b;
  for (auto &bench : benchmarks) {
    if (auto *rs = dynamic_cast<RaySchedulingBench *>(bench.get())) {
      rs->SetBounceDepth(b);
    }
  }
}

void BenchmarkRunner::setSamplesPerPixel(uint32_t spp) {
  samplesPerPixel = std::clamp(spp, 1u, 256u);
  for (auto &bench : benchmarks) {
    if (auto *rs = dynamic_cast<RaySchedulingBench *>(bench.get())) {
      rs->SetSamplesPerPixel(samplesPerPixel);
    }
  }
}

void BenchmarkRunner::setVerifyParity(bool enable) {
  verifyParity = enable;
  for (auto &bench : benchmarks) {
    if (auto *rs = dynamic_cast<RaySchedulingBench *>(bench.get())) {
      rs->SetVerifyParity(enable);
    }
  }
}

void BenchmarkRunner::setCaptureGpuPreviews(bool enable) {
  captureGpuPreviews = enable;
  for (auto &bench : benchmarks) {
    if (auto *rs = dynamic_cast<RaySchedulingBench *>(bench.get())) {
      rs->SetCaptureGpuPreviews(enable);
    }
  }
}

void BenchmarkRunner::setShowPower(bool p) {
  if (formatter) formatter->setShowPower(p);
}

void BenchmarkRunner::setShowTelemetry(bool t) {
  if (formatter) formatter->setShowTelemetry(t);
}

std::vector<std::string> BenchmarkRunner::getAvailableBenchmarks() const {
  std::vector<std::string> names;
  for (const auto &bench : benchmarks) {
    std::string name = bench->GetName();
    if (dynamic_cast<RaySchedulingBench *>(bench.get())) {
      name = "RayScheduling";
    }
    if (std::find(names.begin(), names.end(), name) == names.end()) {
      names.push_back(name);
    }
  }
  return names;
}

std::vector<BenchmarkGroupInfo> BenchmarkRunner::getAvailableGroups() const {
  std::vector<BenchmarkGroupInfo> groups = {
    {"Compute", "compute", {"comp"}, "Vector, matrix, sparse, and neural shading compute arithmetic", {}},
    {"Memory", "memory", {"mem", "cache"}, "Device memory, PCIe/ReBAR/P2P interconnect, and cache hierarchy", {}},
    {"Graphics", "graphics", {"gfx"}, "Complete 3D graphics rendering pipelines (combines Raster and Ray Tracing)", {}},
    {"Raster", "raster", {"rop", "rasterization"}, "Fixed-function rasterization and ROP pixel/blend fill rates (subset of Graphics)", {}},
    {"Ray Tracing", "raytracing", {"rt", "ray", "ray tracing", "ray_tracing"}, "Hardware BVH traversal, Opacity Micromaps, intersection, and scheduling architectures", {}},
    {"Scheduling", "scheduling", {"sched"}, "Multi-queue concurrency, async compute/copy overlap, and GPU-driven indirect scheduling", {}},
    {"System", "system", {"sys", "host"}, "Host system memory bandwidth and latency", {}}
  };

  for (const auto &bench : benchmarks) {
    std::string comp = bench->GetComponent();
    std::string name = bench->GetName();
    if (dynamic_cast<RaySchedulingBench *>(bench.get())) {
      name = "RayScheduling";
    }
    if (!bench->IsDeviceDependent() || comp == "System") {
      if (std::find(groups[6].benchmarks.begin(), groups[6].benchmarks.end(), name) == groups[6].benchmarks.end())
        groups[6].benchmarks.push_back(name);
    } else if (comp == "Compute") {
      if (std::find(groups[0].benchmarks.begin(), groups[0].benchmarks.end(), name) == groups[0].benchmarks.end())
        groups[0].benchmarks.push_back(name);
    } else if (comp == "Memory") {
      if (std::find(groups[1].benchmarks.begin(), groups[1].benchmarks.end(), name) == groups[1].benchmarks.end())
        groups[1].benchmarks.push_back(name);
    } else if (comp == "Ray Tracing") {
      if (std::find(groups[2].benchmarks.begin(), groups[2].benchmarks.end(), name) == groups[2].benchmarks.end())
        groups[2].benchmarks.push_back(name);
      if (std::find(groups[4].benchmarks.begin(), groups[4].benchmarks.end(), name) == groups[4].benchmarks.end())
        groups[4].benchmarks.push_back(name);
    } else if (comp == "Graphics" || comp == "Raster") {
      if (std::find(groups[2].benchmarks.begin(), groups[2].benchmarks.end(), name) == groups[2].benchmarks.end())
        groups[2].benchmarks.push_back(name);
      if (std::find(groups[3].benchmarks.begin(), groups[3].benchmarks.end(), name) == groups[3].benchmarks.end())
        groups[3].benchmarks.push_back(name);
    } else if (comp == "Scheduling") {
      if (std::find(groups[5].benchmarks.begin(), groups[5].benchmarks.end(), name) == groups[5].benchmarks.end())
        groups[5].benchmarks.push_back(name);
    }
  }

  return groups;
}

std::vector<std::string> BenchmarkRunner::expandGroups(const std::vector<std::string> &inputs) const {
  auto normalize = [](const std::string &s) {
    std::string out;
    for (char c : s) {
      if (c != ' ' && c != '_' && c != '-') {
        out.push_back(std::tolower(static_cast<unsigned char>(c)));
      }
    }
    return out;
  };

  auto groups = getAvailableGroups();
  std::vector<std::string> expanded;

  for (const auto &input : inputs) {
    std::string normInput = normalize(input);
    if (normInput.empty()) continue;

    bool matchesExactBench = false;
    for (const auto &bench : benchmarks) {
      if (normalize(bench->GetName()) == normInput) {
        matchesExactBench = true;
        break;
      }
      if (dynamic_cast<RaySchedulingBench *>(bench.get()) && (normInput == "rayscheduling" || normInput == "rayexecutionparadigm")) {
        matchesExactBench = true;
        break;
      }
    }

    bool isGroup = false;
    if (!matchesExactBench) {
      if (normInput == "all") {
        isGroup = true;
        for (const auto &grp : groups) {
          for (const auto &benchName : grp.benchmarks) {
            if (std::find(expanded.begin(), expanded.end(), benchName) == expanded.end()) {
              expanded.push_back(benchName);
            }
          }
        }
      } else {
        for (const auto &grp : groups) {
          if (normalize(grp.id) == normInput || normalize(grp.name) == normInput) {
            isGroup = true;
          } else {
            for (const auto &alias : grp.aliases) {
              if (normalize(alias) == normInput) {
                isGroup = true;
                break;
              }
            }
          }

          if (isGroup) {
            for (const auto &benchName : grp.benchmarks) {
              if (std::find(expanded.begin(), expanded.end(), benchName) == expanded.end()) {
                expanded.push_back(benchName);
              }
            }
            break;
          }
        }
      }
    }

    if (!isGroup) {
      if (std::find(expanded.begin(), expanded.end(), input) == expanded.end()) {
        expanded.push_back(input);
      }
    }
  }

  return expanded;
}

const std::vector<ResultData>& BenchmarkRunner::getResults() const {
  return formatter->getResults();
}

void BenchmarkRunner::discoverBenchmarks() {
  benchmarks.push_back(std::make_unique<Fp64Bench>());
  benchmarks.push_back(std::make_unique<Fp32Bench>());
  benchmarks.push_back(std::make_unique<DualIssueBench>());
  benchmarks.push_back(std::make_unique<LdsBankConflictBench>());
  benchmarks.push_back(std::make_unique<InShaderIndirectBench>());
#ifdef GPUBENCH_ENABLE_EXPERIMENTAL_WORKGRAPHS
  benchmarks.push_back(std::make_unique<WorkGraphsBench>());
#endif
  benchmarks.push_back(std::make_unique<AsyncOverlapBench>());
  benchmarks.push_back(std::make_unique<Fp16Bench>());
  benchmarks.push_back(std::make_unique<Bf16Bench>());
  benchmarks.push_back(std::make_unique<Fp8Bench>());
  benchmarks.push_back(std::make_unique<Fp6Bench>());
  benchmarks.push_back(std::make_unique<Fp4Bench>());
  benchmarks.push_back(std::make_unique<Int8Bench>());
  benchmarks.push_back(std::make_unique<Int4Bench>());
  benchmarks.push_back(std::make_unique<SparseMatrixBench>());
  benchmarks.push_back(std::make_unique<CoopVectorBench>());
  benchmarks.push_back(std::make_unique<RooflineSweepBench>());
  benchmarks.push_back(std::make_unique<MemBandwidthBench>());
  benchmarks.push_back(std::make_unique<InterconnectBench>());
  benchmarks.push_back(std::make_unique<PixelFillRateBench>());
  benchmarks.push_back(std::make_unique<SysMemBandwidthBench>());
  benchmarks.push_back(std::make_unique<SysMemLatencyBench>());
  // Ray Tracing Acceleration (Real-World Pipeline Order: AS Build -> Primary Rays/Intersection -> OMM -> Ray Scheduling -> Secondary Rays/Divergence -> Payload Pressure)
  benchmarks.push_back(std::make_unique<RayRawTraversalBench>());
  benchmarks.push_back(std::make_unique<RayASBuildBench>());
  benchmarks.push_back(std::make_unique<RayIntersectBench>());
  benchmarks.push_back(std::make_unique<RayAnyHitBench>());
  benchmarks.push_back(std::make_unique<RayOMMBench>());
  benchmarks.push_back(std::make_unique<RayProceduralBench>());
  auto addRayScene = [&](RaySchedulingBench::SceneType sType) {
    auto sc = std::make_unique<RaySchedulingBench>(sType);
    sc->SetBounceDepth(bounceDepth);
    sc->SetSamplesPerPixel(samplesPerPixel);
    sc->SetDumpRenders(dumpRenders || verifyParity);
    sc->SetCaptureGpuPreviews(captureGpuPreviews);
    sc->SetVerifyParity(verifyParity);
    benchmarks.push_back(std::move(sc));
  };
  if (sceneName == "outdoor" || sceneName == "landscape") {
    addRayScene(RaySchedulingBench::SceneType::OutdoorLandscape);
  } else if (sceneName == "forest" || sceneName == "aaa_forest" || sceneName == "foliage") {
    addRayScene(RaySchedulingBench::SceneType::AAAOutdoorForest);
  } else if (sceneName == "showroom" || sceneName == "studio" || sceneName == "car") {
    addRayScene(RaySchedulingBench::SceneType::Showroom);
  } else if (sceneName == "indoor" || sceneName == "sponza") {
    addRayScene(RaySchedulingBench::SceneType::IndoorAtrium);
  } else {
    addRayScene(RaySchedulingBench::SceneType::Showroom);
    addRayScene(RaySchedulingBench::SceneType::IndoorAtrium);
    addRayScene(RaySchedulingBench::SceneType::OutdoorLandscape);
    addRayScene(RaySchedulingBench::SceneType::AAAOutdoorForest);
  }
  benchmarks.push_back(std::make_unique<RayDivergenceBench>());
  benchmarks.push_back(std::make_unique<RayPayloadBench>());

  // Cache Bandwidth
  const size_t l0_size = 16 * 1024;        // 16 KB L0 cache
  const size_t l1_size = 128 * 1024;       // 128 KB L1 cache
  const size_t l2_size = 4 * 1024 * 1024;  // 4 MB L2 fallback (dynamically scaled from l2CacheSize)
  const size_t l3_size = 64 * 1024 * 1024; // 64 MB L3 fallback (dynamically scaled from l3CacheSize)

  benchmarks.push_back(std::make_unique<CacheBench>(
      "L0 Cache Bandwidth", "GB/s", l0_size, "cache_bw_robust",
      std::vector<uint32_t>{},
      std::vector<std::string>{"l0b", "l0bw", "l0_cache_bandwidth", "l0-cache-bandwidth", "l0_vector_cache_bandwidth", "cachebw", "cache_bw"}, 0));

  benchmarks.push_back(std::make_unique<CacheBench>(
      "L1 Cache Bandwidth", "GB/s", l1_size, "cache_bw_robust",
      std::vector<uint32_t>{},
      std::vector<std::string>{"l1b", "l1bw", "l1_cache_bandwidth", "l1-cache-bandwidth", "cachebw", "cache_bw"}, 1));

  benchmarks.push_back(std::make_unique<CacheBench>(
      "L2 Cache Bandwidth", "GB/s", l2_size, "cache_bw_robust",
      std::vector<uint32_t>{},
      std::vector<std::string>{"l2b", "l2bw", "l2_cache_bandwidth", "l2-cache-bandwidth", "cachebw", "cache_bw"}, 2));

  benchmarks.push_back(std::make_unique<CacheBench>(
      "L3 Cache Bandwidth", "GB/s", l3_size, "cache_bw_robust",
      std::vector<uint32_t>{},
      std::vector<std::string>{"l3b", "l3bw", "l3_cache_bandwidth", "l3-cache-bandwidth", "cachebw", "cache_bw"}, 3));

  // Cache Latency
  benchmarks.push_back(std::make_unique<CacheBench>(
      "L0 Vector Cache Latency (16 KB)", "ns", l0_size, "l0_cache_latency",
      std::vector<uint32_t>{},
      std::vector<std::string>{"l0l", "l0", "l0_cache_latency", "l0-cache-latency", "l0-latency", "l0cache"}, 0));
  benchmarks.push_back(std::make_unique<CacheLatencyCurveBench>());
  // L1, L2, and L3 cache latency tests temporarily disabled due to memory prefetcher & measurement volatility
  /*
  benchmarks.push_back(std::make_unique<CacheBench>(
      "L1 Cache Latency", "ns", l1_size, "cache_latency",
      create_shuffled_indices(l1_size / sizeof(uint32_t)),
      std::vector<std::string>{"l1l"}, 1));
  benchmarks.push_back(std::make_unique<CacheBench>(
      "L2 Cache Latency", "ns", l2_size, "cache_latency",
      create_shuffled_indices(l2_size / sizeof(uint32_t)),
      std::vector<std::string>{"l2l"}, 2));
  benchmarks.push_back(std::make_unique<CacheBench>(
      "L3 Cache Latency", "ns", l3_size, "cache_latency",
      create_shuffled_indices(l3_size / sizeof(uint32_t)),
      std::vector<std::string>{"l3l"}, 3));
  */
}

struct BenchmarkResultRow {
  std::string testName;
  double performance;
  std::string unit;
};

// Helper to lowercase a string
static std::string to_lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return s;
}

// Strip any parenthesized scene suffix (e.g. "RayScheduling (Indoor Atrium)" -> "RayScheduling")
static std::string stripSceneSuffix(const std::string &name) {
  size_t p = name.find(" (");
  if (p != std::string::npos) {
    return name.substr(0, p);
  }
  return name;
}

static bool matchesWorkloadFilter(const std::vector<std::string> &workloadFilter,
                                  const std::string &bName,
                                  const std::string &cName,
                                  const std::string &defaultCName,
                                  const std::string &fullTaskName,
                                  uint32_t cfgIdx,
                                  size_t *outRank = nullptr) {
  const std::string keyIndex = bName + "#" + std::to_string(cfgIdx);
  const std::string baseBenchName = stripSceneSuffix(bName);
  const std::string baseKeyIndex = baseBenchName + "#" + std::to_string(cfgIdx);

  std::string defaultFullName = bName;
  if (defaultCName.rfind(bName, 0) == 0) {
    defaultFullName = defaultCName;
  } else if (!defaultCName.empty()) {
    defaultFullName += " (" + defaultCName + ")";
  }

  for (size_t fi = 0; fi < workloadFilter.size(); ++fi) {
    const auto &filt = workloadFilter[fi];
    if (filt == baseBenchName || filt == bName || filt == baseKeyIndex ||
        filt == keyIndex || (!cName.empty() && filt == cName) ||
        (!defaultCName.empty() && filt == defaultCName) ||
        filt == fullTaskName || filt == defaultFullName) {
      if (outRank) {
        *outRank = fi;
      }
      return true;
    }
  }
  return false;
}

// Case-insensitive, delimiter-agnostic exact benchmark matching
static bool benchmarkMatches(const IBenchmark *bench, const std::string &run_name) {
  auto normalize = [](const std::string &s) {
    std::string out;
    for (char c : s) {
      if (c != ' ' && c != '_' && c != '-') {
        out.push_back(std::tolower(static_cast<unsigned char>(c)));
      }
    }
    return out;
  };

  std::string normRun = normalize(run_name);
  if (normRun.empty()) return false;

  std::string benchName = bench->GetName();
  if (normalize(benchName) == normRun) return true;

  if (benchName == "Performance") {
    std::string decorated = benchName + " (" + bench->GetSubCategory() + ")";
    if (normalize(decorated) == normRun) return true;
  }

  for (const auto &alias : bench->GetAliases()) {
    if (normalize(alias) == normRun) return true;
  }

  // Ray Scheduling benchmark alias & prefix matching
  if (dynamic_cast<const RaySchedulingBench *>(bench)) {
    if (normRun == "rayscheduling" || normRun == "rayexecutionparadigm") {
      return true;
    }
    // Also match legacy scene-qualified monikers (e.g. "rayschedulingindooratrium")
    if (normRun.rfind("rayscheduling", 0) == 0) {
      return true;
    }
  }

  // Cache benchmark alias & general cache matching
  if (dynamic_cast<const CacheBench *>(bench)) {
    if (normRun == "cache" || normRun == "caches") {
      return true;
    }
    const std::string metric = bench->GetMetric();
    if (metric == "ns" && (normRun == "cachelatency" || normRun == "cachelat")) {
      return true;
    }
    if (metric == "GB/s" && (normRun == "cachebw" || normRun == "cachebandwidth")) {
      return true;
    }
  }

  return false;
}

void BenchmarkRunner::printBanner() {
  std::cout
      << "==============================================================="
         "================="
      << std::endl;
  std::cout
      << "   ______ ______  _    _  ____   ______  _   _   _____  _    _"
      << std::endl;
  std::cout
      << "  |  ____|  __  || |  | ||  _ \\ |  ____|| \\ | | / ____|| |  | |"
      << std::endl;
  std::cout
      << "  | |  __| |__) || |  | || |_) || |____ |  \\| || |     | |__| |"
      << std::endl;
  std::cout
      << "  | | |_ |  ___/ | |  | ||  _ < |  ____|| . ` || |     |  __  |"
      << std::endl;
  std::cout
      << "  | |__| | |     | |__| || |_) || |____ | |\\  || |____ | |  | |"
      << std::endl;
  std::cout
      << "  \\______|_|      \\____/ |____/ |______||_| \\_| \\_____||_|  |_|"
      << std::endl;
  std::cout
      << "==============================================================="
         "================="
      << std::endl;
  std::cout << std::endl;
}

void BenchmarkRunner::initRunConfig(const std::vector<std::string> &benchmarks_to_run) {
  if (runConfigInitialized)
    return;
  runConfigInitialized = true;

  effective_benchmarks = expandGroups(benchmarks_to_run);
  lower_benchmarks_to_run.clear();
  for (const auto &b : effective_benchmarks) {
    lower_benchmarks_to_run.push_back(to_lower(b));
  }

  unmatchedBenchmarks.clear();
  numBenchmarksRun = 0;
  for (size_t i = 0; i < lower_benchmarks_to_run.size(); ++i) {
    const std::string &run_name = lower_benchmarks_to_run[i];
    bool matched = false;
    for (const auto &bench : benchmarks) {
      if (benchmarkMatches(bench.get(), run_name)) {
        matched = true;
        break;
      }
    }
    if (!matched) {
      unmatchedBenchmarks.push_back(effective_benchmarks[i]);
    }
  }
}

void BenchmarkRunner::runForContext(IComputeContext *context,
                                    const std::vector<std::string> &benchmarks_to_run) {
  if (!context || !context->isAvailable())
    return;

  utils::SleepInhibitor sleep_guard("Running GPU benchmarks");

  initRunConfig(benchmarks_to_run);

  if (verbose && !bannerPrinted) {
    printBanner();
    bannerPrinted = true;
  }

  context->setVerbose(verbose);
  context->setQuiet(quiet);

  try {
    DeviceInfo info = context->getCurrentDeviceInfo();
    if (verbose) {
      std::cout << " [Device " << context->getSelectedDeviceIndex() << "] "
                << info.name << " ("
                << ComputeBackendFactory::getBackendName(context->getBackend())
                << ")" << std::endl;
      std::cout << "  - VRAM:         "
                << static_cast<int>(std::round(info.memorySize /
                                               (1024.0 * 1024.0 * 1024.0)))
                << " GB" << std::endl;
      std::cout << "  - Subgroup:     " << info.subgroupSize << " threads"
                << std::endl;
      std::cout << "  - Shared Memory: "
                << (info.maxComputeSharedMemorySize / 1024) << " KB"
                << std::endl;
      if (context->getBackend() == ComputeBackend::Vulkan || info.rebarSupported || info.rebarSizeBytes > 0) {
        std::cout << "  - ReBAR:         "
                  << gpubench::formatRebarStatus(info.rebarSupported, info.rebarSizeBytes, info.isApu, true)
                  << std::endl;
      }
      std::cout << std::endl;
    }

    auto isSelected = [&](IBenchmark *b) {
      if (lower_benchmarks_to_run.empty())
        return true;
      for (const auto &run_name : lower_benchmarks_to_run) {
        if (benchmarkMatches(b, run_name))
          return true;
      }
      return false;
    };

    uint32_t totalKernels = 0;
    for (auto &bench : benchmarks) {
      if (isSelected(bench.get()) && bench->IsSupported(info, context) &&
          bench->IsDeviceDependent()) {
        totalKernels += bench->GetExpectedKernelCount();
      }
    }
    context->setExpectedKernelCount(totalKernels);

    bool hasVisualVerification = false;
    bool hasRayTracing = false;
    for (const auto &bench : benchmarks) {
      if (isSelected(bench.get()) && bench->IsSupported(info, context)) {
        if (bench->HasVisualVerification()) {
          hasVisualVerification = true;
        }
        if (dynamic_cast<RaySchedulingBench *>(bench.get()) != nullptr) {
          hasRayTracing = true;
        }
      }
    }

    uint32_t effectiveWidth = (renderWidth == 0) ? 3840 : renderWidth;
    uint32_t effectiveHeight = (renderHeight == 0) ? 2160 : renderHeight;

    if (!quiet && !verbose && !onResult) {
      std::string backendStr = ComputeBackendFactory::getBackendName(context->getBackend());
      int vramGb = static_cast<int>(std::round(info.memorySize / (1024.0 * 1024.0 * 1024.0)));
      std::string memLabel = info.isApu ? "GB Unified Memory" : "GB Dedicated VRAM";
      std::string rebarPlain;
      std::string rebarColored;
      if ((context->getBackend() == ComputeBackend::Vulkan || info.rebarSupported || info.rebarSizeBytes > 0) && !info.isApu) {
        std::string rStat = gpubench::formatRebarStatus(info.rebarSupported, info.rebarSizeBytes, info.isApu, true);
        rebarPlain = " | ReBAR: " + rStat;
        rebarColored = " | \033[1mReBAR\033[0m: " + std::string(info.rebarSupported ? "\033[32m" : "\033[33m") + rStat + "\033[0m";
      }
      std::string line1_plain = "Target Device : [GPU " + std::to_string(context->getSelectedDeviceIndex()) + "] " + info.name;
      std::string line2_plain = "Backend / API : " + backendStr + " | VRAM: " + std::to_string(vramGb) + " " + memLabel + rebarPlain;

      std::string resPreset = "";
      if (effectiveWidth == 7680 && effectiveHeight == 4320) resPreset = " (8K UHD)";
      else if (effectiveWidth == 3840 && effectiveHeight == 2160) resPreset = " (4K UHD)";
      else if (effectiveWidth == 2560 && effectiveHeight == 1440) resPreset = " (1440p QHD)";
      else if (effectiveWidth == 1920 && effectiveHeight == 1080) resPreset = " (1080p FHD)";
      else if (effectiveWidth == 1280 && effectiveHeight == 720) resPreset = " (720p HD)";
      else if (effectiveWidth == 1024 && effectiveHeight == 1024) resPreset = " (1024x1024 Square)";
      std::string line3_plain = "Resolution    : " + std::to_string(effectiveWidth) + "x" + std::to_string(effectiveHeight) + resPreset;

      std::string scLabel = sceneName;
      if (sceneName == "all") scLabel = "All Scenarios (Showroom, Atrium, Landscape, Forest)";
      else if (sceneName == "showroom") scLabel = "Showroom Studio";
      else if (sceneName == "indoor") scLabel = "Indoor Atrium";
      else if (sceneName == "outdoor") scLabel = "Outdoor Landscape";
      else if (sceneName == "forest" || sceneName == "aaa_forest") scLabel = "Open-World Forest";
      std::string line4_plain = "RT Scenario   : " + scLabel;

      auto utf8ColLen = [](const std::string &s) -> size_t {
        size_t len = 0;
        for (unsigned char ch : s) {
          if ((ch & 0xC0) != 0x80) len++;
        }
        return len;
      };
      size_t innerCardW = 74;
      if (utf8ColLen(line1_plain) > innerCardW) innerCardW = utf8ColLen(line1_plain);
      if (utf8ColLen(line2_plain) > innerCardW) innerCardW = utf8ColLen(line2_plain);
      if (utf8ColLen(line3_plain) > innerCardW) innerCardW = utf8ColLen(line3_plain);
      if (hasRayTracing && utf8ColLen(line4_plain) > innerCardW) innerCardW = utf8ColLen(line4_plain);

      size_t pad1 = (innerCardW > utf8ColLen(line1_plain)) ? (innerCardW - utf8ColLen(line1_plain)) : 0;
      size_t pad2 = (innerCardW > utf8ColLen(line2_plain)) ? (innerCardW - utf8ColLen(line2_plain)) : 0;
      size_t pad3 = (innerCardW > utf8ColLen(line3_plain)) ? (innerCardW - utf8ColLen(line3_plain)) : 0;
      size_t pad4 = (innerCardW > utf8ColLen(line4_plain)) ? (innerCardW - utf8ColLen(line4_plain)) : 0;

      std::string topTitle = "╭─ GPUBench v" + std::string(GPUBENCH_VERSION) + " ";
      size_t prefixLen = utf8ColLen(topTitle);
      size_t dashCount = (innerCardW + 2 > prefixLen) ? (innerCardW + 2 - prefixLen) : 10;

      std::cout << "\n\033[1m\033[36m" << topTitle;
      for (size_t d = 0; d < dashCount; ++d) std::cout << "─";
      std::cout << "╮\033[0m\n";

      std::cout << "\033[1m\033[36m│\033[0m \033[1mTarget Device\033[0m : [GPU " << context->getSelectedDeviceIndex() << "] \033[33m" << info.name << "\033[0m"
                << std::string(pad1, ' ') << " \033[1m\033[36m│\033[0m\n";
      std::cout << "\033[1m\033[36m│\033[0m \033[1mBackend / API\033[0m : \033[32m" << backendStr << "\033[0m | \033[1mVRAM\033[0m: \033[32m" << vramGb << " " << memLabel << "\033[0m"
                << rebarColored << std::string(pad2, ' ') << " \033[1m\033[36m│\033[0m\n";
      std::cout << "\033[1m\033[36m│\033[0m \033[1mResolution\033[0m    : \033[36m" << effectiveWidth << "x" << effectiveHeight << resPreset << "\033[0m"
                << std::string(pad3, ' ') << " \033[1m\033[36m│\033[0m\n";
      if (hasRayTracing) {
        std::cout << "\033[1m\033[36m│\033[0m \033[1mRT Scenario\033[0m   : \033[35m" << scLabel << "\033[0m"
                  << std::string(pad4, ' ') << " \033[1m\033[36m│\033[0m\n";
      }
      std::cout << "\033[1m\033[36m╰";
      for (size_t d = 0; d < innerCardW + 2; ++d) std::cout << "─";
      std::cout << "╯\033[0m\n\n";
    }

    GpuContentionInfo contention = HardwareTelemetry::checkContention(context->getSelectedDeviceIndex());
    if (contention.hasContention && !quiet) {
      size_t alertW = 76;
      for (const auto &reason : contention.reasons) {
        if (reason.length() + 4 > alertW) {
          alertW = reason.length() + 4;
        }
      }
      std::string headerPrefix = "╭─ ⚠ Background Hardware Contention Detected ";
      size_t headerPrefixCol = 44;
      size_t topDashes = (alertW > headerPrefixCol) ? (alertW - headerPrefixCol) : 4;
      std::cout << "\033[1;33m" << headerPrefix;
      for (size_t d = 0; d < topDashes; ++d) std::cout << "─";
      std::cout << "╮\n";
      std::string line1 = "Active background tasks or resident memory allocations were detected:";
      std::cout << "│ " << line1 << std::string(alertW > line1.length() + 1 ? alertW - line1.length() - 1 : 0, ' ') << "│\n";
      for (const auto &reason : contention.reasons) {
        std::string rContent = " • " + reason;
        std::cout << "│ " << rContent << std::string(alertW > rContent.length() + 1 ? alertW - rContent.length() - 1 : 0, ' ') << "│\n";
      }
      std::string line2 = "Benchmark throughput may be contaminated or throttled by background load.";
      std::string line3 = "For clean publication results, terminate active background LLMs or apps.";
      std::cout << "│ " << std::string(alertW - 1, ' ') << "│\n";
      std::cout << "│ " << line2 << std::string(alertW > line2.length() + 1 ? alertW - line2.length() - 1 : 0, ' ') << "│\n";
      std::cout << "│ " << line3 << std::string(alertW > line3.length() + 1 ? alertW - line3.length() - 1 : 0, ' ') << "│\n";
      std::cout << "╰";
      for (size_t d = 0; d < alertW; ++d) std::cout << "─";
      std::cout << "╯\033[0m\n\n";
    }

    if (strictMode && contention.isCritical && !forceExecution) {
      std::cerr << "\n\033[1;31mError: Benchmark aborted under --strict due to active background GPU contention ("
                << contention.gpuBusyPct << "% busy).\n"
                << "Use -f / --force to benchmark under contention, or terminate the active workload.\033[0m\n\n";
      executionFailure = true;
      return;
    }

    struct BenchmarkGroupPlan {
      IBenchmark *bench = nullptr;
      std::vector<uint32_t> configs;
      int minSortWeight = 0;
      size_t minFilterRank = 0;
      bool isWholeUnsupported = false;
    };

    std::vector<BenchmarkGroupPlan> groupPlans;
    size_t totalPlannedTasks = 0;

    for (auto &bench : benchmarks) {
      bool should_run = isSelected(bench.get());

      if (should_run && bench->IsSupported(info, context)) {
        if (dumpGeometry) {
          bench->DumpGeometry();
        }
        if (!bench->IsDeviceDependent())
          continue;

        uint32_t num_configs = bench->GetNumConfigs();
        std::vector<uint32_t> selectedConfigs;
        std::map<uint32_t, size_t> configRank; // position in the caller's (GUI) workload list
        int minWeight = 1000000000;

        for (uint32_t i = 0; i < num_configs; ++i) {
          if (!g_targetConfigs.empty()) {
            if (std::find(g_targetConfigs.begin(), g_targetConfigs.end(), static_cast<int>(i)) == g_targetConfigs.end()) {
              continue;
            }
          } else if (targetConfig >= 0 && static_cast<int>(i) != targetConfig) {
            continue;
          }

          // Deduplicate showroom-only algorithmic microbenchmarks across non-Showroom scenes when running all scenes
          if (auto *rs = dynamic_cast<RaySchedulingBench *>(bench.get())) {
            if (sceneName == "all" && rs->GetSceneType() != RaySchedulingBench::SceneType::Showroom) {
              if (RaySchedulingBench::isShowroomOnlyConfigIdx(i)) {
                continue;
              }
            }
          }

          if (!workloadFilter.empty()) {
            std::string bName = bench->GetName();
            std::string cName = bench->GetConfigName(i, info, context);
            std::string defaultCName = bench->GetConfigName(i);
            std::string fullTaskName = bName;
            if (cName.rfind(bName, 0) == 0) {
              fullTaskName = cName;
            } else if (!cName.empty()) {
              fullTaskName += " (" + cName + ")";
            }
            size_t rank = 0;
            if (!matchesWorkloadFilter(workloadFilter, bName, cName, defaultCName, fullTaskName, i, &rank)) {
              continue;
            }
            configRank[i] = rank;
          }

          selectedConfigs.push_back(i);
          int w = bench->GetSortWeight(i);
          if (w < minWeight) {
            minWeight = w;
          }
        }

        if (!selectedConfigs.empty()) {
          IBenchmark *bPtr = bench.get();
          // When the caller supplied an ordered workload list (the GUI), run in
          // exactly that order so execution matches what the user sees listed.
          // Otherwise fall back to the intrinsic sort weight.
          const bool ordered = !workloadFilter.empty();
          std::stable_sort(selectedConfigs.begin(), selectedConfigs.end(),
                           [bPtr, ordered, &configRank](uint32_t a, uint32_t b) {
                             if (ordered) return configRank[a] < configRank[b];
                             return bPtr->GetSortWeight(a) < bPtr->GetSortWeight(b);
                           });
          size_t minRank = ordered ? configRank[selectedConfigs.front()] : 0;
          totalPlannedTasks += selectedConfigs.size();
          groupPlans.push_back({bPtr, std::move(selectedConfigs), minWeight, minRank, false});
        }
      } else if (should_run && bench->IsDeviceDependent()) {
        // Skip logging unsupported Ray Tracing / Raster benchmarks under compute-only backends (ROCm / OpenCL)
        const std::string_view compView(bench->GetComponent());
        if ((compView == "Ray Tracing" || compView == "Raster") &&
            context->getBackend() != ComputeBackend::Vulkan) {
          continue;
        }

        std::string bname = bench->GetName();
        uint32_t num_unsupported_configs = bench->GetNumConfigs();
        std::vector<uint32_t> selectedConfigs;
        std::map<uint32_t, size_t> configRank;
        int minWeight = 1000000000;

        for (uint32_t ci = 0; ci < num_unsupported_configs; ++ci) {
          if (!g_targetConfigs.empty()) {
            if (std::find(g_targetConfigs.begin(), g_targetConfigs.end(), static_cast<int>(ci)) == g_targetConfigs.end()) {
              continue;
            }
          } else if (targetConfig >= 0 && static_cast<int>(ci) != targetConfig) {
            continue;
          }

          if (auto *rs = dynamic_cast<RaySchedulingBench *>(bench.get())) {
            if (sceneName == "all" && rs->GetSceneType() != RaySchedulingBench::SceneType::Showroom) {
              if (RaySchedulingBench::isShowroomOnlyConfigIdx(ci)) {
                continue;
              }
            }
          }

          std::string cname = bench->GetConfigName(ci, info, context);
          std::string defaultCName = bench->GetConfigName(ci);
          std::string fullName = bname;
          if (cname.rfind(bname, 0) == 0) {
            fullName = cname;
          } else if (num_unsupported_configs > 1 || !cname.empty()) {
            fullName = bname + " (" + cname + ")";
          }

          if (!workloadFilter.empty()) {
            size_t rank = 0;
            if (!matchesWorkloadFilter(workloadFilter, bname, cname, defaultCName, fullName, ci, &rank)) {
              continue;
            }
            configRank[ci] = rank;
          }

          selectedConfigs.push_back(ci);
          int w = bench->GetSortWeight(ci);
          if (w < minWeight) {
            minWeight = w;
          }
        }

        if (!selectedConfigs.empty()) {
          IBenchmark *bPtr = bench.get();
          const bool ordered = !workloadFilter.empty();
          std::stable_sort(selectedConfigs.begin(), selectedConfigs.end(),
                           [bPtr, ordered, &configRank](uint32_t a, uint32_t b) {
                             if (ordered) return configRank[a] < configRank[b];
                             return bPtr->GetSortWeight(a) < bPtr->GetSortWeight(b);
                           });
          size_t minRank = ordered ? configRank[selectedConfigs.front()] : 0;
          groupPlans.push_back({bPtr, std::move(selectedConfigs), minWeight, minRank, true});
        }
      }
    }

    std::stable_sort(groupPlans.begin(), groupPlans.end(),
                     [this](const BenchmarkGroupPlan &a, const BenchmarkGroupPlan &b) {
                       if (!workloadFilter.empty()) return a.minFilterRank < b.minFilterRank;
                       return a.minSortWeight < b.minSortWeight;
                     });

    const bool isInteractive = !quiet && !verbose && !onResult && isatty(fileno(stdout));
    if (!quiet && !verbose && !onResult && totalPlannedTasks > 0) {
      if (hasVisualVerification) {
        std::cout << "  \033[1m[1/2] Running Benchmarks & Lazy Scene Lifecycle\033[0m ("
                  << totalPlannedTasks << " workloads)..." << std::endl;
      } else {
        std::cout << "  \033[1m[1/1] Running Benchmarks\033[0m ("
                  << totalPlannedTasks << " workloads)..." << std::endl;
      }
    } else if (!quiet && verbose && totalPlannedTasks > 0) {
      std::cout << "Executing " << totalPlannedTasks
                << " benchmark workloads with lazy per-benchmark VRAM lifecycle..."
                << std::endl;
    }

    IBenchmark *prevBench = nullptr;
    size_t taskIdx = 0;
    bool deviceLost = false;
    if (rraTrace) {
      context->enableHeadlessSwapchain();
    }

    auto emitAbortedTask = [&](IBenchmark *abortedBench, uint32_t abortedConfig, const std::string &reason) {
      std::string abortedName = abortedBench->GetName();
      std::string cfgName = abortedBench->GetConfigName(abortedConfig, info, context);
      if (cfgName.rfind(abortedName, 0) == 0) {
        abortedName = cfgName;
      } else if (!cfgName.empty()) {
        abortedName += " (" + cfgName + ")";
      }
      ResultData abort_data;
      abort_data.backendName = ComputeBackendFactory::getBackendName(context->getBackend());
      abort_data.deviceName = info.name;
      abort_data.vendorId = info.vendorID;
      abort_data.deviceId = info.deviceID;
      abort_data.benchmarkName = abortedName;
      abort_data.component = abortedBench->GetComponent(abortedConfig);
      abort_data.subcategory = abortedBench->GetSubCategory(abortedConfig);
      abort_data.metric = abortedBench->GetMetric(abortedConfig);
      abort_data.operations = 0;
      abort_data.time_ms = -3.0; // Signals aborted
      abort_data.isEmulated = false;
      abort_data.isUnsupported = false;
      abort_data.isValid = false;
      abort_data.maxWorkGroupSize = info.maxWorkGroupSize;
      abort_data.deviceIndex = context->getSelectedDeviceIndex();
      abort_data.configIndex = abortedConfig;
      abort_data.sortWeight = abortedBench->GetSortWeight(abortedConfig);
      abort_data.operationalIntensity = abortedBench->GetOperationalIntensity(abortedConfig);
      abort_data.width = abortedBench->IsResolutionDependent(abortedConfig) ? effectiveWidth : 0u;
      abort_data.height = abortedBench->IsResolutionDependent(abortedConfig) ? effectiveHeight : 0u;
      abort_data.errorString = reason;

      formatter->addResult(abort_data);
      if (onResult) {
        onResult(abort_data);
      }
    };

    for (size_t gIdx = 0; gIdx < groupPlans.size(); ++gIdx) {
      auto &group = groupPlans[gIdx];
      IBenchmark *bench = group.bench;

      if (cancelToken && cancelToken->load()) {
        if (!quiet && !verbose && !onResult) {
          std::cout << "\n  \033[33m⚠\033[0m Benchmark run cancelled by user." << std::endl;
        }
        break;
      }

      if (group.isWholeUnsupported) {
        std::string bname = bench->GetName();
        uint32_t num_unsupported_configs = bench->GetNumConfigs();
        for (uint32_t ci : group.configs) {
          std::string cname = bench->GetConfigName(ci, info, context);
          std::string fullName = bname;
          if (cname.rfind(bname, 0) == 0) {
            fullName = cname;
          } else if (num_unsupported_configs > 1 || !cname.empty()) {
            fullName = bname + " (" + cname + ")";
          }

          ResultData result_data;
          result_data.backendName =
              ComputeBackendFactory::getBackendName(context->getBackend());
          result_data.deviceName = info.name;
          result_data.vendorId = info.vendorID;
          result_data.deviceId = info.deviceID;
          result_data.benchmarkName = fullName;
          result_data.metric = bench->GetMetric(ci);
          result_data.operations = 0;
          result_data.time_ms = 0;
          result_data.isEmulated = false;
          result_data.isUnsupported = true;
          result_data.supportNote = bench->GetConfigSupportNote(ci, info, context);
          if (result_data.supportNote.empty()) {
            result_data.supportNote = bench->GetSupportNote(info, context);
          }
          switch (bench->GetConfigSupportLimitation(ci, info, context)) {
          case IBenchmark::SupportLimitation::kHardware:
            result_data.supportCategory = "hardware";
            break;
          case IBenchmark::SupportLimitation::kApi:
            result_data.supportCategory = "driver/api";
            break;
          case IBenchmark::SupportLimitation::kToolchain:
            result_data.supportCategory = "toolchain";
            break;
          default:
            break;
          }
          result_data.component = bench->GetComponent(ci);
          result_data.subcategory = bench->GetSubCategory(ci);
          result_data.maxWorkGroupSize = info.maxWorkGroupSize;
          result_data.deviceIndex = context->getSelectedDeviceIndex();
          result_data.configIndex = ci;
          result_data.sortWeight = bench->GetSortWeight(ci);
          result_data.operationalIntensity = bench->GetOperationalIntensity(ci);

          formatter->addResult(result_data);
          numBenchmarksRun++;
          if (onResult) {
            onResult(result_data);
          }
        }
        continue;
      }

      if (deviceLost) {
        for (uint32_t cfg : group.configs) {
          emitAbortedTask(bench, cfg, "Aborted: GPU device hung/lost");
        }
        continue;
      }

      if (prevBench && prevBench != bench) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
      }

      // Lazy per-benchmark Setup()
      bool setupSucceeded = false;
      try {
        if (auto *membw = dynamic_cast<MemBandwidthBench *>(bench)) {
          membw->setDebug(debug);
        } else if (auto *cache = dynamic_cast<CacheBench *>(bench)) {
          cache->setDebug(debug);
        } else if (auto *rs = dynamic_cast<RaySchedulingBench *>(bench)) {
          rs->SetBounceDepth(bounceDepth);
          rs->SetSamplesPerPixel(samplesPerPixel);
          rs->SetDumpRenders(dumpRenders);
          rs->SetVerifyParity(verifyParity);
          rs->SetCaptureGpuPreviews(captureGpuPreviews);
        }
        bench->SetVerifyParity(verifyParity);

        if (verbose) {
          std::cout << "Setting up " << bench->GetName() << "..." << std::endl;
        } else if (isInteractive) {
          std::cout << "\r\033[K  \033[36m⚙\033[0m Preparing " << bench->GetName() << "..." << std::flush;
        }
        bench->SetResolution(effectiveWidth, effectiveHeight);
        bench->Setup(*context, KernelPath::find());
        setupSucceeded = true;
      } catch (const std::exception &e) {
        executionFailure = true;
        std::cerr << "Error setting up " << bench->GetName() << ": "
                  << e.what() << std::endl;
        try {
          bench->Teardown();
        } catch (...) {
        }
        for (uint32_t cfg : group.configs) {
          std::string failName = bench->GetName();
          std::string cfgName = bench->GetConfigName(cfg, info, context);
          if (cfgName.rfind(failName, 0) == 0) {
            failName = cfgName;
          } else if (!cfgName.empty()) {
            failName += " (" + cfgName + ")";
          }
          ResultData fail_data;
          fail_data.backendName = ComputeBackendFactory::getBackendName(context->getBackend());
          fail_data.deviceName = info.name;
          fail_data.vendorId = info.vendorID;
          fail_data.deviceId = info.deviceID;
          fail_data.benchmarkName = failName;
          fail_data.component = bench->GetComponent(cfg);
          fail_data.subcategory = bench->GetSubCategory(cfg);
          fail_data.metric = bench->GetMetric(cfg);
          fail_data.operations = 0;
          fail_data.time_ms = -2.0;
          fail_data.isEmulated = false;
          fail_data.isUnsupported = false;
          fail_data.isValid = false;
          fail_data.maxWorkGroupSize = info.maxWorkGroupSize;
          fail_data.deviceIndex = context->getSelectedDeviceIndex();
          fail_data.configIndex = cfg;
          fail_data.sortWeight = bench->GetSortWeight(cfg);
          fail_data.operationalIntensity = bench->GetOperationalIntensity(cfg);
          fail_data.width = bench->IsResolutionDependent(cfg) ? effectiveWidth : 0u;
          fail_data.height = bench->IsResolutionDependent(cfg) ? effectiveHeight : 0u;
          fail_data.errorString = e.what();
          formatter->addResult(fail_data);
          if (onResult) {
            onResult(fail_data);
          }
          taskIdx++;
        }
      }

      if (!setupSucceeded) {
        continue;
      }

      for (size_t cPos = 0; cPos < group.configs.size(); ++cPos) {
        uint32_t i = group.configs[cPos];
        if (cancelToken && cancelToken->load()) {
          if (!quiet && !verbose && !onResult) {
            std::cout << "\n  \033[33m⚠\033[0m Benchmark run cancelled by user." << std::endl;
          }
          break;
        }

        if (prevBench == bench && dynamic_cast<MemBandwidthBench *>(bench)) {
          std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        prevBench = bench;

        std::string bench_name = bench->GetName();
        std::string config_name = bench->GetConfigName(i, info, context);
        if (config_name.rfind(bench_name, 0) == 0) {
          bench_name = config_name;
        } else if (!config_name.empty()) {
          bench_name += " (" + config_name + ")";
        }

        try {
          if (verbose) {
            std::cout << "[D" << context->getSelectedDeviceIndex()
                      << "] Running " << bench_name << "..." << std::endl;
          } else if (!isInteractive && !quiet) {
            std::cout << "  - [" << ComputeBackendFactory::getBackendName(context->getBackend())
                      << "] Running " << bench_name << "..." << std::flush;
          }

          std::string interactiveDisp;
          std::atomic<bool> stopSpinner{false};
          std::thread spinnerThread;
          if (isInteractive) {
            interactiveDisp = bench_name;
            if (interactiveDisp.rfind("RayScheduling (", 0) == 0) {
              size_t firstClose = interactiveDisp.find(')', 15);
              size_t secondOpen = interactiveDisp.find(") (");
              if (firstClose != std::string::npos && secondOpen != std::string::npos && interactiveDisp.back() == ')') {
                std::string sc = interactiveDisp.substr(15, firstClose - 15);
                std::string cfg = interactiveDisp.substr(secondOpen + 3, interactiveDisp.length() - (secondOpen + 4));
                interactiveDisp = "[" + sc + "] " + cfg;
              }
            } else if (interactiveDisp.rfind("RayASBuild (", 0) == 0 && interactiveDisp.back() == ')') {
              interactiveDisp = interactiveDisp.substr(12, interactiveDisp.length() - 13);
            }
            if (interactiveDisp.length() > 48) interactiveDisp = interactiveDisp.substr(0, 45) + "...";

            const size_t curIdx = taskIdx + 1;
            const size_t totIdx = totalPlannedTasks;
            const int barW = 14;
            const int filled = (totIdx > 0) ? static_cast<int>((curIdx * barW) / totIdx) : 0;
            std::string bar;
            for (int bi = 0; bi < barW; ++bi) {
              bar += (bi < filled) ? "█" : "░";
            }
            auto taskWallStart = std::chrono::steady_clock::now();
            auto printSpinnerFrame = [&, bar, curIdx, totIdx, taskWallStart](size_t frame) {
              static const char* kSpinnerFrames[] = {"⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"};
              const int elapsedSec = static_cast<int>(
                  std::chrono::duration_cast<std::chrono::seconds>(
                      std::chrono::steady_clock::now() - taskWallStart).count());
              std::cout << "\r\033[K  \033[36m" << kSpinnerFrames[frame % 10]
                        << "\033[0m [" << bar << "] " << curIdx << "/" << totIdx
                        << " (" << elapsedSec << "s) " << interactiveDisp << "..." << std::flush;
            };
            printSpinnerFrame(0);
            spinnerThread = std::thread([printSpinnerFrame, &stopSpinner]() {
              size_t frame = 1;
              while (!stopSpinner.load(std::memory_order_relaxed)) {
                for (int step = 0; step < 12 && !stopSpinner.load(std::memory_order_relaxed); ++step) {
                  std::this_thread::sleep_for(std::chrono::milliseconds(15));
                }
                if (!stopSpinner.load(std::memory_order_relaxed)) {
                  printSpinnerFrame(frame++);
                }
              }
            });
          }
          struct SpinnerGuard {
            std::atomic<bool> &stop;
            std::thread &th;
            ~SpinnerGuard() {
              stop.store(true, std::memory_order_relaxed);
              if (th.joinable()) th.join();
            }
          } spinnerGuard{stopSpinner, spinnerThread};

          if (onResult) {
            ResultData start_data;
            start_data.backendName = ComputeBackendFactory::getBackendName(context->getBackend());
            start_data.deviceName = info.name;
            start_data.benchmarkName = bench_name;
            start_data.component = bench->GetComponent(i);
            start_data.subcategory = bench->GetSubCategory(i);
            start_data.metric = bench->GetMetric(i);
            start_data.operations = 0;
            start_data.time_ms = -1.0;
            start_data.isEmulated = false;
            start_data.isUnsupported = false;
            start_data.maxWorkGroupSize = info.maxWorkGroupSize;
            start_data.deviceIndex = context->getSelectedDeviceIndex();
            start_data.configIndex = i;
            start_data.sortWeight = bench->GetSortWeight(i);
            start_data.operationalIntensity = bench->GetOperationalIntensity(i);
            start_data.width = bench->IsResolutionDependent(i) ? effectiveWidth : 0u;
            start_data.height = bench->IsResolutionDependent(i) ? effectiveHeight : 0u;
            onResult(start_data);
          }

          if (!bench->IsConfigSupported(i, info, context)) {
            std::string note = bench->GetConfigSupportNote(i, info, context);
            if (note.empty()) {
              note = bench->GetSupportNote(info, context);
            }
            if (!quiet && !verbose && !isInteractive) {
              if (!note.empty()) {
                std::cout << " Unsupported (" << note << ")." << std::endl;
              } else {
                std::cout << " Unsupported." << std::endl;
              }
            }
            taskIdx++;
            ResultData result_data;
            result_data.backendName = ComputeBackendFactory::getBackendName(context->getBackend());
            result_data.deviceName = info.name;
            result_data.vendorId = info.vendorID;
            result_data.deviceId = info.deviceID;
            result_data.benchmarkName = bench_name;
            result_data.metric = bench->GetMetric(i);
            result_data.operations = 0;
            result_data.time_ms = 0;
            result_data.isEmulated = false;
            result_data.isUnsupported = true;
            result_data.supportNote = note;
            switch (bench->GetConfigSupportLimitation(i, info, context)) {
            case IBenchmark::SupportLimitation::kHardware:
              result_data.supportCategory = "hardware";
              break;
            case IBenchmark::SupportLimitation::kApi:
              result_data.supportCategory = "driver/api";
              break;
            case IBenchmark::SupportLimitation::kToolchain:
              result_data.supportCategory = "toolchain";
              break;
            default:
              result_data.supportCategory = "hardware";
              break;
            }
            result_data.component = bench->GetComponent(i);
            result_data.subcategory = bench->GetSubCategory(i);
            result_data.maxWorkGroupSize = info.maxWorkGroupSize;
            result_data.deviceIndex = context->getSelectedDeviceIndex();
            result_data.configIndex = i;
            result_data.sortWeight = bench->GetSortWeight(i);
            result_data.operationalIntensity = bench->GetOperationalIntensity(i);
            result_data.width = bench->IsResolutionDependent(i) ? effectiveWidth : 0u;
            result_data.height = bench->IsResolutionDependent(i) ? effectiveHeight : 0u;

            formatter->addResult(result_data);
            numBenchmarksRun++;
            if (onResult) {
              onResult(result_data);
            }
            continue;
          }

          struct ConfigResourceGuard {
            IBenchmark *b;
            uint32_t idx;
            ~ConfigResourceGuard() {
              try {
                b->ReleaseConfigResources(idx);
              } catch (...) {
              }
            }
          };
          bench->PrepareConfig(i);
          ConfigResourceGuard configGuard{bench, i};

          const bool usesCustomTiming = bench->UsesCustomTiming(i);
          const bool needsBarrier = bench->RequiresInterIterationBarrier(i);

          double total_time_ms = 0;
          uint64_t total_invocations = 0;
          double stat_min_ms = 0.0;
          double stat_med_ms = 0.0;
          double stat_mean_ms = 0.0;
          double stat_p95_ms = 0.0;
          uint32_t stat_sample_count = 0;
          std::vector<double> stat_samples;
          uint32_t devIdx = context->getSelectedDeviceIndex();
          GpuTelemetryData powerStart{};
          float avgPowerWatts = 0.0f;
          HardwarePerformanceCounters measuredPerfCounters;
          context->clearLastDispatchedKernel();

          // Time-bounded warmup & measurement windows:
          // Never execute a fixed amount of work; execute sets of operations over
          // a fixed time window and count total completed work.
          // When --profile-snapshot is enabled, run a single fast warmup + 1 timed invocation.
          const double target_warmup_ms = 250.0;
          const double target_measurement_ms = 500.0;
          const double target_batch_ms = 50.0;

          // Always start each config from the full-size reference workload.
          bench->SetWorkScale(i, 1.0);

          // Adaptive work sizing: size a single Run() so it takes ~target_run_ms
          // on *this* GPU. Start from a tiny grid (safe on any hardware, can
          // never trip a driver watchdog) and ramp up; fast GPUs end at full
          // scale and are saturated via batching below, slow GPUs settle at a
          // fraction of the reference workload. Measured work is always
          // reported via GetResult() for the scale in effect.
          if (!profileSnapshot && !usesCustomTiming && bench->SupportsWorkScaling(i)) {
            const double target_run_ms = 25.0;
            const double min_scale = 1.0 / 8192.0;
            double scale = 1.0 / 1024.0;
            for (int probe = 0; probe < 12; ++probe) {
              if (cancelToken && cancelToken->load()) break;
              bench->SetWorkScale(i, scale);
              double probe_ms = 0.0;
              // Two runs; keep the faster to discard cold-start (pipeline /
              // clock ramp) noise.
              for (int rep = 0; rep < 2; ++rep) {
                auto p_start = std::chrono::high_resolution_clock::now();
                bench->Run(i);
                context->waitIdle();
                auto p_end = std::chrono::high_resolution_clock::now();
                double ms = std::chrono::duration<double, std::milli>(p_end - p_start).count();
                if (ms <= 0.0) ms = 0.001;
                probe_ms = (rep == 0) ? ms : std::min(probe_ms, ms);
              }
              if (probe_ms >= 0.5 * target_run_ms && probe_ms <= 2.0 * target_run_ms) break;
              if (probe_ms > 2.0 * target_run_ms) {
                // Too long (only possible at the smallest scales on very slow
                // hardware or after a mispredict): shrink toward the target.
                double next = std::max(min_scale, scale * target_run_ms / probe_ms);
                if (next >= scale) break;
                scale = next;
                if (scale <= min_scale) { bench->SetWorkScale(i, scale); break; }
                continue;
              }
              if (scale >= 1.0) break;
              // Grow by at most 16x per step so the next dispatch is bounded.
              double factor = std::clamp(target_run_ms / probe_ms, 1.5, 16.0);
              scale = std::min(1.0, scale * factor);
            }
            bench->SetWorkScale(i, scale);
            if (verbose) {
              std::cout << "[WORK-SCALE " << bench_name << "] scale=" << scale << std::endl;
            }
          }

          double single_run_ms = 0.0;
          if (profileSnapshot) {
            if (!cancelToken || !cancelToken->load()) {
              auto w_start = std::chrono::high_resolution_clock::now();
              bench->Run(i);
              if (!usesCustomTiming) {
                context->waitIdle();
              }
              auto w_end = std::chrono::high_resolution_clock::now();
              single_run_ms = usesCustomTiming
                  ? bench->GetLastRunDurationMs(i)
                  : std::chrono::duration<double, std::milli>(w_end - w_start).count();
              if (single_run_ms <= 0.0) single_run_ms = 0.001;
            }
          } else {
            double warmup_elapsed_ms = 0.0;
            while (warmup_elapsed_ms < target_warmup_ms) {
              if (cancelToken && cancelToken->load()) break;
              auto w_start = std::chrono::high_resolution_clock::now();
              bench->Run(i);
              if (!usesCustomTiming) {
                context->waitIdle();
              }
              auto w_end = std::chrono::high_resolution_clock::now();
              double w_ms = usesCustomTiming
                  ? bench->GetLastRunDurationMs(i)
                  : std::chrono::duration<double, std::milli>(w_end - w_start).count();
              if (w_ms <= 0.0) {
                w_ms = std::chrono::duration<double, std::milli>(w_end - w_start).count();
              }
              if (w_ms <= 0.0) w_ms = 0.001;
              warmup_elapsed_ms += w_ms;
              single_run_ms = w_ms;
            }
          }

          uint64_t batch_iters = 1;
          if (!profileSnapshot && !usesCustomTiming && single_run_ms > 0.0 &&
              single_run_ms < target_batch_ms) {
            batch_iters = static_cast<uint64_t>(
                std::max(1.0, std::round(target_batch_ms / single_run_ms)));
            batch_iters = std::clamp<uint64_t>(batch_iters, 1, 4096);
          }

          std::vector<double> sample_time_per_invoc;
          total_invocations = 0;
          double accumulated_time_ms = 0.0;
          double wall_elapsed_ms = 0.0;
          const uint32_t min_samples = profileSnapshot ? 1u : 4u;
          const uint32_t max_samples = profileSnapshot ? 1u : UINT32_MAX;
          const double max_wall_ms = target_measurement_ms * 4.0 + 4000.0;
          uint32_t invalidGpuSamples = 0;
          const uint32_t maxInvalidGpuRetries = profileSnapshot ? 3u : 5u;
          bool usedGpuFallbackToWall = false;

          powerStart = HardwareTelemetry::queryGpuByPciBusId(info.pcieBusId, devIdx);
          auto loop_wall_start = std::chrono::high_resolution_clock::now();
          double polledPowerSumWatts = 0.0;
          uint32_t polledPowerCount = 0;

          // On platforms without hardware energy accumulators (e.g. Windows AMD ADL / DXGI),
          // sample live board power from a lightweight 15ms background thread while the GPU
          // executes batches so idle waits/barriers never bias the wattage reading downward.
          std::atomic<bool> stopPowerSampler{false};
          std::thread powerSamplerThread;
          if (!powerStart.hasEnergyCounter) {
            powerSamplerThread = std::thread([&]() {
              // Brief yield so the first timed dispatch is actively in flight before sampling.
              for (int step = 0; step < 5 && !stopPowerSampler.load(std::memory_order_relaxed);
                   ++step) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
              }
              while (!stopPowerSampler.load(std::memory_order_relaxed)) {
                GpuTelemetryData samplePwr =
                    HardwareTelemetry::queryGpuPowerSampleByPciBusId(info.pcieBusId, devIdx);
                if (samplePwr.hasPower && samplePwr.powerWatts > 0.0f) {
                  polledPowerSumWatts += samplePwr.powerWatts;
                  polledPowerCount++;
                }
                for (int step = 0; step < 15 && !stopPowerSampler.load(std::memory_order_relaxed);
                     ++step) {
                  std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
              }
            });
          }

          while (sample_time_per_invoc.size() < max_samples &&
                 (accumulated_time_ms < target_measurement_ms ||
                  sample_time_per_invoc.size() < min_samples) &&
                 wall_elapsed_ms < max_wall_ms) {
            if (cancelToken && cancelToken->load()) break;

            double sample_ms = 0.0;
            if (usesCustomTiming) {
              auto s_start = std::chrono::high_resolution_clock::now();
              bench->Run(i);
              sample_ms = bench->GetLastRunDurationMs(i);
              if (sample_ms <= 0.0) {
                auto s_end = std::chrono::high_resolution_clock::now();
                sample_ms =
                    std::chrono::duration<double, std::milli>(s_end - s_start).count();
              }
            } else {
              if (context->hasGpuTiming()) {
                context->startTiming();
              }
              auto s_start = std::chrono::high_resolution_clock::now();

              if (batch_iters > 1) {
                context->beginBatch(static_cast<uint32_t>(batch_iters), needsBarrier);
                for (uint64_t it = 0; it < batch_iters; ++it) {
                  bench->Run(i);
                }
                context->endBatch();
              } else {
                bench->Run(i);
              }

              if (context->hasGpuTiming()) {
                double gpu_time = context->stopTiming();
                if (gpu_time > 0.0) {
                  sample_ms = gpu_time;
                } else {
                  invalidGpuSamples++;
                  if (invalidGpuSamples >= maxInvalidGpuRetries &&
                      sample_time_per_invoc.empty()) {
                    auto s_end = std::chrono::high_resolution_clock::now();
                    sample_ms =
                        std::chrono::duration<double, std::milli>(s_end - s_start).count();
                    usedGpuFallbackToWall = true;
                  } else {
                    auto now = std::chrono::high_resolution_clock::now();
                    wall_elapsed_ms =
                        std::chrono::duration<double, std::milli>(now - loop_wall_start).count();
                    continue;
                  }
                }
              } else {
                context->waitIdle();
                auto s_end = std::chrono::high_resolution_clock::now();
                sample_ms =
                    std::chrono::duration<double, std::milli>(s_end - s_start).count();
              }
            }

            if (sample_ms > 0.0) {
              accumulated_time_ms += sample_ms;
              total_invocations += batch_iters;
              sample_time_per_invoc.push_back(
                  sample_ms / static_cast<double>(batch_iters));
            }

            auto now = std::chrono::high_resolution_clock::now();
            wall_elapsed_ms =
                std::chrono::duration<double, std::milli>(now - loop_wall_start).count();
          }

          if (powerSamplerThread.joinable()) {
            stopPowerSampler.store(true, std::memory_order_relaxed);
            powerSamplerThread.join();
          }
          stopSpinner.store(true, std::memory_order_relaxed);
          if (spinnerThread.joinable()) {
            spinnerThread.join();
          }

          if (!sample_time_per_invoc.empty()) {
            total_time_ms = bench->FilterDuration(i, total_invocations, accumulated_time_ms);
            if (accumulated_time_ms > 0.0 && total_time_ms != accumulated_time_ms) {
              const double delta_per_inv =
                  (total_time_ms - accumulated_time_ms) /
                  static_cast<double>(std::max<uint64_t>(1, total_invocations));
              for (double &val : sample_time_per_invoc) {
                val = std::max(0.0, val + delta_per_inv);
              }
            }

            std::vector<double> sorted_samples = sample_time_per_invoc;
            std::sort(sorted_samples.begin(), sorted_samples.end());
            size_t S = sorted_samples.size();

            double min_per_inv = sorted_samples.front();
            double sum_per_inv = 0.0;
            for (double val : sorted_samples) sum_per_inv += val;
            double mean_per_inv = sum_per_inv / S;

            double med_per_inv = (S % 2 == 1)
                ? sorted_samples[S / 2]
                : 0.5 * (sorted_samples[S / 2 - 1] + sorted_samples[S / 2]);

            size_t p95_idx = std::min(static_cast<size_t>(std::ceil(0.95 * S)) - 1, S - 1);
            double p95_per_inv = sorted_samples[p95_idx];

            stat_min_ms = min_per_inv * total_invocations;
            stat_med_ms = med_per_inv * total_invocations;
            stat_mean_ms = mean_per_inv * total_invocations;
            stat_p95_ms = p95_per_inv * total_invocations;
            stat_sample_count = static_cast<uint32_t>(S);
            stat_samples = sample_time_per_invoc;
          }

          if (total_invocations == 0) {
            emitAbortedTask(bench, i, "Benchmark cancelled by user before execution");
            executionFailure = true;
            continue;
          }
          if (verbose) {
            std::cout << "[STATS " << bench_name << "] " << stat_sample_count << " samples"
                      << ", invocations: " << total_invocations
                      << ", total_ms: " << total_time_ms
                      << " | median_inv: " << (stat_med_ms / (total_invocations ? total_invocations : 1)) << " ms"
                      << " | min_inv: " << (stat_min_ms / (total_invocations ? total_invocations : 1)) << " ms"
                      << " | mean_inv: " << (stat_mean_ms / (total_invocations ? total_invocations : 1)) << " ms"
                      << " | p95_inv: " << (stat_p95_ms / (total_invocations ? total_invocations : 1)) << " ms"
                      << std::endl;
          }

          GpuTelemetryData powerEnd =
              HardwareTelemetry::queryGpuByPciBusId(info.pcieBusId, devIdx);
          if (powerStart.hasEnergyCounter && powerEnd.hasEnergyCounter) {
            avgPowerWatts = HardwareTelemetry::computeWindowPowerWatts(
                powerStart, powerEnd, wall_elapsed_ms);
            if (avgPowerWatts <= 0.0f && polledPowerCount > 0) {
              avgPowerWatts = static_cast<float>(polledPowerSumWatts / polledPowerCount);
            }
          } else if (polledPowerCount > 0) {
            avgPowerWatts = static_cast<float>(polledPowerSumWatts / polledPowerCount);
          } else {
            avgPowerWatts = HardwareTelemetry::computeWindowPowerWatts(
                powerStart, powerEnd, wall_elapsed_ms);
          }

          // Capture compiler resource usage from the timed benchmark run BEFORE
          // validation or secondary helper dispatches can overwrite it.
          const KernelResourceUsage kUsage = context->getLastKernelResourceUsage();

          // Run VK_KHR_performance_query in an isolated untimed pass so SPM/SQTT
          // serialization barriers do not contaminate the timed throughput measurement.
          if (!usesCustomTiming && context->hasPerformanceQuery() &&
              (!cancelToken || !cancelToken->load())) {
            context->startPerformanceQuery();
            context->beginBatch(1, needsBarrier);
            bench->Run(i);
            context->endBatch();
            measuredPerfCounters = context->stopPerformanceQuery();
          }

          bool isValid = bench->ValidateResults(i);
          if (!isValid) {
            validationFailure = true;
            if (verbose) {
              std::cerr << " [WARNING] Result validation failed for "
                        << bench_name << std::endl;
            }
          }

          BenchmarkResult bench_result = bench->GetResult(i);
          bench->RecordRunResult(i, total_invocations, total_time_ms);

          ResultData result_data;
          result_data.backendName = ComputeBackendFactory::getBackendName(
              context->getBackend());
          result_data.deviceName = info.name;
          result_data.vendorId = info.vendorID;
          result_data.deviceId = info.deviceID;
          result_data.benchmarkName = bench_name;
          result_data.metric = bench->GetMetric(i);
          result_data.operations =
              bench_result.operations * total_invocations;
          result_data.invocations = (total_invocations > 0) ? total_invocations : 1ULL;
          result_data.time_ms = total_time_ms;
          result_data.min_time_ms = stat_min_ms;
          result_data.median_time_ms = stat_med_ms;
          result_data.mean_time_ms = stat_mean_ms;
          result_data.p95_time_ms = stat_p95_ms;
          result_data.sample_count = stat_sample_count;
          result_data.sample_durations_ms = stat_samples;
          result_data.isValid = isValid;
          result_data.baselineConfigIndex = bench->GetBaselineConfigIndex(i);
          result_data.isEmulated = bench->IsEmulated(i);
          result_data.supportNote = bench->GetConfigCaveat(i, info, context);
          if (result_data.supportNote.empty() && dynamic_cast<CacheLatencyCurveBench *>(bench)) {
            result_data.supportNote = bench->GetConfigSupportNote(i, info, context);
          }
          if (result_data.supportNote.empty() && result_data.isEmulated) {
            result_data.supportNote = "Emulated via software unpack";
          }
          auto appendSupportCaveat = [&](const std::string &caveat) {
            if (caveat.empty()) return;
            if (result_data.supportNote.find(caveat) != std::string::npos) return;
            if (result_data.supportNote.empty()) {
              result_data.supportNote = caveat;
            } else {
              result_data.supportNote += "; " + caveat;
            }
          };
          if (usedGpuFallbackToWall) {
            appendSupportCaveat(
                "GPU timestamp query returned zero; fell back to host wall-clock timing");
          }
          result_data.component = bench->GetComponent(i);
          result_data.subcategory = bench->GetSubCategory(i);
          result_data.maxWorkGroupSize = info.maxWorkGroupSize;
          result_data.deviceIndex = context->getSelectedDeviceIndex();
          result_data.configIndex = i;
          result_data.sortWeight = bench->GetSortWeight(i);
          result_data.operationalIntensity = bench->GetOperationalIntensity(i);
          result_data.width = bench->IsResolutionDependent(i) ? effectiveWidth : 0u;
          result_data.height = bench->IsResolutionDependent(i) ? effectiveHeight : 0u;
          result_data.samplesPerFrame = bench->GetSamplesPerFrame(i);

          if (kUsage.available) {
            result_data.hasRegisterTelemetry = true;
            result_data.vgprCount = kUsage.vgprCount;
            result_data.sgprCount = kUsage.sgprCount;
            result_data.ldsSizeBytes = kUsage.ldsSizeBytes;
            result_data.scratchSizeBytes = kUsage.scratchSizeBytes;
            result_data.codeSizeBytes = kUsage.codeSizeBytes;
            result_data.maxWavesPerSimd = kUsage.maxWavesPerSimd;
            result_data.compilerTarget = kUsage.compilerNotes;

            if (verbose) {
              std::cout << " [COMPILER TELEMETRY " << ComputeBackendFactory::getBackendName(context->getBackend())
                        << "] VGPRs: " << kUsage.vgprCount
                        << (kUsage.sgprCount > 0 ? (" | SGPRs: " + std::to_string(kUsage.sgprCount)) : "")
                        << " | LDS: " << kUsage.ldsSizeBytes << " B"
                        << " | Scratch/Spill: " << kUsage.scratchSizeBytes << " B"
                        << (kUsage.codeSizeBytes > 0 ? (" | Code: " + std::to_string(kUsage.codeSizeBytes) + " B") : "")
                        << (kUsage.maxWavesPerSimd > 0 ? (" | Occupancy: " + std::to_string(kUsage.maxWavesPerSimd) + "/16 waves (" + std::to_string(static_cast<int>(kUsage.maxWavesPerSimd * 100.0 / 16.0)) + "%)") : "")
                        << " (" << kUsage.compilerNotes << ")"
                        << std::endl;
            }
          }

          if (measuredPerfCounters.available) {
            result_data.hasPerfQueryTelemetry = true;
            result_data.perfCounters = measuredPerfCounters;

            if (verbose) {
              std::cout << " [HARDWARE TELEMETRY VK_KHR_performance_query] Active Cycles: "
                        << measuredPerfCounters.gpuActiveCycles
                        << " | Waves: " << measuredPerfCounters.waves
                        << " | VALU Insts: " << measuredPerfCounters.valuInstructions
                        << " | SALU Insts: " << measuredPerfCounters.saluInstructions
                        << " | VALU Busy: " << std::fixed << std::setprecision(1) << measuredPerfCounters.valuBusyPct << "%"
                        << " | SALU Busy: " << measuredPerfCounters.saluBusyPct << "%"
                        << " | VRAM Read: " << (static_cast<double>(measuredPerfCounters.vramReadBytes) / (1024.0 * 1024.0)) << " MB"
                        << " | L0 Hit: " << measuredPerfCounters.l0CacheHitRatio << "%"
                        << " | L1 Hit: " << measuredPerfCounters.l1CacheHitRatio << "%"
                        << std::defaultfloat
                        << std::endl;
            }
          }

          const double effective_time_ms =
              (stat_med_ms > 0.0) ? stat_med_ms : total_time_ms;
          if (avgPowerWatts > 0.0f && effective_time_ms > 0.0) {
            result_data.hasPowerTelemetry = true;
            result_data.powerWatts = avgPowerWatts;
            const double durationSec = effective_time_ms / 1000.0;
            if (powerStart.hasEnergyCounter && powerEnd.hasEnergyCounter &&
                powerEnd.energyMicroJoules > powerStart.energyMicroJoules) {
              result_data.energyJoules =
                  static_cast<double>(powerEnd.energyMicroJoules -
                                      powerStart.energyMicroJoules) *
                  1e-6;
            } else {
              result_data.energyJoules =
                  static_cast<double>(avgPowerWatts) * (wall_elapsed_ms / 1000.0);
            }
            if ((!powerStart.hasEnergyCounter || !powerEnd.hasEnergyCounter) &&
                wall_elapsed_ms < 2000.0 &&
                (formatter->getShowPower() || result_data.hasPowerTelemetry)) {
              appendSupportCaveat(
                  "Power sampled via lagging hwmon power1_average over <2s window");
            }

            if ((result_data.metric == "TFLOPS" || result_data.metric == "GFLOPS" ||
                 result_data.metric == "TOPS") &&
                result_data.operations > 0) {
              double ops12 = (static_cast<double>(result_data.operations) / durationSec) / 1e12;
              if (ops12 > 0.0) {
                result_data.joulesPerUnit = avgPowerWatts / ops12;
                result_data.unitPerWatt = (ops12 * 1000.0) / avgPowerWatts;
                result_data.efficiencyUnit = (result_data.metric == "TOPS") ? "J/TOP" : "J/TFLOP";
              }
            } else if ((result_data.metric == "GB/s" || result_data.metric == "TB/s") &&
                       result_data.operations > 0) {
              double gbps = (static_cast<double>(result_data.operations) / durationSec) / 1e9;
              if (gbps > 0.0) {
                result_data.joulesPerUnit = avgPowerWatts / gbps;
                result_data.unitPerWatt = gbps / avgPowerWatts; // GB/Joule
                result_data.efficiencyUnit = "J/GB";
              }
            } else if (result_data.component == "Ray Tracing" && result_data.operations > 0) {
              if (result_data.metric == "GIS/s") {
                double gis = (static_cast<double>(result_data.operations) / durationSec) / 1e9;
                if (gis > 0.0) {
                  result_data.joulesPerUnit = avgPowerWatts / gis;
                  result_data.unitPerWatt = (gis * 1000.0) / avgPowerWatts; // MIS/Joule
                  result_data.efficiencyUnit = "J/GIS";
                }
              } else {
                double munits = (static_cast<double>(result_data.operations) / durationSec) / 1e6;
                if (munits > 0.0) {
                  result_data.joulesPerUnit = avgPowerWatts / munits;
                  result_data.unitPerWatt = (munits * 1000.0) / avgPowerWatts; // kUnits/Joule
                  if (result_data.metric == "MTris/s") {
                    result_data.efficiencyUnit = "J/MTri";
                  } else if (result_data.metric == "MInst/s") {
                    result_data.efficiencyUnit = "J/MInst";
                  } else if (result_data.metric == "MRecords/s") {
                    result_data.efficiencyUnit = "J/MRecord";
                  } else if (result_data.metric == "MHits/s") {
                    result_data.efficiencyUnit = "J/MHit";
                  } else {
                    result_data.efficiencyUnit = "J/MRay";
                  }
                }
              }
            } else if (result_data.component == "Scheduling" && result_data.operations > 0) {
              if (result_data.metric == "GOPS") {
                double gops = (static_cast<double>(result_data.operations) / durationSec) / 1e9;
                if (gops > 0.0) {
                  result_data.joulesPerUnit = avgPowerWatts / gops;
                  result_data.unitPerWatt = gops / avgPowerWatts;
                  result_data.efficiencyUnit = "J/GOP";
                }
              } else if (result_data.metric == "MRecords/s") {
                double mrec = (static_cast<double>(result_data.operations) / durationSec) / 1e6;
                if (mrec > 0.0) {
                  result_data.joulesPerUnit = avgPowerWatts / mrec;
                  result_data.unitPerWatt = (mrec * 1000.0) / avgPowerWatts;
                  result_data.efficiencyUnit = "J/MRecord";
                }
              }
            }

            if (verbose && result_data.hasPowerTelemetry) {
              std::cout << " [POWER & ENERGY] Measured: " << ResultFormatter::formatDouble(result_data.powerWatts, 1) << " W"
                        << " | Energy: " << ResultFormatter::formatDouble(result_data.energyJoules, 2) << " J";
              if (result_data.joulesPerUnit > 0.0) {
                std::cout << " | Efficiency: " << ResultFormatter::formatDouble(result_data.joulesPerUnit, 2) << " " << result_data.efficiencyUnit;
                if (result_data.efficiencyUnit == "J/TFLOP") {
                  std::cout << " (" << ResultFormatter::formatDouble(result_data.unitPerWatt, 1) << " GFLOPS/W)";
                } else if (result_data.efficiencyUnit == "J/TOP") {
                  std::cout << " (" << ResultFormatter::formatDouble(result_data.unitPerWatt, 1) << " GOPS/W)";
                } else if (result_data.efficiencyUnit == "J/GB") {
                  std::cout << " (" << ResultFormatter::formatDouble(result_data.unitPerWatt, 2) << " GB/J)";
                } else if (result_data.efficiencyUnit == "J/MRay") {
                  std::cout << " (" << ResultFormatter::formatDouble(result_data.unitPerWatt, 1) << " kRays/J)";
                } else if (result_data.efficiencyUnit == "J/MTri") {
                  std::cout << " (" << ResultFormatter::formatDouble(result_data.unitPerWatt, 1) << " kTris/J)";
                } else if (result_data.efficiencyUnit == "J/MInst") {
                  std::cout << " (" << ResultFormatter::formatDouble(result_data.unitPerWatt, 1) << " kInst/J)";
                } else if (result_data.efficiencyUnit == "J/MRecord") {
                  std::cout << " (" << ResultFormatter::formatDouble(result_data.unitPerWatt, 1) << " kRecords/J)";
                } else if (result_data.efficiencyUnit == "J/MHit") {
                  std::cout << " (" << ResultFormatter::formatDouble(result_data.unitPerWatt, 1) << " kHits/J)";
                } else if (result_data.efficiencyUnit == "J/GIS") {
                  std::cout << " (" << ResultFormatter::formatDouble(result_data.unitPerWatt, 1) << " MIS/J)";
                }
              }
              std::cout << std::endl;
            }
          }

          formatter->addResult(result_data);
          double headline_ms =
              (result_data.median_time_ms > 0.0) ? result_data.median_time_ms : result_data.time_ms;
          double opsPerSec = (headline_ms > 0.0 && result_data.operations > 0)
              ? (static_cast<double>(result_data.operations) / headline_ms) * 1000.0
              : 0.0;
          char scoreBuf[64];
          if (result_data.metric.find("TFLOPS") != std::string::npos || result_data.metric.find("TOPS") != std::string::npos) {
            snprintf(scoreBuf, sizeof(scoreBuf), "%.2f %s", opsPerSec / 1e12, result_data.metric.c_str());
          } else if (result_data.metric.find("GOPS") != std::string::npos || result_data.metric.find("GFLOPS") != std::string::npos) {
            snprintf(scoreBuf, sizeof(scoreBuf), "%.2f %s", opsPerSec / 1e9, result_data.metric.c_str());
          } else if (result_data.metric.find("TB/s") != std::string::npos) {
            snprintf(scoreBuf, sizeof(scoreBuf), "%.2f TB/s", opsPerSec / 1e12);
          } else if (result_data.metric.find("GB/s") != std::string::npos) {
            snprintf(scoreBuf, sizeof(scoreBuf), "%.1f GB/s", opsPerSec / 1e9);
          } else if (result_data.metric.find("GIS/s") != std::string::npos) {
            snprintf(scoreBuf, sizeof(scoreBuf), "%.2f GIS/s", opsPerSec / 1e9);
          } else if (result_data.metric.find("MRays/s") != std::string::npos) {
            snprintf(scoreBuf, sizeof(scoreBuf), "%.1f MRays/s", opsPerSec / 1e6);
          } else if (result_data.metric.find("GPixels/s") != std::string::npos) {
            snprintf(scoreBuf, sizeof(scoreBuf), "%.2f GPixels/s", opsPerSec / 1e9);
          } else if (result_data.metric.find("ns") != std::string::npos) {
            double nsVal = (result_data.operations > 0) ? ((headline_ms * 1e6) / result_data.operations) : headline_ms;
            snprintf(scoreBuf, sizeof(scoreBuf), "%.1f ns", nsVal);
          } else if (result_data.metric.find("us") != std::string::npos) {
            double usVal = (result_data.operations > 0) ? ((headline_ms * 1000.0) / result_data.operations) : (headline_ms * 1000.0);
            snprintf(scoreBuf, sizeof(scoreBuf), "%.1f us", usVal);
          } else if (result_data.metric.find("M") != std::string::npos) {
            snprintf(scoreBuf, sizeof(scoreBuf), "%.1f %s", opsPerSec / 1e6, result_data.metric.c_str());
          } else {
            snprintf(scoreBuf, sizeof(scoreBuf), "%.1f %s", opsPerSec, result_data.metric.c_str());
          }

          if (isInteractive) {
            // Print concise completed line above next spinner? Keep transient single-line progress clean.
            // Update last score inline before moving on.
            std::cout << "\r\033[K  \033[32m✔\033[0m [" << (taskIdx + 1) << "/" << totalPlannedTasks << "] "
                      << interactiveDisp << " \033[32m[" << scoreBuf << "]\033[0m" << std::endl;
          } else if (!quiet && !verbose) {
            std::cout << " Done. [" << scoreBuf << "]" << std::endl;
          }
          numBenchmarksRun++;
          taskIdx++;
          if (onResult) {
            onResult(result_data);
          }
          context->waitIdle();
          if (rraTrace) {
            context->presentFrame();
          }
        } catch (const std::exception &e) {
          context->abortBatch();
          taskIdx++;
          executionFailure = true;
          if (!verbose) {
            if (!quiet) {
              std::cout << " Failed (" << e.what() << ")" << std::endl;
            } else {
              std::cerr << " [ERROR] Task " << bench_name << " failed: " << e.what() << std::endl;
            }
          } else {
            std::cerr << "Error running task " << bench_name << ": " << e.what() << std::endl;
          }

          std::string errStr = e.what();
          ResultData fail_data;
          fail_data.backendName = ComputeBackendFactory::getBackendName(context->getBackend());
          fail_data.deviceName = info.name;
          fail_data.vendorId = info.vendorID;
          fail_data.deviceId = info.deviceID;
          fail_data.benchmarkName = bench_name;
          fail_data.component = bench->GetComponent(i);
          fail_data.subcategory = bench->GetSubCategory(i);
          fail_data.metric = bench->GetMetric(i);
          fail_data.operations = 0;
          fail_data.time_ms = -2.0; // Signals error/failure
          fail_data.isEmulated = false;
          fail_data.isUnsupported = false;
          fail_data.isValid = false;
          fail_data.maxWorkGroupSize = info.maxWorkGroupSize;
          fail_data.deviceIndex = context->getSelectedDeviceIndex();
          fail_data.configIndex = i;
          fail_data.sortWeight = bench->GetSortWeight(i);
          fail_data.operationalIntensity = bench->GetOperationalIntensity(i);
          fail_data.width = bench->IsResolutionDependent(i) ? effectiveWidth : 0u;
          fail_data.height = bench->IsResolutionDependent(i) ? effectiveHeight : 0u;
          fail_data.errorString = errStr;

          formatter->addResult(fail_data);
          if (onResult) {
            onResult(fail_data);
          }

          bool isLost = (errStr.find("DEVICE_LOST") != std::string::npos ||
                         errStr.find("timed out") != std::string::npos ||
                         errStr.find("timeout") != std::string::npos ||
                         errStr.find("context lost") != std::string::npos ||
                         errStr.find("Device lost") != std::string::npos ||
                         errStr.find("result: -4") != std::string::npos);
          if (isLost) {
            deviceLost = true;
            std::cerr << "  [CRITICAL] GPU device hung or lost during " << bench_name
                      << ". Aborting remaining tasks on this device." << std::endl;
            for (size_t remPos = cPos + 1; remPos < group.configs.size(); ++remPos) {
              emitAbortedTask(bench, group.configs[remPos], "Aborted: GPU device hung/lost");
            }
            break;
          }
        }
      }

      // Immediate per-benchmark visual parity / preview capture before releasing VRAM
      if (!deviceLost && (!cancelToken || !cancelToken->load()) && bench->HasVisualVerification()) {
        try {
          bench->RunVisualVerification(isInteractive);
        } catch (const std::exception &e) {
          parityFailure = true;
          if (verbose || verifyParity) {
            std::cerr << "Visual verification error on " << bench->GetName() << ": " << e.what() << std::endl;
          }
        } catch (...) {
          parityFailure = true;
          if (verbose || verifyParity) {
            std::cerr << "Visual verification error on " << bench->GetName() << ": unknown exception" << std::endl;
          }
        }
      }

      // Immediate per-benchmark Teardown() — releases scene BVH/buffers before next benchmark/scene
      try {
        bench->Teardown();
      } catch (const std::exception &e) {
        if (bench->HasParityFailure()) {
          parityFailure = true;
        }
        std::string err = e.what();
        if (err.find("parity") != std::string::npos || err.find("Parity") != std::string::npos) {
          parityFailure = true;
        }
        if (verbose || verifyParity) {
          std::cerr << "Error tearing down " << bench->GetName() << ": "
                    << e.what() << std::endl;
        }
      } catch (...) {
        if (bench->HasParityFailure()) {
          parityFailure = true;
        }
        if (verbose || verifyParity) {
          std::cerr << "Error tearing down " << bench->GetName() << ": unknown exception"
                    << std::endl;
        }
      }
      if (bench->HasParityFailure()) {
        parityFailure = true;
      }
    }

    if (!deviceLost && totalPlannedTasks > 0) {
      if (hasVisualVerification && !quiet && !verbose && !onResult) {
        std::cout << "\r\033[K  \033[32m✔\033[0m Benchmark execution, visual parity & frame export complete ("
                  << totalPlannedTasks << " workloads)." << std::endl;
      } else if (!quiet && isInteractive) {
        std::cout << "\r\033[K  \033[32m✔\033[0m Benchmark suite completed ("
                  << totalPlannedTasks << " workloads)." << std::endl;
      }
    }

#ifdef HAVE_VULKAN
    if (auto *vc = dynamic_cast<VulkanContext *>(context)) {
      vc->flushPipelineCacheToDisk();
    }
#endif
  } catch (const std::exception &e) {
    std::cerr << "Error processing device: " << e.what() << std::endl;
  }
}

void BenchmarkRunner::runHostBenchmarks(const std::vector<std::string> &benchmarks_to_run) {
  utils::SleepInhibitor sleep_guard("Running GPU benchmarks");

  initRunConfig(benchmarks_to_run);

  bool headerPrinted = false;
  struct DummyHostContext : public IComputeContext {
    ComputeBackend getBackend() const override { return ComputeBackend::Vulkan; }
    bool isAvailable() const override { return true; }
    const std::vector<DeviceInfo> &getDevices() const override { static std::vector<DeviceInfo> d; return d; }
    DeviceInfo getCurrentDeviceInfo() const override { return {}; }
    uint32_t getSelectedDeviceIndex() const override { return 0; }
    void pickDevice(uint32_t) override {}
    ComputeBuffer createBuffer(size_t, const void *) override { return nullptr; }
    void releaseBuffer(ComputeBuffer) override {}
    void writeBuffer(ComputeBuffer, size_t, size_t, const void *) override {}
    void readBuffer(ComputeBuffer, size_t, size_t, void *) const override {}
    ComputeKernel createKernel(const std::string &, const std::string &, uint32_t) override { return nullptr; }
    void releaseKernel(ComputeKernel) override {}
    void setKernelArg(ComputeKernel, uint32_t, size_t, const void *) override {}
    void setKernelArg(ComputeKernel, uint32_t, ComputeBuffer) override {}
    void setKernelAS(ComputeKernel, uint32_t, AccelerationStructure) override {}
    void dispatch(ComputeKernel, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) override {}
    void waitIdle() override {}
  } dummy;
  IComputeContext *context = contexts.empty() ? &dummy : contexts[0];

  for (auto &bench : benchmarks) {
    if (bench->IsDeviceDependent())
      continue;

    bool should_run = false;
    if (effective_benchmarks.empty()) {
      should_run = true;
    } else {
      for (const auto &run_name : lower_benchmarks_to_run) {
        if (benchmarkMatches(bench.get(), run_name)) {
          should_run = true;
          break;
        }
      }
    }

    if (should_run) {
      const bool isInteractive = !quiet && !verbose && !onResult && isatty(fileno(stdout));
      if (!headerPrinted) {
        if (verbose && !quiet) {
          std::cout << " [System] Host CPU" << std::endl;
          std::cout << "  - Threads:      "
                    << std::thread::hardware_concurrency() << std::endl;
          std::cout << std::endl;
        }
        headerPrinted = true;
      }

      try {
        if (verbose) {
          std::cout << "Setting up " << bench->GetName() << "..." << std::endl;
        }
        bench->SetResolution(renderWidth, renderHeight);
        bench->Setup(*context, KernelPath::find());

        uint32_t num_configs = bench->GetNumConfigs();

        for (uint32_t i = 0; i < num_configs; ++i) {
          if (cancelToken && cancelToken->load()) {
            break;
          }
          if (!g_targetConfigs.empty()) {
            if (std::find(g_targetConfigs.begin(), g_targetConfigs.end(), static_cast<int>(i)) == g_targetConfigs.end()) {
              continue;
            }
          } else if (targetConfig >= 0 && static_cast<int>(i) != targetConfig) {
            continue;
          }
          std::string bName = bench->GetName();
          std::string config_name = bench->GetConfigName(i);
          std::string bench_name = bName;
          if (!config_name.empty()) {
            bench_name += " (" + config_name + ")";
          }
          std::string keyIndex = bName + "#" + std::to_string(i);

          if (!workloadFilter.empty()) {
            bool matched = false;
            for (const auto &filt : workloadFilter) {
              if (filt == bName || filt == keyIndex || filt == config_name || filt == bench_name) {
                matched = true;
                break;
              }
            }
            if (!matched) {
              continue;
            }
          }

          if (verbose) {
            std::cout << "[Sys] Running " << bench_name << "..." << std::endl;
          } else if (isInteractive) {
            std::cout << "\r\033[K  \033[36m⠋\033[0m [System] Running " << bench_name << "..." << std::flush;
          }

          if (onResult) {
            ResultData start_data;
            start_data.backendName = "System";
            start_data.deviceName = "Host CPU";
            start_data.benchmarkName = bench_name;
            start_data.component = bench->GetComponent(i);
            start_data.subcategory = bench->GetSubCategory(i);
            start_data.metric = bench->GetMetric(i);
            start_data.operations = 0;
            start_data.time_ms = -1.0;
            start_data.isEmulated = false;
            start_data.isUnsupported = false;
            start_data.maxWorkGroupSize = 0;
            start_data.deviceIndex = 0xFFFFFFFF;
            start_data.configIndex = i;
            start_data.sortWeight = bench->GetSortWeight(i);
            start_data.operationalIntensity = bench->GetOperationalIntensity(i);
            onResult(start_data);
          }

          struct HostConfigGuard {
            IBenchmark *b;
            uint32_t idx;
            ~HostConfigGuard() {
              try {
                b->ReleaseConfigResources(idx);
              } catch (...) {
              }
            }
          };
          bench->PrepareConfig(i);
          HostConfigGuard hostCfgGuard{bench.get(), i};

          const double target_warmup_ms = 150.0;
          const double target_measurement_ms = 500.0;

          if (profileSnapshot) {
            if (!cancelToken || !cancelToken->load()) {
              bench->Run(i);
            }
          } else {
            double warmup_elapsed_ms = 0.0;
            auto warmup_start = std::chrono::high_resolution_clock::now();
            while (warmup_elapsed_ms < target_warmup_ms) {
              if (cancelToken && cancelToken->load()) {
                break;
              }
              bench->Run(i);
              auto now = std::chrono::high_resolution_clock::now();
              warmup_elapsed_ms =
                  std::chrono::duration<double, std::milli>(now - warmup_start)
                      .count();
            }
          }

          double total_time_ms = 0.0;
          uint64_t total_invocations = 0;
          std::vector<double> sample_durations;
          while ((profileSnapshot && sample_durations.empty()) ||
                 (!profileSnapshot && total_time_ms < target_measurement_ms)) {
            if (cancelToken && cancelToken->load()) {
              break;
            }
            auto s_start = std::chrono::high_resolution_clock::now();
            bench->Run(i);
            auto s_end = std::chrono::high_resolution_clock::now();
            double sample_ms =
                std::chrono::duration<double, std::milli>(s_end - s_start)
                    .count();
            if (sample_ms <= 0.0) {
              sample_ms = 0.0001;
            }
            total_time_ms += sample_ms;
            total_invocations++;
            sample_durations.push_back(sample_ms);
          }

          bool isValid = bench->ValidateResults(i);
          if (!isValid) {
            validationFailure = true;
          }

          BenchmarkResult bench_result = bench->GetResult(i);

          double stat_min_ms = total_time_ms;
          double stat_med_ms = total_time_ms;
          double stat_mean_ms = total_time_ms;
          double stat_p95_ms = total_time_ms;
          if (!sample_durations.empty()) {
            std::vector<double> sorted_samples = sample_durations;
            std::sort(sorted_samples.begin(), sorted_samples.end());
            size_t S = sorted_samples.size();
            double min_per_inv = sorted_samples.front();
            double mean_per_inv = total_time_ms / static_cast<double>(S);
            double med_per_inv = (S % 2 == 1)
                ? sorted_samples[S / 2]
                : 0.5 * (sorted_samples[S / 2 - 1] + sorted_samples[S / 2]);
            size_t p95_idx =
                std::min(static_cast<size_t>(std::ceil(0.95 * S)) - 1, S - 1);
            double p95_per_inv = sorted_samples[p95_idx];

            stat_min_ms = min_per_inv * total_invocations;
            stat_med_ms = med_per_inv * total_invocations;
            stat_mean_ms = mean_per_inv * total_invocations;
            stat_p95_ms = p95_per_inv * total_invocations;
          }

          ResultData result_data;
          result_data.backendName = "System";
          result_data.deviceName = "Host CPU";
          result_data.benchmarkName = bench_name;
          result_data.metric = bench->GetMetric(i);
          result_data.operations =
              bench_result.operations * total_invocations;
          result_data.invocations = (total_invocations > 0) ? total_invocations : 1ULL;
          result_data.time_ms = total_time_ms;
          result_data.min_time_ms = stat_min_ms;
          result_data.median_time_ms = stat_med_ms;
          result_data.mean_time_ms = stat_mean_ms;
          result_data.p95_time_ms = stat_p95_ms;
          result_data.sample_count =
              static_cast<uint32_t>(sample_durations.size());
          result_data.sample_durations_ms = sample_durations;
          result_data.isValid = isValid;
          result_data.isEmulated = bench->IsEmulated(i);
          result_data.supportNote = bench->GetConfigCaveat(i);
          result_data.component = bench->GetComponent(i);
          result_data.subcategory = bench->GetSubCategory(i);
          result_data.maxWorkGroupSize = 0;
          result_data.deviceIndex = 0xFFFFFFFF;
          result_data.configIndex = i;
          result_data.sortWeight = bench->GetSortWeight(i);
          result_data.operationalIntensity = bench->GetOperationalIntensity(i);

          formatter->addResult(result_data);
          numBenchmarksRun++;
          if (onResult) {
            onResult(result_data);
          }
        }
        bench->Teardown();
      } catch (const std::exception &e) {
        executionFailure = true;
        ResultData fail_data;
        fail_data.backendName = "System";
        fail_data.deviceName = "Host CPU";
        fail_data.benchmarkName = bench->GetName();
        fail_data.component = "System";
        fail_data.subcategory = bench->GetSubCategory(0);
        fail_data.metric = bench->GetMetric(0);
        fail_data.operations = 0;
        fail_data.time_ms = -2.0;
        fail_data.isEmulated = false;
        fail_data.isUnsupported = false;
        fail_data.maxWorkGroupSize = 0;
        fail_data.deviceIndex = 0xFFFFFFFF;
        fail_data.configIndex = 0;
        fail_data.sortWeight = bench->GetSortWeight(0);
        fail_data.operationalIntensity = bench->GetOperationalIntensity(0);
        fail_data.errorString = e.what();
        formatter->addResult(fail_data);
        if (onResult) {
          onResult(fail_data);
        }
        if (verbose) {
          std::cerr << "Error running " << bench->GetName() << ": " << e.what()
                    << std::endl;
        }
        try {
          bench->Teardown();
        } catch (...) {
        }
      }
    }
  }
  const bool isInteractive = !quiet && !verbose && !onResult && isatty(fileno(stdout));
  if (headerPrinted && isInteractive) {
    std::cout << "\r\033[K" << std::flush;
  }
}

void BenchmarkRunner::printReport() {
  if (onResult) {
    return;
  }
  if (verbose) {
    std::cout << "\r\033[K" << std::flush;
  }
  formatter->print();
}

void BenchmarkRunner::run(const std::vector<std::string> &benchmarks_to_run) {
  utils::SleepInhibitor sleepInhibitor("Running GPU compute benchmarks");
  initRunConfig(benchmarks_to_run);

  for (auto *context : contexts) {
    if (cancelToken && cancelToken->load()) {
      break;
    }
    runForContext(context, benchmarks_to_run);
  }

  if (!cancelToken || !cancelToken->load()) {
    runHostBenchmarks(benchmarks_to_run);
  }

  if (!onResult) {
    printReport();
  }
}
