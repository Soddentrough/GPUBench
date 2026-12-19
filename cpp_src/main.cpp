#include "CLI11.hpp"
#include "benchmarks/RayAnyHitBench.h"
#include "benchmarks/RayDivergenceBench.h"
#include "benchmarks/RayIntersectBench.h"
#include "benchmarks/RayRawTraversalBench.h"
#include "benchmarks/DualIssueBench.h"
#include "core/BenchmarkRunner.h"
#include "core/ComputeBackendFactory.h"
#include "core/ResultFormatter.h"
#include "core/ResultImporter.h"
#include "core/RooflineModel.h"
#include "core/RunnerAPI.h"
#include "utils/HardwareTelemetry.h"
#include "utils/IsaDumper.h"
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

#ifdef HAVE_VULKAN
#include <vulkan/vulkan.h>
#endif

#ifdef _WIN32
#include <windows.h>
#endif



int main(int argc, char **argv) {
#ifdef _WIN32
  // Set console output to UTF-8
  SetConsoleOutputCP(CP_UTF8);
#endif

  CLI::App app{"GPUBench"};
  app.set_version_flag("-v,--version", GPUBENCH_VERSION);

  static constexpr const char *kCliFooter =
      "\nBENCHMARK GROUPS & INCLUDED TESTS:\n"
      "  compute     Compute arithmetic units (vector, matrix & sparse tensor operations):\n"
      "              FP64, FP32, ILP & Dual-Issue, LDS Bank Conflicts,\n"
      "              FP16, FP8, INT8, BF16, FP6, FP4, INT4, SparseMatrix (2:4), CoopVector (capability-probed)\n"
      "  memory      VRAM, cache hierarchy & PCIe/host-device interconnect:\n"
      "              Device Memory Bandwidth, L0/L1/L2/L3 Cache Bandwidth,\n"
      "              L0 Vector Cache Latency (16 KB), Cache Latency Curve,\n"
      "              Interconnect (PCIe H2D/D2H/Bidir, ReBAR, Unified Memory, Multi-GPU P2P)\n"
      "  scheduling  Multi-queue async overlap & GPU-driven compute dispatch:\n"
      "              AsyncOverlap (Graphics + Async Compute + Copy DMA), GPU-Driven Compute Dispatch\n"
      "  graphics    All 3D graphics rendering pipelines (combines 'raster' and 'raytracing', alias: 'gfx'):\n"
      "              Runs both fixed-function rasterization (ROP) and hardware ray tracing\n"
      "  raster      Fixed-function rasterization & ROP pixel fill rates (subset of graphics):\n"
      "              Pixel Fill Rate (RGBA8, RGBA16F HDR, Alpha Blending)\n"
      "  raytracing  Hardware BVH traversal, intersection & scheduling (subset of graphics, alias: 'rt'):\n"
      "              RayRawTraversal (Coherent Triangles & Deep Multi-Layer BVH8),\n"
      "              RayIntersect, RayAnyHit, RayOMM (Opacity Micromaps), RayProcedural,\n"
      "              RayDivergence, RayPayload, RayASBuild, RayScheduling (Megakernel vs DGC / SER)\n"
      "  system      Host CPU & RAM system memory:\n"
      "              System Memory Bandwidth (Multi & Single-Threaded), System Memory Latency\n"
      "  all         Run all benchmark groups across enabled devices\n\n"
      "METHODOLOGY DISCLOSURES & EXECUTION NOTES:\n"
      "  Baseline:    Vulkan backend targets Vulkan 1.4 with VMA 3.5.0 and persistent disk VkPipelineCache.\n"
      "  Precisions:  BF16, FP8, FP6, FP4, INT4, SparseMatrix, CoopVector, and RayOMM require native\n"
      "               hardware and API/driver support; unsupported combinations report UNSUPPORTED\n"
      "               without silent fallback or fake stubs.\n"
      "  Roofline:    Pass --roofline to print an Empirical Roofline Model table (ridge points & bottleneck\n"
      "               classification) from measured memory/cache ceilings and compute peaks.\n"
      "  Validation:  Executed benchmarks always verify output buffers analytically and exit non-zero on INVALID.\n"
      "  Strict Mode: --strict aborts execution with a non-zero exit code if active background GPU contention\n"
      "               is detected (override with -f/--force).\n";

  class PreservedFooterFormatter : public CLI::Formatter {
  public:
    PreservedFooterFormatter() { enable_footer_formatting_ = false; }
    std::string make_footer(const CLI::App *) const override {
      return kCliFooter;
    }
  };
  app.formatter(std::make_shared<PreservedFooterFormatter>());

  std::vector<std::string> benchmarks_to_run;
  app.add_option("-b,--benchmarks,--benchmark", benchmarks_to_run,
                 "Benchmarks to run (comma-separated, can also be a group name)")
      ->delimiter(',');

  std::vector<std::string> groups_to_run;
  app.add_option("-g,--groups,--group", groups_to_run,
                 "Benchmark group(s) to run: compute, memory, scheduling, graphics, raster, raytracing, system (or all)")
      ->delimiter(',');

  bool list_benchmarks = false;
  app.add_flag("--list-benchmarks,--list", list_benchmarks,
               "List available benchmarks (organized by group)");

  bool list_groups = false;
  app.add_flag("--list-groups", list_groups,
               "List available benchmark groups");

  std::vector<uint32_t> device_indices;
  app.add_option("-d,--device", device_indices,
                 "Device(s) to use (comma-separated)")
      ->delimiter(',');

  bool list_devices = false;
  app.add_flag("-l,--list-devices", list_devices, "List available devices");

  bool list_backends = false;
  app.add_flag("--list-backends", list_backends, "List available backends");

  std::vector<std::string> backend_strs;
  app.add_option("-k,--backend", backend_strs,
                 "Backend to use: auto, vulkan, opencl, rocm (default: auto)")
      ->delimiter(',');

  bool verbose = false;
  app.add_flag("--verbose", verbose, "Enable verbose logging");

  bool debug = false;
  app.add_flag("--debug", debug, "Enable debug logging (implies verbose)");

  bool quiet = false;
  app.add_flag("-q,--quiet", quiet, "Suppress progress output and decorative banners");

  bool show_power = false;
  app.add_flag("--power", show_power,
               "Display power and energy efficiency telemetry inline in benchmark tables");

  bool show_telemetry = false;
  app.add_flag("--telemetry", show_telemetry,
               "Display hardware performance counters and compiler register telemetry inline in benchmark tables");

  bool show_roofline = false;
  app.add_flag("--roofline", show_roofline,
               "Compute and display the Empirical Roofline Model (ridge points and bottleneck analysis)");

  bool dump_geometry = false;
  app.add_flag("--dump-geometry", dump_geometry,
               "Dump ray tracing geometry to OBJ files");

  bool dump_renders = false;
  app.add_flag("--dump-renders,--dump", dump_renders,
               "Dump and analytically compare rendered frames between Megakernel and DGC (default: disabled)");
  bool no_dump_renders = false;
  app.add_flag("--no-dump-renders,--no-dump", no_dump_renders,
               "Disable render dumping and image comparisons");

  bool verify_parity = false;
  app.add_flag("--verify-parity", verify_parity,
               "Enforce visual parity gating between Megakernel and DGC (fails if PSNR < 45 dB or discrepancy > 0.01%)");

  bool strict = false;
  app.add_flag("--strict", strict,
               "Enforce strict execution hygiene; aborts with a non-zero exit code if active background GPU contention is detected (override with -f/--force)");

  bool force = false;
  app.add_flag("-f,--force", force,
               "Bypass background contention checks and force benchmark execution");

  std::string scene_str = "all";
  app.add_option("-s,--scene", scene_str,
                 "Ray tracing benchmark scenario: showroom, indoor, outdoor (landscape), forest, all (default: all)")
      ->check(CLI::IsMember({"showroom", "indoor", "outdoor", "landscape", "forest", "aaa_forest", "all"}, CLI::ignore_case));

  std::string resolution_str = "4k";
  app.add_option("-r,--res,--resolution", resolution_str,
                 "Resolution preset (auto, 8k, 4k, 1440p, 1080p, 720p, 1024x1024) or custom WxH (default: 4k)");

  std::vector<int> config_targets;
  app.add_option("-c,--config", config_targets,
                 "Run specific benchmark configuration index(es) (0-based, comma-separated)")
      ->delimiter(',');

  uint32_t bounce_depth = 5;
  app.add_option("--bounces", bounce_depth,
                 "Ray tracing path tracing bounce depth (2..8, default: 5)")
      ->check(CLI::Range(2u, 8u));

  uint32_t samples_per_pixel = 1;
  app.add_option("--spp", samples_per_pixel,
                 "Ray tracing path tracing samples per pixel (1..256, default: 1)")
      ->check(CLI::Range(1u, 256u));

  bool profile_snapshot = false;
  app.add_flag("--profile-snapshot", profile_snapshot,
               "Run in fast profiling snapshot mode (shortened time window for quick profiler traces)");

  bool rra_trace = false;
  app.add_flag("--rra", rra_trace,
               "Enable Radeon Raytracing Analyzer (RRA) trace capture (implies --profile-snapshot)");

  std::vector<std::string> dump_isa_targets;
  CLI::Option *opt_dump_isa = app.add_option(
      "--dump-isa", dump_isa_targets,
      "Disassemble shader/kernel hardware ISA and register statistics natively via VK_KHR_pipeline_executable_properties (accepts benchmark name or shader filename, or uses -b)")
      ->expected(0, 1)
      ->delimiter(',');

  std::string target_asic;
  app.add_option("--asic", target_asic,
                 "Target GPU architecture for ROCm code-object disassembly (auto-detected from active GPU if omitted)");

  bool full_isa = false;
  app.add_flag("--full-isa", full_isa,
               "Print entire shader/kernel ISA disassembly instead of just the hot loop when using --dump-isa");

  std::string output_json_path;
  CLI::Option *opt_output_json = app.add_option(
      "-o,--output,--output-json", output_json_path,
      "Write benchmark results to JSON file (optional file path, defaults to gpubench_<hostname>_<timestamp>.json)")
      ->expected(0, 1);

  std::string json_flag_path;
  CLI::Option *opt_json = app.add_option(
      "--json", json_flag_path,
      "Output benchmark results as JSON (optional file path, defaults to stdout)")
      ->expected(0, 1);

  std::vector<std::string> import_files;
  app.add_option("-i,--import,--input", import_files,
                 "Load and display results from benchmark JSON report file(s)")
      ->expected(1, -1);

  std::vector<std::string> compare_files;
  app.add_option("--compare", compare_files,
                 "Compare benchmark JSON report files side-by-side (e.g. --compare fileA.json fileB.json [fileC.json ...])")
      ->expected(1, -1);

  CLI11_PARSE(app, argc, argv);

  if (opt_dump_isa->count() > 0) {
    IsaDumperOptions isaOpts;
    for (const auto &t : dump_isa_targets) {
      if (!t.empty() && t[0] != '-') {
        isaOpts.targets.push_back(t);
      }
    }
    for (const auto &b : benchmarks_to_run) {
      isaOpts.targets.push_back(b);
    }
    if (isaOpts.targets.empty()) {
      std::cerr << "Error: --dump-isa requires at least one benchmark name or shader/kernel filename "
                   "(e.g. --dump-isa bf16 or --dump-isa -b bf16)." << std::endl;
      return EXIT_FAILURE;
    }
    isaOpts.backends = backend_strs;
    isaOpts.configs = config_targets;
    if (!device_indices.empty()) {
      isaOpts.deviceIndex = device_indices[0];
    }
    isaOpts.asic = target_asic;
    isaOpts.fullIsa = full_isa;
    return IsaDumper::dump(isaOpts);
  }

  bool want_json_output = false;
  if (opt_json->count() > 0) {
    want_json_output = true;
    if (json_flag_path.empty()) {
      output_json_path = "-";
    } else {
      output_json_path = json_flag_path;
    }
  } else if (opt_output_json->count() > 0) {
    want_json_output = true;
    if (output_json_path.empty()) {
      output_json_path = getDefaultJsonFilename();
    }
  }

  // Collect all files specified across --compare and -i/--import
  std::vector<std::string> all_compare_files;
  for (const auto &f : compare_files) {
    if (!f.empty()) all_compare_files.push_back(f);
  }
  for (const auto &f : import_files) {
    if (!f.empty() && std::find(all_compare_files.begin(), all_compare_files.end(), f) == all_compare_files.end()) {
      all_compare_files.push_back(f);
    }
  }

  // Handle multi-run comparison mode (>= 2 files)
  if (all_compare_files.size() >= 2) {
    std::vector<ImportedRun> runs;
    std::string err;
    if (!ResultImporter::loadFromFiles(all_compare_files, runs, err)) {
      std::cerr << "Error: " << err << std::endl;
      return EXIT_FAILURE;
    }
    ResultFormatter::printComparison(runs);
    return EXIT_SUCCESS;
  }

  if (!compare_files.empty() && all_compare_files.size() < 2) {
    std::cerr << "Error: --compare requires at least two JSON report files (e.g. --compare fileA.json fileB.json [fileC.json ...])" << std::endl;
    return EXIT_FAILURE;
  }

  // Handle single imported result file
  if (!import_files.empty()) {
    ImportedRun run;
    std::string err;
    if (!ResultImporter::loadFromFile(import_files[0], run, err)) {
      std::cerr << "Error: " << err << std::endl;
      return EXIT_FAILURE;
    }

    const bool jsonToStdout =
        want_json_output && (output_json_path == "-" || output_json_path == "stdout");
    if (!jsonToStdout) {
      ResultFormatter formatter;
      formatter.setShowPower(show_power);
      formatter.setShowTelemetry(show_telemetry);
      for (const auto &res : run.results) {
        formatter.addResult(res);
      }
      formatter.print();
      if (show_roofline) {
        gpubench::RooflineModel::printReport(
            gpubench::RooflineModel::analyze(run.results));
      }
    }

    // Also support re-exporting to json if requested (preserving imported profiles without live host probing)
    if (want_json_output) {
      auto parseHex = [](const std::string &hexStr) -> uint32_t {
        if (hexStr.empty()) return 0;
        try {
          return static_cast<uint32_t>(std::stoul(hexStr, nullptr, 0));
        } catch (...) {
          return 0;
        }
      };
      auto toDeviceProfile = [&](const ImportedDeviceProfile &imp) -> DeviceProfile {
        DeviceProfile dp;
        dp.backend = imp.backend;
        dp.deviceIndex = imp.deviceIndex;
        dp.deviceName = imp.deviceName;
        dp.vendorID = parseHex(imp.vendorId);
        dp.deviceID = parseHex(imp.deviceId);
        dp.driverName = imp.driverName;
        dp.driverInfo = imp.driverInfo;
        dp.driverVersion = imp.driverVersion;
        dp.apiVersion = imp.apiVersion;
        dp.vramTotalMb = imp.vramTotalMb;
        dp.computeUnits = imp.computeUnits;
        dp.subgroupSize = imp.subgroupSize;
        dp.maxWorkGroupSize = imp.maxWorkgroupSize;
        dp.isApu = imp.isApu;
        dp.rebarSupported = imp.rebarSupported;
        dp.rebarSizeBytes = imp.rebarSizeMb * 1024ULL * 1024ULL;
        dp.rayTracingSupported = imp.rayTracingSupported;
        dp.serSupported = imp.serSupported;
        dp.opacityMicromapSupported = imp.opacityMicromapSupported;
        dp.workGraphsSupported = imp.workGraphsSupported;
        dp.cooperativeMatrixSupported = imp.cooperativeMatrixSupported;
        dp.structuredSparsitySupported = imp.structuredSparsitySupported;
        dp.cooperativeVectorSupported = imp.cooperativeVectorSupported;
        dp.float16Supported = imp.float16Supported;
        dp.int8Supported = imp.int8Supported;
        dp.ocpFp6Supported = imp.ocpFp6Supported;
        dp.ocpFp4Supported = imp.ocpFp4Supported;
        dp.performanceQuerySupported = imp.performanceQuerySupported;
        return dp;
      };
      std::vector<DeviceProfile> importedProfiles;
      if (!run.deviceProfiles.empty()) {
        importedProfiles.reserve(run.deviceProfiles.size());
        for (const auto &imp : run.deviceProfiles) {
          importedProfiles.push_back(toDeviceProfile(imp));
        }
      } else if (!run.deviceProfile.deviceName.empty()) {
        importedProfiles.push_back(toDeviceProfile(run.deviceProfile));
      }

      std::string payload = resultsToJson(run.results, importedProfiles, nullptr,
                                          /*probeLiveContention=*/false);
      if (jsonToStdout) {
        std::cout << payload;
      } else {
        std::ofstream ofs(output_json_path, std::ios::out | std::ios::trunc);
        if (!ofs) {
          std::cerr << "Error: could not open output file '" << output_json_path << "'" << std::endl;
          return EXIT_FAILURE;
        }
        ofs << payload;
        std::cout << "\n  [JSON Report] Saved to: " << output_json_path << "\n" << std::endl;
      }
    }
    return EXIT_SUCCESS;
  }

  if (rra_trace) {
    profile_snapshot = true;
#ifdef __linux__
    setenv("MESA_VK_TRACE", "rra", 0);
    setenv("MESA_VK_TRACE_FRAME", "1", 0);
#endif
  }

  // Parse resolution (default: fixed 3840x2160 4K UHD across all devices;
  // 'auto' scales dynamically per-device from detected VRAM capacity)
  uint32_t render_width = 3840;
  uint32_t render_height = 2160;
  bool auto_resolution = false;
  std::string res_lower;
  for (char c : resolution_str) res_lower.push_back(std::tolower(static_cast<unsigned char>(c)));

  if (res_lower == "auto") {
    auto_resolution = true;
    render_width = 3840;
    render_height = 2160;
  } else if (res_lower == "8k" || res_lower == "4320p") {
    render_width = 7680;
    render_height = 4320;
  } else if (res_lower == "4k" || res_lower == "2160p" || res_lower == "uhd") {
    render_width = 3840;
    render_height = 2160;
  } else if (res_lower == "720p") {
    render_width = 1280;
    render_height = 720;
  } else if (res_lower == "1080p" || res_lower == "fhd") {
    render_width = 1920;
    render_height = 1080;
  } else if (res_lower == "1440p" || res_lower == "2k" || res_lower == "qhd") {
    render_width = 2560;
    render_height = 1440;
  } else if (res_lower == "1024x1024") {
    render_width = 1024;
    render_height = 1024;
  } else {
    auto xPos = res_lower.find('x');
    if (xPos != std::string::npos) {
      try {
        render_width = std::stoul(res_lower.substr(0, xPos));
        render_height = std::stoul(res_lower.substr(xPos + 1));
      } catch (...) {
        std::cerr << "Warning: Invalid resolution string '" << resolution_str
                  << "', defaulting to 4K (3840x2160)" << std::endl;
        render_width = 3840;
        render_height = 2160;
      }
    } else {
      std::cerr << "Warning: Unrecognized resolution preset '" << resolution_str
                << "', defaulting to 4K (3840x2160)" << std::endl;
      render_width = 3840;
      render_height = 2160;
    }
  }

  // Debug implies verbose
  if (debug) {
    verbose = true;
  }

  if (list_groups) {
    BenchmarkRunner runner({});
    std::cout << "Available benchmark groups:" << std::endl << std::endl;
    for (const auto &grp : runner.getAvailableGroups()) {
      std::cout << "  " << grp.name << "  (flag: -g " << grp.id << ")" << std::endl;
      std::cout << "    Description: " << grp.description << std::endl;
      std::cout << "    Benchmarks:  ";
      for (size_t i = 0; i < grp.benchmarks.size(); ++i) {
        std::cout << grp.benchmarks[i] << (i + 1 < grp.benchmarks.size() ? ", " : "");
      }
      std::cout << std::endl << std::endl;
    }
    return EXIT_SUCCESS;
  }

  if (list_backends) {
    auto apiList = GetAllComputeApiSupportAPI();
    std::cout << "Compute API Support & Diagnostics:" << std::endl << std::endl;
    for (const auto &api : apiList) {
      std::cout << "  [" << (api.isSupported ? "+" : "-") << "] " << api.label << ": "
                << (api.isSupported ? "SUPPORTED / AVAILABLE" : "UNSUPPORTED") << std::endl;
      std::cout << "      Status Note: " << api.reason << std::endl;
      if (!api.missingRequirement.empty()) {
        std::cout << "      Missing:     " << api.missingRequirement << std::endl;
      }
      std::cout << std::endl;
    }
    return EXIT_SUCCESS;
  }

  if (list_benchmarks) {
    BenchmarkRunner runner({});
    std::cout << "Available benchmarks (grouped):" << std::endl;
    auto findBenchPtr = [&](const std::string &name) -> const IBenchmark * {
      for (const auto &b : runner.getBenchmarkList()) {
        std::string bn = b->GetName();
        if (name == "RayScheduling" && bn.rfind("RayScheduling", 0) == 0) {
          return b.get();
        }
        if (bn == name) {
          return b.get();
        }
      }
      return nullptr;
    };
    for (const auto &grp : runner.getAvailableGroups()) {
      if (grp.id == "graphics") {
        continue;
      }
      std::cout << std::endl << "[" << grp.name << "]  (run group with: -g " << grp.id << ")" << std::endl;
      for (const auto &name : grp.benchmarks) {
        std::cout << "  - " << name << std::endl;
        if (verbose) {
          if (const IBenchmark *b = findBenchPtr(name)) {
            const uint32_t nCfg = b->GetNumConfigs();
            for (uint32_t c = 0; c < nCfg; ++c) {
              std::string cfgName = b->GetConfigName(c);
              if (cfgName.empty()) cfgName = "Default";
              std::cout << "      [" << c << "] " << cfgName << std::endl;
              BenchmarkExplanation exp = b->GetExplanation(c);
              if (!exp.whatItTests.empty())
                std::cout << "          TESTS:    " << exp.whatItTests << std::endl;
              if (!exp.pipelineImpact.empty())
                std::cout << "          PIPELINE: " << exp.pipelineImpact << std::endl;
              if (!exp.method.empty())
                std::cout << "          METHOD:   " << exp.method << std::endl;
            }
          }
          continue;
        }
        if (name == "RayRawTraversal") {
          RayRawTraversalBench rawBench;
          for (uint32_t c = 0; c < rawBench.GetNumConfigs(); ++c) {
            std::cout << "      [" << c << "] " << rawBench.GetConfigName(c);
            if (c == 0) {
              std::cout << "  (Coherent Triangle fast-path; 0% root misses)";
            } else if (c == 1) {
              std::cout << "  (Synthetic 64-AABB model; 64 box tests/ray)";
            }
            std::cout << std::endl;
          }
        }
        if (name == "BF16") {
          std::cout << "      [0] Vector  (Runs when VK_KHR_shader_bfloat16 dotProduct or ROCm BF16 is driver-supported; lowerings flagged if no native VALU dot2)" << std::endl;
          std::cout << "      [1] Matrix  (Requires VK_KHR_cooperative_matrix + BF16 or ROCm BF16 WMMA/MFMA driver support)" << std::endl;
        }
        if (name == "INT4") {
          std::cout << "      Note: Requires native 4-bit integer matrix support (ROCm RDNA 3/4 iu4 WMMA); reports UNSUPPORTED otherwise" << std::endl;
        }
        if (name == "FP6") {
          std::cout << "      Note: Requires OCP MXFP6 (Float6E3M2EXT) 16x16x16 Cooperative Matrix support or ROCm CDNA 4 (gfx950) MXFP6 MFMA; reports UNSUPPORTED otherwise" << std::endl;
        }
        if (name == "FP4") {
          std::cout << "      Note: Requires OCP MXFP4 (Float4E2M1EXT) 16x16x16 Cooperative Matrix support or ROCm CDNA 4 (gfx950) MXFP4 MFMA; reports UNSUPPORTED otherwise" << std::endl;
        }
        if (name == "RayScheduling") {
          std::cout << "      Note: SER configs run when VK_EXT_ray_tracing_invocation_reorder is driver-supported (pass-through flagged if hint=NONE); DGC configs require VK_EXT_device_generated_commands" << std::endl;
        }
        if (name == "ILP & Dual-Issue") {
          DualIssueBench diBench;
          for (uint32_t c = 0; c < diBench.GetNumConfigs(); ++c) {
            std::cout << "      [" << c << "] " << diBench.GetConfigName(c)
                      << "  -- " << diBench.GetConfigSupportNote(c) << std::endl;
          }
        }
      }
    }
    std::cout << "\nNote: Umbrella group '-g graphics' (alias 'gfx') combines [Raster] and [Ray Tracing]." << std::endl;
    if (!verbose) {
      std::cout << "Tip:  Pass '--list-benchmarks --verbose' for detailed TESTS / PIPELINE / METHOD descriptions." << std::endl;
    }
    std::cout << std::endl;
    return EXIT_SUCCESS;
  }

  for (auto &b : backend_strs) {
    for (char &ch : b) {
      ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
  }
  for (char &ch : scene_str) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }

  for (const auto &grp : groups_to_run) {
    benchmarks_to_run.push_back(grp);
  }

  if (verbose) {
    std::cout << "Benchmarks to run: " << std::endl;
    for (const auto &name : benchmarks_to_run) {
      std::cout << "- " << name << std::endl;
    }
  }

  // If machine-readable output is requested to stdout, divert diagnostic
  // logging (banners, progress, tables) to stderr so stdout is pure JSON.
  std::streambuf *orig_cout = nullptr;
  if (want_json_output && (output_json_path == "-" || output_json_path == "stdout")) {
    orig_cout = std::cout.rdbuf(std::cerr.rdbuf());
  }

  try {
    if (!want_json_output && !quiet) {
      std::cout << "GPUBench version " << GPUBENCH_VERSION << std::endl
                << std::endl;
    }
    // Create compute contexts for specified backends
    std::vector<std::unique_ptr<IComputeContext>> contexts;
    if (backend_strs.empty() ||
        (backend_strs.size() == 1 && backend_strs[0] == "auto")) {
      // Default to Vulkan, fall back to ROCm, then OpenCL. A backend can be
      // compiled in but fail at runtime (missing driver/GPU), so attempt
      // creation in order and fall through on failure.
      const ComputeBackend auto_order[] = {
          ComputeBackend::Vulkan, ComputeBackend::ROCm, ComputeBackend::OpenCL};
      for (ComputeBackend backend : auto_order) {
        if (!ComputeBackendFactory::isAvailable(backend)) {
          continue;
        }
        try {
          contexts.push_back(
              ComputeBackendFactory::create(backend, verbose, debug));
          break;
        } catch (const std::exception &e) {
          std::cerr << "Backend "
                    << ComputeBackendFactory::getBackendName(backend)
                    << " failed to initialize (" << e.what()
                    << "), trying next backend..." << std::endl;
        }
      }
      if (contexts.empty()) {
        std::cerr << "No compute backend available." << std::endl;
        return EXIT_FAILURE;
      }
    } else {
      for (const auto &backend_str : backend_strs) {
        if (backend_str == "vulkan") {
          if (ComputeBackendFactory::isAvailable(ComputeBackend::Vulkan)) {
            contexts.push_back(
                ComputeBackendFactory::create(ComputeBackend::Vulkan, verbose, debug));
          }
        } else if (backend_str == "opencl") {
          if (ComputeBackendFactory::isAvailable(ComputeBackend::OpenCL)) {
            contexts.push_back(
                ComputeBackendFactory::create(ComputeBackend::OpenCL, verbose, debug));
          }
        } else if (backend_str == "rocm") {
          if (ComputeBackendFactory::isAvailable(ComputeBackend::ROCm)) {
            contexts.push_back(
                ComputeBackendFactory::create(ComputeBackend::ROCm, verbose, debug));
          }
        } else {
          std::cerr << "Unknown or unavailable backend: " << backend_str
                    << std::endl;
        }
      }
    }

    if (contexts.empty()) {
      std::cerr << "No valid compute backends found." << std::endl;
      return EXIT_FAILURE;
    }

    if (list_devices) {
      for (const auto &context : contexts) {
        std::cout << "Backend: "
                  << ComputeBackendFactory::getBackendName(
                         context->getBackend())
                  << std::endl;
        const auto &devices = context->getDevices();
        for (size_t i = 0; i < devices.size(); ++i) {
          const auto &d = devices[i];
          std::cout << "  " << i << ": " << d.name;
          if (!d.pcieBusId.empty()) {
            std::cout << " [PCIe: " << d.pcieBusId << "]";
          }
          if (d.dedicatedVramBytes > 0) {
            std::cout << " [VRAM: " << (d.dedicatedVramBytes / (1024 * 1024)) << " MB]";
          } else if (d.memorySize > 0) {
            std::cout << " [VRAM: " << (d.memorySize / (1024 * 1024)) << " MB]";
          }
          if (!d.driverName.empty() || !d.driverVersionStr.empty()) {
            std::cout << " [Driver: " << d.driverName << " " << d.driverVersionStr << "]";
          }
          if (context->getBackend() == ComputeBackend::Vulkan || d.rebarSupported || d.rebarSizeBytes > 0) {
            std::cout << " [ReBAR: "
                      << gpubench::formatRebarStatus(d.rebarSupported, d.rebarSizeBytes, d.isApu, true)
                      << "]";
          }
          std::cout << std::endl;
        }
      }
      return EXIT_SUCCESS;
    }

    if (no_dump_renders) {
      dump_renders = false;
    }
    if (verify_parity) {
      dump_renders = true;
      no_dump_renders = false;
    }

    BenchmarkRunner runner({}, verbose, debug, dump_geometry, dump_renders, scene_str);
    runner.setResolution(render_width, render_height);
    runner.setBounceDepth(bounce_depth);
    runner.setSamplesPerPixel(samples_per_pixel);
    if ((want_json_output && (output_json_path == "-" || output_json_path == "stdout")) || quiet) {
      runner.setQuiet(true);
    }
    if (!config_targets.empty()) {
      if (config_targets.size() == 1) {
        runner.setTargetConfig(config_targets[0]);
      }
      SetRunnerTargetConfigs(config_targets);
    }
    runner.setProfileSnapshot(profile_snapshot);
    runner.setRraTrace(rra_trace);
    runner.setVerifyParity(verify_parity);
    runner.setForce(force);
    runner.setStrict(strict);
    runner.setShowPower(show_power);
    runner.setShowTelemetry(show_telemetry);

    std::vector<uint32_t> target_indices = device_indices;
    if (target_indices.empty()) {
      target_indices.push_back(0);
    }

    std::vector<ComputeBackend> target_backends;
    for (const auto &proto_context : contexts) {
      target_backends.push_back(proto_context->getBackend());
    }
    // Drop prototype contexts to free any early probe allocations before benchmark execution
    contexts.clear();

    // Execute each backend and device sequentially.
    // Each context is instantiated, executed, and immediately destroyed to prevent
    // cross-runtime resource contention (e.g. HIP vs Vulkan on display GPU).
    for (ComputeBackend backend : target_backends) {
      for (uint32_t device_idx : target_indices) {
        GpuContentionInfo contention = HardwareTelemetry::checkContention(device_idx);
        if (strict && contention.isCritical && !force) {
          std::cerr << "\n\033[1;31mError: Benchmark aborted under --strict due to active background GPU contention ("
                    << contention.gpuBusyPct << "% busy).\n"
                    << "Use -f / --force to benchmark under contention, or terminate the active workload.\033[0m\n\n";
          return EXIT_FAILURE;
        }

        std::unique_ptr<IComputeContext> new_context =
            ComputeBackendFactory::create(backend, verbose, debug);

        if (new_context) {
          if (device_idx < new_context->getDevices().size()) {
            new_context->pickDevice(device_idx);
            if (auto_resolution) {
              const auto &devInfo = new_context->getCurrentDeviceInfo();
              const uint64_t vramBytes =
                  (devInfo.dedicatedVramBytes > 0) ? devInfo.dedicatedVramBytes : devInfo.memorySize;
              const uint64_t gb = 1024ULL * 1024ULL * 1024ULL;
              if (vramBytes > 0 && vramBytes < 6ULL * gb) {
                runner.setResolution(1280, 720);
              } else if (vramBytes > 0 && vramBytes < 10ULL * gb) {
                runner.setResolution(1920, 1080);
              } else if (vramBytes > 0 && vramBytes < 16ULL * gb) {
                runner.setResolution(2560, 1440);
              } else {
                runner.setResolution(3840, 2160);
              }
            }
            runner.runForContext(new_context.get(), benchmarks_to_run);
          } else {
            std::cerr << "Warning: Device index " << device_idx
                      << " out of range for backend "
                      << ComputeBackendFactory::getBackendName(backend)
                      << std::endl;
          }
        }
        // Context is destroyed here before next device/backend initializes
      }
    }

    runner.runHostBenchmarks(benchmarks_to_run);
    if (!runner.onResult) {
      runner.printReport();
      if (show_roofline) {
        gpubench::RooflineModel::printReport(
            gpubench::RooflineModel::analyze(runner.getResults()));
      }
    }

    // Warn about requested benchmark names that matched nothing
    bool hadUnmatched = false;
    for (const auto &name : runner.getUnmatchedBenchmarks()) {
      std::cerr << "Warning: no benchmark matched '" << name
                << "' (see --list-benchmarks)" << std::endl;
      hadUnmatched = true;
    }

    // Machine-readable output (in addition to the human report above)
    if (want_json_output) {
      std::string payload = resultsToJson(runner.getResults());
      if (output_json_path == "-" || output_json_path == "stdout") {
        if (orig_cout) {
          std::cout.rdbuf(orig_cout);
          orig_cout = nullptr;
        }
        std::cout << payload;
      } else {
        std::ofstream ofs(output_json_path, std::ios::out | std::ios::trunc);
        if (!ofs) {
          std::cerr << "\nError: could not write JSON output to '" << output_json_path
                    << "'" << std::endl;
          return EXIT_FAILURE;
        }
        ofs << payload;
        if (!quiet) {
          std::cout << "\n  [JSON Report] Saved to: " << output_json_path << "\n" << std::endl;
        }
      }
    }

    if (orig_cout) {
      std::cout.rdbuf(orig_cout);
      orig_cout = nullptr;
    }

    // Exit non-zero when nothing ran (bogus benchmark names, out-of-range
    // device indices, etc.) so scripts can detect failure.
    if (runner.getNumBenchmarksRun() == 0 && runner.getResults().empty()) {
      std::cerr << "Error: no benchmarks were run." << std::endl;
      return EXIT_FAILURE;
    }
    if (hadUnmatched) {
      return EXIT_FAILURE;
    }
    if (runner.hasParityFailure()) {
      std::cerr << "Error: Visual parity verification failed." << std::endl;
      return EXIT_FAILURE;
    }
    if (runner.hasExecutionFailure()) {
      std::cerr << "Error: One or more benchmarks failed or were aborted." << std::endl;
      return EXIT_FAILURE;
    }
    if (runner.hasValidationFailure()) {
      std::cerr << "Error: One or more executed benchmarks failed numerical validation (INVALID)." << std::endl;
      return EXIT_FAILURE;
    }

    // execution_contexts will be destroyed here, cleaning up resources

  } catch (const std::exception &e) {
    if (orig_cout) {
      std::cout.rdbuf(orig_cout);
    }
    std::cerr << "An error occurred: " << e.what() << std::endl;
    return EXIT_FAILURE;
  }

  return EXIT_SUCCESS;
}
