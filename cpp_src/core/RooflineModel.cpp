#include "core/RooflineModel.h"
#include "core/DeviceDatabase.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>

namespace gpubench {

namespace {
std::string toLowerCopy(const std::string &s) {
  std::string out = s;
  std::transform(out.begin(), out.end(), out.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

bool isRooflineSweepPoint(const ResultData &r) {
  const std::string lowName = toLowerCopy(r.benchmarkName);
  const std::string lowSub = toLowerCopy(r.subcategory);
  return lowName.find("roofline sweep") != std::string::npos ||
         lowSub.find("roofline sweep") != std::string::npos;
}
} // namespace

double DeviceRoofline::primaryVramGBps() const {
  for (const auto &bw : bandwidthCeilings) {
    if (bw.level == "VRAM" && bw.bandwidthGBps > 0.0) {
      return bw.bandwidthGBps;
    }
  }
  return 0.0;
}

double DeviceRoofline::primaryFp32Gops() const {
  for (const auto &c : computeCeilings) {
    if (c.name == "FP32 Vector" && c.peakGops > 0.0) {
      return c.peakGops;
    }
  }
  return 0.0;
}

double DeviceRoofline::highestComputeGops() const {
  double best = 0.0;
  for (const auto &c : computeCeilings) {
    best = std::max(best, c.peakGops);
  }
  return best;
}

double RooflineModel::inferOperationalIntensity(const ResultData &r) {
  if (r.metric == "GB/s" || r.metric == "TB/s") {
    return 0.0;
  }

  // 1. Prefer empirical hardware-counter OI when the driver reports FULL
  //    bidirectional DRAM traffic (both read and write bytes). On drivers that
  //    only expose VRAM read bytes (e.g. RADV), read-only counters undercount
  //    R/W streaming kernels by 2x and produce spurious peaks on register-bound
  //    compute kernels—so prefer the benchmark's exact analytical OI in that case.
  const uint64_t totalBytes =
      r.perfCounters.vramReadBytes + r.perfCounters.vramWriteBytes;
  const bool hasFullPerfOi =
      (r.metric == "TFLOPS" || r.metric == "TOPS" ||
       r.metric == "GFLOPS" || r.metric == "GOPS") &&
      r.hasPerfQueryTelemetry && r.operations > 0 && r.invocations > 0 &&
      r.perfCounters.vramReadBytes > 0 && r.perfCounters.vramWriteBytes > 0;
  if (hasFullPerfOi) {
    const double singleRunOps =
        static_cast<double>(r.operations) / static_cast<double>(r.invocations);
    const double empiricalOi = singleRunOps / static_cast<double>(totalBytes);
    if (std::isfinite(empiricalOi) && empiricalOi > 0.0) {
      return empiricalOi;
    }
  }

  // 2. Trust the benchmark's own dynamically computed operational intensity.
  if (r.operationalIntensity > 0.0 && std::isfinite(r.operationalIntensity)) {
    return r.operationalIntensity;
  }

  // 3. Fallback to read-only counter OI only when no analytical OI is provided.
  if ((r.metric == "TFLOPS" || r.metric == "TOPS" ||
       r.metric == "GFLOPS" || r.metric == "GOPS") &&
      r.hasPerfQueryTelemetry && r.operations > 0 && r.invocations > 0 &&
      totalBytes > 0) {
    const double singleRunOps =
        static_cast<double>(r.operations) / static_cast<double>(r.invocations);
    const double empiricalOi = singleRunOps / static_cast<double>(totalBytes);
    if (std::isfinite(empiricalOi) && empiricalOi > 0.0) {
      return empiricalOi;
    }
  }

  // Never fabricate operational intensity from hardcoded name guesses.
  return 0.0;
}

std::vector<DeviceRoofline>
RooflineModel::analyze(const std::vector<ResultData> &results) {
  struct GroupKey {
    std::string backend;
    std::string device;
    uint32_t devIdx = 0;
    bool operator<(const GroupKey &o) const {
      if (devIdx != o.devIdx) return devIdx < o.devIdx;
      if (device != o.device) return device < o.device;
      return backend < o.backend;
    }
  };

  std::map<GroupKey, std::vector<const ResultData *>> grouped;
  for (const auto &r : results) {
    if (r.isUnsupported || !r.isValid || !r.errorString.empty()) continue;
    if (r.backendName == "Host" || r.backendName == "System" ||
        r.deviceName.rfind("System", 0) == 0) {
      continue;
    }
    if (effectiveResultTimeMs(r) <= 0.0) continue;
    grouped[{r.backendName, r.deviceName, r.deviceIndex}].push_back(&r);
  }

  std::vector<DeviceRoofline> out;
  for (const auto &[key, group] : grouped) {
    DeviceRoofline dr;
    dr.backendName = key.backend;
    dr.deviceName = key.device;
    dr.deviceIndex = key.devIdx;

    for (const ResultData *rp : group) {
      if (dr.vendorId == 0 && rp->vendorId != 0) dr.vendorId = rp->vendorId;
      if (dr.deviceId == 0 && rp->deviceId != 0) dr.deviceId = rp->deviceId;
    }
    const auto &hwProf = DeviceDatabase::lookup(dr.vendorId, dr.deviceId, dr.deviceName);
    if (hwProf.archFamily != "Generic") {
      dr.specArchName = hwProf.archName;
      dr.specFp32Basis = hwProf.fp32PeakBasis.empty() ? "Boost Peak" : hwProf.fp32PeakBasis;
      dr.specVramGBps = hwProf.theoreticalBandwidthGBps;
      dr.specFp32Tops = hwProf.theoreticalFp32Tflops;
      dr.specFp32Gops = hwProf.theoreticalFp32Tflops * 1000.0;
    }

    struct PeakTrack {
      double val = 0.0;
      std::string src;
      std::string metric;
    };

    PeakTrack bwVram, bwL3, bwL2, bwL1, bwL0, bwPcie;
    PeakTrack cFp64, cFp32, cFp16Vec, cBf16Vec, cInt8Vec, cFp16Mat;
    PeakTrack cFp8Int8Mat, cLowPrecMat, cSparseMat;

    auto updatePeak = [](PeakTrack &p, double v, const std::string &src,
                         const std::string &metric = "") {
      if (v > p.val && std::isfinite(v)) {
        p.val = v;
        p.src = src;
        if (!metric.empty()) p.metric = metric;
      }
    };

    for (const ResultData *rp : group) {
      const ResultData &r = *rp;
      const double val = computeResultValue(r);
      if (val <= 0.0 || !std::isfinite(val)) continue;
      const std::string lowName = toLowerCopy(r.benchmarkName);
      const std::string lowSub = toLowerCopy(r.subcategory);

      if (r.metric == "GB/s") {
        if (lowName.find("vram bandwidth") != std::string::npos ||
            lowName.find("device memory bandwidth") != std::string::npos ||
            lowSub == "vram bandwidth") {
          updatePeak(bwVram, val, r.benchmarkName);
        } else if (lowName.find("l3") != std::string::npos &&
                   lowName.find("bandwidth") != std::string::npos) {
          updatePeak(bwL3, val, r.benchmarkName);
        } else if (lowName.find("l2") != std::string::npos &&
                   lowName.find("bandwidth") != std::string::npos) {
          updatePeak(bwL2, val, r.benchmarkName);
        } else if (lowName.find("l1") != std::string::npos &&
                   lowName.find("bandwidth") != std::string::npos) {
          updatePeak(bwL1, val, r.benchmarkName);
        } else if (lowName.find("l0") != std::string::npos &&
                   lowName.find("bandwidth") != std::string::npos) {
          updatePeak(bwL0, val, r.benchmarkName);
        } else if (lowSub.find("interconnect") != std::string::npos ||
                   lowName.find("h2d") != std::string::npos ||
                   lowName.find("d2h") != std::string::npos ||
                   lowName.find("rebar") != std::string::npos) {
          updatePeak(bwPcie, val, r.benchmarkName);
        }
      } else if (r.metric == "TFLOPS" || r.metric == "TOPS" ||
                 r.metric == "GFLOPS" || r.metric == "GOPS") {
        // Empirical Roofline Sweep points are measurement probes plotted *against*
        // the ceilings, never used to define the ceilings themselves.
        if (isRooflineSweepPoint(r)) {
          continue;
        }
        const double valTops = (r.metric == "GFLOPS" || r.metric == "GOPS") ? (val / 1000.0) : val;
        const std::string normMetric = (r.metric == "GFLOPS") ? "TFLOPS"
                                     : (r.metric == "GOPS" ? "TOPS" : r.metric);
        const bool isSparse = (lowName.find("sparse") != std::string::npos);
        const bool isMat = (lowName.find("matrix") != std::string::npos) ||
                           (lowName.find("fp8") != std::string::npos) ||
                           (lowName.find("mxfp6") != std::string::npos) ||
                           (lowName.find("mxfp4") != std::string::npos) ||
                           (lowName.find("fp6") != std::string::npos) ||
                           (lowName.find("fp4") != std::string::npos) ||
                           (lowName.find("int4") != std::string::npos) ||
                           isSparse;

        if (lowName.find("fp64") != std::string::npos) {
          updatePeak(cFp64, valTops, r.benchmarkName, normMetric);
        } else if (!isMat && (lowName.find("fp32") != std::string::npos ||
                              lowName.find("dual-issue") != std::string::npos)) {
          if (lowName.find("int32") == std::string::npos) {
            updatePeak(cFp32, valTops, r.benchmarkName, "TFLOPS");
          }
        } else if (!isMat && lowName.find("fp16") != std::string::npos) {
          updatePeak(cFp16Vec, valTops, r.benchmarkName, normMetric);
        } else if (!isMat && lowName.find("bf16") != std::string::npos && !r.isEmulated) {
          updatePeak(cBf16Vec, valTops, r.benchmarkName, normMetric);
        } else if (!isMat && lowName.find("int8") != std::string::npos) {
          updatePeak(cInt8Vec, valTops, r.benchmarkName, normMetric);
        } else if (isSparse) {
          updatePeak(cSparseMat, valTops, r.benchmarkName, normMetric);
        } else if (isMat && (lowName.find("fp6") != std::string::npos ||
                             lowName.find("fp4") != std::string::npos ||
                             lowName.find("int4") != std::string::npos)) {
          updatePeak(cLowPrecMat, valTops, r.benchmarkName, normMetric);
        } else if (isMat && (lowName.find("fp8") != std::string::npos ||
                             lowName.find("int8") != std::string::npos)) {
          updatePeak(cFp8Int8Mat, valTops, r.benchmarkName, normMetric);
        } else if (isMat && (lowName.find("fp16") != std::string::npos ||
                             lowName.find("bf16") != std::string::npos)) {
          updatePeak(cFp16Mat, valTops, r.benchmarkName, normMetric);
        }
      }
    }

    auto pushBw = [&](const char *lvl, const PeakTrack &pt) {
      if (pt.val > 0.0) {
        dr.bandwidthCeilings.push_back({lvl, pt.src, pt.val});
      }
    };
    pushBw("PCIe", bwPcie);
    pushBw("VRAM", bwVram);
    pushBw("L3", bwL3);
    pushBw("L2", bwL2);
    pushBw("L1", bwL1);
    pushBw("L0", bwL0);

    auto pushComp = [&](const char *name, const PeakTrack &pt) {
      if (pt.val > 0.0) {
        dr.computeCeilings.push_back(
            {name, pt.metric.empty() ? "TFLOPS" : pt.metric, pt.src, pt.val,
             pt.val * 1000.0});
      }
    };
    pushComp("FP64 Vector", cFp64);
    pushComp("FP32 Vector", cFp32);
    pushComp("BF16 Vector", cBf16Vec);
    pushComp("FP16 Vector", cFp16Vec);
    pushComp("INT8 Vector", cInt8Vec);
    pushComp("FP16/BF16 Matrix", cFp16Mat);
    pushComp("FP8/INT8 Matrix", cFp8Int8Mat);
    pushComp("FP6/FP4/INT4 Matrix", cLowPrecMat);
    pushComp("2:4 Sparse Matrix", cSparseMat);

    // Compute Ridge Points across measured memory levels & key compute ceilings
    for (const auto &bw : dr.bandwidthCeilings) {
      if (bw.bandwidthGBps <= 0.0) continue;
      for (const auto &cc : dr.computeCeilings) {
        if (cc.peakGops <= 0.0) continue;
        RooflineRidgePoint rp;
        rp.memoryLevel = bw.level;
        rp.computeCeiling = cc.name;
        rp.bandwidthGBps = bw.bandwidthGBps;
        rp.peakTops = cc.peakTops;
        rp.ridgeOpsPerByte = cc.peakGops / bw.bandwidthGBps;
        dr.ridgePoints.push_back(rp);
      }
    }

    const double refBwGBps =
        bwVram.val > 0.0
            ? bwVram.val
            : (dr.specVramGBps > 0.0
                   ? dr.specVramGBps
                   : (!dr.bandwidthCeilings.empty()
                          ? dr.bandwidthCeilings.front().bandwidthGBps
                          : 0.0));

    // Map executed compute & roofline-sweep workloads onto Roofline points.
    for (const ResultData *rp : group) {
      const ResultData &r = *rp;
      if (r.metric == "GB/s" || r.metric == "TB/s") continue;
      const double oi = inferOperationalIntensity(r);
      if (oi <= 0.0) continue;

      const double val = computeResultValue(r);
      if (val <= 0.0 || !std::isfinite(val)) continue;

      RooflineWorkloadPoint wp;
      wp.label = r.benchmarkName;
      wp.subcategory = r.subcategory;
      wp.isProbe = isRooflineSweepPoint(r);
      wp.metric = (r.metric == "GFLOPS") ? "TFLOPS"
                : (r.metric == "GOPS" ? "TOPS" : r.metric);
      wp.operationalIntensity = oi;

      const std::string lowName = toLowerCopy(r.benchmarkName);
      wp.isMatrix = !wp.isProbe && (
                    (lowName.find("matrix") != std::string::npos) ||
                    (lowName.find("fp8") != std::string::npos) ||
                    (lowName.find("mxfp6") != std::string::npos) ||
                    (lowName.find("mxfp4") != std::string::npos) ||
                    (lowName.find("fp6") != std::string::npos) ||
                    (lowName.find("fp4") != std::string::npos) ||
                    (lowName.find("int4") != std::string::npos) ||
                    (lowName.find("sparse") != std::string::npos) ||
                    (lowName.find("coop") != std::string::npos));

      wp.achievedGops = (r.metric == "GFLOPS" || r.metric == "GOPS") ? val : (val * 1000.0);

      // Match applicable compute ceiling
      double targetCompGops = dr.highestComputeGops();
      std::string ceilingSrcLabel;
      wp.targetCeilingName = "Peak Compute";
      auto selectCeiling = [&](const char *cname) {
        for (const auto &cc : dr.computeCeilings) {
          if (cc.name == cname && cc.peakGops > 0.0) {
            targetCompGops = cc.peakGops;
            wp.targetCeilingName = cc.name;
            ceilingSrcLabel = cc.sourceLabel;
            return true;
          }
        }
        return false;
      };

      if (wp.isProbe) {
        if (!selectCeiling("FP32 Vector") && dr.specFp32Gops > 0.0) {
          targetCompGops = dr.specFp32Gops;
          wp.targetCeilingName = "FP32 Spec Peak";
        }
      } else if (lowName.find("fp64") != std::string::npos) {
        selectCeiling("FP64 Vector");
      } else if (wp.isMatrix) {
        if (lowName.find("sparse") != std::string::npos) {
          if (!selectCeiling("2:4 Sparse Matrix")) {
            selectCeiling("FP16/BF16 Matrix");
          }
        } else if (lowName.find("fp6") != std::string::npos ||
                   lowName.find("fp4") != std::string::npos ||
                   lowName.find("int4") != std::string::npos) {
          if (!selectCeiling("FP6/FP4/INT4 Matrix")) {
            if (!selectCeiling("FP8/INT8 Matrix")) {
              selectCeiling("FP16/BF16 Matrix");
            }
          }
        } else if (lowName.find("fp8") != std::string::npos ||
                   lowName.find("int8") != std::string::npos) {
          if (!selectCeiling("FP8/INT8 Matrix")) {
            if (!selectCeiling("FP16/BF16 Matrix")) {
              selectCeiling("FP32 Vector");
            }
          }
        } else if (lowName.find("fp16") != std::string::npos ||
                   lowName.find("bf16") != std::string::npos) {
          if (!selectCeiling("FP16/BF16 Matrix")) selectCeiling("FP16 Vector");
        } else {
          if (!selectCeiling("FP16/BF16 Matrix")) selectCeiling("FP32 Vector");
        }
      } else if (lowName.find("fp16") != std::string::npos) {
        if (!selectCeiling("FP16 Vector")) selectCeiling("FP32 Vector");
      } else if (lowName.find("bf16") != std::string::npos && !r.isEmulated) {
        if (!selectCeiling("BF16 Vector")) selectCeiling("FP16 Vector");
      } else if (lowName.find("int8") != std::string::npos) {
        if (!selectCeiling("INT8 Vector")) selectCeiling("FP32 Vector");
      } else {
        selectCeiling("FP32 Vector");
      }

      const std::string lowSub = toLowerCopy(r.subcategory);
      double applicableBwGBps = refBwGBps;
      if (lowSub.find("interconnect") != std::string::npos ||
          lowName.find("interconnect") != std::string::npos ||
          lowName.find("h2d") != std::string::npos ||
          lowName.find("d2h") != std::string::npos ||
          lowName.find("rebar") != std::string::npos) {
        if (bwPcie.val > 0.0) applicableBwGBps = bwPcie.val;
      } else if (lowName.find("l0") != std::string::npos && bwL0.val > 0.0) {
        applicableBwGBps = bwL0.val;
      } else if (lowName.find("l1") != std::string::npos && bwL1.val > 0.0) {
        applicableBwGBps = bwL1.val;
      } else if (lowName.find("l2") != std::string::npos && bwL2.val > 0.0) {
        applicableBwGBps = bwL2.val;
      } else if (lowName.find("l3") != std::string::npos && bwL3.val > 0.0) {
        applicableBwGBps = bwL3.val;
      }

      const bool definesOwnCeiling = (!wp.isProbe && !ceilingSrcLabel.empty() &&
                                      wp.label == ceilingSrcLabel);

      if (applicableBwGBps > 0.0 && targetCompGops > 0.0) {
        const double memBoundGops = oi * applicableBwGBps;
        wp.isMemoryBound = (memBoundGops < targetCompGops);
        wp.rooflineBoundGops = std::min(targetCompGops, memBoundGops);
      } else if (targetCompGops > 0.0) {
        wp.isMemoryBound = false;
        wp.rooflineBoundGops = targetCompGops;
      }

      // Honest attainment attribution: never report a tautological 100.0% for a
      // benchmark compared strictly against itself.
      if (definesOwnCeiling) {
        if (wp.targetCeilingName == "FP32 Vector" && dr.specFp32Gops > 0.0) {
          wp.rooflineBoundGops = dr.specFp32Gops;
          wp.attainmentPct = (wp.achievedGops / dr.specFp32Gops) * 100.0;
          wp.attainmentBasis = "spec";
        } else {
          wp.isSelfCeiling = true;
          wp.attainmentPct = 0.0;
          wp.attainmentBasis = "self";
        }
      } else if (wp.rooflineBoundGops > 0.0) {
        wp.attainmentPct = (wp.achievedGops / wp.rooflineBoundGops) * 100.0;
        wp.attainmentBasis = (wp.targetCeilingName == "FP32 Spec Peak") ? "spec" : "measured";
      } else {
        wp.attainmentBasis = "none";
      }

      dr.workloadPoints.push_back(wp);
    }

    if (!dr.bandwidthCeilings.empty() || !dr.computeCeilings.empty() ||
        dr.specVramGBps > 0.0 || dr.specFp32Gops > 0.0) {
      out.push_back(std::move(dr));
    }
  }
  return out;
}

void RooflineModel::printReport(const std::vector<DeviceRoofline> &rooflines) {
  if (rooflines.empty()) {
    std::cout << "\n[Empirical Roofline] Insufficient bandwidth/compute measurements "
                 "to construct roofline (run -b memory,cache,compute,rooflinesweep).\n";
    return;
  }

  for (const auto &dr : rooflines) {
    std::cout << "\n========================================================================================\n";
    std::cout << "  EMPIRICAL ROOFLINE MODEL: " << dr.deviceName << " ["
              << dr.backendName << "]\n";
    if (!dr.specArchName.empty() && (dr.specVramGBps > 0.0 || dr.specFp32Tops > 0.0)) {
      std::cout << "  Spec Reference (" << dr.specArchName << ", " << dr.specFp32Basis << "): ";
      if (dr.specVramGBps > 0.0) {
        std::cout << std::fixed << std::setprecision(1) << dr.specVramGBps << " GB/s VRAM";
      }
      if (dr.specFp32Tops > 0.0) {
        if (dr.specVramGBps > 0.0) std::cout << "  |  ";
        std::cout << std::fixed << std::setprecision(2) << dr.specFp32Tops << " TFLOPS FP32";
      }
      std::cout << "\n";
    }
    std::cout << "========================================================================================\n";

    if (!dr.bandwidthCeilings.empty()) {
      std::cout << "\n  Measured Memory Hierarchy Ceilings:\n";
      for (const auto &bw : dr.bandwidthCeilings) {
        std::cout << "    - " << std::left << std::setw(8) << bw.level << ": "
                  << std::right << std::setw(10) << std::fixed
                  << std::setprecision(2) << bw.bandwidthGBps << " GB/s";
        if (bw.level == "VRAM" && dr.specVramGBps > 0.0) {
          std::cout << "  (" << std::setprecision(1)
                    << (bw.bandwidthGBps / dr.specVramGBps) * 100.0 << "% of spec)";
        }
        std::cout << "  (" << bw.sourceLabel << ")\n";
      }
    }

    if (!dr.computeCeilings.empty()) {
      std::cout << "\n  Measured Compute Ceilings:\n";
      for (const auto &cc : dr.computeCeilings) {
        std::cout << "    - " << std::left << std::setw(28) << cc.name << ": "
                  << std::right << std::setw(9) << std::fixed
                  << std::setprecision(2) << cc.peakTops << " " << std::left
                  << std::setw(6) << cc.metric;
        if (cc.name == "FP32 Vector" && dr.specFp32Tops > 0.0) {
          std::cout << " (" << std::setprecision(1)
                    << (cc.peakTops / dr.specFp32Tops) * 100.0 << "% of spec)";
        }
        std::cout << " (" << cc.sourceLabel << ")\n";
      }
    }

    if (!dr.ridgePoints.empty()) {
      std::cout << "\n  Empirical Ridge Points (Arithmetic Intensity Required to Saturate Compute):\n";
      std::cout << "    " << std::left << std::setw(10) << "Memory"
                << std::setw(30) << "Compute Ceiling"
                << std::right << std::setw(18) << "Ridge (OP/Byte)" << "\n";
      std::cout << "    ----------------------------------------------------------\n";
      for (const auto &rp : dr.ridgePoints) {
        std::cout << "    " << std::left << std::setw(10) << rp.memoryLevel
                  << std::setw(30) << rp.computeCeiling << std::right
                  << std::setw(15) << std::fixed << std::setprecision(2)
                  << rp.ridgeOpsPerByte << " OP/B\n";
      }
    }

    if (!dr.workloadPoints.empty()) {
      std::cout << "\n  Workload Roofline Placement (CEILING = defines empirical roof; %spec = vs DeviceDatabase):\n";
      std::cout << "    " << std::left << std::setw(36) << "Workload"
                << std::right << std::setw(12) << "OI (OP/B)"
                << std::setw(14) << "Achieved"
                << "   " << std::left << std::setw(14) << "Regime"
                << std::right << std::setw(12) << "Attainment\n";
      std::cout << "    ------------------------------------------------------------------------------------------\n";
      for (const auto &wp : dr.workloadPoints) {
        std::ostringstream ach;
        if (wp.achievedGops >= 1000.0) {
          ach << std::fixed << std::setprecision(2) << (wp.achievedGops / 1000.0)
              << (wp.metric == "TOPS" ? " TOPS" : " TFLOPS");
        } else {
          ach << std::fixed << std::setprecision(1) << wp.achievedGops
              << (wp.metric == "TOPS" ? " GOPS" : " GFLOPS");
        }
        std::string shortLabel = wp.label;
        if (shortLabel.size() > 34) shortLabel = shortLabel.substr(0, 31) + "...";
        std::cout << "    " << std::left << std::setw(36) << shortLabel
                  << std::right << std::setw(12) << std::fixed
                  << std::setprecision(2) << wp.operationalIntensity
                  << std::setw(14) << ach.str() << "   " << std::left
                  << std::setw(14)
                  << (wp.isMemoryBound ? "Memory-Bound" : "Compute-Bound");
        if (wp.isSelfCeiling) {
          std::cout << std::right << std::setw(11) << "CEILING\n";
        } else if (wp.attainmentPct > 0.0) {
          std::ostringstream att;
          att << std::fixed << std::setprecision(1) << wp.attainmentPct << "%"
              << (wp.attainmentBasis == "spec" ? " spec" : "");
          std::cout << std::right << std::setw(11) << att.str() << "\n";
        } else {
          std::cout << std::right << std::setw(11) << "-\n";
        }
      }
    }
    std::cout << "========================================================================================\n";
  }
}

} // namespace gpubench
