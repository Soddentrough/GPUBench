#include "GuiApp.h"
#include "GuiUiHelpers.h"
#include "core/RooflineModel.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace gpubench::gui {

namespace {

bool isHostSystemResult(const ResultData& r) {
    return r.component == "System" || r.backendName == "CPU" ||
           r.backendName == "System" || r.deviceIndex == UINT32_MAX ||
           r.deviceName == "Host CPU";
}

enum ChartDomain : int {
    DOMAIN_COMPUTE = 0,
    DOMAIN_MEMORY = 1,
    DOMAIN_RAY = 2,
    DOMAIN_BVH = 3,
    DOMAIN_GFX = 4,
    DOMAIN_SCHED_GFX = 5,
    DOMAIN_LATENCY = 6,
    DOMAIN_COUNT = 7
};

struct ChartDeviceGroup {
    bool isHost{false};
    uint32_t deviceIndex{0};
    std::string deviceName;
    std::string backendName;
    std::vector<const ResultData*> results;
};

struct ChartBarItem {
    const ResultData* res{nullptr};
    std::string shortLabel;
    std::string fullLabel;
    double perfVal{0.0};
    std::string perfText;
    double effVal{0.0};
    std::string effText;
    double watts{0.0};
    double medianMs{0.0};
    bool isMatrix{false};
};

std::string buildChartFullLabel(const ResultData& r) {
    if (r.benchmarkName == "Vector" || r.benchmarkName == "Matrix") {
        if (!r.subcategory.empty()) {
            const size_t lp = r.subcategory.find('(');
            const size_t rp = r.subcategory.find(')', lp);
            if (lp != std::string::npos && rp != std::string::npos && rp > lp + 1) {
                return r.subcategory.substr(lp + 1, rp - lp - 1) + " (" + r.benchmarkName + ")";
            }
            return r.subcategory + " (" + r.benchmarkName + ")";
        }
    }
    return r.benchmarkName;
}

std::string abbreviateChartTickLabel(const std::string& full) {
    std::string s = full;
    if (s.rfind("ILP & Dual-Issue (", 0) == 0) {
        s = s.substr(18);
        if (!s.empty() && s.back() == ')') s.pop_back();
        if (s.find("Serialized") != std::string::npos || s.find("Ping-Pong") != std::string::npos) {
            s = (s.rfind("FP32", 0) == 0) ? "FP32 Base" : "INT32 Base";
        } else if (s.find("Moderate ILP") != std::string::npos) {
            s = (s.rfind("FP32", 0) == 0) ? "FP32 Mid ILP" : "INT32 Mid ILP";
        } else if (s.find("Peak ILP") != std::string::npos) {
            s = (s.rfind("FP32", 0) == 0) ? "FP32 Peak ILP" : "INT32 Peak ILP";
        } else if (s.find("Concurrent Mixed") != std::string::npos || s.find("Combined FP32 + INT32") != std::string::npos) {
            s = "FP32+INT32 Dual";
        }
    } else if (s.rfind("Device Memory Bandwidth (", 0) == 0) {
        s = "VRAM: " + s.substr(25);
        if (!s.empty() && s.back() == ')') s.pop_back();
    } else if (s.rfind("RayScheduling - ", 0) == 0) {
        s = "RT " + s.substr(16);
    } else if (s.rfind("Cache Latency Curve - ", 0) == 0) {
        s = "Cache: " + s.substr(22);
    }
    if (s.size() > 16) {
        s = s.substr(0, 14) + "..";
    }
    return s;
}

int classifyChartDomain(const ResultData& r) {
    if (isLowerBetterMetric(r.metric)) {
        return DOMAIN_LATENCY;
    }
    if (r.metric.find("FLOPS") != std::string::npos || r.metric.find("OPS") != std::string::npos) {
        return DOMAIN_COMPUTE;
    }
    if (r.metric.find("GB/s") != std::string::npos || r.metric.find("TB/s") != std::string::npos) {
        return DOMAIN_MEMORY;
    }
    if (r.metric == "MRays/s" || r.metric == "MHits/s" || r.metric == "GIS/s") {
        return DOMAIN_RAY;
    }
    if (r.metric == "MBVH/s" || r.metric == "MTris/s" || r.metric == "MInst/s") {
        return DOMAIN_BVH;
    }
    if (r.metric.find("Pixels") != std::string::npos) {
        return DOMAIN_GFX;
    }
    return DOMAIN_SCHED_GFX;
}

double metricPrefixDivisor(const std::string& metric, const char** prefixTag) {
    if (!metric.empty()) {
        if (metric[0] == 'T') { *prefixTag = "T"; return 1e12; }
        if (metric[0] == 'G') { *prefixTag = "G"; return 1e9; }
        if (metric[0] == 'M') { *prefixTag = "M"; return 1e6; }
        if (metric[0] == 'K' || metric[0] == 'k') { *prefixTag = "K"; return 1e3; }
    }
    *prefixTag = "";
    return 1.0;
}

const char* domainTabName(int dom) {
    switch (dom) {
    case DOMAIN_COMPUTE:   return "COMPUTE";
    case DOMAIN_MEMORY:    return "MEMORY BW";
    case DOMAIN_RAY:       return "RAY TRACING";
    case DOMAIN_BVH:       return "BVH BUILD";
    case DOMAIN_GFX:       return "RASTER";
    case DOMAIN_SCHED_GFX: return "SCHEDULING";
    case DOMAIN_LATENCY:   return "LATENCY";
    default:               return "OTHER";
    }
}

const char* domainPerfAxisLabel(int dom) {
    switch (dom) {
    case DOMAIN_COMPUTE:   return "Throughput (TFLOPS / TOPS)";
    case DOMAIN_MEMORY:    return "Bandwidth (GB/s)";
    case DOMAIN_RAY:       return "Ray & Intersection Rate (M/s)";
    case DOMAIN_BVH:       return "BVH / Geometry Rate (M/s)";
    case DOMAIN_GFX:       return "Pixel Fill Throughput (GPixels/s)";
    case DOMAIN_SCHED_GFX: return "Dispatch / Record Rate (metric units)";
    case DOMAIN_LATENCY:   return "Latency (ns — lower is faster)";
    default:               return "Throughput";
    }
}

const char* domainEffAxisLabel(int dom) {
    switch (dom) {
    case DOMAIN_COMPUTE:   return "Efficiency (GFLOPS/W | GOPS/W)";
    case DOMAIN_MEMORY:    return "Efficiency (GB/s per Watt)";
    case DOMAIN_RAY:       return "Efficiency (M/s per Watt)";
    case DOMAIN_BVH:       return "Efficiency (MOp/s per Watt)";
    case DOMAIN_GFX:       return "Efficiency (GPixels/s per Watt)";
    case DOMAIN_SCHED_GFX: return "Efficiency (Rate per Watt)";
    case DOMAIN_LATENCY:   return "Board Power (Watts)";
    default:               return "Perf / Watt";
    }
}

double computeLatencyNs(const ResultData& r) {
    const double effMs = effectiveResultTimeMs(r);
    if (r.metric == "ns") {
        return (r.operations > 0) ? ((effMs * 1e6) / static_cast<double>(r.operations)) : effMs;
    }
    if (r.metric == "us") {
        return (r.operations > 1) ? ((effMs * 1e6) / static_cast<double>(r.operations)) : (effMs * 1000.0);
    }
    return effMs * 1e6;
}

int compactLog10Formatter(double value, char* buff, int size, void*) {
    if (value <= 0.0 || !std::isfinite(value)) {
        return std::snprintf(buff, static_cast<size_t>(size), "0");
    }
    const double expVal = std::log10(value);
    const int expInt = static_cast<int>(std::round(expVal));
    if (std::abs(expVal - static_cast<double>(expInt)) < 0.05) {
        if (expInt >= -1 && expInt <= 2) {
            return std::snprintf(buff, static_cast<size_t>(size), "%g", value);
        }
        return std::snprintf(buff, static_cast<size_t>(size), "1e%d", expInt);
    }
    return std::snprintf(buff, static_cast<size_t>(size), "%.1g", value);
}

} // namespace

void GuiApp::renderRooflinePanel() {
    const BringUpColors c = getBringUpColors(m_palette);

    std::vector<ChartDeviceGroup> devGroups;
    for (const auto& r : m_allResults) {
        const double effMs = effectiveResultTimeMs(r);
        if (r.isUnsupported || !r.isValid || effMs <= 0.0) continue;
        if (r.operations == 0 && r.metric != "us" && r.metric != "ms") continue;

        const bool rHost = isHostSystemResult(r);
        ChartDeviceGroup* target = nullptr;
        for (auto& g : devGroups) {
            if (g.isHost == rHost &&
                (rHost || (g.deviceIndex == r.deviceIndex && g.backendName == r.backendName))) {
                target = &g;
                break;
            }
        }
        if (!target) {
            devGroups.push_back(ChartDeviceGroup{
                rHost, r.deviceIndex, r.deviceName, rHost ? "CPU" : r.backendName, {}
            });
            target = &devGroups.back();
        }
        target->results.push_back(&r);
    }

    if (devGroups.empty()) {
        drawEtchedHeader("INS-02", "THROUGHPUT & POWER EFFICIENCY", c, "NO DATA");
        ImGui::Spacing();
        ImGui::TextColored(c.textSecondary, "Run at least one valid GPU or CPU workload to view Throughput & Power Efficiency charts.");
        ImGui::TextColored(c.textMuted, "Tip: Click [RUN TESTS] in the top bar or load a saved JSON file via [SESSION].");
        return;
    }

    if (m_rooflineDeviceFilter < 0 || m_rooflineDeviceFilter >= static_cast<int>(devGroups.size())) {
        m_rooflineDeviceFilter = 0;
    }
    const auto& devGroup = devGroups[static_cast<size_t>(m_rooflineDeviceFilter)];

    char devTag[96];
    if (devGroup.isHost) {
        std::snprintf(devTag, sizeof(devTag), "HOST CPU");
    } else {
        std::snprintf(devTag, sizeof(devTag), "GPU %u | %s", devGroup.deviceIndex, devGroup.backendName.c_str());
    }
    drawEtchedHeader("INS-02", "THROUGHPUT & POWER EFFICIENCY", c, devTag);

    // Group device results by domain
    std::array<std::vector<ChartBarItem>, DOMAIN_COUNT> domainItems;
    for (const ResultData* rPtr : devGroup.results) {
        const ResultData& r = *rPtr;
        const int dom = classifyChartDomain(r);
        const double effMs = effectiveResultTimeMs(r);
        const double opsPerSec = (r.operations > 0 && effMs > 0.0)
            ? ((static_cast<double>(r.operations) / effMs) * 1000.0)
            : 0.0;
        const double watts = (r.hasPowerTelemetry && r.powerWatts > 0.0f)
            ? static_cast<double>(r.powerWatts)
            : 0.0;

        ChartBarItem item{};
        item.res = &r;
        item.fullLabel = buildChartFullLabel(r);
        item.shortLabel = abbreviateChartTickLabel(item.fullLabel);
        item.perfText = formatResultScoreString(r, true);
        item.watts = watts;
        item.medianMs = effMs;
        const bool isVectorLabel = (item.fullLabel.find("Vector") != std::string::npos);
        item.isMatrix = !isVectorLabel && (
            item.fullLabel.find("Matrix") != std::string::npos ||
            item.fullLabel.find("WMMA") != std::string::npos ||
            item.fullLabel.find("Sparse") != std::string::npos ||
            item.fullLabel.find("FP6") != std::string::npos ||
            item.fullLabel.find("FP4") != std::string::npos ||
            item.fullLabel.find("INT4") != std::string::npos ||
            item.fullLabel.find("CoopVector") != std::string::npos);

        switch (dom) {
        case DOMAIN_COMPUTE:
            item.perfVal = opsPerSec / 1e12;
            if (watts > 0.0) {
                item.effVal = (opsPerSec / 1e9) / watts;
                char eb[48];
                const char* unitStr = (r.metric.find("FLOP") != std::string::npos) ? "GFLOPS/W" : "GOPS/W";
                if (item.effVal >= 100.0) {
                    std::snprintf(eb, sizeof(eb), "%.0f %s", item.effVal, unitStr);
                } else {
                    std::snprintf(eb, sizeof(eb), "%.1f %s", item.effVal, unitStr);
                }
                item.effText = eb;
            }
            break;
        case DOMAIN_MEMORY:
            item.perfVal = opsPerSec / 1e9;
            if (watts > 0.0) {
                item.effVal = item.perfVal / watts;
                char eb[48];
                std::snprintf(eb, sizeof(eb), "%.2f GB/s/W", item.effVal);
                item.effText = eb;
            }
            break;
        case DOMAIN_RAY:
            item.perfVal = opsPerSec / 1e6;
            if (watts > 0.0) {
                item.effVal = item.perfVal / watts;
                char eb[48];
                std::snprintf(eb, sizeof(eb), "%.2f MR/s/W", item.effVal);
                item.effText = eb;
            }
            break;
        case DOMAIN_BVH:
            item.perfVal = opsPerSec / 1e6;
            if (watts > 0.0) {
                item.effVal = item.perfVal / watts;
                char eb[48];
                std::snprintf(eb, sizeof(eb), "%.1f M/s/W", item.effVal);
                item.effText = eb;
            }
            break;
        case DOMAIN_GFX:
            item.perfVal = opsPerSec / 1e9;
            if (watts > 0.0) {
                item.effVal = item.perfVal / watts;
                char eb[48];
                std::snprintf(eb, sizeof(eb), "%.2f GPix/s/W", item.effVal);
                item.effText = eb;
            }
            break;
        case DOMAIN_SCHED_GFX: {
            const char* pfx = "";
            const double div = metricPrefixDivisor(r.metric, &pfx);
            item.perfVal = opsPerSec / div;
            if (watts > 0.0) {
                item.effVal = item.perfVal / watts;
                char eb[48];
                std::snprintf(eb, sizeof(eb), (item.effVal >= 100.0) ? "%.0f %s/s/W" : "%.2f %s/s/W",
                              item.effVal, pfx);
                item.effText = eb;
            }
            break;
        }
        case DOMAIN_LATENCY:
            item.perfVal = computeLatencyNs(r);
            if (watts > 0.0) {
                item.effVal = watts;
                char eb[48];
                std::snprintf(eb, sizeof(eb), "%.0f W", watts);
                item.effText = eb;
            }
            break;
        default:
            break;
        }

        if (item.perfVal > 0.0) {
            domainItems[dom].push_back(std::move(item));
        }
    }

    int firstPopulatedDom = -1;
    int populatedCount = 0;
    for (int d = 0; d < DOMAIN_COUNT; ++d) {
        if (!domainItems[d].empty()) {
            if (firstPopulatedDom < 0) firstPopulatedDom = d;
            populatedCount++;
        }
    }
    if (firstPopulatedDom < 0) return;

    if (m_chartDomainFilter < 0 || m_chartDomainFilter >= DOMAIN_COUNT ||
        domainItems[m_chartDomainFilter].empty()) {
        m_chartDomainFilter = firstPopulatedDom;
    }

    // Optional selector bar (Devices & Metric Domains)
    if (devGroups.size() > 1 || populatedCount > 1) {
        ImGui::Spacing();
        bool needSameLine = false;
        if (devGroups.size() > 1) {
            for (size_t i = 0; i < devGroups.size(); ++i) {
                std::string lbl = devGroups[i].isHost
                    ? "HOST CPU"
                    : ("GPU " + std::to_string(devGroups[i].deviceIndex) + " (" + devGroups[i].backendName + ")");
                float bw = ImGui::CalcTextSize(lbl.c_str()).x + s(16.0f);
                if (needSameLine) sameLineIfFits(bw, s(4.0f));
                needSameLine = true;
                std::string bid = "##ChartDev_" + std::to_string(i);
                if (tacticalButton(bid.c_str(), lbl.c_str(), ImVec2(0.0f, s(21.0f)),
                                   m_rooflineDeviceFilter == static_cast<int>(i), c)) {
                    m_rooflineDeviceFilter = static_cast<int>(i);
                }
            }
        }
        if (populatedCount > 1) {
            if (devGroups.size() > 1) {
                ImGui::SameLine(0.0f, s(12.0f));
                ImGui::TextColored(c.textMuted, "|");
                needSameLine = true;
            }
            for (int d = 0; d < DOMAIN_COUNT; ++d) {
                if (domainItems[d].empty()) continue;
                char dlbl[48];
                std::snprintf(dlbl, sizeof(dlbl), "%s (%zu)", domainTabName(d), domainItems[d].size());
                float bw = ImGui::CalcTextSize(dlbl).x + s(16.0f);
                if (needSameLine) sameLineIfFits(bw, s(4.0f));
                needSameLine = true;
                std::string bid = "##ChartDom_" + std::to_string(d);
                if (tacticalButton(bid.c_str(), dlbl, ImVec2(0.0f, s(21.0f)), m_chartDomainFilter == d, c)) {
                    m_chartDomainFilter = d;
                }
            }
        }
    }

    std::vector<ChartBarItem> bars = domainItems[m_chartDomainFilter];
    const bool isLatencyDom = (m_chartDomainFilter == DOMAIN_LATENCY);

    // Sort ascending so highest-performing entry is drawn at the top row (y = count - 1)
    std::sort(bars.begin(), bars.end(), [&](const ChartBarItem& a, const ChartBarItem& b) {
        return isLatencyDom ? (a.perfVal > b.perfVal) : (a.perfVal < b.perfVal);
    });

    const size_t totalInDomain = bars.size();
    static bool s_showAllBars = false;
    const size_t maxBars = s_showAllBars ? totalInDomain : 16u;
    if (bars.size() > maxBars) {
        // Keep the top-performing tail (end of ascending-sorted array)
        bars.erase(bars.begin(), bars.end() - static_cast<std::ptrdiff_t>(maxBars));
    }

    // Compute domain KPI stats across all entries in this domain
    const auto& allDom = domainItems[m_chartDomainFilter];
    const ChartBarItem* topPerfItem = &bars.back();
    const ChartBarItem* topEffItem = nullptr;
    double sumWatts = 0.0;
    double maxWatts = 0.0;
    int powerCount = 0;
    double fp32PerfVal = 0.0;

    for (const auto& it : allDom) {
        if (m_chartDomainFilter == DOMAIN_COMPUTE && it.fullLabel == "FP32") {
            fp32PerfVal = it.perfVal;
        }
        if (it.watts > 0.0) {
            sumWatts += it.watts;
            if (it.watts > maxWatts) maxWatts = it.watts;
            powerCount++;
            if (!isLatencyDom && (!topEffItem || it.effVal > topEffItem->effVal)) {
                topEffItem = &it;
            }
        }
    }
    const bool hasAnyPower = (powerCount > 0);

    ImGui::Spacing();

    // 4-Cell Summary Strip
    if (ImGui::BeginTable("PerfEfficiencyKpiStrip", 4, ImGuiTableFlags_Borders | ImGuiTableFlags_SizingStretchSame)) {
        ImGui::TableNextRow();

        ImGui::TableNextColumn();
        ImGui::TextColored(c.textMuted, isLatencyDom ? "FASTEST LATENCY" : "TOP THROUGHPUT");
        pushBoldFont();
        ImGui::TextColored(c.phosphorHi, "%s", topPerfItem->perfText.c_str());
        popBoldFont();
        ImGui::TextColored(c.textMuted, "%s",
                           fitTextToPixelWidth(topPerfItem->fullLabel, ImGui::GetContentRegionAvail().x).c_str());

        ImGui::TableNextColumn();
        ImGui::TextColored(c.textMuted, isLatencyDom ? "AVG / PEAK POWER" : "PEAK POWER EFFICIENCY");
        pushBoldFont();
        if (isLatencyDom && hasAnyPower) {
            ImGui::TextColored(c.warnColor, "%.0f W avg / %.0f W pk", sumWatts / powerCount, maxWatts);
        } else if (topEffItem && !topEffItem->effText.empty()) {
            ImGui::TextColored(c.okColor, "%s", topEffItem->effText.c_str());
        } else {
            ImGui::TextColored(c.textMuted, "N/A (No Power Sensor)");
        }
        popBoldFont();
        if (topEffItem) {
            ImGui::TextColored(c.textMuted, "%s (%.0f W)",
                               fitTextToPixelWidth(topEffItem->shortLabel, std::max(s(60.0f), ImGui::GetContentRegionAvail().x - s(55.0f))).c_str(),
                               topEffItem->watts);
        }

        ImGui::TableNextColumn();
        ImGui::TextColored(c.textMuted, hasAnyPower ? "BOARD POWER RANGE" : "FASTEST KERNEL TIME");
        pushBoldFont();
        if (hasAnyPower) {
            ImGui::TextColored(c.warnColor, "%.0f W avg  |  %.0f W peak", sumWatts / powerCount, maxWatts);
        } else {
            double minMs = topPerfItem->medianMs;
            for (const auto& it : allDom) minMs = std::min(minMs, it.medianMs);
            ImGui::TextColored(c.cyanAccent, "%.2f ms median", minMs);
        }
        popBoldFont();

        ImGui::TableNextColumn();
        ImGui::TextColored(c.textMuted, "WORKLOADS COMPARED");
        pushBoldFont();
        if (fp32PerfVal > 0.0 && topPerfItem->perfVal > fp32PerfVal * 1.05) {
            ImGui::TextColored(c.cyanAccent, "%zu/%zu (%.1fx vs FP32)", bars.size(), totalInDomain, topPerfItem->perfVal / fp32PerfVal);
        } else {
            ImGui::TextColored(c.textPrimary, "%zu of %zu shown", bars.size(), totalInDomain);
        }
        popBoldFont();
        if (totalInDomain > 16u) {
            char toggleLbl[32];
            std::snprintf(toggleLbl, sizeof(toggleLbl), s_showAllBars ? "TOP 16" : "ALL (%zu)", totalInDomain);
            if (tacticalButton("##ChartToggleAllBars", toggleLbl, ImVec2(0.0f, s(19.0f)), s_showAllBars, c)) {
                s_showAllBars = !s_showAllBars;
            }
        }

        ImGui::EndTable();
    }

    ImGui::Spacing();

    const int count = static_cast<int>(bars.size());
    std::vector<double> yPos(static_cast<size_t>(count));
    std::vector<std::string> leftTickStorage(static_cast<size_t>(count));
    std::vector<const char*> leftTickPtrs(static_cast<size_t>(count));
    std::vector<double> perfVals(static_cast<size_t>(count));
    std::vector<std::string> leftBarTexts(static_cast<size_t>(count));
    std::vector<double> rightVals(static_cast<size_t>(count));
    std::vector<std::string> rightBarTexts(static_cast<size_t>(count));
    std::vector<std::string> rightTickStorage(static_cast<size_t>(count));
    std::vector<const char*> rightTickPtrs(static_cast<size_t>(count));
    std::vector<ImU32> leftFillCols(static_cast<size_t>(count));
    std::vector<ImU32> leftLineCols(static_cast<size_t>(count));
    std::vector<ImU32> rightFillCols(static_cast<size_t>(count));
    std::vector<ImU32> rightLineCols(static_cast<size_t>(count));

    double maxPerf = 0.0;
    double maxRight = 0.0;
    for (int i = 0; i < count; ++i) {
        const auto& b = bars[static_cast<size_t>(i)];
        yPos[i] = static_cast<double>(i);
        leftTickStorage[i] = b.shortLabel;
        perfVals[i] = b.perfVal;
        leftBarTexts[i] = b.perfText;
        if (b.perfVal > maxPerf) maxPerf = b.perfVal;

        if (b.isMatrix) {
            leftFillCols[i] = toU32(c.phosphorHi, 0.82f);
            leftLineCols[i] = toU32(c.phosphorHi, 1.0f);
        } else {
            leftFillCols[i] = toU32(c.cyanAccent, 0.82f);
            leftLineCols[i] = toU32(c.cyanAccent, 1.0f);
        }

        if (hasAnyPower) {
            rightVals[i] = b.effVal;
            rightBarTexts[i] = b.effText.empty() ? "N/A" : b.effText;
            rightTickStorage[i] = b.shortLabel;
            rightFillCols[i] = toU32(isLatencyDom ? c.warnColor : c.okColor, 0.82f);
            rightLineCols[i] = toU32(isLatencyDom ? c.warnColor : c.okColor, 1.0f);
        } else {
            rightVals[i] = b.medianMs;
            char msBuf[48];
            std::snprintf(msBuf, sizeof(msBuf), "%.2f ms", b.medianMs);
            rightBarTexts[i] = msBuf;
            rightTickStorage[i] = b.shortLabel;
            rightFillCols[i] = toU32(c.violetAccent, 0.82f);
            rightLineCols[i] = toU32(c.violetAccent, 1.0f);
        }
        if (rightVals[i] > maxRight) maxRight = rightVals[i];
    }
    for (int i = 0; i < count; ++i) {
        leftTickPtrs[i] = leftTickStorage[i].c_str();
        rightTickPtrs[i] = rightTickStorage[i].c_str();
    }
    maxPerf = std::max(maxPerf, 1e-6);
    maxRight = std::max(maxRight, 1e-6);

    auto computeBarAxisMax = [&](const std::vector<double>& vals,
                                 const std::vector<std::string>& yLabels,
                                 const std::vector<std::string>& barTexts,
                                 double rawMax) {
        const float colWidth = std::max(s(220.0f), (ImGui::GetContentRegionAvail().x - s(16.0f)) * 0.5f);
        float maxYTickPx = 0.0f;
        for (const auto& lbl : yLabels) {
            maxYTickPx = std::max(maxYTickPx, ImGui::CalcTextSize(lbl.c_str()).x);
        }
        const float plotAreaPx = std::max(s(120.0f), colWidth - maxYTickPx - s(44.0f));
        double xMax = std::max(rawMax * 1.12, 1e-6);
        const int n = static_cast<int>(vals.size());
        for (int i = 0; i < n; ++i) {
            const size_t ui = static_cast<size_t>(i);
            if (vals[ui] <= 0.0) continue;
            const float labelPx = ImGui::CalcTextSize(barTexts[ui].c_str()).x + s(14.0f);
            double candidate = vals[ui] * 1.48;
            if (plotAreaPx > labelPx + s(24.0f)) {
                candidate = vals[ui] * (static_cast<double>(plotAreaPx) /
                                        static_cast<double>(plotAreaPx - labelPx));
            }
            if (candidate > xMax) xMax = candidate;
        }
        return xMax;
    };
    const double leftAxisMax = computeBarAxisMax(perfVals, leftTickStorage, leftBarTexts, maxPerf);
    const double rightAxisMax = computeBarAxisMax(rightVals, rightTickStorage, rightBarTexts, maxRight);

    const float minPerBarH = (count > 16) ? s(22.0f) : s(16.0f);
    const float plotH = std::max({s(175.0f), ImGui::GetContentRegionAvail().y - s(4.0f), minPerBarH * static_cast<float>(count) + s(58.0f)});
    const ImPlotFlags chartFlags = ImPlotFlags_NoLegend | ImPlotFlags_NoMouseText | ImPlotFlags_NoBoxSelect;
    const ImPlotAxisFlags xAxisFlags = ImPlotAxisFlags_Lock | ImPlotAxisFlags_NoHighlight;
    const ImPlotAxisFlags yAxisFlags = ImPlotAxisFlags_Lock | ImPlotAxisFlags_NoGridLines | ImPlotAxisFlags_NoHighlight;

    auto renderHoverTooltipForBar = [&](int idx) {
        if (idx < 0 || idx >= count) return;
        const auto& b = bars[static_cast<size_t>(idx)];
        ImGui::BeginTooltip();
        pushBoldFont();
        ImGui::TextColored(c.phosphorHi, "%s", b.fullLabel.c_str());
        popBoldFont();
        ImGui::Separator();
        ImGui::Text("Throughput / Score: %s", b.perfText.c_str());
        if (m_chartDomainFilter == DOMAIN_COMPUTE && fp32PerfVal > 0.0 && b.fullLabel != "FP32") {
            ImGui::Text("vs FP32 Vector:     %.2fx", b.perfVal / fp32PerfVal);
        }
        ImGui::Text("Median Window Time: %.3f ms", b.medianMs);
        if (b.res && !b.res->sample_durations_ms.empty()) {
            double sum = 0.0;
            for (double v : b.res->sample_durations_ms) sum += v;
            double mean = sum / static_cast<double>(b.res->sample_durations_ms.size());
            std::vector<double> sorted = b.res->sample_durations_ms;
            std::sort(sorted.begin(), sorted.end());
            const size_t n = sorted.size();
            double medInv = (n % 2 == 1) ? sorted[n / 2] : 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);
            double var = 0.0;
            for (double v : sorted) { double d = v - mean; var += d * d; }
            double cv = (n > 1 && mean > 0.0) ? (std::sqrt(var / static_cast<double>(n - 1)) / mean) * 100.0 : 0.0;
            ImGui::Text("Per-Dispatch Med:   %.3f ms (CV %.1f%%)", medInv, cv);
        }
        if (b.watts > 0.0) {
            ImGui::TextColored(c.warnColor, "Board Power Draw:   %.1f W", b.watts);
            if (!isLatencyDom && !b.effText.empty()) {
                ImGui::TextColored(c.okColor, "Power Efficiency:   %s", b.effText.c_str());
            }
        }
        ImGui::EndTooltip();
    };

    if (ImGui::BeginTable("DualPerfCharts", 2, ImGuiTableFlags_SizingStretchSame)) {
        // ---- LEFT CHART: RAW THROUGHPUT ----
        ImGui::TableNextColumn();
        std::string leftTitle = std::string(domainTabName(m_chartDomainFilter)) + " THROUGHPUT###RawThroughputBars";
        if (ImPlot::BeginPlot(leftTitle.c_str(), ImVec2(-1.0f, plotH), chartFlags)) {
            ImPlot::SetupAxes(domainPerfAxisLabel(m_chartDomainFilter), nullptr, xAxisFlags, yAxisFlags);
            ImPlot::SetupAxisTicks(ImAxis_Y1, yPos.data(), count, leftTickPtrs.data(), false);
            ImPlot::SetupAxesLimits(0.0, leftAxisMax, -0.6, static_cast<double>(count) - 0.4, ImPlotCond_Always);

            ImPlotSpec spec;
            spec.Flags = static_cast<ImPlotItemFlags>(ImPlotBarsFlags_Horizontal) |
                         static_cast<ImPlotItemFlags>(ImPlotItemFlags_NoLegend);
            spec.FillColors = leftFillCols.data();
            spec.LineColors = leftLineCols.data();
            spec.LineWeight = 1.0f;
            ImPlot::PlotBars("##RawPerfBars", perfVals.data(), count, 0.62, 0.0, spec);

            ImPlot::PushStyleColor(ImPlotCol_InlayText, c.textPrimary);
            for (int i = 0; i < count; ++i) {
                const std::string& tip = bars[static_cast<size_t>(i)].perfText;
                const float txtW = ImGui::CalcTextSize(tip.c_str()).x;
                ImPlot::PlotText(tip.c_str(), perfVals[i], yPos[i], ImVec2(txtW * 0.5f + s(6.0f), 0.0f));
            }
            ImPlot::PopStyleColor();

            if (ImPlot::IsPlotHovered()) {
                const int hoveredIdx = static_cast<int>(std::round(ImPlot::GetPlotMousePos().y));
                renderHoverTooltipForBar(hoveredIdx);
            }
            ImPlot::EndPlot();
        }

        // ---- RIGHT CHART: POWER EFFICIENCY (OR MEDIAN TIME IF NO POWER TELEMETRY) ----
        ImGui::TableNextColumn();
        const char* rightTitle = hasAnyPower
            ? (isLatencyDom ? "BOARD POWER DRAW (W)###PowerEffBars" : "POWER EFFICIENCY (PERF / WATT)###PowerEffBars")
            : "MEDIAN KERNEL TIME (ms)###PowerEffBars";
        const char* rightXAxis = hasAnyPower
            ? domainEffAxisLabel(m_chartDomainFilter)
            : "Median Kernel Duration (ms)";

        if (ImPlot::BeginPlot(rightTitle, ImVec2(-1.0f, plotH), chartFlags)) {
            ImPlot::SetupAxes(rightXAxis, nullptr, xAxisFlags, yAxisFlags);
            ImPlot::SetupAxisTicks(ImAxis_Y1, yPos.data(), count, rightTickPtrs.data(), false);
            ImPlot::SetupAxesLimits(0.0, rightAxisMax, -0.6, static_cast<double>(count) - 0.4, ImPlotCond_Always);

            ImPlotSpec spec;
            spec.Flags = static_cast<ImPlotItemFlags>(ImPlotBarsFlags_Horizontal) |
                         static_cast<ImPlotItemFlags>(ImPlotItemFlags_NoLegend);
            spec.FillColors = rightFillCols.data();
            spec.LineColors = rightLineCols.data();
            spec.LineWeight = 1.0f;
            ImPlot::PlotBars("##EffBars", rightVals.data(), count, 0.62, 0.0, spec);

            ImPlot::PushStyleColor(ImPlotCol_InlayText, c.textPrimary);
            for (int i = 0; i < count; ++i) {
                const std::string& tip = rightBarTexts[static_cast<size_t>(i)];
                const float txtW = ImGui::CalcTextSize(tip.c_str()).x;
                ImPlot::PlotText(tip.c_str(), rightVals[i], yPos[i], ImVec2(txtW * 0.5f + s(6.0f), 0.0f));
            }
            ImPlot::PopStyleColor();

            if (ImPlot::IsPlotHovered()) {
                const int hoveredIdx = static_cast<int>(std::round(ImPlot::GetPlotMousePos().y));
                renderHoverTooltipForBar(hoveredIdx);
            }
            ImPlot::EndPlot();
        }

        ImGui::EndTable();
    }
}

void GuiApp::renderEmpiricalRooflineView() {
    const BringUpColors c = getBringUpColors(m_palette);
    const std::vector<DeviceRoofline> rooflines = gpubench::RooflineModel::analyze(m_allResults);

    if (rooflines.empty()) {
        drawEtchedHeader("INS-02", "EMPIRICAL ROOFLINE MODEL (LOG-LOG)", c, "NO GPU DATA");
        ImGui::Spacing();
        ImGui::TextColored(c.textSecondary, "No GPU Empirical Roofline model available yet.");
        ImGui::TextColored(c.textMuted, "Run at least one GPU memory bandwidth test and one GPU compute test (or import a JSON session via [SESSION]).");
        ImGui::Spacing();
        if (tacticalButton("##RoofEmptyToCharts", "OPEN CHARTS", ImVec2(s(120.0f), s(24.0f)), false, c)) {
            m_f2SubMode = 0;
        }
        ImGui::SameLine(0.0f, s(6.0f));
        if (tacticalButton("##RoofEmptyToScore", "OPEN SCORECARD", ImVec2(s(132.0f), s(24.0f)), false, c)) {
            m_f2SubMode = 2;
        }
        return;
    }

    if (m_rooflineDeviceFilter < 0 || m_rooflineDeviceFilter >= static_cast<int>(rooflines.size())) {
        m_rooflineDeviceFilter = 0;
    }
    const DeviceRoofline& rf = rooflines[static_cast<size_t>(m_rooflineDeviceFilter)];

    char hdrTag[96];
    std::snprintf(hdrTag, sizeof(hdrTag), "GPU %u | %s", rf.deviceIndex, rf.backendName.c_str());
    drawEtchedHeader("INS-02", "EMPIRICAL ROOFLINE MODEL (LOG-LOG)", c, hdrTag);
    ImGui::Spacing();

    static int sLastRoofDev = -1;
    static size_t sLastResultCount = 0;
    bool resetPlotLimits = (sLastRoofDev != m_rooflineDeviceFilter) || (sLastResultCount != m_allResults.size());
    sLastRoofDev = m_rooflineDeviceFilter;
    sLastResultCount = m_allResults.size();

    if (rooflines.size() > 1) {
        for (size_t i = 0; i < rooflines.size(); ++i) {
            std::string lbl = "GPU " + std::to_string(rooflines[i].deviceIndex) + " (" + rooflines[i].backendName + ")";
            float bw = ImGui::CalcTextSize(lbl.c_str()).x + s(16.0f);
            if (i > 0) sameLineIfFits(bw, s(4.0f));
            std::string bid = "##EmpRoofDev_" + std::to_string(i);
            if (tacticalButton(bid.c_str(), lbl.c_str(), ImVec2(0.0f, s(21.0f)),
                               m_rooflineDeviceFilter == static_cast<int>(i), c)) {
                m_rooflineDeviceFilter = static_cast<int>(i);
                resetPlotLimits = true;
            }
        }
        ImGui::SameLine(0.0f, s(10.0f));
    }
    if (tacticalButton("##RoofResetZoom", "RESET ZOOM", ImVec2(s(98.0f), s(21.0f)), false, c)) {
        resetPlotLimits = true;
    }
    ImGui::SameLine(0.0f, s(12.0f));
    {
        const float hintAvailW = std::max(s(60.0f), ImGui::GetContentRegionAvail().x);
        const std::string hint = fitTextToPixelWidth(
            "Drag to pan | Scroll to zoom | Box-select (RMB drag) | Hover points for OI & attainment",
            hintAvailW);
        ImGui::TextColored(c.textMuted, "%s", hint.c_str());
    }
    ImGui::Spacing();

    const double vramGBps = rf.primaryVramGBps();
    const double peakComputeGops = rf.highestComputeGops();
    const double fp32Gops = rf.primaryFp32Gops();
    const double fp32Ridge = (vramGBps > 0.0 && fp32Gops > 0.0) ? (fp32Gops / vramGBps) : 0.0;

    std::string peakComputeLabel = "—";
    if (!rf.computeCeilings.empty()) {
        const auto* topCeil = &rf.computeCeilings.front();
        for (const auto& cc : rf.computeCeilings) {
            if (cc.peakGops > topCeil->peakGops) topCeil = &cc;
        }
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.2f %s", topCeil->peakTops, topCeil->metric.c_str());
        peakComputeLabel = buf;
    }

    size_t memBoundCount = 0;
    size_t compBoundCount = 0;
    size_t probeCount = 0;
    for (const auto& wp : rf.workloadPoints) {
        if (wp.isProbe) probeCount++;
        if (wp.isMemoryBound) memBoundCount++;
        else compBoundCount++;
    }

    // 4-Cell Empirical Roofline KPI Strip
    if (ImGui::BeginTable("EmpRoofKpiStrip", 4, ImGuiTableFlags_Borders | ImGuiTableFlags_SizingStretchSame)) {
        ImGui::TableNextRow();

        ImGui::TableNextColumn();
        const float col0W = ImGui::GetContentRegionAvail().x;
        ImGui::TextColored(c.textMuted, "%s",
                           fitTextToPixelWidth((col0W < s(185.0f)) ? "VRAM CEILING" : "PRIMARY VRAM CEILING", col0W).c_str());
        pushBoldFont();
        if (vramGBps > 0.0) {
            if (rf.specVramGBps > 0.0) {
                ImGui::TextColored(c.okColor, "%.1f GB/s (%.0f%% spec)",
                                   vramGBps, (vramGBps / rf.specVramGBps) * 100.0);
            } else {
                ImGui::TextColored(c.okColor, "%.2f GB/s", vramGBps);
            }
        } else {
            ImGui::TextColored(c.textMuted, "N/A (Run MemBW)");
        }
        popBoldFont();

        ImGui::TableNextColumn();
        const float col1W = ImGui::GetContentRegionAvail().x;
        ImGui::TextColored(c.textMuted, "%s",
                           fitTextToPixelWidth((col1W < s(185.0f)) ? "PEAK COMPUTE" : "PEAK COMPUTE CEILING", col1W).c_str());
        pushBoldFont();
        if (fp32Gops > 0.0 && rf.specFp32Gops > 0.0) {
            char fpBuf[64];
            std::snprintf(fpBuf, sizeof(fpBuf), "FP32 %.0f%% spec | %s",
                          (fp32Gops / rf.specFp32Gops) * 100.0, peakComputeLabel.c_str());
            ImGui::TextColored(c.cyanAccent, "%s", fitTextToPixelWidth(fpBuf, col1W).c_str());
        } else {
            ImGui::TextColored(c.cyanAccent, "%s",
                               fitTextToPixelWidth(peakComputeLabel, col1W).c_str());
        }
        popBoldFont();

        ImGui::TableNextColumn();
        const float col2W = ImGui::GetContentRegionAvail().x;
        ImGui::TextColored(c.textMuted, "%s",
                           fitTextToPixelWidth((col2W < s(185.0f)) ? "FP32 RIDGE" : "FP32 / VRAM RIDGE", col2W).c_str());
        pushBoldFont();
        if (fp32Ridge > 0.0) {
            ImGui::TextColored(c.phosphorHi, "%.2f FLOP/Byte", fp32Ridge);
        } else {
            ImGui::TextColored(c.textMuted, "—");
        }
        popBoldFont();

        ImGui::TableNextColumn();
        const float col3W = ImGui::GetContentRegionAvail().x;
        ImGui::TextColored(c.textMuted, "%s",
                           fitTextToPixelWidth((col3W < s(185.0f)) ? "BOTTLENECK" : "BOTTLENECK SPLIT", col3W).c_str());
        pushBoldFont();
        char splitBuf[64];
        const char* splitFmt = (probeCount > 0)
            ? "%zu Mem | %zu Comp (%zu OI)"
            : ((col3W < s(190.0f)) ? "%zu Mem | %zu Comp" : "%zu Mem-Bound  |  %zu Compute-Bound");
        if (probeCount > 0) {
            std::snprintf(splitBuf, sizeof(splitBuf), splitFmt, memBoundCount, compBoundCount, probeCount);
        } else {
            std::snprintf(splitBuf, sizeof(splitBuf), splitFmt, memBoundCount, compBoundCount);
        }
        ImGui::TextColored(c.textPrimary, "%s",
                           fitTextToPixelWidth(splitBuf, col3W).c_str());
        popBoldFont();

        ImGui::EndTable();
    }

    ImGui::Spacing();

    // Compute strictly positive log10 axis domain covering ceilings and workload points
    double maxOI = 64.0;
    double minOI = 0.05;
    double maxPerfGops = std::max(100.0, peakComputeGops);
    double minPerfGops = 10.0;
    for (const auto& wp : rf.workloadPoints) {
        if (wp.operationalIntensity > 0.0) {
            maxOI = std::max(maxOI, wp.operationalIntensity);
            minOI = std::min(minOI, wp.operationalIntensity * 0.5);
        }
        if (wp.achievedGops > 0.0) {
            maxPerfGops = std::max(maxPerfGops, wp.achievedGops);
            minPerfGops = std::min(minPerfGops, wp.achievedGops * 0.5);
        }
    }
    for (const auto& rp : rf.ridgePoints) {
        if (rp.ridgeOpsPerByte > 0.0) {
            maxOI = std::max(maxOI, rp.ridgeOpsPerByte * 4.0);
        }
    }
    const double xMin = std::max(1e-2, std::pow(10.0, std::floor(std::log10(std::max(minOI, 1e-2)))));
    const double xMax = std::max(1e3, std::pow(10.0, std::ceil(std::log10(maxOI * 2.5))));
    const double yMin = std::max(1.0, std::pow(10.0, std::floor(std::log10(std::max(minPerfGops, 1.0)))));
    const double yMax = std::max(1000.0, std::pow(10.0, std::ceil(std::log10(maxPerfGops * 2.2))));

    const float totalAvailH = ImGui::GetContentRegionAvail().y;
    const float availPlotW = ImGui::GetContentRegionAvail().x;
    const bool tightHeight = (totalAvailH < s(240.0f)) || (availPlotW < s(640.0f));
    const float tableReserveH = rf.workloadPoints.empty()
        ? 0.0f
        : (tightHeight ? s(140.0f) : std::min(s(165.0f), std::max(0.0f, totalAvailH * 0.34f)));
    const float plotH = tightHeight
        ? std::max(s(145.0f), totalAvailH - s(6.0f))
        : std::max(s(210.0f), totalAvailH - tableReserveH - s(8.0f));
    const char* xAxisLbl = tightHeight ? "OI (OP/Byte)" : "Operational Intensity (FLOP/Byte or OP/Byte)";
    const char* yAxisLbl = tightHeight ? "GFLOPS / GOPS" : "Performance (GFLOPS / GOPS)";

    const ImPlotCond axisCond = resetPlotLimits ? ImPlotCond_Always : ImPlotCond_Once;
    const ImPlotFlags plotFlags = tightHeight
        ? (ImPlotFlags_Crosshairs | ImPlotFlags_NoLegend)
        : ImPlotFlags_Crosshairs;

    std::vector<std::pair<std::string, ImVec4>> legendItems;

    if (ImPlot::BeginPlot("EMPIRICAL ROOFLINE MODEL###EmpiricalRooflinePlot", ImVec2(-1.0f, plotH), plotFlags)) {
        ImPlot::SetupAxes(xAxisLbl, yAxisLbl);
        ImPlot::SetupAxisScale(ImAxis_X1, ImPlotScale_Log10);
        ImPlot::SetupAxisScale(ImAxis_Y1, ImPlotScale_Log10);
        ImPlot::SetupAxisFormat(ImAxis_X1, compactLog10Formatter);
        if (tightHeight) {
            ImPlot::SetupAxisFormat(ImAxis_Y1, compactLog10Formatter);
        }
        ImPlot::SetupAxesLimits(xMin, xMax, yMin, yMax, axisCond);
        if (!tightHeight) {
            ImPlot::SetupLegend(ImPlotLocation_NorthWest);
        }

        auto drawLogLine = [](const char* label, double x0, double x1,
                              double slopeOrZero, double interceptGops,
                              const ImVec4& col, float weight) {
            if (x0 <= 0.0 || x1 <= x0) return;
            constexpr int kSteps = 48;
            double xs[kSteps];
            double ys[kSteps];
            const double log0 = std::log10(x0);
            const double log1 = std::log10(x1);
            int valid = 0;
            for (int i = 0; i < kSteps; ++i) {
                const double t = static_cast<double>(i) / static_cast<double>(kSteps - 1);
                const double x = std::pow(10.0, log0 + t * (log1 - log0));
                const double y = (slopeOrZero > 0.0) ? (slopeOrZero * x) : interceptGops;
                if (x > 0.0 && y > 0.0) {
                    xs[valid] = x;
                    ys[valid] = y;
                    valid++;
                }
            }
            if (valid >= 2) {
                ImPlotSpec spec;
                spec.LineColor = col;
                spec.LineWeight = weight;
                ImPlot::PlotLine(label, xs, ys, valid, spec);
            }
        };

        // 1. Sloped Memory Hierarchy Bandwidth Roofs (y = BW * x)
        const ImVec4 bwColors[] = {
            c.okColor,
            c.cyanAccent,
            c.phosphorHi,
            c.violetAccent,
            c.warnColor,
            c.textSecondary
        };
        const double topRefGops = (peakComputeGops > 0.0) ? peakComputeGops : yMax;
        for (size_t i = 0; i < rf.bandwidthCeilings.size(); ++i) {
            const auto& bw = rf.bandwidthCeilings[i];
            if (bw.bandwidthGBps <= 0.0) continue;
            const double xRidgeTop = std::min(xMax, (topRefGops * 1.15) / bw.bandwidthGBps);
            const double xStart = std::max(xMin, yMin / bw.bandwidthGBps);
            if (xRidgeTop > xStart) {
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "%s: %.0f GB/s", bw.level.c_str(), bw.bandwidthGBps);
                const ImVec4 col = bwColors[i % (sizeof(bwColors) / sizeof(bwColors[0]))];
                drawLogLine(lbl, xStart, xRidgeTop, bw.bandwidthGBps, 0.0, col,
                            (bw.level == "VRAM") ? 2.4f : 1.5f);
                legendItems.emplace_back(lbl, col);
            }
        }

        // 2. Horizontal Compute Ceilings (starting at VRAM ridge point when available)
        const ImVec4 compColors[] = {
            c.phosphorHi,
            c.cyanAccent,
            c.violetAccent,
            c.okColor,
            c.warnColor,
            c.errColor
        };
        for (size_t i = 0; i < rf.computeCeilings.size(); ++i) {
            const auto& cc = rf.computeCeilings[i];
            if (cc.peakGops <= 0.0) continue;
            double xStart = xMin;
            if (vramGBps > 0.0) {
                xStart = std::max(xMin, cc.peakGops / vramGBps);
            }
            if (xMax > xStart) {
                char lbl[80];
                std::snprintf(lbl, sizeof(lbl), "%s: %.1f %s",
                              cc.name.c_str(), cc.peakTops, cc.metric.c_str());
                const ImVec4 col = compColors[i % (sizeof(compColors) / sizeof(compColors[0]))];
                drawLogLine(lbl, xStart, xMax, 0.0, cc.peakGops, col, 2.0f);
                legendItems.emplace_back(lbl, col);
            }
        }

        // 2b. Optional Spec Boost Peak Reference Lines (dashed) from DeviceDatabase
        auto drawDashedLogLine = [](const char* label, double x0, double x1,
                                    double slopeOrZero, double interceptGops,
                                    const ImVec4& col) {
            if (x0 <= 0.0 || x1 <= x0) return;
            constexpr int kSegments = 20;
            const double log0 = std::log10(x0);
            const double log1 = std::log10(x1);
            ImPlotSpec spec;
            spec.LineColor = ImVec4(col.x, col.y, col.z, 0.70f);
            spec.LineWeight = 1.6f;
            for (int seg = 0; seg < kSegments; ++seg) {
                const double t0 = static_cast<double>(seg) / static_cast<double>(kSegments);
                const double t1 = (static_cast<double>(seg) + 0.55) / static_cast<double>(kSegments);
                const double xa = std::pow(10.0, log0 + t0 * (log1 - log0));
                const double xb = std::pow(10.0, log0 + t1 * (log1 - log0));
                const double ya = (slopeOrZero > 0.0) ? (slopeOrZero * xa) : interceptGops;
                const double yb = (slopeOrZero > 0.0) ? (slopeOrZero * xb) : interceptGops;
                double xs[2] = {xa, xb};
                double ys[2] = {ya, yb};
                if (seg == 0 && label && label[0] != '\0') {
                    ImPlot::PlotLine(label, xs, ys, 2, spec);
                } else {
                    ImPlotSpec noLeg = spec;
                    noLeg.Flags = ImPlotItemFlags_NoLegend;
                    ImPlot::PlotLine("##SpecDash", xs, ys, 2, noLeg);
                }
            }
        };
        if (rf.specVramGBps > 0.0) {
            const double specRefGops = (rf.specFp32Gops > 0.0) ? rf.specFp32Gops : topRefGops;
            const double xRidgeSpec = std::min(xMax, (specRefGops * 1.05) / rf.specVramGBps);
            const double xStartSpec = std::max(xMin, yMin / rf.specVramGBps);
            if (xRidgeSpec > xStartSpec) {
                char lbl[80];
                std::snprintf(lbl, sizeof(lbl), "Spec VRAM: %.0f GB/s", rf.specVramGBps);
                drawDashedLogLine(lbl, xStartSpec, xRidgeSpec, rf.specVramGBps, 0.0, c.okColor);
                legendItems.emplace_back(lbl, c.okColor);
            }
        }
        if (rf.specFp32Gops > 0.0) {
            const double bwRef = (rf.specVramGBps > 0.0) ? rf.specVramGBps : vramGBps;
            const double xStartSpec = (bwRef > 0.0) ? std::max(xMin, rf.specFp32Gops / bwRef) : xMin;
            if (xMax > xStartSpec) {
                char lbl[80];
                std::snprintf(lbl, sizeof(lbl), "Spec FP32: %.1f TFLOPS", rf.specFp32Tops);
                drawDashedLogLine(lbl, xStartSpec, xMax, 0.0, rf.specFp32Gops, c.phosphorHi);
                legendItems.emplace_back(lbl, c.phosphorHi);
            }
        }

        // 3. Workload Scatter Points & Empirical OI Sweep Curve
        std::vector<double> memX, memY, compX, compY, probeX, probeY;
        std::vector<std::pair<double, double>> probePairs;
        std::vector<const RooflineWorkloadPoint*> allPts;
        for (const auto& wp : rf.workloadPoints) {
            if (wp.operationalIntensity <= 0.0 || wp.achievedGops <= 0.0) continue;
            allPts.push_back(&wp);
            if (wp.isProbe) {
                probePairs.emplace_back(wp.operationalIntensity, wp.achievedGops);
            } else if (wp.isMemoryBound) {
                memX.push_back(wp.operationalIntensity);
                memY.push_back(wp.achievedGops);
            } else {
                compX.push_back(wp.operationalIntensity);
                compY.push_back(wp.achievedGops);
            }
        }
        if (!probePairs.empty()) {
            std::sort(probePairs.begin(), probePairs.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });
            probeX.reserve(probePairs.size());
            probeY.reserve(probePairs.size());
            for (const auto& pp : probePairs) {
                probeX.push_back(pp.first);
                probeY.push_back(pp.second);
            }
            ImPlotSpec spec;
            spec.LineColor = c.errColor;
            spec.LineWeight = 2.2f;
            spec.Marker = ImPlotMarker_Square;
            spec.MarkerSize = 5.0f;
            spec.MarkerLineColor = c.errColor;
            spec.MarkerFillColor = c.errColor;
            ImPlot::PlotLine("OI Sweep Curve", probeX.data(), probeY.data(),
                             static_cast<int>(probeX.size()), spec);
        }
        if (!memX.empty()) {
            ImPlotSpec spec;
            spec.Marker = ImPlotMarker_Diamond;
            spec.MarkerSize = 6.0f;
            spec.MarkerLineColor = c.warnColor;
            spec.MarkerFillColor = c.warnColor;
            ImPlot::PlotScatter("Memory-Bound Workloads", memX.data(), memY.data(),
                                static_cast<int>(memX.size()), spec);
        }
        if (!compX.empty()) {
            ImPlotSpec spec;
            spec.Marker = ImPlotMarker_Circle;
            spec.MarkerSize = 6.0f;
            spec.MarkerLineColor = c.cyanAccent;
            spec.MarkerFillColor = c.cyanAccent;
            ImPlot::PlotScatter("Compute-Bound Workloads", compX.data(), compY.data(),
                                static_cast<int>(compX.size()), spec);
        }

        // Interactive hover hit-testing in pixel space so log-log proximity feels natural
        if (ImPlot::IsPlotHovered() && !allPts.empty()) {
            const ImVec2 mousePx = ImGui::GetMousePos();
            const RooflineWorkloadPoint* hovered = nullptr;
            float bestDistSq = s(18.0f) * s(18.0f);
            for (const auto* wp : allPts) {
                ImVec2 ptPx = ImPlot::PlotToPixels(wp->operationalIntensity, wp->achievedGops,
                                                   ImAxis_X1, ImAxis_Y1);
                const float dx = ptPx.x - mousePx.x;
                const float dy = ptPx.y - mousePx.y;
                const float d2 = dx * dx + dy * dy;
                if (d2 < bestDistSq) {
                    bestDistSq = d2;
                    hovered = wp;
                }
            }
            if (hovered) {
                ImGui::BeginTooltip();
                pushBoldFont();
                ImGui::TextColored(c.phosphorHi, "%s", hovered->label.c_str());
                popBoldFont();
                ImGui::Separator();
                ImGui::Text("Target Ceiling:        %s", hovered->targetCeilingName.c_str());
                ImGui::Text("Operational Intensity: %.2f OP/Byte", hovered->operationalIntensity);
                ImGui::Text("Achieved Performance:  %.2f %s (%.0f GOPS)",
                            hovered->achievedGops / 1000.0, hovered->metric.c_str(), hovered->achievedGops);
                if (hovered->isSelfCeiling) {
                    ImGui::TextColored(c.textSecondary, "Attainment:            CEILING (defines empirical roof)");
                } else if (hovered->rooflineBoundGops > 0.0) {
                    const char* basisLbl = (hovered->attainmentBasis == "spec") ? " spec boost" : " measured roof";
                    ImGui::Text("Roofline Bound:        %.2f %s (%.1f%%%s)",
                                hovered->rooflineBoundGops / 1000.0, hovered->metric.c_str(),
                                hovered->attainmentPct, basisLbl);
                }
                ImGui::TextColored(hovered->isMemoryBound ? c.warnColor : c.okColor,
                                   "Classification:        %s",
                                   hovered->isMemoryBound ? "MEMORY-BOUND" : "COMPUTE-BOUND");
                ImGui::EndTooltip();
            }
        }

        ImPlot::EndPlot();
    }

    if (tightHeight && !legendItems.empty()) {
        ImGui::Spacing();
        const float swatchSz = ImGui::GetTextLineHeight() * 0.72f;
        for (size_t li = 0; li < legendItems.size(); ++li) {
            const float itemW = swatchSz + s(4.0f) + ImGui::CalcTextSize(legendItems[li].first.c_str()).x + s(10.0f);
            if (li > 0) sameLineIfFits(itemW, s(8.0f));
            const ImVec2 p0 = ImGui::GetCursorScreenPos();
            const float yOff = (ImGui::GetTextLineHeight() - swatchSz) * 0.5f;
            ImGui::GetWindowDrawList()->AddRectFilled(
                ImVec2(p0.x, p0.y + yOff),
                ImVec2(p0.x + swatchSz, p0.y + yOff + swatchSz),
                toU32(legendItems[li].second), 0.0f);
            ImGui::Dummy(ImVec2(swatchSz, ImGui::GetTextLineHeight()));
            ImGui::SameLine(0.0f, s(4.0f));
            ImGui::TextColored(c.textPrimary, "%s", legendItems[li].first.c_str());
        }
    }

    if (!rf.workloadPoints.empty() && (tightHeight || tableReserveH > s(60.0f))) {
        ImGui::Spacing();
        const ImGuiTableFlags tFlags = ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg |
                                       ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingStretchProp;
        if (ImGui::BeginTable("EmpiricalRooflineTable", 6, tFlags, ImVec2(0.0f, tightHeight ? s(140.0f) : 0.0f))) {
            ImGui::TableSetupScrollFreeze(0, 1);
            ImGui::TableSetupColumn("Workload", ImGuiTableColumnFlags_WidthStretch, 0.28f);
            ImGui::TableSetupColumn("Target Ceiling", ImGuiTableColumnFlags_WidthStretch, 0.20f);
            ImGui::TableSetupColumn("OI (OP/B)", ImGuiTableColumnFlags_WidthStretch, 0.13f);
            ImGui::TableSetupColumn("Achieved", ImGuiTableColumnFlags_WidthStretch, 0.14f);
            ImGui::TableSetupColumn("Attainment", ImGuiTableColumnFlags_WidthStretch, 0.11f);
            ImGui::TableSetupColumn("Regime", ImGuiTableColumnFlags_WidthStretch, 0.14f);
            ImGui::TableHeadersRow();

            for (const auto& wp : rf.workloadPoints) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::TextColored(c.textPrimary, "%s", wp.label.c_str());

                ImGui::TableSetColumnIndex(1);
                ImGui::TextColored(c.textSecondary, "%s", wp.targetCeilingName.c_str());

                ImGui::TableSetColumnIndex(2);
                pushMonoFont();
                ImGui::TextColored(c.cyanAccent, "%.2f", wp.operationalIntensity);
                popMonoFont();

                ImGui::TableSetColumnIndex(3);
                pushMonoFont();
                ImGui::TextColored(c.textPrimary, "%.2f %s", wp.achievedGops / 1000.0, wp.metric.c_str());
                popMonoFont();

                ImGui::TableSetColumnIndex(4);
                pushMonoFont();
                if (wp.isSelfCeiling) {
                    ImGui::TextColored(c.textSecondary, "CEILING");
                } else if (wp.rooflineBoundGops > 0.0) {
                    ImVec4 attCol = (wp.attainmentPct >= 80.0) ? c.okColor : c.warnColor;
                    if (wp.attainmentBasis == "spec") {
                        ImGui::TextColored(attCol, "%.1f%% spec", wp.attainmentPct);
                    } else {
                        ImGui::TextColored(attCol, "%.1f%%", wp.attainmentPct);
                    }
                } else {
                    ImGui::TextColored(c.textMuted, "—");
                }
                popMonoFont();

                ImGui::TableSetColumnIndex(5);
                ImGui::TextColored(wp.isMemoryBound ? c.warnColor : c.okColor, "%s",
                                   wp.isMemoryBound ? "MEMORY-BOUND" : "COMPUTE-BOUND");
            }
            ImGui::EndTable();
        }
    }
}

} // namespace gpubench::gui
