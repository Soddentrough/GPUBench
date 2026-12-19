#include "GuiApp.h"
#include "GuiUiHelpers.h"

#include <SDL3/SDL.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <set>
#include <sstream>

namespace gpubench::gui {

namespace {

bool isHostSystemResult(const ResultData& r) {
    return r.component == "System" || r.backendName == "CPU" ||
           r.backendName == "System" || r.deviceIndex == UINT32_MAX ||
           r.deviceName == "Host CPU";
}

const char* perfPerWattUnitFor(const std::string& efficiencyUnit) {
    if (efficiencyUnit == "J/TFLOP") return "GFLOPS/W";
    if (efficiencyUnit == "J/TOP") return "GOPS/W";
    if (efficiencyUnit == "J/GB") return "GB/J";
    if (efficiencyUnit == "J/MRay") return "kRays/J";
    if (efficiencyUnit == "J/MTri") return "kTris/J";
    if (efficiencyUnit == "J/MInst") return "kInst/J";
    if (efficiencyUnit == "J/MRecord") return "kRecords/J";
    if (efficiencyUnit == "J/MHit") return "kHits/J";
    if (efficiencyUnit == "J/GIS") return "MIS/J";
    if (efficiencyUnit == "J/GOP") return "GOPS/W";
    return "units/J";
}

struct SampleSpreadStats {
    bool valid{false};
    double minMs{0.0};
    double medMs{0.0};
    double p95Ms{0.0};
    double cvPct{0.0};
};

SampleSpreadStats computePerInvStats(const ResultData& r) {
    SampleSpreadStats st{};
    if (r.sample_durations_ms.empty()) return st;
    std::vector<double> vals = r.sample_durations_ms;
    std::sort(vals.begin(), vals.end());
    const size_t n = vals.size();
    double sum = 0.0;
    for (double v : vals) sum += v;
    double mean = sum / static_cast<double>(n);
    double varSum = 0.0;
    for (double v : vals) {
        double d = v - mean;
        varSum += d * d;
    }
    double stddev = (n > 1) ? std::sqrt(varSum / static_cast<double>(n - 1)) : 0.0;
    st.valid = true;
    st.minMs = vals.front();
    st.medMs = (n % 2 == 1) ? vals[n / 2] : 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
    size_t p95Idx = std::min(static_cast<size_t>(std::ceil(0.95 * static_cast<double>(n))) - 1, n - 1);
    st.p95Ms = vals[p95Idx];
    st.cvPct = (mean > 0.0) ? ((stddev / mean) * 100.0) : 0.0;
    return st;
}

std::string toLowerAscii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    return s;
}

std::string formatScorecardWorkloadName(const ResultData& r) {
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

} // namespace

void GuiApp::renderResultsScorecard() {
    const BringUpColors c = getBringUpColors(m_palette);

    if (m_allResults.empty()) {
        drawEtchedHeader("DAT-02", "SCORECARD & DELTA MATRIX", c, "0 RECORDS");
        ImGui::Spacing();
        ImGui::TextColored(c.textSecondary, "No benchmark results recorded yet.");
        ImGui::TextColored(c.textMuted, "Select workloads in ROM-01 Workload Matrix and click [RUN TESTS], or click [SESSION] to load JSON.");
        return;
    }

    char countTag[48];
    std::snprintf(countTag, sizeof(countTag), "%zu RECORDS", m_allResults.size());
    drawEtchedHeader("DAT-02", "SCORECARD & DELTA MATRIX", c, countTag);
    ImGui::Spacing();

    // Compute Executive KPI Peaks
    double peakComputeTops = 0.0;
    std::string peakComputeName;
    std::string peakComputeUnit = "TFLOPS";
    double peakVramGbs = 0.0;
    std::string peakVramName;
    double peakRtMrays = 0.0;
    std::string peakRtName;
    size_t validCount = 0;
    size_t unsupportedCount = 0;
    size_t invalidCount = 0;
    size_t failedCount = 0;

    for (const auto& r : m_allResults) {
        if (r.isUnsupported) {
            unsupportedCount++;
            continue;
        }
        if (r.time_ms < 0.0) {
            failedCount++;
            continue;
        }
        if (!r.isValid || effectiveResultTimeMs(r) <= 0.0) {
            invalidCount++;
            continue;
        }
        validCount++;

        const double effMs = effectiveResultTimeMs(r);
        double opsPerSec = (r.operations > 0) ? ((static_cast<double>(r.operations) / effMs) * 1000.0) : 0.0;
        if (r.metric == "TFLOPS" || r.metric == "TOPS") {
            double tops = opsPerSec / 1e12;
            if (tops > peakComputeTops) {
                peakComputeTops = tops;
                peakComputeName = formatScorecardWorkloadName(r);
                peakComputeUnit = r.metric;
            }
        }
        if (r.component == "Memory" && !isHostSystemResult(r) &&
            r.subcategory == "Bandwidth" && r.metric == "GB/s") {
            double gbs = opsPerSec / 1e9;
            if (gbs > peakVramGbs) {
                peakVramGbs = gbs;
                peakVramName = r.benchmarkName;
            }
        }
        if (r.component == "Ray Tracing" && r.metric == "MRays/s") {
            double mrays = opsPerSec / 1e6;
            if (mrays > peakRtMrays) {
                peakRtMrays = mrays;
                peakRtName = r.benchmarkName;
            }
        }
    }

    // Executive KPI Strip
    if (ImGui::BeginTable("ScorecardKpiStrip", 4, ImGuiTableFlags_Borders | ImGuiTableFlags_SizingStretchSame)) {
        ImGui::TableNextRow();

        ImGui::TableNextColumn();
        ImGui::TextColored(c.textMuted, "PEAK COMPUTE");
        pushBoldFont();
        if (peakComputeTops > 0.0) {
            ImGui::TextColored(c.cyanAccent, "%.2f %s", peakComputeTops, peakComputeUnit.c_str());
        } else {
            ImGui::TextColored(c.textMuted, "—");
        }
        popBoldFont();
        if (!peakComputeName.empty()) {
            ImGui::TextColored(c.textMuted, "%s", fitTextToPixelWidth(peakComputeName, ImGui::GetContentRegionAvail().x).c_str());
        }

        ImGui::TableNextColumn();
        ImGui::TextColored(c.textMuted, "PEAK VRAM BANDWIDTH");
        pushBoldFont();
        if (peakVramGbs > 0.0) {
            ImGui::TextColored(c.okColor, "%.1f GB/s", peakVramGbs);
        } else {
            ImGui::TextColored(c.textMuted, "—");
        }
        popBoldFont();
        if (!peakVramName.empty()) {
            ImGui::TextColored(c.textMuted, "%s", fitTextToPixelWidth(peakVramName, ImGui::GetContentRegionAvail().x).c_str());
        }

        ImGui::TableNextColumn();
        ImGui::TextColored(c.textMuted, "PEAK RAY TRACING");
        pushBoldFont();
        if (peakRtMrays > 0.0) {
            ImGui::TextColored(c.phosphorHi, "%.1f MRays/s", peakRtMrays);
        } else {
            ImGui::TextColored(c.textMuted, "—");
        }
        popBoldFont();
        if (!peakRtName.empty()) {
            ImGui::TextColored(c.textMuted, "%s", fitTextToPixelWidth(peakRtName, ImGui::GetContentRegionAvail().x).c_str());
        }

        ImGui::TableNextColumn();
        ImGui::TextColored(c.textMuted, "VALIDATION & CHARTS");
        pushBoldFont();
        if (invalidCount > 0 || failedCount > 0) {
            ImGui::TextColored(c.errColor, "%zu OK | %zu INV | %zu FAIL", validCount, invalidCount, failedCount);
        } else {
            ImGui::TextColored(c.okColor, "%zu Valid (%zu Unsup)", validCount, unsupportedCount);
        }
        popBoldFont();
        if (tacticalButton("##BtnScorecardToCharts", "VIEW CHARTS ->", ImVec2(0.0f, s(21.0f)), false, c)) {
            m_f2SubMode = 0;
        }
        ImGui::SameLine(0.0f, s(4.0f));
        if (tacticalButton("##BtnScorecardToRoofline", "ROOFLINE ->", ImVec2(0.0f, s(21.0f)), false, c)) {
            m_f2SubMode = 1;
        }

        ImGui::EndTable();
    }

    // Active Comparison Banner
    if (!m_comparisonResults.empty()) {
        ImGui::Spacing();
        ImGui::PushStyleColor(ImGuiCol_ChildBg, c.bgElevated);
        ImGui::PushStyleColor(ImGuiCol_Border, c.cyanAccent);
        ImGui::BeginChild("ComparisonBanner", ImVec2(0, s(32.0f)), ImGuiChildFlags_Borders);
        ImGui::TextColored(c.cyanAccent,
                           "DIFF MODE ACTIVE  |  BASELINE: %s (%zu records)",
                           m_comparisonSourceLabel.c_str(), m_comparisonResults.size());
        ImGui::SameLine(0.0f, s(10.0f));
        if (tacticalButton("##BtnClearBaseline", "CLEAR BASELINE", ImVec2(0.0f, s(20.0f)), false, c, true)) {
            clearComparisonResults();
        }
        ImGui::EndChild();
        ImGui::PopStyleColor(2);
    }

    ImGui::Spacing();

    // Category Filter Strip
    const char* catFilters[] = {"ALL", "COMPUTE", "MEMORY", "RAY TRACING", "SCHEDULING", "RASTER", "HOST CPU"};
    for (int i = 0; i < 7; ++i) {
        float bw = ImGui::CalcTextSize(catFilters[i]).x + s(16.0f);
        if (i > 0) sameLineIfFits(bw, s(4.0f));
        bool active = (m_activeScorecardFilter == i);
        std::string fId = "##ScCat_" + std::to_string(i);
        if (tacticalButton(fId.c_str(), catFilters[i], ImVec2(0.0f, s(21.0f)), active, c)) {
            m_activeScorecardFilter = i;
        }
    }

    // Device Filter Strip (if multiple devices exist in results)
    std::set<uint32_t> seenDevs;
    bool hasHostCpu = false;
    for (const auto& r : m_allResults) {
        if (isHostSystemResult(r)) hasHostCpu = true;
        else seenDevs.insert(r.deviceIndex);
    }
    if (seenDevs.size() > 1 || (seenDevs.size() >= 1 && hasHostCpu)) {
        ImGui::SameLine(0.0f, s(14.0f));
        ImGui::TextColored(c.textMuted, "DUT:");
        ImGui::SameLine(0.0f, s(4.0f));
        if (tacticalButton("##ScDevAll", "ALL DUT", ImVec2(0.0f, s(21.0f)), (m_activeDeviceScorecardFilter == -1), c)) {
            m_activeDeviceScorecardFilter = -1;
        }
        for (uint32_t d : seenDevs) {
            ImGui::SameLine(0.0f, s(4.0f));
            char dlbl[32];
            std::snprintf(dlbl, sizeof(dlbl), "GPU %u", d);
            std::string dId = "##ScDevGpu_" + std::to_string(d);
            if (tacticalButton(dId.c_str(), dlbl, ImVec2(0.0f, s(21.0f)),
                               (m_activeDeviceScorecardFilter == static_cast<int>(d)), c)) {
                m_activeDeviceScorecardFilter = static_cast<int>(d);
            }
        }
        if (hasHostCpu) {
            ImGui::SameLine(0.0f, s(4.0f));
            if (tacticalButton("##ScDevCpu", "HOST CPU", ImVec2(0.0f, s(21.0f)),
                               (m_activeDeviceScorecardFilter == -2), c)) {
                m_activeDeviceScorecardFilter = -2;
            }
        }
    }

    ImGui::Spacing();

    auto matchesCategoryFilter = [&](const ResultData& r) {
        switch (m_activeScorecardFilter) {
        case 0: return true;
        case 1: return r.component == "Compute" && r.subcategory.find("Indirect") == std::string::npos;
        case 2: return r.component == "Memory" && !isHostSystemResult(r);
        case 3: return r.component == "Ray Tracing";
        case 4: return r.component == "Scheduling" || r.subcategory.find("Indirect") != std::string::npos;
        case 5: return r.component == "Raster" || r.component == "Graphics" || r.component == "Rasterization & ROP";
        case 6: return isHostSystemResult(r);
        default: return true;
        }
    };

    auto matchesDeviceFilter = [&](const ResultData& r) {
        if (m_activeDeviceScorecardFilter == -1) return true;
        if (m_activeDeviceScorecardFilter == -2) return isHostSystemResult(r);
        if (isHostSystemResult(r)) return false;
        return static_cast<int>(r.deviceIndex) == m_activeDeviceScorecardFilter;
    };

    auto resolveRowBaseline = [&](const ResultData& r) -> const ResultData* {
        if (const ResultData* cmp = findComparisonMatch(r)) {
            return cmp;
        }
        if (m_comparisonResults.empty() && r.baselineConfigIndex >= 0 && !r.isUnsupported) {
            std::string rScene = extractSceneName(r.benchmarkName);
            for (const auto& cand : m_allResults) {
                if (cand.deviceIndex == r.deviceIndex &&
                    cand.backendName == r.backendName &&
                    cand.subcategory == r.subcategory &&
                    static_cast<int32_t>(cand.configIndex) == r.baselineConfigIndex &&
                    extractSceneName(cand.benchmarkName) == rScene &&
                    !cand.isUnsupported && effectiveResultTimeMs(cand) > 0.0) {
                    return &cand;
                }
            }
        }
        return nullptr;
    };

    static char s_scorecardSearch[128] = "";
    static float s_copiedMdTimer = 0.0f;
    if (s_copiedMdTimer > 0.0f) {
        s_copiedMdTimer = std::max(0.0f, s_copiedMdTimer - ImGui::GetIO().DeltaTime);
    }

    ImGui::Spacing();
    ImGui::SetNextItemWidth(std::min(s(260.0f), std::max(s(120.0f), ImGui::GetContentRegionAvail().x * 0.35f)));
    ImGui::InputTextWithHint("##ScorecardFilter", "Filter workload, domain, backend...", s_scorecardSearch, sizeof(s_scorecardSearch));
    ImGui::SameLine(0.0f, s(6.0f));
    if (s_scorecardSearch[0] != '\0') {
        if (tacticalButton("##ScorecardFilterClr", "CLR", ImVec2(s(40.0f), s(21.0f)), false, c)) {
            s_scorecardSearch[0] = '\0';
        }
        ImGui::SameLine(0.0f, s(6.0f));
    }

    const std::string searchLow = toLowerAscii(s_scorecardSearch);

    std::vector<const ResultData*> filteredRows;
    filteredRows.reserve(m_allResults.size());
    bool showDeltaColumn = !m_comparisonResults.empty();
    for (const auto& r : m_allResults) {
        if (!matchesCategoryFilter(r) || !matchesDeviceFilter(r)) continue;
        if (!searchLow.empty()) {
            const std::string hay = toLowerAscii(formatScorecardWorkloadName(r) + " " + r.subcategory + " " +
                                                 r.component + " " + r.backendName + " " + r.deviceName);
            if (hay.find(searchLow) == std::string::npos) continue;
        }
        filteredRows.push_back(&r);
        if (!showDeltaColumn && resolveRowBaseline(r) != nullptr) {
            showDeltaColumn = true;
        }
    }

    // Copy filtered Scorecard table as GitHub-flavored Markdown
    const char* copyMdLbl = (s_copiedMdTimer > 0.0f) ? "COPIED MD!" : "COPY MD";
    if (tacticalButton("##BtnCopyMd", copyMdLbl, ImVec2(s(88.0f), s(21.0f)), s_copiedMdTimer > 0.0f, c)) {
        std::ostringstream md;
        md << "| Device | Backend | Domain | Workload | Score | Window (ms) | Power / ISA |\n";
        md << "| :--- | :--- | :--- | :--- | ---: | ---: | :--- |\n";
        for (const ResultData* rp : filteredRows) {
            const ResultData& r = *rp;
            std::string scoreStr = r.isUnsupported ? "UNSUPPORTED"
                                 : (r.time_ms < 0.0 ? (r.time_ms == -3.0 ? "ABORTED" : "FAILED")
                                 : (!r.isValid ? "INVALID" : formatResultScoreString(r, false)));
            double tDisp = effectiveResultTimeMs(r);
            char tBuf[32] = "—";
            if (!r.isUnsupported && tDisp > 0.0) std::snprintf(tBuf, sizeof(tBuf), "%.3f", tDisp);
            std::string pi;
            if (r.hasPowerTelemetry && r.powerWatts > 0.0f) {
                char pb[24];
                std::snprintf(pb, sizeof(pb), "%.0f W", r.powerWatts);
                pi = pb;
            }
            if (r.hasRegisterTelemetry && r.vgprCount > 0) {
                if (!pi.empty()) pi += " / ";
                pi += std::to_string(r.vgprCount) + "V/" + std::to_string(r.sgprCount) + "S";
            }
            if (pi.empty()) pi = "—";
            md << "| " << r.deviceName << " | " << r.backendName << " | "
               << (r.subcategory.empty() ? r.component : r.subcategory) << " | "
               << formatScorecardWorkloadName(r) << " | " << scoreStr << " | "
               << tBuf << " | " << pi << " |\n";
        }
        SDL_SetClipboardText(md.str().c_str());
        s_copiedMdTimer = 2.0f;
    }
    if (ImGui::IsItemHovered()) {
        ImGui::SetTooltip("Copy the currently filtered Scorecard rows as a Markdown table.");
    }
    ImGui::Spacing();

    ImGuiTableFlags flags = ImGuiTableFlags_Borders |
                            ImGuiTableFlags_RowBg |
                            ImGuiTableFlags_ScrollY |
                            ImGuiTableFlags_Resizable |
                            ImGuiTableFlags_Sortable |
                            ImGuiTableFlags_SizingStretchProp;

    const char* tableId = showDeltaColumn ? "ResultsScorecardTableWithBase" : "ResultsScorecardTableNoBase";
    const int numCols = showDeltaColumn ? 7 : 6;
    if (ImGui::BeginTable(tableId, numCols, flags, ImVec2(0.0f, 0.0f))) {
        ImGui::TableSetupScrollFreeze(0, 1);
        if (showDeltaColumn) {
            const char* deltaColTitle = m_comparisonResults.empty() ? "Speedup" : "vs Baseline";
            ImGui::TableSetupColumn("Device / API", ImGuiTableColumnFlags_WidthStretch, 0.17f);
            ImGui::TableSetupColumn("Domain", ImGuiTableColumnFlags_WidthStretch, 0.12f);
            ImGui::TableSetupColumn("Workload", ImGuiTableColumnFlags_WidthStretch, 0.25f);
            ImGui::TableSetupColumn("Throughput / Score", ImGuiTableColumnFlags_WidthStretch, 0.13f);
            ImGui::TableSetupColumn("Window Time", ImGuiTableColumnFlags_WidthStretch, 0.09f);
            ImGui::TableSetupColumn(deltaColTitle, ImGuiTableColumnFlags_WidthStretch, 0.13f);
            ImGui::TableSetupColumn("Power | ISA", ImGuiTableColumnFlags_WidthStretch, 0.11f);
        } else {
            ImGui::TableSetupColumn("Device / API", ImGuiTableColumnFlags_WidthStretch, 0.17f);
            ImGui::TableSetupColumn("Domain", ImGuiTableColumnFlags_WidthStretch, 0.13f);
            ImGui::TableSetupColumn("Workload", ImGuiTableColumnFlags_WidthStretch, 0.32f);
            ImGui::TableSetupColumn("Throughput / Score", ImGuiTableColumnFlags_WidthStretch, 0.15f);
            ImGui::TableSetupColumn("Window Time", ImGuiTableColumnFlags_WidthStretch, 0.10f);
            ImGui::TableSetupColumn("Power | ISA", ImGuiTableColumnFlags_WidthStretch, 0.13f);
        }
        ImGui::TableHeadersRow();

        if (ImGuiTableSortSpecs* sortSpecs = ImGui::TableGetSortSpecs()) {
            if (sortSpecs->SpecsCount > 0) {
                const auto& spec = sortSpecs->Specs[0];
                const bool asc = (spec.SortDirection == ImGuiSortDirection_Ascending);
                const int powerCol = showDeltaColumn ? 6 : 5;
                std::stable_sort(filteredRows.begin(), filteredRows.end(), [&](const ResultData* a, const ResultData* b) {
                    int cmp = 0;
                    switch (spec.ColumnIndex) {
                    case 0:
                        cmp = (a->deviceName + a->backendName).compare(b->deviceName + b->backendName);
                        break;
                    case 1:
                        cmp = a->subcategory.compare(b->subcategory);
                        break;
                    case 2:
                        cmp = formatScorecardWorkloadName(*a).compare(formatScorecardWorkloadName(*b));
                        break;
                    case 3: {
                        double va = (!a->isUnsupported && a->isValid) ? computeThroughputOrInvLatency(*a) : -1.0;
                        double vb = (!b->isUnsupported && b->isValid) ? computeThroughputOrInvLatency(*b) : -1.0;
                        cmp = (va < vb) ? -1 : ((va > vb) ? 1 : 0);
                        break;
                    }
                    case 4: {
                        double ta = (!a->isUnsupported) ? effectiveResultTimeMs(*a) : -1.0;
                        double tb = (!b->isUnsupported) ? effectiveResultTimeMs(*b) : -1.0;
                        cmp = (ta < tb) ? -1 : ((ta > tb) ? 1 : 0);
                        break;
                    }
                    case 5:
                        if (showDeltaColumn) {
                            const ResultData* ba = resolveRowBaseline(*a);
                            const ResultData* bb = resolveRowBaseline(*b);
                            double ra = (ba && !a->isUnsupported && computeThroughputOrInvLatency(*ba) > 0.0)
                                ? (computeThroughputOrInvLatency(*a) / computeThroughputOrInvLatency(*ba)) : -1.0;
                            double rb = (bb && !b->isUnsupported && computeThroughputOrInvLatency(*bb) > 0.0)
                                ? (computeThroughputOrInvLatency(*b) / computeThroughputOrInvLatency(*bb)) : -1.0;
                            cmp = (ra < rb) ? -1 : ((ra > rb) ? 1 : 0);
                            break;
                        }
                        [[fallthrough]];
                    default:
                        if (spec.ColumnIndex == powerCol) {
                            float pa = a->hasPowerTelemetry ? a->powerWatts : -1.0f;
                            float pb = b->hasPowerTelemetry ? b->powerWatts : -1.0f;
                            cmp = (pa < pb) ? -1 : ((pa > pb) ? 1 : 0);
                        }
                        break;
                    }
                    return asc ? (cmp < 0) : (cmp > 0);
                });
            }
        }

        int rowId = 0;
        for (const ResultData* rPtr : filteredRows) {
            const ResultData& r = *rPtr;

            ImGui::PushID(rowId++);
            ImGui::TableNextRow();

            // Col 0: Device / API
            ImGui::TableSetColumnIndex(0);
            std::string devBadge = isHostSystemResult(r)
                ? "[CPU] " + r.deviceName
                : ("[GPU " + std::to_string(r.deviceIndex) + " | " + r.backendName + "] " + r.deviceName);
            ImGui::TextColored(c.textSecondary, "%s", fitTextToPixelWidth(devBadge, ImGui::GetContentRegionAvail().x).c_str());

            // Col 1: Domain / Subcategory
            ImGui::TableSetColumnIndex(1);
            ImGui::TextColored(c.textMuted, "%s", fitTextToPixelWidth(r.subcategory.empty() ? r.component : r.subcategory,
                                                                      ImGui::GetContentRegionAvail().x).c_str());

            // Col 2: Workload Name + Honest Badges
            ImGui::TableSetColumnIndex(2);
            const std::string displayWorkload = formatScorecardWorkloadName(r);
            ImGui::TextColored(c.textPrimary, "%s", displayWorkload.c_str());
            if (r.isEmulated && displayWorkload.find("Emulated") == std::string::npos) {
                ImGui::SameLine();
                ImGui::TextColored(c.warnColor, "(Emulated)");
            }
            if (!r.isUnsupported && !r.isValid) {
                ImGui::SameLine();
                ImGui::TextColored(c.errColor, "[INVALID]");
            }

            if (ImGui::IsItemHovered()) {
                ImGui::BeginTooltip();
                pushBoldFont();
                ImGui::TextColored(c.phosphorHi, "%s", displayWorkload.c_str());
                popBoldFont();
                ImGui::TextColored(c.textMuted, "Backend: %s  |  Device: %s", r.backendName.c_str(), r.deviceName.c_str());
                ImGui::Separator();
                if (r.isUnsupported) {
                    ImGui::TextColored(c.errColor, "UNSUPPORTED (%s)",
                                       r.supportCategory.empty() ? "capability" : r.supportCategory.c_str());
                    if (!r.supportNote.empty()) {
                        ImGui::TextWrapped("%s", r.supportNote.c_str());
                    }
                } else {
                    const SampleSpreadStats spread = computePerInvStats(r);
                    if (spread.valid) {
                        ImGui::Text("Per-Dispatch (%zu): min %.3f ms | med %.3f ms | p95 %.3f ms (CV %.1f%%)",
                                    r.sample_durations_ms.size(), spread.minMs, spread.medMs, spread.p95Ms, spread.cvPct);
                    } else if (r.sample_count > 0) {
                        ImGui::Text("Window (%u samples): min %.3f ms | med %.3f ms | p95 %.3f ms",
                                    r.sample_count, r.min_time_ms, r.median_time_ms, r.p95_time_ms);
                    }
                    if (r.operationalIntensity > 0.0) {
                        ImGui::Text("Operational Intensity: %.2f OP/Byte", r.operationalIntensity);
                    }
                    if (r.hasRegisterTelemetry) {
                        ImGui::Text("ISA Resources: %u VGPR | %u SGPR | %u B LDS | %u max waves/SIMD",
                                    r.vgprCount, r.sgprCount, r.ldsSizeBytes, r.maxWavesPerSimd);
                    }
                    if (r.hasPowerTelemetry && r.powerWatts > 0.0f) {
                        if (r.joulesPerUnit > 0.0 && r.unitPerWatt > 0.0) {
                            ImGui::Text("Power: %.1f W  |  Energy: %.3f J  |  Eff: %.2f %s (%.3f %s)",
                                        r.powerWatts, r.energyJoules,
                                        r.unitPerWatt, perfPerWattUnitFor(r.efficiencyUnit),
                                        r.joulesPerUnit, r.efficiencyUnit.c_str());
                        } else {
                            ImGui::Text("Power: %.1f W  |  Energy: %.3f J",
                                        r.powerWatts, r.energyJoules);
                        }
                    }
                    if (!r.supportNote.empty()) {
                        ImGui::TextColored(c.warnColor, "Note: %s", r.supportNote.c_str());
                    }
                }
                if (r.benchmarkName.rfind("RayScheduling", 0) == 0) {
                    ImGui::Separator();
                    ImGui::TextColored(c.textMuted, "Right-click row to inspect scene in F3 RT Parity Viewport");
                }
                ImGui::EndTooltip();
            }

            if (r.benchmarkName.rfind("RayScheduling", 0) == 0 &&
                ImGui::IsItemClicked(ImGuiMouseButton_Right)) {
                std::string sc = extractSceneName(r.benchmarkName);
                if (sc.find("Showroom") != std::string::npos) m_rtSceneIndex = 0;
                else if (sc.find("Indoor") != std::string::npos || sc.find("Atrium") != std::string::npos) m_rtSceneIndex = 1;
                else if (sc.find("Forest") != std::string::npos) m_rtSceneIndex = 2;
                else if (sc.find("Outdoor") != std::string::npos || sc.find("Landscape") != std::string::npos) m_rtSceneIndex = 3;
                m_switchToRtViewport = true;
            }

            // Col 3: Score
            ImGui::TableSetColumnIndex(3);
            pushMonoFont();
            if (r.isUnsupported) {
                ImGui::TextColored(c.textMuted, "UNSUPPORTED");
            } else if (!r.isValid) {
                ImGui::TextColored(c.errColor, "INVALID");
            } else {
                ImGui::TextColored(c.textPrimary, "%s",
                                   formatResultScoreString(r, false).c_str());
            }
            popMonoFont();

            // Col 4: Median Time
            ImGui::TableSetColumnIndex(4);
            pushMonoFont();
            double tDisp = (r.median_time_ms > 0.0) ? r.median_time_ms : r.time_ms;
            if (!r.isUnsupported && tDisp > 0.0) {
                ImGui::TextColored(c.textSecondary, "%.3f ms", tDisp);
            } else {
                ImGui::TextColored(c.textMuted, "—");
            }
            popMonoFont();

            int powerColIdx = 5;
            if (showDeltaColumn) {
                // Col 5: Speedup / Comparison Delta
                ImGui::TableSetColumnIndex(5);
                pushMonoFont();
                const ResultData* basePtr = resolveRowBaseline(r);
                if (basePtr && !r.isUnsupported && effectiveResultTimeMs(r) > 0.0) {
                    double curRate = computeThroughputOrInvLatency(r);
                    double baseRate = computeThroughputOrInvLatency(*basePtr);
                    if (curRate > 0.0 && baseRate > 0.0) {
                        double ratio = curRate / baseRate;
                        double pct = (ratio - 1.0) * 100.0;
                        ImVec4 dCol = (ratio >= 1.01)
                            ? c.okColor
                            : ((ratio <= 0.99) ? c.errColor : c.textSecondary);
                        ImGui::TextColored(dCol, "%.2fx (%+.1f%%)", ratio, pct);
                    } else {
                        ImGui::TextColored(c.textMuted, "—");
                    }
                } else {
                    ImGui::TextColored(c.textMuted, "—");
                }
                popMonoFont();
                powerColIdx = 6;
            }

            // Power | ISA
            ImGui::TableSetColumnIndex(powerColIdx);
            pushMonoFont();
            const bool showPwr = (r.hasPowerTelemetry && r.powerWatts > 0.0f);
            const bool showIsa = (r.hasRegisterTelemetry && r.vgprCount > 0);
            if (showPwr && showIsa) {
                ImGui::TextColored(c.warnColor, "%.0fW", r.powerWatts);
                ImGui::SameLine(0.0f, s(3.0f));
                ImGui::TextColored(c.textMuted, "|");
                ImGui::SameLine(0.0f, s(3.0f));
                ImGui::TextColored(c.textSecondary, "%uV/%uS", r.vgprCount, r.sgprCount);
            } else if (showPwr) {
                ImGui::TextColored(c.warnColor, "%.0f W", r.powerWatts);
            } else if (showIsa) {
                ImGui::TextColored(c.textSecondary, "%uV/%uS", r.vgprCount, r.sgprCount);
            } else {
                ImGui::TextColored(c.textMuted, "—");
            }
            popMonoFont();

            ImGui::PopID();
        }

        ImGui::EndTable();
    }
}

} // namespace gpubench::gui
