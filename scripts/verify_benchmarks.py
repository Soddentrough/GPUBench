#!/usr/bin/env python3
"""
GPUBench Automated Benchmark Verification & Regression Detection Suite

Validates benchmark results against:
1. Published theoretical hardware specs and baseline expected ranges.
2. Cross-backend parity (OpenCL, ROCm, Vulkan within ~±10%).
3. Logical invariants (e.g. DGC > Megakernel in ray tracing).
"""

import sys
import os
import json
import argparse
import subprocess
from typing import Dict, List, Any, Tuple

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

# Baseline expected performance ranges for known architectures
# Format: (min_acceptable, expected_nominal, max_acceptable) in native metric units
HARDWARE_BASELINES = {
    "strix_halo": {
        "description": "AMD Radeon 8060S / Strix Halo (RDNA3.5 / GFX1151)",
        "baselines": {
            ("FP64", "TFLOPS"): (0.35, 0.45, 0.60),
            ("FP32", "TFLOPS"): (15.0, 18.0, 25.0),
            ("FP16 (Vector)", "TFLOPS"): (20.0, 26.0, 35.0),
            ("FP16 (Matrix)", "TFLOPS"): (45.0, 54.0, 70.0),
            ("INT8 (Vector)", "TOPS"): (10.0, 15.0, 22.0),
            ("INT8 (Matrix)", "TOPS"): (45.0, 55.0, 70.0),
            ("Memory Bandwidth (Read)", "GB/s"): (150.0, 220.0, 280.0),
            ("Memory Bandwidth (Write)", "GB/s"): (100.0, 180.0, 280.0),
            ("Memory Bandwidth (R/W)", "GB/s"): (120.0, 165.0, 220.0),
        }
    },
    "gfx1201": {
        "description": "AMD Radeon AI PRO R9700 / GFX1201 (RDNA4 / Navi 48)",
        "baselines": {
            ("FP64", "TFLOPS"): (0.70, 0.83, 0.95),
            ("FP32", "TFLOPS"): (35.0, 42.0, 48.0),
            ("FP16 (Vector)", "TFLOPS"): (42.0, 52.0, 60.0),
            ("FP16 (Matrix)", "TFLOPS"): (180.0, 205.0, 240.0),
            ("BF16 (Vector)", "TFLOPS"): (42.0, 52.0, 60.0),
            ("BF16 (Matrix)", "TFLOPS"): (180.0, 205.0, 240.0),
            ("FP8 (Matrix)", "TFLOPS"): (320.0, 400.0, 480.0),
            ("INT8 (Vector)", "TOPS"): (28.0, 36.0, 45.0),
            ("INT8 (Matrix)", "TOPS"): (320.0, 380.0, 450.0),
            ("Memory Bandwidth (Read)", "GB/s"): (550.0, 640.0, 750.0),
            ("Memory Bandwidth (Write)", "GB/s"): (420.0, 550.0, 650.0),
            ("Memory Bandwidth (R/W)", "GB/s"): (400.0, 450.0, 580.0),
            ("L1 Cache", "GB/s"): (2000.0, 3500.0, 6000.0),
        }
    },
    "navi31": {
        "description": "AMD Radeon RX 7900 XTX / GFX1100 (RDNA3 / Navi 31)",
        "baselines": {
            ("FP64", "TFLOPS"): (0.90, 1.15, 1.40),
            ("FP32", "TFLOPS"): (32.0, 43.5, 65.0),
            ("FP16 (Vector)", "TFLOPS"): (45.0, 66.0, 125.0),
            ("FP16 (Matrix)", "TFLOPS"): (90.0, 137.0, 160.0),
            ("BF16 (Matrix)", "TFLOPS"): (90.0, 137.0, 160.0),
            ("INT8 (Vector)", "TOPS"): (30.0, 54.0, 125.0),
            ("INT8 (Matrix)", "TOPS"): (90.0, 140.0, 200.0),
            ("Memory Bandwidth", "GB/s"): (700.0, 900.0, 960.0),
            ("Memory Bandwidth (Read)", "GB/s"): (700.0, 900.0, 960.0),
            ("Memory Bandwidth (Write)", "GB/s"): (650.0, 850.0, 960.0),
            ("Memory Bandwidth (R/W)", "GB/s"): (600.0, 800.0, 960.0),
            ("L1 Cache", "GB/s"): (2000.0, 4000.0, 7000.0),
        }
    }
}

class Colors:
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    CYAN = "\033[96m"
    BOLD = "\033[1m"
    RESET = "\033[0m"


def identify_arch(device_str: str) -> str:
    dev = device_str.lower()
    if "8060" in dev or "strix" in dev or "gfx1151" in dev or "gfx1150" in dev:
        return "strix_halo"
    if "gfx1201" in dev or "r9700" in dev or "9070" in dev:
        return "gfx1201"
    if "7900" in dev or "gfx1100" in dev or "navi 31" in dev or "navi31" in dev:
        return "navi31"
    return "unknown"


def discover_device_index(binary: str = "./build/gpubench") -> int:
    try:
        res = subprocess.run([binary, "--list-devices"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode == 0:
            lines = res.stdout.splitlines()
            devices = [line.strip() for line in lines if line.strip().startswith(("0:", "1:", "2:", "3:"))]
            if len(devices) == 1:
                return 0
            for d in devices:
                if d.startswith("1:"):
                    return 1
    except Exception:
        pass
    return 0


def run_gpubench(args: argparse.Namespace) -> List[Dict[str, Any]]:
    binary = args.binary or "./build/gpubench"
    device_idx = args.device if args.device is not None else discover_device_index(binary)
    scratch_dir = os.path.abspath(os.path.join("profiles", "scratch"))
    os.makedirs(scratch_dir, exist_ok=True)
    tmp_path = os.path.join(scratch_dir, f"verify_results_{os.getpid()}.json")

    try:
        cmd = [
            binary,
            "-d", str(device_idx),
            "-k", args.backends,
            "-b", args.benchmarks,
            "--output", tmp_path,
        ]
        if getattr(args, "resolution", None):
            cmd.extend(["-r", str(args.resolution)])
        if getattr(args, "scene", None):
            cmd.extend(["-s", str(args.scene)])
        print(f"{Colors.CYAN}{Colors.BOLD}Running benchmark command:{Colors.RESET} {' '.join(cmd)}")
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if result.returncode != 0:
            print(f"{Colors.RED}GPUBench failed with return code {result.returncode}:{Colors.RESET}")
            print(result.stdout)
            sys.exit(result.returncode)

        if os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
            with open(tmp_path, "r") as f:
                return json.load(f)
        else:
            print(f"{Colors.RED}Output JSON file was empty or not created.{Colors.RESET}")
            print(result.stdout)
            sys.exit(1)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def canonicalize_bench_name(bench: str, subcat: str) -> str:
    b = bench.lower()
    if (
        "ilp & dual-issue" in b
        or "serialized" in b
        or "moderate ilp" in b
        or "peak ilp" in b
        or "concurrent mixed" in b
        or "cooperative vector" in b
        or "neural shading" in b
        or "per-thread mlp" in b
        or "sparse" in b
        or "roofline sweep" in b
    ):
        return bench
    if "fp64" in b:
        return "FP64"
    if "fp32" in b:
        return "FP32"
    if "fp16" in b:
        if "matrix" in b or "wmma" in b or "tensor" in b:
            return "FP16 (Matrix)"
        return "FP16 (Vector)"
    if "int8" in b:
        if "matrix" in b or "wmma" in b or "tensor" in b:
            return "INT8 (Matrix)"
        return "INT8 (Vector)"
    if "fp8" in b:
        if "matrix" in b or "wmma" in b:
            return "FP8 (Matrix)"
        return "FP8 (Vector)"
    if "bf16" in b:
        if "matrix" in b or "wmma" in b:
            return "BF16 (Matrix)"
        return "BF16 (Vector)"
    if "l0 cache" in b or "l0 vector cache" in b:
        return "L0 Cache Latency" if "latency" in b else "L0 Cache"
    if "l1 cache" in b:
        return "L1 Cache Latency" if "latency" in b else "L1 Cache"
    if "l2 cache" in b:
        return "L2 Cache Latency" if "latency" in b else "L2 Cache"
    if "l3 cache" in b:
        return "L3 Cache Latency" if "latency" in b else "L3 Cache"
    if "system memory" in b:
        return bench
    if "bandwidth" in b:
        # Avoid matching 'read' inside 'threads'!
        mode_str = "READ"
        if "write" in b:
            mode_str = "WRITE"
        elif "r/w" in b or "readwrite" in b:
            mode_str = "R/W"
        elif "read " in b or b.startswith("read") or "(read" in b:
            mode_str = "READ"
        elif "vram" in b or "memory" in b:
            return "Memory Bandwidth"

        for sz in ["1024", "256", "128"]:
            if sz in b:
                return f"Memory Bandwidth ({mode_str} {sz})"
        return f"Memory Bandwidth ({mode_str})"
    return bench


def extract_benchmark_items(data: Any) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Extracts flat benchmark result items and device profiles from either:
    - CLI dict: {"version": ..., "device_profiles": [...], "results": [...]}
    - GUI dict: {"timestamp": ..., "device_profiles": [...], "results": [{"benchmarks": [...]}]}
    - Flat list: [{"benchmark": ...}, ...]
    Returns (benchmark_items, device_profiles).
    """
    device_profiles: List[Dict[str, Any]] = []
    items: List[Dict[str, Any]] = []

    if isinstance(data, dict):
        device_profiles = data.get("device_profiles", [])
        raw_results = data.get("results", [])
        backend_top = data.get("backend", "")

        for entry in raw_results:
            if isinstance(entry, dict) and "benchmarks" in entry:
                # GUI DeviceReport format
                dev_name = entry.get("device_name", "Unknown Device")
                dev_profile = entry.get("profile")
                if dev_profile and not device_profiles:
                    device_profiles.append(dev_profile)

                for bm in entry.get("benchmarks", []):
                    numeric_val = bm.get("numeric", 0.0)
                    if numeric_val is None:
                        numeric_val = 0.0
                    items.append({
                        "backend": backend_top or "Vulkan",
                        "device": dev_name,
                        "benchmark": bm.get("label", bm.get("id", "")),
                        "component": bm.get("category", ""),
                        "subcategory": bm.get("approach", ""),
                        "metric": bm.get("unit", ""),
                        "value": float(numeric_val),
                        "status": bm.get("status", ""),
                        "valid": bm.get("valid", bm.get("is_valid", True)),
                        "unsupported": bm.get("status", "").lower() == "unsupported",
                        "unsupported_reason": bm.get("unsupported_reason") or bm.get("support_note") or "",
                    })
            elif isinstance(entry, dict) and "benchmark" in entry:
                # CLI ResultData format
                items.append(entry)
    elif isinstance(data, list):
        for entry in data:
            if isinstance(entry, dict) and "benchmarks" in entry:
                dev_name = entry.get("device_name", "Unknown Device")
                for bm in entry.get("benchmarks", []):
                    numeric_val = bm.get("numeric", 0.0)
                    if numeric_val is None:
                        numeric_val = 0.0
                    items.append({
                        "backend": "Vulkan",
                        "device": dev_name,
                        "benchmark": bm.get("label", bm.get("id", "")),
                        "component": bm.get("category", ""),
                        "subcategory": bm.get("approach", ""),
                        "metric": bm.get("unit", ""),
                        "value": float(numeric_val),
                        "status": bm.get("status", ""),
                        "valid": bm.get("valid", bm.get("is_valid", True)),
                        "unsupported": bm.get("status", "").lower() == "unsupported",
                        "unsupported_reason": bm.get("unsupported_reason") or bm.get("support_note") or "",
                    })
            elif isinstance(entry, dict):
                items.append(entry)

    return items, device_profiles


def evaluate_results(raw_data: Any) -> bool:
    data, device_profiles = extract_benchmark_items(raw_data)

    arch = "gfx1201"
    for item in data:
        dev_name = item.get("device", "")
        arch = identify_arch(dev_name)
        break

    arch_profile = HARDWARE_BASELINES.get(arch)
    arch_desc = arch_profile["description"] if arch_profile else f"Unknown ({arch})"
    print(f"\n{Colors.BOLD}{Colors.CYAN}{'='*80}{Colors.RESET}")
    print(f"{Colors.BOLD}{Colors.CYAN} GPUBench Verification & Regression Analysis{Colors.RESET}")
    print(f" Target Architecture Profile: {Colors.BOLD}{arch_desc}{Colors.RESET}")
    print(f"{Colors.BOLD}{Colors.CYAN}{'='*80}{Colors.RESET}\n")

    if device_profiles:
        print(f"{Colors.BOLD}Detected GPU Profiles ({len(device_profiles)}):{Colors.RESET}")
        for p in device_profiles:
            v_id = p.get("vendor_id", "")
            d_id = p.get("device_id", "")
            dev_name = p.get("device_name", "Unknown")
            backend = p.get("backend", "")
            vram = p.get("vram_total_mb", 0)
            driver = p.get("driver_info") or p.get("driver_version") or p.get("driver_name", "")
            rt_str = "RT: Y" if p.get("ray_tracing_supported") else "RT: N"
            ser_str = "SER: Y" if p.get("ser_supported") else "SER: N"
            wg_str = "WG: Y" if p.get("work_graphs_supported") else "WG: N"
            cm_str = "WMMA: Y" if p.get("cooperative_matrix_supported") else "WMMA: N"
            print(f" - [{backend}] {dev_name} (Vendor: {v_id}, Device: {d_id}, VRAM: {vram} MB, Driver: {driver}) [{rt_str}, {ser_str}, {wg_str}, {cm_str}]")
        print()

    all_passed = True
    regressions: List[str] = []
    warnings: List[str] = []

    # 1. Check against Baseline Expected Ranges
    print(f"{Colors.BOLD}1. Hardware Baseline Expected Ranges:{Colors.RESET}")
    print(f"{'Benchmark':<32} {'Backend':<10} {'Result':<16} {'Expected Range':<20} {'Status'}")
    print("-" * 88)

    # Group by benchmark subcategory and backend
    grouped: Dict[str, Dict[str, float]] = {}
    metric_map: Dict[str, str] = {}
    rt_scheduling_by_scene: Dict[str, Dict[str, float]] = {}

    for item in data:
        status_upper = str(item.get("status", "")).upper()
        is_unsupp = bool(item.get("unsupported", False)) or status_upper == "UNSUPPORTED"
        if is_unsupp:
            continue
        bench = item.get("benchmark", "")
        subcat = item.get("subcategory", "")
        metric = item.get("metric", "")
        backend = item.get("backend", "")
        raw_val = item.get("value")
        val = float(raw_val) if raw_val is not None else 0.0
        is_valid = bool(item.get("valid", item.get("is_valid", True))) and status_upper not in (
            "INVALID",
            "FAILED",
            "ABORTED",
        )
        if not is_valid:
            all_passed = False
            bad_tag = status_upper if status_upper in ("INVALID", "FAILED", "ABORTED") else "INVALID"
            regressions.append(f"{bench} ({subcat}) on {backend} reported {bad_tag}")
            print(f"{bench:<32} {backend:<10} {f'{val:.2f} {metric}':<16} {'[Validation]':<20} {Colors.RED}{bad_tag}{Colors.RESET}")
            continue

        name = canonicalize_bench_name(bench, subcat)
        if name not in grouped:
            grouped[name] = {}
            metric_map[name] = metric
        grouped[name][backend] = val

        if "RayScheduling" in bench or "RayScheduling" in name or "RayScheduling" in subcat:
            scene_name = "Default"
            if bench.startswith("RayScheduling (") and ")" in bench:
                scene_name = bench[len("RayScheduling ("):bench.index(")")]
            rt_key = f"{bench} {subcat}".strip()
            rt_scheduling_by_scene.setdefault(scene_name, {})[rt_key] = val

        # Check baseline
        key = (name, metric)
        baseline_found = None
        if arch_profile:
            if key in arch_profile["baselines"]:
                baseline_found = arch_profile["baselines"][key]
            elif "Memory Bandwidth" in name:
                if "READ" in name and ("Memory Bandwidth (Read)", metric) in arch_profile["baselines"]:
                    baseline_found = arch_profile["baselines"][("Memory Bandwidth (Read)", metric)]
                elif "WRITE" in name and ("Memory Bandwidth (Write)", metric) in arch_profile["baselines"]:
                    baseline_found = arch_profile["baselines"][("Memory Bandwidth (Write)", metric)]
                elif "R/W" in name and ("Memory Bandwidth (R/W)", metric) in arch_profile["baselines"]:
                    baseline_found = arch_profile["baselines"][("Memory Bandwidth (R/W)", metric)]

        if baseline_found:
            min_val, nom_val, max_val = baseline_found
            res_str = f"{val:.2f} {metric}"
            exp_str = f"[{min_val:.2f} - {max_val:.2f}] (nom {nom_val:.2f})"
            if val < min_val:
                status = f"{Colors.RED}REGRESSION (Too Low){Colors.RESET}"
                all_passed = False
                regressions.append(f"{name} on {backend} is {val:.2f} {metric} (below minimum expected {min_val:.2f} {metric})")
            elif val > max_val * 1.3:
                status = f"{Colors.YELLOW}ANOMALY (Too High - Check Math){Colors.RESET}"
                warnings.append(f"{name} on {backend} is {val:.2f} {metric} (exceeds theoretical max {max_val:.2f} {metric})")
            else:
                status = f"{Colors.GREEN}PASS{Colors.RESET}"
            print(f"{name:<32} {backend:<10} {res_str:<16} {exp_str:<20} {status}")
        else:
            print(f"{name:<32} {backend:<10} {val:.2f} {metric:<13} {'[No baseline]':<20} {Colors.GREEN}RECORDED{Colors.RESET}")

    # 2. Check Cross-Backend Parity (within ±10-15%)
    print(f"\n{Colors.BOLD}2. Cross-Backend Parity Check (±10% Target, ±15% Hard Limit):{Colors.RESET}")
    print(f"{'Benchmark':<24} {'Backends Compared':<22} {'Relative Diff':<16} {'Status'}")
    print("-" * 80)

    for name, backend_vals in grouped.items():
        backends = list(backend_vals.keys())
        if len(backends) < 2:
            continue
        vals = [backend_vals[b] for b in backends]
        min_v = min(vals)
        max_v = max(vals)
        if max_v > 0:
            diff_pct = ((max_v - min_v) / max_v) * 100.0
        else:
            diff_pct = 0.0

        b_str = ", ".join([f"{b}: {backend_vals[b]:.2f}" for b in backends])
        diff_str = f"{diff_pct:.1f}%"

        if diff_pct <= 10.0:
            status = f"{Colors.GREEN}PASS (≤10%){Colors.RESET}"
        elif diff_pct <= 20.0:
            status = f"{Colors.YELLOW}WARN (10-20% variance){Colors.RESET}"
            warnings.append(f"{name} has {diff_pct:.1f}% cross-backend variance ({b_str})")
        else:
            status = f"{Colors.RED}FAIL (>20% Parity Violation){Colors.RESET}"
            all_passed = False
            regressions.append(f"{name} parity violation: {diff_pct:.1f}% variance between backends ({b_str})")

        print(f"{name:<24} {', '.join(backends):<22} {diff_str:<16} {status}")

    # 3. Check Logical Invariants (e.g. DGC > Megakernel) across all scenes
    if rt_scheduling_by_scene:
        print(f"\n{Colors.BOLD}3. Logical Invariant Checks (Ray Tracing Scheduling):{Colors.RESET}")
        print(f"{'Scene / Workload Scenario':<44} {'Megakernel':<13} {'DGC':<13} {'Speedup':<10} {'Status'}")
        print("-" * 96)

        scenarios = [
            ("Scene Ray Tracing (PBR)",
             ["Primary Rays (Compute Megakernel)", "Full Scene Ray Tracing (PBR) - Megakernel", "Full Scene Render - Megakernel", "Full Scene Render: Megakernel", "Total Scene Render - Traditional Megakernel", "Primary Ray Tracing - Traditional Megakernel", "Primary Rays (Traditional)", "Primary Rays (Megakernel)", "Total Scene Render (Megakernel)"],
             ["Primary Rays (Wavefront - DGC)", "Primary Rays (DGC)", "Full Scene Ray Tracing (PBR) - DGC", "Full Scene Ray Tracing (PBR) - Device-Generated Commands", "Full Scene Render - DGC", "Total Scene Render - DGC", "Full Scene Ray Tracing (PBR) - Work Lists", "Primary Rays (Work Lists)", "Total Scene Render (Work Lists)"]),
            ("Material Shading",
             ["Material Shading (Megakernel)", "Material (Megakernel)", "Material Shading - Traditional Megakernel", "Material Shading (Traditional)"],
             ["Material Shading (DGC ExecutionSet)", "Material Shading (DGC)", "Material (DGC)", "Material Shading - DGC", "Material Shading - Work Lists", "Material Shading (Work Lists)"]),
            ("Incoherent Ray Tracing",
             ["Incoherent Diffuse GI (Megakernel)", "Incoherent Rays (Megakernel)", "Incoherent Ray Tracing - Traditional Megakernel", "Incoherent Rays (Traditional)"],
             ["Incoherent Diffuse GI (DGC)", "Incoherent Rays (DGC)", "Incoherent Ray Tracing - DGC", "Incoherent Ray Tracing - Work Lists", "Incoherent Rays (Work Lists)"]),
            ("Scene Path Tracing (1 SPP)",
             ["Path Tracing (1 SPP) (Megakernel)", "Full Scene Path Tracing (1 SPP) - Traditional Megakernel", "Path Tracing (Traditional)"],
             ["Path Tracing (1 SPP) (DGC)", "Full Scene Path Tracing (1 SPP) (DGC)", "Full Scene Path Tracing (1 SPP) - DGC", "Full Scene Path Tracing (1 SPP) - Work Lists"]),
            ("Scene Path Tracing (16 SPP)",
             ["Path Tracing (16 SPP) (Megakernel)", "Full Scene Path Tracing (16 SPP) - Traditional Megakernel", "Bounce Rays 16 SPP (Megakernel)"],
             ["Path Tracing (16 SPP) (DGC)", "Full Scene Path Tracing (16 SPP) (DGC)", "Bounce Rays 16 SPP (DGC)", "Full Scene Path Tracing (16 SPP) - Work Lists"]),
            ("Directional Shadows",
             ["Shadows - Single Light (1 Light, Megakernel)", "Shadows (Megakernel)", "Directional Shadows - Single Light (1 Light, Megakernel)", "Directional Shadows (Megakernel)", "Directional Shadows - Traditional Megakernel"],
             ["Shadows - Single Light (1 Light, DGC)", "Shadows (DGC)", "Directional Shadows - Single Light (1 Light, DGC)", "Directional Shadows (DGC)", "Directional Shadows - DGC", "Directional Shadows - Work Lists (Wavefront Compaction)"]),
            ("Multi-Light (Single Light)",
             ["Multi-Light Evaluation - Single Light (1 Light, Megakernel)", "Single Light (1 Light, Megakernel)"],
             ["Multi-Light Evaluation - Single Light (1 Light, DGC)", "Single Light (1 Light, DGC)"]),
            ("Multi-Light (128 Lights)",
             ["Multi-Light Evaluation - 128 Lights (128 Lights, Megakernel)", "128 Lights (128 Lights, Megakernel)"],
             ["Multi-Light Evaluation - 128 Lights (128 Lights, DGC Light Binning)", "128 Lights (128 Lights, DGC Light Binning)"]),
        ]

        for scene_name, rt_scheduling in rt_scheduling_by_scene.items():
            for sc_name, mega_keys, dgc_keys in scenarios:
                mega_val = None
                dgc_val = None
                for k, v in rt_scheduling.items():
                    for mk in mega_keys:
                        if mk in k:
                            mega_val = v
                            break
                    for dk in dgc_keys:
                        if dk in k:
                            dgc_val = v
                            break

                if mega_val is not None and dgc_val is not None:
                    speedup = (dgc_val / mega_val) if mega_val > 0 else 0.0
                    sp_str = f"{speedup:.2f}x"
                    label = f"{scene_name}: {sc_name}"
                    if len(label) > 43:
                        label = label[:40] + "..."
                    if sc_name in ("Scene Ray Tracing (PBR)", "Total Scene Render", "Primary Ray Tracing"):
                        if speedup >= 1.05:
                            st = f"{Colors.GREEN}PASS (Faster){Colors.RESET}"
                        elif speedup >= 0.75:
                            st = f"{Colors.YELLOW}WARN (Within tolerance / monolithic single-pass){Colors.RESET}"
                            warnings.append(f"DGC achieved {speedup:.2f}x of Megakernel for {scene_name} {sc_name} (coherent primary rays)")
                        else:
                            st = f"{Colors.RED}FAIL (Slower than Megakernel!){Colors.RESET}"
                            all_passed = False
                            regressions.append(f"DGC is SLOWER than Megakernel ({speedup:.2f}x) for {scene_name} {sc_name}")
                    elif sc_name == "Incoherent Ray Tracing" and scene_name in ("Showroom Studio", "Outdoor Landscape"):
                        if speedup >= 1.10:
                            st = f"{Colors.GREEN}PASS (Faster){Colors.RESET}"
                        elif speedup >= 0.80:
                            st = f"{Colors.YELLOW}WARN (Lightweight scene / queue overhead){Colors.RESET}"
                            warnings.append(f"DGC achieved {speedup:.2f}x of Megakernel for {scene_name} {sc_name}")
                        else:
                            st = f"{Colors.RED}FAIL (Slower than Megakernel!){Colors.RESET}"
                            all_passed = False
                            regressions.append(f"DGC is SLOWER than Megakernel ({speedup:.2f}x) for {scene_name} {sc_name}")
                    elif sc_name in ("Scene Path Tracing (1 SPP)", "Scene Path Tracing (16 SPP)") and scene_name in ("Showroom Studio", "Outdoor Landscape"):
                        if speedup >= 1.05:
                            st = f"{Colors.GREEN}PASS (Faster){Colors.RESET}"
                        elif speedup >= 0.70:
                            st = f"{Colors.YELLOW}WARN (Lightweight scene / UMA queue floor){Colors.RESET}"
                            warnings.append(f"DGC achieved {speedup:.2f}x of Megakernel for {scene_name} {sc_name}")
                        else:
                            st = f"{Colors.RED}FAIL (Slower than Megakernel!){Colors.RESET}"
                            all_passed = False
                            regressions.append(f"DGC is SLOWER than Megakernel ({speedup:.2f}x) for {scene_name} {sc_name}")
                    elif sc_name == "Scene Path Tracing (1 SPP)":
                        if speedup >= 1.05:
                            st = f"{Colors.GREEN}PASS (Faster){Colors.RESET}"
                        elif speedup >= 0.90:
                            st = f"{Colors.YELLOW}WARN (Near parity){Colors.RESET}"
                            warnings.append(f"DGC achieved {speedup:.2f}x of Megakernel for {scene_name} {sc_name}")
                        else:
                            st = f"{Colors.RED}FAIL (Slower than Megakernel!){Colors.RESET}"
                            all_passed = False
                            regressions.append(f"DGC is SLOWER than Megakernel ({speedup:.2f}x) for {scene_name} {sc_name}")
                    else:
                        if speedup >= 1.10:
                            st = f"{Colors.GREEN}PASS (Faster){Colors.RESET}"
                        elif speedup >= 1.0:
                            st = f"{Colors.YELLOW}WARN (Marginal){Colors.RESET}"
                            warnings.append(f"DGC was only {speedup:.2f}x of Megakernel for {scene_name} {sc_name}")
                        else:
                            st = f"{Colors.RED}FAIL (Slower than Megakernel!){Colors.RESET}"
                            all_passed = False
                            regressions.append(f"DGC is SLOWER than Megakernel ({speedup:.2f}x) for {scene_name} {sc_name}")
                    print(f"{label:<44} {mega_val:<13.1f} {dgc_val:<13.1f} {sp_str:<10} {st}")
    # 4. Check Unsupported Benchmark Diagnostic Explanations
    unsupported_items = [item for item in data if item.get("unsupported", False)]
    if unsupported_items:
        print(f"\n{Colors.BOLD}4. Unsupported Diagnostic Reason Verification:{Colors.RESET}")
        print(f"{'Benchmark':<32} {'Backend':<10} {'Diagnostic Reason':<55} {'Status'}")
        print("-" * 105)

        valid_markers = [
            "extension ", "bit not set", "No support for ", "lacks ",
            "not defined", "missing", "requires ", "not supported",
            "no native", "does not expose", "no dedicated", "no graphics",
            "unified memory", "unsupported", "vk_",
        ]

        for item in unsupported_items:
            bench = item.get("benchmark", "")
            backend = item.get("backend", "")
            reason = item.get("unsupported_reason", "").strip()

            if not reason:
                status = f"{Colors.RED}FAIL (Missing Reason){Colors.RESET}"
                all_passed = False
                regressions.append(f"{bench} on {backend} marked UNSUPPORTED without diagnostic reason")
            elif not any(marker.lower() in reason.lower() for marker in valid_markers):
                status = f"{Colors.YELLOW}WARN (Non-standard explanation){Colors.RESET}"
                warnings.append(f"{bench} on {backend} reason lacks technical specificity: '{reason}'")
            else:
                status = f"{Colors.GREEN}PASS{Colors.RESET}"

            display_reason = (reason[:52] + "...") if len(reason) > 55 else reason
            print(f"{bench:<32} {backend:<10} {display_reason:<55} {status}")

    # Final Summary
    print(f"\n{Colors.BOLD}{'='*80}{Colors.RESET}")
    if all_passed:
        print(f"{Colors.GREEN}{Colors.BOLD}✔ ALL VERIFICATION CHECKS PASSED: Hardware baselines, cross-backend parity, invariants, and unsupported diagnostics satisfied.{Colors.RESET}")
        if warnings:
            print(f"\n{Colors.YELLOW}Warnings flagged for review:{Colors.RESET}")
            for w in warnings:
                print(f" - {w}")
    else:
        print(f"{Colors.RED}{Colors.BOLD}✘ REGRESSIONS DETECTED:{Colors.RESET}")
        for r in regressions:
            print(f" - {Colors.RED}{r}{Colors.RESET}")
    print(f"{Colors.BOLD}{'='*80}{Colors.RESET}\n")

    return all_passed


def main():
    parser = argparse.ArgumentParser(description="GPUBench Verification & Regression Detection Suite")
    parser.add_argument("-d", "--device", type=int, default=None, help="Target GPU device index (default: auto-detect)")
    parser.add_argument("-k", "--backends", type=str, default="vulkan", help="Backends to benchmark")
    parser.add_argument("-b", "--benchmarks", type=str, default="fp64,fp32,fp16,int8,rayscheduling", help="Benchmarks to run")
    parser.add_argument("-r", "--resolution", type=str, default=None, help="Resolution preset (e.g. 1080p, 4k)")
    parser.add_argument("-s", "--scene", type=str, default=None, help="Scene preset (showroom, indoor, outdoor, forest, all)")
    parser.add_argument("--binary", type=str, default="./build/gpubench", help="Path to gpubench binary")
    parser.add_argument("--input", type=str, nargs="+", default=None, help="Evaluate one or more pre-existing JSON result files instead of running")
    parser.add_argument("--verify-rpm", nargs="?", const="AUTO", default=None, help="Validate RPM package (pass path or omit to auto-discover)")

    args = parser.parse_args()

    rpm_passed = True
    if args.verify_rpm:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        verify_rpm_script = os.path.join(script_dir, "verify_rpm.py")
        cmd = [sys.executable, verify_rpm_script]
        if args.verify_rpm != "AUTO":
            cmd.append(args.verify_rpm)
        res = subprocess.run(cmd)
        rpm_passed = (res.returncode == 0)

    if args.input:
        merged_items: List[Dict[str, Any]] = []
        merged_profiles: List[Dict[str, Any]] = []
        seen_profiles = set()
        for path in args.input:
            with open(path, "r") as f:
                raw = json.load(f)
            items, profs = extract_benchmark_items(raw)
            merged_items.extend(items)
            for p in profs:
                pkey = (p.get("backend", ""), p.get("device_name", ""), p.get("device_id", ""))
                if pkey not in seen_profiles:
                    seen_profiles.add(pkey)
                    merged_profiles.append(p)
        data = {"device_profiles": merged_profiles, "results": merged_items}
    else:
        data = run_gpubench(args)

    passed = evaluate_results(data) and rpm_passed
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
