#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__
#endif

#include "ROCmContext.h"
#include "DeviceDatabase.h"
#include <hip/hip_runtime.h>
#include <hip/hip_runtime_api.h>
#include <iostream>
#include <stdexcept>
#ifdef HAVE_HIPRTC
#include <hip/hiprtc.h>
#endif
#include "utils/ShaderCache.h"
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>

// Static members
std::unique_ptr<utils::DynamicLibrary> ROCmContext::hipLib;
std::unique_ptr<utils::DynamicLibrary> ROCmContext::hiprtcLib;
bool ROCmContext::librariesLoaded = false;

// Function pointers for HIP
typedef hipError_t (*p_hipInit)(unsigned int);
typedef hipError_t (*p_hipGetDeviceCount)(int *);
typedef hipError_t (*p_hipGetDeviceProperties)(hipDeviceProp_t *, int);
typedef hipError_t (*p_hipRuntimeGetVersion)(int *);
typedef hipError_t (*p_hipSetDevice)(int);
typedef const char *(*p_hipGetErrorString)(hipError_t);
typedef hipError_t (*p_hipMalloc)(void **, size_t);
typedef hipError_t (*p_hipMemcpy)(void *, const void *, size_t, hipMemcpyKind);
typedef hipError_t (*p_hipFree)(void *);
typedef hipError_t (*p_hipModuleLoadData)(hipModule_t *, const void *);
typedef hipError_t (*p_hipModuleLoad)(hipModule_t *, const char *);
typedef hipError_t (*p_hipModuleGetFunction)(hipFunction_t *, hipModule_t,
                                             const char *);
typedef hipError_t (*p_hipModuleLaunchKernel)(hipFunction_t, unsigned int,
                                              unsigned int, unsigned int,
                                              unsigned int, unsigned int,
                                              unsigned int, unsigned int,
                                              hipStream_t, void **, void **);
typedef hipError_t (*p_hipModuleUnload)(hipModule_t);
typedef hipError_t (*p_hipDeviceSynchronize)(void);
typedef hipError_t (*p_hipMemGetInfo)(size_t *, size_t *);
typedef hipError_t (*p_hipEventCreate)(hipEvent_t *);
typedef hipError_t (*p_hipEventDestroy)(hipEvent_t);
typedef hipError_t (*p_hipEventRecord)(hipEvent_t, hipStream_t);
typedef hipError_t (*p_hipEventSynchronize)(hipEvent_t);
typedef hipError_t (*p_hipEventElapsedTime)(float *, hipEvent_t, hipEvent_t);
typedef hipError_t (*p_hipStreamCreate)(hipStream_t *);
typedef hipError_t (*p_hipStreamDestroy)(hipStream_t);
typedef hipError_t (*p_hipStreamSynchronize)(hipStream_t);
typedef hipError_t (*p_hipStreamBeginCapture)(hipStream_t, hipStreamCaptureMode);
typedef hipError_t (*p_hipStreamEndCapture)(hipStream_t, hipGraph_t *);
typedef hipError_t (*p_hipGraphInstantiate)(hipGraphExec_t *, hipGraph_t,
                                            hipGraphNode_t *, char *, size_t);
typedef hipError_t (*p_hipGraphLaunch)(hipGraphExec_t, hipStream_t);
typedef hipError_t (*p_hipGraphExecDestroy)(hipGraphExec_t);
typedef hipError_t (*p_hipGraphDestroy)(hipGraph_t);
typedef hipError_t (*p_hipGetLastError)(void);
typedef hipError_t (*p_hipHostMalloc)(void **, size_t, unsigned int);
typedef hipError_t (*p_hipHostFree)(void *);
typedef hipError_t (*p_hipHostGetDevicePointer)(void **, void *, unsigned int);
typedef hipError_t (*p_hipMemcpyAsync)(void *, const void *, size_t,
                                       hipMemcpyKind, hipStream_t);
typedef hipError_t (*p_hipMemset)(void *, int, size_t);
typedef hipError_t (*p_hipMemsetAsync)(void *, int, size_t, hipStream_t);
typedef hipError_t (*p_hipStreamCreateWithFlags)(hipStream_t *, unsigned int);
typedef hipError_t (*p_hipStreamWaitEvent)(hipStream_t, hipEvent_t,
                                           unsigned int);
typedef hipError_t (*p_hipEventCreateWithFlags)(hipEvent_t *, unsigned int);
typedef hipError_t (*p_hipDeviceCanAccessPeer)(int *, int, int);
typedef hipError_t (*p_hipDeviceEnablePeerAccess)(int, unsigned int);
typedef hipError_t (*p_hipMemcpyPeerAsync)(void *, int, const void *, int,
                                           size_t, hipStream_t);

// Function pointers for HIPRTC
#ifdef HAVE_HIPRTC
typedef hiprtcResult (*p_hiprtcCreateProgram)(hiprtcProgram *, const char *,
                                              const char *, int, const char **,
                                              const char **);
typedef hiprtcResult (*p_hiprtcCompileProgram)(hiprtcProgram, int,
                                               const char **);
typedef hiprtcResult (*p_hiprtcGetProgramLogSize)(hiprtcProgram, size_t *);
typedef hiprtcResult (*p_hiprtcGetProgramLog)(hiprtcProgram, char *);
typedef hiprtcResult (*p_hiprtcGetCodeSize)(hiprtcProgram, size_t *);
typedef hiprtcResult (*p_hiprtcGetCode)(hiprtcProgram, char *);
typedef hiprtcResult (*p_hiprtcDestroyProgram)(hiprtcProgram *);

static p_hiprtcCreateProgram f_hiprtcCreateProgram;
static p_hiprtcCompileProgram f_hiprtcCompileProgram;
static p_hiprtcGetProgramLogSize f_hiprtcGetProgramLogSize;
static p_hiprtcGetProgramLog f_hiprtcGetProgramLog;
static p_hiprtcGetCodeSize f_hiprtcGetCodeSize;
static p_hiprtcGetCode f_hiprtcGetCode;
static p_hiprtcDestroyProgram f_hiprtcDestroyProgram;
#endif

static p_hipInit f_hipInit;
static p_hipGetDeviceCount f_hipGetDeviceCount;
static p_hipGetDeviceProperties f_hipGetDeviceProperties;
static p_hipRuntimeGetVersion f_hipRuntimeGetVersion;
static p_hipSetDevice f_hipSetDevice;
static p_hipGetErrorString f_hipGetErrorString;
static p_hipMalloc f_hipMalloc;
static p_hipMemcpy f_hipMemcpy;
static p_hipFree f_hipFree;
static p_hipModuleLoadData f_hipModuleLoadData;
static p_hipModuleLoad f_hipModuleLoad;
static p_hipModuleGetFunction f_hipModuleGetFunction;
static p_hipModuleLaunchKernel f_hipModuleLaunchKernel;
static p_hipModuleUnload f_hipModuleUnload;
static p_hipDeviceSynchronize f_hipDeviceSynchronize;
static p_hipMemGetInfo f_hipMemGetInfo;
static p_hipEventCreate f_hipEventCreate;
static p_hipEventDestroy f_hipEventDestroy;
static p_hipEventRecord f_hipEventRecord;
static p_hipEventSynchronize f_hipEventSynchronize;
static p_hipEventElapsedTime f_hipEventElapsedTime;
static p_hipStreamCreate f_hipStreamCreate;
static p_hipStreamDestroy f_hipStreamDestroy;
static p_hipStreamSynchronize f_hipStreamSynchronize;
static p_hipStreamBeginCapture f_hipStreamBeginCapture;
static p_hipStreamEndCapture f_hipStreamEndCapture;
static p_hipGraphInstantiate f_hipGraphInstantiate;
static p_hipGraphLaunch f_hipGraphLaunch;
static p_hipGraphExecDestroy f_hipGraphExecDestroy;
static p_hipGraphDestroy f_hipGraphDestroy;
typedef hipError_t (*p_hipFuncGetAttribute)(int *, hipFunction_attribute, hipFunction_t);
static p_hipFuncGetAttribute f_hipFuncGetAttribute;
static p_hipGetLastError f_hipGetLastError;
static p_hipHostMalloc f_hipHostMalloc;
static p_hipHostFree f_hipHostFree;
static p_hipHostGetDevicePointer f_hipHostGetDevicePointer;
static p_hipMemcpyAsync f_hipMemcpyAsync;
static p_hipMemset f_hipMemset;
static p_hipMemsetAsync f_hipMemsetAsync;
static p_hipStreamCreateWithFlags f_hipStreamCreateWithFlags;
static p_hipStreamWaitEvent f_hipStreamWaitEvent;
static p_hipEventCreateWithFlags f_hipEventCreateWithFlags;
static p_hipDeviceCanAccessPeer f_hipDeviceCanAccessPeer;
static p_hipDeviceEnablePeerAccess f_hipDeviceEnablePeerAccess;
static p_hipMemcpyPeerAsync f_hipMemcpyPeerAsync;

namespace {
#ifndef _WIN32
std::vector<std::string> buildLinuxRocmLibPrefixes() {
  std::vector<std::string> prefixes;
  auto addPrefix = [&](const std::string &p) {
    if (p.empty()) return;
    if (std::find(prefixes.begin(), prefixes.end(), p) == prefixes.end()) {
      prefixes.push_back(p);
    }
  };
  if (const char *rocmEnv = std::getenv("ROCM_PATH"); rocmEnv && rocmEnv[0] != '\0') {
    addPrefix(std::string(rocmEnv) + "/lib");
  }
  if (const char *hipEnv = std::getenv("HIP_PATH"); hipEnv && hipEnv[0] != '\0') {
    addPrefix(std::string(hipEnv) + "/lib");
  }
  addPrefix("/opt/rocm/core/lib");
  addPrefix("/opt/rocm/lib");
  addPrefix("/opt/rocm/core-10.2/lib");
  addPrefix("/opt/rocm/current/lib");
  addPrefix("/opt/rocm/core-10.1/lib");
  return prefixes;
}

std::unique_ptr<utils::DynamicLibrary> loadFirstValidLinuxLib(
    const std::vector<std::string> &prefixes,
    const std::vector<std::string> &sonames) {
  for (const auto &prefix : prefixes) {
    for (const auto &soname : sonames) {
      std::string fullPath = prefix + "/" + soname;
      if (!std::filesystem::exists(fullPath)) continue;
      auto lib = std::make_unique<utils::DynamicLibrary>(fullPath);
      if (lib && lib->isValid()) {
        return lib;
      }
    }
  }
  // Fallback to default dynamic linker search path when /opt/rocm is absent
  for (const auto &soname : sonames) {
    auto lib = std::make_unique<utils::DynamicLibrary>(soname);
    if (lib && lib->isValid()) {
      return lib;
    }
  }
  return nullptr;
}
#endif

std::string detectRocmVersionString() {
  std::vector<std::filesystem::path> candidates;
  if (const char *rocmEnv = std::getenv("ROCM_PATH"); rocmEnv && rocmEnv[0] != '\0') {
    candidates.emplace_back(std::filesystem::path(rocmEnv) / ".info" / "version");
  }
  candidates.emplace_back("/opt/rocm/core/.info/version");
  candidates.emplace_back("/opt/rocm/.info/version");
  candidates.emplace_back("/opt/rocm/core-10.2/.info/version");
  candidates.emplace_back("/opt/rocm/current/.info/version");
  for (const auto &p : candidates) {
    std::error_code ec;
    if (!std::filesystem::exists(p, ec)) continue;
    std::ifstream ifs(p);
    if (!ifs.is_open()) continue;
    std::string ver;
    std::getline(ifs, ver);
    while (!ver.empty() && (ver.back() == '\r' || ver.back() == '\n' ||
                            ver.back() == ' ' || ver.back() == '\t')) {
      ver.pop_back();
    }
    if (!ver.empty()) return ver;
  }
  return "";
}
} // namespace

bool ROCmContext::loadLibraries() {
  if (librariesLoaded)
    return hipLib && hipLib->isValid();

#ifdef _WIN32
  std::vector<std::string> hipCandidates = {
      "amdhip64_7.dll",
      "amdhip64_6.dll",
      "amdhip64.dll",
  };
  const char *hipEnv = std::getenv("HIP_PATH");
  if (hipEnv && hipEnv[0] != '\0') {
    std::string base(hipEnv);
    hipCandidates.push_back(base + "/bin/amdhip64_7.dll");
    hipCandidates.push_back(base + "/bin/amdhip64_6.dll");
    hipCandidates.push_back(base + "/bin/amdhip64.dll");
  }
  const char *rocmEnv = std::getenv("ROCM_PATH");
  if (rocmEnv && rocmEnv[0] != '\0') {
    std::string base(rocmEnv);
    hipCandidates.push_back(base + "/bin/amdhip64_7.dll");
    hipCandidates.push_back(base + "/bin/amdhip64_6.dll");
    hipCandidates.push_back(base + "/bin/amdhip64.dll");
  }
  for (const auto &dllName : hipCandidates) {
    hipLib = std::make_unique<utils::DynamicLibrary>(dllName);
    if (hipLib && hipLib->isValid()) {
      break;
    }
  }
#else
  const std::vector<std::string> rocmPrefixes = buildLinuxRocmLibPrefixes();
  hipLib = loadFirstValidLinuxLib(
      rocmPrefixes, {"libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"});
#endif

  if (hipLib && hipLib->isValid()) {
    f_hipInit = hipLib->getFunction<p_hipInit>("hipInit");
    f_hipGetDeviceCount =
        hipLib->getFunction<p_hipGetDeviceCount>("hipGetDeviceCount");
    f_hipGetDeviceProperties =
        hipLib->getFunction<p_hipGetDeviceProperties>("hipGetDevicePropertiesR0600");
    if (!f_hipGetDeviceProperties) {
      f_hipGetDeviceProperties =
          hipLib->getFunction<p_hipGetDeviceProperties>("hipGetDeviceProperties");
    }
    f_hipRuntimeGetVersion =
        hipLib->getFunction<p_hipRuntimeGetVersion>("hipRuntimeGetVersion");
    f_hipSetDevice = hipLib->getFunction<p_hipSetDevice>("hipSetDevice");
    f_hipGetErrorString =
        hipLib->getFunction<p_hipGetErrorString>("hipGetErrorString");
    f_hipMalloc = hipLib->getFunction<p_hipMalloc>("hipMalloc");
    f_hipMemcpy = hipLib->getFunction<p_hipMemcpy>("hipMemcpy");
    f_hipFree = hipLib->getFunction<p_hipFree>("hipFree");
    f_hipModuleLoadData =
        hipLib->getFunction<p_hipModuleLoadData>("hipModuleLoadData");
    f_hipModuleLoad = hipLib->getFunction<p_hipModuleLoad>("hipModuleLoad");
    f_hipModuleGetFunction =
        hipLib->getFunction<p_hipModuleGetFunction>("hipModuleGetFunction");
    f_hipModuleLaunchKernel =
        hipLib->getFunction<p_hipModuleLaunchKernel>("hipModuleLaunchKernel");
    f_hipModuleUnload =
        hipLib->getFunction<p_hipModuleUnload>("hipModuleUnload");
    f_hipDeviceSynchronize =
        hipLib->getFunction<p_hipDeviceSynchronize>("hipDeviceSynchronize");
    f_hipMemGetInfo = hipLib->getFunction<p_hipMemGetInfo>("hipMemGetInfo");
    f_hipEventCreate = hipLib->getFunction<p_hipEventCreate>("hipEventCreate");
    f_hipEventDestroy = hipLib->getFunction<p_hipEventDestroy>("hipEventDestroy");
    f_hipEventRecord = hipLib->getFunction<p_hipEventRecord>("hipEventRecord");
    f_hipEventSynchronize = hipLib->getFunction<p_hipEventSynchronize>("hipEventSynchronize");
    f_hipEventElapsedTime = hipLib->getFunction<p_hipEventElapsedTime>("hipEventElapsedTime");
    f_hipStreamCreate = hipLib->getFunction<p_hipStreamCreate>("hipStreamCreate");
    f_hipStreamDestroy = hipLib->getFunction<p_hipStreamDestroy>("hipStreamDestroy");
    f_hipStreamSynchronize = hipLib->getFunction<p_hipStreamSynchronize>("hipStreamSynchronize");
    f_hipStreamBeginCapture = hipLib->getFunction<p_hipStreamBeginCapture>("hipStreamBeginCapture");
    f_hipStreamEndCapture = hipLib->getFunction<p_hipStreamEndCapture>("hipStreamEndCapture");
    f_hipGraphInstantiate = hipLib->getFunction<p_hipGraphInstantiate>("hipGraphInstantiate");
    f_hipGraphLaunch = hipLib->getFunction<p_hipGraphLaunch>("hipGraphLaunch");
    f_hipGraphExecDestroy = hipLib->getFunction<p_hipGraphExecDestroy>("hipGraphExecDestroy");
    f_hipGraphDestroy = hipLib->getFunction<p_hipGraphDestroy>("hipGraphDestroy");
    f_hipFuncGetAttribute = hipLib->getFunction<p_hipFuncGetAttribute>("hipFuncGetAttribute");
    f_hipGetLastError = hipLib->getFunction<p_hipGetLastError>("hipGetLastError");
    f_hipHostMalloc = hipLib->getFunction<p_hipHostMalloc>("hipHostMalloc");
    f_hipHostFree = hipLib->getFunction<p_hipHostFree>("hipHostFree");
    f_hipHostGetDevicePointer =
        hipLib->getFunction<p_hipHostGetDevicePointer>("hipHostGetDevicePointer");
    f_hipMemcpyAsync = hipLib->getFunction<p_hipMemcpyAsync>("hipMemcpyAsync");
    f_hipMemset = hipLib->getFunction<p_hipMemset>("hipMemset");
    f_hipMemsetAsync = hipLib->getFunction<p_hipMemsetAsync>("hipMemsetAsync");
    f_hipStreamCreateWithFlags =
        hipLib->getFunction<p_hipStreamCreateWithFlags>("hipStreamCreateWithFlags");
    f_hipStreamWaitEvent =
        hipLib->getFunction<p_hipStreamWaitEvent>("hipStreamWaitEvent");
    f_hipEventCreateWithFlags =
        hipLib->getFunction<p_hipEventCreateWithFlags>("hipEventCreateWithFlags");
    f_hipDeviceCanAccessPeer =
        hipLib->getFunction<p_hipDeviceCanAccessPeer>("hipDeviceCanAccessPeer");
    f_hipDeviceEnablePeerAccess =
        hipLib->getFunction<p_hipDeviceEnablePeerAccess>("hipDeviceEnablePeerAccess");
    f_hipMemcpyPeerAsync =
        hipLib->getFunction<p_hipMemcpyPeerAsync>("hipMemcpyPeerAsync");

#ifdef HAVE_HIPRTC
#ifdef _WIN32
    std::vector<std::string> rtcCandidates = {
        "hiprtc0700.dll", "hiprtc0605.dll", "hiprtc0604.dll",
        "hiprtc0603.dll", "hiprtc0602.dll", "hiprtc_7.dll",
        "hiprtc_6.dll",   "hiprtc64.dll",   "hiprtc.dll",
    };
    if (hipEnv && hipEnv[0] != '\0') {
      std::string base(hipEnv);
      rtcCandidates.push_back(base + "/bin/hiprtc0700.dll");
      rtcCandidates.push_back(base + "/bin/hiprtc0605.dll");
      rtcCandidates.push_back(base + "/bin/hiprtc64.dll");
      rtcCandidates.push_back(base + "/bin/hiprtc.dll");
    }
    for (const auto &rtcName : rtcCandidates) {
      hiprtcLib = std::make_unique<utils::DynamicLibrary>(rtcName);
      if (hiprtcLib && hiprtcLib->isValid()) {
        break;
      }
    }
#else
    hiprtcLib = loadFirstValidLinuxLib(
        rocmPrefixes, {"libhiprtc.so.7", "libhiprtc.so.6", "libhiprtc.so"});
#endif

    if (hiprtcLib && hiprtcLib->isValid()) {
      f_hiprtcCreateProgram =
          hiprtcLib->getFunction<p_hiprtcCreateProgram>("hiprtcCreateProgram");
      f_hiprtcCompileProgram = hiprtcLib->getFunction<p_hiprtcCompileProgram>(
          "hiprtcCompileProgram");
      f_hiprtcGetProgramLogSize =
          hiprtcLib->getFunction<p_hiprtcGetProgramLogSize>(
              "hiprtcGetProgramLogSize");
      f_hiprtcGetProgramLog =
          hiprtcLib->getFunction<p_hiprtcGetProgramLog>("hiprtcGetProgramLog");
      f_hiprtcGetCodeSize =
          hiprtcLib->getFunction<p_hiprtcGetCodeSize>("hiprtcGetCodeSize");
      f_hiprtcGetCode =
          hiprtcLib->getFunction<p_hiprtcGetCode>("hiprtcGetCode");
      f_hiprtcDestroyProgram = hiprtcLib->getFunction<p_hiprtcDestroyProgram>(
          "hiprtcDestroyProgram");
    }
#endif
  }

  librariesLoaded = true;
  return hipLib && hipLib->isValid();
}

ROCmContext::ROCmContext(bool verbose)
    : device(-1), selectedDeviceIndex(-1), verbose(verbose) {
  if (!loadLibraries()) {
    available = false;
    return;
  }

  if (f_hipInit) {
    (void)f_hipInit(0);
  }

  available = true;
  enumerateDevices();
  if (devices.empty()) {
    available = false;
  }
}

ROCmContext::~ROCmContext() {
  try {
    if (m_inBatch) {
      m_inBatch = false;
      m_recordedBatch.clear();
    }
    waitIdle();
  } catch (...) {
  }

  invalidateCachedGraph();

  if (f_hipFree) {
    for (ComputeBuffer buf : allocatedBuffers) {
      if (buf) {
        (void)f_hipFree(buf);
      }
    }
  }
  allocatedBuffers.clear();

  for (auto &pair : kernels) {
    delete static_cast<ROCmKernel *>(pair.first);
  }
  kernels.clear();

  if (f_hipModuleUnload) {
    for (auto &pair : modules) {
      if (pair.second) {
        (void)f_hipModuleUnload(pair.second);
      }
    }
  }
  modules.clear();

  if (batchStream && f_hipStreamDestroy) {
    (void)f_hipStreamDestroy(batchStream);
    batchStream = nullptr;
  }

  if (f_hipEventDestroy) {
    if (timingStartEvent) {
      (void)f_hipEventDestroy(timingStartEvent);
      timingStartEvent = nullptr;
    }
    if (timingStopEvent) {
      (void)f_hipEventDestroy(timingStopEvent);
      timingStopEvent = nullptr;
    }
  }
}

void ROCmContext::invalidateCachedGraph() {
  if (m_cachedGraphExec != nullptr && f_hipGraphExecDestroy) {
    (void)f_hipGraphExecDestroy(static_cast<hipGraphExec_t>(m_cachedGraphExec));
  }
  m_cachedGraphExec = nullptr;
  m_cachedBatch.clear();
}

void ROCmContext::enumerateDevices() {
  if (!available)
    return;

  int deviceCount = 0;
  if (!f_hipGetDeviceCount || f_hipGetDeviceCount(&deviceCount) != hipSuccess) {
    return;
  }

  for (int i = 0; i < deviceCount; ++i) {
    hipDeviceProp_t prop{};
    if (f_hipGetDeviceProperties && f_hipGetDeviceProperties(&prop, i) == hipSuccess) {
      DeviceInfo info;
      info.vendorID = 0x1002;
      info.name = prop.name;
      info.archName = prop.gcnArchName;
      uint32_t rawMpCount = static_cast<uint32_t>(std::max(0, prop.multiProcessorCount));
      // On RDNA (gfx10xx/11xx/12xx), HIP multiProcessorCount reports WGPs (2 CUs each).
      // CDNA (gfx9xx) reports CUs directly.
      std::string archLower(prop.gcnArchName);
      std::transform(archLower.begin(), archLower.end(), archLower.begin(), ::tolower);
      const bool isRdnaWgp =
          (archLower.rfind("gfx10", 0) == 0 ||
           archLower.rfind("gfx11", 0) == 0 ||
           archLower.rfind("gfx12", 0) == 0);
      info.computeUnits = isRdnaWgp ? (rawMpCount * 2u) : rawMpCount;

      int runtimeVersion = 0;
      if (f_hipRuntimeGetVersion) {
        (void)f_hipRuntimeGetVersion(&runtimeVersion);
      }
      info.driverVersion = static_cast<uint32_t>(runtimeVersion);
      info.driverName = "AMD ROCm / HIP";
      info.driverInfo = prop.gcnArchName;
      if (runtimeVersion > 0) {
        const int hipMajor = runtimeVersion / 10000000;
        const int hipMinor = (runtimeVersion / 100000) % 100;
        const int hipPatch = runtimeVersion % 100000;
        std::string hipVer = std::to_string(hipMajor) + "." +
                             std::to_string(hipMinor) + "." +
                             std::to_string(hipPatch);
        std::string rocmVer = detectRocmVersionString();
        info.driverVersionStr = rocmVer.empty()
                                    ? ("HIP " + hipVer)
                                    : ("ROCm " + rocmVer + " (HIP " + hipVer + ")");
      }

      char bdfStr[32];
      snprintf(bdfStr, sizeof(bdfStr), "%04x:%02x:%02x.0",
               prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
      info.pcieBusId = bdfStr;

#ifdef __linux__
      {
        const std::filesystem::path pciDevDir =
            std::filesystem::path("/sys/bus/pci/devices") / info.pcieBusId;
        std::ifstream devIdFile(pciDevDir / "device");
        if (devIdFile.is_open()) {
          std::string devIdHex;
          std::getline(devIdFile, devIdHex);
          try {
            info.deviceID = static_cast<uint32_t>(std::stoul(devIdHex, nullptr, 16));
          } catch (...) {
          }
        }
        std::ifstream visVramFile(pciDevDir / "mem_info_vis_vram_total");
        if (visVramFile.is_open()) {
          uint64_t visBytes = 0;
          if (visVramFile >> visBytes) {
            info.rebarSizeBytes = visBytes;
          }
        }
      }
#endif

      char uuid_str[64];
      snprintf(uuid_str, sizeof(uuid_str), "%s_%04x:%02x:%02x.%d",
               prop.gcnArchName, prop.pciDomainID, prop.pciBusID,
               prop.pciDeviceID, i);
      info.driverUUID = std::string(uuid_str);

      info.memorySize = prop.totalGlobalMem;
      if (f_hipMemGetInfo && f_hipSetDevice) {
        if (f_hipSetDevice(i) == hipSuccess) {
          size_t freeBytes = 0, totalBytes = 0;
          if (f_hipMemGetInfo(&freeBytes, &totalBytes) == hipSuccess && totalBytes > 0) {
            info.memorySize = totalBytes;
          }
        }
      }
      info.isApu = (prop.integrated != 0);
      info.dedicatedVramBytes = info.isApu ? 0ULL : info.memorySize;
      info.rebarSupported = (!info.isApu && prop.isLargeBar != 0);
      if (!info.isApu && info.rebarSizeBytes >= 512ULL * 1024ULL * 1024ULL) {
        info.rebarSupported = true;
      }
      info.dedicatedTransferQueue = (prop.asyncEngineCount > 0);
      info.dedicatedAsyncComputeQueue = (prop.concurrentKernels != 0);

      info.verbose = verbose;
      info.maxWorkGroupSize = prop.maxThreadsPerBlock;
      info.maxComputeWorkGroupCountX = prop.maxGridSize[0];
      info.maxComputeWorkGroupCountY = prop.maxGridSize[1];
      info.maxComputeWorkGroupCountZ = prop.maxGridSize[2];
      info.maxComputeSharedMemorySize = prop.sharedMemPerBlock;
      info.subgroupSize = prop.warpSize;
      info.l2CacheSize = prop.l2CacheSize;

      std::string archNameStr = prop.gcnArchName;
      std::string deviceNameStr = prop.name;
      std::transform(archNameStr.begin(), archNameStr.end(), archNameStr.begin(), ::tolower);
      std::transform(deviceNameStr.begin(), deviceNameStr.end(), deviceNameStr.begin(), ::tolower);

      DeviceDatabase::enrichDeviceInfo(info);
      const auto &prof = DeviceDatabase::lookup(info.vendorID, info.deviceID, info.name);
      bool is_rdna4 = (prof.archFamily == "RDNA 4") || (archNameStr.find("gfx12") != std::string::npos);
      bool is_rdna3 = (prof.archFamily == "RDNA 3" || prof.archFamily == "RDNA 3.5") || (archNameStr.find("gfx11") != std::string::npos);
      bool is_cdna2 = (prof.archFamily == "CDNA 2") || (archNameStr.find("gfx90a") != std::string::npos);
      bool is_cdna3 = (prof.archFamily == "CDNA 3") || (archNameStr.find("gfx94") != std::string::npos);
      bool is_cdna4 = (prof.archFamily == "CDNA 4") || (archNameStr.find("gfx95") != std::string::npos);

      info.fp8Support = (is_cdna3 || is_cdna4 || is_rdna4);
      info.fp6Support = is_cdna4;
      // RDNA4 (gfx12) and CDNA2/3 have no FP4 hardware; FP4/FP6 microscaling arrived with CDNA4 (gfx950).
      info.fp4Support = is_cdna4;
      info.fp64Support = true;
      info.fp16Support = true;
      info.bf16Support = (is_cdna2 || is_cdna3 || is_cdna4 || is_rdna3 || is_rdna4);
      // VALU packed BF16 dot2 (v_dot2_f32_bf16 / dot12-insts) exists on RDNA 3/4 and CDNA 4 (gfx950),
      // whereas CDNA 2/3 (gfx90a / gfx94x) provide BF16 exclusively via Matrix Core MFMA instructions.
      info.shaderBfloat16DotProductSupport = (is_cdna4 || is_rdna3 || is_rdna4);
      info.shaderBfloat16CoopMatrixSupport = (is_cdna2 || is_cdna3 || is_cdna4 || is_rdna3 || is_rdna4);
      info.bf16DotProductHardwareSupported = info.shaderBfloat16DotProductSupport;
      info.bf16CoopMatrixHardwareSupported = info.shaderBfloat16CoopMatrixSupport;
      info.int8Support = true;
      // CDNA 2/3/4 lack iu4 MFMA instructions; RDNA 3/4 expose hardware iu4 WMMA.
      info.int4Support = (is_rdna3 || is_rdna4);

      info.cooperativeMatrixSupport = (is_cdna2 || is_cdna3 || is_cdna4 || is_rdna3 || is_rdna4);
      info.structuredSparsitySupport = (is_cdna3 || is_cdna4 || is_rdna4);
      devices.push_back(info);
    }
  }
}

void ROCmContext::pickDevice(uint32_t index) {
  if (!available || index >= devices.size()) {
    throw std::runtime_error("Invalid device index or ROCm not available");
  }

  hipError_t err = f_hipSetDevice(index);
  if (err != hipSuccess) {
    if (verbose) {
      std::cerr << "hipSetDevice error: " << f_hipGetErrorString(err)
                << std::endl;
    }
    throw std::runtime_error("Failed to set HIP device: " +
                             std::string(f_hipGetErrorString(err)));
  }

  invalidateCachedGraph();
  m_inBatch = false;
  m_recordedBatch.clear();

  device = index;
  selectedDeviceIndex = index;

  if (batchStream && f_hipStreamDestroy) {
    (void)f_hipStreamDestroy(batchStream);
    batchStream = nullptr;
  }
  if (f_hipStreamCreate) {
    (void)f_hipStreamCreate(&batchStream);
  }

  if (f_hipEventCreate) {
    if (timingStartEvent && f_hipEventDestroy) {
      (void)f_hipEventDestroy(timingStartEvent);
      timingStartEvent = nullptr;
    }
    if (timingStopEvent && f_hipEventDestroy) {
      (void)f_hipEventDestroy(timingStopEvent);
      timingStopEvent = nullptr;
    }
    hipError_t e1 = f_hipEventCreate(&timingStartEvent);
    hipError_t e2 = f_hipEventCreate(&timingStopEvent);
    timingSupported = (e1 == hipSuccess && e2 == hipSuccess);
  }

  if (verbose) {
    std::cout << "Successfully selected HIP device " << index << ": "
              << devices[index].name << std::endl;
  }
}

DeviceInfo ROCmContext::getCurrentDeviceInfo() const {
  if (selectedDeviceIndex < 0 ||
      selectedDeviceIndex >= static_cast<int>(devices.size())) {
    throw std::runtime_error("No device selected. Call pickDevice() first.");
  }
  return devices[selectedDeviceIndex];
}

ComputeBuffer ROCmContext::createBuffer(size_t size, const void *host_ptr) {
  if (!available || selectedDeviceIndex < 0) {
    throw std::runtime_error("No device selected or ROCm not available.");
  }

  void *device_ptr;
  hipError_t err = f_hipMalloc(&device_ptr, size);
  if (err != hipSuccess) {
    if (verbose) {
      std::cerr << "hipMalloc error: " << f_hipGetErrorString(err) << std::endl;
    }
    throw std::runtime_error("Failed to allocate device memory: " +
                             std::string(f_hipGetErrorString(err)));
  }
  if (host_ptr) {
    err = f_hipMemcpy(device_ptr, host_ptr, size, hipMemcpyHostToDevice);
    if (err != hipSuccess) {
      if (verbose) {
        std::cerr << "hipMemcpy error: " << f_hipGetErrorString(err)
                  << std::endl;
      }
      (void)f_hipFree(device_ptr);
      throw std::runtime_error("Failed to copy data to device: " +
                               std::string(f_hipGetErrorString(err)));
    }
  }
  allocatedBuffers.insert(device_ptr);
  return device_ptr;
}

void ROCmContext::writeBuffer(ComputeBuffer buffer, size_t offset, size_t size,
                              const void *host_ptr) {
  if (m_inBatch) {
    endBatch();
  }
  void *device_ptr = static_cast<char *>(buffer) + offset;
  if (f_hipMemcpy(device_ptr, host_ptr, size, hipMemcpyHostToDevice) !=
      hipSuccess) {
    throw std::runtime_error("Failed to write to buffer");
  }
}

void ROCmContext::readBuffer(ComputeBuffer buffer, size_t offset, size_t size,
                             void *host_ptr) const {
  if (batchStream && f_hipStreamSynchronize) {
    (void)f_hipStreamSynchronize(batchStream);
  }
  const void *device_ptr = static_cast<const char *>(buffer) + offset;
  if (f_hipMemcpy(host_ptr, device_ptr, size, hipMemcpyDeviceToHost) !=
      hipSuccess) {
    throw std::runtime_error("Failed to read from buffer");
  }
}

void ROCmContext::releaseBuffer(ComputeBuffer buffer) {
  if (buffer) {
    if (m_inBatch) {
      endBatch();
    }
    invalidateCachedGraph();
    allocatedBuffers.erase(buffer);
    if (f_hipFree(buffer) != hipSuccess) {
      std::cerr << "hipFree failed" << std::endl;
    }
  }
}

ComputeKernel ROCmContext::createKernel(const std::string &file_name,
                                        const std::string &kernel_name,
                                        uint32_t num_args) {
  (void)num_args;
  notifyKernelCreated(file_name);
  if (!available || selectedDeviceIndex < 0) {
    throw std::runtime_error("No device selected or ROCm not available.");
  }

  bool is_hip = false;
  if (file_name.size() > 4 &&
      file_name.substr(file_name.size() - 4) == ".hip") {
    is_hip = true;
  }

  hipModule_t module;
  if (modules.find(file_name) == modules.end()) {
    bool loaded_co_successfully = false;
    if (is_hip) {
      std::string co_file_name =
          file_name.substr(0, file_name.size() - 4) + ".co";
      hipError_t err = f_hipModuleLoad(&module, co_file_name.c_str());
      if (err == hipSuccess) {
        if (verbose) {
          std::cout << "Successfully loaded pre-compiled HIP module: "
                    << co_file_name << std::endl;
        }
        loaded_co_successfully = true;
        is_hip = false; // Bypass HIPRTC entirely
      } else if (verbose && !quiet) {
        std::cout << "Failed to load pre-compiled .co file " << co_file_name
                  << " error: " << err << " (" << f_hipGetErrorString(err)
                  << ")" << std::endl;
      }
    }

#ifdef HAVE_HIPRTC
    if (is_hip && hiprtcLib && hiprtcLib->isValid() &&
        !loaded_co_successfully) {
      std::vector<char> code;
      if (utils::ShaderCache::loadROCmCache(
              file_name, devices[selectedDeviceIndex], code)) {
        if (verbose) {
          std::cout << "Loaded HIP kernel from cache: " << file_name
                    << std::endl;
        }
      } else {
        if (verbose) {
          std::cout << "Attempting to compile HIP source: " << file_name
                    << std::endl;
        }
        std::ifstream file(file_name);
        if (!file.is_open()) {
          throw std::runtime_error("Failed to open HIP source file: " +
                                   file_name);
        }
        std::string source((std::istreambuf_iterator<char>(file)),
                           std::istreambuf_iterator<char>());

        hiprtcProgram prog;
        f_hiprtcCreateProgram(&prog, source.c_str(), file_name.c_str(), 0,
                              nullptr, nullptr);

        std::string clean_arch = devices[selectedDeviceIndex].archName;
        size_t colon_pos = clean_arch.find(':');
        if (colon_pos != std::string::npos) {
          clean_arch = clean_arch.substr(0, colon_pos);
        }
        size_t space_pos = clean_arch.find(' ');
        if (space_pos != std::string::npos) {
          clean_arch = clean_arch.substr(0, space_pos);
        }
        std::string offload_arch = "--offload-arch=" + clean_arch;
        std::vector<std::string> optStrings;
        optStrings.push_back(offload_arch);
        optStrings.push_back("-O3");
        if (const char *rocmEnv = std::getenv("ROCM_PATH"); rocmEnv && rocmEnv[0] != '\0') {
          optStrings.push_back(std::string("-I") + rocmEnv + "/include");
        }
        optStrings.push_back("-I/opt/rocm/core/include");
        optStrings.push_back("-I/opt/rocm/include");
        optStrings.push_back("-I/opt/rocm/core-10.2/include");
        optStrings.push_back("-I/opt/rocm/current/include");
        optStrings.push_back("-I/opt/rocm/core-10.1/include");
        optStrings.push_back("-I/opt/rocm/core-10.0/include");
        optStrings.push_back("-I/usr/include");
        optStrings.push_back("-I/usr/local/include");
        std::vector<const char *> opts;
        opts.reserve(optStrings.size());
        for (const auto &s : optStrings) {
          opts.push_back(s.c_str());
        }
        hiprtcResult compileResult =
            f_hiprtcCompileProgram(prog, static_cast<int>(opts.size()), opts.data());

        if (compileResult != HIPRTC_SUCCESS) {
          std::cerr << "HIPRTC compilation failed with code: " << compileResult
                    << std::endl;
          std::cerr << "Source snippet: "
                    << source.substr(0, std::min(source.length(), (size_t)150))
                    << std::endl;
          size_t logSize = 0;
          hiprtcResult logSizeRes = f_hiprtcGetProgramLogSize(prog, &logSize);
          std::cerr << "HIPRTC logSizeRes=" << logSizeRes
                    << " logSize=" << logSize << std::endl;
          std::string log_str = "No log available";
          if (logSize > 0) {
            std::vector<char> log(logSize);
            hiprtcResult logRes = f_hiprtcGetProgramLog(prog, log.data());
            std::cerr << "HIPRTC get log res: " << logRes << std::endl;
            log_str = std::string(log.data(), logSize);
          }
          f_hiprtcDestroyProgram(&prog);
          throw std::runtime_error("Failed to compile HIP kernel " + file_name +
                                   ":\n" + log_str);
        }

        size_t codeSize;
        f_hiprtcGetCodeSize(prog, &codeSize);
        code.resize(codeSize);
        f_hiprtcGetCode(prog, code.data());
        f_hiprtcDestroyProgram(&prog);

        utils::ShaderCache::saveROCmCache(file_name,
                                          devices[selectedDeviceIndex], code);
      }

      hipError_t err = f_hipModuleLoadData(&module, code.data());
      if (err != hipSuccess) {
        throw std::runtime_error("Failed to load compiled HIP module: " +
                                 std::string(f_hipGetErrorString(err)));
      }
    } else
#endif
    {
      if (!loaded_co_successfully) {
        if (verbose) {
          std::cout << "Attempting to load HIP module from binary: "
                    << file_name << std::endl;
        }
        hipError_t err = f_hipModuleLoad(&module, file_name.c_str());
        if (err != hipSuccess) {
          if (verbose) {
            std::cerr << "hipModuleLoad error: " << f_hipGetErrorString(err)
                      << std::endl;
            std::cerr << "Module file: " << file_name << std::endl;
          }
          if (err == hipErrorNoBinaryForGpu) {
            throw std::runtime_error("Failed to load HIP module from " +
                                     file_name + ": No binary for GPU");
          }
          throw std::runtime_error("Failed to load HIP module from " +
                                   file_name + ": " +
                                   std::string(f_hipGetErrorString(err)));
        }
      }
    }
    modules[file_name] = module;
  } else {
    module = modules[file_name];
  }

  hipFunction_t function;
  hipError_t err =
      f_hipModuleGetFunction(&function, module, kernel_name.c_str());
  if (err != hipSuccess) {
    if (verbose) {
      std::cerr << "hipModuleGetFunction error: " << f_hipGetErrorString(err)
                << std::endl;
    }
    throw std::runtime_error("Failed to get HIP function " + kernel_name +
                             " from module " + file_name + ": " +
                             std::string(f_hipGetErrorString(err)));
  }

  ROCmKernel kernel_obj;
  kernel_obj.function = function;

  ComputeKernel kernel_handle = new ROCmKernel(kernel_obj);
  kernels[kernel_handle] = kernel_obj;

  if (verbose) {
    std::cout << "Successfully created kernel: " << kernel_name << std::endl;
  }

  return kernel_handle;
}

void ROCmContext::setKernelArg(ComputeKernel kernel, uint32_t arg_index,
                               ComputeBuffer buffer) {
  setKernelArg(kernel, arg_index, sizeof(void *), &buffer);
}

void ROCmContext::setKernelArg(ComputeKernel kernel, uint32_t arg_index,
                               size_t arg_size, const void *arg_value) {
  auto it = kernels.find(kernel);
  if (it == kernels.end()) {
    throw std::runtime_error("Invalid kernel handle");
  }

  auto &arg_vec = it->second.args[arg_index];
  arg_vec.resize(arg_size);
  std::memcpy(arg_vec.data(), arg_value, arg_size);
}

void ROCmContext::dispatch(ComputeKernel kernel, uint32_t grid_x,
                           uint32_t grid_y, uint32_t grid_z, uint32_t block_x,
                           uint32_t block_y, uint32_t block_z) {
  auto it = kernels.find(kernel);
  if (it == kernels.end()) {
    throw std::runtime_error("Invalid kernel handle");
  }

  recordDispatchedKernel(kernel);
  it->second.lastBlockSize = block_x * block_y * block_z;

  if (m_inBatch) {
    RecordedDispatch rec;
    rec.function = it->second.function;
    rec.gridX = grid_x;
    rec.gridY = grid_y;
    rec.gridZ = grid_z;
    rec.blockX = block_x;
    rec.blockY = block_y;
    rec.blockZ = block_z;
    rec.args = it->second.args;
    m_recordedBatch.push_back(std::move(rec));
    return;
  }

  std::vector<void *> arg_pointers;
  if (!it->second.args.empty()) {
    arg_pointers.resize(it->second.args.rbegin()->first + 1, nullptr);
    for (auto const &[key, val] : it->second.args) {
      arg_pointers[key] = (void *)val.data();
    }
  }

  m_timingWindowHasLaunched = true;
  hipStream_t targetStream = batchStream ? batchStream : nullptr;
  if (f_hipModuleLaunchKernel(it->second.function, grid_x, grid_y, grid_z,
                              block_x, block_y, block_z, 0, targetStream,
                              arg_pointers.data(), nullptr) != hipSuccess) {
    throw std::runtime_error("Failed to launch kernel");
  }
}

KernelResourceUsage ROCmContext::getKernelResourceUsage(ComputeKernel kernel) const {
  KernelResourceUsage usage;
  if (!kernel || !available || !f_hipFuncGetAttribute) {
    return usage;
  }
  auto it = kernels.find(kernel);
  if (it == kernels.end() || !it->second.function) {
    return usage;
  }

  usage.available = true;
  usage.compilerNotes = "ROCm LLVM Backend";

  int vgprs = 0;
  if (f_hipFuncGetAttribute(&vgprs, HIP_FUNC_ATTRIBUTE_NUM_REGS, it->second.function) == hipSuccess) {
    usage.vgprCount = static_cast<uint32_t>(vgprs);
  }

  int lds = 0;
  if (f_hipFuncGetAttribute(&lds, HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, it->second.function) == hipSuccess) {
    usage.ldsSizeBytes = static_cast<uint32_t>(lds);
  }

  int scratch = 0;
  if (f_hipFuncGetAttribute(&scratch, HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, it->second.function) == hipSuccess) {
    usage.scratchSizeBytes = static_cast<uint32_t>(scratch);
  }

  if (usage.vgprCount > 0) {
    const bool hasDev =
        (selectedDeviceIndex >= 0 &&
         selectedDeviceIndex < static_cast<int>(devices.size()));
    const bool isWave64 =
        (hasDev && devices[selectedDeviceIndex].subgroupSize == 64u);
    if (isWave64) {
      // CDNA SIMD64 ArchVGPR budget (512 ArchVGPRs per SIMD, max 8 waves)
      usage.maxWavesPerSimd = std::min(8u, 512u / usage.vgprCount);
    } else {
      // RDNA SIMD32 physical VGPR budget (1536 VGPRs per SIMD32, max 16 waves)
      usage.maxWavesPerSimd = std::min(16u, 1536u / usage.vgprCount);
    }

    if (usage.ldsSizeBytes > 0 && usage.maxWavesPerSimd > 0) {
      const uint32_t cuLdsBytes =
          (hasDev && devices[selectedDeviceIndex].maxComputeSharedMemorySize > 0)
              ? static_cast<uint32_t>(devices[selectedDeviceIndex].maxComputeSharedMemorySize)
              : 65536u;
      const uint32_t waveSize = isWave64 ? 64u : 32u;
      uint32_t blockThreads = it->second.lastBlockSize;
      if (blockThreads == 0) {
        int maxBlockThreads = 0;
        if (f_hipFuncGetAttribute(&maxBlockThreads, HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                                  it->second.function) == hipSuccess &&
            maxBlockThreads > 0) {
          blockThreads = static_cast<uint32_t>(maxBlockThreads);
        } else {
          blockThreads = waveSize;
        }
      }
      const uint32_t wavesPerWg =
          std::max(1u, (blockThreads + waveSize - 1u) / waveSize);
      const uint32_t maxWgsPerCu = cuLdsBytes / usage.ldsSizeBytes;
      const uint32_t simdsPerCu = isWave64 ? 4u : 2u;
      const uint32_t ldsWavesPerSimd =
          std::max(1u, (maxWgsPerCu * wavesPerWg) / simdsPerCu);
      usage.maxWavesPerSimd = std::min(usage.maxWavesPerSimd, ldsWavesPerSimd);
    }
  }

  return usage;
}

void ROCmContext::releaseKernel(ComputeKernel kernel) {
  if (m_inBatch) {
    endBatch();
  }
  invalidateCachedGraph();
  forgetDispatchedKernel(kernel);
  auto it = kernels.find(kernel);
  if (it != kernels.end()) {
    delete static_cast<ROCmKernel *>(kernel);
    kernels.erase(it);
  }
}

void ROCmContext::waitIdle() {
  if (!available) {
    return;
  }
  if (m_inBatch) {
    endBatch();
  }
  if (batchStream && f_hipStreamSynchronize) {
    (void)f_hipStreamSynchronize(batchStream);
  }
  if (f_hipDeviceSynchronize() != hipSuccess) {
    throw std::runtime_error("hipDeviceSynchronize failed");
  }
}

void ROCmContext::setExpectedKernelCount(uint32_t count) {
  expectedKernelCount = count;
  createdKernelCount = 0;
  if (verbose && count > 0) {
    std::cout << "Starting setup for " << count << " kernels..." << std::endl;
#ifdef HAVE_HIPRTC
    std::cout << "Using compiler: hiprtc (ROCm)" << std::endl;
#endif
  }
}

void ROCmContext::notifyKernelCreated(const std::string &file_name) {
  createdKernelCount++;
  if (!quiet && !verbose && expectedKernelCount > 0) {
    printProgressBar(createdKernelCount, expectedKernelCount, file_name);
  }
}

void ROCmContext::printProgressBar(uint32_t current, uint32_t total,
                                   const std::string &kernel_name) {
  const int barWidth = 30;
  float progress = static_cast<float>(current) / total;
  int pos = static_cast<int>(barWidth * progress);

  std::string short_name = kernel_name;
  size_t last_slash = kernel_name.find_last_of("/\\");
  if (last_slash != std::string::npos) {
    short_name = kernel_name.substr(last_slash + 1);
  }

  std::cout << "\r\033[K[";
  for (int i = 0; i < barWidth; ++i) {
    if (i < pos)
      std::cout << "#";
    else if (i == pos)
      std::cout << ">";
    else
      std::cout << " ";
  }
  std::cout << "] " << int(progress * 100.0) << "% Compiling " << short_name
            << (current == total ? "\n" : "") << std::flush;
}

void ROCmContext::beginBatch(uint32_t expected_dispatches,
                             bool /*inter_dispatch_barrier*/) {
  if (!available || m_inBatch) {
    return;
  }
  m_inBatch = true;
  m_recordedBatch.clear();
  if (expected_dispatches > 0) {
    m_recordedBatch.reserve(expected_dispatches);
  }
}

void ROCmContext::endBatch() {
  if (!m_inBatch) {
    return;
  }
  m_inBatch = false;

  if (m_recordedBatch.empty()) {
    return;
  }

  std::vector<RecordedDispatch> batch;
  batch.swap(m_recordedBatch);

  hipStream_t targetStream = batchStream ? batchStream : nullptr;

  auto launchDirect = [&](hipStream_t st) -> bool {
    for (auto &rec : batch) {
      std::vector<void *> argPtrs;
      if (!rec.args.empty()) {
        argPtrs.resize(rec.args.rbegin()->first + 1, nullptr);
        for (auto &[key, val] : rec.args) {
          argPtrs[key] = static_cast<void *>(val.data());
        }
      }
      if (f_hipModuleLaunchKernel(rec.function, rec.gridX, rec.gridY, rec.gridZ,
                                  rec.blockX, rec.blockY, rec.blockZ, 0, st,
                                  argPtrs.data(), nullptr) != hipSuccess) {
        return false;
      }
    }
    return true;
  };

  const bool canUseGraph =
      (batch.size() > 1 && batchStream != nullptr &&
       f_hipStreamBeginCapture != nullptr && f_hipStreamEndCapture != nullptr &&
       f_hipGraphInstantiate != nullptr && f_hipGraphLaunch != nullptr &&
       f_hipGraphExecDestroy != nullptr && f_hipGraphDestroy != nullptr);

  if (canUseGraph) {
    if (m_cachedGraphExec == nullptr || m_cachedBatch != batch) {
      invalidateCachedGraph();
      if (f_hipStreamBeginCapture(batchStream, hipStreamCaptureModeRelaxed) ==
          hipSuccess) {
        const bool capturedOk = launchDirect(batchStream);
        hipGraph_t graph = nullptr;
        const hipError_t endErr = f_hipStreamEndCapture(batchStream, &graph);
        if (capturedOk && endErr == hipSuccess && graph != nullptr) {
          hipGraphExec_t exec = nullptr;
          if (f_hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) ==
                  hipSuccess &&
              exec != nullptr) {
            m_cachedGraphExec = exec;
            m_cachedBatch = batch;
          }
          (void)f_hipGraphDestroy(graph);
        } else if (graph != nullptr) {
          (void)f_hipGraphDestroy(graph);
        }
      }
    }

    if (m_cachedGraphExec != nullptr) {
      if (isTimingActive && !m_timingWindowHasLaunched && timingStartEvent &&
          f_hipEventRecord) {
        // Re-record start event prior to the first launch in this timing window
        // so graph capture/instantiation CPU overhead is excluded from GPU time.
        (void)f_hipEventRecord(timingStartEvent, batchStream);
      }
      m_timingWindowHasLaunched = true;
      if (f_hipGraphLaunch(static_cast<hipGraphExec_t>(m_cachedGraphExec),
                           batchStream) == hipSuccess) {
        return;
      }
      // If hipGraphLaunch fails at runtime, invalidate and fall back to direct
      // stream execution so zero dispatches are ever silently lost.
      invalidateCachedGraph();
    }
  }

  if (isTimingActive && !m_timingWindowHasLaunched && timingStartEvent &&
      f_hipEventRecord) {
    (void)f_hipEventRecord(timingStartEvent, targetStream);
  }
  m_timingWindowHasLaunched = true;
  if (!launchDirect(targetStream)) {
    throw std::runtime_error("Failed to launch batched HIP kernel(s)");
  }
}

void ROCmContext::startTiming() {
  if (!timingSupported || !timingStartEvent || !f_hipEventRecord) {
    return;
  }
  waitIdle();
  m_timingWindowHasLaunched = false;
  hipStream_t targetStream = batchStream ? batchStream : nullptr;
  hipError_t err = f_hipEventRecord(timingStartEvent, targetStream);
  isTimingActive = (err == hipSuccess);
}

double ROCmContext::stopTiming() {
  if (m_inBatch) {
    endBatch();
  }
  if (!isTimingActive || !timingSupported || !timingStopEvent || !f_hipEventRecord ||
      !f_hipEventElapsedTime) {
    isTimingActive = false;
    m_timingWindowHasLaunched = false;
    return 0.0;
  }
  isTimingActive = false;
  m_timingWindowHasLaunched = false;
  hipStream_t targetStream = batchStream ? batchStream : nullptr;
  hipError_t err = f_hipEventRecord(timingStopEvent, targetStream);
  if (err != hipSuccess) {
    return 0.0;
  }
  if (f_hipEventSynchronize) {
    (void)f_hipEventSynchronize(timingStopEvent);
  } else {
    waitIdle();
  }
  float elapsed_ms = 0.0f;
  err = f_hipEventElapsedTime(&elapsed_ms, timingStartEvent, timingStopEvent);
  if (err != hipSuccess || elapsed_ms < 0.0f) {
    return 0.0;
  }
  return static_cast<double>(elapsed_ms);
}

bool ROCmContext::hasGpuTiming() const {
  return available && timingSupported && (f_hipEventRecord != nullptr) &&
         (f_hipEventElapsedTime != nullptr);
}

void *ROCmContext::allocPinnedHost(size_t size, unsigned int flags) const {
  if (!available || !f_hipHostMalloc) {
    throw std::runtime_error("hipHostMalloc unavailable on ROCm backend");
  }
  void *ptr = nullptr;
  hipError_t err = f_hipHostMalloc(&ptr, size, flags);
  if (err != hipSuccess || !ptr) {
    throw std::runtime_error("hipHostMalloc failed: " +
                             std::string(f_hipGetErrorString ? f_hipGetErrorString(err) : ""));
  }
  return ptr;
}

void ROCmContext::freePinnedHost(void *hostPtr) const {
  if (hostPtr && f_hipHostFree) {
    (void)f_hipHostFree(hostPtr);
  }
}

void *ROCmContext::getHostDevicePointer(void *hostPtr) const {
  if (!available || !f_hipHostGetDevicePointer || !hostPtr) {
    throw std::runtime_error("hipHostGetDevicePointer unavailable");
  }
  void *devPtr = nullptr;
  hipError_t err = f_hipHostGetDevicePointer(&devPtr, hostPtr, 0);
  if (err != hipSuccess || !devPtr) {
    throw std::runtime_error("hipHostGetDevicePointer failed: " +
                             std::string(f_hipGetErrorString ? f_hipGetErrorString(err) : ""));
  }
  return devPtr;
}

hipStream_t ROCmContext::createStream(unsigned int flags) const {
  if (!available) {
    throw std::runtime_error("ROCm backend unavailable");
  }
  hipStream_t st = nullptr;
  hipError_t err = f_hipStreamCreateWithFlags
                       ? f_hipStreamCreateWithFlags(&st, flags)
                       : (f_hipStreamCreate ? f_hipStreamCreate(&st) : hipErrorNotSupported);
  if (err != hipSuccess || !st) {
    throw std::runtime_error("Failed to create HIP stream");
  }
  return st;
}

void ROCmContext::destroyStream(hipStream_t stream) const {
  if (stream && f_hipStreamDestroy) {
    (void)f_hipStreamDestroy(stream);
  }
}

void ROCmContext::synchronizeStream(hipStream_t stream) const {
  if (stream && f_hipStreamSynchronize) {
    hipError_t err = f_hipStreamSynchronize(stream);
    if (err != hipSuccess) {
      throw std::runtime_error("hipStreamSynchronize failed: " +
                               std::string(f_hipGetErrorString ? f_hipGetErrorString(err) : ""));
    }
  } else if (f_hipDeviceSynchronize) {
    (void)f_hipDeviceSynchronize();
  }
}

hipEvent_t ROCmContext::createEvent(unsigned int flags) const {
  if (!available) {
    throw std::runtime_error("ROCm backend unavailable");
  }
  hipEvent_t ev = nullptr;
  hipError_t err = f_hipEventCreateWithFlags
                       ? f_hipEventCreateWithFlags(&ev, flags)
                       : (f_hipEventCreate ? f_hipEventCreate(&ev) : hipErrorNotSupported);
  if (err != hipSuccess || !ev) {
    throw std::runtime_error("Failed to create HIP event");
  }
  return ev;
}

void ROCmContext::destroyEvent(hipEvent_t ev) const {
  if (ev && f_hipEventDestroy) {
    (void)f_hipEventDestroy(ev);
  }
}

void ROCmContext::recordEvent(hipEvent_t ev, hipStream_t stream) const {
  if (!ev || !f_hipEventRecord) return;
  hipError_t err = f_hipEventRecord(ev, stream);
  if (err != hipSuccess) {
    throw std::runtime_error("hipEventRecord failed");
  }
}

void ROCmContext::synchronizeEvent(hipEvent_t ev) const {
  if (!ev || !f_hipEventSynchronize) return;
  hipError_t err = f_hipEventSynchronize(ev);
  if (err != hipSuccess) {
    throw std::runtime_error("hipEventSynchronize failed");
  }
}

float ROCmContext::eventElapsedMs(hipEvent_t start, hipEvent_t stop) const {
  if (!start || !stop || !f_hipEventElapsedTime) return 0.0f;
  float ms = 0.0f;
  if (f_hipEventElapsedTime(&ms, start, stop) != hipSuccess) {
    return 0.0f;
  }
  return ms;
}

void ROCmContext::memcpyAsync(void *dst, const void *src, size_t size,
                              hipMemcpyKind kind, hipStream_t stream) const {
  if (f_hipMemcpyAsync) {
    hipError_t err = f_hipMemcpyAsync(dst, src, size, kind, stream);
    if (err != hipSuccess) {
      throw std::runtime_error("hipMemcpyAsync failed: " +
                               std::string(f_hipGetErrorString ? f_hipGetErrorString(err) : ""));
    }
  } else if (f_hipMemcpy) {
    hipError_t err = f_hipMemcpy(dst, src, size, kind);
    if (err != hipSuccess) {
      throw std::runtime_error("hipMemcpy failed");
    }
  } else {
    throw std::runtime_error("hipMemcpyAsync unavailable");
  }
}

void ROCmContext::memsetAsync(void *dst, int value, size_t size,
                              hipStream_t stream) const {
  if (f_hipMemsetAsync) {
    hipError_t err = f_hipMemsetAsync(dst, value, size, stream);
    if (err != hipSuccess) {
      throw std::runtime_error("hipMemsetAsync failed");
    }
  } else if (f_hipMemset) {
    hipError_t err = f_hipMemset(dst, value, size);
    if (err != hipSuccess) {
      throw std::runtime_error("hipMemset failed");
    }
  } else {
    throw std::runtime_error("hipMemsetAsync unavailable");
  }
}

void ROCmContext::dispatchOnStream(ComputeKernel kernel, uint32_t grid_x,
                                   uint32_t grid_y, uint32_t grid_z,
                                   uint32_t block_x, uint32_t block_y,
                                   uint32_t block_z, hipStream_t stream) {
  auto it = kernels.find(kernel);
  if (it == kernels.end()) {
    throw std::runtime_error("Invalid kernel handle");
  }
  recordDispatchedKernel(kernel);
  it->second.lastBlockSize = block_x * block_y * block_z;
  std::vector<void *> arg_pointers;
  if (!it->second.args.empty()) {
    arg_pointers.resize(it->second.args.rbegin()->first + 1, nullptr);
    for (auto &[key, val] : it->second.args) {
      arg_pointers[key] = static_cast<void *>(val.data());
    }
  }
  if (!f_hipModuleLaunchKernel ||
      f_hipModuleLaunchKernel(it->second.function, grid_x, grid_y, grid_z,
                              block_x, block_y, block_z, 0, stream,
                              arg_pointers.data(), nullptr) != hipSuccess) {
    throw std::runtime_error("Failed to launch HIP kernel on stream");
  }
}

bool ROCmContext::canAccessPeer(int srcDev, int dstDev) const {
  if (!available || !f_hipDeviceCanAccessPeer) return false;
  if (srcDev < 0 || dstDev < 0 || srcDev == dstDev) return false;
  if (srcDev >= static_cast<int>(devices.size()) ||
      dstDev >= static_cast<int>(devices.size())) {
    return false;
  }
  int canAccess = 0;
  if (f_hipDeviceCanAccessPeer(&canAccess, srcDev, dstDev) != hipSuccess) {
    if (f_hipGetLastError) (void)f_hipGetLastError();
    return false;
  }
  return canAccess != 0;
}

bool ROCmContext::enablePeerAccess(int peerDev) const {
  if (!available || !f_hipDeviceEnablePeerAccess) return false;
  if (peerDev < 0 || peerDev >= static_cast<int>(devices.size())) return false;
  hipError_t err = f_hipDeviceEnablePeerAccess(peerDev, 0);
  if (err == hipErrorPeerAccessAlreadyEnabled) {
    if (f_hipGetLastError) (void)f_hipGetLastError();
    return true;
  }
  if (err != hipSuccess) {
    if (f_hipGetLastError) (void)f_hipGetLastError();
    return false;
  }
  return true;
}

void *ROCmContext::allocOnDevice(int devIdx, size_t size) const {
  if (!available || !f_hipSetDevice || !f_hipMalloc) {
    throw std::runtime_error("ROCmContext::allocOnDevice unavailable");
  }
  struct RestoreDeviceGuard {
    int origDev;
    ~RestoreDeviceGuard() {
      if (origDev >= 0 && f_hipSetDevice) {
        (void)f_hipSetDevice(origDev);
      }
    }
  } guard{selectedDeviceIndex};

  if (f_hipSetDevice(devIdx) != hipSuccess) {
    throw std::runtime_error("Failed to set HIP device for peer allocation");
  }
  void *ptr = nullptr;
  hipError_t err = f_hipMalloc(&ptr, size);
  if (err != hipSuccess || !ptr) {
    throw std::runtime_error("hipMalloc on peer device failed");
  }
  return ptr;
}

void ROCmContext::freeOnDevice(int devIdx, void *ptr) const {
  if (!ptr || !f_hipSetDevice || !f_hipFree) return;
  struct RestoreDeviceGuard {
    int origDev;
    ~RestoreDeviceGuard() {
      if (origDev >= 0 && f_hipSetDevice) {
        (void)f_hipSetDevice(origDev);
      }
    }
  } guard{selectedDeviceIndex};

  if (f_hipSetDevice(devIdx) == hipSuccess) {
    (void)f_hipFree(ptr);
  }
}

void ROCmContext::memcpyOnDevice(int devIdx, void *dst, const void *src,
                                 size_t size, hipMemcpyKind kind) const {
  if (!available || !f_hipSetDevice || !f_hipMemcpy) {
    throw std::runtime_error("ROCmContext::memcpyOnDevice unavailable");
  }
  struct RestoreDeviceGuard {
    int origDev;
    ~RestoreDeviceGuard() {
      if (origDev >= 0 && f_hipSetDevice) {
        (void)f_hipSetDevice(origDev);
      }
    }
  } guard{selectedDeviceIndex};

  if (f_hipSetDevice(devIdx) != hipSuccess) {
    throw std::runtime_error("Failed to set HIP device for peer memcpy");
  }
  hipError_t err = f_hipMemcpy(dst, src, size, kind);
  if (err != hipSuccess) {
    throw std::runtime_error("hipMemcpy on peer device failed");
  }
}

void ROCmContext::memcpyPeerAsync(void *dst, int dstDev, const void *src,
                                  int srcDev, size_t size,
                                  hipStream_t stream) const {
  if (!available || !f_hipMemcpyPeerAsync) {
    throw std::runtime_error("hipMemcpyPeerAsync unavailable");
  }
  hipError_t err = f_hipMemcpyPeerAsync(dst, dstDev, src, srcDev, size, stream);
  if (err != hipSuccess) {
    throw std::runtime_error("hipMemcpyPeerAsync failed: " +
                             std::string(f_hipGetErrorString ? f_hipGetErrorString(err) : ""));
  }
}

