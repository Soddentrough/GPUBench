#include "RaySchedulingBench.h"
#include "AAAForestScene.h"
#include "IndoorAtriumScene.h"
#include "OutdoorLandscapeScene.h"
#include "ShowroomScene.h"
#include "core/RunnerAPI.h"
#include "core/VulkanContext.h"
#include "third_party/yyjson.h"
#include "utils/ImageExport.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <unistd.h>
#include <limits.h>
#endif

namespace {
std::filesystem::path getExecutableDirForAssets() {
#ifdef _WIN32
  char path[MAX_PATH];
  DWORD len = GetModuleFileNameA(NULL, path, MAX_PATH);
  if (len > 0 && len < MAX_PATH) {
    return std::filesystem::path(path).parent_path();
  }
#elif defined(__linux__)
  char result[PATH_MAX];
  ssize_t count = readlink("/proc/self/exe", result, PATH_MAX);
  if (count > 0 && count < PATH_MAX) {
    return std::filesystem::path(std::string(result, count)).parent_path();
  }
#endif
  return std::filesystem::current_path();
}

std::string resolveRendersDir() {
  std::error_code ec;
  if (std::filesystem::exists("renders", ec) ||
      std::filesystem::exists("CMakeLists.txt", ec) ||
      std::filesystem::exists("../CMakeLists.txt", ec)) {
    std::filesystem::create_directories("renders", ec);
    if (!ec) {
      std::string probePath = "renders/.write_probe";
      std::ofstream probe(probePath);
      if (probe.is_open()) {
        probe.close();
        std::filesystem::remove(probePath, ec);
        return "renders";
      }
    }
  }
#ifdef _WIN32
  if (const char *localAppData = std::getenv("LOCALAPPDATA")) {
    std::filesystem::path p = std::filesystem::path(localAppData) / "gpubench" / "renders";
    std::filesystem::create_directories(p, ec);
    if (!ec) return p.string();
  }
#else
  if (const char *xdgCache = std::getenv("XDG_CACHE_HOME")) {
    if (xdgCache[0] != '\0') {
      std::filesystem::path p = std::filesystem::path(xdgCache) / "gpubench" / "renders";
      std::filesystem::create_directories(p, ec);
      if (!ec) return p.string();
    }
  }
  if (const char *home = std::getenv("HOME")) {
    if (home[0] != '\0') {
      std::filesystem::path p = std::filesystem::path(home) / ".cache" / "gpubench" / "renders";
      std::filesystem::create_directories(p, ec);
      if (!ec) return p.string();
    }
  }
#endif
  std::filesystem::create_directories("renders", ec);
  return "renders";
}
} // namespace

std::string RaySchedulingBench::findModelPath(const std::string &modelName) const {
  std::filesystem::path exeDir = getExecutableDirForAssets();
  std::vector<std::filesystem::path> searchPaths = {
    std::filesystem::path("assets/models") / modelName,
    std::filesystem::path("../assets/models") / modelName,
    std::filesystem::path("../../assets/models") / modelName,
    exeDir / "assets" / "models" / modelName,
    exeDir / ".." / "assets" / "models" / modelName,
    exeDir / ".." / ".." / "assets" / "models" / modelName,
    exeDir / ".." / "share" / "gpubench" / "models" / modelName,
    exeDir / "share" / "gpubench" / "models" / modelName,
    std::filesystem::path("share/gpubench/models") / modelName,
    std::filesystem::path("/usr/share/gpubench/models") / modelName,
    std::filesystem::path("/usr/local/share/gpubench/models") / modelName
  };
  std::error_code ec;
  for (const auto &p : searchPaths) {
    if (std::filesystem::exists(p, ec)) {
      return p.string();
    }
  }
  return "";
}

#ifdef HAVE_VULKAN
void RaySchedulingBench::loadRTProcs(VkDevice device) {
  vkGetAccelerationStructureBuildSizesKHR_ptr =
      (PFN_vkGetAccelerationStructureBuildSizesKHR)vkGetDeviceProcAddr(
          device, "vkGetAccelerationStructureBuildSizesKHR");
  vkCreateAccelerationStructureKHR_ptr =
      (PFN_vkCreateAccelerationStructureKHR)vkGetDeviceProcAddr(
          device, "vkCreateAccelerationStructureKHR");
  vkCmdBuildAccelerationStructuresKHR_ptr =
      (PFN_vkCmdBuildAccelerationStructuresKHR)vkGetDeviceProcAddr(
          device, "vkCmdBuildAccelerationStructuresKHR");
  vkGetAccelerationStructureDeviceAddressKHR_ptr =
      (PFN_vkGetAccelerationStructureDeviceAddressKHR)vkGetDeviceProcAddr(
          device, "vkGetAccelerationStructureDeviceAddressKHR");
  vkDestroyAccelerationStructureKHR_ptr =
      (PFN_vkDestroyAccelerationStructureKHR)vkGetDeviceProcAddr(
          device, "vkDestroyAccelerationStructureKHR");
}

void RaySchedulingBench::buildAS() {
  VulkanContext *vContext = static_cast<VulkanContext *>(context);
  VkDevice device = vContext->getVulkanDevice();
  VkQueue queue = vContext->getComputeQueue();

  if (triangleBlas != VK_NULL_HANDLE) {
    if (vkDestroyAccelerationStructureKHR_ptr) {
      vkDestroyAccelerationStructureKHR_ptr(device, triangleBlas, nullptr);
    }
    triangleBlas = VK_NULL_HANDLE;
  }
  if (sceneTlas != VK_NULL_HANDLE) {
    if (vkDestroyAccelerationStructureKHR_ptr) {
      vkDestroyAccelerationStructureKHR_ptr(device, sceneTlas, nullptr);
    }
    sceneTlas = VK_NULL_HANDLE;
  }
  if (triangleBlasBuffer) {
    context->releaseBuffer(triangleBlasBuffer);
    triangleBlasBuffer = nullptr;
  }
  if (tlasBuffer) {
    context->releaseBuffer(tlasBuffer);
    tlasBuffer = nullptr;
  }
  if (instanceBuffer) {
    context->releaseBuffer(instanceBuffer);
    instanceBuffer = nullptr;
  }
  if (scratchBuffer) {
    context->releaseBuffer(scratchBuffer);
    scratchBuffer = nullptr;
  }

  ComputeBuffer posBuildBuffer = nullptr;
  VkDeviceAddress vAddr = 0;
  VkDeviceSize vStride = isGltf ? sizeof(GltfVertex) : (sizeof(float) * 3);
  if (isGltf && !compactBvhPositions.empty()) {
    posBuildBuffer = context->createBuffer(
        compactBvhPositions.size() * sizeof(float), compactBvhPositions.data());
    vAddr = vContext->getBufferDeviceAddress(posBuildBuffer);
    vStride = sizeof(float) * 3;
  } else {
    vAddr = vContext->getBufferDeviceAddress(vertexBuffer);
  }

  VkAccelerationStructureGeometryKHR triGeom{
      VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
  triGeom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
  triGeom.flags = 0;
  triGeom.geometry.triangles.sType =
      VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
  triGeom.geometry.triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
  triGeom.geometry.triangles.vertexData.deviceAddress = vAddr;
  triGeom.geometry.triangles.vertexStride = vStride;
  triGeom.geometry.triangles.maxVertex = numPrimitives * 3 - 1;
  triGeom.geometry.triangles.indexType = VK_INDEX_TYPE_NONE_KHR;

  VkAccelerationStructureBuildGeometryInfoKHR triBuildInfo{
      VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
  triBuildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
  triBuildInfo.flags =
      VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
  triBuildInfo.geometryCount = 1;
  triBuildInfo.pGeometries = &triGeom;
  triBuildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;

  uint32_t triMaxPrimCount = numPrimitives;
  VkAccelerationStructureBuildSizesInfoKHR triSizes{
      VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
  vkGetAccelerationStructureBuildSizesKHR_ptr(
      device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &triBuildInfo,
      &triMaxPrimCount, &triSizes);

  triangleBlasBuffer =
      context->createBuffer(triSizes.accelerationStructureSize);

  VkAccelerationStructureCreateInfoKHR triCreateInfo{
      VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
  triCreateInfo.buffer = vContext->getVkBuffer(triangleBlasBuffer);
  triCreateInfo.size = triSizes.accelerationStructureSize;
  triCreateInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
  vkCreateAccelerationStructureKHR_ptr(device, &triCreateInfo, nullptr,
                                       &triangleBlas);

  // TLAS Instance Setup
  VkAccelerationStructureDeviceAddressInfoKHR triAddrInfo{
      VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
  triAddrInfo.accelerationStructure = triangleBlas;
  VkDeviceAddress blasAddress =
      vkGetAccelerationStructureDeviceAddressKHR_ptr(device, &triAddrInfo);

  VkAccelerationStructureInstanceKHR instance{};
  instance.transform.matrix[0][0] = 1.0f;
  instance.transform.matrix[1][1] = 1.0f;
  instance.transform.matrix[2][2] = 1.0f;
  instance.mask = 0xFF;
  instance.flags =
      VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
  instance.accelerationStructureReference = blasAddress;

  instanceBuffer =
      context->createBuffer(sizeof(VkAccelerationStructureInstanceKHR), &instance);
  VkDeviceAddress instAddr = vContext->getBufferDeviceAddress(instanceBuffer);

  VkAccelerationStructureGeometryKHR tlasGeom{
      VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
  tlasGeom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
  tlasGeom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
  tlasGeom.geometry.instances.sType =
      VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
  tlasGeom.geometry.instances.arrayOfPointers = VK_FALSE;
  tlasGeom.geometry.instances.data.deviceAddress = instAddr;

  VkAccelerationStructureBuildGeometryInfoKHR tlasBuildInfo{
      VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
  tlasBuildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
  tlasBuildInfo.flags =
      VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
  tlasBuildInfo.geometryCount = 1;
  tlasBuildInfo.pGeometries = &tlasGeom;
  tlasBuildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;

  uint32_t tlasMaxPrimCount = 1;
  VkAccelerationStructureBuildSizesInfoKHR tlasSizes{
      VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
  vkGetAccelerationStructureBuildSizesKHR_ptr(
      device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &tlasBuildInfo,
      &tlasMaxPrimCount, &tlasSizes);

  tlasBuffer = context->createBuffer(tlasSizes.accelerationStructureSize);

  VkAccelerationStructureCreateInfoKHR tlasCreateInfo{
      VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
  tlasCreateInfo.buffer = vContext->getVkBuffer(tlasBuffer);
  tlasCreateInfo.size = tlasSizes.accelerationStructureSize;
  tlasCreateInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
  vkCreateAccelerationStructureKHR_ptr(device, &tlasCreateInfo, nullptr,
                                       &sceneTlas);

  size_t maxScratch = std::max(triSizes.buildScratchSize, tlasSizes.buildScratchSize);
  scratchBuffer = context->createBuffer(maxScratch);
  VkDeviceAddress scratchAddr = vContext->getBufferDeviceAddress(scratchBuffer);

  // Command Buffer for Building
  VkCommandPool tmpPool;
  VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  poolInfo.queueFamilyIndex = vContext->getComputeQueueFamilyIndex();
  vkCreateCommandPool(device, &poolInfo, nullptr, &tmpPool);

  VkCommandBuffer cmd;
  VkCommandBufferAllocateInfo cmdAlloc{
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cmdAlloc.commandPool = tmpPool;
  cmdAlloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cmdAlloc.commandBufferCount = 1;
  vkAllocateCommandBuffers(device, &cmdAlloc, &cmd);

  VkCommandBufferBeginInfo beginInfo{
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  vkBeginCommandBuffer(cmd, &beginInfo);

  triBuildInfo.dstAccelerationStructure = triangleBlas;
  triBuildInfo.scratchData.deviceAddress = scratchAddr;
  VkAccelerationStructureBuildRangeInfoKHR triRange{numPrimitives, 0, 0, 0};
  const VkAccelerationStructureBuildRangeInfoKHR *pTriRange = &triRange;
  vkCmdBuildAccelerationStructuresKHR_ptr(cmd, 1, &triBuildInfo, &pTriRange);

  vContext->cmdPipelineMemoryBarrier2(
      cmd,
      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
      VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR);

  tlasBuildInfo.dstAccelerationStructure = sceneTlas;
  tlasBuildInfo.scratchData.deviceAddress = scratchAddr;
  VkAccelerationStructureBuildRangeInfoKHR tlasRange{1, 0, 0, 0};
  const VkAccelerationStructureBuildRangeInfoKHR *pTlasRange = &tlasRange;
  vkCmdBuildAccelerationStructuresKHR_ptr(cmd, 1, &tlasBuildInfo, &pTlasRange);

  vkEndCommandBuffer(cmd);

  auto bvhT0 = std::chrono::high_resolution_clock::now();
  VkFence bvhFence = VK_NULL_HANDLE;
  VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  if (vkCreateFence(device, &fenceInfo, nullptr, &bvhFence) != VK_SUCCESS) {
    vkDestroyCommandPool(device, tmpPool, nullptr);
    throw std::runtime_error("Failed to create fence for AS build in RaySchedulingBench");
  }
  VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &cmd;
  VkResult subRes = VK_SUCCESS;
  {
    std::lock_guard<std::recursive_mutex> qlock(vContext->getQueueMutex());
    subRes = vkQueueSubmit(queue, 1, &submit, bvhFence);
  }
  VkResult waitRes = (subRes == VK_SUCCESS)
                         ? vkWaitForFences(device, 1, &bvhFence, VK_TRUE, UINT64_MAX)
                         : subRes;
  vkDestroyFence(device, bvhFence, nullptr);
  if (subRes != VK_SUCCESS || waitRes != VK_SUCCESS) {
    vkDestroyCommandPool(device, tmpPool, nullptr);
    throw std::runtime_error("Failed to build acceleration structures in RaySchedulingBench");
  }
  auto bvhT1 = std::chrono::high_resolution_clock::now();
  bvhBuildTimeMs = std::chrono::duration<double, std::milli>(bvhT1 - bvhT0).count();

  vkDestroyCommandPool(device, tmpPool, nullptr);
  if (posBuildBuffer) {
    context->releaseBuffer(posBuildBuffer);
    posBuildBuffer = nullptr;
  }
  if (scratchBuffer) {
    context->releaseBuffer(scratchBuffer);
    scratchBuffer = nullptr;
  }
}
#endif // HAVE_VULKAN

void RaySchedulingBench::RebuildAccelerationStructures() {
#ifdef HAVE_VULKAN
  buildAS();
#endif
}

bool RaySchedulingBench::IsSupported(const DeviceInfo &info,
                                   IComputeContext *computeContext) const {
  return info.rayTracingSupport &&
         (computeContext && computeContext->getBackend() == ComputeBackend::Vulkan);
}

void RaySchedulingBench::SetBounceDepth(uint32_t bounces) {
  bounceDepth = std::clamp(bounces, 2u, 8u);
#ifdef HAVE_VULKAN
  if (kernelBounce && kernelBounceTerminal) {
    rebuildBounceBatches();
    rebuildDGCBounceBatches();
  }
#endif
}

void RaySchedulingBench::rebuildBounceBatches() {
#ifdef HAVE_VULKAN
  bounceBatches.clear();
  bounceBatches.reserve(bounceDepth - 1u);
  for (uint32_t b = 2u; b <= bounceDepth; ++b) {
    uint32_t step = b - 2u;
    uint32_t inQ = step % 2u;
    uint32_t outQ = (b == bounceDepth) ? 0xFFFFFFFFu : ((step + 1u) % 2u);
    uint32_t offset = (16u + inQ) * sizeof(uint32_t) * 3;
    ComputeKernel kernel = (b == bounceDepth) ? kernelBounceTerminal : nullptr;

    struct {
      uint32_t inQueue;
      uint32_t outQueue;
      uint32_t bounceIndex;
      uint32_t seed;
      uint32_t maxQueueSize;
      uint32_t sceneType;
      uint32_t isGltf;
    } pcBounce{inQ, outQ, b, 1337u, bounceCapacity, (sceneType == SceneType::AAAOutdoorForest) ? 3u : ((sceneType == SceneType::OutdoorLandscape) ? 1u : ((sceneType == SceneType::IndoorAtrium) ? 2u : 0u)), isGltf ? 1u : 0u};

    std::vector<uint8_t> pcData(sizeof(pcBounce));
    std::memcpy(pcData.data(), &pcBounce, sizeof(pcBounce));
    bounceBatches.push_back({offset, pcData, kernel});
  }
#endif
}

void RaySchedulingBench::rebuildDGCBounceBatches() {
#ifdef HAVE_VULKAN
  if (!dgcSequenceBuffer || !context) return;
  VulkanContext *vContext = dynamic_cast<VulkanContext *>(context);
  if (!vContext || !vContext->isDGCSupported()) return;

  uint32_t sceneTypeVal = (sceneType == SceneType::AAAOutdoorForest) ? 3u : ((sceneType == SceneType::OutdoorLandscape) ? 1u : ((sceneType == SceneType::IndoorAtrium) ? 2u : 0u));
  uint32_t isGltfVal = isGltf ? 1u : 0u;

  for (uint32_t b = 2u; b <= bounceDepth; ++b) {
    uint32_t step = b - 2u;
    uint32_t inQ = step % 2u;
    uint32_t outQ = (b == bounceDepth) ? 0xFFFFFFFFu : ((step + 1u) % 2u);

    uint32_t pc[8] = {
        inQ,
        outQ,
        b,
        1337u,
        bounceCapacity,
        sceneTypeVal,
        isGltfVal,
        0u
    };

    uint32_t seqItem[12] = {
        0, // pipelineIndex
        pc[0], pc[1], pc[2], pc[3], pc[4], pc[5], pc[6], pc[7],
        0, 1, 1 // cmdX, cmdY, cmdZ
    };

    size_t offset = (16u + step) * sizeof(uint32_t) * 12;
    context->writeBuffer(dgcSequenceBuffer, offset, sizeof(seqItem), seqItem);
  }
#endif
}

std::string RaySchedulingBench::GetConfigName(uint32_t config_idx) const {
  switch (config_idx) {
  case 0:
    return "Stage: Material Shading (Megakernel)";
  case 1:
    return "Stage: Material Shading (Legacy Indirect)";
  case 2:
    return "Stage: Material Shading (DGC ExecutionSet)";
  case 3:
    return "Stage: Material Shading (RTP + SER)";
  case 4:
    return "Path Tracing (" + std::to_string(samplesPerPixel) + " SPP) (Megakernel)";
  case 5:
    return "Path Tracing (" + std::to_string(samplesPerPixel) + " SPP) (DGC)";
  case 6:
    return "Path Tracing (" + std::to_string(samplesPerPixel) + " SPP) (RTP + SER)";
  case 7:
    return "Path Tracing (16 SPP) (Megakernel)";
  case 8:
    return "Path Tracing (16 SPP) (DGC)";
  case 9:
    return "Primary Rays (Compute Megakernel)";
  case 10:
    return "Primary Rays (RTP)";
  case 11:
    return "Primary Rays (RTP + SER)";
  case 12:
    return "Incoherent Diffuse GI (Megakernel)";
  case 13:
    return "Incoherent Diffuse GI (DGC)";
  case 14:
    return "Stage: Multi-Light - 128 Lights (Megakernel)";
  case 15:
    return "Stage: Multi-Light - 128 Lights (DGC Light Binning)";
  case 16:
    return "Stage: Traversal Divergence - Alpha Cutout Geometry";
  case 17:
    return "Stage: BVH Traversal - Linear 1D Scanline";
  case 18:
    return "Stage: BVH Traversal - 2D Morton Z-Curve (8x4)";
  case 19:
    return "Stage: Queue Compaction - 128B Expanded Stream";
  case 20:
    return "Stage: Queue Compaction - 16B Wave Ballot Bins";
  default:
    return "Unknown";
  }
}

int32_t RaySchedulingBench::GetBaselineConfigIndex(uint32_t config_idx) const {
  switch (config_idx) {
  case 1:
  case 2:
  case 3:
    return 0;

  case 5:
  case 6:
    return 4;

  case 8:
    return 7;

  case 10:
  case 11:
    return 9;

  case 13:
    return 12;

  case 15:
    return 14;

  case 18:
    return 17;

  case 20:
    return 19;

  default:
    return -1;
  }
}

const char *RaySchedulingBench::GetSubCategory(uint32_t config_idx) const {
  if (config_idx <= 3u)
    return "Material Shading";
  if (config_idx >= 4u && config_idx <= 6u)
    return "Scene Path Tracing (Multi-Bounce)";
  if (config_idx == 7u || config_idx == 8u)
    return "Scene Path Tracing (16 SPP)";
  if (config_idx >= 9u && config_idx <= 11u)
    return "Scene Ray Tracing (PBR)";
  if (config_idx == 12u || config_idx == 13u)
    return "Incoherent Ray Tracing";
  if (config_idx == 14u || config_idx == 15u)
    return "Multi-Light Evaluation";
  if (config_idx == 16u)
    return "Alpha Cutout Divergence";
  if (config_idx == 17u || config_idx == 18u)
    return "Traversal Ordering & Coherence";
  if (config_idx == 19u || config_idx == 20u)
    return "Wavefront Stream Compaction";
  return "Pipeline Breakdown";
}

const char *RaySchedulingBench::GetDescription(uint32_t config_idx) const {
  if (config_idx <= 3u)
    return "Divergent 8-archetype PBR BSDF shading stage comparing monolithic Megakernel branching against 8x Legacy Indirect dispatches, single-call DGC ExecutionSet, and RTP+SER.";
  if (config_idx >= 4u && config_idx <= 8u)
    return "Multi-bounce Monte Carlo path tracing with 8-archetype BSDF divergence on every bounce, comparing Megakernel, RTP+SER, and decoupled Wavefront DGC ExecutionSet.";
  if (config_idx >= 9u && config_idx <= 11u)
    return "Primary ray cast and G-buffer normal evaluation comparing Compute Megakernel, Ray Tracing Pipeline (RTP), and RTP + SER.";
  if (config_idx == 12u || config_idx == 13u)
    return "4-bounce multi-bounce incoherent diffuse GI traversal comparing monolithic Megakernel against octant-sorted Wavefront DGC ping-pong queues.";
  if (config_idx == 14u || config_idx == 15u)
    return "Direct illumination across 128 stochastic lights comparing Megakernel evaluation against 16-bin octahedral normal-cone DGC.";
  if (config_idx == 16u)
    return "Alpha-cutout foliage traversal divergence measuring mid-traversal texture alpha evaluation overhead.";
  if (config_idx == 17u || config_idx == 18u)
    return "Screen-space ray launch ordering sensitivity (1D scanline vs. 2D Morton Z-order) on L1/L2 BVH cache locality.";
  if (config_idx == 19u || config_idx == 20u)
    return "Subgroup-ballot wavefront hit-record stream compaction throughput comparing 128B expanded hit records vs. 16B material-binned payloads.";
  return "Hardware ray tracing execution paradigm and scheduling microbenchmark.";
}

BenchmarkExplanation RaySchedulingBench::GetExplanation(uint32_t config_idx) const {
  switch (config_idx) {
  case 0u:
    return {
      "Traditional Megakernel material shading throughput when one monolithic shader branches across 8 distinct PBR material models (paint, subsurface, velvet, glass, rust, etc.).",
      "Shows SIMD thread divergence and register bloat in conventional RT engines where neighboring pixels hit completely different materials in the same wave.",
      "Single compute megakernel branching across 8 BSDF archetypes after ray hits in the active 3D scene."
    };
  case 1u:
    return {
      "Wavefront material sorting via 8 separate CPU-recorded vkCmdDispatchIndirect calls (one specialized shader per material).",
      "Eliminates shader branching divergence within waves, but pays CPU/driver indirect dispatch overhead for each material bucket.",
      "GPU classify/binning pass compacts hits into 8 material queues; CPU issues 8 separate vkCmdDispatchIndirect calls."
    };
  case 2u:
    return {
      "Wavefront material sorting via a single Device-Generated Commands (DGC) ExecutionSet call—GPU picks and launches only active material shaders.",
      "Best-case GPU-driven material shading for path-traced games: eliminates SIMD divergence AND eliminates per-material CPU dispatch overhead.",
      "GPU classify/resolve passes populate a DGC sequence buffer; single vkCmdExecuteGeneratedCommandsEXT dispatches specialized BSDF pipelines."
    };
  case 3u:
    return {
      "Hardware Ray Tracing Pipeline with Shader Execution Reordering (RTP + SER) grouping coherent material hits before shading.",
      "Tests whether GPU hardware/driver ray reordering reduces divergence in multi-material RT shading without refactoring into wavefront queues.",
      "VK_KHR_ray_tracing_pipeline with hitObjectReorderThreadNV/EXT sorting invocations by hit/material coherence."
    };
  case 4u:
    return {
      "Full multi-bounce path tracing frame throughput using a traditional monolithic Compute Megakernel (" + std::to_string(samplesPerPixel) + " SPP).",
      "Baseline for real-time path-traced games (Cyberpunk Overdrive / Portal RTX style)—combines ray traversal, bounce divergence, and multi-material shading in one kernel.",
      "Monolithic GL_EXT_ray_query compute path tracer running primary + multi-bounce indirect lighting at " + std::to_string(samplesPerPixel) + " SPP."
    };
  case 5u:
    return {
      "Full multi-bounce path tracing using decoupled Wavefront Intersect + 8-archetype DGC ExecutionSet Shading (" + std::to_string(samplesPerPixel) + " SPP).",
      "Models modern real-time wavefront path tracers: compacts active rays with 4-byte material indirection indices and dispatches specialized BSDF microkernels per bounce.",
      "Per-bounce Intersect -> Resolve -> 1x DGC ExecutionSet specialized BSDF Shade[0..7] -> compacted surviving ray queue (zero VRAM octant scatter)."
    };
  case 6u:
    return {
      "Full multi-bounce path tracing using Ray Tracing Pipeline + Shader Execution Reordering (RTP + SER) at " + std::to_string(samplesPerPixel) + " SPP.",
      "Compares hardware/driver SER ray reordering directly against Compute Megakernel and Wavefront DGC on full path-traced scenes.",
      "VK_KHR_ray_tracing_pipeline path tracer using invocation reordering between bounces and material shading."
    };
  case 7u:
    return {
      "Sustained 16-SPP multi-bounce Compute Megakernel path tracing—modeling high-quality photo-mode or offline-converged rendering.",
      "Measures long-running thermal/clock stability and pure path-tracing throughput without single-sample overhead.",
      "16-pass accumulated GL_EXT_ray_query compute megakernel path tracer."
    };
  case 8u:
    return {
      "Sustained 16-SPP multi-bounce Wavefront DGC ExecutionSet path tracing with 4-byte material index queues.",
      "Quantifies cumulative frame-time savings of decoupled material-specialized wavefront shading across 16 samples per pixel.",
      "16-pass accumulated decoupled Wavefront DGC ExecutionSet path tracer."
    };
  case 9u:
    return {
      "Coherent primary camera ray casting and G-buffer evaluation using inline Compute RayQuery (Megakernel).",
      "Baseline for hybrid ray-traced renderers or pure ray-cast visibility passes where rays start cleanly from the camera.",
      "Compute shader tracing coherent screen-space primary rays via GL_EXT_ray_query."
    };
  case 10u:
    return {
      "Coherent primary camera ray casting using the dedicated Vulkan Ray Tracing Pipeline (RTP).",
      "Compares fixed-stage RayGen/ClosestHit/Miss pipeline overhead vs. inline Compute RayQuery for primary visibility.",
      "VK_KHR_ray_tracing_pipeline (.rgen/.rchit/.rmiss) tracing screen-space primary camera rays."
    };
  case 11u:
    return {
      "Coherent primary ray casting with RTP + Shader Execution Reordering (SER) enabled.",
      "Measures the fixed reordering overhead (or pass-through cost) of SER on rays that are already spatially coherent.",
      "VK_KHR_ray_tracing_pipeline with SER reorder hint on primary camera rays."
    };
  case 12u:
    return {
      "4-bounce incoherent diffuse Global Illumination (GI) throughput using a monolithic Compute Megakernel.",
      "Models worst-case diffuse bounce divergence in RTGI/Lumen-style pipelines where hemisphere rays scatter wildly.",
      "Compute megakernel tracing 4 bounces of cosine-weighted diffuse GI rays across the 3D scene."
    };
  case 13u:
    return {
      "4-bounce incoherent diffuse GI throughput using octant-sorted Wavefront DGC ping-pong ray queues.",
      "Shows how much GI performance is recovered by sorting scattered diffuse rays into coherent directional octants before tracing.",
      "Wavefront DGC pipeline binning diffuse bounce rays into directional octants across 4 bounce passes."
    };
  case 14u:
    return {
      "Direct lighting evaluation across 128 dynamic lights using a monolithic Megakernel.",
      "Represents scenes with dense neon/city/torch lighting where naive shaders test or sample too many lights per hit.",
      "Compute megakernel evaluating 128 stochastic scene lights per visible surface hit."
    };
  case 15u:
    return {
      "Direct lighting across 128 lights using 16-bin octahedral normal-cone DGC light binning.",
      "Shows frame-time gains from GPU light culling/binning by surface orientation before running shadow/shading evaluation.",
      "GPU normal-cone classifier bins surface hits into 16 octahedral light groups dispatched via DGC."
    };
  case 16u:
    return {
      "Ray-tracing traversal slowdown caused by alpha-cutout foliage (leaves, grass, grates) requiring mid-traversal texture alpha lookups.",
      "Isolates real-world scene foliage traversal divergence in outdoor/forest scenes.",
      "Wavefront classify/trace pass evaluating mid-traversal alpha cutout geometry in the 3D scene."
    };
  case 17u:
    return {
      "BVH traversal speed when screen pixels launch rays in linear 1D scanline row order.",
      "Baseline ray launch pattern—adjacent threads span wide horizontal strips, reducing 2D spatial cache locality in BVH nodes.",
      "Compute ray-query traversal launching primary rays in linear 1D row-major screen coordinates."
    };
  case 18u:
    return {
      "BVH traversal speed when screen pixels launch rays in 2D Morton Z-order (8x4 tiles).",
      "Shows rendering engineers how swizzling ray launch order into 2D tiles improves L1/L2 BVH cache hit rates on coherent rays.",
      "Compute ray-query traversal launching identical primary rays mapped through an 8x4 2D Morton Z-curve."
    };
  case 19u:
    return {
      "Wavefront hit-record stream compaction throughput when writing large 128-byte expanded hit structs.",
      "Measures VRAM bandwidth pressure of heavy hit-record compaction in wavefront path tracers.",
      "Subgroup-ballot compaction kernel writing 128-byte expanded hit payloads into VRAM queues."
    };
  case 20u:
    return {
      "Wavefront hit-record stream compaction throughput using compact 16-byte material-binned records.",
      "Shows engineers how shrinking hit queue records from 128B to 16B accelerates wavefront sorting and cuts memory traffic.",
      "Subgroup-ballot compaction kernel packing compact 16-byte hit records into material-binned queues."
    };
  default:
    return {
      GetDescription(config_idx),
      "Evaluates ray-tracing scheduling and wavefront execution efficiency.",
      "Vulkan ray tracing scheduling benchmark across 3D PBR scenes."
    };
  }
}

std::string RaySchedulingBench::GetConfigCaveat(uint32_t config_idx) const {
  if (isSERConfigIdx(config_idx) && serEmulated) {
    return "Driver exposes VK_EXT_ray_tracing_invocation_reorder, but hardware reordering hint is NONE (pass-through / no dedicated hardware SER unit)";
  }
  return "";
}

std::string RaySchedulingBench::GetConfigCaveat(
    uint32_t config_idx, const DeviceInfo &info,
    IComputeContext *context) const {
  if (isSERConfigIdx(config_idx)) {
    bool driverSer = info.serSupported;
    bool hwSer = info.serHardwareSupported;
#ifdef HAVE_VULKAN
    if (context && context->getBackend() == ComputeBackend::Vulkan) {
      const VulkanContext *vc = static_cast<const VulkanContext *>(context);
      driverSer = vc->isSERSupported();
      hwSer = vc->isSERHardwareSupported();
    }
#endif
    if (serEmulated || (driverSer && !hwSer)) {
      return "Driver exposes VK_EXT_ray_tracing_invocation_reorder, but hardware reordering hint is NONE (pass-through / no dedicated hardware SER unit)";
    }
  }
  return GetConfigCaveat(config_idx);
}

int RaySchedulingBench::GetSortWeight(uint32_t config_idx) const {
  if (config_idx == 17u) return 608;
  if (config_idx == 18u) return 609;
  if (config_idx == 19u) return 610;
  if (config_idx == 20u) return 611;

  int sceneBase = 620;
  if (sceneType == SceneType::Showroom) sceneBase = 620;
  else if (sceneType == SceneType::IndoorAtrium) sceneBase = 660;
  else if (sceneType == SceneType::OutdoorLandscape) sceneBase = 700;
  else if (sceneType == SceneType::AAAOutdoorForest) sceneBase = 740;

  if (config_idx == 9u) return sceneBase + 0;
  if (config_idx == 10u) return sceneBase + 1;
  if (config_idx == 11u) return sceneBase + 2;
  if (config_idx >= 4u && config_idx <= 6u) return sceneBase + 5 + static_cast<int>(config_idx - 4u);
  if (config_idx == 7u) return sceneBase + 9;
  if (config_idx == 8u) return sceneBase + 10;
  if (config_idx == 14u || config_idx == 15u) return sceneBase + 19 + static_cast<int>(config_idx - 14u);
  if (config_idx <= 3u) return sceneBase + 22 + static_cast<int>(config_idx);
  if (config_idx == 12u || config_idx == 13u) return sceneBase + 26 + static_cast<int>(config_idx - 12u);
  if (config_idx == 16u) return sceneBase + 29;
  return sceneBase + 30 + static_cast<int>(config_idx);
}

void RaySchedulingBench::Setup(IComputeContext &context_ref,
                             const std::string &kernel_dir) {
  this->context = &context_ref;
  this->cachedKernelDir = kernel_dir;
  VulkanContext *vContext = dynamic_cast<VulkanContext *>(&context_ref);
  if (!vContext)
    throw std::runtime_error("RaySchedulingBench requires VulkanContext");

#ifdef HAVE_VULKAN
  materialBatches.clear();
  materialBatchesBreakdown.clear();
  bounceBatches.clear();
  octantBatches.clear();
  dgcBounceBatches.clear();

  loadRTProcs(vContext->getVulkanDevice());

  if (getenv("GPUBENCH_DUMP_RENDERS")) {
    dumpRenders = true;
  }
  captureFramebuffer = false;
  rng.seed(1337u);
  isDGCAvailable = false;
  isDGCExecutionSetAvailable = false;

  for (uint32_t c = 0; c < kNumConfigs; ++c) {
    lastCompletedPasses[c] = 1;
    unsupportedConfig[c] = false;
    unsupportedReason[c].clear();
  }
  lastCompletedPasses[7] = 16;
  lastCompletedPasses[8] = 16;
  lastRunConfig = 0xFFFFFFFFu;
  lastDgcDumpFlag = 0xFFFFFFFFu;

  rayCount = renderWidth * renderHeight;
  octantCapacity = std::max(1024u, rayCount);
  materialCapacity = rayCount;
  bounceCapacity = std::max(1024u, rayCount / 2u);
  queueCapacity = materialCapacity;
  resultBuffer = context->createBuffer(sizeof(uint32_t) * 4);
  uint32_t zeros[4] = {0, 0, 0, 0};
  context->writeBuffer(resultBuffer, 0, sizeof(zeros), zeros);

  // Allocate RGBA32F framebuffers for visual verification
  fbTraditional = context->createBuffer(rayCount * sizeof(float) * 4);
  fbWorkList = context->createBuffer(rayCount * sizeof(float) * 4);

  // WorkList storage buffer: 4096 uint header (16KB) with 256B strided counters + 16 * maxCapacity * 16B records
  constexpr size_t kWorkListHeaderUints = 4096;
  uint32_t maxCapacity = std::max(rayCount, materialCapacity);
  size_t workListSize = sizeof(uint32_t) * kWorkListHeaderUints + (size_t)16 * maxCapacity * sizeof(float) * 4;
  workListBuffer = context->createBuffer(workListSize);
  std::vector<uint32_t> initialCounters(kWorkListHeaderUints, 0);
  context->writeBuffer(workListBuffer, 0, initialCounters.size() * sizeof(uint32_t), initialCounters.data());

  // Indirect dispatch commands: 32 * VkDispatchIndirectCommand (384B)
  size_t indirectSize = sizeof(uint32_t) * 3 * 32;
  indirectBuffer = context->createBuffer(indirectSize);

  // Multi-Object Realistic Geometry based on SceneType (Showroom Studio vs. Indoor Atrium vs. Outdoor Landscape)
  isGltf = false;
  compactBvhPositions.clear();
  std::vector<float> vertices;

  if (sceneType == SceneType::IndoorAtrium) {
    std::string modelPath = findModelPath("sponza.glb");
    std::string err;
    if (!modelPath.empty() && gltfScene.loadFromFile(modelPath, err)) {
      isGltf = true;
      auto unrolled = gltfScene.getUnrolledVertices();
      vertices.resize(unrolled.size() * 12);
      std::memcpy(vertices.data(), unrolled.data(), unrolled.size() * sizeof(GltfVertex));
      numPrimitives = gltfScene.getTriangleCount();
      if (context && context->isVerbose()) {
        std::cout << "\r\033[K[RayScheduling] Loaded glTF PBR scene: " << modelPath
                  << " (" << numPrimitives << " triangles, "
                  << gltfScene.getMaterials().size() << " materials, "
                  << gltfScene.getTextures().size() << " textures)" << std::endl;
      }
    } else {
      if (!modelPath.empty()) {
        std::cerr << "\r\033[K[RayScheduling] Warning: Failed to load " << modelPath << ": " << err << std::endl;
      }
      vertices = IndoorAtriumScene::buildIndoorAtriumMesh();
      numPrimitives = static_cast<uint32_t>(vertices.size() / 9);
    }
  } else if (sceneType == SceneType::Showroom) {
    std::string modelPath = findModelPath("toycar.glb");
    std::string err;
    if (!modelPath.empty() && gltfScene.loadFromFile(modelPath, err)) {
      isGltf = true;
      auto unrolled = gltfScene.getUnrolledVertices();
      vertices.resize(unrolled.size() * 12);
      std::memcpy(vertices.data(), unrolled.data(), unrolled.size() * sizeof(GltfVertex));
      numPrimitives = gltfScene.getTriangleCount();
      if (context && context->isVerbose()) {
        std::cout << "\r\033[K[RayScheduling] Loaded glTF PBR scene: " << modelPath
                  << " (" << numPrimitives << " triangles, "
                  << gltfScene.getMaterials().size() << " materials, "
                  << gltfScene.getTextures().size() << " textures)" << std::endl;
      }
    } else {
      if (!modelPath.empty()) {
        std::cerr << "[RayScheduling] Warning: Failed to load " << modelPath << ": " << err << std::endl;
      }
      ShowroomScene::buildShowroomScene(vertices);
      numPrimitives = static_cast<uint32_t>(vertices.size() / 9);
    }
  } else if (sceneType == SceneType::AAAOutdoorForest) {
    isGltf = true;
    std::vector<uint32_t> triMats;
    AAAForestScene::buildForestMesh(vertices, triMats);
    numPrimitives = static_cast<uint32_t>(vertices.size() / 36);
    if (context && context->isVerbose()) {
      std::cout << "[RayScheduling] Generated high-density Open-World Forest scene: " << numPrimitives
                << " triangles (woodland terrain, 350 multi-tiered pines, 180 birches, 3500 fern clumps, 2500 shrubs, 180 nurse logs, 600 boulders)"
                << std::endl;
    }

    std::vector<GltfMaterial> natureMats(8);
    // Mat 0: Leaves & Needles
    natureMats[0].baseColorFactor[0] = 0.12f; natureMats[0].baseColorFactor[1] = 0.42f; natureMats[0].baseColorFactor[2] = 0.15f; natureMats[0].baseColorFactor[3] = 1.0f;
    natureMats[0].roughnessFactor = 0.45f; natureMats[0].metallicFactor = 0.0f; natureMats[0].transmissionFactor = 0.45f;
    natureMats[0].alphaMode = 1u; natureMats[0].alphaCutoff = 0.5f; natureMats[0].archetype = 0u;
    natureMats[0].baseColorTexIdx = -1; natureMats[0].normalTexIdx = -1; natureMats[0].metallicRoughnessTexIdx = -1; natureMats[0].occlusionTexIdx = -1;
    // Mat 1: Bark & Roots
    natureMats[1].baseColorFactor[0] = 0.28f; natureMats[1].baseColorFactor[1] = 0.18f; natureMats[1].baseColorFactor[2] = 0.12f; natureMats[1].baseColorFactor[3] = 1.0f;
    natureMats[1].roughnessFactor = 0.85f; natureMats[1].metallicFactor = 0.0f; natureMats[1].archetype = 1u;
    natureMats[1].baseColorTexIdx = -1; natureMats[1].normalTexIdx = -1; natureMats[1].metallicRoughnessTexIdx = -1; natureMats[1].occlusionTexIdx = -1;
    // Mat 2: Granite Cliffs & Boulders
    natureMats[2].baseColorFactor[0] = 0.38f; natureMats[2].baseColorFactor[1] = 0.39f; natureMats[2].baseColorFactor[2] = 0.42f; natureMats[2].baseColorFactor[3] = 1.0f;
    natureMats[2].roughnessFactor = 0.90f; natureMats[2].metallicFactor = 0.0f; natureMats[2].archetype = 2u;
    natureMats[2].baseColorTexIdx = -1; natureMats[2].normalTexIdx = -1; natureMats[2].metallicRoughnessTexIdx = -1; natureMats[2].occlusionTexIdx = -1;
    // Mat 3: Topsoil & Mud
    natureMats[3].baseColorFactor[0] = 0.30f; natureMats[3].baseColorFactor[1] = 0.22f; natureMats[3].baseColorFactor[2] = 0.16f; natureMats[3].baseColorFactor[3] = 1.0f;
    natureMats[3].roughnessFactor = 0.95f; natureMats[3].metallicFactor = 0.0f; natureMats[3].archetype = 3u;
    natureMats[3].baseColorTexIdx = -1; natureMats[3].normalTexIdx = -1; natureMats[3].metallicRoughnessTexIdx = -1; natureMats[3].occlusionTexIdx = -1;
    // Mat 4: Grass & Ferns
    natureMats[4].baseColorFactor[0] = 0.22f; natureMats[4].baseColorFactor[1] = 0.48f; natureMats[4].baseColorFactor[2] = 0.18f; natureMats[4].baseColorFactor[3] = 1.0f;
    natureMats[4].roughnessFactor = 0.60f; natureMats[4].metallicFactor = 0.0f;
    natureMats[4].alphaMode = 1u; natureMats[4].alphaCutoff = 0.5f; natureMats[4].archetype = 4u;
    natureMats[4].baseColorTexIdx = -1; natureMats[4].normalTexIdx = -1; natureMats[4].metallicRoughnessTexIdx = -1; natureMats[4].occlusionTexIdx = -1;
    // Mat 5: River Water Surface & Bathymetry
    natureMats[5].baseColorFactor[0] = 0.02f; natureMats[5].baseColorFactor[1] = 0.08f; natureMats[5].baseColorFactor[2] = 0.12f; natureMats[5].baseColorFactor[3] = 0.65f;
    natureMats[5].roughnessFactor = 0.02f; natureMats[5].metallicFactor = 0.0f; natureMats[5].transmissionFactor = 0.92f; natureMats[5].ior = 1.333f; natureMats[5].archetype = 5u;
    natureMats[5].baseColorTexIdx = -1; natureMats[5].normalTexIdx = -1; natureMats[5].metallicRoughnessTexIdx = -1; natureMats[5].occlusionTexIdx = -1;
    // Mat 6: Alpine Snow & Frost
    natureMats[6].baseColorFactor[0] = 0.92f; natureMats[6].baseColorFactor[1] = 0.95f; natureMats[6].baseColorFactor[2] = 0.98f; natureMats[6].baseColorFactor[3] = 1.0f;
    natureMats[6].roughnessFactor = 0.30f; natureMats[6].metallicFactor = 0.0f; natureMats[6].archetype = 6u;
    natureMats[6].baseColorTexIdx = -1; natureMats[6].normalTexIdx = -1; natureMats[6].metallicRoughnessTexIdx = -1; natureMats[6].occlusionTexIdx = -1;
    // Mat 7: Weathered Timber & Stone
    natureMats[7].baseColorFactor[0] = 0.45f; natureMats[7].baseColorFactor[1] = 0.38f; natureMats[7].baseColorFactor[2] = 0.32f; natureMats[7].baseColorFactor[3] = 1.0f;
    natureMats[7].roughnessFactor = 0.75f; natureMats[7].metallicFactor = 0.05f; natureMats[7].archetype = 7u;
    natureMats[7].baseColorTexIdx = -1; natureMats[7].normalTexIdx = -1; natureMats[7].metallicRoughnessTexIdx = -1; natureMats[7].occlusionTexIdx = -1;

    materialBuffer = context->createBuffer(natureMats.size() * sizeof(GltfMaterial), natureMats.data());
    triangleMaterialBuffer = context->createBuffer(triMats.size() * sizeof(uint32_t), triMats.data());
    GltfTextureHeader dummyHeader{};
    texHeaderBuffer = context->createBuffer(sizeof(GltfTextureHeader), &dummyHeader);
    uint32_t dummyPixel = 0xFFFFFFFFu;
    texPixelBuffer = context->createBuffer(sizeof(uint32_t), &dummyPixel);
  } else {
    // Outdoor Landscape
    vertices = OutdoorLandscapeScene::buildOutdoorLandscapeMesh();
    numPrimitives = static_cast<uint32_t>(vertices.size() / 9);
  }

  if (isGltf && vertices.size() >= static_cast<size_t>(numPrimitives) * 36u) {
    const size_t numVerts = static_cast<size_t>(numPrimitives) * 3u;
    compactBvhPositions.resize(numVerts * 3u);
    for (size_t vi = 0; vi < numVerts; ++vi) {
      compactBvhPositions[vi * 3u + 0u] = vertices[vi * 12u + 0u];
      compactBvhPositions[vi * 3u + 1u] = vertices[vi * 12u + 1u];
      compactBvhPositions[vi * 3u + 2u] = vertices[vi * 12u + 2u];
    }
  }

  vertexBuffer =
      context->createBuffer(vertices.size() * sizeof(float), vertices.data());

  if (sceneType != SceneType::AAAOutdoorForest) {
    if (isGltf) {
      const auto &mats = gltfScene.getMaterials();
      materialBuffer = context->createBuffer(mats.size() * sizeof(GltfMaterial), mats.data());

      const auto &triMats = gltfScene.getTriangleMaterials();
      triangleMaterialBuffer = context->createBuffer(triMats.size() * sizeof(uint32_t), triMats.data());

      const auto &headers = gltfScene.getTextureHeaders();
      texHeaderBuffer = context->createBuffer(headers.size() * sizeof(GltfTextureHeader), headers.data());

      const auto &pixels = gltfScene.getPackedPixels();
      texPixelBuffer = context->createBuffer(pixels.size() * sizeof(uint32_t), pixels.data());
    } else {
      GltfMaterial dummyMat{};
      materialBuffer = context->createBuffer(sizeof(GltfMaterial), &dummyMat);
      uint32_t dummyTriMat = 0;
      triangleMaterialBuffer = context->createBuffer(sizeof(uint32_t), &dummyTriMat);
      GltfTextureHeader dummyHeader{};
      texHeaderBuffer = context->createBuffer(sizeof(GltfTextureHeader), &dummyHeader);
      uint32_t dummyPixel = 0xFFFFFFFFu;
      texPixelBuffer = context->createBuffer(sizeof(uint32_t), &dummyPixel);
    }
  }

  buildAS();

  std::filesystem::path kdir(kernel_dir);
  auto findShader = [&](const std::string &primary, const std::string &fallback) {
    if (std::filesystem::exists(kdir / "vulkan" / primary) ||
        std::filesystem::exists(kdir / "vulkan" / (primary + ".spv"))) {
      return (kdir / "vulkan" / primary).string();
    }
    return (kdir / "vulkan" / fallback).string();
  };

  kernelTraditional = vContext->createKernel(
      findShader("rt_scheduling_traditional_megakernel.comp", "rt_scheduling_traditional.comp"), "main", 8);
  vContext->setKernelAS(kernelTraditional, 0, (AccelerationStructure)sceneTlas);
  vContext->setKernelArg(kernelTraditional, 1, resultBuffer);
  vContext->setKernelArg(kernelTraditional, 2, fbTraditional);
  vContext->setKernelArg(kernelTraditional, 3, vertexBuffer);
  vContext->setKernelArg(kernelTraditional, 4, materialBuffer);
  vContext->setKernelArg(kernelTraditional, 5, triangleMaterialBuffer);
  vContext->setKernelArg(kernelTraditional, 6, texHeaderBuffer);
  vContext->setKernelArg(kernelTraditional, 7, texPixelBuffer);

  for (uint32_t m : {0u, 1u, 2u, 3u, 4u, 7u, 11u}) {
    kernelTraditionalSpecialized[m] = vContext->createKernelWithSpec(
        findShader("rt_scheduling_traditional_megakernel.comp", "rt_scheduling_traditional.comp"), "main", 8, 0, m);
    vContext->setKernelAS(kernelTraditionalSpecialized[m], 0, (AccelerationStructure)sceneTlas);
    vContext->setKernelArg(kernelTraditionalSpecialized[m], 1, resultBuffer);
    vContext->setKernelArg(kernelTraditionalSpecialized[m], 2, fbTraditional);
    vContext->setKernelArg(kernelTraditionalSpecialized[m], 3, vertexBuffer);
    vContext->setKernelArg(kernelTraditionalSpecialized[m], 4, materialBuffer);
    vContext->setKernelArg(kernelTraditionalSpecialized[m], 5, triangleMaterialBuffer);
    vContext->setKernelArg(kernelTraditionalSpecialized[m], 6, texHeaderBuffer);
    vContext->setKernelArg(kernelTraditionalSpecialized[m], 7, texPixelBuffer);
  }

  kernelClassify = vContext->createKernel(
      findShader("rt_scheduling_device_generated_commands_classify.comp", "rt_scheduling_worklist_classify.comp"), "main", 10);
  vContext->setKernelAS(kernelClassify, 0, (AccelerationStructure)sceneTlas);
  vContext->setKernelArg(kernelClassify, 1, resultBuffer);
  vContext->setKernelArg(kernelClassify, 2, workListBuffer);
  vContext->setKernelArg(kernelClassify, 3, indirectBuffer);
  vContext->setKernelArg(kernelClassify, 4, fbWorkList);
  vContext->setKernelArg(kernelClassify, 5, vertexBuffer);
  vContext->setKernelArg(kernelClassify, 6, materialBuffer);
  vContext->setKernelArg(kernelClassify, 7, triangleMaterialBuffer);
  vContext->setKernelArg(kernelClassify, 8, texHeaderBuffer);
  vContext->setKernelArg(kernelClassify, 9, texPixelBuffer);

  for (uint32_t m : {1u, 2u, 8u}) {
    kernelClassifySpecialized[m] = vContext->createKernelWithSpec(
        findShader("rt_scheduling_device_generated_commands_classify.comp", "rt_scheduling_worklist_classify.comp"), "main", 10, 0, m);
    vContext->setKernelAS(kernelClassifySpecialized[m], 0, (AccelerationStructure)sceneTlas);
    vContext->setKernelArg(kernelClassifySpecialized[m], 1, resultBuffer);
    vContext->setKernelArg(kernelClassifySpecialized[m], 2, workListBuffer);
    vContext->setKernelArg(kernelClassifySpecialized[m], 3, indirectBuffer);
    vContext->setKernelArg(kernelClassifySpecialized[m], 4, fbWorkList);
    vContext->setKernelArg(kernelClassifySpecialized[m], 5, vertexBuffer);
    vContext->setKernelArg(kernelClassifySpecialized[m], 6, materialBuffer);
    vContext->setKernelArg(kernelClassifySpecialized[m], 7, triangleMaterialBuffer);
    vContext->setKernelArg(kernelClassifySpecialized[m], 8, texHeaderBuffer);
    vContext->setKernelArg(kernelClassifySpecialized[m], 9, texPixelBuffer);
  }

  kernelMaterial = vContext->createKernel(
      findShader("rt_scheduling_device_generated_commands_material.comp", "rt_scheduling_worklist_material.comp"), "main", 9);
  vContext->setKernelAS(kernelMaterial, 0, (AccelerationStructure)sceneTlas);
  vContext->setKernelArg(kernelMaterial, 1, resultBuffer);
  vContext->setKernelArg(kernelMaterial, 2, workListBuffer);
  vContext->setKernelArg(kernelMaterial, 3, fbWorkList);
  vContext->setKernelArg(kernelMaterial, 4, vertexBuffer);
  vContext->setKernelArg(kernelMaterial, 5, materialBuffer);
  vContext->setKernelArg(kernelMaterial, 6, triangleMaterialBuffer);
  vContext->setKernelArg(kernelMaterial, 7, texHeaderBuffer);
  vContext->setKernelArg(kernelMaterial, 8, texPixelBuffer);

  kernelMaterialGltf = vContext->createKernelWithSpec(
      findShader("rt_scheduling_device_generated_commands_material.comp", "rt_scheduling_worklist_material.comp"), "main", 9, 0, 9u);
  vContext->setKernelAS(kernelMaterialGltf, 0, (AccelerationStructure)sceneTlas);
  vContext->setKernelArg(kernelMaterialGltf, 1, resultBuffer);
  vContext->setKernelArg(kernelMaterialGltf, 2, workListBuffer);
  vContext->setKernelArg(kernelMaterialGltf, 3, fbWorkList);
  vContext->setKernelArg(kernelMaterialGltf, 4, vertexBuffer);
  vContext->setKernelArg(kernelMaterialGltf, 5, materialBuffer);
  vContext->setKernelArg(kernelMaterialGltf, 6, triangleMaterialBuffer);
  vContext->setKernelArg(kernelMaterialGltf, 7, texHeaderBuffer);
  vContext->setKernelArg(kernelMaterialGltf, 8, texPixelBuffer);

  kernelMaterialProcedural = vContext->createKernelWithSpec(
      findShader("rt_scheduling_device_generated_commands_material.comp", "rt_scheduling_worklist_material.comp"), "main", 9, 0, 10u);
  vContext->setKernelAS(kernelMaterialProcedural, 0, (AccelerationStructure)sceneTlas);
  vContext->setKernelArg(kernelMaterialProcedural, 1, resultBuffer);
  vContext->setKernelArg(kernelMaterialProcedural, 2, workListBuffer);
  vContext->setKernelArg(kernelMaterialProcedural, 3, fbWorkList);
  vContext->setKernelArg(kernelMaterialProcedural, 4, vertexBuffer);
  vContext->setKernelArg(kernelMaterialProcedural, 5, materialBuffer);
  vContext->setKernelArg(kernelMaterialProcedural, 6, triangleMaterialBuffer);
  vContext->setKernelArg(kernelMaterialProcedural, 7, texHeaderBuffer);
  vContext->setKernelArg(kernelMaterialProcedural, 8, texPixelBuffer);

  for (uint32_t arch = 0; arch < 8; ++arch) {
    kernelMaterialSpecialized[arch] = vContext->createKernelWithSpec(
        findShader("rt_scheduling_device_generated_commands_material.comp", "rt_scheduling_worklist_material.comp"), "main", 9, 0, arch);
    vContext->setKernelAS(kernelMaterialSpecialized[arch], 0, (AccelerationStructure)sceneTlas);
    vContext->setKernelArg(kernelMaterialSpecialized[arch], 1, resultBuffer);
    vContext->setKernelArg(kernelMaterialSpecialized[arch], 2, workListBuffer);
    vContext->setKernelArg(kernelMaterialSpecialized[arch], 3, fbWorkList);
    vContext->setKernelArg(kernelMaterialSpecialized[arch], 4, vertexBuffer);
    vContext->setKernelArg(kernelMaterialSpecialized[arch], 5, materialBuffer);
    vContext->setKernelArg(kernelMaterialSpecialized[arch], 6, triangleMaterialBuffer);
    vContext->setKernelArg(kernelMaterialSpecialized[arch], 7, texHeaderBuffer);
    vContext->setKernelArg(kernelMaterialSpecialized[arch], 8, texPixelBuffer);
  }
  kernelBounce = vContext->createKernel(
      findShader("rt_scheduling_device_generated_commands_bounce.comp", "rt_scheduling_worklist_bounce.comp"), "main", 9);
  vContext->setKernelAS(kernelBounce, 0, (AccelerationStructure)sceneTlas);
  vContext->setKernelArg(kernelBounce, 1, resultBuffer);
  vContext->setKernelArg(kernelBounce, 2, workListBuffer);
  vContext->setKernelArg(kernelBounce, 3, vertexBuffer);
  vContext->setKernelArg(kernelBounce, 4, materialBuffer);
  vContext->setKernelArg(kernelBounce, 5, triangleMaterialBuffer);
  vContext->setKernelArg(kernelBounce, 6, texHeaderBuffer);
  vContext->setKernelArg(kernelBounce, 7, texPixelBuffer);
  vContext->setKernelArg(kernelBounce, 8, fbWorkList);

  kernelBounceTerminal = vContext->createKernelWithSpec(
      findShader("rt_scheduling_device_generated_commands_bounce.comp", "rt_scheduling_worklist_bounce.comp"), "main", 9, 0, 1u);
  vContext->setKernelAS(kernelBounceTerminal, 0, (AccelerationStructure)sceneTlas);
  vContext->setKernelArg(kernelBounceTerminal, 1, resultBuffer);
  vContext->setKernelArg(kernelBounceTerminal, 2, workListBuffer);
  vContext->setKernelArg(kernelBounceTerminal, 3, vertexBuffer);
  vContext->setKernelArg(kernelBounceTerminal, 4, materialBuffer);
  vContext->setKernelArg(kernelBounceTerminal, 5, triangleMaterialBuffer);
  vContext->setKernelArg(kernelBounceTerminal, 6, texHeaderBuffer);
  vContext->setKernelArg(kernelBounceTerminal, 7, texPixelBuffer);
  vContext->setKernelArg(kernelBounceTerminal, 8, fbWorkList);

  kernelBounceGiNonTerm = vContext->createKernelWithSpec(
      findShader("rt_scheduling_device_generated_commands_bounce.comp", "rt_scheduling_worklist_bounce.comp"), "main", 9, 0, 2u);
  vContext->setKernelAS(kernelBounceGiNonTerm, 0, (AccelerationStructure)sceneTlas);
  vContext->setKernelArg(kernelBounceGiNonTerm, 1, resultBuffer);
  vContext->setKernelArg(kernelBounceGiNonTerm, 2, workListBuffer);
  vContext->setKernelArg(kernelBounceGiNonTerm, 3, vertexBuffer);
  vContext->setKernelArg(kernelBounceGiNonTerm, 4, materialBuffer);
  vContext->setKernelArg(kernelBounceGiNonTerm, 5, triangleMaterialBuffer);
  vContext->setKernelArg(kernelBounceGiNonTerm, 6, texHeaderBuffer);
  vContext->setKernelArg(kernelBounceGiNonTerm, 7, texPixelBuffer);
  vContext->setKernelArg(kernelBounceGiNonTerm, 8, fbWorkList);

  kernelBounceOctant = vContext->createKernelWithSpec(
      findShader("rt_scheduling_device_generated_commands_bounce.comp", "rt_scheduling_worklist_bounce.comp"), "main", 9, 0, 3u);
  vContext->setKernelAS(kernelBounceOctant, 0, (AccelerationStructure)sceneTlas);
  vContext->setKernelArg(kernelBounceOctant, 1, resultBuffer);
  vContext->setKernelArg(kernelBounceOctant, 2, workListBuffer);
  vContext->setKernelArg(kernelBounceOctant, 3, vertexBuffer);
  vContext->setKernelArg(kernelBounceOctant, 4, materialBuffer);
  vContext->setKernelArg(kernelBounceOctant, 5, triangleMaterialBuffer);
  vContext->setKernelArg(kernelBounceOctant, 6, texHeaderBuffer);
  vContext->setKernelArg(kernelBounceOctant, 7, texPixelBuffer);
  vContext->setKernelArg(kernelBounceOctant, 8, fbWorkList);
  kernelReset = vContext->createKernel(
      (kdir / "vulkan" / "rt_scheduling_reset.comp").string(), "main", 2);
  vContext->setKernelArg(kernelReset, 0, workListBuffer);
  vContext->setKernelArg(kernelReset, 1, indirectBuffer);

  // Allocate DGC buffers
  dgcSequenceCountBuffer = context->createBuffer(64);
  uint32_t zeroCount = 0;
  context->writeBuffer(dgcSequenceCountBuffer, 0, sizeof(zeroCount), &zeroCount);

  size_t dgcSeqSize = sizeof(uint32_t) * 12 * 64; // 3072 bytes (32 templates + 32 compacted)
  dgcSequenceBuffer = context->createBuffer(dgcSeqSize);

  kernelResolve = vContext->createKernel(
      (kdir / "vulkan" / "rt_scheduling_resolve.comp").string(), "main", 4);
  vContext->setKernelArg(kernelResolve, 0, workListBuffer);
  vContext->setKernelArg(kernelResolve, 1, indirectBuffer);
  vContext->setKernelArg(kernelResolve, 2, dgcSequenceCountBuffer);
  vContext->setKernelArg(kernelResolve, 3, dgcSequenceBuffer);

  kernelMultiLight = vContext->createKernel(
      findShader("rt_scheduling_device_generated_commands_light.comp", "rt_scheduling_device_generated_commands_light.comp"), "main", 9);
  vContext->setKernelAS(kernelMultiLight, 0, (AccelerationStructure)sceneTlas);
  vContext->setKernelArg(kernelMultiLight, 1, resultBuffer);
  vContext->setKernelArg(kernelMultiLight, 2, workListBuffer);
  vContext->setKernelArg(kernelMultiLight, 3, fbWorkList);
  vContext->setKernelArg(kernelMultiLight, 4, vertexBuffer);
  vContext->setKernelArg(kernelMultiLight, 5, materialBuffer);
  vContext->setKernelArg(kernelMultiLight, 6, triangleMaterialBuffer);
  vContext->setKernelArg(kernelMultiLight, 7, texHeaderBuffer);
  vContext->setKernelArg(kernelMultiLight, 8, texPixelBuffer);

  // Wavefront Path Tracing kernels (Decoupled Intersect -> 8-archetype Shade -> Tonemap)
  const std::string ptIntersectPath = (kdir / "vulkan" / "rt_scheduling_pt_intersect.comp").string();
  kernelPtIntersectPrimary = vContext->createKernelWithSpec(ptIntersectPath, "main", 7, 0, 0u);
  vContext->setKernelAS(kernelPtIntersectPrimary, 0, (AccelerationStructure)sceneTlas);
  vContext->setKernelArg(kernelPtIntersectPrimary, 1, resultBuffer);
  vContext->setKernelArg(kernelPtIntersectPrimary, 2, workListBuffer);
  vContext->setKernelArg(kernelPtIntersectPrimary, 3, fbWorkList);
  vContext->setKernelArg(kernelPtIntersectPrimary, 4, vertexBuffer);
  vContext->setKernelArg(kernelPtIntersectPrimary, 5, materialBuffer);
  vContext->setKernelArg(kernelPtIntersectPrimary, 6, triangleMaterialBuffer);

  kernelPtIntersectSecondary = vContext->createKernelWithSpec(ptIntersectPath, "main", 7, 0, 1u);
  vContext->setKernelAS(kernelPtIntersectSecondary, 0, (AccelerationStructure)sceneTlas);
  vContext->setKernelArg(kernelPtIntersectSecondary, 1, resultBuffer);
  vContext->setKernelArg(kernelPtIntersectSecondary, 2, workListBuffer);
  vContext->setKernelArg(kernelPtIntersectSecondary, 3, fbWorkList);
  vContext->setKernelArg(kernelPtIntersectSecondary, 4, vertexBuffer);
  vContext->setKernelArg(kernelPtIntersectSecondary, 5, materialBuffer);
  vContext->setKernelArg(kernelPtIntersectSecondary, 6, triangleMaterialBuffer);

  const std::string ptShadePath = (kdir / "vulkan" / "rt_scheduling_pt_shade.comp").string();
  for (uint32_t arch = 0u; arch < 8u; ++arch) {
    kernelPtShadeSpecialized[arch] = vContext->createKernelWithSpec(ptShadePath, "main", 9, 0, arch);
    vContext->setKernelAS(kernelPtShadeSpecialized[arch], 0, (AccelerationStructure)sceneTlas);
    vContext->setKernelArg(kernelPtShadeSpecialized[arch], 1, resultBuffer);
    vContext->setKernelArg(kernelPtShadeSpecialized[arch], 2, workListBuffer);
    vContext->setKernelArg(kernelPtShadeSpecialized[arch], 3, fbWorkList);
    vContext->setKernelArg(kernelPtShadeSpecialized[arch], 4, vertexBuffer);
    vContext->setKernelArg(kernelPtShadeSpecialized[arch], 5, materialBuffer);
    vContext->setKernelArg(kernelPtShadeSpecialized[arch], 6, triangleMaterialBuffer);
    vContext->setKernelArg(kernelPtShadeSpecialized[arch], 7, texHeaderBuffer);
    vContext->setKernelArg(kernelPtShadeSpecialized[arch], 8, texPixelBuffer);
  }

  kernelPtTonemap = vContext->createKernel(
      (kdir / "vulkan" / "rt_scheduling_pt_tonemap.comp").string(), "main", 1);
  vContext->setKernelArg(kernelPtTonemap, 0, fbWorkList);

  // Load RTP Baseline Pipeline
  try {
    kernelRTP = vContext->createRTPipeline(
        (kdir / "vulkan" / "rt_scheduling.rgen").string(),
        (kdir / "vulkan" / "rt_scheduling.rmiss").string(),
        {(kdir / "vulkan" / "rt_scheduling.rchit").string()},
        {}, {}, 8, 7u, true);
    vContext->setKernelAS(kernelRTP, 0, (AccelerationStructure)sceneTlas);
    vContext->setKernelArg(kernelRTP, 1, resultBuffer);
    vContext->setKernelArg(kernelRTP, 2, fbTraditional);
    vContext->setKernelArg(kernelRTP, 3, vertexBuffer);
    vContext->setKernelArg(kernelRTP, 4, materialBuffer);
    vContext->setKernelArg(kernelRTP, 5, triangleMaterialBuffer);
    vContext->setKernelArg(kernelRTP, 6, texHeaderBuffer);
    vContext->setKernelArg(kernelRTP, 7, texPixelBuffer);
  } catch (const std::exception &e) {
    if (vContext->isVerbose()) {
      std::cerr << "[RayScheduling] Warning: Failed to create RTP pipeline: " << e.what() << std::endl;
    }
    kernelRTP = nullptr;
  }

  // Check driver SER support & Load RTP+SER Pipeline
  bool hasSERExt = vContext->isExtensionEnabled("VK_EXT_ray_tracing_invocation_reorder") ||
                   vContext->isExtensionEnabled("VK_NV_ray_tracing_invocation_reorder");
  bool serSupported = vContext->isSERSupported();
  serEmulated = false;

  if (serSupported) {
    try {
      kernelRTPSER = vContext->createRTPipeline(
          (kdir / "vulkan" / "rt_scheduling_ser.rgen").string(),
          (kdir / "vulkan" / "rt_scheduling.rmiss").string(),
          {(kdir / "vulkan" / "rt_scheduling.rchit").string()},
          {}, {}, 8, 0u, true);
      vContext->setKernelAS(kernelRTPSER, 0, (AccelerationStructure)sceneTlas);
      vContext->setKernelArg(kernelRTPSER, 1, resultBuffer);
      vContext->setKernelArg(kernelRTPSER, 2, fbTraditional);
      vContext->setKernelArg(kernelRTPSER, 3, vertexBuffer);
      vContext->setKernelArg(kernelRTPSER, 4, materialBuffer);
      vContext->setKernelArg(kernelRTPSER, 5, triangleMaterialBuffer);
      vContext->setKernelArg(kernelRTPSER, 6, texHeaderBuffer);
      vContext->setKernelArg(kernelRTPSER, 7, texPixelBuffer);
      serEmulated = !vContext->isSERHardwareSupported();
    } catch (const std::exception &e) {
      if (vContext->isVerbose()) {
        std::cerr << "[RayScheduling] Warning: Failed to create RTP+SER pipeline: " << e.what() << std::endl;
      }
      kernelRTPSER = nullptr;
      serEmulated = false;
    }
  }

  for (uint32_t i = 0; i < kNumConfigs; ++i) {
    unsupportedConfig[i] = false;
    unsupportedReason[i] = "";
  }

  if (!kernelRTP) {
    unsupportedConfig[10] = true;
    unsupportedReason[10] = "Vulkan Ray Tracing Pipeline creation failed";
  }

  if (!kernelRTPSER) {
    std::string serReason = !hasSERExt
        ? "extension VK_EXT_ray_tracing_invocation_reorder missing"
        : (!serSupported
            ? "Hardware Shader Execution Reordering (SER) not supported by GPU architecture"
            : "RTP SER pipeline compilation or creation failed");
    for (uint32_t c : {3u, 6u, 11u}) {
      unsupportedConfig[c] = true;
      unsupportedReason[c] = serReason;
    }
  }

  uint32_t perQueue = rayCount / 8;

  // Pre-generate static indirect batches for Wavefront/DGC dispatches with specialized PSOs
  materialBatches.reserve(8);
  materialBatchesBreakdown.reserve(8);
  for (uint32_t m = 0; m < 8; ++m) {
    struct {
      uint32_t materialId;
      uint32_t queueCapacity;
      uint32_t dumpRenders;
      uint32_t width;
      uint32_t height;
      uint32_t sceneType;
      uint32_t isGltf;
      uint32_t mode;
    } pcMat{m, materialCapacity, 0u, renderWidth, renderHeight, (sceneType == SceneType::AAAOutdoorForest) ? 3u : ((sceneType == SceneType::OutdoorLandscape) ? 1u : ((sceneType == SceneType::IndoorAtrium) ? 2u : 0u)), isGltf ? 1u : 0u, 0u};
    std::vector<uint8_t> pcData(sizeof(pcMat));
    std::memcpy(pcData.data(), &pcMat, sizeof(pcMat));
    materialBatches.push_back({m * sizeof(uint32_t) * 3, pcData, kernelMaterialSpecialized[m]});

    pcMat.queueCapacity = perQueue;
    pcMat.dumpRenders = 0u;
    pcMat.mode = 1u;
    std::memcpy(pcData.data(), &pcMat, sizeof(pcMat));
    materialBatchesBreakdown.push_back({m * sizeof(uint32_t) * 3, pcData, kernelMaterialSpecialized[m]});
  }

  // Pre-initialize dedicated indirectMaterialBuffer for isolated Config 2 fallback testing
  indirectMaterialBuffer = context->createBuffer(sizeof(uint32_t) * 3 * 8);
  std::vector<uint32_t> initMatCmds(8 * 3, 0);
  for (uint32_t m = 0; m < 8; ++m) {
    initMatCmds[m * 3 + 0] = (perQueue + 31) / 32;
    initMatCmds[m * 3 + 1] = 1;
    initMatCmds[m * 3 + 2] = 1;
  }
  context->writeBuffer(indirectMaterialBuffer, 0, initMatCmds.size() * sizeof(uint32_t), initMatCmds.data());

  rebuildBounceBatches();

  octantBatches.clear();
  uint32_t sceneTypeValInit = (sceneType == SceneType::AAAOutdoorForest) ? 3u : ((sceneType == SceneType::OutdoorLandscape) ? 1u : ((sceneType == SceneType::IndoorAtrium) ? 2u : 0u));
  uint32_t isGltfValInit = isGltf ? 1u : 0u;
  for (uint32_t b = 0u; b < 4u; ++b) {
    uint32_t inQ = b % 2u;
    uint32_t outQ = (b < 3u) ? ((b + 1u) % 2u) : 0xFFFFFFFFu;
    uint32_t offset = (16u + inQ) * sizeof(uint32_t) * 3;
    ComputeKernel kBounce = (b < 3u) ? kernelBounceGiNonTerm : kernelBounceOctant;
    struct {
      uint32_t inQueue;
      uint32_t outQueue;
      uint32_t bounceIndex;
      uint32_t seed;
      uint32_t maxQueueSize;
      uint32_t sceneType;
      uint32_t isGltf;
    } pcBounce{inQ, outQ, b + 1u, 1337u, octantCapacity, sceneTypeValInit, isGltfValInit};
    std::vector<uint8_t> pcData(sizeof(pcBounce));
    std::memcpy(pcData.data(), &pcBounce, sizeof(pcBounce));
    octantBatches.push_back({offset, pcData, kBounce});
  }

  // Pre-generate multi-light indirect batches
  multiLightBatchesSingle.clear();
  struct {
    uint32_t queueId;
    uint32_t queueCapacity;
    uint32_t dumpRenders;
    uint32_t width;
    uint32_t height;
    uint32_t sceneType;
    uint32_t isGltf;
    uint32_t binIndex;
  } pcMultiLightSingle{0, materialCapacity, 0u, renderWidth, renderHeight, (sceneType == SceneType::AAAOutdoorForest) ? 3u : ((sceneType == SceneType::OutdoorLandscape) ? 1u : ((sceneType == SceneType::IndoorAtrium) ? 2u : 0u)), isGltf ? 1u : 0u, 1u};
  std::vector<uint8_t> pcMultiLightData(sizeof(pcMultiLightSingle));
  std::memcpy(pcMultiLightData.data(), &pcMultiLightSingle, sizeof(pcMultiLightSingle));
  multiLightBatchesSingle.push_back({0 * sizeof(uint32_t) * 3, pcMultiLightData, kernelMultiLight});

  multiLightBatches128.clear();
  auto pcMultiLight128 = pcMultiLightSingle;
  pcMultiLight128.binIndex = 128u;
  for (uint32_t b = 0; b < 16; ++b) {
    pcMultiLight128.queueId = b;
    std::memcpy(pcMultiLightData.data(), &pcMultiLight128, sizeof(pcMultiLight128));
    multiLightBatches128.push_back({b * sizeof(uint32_t) * 3, pcMultiLightData, kernelMultiLight});
  }

  // Native Vulkan Device-Generated Commands (VK_EXT_device_generated_commands)
  isDGCAvailable = false;
  if (vContext->isDGCSupported()) {
    try {
      // 1. Standard IndirectCommandsLayout (PushConstant Token + Dispatch Token)
      VkIndirectCommandsPushConstantTokenEXT pcToken{};
      pcToken.updateRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
      pcToken.updateRange.offset = 0;
      pcToken.updateRange.size = sizeof(uint32_t) * 8; // 32 bytes

      VkIndirectCommandsLayoutTokenEXT tokensStd[2]{};
      tokensStd[0].sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT;
      tokensStd[0].type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_EXT;
      tokensStd[0].data.pPushConstant = &pcToken;
      tokensStd[0].offset = sizeof(uint32_t); // offset 4 (pc field)

      tokensStd[1].sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT;
      tokensStd[1].type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_DISPATCH_EXT;
      tokensStd[1].offset = sizeof(uint32_t) * 9; // offset 36 (dispatch cmd)

      VkIndirectCommandsLayoutCreateInfoEXT layoutInfoStd{VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_CREATE_INFO_EXT};
      layoutInfoStd.shaderStages = VK_SHADER_STAGE_COMPUTE_BIT;
      layoutInfoStd.indirectStride = sizeof(uint32_t) * 12; // 48 bytes
      layoutInfoStd.pipelineLayout = vContext->getVkPipelineLayout(kernelBounce);
      layoutInfoStd.tokenCount = 2;
      layoutInfoStd.pTokens = tokensStd;

      dgcLayoutStandard = vContext->createIndirectCommandsLayout(layoutInfoStd);

      // 1b. Wavefront Path Tracing Secondary Intersect IndirectCommandsLayout
      VkIndirectCommandsLayoutCreateInfoEXT layoutInfoPtIsect{VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_CREATE_INFO_EXT};
      layoutInfoPtIsect.shaderStages = VK_SHADER_STAGE_COMPUTE_BIT;
      layoutInfoPtIsect.indirectStride = sizeof(uint32_t) * 12; // 48 bytes
      layoutInfoPtIsect.pipelineLayout = vContext->getVkPipelineLayout(kernelPtIntersectSecondary);
      layoutInfoPtIsect.tokenCount = 2;
      layoutInfoPtIsect.pTokens = tokensStd;

      dgcLayoutPtIntersect = vContext->createIndirectCommandsLayout(layoutInfoPtIsect);

      // 2. Specialized IndirectCommandsLayout & ExecutionSet (only if driver supports compute pipeline binding in DGC)
      if (vContext->isDGCExecutionSetSupported()) {
        try {
          VkIndirectCommandsExecutionSetTokenEXT execToken{};
          execToken.type = VK_INDIRECT_EXECUTION_SET_INFO_TYPE_PIPELINES_EXT;
          execToken.shaderStages = VK_SHADER_STAGE_COMPUTE_BIT;

          VkIndirectCommandsLayoutTokenEXT tokensSpec[3]{};
          tokensSpec[0].sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT;
          tokensSpec[0].type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_EXECUTION_SET_EXT;
          tokensSpec[0].data.pExecutionSet = &execToken;
          tokensSpec[0].offset = 0; // pipelineIndex at offset 0

          tokensSpec[1].sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT;
          tokensSpec[1].type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_EXT;
          tokensSpec[1].data.pPushConstant = &pcToken;
          tokensSpec[1].offset = sizeof(uint32_t); // offset 4

          tokensSpec[2].sType = VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_TOKEN_EXT;
          tokensSpec[2].type = VK_INDIRECT_COMMANDS_TOKEN_TYPE_DISPATCH_EXT;
          tokensSpec[2].offset = sizeof(uint32_t) * 9; // offset 36

          VkIndirectCommandsLayoutCreateInfoEXT layoutInfoSpec{VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_CREATE_INFO_EXT};
          layoutInfoSpec.shaderStages = VK_SHADER_STAGE_COMPUTE_BIT;
          layoutInfoSpec.indirectStride = sizeof(uint32_t) * 12; // 48 bytes
          layoutInfoSpec.pipelineLayout = vContext->getVkPipelineLayout(kernelMaterialSpecialized[0]);
          layoutInfoSpec.tokenCount = 3;
          layoutInfoSpec.pTokens = tokensSpec;

          dgcLayoutSpecialized = vContext->createIndirectCommandsLayout(layoutInfoSpec);

          // 3. Indirect Execution Set with 8 specialized material pipelines
          VkIndirectExecutionSetPipelineInfoEXT iesPipeInfo{VK_STRUCTURE_TYPE_INDIRECT_EXECUTION_SET_PIPELINE_INFO_EXT};
          iesPipeInfo.initialPipeline = vContext->getVkPipeline(kernelMaterialSpecialized[0]);
          iesPipeInfo.maxPipelineCount = 8;

          VkIndirectExecutionSetCreateInfoEXT iesInfo{VK_STRUCTURE_TYPE_INDIRECT_EXECUTION_SET_CREATE_INFO_EXT};
          iesInfo.type = VK_INDIRECT_EXECUTION_SET_INFO_TYPE_PIPELINES_EXT;
          iesInfo.info.pPipelineInfo = &iesPipeInfo;

          dgcExecutionSetSpecialized = vContext->createIndirectExecutionSet(iesInfo);
          for (uint32_t m = 0; m < 8; ++m) {
            vContext->updateIndirectExecutionSetPipeline(dgcExecutionSetSpecialized, m, kernelMaterialSpecialized[m]);
          }

          // 3b. Wavefront Path Tracing Shade IndirectCommandsLayout & ExecutionSet (8 specialized BSDF pipelines)
          VkIndirectCommandsLayoutCreateInfoEXT layoutInfoPtShade{VK_STRUCTURE_TYPE_INDIRECT_COMMANDS_LAYOUT_CREATE_INFO_EXT};
          layoutInfoPtShade.shaderStages = VK_SHADER_STAGE_COMPUTE_BIT;
          layoutInfoPtShade.indirectStride = sizeof(uint32_t) * 12; // 48 bytes
          layoutInfoPtShade.pipelineLayout = vContext->getVkPipelineLayout(kernelPtShadeSpecialized[0]);
          layoutInfoPtShade.tokenCount = 3;
          layoutInfoPtShade.pTokens = tokensSpec;

          dgcLayoutPtShade = vContext->createIndirectCommandsLayout(layoutInfoPtShade);

          VkIndirectExecutionSetPipelineInfoEXT iesPtPipeInfo{VK_STRUCTURE_TYPE_INDIRECT_EXECUTION_SET_PIPELINE_INFO_EXT};
          iesPtPipeInfo.initialPipeline = vContext->getVkPipeline(kernelPtShadeSpecialized[0]);
          iesPtPipeInfo.maxPipelineCount = 8;

          VkIndirectExecutionSetCreateInfoEXT iesPtInfo{VK_STRUCTURE_TYPE_INDIRECT_EXECUTION_SET_CREATE_INFO_EXT};
          iesPtInfo.type = VK_INDIRECT_EXECUTION_SET_INFO_TYPE_PIPELINES_EXT;
          iesPtInfo.info.pPipelineInfo = &iesPtPipeInfo;

          dgcExecutionSetPtShade = vContext->createIndirectExecutionSet(iesPtInfo);
          for (uint32_t m = 0; m < 8; ++m) {
            vContext->updateIndirectExecutionSetPipeline(dgcExecutionSetPtShade, m, kernelPtShadeSpecialized[m]);
          }

          isDGCExecutionSetAvailable = true;
        } catch (const std::exception &e) {
          std::cerr << "Warning: DGC ExecutionSet initialization failed (" << e.what()
                    << "), specialized PSOs will use indirect dispatch fallback." << std::endl;
          if (dgcLayoutSpecialized != VK_NULL_HANDLE) {
            vContext->destroyIndirectCommandsLayout(dgcLayoutSpecialized);
            dgcLayoutSpecialized = VK_NULL_HANDLE;
          }
          if (dgcExecutionSetSpecialized != VK_NULL_HANDLE) {
            vContext->destroyIndirectExecutionSet(dgcExecutionSetSpecialized);
            dgcExecutionSetSpecialized = VK_NULL_HANDLE;
          }
          if (dgcLayoutPtShade != VK_NULL_HANDLE) {
            vContext->destroyIndirectCommandsLayout(dgcLayoutPtShade);
            dgcLayoutPtShade = VK_NULL_HANDLE;
          }
          if (dgcExecutionSetPtShade != VK_NULL_HANDLE) {
            vContext->destroyIndirectExecutionSet(dgcExecutionSetPtShade);
            dgcExecutionSetPtShade = VK_NULL_HANDLE;
          }
          isDGCExecutionSetAvailable = false;
        }
      }

      // 4. Query preprocess memory requirements & allocate preprocess buffer
      VkDeviceSize memReqStd = vContext->getGeneratedCommandsMemoryRequirements(
          dgcLayoutStandard, VK_NULL_HANDLE, 32, kernelMaterial);
      VkDeviceSize memReqPtIsect = vContext->getGeneratedCommandsMemoryRequirements(
          dgcLayoutPtIntersect, VK_NULL_HANDLE, 1, kernelPtIntersectSecondary);
      VkDeviceSize memReqSpec = 0;
      VkDeviceSize memReqPtShade = 0;
      if (isDGCExecutionSetAvailable) {
        memReqSpec = vContext->getGeneratedCommandsMemoryRequirements(
            dgcLayoutSpecialized, dgcExecutionSetSpecialized, 32, nullptr);
        memReqPtShade = vContext->getGeneratedCommandsMemoryRequirements(
            dgcLayoutPtShade, dgcExecutionSetPtShade, 8, nullptr);
      }
      dgcPreprocessBufferSize = std::max(std::max(memReqStd, memReqPtIsect), std::max(memReqSpec, memReqPtShade));
      if (dgcPreprocessBufferSize == 0) {
        dgcPreprocessBufferSize = 2048;
      }
      dgcPreprocessBuffer = vContext->createPreprocessBuffer(dgcPreprocessBufferSize);

      // 5. Initialize DGCExecutionInfo structures
      dgcInfoStandard.layout = dgcLayoutStandard;
      dgcInfoStandard.executionSet = VK_NULL_HANDLE;
      dgcInfoStandard.sequenceBuffer = dgcSequenceBuffer;
      dgcInfoStandard.sequenceBufferOffset = sizeof(uint32_t) * 12 * 32; // compacted[0] at offset 1536
      dgcInfoStandard.sequenceBufferSize = sizeof(uint32_t) * 12 * 32;
      dgcInfoStandard.sequenceCountBuffer = dgcSequenceCountBuffer;
      dgcInfoStandard.sequenceCountBufferOffset = 0;
      dgcInfoStandard.preprocessBuffer = dgcPreprocessBuffer;
      dgcInfoStandard.preprocessBufferSize = dgcPreprocessBufferSize;
      dgcInfoStandard.maxSequenceCount = 32;

      uint32_t sceneTypeVal = (sceneType == SceneType::AAAOutdoorForest) ? 3u : ((sceneType == SceneType::OutdoorLandscape) ? 1u : ((sceneType == SceneType::IndoorAtrium) ? 2u : 0u));
      uint32_t isGltfVal = isGltf ? 1u : 0u;

      if (isDGCExecutionSetAvailable) {
        dgcSpecializedSequenceBuffer = context->createBuffer(sizeof(uint32_t) * 12 * 8);
        for (uint32_t m = 0; m < 8; ++m) {
          uint32_t pc[8] = {
              m, perQueue, 0u, renderWidth, renderHeight, sceneTypeVal, isGltfVal, 1u
          };
          uint32_t item[12] = {
              m, pc[0], pc[1], pc[2], pc[3], pc[4], pc[5], pc[6], pc[7],
              (perQueue + 31) / 32, 1, 1
          };
          context->writeBuffer(dgcSpecializedSequenceBuffer, m * sizeof(item), sizeof(item), item);
        }

        dgcInfoSpecialized = dgcInfoStandard;
        dgcInfoSpecialized.layout = dgcLayoutSpecialized;
        dgcInfoSpecialized.executionSet = dgcExecutionSetSpecialized;
        dgcInfoSpecialized.sequenceBuffer = dgcSpecializedSequenceBuffer;
        dgcInfoSpecialized.sequenceBufferOffset = 0;
        dgcInfoSpecialized.sequenceBufferSize = sizeof(uint32_t) * 12 * 8;
        dgcInfoSpecialized.sequenceCountBuffer = nullptr;
        dgcInfoSpecialized.sequenceCountBufferOffset = 0;
        dgcInfoSpecialized.maxSequenceCount = 8;

        dgcInfoSpecializedDynamic = dgcInfoStandard;
        dgcInfoSpecializedDynamic.layout = dgcLayoutSpecialized;
        dgcInfoSpecializedDynamic.executionSet = dgcExecutionSetSpecialized;
        dgcInfoSpecializedDynamic.maxSequenceCount = 8;
      }

      dgcInfoOctant = dgcInfoStandard;
      dgcInfoOctant.maxSequenceCount = 1;

      dgcInfoPtIntersect = dgcInfoStandard;
      dgcInfoPtIntersect.layout = dgcLayoutPtIntersect;
      dgcInfoPtIntersect.executionSet = VK_NULL_HANDLE;
      dgcInfoPtIntersect.sequenceBufferSize = sizeof(uint32_t) * 12;
      dgcInfoPtIntersect.maxSequenceCount = 1;

      dgcInfoPtShade = dgcInfoStandard;
      if (isDGCExecutionSetAvailable) {
        dgcInfoPtShade.layout = dgcLayoutPtShade;
        dgcInfoPtShade.executionSet = dgcExecutionSetPtShade;
        dgcInfoPtShade.sequenceBufferSize = sizeof(uint32_t) * 12 * 8;
        dgcInfoPtShade.maxSequenceCount = 8;
      }

      // 6. Pre-seed templates in dgcSequenceBuffer

      // Material templates: slots 0..7 (full PBR)
      for (uint32_t m = 0; m < 8; ++m) {
        uint32_t pc[8] = {
            m, materialCapacity, 0u, renderWidth, renderHeight,
            sceneTypeVal, isGltfVal, 0u
        };
        uint32_t item[12] = {
            m, pc[0], pc[1], pc[2], pc[3], pc[4], pc[5], pc[6], pc[7], 0, 1, 1
        };
        context->writeBuffer(dgcSequenceBuffer, m * sizeof(item), sizeof(item), item);
      }

      // Multi-bounce Incoherent GI templates: slots 24..27
      for (uint32_t b = 0u; b < 4u; ++b) {
        uint32_t inQ = b % 2u;
        uint32_t outQ = (b < 3u) ? ((b + 1u) % 2u) : 0xFFFFFFFFu;
        uint32_t pc[8] = {
            inQ, outQ, b + 1u, 1337u, octantCapacity, sceneTypeVal, isGltfVal, 0u
        };
        uint32_t item[12] = {
            0, pc[0], pc[1], pc[2], pc[3], pc[4], pc[5], pc[6], pc[7], 0, 1, 1
        };
        context->writeBuffer(dgcSequenceBuffer, (24u + b) * sizeof(item), sizeof(item), item);
      }

      // Multi-Light templates: slot 12 (Single Light) and slot 13 (128 Lights)
      {
        uint32_t pcSingle[8] = {
            0, materialCapacity, 0u, renderWidth, renderHeight,
            sceneTypeVal, isGltfVal, 1u
        };
        uint32_t itemSingle[12] = {
            0, pcSingle[0], pcSingle[1], pcSingle[2], pcSingle[3], pcSingle[4], pcSingle[5], pcSingle[6], pcSingle[7], 0, 1, 1
        };
        context->writeBuffer(dgcSequenceBuffer, 12 * sizeof(itemSingle), sizeof(itemSingle), itemSingle);

        uint32_t pc128[8] = {
            0, materialCapacity, 0u, renderWidth, renderHeight,
            sceneTypeVal, isGltfVal, 128u
        };
        uint32_t item128[12] = {
            0, pc128[0], pc128[1], pc128[2], pc128[3], pc128[4], pc128[5], pc128[6], pc128[7], 0, 1, 1
        };
        context->writeBuffer(dgcSequenceBuffer, 13 * sizeof(item128), sizeof(item128), item128);
      }

      // Wavefront Path Tracing templates: slot 28 (Shade ExecutionSet) and slot 29 (Secondary Intersect)
      {
        uint32_t itemPtShade[12] = {
            0u, 0u, 0u, 0u, 0u, renderWidth, renderHeight, sceneTypeVal, isGltfVal, 0u, 1u, 1u
        };
        context->writeBuffer(dgcSequenceBuffer, 28 * sizeof(itemPtShade), sizeof(itemPtShade), itemPtShade);

        uint32_t itemPtIsect[12] = {
            0u, rayCount, 0u, 0u, 0u, renderWidth, renderHeight, sceneTypeVal, isGltfVal, 0u, 1u, 1u
        };
        context->writeBuffer(dgcSequenceBuffer, 29 * sizeof(itemPtIsect), sizeof(itemPtIsect), itemPtIsect);
      }

      rebuildDGCBounceBatches();
      isDGCAvailable = true;
    } catch (const std::exception &e) {
      std::cerr << "Warning: DGC initialization failed (" << e.what()
                << "), falling back to standard indirect dispatch." << std::endl;
      if (vContext) {
        if (dgcLayoutStandard != VK_NULL_HANDLE) {
          vContext->destroyIndirectCommandsLayout(dgcLayoutStandard);
          dgcLayoutStandard = VK_NULL_HANDLE;
        }
        if (dgcLayoutSpecialized != VK_NULL_HANDLE) {
          vContext->destroyIndirectCommandsLayout(dgcLayoutSpecialized);
          dgcLayoutSpecialized = VK_NULL_HANDLE;
        }
        if (dgcExecutionSetSpecialized != VK_NULL_HANDLE) {
          vContext->destroyIndirectExecutionSet(dgcExecutionSetSpecialized);
          dgcExecutionSetSpecialized = VK_NULL_HANDLE;
        }
        if (dgcLayoutPtIntersect != VK_NULL_HANDLE) {
          vContext->destroyIndirectCommandsLayout(dgcLayoutPtIntersect);
          dgcLayoutPtIntersect = VK_NULL_HANDLE;
        }
        if (dgcLayoutPtShade != VK_NULL_HANDLE) {
          vContext->destroyIndirectCommandsLayout(dgcLayoutPtShade);
          dgcLayoutPtShade = VK_NULL_HANDLE;
        }
        if (dgcExecutionSetPtShade != VK_NULL_HANDLE) {
          vContext->destroyIndirectExecutionSet(dgcExecutionSetPtShade);
          dgcExecutionSetPtShade = VK_NULL_HANDLE;
        }
      }
      if (dgcPreprocessBuffer) {
        context->releaseBuffer(dgcPreprocessBuffer);
        dgcPreprocessBuffer = nullptr;
      }
      isDGCAvailable = false;
    }
  }

  if (!isDGCAvailable) {
    for (uint32_t c : {2u, 5u, 8u, 13u, 15u}) {
      unsupportedConfig[c] = true;
      unsupportedReason[c] = "VK_EXT_device_generated_commands extension unsupported by device/driver";
    }
  } else if (!isDGCExecutionSetAvailable) {
    for (uint32_t c : {2u}) {
      unsupportedConfig[c] = true;
      unsupportedReason[c] =
          "VK_EXT_device_generated_commands IndirectExecutionSet pipeline binding unsupported for compute on this driver";
    }
  }
#endif
}

void RaySchedulingBench::syncDgcDumpFlag(uint32_t dumpFlag) {
#ifdef HAVE_VULKAN
  if (!context) return;
  uint32_t sceneTypeVal = (sceneType == SceneType::AAAOutdoorForest)
                              ? 3u
                              : ((sceneType == SceneType::OutdoorLandscape)
                                     ? 1u
                                     : ((sceneType == SceneType::IndoorAtrium) ? 2u : 0u));
  uint32_t isGltfVal = isGltf ? 1u : 0u;
  if (dgcSequenceBuffer) {
    for (uint32_t m = 0; m < 8; ++m) {
      uint32_t item[12] = {
          m, m, materialCapacity, dumpFlag, renderWidth, renderHeight,
          sceneTypeVal, isGltfVal, 0u, 0, 1, 1
      };
      context->writeBuffer(dgcSequenceBuffer, m * sizeof(item), sizeof(item), item);
    }
    uint32_t itemSingle[12] = {
        0, 0, materialCapacity, dumpFlag, renderWidth, renderHeight,
        sceneTypeVal, isGltfVal, 1u, 0, 1, 1
    };
    context->writeBuffer(dgcSequenceBuffer, 12 * sizeof(itemSingle), sizeof(itemSingle), itemSingle);
    uint32_t item128[12] = {
        0, 0, materialCapacity, dumpFlag, renderWidth, renderHeight,
        sceneTypeVal, isGltfVal, 128u, 0, 1, 1
    };
    context->writeBuffer(dgcSequenceBuffer, 13 * sizeof(item128), sizeof(item128), item128);
  }
  if (isDGCExecutionSetAvailable && dgcSpecializedSequenceBuffer) {
    uint32_t perQueue = rayCount / 8u;
    for (uint32_t m = 0; m < 8; ++m) {
      uint32_t pc[8] = {
          m, perQueue, dumpFlag, renderWidth, renderHeight, sceneTypeVal, isGltfVal, 1u
      };
      uint32_t item[12] = {
          m, pc[0], pc[1], pc[2], pc[3], pc[4], pc[5], pc[6], pc[7],
          (perQueue + 31u) / 32u, 1, 1
      };
      context->writeBuffer(dgcSpecializedSequenceBuffer, m * sizeof(item), sizeof(item), item);
    }
  }
  lastDgcDumpFlag = dumpFlag;
#else
  (void)dumpFlag;
#endif
}

void RaySchedulingBench::Run(uint32_t config_idx) {
#ifdef HAVE_VULKAN
  VulkanContext *vContext = static_cast<VulkanContext *>(context);
  if (unsupportedConfig[config_idx])
    return;

  if (config_idx != lastRunConfig && resultBuffer) {
    uint32_t zeros[4] = {0, 0, 0, 0};
    context->writeBuffer(resultBuffer, 0, sizeof(zeros), zeros);
    if (workListBuffer) {
      std::vector<uint32_t> zeroCounters(48u * 64u, 0u);
      context->writeBuffer(workListBuffer, 0,
                           zeroCounters.size() * sizeof(uint32_t),
                           zeroCounters.data());
    }
    lastRunConfig = config_idx;
  }

  uint32_t seed = captureFramebuffer ? 1337u : rng();
  uint32_t sceneTypeVal = (sceneType == SceneType::AAAOutdoorForest) ? 3u : ((sceneType == SceneType::OutdoorLandscape) ? 1u : ((sceneType == SceneType::IndoorAtrium) ? 2u : 0u));
  uint32_t isGltfVal = isGltf ? 1u : 0u;
  uint32_t dumpFlag = captureFramebuffer ? 1u : 0u;
  if (isDGCAvailable && dumpFlag != lastDgcDumpFlag) {
    syncDgcDumpFlag(dumpFlag);
  }

  struct PushConstantsTraditional {
    uint32_t rayCount;
    uint32_t mode;
    uint32_t bounces;
    uint32_t seed;
    uint32_t dumpRenders;
    uint32_t width;
    uint32_t height;
    uint32_t spatialPattern;
    uint32_t sceneType;
    uint32_t isGltf;
    uint32_t spp;
    uint32_t sampleIdx{0};
  };

  struct PushConstantsClassify {
    uint32_t rayCount;
    uint32_t mode;
    uint32_t bounce;
    uint32_t seed;
    uint32_t dumpRenders;
    uint32_t width;
    uint32_t height;
    uint32_t queueCapacity;
    uint32_t spatialPattern;
    uint32_t sceneType;
    uint32_t isGltf;
    uint32_t spp;
    uint32_t bounces;
  };

  auto getTradKernel = [&](uint32_t mode) -> ComputeKernel {
    return (mode < 12u && kernelTraditionalSpecialized[mode])
               ? kernelTraditionalSpecialized[mode]
               : kernelTraditional;
  };

  auto runMultiBouncePt = [&](uint32_t cfgIdx, uint32_t passes, bool isDgc, bool isSer) {
    uint32_t baselineIdx = isDgc ? 5u : 4u;
    uint32_t passesPerSubmit = (passes > 1u && rayCount >= 500'000u) ? 2u : passes;
    if (passes > 1u && recordedInvocations[baselineIdx] > 0 && recordedTimeMs[baselineIdx] > 0.0) {
      const double singlePassMs =
          recordedTimeMs[baselineIdx] / static_cast<double>(recordedInvocations[baselineIdx]);
      if (singlePassMs > 0.0) {
        const uint32_t targetPasses =
            static_cast<uint32_t>(std::floor(400.0 / singlePassMs));
        passesPerSubmit = std::clamp(targetPasses, 1u, passes);
      }
    }

    ComputeKernel kTrad = isSer ? kernelRTPSER : getTradKernel(1u);
    if (!kTrad) return;

    auto recordPasses = [&](uint32_t beginPass, uint32_t endPass) {
      for (uint32_t s = beginPass; s < endPass; ++s) {
        if (!isDgc) {
          PushConstantsTraditional pc{rayCount, 1, 1 + bounceDepth, seed + s * 7919u, dumpFlag, renderWidth, renderHeight, 2, sceneTypeVal, isGltfVal, passes, s};
          vContext->setKernelArg(kTrad, 8, sizeof(pc), &pc);
          vContext->dispatch(kTrad, (rayCount + 31) / 32, 1, 1, 32, 1, 1);
        } else {
          uint32_t sampleSeed = seed + s * 7919u;
          uint32_t meta = (s & 0xFFu) | ((passes & 0xFFu) << 8u) |
                          ((dumpFlag & 1u) << 16u) | ((bounceDepth & 0xFFu) << 17u);
          uint32_t primaryPC[8] = {
              rayCount, 0u, sampleSeed, meta,
              renderWidth, renderHeight, sceneTypeVal, isGltfVal
          };
          vContext->dispatchWavefrontPathTrace(
              (s == beginPass) ? kernelReset : nullptr,
              kernelPtIntersectPrimary, (rayCount + 31u) / 32u,
              kernelPtIntersectSecondary,
              kernelResolve,
              kernelPtShadeSpecialized,
              indirectBuffer,
              bounceDepth,
              primaryPC,
              (isDGCAvailable && isDGCExecutionSetAvailable) ? &dgcInfoPtShade : nullptr,
              isDGCAvailable ? &dgcInfoPtIntersect : nullptr);
        }
      }
    };

    if (passes == 1u) {
      recordPasses(0u, 1u);
    } else if (passesPerSubmit >= passes) {
      bool ownBatch = !vContext->isBatching();
      if (ownBatch) vContext->beginBatch(passes, true);
      recordPasses(0u, passes);
      if (ownBatch) vContext->endBatch();
    } else {
      const bool wasBatching = vContext->isBatching();
      if (wasBatching) {
        vContext->endBatch();
      }
      for (uint32_t base = 0; base < passes; base += passesPerSubmit) {
        uint32_t endPass = std::min(base + passesPerSubmit, passes);
        vContext->beginBatch(endPass - base, true);
        recordPasses(base, endPass);
        vContext->endBatch();
        if (endPass < passes) {
          vContext->waitIdle();
        }
      }
      if (wasBatching) {
        vContext->beginBatch(1, true);
      }
    }
    if (isDgc && dumpFlag != 0u && kernelPtTonemap) {
      struct { uint32_t rayCount; uint32_t spp; uint32_t sceneType; uint32_t pad; } pcTone{
          rayCount, passes, sceneTypeVal, 0u
      };
      vContext->setKernelArg(kernelPtTonemap, 1, sizeof(pcTone), &pcTone);
      vContext->dispatch(kernelPtTonemap, (rayCount + 31u) / 32u, 1, 1, 32, 1, 1);
    }
    lastCompletedPasses[cfgIdx] = passes;
  };

  auto prepareMaterialBatches = [&](std::vector<VulkanContext::IndirectBatchEntry> &batches,
                                    uint32_t queueCap, uint32_t modeVal) {
    for (uint32_t m = 0; m < batches.size(); ++m) {
      struct {
        uint32_t materialId;
        uint32_t queueCapacity;
        uint32_t dumpRenders;
        uint32_t width;
        uint32_t height;
        uint32_t sceneType;
        uint32_t isGltf;
        uint32_t mode;
      } pcMat{m, queueCap, dumpFlag, renderWidth, renderHeight, sceneTypeVal, isGltfVal, modeVal};
      std::memcpy(batches[m].pushConstants.data(), &pcMat, sizeof(pcMat));
    }
  };

  switch (config_idx) {
  case 0: { // Material Shading - Megakernel
    ComputeKernel kTrad = getTradKernel(4u);
    PushConstantsTraditional pc{rayCount, 4, 1, seed, dumpFlag, renderWidth, renderHeight, 2, sceneTypeVal, isGltfVal, 1u};
    vContext->setKernelArg(kTrad, 8, sizeof(pc), &pc);
    vContext->dispatch(kTrad, (rayCount + 31) / 32, 1, 1, 32, 1, 1);
    break;
  }
  case 1: { // Material Shading - Legacy Indirect (8x vkCmdBindPipeline + vkCmdDispatchIndirect)
    prepareMaterialBatches(materialBatchesBreakdown, rayCount / 8u, 1u);
    vContext->dispatchIndirectSequence(kernelMaterialSpecialized[0], indirectMaterialBuffer, materialBatchesBreakdown);
    break;
  }
  case 2: { // Material Shading - DGC ExecutionSet
    if (isDGCAvailable && isDGCExecutionSetAvailable) {
      vContext->dispatchDGCSequence(kernelMaterialSpecialized[0], dgcInfoSpecialized);
    }
    break;
  }
  case 3: { // Material Shading - RTP + Hardware SER
    if (kernelRTPSER) {
      PushConstantsTraditional pc{rayCount, 4, 1, seed, 0, renderWidth, renderHeight, 2, sceneTypeVal, isGltfVal, 1u};
      vContext->setKernelArg(kernelRTPSER, 8, sizeof(pc), &pc);
      vContext->dispatch(kernelRTPSER, (rayCount + 31) / 32, 1, 1, 32, 1, 1);
    }
    break;
  }
  case 4: { // Path Tracing (N SPP) - Megakernel
    uint32_t passes = (samplesPerPixel > 1) ? samplesPerPixel : 1u;
    runMultiBouncePt(4u, passes, false, false);
    break;
  }
  case 5: { // Path Tracing (N SPP) - DGC
    uint32_t passes = (samplesPerPixel > 1) ? samplesPerPixel : 1u;
    runMultiBouncePt(5u, passes, true, false);
    break;
  }
  case 6: { // Path Tracing (N SPP) - RTP + SER
    if (kernelRTPSER) {
      uint32_t passes = (samplesPerPixel > 1) ? samplesPerPixel : 1u;
      runMultiBouncePt(6u, passes, false, true);
    }
    break;
  }
  case 7: { // Path Tracing (16 SPP) - Megakernel
    runMultiBouncePt(7u, 16u, false, false);
    break;
  }
  case 8: { // Path Tracing (16 SPP) - DGC
    runMultiBouncePt(8u, 16u, true, false);
    break;
  }
  case 9: { // Primary Rays - Compute Megakernel
    ComputeKernel kTrad = getTradKernel(7u);
    PushConstantsTraditional pc{rayCount, 7, 1, seed, dumpFlag, renderWidth, renderHeight, 2, sceneTypeVal, isGltfVal, 1u};
    vContext->setKernelArg(kTrad, 8, sizeof(pc), &pc);
    vContext->dispatch(kTrad, (rayCount + 31) / 32, 1, 1, 32, 1, 1);
    break;
  }
  case 10: { // Primary Rays - Dedicated RTP
    if (kernelRTP) {
      PushConstantsTraditional pc{rayCount, 7, 1, seed, dumpFlag, renderWidth, renderHeight, 2, sceneTypeVal, isGltfVal, 1u};
      vContext->setKernelArg(kernelRTP, 8, sizeof(pc), &pc);
      vContext->dispatch(kernelRTP, (rayCount + 31) / 32, 1, 1, 32, 1, 1);
    }
    break;
  }
  case 11: { // Primary Rays - RTP + SER
    if (kernelRTPSER) {
      PushConstantsTraditional pc{rayCount, 7, 1, seed, dumpFlag, renderWidth, renderHeight, 2, sceneTypeVal, isGltfVal, 1u};
      vContext->setKernelArg(kernelRTPSER, 8, sizeof(pc), &pc);
      vContext->dispatch(kernelRTPSER, (rayCount + 31) / 32, 1, 1, 32, 1, 1);
    }
    break;
  }
  case 12: { // Incoherent Diffuse GI - Megakernel
    ComputeKernel kTrad = getTradKernel(2u);
    PushConstantsTraditional pc{rayCount, 2, 1, seed, 0, renderWidth, renderHeight, 2, sceneTypeVal, isGltfVal, 1u};
    vContext->setKernelArg(kTrad, 8, sizeof(pc), &pc);
    vContext->dispatch(kTrad, (rayCount + 31) / 32, 1, 1, 32, 1, 1);
    break;
  }
  case 13: { // Incoherent Diffuse GI - DGC
    ComputeKernel kClass = kernelClassifySpecialized[2] ? kernelClassifySpecialized[2] : kernelClassify;
    ComputeKernel kBounceGi = kernelBounceGiNonTerm ? kernelBounceGiNonTerm : kernelBounceOctant;
    PushConstantsClassify pcClassify{rayCount, 2, 0, seed, 0, renderWidth, renderHeight, octantCapacity, 2, sceneTypeVal, isGltfVal, 1u, 1u};
    vContext->setKernelArg(kClass, 10, sizeof(pcClassify), &pcClassify);

    vContext->dispatchWorkListSequence(
        nullptr,
        kClass, (rayCount + 31) / 32, 1, 1,
        kernelResolve,
        kBounceGi, indirectBuffer, octantBatches,
        true /* isPingPong */,
        isDGCAvailable ? &dgcInfoStandard : nullptr, isDGCAvailable ? 7u : 0u);
    break;
  }
  case 14: { // Stage: Multi-Light - 128 Lights (Megakernel)
    ComputeKernel kTrad = getTradKernel(11u);
    PushConstantsTraditional pc{rayCount, 11, 0, seed, dumpFlag, renderWidth, renderHeight, 2, sceneTypeVal, isGltfVal, 128u};
    vContext->setKernelArg(kTrad, 8, sizeof(pc), &pc);
    vContext->dispatch(kTrad, (rayCount + 31) / 32, 1, 1, 32, 1, 1);
    break;
  }
  case 15: { // Stage: Multi-Light - 128 Lights (DGC Light Binning)
    for (uint32_t b = 0; b < multiLightBatches128.size(); ++b) {
      struct {
        uint32_t queueId;
        uint32_t queueCapacity;
        uint32_t dumpRenders;
        uint32_t width;
        uint32_t height;
        uint32_t sceneType;
        uint32_t isGltf;
        uint32_t binIndex;
      } pcLight{b, materialCapacity, dumpFlag, renderWidth, renderHeight, sceneTypeVal, isGltfVal, 128u};
      std::memcpy(multiLightBatches128[b].pushConstants.data(), &pcLight, sizeof(pcLight));
    }
    ComputeKernel kClass = kernelClassifySpecialized[8] ? kernelClassifySpecialized[8] : kernelClassify;
    PushConstantsClassify pcClassify{rayCount, 8, 0, seed, dumpFlag, renderWidth, renderHeight, materialCapacity, 2, sceneTypeVal, isGltfVal, 128u, 1u};
    vContext->setKernelArg(kClass, 10, sizeof(pcClassify), &pcClassify);

    vContext->dispatchWorkListSequence(
        nullptr,
        kClass, (rayCount + 31) / 32, 1, 1,
        kernelResolve,
        kernelMultiLight, indirectBuffer, multiLightBatches128,
        false /* isPingPong */,
        isDGCAvailable ? &dgcInfoStandard : nullptr, isDGCAvailable ? 6u : 0u);
    break;
  }
  case 16: { // Stage: Traversal Divergence - Alpha Cutout Geometry
    vContext->dispatch(kernelReset, 1, 1, 1, 32, 1, 1);
    PushConstantsClassify pcClassify{rayCount, 7, 0, seed, dumpFlag, renderWidth, renderHeight, materialCapacity, 2, sceneTypeVal, isGltfVal, 1u, 1u};
    vContext->setKernelArg(kernelClassify, 10, sizeof(pcClassify), &pcClassify);
    vContext->dispatch(kernelClassify, (rayCount + 31) / 32, 1, 1, 32, 1, 1);
    break;
  }
  case 17: { // Stage: BVH Traversal - Linear 1D Scanline
    ComputeKernel kTrad = getTradKernel(3u);
    PushConstantsTraditional pc{rayCount, 3, 1, seed, 0, renderWidth, renderHeight, 0, sceneTypeVal, isGltfVal, 1u};
    vContext->setKernelArg(kTrad, 8, sizeof(pc), &pc);
    vContext->dispatch(kTrad, (rayCount + 31) / 32, 1, 1, 32, 1, 1);
    break;
  }
  case 18: { // Stage: BVH Traversal - 2D Morton Z-Curve (8x4)
    ComputeKernel kTrad = getTradKernel(3u);
    PushConstantsTraditional pc{rayCount, 3, 1, seed, 0, renderWidth, renderHeight, 2, sceneTypeVal, isGltfVal, 1u};
    vContext->setKernelArg(kTrad, 8, sizeof(pc), &pc);
    vContext->dispatch(kTrad, (rayCount + 31) / 32, 1, 1, 32, 1, 1);
    break;
  }
  case 19: { // Stage: Queue Compaction - 128B Expanded Stream
    vContext->dispatch(kernelReset, 1, 1, 1, 32, 1, 1);
    PushConstantsClassify pcClassify{rayCount, 6, 1, seed, 0, renderWidth, renderHeight, materialCapacity, 2, sceneTypeVal, isGltfVal, 1u, 1u};
    vContext->setKernelArg(kernelClassify, 10, sizeof(pcClassify), &pcClassify);
    vContext->dispatch(kernelClassify, (rayCount + 31) / 32, 1, 1, 32, 1, 1);
    break;
  }
  case 20: { // Stage: Queue Compaction - 16B Wave Ballot Bins
    vContext->dispatch(kernelReset, 1, 1, 1, 32, 1, 1);
    PushConstantsClassify pcClassify{rayCount, 3, 0, seed, 0, renderWidth, renderHeight, octantCapacity, 2, sceneTypeVal, isGltfVal, 1u, 1u};
    vContext->setKernelArg(kernelClassify, 10, sizeof(pcClassify), &pcClassify);
    vContext->dispatch(kernelClassify, (rayCount + 31) / 32, 1, 1, 32, 1, 1);
    break;
  }
  }
#endif
}

void RaySchedulingBench::performVisualVerification(bool isInteractive) {
#ifdef HAVE_VULKAN
  if (!context || !fbTraditional || !fbWorkList) return;
  VulkanContext *vContext = dynamic_cast<VulkanContext *>(context);
  std::shared_ptr<VulkanContext> sharedVk = GetSharedVulkanContextAPI();
  const bool writeDiskFiles = wantDumpRenders || dumpRenders;
  const bool directGpuPreview =
      captureGpuPreviews && vContext && (!sharedVk || sharedVk.get() == vContext);
  const bool crossGpuPreview =
      captureGpuPreviews && sharedVk && (sharedVk.get() != vContext);
  const std::string tag = (sceneType == SceneType::AAAOutdoorForest)
                              ? "forest"
                              : ((sceneType == SceneType::OutdoorLandscape)
                                     ? "outdoor"
                                     : ((sceneType == SceneType::IndoorAtrium) ? "indoor" : "showroom"));

  if (!isDGCAvailable || !isDGCExecutionSetAvailable) {
    if (context && !context->isQuiet()) {
      std::cout << "\r\033[K[Info] Skipping Megakernel vs. DGC ExecutionSet visual parity verification: "
                << (!isDGCAvailable
                        ? "VK_EXT_device_generated_commands unsupported on this device/driver.\n"
                        : "VK_EXT_device_generated_commands IndirectExecutionSet unsupported for compute on this driver.\n");
    }
    if (writeDiskFiles || captureGpuPreviews) {
      dumpPipelineBreakdown(tag, isInteractive);
    }
    return;
  }

  if (isInteractive && context && !context->isQuiet()) {
    std::cout << "\r\033[K  \033[36m⠋\033[0m [1/3] Tonemapping and exporting primary 4K frames..." << std::flush;
  }

  auto emitJsonDoc = [&](const std::string &jsonRelKey,
                         const std::string &diskPath,
                         yyjson_mut_doc *doc) {
    if (!doc) return;
    size_t len = 0;
    char *jsonStr = yyjson_mut_write(doc, YYJSON_WRITE_PRETTY_TWO_SPACES, &len);
    if (jsonStr) {
      std::string content(jsonStr, len);
      content.push_back('\n');
      free(jsonStr);
      if (vContext) {
        vContext->storeInMemoryJson(jsonRelKey, content);
      }
      if (sharedVk && sharedVk.get() != vContext) {
        sharedVk->storeInMemoryJson(jsonRelKey, content);
      }
      if (writeDiskFiles && !diskPath.empty()) {
        std::ofstream jf(diskPath, std::ios::binary);
        if (jf.is_open()) {
          jf.write(content.data(), static_cast<std::streamsize>(content.size()));
        }
      }
    }
    yyjson_mut_doc_free(doc);
  };

  // Explicitly render one complete Path Tracing (1 SPP) frame from each pipeline with dump enabled
  uint32_t savedSpp = samplesPerPixel;
  samplesPerPixel = 1;
  captureFramebuffer = true;
  syncDgcDumpFlag(1u);
  Run(4);
  context->waitIdle();
  Run(5);
  context->waitIdle();

  uint32_t activeSeqCount = 8u;
  if (dgcSequenceCountBuffer) {
    context->readBuffer(dgcSequenceCountBuffer, 0, sizeof(activeSeqCount), &activeSeqCount);
    activeSeqCount = std::min(activeSeqCount, 8u);
  }

  uint32_t width = renderWidth, height = renderHeight;
  size_t bufferSize = width * height * sizeof(float) * 4;

  if (directGpuPreview) {
    vContext->captureBufferToSharedPreviewImage(
        "render_" + tag + "_traditional_megakernel.png", fbTraditional, fbTraditional, width, height, 0u, cachedKernelDir);
    vContext->captureBufferToSharedPreviewImage(
        "render_" + tag + "_worklist_dgc.png", fbWorkList, fbWorkList, width, height, 0u, cachedKernelDir);
    vContext->captureBufferToSharedPreviewImage(
        "render_" + tag + "_difference_heatmap.png", fbTraditional, fbWorkList, width, height, 1u, cachedKernelDir);
    vContext->captureBufferToSharedPreviewImage(
        "render_" + tag + "_pathtracing_1spp_traditional.png", fbTraditional, fbTraditional, width, height, 0u, cachedKernelDir);
    vContext->captureBufferToSharedPreviewImage(
        "render_" + tag + "_pathtracing_1spp_worklist.png", fbWorkList, fbWorkList, width, height, 0u, cachedKernelDir);
    vContext->captureBufferToSharedPreviewImage(
        "render_" + tag + "_pathtracing_1spp_difference.png", fbTraditional, fbWorkList, width, height, 1u, cachedKernelDir);
  }

  std::vector<float> hdrTrad(width * height * 4, 0.0f);
  std::vector<float> hdrWork(width * height * 4, 0.0f);

  context->readBuffer(fbTraditional, 0, bufferSize, hdrTrad.data());
  context->readBuffer(fbWorkList, 0, bufferSize, hdrWork.data());

  std::vector<uint8_t> ldrTrad, ldrWork, ldrDiff;
  auto pt1Metrics = gpubench::ImageExport::compareAndTonemap(
      hdrTrad.data(), hdrWork.data(), width, height, ldrTrad, ldrWork, ldrDiff);

  if (crossGpuPreview) {
    sharedVk->uploadRgbToSharedPreviewImage(
        "render_" + tag + "_traditional_megakernel.png", width, height, ldrTrad.data());
    sharedVk->uploadRgbToSharedPreviewImage(
        "render_" + tag + "_worklist_dgc.png", width, height, ldrWork.data());
    sharedVk->uploadRgbToSharedPreviewImage(
        "render_" + tag + "_difference_heatmap.png", width, height, ldrDiff.data());
    sharedVk->uploadRgbToSharedPreviewImage(
        "render_" + tag + "_pathtracing_1spp_traditional.png", width, height, ldrTrad.data());
    sharedVk->uploadRgbToSharedPreviewImage(
        "render_" + tag + "_pathtracing_1spp_worklist.png", width, height, ldrWork.data());
    sharedVk->uploadRgbToSharedPreviewImage(
        "render_" + tag + "_pathtracing_1spp_difference.png", width, height, ldrDiff.data());
  }

  const std::string rendersDir = writeDiskFiles ? resolveRendersDir() : "renders";

  std::string tradPng = rendersDir + "/render_" + tag + "_traditional_megakernel.png";
  std::string workPng = rendersDir + "/render_" + tag + "_worklist_dgc.png";
  std::string diffPng = rendersDir + "/render_" + tag + "_difference_heatmap.png";

  if (writeDiskFiles) {
    gpubench::ImageExport::writePNG(tradPng, width, height, ldrTrad);
    gpubench::ImageExport::writePNG(workPng, width, height, ldrWork);
    gpubench::ImageExport::writePNG(diffPng, width, height, ldrDiff);
    gpubench::ImageExport::writePNG(rendersDir + "/render_" + tag + "_pathtracing_1spp_traditional.png", width, height, ldrTrad);
    gpubench::ImageExport::writePNG(rendersDir + "/render_" + tag + "_pathtracing_1spp_worklist.png", width, height, ldrWork);
    gpubench::ImageExport::writePNG(rendersDir + "/render_" + tag + "_pathtracing_1spp_difference.png", width, height, ldrDiff);
  }

  auto measureGpuMs = [&](auto &&fn, int warmups, int iters) -> double {
    for (int w = 0; w < warmups; ++w) {
      fn();
    }
    context->waitIdle();
    if (vContext && vContext->hasGpuTiming()) {
      std::vector<double> samples;
      samples.reserve(static_cast<size_t>(iters));
      for (int it = 0; it < iters; ++it) {
        vContext->startTiming();
        fn();
        double ms = vContext->stopTiming();
        if (ms > 0.0) samples.push_back(ms);
      }
      if (!samples.empty()) {
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
      }
    }
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < iters; ++it) {
      fn();
    }
    context->waitIdle();
    auto t1 = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(std::max(1, iters));
  };

  auto measureConfigMs = [&](uint32_t cfg, int warmups, int iters) -> double {
    if (cfg >= kNumConfigs || unsupportedConfig[cfg]) {
      return 0.0;
    }
    return measureGpuMs([&]() { Run(cfg); }, warmups, iters);
  };

  captureFramebuffer = false;
  syncDgcDumpFlag(0u);
  context->waitIdle();

  const double frameMsTrad = measureConfigMs(4u, 3, 7);
  const double frameMsLegacy = 0.0;
  const double frameMsWork = measureConfigMs(5u, 3, 7);

  const uint32_t sceneTypeVal =
      (sceneType == SceneType::AAAOutdoorForest) ? 3u
      : ((sceneType == SceneType::OutdoorLandscape) ? 1u
      : ((sceneType == SceneType::IndoorAtrium) ? 2u : 0u));
  const uint32_t isGltfVal = isGltf ? 1u : 0u;

  double bvhMs = 0.0;
  {
    ComputeKernel kBvh = kernelTraditionalSpecialized[3] ? kernelTraditionalSpecialized[3] : kernelTraditional;
    struct {
      uint32_t rayCount, mode, bounces, seed, dumpRenders, width, height, spatialPattern, sceneType, isGltf, spp, sampleIdx;
    } pcBvh{rayCount, 3u, 1u, 1337u, 0u, renderWidth, renderHeight, 2u, sceneTypeVal, isGltfVal, 1u, 0u};
    bvhMs = measureGpuMs([&]() {
      vContext->setKernelArg(kBvh, 8, sizeof(pcBvh), &pcBvh);
      vContext->dispatch(kBvh, (rayCount + 31) / 32, 1, 1, 32, 1, 1);
    }, 3, 7);
  }

  double classifyResolveMs = 0.0;
  {
    if (workListBuffer) {
      std::vector<uint32_t> zeroCounters(48u * 64u, 0u);
      context->writeBuffer(workListBuffer, 0, zeroCounters.size() * sizeof(uint32_t), zeroCounters.data());
      context->waitIdle();
    }
    uint32_t meta = (1u << 8u) | ((bounceDepth & 0xFFu) << 17u);
    uint32_t pcIsect[8] = {
        rayCount, 0u, 1337u, meta, renderWidth, renderHeight, sceneTypeVal, isGltfVal
    };
    struct { uint32_t resetQueue, dgcMode, bounceIndex; } rpcRes{0xFFFFFFFFu, 8u, 0u};
    classifyResolveMs = measureGpuMs([&]() {
      vContext->setKernelArg(kernelPtIntersectPrimary, 7, sizeof(pcIsect), pcIsect);
      vContext->setKernelArg(kernelResolve, 4, sizeof(rpcRes), &rpcRes);
      vContext->beginBatch(2, true);
      vContext->dispatch(kernelPtIntersectPrimary, (rayCount + 31) / 32, 1, 1, 32, 1, 1);
      vContext->dispatch(kernelResolve, 1, 1, 1, 32, 1, 1);
      vContext->endBatch();
    }, 3, 7);
    lastRunConfig = 0xFFFFFFFFu;
  }

  const double matMkMs = measureConfigMs(0u, 2, 5);
  const double matLegacyMs = measureConfigMs(1u, 2, 5);
  const double matDgcMs = isDGCExecutionSetAvailable ? measureConfigMs(2u, 2, 5) : 0.0;

  captureFramebuffer = true;
  syncDgcDumpFlag(1u);

  const double timeSecTrad = frameMsTrad / 1000.0;
  const double timeSecLegacy = frameMsLegacy / 1000.0;
  const double timeSecWork = frameMsWork / 1000.0;
  const double fpsTrad = (timeSecTrad > 0.0) ? (1.0 / timeSecTrad) : 0.0;
  const double mraysTrad = (timeSecTrad > 0.0) ? ((static_cast<double>(rayCount) / timeSecTrad) / 1e6) : 0.0;
  const double fpsLegacy = (timeSecLegacy > 0.0) ? (1.0 / timeSecLegacy) : 0.0;
  const double mraysLegacy = (timeSecLegacy > 0.0) ? ((static_cast<double>(rayCount) / timeSecLegacy) / 1e6) : 0.0;
  const double fpsWork = (timeSecWork > 0.0) ? (1.0 / timeSecWork) : 0.0;
  const double mraysWork = (timeSecWork > 0.0) ? ((static_cast<double>(rayCount) / timeSecWork) / 1e6) : 0.0;

  const double pass1Ms = std::min(classifyResolveMs, std::max(0.01, frameMsWork - 0.01));
  const double measuredBvhMs = std::min(bvhMs, pass1Ms);
  const double cmpMs = std::max(0.005, pass1Ms - measuredBvhMs);
  const double bvhMRays = (measuredBvhMs > 0.0) ? ((static_cast<double>(rayCount) / (measuredBvhMs / 1000.0)) / 1e6) : 0.0;
  const double cmpMRec = (cmpMs > 0.0) ? ((static_cast<double>(rayCount) / (cmpMs / 1000.0)) / 1e6) : 0.0;

  const double shdMsTrad = std::max(0.01, frameMsTrad - measuredBvhMs);
  const double shdMsLegacy = std::max(0.005, frameMsLegacy - pass1Ms);
  const double shdMsWork = std::max(0.005, frameMsWork - pass1Ms);
  const double shdPctTrad = (frameMsTrad > 0.0) ? (shdMsTrad / frameMsTrad * 100.0) : 0.0;
  const double shdPctWork = (frameMsWork > 0.0) ? (shdMsWork / frameMsWork * 100.0) : 0.0;
  const double bvhPctTrad = (frameMsTrad > 0.0) ? (measuredBvhMs / frameMsTrad * 100.0) : 0.0;
  const double bvhPctWork = (frameMsWork > 0.0) ? (measuredBvhMs / frameMsWork * 100.0) : 0.0;
  const double cmpPctWork = (frameMsWork > 0.0) ? (cmpMs / frameMsWork * 100.0) : 0.0;

  const double matMkMhits = (matMkMs > 0.0) ? ((static_cast<double>(rayCount) / (matMkMs / 1000.0)) / 1e6) : 0.0;
  const double matLegacyMhits = (matLegacyMs > 0.0) ? ((static_cast<double>(rayCount) / (matLegacyMs / 1000.0)) / 1e6) : 0.0;
  const double matDgcMhits = (matDgcMs > 0.0) ? ((static_cast<double>(rayCount) / (matDgcMs / 1000.0)) / 1e6) : 0.0;
  const double matDgcVsMk = (matMkMhits > 0.0 && matDgcMhits > 0.0) ? (matDgcMhits / matMkMhits) : 1.0;
  const double matDgcVsLegacy = (matLegacyMhits > 0.0 && matDgcMhits > 0.0) ? (matDgcMhits / matLegacyMhits) : 1.0;

  const double shdMHitsTrad = (matMkMhits > 0.0) ? matMkMhits : ((shdMsTrad > 0.0) ? ((static_cast<double>(rayCount) / (shdMsTrad / 1000.0)) / 1e6) : 0.0);
  const double shdMHitsWork = (matDgcMhits > 0.0) ? matDgcMhits : ((shdMsWork > 0.0) ? ((static_cast<double>(rayCount) / (shdMsWork / 1000.0)) / 1e6) : 0.0);
  const double shdSpeedup = (shdMHitsTrad > 0.0 && shdMHitsWork > 0.0) ? (shdMHitsWork / shdMHitsTrad) : (shdMsTrad / std::max(0.001, shdMsWork));

  KernelResourceUsage mkUsage = vContext->getKernelResourceUsage(kernelTraditionalSpecialized[1] ? kernelTraditionalSpecialized[1] : kernelTraditional);
  KernelResourceUsage classifyUsage = vContext->getKernelResourceUsage(kernelPtIntersectPrimary ? kernelPtIntersectPrimary : (kernelClassifySpecialized[1] ? kernelClassifySpecialized[1] : kernelClassify));
  uint32_t dgcVgprMin = 0u, dgcVgprMax = 0u, dgcVgprSum = 0u, dgcVgprCount = 0u;
  uint32_t dgcWavesMin = 0u, dgcWavesMax = 0u;
  uint32_t dgcCodeMin = 0u, dgcCodeMax = 0u;
  uint64_t dgcCodeSum = 0u;
  for (uint32_t m = 0; m < 8u; ++m) {
    ComputeKernel kSh = kernelPtShadeSpecialized[m] ? kernelPtShadeSpecialized[m] : kernelMaterialSpecialized[m];
    if (!kSh) continue;
    KernelResourceUsage u = vContext->getKernelResourceUsage(kSh);
    if (!u.available) continue;
    if (dgcVgprCount == 0u) {
      dgcVgprMin = dgcVgprMax = u.vgprCount;
      dgcWavesMin = dgcWavesMax = u.maxWavesPerSimd;
      dgcCodeMin = dgcCodeMax = u.codeSizeBytes;
    } else {
      dgcVgprMin = std::min(dgcVgprMin, u.vgprCount);
      dgcVgprMax = std::max(dgcVgprMax, u.vgprCount);
      dgcWavesMin = std::min(dgcWavesMin, u.maxWavesPerSimd);
      dgcWavesMax = std::max(dgcWavesMax, u.maxWavesPerSimd);
      dgcCodeMin = std::min(dgcCodeMin, u.codeSizeBytes);
      dgcCodeMax = std::max(dgcCodeMax, u.codeSizeBytes);
    }
    dgcVgprSum += u.vgprCount;
    dgcCodeSum += u.codeSizeBytes;
    dgcVgprCount++;
  }
  const double dgcVgprAvg = (dgcVgprCount > 0u) ? (static_cast<double>(dgcVgprSum) / static_cast<double>(dgcVgprCount)) : 0.0;
  const double dgcCodeAvg = (dgcVgprCount > 0u) ? (static_cast<double>(dgcCodeSum) / static_cast<double>(dgcVgprCount)) : 0.0;

  auto finiteOr = [](double v, double fallback) {
    return std::isfinite(v) ? v : fallback;
  };
  auto addParityFields = [&](yyjson_mut_doc *doc, yyjson_mut_val *parObj,
                             const gpubench::ImageMetrics &m, bool passed) {
    const double total = (m.totalPixels > 0u) ? static_cast<double>(m.totalPixels) : 1.0;
    const double exactPct = static_cast<double>(m.exactPixels) / total * 100.0;
    const double nearExactPct = static_cast<double>(m.totalPixels - m.diffPixels) / total * 100.0;
    const double diffPct = static_cast<double>(m.diffPixels) / total * 100.0;
    const double hdrExactPct = static_cast<double>(m.hdrExactPixels) / total * 100.0;
    yyjson_mut_obj_add_real(doc, parObj, "psnr", finiteOr(m.psnr, 100.0));
    yyjson_mut_obj_add_real(doc, parObj, "mae", finiteOr(m.mae, 0.0));
    yyjson_mut_obj_add_real(doc, parObj, "rmse", finiteOr(m.rmse, 0.0));
    yyjson_mut_obj_add_uint(doc, parObj, "exact_pixels", m.exactPixels);
    yyjson_mut_obj_add_real(doc, parObj, "exact_pct", finiteOr(exactPct, 0.0));
    yyjson_mut_obj_add_uint(doc, parObj, "ldr_1lsb_pixels", m.ldr1LsbPixels);
    yyjson_mut_obj_add_uint(doc, parObj, "near_exact_pixels", m.totalPixels - m.diffPixels);
    yyjson_mut_obj_add_real(doc, parObj, "near_exact_pct", finiteOr(nearExactPct, 0.0));
    yyjson_mut_obj_add_uint(doc, parObj, "diff_pixels", m.diffPixels);
    yyjson_mut_obj_add_real(doc, parObj, "diff_pct", finiteOr(diffPct, 0.0));
    yyjson_mut_obj_add_real(doc, parObj, "hdr_rmse", finiteOr(m.hdrRmse, 0.0));
    yyjson_mut_obj_add_real(doc, parObj, "hdr_max_abs_delta", finiteOr(m.hdrMaxAbsDelta, 0.0));
    yyjson_mut_obj_add_real(doc, parObj, "hdr_max_rel_delta", finiteOr(m.hdrMaxRelDelta, 0.0));
    yyjson_mut_obj_add_uint(doc, parObj, "hdr_exact_pixels", m.hdrExactPixels);
    yyjson_mut_obj_add_real(doc, parObj, "hdr_exact_pct", finiteOr(hdrExactPct, 0.0));
    yyjson_mut_obj_add_str(doc, parObj, "status", passed ? "VERIFIED PARITY PASSED" : "PARITY FAILED");
  };
  bool passPt1 = (pt1Metrics.psnr >= 45.0f && pt1Metrics.diffPixels <= std::max(32u, (uint32_t)(pt1Metrics.totalPixels * 0.0001f)));

  const char *sceneLabel =
      (sceneType == SceneType::AAAOutdoorForest
           ? "Open-World Forest"
           : ((sceneType == SceneType::OutdoorLandscape)
                  ? "Outdoor Landscape"
                  : ((sceneType == SceneType::IndoorAtrium) ? "Indoor Atrium" : "Showroom Studio")));
  const std::string resDesc =
      std::to_string(width) + "x" + std::to_string(height) + " (" +
      std::to_string(width * height) + " primary rays)";

  {
    yyjson_mut_doc *doc = yyjson_mut_doc_new(nullptr);
    yyjson_mut_val *root = yyjson_mut_obj(doc);
    yyjson_mut_doc_set_root(doc, root);
    yyjson_mut_obj_add_strcpy(doc, root, "gpu", context->getCurrentDeviceInfo().name.c_str());
    yyjson_mut_obj_add_strcpy(doc, root, "scene", sceneLabel);
    yyjson_mut_obj_add_strcpy(doc, root, "resolution", resDesc.c_str());
    yyjson_mut_obj_add_bool(doc, root, "stage_timing_measured", true);

    yyjson_mut_val *tradObj = yyjson_mut_obj_add_obj(doc, root, "traditional");
    yyjson_mut_obj_add_real(doc, tradObj, "fps", finiteOr(fpsTrad, 0.0));
    yyjson_mut_obj_add_real(doc, tradObj, "mrays", finiteOr(mraysTrad, 0.0));
    yyjson_mut_obj_add_real(doc, tradObj, "frame_ms", finiteOr(frameMsTrad, 0.0));
    yyjson_mut_obj_add_real(doc, tradObj, "bvh_ms", finiteOr(measuredBvhMs, 0.0));
    yyjson_mut_obj_add_real(doc, tradObj, "bvh_pct", finiteOr(bvhPctTrad, 0.0));
    yyjson_mut_obj_add_real(doc, tradObj, "bvh_mrays", finiteOr(bvhMRays, 0.0));
    yyjson_mut_obj_add_real(doc, tradObj, "shading_ms", finiteOr(shdMsTrad, 0.0));
    yyjson_mut_obj_add_real(doc, tradObj, "shading_pct", finiteOr(shdPctTrad, 0.0));
    yyjson_mut_obj_add_real(doc, tradObj, "shading_mhits", finiteOr(shdMHitsTrad, 0.0));

    yyjson_mut_val *legObj = yyjson_mut_obj_add_obj(doc, root, "legacy_indirect");
    yyjson_mut_obj_add_real(doc, legObj, "fps", finiteOr(fpsLegacy, 0.0));
    yyjson_mut_obj_add_real(doc, legObj, "mrays", finiteOr(mraysLegacy, 0.0));
    yyjson_mut_obj_add_real(doc, legObj, "frame_ms", finiteOr(frameMsLegacy, 0.0));
    yyjson_mut_obj_add_real(doc, legObj, "bvh_ms", finiteOr(measuredBvhMs, 0.0));
    yyjson_mut_obj_add_real(doc, legObj, "compaction_ms", finiteOr(cmpMs, 0.0));
    yyjson_mut_obj_add_real(doc, legObj, "shading_ms", finiteOr(shdMsLegacy, 0.0));

    yyjson_mut_val *workObj = yyjson_mut_obj_add_obj(doc, root, "worklist");
    yyjson_mut_obj_add_real(doc, workObj, "fps", finiteOr(fpsWork, 0.0));
    yyjson_mut_obj_add_real(doc, workObj, "mrays", finiteOr(mraysWork, 0.0));
    yyjson_mut_obj_add_real(doc, workObj, "frame_ms", finiteOr(frameMsWork, 0.0));
    yyjson_mut_obj_add_real(doc, workObj, "bvh_ms", finiteOr(measuredBvhMs, 0.0));
    yyjson_mut_obj_add_real(doc, workObj, "bvh_pct", finiteOr(bvhPctWork, 0.0));
    yyjson_mut_obj_add_real(doc, workObj, "bvh_mrays", finiteOr(bvhMRays, 0.0));
    yyjson_mut_obj_add_real(doc, workObj, "compaction_ms", finiteOr(cmpMs, 0.0));
    yyjson_mut_obj_add_real(doc, workObj, "compaction_pct", finiteOr(cmpPctWork, 0.0));
    yyjson_mut_obj_add_real(doc, workObj, "compaction_mrecords", finiteOr(cmpMRec, 0.0));
    yyjson_mut_obj_add_real(doc, workObj, "shading_ms", finiteOr(shdMsWork, 0.0));
    yyjson_mut_obj_add_real(doc, workObj, "shading_pct", finiteOr(shdPctWork, 0.0));
    yyjson_mut_obj_add_real(doc, workObj, "shading_mhits", finiteOr(shdMHitsWork, 0.0));
    yyjson_mut_obj_add_real(doc, workObj, "shading_speedup", finiteOr(shdSpeedup, 1.0));

    yyjson_mut_val *matObj = yyjson_mut_obj_add_obj(doc, root, "material_shading");
    yyjson_mut_obj_add_real(doc, matObj, "mk_mhits", finiteOr(matMkMhits, 0.0));
    yyjson_mut_obj_add_real(doc, matObj, "legacy_indirect_mhits", finiteOr(matLegacyMhits, 0.0));
    yyjson_mut_obj_add_real(doc, matObj, "dgc_mhits", finiteOr(matDgcMhits, 0.0));
    yyjson_mut_obj_add_real(doc, matObj, "dgc_vs_mk_speedup", finiteOr(matDgcVsMk, 1.0));
    yyjson_mut_obj_add_real(doc, matObj, "dgc_vs_legacy_speedup", finiteOr(matDgcVsLegacy, 1.0));

    yyjson_mut_val *telObj = yyjson_mut_obj_add_obj(doc, root, "dgc_telemetry");
    yyjson_mut_obj_add_uint(doc, telObj, "active_sequences", activeSeqCount);
    yyjson_mut_obj_add_uint(doc, telObj, "max_sequences", 8u);
    yyjson_mut_obj_add_bool(doc, telObj, "uses_execution_set", isDGCExecutionSetAvailable);
    yyjson_mut_obj_add_uint(doc, telObj, "mk_vgprs", mkUsage.available ? mkUsage.vgprCount : 0u);
    yyjson_mut_obj_add_uint(doc, telObj, "mk_sgprs", mkUsage.available ? mkUsage.sgprCount : 0u);
    yyjson_mut_obj_add_uint(doc, telObj, "mk_max_waves", mkUsage.available ? mkUsage.maxWavesPerSimd : 0u);
    yyjson_mut_obj_add_uint(doc, telObj, "mk_code_bytes", mkUsage.available ? mkUsage.codeSizeBytes : 0u);
    yyjson_mut_obj_add_uint(doc, telObj, "dgc_vgprs_min", dgcVgprMin);
    yyjson_mut_obj_add_real(doc, telObj, "dgc_vgprs_avg", finiteOr(dgcVgprAvg, 0.0));
    yyjson_mut_obj_add_uint(doc, telObj, "dgc_vgprs_max", dgcVgprMax);
    yyjson_mut_obj_add_uint(doc, telObj, "dgc_max_waves_min", dgcWavesMin);
    yyjson_mut_obj_add_uint(doc, telObj, "dgc_max_waves_max", dgcWavesMax);
    yyjson_mut_obj_add_uint(doc, telObj, "dgc_code_bytes_min", dgcCodeMin);
    yyjson_mut_obj_add_real(doc, telObj, "dgc_code_bytes_avg", finiteOr(dgcCodeAvg, 0.0));
    yyjson_mut_obj_add_uint(doc, telObj, "dgc_code_bytes_max", dgcCodeMax);
    yyjson_mut_obj_add_uint(doc, telObj, "classify_vgprs", classifyUsage.available ? classifyUsage.vgprCount : 0u);
    yyjson_mut_obj_add_uint(doc, telObj, "classify_max_waves", classifyUsage.available ? classifyUsage.maxWavesPerSimd : 0u);

    yyjson_mut_val *parObj = yyjson_mut_obj_add_obj(doc, root, "parity");
    addParityFields(doc, parObj, pt1Metrics, passPt1);

    std::string relKey = "render_" + tag + "_profile.json";
    emitJsonDoc(relKey, rendersDir + "/" + relKey, doc);
  }

  if (isInteractive && context && !context->isQuiet()) {
    std::cout << "\r\033[K  \033[36m⠋\033[0m [2/3] Multi-bounce path tracing convergence (1 & 16 SPP)..." << std::flush;
  }

  {
    std::string scenePt1 = std::string(sceneLabel) + " - Path Tracing (1 SPP)";

    yyjson_mut_doc *doc = yyjson_mut_doc_new(nullptr);
    yyjson_mut_val *root = yyjson_mut_obj(doc);
    yyjson_mut_doc_set_root(doc, root);
    yyjson_mut_obj_add_strcpy(doc, root, "gpu", context->getCurrentDeviceInfo().name.c_str());
    yyjson_mut_obj_add_strcpy(doc, root, "scene", scenePt1.c_str());
    yyjson_mut_obj_add_strcpy(doc, root, "resolution", resDesc.c_str());

    yyjson_mut_val *tradObj = yyjson_mut_obj_add_obj(doc, root, "traditional");
    yyjson_mut_obj_add_real(doc, tradObj, "fps", finiteOr(fpsTrad, 0.0));
    yyjson_mut_obj_add_real(doc, tradObj, "mrays", finiteOr(mraysTrad, 0.0));
    yyjson_mut_obj_add_real(doc, tradObj, "frame_ms", finiteOr(frameMsTrad, 0.0));

    yyjson_mut_val *workObj = yyjson_mut_obj_add_obj(doc, root, "worklist");
    yyjson_mut_obj_add_real(doc, workObj, "fps", finiteOr(fpsWork, 0.0));
    yyjson_mut_obj_add_real(doc, workObj, "mrays", finiteOr(mraysWork, 0.0));
    yyjson_mut_obj_add_real(doc, workObj, "frame_ms", finiteOr(frameMsWork, 0.0));

    yyjson_mut_val *parObj = yyjson_mut_obj_add_obj(doc, root, "parity");
    addParityFields(doc, parObj, pt1Metrics, passPt1);

    std::string relKey = "render_" + tag + "_pt1_profile.json";
    emitJsonDoc(relKey, rendersDir + "/" + relKey, doc);
  }

  // Render and dump 16 SPP Path Tracing
  Run(7);
  context->waitIdle();
  Run(8);
  context->waitIdle();
  if (directGpuPreview) {
    vContext->captureBufferToSharedPreviewImage(
        "render_" + tag + "_pathtracing_16spp_traditional.png", fbTraditional, fbTraditional, width, height, 0u, cachedKernelDir);
    vContext->captureBufferToSharedPreviewImage(
        "render_" + tag + "_pathtracing_16spp_worklist.png", fbWorkList, fbWorkList, width, height, 0u, cachedKernelDir);
    vContext->captureBufferToSharedPreviewImage(
        "render_" + tag + "_pathtracing_16spp_difference.png", fbTraditional, fbWorkList, width, height, 1u, cachedKernelDir);
  }
  context->readBuffer(fbTraditional, 0, bufferSize, hdrTrad.data());
  context->readBuffer(fbWorkList, 0, bufferSize, hdrWork.data());
  auto pt16Metrics = gpubench::ImageExport::compareAndTonemap(
      hdrTrad.data(), hdrWork.data(), width, height, ldrTrad, ldrWork, ldrDiff);
  samplesPerPixel = savedSpp;

  if (crossGpuPreview) {
    sharedVk->uploadRgbToSharedPreviewImage(
        "render_" + tag + "_pathtracing_16spp_traditional.png", width, height, ldrTrad.data());
    sharedVk->uploadRgbToSharedPreviewImage(
        "render_" + tag + "_pathtracing_16spp_worklist.png", width, height, ldrWork.data());
    sharedVk->uploadRgbToSharedPreviewImage(
        "render_" + tag + "_pathtracing_16spp_difference.png", width, height, ldrDiff.data());
  }

  if (writeDiskFiles) {
    gpubench::ImageExport::writePNG(rendersDir + "/render_" + tag + "_pathtracing_16spp_traditional.png", width, height, ldrTrad);
    gpubench::ImageExport::writePNG(rendersDir + "/render_" + tag + "_pathtracing_16spp_worklist.png", width, height, ldrWork);
    gpubench::ImageExport::writePNG(rendersDir + "/render_" + tag + "_pathtracing_16spp_difference.png", width, height, ldrDiff);
  }

  captureFramebuffer = false;
  syncDgcDumpFlag(0u);
  const double pt16MsTrad = measureConfigMs(7u, 1, 2);
  const double pt16MsWork = measureConfigMs(8u, 1, 2);
  captureFramebuffer = true;
  syncDgcDumpFlag(1u);

  const uint32_t passes7 = lastCompletedPasses[7] > 0 ? lastCompletedPasses[7] : 16u;
  const uint32_t passes8 = lastCompletedPasses[8] > 0 ? lastCompletedPasses[8] : 16u;
  const double pt16TimeTrad = pt16MsTrad / 1000.0;
  const double pt16FpsTrad = (pt16TimeTrad > 0.0) ? (1.0 / pt16TimeTrad) : 0.0;
  const double pt16MRaysTrad = (pt16TimeTrad > 0.0) ? ((static_cast<double>(rayCount) * passes7 / pt16TimeTrad) / 1e6) : 0.0;

  const double pt16TimeWork = pt16MsWork / 1000.0;
  const double pt16FpsWork = (pt16TimeWork > 0.0) ? (1.0 / pt16TimeWork) : 0.0;
  const double pt16MRaysWork = (pt16TimeWork > 0.0) ? ((static_cast<double>(rayCount) * passes8 / pt16TimeWork) / 1e6) : 0.0;

  bool passPt16 = (pt16Metrics.psnr >= 45.0f && pt16Metrics.diffPixels <= std::max(32u, (uint32_t)(pt16Metrics.totalPixels * 0.0001f)));

  {
    std::string scenePt16 = std::string(sceneLabel) + " - Path Tracing (16 SPP)";

    yyjson_mut_doc *doc = yyjson_mut_doc_new(nullptr);
    yyjson_mut_val *root = yyjson_mut_obj(doc);
    yyjson_mut_doc_set_root(doc, root);
    yyjson_mut_obj_add_strcpy(doc, root, "gpu", context->getCurrentDeviceInfo().name.c_str());
    yyjson_mut_obj_add_strcpy(doc, root, "scene", scenePt16.c_str());
    yyjson_mut_obj_add_strcpy(doc, root, "resolution", resDesc.c_str());

    yyjson_mut_val *tradObj = yyjson_mut_obj_add_obj(doc, root, "traditional");
    yyjson_mut_obj_add_real(doc, tradObj, "fps", finiteOr(pt16FpsTrad, 0.0));
    yyjson_mut_obj_add_real(doc, tradObj, "mrays", finiteOr(pt16MRaysTrad, 0.0));
    yyjson_mut_obj_add_real(doc, tradObj, "frame_ms", finiteOr(pt16MsTrad, 0.0));

    yyjson_mut_val *workObj = yyjson_mut_obj_add_obj(doc, root, "worklist");
    yyjson_mut_obj_add_real(doc, workObj, "fps", finiteOr(pt16FpsWork, 0.0));
    yyjson_mut_obj_add_real(doc, workObj, "mrays", finiteOr(pt16MRaysWork, 0.0));
    yyjson_mut_obj_add_real(doc, workObj, "frame_ms", finiteOr(pt16MsWork, 0.0));

    yyjson_mut_val *parObj = yyjson_mut_obj_add_obj(doc, root, "parity");
    addParityFields(doc, parObj, pt16Metrics, passPt16);

    std::string relKey = "render_" + tag + "_pt16_profile.json";
    emitJsonDoc(relKey, rendersDir + "/" + relKey, doc);
  }

  // Render and dump 128 Lights Multi-Light Evaluation
  Run(14);
  context->waitIdle();
  Run(15);
  context->waitIdle();
  if (directGpuPreview) {
    vContext->captureBufferToSharedPreviewImage(
        "render_" + tag + "_multilight_128_traditional.png", fbTraditional, fbTraditional, width, height, 0u, cachedKernelDir);
    vContext->captureBufferToSharedPreviewImage(
        "render_" + tag + "_multilight_128_dgc.png", fbWorkList, fbWorkList, width, height, 0u, cachedKernelDir);
    vContext->captureBufferToSharedPreviewImage(
        "render_" + tag + "_multilight_128_difference.png", fbTraditional, fbWorkList, width, height, 1u, cachedKernelDir);
  }
  context->readBuffer(fbTraditional, 0, bufferSize, hdrTrad.data());
  context->readBuffer(fbWorkList, 0, bufferSize, hdrWork.data());
  auto mlMetrics = gpubench::ImageExport::compareAndTonemap(
      hdrTrad.data(), hdrWork.data(), width, height, ldrTrad, ldrWork, ldrDiff);
  if (crossGpuPreview) {
    sharedVk->uploadRgbToSharedPreviewImage(
        "render_" + tag + "_multilight_128_traditional.png", width, height, ldrTrad.data());
    sharedVk->uploadRgbToSharedPreviewImage(
        "render_" + tag + "_multilight_128_dgc.png", width, height, ldrWork.data());
    sharedVk->uploadRgbToSharedPreviewImage(
        "render_" + tag + "_multilight_128_difference.png", width, height, ldrDiff.data());
  }
  if (writeDiskFiles) {
    gpubench::ImageExport::writePNG(rendersDir + "/render_" + tag + "_multilight_128_traditional.png", width, height, ldrTrad);
    gpubench::ImageExport::writePNG(rendersDir + "/render_" + tag + "_multilight_128_dgc.png", width, height, ldrWork);
    gpubench::ImageExport::writePNG(rendersDir + "/render_" + tag + "_multilight_128_difference.png", width, height, ldrDiff);
  }

  // Render and dump Alpha Cutout Traversal Divergence (Config 16)
  Run(16);
  context->waitIdle();
  if (directGpuPreview) {
    vContext->captureBufferToSharedPreviewImage(
        "render_" + tag + "_alpha_cutout.png", fbWorkList, fbWorkList, width, height, 0u, cachedKernelDir);
  }
  if (writeDiskFiles || crossGpuPreview) {
    context->readBuffer(fbWorkList, 0, bufferSize, hdrWork.data());
    std::vector<uint8_t> ldrAlpha(width * height * 3, 0);
    for (uint32_t i = 0; i < width * height; ++i) {
      ldrAlpha[i * 3 + 0] = gpubench::ImageExport::floatToSrgb(hdrWork[i * 4 + 0]);
      ldrAlpha[i * 3 + 1] = gpubench::ImageExport::floatToSrgb(hdrWork[i * 4 + 1]);
      ldrAlpha[i * 3 + 2] = gpubench::ImageExport::floatToSrgb(hdrWork[i * 4 + 2]);
    }
    if (crossGpuPreview) {
      sharedVk->uploadRgbToSharedPreviewImage(
          "render_" + tag + "_alpha_cutout.png", width, height, ldrAlpha.data());
    }
    if (writeDiskFiles) {
      std::string alphaPng = rendersDir + "/render_" + tag + "_alpha_cutout.png";
      gpubench::ImageExport::writePNG(alphaPng, width, height, ldrAlpha);
    }
  }

  // Step-by-step pipeline decomposition breakdown
  dumpPipelineBreakdown(tag, isInteractive);
  captureFramebuffer = false;
  dumpRenders = false;
  syncDgcDumpFlag(0u);

  if (isInteractive && context && !context->isQuiet()) {
    std::cout << "\r\033[K" << std::flush;
  }

  std::string sceneTitle = std::string(sceneLabel) + " Scenario";

  double speedup = (timeSecWork > 0.0 && timeSecTrad > 0.0) ? (timeSecTrad / timeSecWork) : 1.0;
  double queueFootprintMb = (sizeof(uint32_t) * 4096u + (size_t)16 * queueCapacity * sizeof(float) * 4) / (1024.0 * 1024.0);
  double vramTrafficMb = (static_cast<double>(rayCount) * 64.0) / (1024.0 * 1024.0);

  bool passML = (mlMetrics.psnr >= 45.0f && mlMetrics.diffPixels <= std::max(32u, (uint32_t)(mlMetrics.totalPixels * 0.0001f)));

  if (context && !context->isQuiet()) {
    std::cout << "\n\033[1m\033[36m╭─ Ray Scheduling Visual & Analytical Parity: " << sceneTitle << " ─────────────────────────────────────╮\033[0m\n";
    std::cout << "│ \033[1mResolution\033[0m          : " << width << " x " << height << " (" << (width * height) << " rays)\n";
    std::cout << "│ \033[1mMegakernel Render\033[0m   : \033[33m" << (writeDiskFiles ? tradPng : "[GPU SharedPreviewImage]") << "\033[0m\n";
    std::cout << "│ \033[1mDGC Render\033[0m          : \033[33m" << (writeDiskFiles ? workPng : "[GPU SharedPreviewImage]") << "\033[0m\n";
    std::cout << "│ \033[1mDifference Heatmap\033[0m  : \033[33m" << (writeDiskFiles ? diffPng : "[GPU SharedPreviewImage]") << "\033[0m (10x amplified)\n";
    std::cout << "├───────────────────────────────────────────────────────────────────────────────────────────────────┤\n";
    std::cout << "│ \033[1mPath Tracing (1 SPP) Performance (" << width << "x" << height << "):\033[0m\n";
    std::cout << "│   • Traditional Megakernel : \033[36m" << std::fixed << std::setprecision(2) << mraysTrad
              << " MRays/s\033[0m | \033[32m" << std::setprecision(1) << fpsTrad << " FPS\033[0m ("
              << std::setprecision(2) << frameMsTrad << " ms/frame)\n";
    std::cout << "│   • Wavefront DGC Ping-Pong: \033[36m" << std::fixed << std::setprecision(2) << mraysWork
              << " MRays/s\033[0m | \033[32m" << std::setprecision(1) << fpsWork << " FPS\033[0m ("
              << std::setprecision(2) << frameMsWork << " ms/frame) ["
              << std::setprecision(2) << speedup << "x vs MK]\n";
    if (matMkMhits > 0.0 && matDgcMhits > 0.0) {
      std::cout << "│   • Isolated Material Stage: \033[36m" << std::fixed << std::setprecision(1)
                << matMkMhits << " (MK) vs " << matLegacyMhits << " (Legacy) vs "
                << matDgcMhits << " MHits/s (DGC ExecutionSet, " << std::setprecision(2)
                << matDgcVsMk << "x vs MK)\033[0m\n";
    }

    if (recordedInvocations[17] > 0 && recordedInvocations[18] > 0) {
      std::cout << "├───────────────────────────────────────────────────────────────────────────────────────────────────┤\n";
      std::cout << "│ \033[1mPrimary Ray Spatial Reordering Analysis (BVH Traversal Cache Locality):\033[0m\n";
      double timeSec17 = (recordedTimeMs[17] / 1000.0) / static_cast<double>(recordedInvocations[17]);
      double mrays17 = (static_cast<double>(rayCount) / timeSec17) / 1e6;
      std::cout << "│   1. Linear Scanline (32x1 Baseline)  : \033[36m" << std::fixed << std::setprecision(2) << mrays17 << " MRays/s\033[0m ("
                << std::setprecision(3) << (timeSec17 * 1000.0) << " ms) [1.00x baseline]\n";
      double timeSec18 = (recordedTimeMs[18] / 1000.0) / static_cast<double>(recordedInvocations[18]);
      double mrays18 = (static_cast<double>(rayCount) / timeSec18) / 1e6;
      std::cout << "│   2. 2D Morton Z-Curve (8x4 Quads)    : \033[36m" << std::fixed << std::setprecision(2) << mrays18 << " MRays/s\033[0m ("
                << std::setprecision(3) << (timeSec18 * 1000.0) << " ms) [\033[32m" << std::setprecision(2) << (mrays18 / mrays17) << "x speedup\033[0m]\n";
    }

    auto printParityRow = [&](const char *label, const gpubench::ImageMetrics &m, bool passed) {
      const float tot = (m.totalPixels > 0u) ? static_cast<float>(m.totalPixels) : 1.0f;
      const float ldrExact = static_cast<float>(m.exactPixels) / tot * 100.0f;
      const float hdrExact = static_cast<float>(m.hdrExactPixels) / tot * 100.0f;
      std::cout << "│   • " << std::left << std::setw(26) << label << std::right << ": \033[32m"
                << std::fixed << std::setprecision(2) << ldrExact << "% LDR exact\033[0m | \033[36m"
                << hdrExact << "% HDR FP32 exact\033[0m (RMSE " << std::scientific << std::setprecision(2)
                << m.hdrRmse << ", max Δ " << m.hdrMaxAbsDelta << std::fixed << ") | PSNR \033[36m"
                << std::setprecision(2) << m.psnr << " dB\033[0m ("
                << (passed ? "\033[32mVERIFIED: PASS\033[0m" : "\033[31mFAIL\033[0m") << ")\n";
    };
    std::cout << "├───────────────────────────────────────────────────────────────────────────────────────────────────┤\n";
    std::cout << "│ \033[1mAnalytical Parity Verification:\033[0m\n";
    printParityRow("Scene Path Tracing (1 SPP)", pt1Metrics, passPt1);
    printParityRow("Scene Path Tracing (16 SPP)", pt16Metrics, passPt16);
    printParityRow("Multi-Light (128 Lights)", mlMetrics, passML);
    std::cout << "│   • Wavefront Queue Footprint  : " << std::fixed << std::setprecision(2) << queueFootprintMb << " MB\n";
    std::cout << "│   • Queue VRAM Traffic / Pass  : " << std::fixed << std::setprecision(2) << vramTrafficMb << " MB (Megakernel: 0 MB)\n";
    if (passPt1 && passPt16 && passML) {
      std::cout << "│   \033[1m\033[32m✔ VISUAL PARITY GATE: PASSED (All configurations within physical parity tolerance)\033[0m\n";
    } else {
      std::cout << "│   \033[1m\033[31m✖ VISUAL PARITY GATE: FAILED (Rendered frames diverged beyond tolerance)\033[0m\n";
    }
    std::cout << "\033[1m\033[36m╰───────────────────────────────────────────────────────────────────────────────────────────────────╯\033[0m\n\n";
  }

  if (!passPt1 || !passPt16 || !passML) {
    parityFailure = true;
    std::cerr << "\n[PARITY GATE FAILURE] Visual parity verification failed:\n";
    if (!passPt1) {
      std::cerr << "  - Scene Path Tracing (1 SPP) failed: PSNR=" << pt1Metrics.psnr << " dB, Discrepant=" << pt1Metrics.diffPixels << "\n";
    }
    if (!passPt16) {
      std::cerr << "  - Scene Path Tracing (16 SPP) failed: PSNR=" << pt16Metrics.psnr << " dB, Discrepant=" << pt16Metrics.diffPixels << "\n";
    }
    if (!passML) {
      std::cerr << "  - Multi-Light (128 Lights) failed: PSNR=" << mlMetrics.psnr << " dB, Discrepant=" << mlMetrics.diffPixels << "\n";
    }
    if (verifyParity) {
      throw std::runtime_error("Visual parity verification failed: rendered frames between Megakernel and DGC diverged beyond acceptable threshold (PSNR < 45 dB or discrepancy > 0.01%).");
    }
  }

#endif
}

void RaySchedulingBench::dumpPipelineBreakdown(const std::string &tag, bool isInteractive) {
#ifdef HAVE_VULKAN
  if (!context || !fbTraditional || !kernelTraditional) return;
  VulkanContext *vContext = static_cast<VulkanContext *>(context);
  std::shared_ptr<VulkanContext> sharedVk = GetSharedVulkanContextAPI();
  const bool writeDiskFiles = wantDumpRenders || dumpRenders;
  const bool directGpuPreview =
      captureGpuPreviews && vContext && (!sharedVk || sharedVk.get() == vContext);
  const bool crossGpuPreview =
      captureGpuPreviews && sharedVk && (sharedVk.get() != vContext);

  uint32_t width = renderWidth, height = renderHeight;
  size_t bufferSize = width * height * sizeof(float) * 4;
  std::vector<float> hdrBuf;
  std::vector<uint8_t> ldrBuf;
  if (writeDiskFiles || crossGpuPreview) {
    hdrBuf.assign(width * height * 4, 0.0f);
    ldrBuf.assign(width * height * 3, 0);
  }

  uint32_t sceneTypeVal = (sceneType == SceneType::AAAOutdoorForest) ? 3u : ((sceneType == SceneType::OutdoorLandscape) ? 1u : ((sceneType == SceneType::IndoorAtrium) ? 2u : 0u));
  uint32_t isGltfVal = isGltf ? 1u : 0u;

  struct PushConstantsTraditional {
    uint32_t rayCount;
    uint32_t mode;
    uint32_t bounces;
    uint32_t seed;
    uint32_t dumpRenders;
    uint32_t width;
    uint32_t height;
    uint32_t spatialPattern;
    uint32_t sceneType;
    uint32_t isGltf;
    uint32_t spp;
    uint32_t sampleIdx{0};
  };

  struct StageConfig {
    std::string id;
    std::string title;
    std::string passType;
    uint32_t mode;
    uint32_t bounces;
    uint32_t spp;
    double rayMultiplier;
  };

  std::vector<StageConfig> stages = {
    {"stage1_bvh", "BVH Traversal Complexity Heatmap", "Ray Query Step Profiling (Linear Turbo Map)", 6, 1, 1, 1.0},
    {"stage2_primary", "Primary Surface G-Buffer Normals", "Primary Ray Cast (Vulkan 1.4 RQ)", 7, 1, 1, 1.0},
    {"stage3_shadow", "Sun Occlusion Shadow Mask", "Directional Shadow Traversal", 8, 1, 1, 1.0},
    {"stage4_rtao", "Ray-Traced Ambient Occlusion (RTAO)", "Stratified Hemisphere Occlusion (4 Rays)", 9, 1, 1, 1.0},
    {"stage5_direct", "Direct Hybrid PBR Shading", "Direct Analytic Sun + GGX Specular + Shadows + RTAO", 12, 1, 1, 1.0},
    {"stage6_indirect", "Secondary Indirect GI Bounce", "Cosine-Sampled Diffuse Radiance (4 Rays)", 10, 1, 1, 1.0},
    {"stage7_final", "Final Beauty Render", "Full Pipeline Composite (Primary + Direct + Indirect + IBL)", 0, 1, 1, 1.0}
  };

  struct StageResult {
    std::string id;
    std::string title;
    std::string passType;
    double timeMs;
    double mrays;
    double fps;
    std::string pngPath;
  };
  std::vector<StageResult> stageResults;

  const std::string rendersDir = writeDiskFiles ? resolveRendersDir() : "renders";

  for (size_t sIdx = 0; sIdx < stages.size(); ++sIdx) {
    const auto &st = stages[sIdx];
    if (isInteractive && context && !context->isQuiet()) {
      std::cout << "\r\033[K  \033[36m⠋\033[0m [3/3] Pipeline stage [" << (sIdx + 1) << "/" << stages.size() << "]: "
                << st.title << "..." << std::flush;
    }
    // Warmup
    for (int w = 0; w < 2; ++w) {
      for (uint32_t s = 0; s < st.spp; ++s) {
        PushConstantsTraditional pc{rayCount, st.mode, st.bounces, 1337u + s * 7919u, 0u, renderWidth, renderHeight, 2, sceneTypeVal, isGltfVal, st.spp, s};
        vContext->setKernelArg(kernelTraditional, 8, sizeof(pc), &pc);
        vContext->dispatch(kernelTraditional, (rayCount + 31) / 32, 1, 1, 32, 1, 1);
      }
    }
    context->waitIdle();

    // Timed runs (without dumpRenders framebuffer store overhead)
    const int iters = (st.spp > 1) ? 3 : 6;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < iters; ++it) {
      for (uint32_t s = 0; s < st.spp; ++s) {
        PushConstantsTraditional pc{rayCount, st.mode, st.bounces, 1337u + s * 7919u, 0u, renderWidth, renderHeight, 2, sceneTypeVal, isGltfVal, st.spp, s};
        vContext->setKernelArg(kernelTraditional, 8, sizeof(pc), &pc);
        vContext->dispatch(kernelTraditional, (rayCount + 31) / 32, 1, 1, 32, 1, 1);
      }
    }
    context->waitIdle();
    auto t1 = std::chrono::high_resolution_clock::now();
    double timeSec = std::chrono::duration<double>(t1 - t0).count() / static_cast<double>(iters);
    double timeMs = timeSec * 1000.0;
    double mrays = (timeSec > 0.0) ? ((static_cast<double>(rayCount) * st.rayMultiplier / timeSec) / 1e6) : 0.0;
    double fps = (timeSec > 0.0) ? (1.0 / timeSec) : 0.0;

    // Untimed pass with dumpRenders=1u to capture framebuffer for GPU preview / PNG export
    for (uint32_t s = 0; s < st.spp; ++s) {
      PushConstantsTraditional pc{rayCount, st.mode, st.bounces, 1337u + s * 7919u, 1u, renderWidth, renderHeight, 2, sceneTypeVal, isGltfVal, st.spp, s};
      vContext->setKernelArg(kernelTraditional, 8, sizeof(pc), &pc);
      vContext->dispatch(kernelTraditional, (rayCount + 31) / 32, 1, 1, 32, 1, 1);
    }
    context->waitIdle();

    std::string relPngKey = "render_" + tag + "_" + st.id + ".png";
    std::string pngPath = rendersDir + "/" + relPngKey;
    if (directGpuPreview) {
      vContext->captureBufferToSharedPreviewImage(
          relPngKey, fbTraditional, fbTraditional, width, height, 0u, cachedKernelDir);
    }

    if (writeDiskFiles || crossGpuPreview) {
      context->readBuffer(fbTraditional, 0, bufferSize, hdrBuf.data());
      for (uint32_t i = 0; i < width * height; ++i) {
        ldrBuf[i * 3 + 0] = gpubench::ImageExport::floatToSrgb(hdrBuf[i * 4 + 0]);
        ldrBuf[i * 3 + 1] = gpubench::ImageExport::floatToSrgb(hdrBuf[i * 4 + 1]);
        ldrBuf[i * 3 + 2] = gpubench::ImageExport::floatToSrgb(hdrBuf[i * 4 + 2]);
      }
      if (crossGpuPreview) {
        sharedVk->uploadRgbToSharedPreviewImage(relPngKey, width, height, ldrBuf.data());
      }
      if (writeDiskFiles) {
        gpubench::ImageExport::writePNG(pngPath, width, height, ldrBuf);
        if (st.id == "stage7_final") {
          std::string tradPng = rendersDir + "/render_" + tag + "_traditional_megakernel.png";
          if (std::filesystem::exists(tradPng)) {
            std::error_code ec;
            std::filesystem::copy_file(tradPng, pngPath, std::filesystem::copy_options::overwrite_existing, ec);
          }
        }
      }
    }

    stageResults.push_back({st.id, st.title, st.passType, timeMs, mrays, fps, pngPath});
  }

  // Serialize telemetry breakdown JSON via yyjson
  auto finiteNum = [](double v) { return std::isfinite(v) ? v : 0.0; };
  const char *sceneLabel =
      (sceneType == SceneType::AAAOutdoorForest
           ? "Open-World Forest"
           : ((sceneType == SceneType::OutdoorLandscape)
                  ? "Outdoor Landscape"
                  : ((sceneType == SceneType::IndoorAtrium) ? "Indoor Atrium" : "Showroom Studio")));
  std::string resStr = std::to_string(width) + "x" + std::to_string(height);

  yyjson_mut_doc *doc = yyjson_mut_doc_new(nullptr);
  yyjson_mut_val *root = yyjson_mut_obj(doc);
  yyjson_mut_doc_set_root(doc, root);
  yyjson_mut_obj_add_strcpy(doc, root, "gpu", context->getCurrentDeviceInfo().name.c_str());
  yyjson_mut_obj_add_strcpy(doc, root, "scene", sceneLabel);
  yyjson_mut_obj_add_strcpy(doc, root, "tag", tag.c_str());
  yyjson_mut_obj_add_strcpy(doc, root, "resolution", resStr.c_str());
  yyjson_mut_obj_add_uint(doc, root, "triangles", numPrimitives);
  yyjson_mut_obj_add_real(doc, root, "bvh_build_time_ms", finiteNum(bvhBuildTimeMs));

  yyjson_mut_val *stagesArr = yyjson_mut_obj_add_arr(doc, root, "stages");
  for (const auto &sr : stageResults) {
    yyjson_mut_val *stObj = yyjson_mut_arr_add_obj(doc, stagesArr);
    yyjson_mut_obj_add_strcpy(doc, stObj, "id", sr.id.c_str());
    yyjson_mut_obj_add_strcpy(doc, stObj, "title", sr.title.c_str());
    yyjson_mut_obj_add_strcpy(doc, stObj, "pass_type", sr.passType.c_str());
    yyjson_mut_obj_add_real(doc, stObj, "time_ms", finiteNum(sr.timeMs));
    yyjson_mut_obj_add_real(doc, stObj, "mrays", finiteNum(sr.mrays));
    yyjson_mut_obj_add_real(doc, stObj, "fps", finiteNum(sr.fps));
    yyjson_mut_obj_add_strcpy(doc, stObj, "png_file", sr.pngPath.c_str());
  }

  size_t jsonLen = 0;
  char *jsonStr = yyjson_mut_write(doc, YYJSON_WRITE_PRETTY_TWO_SPACES, &jsonLen);
  if (jsonStr) {
    std::string content(jsonStr, jsonLen);
    content.push_back('\n');
    free(jsonStr);
    std::string relKey = "render_" + tag + "_pipeline_breakdown.json";
    vContext->storeInMemoryJson(relKey, content);
    if (sharedVk && sharedVk.get() != vContext) {
      sharedVk->storeInMemoryJson(relKey, content);
    }
    if (writeDiskFiles) {
      std::ofstream jf(rendersDir + "/" + relKey, std::ios::binary);
      if (jf.is_open()) {
        jf.write(content.data(), static_cast<std::streamsize>(content.size()));
      }
    }
  }
  yyjson_mut_doc_free(doc);
#endif
}

void RaySchedulingBench::RunVisualVerification(bool isInteractive) {
#ifdef HAVE_VULKAN
  if (!context) {
    return;
  }

  if (wantDumpRenders || dumpRenders || verifyParity || captureGpuPreviews) {
    try {
      performVisualVerification(isInteractive);
    } catch (const std::exception &e) {
      if (verifyParity) {
        throw;
      }
      std::cerr << "[Warning] Visual verification skipped or failed: "
                << e.what() << std::endl;
    } catch (...) {
      if (verifyParity) {
        throw;
      }
      std::cerr << "[Warning] Visual verification failed due to unknown exception."
                << std::endl;
    }
  }
#endif
}

void RaySchedulingBench::Teardown() {
  serEmulated = false;
  lastDgcDumpFlag = 0xFFFFFFFFu;
  lastRunConfig = 0xFFFFFFFFu;
  compactBvhPositions.clear();
  compactBvhPositions.shrink_to_fit();
#ifdef HAVE_VULKAN
  if (!context) {
    return;
  }

  VulkanContext *vContext = dynamic_cast<VulkanContext *>(context);
  if (vContext) {
    VkDevice device = vContext->getVulkanDevice();

    if (triangleBlas != VK_NULL_HANDLE) {
      if (vkDestroyAccelerationStructureKHR_ptr) {
        vkDestroyAccelerationStructureKHR_ptr(device, triangleBlas, nullptr);
      }
      triangleBlas = VK_NULL_HANDLE;
    }
    if (sceneTlas != VK_NULL_HANDLE) {
      if (vkDestroyAccelerationStructureKHR_ptr) {
        vkDestroyAccelerationStructureKHR_ptr(device, sceneTlas, nullptr);
      }
      sceneTlas = VK_NULL_HANDLE;
    }
  }

  if (kernelTraditional) {
    context->releaseKernel(kernelTraditional);
    kernelTraditional = nullptr;
  }
  for (uint32_t m = 0; m < 12u; ++m) {
    if (kernelTraditionalSpecialized[m]) {
      context->releaseKernel(kernelTraditionalSpecialized[m]);
      kernelTraditionalSpecialized[m] = nullptr;
    }
  }
  if (kernelClassify) {
    context->releaseKernel(kernelClassify);
    kernelClassify = nullptr;
  }
  for (uint32_t m = 0; m < 10; ++m) {
    if (kernelClassifySpecialized[m]) {
      context->releaseKernel(kernelClassifySpecialized[m]);
      kernelClassifySpecialized[m] = nullptr;
    }
  }
  if (kernelMaterial) {
    context->releaseKernel(kernelMaterial);
    kernelMaterial = nullptr;
  }
  if (kernelMaterialGltf) {
    context->releaseKernel(kernelMaterialGltf);
    kernelMaterialGltf = nullptr;
  }
  if (kernelMaterialProcedural) {
    context->releaseKernel(kernelMaterialProcedural);
    kernelMaterialProcedural = nullptr;
  }
  for (uint32_t arch = 0; arch < 8; ++arch) {
    if (kernelMaterialSpecialized[arch]) {
      context->releaseKernel(kernelMaterialSpecialized[arch]);
      kernelMaterialSpecialized[arch] = nullptr;
    }
  }
  if (kernelBounce) {
    context->releaseKernel(kernelBounce);
    kernelBounce = nullptr;
  }
  if (kernelBounceTerminal) {
    context->releaseKernel(kernelBounceTerminal);
    kernelBounceTerminal = nullptr;
  }
  if (kernelBounceGiNonTerm) {
    context->releaseKernel(kernelBounceGiNonTerm);
    kernelBounceGiNonTerm = nullptr;
  }
  if (kernelBounceOctant) {
    context->releaseKernel(kernelBounceOctant);
    kernelBounceOctant = nullptr;
  }
  if (kernelReset) {
    context->releaseKernel(kernelReset);
    kernelReset = nullptr;
  }
  if (kernelResolve) {
    context->releaseKernel(kernelResolve);
    kernelResolve = nullptr;
  }
  if (kernelMultiLight) {
    context->releaseKernel(kernelMultiLight);
    kernelMultiLight = nullptr;
  }
  if (kernelPtIntersectPrimary) {
    context->releaseKernel(kernelPtIntersectPrimary);
    kernelPtIntersectPrimary = nullptr;
  }
  if (kernelPtIntersectSecondary) {
    context->releaseKernel(kernelPtIntersectSecondary);
    kernelPtIntersectSecondary = nullptr;
  }
  for (uint32_t arch = 0; arch < 8u; ++arch) {
    if (kernelPtShadeSpecialized[arch]) {
      context->releaseKernel(kernelPtShadeSpecialized[arch]);
      kernelPtShadeSpecialized[arch] = nullptr;
    }
  }
  if (kernelPtTonemap) {
    context->releaseKernel(kernelPtTonemap);
    kernelPtTonemap = nullptr;
  }
  if (kernelRTP) {
    context->releaseKernel(kernelRTP);
    kernelRTP = nullptr;
  }
  if (kernelRTPSER) {
    context->releaseKernel(kernelRTPSER);
    kernelRTPSER = nullptr;
  }

  if (resultBuffer) {
    context->releaseBuffer(resultBuffer);
    resultBuffer = nullptr;
  }
  if (workListBuffer) {
    context->releaseBuffer(workListBuffer);
    workListBuffer = nullptr;
  }
  if (indirectBuffer) {
    context->releaseBuffer(indirectBuffer);
    indirectBuffer = nullptr;
  }
  if (indirectMaterialBuffer) {
    context->releaseBuffer(indirectMaterialBuffer);
    indirectMaterialBuffer = nullptr;
  }

  if (fbTraditional) {
    context->releaseBuffer(fbTraditional);
    fbTraditional = nullptr;
  }
  if (fbWorkList) {
    context->releaseBuffer(fbWorkList);
    fbWorkList = nullptr;
  }

  if (vertexBuffer) {
    context->releaseBuffer(vertexBuffer);
    vertexBuffer = nullptr;
  }
  if (instanceBuffer) {
    context->releaseBuffer(instanceBuffer);
    instanceBuffer = nullptr;
  }
  if (triangleBlasBuffer) {
    context->releaseBuffer(triangleBlasBuffer);
    triangleBlasBuffer = nullptr;
  }
  if (tlasBuffer) {
    context->releaseBuffer(tlasBuffer);
    tlasBuffer = nullptr;
  }
  if (scratchBuffer) {
    context->releaseBuffer(scratchBuffer);
    scratchBuffer = nullptr;
  }
  if (materialBuffer) {
    context->releaseBuffer(materialBuffer);
    materialBuffer = nullptr;
  }
  if (triangleMaterialBuffer) {
    context->releaseBuffer(triangleMaterialBuffer);
    triangleMaterialBuffer = nullptr;
  }
  if (texHeaderBuffer) {
    context->releaseBuffer(texHeaderBuffer);
    texHeaderBuffer = nullptr;
  }
  if (texPixelBuffer) {
    context->releaseBuffer(texPixelBuffer);
    texPixelBuffer = nullptr;
  }

  materialBatches.clear();
  materialBatchesBreakdown.clear();
  bounceBatches.clear();
  octantBatches.clear();
  multiLightBatchesSingle.clear();
  multiLightBatches128.clear();
  dgcBounceBatches.clear();

  if (vContext) {
    if (dgcLayoutStandard != VK_NULL_HANDLE) {
      vContext->destroyIndirectCommandsLayout(dgcLayoutStandard);
      dgcLayoutStandard = VK_NULL_HANDLE;
    }
    if (dgcLayoutSpecialized != VK_NULL_HANDLE) {
      vContext->destroyIndirectCommandsLayout(dgcLayoutSpecialized);
      dgcLayoutSpecialized = VK_NULL_HANDLE;
    }
    if (dgcExecutionSetSpecialized != VK_NULL_HANDLE) {
      vContext->destroyIndirectExecutionSet(dgcExecutionSetSpecialized);
      dgcExecutionSetSpecialized = VK_NULL_HANDLE;
    }
    if (dgcLayoutPtIntersect != VK_NULL_HANDLE) {
      vContext->destroyIndirectCommandsLayout(dgcLayoutPtIntersect);
      dgcLayoutPtIntersect = VK_NULL_HANDLE;
    }
    if (dgcLayoutPtShade != VK_NULL_HANDLE) {
      vContext->destroyIndirectCommandsLayout(dgcLayoutPtShade);
      dgcLayoutPtShade = VK_NULL_HANDLE;
    }
    if (dgcExecutionSetPtShade != VK_NULL_HANDLE) {
      vContext->destroyIndirectExecutionSet(dgcExecutionSetPtShade);
      dgcExecutionSetPtShade = VK_NULL_HANDLE;
    }
  }
  if (dgcPreprocessBuffer) {
    context->releaseBuffer(dgcPreprocessBuffer);
    dgcPreprocessBuffer = nullptr;
  }
  if (dgcSequenceBuffer) {
    context->releaseBuffer(dgcSequenceBuffer);
    dgcSequenceBuffer = nullptr;
  }
  if (dgcSequenceCountBuffer) {
    context->releaseBuffer(dgcSequenceCountBuffer);
    dgcSequenceCountBuffer = nullptr;
  }
  if (dgcSpecializedSequenceBuffer) {
    context->releaseBuffer(dgcSpecializedSequenceBuffer);
    dgcSpecializedSequenceBuffer = nullptr;
  }
#endif
  context = nullptr;
}

BenchmarkResult RaySchedulingBench::GetResult(uint32_t config_idx) const {
  BenchmarkResult r;
  if (config_idx == 7u || config_idx == 8u) {
    uint32_t passes = lastCompletedPasses[config_idx] > 0 ? lastCompletedPasses[config_idx] : 16u;
    r.operations = static_cast<uint64_t>(rayCount) * passes;
  } else if (config_idx >= 4u && config_idx <= 6u) {
    r.operations = static_cast<uint64_t>(rayCount) * ((samplesPerPixel > 1) ? samplesPerPixel : 1u);
  } else {
    r.operations = static_cast<uint64_t>(rayCount);
  }
  r.elapsedTime = 0.0;
  return r;
}

bool RaySchedulingBench::ValidateResults(uint32_t config_idx) const {
  if (config_idx >= GetNumConfigs()) {
    return false;
  }
  // If the configuration is legitimately unsupported on this hardware/driver
  // (e.g. SER on non-SER GPUs or DGC on drivers lacking execution sets),
  // it was not executed; return true to avoid false failure report.
  if (unsupportedConfig[config_idx]) {
    return true;
  }
  if (!context || !resultBuffer) {
    return false;
  }
  try {
    // resultBuffer layout: [0]=totalRays, [1]=totalHits, [2]=accumulatedLuminance, [3]=pad
    uint32_t stats[4] = {0, 0, 0, 0};
    context->readBuffer(resultBuffer, 0, sizeof(stats), stats);
    uint32_t totalRays = stats[0];
    uint32_t totalHits = stats[1];
    // Assert that workload executed rays and recorded valid intersections
    return (totalRays > 0 && totalHits > 0);
  } catch (...) {
    return false;
  }
}
