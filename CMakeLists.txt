cmake_minimum_required(VERSION 3.28)
project(GPUBench VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

# Versioning
set(BUILD_NUMBER "0")
set(PROJECT_FULL_VERSION "${PROJECT_VERSION}")


# Set proper debug flags based on compiler
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(WIN32)
    add_compile_definitions(NOMINMAX)
endif()

option(GPUBENCH_WERROR "Treat compiler warnings as errors" OFF)
option(GPUBENCH_ENABLE_ROCM "Enable ROCm/HIP compute backend" ON)
option(GPUBENCH_ENABLE_OPENCL "Enable OpenCL compute backend" OFF)
option(GPUBENCH_ENABLE_SLANG "Compile Slang shaders to Vulkan 1.4 SPIR-V via slangc" ON)
option(GPUBENCH_VALIDATE_SPIRV "Validate Slang-compiled SPIR-V with spirv-val" ON)
option(GPUBENCH_ENABLE_EXPERIMENTAL_WORKGRAPHS "Enable experimental VK_AMDX_shader_enqueue Work Graphs benchmark" OFF)

add_library(gpubench_compiler_flags INTERFACE)

if(MSVC)
    target_compile_options(gpubench_compiler_flags INTERFACE /W4)
    if(GPUBENCH_WERROR)
        target_compile_options(gpubench_compiler_flags INTERFACE /WX)
    endif()
else()
    target_compile_options(gpubench_compiler_flags INTERFACE
        -Wall
        -Wextra
        -Wno-unused-parameter
        -Wno-missing-field-initializers
        -fstack-protector-strong
        -Wformat
        -Wformat-security
    )
    if(GPUBENCH_WERROR)
        target_compile_options(gpubench_compiler_flags INTERFACE -Werror)
    endif()
    if(NOT APPLE AND NOT WIN32)
        target_compile_definitions(gpubench_compiler_flags INTERFACE
            $<$<CONFIG:Release>:_FORTIFY_SOURCE=3>
            $<$<CONFIG:RelWithDebInfo>:_FORTIFY_SOURCE=3>
        )
        target_link_options(gpubench_compiler_flags INTERFACE
            -Wl,-z,relro
            -Wl,-z,now
            -Wl,-z,noexecstack
        )
    endif()
endif()

find_package(Threads REQUIRED)

# Generate config header with install paths
configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp_src/utils/Config.h.in
    ${CMAKE_CURRENT_BINARY_DIR}/cpp_src/utils/Config.h
)

# Try to find Vulkan (primary backend) — optional so OpenCL/ROCm-only builds work
find_package(Vulkan)
if(Vulkan_FOUND)
    message(STATUS "Vulkan found: ${Vulkan_LIBRARIES}")
    # Try to find glslc, checking VULKAN_SDK environment variable if defined
    find_program(GLSLC_EXECUTABLE glslc
        HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin" "$ENV{VULKAN_SDK}/x86_64/bin"
    )
    if(NOT GLSLC_EXECUTABLE)
        message(WARNING "glslc not found! Searching for glslc in Vulkan SDK...")
        # Fallback search if HINTS didn't work and GLSLC is still not found
        file(GLOB GLSLC_FALLBACK "C:/VulkanSDK/*/Bin/glslc.exe")
        if(GLSLC_FALLBACK)
            list(GET GLSLC_FALLBACK 0 GLSLC_EXECUTABLE)
            set(GLSLC_EXECUTABLE ${GLSLC_EXECUTABLE} CACHE FILEPATH "glslc executable")
        endif()
    endif()

    find_program(SPIRV_AS_EXECUTABLE spirv-as
        HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin" "$ENV{VULKAN_SDK}/x86_64/bin"
    )
    if(NOT SPIRV_AS_EXECUTABLE)
        file(GLOB SPIRV_AS_FALLBACK "C:/VulkanSDK/*/Bin/spirv-as.exe")
        if(SPIRV_AS_FALLBACK)
            list(GET SPIRV_AS_FALLBACK 0 SPIRV_AS_EXECUTABLE)
            set(SPIRV_AS_EXECUTABLE ${SPIRV_AS_EXECUTABLE} CACHE FILEPATH "spirv-as executable")
        endif()
    endif()

    if(NOT GLSLC_EXECUTABLE)
        message(WARNING "glslc not found! Vulkan backend will be disabled.")
        set(Vulkan_FOUND FALSE)
    endif()

    if(Vulkan_FOUND)
        find_program(SPIRV_VAL_EXECUTABLE spirv-val
            HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin" "$ENV{VULKAN_SDK}/x86_64/bin" /usr/bin /usr/local/bin
        )
        if(SPIRV_VAL_EXECUTABLE)
            message(STATUS "Found spirv-val: ${SPIRV_VAL_EXECUTABLE}")
        elseif(GPUBENCH_VALIDATE_SPIRV)
            message(WARNING "GPUBENCH_VALIDATE_SPIRV=ON but spirv-val was not found; skipping SPIR-V validation.")
        endif()
    endif()

    if(Vulkan_FOUND AND GPUBENCH_ENABLE_SLANG)
        find_program(SLANGC_EXECUTABLE slangc
            HINTS "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin" "$ENV{VULKAN_SDK}/x86_64/bin" /usr/bin /usr/local/bin
        )
        if(NOT SLANGC_EXECUTABLE)
            message(FATAL_ERROR "GPUBENCH_ENABLE_SLANG=ON but slangc was not found. Install shader-slang or Vulkan SDK.")
        endif()
        message(STATUS "Found slangc: ${SLANGC_EXECUTABLE}")
    endif()
else()
    message(STATUS "Vulkan not found, will use OpenCL as fallback")
endif()

# Try to find OpenCL (fallback backend)
if(GPUBENCH_ENABLE_OPENCL)
    find_package(OpenCL)
    if(OpenCL_FOUND)
        message(STATUS "OpenCL found: ${OpenCL_LIBRARIES}")
    else()
        message(STATUS "OpenCL not found")
    endif()
else()
    set(OpenCL_FOUND FALSE)
    message(STATUS "OpenCL backend soft-disabled (GPUBENCH_ENABLE_OPENCL=OFF)")
endif()

# Determine ROCm root path dynamically (prefer active ROCm 10.2+ over older system/stale versions)
if(GPUBENCH_ENABLE_ROCM)
    if(DEFINED ENV{ROCM_PATH} AND EXISTS "$ENV{ROCM_PATH}")
        set(ROCM_PATH "$ENV{ROCM_PATH}")
    elseif(EXISTS "/opt/rocm/core")
        set(ROCM_PATH "/opt/rocm/core")
    elseif(EXISTS "/opt/rocm/core-10.2")
        set(ROCM_PATH "/opt/rocm/core-10.2")
    elseif(EXISTS "/opt/rocm/current")
        set(ROCM_PATH "/opt/rocm/current")
    elseif(EXISTS "/opt/rocm")
        set(ROCM_PATH "/opt/rocm")
    elseif(EXISTS "/opt/rocm/core-10.1")
        set(ROCM_PATH "/opt/rocm/core-10.1")
    elseif(EXISTS "/opt/rocm/core-10.0")
        set(ROCM_PATH "/opt/rocm/core-10.0")
    endif()

    if(ROCM_PATH)
        if(NOT DEFINED CMAKE_HIP_COMPILER)
            find_program(DETECTED_HIP_COMPILER clang++
                HINTS ${ROCM_PATH}/lib/llvm/bin ${ROCM_PATH}/llvm/bin /opt/rocm/core/lib/llvm/bin /opt/rocm/llvm/bin /usr/lib64/rocm/llvm/bin
                NO_DEFAULT_PATH)
            if(NOT DETECTED_HIP_COMPILER)
                find_program(DETECTED_HIP_COMPILER clang++ HINTS ${ROCM_PATH}/llvm/bin ${ROCM_PATH}/lib/llvm/bin /usr/lib64/rocm/llvm/bin)
            endif()
            if(DETECTED_HIP_COMPILER)
                set(CMAKE_HIP_COMPILER "${DETECTED_HIP_COMPILER}" CACHE FILEPATH "HIP compiler")
            endif()
        endif()
        set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} --rocm-path=${ROCM_PATH}")
        if(EXISTS "${ROCM_PATH}/lib/llvm/amdgcn/bitcode")
            set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} --rocm-device-lib-path=${ROCM_PATH}/lib/llvm/amdgcn/bitcode")
        elseif(EXISTS "${ROCM_PATH}/amdgcn/bitcode")
            set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} --rocm-device-lib-path=${ROCM_PATH}/amdgcn/bitcode")
        endif()
        find_package(HIP QUIET CONFIG HINTS "${ROCM_PATH}/lib/cmake/hip" "${ROCM_PATH}" NO_DEFAULT_PATH)
    endif()
    if(NOT HIP_FOUND)
        find_package(HIP QUIET)
    endif()
    if(HIP_FOUND)
        if(ROCM_PATH AND EXISTS "${ROCM_PATH}/include/hip/hip_runtime_api.h")
            list(FIND HIP_INCLUDE_DIRS "${ROCM_PATH}/include" _ROCM_INC_IDX)
            if(_ROCM_INC_IDX EQUAL -1)
                list(PREPEND HIP_INCLUDE_DIRS "${ROCM_PATH}/include")
            endif()
        endif()
        message(STATUS "HIP (ROCm) found: ${HIP_LIBRARIES} (headers: ${HIP_INCLUDE_DIRS})")

        # Find hiprtc for runtime compilation
        find_library(HIPRTC_LIBRARY NAMES hiprtc
            HINTS "${ROCM_PATH}/lib" /opt/rocm/core/lib /opt/rocm/lib)
        if(HIPRTC_LIBRARY)
            message(STATUS "Found hiprtc: ${HIPRTC_LIBRARY}")
        endif()
    else()
        message(STATUS "HIP (ROCm) not found")
    endif()
else()
    set(HIP_FOUND FALSE)
    message(STATUS "ROCm/HIP backend soft-disabled (GPUBENCH_ENABLE_ROCM=OFF)")
endif()

# Check that at least one backend is available
if(NOT Vulkan_FOUND AND NOT OpenCL_FOUND AND NOT HIP_FOUND)
    message(FATAL_ERROR "Neither Vulkan, OpenCL, nor ROCm found! At least one compute backend is required.")
endif()

# Shader/Kernel sources
if(Vulkan_FOUND)
    file(GLOB SHADERS CONFIGURE_DEPENDS "shaders/*.comp" "shaders/*.rgen" "shaders/*.rmiss" "shaders/*.rchit" "shaders/*.rahit" "shaders/*.rint" "shaders/*.vert" "shaders/*.frag" "shaders/*.tesc" "shaders/*.tese" "shaders/*.task" "shaders/*.mesh")
    list(REMOVE_DUPLICATES SHADERS)
    if(NOT GPUBENCH_ENABLE_EXPERIMENTAL_WORKGRAPHS)
        list(FILTER SHADERS EXCLUDE REGEX ".*/workgraphs_[^/]+$")
    endif()
    file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/kernels/vulkan)
    
    file(GLOB SHADER_HEADERS CONFIGURE_DEPENDS "shaders/*.glsl" "shaders/*.h")
    foreach(HEADER ${SHADER_HEADERS})
        get_filename_component(HEADER_NAME ${HEADER} NAME)
        set(DEST_HEADER "${CMAKE_CURRENT_BINARY_DIR}/kernels/vulkan/${HEADER_NAME}")
        add_custom_command(
            OUTPUT ${DEST_HEADER}
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${HEADER} ${DEST_HEADER}
            DEPENDS ${HEADER}
            COMMENT "Copying Vulkan shader header: ${HEADER}"
        )
        list(APPEND VULKAN_SHADERS ${DEST_HEADER})
    endforeach()

    foreach(SHADER ${SHADERS})
        get_filename_component(SHADER_NAME ${SHADER} NAME)
        get_filename_component(SHADER_EXT ${SHADER} LAST_EXT)
        set(DEST_SHADER "${CMAKE_CURRENT_BINARY_DIR}/kernels/vulkan/${SHADER_NAME}")
        set(SPV_SHADER "${DEST_SHADER}.spv")
        # spirv-opt in shaderc 2026.2 rejects SPV_EXT_ocp_microscaling_types capability operands (4228/4229).
        set(SHADER_OPT_FLAG "-O")
        if(SHADER_NAME STREQUAL "coop_matrix_fp4.comp" OR SHADER_NAME STREQUAL "coop_matrix_fp6.comp")
            set(SHADER_OPT_FLAG "-O0")
        endif()
        set(SHADER_STAGE_FLAG "")
        if(SHADER_EXT STREQUAL ".task")
            set(SHADER_STAGE_FLAG "-fshader-stage=task")
        elseif(SHADER_EXT STREQUAL ".mesh")
            set(SHADER_STAGE_FLAG "-fshader-stage=mesh")
        endif()
        set(SHADER_VAL_CMD "")
        if(GPUBENCH_VALIDATE_SPIRV AND SPIRV_VAL_EXECUTABLE AND SHADER_NAME MATCHES "^showcase_")
            set(SHADER_VAL_CMD COMMAND ${SPIRV_VAL_EXECUTABLE} --target-env vulkan1.4 ${SPV_SHADER})
        endif()
        
        # Pre-compile GLSL to SPIR-V
        add_custom_command(
            OUTPUT ${SPV_SHADER}
            COMMAND ${GLSLC_EXECUTABLE} ${SHADER_OPT_FLAG} --target-env=vulkan1.4 ${SHADER_STAGE_FLAG} -I${CMAKE_CURRENT_SOURCE_DIR}/shaders ${SHADER} -o ${SPV_SHADER}
            ${SHADER_VAL_CMD}
            DEPENDS ${SHADER} ${SHADER_HEADERS}
            COMMENT "Compiling Vulkan shader to SPIR-V: ${SHADER}"
        )
        
        # Also copy the source as fallback to build tree
        add_custom_command(
            OUTPUT ${DEST_SHADER}
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${SHADER} ${DEST_SHADER}
            DEPENDS ${SHADER}
            COMMENT "Copying Vulkan shader source: ${SHADER}"
        )
        list(APPEND VULKAN_SHADERS ${DEST_SHADER} ${SPV_SHADER})
    endforeach()

    file(GLOB SPVASM_SHADERS CONFIGURE_DEPENDS "shaders/*.spvasm")
    if(NOT GPUBENCH_ENABLE_EXPERIMENTAL_WORKGRAPHS)
        list(FILTER SPVASM_SHADERS EXCLUDE REGEX ".*/workgraphs_[^/]+$")
    endif()
    foreach(SPVASM ${SPVASM_SHADERS})
        get_filename_component(SPVASM_NAME ${SPVASM} NAME)
        get_filename_component(SPVASM_STEM ${SPVASM} NAME_WE)
        set(DEST_SPVASM "${CMAKE_CURRENT_BINARY_DIR}/kernels/vulkan/${SPVASM_NAME}")
        set(SPV_SPVASM "${CMAKE_CURRENT_BINARY_DIR}/kernels/vulkan/${SPVASM_STEM}.comp.spv")

        add_custom_command(
            OUTPUT ${DEST_SPVASM}
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${SPVASM} ${DEST_SPVASM}
            DEPENDS ${SPVASM}
            COMMENT "Copying Vulkan SPIR-V assembly source: ${SPVASM}"
        )
        list(APPEND VULKAN_SHADERS ${DEST_SPVASM})

        if(SPIRV_AS_EXECUTABLE)
            add_custom_command(
                OUTPUT ${SPV_SPVASM}
                COMMAND ${SPIRV_AS_EXECUTABLE} --target-env vulkan1.4 ${SPVASM} -o ${SPV_SPVASM}
                DEPENDS ${SPVASM}
                COMMENT "Assembling Vulkan 1.4 SPIR-V shader: ${SPVASM}"
            )
            list(APPEND VULKAN_SHADERS ${SPV_SPVASM})
        endif()
    endforeach()

    if(GPUBENCH_ENABLE_SLANG)
        file(GLOB SLANG_MODULES CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/slang/modules/*.slang")

        function(gpubench_add_slang_shader SLANG_FILE STAGE ENTRY PROFILE OUT_SPV_NAME)
            set(SLANG_SRC "${CMAKE_CURRENT_SOURCE_DIR}/shaders/slang/${SLANG_FILE}")
            set(SPV_OUT "${CMAKE_CURRENT_BINARY_DIR}/kernels/vulkan/${OUT_SPV_NAME}")
            set(SLANG_VAL_CMD "")
            if(GPUBENCH_VALIDATE_SPIRV AND SPIRV_VAL_EXECUTABLE)
                set(SLANG_VAL_CMD COMMAND ${SPIRV_VAL_EXECUTABLE} --target-env vulkan1.4 ${SPV_OUT})
            endif()
            add_custom_command(
                OUTPUT ${SPV_OUT}
                COMMAND ${SLANGC_EXECUTABLE} -target spirv -profile ${PROFILE} -stage ${STAGE} -entry ${ENTRY}
                        -O3 -warnings-as-errors all -I "${CMAKE_CURRENT_SOURCE_DIR}/shaders/slang/modules"
                        ${SLANG_SRC} -o ${SPV_OUT}
                ${SLANG_VAL_CMD}
                DEPENDS ${SLANG_SRC} ${SLANG_MODULES}
                COMMENT "Compiling Slang shader to Vulkan 1.4 SPIR-V: ${SLANG_FILE} -> ${OUT_SPV_NAME}"
                VERBATIM
            )
            list(APPEND VULKAN_SHADERS ${SPV_OUT})
            set(VULKAN_SHADERS "${VULKAN_SHADERS}" PARENT_SCOPE)
        endfunction()

        gpubench_add_slang_shader("rt_scheduling_reset.slang" "compute" "main" "spirv_1_6" "rt_scheduling_reset.comp.spv")
        gpubench_add_slang_shader("rt_scheduling_resolve.slang" "compute" "main" "spirv_1_6+spvGroupNonUniform+spvGroupNonUniformArithmetic" "rt_scheduling_resolve.comp.spv")
        gpubench_add_slang_shader("rt_scheduling_dgc_shadow.slang" "compute" "main" "spirv_1_6+spvGroupNonUniform+spvGroupNonUniformArithmetic+spvGroupNonUniformBallot+spvRayQueryKHR" "rt_scheduling_device_generated_commands_shadow.comp.spv")
        gpubench_add_slang_shader("rt_scheduling_dgc_light.slang" "compute" "main" "spirv_1_6+spvGroupNonUniform+spvGroupNonUniformArithmetic+spvGroupNonUniformBallot+spvGroupNonUniformVote+spvGroupNonUniformShuffle" "rt_scheduling_device_generated_commands_light.comp.spv")
        gpubench_add_slang_shader("rt_scheduling_dgc_material.slang" "compute" "main" "spirv_1_6+spvGroupNonUniform+spvGroupNonUniformArithmetic+spvGroupNonUniformBallot+spvGroupNonUniformVote+spvGroupNonUniformShuffle" "rt_scheduling_device_generated_commands_material.comp.spv")
        gpubench_add_slang_shader("rt_scheduling_dgc_bounce.slang" "compute" "main" "spirv_1_6+spvGroupNonUniform+spvGroupNonUniformArithmetic+spvGroupNonUniformBallot+spvGroupNonUniformVote+spvGroupNonUniformShuffle+spvRayQueryKHR" "rt_scheduling_device_generated_commands_bounce.comp.spv")
        gpubench_add_slang_shader("rt_scheduling_dgc_classify.slang" "compute" "main" "spirv_1_6+spvGroupNonUniform+spvGroupNonUniformArithmetic+spvGroupNonUniformBallot+spvGroupNonUniformVote+spvGroupNonUniformShuffle+spvRayQueryKHR" "rt_scheduling_device_generated_commands_classify.comp.spv")
        gpubench_add_slang_shader("rt_scheduling_pt_intersect.slang" "compute" "main" "spirv_1_6+spvGroupNonUniform+spvGroupNonUniformArithmetic+spvGroupNonUniformBallot+spvGroupNonUniformVote+spvGroupNonUniformShuffle+spvRayQueryKHR" "rt_scheduling_pt_intersect.comp.spv")
        gpubench_add_slang_shader("rt_scheduling_pt_shade.slang" "compute" "main" "spirv_1_6+spvGroupNonUniform+spvGroupNonUniformArithmetic+spvGroupNonUniformBallot+spvGroupNonUniformVote+spvGroupNonUniformShuffle+spvRayQueryKHR" "rt_scheduling_pt_shade.comp.spv")
        gpubench_add_slang_shader("rt_scheduling_pt_tonemap.slang" "compute" "main" "spirv_1_6" "rt_scheduling_pt_tonemap.comp.spv")
        gpubench_add_slang_shader("rt_scheduling_megakernel.slang" "compute" "main" "spirv_1_6+spvGroupNonUniform+spvGroupNonUniformArithmetic+spvGroupNonUniformBallot+spvGroupNonUniformVote+spvGroupNonUniformShuffle+spvRayQueryKHR" "rt_scheduling_traditional_megakernel.comp.spv")
        gpubench_add_slang_shader("rt_scheduling_rgen.slang" "raygeneration" "main" "spirv_1_6+spvGroupNonUniform+spvGroupNonUniformArithmetic+spvGroupNonUniformBallot+spvRayTracingKHR" "rt_scheduling.rgen.spv")
        gpubench_add_slang_shader("rt_scheduling_ser_rgen.slang" "raygeneration" "main" "spirv_1_6+spvGroupNonUniform+spvGroupNonUniformArithmetic+spvGroupNonUniformBallot+spvRayTracingKHR+spvShaderInvocationReorderEXT" "rt_scheduling_ser.rgen.spv")
        gpubench_add_slang_shader("rt_scheduling_rmiss.slang" "miss" "main" "spirv_1_6+spvRayTracingKHR" "rt_scheduling.rmiss.spv")
        gpubench_add_slang_shader("rt_scheduling_rchit.slang" "closesthit" "main" "spirv_1_6+spvRayTracingKHR+spvRayQueryKHR" "rt_scheduling.rchit.spv")
    endif()

    file(GLOB EXISTING_VULKAN_ARTIFACTS "${CMAKE_CURRENT_BINARY_DIR}/kernels/vulkan/*")
    foreach(EXISTING_FILE ${EXISTING_VULKAN_ARTIFACTS})
        if(NOT "${EXISTING_FILE}" IN_LIST VULKAN_SHADERS)
            file(REMOVE "${EXISTING_FILE}")
        endif()
    endforeach()

    add_custom_target(shaders ALL DEPENDS ${VULKAN_SHADERS})
endif()

# Copy OpenCL kernels to build directory
if(OpenCL_FOUND)
    file(GLOB KERNELS CONFIGURE_DEPENDS "kernels/opencl/*.cl")
    file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/kernels/opencl)
    foreach(KERNEL_FILE ${KERNELS})
        get_filename_component(KERNEL_NAME ${KERNEL_FILE} NAME)
        set(DESTINATION_FILE "${CMAKE_CURRENT_BINARY_DIR}/kernels/opencl/${KERNEL_NAME}")
        add_custom_command(
            OUTPUT ${DESTINATION_FILE}
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${KERNEL_FILE} ${DESTINATION_FILE}
            DEPENDS ${KERNEL_FILE}
        )
        list(APPEND KERNEL_DESTINATIONS ${DESTINATION_FILE})
    endforeach()

    file(GLOB EXISTING_OPENCL_ARTIFACTS "${CMAKE_CURRENT_BINARY_DIR}/kernels/opencl/*")
    foreach(EXISTING_FILE ${EXISTING_OPENCL_ARTIFACTS})
        if(NOT "${EXISTING_FILE}" IN_LIST KERNEL_DESTINATIONS)
            file(REMOVE "${EXISTING_FILE}")
        endif()
    endforeach()

    add_custom_target(kernels ALL DEPENDS ${KERNEL_DESTINATIONS})
endif()

# Copy HIP kernels and compile code objects
if(HIP_FOUND)
    find_program(HIPCC_EXECUTABLE hipcc
        HINTS ${ROCM_PATH}/bin /opt/rocm/core/bin /opt/rocm/core-10.2/bin /opt/rocm/current/bin /opt/rocm/bin /opt/rocm/core-10.1/bin
        NO_DEFAULT_PATH)
    if(NOT HIPCC_EXECUTABLE)
        find_program(HIPCC_EXECUTABLE hipcc HINTS ${ROCM_PATH}/bin /opt/rocm/core/bin /opt/rocm/bin /usr/bin)
    endif()
    if(NOT HIPCC_EXECUTABLE)
        set(HIPCC_EXECUTABLE hipcc)
    endif()
    find_path(ROCM_CLANG_PATH clang++
        HINTS ${ROCM_PATH}/lib/llvm/bin ${ROCM_PATH}/llvm/bin /opt/rocm/core/lib/llvm/bin /opt/rocm/core-10.2/lib/llvm/bin /opt/rocm/current/lib/llvm/bin /opt/rocm/llvm/bin /opt/rocm/core-10.1/lib/llvm/bin
        NO_DEFAULT_PATH)
    if(NOT ROCM_CLANG_PATH)
        find_path(ROCM_CLANG_PATH clang++ HINTS ${ROCM_PATH}/llvm/bin ${ROCM_PATH}/lib/llvm/bin /usr/lib64/rocm/llvm/bin)
    endif()
    if(ROCM_CLANG_PATH)
        if(ROCM_PATH)
            set(HIPCC_ENV ${CMAKE_COMMAND} -E env HIP_CLANG_PATH=${ROCM_CLANG_PATH} ROCM_PATH=${ROCM_PATH})
        else()
            set(HIPCC_ENV ${CMAKE_COMMAND} -E env HIP_CLANG_PATH=${ROCM_CLANG_PATH})
        endif()
    else()
        set(HIPCC_ENV)
    endif()

    # Target GPU architectures for fat code object generation (Optimization O-5)
    set(OFFLOAD_ARCHS "all" CACHE STRING "Target GPU architectures for HIP code objects: 'all', 'native', or custom list (e.g. 'gfx1151;gfx1201')")
    if(OFFLOAD_ARCHS STREQUAL "all")
        set(TARGET_ARCH_LIST "gfx1030;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1200;gfx1201;gfx90a;gfx942")
        execute_process(
            COMMAND ${HIPCC_ENV} ${HIPCC_EXECUTABLE} -O3 --genco --offload-arch=gfx950
                    "${CMAKE_CURRENT_SOURCE_DIR}/hip_kernels/fp4_matrix.hip"
                    -o "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/probe_gfx950.co"
            RESULT_VARIABLE HIPCC_GFX950_RES
            OUTPUT_QUIET ERROR_QUIET
        )
        file(REMOVE "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/probe_gfx950.co")
        if(HIPCC_GFX950_RES EQUAL 0)
            list(APPEND TARGET_ARCH_LIST "gfx950")
        endif()
    elseif(OFFLOAD_ARCHS STREQUAL "native")
        set(TARGET_ARCH_LIST "native")
    else()
        set(TARGET_ARCH_LIST "${OFFLOAD_ARCHS}")
    endif()

    set(OFFLOAD_FLAGS "")
    foreach(ARCH ${TARGET_ARCH_LIST})
        list(APPEND OFFLOAD_FLAGS "--offload-arch=${ARCH}")
    endforeach()
    message(STATUS "HIP target offload architectures: ${TARGET_ARCH_LIST}")

    file(GLOB HIP_SOURCES CONFIGURE_DEPENDS "hip_kernels/*.hip")
    if(NOT GPUBENCH_ENABLE_EXPERIMENTAL_WORKGRAPHS)
        list(FILTER HIP_SOURCES EXCLUDE REGEX ".*/workgraphs_[^/]+$")
    endif()
    file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/kernels/rocm)
    
    foreach(HIP_SOURCE ${HIP_SOURCES})
        get_filename_component(KERNEL_NAME ${HIP_SOURCE} NAME)
        get_filename_component(KERNEL_NAME_WE ${HIP_SOURCE} NAME_WLE)
        set(DEST_HIP_SOURCE "${CMAKE_CURRENT_BINARY_DIR}/kernels/rocm/${KERNEL_NAME}")
        set(DEST_HIP_CO "${CMAKE_CURRENT_BINARY_DIR}/kernels/rocm/${KERNEL_NAME_WE}.co")
        
        # Compile to multi-target fat code object using hipcc
        add_custom_command(
            OUTPUT ${DEST_HIP_CO}
            COMMAND ${HIPCC_ENV} ${HIPCC_EXECUTABLE} -O3 --genco ${OFFLOAD_FLAGS} ${HIP_SOURCE} -o ${DEST_HIP_CO}
            DEPENDS ${HIP_SOURCE}
            COMMENT "Compiling HIP kernel to fat code object (${OFFLOAD_ARCHS}): ${HIP_SOURCE}"
        )

        add_custom_command(
            OUTPUT ${DEST_HIP_SOURCE}
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${HIP_SOURCE} ${DEST_HIP_SOURCE}
            DEPENDS ${HIP_SOURCE}
            COMMENT "Copying HIP source: ${HIP_SOURCE}"
        )
       
        list(APPEND HIP_KERNELS_SRC ${DEST_HIP_SOURCE} ${DEST_HIP_CO})
    endforeach()

    file(GLOB EXISTING_ROCM_ARTIFACTS "${CMAKE_CURRENT_BINARY_DIR}/kernels/rocm/*")
    foreach(EXISTING_FILE ${EXISTING_ROCM_ARTIFACTS})
        if(NOT "${EXISTING_FILE}" IN_LIST HIP_KERNELS_SRC)
            file(REMOVE "${EXISTING_FILE}")
        endif()
    endforeach()

    add_custom_target(hip_kernels ALL DEPENDS ${HIP_KERNELS_SRC})
endif()

# Source files - always include core files
set(LIB_SOURCES
    cpp_src/third_party/yyjson.c
    cpp_src/core/BenchmarkRunner.cpp
    cpp_src/core/BlockSuballocator.cpp
    cpp_src/core/DeviceDatabase.cpp
    cpp_src/core/RooflineModel.cpp
    cpp_src/core/ResultFormatter.cpp
    cpp_src/core/ResultImporter.cpp
    cpp_src/benchmarks/Fp32Bench.cpp
    cpp_src/benchmarks/DualIssueBench.cpp
    cpp_src/benchmarks/Fp64Bench.cpp
    cpp_src/benchmarks/Fp16Bench.cpp
    cpp_src/benchmarks/Bf16Bench.cpp
    cpp_src/benchmarks/Fp8Bench.cpp
    cpp_src/benchmarks/Fp6Bench.cpp
    cpp_src/benchmarks/Fp4Bench.cpp
    cpp_src/benchmarks/Int8Bench.cpp
    cpp_src/benchmarks/Int4Bench.cpp
    cpp_src/benchmarks/MemBandwidthBench.cpp
    cpp_src/benchmarks/SysMemBandwidthBench.cpp
    cpp_src/benchmarks/SysMemLatencyBench.cpp
    cpp_src/benchmarks/CacheBench.cpp
    cpp_src/benchmarks/CacheLatencyCurveBench.cpp
    cpp_src/benchmarks/LdsBankConflictBench.cpp
    cpp_src/benchmarks/InShaderIndirectBench.cpp
    cpp_src/benchmarks/InterconnectBench.cpp
    cpp_src/benchmarks/AsyncOverlapBench.cpp
    cpp_src/benchmarks/SparseMatrixBench.cpp
    cpp_src/benchmarks/CoopVectorBench.cpp
    cpp_src/benchmarks/RooflineSweepBench.cpp
    cpp_src/benchmarks/RayOMMBench.cpp
    cpp_src/benchmarks/PixelFillRateBench.cpp
    cpp_src/benchmarks/RayIntersectBench.cpp
    cpp_src/benchmarks/RayRawTraversalBench.cpp
    cpp_src/benchmarks/RayDivergenceBench.cpp
    cpp_src/benchmarks/RayAnyHitBench.cpp
    cpp_src/benchmarks/RayPayloadBench.cpp
    cpp_src/benchmarks/RayASBuildBench.cpp
    cpp_src/benchmarks/RayProceduralBench.cpp
    cpp_src/benchmarks/RaySchedulingBench.cpp
    cpp_src/scene/GltfScene.cpp
    cpp_src/utils/HardwareTelemetry.cpp
    cpp_src/utils/ImageExport.cpp
    cpp_src/utils/IsaDumper.cpp
    cpp_src/utils/KernelPath.cpp
    cpp_src/utils/ShaderCache.cpp
    cpp_src/utils/SleepInhibitor.cpp
)

set(CORE_THIRD_PARTY_SOURCES cpp_src/third_party/yyjson.c)

if(GPUBENCH_ENABLE_EXPERIMENTAL_WORKGRAPHS)
    list(APPEND LIB_SOURCES cpp_src/benchmarks/WorkGraphsBench.cpp)
endif()

# Add backend-specific sources
if(Vulkan_FOUND)
    list(APPEND LIB_SOURCES
        cpp_src/core/VulkanContext.cpp
        cpp_src/core/VmaImpl.cpp
        cpp_src/showcase/ShowcaseScene.cpp
        cpp_src/showcase/ShowcaseRenderer.cpp
    )
    list(APPEND CORE_THIRD_PARTY_SOURCES cpp_src/core/VmaImpl.cpp)
endif()

if(MSVC)
    set_source_files_properties(${CORE_THIRD_PARTY_SOURCES} PROPERTIES
        COMPILE_OPTIONS "/wd4100;/wd4127;/wd4189;/wd4324;/wd4701;/wd4703"
    )
else()
    set_source_files_properties(${CORE_THIRD_PARTY_SOURCES} PROPERTIES
        COMPILE_OPTIONS "-Wno-unused-parameter;-Wno-unused-variable;-Wno-unused-function;-Wno-missing-field-initializers;-Wno-implicit-fallthrough"
    )
endif()

if(OpenCL_FOUND)
    list(APPEND LIB_SOURCES cpp_src/core/OpenCLContext.cpp)
endif()

if(HIP_FOUND)
    list(APPEND LIB_SOURCES cpp_src/core/ROCmContext.cpp)
endif()

list(APPEND LIB_SOURCES cpp_src/core/RunnerAPI.cpp)

set(SOURCES cpp_src/main.cpp)
if(WIN32)
    if(MINGW)
        set_source_files_properties(packaging/windows/gpubench.rc PROPERTIES
            COMPILE_FLAGS "-I${CMAKE_CURRENT_SOURCE_DIR}/packaging/windows -DEMBED_RC_MANIFEST"
        )
    else()
        set_source_files_properties(packaging/windows/gpubench.rc PROPERTIES
            COMPILE_FLAGS "-I${CMAKE_CURRENT_SOURCE_DIR}/packaging/windows"
        )
    endif()
    list(APPEND SOURCES packaging/windows/gpubench.rc)
    if(MSVC)
        list(APPEND SOURCES packaging/windows/gpubench.manifest)
    endif()
endif()

add_library(gpubench_lib STATIC ${LIB_SOURCES})
set_target_properties(gpubench_lib PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(gpubench_lib PUBLIC gpubench_compiler_flags Threads::Threads ${CMAKE_DL_LIBS})

add_executable(gpubench ${SOURCES})
target_link_libraries(gpubench PRIVATE gpubench_lib gpubench_compiler_flags)

# Add dependencies on shader/kernel compilation
if(Vulkan_FOUND)
    add_dependencies(gpubench_lib shaders)
    add_dependencies(gpubench shaders)
endif()
if(OpenCL_FOUND)
    add_dependencies(gpubench_lib kernels)
    add_dependencies(gpubench kernels)
endif()
if(HIP_FOUND)
    add_dependencies(gpubench_lib hip_kernels)
    add_dependencies(gpubench hip_kernels)
endif()

# Include directories
target_include_directories(gpubench PUBLIC 
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp_src
    ${CMAKE_CURRENT_BINARY_DIR}/cpp_src
)

target_include_directories(gpubench_lib PUBLIC 
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp_src
    ${CMAKE_CURRENT_BINARY_DIR}/cpp_src
)

if(Vulkan_FOUND)
    target_include_directories(gpubench SYSTEM PUBLIC ${Vulkan_INCLUDE_DIRS})
    target_include_directories(gpubench_lib SYSTEM PUBLIC ${Vulkan_INCLUDE_DIRS})
endif()

target_include_directories(gpubench SYSTEM PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp_src/third_party
    ${CMAKE_CURRENT_SOURCE_DIR}/external
    ${CMAKE_CURRENT_SOURCE_DIR}/external/vulkan/Include
)

target_include_directories(gpubench_lib SYSTEM PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp_src/third_party
    ${CMAKE_CURRENT_SOURCE_DIR}/external
    ${CMAKE_CURRENT_SOURCE_DIR}/external/vulkan/Include
)

if(OpenCL_FOUND)
    target_include_directories(gpubench SYSTEM PUBLIC ${OpenCL_INCLUDE_DIRS})
    target_include_directories(gpubench_lib SYSTEM PUBLIC ${OpenCL_INCLUDE_DIRS})
endif()

if(HIP_FOUND)
    target_include_directories(gpubench SYSTEM PUBLIC ${HIP_INCLUDE_DIRS})
    target_include_directories(gpubench_lib SYSTEM PUBLIC ${HIP_INCLUDE_DIRS})
endif()

if(WIN32)
    target_include_directories(gpubench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/packaging/windows)
    target_link_libraries(gpubench_lib PUBLIC advapi32)
endif()

# Link libraries
if(Vulkan_FOUND)
    target_link_libraries(gpubench PUBLIC Vulkan::Vulkan)
    target_link_libraries(gpubench_lib PUBLIC Vulkan::Vulkan)
endif()

if(OpenCL_FOUND)
    # Dynamically loaded at runtime via dlopen / LoadLibraryA
endif()

if(HIP_FOUND)
    target_compile_definitions(gpubench PRIVATE HAVE_HIPRTC __HIP_PLATFORM_AMD__)
    target_compile_definitions(gpubench_lib PUBLIC HAVE_HIPRTC __HIP_PLATFORM_AMD__)
endif()

if(APPLE)
    target_link_libraries(gpubench PRIVATE "-framework IOKit" "-framework CoreFoundation")
    target_link_libraries(gpubench_lib PRIVATE "-framework IOKit" "-framework CoreFoundation")
endif()

# Compiler definitions for conditional compilation
target_compile_definitions(gpubench PRIVATE GPUBENCH_VERSION="${PROJECT_FULL_VERSION}")
target_compile_definitions(gpubench_lib PUBLIC GPUBENCH_VERSION="${PROJECT_FULL_VERSION}")

if(Vulkan_FOUND)
    target_compile_definitions(gpubench PRIVATE HAVE_VULKAN)
    target_compile_definitions(gpubench_lib PUBLIC HAVE_VULKAN)
endif()

if(OpenCL_FOUND)
    target_compile_definitions(gpubench PRIVATE HAVE_OPENCL)
    target_compile_definitions(gpubench_lib PUBLIC HAVE_OPENCL)
endif()

if(HIP_FOUND)
    target_compile_definitions(gpubench PRIVATE HAVE_ROCM)
    target_compile_definitions(gpubench_lib PUBLIC HAVE_ROCM)
endif()

if(GPUBENCH_ENABLE_EXPERIMENTAL_WORKGRAPHS)
    target_compile_definitions(gpubench PRIVATE GPUBENCH_ENABLE_EXPERIMENTAL_WORKGRAPHS)
    target_compile_definitions(gpubench_lib PUBLIC GPUBENCH_ENABLE_EXPERIMENTAL_WORKGRAPHS)
endif()


# Copy MinGW runtime DLLs to build directory so binary runs standalone out of the box
if(MINGW)
    get_filename_component(MINGW_BIN_DIR "${CMAKE_CXX_COMPILER}" DIRECTORY)
    if(EXISTS "${MINGW_BIN_DIR}/libstdc++-6.dll")
        add_custom_command(TARGET gpubench POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${MINGW_BIN_DIR}/libstdc++-6.dll"
            "${CMAKE_CURRENT_BINARY_DIR}/"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${MINGW_BIN_DIR}/libgcc_s_seh-1.dll"
            "${CMAKE_CURRENT_BINARY_DIR}/"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${MINGW_BIN_DIR}/libwinpthread-1.dll"
            "${CMAKE_CURRENT_BINARY_DIR}/"
            COMMENT "Copying MinGW runtime DLLs to binary directory"
        )
    endif()
endif()

# Automated Unit Testing & CTest Suite
enable_testing()
add_subdirectory(tests)

# Build Native C++ Workstation GUI (Option D: Dear ImGui + ImPlot + Vulkan/SDL3)
option(GPUBENCH_BUILD_GUI "Build native C++ Dear ImGui workstation GUI" ON)

set(GPUBENCH_SYSTEM_SDL3 FALSE)
if(GPUBENCH_BUILD_GUI)
    find_package(SDL3 QUIET)
    if(NOT SDL3_FOUND)
        find_package(PkgConfig QUIET)
        if(PkgConfig_FOUND)
            pkg_check_modules(SDL3 sdl3)
        endif()
    endif()
    if(SDL3_FOUND)
        set(GPUBENCH_SYSTEM_SDL3 TRUE)
    endif()

    if(NOT SDL3_FOUND AND Vulkan_FOUND)
        include(FetchContent)
        message(STATUS "SDL3 not found on system; fetching SDL3 via FetchContent...")
        set(SDL_INSTALL OFF CACHE BOOL "" FORCE)
        set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
        set(SDL_TESTS OFF CACHE BOOL "" FORCE)
        set(SDL_TEST_ENABLE OFF CACHE BOOL "" FORCE)
        set(SDL_WERROR OFF CACHE BOOL "" FORCE)
        if(WIN32)
            set(SDL_SHARED ON CACHE BOOL "" FORCE)
            set(SDL_STATIC OFF CACHE BOOL "" FORCE)
        else()
            # Statically link FetchContent SDL3 on Linux/macOS so packaged binaries (.tar.gz/.deb/.rpm/.dmg)
            # run standalone without requiring an unshipped libSDL3.so.0 or distros lacking libsdl3-0.
            set(SDL_SHARED OFF CACHE BOOL "" FORCE)
            set(SDL_STATIC ON CACHE BOOL "" FORCE)
        endif()
        set(SDL_X11_XSCRNSAVER OFF CACHE BOOL "" FORCE)
        set(SDL_X11_XTEST OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(
            SDL3
            GIT_REPOSITORY https://github.com/libsdl-org/SDL.git
            GIT_TAG release-3.4.16
            GIT_SHALLOW TRUE
            SYSTEM
            EXCLUDE_FROM_ALL
        )
        FetchContent_MakeAvailable(SDL3)
        set(SDL3_FOUND TRUE)
    endif()

    if(SDL3_FOUND AND Vulkan_FOUND)
        message(STATUS "Configuring native C++ GPUBench GUI (Dear ImGui + ImPlot + Vulkan/SDL3)")

        set(IMGUI_DIR "${CMAKE_CURRENT_SOURCE_DIR}/cpp_src/third_party/imgui")
        set(IMPLOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/cpp_src/third_party/implot")

        set(GUI_SOURCES
            cpp_src/gui/main.cpp
            cpp_src/gui/GuiApp.cpp
            cpp_src/gui/GuiSuitePanel.cpp
            cpp_src/gui/GuiDiagramRenderer.cpp
            cpp_src/gui/GuiIsaPanel.cpp
            cpp_src/gui/GuiTelemetryPanel.cpp
            cpp_src/gui/GuiScorecardPanel.cpp
            cpp_src/gui/GuiViewportPanel.cpp
            cpp_src/gui/GuiShowcasePanel.cpp
            cpp_src/gui/GuiRooflinePanel.cpp
            cpp_src/gui/TelemetryWorker.cpp
            cpp_src/gui/VulkanContext.cpp
        )
        if(WIN32)
            if(MINGW)
                set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/packaging/windows/gpubench-gui.rc" PROPERTIES
                    COMPILE_FLAGS "-I${CMAKE_CURRENT_SOURCE_DIR}/packaging/windows -DEMBED_RC_MANIFEST"
                )
            else()
                set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/packaging/windows/gpubench-gui.rc" PROPERTIES
                    COMPILE_FLAGS "-I${CMAKE_CURRENT_SOURCE_DIR}/packaging/windows"
                )
            endif()
            list(APPEND GUI_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/packaging/windows/gpubench-gui.rc")
            if(MSVC)
                list(APPEND GUI_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/packaging/windows/gpubench.manifest")
            endif()
        endif()
        set(GUI_THIRD_PARTY_SOURCES
            ${IMGUI_DIR}/imgui.cpp
            ${IMGUI_DIR}/imgui_draw.cpp
            ${IMGUI_DIR}/imgui_tables.cpp
            ${IMGUI_DIR}/imgui_widgets.cpp
            ${IMGUI_DIR}/backends/imgui_impl_sdl3.cpp
            ${IMGUI_DIR}/backends/imgui_impl_vulkan.cpp
            ${IMPLOT_DIR}/implot.cpp
            ${IMPLOT_DIR}/implot_items.cpp
        )
        if(MSVC)
            set_source_files_properties(${GUI_THIRD_PARTY_SOURCES} PROPERTIES
                COMPILE_OPTIONS "/wd4100;/wd4127;/wd4189;/wd4244;/wd4305;/wd4456;/wd4457;/wd4701"
            )
        else()
            set_source_files_properties(${GUI_THIRD_PARTY_SOURCES} PROPERTIES
                COMPILE_OPTIONS "-Wno-unused-parameter;-Wno-missing-field-initializers;-Wno-unused-variable;-Wno-unused-function;-Wno-implicit-fallthrough"
            )
        endif()

        add_executable(gpubench-gui WIN32 ${GUI_SOURCES} ${GUI_THIRD_PARTY_SOURCES})
        set_target_properties(gpubench-gui PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
        if(Vulkan_FOUND)
            add_dependencies(gpubench-gui shaders)
        endif()
        if(HIP_FOUND)
            add_dependencies(gpubench-gui hip_kernels)
        endif()
        if(UNIX AND NOT APPLE)
            set_target_properties(gpubench-gui PROPERTIES
                INSTALL_RPATH "$ORIGIN;$ORIGIN/../lib;$ORIGIN/../lib64"
            )
        endif()
        target_compile_definitions(gpubench-gui PRIVATE GPUBENCH_VERSION="${PROJECT_FULL_VERSION}" HAVE_VULKAN)
        if(OpenCL_FOUND)
            target_compile_definitions(gpubench-gui PRIVATE HAVE_OPENCL)
        endif()
        if(HIP_FOUND)
            target_compile_definitions(gpubench-gui PRIVATE HAVE_ROCM)
        endif()

        target_include_directories(gpubench-gui PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/cpp_src
            ${CMAKE_CURRENT_BINARY_DIR}/cpp_src
            ${CMAKE_CURRENT_SOURCE_DIR}/cpp_src/gui
        )
        target_include_directories(gpubench-gui SYSTEM PRIVATE
            ${Vulkan_INCLUDE_DIRS}
            ${CMAKE_CURRENT_SOURCE_DIR}/cpp_src/third_party
            ${CMAKE_CURRENT_SOURCE_DIR}/external
            ${IMGUI_DIR}
            ${IMGUI_DIR}/backends
            ${IMPLOT_DIR}
        )

        if(NOT WIN32 AND NOT GPUBENCH_SYSTEM_SDL3 AND TARGET SDL3::SDL3-static)
            target_link_libraries(gpubench-gui PRIVATE SDL3::SDL3-static)
        elseif(TARGET SDL3::SDL3)
            target_link_libraries(gpubench-gui PRIVATE SDL3::SDL3)
        elseif(SDL3_LIBRARIES)
            target_include_directories(gpubench-gui SYSTEM PRIVATE ${SDL3_INCLUDE_DIRS})
            target_link_libraries(gpubench-gui PRIVATE ${SDL3_LIBRARIES})
        endif()

        target_link_libraries(gpubench-gui PRIVATE
            gpubench_lib
            Vulkan::Vulkan
            ${CMAKE_DL_LIBS}
            Threads::Threads
        )



        if(WIN32)
            if(TARGET SDL3-shared)
                add_custom_command(TARGET gpubench-gui POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_FILE:SDL3-shared>
                    ${CMAKE_CURRENT_BINARY_DIR}/
                    COMMENT "Copying SDL3 runtime DLL to binary directory"
                )
                install(FILES $<TARGET_FILE:SDL3-shared> DESTINATION bin)
            elseif(TARGET SDL3::SDL3-shared)
                add_custom_command(TARGET gpubench-gui POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_FILE:SDL3::SDL3-shared>
                    ${CMAKE_CURRENT_BINARY_DIR}/
                    COMMENT "Copying SDL3 runtime DLL to binary directory"
                )
                install(FILES $<TARGET_FILE:SDL3::SDL3-shared> DESTINATION bin)
            elseif(TARGET SDL3::SDL3)
                add_custom_command(TARGET gpubench-gui POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_FILE:SDL3::SDL3>
                    ${CMAKE_CURRENT_BINARY_DIR}/
                    COMMENT "Copying SDL3 runtime DLL to binary directory"
                )
                install(FILES $<TARGET_FILE:SDL3::SDL3> DESTINATION bin)
            elseif(MINGW AND EXISTS "${MINGW_BIN_DIR}/SDL3.dll")
                add_custom_command(TARGET gpubench-gui POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    "${MINGW_BIN_DIR}/SDL3.dll"
                    ${CMAKE_CURRENT_BINARY_DIR}/
                    COMMENT "Copying SDL3 runtime DLL to binary directory"
                )
                install(FILES "${MINGW_BIN_DIR}/SDL3.dll" DESTINATION bin)
            endif()
            if(MINGW AND EXISTS "${MINGW_BIN_DIR}/SDL3.dll")
                file(COPY "${MINGW_BIN_DIR}/SDL3.dll" DESTINATION "${CMAKE_CURRENT_BINARY_DIR}")
            endif()
        endif()

        install(TARGETS gpubench-gui DESTINATION bin)
        add_test(NAME GuiSmoke COMMAND $<TARGET_FILE:gpubench-gui> --help)
        set_tests_properties(GuiSmoke PROPERTIES WORKING_DIRECTORY "${CMAKE_BINARY_DIR}" LABELS "cpu")
    else()
        message(WARNING "SDL3 or Vulkan not found. Native C++ GUI will not be built.")
    endif()
endif()

if(UNIX AND NOT APPLE)
    set_target_properties(gpubench PROPERTIES
        INSTALL_RPATH "$ORIGIN;$ORIGIN/../lib;$ORIGIN/../lib64"
    )
endif()

# Install targets
install(TARGETS gpubench DESTINATION bin)

# Bundle MinGW DLLs
if(MINGW)
    get_filename_component(MINGW_BIN_DIR "${CMAKE_CXX_COMPILER}" DIRECTORY)
    if(EXISTS "${MINGW_BIN_DIR}/libstdc++-6.dll")
        install(FILES
            "${MINGW_BIN_DIR}/libstdc++-6.dll"
            "${MINGW_BIN_DIR}/libgcc_s_seh-1.dll"
            "${MINGW_BIN_DIR}/libwinpthread-1.dll"
            DESTINATION bin
            OPTIONAL
        )
    endif()
endif()

# Install kernel files for each backend
if(Vulkan_FOUND)
    install(DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/kernels/vulkan/
            DESTINATION share/gpubench/kernels/vulkan
            FILES_MATCHING
            PATTERN "*.comp"
            PATTERN "*.rgen"
            PATTERN "*.rmiss"
            PATTERN "*.rchit"
            PATTERN "*.rahit"
            PATTERN "*.rint"
            PATTERN "*.vert"
            PATTERN "*.frag"
            PATTERN "*.tesc"
            PATTERN "*.tese"
            PATTERN "*.task"
            PATTERN "*.mesh"
            PATTERN "*.glsl"
            PATTERN "*.h"
            PATTERN "*.spvasm"
            PATTERN "*.spv")
endif()

if(OpenCL_FOUND)
    file(GLOB OPENCL_KERNELS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/opencl/*.cl")
    install(FILES ${OPENCL_KERNELS}
            DESTINATION share/gpubench/kernels/opencl)
endif()

if(HIP_FOUND)
    install(DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/kernels/rocm
            DESTINATION share/gpubench/kernels
            FILES_MATCHING PATTERN "*.hip" PATTERN "*.co")
endif()

# Install Windows batch script and application icon
if(WIN32)
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/packaging/windows/RunAllBenchmarks.bat"
            DESTINATION .)
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/packaging/windows/icon.ico"
            DESTINATION share/gpubench)
endif()

# Linux desktop integration files
if(UNIX AND NOT APPLE)
    # Desktop Entry
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/packaging/linux/io.github.soddentrough.gpubench.desktop"
            DESTINATION share/applications)

    # AppStream Metainfo
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/packaging/linux/io.github.soddentrough.gpubench.metainfo.xml"
            DESTINATION share/metainfo)

    # Hicolor Icons
    install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/packaging/linux/icons/hicolor/"
            DESTINATION share/icons/hicolor)

    # Fallback Pixmap
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/packaging/linux/icons/pixmaps/gpubench.png"
            DESTINATION share/pixmaps)

    # Shell Completions
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/packaging/linux/completions/gpubench"
                  "${CMAKE_CURRENT_SOURCE_DIR}/packaging/linux/completions/gpubench-gui"
            DESTINATION share/bash-completion/completions)
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/packaging/linux/completions/_gpubench"
                  "${CMAKE_CURRENT_SOURCE_DIR}/packaging/linux/completions/_gpubench-gui"
            DESTINATION share/zsh/site-functions)
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/packaging/linux/completions/gpubench.fish"
                  "${CMAKE_CURRENT_SOURCE_DIR}/packaging/linux/completions/gpubench-gui.fish"
            DESTINATION share/fish/vendor_completions.d)

    # Man Page
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/packaging/linux/man/gpubench.1"
                  "${CMAKE_CURRENT_SOURCE_DIR}/packaging/linux/man/gpubench-gui.1"
            DESTINATION share/man/man1)

    # Documentation and Legal Notices
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE"
                  "${CMAKE_CURRENT_SOURCE_DIR}/README.md"
                  "${CMAKE_CURRENT_SOURCE_DIR}/THIRD_PARTY_NOTICES.md"
            DESTINATION share/doc/gpubench)

endif()

# Cross-platform runtime assets (3D Models and GUI Thumbnails)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/assets/models")
    install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/assets/models/"
            DESTINATION share/gpubench/models
            FILES_MATCHING PATTERN "*.glb")
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/assets/thumbnails")
    install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/assets/thumbnails/"
            DESTINATION share/gpubench/assets/thumbnails
            FILES_MATCHING PATTERN "*.png")
endif()

# CPack configuration for creating packages
set(CPACK_PACKAGE_NAME "GPUBench")
set(CPACK_PACKAGE_VENDOR "GPUBench")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "GPU Compute Benchmarking Tool")
set(CPACK_PACKAGE_VERSION ${PROJECT_FULL_VERSION})
set(CPACK_PACKAGE_VERSION_MAJOR ${PROJECT_VERSION_MAJOR})
set(CPACK_PACKAGE_VERSION_MINOR ${PROJECT_VERSION_MINOR})
set(CPACK_PACKAGE_VERSION_PATCH ${PROJECT_VERSION_PATCH})
set(CPACK_RPM_PACKAGE_RELEASE ${BUILD_NUMBER})
set(CPACK_DEBIAN_PACKAGE_RELEASE ${BUILD_NUMBER})
set(CPACK_PACKAGE_INSTALL_DIRECTORY "GPUBench")
set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")
set(CPACK_RESOURCE_FILE_README "${CMAKE_CURRENT_SOURCE_DIR}/README.md")

# Platform-specific package settings
if(WIN32)
    # Ensure CPack preserves quotes and special characters verbatim
    set(CPACK_VERBATIM_VARIABLES YES)

    # Windows-specific packaging
    set(CPACK_GENERATOR "ZIP;NSIS")
    
    # NSIS (Windows installer) settings
    set(CPACK_NSIS_DISPLAY_NAME "GPUBench ${PROJECT_FULL_VERSION}")
    set(CPACK_NSIS_PACKAGE_NAME "GPUBench")
    set(CPACK_NSIS_ENABLE_UNINSTALL_BEFORE_INSTALL ON)
    set(CPACK_NSIS_MODIFY_PATH ON)
    set(CPACK_NSIS_MANIFEST_DPI_AWARE ON)
    set(CPACK_NSIS_COMPRESSOR "/SOLID lzma")
    set(CPACK_NSIS_MUI_ICON "${CMAKE_CURRENT_SOURCE_DIR}/packaging/windows/icon.ico")
    set(CPACK_NSIS_MUI_UNIICON "${CMAKE_CURRENT_SOURCE_DIR}/packaging/windows/icon.ico")
    set(CPACK_NSIS_INSTALLED_ICON_NAME "bin\\\\gpubench-gui.exe")
    set(CPACK_NSIS_HELP_LINK "https://github.com/Soddentrough/GPUBench")
    set(CPACK_NSIS_URL_INFO_ABOUT "https://github.com/Soddentrough/GPUBench")
    set(CPACK_NSIS_CONTACT "https://github.com/Soddentrough/GPUBench/issues")
    set(CPACK_NSIS_MENU_LINKS
        "bin/gpubench-gui.exe" "GPUBench"
        "bin/gpubench.exe" "GPUBench (CLI)"
        "RunAllBenchmarks.bat" "Run All Benchmarks"
        "https://github.com/Soddentrough/GPUBench" "GPUBench Website"
    )
    set(CPACK_NSIS_CREATE_ICONS_EXTRA "
  CreateShortCut '$SMPROGRAMS\\\\$STARTMENU_FOLDER\\\\GPUBench.lnk' '$INSTDIR\\\\bin\\\\gpubench-gui.exe' '' '$INSTDIR\\\\bin\\\\gpubench-gui.exe' 0
  CreateShortCut '$DESKTOP\\\\GPUBench.lnk' '$INSTDIR\\\\bin\\\\gpubench-gui.exe' '' '$INSTDIR\\\\bin\\\\gpubench-gui.exe' 0
")
    set(CPACK_NSIS_DELETE_ICONS_EXTRA "
  Delete '$DESKTOP\\\\GPUBench.lnk'
")
    set(CPACK_NSIS_MUI_FINISHPAGE_RUN "gpubench-gui.exe")
    set(CPACK_NSIS_DEFINES "
!define MUI_FINISHPAGE_RUN_TEXT \"Start GPUBench\"
VIProductVersion \"${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}.${PROJECT_VERSION_PATCH}.0\"
VIFileVersion \"${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}.${PROJECT_VERSION_PATCH}.0\"
VIAddVersionKey /LANG=1033 \"ProductName\" \"GPUBench\"
VIAddVersionKey /LANG=1033 \"ProductVersion\" \"${PROJECT_FULL_VERSION}\"
VIAddVersionKey /LANG=1033 \"CompanyName\" \"Soddentrough\"
VIAddVersionKey /LANG=1033 \"LegalCopyright\" \"Copyright (C) 2026 Soddentrough\"
VIAddVersionKey /LANG=1033 \"FileDescription\" \"GPUBench Installer\"
VIAddVersionKey /LANG=1033 \"OriginalFilename\" \"GPUBench-${PROJECT_FULL_VERSION}-win64.exe\"
VIAddVersionKey /LANG=1033 \"FileVersion\" \"${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}.${PROJECT_VERSION_PATCH}.0\"
")
    
    # Include Visual C++ Redistributable if needed
    # set(CPACK_NSIS_EXTRA_INSTALL_COMMANDS "ExecWait '$INSTDIR\\\\vcredist_x64.exe /quiet'")
    
elseif(UNIX AND NOT APPLE)
    # Linux packaging
    set(CPACK_GENERATOR "TGZ;DEB;RPM")
    set(CPACK_PACKAGING_INSTALL_PREFIX "/usr")
    
    # DEB package settings
    set(CPACK_DEBIAN_PACKAGE_MAINTAINER "Soddentrough <https://github.com/Soddentrough/GPUBench>")
    set(CPACK_DEBIAN_PACKAGE_SECTION "utils")
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
        set(CPACK_DEBIAN_PACKAGE_ARCHITECTURE "amd64")
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|ARM64")
        set(CPACK_DEBIAN_PACKAGE_ARCHITECTURE "arm64")
    else()
        set(CPACK_DEBIAN_PACKAGE_ARCHITECTURE "${CMAKE_SYSTEM_PROCESSOR}")
    endif()
    # DEB package dependencies (Debian package names; libvulkan1 is the Vulkan loader).
    # OpenCL/ROCm stay OPTIONAL -- they are resolved at runtime via dynamic loading,
    # so they are intentionally not listed here (mirrors the RPM policy below).
    if(GPUBENCH_SYSTEM_SDL3)
        set(CPACK_DEBIAN_PACKAGE_DEPENDS "libvulkan1, libc6, libstdc++6, libsdl3-0")
    else()
        set(CPACK_DEBIAN_PACKAGE_DEPENDS "libvulkan1, libc6, libstdc++6")
    endif()
    
    # RPM package settings
    set(CPACK_RPM_PACKAGE_LICENSE "MIT")
    set(CPACK_RPM_PACKAGE_GROUP "Applications/System")
    
    # Disable automatic dependency detection to avoid 2GB ROCm requirement
    set(CPACK_RPM_PACKAGE_AUTOREQ "no")
    
    # Manually specify minimal required dependencies
    # We only REQUIRE Vulkan loader and standard libraries
    # OpenCL/ROCm are OPTIONAL due to dynamic loading
    if(GPUBENCH_SYSTEM_SDL3)
        set(CPACK_RPM_PACKAGE_REQUIRES "vulkan-loader, glibc, libgcc, libstdc++, SDL3")
    else()
        set(CPACK_RPM_PACKAGE_REQUIRES "vulkan-loader, glibc, libgcc, libstdc++")
    endif()
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tmp")
    set(CPACK_RPM_SPEC_MORE_DEFINE "%define _tmppath ${CMAKE_CURRENT_BINARY_DIR}/tmp\n%define _build_id_links none")

    # Exclude system directories from RPM filelist to prevent ownership conflicts with filesystem package
    set(CPACK_RPM_EXCLUDE_FROM_AUTO_FILELIST
        /etc /etc/init.d /usr /usr/bin
        /usr/include /usr/lib /usr/libx32 /usr/lib64
        /usr/lib/.build-id
        /usr/share /usr/share/aclocal /usr/share/doc
        /usr/share/applications
        /usr/share/bash-completion
        /usr/share/bash-completion/completions
        /usr/share/fish
        /usr/share/fish/vendor_completions.d
        /usr/share/icons
        /usr/share/icons/hicolor
        /usr/share/icons/hicolor/16x16
        /usr/share/icons/hicolor/16x16/apps
        /usr/share/icons/hicolor/32x32
        /usr/share/icons/hicolor/32x32/apps
        /usr/share/icons/hicolor/48x48
        /usr/share/icons/hicolor/48x48/apps
        /usr/share/icons/hicolor/64x64
        /usr/share/icons/hicolor/64x64/apps
        /usr/share/icons/hicolor/128x128
        /usr/share/icons/hicolor/128x128/apps
        /usr/share/icons/hicolor/256x256
        /usr/share/icons/hicolor/256x256/apps
        /usr/share/man
        /usr/share/man/man1
        /usr/share/metainfo
        /usr/share/pixmaps
        /usr/share/zsh
        /usr/share/zsh/site-functions
    )
    set(CPACK_RPM_EXCLUDE_FROM_AUTO_FILELIST_ADDITION ${CPACK_RPM_EXCLUDE_FROM_AUTO_FILELIST})

    set(CPACK_RPM_DEFAULT_DIR_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
    
    # Use sanitized rpmbuild wrapper to protect against environment module syntax errors on Fedora/RHEL
    find_program(SYSTEM_RPMBUILD rpmbuild)
    if(SYSTEM_RPMBUILD)
        configure_file(
            "${CMAKE_CURRENT_SOURCE_DIR}/packaging/linux/rpmbuild_wrapper.sh"
            "${CMAKE_CURRENT_BINARY_DIR}/rpmbuild_wrapper.sh"
            COPYONLY
        )
        execute_process(COMMAND chmod +x "${CMAKE_CURRENT_BINARY_DIR}/rpmbuild_wrapper.sh")
        set(CPACK_PROJECT_CONFIG_FILE "${CMAKE_CURRENT_BINARY_DIR}/CPackProjectConfig.cmake")
        file(WRITE "${CPACK_PROJECT_CONFIG_FILE}"
            "# Sanitize shell environment for rpmbuild\n"
            "set(RPMBUILD_EXECUTABLE \"${CMAKE_CURRENT_BINARY_DIR}/rpmbuild_wrapper.sh\" CACHE FILEPATH \"Sanitized rpmbuild wrapper\" FORCE)\n"
            "set(CPACK_RPM_EXCLUDE_FROM_AUTO_FILELIST \"${CPACK_RPM_EXCLUDE_FROM_AUTO_FILELIST}\")\n"
            "set(CPACK_RPM_EXCLUDE_FROM_AUTO_FILELIST_ADDITION \"${CPACK_RPM_EXCLUDE_FROM_AUTO_FILELIST_ADDITION}\")\n"
            "set(CPACK_RPM_DEFAULT_DIR_PERMISSIONS \"${CPACK_RPM_DEFAULT_DIR_PERMISSIONS}\")\n"
        )
    endif()

    # Dedicated packaging targets for Linux
    add_custom_target(package_rpm
        COMMAND ${CMAKE_COMMAND} -E env --unset=BASH_FUNC_module%% --unset=BASH_FUNC_ml%% --unset=BASH_FUNC__module_raw%% cpack -G RPM
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
        COMMENT "Building RPM package with sanitized shell environment"
    )
    add_custom_target(check-rpm
        COMMAND python3 "${CMAKE_CURRENT_SOURCE_DIR}/scripts/verify_rpm.py" "${CMAKE_CURRENT_BINARY_DIR}/GPUBench-${PROJECT_VERSION}-Linux.rpm"
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
        DEPENDS package_rpm
        COMMENT "Running RPM dry-run and structural verification..."
    )
    add_custom_target(check-parity
        COMMAND "${CMAKE_CURRENT_BINARY_DIR}/gpubench" -d 0 -b rayscheduling --profile-snapshot --verify-parity
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        DEPENDS gpubench
        COMMENT "Running automated visual parity gate between Megakernel and Device-Generated Commands (DGC) on GPU 0..."
    )
    add_custom_target(package_deb
        COMMAND ${CMAKE_COMMAND} -E env --unset=BASH_FUNC_module%% --unset=BASH_FUNC_ml%% --unset=BASH_FUNC__module_raw%% cpack -G DEB
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
        COMMENT "Building DEB package with sanitized shell environment"
    )
    add_custom_target(package_tgz
        COMMAND ${CMAKE_COMMAND} -E env --unset=BASH_FUNC_module%% --unset=BASH_FUNC_ml%% --unset=BASH_FUNC__module_raw%% cpack -G TGZ
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
        COMMENT "Building TGZ package with sanitized shell environment"
    )
    add_custom_target(package_linux
        COMMAND ${CMAKE_COMMAND} -E env --unset=BASH_FUNC_module%% --unset=BASH_FUNC_ml%% --unset=BASH_FUNC__module_raw%% cpack -G "TGZ\\;DEB\\;RPM"
        WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
        COMMENT "Building all Linux packages (TGZ, DEB, RPM) with sanitized shell environment"
    )
    
elseif(APPLE)
    # macOS packaging
    set(CPACK_GENERATOR "TGZ;DragNDrop")
    set(CPACK_DMG_VOLUME_NAME "GPUBench")
endif()

# Architecture detection
if(WIN32)
    if(CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(CPACK_SYSTEM_NAME "win64")
    else()
        set(CPACK_SYSTEM_NAME "win32")
    endif()
endif()

if(NOT TARGET uninstall)
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/cmake_uninstall.cmake"
"if(NOT EXISTS \"${CMAKE_CURRENT_BINARY_DIR}/install_manifest.txt\")
    message(FATAL_ERROR \"Cannot find install manifest: ${CMAKE_CURRENT_BINARY_DIR}/install_manifest.txt\")
endif()

file(READ \"${CMAKE_CURRENT_BINARY_DIR}/install_manifest.txt\" files)
string(REGEX REPLACE \"\\n\" \";\" files \"\${files}\")
foreach(file \${files})
    message(STATUS \"Uninstalling \$ENV{DESTDIR}\${file}\")
    if(IS_SYMLINK \"\$ENV{DESTDIR}\${file}\" OR EXISTS \"\$ENV{DESTDIR}\${file}\")
        file(REMOVE \"\$ENV{DESTDIR}\${file}\")
    else()
        message(STATUS \"File \$ENV{DESTDIR}\${file} does not exist.\")
    endif()
endforeach()
")
    add_custom_target(uninstall
        COMMAND ${CMAKE_COMMAND} -P "${CMAKE_CURRENT_BINARY_DIR}/cmake_uninstall.cmake"
        COMMENT "Removing files listed in install_manifest.txt"
    )
endif()

include(CPack)
