cmake_minimum_required(VERSION 3.18)
project(KCCL VERSION 1.0.0 LANGUAGES C CXX)

# ─────────────────────────────────────────────────────────────────────────────
# Options
# ─────────────────────────────────────────────────────────────────────────────
option(KCCL_BUILD_GPU_PLUGIN  "Build GPU plugin (requires CUDA)"          ON)
option(KCCL_BUILD_TESTS       "Build unit tests"                           ON)
option(KCCL_BUILD_EXAMPLES    "Build examples"                             ON)
option(KCCL_BUILD_SHARED_LIBS "Build shared libraries"                     ON)

set(CMAKE_C_STANDARD   11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# ─────────────────────────────────────────────────────────────────────────────
# RPATH for plugins
# ─────────────────────────────────────────────────────────────────────────────
set(CMAKE_INSTALL_RPATH "${CMAKE_INSTALL_PREFIX}/lib/kccl")
set(CMAKE_BUILD_RPATH   "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_SKIP_BUILD_RPATH FALSE)
set(CMAKE_BUILD_WITH_INSTALL_RPATH FALSE)

# ─────────────────────────────────────────────────────────────────────────────
# Required packages
# ─────────────────────────────────────────────────────────────────────────────
find_package(Threads REQUIRED)

# MPI (optional, used by examples)
find_package(MPI QUIET)

# CUDA (optional, for GPU plugin)
if(KCCL_BUILD_GPU_PLUGIN)
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND)
        enable_language(CUDA)
        message(STATUS "[KCCL] CUDA ${CUDAToolkit_VERSION} found")
        add_compile_definitions(KCCL_HAVE_CUDA)
        # Emit SASS (native binaries) only, no PTX.  Avoids the
        # "unsupported toolchain" PTX JIT error that occurs when the nvcc
        # version is newer than the CUDA version the installed driver supports.
        set(CMAKE_CUDA_ARCHITECTURES "80-real;86-real")
        # System may have older libcudart; put CUDA 12+ lib dir first so the
        # linker finds the correct cudaGetDeviceProperties_v2 / __cudaLaunchKernel.
        if(DEFINED CUDA_TOOLKIT_ROOT_DIR)
            link_directories(BEFORE ${CUDA_TOOLKIT_ROOT_DIR}/lib64)
        elseif(DEFINED CUDAToolkit_LIBRARY_DIR)
            link_directories(BEFORE ${CUDAToolkit_LIBRARY_DIR})
        endif()
    else()
        message(WARNING "[KCCL] CUDA not found – GPU plugin will use stub transport")
    endif()
endif()

# ─────────────────────────────────────────────────────────────────────────────
# Include paths
# ─────────────────────────────────────────────────────────────────────────────
include_directories(${CMAKE_SOURCE_DIR}/include)

# ─────────────────────────────────────────────────────────────────────────────
# Core KCCL library  (libkccl)
# ─────────────────────────────────────────────────────────────────────────────
set(KCCL_CORE_SOURCES
    src/core/kccl_core.c
    src/core/kccl_collectives.c
    src/core/kccl_host_pool.c
)

if(KCCL_BUILD_SHARED_LIBS)
    add_library(kccl SHARED ${KCCL_CORE_SOURCES})
else()
    add_library(kccl STATIC ${KCCL_CORE_SOURCES})
endif()

target_link_libraries(kccl PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
target_include_directories(kccl PUBLIC
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
set_target_properties(kccl PROPERTIES
    VERSION   ${PROJECT_VERSION}
    SOVERSION 1
    OUTPUT_NAME kccl
)

# ─────────────────────────────────────────────────────────────────────────────
# CPU plugin  (libkccl_plugin_cpu)
# ─────────────────────────────────────────────────────────────────────────────
add_library(kccl_plugin_cpu SHARED
    src/plugins/cpu/kccl_plugin_cpu.c
)
# kccl: the plugin asks the framework for its own rank (kccl_comm_get_rank) so
# signal() can credit the sender's slot in the peer's per-source semaphore.
target_link_libraries(kccl_plugin_cpu PRIVATE Threads::Threads rt kccl)
target_include_directories(kccl_plugin_cpu PRIVATE ${CMAKE_SOURCE_DIR}/include)
set_target_properties(kccl_plugin_cpu PROPERTIES
    OUTPUT_NAME kccl_plugin_cpu
    PREFIX      "lib"
)

# ─────────────────────────────────────────────────────────────────────────────
# GPU plugin  (libkccl_plugin_gpu)
# ─────────────────────────────────────────────────────────────────────────────
if(KCCL_BUILD_GPU_PLUGIN)
    add_library(kccl_plugin_gpu SHARED
        src/plugins/gpu/kccl_plugin_gpu.cpp
    )
    target_include_directories(kccl_plugin_gpu PRIVATE ${CMAKE_SOURCE_DIR}/include)
    # kccl: the plugin queries the communicator's rank→device map
    # (kccl_comm_get_rank_device) so it does not have to assume rank == device id.
    # The IB plugin already links kccl for the same reason.
    target_link_libraries(kccl_plugin_gpu PRIVATE Threads::Threads rt kccl)

    if(CUDAToolkit_FOUND)
        # CUDA kernel syntax (blockIdx, <<<...>>>) requires nvcc.
        # Guard with CUDAToolkit_FOUND so the file falls back to CXX compilation
        # (stub transport) when no CUDA toolkit is present.
        set_source_files_properties(src/plugins/gpu/kccl_plugin_gpu.cpp
            PROPERTIES LANGUAGE CUDA)
        target_link_libraries(kccl_plugin_gpu PRIVATE
            CUDA::cudart
            CUDA::cuda_driver
        )
    endif()

    set_target_properties(kccl_plugin_gpu PROPERTIES
        OUTPUT_NAME      kccl_plugin_gpu
        PREFIX           "lib"
    )
    if(CUDAToolkit_FOUND)
        set_target_properties(kccl_plugin_gpu PROPERTIES
            CUDA_ARCHITECTURES "80-real;86-real"
        )
    endif()
endif()

# ─────────────────────────────────────────────────────────────────────────────
# GPU inter-node transport  (libkccl_plugin_gpu_ib) — GPUDirect RDMA RC QP
# Requires: libibverbs-dev and the nvidia-peermem kernel module
# ─────────────────────────────────────────────────────────────────────────────
option(KCCL_BUILD_GPU_IB_PLUGIN "Build the GPU plugin inter-node GPUDirect RDMA transport (requires libibverbs + CUDA)" OFF)

if(KCCL_BUILD_GPU_IB_PLUGIN AND CUDAToolkit_FOUND)
    find_library(IBVERBS_LIB ibverbs
        HINTS /usr/lib/x86_64-linux-gnu /usr/lib /usr/local/lib)
    find_path(IBVERBS_INCLUDE infiniband/verbs.h
        HINTS /usr/include /usr/local/include)

    if(IBVERBS_LIB AND IBVERBS_INCLUDE)
        # kccl_hier.c is plain C and is compiled into this shared library
        add_library(kccl_plugin_gpu_ib SHARED
            src/plugins/gpu_ib/kccl_plugin_gpu_ib.cu
            src/core/kccl_hier.c
        )
        set_target_properties(kccl_plugin_gpu_ib PROPERTIES
            CUDA_ARCHITECTURES "80-real;86-real"
            OUTPUT_NAME        kccl_plugin_gpu_ib
            PREFIX             "lib"
        )
        target_include_directories(kccl_plugin_gpu_ib PRIVATE
            ${CMAKE_SOURCE_DIR}/include
            ${CMAKE_SOURCE_DIR}/src/plugins/gpu_ib
            ${IBVERBS_INCLUDE}
        )
        target_link_libraries(kccl_plugin_gpu_ib PRIVATE
            kccl
            CUDA::cudart
            ${IBVERBS_LIB}
            Threads::Threads
        )
        message(STATUS "[KCCL] Building GPU inter-node transport: kccl_plugin_gpu_ib")
        message(STATUS "       ibverbs: ${IBVERBS_LIB}")

        install(TARGETS kccl_plugin_gpu_ib
            LIBRARY DESTINATION lib/kccl
        )
    else()
        message(WARNING "[KCCL] KCCL_BUILD_GPU_IB_PLUGIN=ON but libibverbs-dev is not installed")
        message(WARNING "       sudo apt install -y libibverbs-dev")
        set(KCCL_BUILD_GPU_IB_PLUGIN OFF)
    endif()
endif()

# ─────────────────────────────────────────────────────────────────────────────
# K-NPU plugin template  (libkccl_plugin_npu)
# Builds as a CPU-fallback template unless a vendor SDK is found under
# $NPU_SDK_ROOT (include/npu_sdk.h + lib/libnpu_sdk.*).
# ─────────────────────────────────────────────────────────────────────────────
option(KCCL_BUILD_NPU_PLUGIN "Build the K-NPU plugin template (CPU fallback without a vendor SDK)" OFF)

if(KCCL_BUILD_NPU_PLUGIN)
    find_path(NPU_SDK_INCLUDE npu_sdk.h
        PATHS $ENV{NPU_SDK_ROOT}/include
        NO_DEFAULT_PATH)
    find_library(NPU_SDK_LIB npu_sdk
        PATHS $ENV{NPU_SDK_ROOT}/lib $ENV{NPU_SDK_ROOT}/lib64
        NO_DEFAULT_PATH)

    add_library(kccl_plugin_npu SHARED
        src/plugins/npu/kccl_plugin_npu.c
    )
    target_include_directories(kccl_plugin_npu PRIVATE ${CMAKE_SOURCE_DIR}/include)
    # kccl: the plugin asks the framework for its own rank (kccl_comm_get_rank) so
    # signal() can credit the sender's slot in the peer's per-source semaphore.
    target_link_libraries(kccl_plugin_npu PRIVATE Threads::Threads kccl)

    if(NPU_SDK_INCLUDE AND NPU_SDK_LIB)
        target_compile_definitions(kccl_plugin_npu PRIVATE KCCL_HAVE_NPU_SDK)
        target_include_directories(kccl_plugin_npu PRIVATE ${NPU_SDK_INCLUDE})
        target_link_libraries(kccl_plugin_npu PRIVATE ${NPU_SDK_LIB})
        message(STATUS "[KCCL] NPU SDK found: ${NPU_SDK_LIB}")
    else()
        message(STATUS "[KCCL] NPU SDK not found, building CPU-fallback template")
    endif()

    set_target_properties(kccl_plugin_npu PROPERTIES
        OUTPUT_NAME kccl_plugin_npu
        PREFIX      "lib"
    )
    install(TARGETS kccl_plugin_npu
        LIBRARY DESTINATION lib/kccl
    )
endif()

# ─────────────────────────────────────────────────────────────────────────────
# K-DPU plugin  (libkccl_plugin_dpu)
# CPU fallback, plus an RDMA (RoCE v2) transport when libibverbs is found.
# ─────────────────────────────────────────────────────────────────────────────
option(KCCL_BUILD_DPU_PLUGIN "Build the K-DPU plugin" OFF)
option(KCCL_DPU_WITH_RDMA "Build the K-DPU plugin's RDMA transport when libibverbs is found" ON)

if(KCCL_BUILD_DPU_PLUGIN)
    add_library(kccl_plugin_dpu SHARED
        src/plugins/dpu/kccl_plugin_dpu.c
    )
    target_include_directories(kccl_plugin_dpu PRIVATE ${CMAKE_SOURCE_DIR}/include)
    # kccl: the plugin asks the framework for its own rank (kccl_comm_get_rank) so
    # signal() can credit the sender's slot in the peer's per-source semaphore.
    target_link_libraries(kccl_plugin_dpu PRIVATE Threads::Threads kccl)

    find_library(DPU_IBVERBS_LIB ibverbs)
    find_path(DPU_IBVERBS_INCLUDE infiniband/verbs.h)
    if(KCCL_DPU_WITH_RDMA AND DPU_IBVERBS_LIB AND DPU_IBVERBS_INCLUDE)
        # ibv_query_gid_ex() needs rdma-core v32 or newer
        include(CheckCSourceCompiles)
        set(CMAKE_REQUIRED_INCLUDES ${DPU_IBVERBS_INCLUDE})
        set(CMAKE_REQUIRED_LIBRARIES ${DPU_IBVERBS_LIB})
        check_c_source_compiles("
            #include <infiniband/verbs.h>
            int main(void) {
                struct ibv_gid_entry e;
                return ibv_query_gid_ex(0, 1, 0, &e, 0) + (int)IBV_GID_TYPE_ROCE_V2;
            }" KCCL_DPU_IBVERBS_API_OK)
        unset(CMAKE_REQUIRED_INCLUDES)
        unset(CMAKE_REQUIRED_LIBRARIES)
    endif()
    if(KCCL_DPU_WITH_RDMA AND KCCL_DPU_IBVERBS_API_OK)
        target_sources(kccl_plugin_dpu PRIVATE src/plugins/dpu/dpu_rdma.c)
        target_compile_definitions(kccl_plugin_dpu PRIVATE KCCL_DPU_HAVE_RDMA)
        target_include_directories(kccl_plugin_dpu PRIVATE ${DPU_IBVERBS_INCLUDE})
        target_link_libraries(kccl_plugin_dpu PRIVATE ${DPU_IBVERBS_LIB})
        message(STATUS "[KCCL] DPU RDMA transport: ${DPU_IBVERBS_LIB}")
    elseif(KCCL_DPU_WITH_RDMA)
        message(STATUS "[KCCL] DPU RDMA transport disabled: libibverbs-dev (rdma-core v32+) not found")
    endif()
    target_include_directories(kccl_plugin_dpu PUBLIC
        $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/src/plugins/dpu>)

    set_target_properties(kccl_plugin_dpu PROPERTIES
        OUTPUT_NAME kccl_plugin_dpu
        PREFIX      "lib"
    )
    install(TARGETS kccl_plugin_dpu
        LIBRARY DESTINATION lib/kccl
    )
    install(FILES src/plugins/dpu/kccl_plugin_dpu_ext.h
        DESTINATION include/kccl
    )
endif()

# ─────────────────────────────────────────────────────────────────────────────
# HyperAccel LPU plugin (libkccl_plugin_lpu), built on HART:
#   -DKCCL_BUILD_LPU_PLUGIN=ON -DHART_PACKAGE_DIR=<prefix with cmake/hartConfig.cmake>
# KCCL_LPU_LEGATO_BIN_DIR: reduce kernels to embed.  See src/plugins/lpu/README.md.
# ─────────────────────────────────────────────────────────────────────────────
option(KCCL_BUILD_LPU_PLUGIN "Build the HyperAccel LPU plugin (requires HART)" OFF)

if(KCCL_BUILD_LPU_PLUGIN)
    set(HART_PACKAGE_DIR "" CACHE PATH "HART package prefix (holds cmake/hartConfig.cmake)")
    set(KCCL_LPU_LEGATO_BIN_DIR "" CACHE PATH "Directory of the recvReduceCopy*.bin kernels to embed")
    set(KCCL_LPU_KERNEL_CHIP "BerthaCloudEVT0" CACHE STRING
        "HaDeviceVersion the embedded kernels were built for")
    if(NOT HART_PACKAGE_DIR)
        message(FATAL_ERROR "[KCCL] KCCL_BUILD_LPU_PLUGIN=ON needs -DHART_PACKAGE_DIR=<HART prefix>")
    endif()
    # find_package() reuses a cached hart_DIR before it looks at PATHS, so a
    # changed HART_PACKAGE_DIR must drop it.
    if(NOT "${HART_PACKAGE_DIR}" STREQUAL "${_KCCL_HART_PACKAGE_DIR_USED}")
        unset(hart_DIR CACHE)
    endif()
    # No version pin: the package's version does not follow the SDK release.
    find_package(hart CONFIG REQUIRED PATHS "${HART_PACKAGE_DIR}/cmake" NO_DEFAULT_PATH)
    set(_KCCL_HART_PACKAGE_DIR_USED "${HART_PACKAGE_DIR}" CACHE INTERNAL "")

    add_library(kccl_plugin_lpu SHARED
        src/plugins/lpu/kccl_plugin_lpu.cpp
        src/plugins/lpu/lpu_hal.cpp
    )
    target_include_directories(kccl_plugin_lpu PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_include_directories(kccl_plugin_lpu PUBLIC
        $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/src/plugins/lpu>)
    # kccl: the plugin asks the framework for ranks, devices and the bootstrap.
    target_link_libraries(kccl_plugin_lpu PRIVATE kccl hart::ha_hart Threads::Threads)

    # The backend when HA_BACKEND is unset, where the prefix settles it: a
    # host-mock build, or a prefix with one backend.  A prefix serving several
    # (HART_BUILD_BACKEND=all) runs a default the package does not publish,
    # so the plugin then asks for HA_BACKEND instead of guessing.
    list(LENGTH hart_BACKENDS _lpu_nbackends)
    if(hart_HOST_MOCK)
        set(_lpu_backend host)
    elseif(_lpu_nbackends EQUAL 1)
        set(_lpu_backend ${hart_BACKENDS})
    else()
        set(_lpu_backend "")
    endif()
    target_compile_definitions(kccl_plugin_lpu PRIVATE
        KCCL_LPU_DEFAULT_BACKEND="${_lpu_backend}")

    if(KCCL_LPU_LEGATO_BIN_DIR)
        set(_lpu_kernels "")
        foreach(_k recvReduceCopy recvReduceCopyBf16 recvReduceCopyProd recvReduceCopyProdBf16)
            if(NOT EXISTS "${KCCL_LPU_LEGATO_BIN_DIR}/${_k}.bin")
                message(FATAL_ERROR "[KCCL] ${KCCL_LPU_LEGATO_BIN_DIR}/${_k}.bin not found")
            endif()
            list(APPEND _lpu_kernels "${_k}=${KCCL_LPU_LEGATO_BIN_DIR}/${_k}.bin")
        endforeach()
        hart_add_kernel_library(kccl_plugin_lpu SYMBOL kKcclLpuKernels
            SET CHIP ${KCCL_LPU_KERNEL_CHIP} KERNELS ${_lpu_kernels})
        target_compile_definitions(kccl_plugin_lpu PRIVATE KCCL_LPU_HAVE_KERNELS)
    endif()

    set_target_properties(kccl_plugin_lpu PROPERTIES
        OUTPUT_NAME   kccl_plugin_lpu
        PREFIX        "lib"
        INSTALL_RPATH "${CMAKE_INSTALL_PREFIX}/lib/kccl;${hart_PREFIX_DIR}"
    )
    install(TARGETS kccl_plugin_lpu
        LIBRARY DESTINATION lib/kccl
    )
    install(FILES src/plugins/lpu/kccl_plugin_lpu_ext.h
        DESTINATION include/kccl
    )
    if(NOT _lpu_backend)
        set(_lpu_backend "none; set HA_BACKEND at run time")
    endif()
    message(STATUS "[KCCL] LPU plugin: HART ${hart_PREFIX_DIR} (backends: ${hart_BACKENDS}, "
                   "default: ${_lpu_backend}), kernels: ${KCCL_LPU_LEGATO_BIN_DIR}")
endif()

# ─────────────────────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────────────────────
if(KCCL_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# ─────────────────────────────────────────────────────────────────────────────
# Examples
# ─────────────────────────────────────────────────────────────────────────────
if(KCCL_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()

# ─────────────────────────────────────────────────────────────────────────────
# Install rules
# ─────────────────────────────────────────────────────────────────────────────
install(TARGETS kccl kccl_plugin_cpu
    LIBRARY DESTINATION lib/kccl
    ARCHIVE DESTINATION lib/kccl
    RUNTIME DESTINATION bin
)
if(KCCL_BUILD_GPU_PLUGIN)
    install(TARGETS kccl_plugin_gpu
        LIBRARY DESTINATION lib/kccl
    )
endif()
install(DIRECTORY include/kccl
    DESTINATION include
    FILES_MATCHING PATTERN "*.h"
)

# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────
message(STATUS "")
message(STATUS "╔══════════════════════════════════════╗")
message(STATUS "║      KCCL Build Configuration        ║")
message(STATUS "╠══════════════════════════════════════╣")
message(STATUS "║  Version     : ${PROJECT_VERSION}")
message(STATUS "║  Build type  : ${CMAKE_BUILD_TYPE}")
message(STATUS "║  GPU plugin  : ${KCCL_BUILD_GPU_PLUGIN}")
message(STATUS "║  GPU IB xport: ${KCCL_BUILD_GPU_IB_PLUGIN}")
message(STATUS "║  NPU plugin  : ${KCCL_BUILD_NPU_PLUGIN}")
message(STATUS "║  DPU plugin  : ${KCCL_BUILD_DPU_PLUGIN}")
message(STATUS "║  LPU plugin  : ${KCCL_BUILD_LPU_PLUGIN}")
message(STATUS "║  CUDA found  : ${CUDAToolkit_FOUND}")
message(STATUS "║  MPI         : ${MPI_FOUND}")
message(STATUS "║  Tests       : ${KCCL_BUILD_TESTS}")
message(STATUS "║  Examples    : ${KCCL_BUILD_EXAMPLES}")
message(STATUS "╚══════════════════════════════════════╝")
message(STATUS "")
