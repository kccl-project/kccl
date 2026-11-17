cmake_minimum_required(VERSION 3.18)

# The tests check results with assert(); keep it active in Release builds,
# where CMake adds -DNDEBUG.
add_compile_options(-UNDEBUG)

# ─────────────────────────────────────────────────────────────────────────────
# Test: 8 primitives unit test (CPU plugin)
# ─────────────────────────────────────────────────────────────────────────────
add_executable(test_primitives test_primitives.c)
target_link_libraries(test_primitives PRIVATE kccl kccl_plugin_cpu)
target_include_directories(test_primitives PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME test_primitives COMMAND test_primitives)

# ─────────────────────────────────────────────────────────────────────────────
# Test: Collective operations (CPU plugin)
# ─────────────────────────────────────────────────────────────────────────────
add_executable(test_collectives test_collectives.c)
target_link_libraries(test_collectives PRIVATE kccl kccl_plugin_cpu)
target_include_directories(test_collectives PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME test_collectives COMMAND test_collectives)

# ─────────────────────────────────────────────────────────────────────────────
# Test: Plugin loading
# ─────────────────────────────────────────────────────────────────────────────
add_executable(test_plugin_load test_plugin_load.c)
target_link_libraries(test_plugin_load PRIVATE kccl ${CMAKE_DL_LIBS})
target_include_directories(test_plugin_load PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME test_plugin_load COMMAND test_plugin_load)

# ─────────────────────────────────────────────────────────────────────────────
# Test: Bandwidth benchmark (single node, CPU)
# ─────────────────────────────────────────────────────────────────────────────
add_executable(test_bandwidth test_bandwidth.c)
target_link_libraries(test_bandwidth PRIVATE kccl kccl_plugin_cpu)
target_include_directories(test_bandwidth PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME test_bandwidth COMMAND test_bandwidth)

# ─────────────────────────────────────────────────────────────────────────────
# Benchmark: primitive dispatch overhead (direct call vs. KCCL ops-> dispatch)
# Produces the CPU-plugin (intra-node) plugin-abstraction-overhead data.
# ─────────────────────────────────────────────────────────────────────────────
add_executable(bench_primitive_overhead bench_primitive_overhead.c)
target_link_libraries(bench_primitive_overhead PRIVATE kccl kccl_plugin_cpu Threads::Threads)
target_include_directories(bench_primitive_overhead PRIVATE ${CMAKE_SOURCE_DIR}/include)
# Reduced iteration counts under ctest; run the binary without arguments for
# a full measurement.
add_test(NAME bench_primitive_overhead COMMAND bench_primitive_overhead 50000 20000)
set_tests_properties(bench_primitive_overhead PROPERTIES TIMEOUT 120)

# ─────────────────────────────────────────────────────────────────────────────
# Test: Multi-rank L4 collective correctness (CPU, 2 pthread ranks)
# ─────────────────────────────────────────────────────────────────────────────
add_executable(test_allreduce_multirank test_allreduce_multirank.c)
target_link_libraries(test_allreduce_multirank PRIVATE kccl kccl_plugin_cpu Threads::Threads m)
target_include_directories(test_allreduce_multirank PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME test_allreduce_multirank COMMAND test_allreduce_multirank)
set_tests_properties(test_allreduce_multirank PROPERTIES TIMEOUT 60)

# ─────────────────────────────────────────────────────────────────────────────
# Test: AllReduce for 2-5 pthread ranks (CPU), including non-powers of two
# ─────────────────────────────────────────────────────────────────────────────
add_executable(test_allreduce_nranks test_allreduce_nranks.c)
target_link_libraries(test_allreduce_nranks PRIVATE kccl kccl_plugin_cpu Threads::Threads)
target_include_directories(test_allreduce_nranks PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME test_allreduce_nranks COMMAND test_allreduce_nranks)
set_tests_properties(test_allreduce_nranks PROPERTIES TIMEOUT 120)

# ─────────────────────────────────────────────────────────────────────────────
# Test: CPU puts split over the communicator's host threads (2 pthread ranks)
# ─────────────────────────────────────────────────────────────────────────────
add_executable(test_cpu_put_pool test_cpu_put_pool.c)
target_link_libraries(test_cpu_put_pool PRIVATE kccl kccl_plugin_cpu Threads::Threads)
target_include_directories(test_cpu_put_pool PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME test_cpu_put_pool COMMAND test_cpu_put_pool)
set_tests_properties(test_cpu_put_pool PROPERTIES TIMEOUT 120)
add_test(NAME test_cpu_put_pool_1thread COMMAND test_cpu_put_pool)
set_tests_properties(test_cpu_put_pool_1thread PROPERTIES TIMEOUT 120
                     ENVIRONMENT "KCCL_HOST_THREADS=0")

if(TARGET kccl_plugin_dpu)
    add_executable(test_allreduce_hier_dpu test_allreduce_hier_dpu.c)
    target_link_libraries(test_allreduce_hier_dpu PRIVATE kccl kccl_plugin_dpu Threads::Threads m)
    target_include_directories(test_allreduce_hier_dpu PRIVATE
        ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src/plugins/dpu)
    add_test(NAME test_allreduce_hier_dpu COMMAND test_allreduce_hier_dpu)
    set_tests_properties(test_allreduce_hier_dpu PROPERTIES TIMEOUT 120)
    add_test(NAME test_allreduce_hier_dpu_2shot COMMAND test_allreduce_hier_dpu)
    set_tests_properties(test_allreduce_hier_dpu_2shot PROPERTIES TIMEOUT 120
                         ENVIRONMENT "KCCL_HIER_PIPELINE=2;KCCL_HIER_ALGO=2shot")
    add_test(NAME test_allreduce_hier_dpu_pipelined COMMAND test_allreduce_hier_dpu)
    set_tests_properties(test_allreduce_hier_dpu_pipelined PROPERTIES TIMEOUT 120
                         ENVIRONMENT "KCCL_HIER_PIPELINE=2")
endif()

# ─────────────────────────────────────────────────────────────────────────────
# Test: Reduce for 2-5 pthread ranks (CPU), every rank as root
# ─────────────────────────────────────────────────────────────────────────────
add_executable(test_reduce_nranks test_reduce_nranks.c)
target_link_libraries(test_reduce_nranks PRIVATE kccl kccl_plugin_cpu Threads::Threads)
target_include_directories(test_reduce_nranks PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME test_reduce_nranks COMMAND test_reduce_nranks)
set_tests_properties(test_reduce_nranks PROPERTIES TIMEOUT 120)

# ─────────────────────────────────────────────────────────────────────────────
# Test: ReduceScatter for 2-5 pthread ranks (CPU), private, window, in place
# ─────────────────────────────────────────────────────────────────────────────
add_executable(test_reducescatter_nranks test_reducescatter_nranks.c)
target_link_libraries(test_reducescatter_nranks PRIVATE kccl kccl_plugin_cpu Threads::Threads)
target_include_directories(test_reducescatter_nranks PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME test_reducescatter_nranks COMMAND test_reducescatter_nranks)
set_tests_properties(test_reducescatter_nranks PROPERTIES TIMEOUT 120)

# ─────────────────────────────────────────────────────────────────────────────
# Test: kccl_plugin_ext_t v2 on a test-only interleaved plugin.  Variants: _ring
# (ring only), _twoshot (two-shot up to 1 MiB), _odd_anchor (inboxes off the
# granule).  Both knobs are always set so the environment cannot change a run.
# ─────────────────────────────────────────────────────────────────────────────
add_library(kccl_plugin_ilvtest SHARED kccl_plugin_ilvtest.c)
target_link_libraries(kccl_plugin_ilvtest PRIVATE kccl Threads::Threads)
target_include_directories(kccl_plugin_ilvtest PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_executable(test_device_layout test_device_layout.c)
target_link_libraries(test_device_layout PRIVATE kccl kccl_plugin_ilvtest Threads::Threads)
target_include_directories(test_device_layout PRIVATE ${CMAKE_SOURCE_DIR}/include)
foreach(_v "default;;" "ring;0;0" "twoshot;0;1048576" "odd_anchor;1000;0")
    list(GET _v 0 _name)
    list(GET _v 1 _os)
    list(GET _v 2 _ts)
    set(_test test_device_layout)
    if(NOT _name STREQUAL "default")
        set(_test test_device_layout_${_name})
    endif()
    add_test(NAME ${_test} COMMAND test_device_layout)
    set_tests_properties(${_test} PROPERTIES TIMEOUT 300
                         ENVIRONMENT "KCCL_ONESHOT_MAX=${_os};KCCL_TWOSHOT_MAX=${_ts}")
endforeach()

# ─────────────────────────────────────────────────────────────────────────────
# Test: the LPU plugin on HART host-mock.  Default: device contract (fp16/bf16
# SUM/PROD); _staged: host reduce, also fp32/int32/MAX/MIN; _ring: ring only.
# _staged and _ring shrink staging so copies split; every knob is set.
# ─────────────────────────────────────────────────────────────────────────────
if(TARGET kccl_plugin_lpu)
    add_executable(test_lpu_plugin test_lpu_plugin.c)
    target_link_libraries(test_lpu_plugin PRIVATE kccl kccl_plugin_lpu Threads::Threads)
    target_include_directories(test_lpu_plugin PRIVATE ${CMAKE_SOURCE_DIR}/include)
    if("host" IN_LIST hart_BACKENDS)
        set(_lpu_env "HA_BACKEND=host;HA_MOCK_DEVICE_COUNT=4;KCCL_LPU_P2P=;KCCL_LPU_MAX_ROWS=;KCCL_LPU_KERNEL_DIR=")
        add_test(NAME test_lpu_plugin
                 COMMAND test_lpu_plugin --reduce=host --contract=1 --min-devices=4)
        add_test(NAME test_lpu_plugin_staged
                 COMMAND test_lpu_plugin --reduce=staged --contract=0 --min-devices=4)
        add_test(NAME test_lpu_plugin_ring
                 COMMAND test_lpu_plugin --reduce=host --contract=1 --min-devices=4)
        set_tests_properties(test_lpu_plugin test_lpu_plugin_staged test_lpu_plugin_ring
                             PROPERTIES TIMEOUT 600 LABELS "lpu")
        set_tests_properties(test_lpu_plugin PROPERTIES ENVIRONMENT
            "${_lpu_env};KCCL_LPU_REDUCE=;KCCL_LPU_STAGE_BYTES=;KCCL_ONESHOT_MAX=;KCCL_TWOSHOT_MAX=")
        set_tests_properties(test_lpu_plugin_staged PROPERTIES ENVIRONMENT
            "${_lpu_env};KCCL_LPU_REDUCE=staged;KCCL_LPU_STAGE_BYTES=65536;KCCL_ONESHOT_MAX=;KCCL_TWOSHOT_MAX=")
        set_tests_properties(test_lpu_plugin_ring PROPERTIES ENVIRONMENT
            "${_lpu_env};KCCL_LPU_REDUCE=;KCCL_LPU_STAGE_BYTES=131072;KCCL_ONESHOT_MAX=0;KCCL_TWOSHOT_MAX=0")
    endif()
endif()

# ─────────────────────────────────────────────────────────────────────────────
# Test: kccl_mem_* API (CPU)
# ─────────────────────────────────────────────────────────────────────────────
add_executable(test_mem_api test_mem_api.c)
target_link_libraries(test_mem_api PRIVATE kccl kccl_plugin_cpu)
target_include_directories(test_mem_api PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME test_mem_api COMMAND test_mem_api)
set_tests_properties(test_mem_api PROPERTIES TIMEOUT 60)

# ─────────────────────────────────────────────────────────────────────────────
# Test: AllToAll for 2-5 pthread ranks (CPU), after a reduce and back to back
# ─────────────────────────────────────────────────────────────────────────────
add_executable(test_alltoall_nranks test_alltoall_nranks.c)
target_link_libraries(test_alltoall_nranks PRIVATE kccl kccl_plugin_cpu Threads::Threads)
target_include_directories(test_alltoall_nranks PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME test_alltoall_nranks COMMAND test_alltoall_nranks)
set_tests_properties(test_alltoall_nranks PROPERTIES TIMEOUT 120)

# Traced AllToAll (CPU): signals not posted, so never paced
add_library(kccl_trace_plugin SHARED kccl_trace_plugin.c)
target_include_directories(kccl_trace_plugin PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(kccl_trace_plugin PRIVATE ${CMAKE_DL_LIBS})
add_executable(test_alltoall_trace test_alltoall_trace.c)
target_link_libraries(test_alltoall_trace PRIVATE
    kccl kccl_plugin_cpu kccl_trace_plugin Threads::Threads)
target_include_directories(test_alltoall_trace PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME test_alltoall_trace COMMAND test_alltoall_trace)
set_tests_properties(test_alltoall_trace PROPERTIES TIMEOUT 120)

# Traced AllToAll on the DPU plugin's CPU fallback: posted signals, paced
if(TARGET kccl_plugin_dpu)
    add_executable(test_alltoall_dpu test_alltoall_trace.c)
    target_compile_definitions(test_alltoall_dpu PRIVATE TRACE_DPU)
    target_link_libraries(test_alltoall_dpu PRIVATE
        kccl kccl_plugin_dpu kccl_trace_plugin Threads::Threads)
    target_include_directories(test_alltoall_dpu PRIVATE
        ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src/plugins/dpu)
    add_test(NAME test_alltoall_dpu COMMAND test_alltoall_dpu)
    set_tests_properties(test_alltoall_dpu PROPERTIES TIMEOUT 120)
    add_test(NAME test_alltoall_dpu_min64k COMMAND test_alltoall_dpu)
    set_tests_properties(test_alltoall_dpu_min64k PROPERTIES TIMEOUT 120
                         ENVIRONMENT "KCCL_ALLTOALL_PAIRWISE_MIN=65536")
    add_test(NAME test_alltoall_dpu_nopace COMMAND test_alltoall_dpu)
    set_tests_properties(test_alltoall_dpu_nopace PROPERTIES TIMEOUT 120
                         ENVIRONMENT "KCCL_ALLTOALL_PAIRWISE_MIN=0")
endif()

# ─────────────────────────────────────────────────────────────────────────────
# Test: KCCL_REDUCE_AVG for 2-5 pthread ranks (CPU)
# ─────────────────────────────────────────────────────────────────────────────
add_executable(test_avg_nranks test_avg_nranks.c)
target_link_libraries(test_avg_nranks PRIVATE kccl kccl_plugin_cpu Threads::Threads m)
target_include_directories(test_avg_nranks PRIVATE ${CMAKE_SOURCE_DIR}/include)
add_test(NAME test_avg_nranks COMMAND test_avg_nranks)
set_tests_properties(test_avg_nranks PROPERTIES TIMEOUT 120)

# ─────────────────────────────────────────────────────────────────────────────
# Benchmark: INTER-NODE primitive dispatch overhead (raw ibverbs vs. ops->*)
# Produces the IB HDR / inter-node plugin-abstraction-overhead data.
# Requires the IB RDMA plugin (libibverbs + CUDA) and MPI. Run with 2 ranks
# across two IB-connected nodes, e.g. via scripts/bench_primitive_overhead_ib.sh.
# ─────────────────────────────────────────────────────────────────────────────
if(KCCL_BUILD_GPU_IB_PLUGIN AND CUDAToolkit_FOUND AND MPI_FOUND)
    add_executable(bench_primitive_overhead_ib bench_primitive_overhead_ib.cu)
    set_target_properties(bench_primitive_overhead_ib PROPERTIES
        CUDA_ARCHITECTURES "80-real;86-real"
    )
    target_include_directories(bench_primitive_overhead_ib PRIVATE
        ${CMAKE_SOURCE_DIR}/include
        ${CMAKE_SOURCE_DIR}/src/plugins/gpu_ib
        ${IBVERBS_INCLUDE}
    )
    target_link_libraries(bench_primitive_overhead_ib PRIVATE
        kccl
        kccl_plugin_gpu_ib
        CUDA::cudart
        MPI::MPI_C
        ${IBVERBS_LIB}
        Threads::Threads
    )
    message(STATUS "[KCCL] Building inter-node overhead benchmark: bench_primitive_overhead_ib")
endif()

# GPU tests (only if CUDA available)
if(CUDAToolkit_FOUND AND KCCL_BUILD_GPU_PLUGIN)
    add_executable(test_gpu_primitives test_gpu_primitives.cu)
    set_target_properties(test_gpu_primitives PROPERTIES
        CUDA_ARCHITECTURES "80-real;86-real"
    )
    target_link_libraries(test_gpu_primitives PRIVATE kccl kccl_plugin_gpu
        CUDA::cudart)
    target_include_directories(test_gpu_primitives PRIVATE
        ${CMAKE_SOURCE_DIR}/include)
    add_test(NAME test_gpu_primitives COMMAND test_gpu_primitives)
endif()

# ─────────────────────────────────────────────────────────────────────────────
# Test: GPU P2P bandwidth (test_gpu_p2p.cu)
# ─────────────────────────────────────────────────────────────────────────────
if(CUDAToolkit_FOUND)
    add_executable(test_gpu_p2p test_gpu_p2p.cu)
    set_target_properties(test_gpu_p2p PROPERTIES
        CUDA_ARCHITECTURES "80-real;86-real"
    )
    target_include_directories(test_gpu_p2p PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_link_libraries(test_gpu_p2p PRIVATE
        kccl
        CUDA::cudart
    )
    add_test(NAME test_gpu_p2p COMMAND test_gpu_p2p)
    set_tests_properties(test_gpu_p2p PROPERTIES
        LABELS "gpu"
        TIMEOUT 120
    )
endif()
