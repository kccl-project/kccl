cmake_minimum_required(VERSION 3.18)

# ─────────────────────────────────────────────────────────────────────────────
# hello_kccl  (single-rank demo)
# ─────────────────────────────────────────────────────────────────────────────
add_executable(hello_kccl hello_kccl.c)
target_link_libraries(hello_kccl PRIVATE kccl kccl_plugin_cpu)
target_include_directories(hello_kccl PRIVATE ${CMAKE_SOURCE_DIR}/include)

# ─────────────────────────────────────────────────────────────────────────────
# allreduce_example  (CPU AllReduce example, example.md section 3-2)
# ─────────────────────────────────────────────────────────────────────────────
add_executable(allreduce_example allreduce_example.c)
target_link_libraries(allreduce_example PRIVATE kccl kccl_plugin_cpu Threads::Threads)
target_include_directories(allreduce_example PRIVATE ${CMAKE_SOURCE_DIR}/include)

# ─────────────────────────────────────────────────────────────────────────────
# kccl_all_collectives  (CPU all-collectives example, example.md section 3-9)
# ─────────────────────────────────────────────────────────────────────────────
add_executable(kccl_all_collectives kccl_all_collectives.c)
target_link_libraries(kccl_all_collectives PRIVATE kccl kccl_plugin_cpu Threads::Threads)
target_include_directories(kccl_all_collectives PRIVATE ${CMAKE_SOURCE_DIR}/include)

# ─────────────────────────────────────────────────────────────────────────────
# allreduce_bench  (single-node multi-threaded CPU)
# ─────────────────────────────────────────────────────────────────────────────
add_executable(allreduce_bench allreduce_bench.c)
target_link_libraries(allreduce_bench PRIVATE kccl kccl_plugin_cpu Threads::Threads m)
target_include_directories(allreduce_bench PRIVATE ${CMAKE_SOURCE_DIR}/include)

# ─────────────────────────────────────────────────────────────────────────────
# allreduce_mpi  (MPI 2-node Ring AllReduce, IB RDMA)
# ─────────────────────────────────────────────────────────────────────────────
if(MPI_FOUND)
    add_executable(allreduce_mpi allreduce_mpi.c)
    target_include_directories(allreduce_mpi PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_link_libraries(allreduce_mpi PRIVATE
        kccl
        kccl_plugin_cpu
        MPI::MPI_C
        m
    )
    message(STATUS "[KCCL] Building MPI example: allreduce_mpi")
endif()

# ─────────────────────────────────────────────────────────────────────────────
# allreduce_gpu  (CUDA 2-GPU intra-node NVLink)
# ─────────────────────────────────────────────────────────────────────────────
if(CUDAToolkit_FOUND)
    # ─────────────────────────────────────────────────────────────────────────
    # allreduce_example_gpu  (GPU AllReduce example, GPU version of example.md section 3-2)
    # ─────────────────────────────────────────────────────────────────────────
    add_executable(allreduce_example_gpu allreduce_example_gpu.cu)
    set_target_properties(allreduce_example_gpu PROPERTIES
        CUDA_ARCHITECTURES "80-real;86-real"
    )
    target_include_directories(allreduce_example_gpu PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_link_libraries(allreduce_example_gpu PRIVATE
        kccl
        kccl_plugin_gpu
        CUDA::cudart
        Threads::Threads
    )
    message(STATUS "[KCCL] Building CUDA example: allreduce_example_gpu")

    # ─────────────────────────────────────────────────────────────────────────
    # kccl_all_collectives_gpu  (GPU all-collectives example, GPU version of example.md section 3-9)
    # ─────────────────────────────────────────────────────────────────────────
    add_executable(kccl_all_collectives_gpu kccl_all_collectives_gpu.cu)
    set_target_properties(kccl_all_collectives_gpu PROPERTIES
        CUDA_ARCHITECTURES "80-real;86-real"
    )
    target_include_directories(kccl_all_collectives_gpu PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_link_libraries(kccl_all_collectives_gpu PRIVATE
        kccl
        kccl_plugin_gpu
        CUDA::cudart
        Threads::Threads
    )
    message(STATUS "[KCCL] Building CUDA example: kccl_all_collectives_gpu")
endif()

if(CUDAToolkit_FOUND)
    add_executable(allreduce_gpu allreduce_gpu.cu)
    set_target_properties(allreduce_gpu PROPERTIES
        CUDA_ARCHITECTURES "80-real;86-real"
    )
    target_include_directories(allreduce_gpu PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_link_libraries(allreduce_gpu PRIVATE
        kccl
        kccl_plugin_gpu
        CUDA::cudart
        Threads::Threads
    )
    message(STATUS "[KCCL] Building CUDA example: allreduce_gpu")
endif()

# ─────────────────────────────────────────────────────────────────────────────
# allreduce_gpu_api  (kccl_allreduce() API benchmark — apples-to-apples vs NCCL)
# ─────────────────────────────────────────────────────────────────────────────
if(CUDAToolkit_FOUND)
    add_executable(allreduce_gpu_api allreduce_gpu_api.cu)
    set_target_properties(allreduce_gpu_api PROPERTIES
        CUDA_ARCHITECTURES "80-real;86-real"
    )
    target_include_directories(allreduce_gpu_api PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_link_libraries(allreduce_gpu_api PRIVATE
        kccl
        kccl_plugin_gpu
        CUDA::cudart
        Threads::Threads
        m
    )
    message(STATUS "[KCCL] Building CUDA example: allreduce_gpu_api")
endif()

# ─────────────────────────────────────────────────────────────────────────────
# allreduce_topo_intra  (topology-aware hierarchical AllReduce, intra-node)
# ─────────────────────────────────────────────────────────────────────────────
if(CUDAToolkit_FOUND)
    add_executable(allreduce_topo_intra allreduce_topo_intra.cu)
    set_target_properties(allreduce_topo_intra PROPERTIES
        CUDA_ARCHITECTURES "80-real;86-real"
    )
    target_include_directories(allreduce_topo_intra PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_link_libraries(allreduce_topo_intra PRIVATE
        kccl
        kccl_plugin_gpu
        CUDA::cudart
        Threads::Threads
        m
    )
    message(STATUS "[KCCL] Building CUDA example: allreduce_topo_intra")
endif()

# ─────────────────────────────────────────────────────────────────────────────
# allreduce_fp16_test  (FLOAT16 / BFLOAT16 AllReduce accuracy check)
# ─────────────────────────────────────────────────────────────────────────────
if(CUDAToolkit_FOUND)
    add_executable(allreduce_fp16_test allreduce_fp16_test.cu)
    set_target_properties(allreduce_fp16_test PROPERTIES
        CUDA_ARCHITECTURES "80-real;86-real"
    )
    target_include_directories(allreduce_fp16_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_link_libraries(allreduce_fp16_test PRIVATE
        kccl
        kccl_plugin_gpu
        CUDA::cudart
        Threads::Threads
        m
    )
    message(STATUS "[KCCL] Building CUDA example: allreduce_fp16_test")
endif()

# ─────────────────────────────────────────────────────────────────────────────
# allreduce_gpu_mpi  (MPI 2-node GPU AllReduce, IB RDMA + CPU staging)
# ─────────────────────────────────────────────────────────────────────────────
if(CUDAToolkit_FOUND AND MPI_FOUND)
    add_executable(allreduce_gpu_mpi allreduce_gpu_mpi.cu)
    set_target_properties(allreduce_gpu_mpi PROPERTIES
        CUDA_ARCHITECTURES "80-real;86-real"
    )
    target_include_directories(allreduce_gpu_mpi PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_link_libraries(allreduce_gpu_mpi PRIVATE
        kccl
        CUDA::cudart
        MPI::MPI_C
        m
    )
    message(STATUS "[KCCL] Building CUDA+MPI example: allreduce_gpu_mpi")
endif()

# ─────────────────────────────────────────────────────────────────────────────
# allreduce_cpu_shm  (CPU plugin's own POSIX-shm transport vs OpenMPI)
# MPI is used only for bootstrap/barriers; the collective itself runs entirely
# through cpu_put / cpu_signal / cpu_wait / cpu_reduce.
# ─────────────────────────────────────────────────────────────────────────────
if(MPI_FOUND)
    add_executable(allreduce_cpu_shm allreduce_cpu_shm.c)
    target_include_directories(allreduce_cpu_shm PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_link_libraries(allreduce_cpu_shm PRIVATE
        kccl
        MPI::MPI_C
        Threads::Threads
        rt
        m
    )
    message(STATUS "[KCCL] Building CPU-shm example: allreduce_cpu_shm")
endif()

# ─────────────────────────────────────────────────────────────────────────────
# dpu_collectives_mpi  (K-DPU plugin collectives across processes and hosts)
# MPI only launches the ranks and carries the bootstrap allgather.
# ─────────────────────────────────────────────────────────────────────────────
if(MPI_FOUND AND TARGET kccl_plugin_dpu)
    add_executable(dpu_collectives_mpi dpu_collectives_mpi.c)
    target_include_directories(dpu_collectives_mpi PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_link_libraries(dpu_collectives_mpi PRIVATE
        kccl_plugin_dpu
        kccl
        MPI::MPI_C
    )

    # CPU plugin inside a host, DPU plugin across hosts
    add_executable(allreduce_hier_cpu_dpu allreduce_hier_cpu_dpu.c)
    target_include_directories(allreduce_hier_cpu_dpu PRIVATE ${CMAKE_SOURCE_DIR}/include)
    target_link_libraries(allreduce_hier_cpu_dpu PRIVATE
        kccl_plugin_dpu
        kccl
        MPI::MPI_C
        rt
    )
    # Loaded at run time, not linked: both plugins export kccl_plugin_register.
    add_dependencies(allreduce_hier_cpu_dpu kccl_plugin_cpu)
endif()

# ─────────────────────────────────────────────────────────────────────────────
# allreduce_hier  (KCCL Hierarchical AllReduce: NVLink + IB RDMA)
# Combined hierarchical AllReduce: intra RS (GPU) → inter AR (IB) → intra AG (GPU)
# ─────────────────────────────────────────────────────────────────────────────
if(CUDAToolkit_FOUND AND MPI_FOUND AND KCCL_BUILD_GPU_IB_PLUGIN)
    find_library(IBVERBS_LIB2 ibverbs
        HINTS /usr/lib/x86_64-linux-gnu /usr/lib /usr/local/lib)
    find_path(IBVERBS_INCLUDE2 infiniband/verbs.h
        HINTS /usr/include /usr/local/include)

    if(IBVERBS_LIB2)
        add_executable(allreduce_hier allreduce_hier.cu)
        set_target_properties(allreduce_hier PROPERTIES
            CUDA_ARCHITECTURES "80-real;86-real"
        )
        target_include_directories(allreduce_hier PRIVATE
            ${CMAKE_SOURCE_DIR}/include
            ${CMAKE_SOURCE_DIR}/src/plugins/gpu_ib
            ${IBVERBS_INCLUDE2}
        )
        target_link_libraries(allreduce_hier PRIVATE
            kccl
            kccl_plugin_gpu_ib
            kccl_plugin_gpu
            CUDA::cudart
            MPI::MPI_C
            ${IBVERBS_LIB2}
            m
        )
        message(STATUS "[KCCL] Building Hierarchical AllReduce: allreduce_hier")

        # ── allreduce_topo_inter ──────────────────────────────────────────
        # 3-level: NVLink clique (IPC) → cross-clique (IPC) → inter-node (IB)
        add_executable(allreduce_topo_inter allreduce_topo_inter.cu)
        set_target_properties(allreduce_topo_inter PROPERTIES
            CUDA_ARCHITECTURES "80-real;86-real"
        )
        target_include_directories(allreduce_topo_inter PRIVATE
            ${CMAKE_SOURCE_DIR}/include
            ${CMAKE_SOURCE_DIR}/src/plugins/gpu_ib
            ${IBVERBS_INCLUDE2}
        )
        target_link_libraries(allreduce_topo_inter PRIVATE
            kccl
            kccl_plugin_gpu_ib
            kccl_plugin_gpu
            CUDA::cudart
            MPI::MPI_C
            ${IBVERBS_LIB2}
            m
        )
        message(STATUS "[KCCL] Building 3-level hierarchical AllReduce: allreduce_topo_inter")
    endif()
endif()

# ─────────────────────────────────────────────────────────────────────────────
# allreduce_ib_rdma  (direct ibverbs + GPUDirect RDMA; MPI is used only for QP exchange)
# Implements the KCCL architecture L1 "GPU DirectRDMA" path
# Prerequisite: sudo apt install -y libibverbs-dev
# ─────────────────────────────────────────────────────────────────────────────
if(CUDAToolkit_FOUND AND MPI_FOUND)
    find_library(IBVERBS_LIB ibverbs
        HINTS /usr/lib/x86_64-linux-gnu /usr/lib /usr/local/lib)
    find_path(IBVERBS_INCLUDE infiniband/verbs.h
        HINTS /usr/include /usr/local/include)

    if(IBVERBS_LIB AND IBVERBS_INCLUDE)
        add_executable(allreduce_ib_rdma allreduce_ib_rdma.cu)
        set_target_properties(allreduce_ib_rdma PROPERTIES
            CUDA_ARCHITECTURES "80-real;86-real"
        )
        target_include_directories(allreduce_ib_rdma PRIVATE
            ${CMAKE_SOURCE_DIR}/include
            ${IBVERBS_INCLUDE}
        )
        target_link_libraries(allreduce_ib_rdma PRIVATE
            CUDA::cudart
            MPI::MPI_C
            ${IBVERBS_LIB}
            m
        )
        message(STATUS "[KCCL] Building ibverbs+GPUDirect RDMA: allreduce_ib_rdma")
        message(STATUS "       ibverbs: ${IBVERBS_LIB}")
    else()
        message(WARNING "[KCCL] libibverbs-dev not installed — skipping allreduce_ib_rdma")
        message(WARNING "       Install with: sudo apt install -y libibverbs-dev")
    endif()
endif()

# ─────────────────────────────────────────────────────────────────────────────
# allreduce_ib_nranks  (N-rank Ring AllReduce, ibverbs + GPUDirect RDMA)
# Generalizes the N=2-only allreduce_ib_rdma to arbitrary N (2≤N≤8)
# Used for multi-node scaling measurements
# ─────────────────────────────────────────────────────────────────────────────
if(CUDAToolkit_FOUND AND MPI_FOUND)
    if(IBVERBS_LIB AND IBVERBS_INCLUDE)
        add_executable(allreduce_ib_nranks allreduce_ib_nranks.cu)
        set_target_properties(allreduce_ib_nranks PROPERTIES
            CUDA_ARCHITECTURES "80-real;86-real"
        )
        target_include_directories(allreduce_ib_nranks PRIVATE
            ${CMAKE_SOURCE_DIR}/include
            ${IBVERBS_INCLUDE}
        )
        target_link_libraries(allreduce_ib_nranks PRIVATE
            CUDA::cudart
            MPI::MPI_C
            ${IBVERBS_LIB}
            m
        )
        message(STATUS "[KCCL] Building N-rank ibverbs+GPUDirect RDMA: allreduce_ib_nranks")
    else()
        # IBVERBS_LIB/INCLUDE are looked up in the allreduce_ib_rdma block above;
        # search again in case that block was not entered
        find_library(_IB_LIB2 ibverbs HINTS /usr/lib/x86_64-linux-gnu /usr/lib)
        if(_IB_LIB2)
            add_executable(allreduce_ib_nranks allreduce_ib_nranks.cu)
            set_target_properties(allreduce_ib_nranks PROPERTIES CUDA_ARCHITECTURES "80-real;86-real")
            target_link_libraries(allreduce_ib_nranks PRIVATE CUDA::cudart MPI::MPI_C ${_IB_LIB2} m)
            message(STATUS "[KCCL] Building N-rank ibverbs+GPUDirect RDMA: allreduce_ib_nranks")
        else()
            message(WARNING "[KCCL] libibverbs-dev not installed — skipping allreduce_ib_nranks")
        endif()
    endif()
endif()
