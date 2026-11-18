# KCCL 사용 매뉴얼 — C / Python 예제

> **Korean Collective Communication Library (KCCL)**  
> 버전: 1.0.0 · 개발: 한국전자통신연구원 (ETRI)

---

## 목차

- [KCCL 사용 매뉴얼 — C / Python 예제](#kccl-사용-매뉴얼--c--python-예제)
  - [목차](#목차)
  - [1. 집합통신 사용 가능 여부 확인](#1-집합통신-사용-가능-여부-확인)
    - [현재 구현 완료 상태](#현재-구현-완료-상태)
    - [알려진 제약 사항](#알려진-제약-사항)
  - [2. 빌드 및 설치](#2-빌드-및-설치)
    - [의존성](#의존성)
    - [빌드](#빌드)
    - [설치](#설치)
    - [빌드 결과물](#빌드-결과물)
    - [빠른 동작 확인](#빠른-동작-확인)
  - [3. C 언어 사용 매뉴얼](#3-c-언어-사용-매뉴얼)
    - [C API 개요](#c-api-개요)
    - [3-1. 기본 프로그램 구조](#3-1-기본-프로그램-구조)
    - [3-2. AllReduce](#3-2-allreduce)
      - [CPU 플러그인 버전 — `allreduce_example.c`](#cpu-플러그인-버전--allreduce_examplec)
      - [GPU 플러그인 버전 — `allreduce_example_gpu.cu`](#gpu-플러그인-버전--allreduce_example_gpucu)
    - [3-3. AllGather](#3-3-allgather)
    - [3-4. ReduceScatter](#3-4-reducescatter)
    - [3-5. Broadcast](#3-5-broadcast)
    - [3-6. Reduce](#3-6-reduce)
    - [3-7. AllToAll](#3-7-alltoall)
    - [3-8. Barrier](#3-8-barrier)
    - [3-9. 멀티랭크 종합 예제 (pthreads)](#3-9-멀티랭크-종합-예제-pthreads)
      - [CPU 플러그인 버전 — `kccl_all_collectives.c`](#cpu-플러그인-버전--kccl_all_collectivesc)
      - [GPU 플러그인 버전 — `kccl_all_collectives_gpu.cu`](#gpu-플러그인-버전--kccl_all_collectives_gpucu)
    - [3-10. MPI 다중 노드 예제](#3-10-mpi-다중-노드-예제)
  - [4. Python 사용 매뉴얼](#4-python-사용-매뉴얼)
    - [Python API 개요](#python-api-개요)
    - [4-1. 기본 사용 패턴](#4-1-기본-사용-패턴)
    - [4-2. AllReduce](#4-2-allreduce)
      - [CPU 플러그인 버전 — `allreduce_example.py`](#cpu-플러그인-버전--allreduce_examplepy)
      - [GPU 플러그인 버전 — `allreduce_example_gpu.py`](#gpu-플러그인-버전--allreduce_example_gpupy)
    - [4-3. AllGather](#4-3-allgather)
    - [4-4. ReduceScatter](#4-4-reducescatter)
    - [4-5. Broadcast](#4-5-broadcast)
    - [4-6. Barrier](#4-6-barrier)
    - [4-7. 종합 예제 (2 ranks, numpy)](#4-7-종합-예제-2-ranks-numpy)
      - [CPU 플러그인 버전 — `kccl_all_collectives.py`](#cpu-플러그인-버전--kccl_all_collectivespy)
      - [GPU 플러그인 버전 — `kccl_all_collectives_gpu.py`](#gpu-플러그인-버전--kccl_all_collectives_gpupy)
    - [4-8. PyTorch 통합](#4-8-pytorch-통합)
  - [5. API 참조](#5-api-참조)
    - [C API 요약](#c-api-요약)
    - [Python API 요약](#python-api-요약)
  - [6. 에러 코드](#6-에러-코드)
  - [7. 지원 데이터 타입 및 리덕션 연산](#7-지원-데이터-타입-및-리덕션-연산)
    - [데이터 타입](#데이터-타입)
    - [리덕션 연산](#리덕션-연산)

---

## 1. 집합통신 사용 가능 여부 확인

### 현재 구현 완료 상태

| 집합통신 | 알고리즘 | C API | Python API | GPU 지원 | 상태 |
|---------|---------|-------|------------|---------|------|
| **AllReduce** | Ring (≥128KB) / Recursive H-D (<128KB) | `kccl_allreduce()` | `comm.allreduce()` | ✅ | **사용 가능** |
| **AllGather** | Ring | `kccl_allgather()` | `comm.allgather()` | ✅ | **사용 가능** |
| **ReduceScatter** | Ring | `kccl_reducescatter()` | `comm.reducescatter()` | ✅ | **사용 가능** |
| **Broadcast** | Binary-tree | `kccl_broadcast()` | `comm.broadcast()` | ✅ | **사용 가능** |
| **Reduce** | Binary-tree | `kccl_reduce()` | — | ✅ | **사용 가능** (Python 래퍼 미제공) |
| **AllToAll** | Pairwise exchange | `kccl_alltoall()` | — | ✅ | **사용 가능** (Python 래퍼 미제공) |
| **Barrier** | Recursive-doubling | `kccl_barrier()` | `comm.barrier()` | ✅ | **사용 가능** |

### 알려진 제약 사항

| 제약 | 영향 범위 | 비고 |
|------|-----------|------|
| Python에서 `kccl_reduce`, `kccl_alltoall` 미래퍼 | Python 사용자 | C API로는 사용 가능 |
| GPU 플러그인: FLOAT16 커널 미지원 | GPU + float16 | float32 사용 권장 |
| `kccl_plugin_list()` 스텁 (미구현) | 플러그인 목록 조회 | 직접 경로 지정으로 우회 |
| 인터노드 GPU AllReduce (현재 CPU staging) | 2-node GPU 통신 | IB RDMA 직접 경로 개발 중 |

---

## 2. 빌드 및 설치

### 의존성

| 항목 | 버전 | 필수 여부 |
|------|------|----------|
| GCC / G++ | ≥ 9.0 | 필수 |
| CMake | ≥ 3.18 | 필수 |
| CUDA Toolkit | ≥ 12.0 | GPU 플러그인 사용 시 |
| OpenMPI | ≥ 4.0 | 다중 노드 예제 실행 시 |
| Python | ≥ 3.8 | Python 바인딩 사용 시 |
| numpy | ≥ 1.20 | Python 바인딩 사용 시 |
| PyTorch | ≥ 2.0 | PyTorch 통합 사용 시 |

### 빌드

```bash
cd ~/kccl
mkdir build && cd build

# CPU 플러그인만 (기본)
cmake .. -DCMAKE_BUILD_TYPE=Release -DKCCL_BUILD_TESTS=ON -DKCCL_BUILD_EXAMPLES=ON
make -j$(nproc)

# GPU 플러그인 포함
cmake .. -DCMAKE_BUILD_TYPE=Release \
         -DKCCL_BUILD_GPU_PLUGIN=ON \
         -DKCCL_BUILD_TESTS=ON \
         -DKCCL_BUILD_EXAMPLES=ON
make -j$(nproc)
```

### 설치

```bash
# 시스템 경로에 설치
sudo cmake --install . --prefix /usr/local

# 사용자 로컬 경로에 설치
cmake --install . --prefix $HOME/.local
```

### 빌드 결과물

```
build/
├── libkccl.so                    # L3 프레임워크 라이브러리
├── libkccl_plugin_cpu.so         # CPU 플러그인
├── libkccl_plugin_gpu.so         # GPU 플러그인 (CUDA 빌드 시)
├── tests/
│   ├── test_primitives           # 8 Primitive 테스트
│   ├── test_collectives          # 집합통신 테스트
│   └── test_allreduce_multirank  # 멀티랭크 테스트
└── examples/
    ├── hello_kccl                # Hello World
    ├── allreduce_bench           # AllReduce 벤치마크
    └── allreduce_mpi             # MPI 다중 노드 예제
```

### 빠른 동작 확인

```bash
# Hello World 실행
./examples/hello_kccl

# 단위 테스트 전체 실행
ctest --output-on-failure
```

---

## 3. C 언어 사용 매뉴얼

### C API 개요

KCCL C API는 3단계 절차로 사용한다.

```
1. 초기화:  kccl_init() → kccl_plugin_load() → kccl_comm_create()
2. 부트스트랩: 각 rank의 recvbuf 주소와 세마포어를 서로 교환 (환경에 따라 방식 선택)
3. 집합통신: kccl_allreduce() / kccl_allgather() / ... 호출
4. 정리:    kccl_comm_destroy() → kccl_finalize()
```

**헤더 포함 및 링크**

```c
#include <kccl/kccl.h>
#include <kccl/kccl_primitives.h>   // 플러그인 직접 접근 시
```

```bash
# 컴파일 예시
gcc -o myapp myapp.c \
    -I/usr/local/include \
    -L/usr/local/lib/kccl \
    -lkccl -ldl -lpthread

# LD_LIBRARY_PATH 설정 (시스템 경로 미설치 시)
export LD_LIBRARY_PATH=~/kccl/build:$LD_LIBRARY_PATH
```

---

### 3-1. 기본 프로그램 구조

멀티랭크 집합통신의 공통 골격이다. 각 rank는 별도 스레드(또는 프로세스)로 실행된다.

```c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include "kccl/kccl.h"

#define NRANKS 4
#define N      1024

/* 인트라프로세스 부트스트랩용 공유 상태 */
static void*    g_recvbuf_ptrs[NRANKS];
static size_t   g_recvbuf_sizes[NRANKS];
static void*    g_sem_ptrs[NRANKS];
static pthread_barrier_t g_barrier;
static pthread_mutex_t   g_lock = PTHREAD_MUTEX_INITIALIZER;

typedef struct {
    int   rank;
    int   nranks;
} rank_arg_t;

static void* rank_main(void* arg)
{
    rank_arg_t* ra     = (rank_arg_t*)arg;
    int rank           = ra->rank;
    int nranks         = ra->nranks;

    /* 1. 플러그인 로드 */
    kccl_plugin_ops_t* ops = NULL;
    kccl_plugin_load("libkccl_plugin_cpu.so", &ops);

    /* 2. 설정 및 통신자 생성 */
    kccl_config_t cfg = {
        .device_type     = KCCL_DEVICE_CPU,
        .device_id       = 0,
        .max_buffer_size = 64 * 1024 * 1024,
    };
    kccl_init(&cfg);

    kccl_comm_t comm = NULL;
    kccl_comm_create(&comm, nranks, rank, ops, &cfg);

    /* 3. recvbuf 할당 (이 포인터를 부트스트랩으로 모든 rank에 공유) */
    float* recvbuf = (float*)malloc(N * sizeof(float));
    for (int i = 0; i < N; i++) recvbuf[i] = (float)(rank + 1);

    /* 4. 부트스트랩: 자신의 버퍼와 세마포어 공개 */
    kccl_semaphore_t own_sem = NULL;
    kccl_comm_get_own_sem(comm, &own_sem);

    pthread_mutex_lock(&g_lock);
    g_recvbuf_ptrs[rank]  = recvbuf;
    g_recvbuf_sizes[rank] = N * sizeof(float);
    g_sem_ptrs[rank]      = (void*)(uintptr_t)own_sem;
    pthread_mutex_unlock(&g_lock);

    pthread_barrier_wait(&g_barrier);  /* 모든 rank 공개 완료 대기 */

    /* 5. peer 정보 등록 */
    for (int peer = 0; peer < nranks; peer++) {
        if (peer == rank) continue;
        kccl_comm_register_peer_buf(comm, peer,
            g_recvbuf_ptrs[peer], g_recvbuf_sizes[peer]);
        kccl_comm_set_peer_sem(comm, peer,
            (kccl_semaphore_t)(uintptr_t)g_sem_ptrs[peer]);
    }

    pthread_barrier_wait(&g_barrier);  /* 등록 완료 펜스 */

    /* 6. 집합통신 호출 (각 예제에서 이 위치에 삽입) */
    /* ... */

    /* 7. 정리 */
    free(recvbuf);
    kccl_comm_destroy(comm);
    kccl_finalize();
    return NULL;
}

int main(void)
{
    pthread_barrier_init(&g_barrier, NULL, NRANKS);

    pthread_t threads[NRANKS];
    rank_arg_t args[NRANKS];
    for (int r = 0; r < NRANKS; r++) {
        args[r].rank   = r;
        args[r].nranks = NRANKS;
        pthread_create(&threads[r], NULL, rank_main, &args[r]);
    }
    for (int r = 0; r < NRANKS; r++)
        pthread_join(threads[r], NULL);

    pthread_barrier_destroy(&g_barrier);
    return 0;
}
```

---

### 3-2. AllReduce

모든 rank의 데이터를 리덕션(합산, 최댓값 등)하여 모든 rank가 동일한 결과를 얻는다.

**함수 시그니처**

```c
kccl_result_t kccl_allreduce(
    const void*    sendbuf,   // 입력 버퍼
    void*          recvbuf,   // 출력 버퍼 (sendbuf == recvbuf 가능, in-place)
    size_t         count,     // 원소 개수
    kccl_dtype_t   dtype,     // 데이터 타입 (KCCL_DTYPE_FLOAT32 등)
    kccl_reduce_op_t op,      // 리덕션 연산 (KCCL_REDUCE_SUM 등)
    kccl_comm_t    comm,      // 통신자
    kccl_stream_t  stream     // 스트림 (NULL = 동기 모드)
);
```

**예제: 4 ranks, float32 SUM AllReduce**

```c
/* 부트스트랩 완료 후 각 rank 스레드에서 실행 */

#define N 1024

/* 각 rank는 (rank+1) 값으로 초기화된 버퍼 보유 */
float sendbuf[N], recvbuf[N];
for (int i = 0; i < N; i++) sendbuf[i] = (float)(rank + 1);

/* In-place AllReduce: sendbuf를 recvbuf에 복사 후 호출 */
memcpy(recvbuf, sendbuf, N * sizeof(float));

kccl_result_t rc = kccl_allreduce(
    recvbuf, recvbuf, N,
    KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM,
    comm, NULL
);
if (rc != KCCL_SUCCESS) {
    fprintf(stderr, "AllReduce 실패: %s\n", kccl_result_str(rc));
}

/* 결과 검증 (4 ranks의 경우 1+2+3+4 = 10) */
printf("[rank %d] recvbuf[0] = %.1f  (expected: 10.0)\n", rank, recvbuf[0]);
```

**소스 파일**: `examples/allreduce_example.c` (CPU) · `examples/allreduce_example_gpu.cu` (GPU)

---

#### CPU 플러그인 버전 — `allreduce_example.c`

**빌드 및 실행**

```bash
# 설치된 라이브러리 사용 시
gcc -o allreduce_example examples/allreduce_example.c \
    -I/usr/local/include -L/usr/local/lib/kccl \
    -lkccl -ldl -lpthread

export LD_LIBRARY_PATH=/usr/local/lib/kccl:$LD_LIBRARY_PATH
./allreduce_example

# 빌드 디렉토리 직접 사용 시
gcc -o allreduce_example examples/allreduce_example.c \
    -I./include -L./build \
    -lkccl -ldl -lpthread
export LD_LIBRARY_PATH=./build:$LD_LIBRARY_PATH
./allreduce_example
```

**예상 출력**

```
[rank 0] recvbuf[0] = 10.0  (expected: 10.0)  PASS
[rank 1] recvbuf[0] = 10.0  (expected: 10.0)  PASS
[rank 2] recvbuf[0] = 10.0  (expected: 10.0)  PASS
[rank 3] recvbuf[0] = 10.0  (expected: 10.0)  PASS
```

---

#### GPU 플러그인 버전 — `allreduce_example_gpu.cu`

2개의 GPU(GPU 0, GPU 1)가 각각 1개의 pthread를 할당받아 디바이스 메모리에서 AllReduce를 수행한다.  
NVLink P2P가 가능한 환경에서는 자동으로 P2P 경로를 사용한다.

**빌드 및 실행**

```bash
# 설치된 라이브러리 사용 시
nvcc -o allreduce_example_gpu examples/allreduce_example_gpu.cu \
     -I/usr/local/include -L/usr/local/lib/kccl \
     -lkccl -lkccl_plugin_gpu -ldl -lpthread -lcudart

export LD_LIBRARY_PATH=/usr/local/lib/kccl:$LD_LIBRARY_PATH
./allreduce_example_gpu

# 빌드 디렉토리 직접 사용 시 (cmake 빌드 후)
cd ~/kccl/build
export LD_LIBRARY_PATH=$(pwd):$LD_LIBRARY_PATH
./examples/allreduce_example_gpu
```

**예상 출력 (NVLink P2P 환경)**

```
[main] NVLink P2P 활성화됨
[rank 0 / GPU 0] recvbuf[0] = 3.0  (expected: 3.0)  PASS
[rank 1 / GPU 1] recvbuf[0] = 3.0  (expected: 3.0)  PASS
```

**예상 출력 (P2P 미지원 환경)**

```
[main] P2P 미지원 — PCIe 폴백 모드
[rank 0 / GPU 0] recvbuf[0] = 3.0  (expected: 3.0)  PASS
[rank 1 / GPU 1] recvbuf[0] = 3.0  (expected: 3.0)  PASS
```

> **참고**: GPU 버전은 2 ranks(GPU 0, GPU 1)이므로 결과는 1+2=3.0이다.  
> CPU 버전은 4 ranks이므로 1+2+3+4=10.0이다.

---

### 3-3. AllGather

각 rank의 데이터를 모아 모든 rank가 전체 데이터를 갖도록 한다.

**함수 시그니처**

```c
kccl_result_t kccl_allgather(
    const void*    sendbuf,   // 입력: 이 rank의 데이터 (count 원소)
    void*          recvbuf,   // 출력: 전체 rank 데이터 (count * nranks 원소)
    size_t         count,     // 각 rank의 원소 개수
    kccl_dtype_t   dtype,
    kccl_comm_t    comm,
    kccl_stream_t  stream
);
```

**예제: 4 ranks, 각 rank 4개 원소 → 전체 16개 원소 수집**

```c
#define CHUNK 4              /* 각 rank의 원소 수 */
#define TOTAL (CHUNK * 4)   /* 4 ranks × 4 = 16 */

float sendbuf[CHUNK];
float recvbuf[TOTAL];

/* rank r은 [r*10, r*10+1, r*10+2, r*10+3] 값 보유 */
for (int i = 0; i < CHUNK; i++)
    sendbuf[i] = (float)(rank * 10 + i);

memset(recvbuf, 0, sizeof(recvbuf));

kccl_result_t rc = kccl_allgather(
    sendbuf, recvbuf, CHUNK,
    KCCL_DTYPE_FLOAT32,
    comm, NULL
);

if (rank == 0) {
    printf("AllGather 결과 (rank 0):\n");
    for (int r = 0; r < 4; r++) {
        printf("  rank%d 데이터: ", r);
        for (int i = 0; i < CHUNK; i++)
            printf("%.0f ", recvbuf[r * CHUNK + i]);
        printf("\n");
    }
}
```

**예상 출력**

```
AllGather 결과 (rank 0):
  rank0 데이터: 0 1 2 3
  rank1 데이터: 10 11 12 13
  rank2 데이터: 20 21 22 23
  rank3 데이터: 30 31 32 33
```

---

### 3-4. ReduceScatter

AllReduce의 분산형: 리덕션 후 결과를 각 rank에 분산한다.
각 rank는 전체 리덕션 결과의 `1/nranks` 부분만 수신한다.

**함수 시그니처**

```c
kccl_result_t kccl_reducescatter(
    const void*      sendbuf,   // 입력: 전체 데이터 (count * nranks 원소)
    void*            recvbuf,   // 출력: 이 rank의 분산 결과 (count 원소)
    size_t           count,     // 출력 원소 개수 (각 rank 수신량)
    kccl_dtype_t     dtype,
    kccl_reduce_op_t op,
    kccl_comm_t      comm,
    kccl_stream_t    stream
);
```

**예제: 4 ranks, SUM ReduceScatter**

```c
#define CHUNK 4
#define TOTAL (CHUNK * 4)

float sendbuf[TOTAL];
float recvbuf[CHUNK];

/* 모든 원소를 (rank+1) 값으로 초기화 */
for (int i = 0; i < TOTAL; i++)
    sendbuf[i] = (float)(rank + 1);

memset(recvbuf, 0, sizeof(recvbuf));

kccl_reducescatter(
    sendbuf, recvbuf, CHUNK,
    KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM,
    comm, NULL
);

/* rank r은 인덱스 [r*CHUNK .. r*CHUNK+CHUNK-1]의 합산 결과를 수신 */
/* 4 ranks 합: 1+2+3+4 = 10 */
printf("[rank %d] recvbuf[0] = %.1f  (expected: 10.0)\n", rank, recvbuf[0]);
```

**예상 출력**

```
[rank 0] recvbuf[0] = 10.0  (expected: 10.0)
[rank 1] recvbuf[0] = 10.0  (expected: 10.0)
[rank 2] recvbuf[0] = 10.0  (expected: 10.0)
[rank 3] recvbuf[0] = 10.0  (expected: 10.0)
```

---

### 3-5. Broadcast

root rank의 데이터를 모든 rank에 전파한다.

**함수 시그니처**

```c
kccl_result_t kccl_broadcast(
    void*          buf,     // root: 전송 버퍼 / 다른 rank: 수신 버퍼
    size_t         count,
    kccl_dtype_t   dtype,
    int            root,    // 데이터를 전파할 root rank 번호
    kccl_comm_t    comm,
    kccl_stream_t  stream
);
```

**예제: rank 0이 데이터를 전파**

```c
#define N 8

float buf[N];

if (rank == 0) {
    /* root rank: 전파할 값 설정 */
    for (int i = 0; i < N; i++) buf[i] = (float)(i + 1);
    printf("[rank 0] 전파 전: ");
    for (int i = 0; i < N; i++) printf("%.0f ", buf[i]);
    printf("\n");
} else {
    /* 다른 rank: 버퍼 비움 */
    memset(buf, 0, sizeof(buf));
}

kccl_broadcast(buf, N, KCCL_DTYPE_FLOAT32, 0, comm, NULL);

printf("[rank %d] 수신 결과: ", rank);
for (int i = 0; i < N; i++) printf("%.0f ", buf[i]);
printf("\n");
```

**예상 출력**

```
[rank 0] 전파 전: 1 2 3 4 5 6 7 8
[rank 0] 수신 결과: 1 2 3 4 5 6 7 8
[rank 1] 수신 결과: 1 2 3 4 5 6 7 8
[rank 2] 수신 결과: 1 2 3 4 5 6 7 8
[rank 3] 수신 결과: 1 2 3 4 5 6 7 8
```

---

### 3-6. Reduce

AllReduce와 달리, 리덕션 결과를 root rank 한 곳에만 모은다.

**함수 시그니처**

```c
kccl_result_t kccl_reduce(
    const void*      sendbuf,
    void*            recvbuf,   // root rank에서만 유효한 출력
    size_t           count,
    kccl_dtype_t     dtype,
    kccl_reduce_op_t op,
    int              root,
    kccl_comm_t      comm,
    kccl_stream_t    stream
);
```

**예제: 각 rank의 최댓값을 rank 0에 집계**

```c
#define N 4

float sendbuf[N] = { (float)rank, (float)(rank+10),
                     (float)(rank+20), (float)(rank+30) };
float recvbuf[N] = {0};

kccl_reduce(sendbuf, recvbuf, N,
            KCCL_DTYPE_FLOAT32, KCCL_REDUCE_MAX,
            0,    /* root */
            comm, NULL);

if (rank == 0) {
    /* 4 ranks: 원소별 MAX(0,1,2,3), MAX(10,11,12,13), ... */
    printf("[rank 0] MAX 결과: ");
    for (int i = 0; i < N; i++) printf("%.0f ", recvbuf[i]);
    printf("\n");
    /* 예상: 3 13 23 33 */
}
```

**예상 출력 (rank 0)**

```
[rank 0] MAX 결과: 3 13 23 33
```

---

### 3-7. AllToAll

모든 rank 쌍이 동일한 크기의 데이터를 교환한다. 전치(transpose) 통신이라고도 한다.

**함수 시그니처**

```c
kccl_result_t kccl_alltoall(
    const void*    sendbuf,   // 입력: 각 rank로 보낼 데이터 (count * nranks 원소)
    void*          recvbuf,   // 출력: 각 rank로부터 받은 데이터 (count * nranks 원소)
    size_t         count,     // 각 rank 쌍당 교환할 원소 수
    kccl_dtype_t   dtype,
    kccl_comm_t    comm,
    kccl_stream_t  stream
);
```

모든 rank가 등록한 윈도는 `nranks * count` 원소 이상이어야 한다. peer의 청크는 윈도에
도착하고, `recvbuf`가 윈도가 아니면 끝에 `recvbuf`로 복사된다. 윈도를 `recvbuf`로 쓰면
이 복사가 없다. 윈도가 아닌 `recvbuf`는 윈도와 겹치면 안 되고, rank가 자기 윈도를
등록했어야 한다(`kccl_comm_exchange_peer_info` 등). GPU communicator에서는
`recvbuf`가 윈도여야 한다(아니면 `KCCL_ERR_NOT_SUPPORTED`). 3 rank 이상에서 큰 청크의 전송 순서는 `KCCL_ALLTOALL_PAIRWISE_MIN`으로
조정한다([3.6 AllToAll](primitives_and_collectives.md#36-alltoall) 참고).

**예제: 4 ranks, 각 쌍당 2 원소 교환**

```c
#define CHUNK 2
#define TOTAL (CHUNK * 4)

float sendbuf[TOTAL];
float recvbuf[TOTAL];

/* rank r은 rank d에게 [r*100+d*10, r*100+d*10+1] 전송 */
for (int d = 0; d < 4; d++)
    for (int i = 0; i < CHUNK; i++)
        sendbuf[d * CHUNK + i] = (float)(rank * 100 + d * 10 + i);

memset(recvbuf, 0, sizeof(recvbuf));

kccl_alltoall(sendbuf, recvbuf, CHUNK,
              KCCL_DTYPE_FLOAT32, comm, NULL);

printf("[rank %d] recvbuf[0..7]: ", rank);
for (int i = 0; i < TOTAL; i++) printf("%.0f ", recvbuf[i]);
printf("\n");
```

---

### 3-8. Barrier

모든 rank가 이 지점에 도달할 때까지 대기한다.

**함수 시그니처**

```c
kccl_result_t kccl_barrier(kccl_comm_t comm, kccl_stream_t stream);
```

**예제**

```c
printf("[rank %d] Barrier 진입\n", rank);
kccl_barrier(comm, NULL);
printf("[rank %d] Barrier 통과\n", rank);
```

**예상 출력 (순서는 비결정적)**

```
[rank 2] Barrier 진입
[rank 0] Barrier 진입
[rank 3] Barrier 진입
[rank 1] Barrier 진입
[rank 0] Barrier 통과
[rank 1] Barrier 통과
[rank 2] Barrier 통과
[rank 3] Barrier 통과
```

---

### 3-9. 멀티랭크 종합 예제 (pthreads)

4개 스레드를 rank로 사용하여 모든 집합통신을 순서대로 실행하는 완전한 예제이다.

**소스코드: `kccl_all_collectives.c`**

```c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include "kccl/kccl.h"

#define NRANKS 4
#define N      256

/* ── 인트라프로세스 부트스트랩 공유 상태 ── */
static void*    g_recvbuf_ptrs[NRANKS];
static size_t   g_recvbuf_sizes[NRANKS];
static void*    g_own_sems[NRANKS];
static pthread_barrier_t g_boot_barrier;
static pthread_mutex_t   g_lock = PTHREAD_MUTEX_INITIALIZER;

typedef struct { int rank; int nranks; } rank_arg_t;

static kccl_comm_t bootstrap(int rank, int nranks,
                              kccl_plugin_ops_t* ops,
                              kccl_config_t* cfg,
                              float* recvbuf)
{
    kccl_comm_t comm = NULL;
    kccl_comm_create(&comm, nranks, rank, ops, cfg);

    kccl_semaphore_t own_sem = NULL;
    kccl_comm_get_own_sem(comm, &own_sem);

    pthread_mutex_lock(&g_lock);
    g_recvbuf_ptrs[rank]  = recvbuf;
    g_recvbuf_sizes[rank] = N * sizeof(float);
    g_own_sems[rank]      = (void*)(uintptr_t)own_sem;
    pthread_mutex_unlock(&g_lock);

    pthread_barrier_wait(&g_boot_barrier);

    for (int peer = 0; peer < nranks; peer++) {
        if (peer == rank) continue;
        kccl_comm_register_peer_buf(comm, peer,
            g_recvbuf_ptrs[peer], g_recvbuf_sizes[peer]);
        kccl_comm_set_peer_sem(comm, peer,
            (kccl_semaphore_t)(uintptr_t)g_own_sems[peer]);
    }

    pthread_barrier_wait(&g_boot_barrier);
    return comm;
}

static void* rank_main(void* arg)
{
    rank_arg_t* ra = (rank_arg_t*)arg;
    int rank = ra->rank, nranks = ra->nranks;

    kccl_plugin_ops_t* ops = NULL;
    kccl_plugin_load("libkccl_plugin_cpu.so", &ops);

    kccl_config_t cfg = {
        .device_type     = KCCL_DEVICE_CPU,
        .max_buffer_size = 64 * 1024 * 1024,
    };
    kccl_init(&cfg);

    float* recvbuf = (float*)malloc(N * sizeof(float));
    kccl_comm_t comm = bootstrap(rank, nranks, ops, &cfg, recvbuf);

    /* ─── AllReduce ─── */
    for (int i = 0; i < N; i++) recvbuf[i] = (float)(rank + 1);
    kccl_allreduce(recvbuf, recvbuf, N,
                   KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM, comm, NULL);
    if (rank == 0)
        printf("[AllReduce SUM] result[0]=%.0f  (expected: %d)\n",
               recvbuf[0], 1+2+3+4);

    /* ─── AllGather ─── */
    float sendbuf_ag[N/4], recvbuf_ag[N];
    for (int i = 0; i < N/4; i++) sendbuf_ag[i] = (float)(rank * 10 + i);
    memset(recvbuf_ag, 0, sizeof(recvbuf_ag));
    kccl_allgather(sendbuf_ag, recvbuf_ag, N/4,
                   KCCL_DTYPE_FLOAT32, comm, NULL);
    if (rank == 0)
        printf("[AllGather]     result[0..3]=%.0f %.0f %.0f %.0f  (expected: 0 1 2 3)\n",
               recvbuf_ag[0], recvbuf_ag[1], recvbuf_ag[2], recvbuf_ag[3]);

    /* ─── ReduceScatter ─── */
    float sendbuf_rs[N], recvbuf_rs[N/4];
    for (int i = 0; i < N; i++) sendbuf_rs[i] = (float)(rank + 1);
    memset(recvbuf_rs, 0, sizeof(recvbuf_rs));
    kccl_reducescatter(sendbuf_rs, recvbuf_rs, N/4,
                       KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM, comm, NULL);
    if (rank == 0)
        printf("[ReduceScatter] result[0]=%.0f  (expected: 10)\n", recvbuf_rs[0]);

    /* ─── Broadcast ─── */
    float bcast_buf[16];
    if (rank == 0) for (int i = 0; i < 16; i++) bcast_buf[i] = (float)(i+1);
    else           memset(bcast_buf, 0, sizeof(bcast_buf));
    kccl_broadcast(bcast_buf, 16, KCCL_DTYPE_FLOAT32, 0, comm, NULL);
    printf("[Broadcast]     rank%d buf[0]=%.0f  (expected: 1)\n", rank, bcast_buf[0]);

    /* ─── Barrier ─── */
    kccl_barrier(comm, NULL);
    printf("[Barrier]       rank%d passed\n", rank);

    free(recvbuf);
    kccl_comm_destroy(comm);
    kccl_finalize();
    return NULL;
}

int main(void)
{
    pthread_barrier_init(&g_boot_barrier, NULL, NRANKS);

    pthread_t threads[NRANKS];
    rank_arg_t args[NRANKS];
    for (int r = 0; r < NRANKS; r++) {
        args[r].rank = r; args[r].nranks = NRANKS;
        pthread_create(&threads[r], NULL, rank_main, &args[r]);
    }
    for (int r = 0; r < NRANKS; r++) pthread_join(threads[r], NULL);
    pthread_barrier_destroy(&g_boot_barrier);
    return 0;
}
```

**소스 파일**: `examples/kccl_all_collectives.c` (CPU) · `examples/kccl_all_collectives_gpu.cu` (GPU)

---

#### CPU 플러그인 버전 — `kccl_all_collectives.c`

**빌드 및 실행**

```bash
# 설치된 라이브러리 사용 시
gcc -o kccl_all_collectives examples/kccl_all_collectives.c \
    -I/usr/local/include -L/usr/local/lib/kccl \
    -lkccl -ldl -lpthread

export LD_LIBRARY_PATH=/usr/local/lib/kccl:$LD_LIBRARY_PATH
./kccl_all_collectives

# 빌드 디렉토리 직접 사용 시
gcc -o kccl_all_collectives examples/kccl_all_collectives.c \
    -I./include -L./build \
    -lkccl -ldl -lpthread
export LD_LIBRARY_PATH=./build:$LD_LIBRARY_PATH
./kccl_all_collectives
```

**예상 출력**

```
[AllReduce SUM] result[0]=10  (expected: 10)
[AllGather]     result[0..3]=0 1 2 3  (expected: 0 1 2 3)
[ReduceScatter] result[0]=10  (expected: 10)
[Broadcast]     rank0 buf[0]=1  (expected: 1)
[Broadcast]     rank1 buf[0]=1  (expected: 1)
[Broadcast]     rank2 buf[0]=1  (expected: 1)
[Broadcast]     rank3 buf[0]=1  (expected: 1)
[Barrier]       rank0 passed
[Barrier]       rank1 passed
[Barrier]       rank2 passed
[Barrier]       rank3 passed
```

---

#### GPU 플러그인 버전 — `kccl_all_collectives_gpu.cu`

2개의 GPU(GPU 0, GPU 1)로 모든 집합통신을 순서대로 실행한다.  
각 집합통신은 GPU 디바이스 메모리에서 직접 수행되며, NVLink P2P 가용 시 자동 활성화된다.

**빌드 및 실행**

```bash
# 설치된 라이브러리 사용 시
nvcc -o kccl_all_collectives_gpu examples/kccl_all_collectives_gpu.cu \
     -I/usr/local/include -L/usr/local/lib/kccl \
     -lkccl -lkccl_plugin_gpu -ldl -lpthread -lcudart

export LD_LIBRARY_PATH=/usr/local/lib/kccl:$LD_LIBRARY_PATH
./kccl_all_collectives_gpu

# cmake 빌드 후 빌드 디렉토리에서 바로 실행
cd ~/kccl/build && export LD_LIBRARY_PATH=$(pwd):$LD_LIBRARY_PATH
./examples/kccl_all_collectives_gpu
```

**예상 출력**

```
[main] NVLink P2P 활성화됨
[AllReduce SUM] result[0]=3  (expected: 3)
[AllGather]     result[0..1]=0 1  (expected: 0 1)
[ReduceScatter] result[0]=3  (expected: 3)
[Broadcast]     rank0 buf[0]=1  (expected: 1)
[Broadcast]     rank1 buf[0]=1  (expected: 1)
[Barrier]       rank0 passed
[Barrier]       rank1 passed
```

> **참고**: GPU 버전은 2 ranks이므로 AllReduce SUM 결과는 1+2=3, AllGather는 2×chunk 크기이다.

---

### 3-10. MPI 다중 노드 예제

2개 노드(node0, node1)에서 MPI를 전송 계층으로, KCCL을 리덕션 연산으로 사용하는 예제이다.
소스코드는 `examples/allreduce_mpi.c`를 참조한다.

**실행 방법**

```bash
# hostfile 생성 (없을 경우)
cat > ~/kccl/hostfile << 'EOF'
192.168.1.10 slots=4   # node0 (예시 IP, 실제 값으로 교체)
192.168.1.11 slots=4   # node1 (예시 IP, 실제 값으로 교체)
EOF

BUILD=~/kccl/build

# TCP 경로 (기본, 항상 동작)
mpirun -np 4 \
    --hostfile ~/kccl/hostfile \
    --map-by node \
    --mca pml ob1 --mca btl tcp,self,vader \
    --mca btl_tcp_if_include <your-subnet>/24 \
    -x KCCL_PLUGIN_PATH=$BUILD/libkccl_plugin_cpu.so \
    -x LD_LIBRARY_PATH=$BUILD:$LD_LIBRARY_PATH \
    $BUILD/examples/allreduce_mpi 1048576 50 10

# InfiniBand 경로 (openib 정상 동작 확인 후)
mpirun -np 4 \
    --hostfile ~/kccl/hostfile \
    --map-by node \
    --mca btl_openib_allow_ib 1 \
    --mca pml ob1 --mca btl openib,self,vader \
    --mca btl_tcp_if_include <your-subnet>/24 \
    -x KCCL_PLUGIN_PATH=$BUILD/libkccl_plugin_cpu.so \
    -x LD_LIBRARY_PATH=$BUILD:$LD_LIBRARY_PATH \
    $BUILD/examples/allreduce_mpi 1048576 50 10
```

**인수 설명**

| 인수 | 기본값 | 설명 |
|------|--------|------|
| nelem | 1048576 | 배열 원소 수 (×4 bytes = 4 MB) |
| iters | 50 | 측정 반복 횟수 |
| warmup | 10 | 워밍업 반복 횟수 |
| sweep | 0 | 1이면 여러 크기 자동 측정 |

**예상 출력**

```
╔══════════════════════════════════════════════════════════════════╗
║     KCCL + MPI Ring AllReduce Benchmark  —  2-node             ║
╠══════════════════════════════════════════════════════════════════╣
║  nranks=4    iters=50    warmup=10                              ║
╠══════════════════════════════════════════════════════════════════╣
║    rank 0 → node0                                               ║
║    rank 1 → node0                                               ║
║    rank 2 → node1                                               ║
║    rank 3 → node1                                               ║
╚══════════════════════════════════════════════════════════════════╝

── 정확도 및 성능 결과 ─────────────────────────────────────────────────
  Size(MB)      Correct    KCCL-Lat    MPI-Lat     KCCL-BW     MPI-BW   Ratio
  4.194         PASS        521.3 us    423.1 us    10.81 GB/s  13.31 GB/s  81%

  [PASS] 전체 정확도 검증 완료
```

---

## 4. Python 사용 매뉴얼

### Python API 개요

KCCL Python 바인딩은 ctypes 기반으로 libkccl.so를 직접 래핑한다.

**설치 및 경로 설정**

```bash
# 빌드 완료 후 PYTHONPATH 설정
export PYTHONPATH=~/kccl/bindings/python:$PYTHONPATH
export LD_LIBRARY_PATH=~/kccl/build:$LD_LIBRARY_PATH
```

**기본 import**

```python
import numpy as np
import threading
from kccl import KCCLComm, KCCLPlugin, ThreadBootstrap
import kccl  # 상수 접근: kccl.DTYPE_FLOAT32, kccl.OP_SUM 등
```

---

### 4-1. 기본 사용 패턴

인트라프로세스(단일 프로세스, 멀티 스레드) 환경의 공통 패턴이다.

```python
import numpy as np
import threading
from kccl import KCCLComm, KCCLPlugin, ThreadBootstrap, DTYPE_FLOAT32, OP_SUM

NRANKS = 2
N = 1024

def worker(rank, boot, results):
    # 1. 플러그인 로드 (각 스레드에서 독립적으로)
    plugin = KCCLPlugin("cpu")   # GPU 사용 시: KCCLPlugin("gpu")

    # 2. recvbuf 할당 (이 포인터가 다른 rank에 공개됨)
    recvbuf = np.zeros(N, dtype=np.float32)

    # 3. setup_intraprocess: 통신자 생성 + 부트스트랩 + 펜스 (한 번에)
    comm = KCCLComm.setup_intraprocess(
        nranks        = NRANKS,
        rank          = rank,
        plugin        = plugin,
        recvbuf_ptr   = recvbuf.ctypes.data,
        recvbuf_bytes = recvbuf.nbytes,
        boot          = boot,
    )

    # 4. 집합통신 호출
    recvbuf[:] = float(rank + 1)
    comm.allreduce(recvbuf.ctypes.data, recvbuf.ctypes.data, N, DTYPE_FLOAT32, OP_SUM)

    results[rank] = recvbuf.copy()
    comm.destroy()

# 부트스트랩 공유 객체
boot    = ThreadBootstrap(NRANKS)
results = {}

threads = [threading.Thread(target=worker, args=(r, boot, results))
           for r in range(NRANKS)]
for t in threads: t.start()
for t in threads: t.join()

print(f"AllReduce 결과: {results[0][0]:.1f}  (expected: {sum(range(1, NRANKS+1))})")
```

---

### 4-2. AllReduce

```python
import numpy as np
import threading
from kccl import KCCLComm, KCCLPlugin, ThreadBootstrap
import kccl

NRANKS = 2
N = 4096

def allreduce_worker(rank, boot, results, errors):
    try:
        plugin  = KCCLPlugin("cpu")
        recvbuf = np.full(N, float(rank + 1), dtype=np.float32)

        comm = KCCLComm.setup_intraprocess(
            NRANKS, rank, plugin,
            recvbuf.ctypes.data, recvbuf.nbytes, boot
        )

        # SUM AllReduce: in-place
        comm.allreduce(
            recvbuf.ctypes.data,   # sendbuf
            recvbuf.ctypes.data,   # recvbuf (같은 포인터 → in-place)
            N,
            kccl.DTYPE_FLOAT32,
            kccl.OP_SUM
        )

        # 편의 래퍼 사용 시 (numpy 배열 직접 전달):
        # comm.allreduce_numpy(recvbuf, kccl.OP_MAX)

        results[rank] = recvbuf.copy()
        comm.destroy()
    except Exception as e:
        errors[rank] = e

boot    = ThreadBootstrap(NRANKS)
results = {}
errors  = {}

threads = [threading.Thread(target=allreduce_worker,
                             args=(r, boot, results, errors))
           for r in range(NRANKS)]
for t in threads: t.start()
for t in threads: t.join()

for r in range(NRANKS):
    if r in errors:
        print(f"[rank {r}] ERROR: {errors[r]}")
    else:
        expected = sum(range(1, NRANKS + 1))  # 1+2 = 3
        ok = np.allclose(results[r], expected)
        print(f"[rank {r}] AllReduce SUM: {results[r][0]:.1f}  "
              f"(expected: {expected})  {'PASS' if ok else 'FAIL'}")
```

**소스 파일**: `examples/allreduce_example.py` (CPU) · `examples/allreduce_example_gpu.py` (GPU)

---

#### CPU 플러그인 버전 — `allreduce_example.py`

**실행 방법**

```bash
PYTHONPATH=~/kccl/bindings/python \
LD_LIBRARY_PATH=~/kccl/build:$LD_LIBRARY_PATH \
python examples/allreduce_example.py

# 빌드 디렉토리에서 바로 실행
cd ~/kccl
PYTHONPATH=bindings/python LD_LIBRARY_PATH=build:$LD_LIBRARY_PATH \
python examples/allreduce_example.py
```

**예상 출력**

```
[rank 0] AllReduce SUM: 3.0  (expected: 3)  PASS
[rank 1] AllReduce SUM: 3.0  (expected: 3)  PASS
```

---

#### GPU 플러그인 버전 — `allreduce_example_gpu.py`

PyTorch CUDA 텐서를 recvbuf로 사용하며, 각 rank는 할당된 GPU 디바이스에서 AllReduce를 수행한다.

**실행 방법**

```bash
# PyTorch 및 KCCL GPU 플러그인 필요
PYTHONPATH=~/kccl/bindings/python \
LD_LIBRARY_PATH=~/kccl/build:$LD_LIBRARY_PATH \
python examples/allreduce_example_gpu.py

# 빌드 디렉토리에서 바로 실행
cd ~/kccl
PYTHONPATH=bindings/python LD_LIBRARY_PATH=build:$LD_LIBRARY_PATH \
python examples/allreduce_example_gpu.py
```

**예상 출력**

```
[rank 0 / GPU 0] AllReduce SUM: 3.0  (expected: 3)  PASS
[rank 1 / GPU 1] AllReduce SUM: 3.0  (expected: 3)  PASS
```

> GPU가 1개뿐이거나 PyTorch CUDA 환경이 없으면 오류 메시지가 출력된다.

---

### 4-3. AllGather

```python
import numpy as np
import threading
from kccl import KCCLComm, KCCLPlugin, ThreadBootstrap, DTYPE_FLOAT32

NRANKS = 4
CHUNK  = 8     # 각 rank의 원소 수
TOTAL  = CHUNK * NRANKS

def allgather_worker(rank, boot, results):
    plugin = KCCLPlugin("cpu")

    # recvbuf는 전체 크기 (TOTAL)로 할당
    recvbuf = np.zeros(TOTAL, dtype=np.float32)

    comm = KCCLComm.setup_intraprocess(
        NRANKS, rank, plugin,
        recvbuf.ctypes.data, recvbuf.nbytes, boot
    )

    # 각 rank는 자신의 데이터를 recvbuf의 자신 위치에 배치
    sendbuf = np.arange(rank * 100, rank * 100 + CHUNK, dtype=np.float32)
    np.copyto(recvbuf[rank * CHUNK : rank * CHUNK + CHUNK], sendbuf)

    comm.allgather(
        recvbuf.ctypes.data + rank * CHUNK * 4,  # sendbuf: 자신의 chunk
        recvbuf.ctypes.data,                      # recvbuf: 전체 버퍼
        CHUNK,
        DTYPE_FLOAT32
    )

    results[rank] = recvbuf.copy()
    comm.destroy()

boot    = ThreadBootstrap(NRANKS)
results = {}

threads = [threading.Thread(target=allgather_worker, args=(r, boot, results))
           for r in range(NRANKS)]
for t in threads: t.start()
for t in threads: t.join()

print("AllGather 결과 (rank 0):")
for r in range(NRANKS):
    chunk = results[0][r * CHUNK : r * CHUNK + CHUNK]
    print(f"  rank{r} 데이터: {chunk[:4].tolist()} ...")
```

**예상 출력**

```
AllGather 결과 (rank 0):
  rank0 데이터: [0.0, 1.0, 2.0, 3.0] ...
  rank1 데이터: [100.0, 101.0, 102.0, 103.0] ...
  rank2 데이터: [200.0, 201.0, 202.0, 203.0] ...
  rank3 데이터: [300.0, 301.0, 302.0, 303.0] ...
```

---

### 4-4. ReduceScatter

```python
import numpy as np
import threading
from kccl import KCCLComm, KCCLPlugin, ThreadBootstrap
import kccl

NRANKS = 2
TOTAL  = 1024   # 전체 원소 수
CHUNK  = TOTAL // NRANKS  # 각 rank 수신량

def reducescatter_worker(rank, boot, results):
    plugin  = KCCLPlugin("cpu")

    # recvbuf는 CHUNK 크기 (수신량)
    recvbuf = np.zeros(CHUNK, dtype=np.float32)

    # 부트스트랩은 recvbuf 기준
    comm = KCCLComm.setup_intraprocess(
        NRANKS, rank, plugin,
        recvbuf.ctypes.data, recvbuf.nbytes, boot
    )

    sendbuf = np.full(TOTAL, float(rank + 1), dtype=np.float32)

    comm.reducescatter(
        sendbuf.ctypes.data,
        recvbuf.ctypes.data,
        CHUNK,
        kccl.DTYPE_FLOAT32,
        kccl.OP_SUM
    )

    results[rank] = recvbuf.copy()
    comm.destroy()

boot    = ThreadBootstrap(NRANKS)
results = {}

threads = [threading.Thread(target=reducescatter_worker, args=(r, boot, results))
           for r in range(NRANKS)]
for t in threads: t.start()
for t in threads: t.join()

for r in range(NRANKS):
    expected = sum(range(1, NRANKS + 1))
    ok = np.allclose(results[r], expected)
    print(f"[rank {r}] ReduceScatter: {results[r][0]:.1f}  "
          f"(expected: {expected})  {'PASS' if ok else 'FAIL'}")
```

**예상 출력**

```
[rank 0] ReduceScatter: 3.0  (expected: 3)  PASS
[rank 1] ReduceScatter: 3.0  (expected: 3)  PASS
```

---

### 4-5. Broadcast

```python
import numpy as np
import threading
from kccl import KCCLComm, KCCLPlugin, ThreadBootstrap, DTYPE_FLOAT32

NRANKS = 4
N      = 256

def broadcast_worker(rank, boot, results):
    plugin  = KCCLPlugin("cpu")
    recvbuf = np.zeros(N, dtype=np.float32)

    comm = KCCLComm.setup_intraprocess(
        NRANKS, rank, plugin,
        recvbuf.ctypes.data, recvbuf.nbytes, boot
    )

    # root rank (rank 0)가 데이터 설정
    if rank == 0:
        recvbuf[:] = np.arange(N, dtype=np.float32) + 1

    # broadcast: 모든 rank가 같은 포인터로 호출
    comm.broadcast(recvbuf.ctypes.data, N, DTYPE_FLOAT32, root=0)

    results[rank] = recvbuf.copy()
    comm.destroy()

boot    = ThreadBootstrap(NRANKS)
results = {}

threads = [threading.Thread(target=broadcast_worker, args=(r, boot, results))
           for r in range(NRANKS)]
for t in threads: t.start()
for t in threads: t.join()

for r in range(NRANKS):
    ok = np.allclose(results[r], np.arange(N, dtype=np.float32) + 1)
    print(f"[rank {r}] Broadcast: buf[0]={results[r][0]:.1f}  "
          f"(expected: 1.0)  {'PASS' if ok else 'FAIL'}")
```

**예상 출력**

```
[rank 0] Broadcast: buf[0]=1.0  (expected: 1.0)  PASS
[rank 1] Broadcast: buf[0]=1.0  (expected: 1.0)  PASS
[rank 2] Broadcast: buf[0]=1.0  (expected: 1.0)  PASS
[rank 3] Broadcast: buf[0]=1.0  (expected: 1.0)  PASS
```

---

### 4-6. Barrier

```python
import threading
from kccl import KCCLComm, KCCLPlugin, ThreadBootstrap
import numpy as np

NRANKS = 4

def barrier_worker(rank, boot, done):
    plugin  = KCCLPlugin("cpu")
    recvbuf = np.zeros(64, dtype=np.float32)

    comm = KCCLComm.setup_intraprocess(
        NRANKS, rank, plugin,
        recvbuf.ctypes.data, recvbuf.nbytes, boot
    )

    print(f"[rank {rank}] Barrier 진입")
    comm.barrier()
    print(f"[rank {rank}] Barrier 통과")

    done[rank] = True
    comm.destroy()

boot = ThreadBootstrap(NRANKS)
done = {}

threads = [threading.Thread(target=barrier_worker, args=(r, boot, done))
           for r in range(NRANKS)]
for t in threads: t.start()
for t in threads: t.join()

print(f"모든 rank 완료: {all(done.values())}")
```

---

### 4-7. 종합 예제 (2 ranks, numpy)

2개 rank로 모든 집합통신을 순서대로 실행하는 완전한 Python 예제이다.

**소스코드: `kccl_all_collectives.py`**

```python
"""
kccl_all_collectives.py — KCCL 모든 집합통신 Python 예제
실행:
    PYTHONPATH=~/kccl/bindings/python \
    LD_LIBRARY_PATH=~/kccl/build:$LD_LIBRARY_PATH \
    python kccl_all_collectives.py
"""

import threading
import numpy as np
from kccl import KCCLComm, KCCLPlugin, ThreadBootstrap
import kccl

NRANKS = 2
N      = 256
CHUNK  = N // NRANKS

# 각 테스트 결과 공유
results = {}
errors  = {}

def worker(rank, boot):
    try:
        plugin  = KCCLPlugin("cpu")
        recvbuf = np.zeros(N, dtype=np.float32)

        comm = KCCLComm.setup_intraprocess(
            NRANKS, rank, plugin,
            recvbuf.ctypes.data, recvbuf.nbytes, boot
        )

        local = {}

        # ─── AllReduce SUM ───
        arr = np.full(N, float(rank + 1), dtype=np.float32)
        np.copyto(recvbuf, arr)
        comm.allreduce(recvbuf.ctypes.data, recvbuf.ctypes.data,
                       N, kccl.DTYPE_FLOAT32, kccl.OP_SUM)
        local["allreduce_sum"] = float(recvbuf[0])

        # ─── AllReduce MAX ───
        arr = np.array([float(rank + 1)] * N, dtype=np.float32)
        np.copyto(recvbuf, arr)
        comm.allreduce(recvbuf.ctypes.data, recvbuf.ctypes.data,
                       N, kccl.DTYPE_FLOAT32, kccl.OP_MAX)
        local["allreduce_max"] = float(recvbuf[0])

        # ─── AllGather ───
        send_ag = np.arange(rank * 10, rank * 10 + CHUNK, dtype=np.float32)
        recv_ag = np.zeros(N, dtype=np.float32)
        np.copyto(recv_ag[rank * CHUNK: rank * CHUNK + CHUNK], send_ag)
        comm.allgather(
            recv_ag.ctypes.data + rank * CHUNK * 4,
            recv_ag.ctypes.data,
            CHUNK, kccl.DTYPE_FLOAT32
        )
        local["allgather"] = recv_ag.tolist()

        # ─── ReduceScatter ───
        send_rs = np.full(N, float(rank + 1), dtype=np.float32)
        recv_rs = np.zeros(CHUNK, dtype=np.float32)
        comm.reducescatter(
            send_rs.ctypes.data,
            recv_rs.ctypes.data,
            CHUNK, kccl.DTYPE_FLOAT32, kccl.OP_SUM
        )
        local["reducescatter"] = float(recv_rs[0])

        # ─── Broadcast ───
        if rank == 0:
            recvbuf[:] = 42.0
        else:
            recvbuf[:] = 0.0
        comm.broadcast(recvbuf.ctypes.data, N, kccl.DTYPE_FLOAT32, root=0)
        local["broadcast"] = float(recvbuf[0])

        # ─── Barrier ───
        comm.barrier()
        local["barrier"] = True

        results[rank] = local
        comm.destroy()

    except Exception as e:
        errors[rank] = e

boot = ThreadBootstrap(NRANKS)
threads = [threading.Thread(target=worker, args=(r, boot))
           for r in range(NRANKS)]
for t in threads: t.start()
for t in threads: t.join()

# 결과 출력
print("=" * 60)
print(" KCCL Python 집합통신 테스트 결과")
print("=" * 60)

for r in range(NRANKS):
    if r in errors:
        print(f"\n[rank {r}] ERROR: {errors[r]}")
        continue
    local = results[r]
    expected_sum = sum(range(1, NRANKS + 1))  # 3
    expected_max = NRANKS                       # 2

    print(f"\n[rank {r}]")
    print(f"  AllReduce SUM : {local['allreduce_sum']:.1f}"
          f"  (expected: {expected_sum})  "
          f"{'PASS' if abs(local['allreduce_sum'] - expected_sum) < 1e-3 else 'FAIL'}")
    print(f"  AllReduce MAX : {local['allreduce_max']:.1f}"
          f"  (expected: {expected_max})  "
          f"{'PASS' if abs(local['allreduce_max'] - expected_max) < 1e-3 else 'FAIL'}")
    print(f"  AllGather     : [{', '.join(f'{v:.0f}' for v in local['allgather'][:4])} ...]")
    print(f"  ReduceScatter : {local['reducescatter']:.1f}"
          f"  (expected: {expected_sum})  "
          f"{'PASS' if abs(local['reducescatter'] - expected_sum) < 1e-3 else 'FAIL'}")
    print(f"  Broadcast     : {local['broadcast']:.1f}"
          f"  (expected: 42.0)  "
          f"{'PASS' if abs(local['broadcast'] - 42.0) < 1e-3 else 'FAIL'}")
    print(f"  Barrier       : {'PASS' if local['barrier'] else 'FAIL'}")

print()
```

**소스 파일**: `examples/kccl_all_collectives.py` (CPU) · `examples/kccl_all_collectives_gpu.py` (GPU)

---

#### CPU 플러그인 버전 — `kccl_all_collectives.py`

**실행 방법**

```bash
PYTHONPATH=~/kccl/bindings/python \
LD_LIBRARY_PATH=~/kccl/build:$LD_LIBRARY_PATH \
python examples/kccl_all_collectives.py

# 빌드 디렉토리에서 바로 실행
cd ~/kccl
PYTHONPATH=bindings/python LD_LIBRARY_PATH=build:$LD_LIBRARY_PATH \
python examples/kccl_all_collectives.py
```

**예상 출력**

```
============================================================
 KCCL Python 집합통신 테스트 결과
============================================================

[rank 0]
  AllReduce SUM : 3.0  (expected: 3)  PASS
  AllReduce MAX : 2.0  (expected: 2)  PASS
  AllGather     : [0, 1, 2, 3 ...]
  ReduceScatter : 3.0  (expected: 3)  PASS
  Broadcast     : 42.0  (expected: 42.0)  PASS
  Barrier       : PASS

[rank 1]
  AllReduce SUM : 3.0  (expected: 3)  PASS
  AllReduce MAX : 2.0  (expected: 2)  PASS
  AllGather     : [0, 1, 2, 3 ...]
  ReduceScatter : 3.0  (expected: 3)  PASS
  Broadcast     : 42.0  (expected: 42.0)  PASS
  Barrier       : PASS
```

---

#### GPU 플러그인 버전 — `kccl_all_collectives_gpu.py`

PyTorch CUDA 텐서를 사용하여 2개 GPU rank에서 모든 집합통신을 순서대로 실행한다.

**실행 방법**

```bash
# PyTorch 및 KCCL GPU 플러그인 필요
PYTHONPATH=~/kccl/bindings/python \
LD_LIBRARY_PATH=~/kccl/build:$LD_LIBRARY_PATH \
python examples/kccl_all_collectives_gpu.py

# 빌드 디렉토리에서 바로 실행
cd ~/kccl
PYTHONPATH=bindings/python LD_LIBRARY_PATH=build:$LD_LIBRARY_PATH \
python examples/kccl_all_collectives_gpu.py
```

**예상 출력**

```
============================================================
 KCCL GPU Python 집합통신 테스트 결과
============================================================

[rank 0 / GPU 0]
  AllReduce SUM : 3.0  (expected: 3)  PASS
  AllReduce MAX : 2.0  (expected: 2)  PASS
  AllGather     : [0, 1, 2, 3 ...]
  ReduceScatter : 3.0  (expected: 3)  PASS
  Broadcast     : 42.0  (expected: 42.0)  PASS
  Barrier       : PASS

[rank 1 / GPU 1]
  AllReduce SUM : 3.0  (expected: 3)  PASS
  AllReduce MAX : 2.0  (expected: 2)  PASS
  AllGather     : [0, 1, 2, 3 ...]
  ReduceScatter : 3.0  (expected: 3)  PASS
  Broadcast     : 42.0  (expected: 42.0)  PASS
  Barrier       : PASS
```

---

### 4-8. PyTorch 통합

KCCL을 `torch.distributed` 백엔드로 등록하여 PyTorch 코드에서 투명하게 사용할 수 있다.

**소스 파일**: `examples/kccl_torch_allreduce.py`

**설치 확인**

```python
import torch
import torch.distributed as dist
from kccl_torch import register_kccl_backend

# KCCL 백엔드 등록
register_kccl_backend()
print("사용 가능한 백엔드:", dist.is_available())
```

**단일 프로세스 멀티 GPU 예제 (torchrun 사용)**

```python
# kccl_torch_allreduce.py
import os
import torch
import torch.distributed as dist
from kccl_torch import register_kccl_backend

def main():
    register_kccl_backend()

    dist.init_process_group(
        backend  = "kccl",
        init_method = "env://",
    )

    rank    = dist.get_rank()
    nranks  = dist.get_world_size()
    device  = torch.device(f"cuda:{rank}")

    # 텐서 생성: 각 rank는 (rank+1) 값
    tensor = torch.full((1024,), float(rank + 1), device=device)

    # AllReduce
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)

    expected = sum(range(1, nranks + 1))
    ok = torch.allclose(tensor, torch.full_like(tensor, expected))
    print(f"[rank {rank}] AllReduce SUM: {tensor[0].item():.1f}  "
          f"(expected: {expected})  {'PASS' if ok else 'FAIL'}")

    dist.destroy_process_group()

if __name__ == "__main__":
    main()
```

**실행 방법 (2 GPU)**

```bash
# torchrun으로 2 GPU 프로세스 실행
PYTHONPATH=~/kccl/bindings/python \
LD_LIBRARY_PATH=~/kccl/build:$LD_LIBRARY_PATH \
torchrun --nproc_per_node=2 examples/kccl_torch_allreduce.py

# 빌드 디렉토리에서 바로 실행
cd ~/kccl
PYTHONPATH=bindings/python LD_LIBRARY_PATH=build:$LD_LIBRARY_PATH \
torchrun --nproc_per_node=2 examples/kccl_torch_allreduce.py
```

**예상 출력**

```
[rank 0] AllReduce SUM: 3.0  (expected: 3)  PASS
[rank 1] AllReduce SUM: 3.0  (expected: 3)  PASS
```

**GPU P2P 모드 활성화 (최고 성능)**

```bash
KCCL_USE_P2P=1 \
PYTHONPATH=~/kccl/bindings/python \
LD_LIBRARY_PATH=~/kccl/build:$LD_LIBRARY_PATH \
torchrun --nproc_per_node=2 examples/kccl_torch_allreduce.py
```

| 모드 | 128 MB AllReduce 처리량 | 비고 |
|------|------------------------|------|
| IPC (기본) | ~26 GB/s | 다중 프로세스, CUDA IPC |
| P2P (`KCCL_USE_P2P=1`) | ~33 GB/s | NVLink 직접 접근, 단일 프로세스 멀티 스레드 |

---

## 5. API 참조

### C API 요약

```c
/* ── 라이브러리 생명주기 ── */
kccl_result_t kccl_init(kccl_config_t* cfg);
kccl_result_t kccl_finalize(void);
const char*   kccl_version(void);
const char*   kccl_result_str(kccl_result_t result);

/* ── 플러그인 관리 ── */
kccl_result_t kccl_plugin_load(const char* path, kccl_plugin_ops_t** ops);
kccl_result_t kccl_plugin_unload(kccl_plugin_ops_t* ops);

/* ── 통신자 ── */
kccl_result_t kccl_comm_create(kccl_comm_t* comm, int nranks, int rank,
                                kccl_plugin_ops_t* ops, kccl_config_t* cfg);
kccl_result_t kccl_comm_destroy(kccl_comm_t comm);

/* ── 부트스트랩 ── */
kccl_result_t kccl_comm_get_own_sem(kccl_comm_t comm, kccl_semaphore_t* sem);
kccl_result_t kccl_comm_register_peer_buf(kccl_comm_t comm, int peer,
                                           void* ptr, size_t size);
kccl_result_t kccl_comm_set_peer_sem(kccl_comm_t comm, int peer,
                                      kccl_semaphore_t sem);
kccl_result_t kccl_comm_setup_ipc_sem(kccl_comm_t comm, const char* name);
kccl_result_t kccl_comm_open_peer_ipc_sem(kccl_comm_t comm, int peer,
                                           const char* name);

/* ── 집합통신 ── */
kccl_result_t kccl_allreduce(const void* sendbuf, void* recvbuf,
    size_t count, kccl_dtype_t dtype, kccl_reduce_op_t op,
    kccl_comm_t comm, kccl_stream_t stream);

kccl_result_t kccl_allgather(const void* sendbuf, void* recvbuf,
    size_t count, kccl_dtype_t dtype,
    kccl_comm_t comm, kccl_stream_t stream);

kccl_result_t kccl_reducescatter(const void* sendbuf, void* recvbuf,
    size_t count, kccl_dtype_t dtype, kccl_reduce_op_t op,
    kccl_comm_t comm, kccl_stream_t stream);

kccl_result_t kccl_broadcast(void* buf, size_t count, kccl_dtype_t dtype,
    int root, kccl_comm_t comm, kccl_stream_t stream);

kccl_result_t kccl_reduce(const void* sendbuf, void* recvbuf,
    size_t count, kccl_dtype_t dtype, kccl_reduce_op_t op, int root,
    kccl_comm_t comm, kccl_stream_t stream);

kccl_result_t kccl_alltoall(const void* sendbuf, void* recvbuf,
    size_t count, kccl_dtype_t dtype,
    kccl_comm_t comm, kccl_stream_t stream);

kccl_result_t kccl_barrier(kccl_comm_t comm, kccl_stream_t stream);
```

### Python API 요약

```python
# 플러그인
plugin = KCCLPlugin("cpu")    # 또는 "gpu"

# 부트스트랩 (인트라프로세스)
boot = ThreadBootstrap(nranks)
comm = KCCLComm.setup_intraprocess(nranks, rank, plugin,
                                    recvbuf_ptr, recvbuf_bytes, boot)

# 집합통신
comm.allreduce(sendbuf_ptr, recvbuf_ptr, count, dtype, op)
comm.allreduce_numpy(arr, op)          # numpy 편의 래퍼
comm.allgather(sendbuf_ptr, recvbuf_ptr, count, dtype)
comm.reducescatter(sendbuf_ptr, recvbuf_ptr, count, dtype, op)
comm.broadcast(buf_ptr, count, dtype, root)
comm.barrier()

# 정리
comm.destroy()
```

---

## 6. 에러 코드

| 코드 | C 상수 | Python 상수 | 의미 |
|------|--------|-------------|------|
| 0 | `KCCL_SUCCESS` | `kccl.SUCCESS` | 성공 |
| 1 | `KCCL_ERR_INVALID_ARGUMENT` | `kccl.ERR_INVALID_ARGUMENT` | 잘못된 인수 |
| 2 | `KCCL_ERR_NOT_INITIALIZED` | `kccl.ERR_NOT_INITIALIZED` | 초기화 미완료 |
| 3 | `KCCL_ERR_OUT_OF_MEMORY` | `kccl.ERR_OUT_OF_MEMORY` | 메모리 부족 |
| 4 | `KCCL_ERR_NOT_SUPPORTED` | `kccl.ERR_NOT_SUPPORTED` | 미지원 기능 |
| 5 | `KCCL_ERR_TRANSPORT` | `kccl.ERR_TRANSPORT` | 전송 오류 |
| 6 | `KCCL_ERR_TIMEOUT` | `kccl.ERR_TIMEOUT` | 타임아웃 |
| 7 | `KCCL_ERR_PLUGIN_LOAD` | `kccl.ERR_PLUGIN_LOAD` | 플러그인 로드 실패 |
| 8 | `KCCL_ERR_INTERNAL` | `kccl.ERR_INTERNAL` | 내부 오류 |

**C 에러 처리 패턴**

```c
kccl_result_t rc = kccl_allreduce(...);
if (rc != KCCL_SUCCESS) {
    fprintf(stderr, "오류: %s\n", kccl_result_str(rc));
    /* 복구 또는 종료 */
}
```

**Python 에러 처리 패턴**

```python
# Python 바인딩은 에러 시 RuntimeError를 발생시킴
try:
    comm.allreduce(...)
except RuntimeError as e:
    print(f"KCCL 오류: {e}")
```

---

## 7. 지원 데이터 타입 및 리덕션 연산

### 데이터 타입

| C 상수 | Python 상수 | numpy dtype | 크기 | 비고 |
|--------|-------------|-------------|------|------|
| `KCCL_DTYPE_INT8` | `kccl.DTYPE_INT8` | `np.int8` | 1 byte | |
| `KCCL_DTYPE_INT32` | `kccl.DTYPE_INT32` | `np.int32` | 4 bytes | |
| `KCCL_DTYPE_INT64` | `kccl.DTYPE_INT64` | `np.int64` | 8 bytes | |
| `KCCL_DTYPE_FLOAT16` | `kccl.DTYPE_FLOAT16` | `np.float16` | 2 bytes | GPU 커널 미지원 (CPU는 지원) |
| `KCCL_DTYPE_BFLOAT16` | `kccl.DTYPE_BFLOAT16` | — | 2 bytes | 실험적 |
| `KCCL_DTYPE_FLOAT32` | `kccl.DTYPE_FLOAT32` | `np.float32` | 4 bytes | **권장** |
| `KCCL_DTYPE_FLOAT64` | `kccl.DTYPE_FLOAT64` | `np.float64` | 8 bytes | |

### 리덕션 연산

| C 상수 | Python 상수 | 의미 | 지원 집합통신 |
|--------|-------------|------|--------------|
| `KCCL_REDUCE_SUM` | `kccl.OP_SUM` | 원소별 합산 | AllReduce, ReduceScatter, Reduce |
| `KCCL_REDUCE_PROD` | `kccl.OP_PROD` | 원소별 곱 | AllReduce, ReduceScatter, Reduce |
| `KCCL_REDUCE_MAX` | `kccl.OP_MAX` | 원소별 최댓값 | AllReduce, ReduceScatter, Reduce |
| `KCCL_REDUCE_MIN` | `kccl.OP_MIN` | 원소별 최솟값 | AllReduce, ReduceScatter, Reduce |
| `KCCL_REDUCE_AVG` | `kccl.OP_AVG` | 원소별 평균 (FLOAT32/FLOAT64; 정수형은 합, GPU 통신자는 미지원) | AllReduce, ReduceScatter, Reduce |

---

*KCCL 문의: Hooyoung Ahn (ahnhy@etri.re.kr), Sookwang Lee (2sookwang@etri.re.kr)*  
*한국전자통신연구원 (ETRI)*
