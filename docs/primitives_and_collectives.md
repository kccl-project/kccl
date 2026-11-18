# KCCL 8 Primitive API 구현 분석 및 Collective 알고리즘 상세 설명

> 본 문서는 KCCL 소스코드를 기반으로 8개 Primitive API의 실제 동작과,
> 이를 조합하여 AllReduce·AllGather 등의 집합통신 알고리즘이 어떻게 구현되는지 설명합니다.

---

## 목차

1. [계층 구조 요약](#1-계층-구조-요약)
2. [8 Primitive API 구현 상세](#2-8-primitive-api-구현-상세)
   - [put](#21-put--로컬--원격-push-쓰기)
   - [get](#22-get--원격--로컬-pull-읽기)
   - [signal](#23-signal--완료-알림-전송)
   - [wait](#24-wait--완료-대기-폴링)
   - [read](#25-read--오프셋-기반-원격-읽기)
   - [write](#26-write--오프셋-기반-원격-쓰기)
   - [reduce](#27-reduce--원소-단위-리덕션)
   - [broadcast](#28-broadcast--루트--전체-전파)
3. [Collective 알고리즘 구현 상세](#3-collective-알고리즘-구현-상세)
   - [AllReduce](#31-allreduce)
   - [AllGather](#32-allgather)
   - [ReduceScatter](#33-reducescatter)
   - [Broadcast](#34-broadcast)
   - [Reduce](#35-reduce)
   - [AllToAll](#36-alltoall)
   - [Barrier](#37-barrier)
4. [put·signal·wait 협력 패턴](#4-putsignalwait-협력-패턴)
5. [플러그인별 구현 비교 요약](#5-플러그인별-구현-비교-요약)

---

## 1. 계층 구조 요약

```
kccl_allreduce() / kccl_allgather() / ...        ← L3 집합통신 알고리즘
        │
        ├─ put / get / signal / wait              ← 8 Primitive (L2 추상화 프레임워크, L3↔L1 인터페이스)
        ├─ read / write / reduce / broadcast
        │
kccl_plugin_ops_t 함수 포인터 테이블              ← 플러그인(L1)이 구현체를 제공
        │
CPU Plugin (kccl_plugin_cpu.c)                   ← memcpy + POSIX atomic
GPU Plugin (kccl_plugin_gpu.cpp)                 ← cudaMemcpyPeer + C++ atomic
```

집합통신 알고리즘은 `kccl_collectives.c`에서 **하드웨어에 무관하게** 동일하게 작성되어 있고,
실제 데이터 이동은 플러그인이 제공한 함수 포인터를 통해 위임됩니다.

---

## 2. 8 Primitive API 구현 상세

### 2.1 put — 로컬 → 원격 push 쓰기

**역할**: 이 rank의 로컬 버퍼 내용을 원격 rank의 버퍼로 능동적으로 전송합니다.
"내가 상대방 메모리에 쓴다"는 push 방향의 전송입니다.

**함수 시그니처** (`kccl_primitives.h:51`)
```c
typedef kccl_result_t (*kccl_put_fn)(
    kccl_channel_t  channel,   // 대상 rank와의 채널
    int             dst_rank,  // 목적지 rank
    kccl_buffer_t*  local_buf, // 송신측 로컬 버퍼
    kccl_buffer_t*  remote_buf,// 수신측 원격 버퍼 (등록된 주소)
    size_t          size,      // 전송 바이트 수
    kccl_stream_t   stream     // 실행 스트림/큐
);
```

**CPU 플러그인 구현** (`kccl_plugin_cpu.c:279`)
```c
// 동일 프로세스(intra-process): remote_buf->ptr가 직접 접근 가능한 주소
memcpy(remote_buf->ptr, local_buf->ptr, size);
```
CPU 플러그인에서는 모든 rank가 공유 주소 공간에 있다고 가정하므로
`remote_buf->ptr`이 이미 상대방의 수신 버퍼 포인터를 담고 있습니다.
`memcpy` 한 번으로 완료됩니다.

**GPU 플러그인 구현** (`kccl_plugin_gpu.cpp:525`)

P2P(NVLink/PCIe) 채널이 활성화된 경우:
```cpp
// cudaDeviceEnablePeerAccess가 완료된 채널
cudaMemcpyPeer(remote_buf->ptr, ch->peer_dev,
               local_buf->ptr,  src_dev, size);
// 동기(synchronous) 호출 — L2 캐시 무효화 보장
```

P2P가 없는 경우:
```cpp
cudaMemcpyAsync(remote_buf->ptr, local_buf->ptr,
                size, cudaMemcpyDefault, cuda_stream);
```

> **왜 `cudaMemcpyPeer`를 동기로 쓰는가?**
> `cudaMemcpyPeerAsync`는 DRAM에만 쓰고 목적지 GPU의 L2 캐시를 무효화하지 않습니다.
> 4 MB 이상 전송에서 이전 데이터가 L2에 남아 reduce 결과가 오염될 수 있어,
> 무효화를 보장하는 동기 버전을 사용합니다 (`kccl_plugin_gpu.cpp:549` 주석 참조).

---

### 2.2 get — 원격 → 로컬 pull 읽기

**역할**: 원격 rank의 버퍼를 로컬 버퍼로 읽어옵니다.
"내가 상대방 메모리를 가져온다"는 pull 방향의 전송입니다.

**함수 시그니처** (`kccl_primitives.h:73`)
```c
typedef kccl_result_t (*kccl_get_fn)(
    kccl_channel_t  channel,
    int             src_rank,   // 소스 rank
    kccl_buffer_t*  local_buf,  // 수신할 로컬 버퍼
    kccl_buffer_t*  remote_buf, // 원격 소스 버퍼
    size_t          size,
    kccl_stream_t   stream
);
```

**CPU 플러그인 구현** (`kccl_plugin_cpu.c:301`)
```c
memcpy(local_buf->ptr, remote_buf->ptr, size);
```

**GPU 플러그인 구현** (`kccl_plugin_gpu.cpp:571`)

P2P 채널 활성화 시:
```cpp
cudaMemcpyPeerAsync(local_buf->ptr,  dst_dev,
                    remote_buf->ptr, ch->peer_dev, size, cuda_stream);
```

> **put vs get 차이**:
> - `put`: 내가 상대방 버퍼에 씀 (쓰는 쪽이 주도권)
> - `get`: 내가 상대방 버퍼를 읽어옴 (읽는 쪽이 주도권)
>
> Ring AllReduce에서는 `put`만 사용합니다. 송신자가 능동적으로 다음 rank의 수신 버퍼에
> 쓰는 방식이 파이프라인 중첩에 유리하기 때문입니다.
> `get`은 파라미터 서버 패턴이나 특수 pull 기반 알고리즘에 활용됩니다.

---

### 2.3 signal — 완료 알림 전송

**역할**: "데이터 전송이 완료되었다"는 알림을 원격 peer의 세마포어에 전송합니다.
세마포어 카운터를 1 증가시켜 상대방이 `wait`에서 깨어날 수 있게 합니다.

**함수 시그니처** (`kccl_primitives.h:93`)
```c
typedef kccl_result_t (*kccl_signal_fn)(
    kccl_channel_t   channel,
    int              dst_rank,  // 알림받을 rank
    kccl_semaphore_t sem,       // 원격 세마포어 핸들
    kccl_stream_t    stream
);
```

**CPU 플러그인 구현** (`kccl_plugin_cpu.c:319`)
```c
cpu_semaphore_t* s = (cpu_semaphore_t*)sem;
atomic_fetch_add_explicit(&s->value, 1, memory_order_release);
// release 메모리 오더: 이전의 모든 메모리 쓰기가 시그널 이전에 보임을 보장
```

`sem`이 공유 메모리(`/dev/shm`)에 위치한 `atomic_uint_fast64_t`이므로,
다른 프로세스/스레드에서도 원자적으로 카운터를 증가시킬 수 있습니다.

**GPU 플러그인 구현** (`kccl_plugin_gpu.cpp:605`)
```cpp
// 1단계: GPU 연산(put, CUDA 커널)이 완전히 끝났음을 보장
if (ch->p2p_enabled)
    cudaStreamSynchronize(ch->channel_stream);
else
    cudaDeviceSynchronize();

// 2단계: CPU atomic으로 세마포어 증가
s->value_ptr->fetch_add(1, std::memory_order_release);
```

> **핵심 설계**: GPU `put`(cudaMemcpyPeer)이 완료된 후에야 signal을 보내야
> 수신 측이 `wait` 해제 후 데이터를 안전하게 읽을 수 있습니다.
> signal 내부에서 stream sync를 수행하므로, 알고리즘 코드에서 별도로 sync를 호출할 필요가 없습니다.

---

### 2.4 wait — 완료 대기 폴링

**역할**: 로컬 세마포어가 기대값에 도달할 때까지 블로킹합니다.
"상대방이 signal을 보낼 때까지 대기"합니다.

**함수 시그니처** (`kccl_primitives.h:113`)
```c
typedef kccl_result_t (*kccl_wait_fn)(
    kccl_channel_t   channel,
    int              src_rank,      // 신호를 기다리는 rank (정보용)
    kccl_semaphore_t sem,           // 폴링할 로컬 세마포어
    uint64_t         expected,      // 도달 기대값
    uint64_t         timeout_us,    // 타임아웃 (0 = 무한)
    kccl_stream_t    stream
);
```

**CPU 플러그인 구현** (`kccl_plugin_cpu.c:334`)
```c
for (;;) {
    uint64_t cur = atomic_load_explicit(&s->value, memory_order_acquire);
    if (cur >= expected) return KCCL_SUCCESS;

    // 타임아웃 체크 (기본 30초)
    if (timeout_us > 0) { ... if (elapsed >= timeout_us) return KCCL_ERR_TIMEOUT; }

    sched_yield(); // CPU 독점 방지
}
```

**GPU 플러그인 구현** (`kccl_plugin_gpu.cpp:631`)
```cpp
while (s->value_ptr->load(std::memory_order_acquire) < expected) {
    // 부호 있는 연산으로 ns wrap-around 올바르게 처리
    int64_t elapsed_ns = (int64_t)(ts.tv_sec - ts0.tv_sec) * 1000000000LL
                       + (int64_t)ts.tv_nsec - (int64_t)ts0.tv_nsec;
    if ((uint64_t)(elapsed_ns / 1000LL) >= timeout_us) return KCCL_ERR_TIMEOUT;
    sched_yield();
}
```

> **recv_counter 패턴**: `wait`의 `expected` 값은 `comm->recv_counter`를 단조 증가시키며 결정됩니다.
> 같은 rank 쌍 간에 여러 번 signal/wait를 교환할 때 순서를 보장하는 핵심 메커니즘입니다.
> ```c
> comm->recv_counter++;
> ops->wait(channel, peer, comm->semaphores[rank],
>           comm->recv_counter, KCCL_WAIT_TIMEOUT_US, stream);
> ```

---

### 2.5 read — 오프셋 기반 원격 읽기

**역할**: 등록된 원격 메모리 영역에서 **바이트 오프셋**을 지정하여 읽습니다.
파라미터 서버 패턴처럼 대형 공유 메모리의 특정 위치를 선택적으로 읽을 때 사용합니다.

**함수 시그니처** (`kccl_primitives.h:136`)
```c
typedef kccl_result_t (*kccl_read_fn)(
    kccl_channel_t  channel,
    int             src_rank,
    kccl_buffer_t*  local_buf,
    kccl_buffer_t*  remote_buf,
    size_t          offset,  // ← put/get에 없는 오프셋 파라미터
    size_t          size,
    kccl_stream_t   stream
);
```

**CPU 플러그인 구현** (`kccl_plugin_cpu.c:367`)
```c
// 오프셋 범위 검증 후 복사
if (offset + size > remote_buf->size) return KCCL_ERR_INVALID_ARGUMENT;
memcpy(local_buf->ptr, (char*)remote_buf->ptr + offset, size);
```

**GPU 플러그인 구현** (`kccl_plugin_gpu.cpp:662`)
```cpp
cudaMemcpyAsync(local_buf->ptr,
                (char*)remote_buf->ptr + offset,
                size, cudaMemcpyDefault, get_stream(stream));
```

> **put vs read 차이**:
> `put`은 전체 버퍼를 대상으로 미리 교환된 포인터에 씁니다.
> `read`는 오프셋을 지정해 대형 등록 메모리 영역의 부분을 가져옵니다.
> 현재 집합통신 알고리즘들은 `put` 기반으로 구현되어 있으며,
> `read`는 향후 파라미터 서버 또는 원격 스크래치패드 접근에 활용될 예정입니다.

---

### 2.6 write — 오프셋 기반 원격 쓰기

**역할**: 등록된 원격 메모리 영역의 특정 **오프셋 위치에 쓰기**.
`put`이 전체 버퍼 교환이라면, `write`는 바이트 단위 오프셋 제어가 가능한 세밀한 쓰기입니다.

**CPU 플러그인 구현** (`kccl_plugin_cpu.c:388`)
```c
if (offset + size > remote_buf->size) return KCCL_ERR_INVALID_ARGUMENT;
memcpy((char*)remote_buf->ptr + offset, local_buf->ptr, size);
```

**GPU 플러그인 구현** (`kccl_plugin_gpu.cpp:686`)
```cpp
cudaMemcpyAsync((char*)remote_buf->ptr + offset,
                local_buf->ptr,
                size, cudaMemcpyDefault, get_stream(stream));
```

> **put vs write 요약**:
>
> | 항목 | put | write |
> |------|-----|-------|
> | 오프셋 지정 | 없음 (전체 버퍼) | 있음 (바이트 단위) |
> | 주요 용도 | Ring 집합통신 청크 전송 | 파라미터 서버, RDMA 스타일 쓰기 |
> | 사용 알고리즘 | AllReduce, AllGather, ReduceScatter 등 | 현재 미사용 (확장용) |

---

### 2.7 reduce — 원소 단위 리덕션

**역할**: `dst_buf[i] = dst_buf[i] op src_buf[i]` 를 모든 원소에 대해 수행합니다.
SUM / PROD / MAX / MIN / AVG 연산을 지원합니다.

**함수 시그니처** (`kccl_primitives.h:186`)
```c
typedef kccl_result_t (*kccl_reduce_fn)(
    kccl_channel_t   channel,
    int              dst_rank,  // -1: local, 특정값: inter-device
    kccl_buffer_t*   dst_buf,   // 누산 버퍼 (in-place 수정)
    kccl_buffer_t*   src_buf,   // 입력 버퍼
    size_t           count,
    kccl_dtype_t     dtype,
    kccl_reduce_op_t op,
    kccl_stream_t    stream
);
```

**CPU 플러그인 구현** (`kccl_plugin_cpu.c:409`)
```c
// 데이터 타입별 분기 + 연산별 분기 (스칼라 루프)
// 예: FLOAT32 + SUM
float* d = (float*)dst_buf->ptr;
const float* s = (const float*)src_buf->ptr;
for (size_t i = 0; i < count; i++) d[i] += s[i];
```

INT8, INT32, INT64, FLOAT32, FLOAT64를 모두 지원합니다.
AVG는 SUM과 동일하게 처리하며, 집합통신 완료 후 `1/N` 스케일링을 후처리로 적용합니다. 스케일링은 FLOAT32/FLOAT64에만 적용하고(정수형은 합), 호스트에서 하므로 GPU 통신자에서는 `KCCL_ERR_NOT_SUPPORTED`를 반환합니다.

**GPU 플러그인 구현** (`kccl_plugin_gpu.cpp:709`)

포인터가 GPU 메모리인 경우 → CUDA 커널:
```cpp
// 데이터 타입 + 연산 조합에 따라 템플릿 커널 실행
// 예: FLOAT32 + SUM
reduce_sum_kernel<float><<<BLOCKS, 256, 0, stream>>>(
    (float*)dst, (const float*)src, count);
```

커널 종류: `reduce_sum_kernel`, `reduce_prod_kernel`, `reduce_max_kernel`, `reduce_min_kernel`

FP16 / BF16 MAX·MIN은 GPU 내장 인트린식 사용:
```cpp
__global__ void reduce_max_fp16_kernel(__half* dst, const __half* src, size_t n) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __hmax(dst[i], src[i]);  // cuda_fp16.h 인트린식
}
```

> **reduce 프리미티브 vs cpu_local_reduce**:
> `kccl_collectives.c`에는 `cpu_local_reduce()`라는 내부 함수도 있습니다.
> GPU 경로에서는 `ops->reduce()`(CUDA 커널)를 호출하고,
> CPU 경로에서는 코어 파일 내부의 `cpu_local_reduce()`를 직접 호출합니다.
> 플러그인의 `reduce` 프리미티브는 주로 GPU에서 디바이스 포인터를 처리할 때 필요합니다.

---

### 2.8 broadcast — 루트 → 전체 전파

**역할**: `root_rank`의 버퍼 데이터를 다른 모든 rank에 전달합니다.

**함수 시그니처** (`kccl_primitives.h:209`)
```c
typedef kccl_result_t (*kccl_broadcast_fn)(
    kccl_channel_t  channel,
    int             root_rank,
    kccl_buffer_t*  buf,    // root: 송신 버퍼 / 비-root: 수신 버퍼
    size_t          count,
    kccl_dtype_t    dtype,
    kccl_stream_t   stream
);
```

**CPU 플러그인 구현** (`kccl_plugin_cpu.c:451`)
```c
// CPU 플러그인 자체는 no-op
// 멀티 랭크 orchestration은 L3(kccl_collectives.c)의 kccl_broadcast()가 담당
return KCCL_SUCCESS;
```

**GPU 플러그인 구현** (`kccl_plugin_gpu.cpp:762`)
```cpp
// gpu_put을 self-loopback으로 호출 (단일 GPU 내 채널용)
return gpu_put(channel, -1, &src, &dst, nbytes, stream);
```

> CPU 플러그인에서 `broadcast` 프리미티브가 no-op인 이유:
> L3의 `kccl_broadcast()`가 먼저 `comm->ops->broadcast`를 확인하고,
> 구현이 있으면 플러그인에 위임하고, 없거나 단순 구현이면
> `put + signal + wait` 조합으로 직접 처리합니다 (`kccl_collectives.c:719`).

---

## 3. Collective 알고리즘 구현 상세

> 모든 알고리즘은 `kccl_collectives.c`에 구현되어 있으며,
> 플러그인의 8 프리미티브만 사용하여 하드웨어 독립적으로 작동합니다.

### 3.1 AllReduce

**기능**: 모든 rank의 데이터를 리덕션하여 결과를 모든 rank에 배포합니다.

#### 알고리즘 선택 기준 (`kccl_collectives.c:576`)

```
AllReduce 알고리즘 선택:
  ┌─────────────────────────────────────────────────────────────┐
  │ CPU + 메시지 크기 < 128KB + rank 수 = 2의 거듭제곱          │
  │  → Recursive Halving-Doubling (레이턴시 최적, O(log N) 스텝) │
  ├─────────────────────────────────────────────────────────────┤
  │ 그 외 모든 경우 (GPU 포함, 대용량 메시지, 홀수 rank)         │
  │  → Ring AllReduce (대역폭 최적, 2*(N-1)/N 대역폭 활용)       │
  └─────────────────────────────────────────────────────────────┘
```

---

#### Ring AllReduce 상세 (`kccl_allreduce_ring`)

**기본 구조**: 4개 rank (0→1→2→3→0) 링을 예시로 설명합니다.

```
링 방향: rank r → (r+1)%N 으로 전송
         rank r ← (r-1+N)%N 으로 수신
```

**사전 조건**: `kccl_comm_register_peer_buf` 또는 `kccl_comm_exchange_peer_info`로
모든 peer의 수신 버퍼 포인터(`comm->peer_bufs[peer]`)가 등록되어 있어야 합니다.

**사전 배리어** (Pre-barrier, `kccl_collectives.c:202`):
```
목적: sendbuf에서 work 버퍼로 복사가 완료된 후에만 RS가 시작되도록 보장
방식: recursive-doubling signal/wait (데이터 없음)
이유: in-place AllReduce(sendbuf == recvbuf)에서 빠른 rank의 RS PUT이
      느린 rank의 work 초기화를 덮어쓰는 race condition 방지
```

**Phase 1: ReduceScatter (N-1 스텝)**

각 스텝 s (s = 0, 1, ..., N-2):
```
send_chunk = (rank - s + N) % N      ← 내가 현재 보내는 청크 번호
recv_chunk = (rank - s - 1 + N) % N  ← 내가 받고 누적할 청크 번호

동작 순서:
  1. RING_PUT: work[send_chunk] → peer_next.recvbuf[send_chunk]
     (내 work 청크를 다음 rank의 recvbuf에 씀)

  2. RING_SYNC: 
     a. stream_sync() — GPU 비동기 연산 완료 대기
     b. signal(peer_next)  ← 다음 rank에게 "데이터 준비 완료" 알림
     c. recv_counter++
     d. wait(peer_prev, recv_counter) ← 이전 rank의 신호 대기

  3. reduce: work[recv_chunk] += recvbuf[recv_chunk]
     (peer_prev가 PUT한 데이터를 work에 누적)
```

N-1 스텝 후 상태:
```
rank 0: work[1]에 chunk1의 완전한 reduced 결과 보유
rank 1: work[2]에 chunk2의 완전한 reduced 결과 보유
rank 2: work[3]에 chunk3의 완전한 reduced 결과 보유
rank 3: work[0]에 chunk0의 완전한 reduced 결과 보유
my_chunk = (rank + 1) % N
```

**Phase 2: AllGather (N-1 스텝)**

```
먼저: work[my_chunk]를 recvbuf[my_chunk]에 복사

각 스텝 s (s = 0, 1, ..., N-2):
  send_chunk = (rank + 1 - s + N) % N

동작 순서:
  1. RING_PUT: recvbuf[send_chunk] → peer_next.recvbuf[send_chunk]
     (이미 reduced된 청크를 다음 rank에 전달)

  2. RING_SYNC: signal + wait

  (* reduce 없음 — 이미 완전히 reduced된 데이터이므로 그대로 배치)
```

N-1 스텝 후: 모든 rank의 recvbuf에 전체 reduced 결과가 완성됩니다.

**사용 프리미티브 요약**:
```
put     : ReduceScatter와 AllGather 청크 전송
signal  : 각 스텝 후 다음 rank에게 전송 완료 알림
wait    : 이전 rank의 전송 완료를 대기
reduce  : ReduceScatter 각 스텝의 누적 (GPU: CUDA 커널, CPU: 스칼라 루프)
```

---

#### Recursive Halving-Doubling 상세 (`kccl_allreduce_rh`)

**적용 조건**: CPU + 128KB 미만 + rank 수가 2의 거듭제곱

O(log N) 스텝으로 AllReduce를 완성합니다.
4개 rank 예시: 2스텝이면 완료.

**Phase 1: Recursive Halving — ReduceScatter**

스텝 k에서 peer = rank XOR mask (mask = N/2, N/4, ..., 1):

```
예시 (rank=0, N=4):
  스텝 1 (mask=2): peer = 0 XOR 2 = 2
  스텝 2 (mask=1): peer = 0 XOR 1 = 1

각 스텝 내부:
  1. save: tmp[my_off..] = recvbuf[my_off..]  (내 절반을 임시 저장)
     이유: peer의 PUT이 recvbuf[my_off]를 덮어쓰기 전에 보호

  2. mini-barrier (signal + wait):
     모든 rank의 save가 완료된 후에만 PUT을 시작 (race-free 보장)

  3. put: recvbuf[peer_off..] → peer.recvbuf[peer_off..]
     (내 절반 중 peer의 담당 부분을 peer에게 전달)

  4. signal + wait: PUT 완료 동기화

  5. reduce: recvbuf[my_off..] op= tmp[my_off..]
     (peer가 PUT한 데이터: recvbuf[my_off])
     (내 원본:              tmp[my_off]   )
     → recvbuf[my_off]에 two-way reduction 결과 누적
```

log2(N) 스텝 후: 각 rank가 전체 데이터 중 자신 담당 구간의 완전히 reduced된 결과를 보유합니다.

**Phase 2: Recursive Doubling — AllGather**

RS 스텝을 역순으로 반복, PUT + signal/wait만 수행:
```
각 스텝 s (nsteps-1 → 0):
  peer, my_off, my_cnt = steps[s]에서 복원

  put: recvbuf[my_off..] → peer.recvbuf[my_off..]
  signal + wait

  (* reduce 없음 — 이미 reduced된 청크를 그대로 전달)
```

**사용 프리미티브 요약**:
```
put     : Phase1 절반 교환 + Phase2 청크 교환
signal  : 각 단계 동기화 (mini-barrier 포함)
wait    : 각 단계 동기화
```

---

### 3.2 AllGather

**기능**: 각 rank가 고유 데이터를 기여하고, 모든 rank가 전체 데이터를 수집합니다.
입력: 각 rank에 `count`개 원소 → 출력: 각 rank의 `recvbuf`에 `nranks * count`개 원소

**알고리즘**: Ring (`kccl_allgather`, `kccl_collectives.c:591`)

```
초기화:
  recvbuf[rank * chunk .. (rank+1)*chunk) = sendbuf (자신의 데이터 배치)

Ring 전송 (N-1 스텝):
  send_chunk = (rank - step + N) % N

  각 스텝:
    1. put: recvbuf[send_chunk] → peer_next.recvbuf[send_chunk]
    2. signal(peer_next) + wait(peer_prev)

  (* reduce 없음 — 각 rank의 데이터는 고유하므로 덮어쓰기만)
```

**사용 프리미티브 요약**:
```
put    : 각 청크를 링을 따라 전달
signal : 전송 완료 알림
wait   : 수신 완료 대기
```

**AllReduce와의 관계**:
Ring AllReduce의 Phase 2가 바로 AllGather입니다.
AllReduce = ReduceScatter + AllGather.

---

### 3.3 ReduceScatter

**기능**: 모든 rank의 데이터를 합산한 후, 각 rank는 자신 담당 청크만 수신합니다.
입력: 각 rank에 `nranks * count`개 원소 → 출력: 각 rank에 `count`개 원소 (reduced)

**알고리즘**: Ring (`kccl_reducescatter`, `kccl_collectives.c:635`)

```
초기화:
  work = sendbuf 복사본 (누산기)
  recv_area = 수신 임시 영역

Ring 전송 (N-1 스텝):
  send_chunk = (rank - step + N) % N
  recv_chunk = (rank - step - 1 + N) % N

  각 스텝:
    1. put: work[send_chunk] → peer_next.recvbuf[send_chunk]
    2. signal(peer_next) + wait(peer_prev)
    3. reduce: work[recv_chunk] += recv_area[recv_chunk]
       (peer_prev가 PUT한 데이터를 누적)

최종: my_chunk = (rank + 1) % N
  recvbuf[:] = work[my_chunk]
```

**사용 프리미티브 요약**:
```
put    : 각 청크를 링을 따라 전달
signal : 전송 완료 알림
wait   : 수신 완료 대기
reduce : 각 스텝에서 peer 데이터 누적
```

---

### 3.4 Broadcast

**기능**: `root` rank의 버퍼 데이터를 모든 다른 rank에 전달합니다.

**알고리즘**: 플러그인 우선, 없으면 flat broadcast (`kccl_broadcast`, `kccl_collectives.c:712`)

```
플러그인이 broadcast 프리미티브를 구현한 경우:
  → 플러그인에 위임 (하드웨어 최적화 broadcast 사용)

플러그인 구현 없는 경우 (flat broadcast):

  if rank == root:
    for each dst in 0..N-1 (dst != root):
      put: buf → peer_bufs[dst]  (모든 peer에 직접 PUT)
      signal(dst)

  else (비-root rank):
    recv_counter++
    wait(root, recv_counter)  (root의 signal 대기)
```

**사용 프리미티브 요약**:
```
put     : root → 각 비-root로 데이터 전달
signal  : root가 전송 완료 알림
wait    : 비-root가 수신 완료 대기
broadcast : (플러그인이 지원하는 경우) 하드웨어 최적화 broadcast
```

> **현재 구현의 특성**: flat broadcast는 root에서 N-1개의 PUT을 순차 발행합니다.
> 트리 기반 broadcast(binary tree)가 레이턴시 측면에서 유리하지만,
> 단순 구현으로 정확성을 우선시하고 있습니다.
> README에 "Binary-tree Broadcast"로 명시된 것은 향후 최적화 목표입니다.

---

### 3.5 Reduce

**기능**: 모든 rank의 데이터를 합산하여 결과를 `root` rank에만 전달합니다.

**알고리즘** (`kccl_reduce`, `kccl_collectives.c:758`)

```
비-root rank:
  recv_counters[root]++
  wait(root, recv_counters[root])  (root의 차례 허락 대기)
  put: sendbuf → root.peer_bufs[root]
       (root의 recvbuf에 직접 PUT)
  signal(root)

root rank:
  scratch_ptr = sendbuf 복사본  (root 자신의 데이터 보관)

  for each src in 0..N-1 (src != root):
    signal(src)  (src에게 차례 허락)
    recv_counters[src]++
    wait(src, recv_counters[src])  (src의 PUT 완료 대기)
    reduce: scratch_ptr op= recvbuf  (수신된 데이터 누적)

  recvbuf = scratch_ptr  (최종 결과 반환)
```

**사용 프리미티브 요약**:
```
put    : 비-root → root로 데이터 전달
signal : root가 비-root에게 차례 허락, 비-root가 전송 완료 알림
wait   : 비-root가 차례를 대기, root가 각 비-root의 전송 완료를 순차 대기
reduce : root가 수신 데이터를 scratch_ptr에 누적 (cpu_local_reduce)
```

> **성능 특성**: 모든 비-root가 root의 같은 recvbuf에 PUT하므로, root가
> 한 번에 한 rank에게만 차례를 주고 누적한 뒤 다음 rank로 넘어갑니다.
> 전송이 순차적이라 rank 수에 비례해 느려집니다.

---

### 3.6 AllToAll

**기능**: 각 rank가 모든 다른 rank에 고유 청크를 전달하고, 모든 rank로부터 고유 청크를 수신합니다.

**알고리즘**: 페어와이즈 교환 (`kccl_alltoall`)

```
진입:
  count == 0 이면 바로 성공
  모든 rank의 윈도가 nranks * chunk 이상인지 확인 (모든 윈도 크기를 아는 rank는
    부족하면 함께 실패. 자기 윈도를 등록하지 않은 rank는 자기 크기를 확인하지 못하고,
    peer가 실패하면 timeout으로 끝난다)
  GPU에서 recvbuf 가 윈도가 아니면 KCCL_ERR_NOT_SUPPORTED
  barrier  (peer가 이전 집합통신에서 아직 윈도를 읽고 있을 수 있음)

전송:
  for step in 1..N-1:
    peer = (rank + step) % N
    put: sendbuf[peer * chunk] → peer.window[rank * chunk]
    signal(peer)            (플러그인이 지원하면 signal_post: put 완료를 기다리지 않고 발행)
    step == 1 이면 자기 청크 복사: sendbuf[rank] → recvbuf[rank]  (호출 스레드, 전송과 겹침)
    pairwise 모드면 wait(rank - step)

  signal_post를 쓴 경우 발행한 peer마다 flush  (반환 후 sendbuf를 읽지 않도록)

수신:
  아직 기다리지 않은 peer 마다 wait  (pairwise 모드에서는 이미 모두 기다림)
  recvbuf 가 윈도가 아니면 peer 청크를 윈도에서 recvbuf 로 복사
```

**pairwise 모드**: 3 rank 이상이고 플러그인이 signal을 post하며 청크가
`KCCL_ALLTOALL_PAIRWISE_MIN`(기본 1 MiB) 이상이면, step마다 한 peer에서만 받도록
`rank - step`의 signal을 기다린 뒤 다음 step으로 넘어간다. 한 포트에 여러 송신자가
몰리는 incast를 피하지만, 임계값 근처 크기에서는 10% 정도 느려질 수 있다. `0`이면 끈다.

**사용 프리미티브 요약**:
```
put         : 각 peer에 해당 청크 전달
signal      : 각 peer에 전송 완료 알림 (가능하면 signal_post)
flush       : signal_post로 발행한 peer마다 한 번
wait        : 각 peer로부터 수신 완료 대기
```

---

### 3.7 Barrier

**기능**: 모든 rank가 이 지점에 도달할 때까지 블로킹합니다. 데이터 전송은 없습니다.

**알고리즘**: Recursive Doubling, signal/wait만 사용 (`kccl_barrier`, `kccl_collectives.c:864`)

```
for mask in [1, 2, 4, ..., 최대 rank 미만]:
  peer = rank XOR mask
  if peer >= nranks: continue

  signal(peer)      ← peer에게 "나 도착했다" 알림
  recv_counter++
  wait(peer, recv_counter)  ← peer가 도착할 때까지 대기
```

**사용 프리미티브 요약**:
```
signal : 각 peer에 도달 알림
wait   : 각 peer의 도달 대기
(put / reduce 없음 — 데이터 전송 불필요)
```

> **Barrier vs AllReduce 내 barrier**:
> `kccl_allreduce_ring`의 pre-barrier와 `kccl_barrier`는 동일한 recursive-doubling 패턴을 사용합니다.
> 차이는 AllReduce pre-barrier는 `comm->semaphores[pb]` 핸들을 직접 참조하는 반면,
> `kccl_barrier`는 `comm->semaphores[peer]`를 참조한다는 것입니다.

---

## 4. put·signal·wait 협력 패턴

KCCL의 모든 집합통신 알고리즘은 다음 기본 패턴을 반복 사용합니다.

```
[송신 rank r]                         [수신 rank r+1]
    │                                       │
    │  put(work → peer_next.recvbuf)        │
    │──────────────────────────────────────▶│  recvbuf에 데이터 기록
    │                                       │
    │  stream_sync()                        │
    │  signal(peer_next.semaphore)          │  세마포어.value += 1
    │──────────────────────────────────────▶│
    │                                       │  (spin-poll)
    │                                       │  wait(my_semaphore, expected)
    │                                       │  ← 세마포어.value >= expected
    │                                       │
    │  wait(my_semaphore, expected)         │  reduce(work[recv] += recvbuf[recv])
    │  ← peer_prev가 signal해 줄 때까지     │
```

**`comm->recv_counter`의 역할**:
```c
// 스텝마다 단조 증가하는 기대값
comm->recv_counter++;
ops->wait(channel, peer, comm->semaphores[rank],
          comm->recv_counter,  // 이번 스텝에서 기대하는 값
          KCCL_WAIT_TIMEOUT_US, stream);
```

동일한 rank 쌍 간에 N번의 signal/wait가 발생하더라도,
기대값이 매번 1씩 증가하므로 각 단계의 순서가 정확히 보장됩니다.

---

## 5. 플러그인별 구현 비교 요약

| Primitive | CPU 플러그인 | GPU 플러그인 |
|-----------|-------------|-------------|
| **put** | `memcpy(remote, local, size)` | P2P: `cudaMemcpyPeer(동기)`<br>비P2P: `cudaMemcpyAsync` |
| **get** | `memcpy(local, remote, size)` | P2P: `cudaMemcpyPeerAsync`<br>비P2P: `cudaMemcpyAsync` |
| **signal** | `atomic_fetch_add(sem, 1, release)` | CUDA 동기화 후<br>`std::atomic::fetch_add(1, release)` |
| **wait** | spin-poll `atomic_load(acquire)`<br>+ `sched_yield()` | spin-poll `atomic.load(acquire)`<br>+ `sched_yield()` |
| **read** | `memcpy(local, remote+offset, size)` | `cudaMemcpyAsync(local, remote+offset, ...)` |
| **write** | `memcpy(remote+offset, local, size)` | `cudaMemcpyAsync(remote+offset, local, ...)` |
| **reduce** | 스칼라 루프 (dtype별 분기) | GPU 디바이스 포인터: CUDA 커널<br>CPU 포인터: 스칼라 루프 fallback |
| **broadcast** | no-op (L3에 위임) | `gpu_put` self-loopback |
| **메모리** | POSIX shm (peer 접근용)<br>mmap 익명 (로컬용) | `cudaMalloc`/`cudaMallocHost`<br>+ `cudaIpcGetMemHandle` |
| **세마포어** | `atomic_uint_fast64_t`<br>intra-process: 힙<br>inter-process: POSIX shm | `std::atomic<uint64_t>`<br>intra-process: 힙<br>inter-process: POSIX shm |
| **채널** | 구조체 포인터만 (peer shm 주소) | `cudaDeviceEnablePeerAccess`<br>+ `cudaStreamNonBlocking` |

### 새 가속기 플러그인 개발 시 대체 포인트

```
put/get   → 자사 SDK의 DMA/RDMA 전송 API
signal    → 자사 sync primitive 후 atomic 증가
wait      → spin-poll 또는 자사 interrupt-based wait
reduce    → 자사 가속기의 벡터 연산 유닛
read/write→ 오프셋 RDMA 또는 DMA scatter-gather
```

집합통신 알고리즘(`kccl_collectives.c`)은 수정 없이 재사용 가능하며,
플러그인의 8개 함수 포인터만 구현하면 됩니다.
