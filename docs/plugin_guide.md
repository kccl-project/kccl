# KCCL 플러그인 개발 가이드

**대상 독자:** 새로운 가속기 플러그인을 개발하는 개발자  
**버전:** KCCL 1.0.0  

---

## 목차

1. [아키텍처 개요](#1-아키텍처-개요)
2. [플러그인 인터페이스 구조](#2-플러그인-인터페이스-구조)
3. [8 Primitive 구현 명세](#3-8-primitive-구현-명세)
4. [라이프사이클 및 메모리 관리 명세](#4-라이프사이클-및-메모리-관리-명세)
5. [완전한 플러그인 스캐폴드 (복사 후 수정)](#5-완전한-플러그인-스캐폴드)
6. [빌드 통합](#6-빌드-통합)
7. [테스트 방법](#7-테스트-방법)
8. [성능 튜닝 체크리스트](#8-성능-튜닝-체크리스트)
9. [트러블슈팅](#9-트러블슈팅)

---

## 1. 아키텍처 개요

```
┌──────────────────────────────────────────────────────────┐
│  AI Framework  (PyTorch / vLLM / 사용자 앱)              │
├──────────────────────────────────────────────────────────┤
│  L4 CCL API · L3 CCL Algorithm · L2 Abstraction Framework│
│      kccl_allreduce / kccl_allgather / kccl_broadcast …  │
│      → 8 primitive 조합으로 구현된 하드웨어 독립 알고리즘  │
├────────────┬─────────────┬─────────────────────┬─────────┤
│  L1 Plugin │  CPU        │  GPU                │ 신규    │
│  (이 가이드)│  (레퍼런스) │ 노드 내: CUDA P2P   │ 가속기  │
│            │             │ 노드 간: IB RDMA    │         │
├────────────┼─────────────┼─────────────────────┼─────────┤
│ Vendor SDK │  libc       │  CUDA / libibverbs  │가속기SDK│
├────────────┴─────────────┴─────────────────────┴─────────┤
│  Hardware      CPU / GPU (+ IB NIC) / 신규 가속기        │
└──────────────────────────────────────────────────────────┘
```

**핵심 원칙:** L2/L3(프레임워크·알고리즘)는 L1 플러그인이 8 primitive를 어떻게 구현했는지 알지 못한다.  
플러그인이 `kccl_plugin_ops_t`의 함수 포인터 테이블만 올바르게 채우면 Ring AllReduce, AllGather 등 모든 알고리즘이 자동으로 동작한다.

### L3 → L1 호출 흐름 (Ring AllReduce 예시)

```
kccl_allreduce()                   ← L4 공개 API
  └─ ring_allreduce() [collectives.c]
       │
       ├─ Phase 1: ReduceScatter
       │    for step in 0..nranks-2:
       │      ops->put(ch, send_to, local, remote, size, stream)
       │      ops->signal(ch, send_to, sem, stream)
       │      ops->wait(ch, recv_from, sem, expected, timeout, stream)
       │      ops->reduce(ch, rank, dst, src, count, dtype, op, stream)
       │
       └─ Phase 2: AllGather
            for step in 0..nranks-2:
              ops->put(ch, send_to, local, remote, size, stream)
              ops->signal(ch, send_to, sem, stream)
              ops->wait(ch, recv_from, sem, expected, timeout, stream)
```

---

## 2. 플러그인 인터페이스 구조

플러그인은 `kccl_plugin_ops_t` 구조체 하나를 채워서 반환하는 함수를 export한다.

```c
// include/kccl/kccl_primitives.h

typedef struct kccl_plugin_ops_s {
    /* 메타데이터 */
    const char*         name;          // "cpu", "gpu", "myaccel" 등
    const char*         version;       // "1.0.0"
    kccl_device_type_t  device_type;   // kccl_types.h 의 kccl_device_type_t 값

    /* 라이프사이클 */
    kccl_result_t (*init)(kccl_config_t* cfg);
    kccl_result_t (*finalize)(void);

    /* 메모리 관리 */
    kccl_result_t (*mem_alloc)(...);
    kccl_result_t (*mem_free)(...);
    kccl_result_t (*mem_register)(...);
    kccl_result_t (*mem_deregister)(...);

    /* 채널 관리 */
    kccl_result_t (*channel_create)(...);
    kccl_result_t (*channel_destroy)(...);

    /* 8 Primitives */
    kccl_put_fn       put;
    kccl_get_fn       get;
    kccl_signal_fn    signal;
    kccl_wait_fn      wait;
    kccl_read_fn      read;
    kccl_write_fn     write;
    kccl_reduce_fn    reduce;
    kccl_broadcast_fn broadcast;

    /* 스트림 동기화 */
    kccl_result_t (*stream_sync)(kccl_stream_t stream);

    /* 세마포어 관리 */
    kccl_result_t (*sem_create)(...);
    kccl_result_t (*sem_destroy)(...);
    kccl_result_t (*sem_get_value)(...);
} kccl_plugin_ops_t;
```

### 필수 export 심볼

```c
// 파일 어디에서든 반드시 이 이름으로 export
kccl_plugin_ops_t* kccl_plugin_register(void);
```

L2 프레임워크는 `dlopen()` 후 `dlsym(handle, "kccl_plugin_register")`로 이 함수를 찾는다.  
이름이 다르면 플러그인 로드가 실패한다.

### 선택 export 심볼: 확장 (`kccl_plugin_ext`)

```c
const kccl_plugin_ext_t* kccl_plugin_ext(void);   // 없어도 된다
```

`kccl_plugin_ops_t`는 끝에 필드를 붙이면 예전에 빌드된 플러그인과 크기가 달라지므로,
새 hook은 별도 구조체 `kccl_plugin_ext_t`로 제공한다. 코어는 ops 테이블이 들어 있는
라이브러리에서 이 심볼을 찾고, 앞의 `size` 필드로 플러그인이 채운 범위를 확인한다.
심볼이 없으면 기존 경로를 그대로 쓴다.

| 필드 | 의미 |
|------|------|
| `signal_post` | `signal()`과 순서 보장은 같지만(앞선 put이 모두 도착한 뒤 peer에 보임) 발행 즉시 반환한다 |
| `flush` | 해당 peer로 보낸 put이 모두 끝날 때까지 기다린다. 이후 put 원본 버퍼를 재사용할 수 있다 |

둘 다 제공하거나 둘 다 생략한다. 이 확장이 있으면 host ring AllReduce가 piece를
`KCCL_RING_WINDOW`(기본 8)개까지 동시에 전송한다. K-DPU 플러그인이 구현 예시다.

---

## 3. 8 Primitive 구현 명세

각 primitive의 **시맨틱**, **CPU 레퍼런스 구현**, **가속기 플러그인 구현 방향**을 정리한다.  
구현 방향의 `myaccel_*` 호출은 가상의 가속기 SDK(`myaccel_sdk.h`)를 가정한 자리표시자이며, 실제 SDK API로 교체한다.

---

### Primitive 1: `put`

```c
kccl_result_t put(
    kccl_channel_t  channel,   // 채널 핸들 (peer 연결 정보 포함)
    int             dst_rank,  // 목적지 랭크
    kccl_buffer_t*  local_buf, // 소스: 로컬 장치 메모리
    kccl_buffer_t*  remote_buf,// 목적지: 원격 장치 메모리 (등록된 영역)
    size_t          size,      // 전송 바이트 수
    kccl_stream_t   stream     // 비동기 실행 큐 (NULL이면 동기)
);
```

**시맨틱:** 로컬 버퍼를 원격 peer의 메모리에 직접 기록(push). 완료 시점에 원격 메모리에 데이터가 도달해 있어야 한다.

**호출 컨텍스트:**  
Ring AllReduce ReduceScatter/AllGather의 매 step에서 호출된다. 초당 수백~수만 회 호출될 수 있다.

**CPU 레퍼런스:**
```c
// intra-process: remote_buf->ptr이 직접 접근 가능한 경우
memcpy(remote_buf->ptr, local_buf->ptr, size);
```

1 MiB 이상의 put은 `kccl_comm_host_run()`(`kccl.h`)으로 communicator의 host
스레드에 나눠 복사한다. communicator는 `channel_create()`에서 받아 채널에 저장한다.
스레드 수는 `KCCL_HOST_THREADS`(0 또는 1이면 호출 스레드에서 복사) 또는
`num_threads`(0이면 기본값 4)를 따른다. 플러그인은 자체 스레드를 만들지 않는다.

**가속기 플러그인 구현 방향:**
```c
// 같은 노드 내 가속기 간: DMA 엔진 또는 peer-mapped memory write
myaccel_dma_write(
    channel->dev_handle,
    local_buf->ptr,          // src (가속기 로컬 메모리 주소)
    remote_buf->device_addr, // dst (원격 가속기 메모리 주소, 등록 시 획득)
    size,
    stream ? stream->queue : NULL
);

// 노드 간: IB RDMA write
myaccel_rdma_write(channel->rdma_ctx, local_buf->ptr,
                   remote_buf->rkey, remote_buf->remote_addr, size);
```

**구현 시 주의사항:**
- `remote_buf->ptr`이 NULL인 경우: 원격 주소를 `remote_buf->mem_handle`에서 추출해야 한다
- `stream`이 NULL인 경우: 동기 완료 보장 필요
- 반환 시점: 전송 완료(동기) 또는 enqueue 완료(비동기, stream 사용 시)

---

### Primitive 2: `get`

```c
kccl_result_t get(
    kccl_channel_t  channel,
    int             src_rank,   // 소스 랭크
    kccl_buffer_t*  local_buf,  // 목적지: 로컬 장치 메모리
    kccl_buffer_t*  remote_buf, // 소스: 원격 장치 메모리 (등록된 영역)
    size_t          size,
    kccl_stream_t   stream
);
```

**시맨틱:** 원격 peer의 메모리를 로컬 버퍼로 읽어온다(pull). `put`의 반대 방향.

**호출 컨텍스트:**  
`put`보다 드물게 사용된다. AllGather의 pull 변형, 파라미터 fetch 등에 사용.

**CPU 레퍼런스:**
```c
memcpy(local_buf->ptr, remote_buf->ptr, size);
```

**가속기 플러그인 구현 방향:**
```c
// RDMA Read (pull 방식)
myaccel_rdma_read(channel->rdma_ctx,
                  local_buf->ptr,           // dst
                  remote_buf->rkey,         // 원격 메모리 키
                  remote_buf->remote_addr,  // 원격 주소
                  size);
```

---

### Primitive 3: `signal`

```c
kccl_result_t signal(
    kccl_channel_t   channel,
    int              dst_rank,  // 신호를 받을 랭크
    kccl_semaphore_t sem,       // 원격 세마포어 핸들
    kccl_stream_t    stream
);
```

**시맨틱:** 원격 peer의 세마포어를 1 증가시킨다. `put` 완료 후 반드시 호출하여 상대방에게 데이터 도착을 알린다.

**CPU 레퍼런스:**
```c
cpu_semaphore_t* s = (cpu_semaphore_t*)sem;
atomic_fetch_add_explicit(&s->value, 1, memory_order_release);
```

**가속기 플러그인 구현 방향:**
```c
// 방법 1: 세마포어가 공유 메모리에 있는 경우 (intra-node)
// → atomic write to peer's semaphore address

// 방법 2: 세마포어가 원격 노드에 있는 경우 (inter-node)
// → RDMA write to remote semaphore address
myaccel_rdma_write_imm(channel->rdma_ctx,
                       &sem_increment_value, sizeof(uint64_t),
                       remote_sem->rkey, remote_sem->remote_addr);

// 방법 3: 메시지 기반 세마포어
myaccel_send_signal(channel->dev_handle, dst_rank, sem->token);
```

**구현 시 주의사항:**
- `signal`은 반드시 `put`이 완료된 후에 호출되어야 한다. 그래야 `wait` 완료 후 데이터를 안전하게 읽을 수 있다.
- memory_order: signal write는 `release` 시맨틱, wait read는 `acquire` 시맨틱 필요.

---

### Primitive 4: `wait`

```c
kccl_result_t wait(
    kccl_channel_t   channel,
    int              src_rank,    // 신호 발신 랭크 (정보용)
    kccl_semaphore_t sem,         // 로컬 세마포어 (폴링 대상)
    uint64_t         expected,    // 기다릴 값 (누적 카운터)
    uint64_t         timeout_us,  // 타임아웃 (0 = 무한)
    kccl_stream_t    stream
);
```

**시맨틱:** 로컬 세마포어 값이 `expected`에 도달할 때까지 대기. 타임아웃 초과 시 `KCCL_ERR_TIMEOUT` 반환.

**`expected` 의미:**  
Ring AllReduce에서 세마포어는 누적 카운터다. step k에서 `expected = k + 1`.  
AllGather 단계에서는 `expected = (nranks - 1) + k + 1`.

**CPU 레퍼런스:**
```c
for (;;) {
    uint64_t cur = atomic_load_explicit(&s->value, memory_order_acquire);
    if (cur >= expected) return KCCL_SUCCESS;
    if (timeout_us > 0 && elapsed >= timeout_us) return KCCL_ERR_TIMEOUT;
    sched_yield();
}
```

**가속기 플러그인 구현 방향:**
```c
// 방법 1: 가속기 하드웨어 폴링 (가장 효율적)
myaccel_poll_semaphore(sem->hw_handle, expected, timeout_us);

// 방법 2: 이벤트 기반 대기 (interrupt-driven)
myaccel_event_wait(channel->completion_event, timeout_us);

// 방법 3: completion queue 폴링
myaccel_cq_poll(channel->cq, expected, timeout_us);
```

**구현 시 주의사항:**
- `timeout_us = 0`이면 무한 대기. 단, 30초(30,000,000 us) 초과 시 데드락 가능성이 있으므로 디버그 환경에서는 타임아웃을 설정 권장.
- wait 완료 시 해당 세마포어에 대응하는 데이터가 로컬 메모리에 이미 도착해 있음이 보장되어야 한다.

---

### Primitive 5: `read`

```c
kccl_result_t read(
    kccl_channel_t  channel,
    int             src_rank,
    kccl_buffer_t*  local_buf,
    kccl_buffer_t*  remote_buf,
    size_t          offset,     // remote_buf 내 바이트 오프셋
    size_t          size,
    kccl_stream_t   stream
);
```

**시맨틱:** 원격 메모리의 특정 오프셋부터 `size` 바이트를 로컬에 읽어온다. `get`과 유사하나 오프셋 지정이 가능하다.

**사용 패턴:** 파라미터 서버 스타일 접근, scratchpad 랜덤 액세스.

**CPU 레퍼런스:**
```c
memcpy(local_buf->ptr, (char*)remote_buf->ptr + offset, size);
```

**가속기 플러그인 구현 방향:**
```c
myaccel_rdma_read(channel->rdma_ctx,
                  local_buf->device_addr,
                  remote_buf->rkey,
                  remote_buf->remote_addr + offset,
                  size);
```

---

### Primitive 6: `write`

```c
kccl_result_t write(
    kccl_channel_t  channel,
    int             dst_rank,
    kccl_buffer_t*  local_buf,
    kccl_buffer_t*  remote_buf,
    size_t          offset,
    size_t          size,
    kccl_stream_t   stream
);
```

**시맨틱:** 로컬 데이터를 원격 메모리의 특정 오프셋에 기록. `put`과 유사하나 임의 오프셋 지정이 가능하다.

**CPU 레퍼런스:**
```c
memcpy((char*)remote_buf->ptr + offset, local_buf->ptr, size);
```

---

### Primitive 7: `reduce`

```c
kccl_result_t reduce(
    kccl_channel_t   channel,
    int              dst_rank,  // 결과를 저장할 랭크 (로컬 reduce면 자신의 rank)
    kccl_buffer_t*   dst_buf,   // 출력 버퍼 (in-place: src_buf와 겹칠 수 있음)
    kccl_buffer_t*   src_buf,   // 입력 버퍼
    size_t           count,     // 원소 개수
    kccl_dtype_t     dtype,
    kccl_reduce_op_t op,
    kccl_stream_t    stream
);
```

**시맨틱:** `dst_buf[i] = op(dst_buf[i], src_buf[i])` 를 count개 원소에 대해 수행.  
`op`는 SUM / PROD / MAX / MIN / AVG.

**호출 컨텍스트:**  
Ring AllReduce ReduceScatter 단계에서 `put`으로 받은 데이터를 로컬 버퍼에 누적할 때 호출.  
`channel`과 `dst_rank`는 일반적으로 무시하고 순수 로컬 연산으로 구현한다.

**CPU 레퍼런스:**
```c
float* d = (float*)dst_buf->ptr;
const float* s = (const float*)src_buf->ptr;
for (size_t i = 0; i < count; i++) d[i] += s[i];  // SUM 예시
```

**가속기 플러그인 구현 방향:**
```c
// 방법 1: 가속기 벡터 연산 유닛 사용 (가장 빠름)
myaccel_reduce(
    dst_buf->device_addr,
    src_buf->device_addr,
    count, dtype, op,
    stream->queue
);

// 방법 2: 인메모리(PIM) 연산 등 가속기 고유 경로가 있는 경우
// 메모리 내부에서 reduce 수행 → host/가속기 ↔ 메모리 트래픽 최소화
myaccel_inmem_reduce(
    dst_buf->device_addr,
    src_buf->device_addr,
    count, dtype, op
);

// 방법 3: 네트워크 오프로드(DPU / 스위치) reduce
myaccel_network_reduce(channel->ep,
                       dst_buf->ptr, src_buf->ptr,
                       count, dtype, op);
```

**dtype 처리 우선순위:**  
`KCCL_DTYPE_FLOAT32` → `KCCL_DTYPE_FLOAT16` (AI 워크로드 주력) → 나머지 순서로 구현.  
지원하지 않는 dtype은 `KCCL_ERR_NOT_SUPPORTED` 반환.

---

### Primitive 8: `broadcast`

```c
kccl_result_t broadcast(
    kccl_channel_t  channel,
    int             root_rank,  // 데이터 소스 랭크
    kccl_buffer_t*  buf,        // root: 소스, others: 목적지
    size_t          count,
    kccl_dtype_t    dtype,
    kccl_stream_t   stream
);
```

**시맨틱:** root_rank의 `buf`를 모든 다른 랭크에게 전송. L3의 `kccl_broadcast()`가 binary-tree 알고리즘으로 여러 번 호출한다.  
단일 채널에서 호출될 때는 단일 peer 전송만 처리하면 된다.

**CPU 레퍼런스:**
```c
// L3 알고리즘이 루팅을 담당하므로 플러그인은 채널 단위 전송만 구현
// (실제 CPU 플러그인은 multi-rank broadcast를 L3에 위임)
return KCCL_SUCCESS;
```

**가속기 플러그인 구현 방향:**
```c
// 단일 채널 전송: put과 동일한 경로 사용
myaccel_dma_write(channel->dev_handle,
                  buf->device_addr,
                  channel->peer_buf_addr,
                  count * kccl_dtype_size(dtype),
                  stream->queue);
```

---

## 4. 라이프사이클 및 메모리 관리 명세

### 4-1. 라이프사이클

```
kccl_plugin_load("libkccl_plugin_myaccel.so", &ops)
  └─ dlopen → kccl_plugin_register() 호출 → kccl_plugin_ops_t* 반환

kccl_comm_create(&comm, nranks, rank, ops, &cfg)
  └─ ops->init(&cfg)                  ← 디바이스 초기화
  └─ ops->mem_alloc(scratch, 256MB, PEER_READABLE)  ← scratch 메모리 할당
  └─ ops->channel_create(ch, comm, peer, transport)  ← 각 peer와 채널 생성
  └─ ops->sem_create(sem, comm)       ← 각 peer와 세마포어 생성

(집합통신 실행)
  └─ ops->put / signal / wait / reduce …

kccl_comm_destroy(comm)
  └─ ops->sem_destroy(sem)
  └─ ops->channel_destroy(ch)
  └─ ops->mem_free(scratch)
  └─ ops->finalize()
```

### 4-2. `init` / `finalize`

```c
kccl_result_t my_init(kccl_config_t* cfg) {
    // 1. 디바이스 열기 (device_id 기준)
    MY_SDK_Open(cfg->device_id, &g_my.device);

    // 2. 전역 상태 초기화
    g_my.initialized = 1;
    return KCCL_SUCCESS;
}

kccl_result_t my_finalize(void) {
    MY_SDK_Close(g_my.device);
    g_my.initialized = 0;
    return KCCL_SUCCESS;
}
```

### 4-3. 메모리 관리

```c
// mem_alloc: 플러그인이 장치 메모리를 할당
// KCCL_MEM_PEER_READABLE 플래그 → 다른 장치가 접근 가능해야 함
kccl_result_t my_mem_alloc(kccl_memory_t* handle_out,
                            size_t size, kccl_mem_flags_t flags) {
    my_memory_t* m = calloc(1, sizeof(my_memory_t));

    if (flags & KCCL_MEM_PEER_READABLE) {
        // RDMA 등록 또는 peer-mapped 메모리 할당
        MY_SDK_AllocDeviceMemory(&m->dev_ptr, size);
        MY_SDK_RegisterMR(m->dev_ptr, size, &m->mr_handle);
        m->rkey         = MY_SDK_GetRKey(m->mr_handle);
        m->remote_addr  = MY_SDK_GetRemoteAddr(m->mr_handle);
    } else {
        MY_SDK_AllocDeviceMemory(&m->dev_ptr, size);
    }

    m->ptr  = m->dev_ptr;
    m->size = size;
    *handle_out = (kccl_memory_t)m;
    return KCCL_SUCCESS;
}

// mem_register: 외부에서 이미 할당된 메모리를 RDMA 등록
kccl_result_t my_mem_register(kccl_memory_t* handle_out,
                               void* ptr, size_t size,
                               kccl_mem_flags_t flags) {
    my_memory_t* m = calloc(1, sizeof(my_memory_t));
    m->ptr           = ptr;
    m->size          = size;
    m->is_registered = 1;
    MY_SDK_RegisterMR(ptr, size, &m->mr_handle);
    *handle_out = (kccl_memory_t)m;
    return KCCL_SUCCESS;
}
```

### 4-4. 채널 관리

채널은 한 쌍의 랭크 간 연결 상태를 나타낸다.  
`channel_create`는 `comm_create` 시 모든 peer 쌍에 대해 한 번씩 호출된다.

```c
kccl_result_t my_channel_create(kccl_channel_t* ch_out,
                                 kccl_comm_t comm,
                                 int peer_rank,
                                 kccl_transport_t transport) {
    my_channel_t* ch = calloc(1, sizeof(my_channel_t));
    ch->peer_rank = peer_rank;

    if (transport == KCCL_TRANSPORT_INTRA_NODE) {
        // 같은 노드: NVLink / PCIe P2P / shared memory
        MY_SDK_OpenP2PChannel(peer_rank, &ch->p2p_handle);
    } else {
        // 다른 노드: IB RDMA / TCP
        MY_SDK_OpenRDMAChannel(peer_rank, &ch->rdma_ctx);
    }

    *ch_out = (kccl_channel_t)ch;
    return KCCL_SUCCESS;
}
```

### 4-5. 세마포어 관리

```c
kccl_result_t my_sem_create(kccl_semaphore_t* sem_out, kccl_comm_t comm) {
    my_semaphore_t* s = calloc(1, sizeof(my_semaphore_t));

    // intra-node: shared memory에 atomic counter 배치
    // inter-node: RDMA-accessible memory에 배치 (signal이 원격에서 write)
    MY_SDK_AllocAtomicCounter(&s->counter_handle);
    atomic_init(&s->value, 0);

    *sem_out = (kccl_semaphore_t)s;
    return KCCL_SUCCESS;
}
```

---

## 5. 완전한 플러그인 스캐폴드

아래 코드를 `src/plugins/myaccel/kccl_plugin_myaccel.c`로 복사하고
`myaccel_*` SDK 호출(가상의 `<myaccel_sdk.h>`)을 실제 SDK API로 교체한다.
플러그인 이름(`myaccel`)과 접두어는 대상 가속기에 맞게 바꾼다.

```c
/**
 * KCCL myaccel Plugin  (새 가속기 플러그인 스캐폴드)
 * Copyright (c) ETRI
 *
 * Implements all 8 KCCL primitives using an example accelerator SDK
 * (myaccel_sdk.h).  Replace every myaccel_* SDK call with the real API.
 *
 * Transport mapping:
 *   intra-node (same node)  → accelerator P2P DMA (device memory direct)
 *   inter-node (IB RDMA)    → accelerator RDMA path (GPUDirect-style RDMA)
 *
 * Build:
 *   cmake -DKCCL_BUILD_MYACCEL_PLUGIN=ON \
 *         -DMYACCEL_SDK_ROOT=/opt/myaccel/sdk \
 *         /path/to/kccl
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdatomic.h>
#include <pthread.h>

#include "kccl/kccl_primitives.h"
#include "kccl/kccl_types.h"

/* ── SDK 헤더 (실제 SDK 설치 후 활성화) ─────────────────────────────────── */
#ifdef KCCL_HAVE_MYACCEL_SDK
#  include <myaccel_sdk.h>
#endif

/* =========================================================================
 * 내부 타입
 * ========================================================================= */

typedef struct kccl_memory_s {
    void*   ptr;          /* 장치 메모리 포인터 (호스트에서 접근 가능한 경우) */
    size_t  size;
    int     is_registered;
#ifdef KCCL_HAVE_MYACCEL_SDK
    myaccel_mr_t mr_handle;   /* RDMA 메모리 등록 핸들 */
    uint32_t rkey;        /* 원격 접근 키 */
    uint64_t remote_addr; /* 원격 RDMA 주소 */
#endif
} myaccel_memory_t;

typedef struct kccl_channel_s {
    int  peer_rank;
    int  local_rank;
    int  transport;       /* KCCL_TRANSPORT_INTRA_NODE / INTER_NODE */
#ifdef KCCL_HAVE_MYACCEL_SDK
    myaccel_p2p_t p2p_handle;   /* intra-node P2P */
    myaccel_rdma_ctx_t rdma_ctx;    /* inter-node RDMA */
#endif
} myaccel_channel_t;

typedef struct kccl_semaphore_s {
    volatile atomic_uint_fast64_t value;  /* 로컬 폴링용 */
    int    owner_rank;
#ifdef KCCL_HAVE_MYACCEL_SDK
    myaccel_atomic_t counter_handle;  /* 하드웨어 atomic counter */
    uint64_t    remote_addr;      /* 원격 노드가 signal 시 write할 주소 */
    uint32_t    rkey;
#endif
} myaccel_semaphore_t;

typedef struct kccl_stream_s {
#ifdef KCCL_HAVE_MYACCEL_SDK
    myaccel_queue_t queue;
#endif
    int dummy;
} myaccel_stream_t;

/* 전역 플러그인 상태 */
static struct {
    int             initialized;
    kccl_config_t   cfg;
    pthread_mutex_t lock;
#ifdef KCCL_HAVE_MYACCEL_SDK
    myaccel_device_t device;
#endif
} g_myaccel = {
    .initialized = 0,
    .lock        = PTHREAD_MUTEX_INITIALIZER,
};

/* =========================================================================
 * 라이프사이클
 * ========================================================================= */

static kccl_result_t myaccel_init(kccl_config_t* cfg) {
    pthread_mutex_lock(&g_myaccel.lock);
    if (g_myaccel.initialized) {
        pthread_mutex_unlock(&g_myaccel.lock);
        return KCCL_SUCCESS;
    }
    g_myaccel.cfg = *cfg;

#ifdef KCCL_HAVE_MYACCEL_SDK
    myaccel_result_t r = myaccel_device_open(cfg->device_id, &g_myaccel.device);
    if (r != MYACCEL_SUCCESS) {
        pthread_mutex_unlock(&g_myaccel.lock);
        fprintf(stderr, "[KCCL:myaccel] myaccel_device_open failed: %d\n", r);
        return KCCL_ERR_INTERNAL;
    }
#endif

    g_myaccel.initialized = 1;
    pthread_mutex_unlock(&g_myaccel.lock);
    fprintf(stderr, "[KCCL:myaccel] Plugin initialized (device_id=%d)\n",
            cfg->device_id);
    return KCCL_SUCCESS;
}

static kccl_result_t myaccel_finalize(void) {
    pthread_mutex_lock(&g_myaccel.lock);
#ifdef KCCL_HAVE_MYACCEL_SDK
    if (g_myaccel.initialized)
        myaccel_device_close(g_myaccel.device);
#endif
    g_myaccel.initialized = 0;
    pthread_mutex_unlock(&g_myaccel.lock);
    return KCCL_SUCCESS;
}

/* =========================================================================
 * 메모리 관리
 * ========================================================================= */

static kccl_result_t myaccel_mem_alloc(kccl_memory_t* handle_out,
                                     size_t size,
                                     kccl_mem_flags_t flags) {
    myaccel_memory_t* m = calloc(1, sizeof(myaccel_memory_t));
    if (!m) return KCCL_ERR_OUT_OF_MEMORY;

#ifdef KCCL_HAVE_MYACCEL_SDK
    if (myaccel_alloc_device_memory(&m->ptr, size) != MYACCEL_SUCCESS) {
        free(m);
        return KCCL_ERR_OUT_OF_MEMORY;
    }
    if (flags & KCCL_MEM_PEER_READABLE) {
        myaccel_register_mr(m->ptr, size, &m->mr_handle);
        m->rkey        = myaccel_get_rkey(m->mr_handle);
        m->remote_addr = myaccel_get_remote_addr(m->mr_handle);
    }
#else
    /* SDK 없는 경우 fallback: host 메모리 */
    m->ptr = malloc(size);
    if (!m->ptr) { free(m); return KCCL_ERR_OUT_OF_MEMORY; }
#endif

    m->size = size;
    *handle_out = (kccl_memory_t)m;
    return KCCL_SUCCESS;
}

static kccl_result_t myaccel_mem_free(kccl_memory_t handle) {
    myaccel_memory_t* m = (myaccel_memory_t*)handle;
    if (!m) return KCCL_ERR_INVALID_ARGUMENT;
#ifdef KCCL_HAVE_MYACCEL_SDK
    if (m->mr_handle) myaccel_deregister_mr(m->mr_handle);
    myaccel_free_device_memory(m->ptr);
#else
    free(m->ptr);
#endif
    free(m);
    return KCCL_SUCCESS;
}

static kccl_result_t myaccel_mem_register(kccl_memory_t* handle_out,
                                        void* ptr, size_t size,
                                        kccl_mem_flags_t flags) {
    (void)flags;
    myaccel_memory_t* m = calloc(1, sizeof(myaccel_memory_t));
    if (!m) return KCCL_ERR_OUT_OF_MEMORY;
    m->ptr          = ptr;
    m->size         = size;
    m->is_registered = 1;
#ifdef KCCL_HAVE_MYACCEL_SDK
    myaccel_register_mr(ptr, size, &m->mr_handle);
#endif
    *handle_out = (kccl_memory_t)m;
    return KCCL_SUCCESS;
}

static kccl_result_t myaccel_mem_deregister(kccl_memory_t handle) {
    myaccel_memory_t* m = (myaccel_memory_t*)handle;
    if (!m) return KCCL_ERR_INVALID_ARGUMENT;
#ifdef KCCL_HAVE_MYACCEL_SDK
    if (m->mr_handle) myaccel_deregister_mr(m->mr_handle);
#endif
    free(m);
    return KCCL_SUCCESS;
}

/* =========================================================================
 * 채널 관리
 * ========================================================================= */

static kccl_result_t myaccel_channel_create(kccl_channel_t* ch_out,
                                          kccl_comm_t comm,
                                          int peer_rank,
                                          kccl_transport_t transport) {
    (void)comm;
    myaccel_channel_t* ch = calloc(1, sizeof(myaccel_channel_t));
    if (!ch) return KCCL_ERR_OUT_OF_MEMORY;

    ch->peer_rank  = peer_rank;
    ch->transport  = (int)transport;

#ifdef KCCL_HAVE_MYACCEL_SDK
    if (transport == KCCL_TRANSPORT_INTRA_NODE) {
        myaccel_p2p_open(peer_rank, &ch->p2p_handle);
    } else {
        myaccel_rdma_open(peer_rank, &ch->rdma_ctx);
    }
#endif

    *ch_out = (kccl_channel_t)ch;
    return KCCL_SUCCESS;
}

static kccl_result_t myaccel_channel_destroy(kccl_channel_t ch) {
    myaccel_channel_t* c = (myaccel_channel_t*)ch;
    if (!c) return KCCL_ERR_INVALID_ARGUMENT;
#ifdef KCCL_HAVE_MYACCEL_SDK
    if (c->transport == KCCL_TRANSPORT_INTRA_NODE)
        myaccel_p2p_close(c->p2p_handle);
    else
        myaccel_rdma_close(c->rdma_ctx);
#endif
    free(c);
    return KCCL_SUCCESS;
}

/* =========================================================================
 * 세마포어 관리
 * ========================================================================= */

static kccl_result_t myaccel_sem_create(kccl_semaphore_t* sem_out,
                                      kccl_comm_t comm) {
    (void)comm;
    myaccel_semaphore_t* s = calloc(1, sizeof(myaccel_semaphore_t));
    if (!s) return KCCL_ERR_OUT_OF_MEMORY;
    atomic_init(&s->value, 0);
#ifdef KCCL_HAVE_MYACCEL_SDK
    myaccel_alloc_atomic_counter(&s->counter_handle);
    s->remote_addr = myaccel_get_atomic_addr(s->counter_handle);
    s->rkey        = myaccel_get_atomic_rkey(s->counter_handle);
#endif
    *sem_out = (kccl_semaphore_t)s;
    return KCCL_SUCCESS;
}

static kccl_result_t myaccel_sem_destroy(kccl_semaphore_t sem) {
    myaccel_semaphore_t* s = (myaccel_semaphore_t*)sem;
    if (!s) return KCCL_ERR_INVALID_ARGUMENT;
#ifdef KCCL_HAVE_MYACCEL_SDK
    myaccel_free_atomic_counter(s->counter_handle);
#endif
    free(s);
    return KCCL_SUCCESS;
}

static kccl_result_t myaccel_sem_get_value(kccl_semaphore_t sem,
                                         uint64_t* val) {
    myaccel_semaphore_t* s = (myaccel_semaphore_t*)sem;
    if (!s || !val) return KCCL_ERR_INVALID_ARGUMENT;
    *val = (uint64_t)atomic_load_explicit(&s->value, memory_order_acquire);
    return KCCL_SUCCESS;
}

/* =========================================================================
 * 8 Primitives
 * ========================================================================= */

/* ── Primitive 1: PUT ─────────────────────────────────────────────────── */
static kccl_result_t myaccel_put(kccl_channel_t channel,
                               int dst_rank,
                               kccl_buffer_t* local_buf,
                               kccl_buffer_t* remote_buf,
                               size_t size,
                               kccl_stream_t stream) {
    (void)dst_rank;
    if (!local_buf || !local_buf->ptr || size == 0)
        return KCCL_ERR_INVALID_ARGUMENT;

#ifdef KCCL_HAVE_MYACCEL_SDK
    myaccel_channel_t* ch = (myaccel_channel_t*)channel;
    myaccel_memory_t*  rm = (myaccel_memory_t*)remote_buf->mem_handle;
    myaccel_stream_t*  st = (myaccel_stream_t*)stream;

    if (ch->transport == KCCL_TRANSPORT_INTRA_NODE) {
        /* intra-node: 가속기 간 P2P DMA (장치 메모리 직접 전송) */
        return myaccel_dma_write(
            ch->p2p_handle,
            local_buf->ptr,
            rm ? rm->remote_addr : (uint64_t)remote_buf->ptr,
            size,
            st ? st->queue : NULL
        ) == MYACCEL_SUCCESS ? KCCL_SUCCESS : KCCL_ERR_TRANSPORT;
    } else {
        /* inter-node: RDMA write */
        return myaccel_rdma_write(
            ch->rdma_ctx,
            local_buf->ptr,
            rm->rkey, rm->remote_addr,
            size
        ) == MYACCEL_SUCCESS ? KCCL_SUCCESS : KCCL_ERR_TRANSPORT;
    }
#else
    (void)channel; (void)stream;
    /* Fallback: CPU memcpy (SDK 없는 개발 환경) */
    if (remote_buf && remote_buf->ptr && remote_buf->ptr != local_buf->ptr)
        memcpy(remote_buf->ptr, local_buf->ptr, size);
    return KCCL_SUCCESS;
#endif
}

/* ── Primitive 2: GET ─────────────────────────────────────────────────── */
static kccl_result_t myaccel_get(kccl_channel_t channel,
                               int src_rank,
                               kccl_buffer_t* local_buf,
                               kccl_buffer_t* remote_buf,
                               size_t size,
                               kccl_stream_t stream) {
    (void)src_rank;
    if (!local_buf || !remote_buf || !local_buf->ptr || !remote_buf->ptr)
        return KCCL_ERR_INVALID_ARGUMENT;

#ifdef KCCL_HAVE_MYACCEL_SDK
    myaccel_channel_t* ch = (myaccel_channel_t*)channel;
    myaccel_memory_t*  rm = (myaccel_memory_t*)remote_buf->mem_handle;
    myaccel_stream_t*  st = (myaccel_stream_t*)stream;

    return myaccel_rdma_read(
        ch->rdma_ctx,
        local_buf->ptr,
        rm->rkey, rm->remote_addr,
        size
    ) == MYACCEL_SUCCESS ? KCCL_SUCCESS : KCCL_ERR_TRANSPORT;
#else
    (void)channel; (void)stream;
    memcpy(local_buf->ptr, remote_buf->ptr, size);
    return KCCL_SUCCESS;
#endif
}

/* ── Primitive 3: SIGNAL ──────────────────────────────────────────────── */
static kccl_result_t myaccel_signal(kccl_channel_t channel,
                                  int dst_rank,
                                  kccl_semaphore_t sem,
                                  kccl_stream_t stream) {
    (void)channel; (void)dst_rank; (void)stream;
    if (!sem) return KCCL_ERR_INVALID_ARGUMENT;

    myaccel_semaphore_t* s = (myaccel_semaphore_t*)sem;

#ifdef KCCL_HAVE_MYACCEL_SDK
    /* RDMA atomic fetch-add on remote semaphore */
    return myaccel_rdma_atomic_add(
        ((myaccel_channel_t*)channel)->rdma_ctx,
        s->rkey, s->remote_addr,
        1ULL
    ) == MYACCEL_SUCCESS ? KCCL_SUCCESS : KCCL_ERR_TRANSPORT;
#else
    atomic_fetch_add_explicit(&s->value, 1, memory_order_release);
    return KCCL_SUCCESS;
#endif
}

/* ── Primitive 4: WAIT ────────────────────────────────────────────────── */
static kccl_result_t myaccel_wait(kccl_channel_t channel,
                                int src_rank,
                                kccl_semaphore_t sem,
                                uint64_t expected,
                                uint64_t timeout_us,
                                kccl_stream_t stream) {
    (void)channel; (void)src_rank; (void)stream;
    if (!sem) return KCCL_ERR_INVALID_ARGUMENT;

    myaccel_semaphore_t* s = (myaccel_semaphore_t*)sem;

#ifdef KCCL_HAVE_MYACCEL_SDK
    /* 하드웨어 폴링 (completion queue) */
    return myaccel_poll_semaphore(s->counter_handle, expected, timeout_us)
           == MYACCEL_SUCCESS ? KCCL_SUCCESS : KCCL_ERR_TIMEOUT;
#else
    /* Fallback: CPU spin-wait */
    struct timespec start, now;
    clock_gettime(CLOCK_MONOTONIC, &start);
    for (;;) {
        uint64_t cur = atomic_load_explicit(&s->value, memory_order_acquire);
        if (cur >= expected) return KCCL_SUCCESS;
        if (timeout_us > 0) {
            clock_gettime(CLOCK_MONOTONIC, &now);
            /* 부호 있는 연산 뒤 clamp — 반드시 이렇게 쓸 것.
             *
             * tv_nsec 은 초 경계를 넘으면 작아진다.  그 차이를 uint64_t 로
             * 계산하면 ~1.8e19 로 감싸여 `elapsed` 가 ~1.8e13 초가 되고,
             * 실제로 블록해야 하는 wait 이 즉시 거짓 타임아웃을 낸다. */
            int64_t elapsed_ns =
                (int64_t)(now.tv_sec - start.tv_sec) * 1000000000LL +
                (int64_t)now.tv_nsec - (int64_t)start.tv_nsec;
            if (elapsed_ns < 0) elapsed_ns = 0;
            if ((uint64_t)(elapsed_ns / 1000LL) >= timeout_us)
                return KCCL_ERR_TIMEOUT;
        }
        sched_yield();
    }
#endif
}

/* ── Primitive 5: READ ────────────────────────────────────────────────── */
static kccl_result_t myaccel_read(kccl_channel_t channel,
                                int src_rank,
                                kccl_buffer_t* local_buf,
                                kccl_buffer_t* remote_buf,
                                size_t offset,
                                size_t size,
                                kccl_stream_t stream) {
    (void)channel; (void)src_rank; (void)stream;
    if (!local_buf || !remote_buf || !local_buf->ptr || !remote_buf->ptr)
        return KCCL_ERR_INVALID_ARGUMENT;
    if (offset + size > remote_buf->size)
        return KCCL_ERR_INVALID_ARGUMENT;

#ifdef KCCL_HAVE_MYACCEL_SDK
    myaccel_memory_t* rm = (myaccel_memory_t*)remote_buf->mem_handle;
    return myaccel_rdma_read(
        ((myaccel_channel_t*)channel)->rdma_ctx,
        local_buf->ptr,
        rm->rkey, rm->remote_addr + offset,
        size
    ) == MYACCEL_SUCCESS ? KCCL_SUCCESS : KCCL_ERR_TRANSPORT;
#else
    memcpy(local_buf->ptr, (char*)remote_buf->ptr + offset, size);
    return KCCL_SUCCESS;
#endif
}

/* ── Primitive 6: WRITE ───────────────────────────────────────────────── */
static kccl_result_t myaccel_write(kccl_channel_t channel,
                                 int dst_rank,
                                 kccl_buffer_t* local_buf,
                                 kccl_buffer_t* remote_buf,
                                 size_t offset,
                                 size_t size,
                                 kccl_stream_t stream) {
    (void)channel; (void)dst_rank; (void)stream;
    if (!local_buf || !remote_buf || !local_buf->ptr || !remote_buf->ptr)
        return KCCL_ERR_INVALID_ARGUMENT;
    if (offset + size > remote_buf->size)
        return KCCL_ERR_INVALID_ARGUMENT;

#ifdef KCCL_HAVE_MYACCEL_SDK
    myaccel_memory_t* rm = (myaccel_memory_t*)remote_buf->mem_handle;
    return myaccel_rdma_write(
        ((myaccel_channel_t*)channel)->rdma_ctx,
        local_buf->ptr,
        rm->rkey, rm->remote_addr + offset,
        size
    ) == MYACCEL_SUCCESS ? KCCL_SUCCESS : KCCL_ERR_TRANSPORT;
#else
    memcpy((char*)remote_buf->ptr + offset, local_buf->ptr, size);
    return KCCL_SUCCESS;
#endif
}

/* ── Primitive 7: REDUCE ──────────────────────────────────────────────── */
static kccl_result_t myaccel_reduce(kccl_channel_t channel,
                                  int dst_rank,
                                  kccl_buffer_t* dst_buf,
                                  kccl_buffer_t* src_buf,
                                  size_t count,
                                  kccl_dtype_t dtype,
                                  kccl_reduce_op_t op,
                                  kccl_stream_t stream) {
    (void)channel; (void)dst_rank;
    if (!dst_buf || !src_buf || !dst_buf->ptr || !src_buf->ptr)
        return KCCL_ERR_INVALID_ARGUMENT;

#ifdef KCCL_HAVE_MYACCEL_SDK
    myaccel_stream_t* st = (myaccel_stream_t*)stream;
    /* 가속기 벡터 연산 유닛으로 reduce */
    return myaccel_vector_reduce(
        dst_buf->ptr, src_buf->ptr,
        count, (myaccel_dtype_t)dtype, (myaccel_reduce_op_t)op,
        st ? st->queue : NULL
    ) == MYACCEL_SUCCESS ? KCCL_SUCCESS : KCCL_ERR_INTERNAL;
#else
    (void)stream;
    /* Fallback: CPU scalar reduce */
#define _MYACCEL_REDUCE(T)                                                   \
    do {                                                                  \
        T* d = (T*)dst_buf->ptr; const T* s = (const T*)src_buf->ptr;   \
        switch (op) {                                                     \
            case KCCL_REDUCE_SUM:  for(size_t i=0;i<count;i++) d[i]+=s[i]; break; \
            case KCCL_REDUCE_PROD: for(size_t i=0;i<count;i++) d[i]*=s[i]; break; \
            case KCCL_REDUCE_MAX:  for(size_t i=0;i<count;i++) if(s[i]>d[i]) d[i]=s[i]; break; \
            case KCCL_REDUCE_MIN:  for(size_t i=0;i<count;i++) if(s[i]<d[i]) d[i]=s[i]; break; \
            case KCCL_REDUCE_AVG:  for(size_t i=0;i<count;i++) d[i]+=s[i]; break; \
            default: return KCCL_ERR_NOT_SUPPORTED;                      \
        }                                                                 \
    } while(0)

    switch (dtype) {
        case KCCL_DTYPE_INT8:    _MYACCEL_REDUCE(int8_t);   break;
        case KCCL_DTYPE_INT32:   _MYACCEL_REDUCE(int32_t);  break;
        case KCCL_DTYPE_INT64:   _MYACCEL_REDUCE(int64_t);  break;
        case KCCL_DTYPE_FLOAT16:
        case KCCL_DTYPE_FLOAT32: _MYACCEL_REDUCE(float);    break;
        case KCCL_DTYPE_FLOAT64: _MYACCEL_REDUCE(double);   break;
        default: return KCCL_ERR_NOT_SUPPORTED;
    }
#undef _MYACCEL_REDUCE
    return KCCL_SUCCESS;
#endif
}

/* ── Primitive 8: BROADCAST ───────────────────────────────────────────── */
static kccl_result_t myaccel_broadcast(kccl_channel_t channel,
                                     int root_rank,
                                     kccl_buffer_t* buf,
                                     size_t count,
                                     kccl_dtype_t dtype,
                                     kccl_stream_t stream) {
    /* L3가 binary-tree 알고리즘으로 단일 채널 전송만 요청.
     * 단방향 put과 동일하게 처리한다. */
    (void)root_rank;
    if (!buf || !buf->ptr) return KCCL_ERR_INVALID_ARGUMENT;

#ifdef KCCL_HAVE_MYACCEL_SDK
    size_t nbytes = count * kccl_dtype_size(dtype);
    return myaccel_put(channel, -1, buf, buf, nbytes, stream);
#else
    (void)channel; (void)count; (void)dtype; (void)stream;
    return KCCL_SUCCESS;
#endif
}

/* ── Stream sync ──────────────────────────────────────────────────────── */
static kccl_result_t myaccel_stream_sync(kccl_stream_t stream) {
#ifdef KCCL_HAVE_MYACCEL_SDK
    if (!stream) return KCCL_SUCCESS;
    myaccel_stream_t* st = (myaccel_stream_t*)stream;
    return myaccel_queue_sync(st->queue)
           == MYACCEL_SUCCESS ? KCCL_SUCCESS : KCCL_ERR_INTERNAL;
#else
    (void)stream;
    return KCCL_SUCCESS;
#endif
}

/* =========================================================================
 * Plugin 등록
 * ========================================================================= */

static kccl_plugin_ops_t myaccel_plugin_ops = {
    .name        = "myaccel",
    .version     = KCCL_VERSION_STRING,
    .device_type = KCCL_DEVICE_UNKNOWN, /* kccl_types.h 에 대상 가속기용 값을 추가해 교체 */

    .init        = myaccel_init,
    .finalize    = myaccel_finalize,

    .mem_alloc      = myaccel_mem_alloc,
    .mem_free       = myaccel_mem_free,
    .mem_register   = myaccel_mem_register,
    .mem_deregister = myaccel_mem_deregister,

    .channel_create  = myaccel_channel_create,
    .channel_destroy = myaccel_channel_destroy,

    /* ── 8 Primitives ── */
    .put       = myaccel_put,
    .get       = myaccel_get,
    .signal    = myaccel_signal,
    .wait      = myaccel_wait,
    .read      = myaccel_read,
    .write     = myaccel_write,
    .reduce    = myaccel_reduce,
    .broadcast = myaccel_broadcast,

    .stream_sync = myaccel_stream_sync,

    .sem_create    = myaccel_sem_create,
    .sem_destroy   = myaccel_sem_destroy,
    .sem_get_value = myaccel_sem_get_value,
};

/* 반드시 이 이름으로 export */
kccl_plugin_ops_t* kccl_plugin_register(void) {
    return &myaccel_plugin_ops;
}
```

---

## 6. 빌드 통합

### 6-1. CMakeLists.txt 추가 (최상위)

최상위 `CMakeLists.txt`에 아래 블록을 추가한다.

```cmake
# 신규 가속기 플러그인 (예: myaccel)
option(KCCL_BUILD_MYACCEL_PLUGIN "Build myaccel plugin (requires accelerator SDK)" OFF)

if(KCCL_BUILD_MYACCEL_PLUGIN)
    # 가속기 SDK 경로 탐색 (-DMYACCEL_SDK_ROOT=... 또는 환경변수)
    find_path(MYACCEL_SDK_INCLUDE myaccel_sdk.h
        PATHS
            ${MYACCEL_SDK_ROOT}/include
            $ENV{MYACCEL_SDK_ROOT}/include
            /opt/myaccel/sdk/include
            /usr/local/include/myaccel
    )
    find_library(MYACCEL_SDK_LIB myaccel_sdk
        PATHS
            ${MYACCEL_SDK_ROOT}/lib
            $ENV{MYACCEL_SDK_ROOT}/lib
            /opt/myaccel/sdk/lib
            /usr/local/lib/myaccel
    )

    if(MYACCEL_SDK_INCLUDE AND MYACCEL_SDK_LIB)
        message(STATUS "[KCCL] myaccel SDK found: ${MYACCEL_SDK_INCLUDE}")
        add_compile_definitions(KCCL_HAVE_MYACCEL_SDK)
    else()
        message(WARNING "[KCCL] myaccel SDK not found - myaccel plugin: stub mode")
    endif()

    add_library(kccl_plugin_myaccel SHARED
        src/plugins/myaccel/kccl_plugin_myaccel.c
    )
    target_include_directories(kccl_plugin_myaccel PRIVATE
        ${CMAKE_SOURCE_DIR}/include
        ${MYACCEL_SDK_INCLUDE}
    )
    target_link_libraries(kccl_plugin_myaccel PRIVATE
        Threads::Threads
        ${MYACCEL_SDK_LIB}
    )
    set_target_properties(kccl_plugin_myaccel PROPERTIES
        OUTPUT_NAME kccl_plugin_myaccel
        PREFIX      "lib"
    )
    install(TARGETS kccl_plugin_myaccel
        LIBRARY DESTINATION lib/kccl
    )
endif()
```

### 6-2. 빌드 명령

```bash
cd <kccl-root>
mkdir build_myaccel && cd build_myaccel

cmake .. \
  -DCMAKE_BUILD_TYPE=Release \
  -DKCCL_BUILD_MYACCEL_PLUGIN=ON \
  -DMYACCEL_SDK_ROOT=/opt/myaccel/sdk \
  -DKCCL_BUILD_TESTS=ON

make -j$(nproc)

# 생성 파일 확인
ls -lh libkccl_plugin_myaccel.so
```

### 6-3. 런타임 로드 확인

```bash
# 심볼 export 확인
nm -D libkccl_plugin_myaccel.so | grep kccl_plugin_register
# 출력 예: 0000000000012345 T kccl_plugin_register

# 의존성 확인
ldd libkccl_plugin_myaccel.so

# 환경변수로 플러그인 지정
export KCCL_PLUGIN_PATH=<kccl-root>/build_myaccel/libkccl_plugin_myaccel.so
./allreduce_mpi 1048576 50 10
```

---

## 7. 테스트 방법

### 7-1. 기존 CPU 테스트로 첫 번째 동작 검증

플러그인 개발 초기에는 CPU 레퍼런스 테스트를 그대로 실행해 프레임워크 연동이 올바른지 확인한다.

```bash
cd <kccl-root>/build_myaccel

# 1. 플러그인 로드 테스트 (가장 먼저 실행)
KCCL_PLUGIN_PATH=./libkccl_plugin_myaccel.so ./tests/test_plugin_load

# 성공 시 출력:
# [KCCL] Loaded plugin: myaccel v1.0.0
# [OK] Plugin load: myaccel
# [OK] All 8 primitives: non-NULL
```

### 7-2. Primitive 단위 테스트

```bash
# CPU 플러그인 기준 모든 단위 테스트 PASS 후
# 새 플러그인으로 교체해 동일하게 실행

KCCL_PLUGIN_PATH=./libkccl_plugin_myaccel.so ./tests/test_primitives
# 예상 출력:
# [PASS] put  : data transfer verified
# [PASS] get  : data transfer verified
# [PASS] signal+wait: synchronization verified
# [PASS] read : offset read verified
# [PASS] write: offset write verified
# [PASS] reduce (SUM,PROD,MAX,MIN): all ops verified
# [PASS] broadcast: data broadcast verified
# [PASS] wait_timeout: timeout detection verified
```

### 7-3. Collective 정확도 테스트

```bash
KCCL_PLUGIN_PATH=./libkccl_plugin_myaccel.so ./tests/test_collectives
# 예상 출력:
# [PASS] AllReduce  (nranks=4, 1M float32, SUM)
# [PASS] AllGather  (nranks=4, 256K float32)
# [PASS] Broadcast  (root=0, 1M float32)
# [PASS] Reduce     (root=2, 1M float32, MAX)
# [PASS] ReduceScatter
# [PASS] Barrier
```

### 7-4. 대역폭 벤치마크

```bash
# 단일 노드 PUT/GET 대역폭
KCCL_PLUGIN_PATH=./libkccl_plugin_myaccel.so ./tests/test_bandwidth

# 기대값 (가속기 내부 P2P 대역폭 기준):
# PUT  1MB:  가속기 간 P2P 링크 대역폭에 근접해야 함
# GET  1MB:  PUT 대비 다소 낮을 수 있음 (read 경로 특성)
```

### 7-5. 2-node MPI 통합 테스트

```bash
mpirun -np 4 -H node0:2,node1:2 \
  -x LD_LIBRARY_PATH=<kccl-root>/build_myaccel \
  -x KCCL_PLUGIN_PATH=<kccl-root>/build_myaccel/libkccl_plugin_myaccel.so \
  --mca btl openib,self,sm \
  <kccl-root>/build_myaccel/examples/allreduce_mpi 0 20 5 1

# size sweep 출력 모든 행이 PASS여야 통과
```

### 7-6. 단계적 테스트 전략

```
단계 1  ── test_plugin_load      플러그인 로드 + 8 primitive 포인터 검증
단계 2  ── test_primitives       각 primitive 개별 정확도 검증
단계 3  ── test_collectives      알고리즘 레벨 정확도 검증
단계 4  ── test_bandwidth        단일 노드 throughput 측정
단계 5  ── allreduce_mpi (2-node) 2-node 정확도 + latency 측정
단계 6  ── allreduce_mpi sweep    다양한 크기에서 BusBW 측정
```

---

## 8. 성능 튜닝 체크리스트

- [ ] `put` 비동기 파이프라이닝: step k의 put을 시작한 후 step k-1의 reduce와 겹치도록 (double buffering)
- [ ] `reduce` 구현에서 SIMD 활용 (`AVX2`/`AVX-512` for CPU fallback)
- [ ] `wait` 구현: spin-wait 대신 hardware CQ poll 사용
- [ ] `signal` 구현: CPU → RDMA atomic write로 교체 시 1-RTT 절감
- [ ] scratch memory: `KCCL_MEM_PEER_READABLE` 할당 시 RDMA MR pre-pin
- [ ] channel bootstrap: `channel_create` 시 RDMA QP를 RTS 상태까지 미리 올려놓음
- [ ] `put` + `signal`을 단일 RDMA Write with Immediate로 합치기 (round-trip 절감)
- [ ] intra-node `put`: 가속기 간 직접 DMA 경로 사용 (호스트 메모리 경유 금지)
- [ ] 대형 버퍼: chunked pipelining으로 compute/transfer overlap
- [ ] 가속기가 인메모리 연산이나 in-network reduce를 지원하면 `reduce`를 해당 경로로 교체

---

## 9. 트러블슈팅

### 플러그인 로드 실패

```
[KCCL] dlopen failed: libkccl_plugin_myaccel.so: cannot open shared object file
```
→ `LD_LIBRARY_PATH`에 빌드 디렉터리 추가, 또는 `KCCL_PLUGIN_PATH` 환경변수로 절대 경로 지정.

```
[KCCL] Plugin missing symbol 'kccl_plugin_register'
```
→ `kccl_plugin_register` 함수가 `extern "C"` 없이 C++로 컴파일됨. C++ 파일이면 반드시:
```cpp
extern "C" kccl_plugin_ops_t* kccl_plugin_register(void) { ... }
```

### wait timeout (KCCL_ERR_TIMEOUT)

```
[KCCL] wait timeout after 30000000 us from rank X
```
→ signal이 도달하지 않음. 원인:
1. `put`이 실제로 원격 메모리에 데이터를 기록했는지 확인 (`mem_register` 누락?)
2. `signal`의 atomic write가 원격 세마포어 주소를 정확히 가리키는지 확인
3. inter-node: IB RDMA MR이 올바르게 등록되어 rkey/remote_addr이 정확한지 확인

### AllReduce 결과 불일치 (FAIL)

```
[FAIL] AllReduce mismatch at [12345]: got 0.000000, expected 10.000
```
→ `put` 후 데이터가 올바른 오프셋에 쓰였는지 확인. Ring AllReduce에서 `remote_buf->ptr`이 수신 랭크의 `recvbuf + send_offset`을 가리켜야 함. `channel_create` 시 원격 버퍼 주소 교환 로직 점검.

### reduce 결과 오류

SUM reduce에서 기대값보다 크거나 작은 경우: dtype 불일치 또는 count 오류.
`KCCL_DTYPE_FLOAT32` 처리 시 `float*`로 캐스팅하고 있는지 확인.

### RDMA 등록 실패

RDMA MR 등록(`ibv_reg_mr` 또는 SDK의 메모리 등록 API) 실패 시:
- `ulimit -l unlimited` (memlock 제한 해제)
- `sudo` 권한 또는 CAP_IPC_LOCK capability 필요
- MLNX OFED 재설치 필요 여부 확인: `ofed_info -s`

### 세마포어 값 리셋 필요

같은 communicator 재사용 시 세마포어 값이 이전 실행에서 누적된 경우:
`comm_destroy` → `comm_create`로 세마포어를 0으로 초기화하거나, `sem_create` 시 항상 0으로 초기화 확인.

---

*문의: Hooyoung Ahn (ahnhy@etri.re.kr), Sookwang Lee (2sookwang@etri.re.kr) / ETRI*
*레퍼런스: MSCCL++ (ASPLOS'26)*
