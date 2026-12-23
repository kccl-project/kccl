# KCCL K-DPU 플러그인 사용 가이드

**대상 독자:** RoCE v2 NIC(MangoBoost RoCE AI 기준)로 여러 호스트에서 KCCL 집합통신을 실행하는 사용자  
**버전:** KCCL 1.0.0  

---

## 목차

1. [개요](#1-개요)
2. [빌드](#2-빌드)
3. [호스트 준비](#3-호스트-준비)
4. [혼잡 제어 설정 (DCQCN)](#4-혼잡-제어-설정-dcqcn)
5. [실행](#5-실행)
6. [애플리케이션에서 사용](#6-애플리케이션에서-사용)
7. [주요 설정](#7-주요-설정)
8. [트러블슈팅](#8-트러블슈팅)

플러그인 구조, 전체 파라미터, 동작 방식은
[src/plugins/dpu/README.md](../src/plugins/dpu/README.md)(영문)를 참고한다.

---

## 1. 개요

`libkccl_plugin_dpu.so`(`KCCL_DEVICE_KDPU`)는 libibverbs로 RoCE v2 NIC·DPU를
구동해 호스트 간 집합통신을 수행한다. 리덕션과 복사는 호스트 메모리에서 한다.

이 문서는 MangoBoost RoCE AI NIC(2 × 200 Gb/s)와 MangoBoost SDK를 기준으로
설명한다. libibverbs provider가 있는 다른 RoCE v2 NIC도 같은 방식으로 동작하며,
다른 점은 각 절에 따로 적었다.

---

## 2. 빌드

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release -DKCCL_BUILD_DPU_PLUGIN=ON -DKCCL_BUILD_GPU_PLUGIN=OFF
cmake --build build -j
```

configure 출력에서 빌드 타입과 플러그인을 확인한다. MPI가 있으면 예제도 함께 빌드된다.

```
-- ║  Build type  : Release
-- ║  DPU plugin  : ON
```

- `CMAKE_BUILD_TYPE`을 빼면 최적화 없이 빌드되어, 같은 호스트에서 out-of-place
  AllReduce가 약 45 GB/s에서 26 GB/s로 떨어진다.
- GPU 노드가 아니면 `-DKCCL_BUILD_GPU_PLUGIN=OFF`를 준다. CMake가 시스템의 오래된
  `nvcc`를 찾으면 GPU 플러그인 빌드가 실패할 수 있다.

libibverbs 개발 파일이 없으면 프로세스 내 CPU fallback만 빌드된다.

---

## 3. 호스트 준비

모든 호스트에서 실행한다.

### 3-1. 드라이버와 SDK

MangoBoost SDK의
[Software Setup](https://sdk.mangoboost.io/docs/guide/docs_boostx_roce_ai/sw_setup/)
문서대로 설치한다(`mango-drivers`, `mango-cli`, `libmango`, `ibverbs-providers`,
`perftest`).

> **주의:** SDK 설치 문서는 MLNX_OFED가 있으면 먼저 제거하라고 한다. 제거하면 OFED가
> 설치한 verbs 헤더, `libxpmem`, 시스템 Open MPI 같은 패키지가 함께 지워질 수 있고,
> OFED 심볼로 빌드된 `nvidia-peermem`이 더 이상 로드되지 않아 GPUDirect RDMA와
> InfiniBand GPU 통신이 멈춘다. GPU나 InfiniBand 작업도 하는 호스트라면 이 의존성을
> 먼저 확인하고, 제거 후 다시 설치할 패키지를 정해 둔다.

카드가 보이는지 확인한다.

```
$ sudo mango-ctl dev
PCI FPGA Devices
  0000:2a:00.0
    Description: Mango BoostX - RoCE AI
    Network device: ens1np0
    RDMA device: mb_0
    Enabled projects: net rdma
  ...
```

다른 NIC: rdma-core와 제조사 provider를 설치하고 `ibv_devinfo`에 장치가 보이는지 확인한다.

### 3-2. 포트, 주소, MTU

포트마다 RDMA 장치와 netdev가 하나씩 있다. 이 문서는 장치를 `mb_0`, `mb_1`,
netdev를 `ens1np0`, `ens2np0`으로 적는다. 실제 이름은 SDK 버전과 udev 이름 규칙에
따라 다르므로(예: `rocep225s0f0`, `ens3f0np0`) `rdma link`로 확인해 바꿔 쓴다.

포트마다 IPv4 주소를 주고 netdev를 올린다. 주소는 예시다.

```sh
sudo ip addr add 192.168.10.1/24 dev ens1np0
sudo ip link set dev ens1np0 mtu 1500 up
```

netdev MTU 1500이면 RDMA MTU는 1024다. MTU를 4500으로 올리면 RDMA MTU가 4096이 되지만,
경로의 모든 스위치 포트에서 jumbo frame을 켜야 한다. 이 문서의 출력은 모두 MTU 1500에서
쟀다.

```
$ rdma link
link mb_0/1 state ACTIVE physical_state LINK_UP netdev ens1np0
link mb_1/1 state ACTIVE physical_state LINK_UP netdev ens2np0
```

한 호스트의 두 포트가 같은 서브넷에 있으면, 다른 포트가 ARP에 대신 응답해
RDMA 트래픽이 엉뚱한 포트로 갈 수 있다. 다음을 설정한다. `all`은 호스트의 모든
인터페이스에 적용되므로, 공유 호스트라면 RDMA 포트(`net.ipv4.conf.<netdev>.*`)에만
설정해도 된다.

```sh
sudo sysctl -w net.ipv4.conf.all.arp_ignore=1 net.ipv4.conf.all.arp_announce=2
```

perftest로 호스트 간 연결을 확인한다. 200 Gb/s 포트에서 약 185 Gb/s가 나오면
정상 범위다.

```
hostB$ ib_write_bw -d mb_0 -x 3 -F --report_gbits
hostA$ ib_write_bw -d mb_0 -x 3 -F --report_gbits 192.168.10.2
 ...
 Mtu             : 1024[B]
 Link type       : Ethernet
 GID index       : 3
 ...
 #bytes     #iterations    BW peak[Gb/sec]    BW average[Gb/sec]   MsgRate[Mpps]
 65536      5000             184.89             184.85               0.352566
```

이 문서의 출력은 모두 netdev MTU 1500(RDMA MTU 1024), DCQCN을 켠 2 × 200 Gb/s
RoCE AI 두 호스트(Intel Xeon Gold 6438N, 호스트마다 NIC의 NUMA 노드에 rank 고정)에서
측정했다.

### 3-3. 메모리 제한과 NUMA

```sh
ulimit -l unlimited                                  # 또는 /etc/security/limits.conf의 memlock
cat /sys/class/infiniband/mb_0/device/numa_node      # rank를 이 NUMA 노드에서 실행
```

### 3-4. Hugepage

RDMA로 등록하는 window와 송신 버퍼는 2 MiB 또는 1 GiB hugepage로 할당한다.
4 KiB 페이지로 수백 MiB 이상을 등록하면 NIC의 주소 변환이 늘어나, 특히 패킷
손실이 있을 때 대역폭이 크게 떨어질 수 있다. rank가 실행되는 NUMA 노드에 예약한다.

**2 MiB 페이지** (실행 중에 예약, 재부팅하면 사라짐). `<N>`은 3-3절에서 확인한
NUMA 노드다.

```sh
echo 8192 | sudo tee /sys/devices/system/node/node<N>/hugepages/hugepages-2048kB/nr_hugepages   # node<N>에 16 GiB
```

**1 GiB 페이지** (부팅 시 예약).

> **주의:** 호스트를 재부팅해야 하고, 예약한 메모리(아래 예에서 64 GiB)는 hugepage를
> 쓰지 않는 프로그램이 사용할 수 없다. 커널 인자로 예약하면 NUMA 노드에 나눠
> 예약되므로, rank의 노드에 충분히 있는지 확인한다.

`/etc/default/grub`의 `GRUB_CMDLINE_LINUX`에 옵션을 추가한다(파일 수정):

```
GRUB_CMDLINE_LINUX="... default_hugepagesz=1G hugepagesz=1G hugepages=64"
```

GRUB 설정을 갱신하고 재부팅한다:

```sh
sudo update-grub && sudo reboot
```

재부팅 후 노드별 예약 수를 확인한다.

```
$ cat /sys/devices/system/node/node*/hugepages/hugepages-1048576kB/nr_hugepages
32
32
```

**애플리케이션에서 사용**: `mmap`에 `MAP_HUGETLB`를 주고, 크기를 페이지 크기의
배수로 맞춘 뒤 `kccl_dpu_bootstrap()`이나 `kccl_mem_register()`에 넘긴다.

```c
#include <sys/mman.h>
#include <linux/mman.h>                       /* MAP_HUGE_1GB, MAP_HUGE_2MB */

size_t sz = (bytes + (1UL << 30) - 1) & ~((1UL << 30) - 1);   /* 1 GiB 배수 */
void* buf = mmap(NULL, sz, PROT_READ | PROT_WRITE,
                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_1GB, -1, 0);
if (buf == MAP_FAILED) { /* 예약된 hugepage 부족: 4 KiB 페이지로 대체 */ }
```

**hugetlb 예약 없이 (transparent hugepage)**: 64 MiB 이상인 버퍼를 2 MiB 경계에
2 MiB 배수 크기로 할당하고, 처음 쓰기 전에 `madvise(MADV_HUGEPAGE)`를 호출한다.
`kccl_mem_alloc()`은 64 MiB 이상에서 이렇게 할당한다. THP 설정이 `madvise`나
`always`여야 한다.

```c
size_t sz = (bytes + (2UL << 20) - 1) & ~((2UL << 20) - 1);   /* 2 MiB 배수 */
void* buf = aligned_alloc(2UL << 20, sz);
madvise(buf, sz, MADV_HUGEPAGE);                               /* 처음 쓰기 전에 */
```

플러그인은 64 MiB 이상인 버퍼를 등록할 때 이미 쓴 버퍼도 transparent hugepage로
옮기고(Linux 6.1 이상), 옮기지 못하면 경고를 한 번 출력한다.
`KCCL_DPU_HUGE_PAGES=0`이면 이 동작을 끈다.

**코드를 고치지 않을 때** (예: 이미 빌드된 프로그램): transparent hugepage를 `always`로
두면 `malloc`/`aligned_alloc`으로 잡은 큰 버퍼도 2 MiB 페이지를 쓴다. 이 설정은
호스트의 모든 프로세스에 적용된다.

```sh
echo always | sudo tee /sys/kernel/mm/transparent_hugepage/enabled
```

실행 중에 `/proc/meminfo`에서 `HugePages_Free`가 줄거나(hugetlb)
`AnonHugePages`가 늘면(THP) 적용된 것이다.

---

## 4. 혼잡 제어 설정 (DCQCN)

RoCE v2는 Ethernet 위에서 동작하므로 부하가 몰리면 패킷이 버려진다. 집합통신은
여러 rank가 동시에 보내기 때문에, 혼잡 제어 없이 실행하면 대역폭이 낮거나
들쭉날쭉하고 `transport retry counter exceeded` 오류나 timeout이 난다.

RoCE AI에서는 내장 DCQCN 알고리즘을 모든 포트에 실행한다. 처음 한 번은 혼잡
제어를 카드의 프로세서(SoC)로 넘기고 드라이버를 다시 올린다
([Advanced Features](https://sdk.mangoboost.io/docs/guide/docs_boostx_roce_ai/advanced/) 참고).

> **주의:** `proj disable rdma` / `proj enable rdma`는 카드의 RDMA 기능을 다시
> 올리므로, 그 카드에서 실행 중인 RDMA 작업이 모두 끊긴다. `mgmt net config`는 호스트와
> 카드 SoC 사이의 관리 네트워크에 주소를 준다. 아래 주소는 예시이므로 다른 네트워크와
> 겹치지 않게 정한다.

```sh
sudo mango-ctl rdma pcc mode set all soc
sudo mango-ctl proj disable rdma
sudo mango-ctl proj enable rdma
sudo mango-ctl mgmt net config mango_mgmt0 --host-ip 192.168.100.1 --soc-ip 192.168.100.2 --subnet 24
```

DCQCN을 적용하고 시작한다.

```sh
sudo mango-ctl rdma pcc apply all dcqcn
sudo mango-ctl rdma pcc start all
```

```
$ sudo mango-ctl rdma pcc status
Device: mb_0
============================================================
Algorithm: dcqcn
Number of PCC threads: 1
Parameters:
  g: 0.00390625
  max_fast_steps: 3
  max_window: 524288
  min_window: 4096
  threshold: 0
  wai: 80
...
```

- 실행 중에 파라미터를 바꿀 수 있다:
  `sudo mango-ctl rdma pcc update-params all dcqcn --param g=0.0625`
- 중지: `sudo mango-ctl rdma pcc stop all`

DCQCN은 스위치의 ECN 마킹에 반응하므로, RDMA 트래픽이 지나는 스위치 큐에 ECN을
켠다. 플러그인은 traffic class `KCCL_DPU_TC`(기본 0, DSCP = TC >> 2)로 보내므로
이 DSCP를 ECN이 켜진 큐에 매핑한다.

스위치에서 ECN을 쓸 수 없으면 NIC가 혼잡을 스스로 감지하는 CFR(configuration-free
RoCE)을 쓴다. PCC 알고리즘이 실행 중이면 PCC가 우선한다.

```
$ sudo mango-ctl rdma pcc stop all
$ sudo mango-ctl rdma cfr enable mb_0
$ mango-ctl rdma cfr status mb_0
mb_0: CFR Write: Enabled, Read: Enabled
```

다른 NIC: 제조사 도구로 DCQCN을 켜고, 스위치 ECN은 위와 같이 설정한다.

---

## 5. 실행

### 5-1. 호스트당 1 rank

`examples/dpu_collectives_mpi`는 모든 집합통신을 크기별로 검증하고 AllReduce와
AllGather 대역폭을 출력한다. 호스트마다 rank 하나가 두 포트를 함께 쓴다. 장치 이름과
NUMA 노드(`0`)는 3-2절, 3-3절에서 확인한 값으로 바꾼다.

```sh
mpirun -np 2 -H hostA,hostB --bind-to none \
    -x KCCL_DPU_IB_DEV=mb_0,mb_1 -x KCCL_HOST_THREADS=8 \
    numactl --cpunodebind=0 --membind=0 ./build/examples/dpu_collectives_mpi
```

출력(일부 크기만 발췌):

```
[KCCL:dpu] rdma: mb_0 port 1 gid[3]=::ffff:192.168.10.1 mtu=1024
[KCCL:dpu] rdma: mb_1 port 1 gid[3]=::ffff:192.168.11.1 mtu=1024
[KCCL:dpu] Initialized (device_id=0, transport=rdma)
AllReduce out of place
       bytes      AR us   AR algbw   AR busbw        AG us   AG algbw   AG busbw
        1024       21.1       0.05       0.05         15.3       0.13       0.07
        4096       21.8       0.19       0.19         15.5       0.53       0.26
       16384       23.4       0.70       0.70         17.9       1.83       0.92
       65536       27.6       2.37       2.37         23.7       5.54       2.77
      262144       42.6       6.15       6.15         43.2      12.12       6.06
     1048576       59.6      17.59      17.59         56.1      37.41      18.70
     4194304      126.1      33.26      33.26        127.1      66.01      33.00
    16777216      381.1      44.02      44.02        425.0      78.95      39.48
    33554432      746.1      44.97      44.97        800.5      83.83      41.91
    67108864     1479.1      45.37      45.37       1762.1      76.17      38.08
PASSED (2 ranks)
```

- 대역폭 단위는 GB/s다(× 8 = Gb/s). 포트 두 개(400 Gb/s)에서 out-of-place
  AllReduce는 64 MiB에서 45.4 GB/s(363 Gb/s)다. AllGather busbw는 32 MiB에서
  41.9 GB/s(335 Gb/s)로 가장 높고, 64 MiB에서 38.1 GB/s(305 Gb/s)다.
- AllReduce는 기본으로 out-of-place(송신 버퍼 → window)로 잰다. 세 번째 인자를
  `1`로 주면 in-place로 재며, 이때는 호스트 메모리 대역폭에 묶여 64 MiB에서
  36.0 GB/s(288 Gb/s)다.
- `KCCL_HOST_THREADS`(기본 4)를 8로 올려도 out-of-place AllReduce는 같다. 8은
  AllGather(64 MiB: 24.9 → 38.1 GB/s)와 in-place AllReduce(64 MiB: 31.0 → 36.0 GB/s)에서
  빠르다. rank의 NUMA 노드에 그만큼 빈 코어가 있을 때만 쓰고, 그렇지 않으면 기본값을 둔다.
- 장치를 열지 못하면 `[KCCL:dpu] RDMA unavailable ...`와
  `kccl_dpu_init(NULL) failed`를 출력하고 종료한다([트러블슈팅](#8-트러블슈팅)).
- 인자: `[max_bytes=67108864] [iters=20] [inplace=0|1]`

### 5-2. 호스트당 2 rank (계층형 AllReduce)

한 포트를 두 rank가 공유하면 안 된다. 호스트 안의 rank는 CPU 플러그인으로 묶고,
호스트 간에는 rank마다 다른 포트로 DPU 플러그인을 쓰는 `kccl_allreduce_hier`를 쓴다.
rank마다 `KCCL_DPU_IB_DEV`를 다르게 주는 래퍼 스크립트를 쓴다.

```sh
cat > rank.sh <<'EOF'
#!/bin/sh
devs="mb_0 mb_1"
export KCCL_DPU_IB_DEV=$(echo $devs | cut -d' ' -f$((OMPI_COMM_WORLD_LOCAL_RANK + 1)))
exec numactl --cpunodebind=0 --membind=0 "$@"
EOF
chmod +x rank.sh
mpirun -np 4 -H hostA:2,hostB:2 --bind-to none ./rank.sh ./build/examples/allreduce_hier_cpu_dpu
```

출력(일부 크기만 발췌):

```
2 hosts x 2 ranks: cpu level + dpu level
       bytes         us      algbw      busbw
        1024       23.2       0.04       0.07
       16384       26.5       0.62       0.93
      262144       78.8       3.33       4.99
     1048576      218.3       4.80       7.20
     4194304      673.0       6.23       9.35
    16777216     2825.5       5.94       8.91
    67108864    10646.5       6.30       9.46
PASSED (4 ranks)
```

rank당 포트 하나(200 Gb/s)를 쓰고, 호스트 안의 reduce-scatter/all-gather가 더해져
호스트당 1 rank보다 느리다. 계층 구성과 옵션은
[`include/kccl/kccl.h`](../include/kccl/kccl.h)의 `kccl_allreduce_hier()` 설명을 참고한다.

---

## 6. 애플리케이션에서 사용

```c
#include <kccl/kccl.h>
#include <kccl/kccl_plugin_dpu_ext.h>
extern kccl_plugin_ops_t* kccl_plugin_register(void);   /* -lkccl_plugin_dpu로 링크 */

kccl_dpu_init("dev=mb_0+mb_1");                          /* DPU communicator 생성 전에 한 번 */
kccl_comm_create(&comm, nranks, rank, kccl_plugin_register(), &cfg);
kccl_dpu_bootstrap(comm, recvbuf, bytes, allgather, ctx); /* 모든 rank에서 */
kccl_allreduce(recvbuf, recvbuf, count, KCCL_DTYPE_FLOAT32, KCCL_REDUCE_SUM, comm, NULL);
kccl_comm_destroy(comm);
kccl_dpu_finalize();
```

- `allgather`는 애플리케이션의 out-of-band 교환 함수(MPI, 소켓 등)로, bootstrap에서 한 번 쓴다.
- `recvbuf`는 피어가 쓰는 window다(AllGather/AllToAll은 `nranks * count`개).
  `cfg.max_buffer_size`는 가장 큰 메시지 이상으로 설정한다.
- 재사용하는 송신 버퍼는 `kccl_dpu_init` 뒤에
  `kccl_mem_register(&h, buf, size, KCCL_MEM_HOST, comm)`로 등록한다.
  등록하지 않은 버퍼는 staging 버퍼를 거쳐 복사된다.

---

## 7. 주요 설정

| 설정 | 기본값 | 설명 |
|---|---|---|
| `KCCL_DPU_IB_DEV` (`dev=`) | 첫 번째 active RoCE 포트 | 사용할 장치. `mb_0,mb_1`이면 두 포트에 나눠 보냄(rank당 최대 4개, 모든 rank가 같은 개수) |
| `KCCL_DPU_GID_INDEX` (`gid=`) | 첫 RoCE v2 IPv4 GID | GID index |
| `KCCL_DPU_TC` | 0 | Traffic class (DSCP = TC >> 2). 스위치 ECN 큐와 맞춤 |
| `KCCL_HOST_THREADS` | 4 | 호스트 리덕션·복사 스레드 수 |

`kccl_dpu_init(NULL)`은 `KCCL_DPU_OPTS`에서 옵션을 읽는다. 나머지 파라미터(timeout,
재전송 횟수, ring 튜닝 등)는 [README](../src/plugins/dpu/README.md#rdma-transport),
측정 결과는 [performance.md](../src/plugins/dpu/performance.md)를 참고한다.

---

## 8. 트러블슈팅

| 메시지 또는 증상 | 조치 |
|---|---|
| `RDMA unavailable (built without libibverbs, or no usable device)`, 이어서 `kccl_dpu_init(NULL) failed` | libibverbs 개발 파일을 설치하고 다시 빌드. `KCCL_DPU_IB_DEV`의 장치 이름과 `rdma link`의 ACTIVE 상태 확인. `kccl_dpu_init()`을 부르지 않는 애플리케이션은 대신 `transport=CPU-fallback`으로 초기화된다 |
| `port <n> is not active` / `is not RoCE` | netdev를 올린다. RoCE v2만 지원 |
| `has no RoCE v2 IPv4 GID` | netdev에 IPv4 주소를 주거나 `KCCL_DPU_GID_INDEX` 지정 |
| `ibv_reg_mr(...) failed: Cannot allocate memory` | rank 실행 환경에서 `ulimit -l unlimited` |
| `transport retry counter exceeded` | 혼잡 제어 실행(4절), 같은 포트 간 `ib_write_bw` 확인, ARP 설정(3-2절) |
| `wait timeout` / `timed out waiting for a ...` | 다른 rank의 출력부터 확인. rank마다 다른 포트, 혼잡 제어 확인 |
| `ranks sharing a port are not supported` | rank마다 다른 포트를 주거나 계층형 AllReduce(5-2절) 사용 |
| `is on NUMA node <n>, but this process may not run there` | `--bind-to none`과 `numactl --cpunodebind=<n> --membind=<n>` |
| 대역폭이 `ib_write_bw`보다 크게 낮음, 큰 메시지에서만 떨어짐 | 혼잡 제어(4절), NUMA 배치(3-3절), hugepage(3-4절), 송신 버퍼 등록 확인 |

집합통신이 실패하거나 timeout이 난 communicator는 다시 쓸 수 없으므로 destroy한다.
카드 자체 문제는 SDK의
[Troubleshooting](https://sdk.mangoboost.io/docs/guide/docs_boostx_roce_ai/trouble/)을 참고한다.

---

*문의: [KCCL GitHub issues](https://github.com/kccl-project/kccl/issues)*  
*K-DPU 플러그인 · RoCE AI: [MangoBoost SDK 문서](https://sdk.mangoboost.io/docs/guide/docs_boostx_roce_ai/overview/)*
