# K-DPU plugin performance

What the RDMA transport reaches today, and how settings change it. Figures
are bus bandwidth in Gb/s per rank, for FP32 SUM AllReduce on two ranks
(one per host) with 2 x 200 Gb/s RoCE v2 NICs, each rank bound to the
NUMA node of its NIC. ConnectX-7 and MangoBoost RoCE AI reach the same
bandwidth.

## Summary (64 MiB, default settings)

| Ports per rank | Out-of-place | In-place |
|----------------|--------------|----------|
| 1 | 180 | 140 |
| 2 | 350 | 220 |

With two ports, out-of-place AllReduce reaches about 95% of `ib_write_bw`
on the same links. In-place is limited by host memory bandwidth (see
[In-place AllReduce](#in-place-allreduce)).

## Message size

Out-of-place AllReduce, two ports per rank:

| Size | 1 MiB | 4 MiB | 16 MiB | 64 MiB – 1 GiB |
|------|-------|-------|--------|----------------|
| Gb/s | 110–145 | 220–245 | 325 | 350 |

Small messages are bound by signal latency, which depends on the NIC.
Sizes from 256 MiB up need hugepages (see [Large buffers](#large-buffers)).

## Settings

Two ports per rank, 64 MiB, one setting changed at a time.

### `KCCL_RING_WINDOW` — pieces in flight per ring step

| Window | 1 | 2 | 4 | 8 (default) | 16 |
|--------|---|---|---|-------------|----|
| Out-of-place | 180 | 255 | 310 | 350 | 350 |

Needs a plugin with `signal_post()`, which the K-DPU plugin provides.

### `KCCL_RING_PIECE_BYTES` — ring piece size

| Piece | 256 KiB | 512 KiB | 1 MiB (default) | 2 MiB | 4 MiB |
|-------|---------|---------|-----------------|-------|-------|
| Out-of-place | 170 | 320 | 350 | 335 | 330 |

### `KCCL_HOST_THREADS` — host reduce and copy threads

| Threads | 1 | 2 | 4 (default) | 8 |
|---------|---|---|-------------|---|
| Out-of-place | 125 | 235 | 350 | 340 |
| In-place | 80 | 130 | 220 | 260 |

Use 8 threads for in-place AllReduce on two 200 Gb/s ports, with that many
free cores on the rank's NUMA node.

### `KCCL_DPU_WR_BYTES` — largest RDMA write per work request

| WR size | 64 KiB | 256 KiB (default) | 1 MiB |
|---------|--------|-------------------|-------|
| Out-of-place | 325 | 350 | 180 |

Puts are striped across ports one work request at a time, so keep the WR
size at most half of `KCCL_RING_PIECE_BYTES`.

## Host environment

### Large buffers

With 4 KiB pages, NIC address translation can limit large registered
buffers: from 256 MiB up, AllReduce may fall below half of the figures
above. Backing the window and send buffers with 1 GiB hugetlb pages keeps
350 Gb/s up to 1 GiB; 2 MiB hugetlb pages work as well.

### NUMA

Bind each rank to the NUMA node of its NIC (`numactl --cpunodebind
--membind`); the plugin warns when it cannot run there.

## In-place AllReduce

In-place, each rank saves the part of its input that peers will overwrite
before their data lands. The extra copy adds host memory traffic, so with
two 200 Gb/s ports memory bandwidth, not the network, sets the limit. Use
out-of-place where possible; otherwise set `KCCL_HOST_THREADS=8`.
