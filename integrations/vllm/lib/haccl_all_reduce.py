# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 ETRI (Electronics and Telecommunications Research Institute)
"""HACCL (ETRI KCCL) all-reduce backend for vLLM tensor parallelism.

HACCL is the name under which the KCCL (Korean Collective Communication
Library) system appears in the accompanying publication; the two names
refer to the same library.

Deliberately narrow scope
-------------------------
Only ``all_reduce`` on the **TP group** is routed to HACCL.  Every other
collective -- all_gather, reduce_scatter, broadcast, send/recv, and all
non-TP groups (PP, DP, EP, the CPU group used for control-plane metadata)
-- keeps using NCCL.  This is the minimum needed to measure end-to-end
vLLM inference with HACCL carrying the tensor-parallel AllReduce, and it
avoids re-implementing the whole NCCL surface in KCCL.

How it works
------------
KCCL's ring AllReduce requires the receive buffer to be a *pre-registered*
buffer: peers PUT directly into it, so its address must be known to every
rank at bootstrap time.  vLLM's activation tensors come from the PyTorch
caching allocator at addresses that change per call, so we cannot register
them.  Instead each rank allocates one persistent CUDA-IPC-shareable
scratch buffer, registers it once, and every all-reduce becomes::

    kccl_allreduce(sendbuf=input, recvbuf=scratch)   (KCCL's own stream)
    scratch -> new output tensor  (D2D copy on vLLM's stream)

Only the *receive* buffer has to be the registered one; sendbuf is read
locally, so KCCL reduces straight out of vLLM's tensor and the single
remaining copy is the result read-back.

Bootstrap runs over vLLM's existing CPU (gloo) process group -- CUDA IPC
memory handles for the scratch buffers plus the POSIX-shm names of KCCL's
IPC semaphores are exchanged with ``all_gather_object``.

Requirements / limits
---------------------
* Single node only.  All ranks of the group must share a hostname; the
  inter-node IB plugin is not wired up here.
* CUDA graphs are **not** supported: KCCL synchronises on the host and
  spins on semaphores, which cannot be captured.  Run with
  ``enforce_eager=True`` (``--enforce-eager``).
* Tensors larger than ``VLLM_HACCL_MAX_SIZE_MB`` fall through to the next
  backend in the dispatch chain (NCCL).  Decode activations are far below
  the default, but a large chunked prefill can exceed it -- the counters
  reported by :meth:`log_stats` say how often that happened.

Enable with ``VLLM_USE_HACCL_ALLREDUCE=1``.  Install into vLLM with
``python integrations/vllm/patch_vllm.py``; see ``integrations/vllm/README.md``
for the full measurement recipe.
"""

import base64
import ctypes
import os
import sys

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.logger import init_logger

logger = init_logger(__name__)

# Filled in by _import_kccl() on first use.
_kccl = None


def _cfg(name: str, default):
    """Read a HACCL setting, preferring ``vllm.envs`` then the environment.

    Registering the names in ``vllm.envs`` is the idiomatic vLLM way and makes
    them discoverable, but this module is also dropped into released vLLM
    wheels whose ``envs.py`` has no HACCL entries. Reading through here keeps
    one copy of the file working in both.
    """
    try:
        import vllm.envs as envs  # noqa: PLC0415

        if hasattr(envs, name):
            return getattr(envs, name)
    except Exception:
        pass
    raw = os.environ.get(name)
    if raw is None:
        return default
    if isinstance(default, bool):
        return bool(int(raw))
    if isinstance(default, int):
        return int(raw)
    return raw


def _import_kccl():
    """Import the KCCL ctypes binding (``bindings/python/kccl.py``).

    ``VLLM_HACCL_PYTHON_PATH`` should point at the directory holding
    ``kccl.py``.  That module locates ``libkccl.so`` itself, searching
    ``../../build/`` relative to its own path first, so pointing at a
    source checkout's ``bindings/python`` picks up that tree's build.
    """
    global _kccl
    if _kccl is not None:
        return _kccl

    path = _cfg("VLLM_HACCL_PYTHON_PATH", None)
    if path:
        path = os.path.expanduser(path)
        if path not in sys.path:
            sys.path.insert(0, path)

    import kccl  # noqa: PLC0415

    _kccl = kccl
    return _kccl


class _CudaIpcMemHandle(ctypes.Structure):
    """Mirror of ``cudaIpcMemHandle_t`` (64-byte opaque struct)."""

    _fields_ = [("internal", ctypes.c_char * 64)]


def _load_cudart():
    """Load libcudart and set argtypes for the calls we make.

    ``cudaIpcOpenMemHandle`` takes its handle **by value**.  Without
    explicit argtypes ctypes would degrade the struct to a pointer and the
    call fails with CUDA error 1.
    """
    # Versioned sonames FIRST, and only then the unversioned dev symlink.
    # dlopen resolves a soname to an object already mapped into the process, so
    # asking for "libcudart.so.12" binds to the very runtime torch is using.
    # Asking for plain "libcudart.so" instead resolves through ldconfig to
    # whatever /usr/local/cuda points at -- on the evaluation node a
    # *different* file (CUDA 12.9) than the 12.4 runtime bundled with the
    # torch wheel -- loading a second runtime instance with its own
    # current-device and IPC state.
    lib = None
    for name in (
        "libcudart.so.12",
        "libcudart.so.13",
        "libcudart.so.11.0",
        "libcudart.so",
    ):
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError:
            continue
    if lib is None:
        raise RuntimeError("Cannot load libcudart.so -- is CUDA installed?")

    lib.cudaSetDevice.argtypes = [ctypes.c_int]
    lib.cudaSetDevice.restype = ctypes.c_int
    lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    lib.cudaMalloc.restype = ctypes.c_int
    lib.cudaFree.argtypes = [ctypes.c_void_p]
    lib.cudaFree.restype = ctypes.c_int
    lib.cudaMemcpyAsync.argtypes = [
        ctypes.c_void_p,  # dst
        ctypes.c_void_p,  # src
        ctypes.c_size_t,  # count
        ctypes.c_int,  # kind
        ctypes.c_void_p,  # stream
    ]
    lib.cudaMemcpyAsync.restype = ctypes.c_int
    lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
    lib.cudaStreamSynchronize.restype = ctypes.c_int
    lib.cudaIpcGetMemHandle.argtypes = [
        ctypes.POINTER(_CudaIpcMemHandle),
        ctypes.c_void_p,
    ]
    lib.cudaIpcGetMemHandle.restype = ctypes.c_int
    lib.cudaIpcOpenMemHandle.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        _CudaIpcMemHandle,  # by value -- 64 bytes on the stack
        ctypes.c_uint,
    ]
    lib.cudaIpcOpenMemHandle.restype = ctypes.c_int
    lib.cudaIpcCloseMemHandle.argtypes = [ctypes.c_void_p]
    lib.cudaIpcCloseMemHandle.restype = ctypes.c_int
    lib.cudaDeviceGetP2PAttribute.argtypes = [
        ctypes.POINTER(ctypes.c_int),  # value out
        ctypes.c_int,                  # cudaDeviceP2PAttr
        ctypes.c_int,                  # srcDevice
        ctypes.c_int,                  # dstDevice
    ]
    lib.cudaDeviceGetP2PAttribute.restype = ctypes.c_int
    return lib


_CUDA_P2P_ATTR_PERFORMANCE_RANK = 1
_CUDA_P2P_ATTR_ACCESS_SUPPORTED = 2


def _nvlink_cliques(cudart, dev_ids: list[int]) -> list[list[int]]:
    """Partition rank indices into groups joined by the fastest link.

    A pair is treated as same-clique when P2P access works and the driver
    ranks the path best (performanceRank 0), which on the evaluation node is
    NVLink; cross-clique pairs report a worse rank and travel over PCIe.
    Returns connected components as lists of *rank indices*, each sorted.
    """
    n = len(dev_ids)

    def fast(i: int, j: int) -> bool:
        val = ctypes.c_int(0)
        if cudart.cudaDeviceGetP2PAttribute(
            ctypes.byref(val), _CUDA_P2P_ATTR_ACCESS_SUPPORTED,
            dev_ids[i], dev_ids[j]
        ) != 0 or val.value == 0:
            return False
        if cudart.cudaDeviceGetP2PAttribute(
            ctypes.byref(val), _CUDA_P2P_ATTR_PERFORMANCE_RANK,
            dev_ids[i], dev_ids[j]
        ) != 0:
            return False
        return val.value == 0

    seen = [False] * n
    comps: list[list[int]] = []
    for start in range(n):
        if seen[start]:
            continue
        stack, comp = [start], []
        while stack:
            v = stack.pop()
            if seen[v]:
                continue
            seen[v] = True
            comp.append(v)
            for w in range(n):
                if w != v and not seen[w] and fast(v, w):
                    stack.append(w)
        comps.append(sorted(comp))
    return comps


def _hier_levels(comps: list[list[int]], rank: int) -> list[list[int]] | None:
    """Level groups for `rank`, fastest link first, or None if not decomposable.

    With cliques {0,1} and {2,3} a rank belongs to two 2-rank groups: its own
    clique, then the ranks holding the same position in every other clique.
    That is the 2-D decomposition kccl_allreduce_hier expects, and it keeps
    all but 1/m of the traffic on the fast link.

    Returns None unless the cliques are equal-sized and cover every rank —
    anything else is left to the flat ring rather than guessed at.
    """
    if len(comps) < 2:
        return None
    m = len(comps[0])
    if any(len(c) != m for c in comps):
        return None
    total = sum(len(c) for c in comps)
    mine = next((c for c in comps if rank in c), None)
    if mine is None or total != m * len(comps):
        return None
    pos = mine.index(rank)
    # Same position in each clique, cliques ordered by their lowest rank.
    across = [c[pos] for c in sorted(comps, key=lambda c: c[0])]
    return [mine, across]


_CUDA_MEMCPY_DEVICE_TO_DEVICE = 3
_CUDA_IPC_LAZY_ENABLE_PEER_ACCESS = 1


class HacclAllreduce:
    """TP all-reduce through the KCCL/HACCL GPU plugin.

    Construction never raises: any unmet precondition sets
    ``self.disabled`` and logs why, so ``CudaCommunicator`` falls back to
    NCCL and the engine still starts.
    """

    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device,
        max_size_bytes: int | None = None,
    ) -> None:
        self.disabled = True
        self.comm = None
        self._plugin = None
        self._scratch_ptr = None
        self._peer_mapped_ptrs: list[int] = []
        self._peer_scratch: dict[int, int] = {}   # peer rank -> mapped scratch
        self._level_comms: list = []              # fastest link class first
        self._level_groups: list[list[int]] = []
        self._level_shm: list[str] = []
        # Floor for using the hierarchy at all. 8 MiB is KCCL's own switch to
        # the *pipelined* hierarchy schedule (KCCL_HIER_SLICE_TARGET 4 MiB x 2
        # slices); below it KCCL runs the sequential schedule, which races in
        # this multi-process setting. Routing only >= this size means the racy
        # path is never entered, and it costs nothing: measured at TP=4, the
        # flat ring is already as fast as or faster than the hierarchy for
        # everything below ~1 MB, which is the whole decode range.
        self._hier_min_bytes = _cfg("VLLM_HACCL_HIER_MIN_KIB", 8192) * 1024
        self._cudart = None
        # raw cudaStream_t -> KCCL stream handle. See _kccl_stream().
        # VLLM_HACCL_ADOPT_STREAM=0 disables adoption and runs every call
        # through the two-host-drain path; it exists to A/B the stream plumbing
        # against the algorithm itself, not because anything needs it off.
        self._adopted_streams: dict[int, object] = {}
        self._adopt_supported = _cfg("VLLM_HACCL_ADOPT_STREAM", True)
        # Probe knob: adopt the stream but keep the pre-call drain anyway.
        # Isolates "which stream KCCL runs on" from "who waits for the
        # producer", which the A/B measurements show are not the same effect.
        self._adopt_front_drain = _cfg("VLLM_HACCL_ADOPT_FRONT_DRAIN", False)
        self.n_haccl = 0
        self.n_fallback = 0

        self.group = group
        self.device = device
        # vLLM always passes an indexed cuda device; fall back defensively so a
        # bare torch.device("cuda") cannot turn into int(None) below.
        self.device_index = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        self.rank = dist.get_rank(group=group)
        self.world_size = dist.get_world_size(group=group)
        self.max_size = (
            max_size_bytes
            if max_size_bytes is not None
            else _cfg("VLLM_HACCL_MAX_SIZE_MB", 128) * 1024 * 1024
        )

        if self.world_size < 2:
            logger.debug("HACCL all-reduce: world_size=1, nothing to do.")
            return

        try:
            self._init_haccl()
        except Exception as e:
            self._cleanup()
            if _cfg("VLLM_HACCL_STRICT", False):
                # Measurement runs must never silently report NCCL numbers as
                # HACCL numbers.
                raise RuntimeError(
                    f"HACCL all-reduce initialisation failed: {e}. "
                    "VLLM_HACCL_STRICT=1 is set, so this is fatal instead of "
                    "falling back to NCCL."
                ) from e
            logger.warning(
                "HACCL all-reduce disabled -- initialisation failed: %s. "
                "Falling back to NCCL.",
                e,
            )
            return

        self.disabled = False
        logger.info(
            "HACCL all-reduce enabled: KCCL %s, gpu plugin, world_size=%d, "
            "rank=%d, device=cuda:%d, scratch=%d MiB, p2p=%s",
            _import_kccl().version(),
            self.world_size,
            self.rank,
            self.device_index,
            self.max_size // (1024 * 1024),
            _cfg("VLLM_HACCL_USE_P2P", True),
        )

    # ── bootstrap ────────────────────────────────────────────────────────

    def _init_haccl(self) -> None:
        kccl = _import_kccl()

        # All ranks must be on one node: only the GPU (NVLink/PCIe) plugin is
        # wired up here, not the inter-node IB plugin.
        hostnames: list[str | None] = [None] * self.world_size
        dist.all_gather_object(hostnames, os.uname().nodename, group=self.group)
        if len(set(hostnames)) != 1:
            raise RuntimeError(
                f"ranks span multiple nodes ({sorted(set(hostnames))}); "
                "HACCL integration is single-node only"
            )

        # KCCL resolves peer devices for P2P by rank->device id, so every rank
        # must agree on the physical device indices.  Per-process
        # CUDA_VISIBLE_DEVICES remapping would make every rank report device 0
        # and break both the IPC mapping and cudaMemcpyPeer.
        dev_ids: list[int | None] = [None] * self.world_size
        dist.all_gather_object(dev_ids, int(self.device_index), group=self.group)
        if len(set(dev_ids)) != self.world_size:
            raise RuntimeError(
                f"ranks do not map to distinct CUDA devices ({dev_ids}); "
                "unset per-process CUDA_VISIBLE_DEVICES to use HACCL"
            )

        self._cudart = _load_cudart()

        # Pin the device on *this* libcudart handle. Normally ctypes resolves
        # to the same already-loaded libcudart torch uses, so it inherits
        # torch's current device -- but if it ever resolves to a second
        # instance, that instance's current device would still be 0 and every
        # allocation below would land on the wrong GPU.
        rc = self._cudart.cudaSetDevice(int(self.device_index))
        if rc != 0:
            raise RuntimeError(
                f"cudaSetDevice({self.device_index}) failed: CUDA error {rc}"
            )

        # Persistent scratch buffer, allocated with a raw cudaMalloc so we own
        # the base address CUDA IPC requires (the torch caching allocator
        # hands out interior pointers).
        ptr = ctypes.c_void_p()
        rc = self._cudart.cudaMalloc(ctypes.byref(ptr), self.max_size)
        if rc != 0:
            raise RuntimeError(f"cudaMalloc({self.max_size}) failed: CUDA error {rc}")
        self._scratch_ptr = ptr.value

        handle = _CudaIpcMemHandle()
        rc = self._cudart.cudaIpcGetMemHandle(
            ctypes.byref(handle), ctypes.c_void_p(self._scratch_ptr)
        )
        if rc != 0:
            raise RuntimeError(f"cudaIpcGetMemHandle failed: CUDA error {rc}")

        # Held on self: KCCLComm keeps only the raw ops pointer, so the plugin
        # wrapper (which owns the dlopen'd handle) must outlive it.
        self._plugin = kccl.KCCLPlugin("gpu")
        self.comm = kccl.KCCLComm(
            self.world_size,
            self.rank,
            self._plugin,
            device=kccl.DEVICE_GPU,
            device_id=int(self.device_index),
            max_buffer_size=self.max_size,
        )

        # Tell KCCL the true rank->device map before P2P channels are built.
        set_rank_device = kccl._lib.kccl_comm_set_rank_device
        set_rank_device.restype = ctypes.c_int
        set_rank_device.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        for peer, dev in enumerate(dev_ids):
            kccl._check(
                set_rank_device(self.comm._comm, peer, int(dev)),
                "set_rank_device",
            )

        # KCCL's default semaphore lives on the heap, which peer *processes*
        # cannot reach; swap in a POSIX-shm one. The name only has to be
        # unique, so each rank picks its own and publishes it.
        shm_name = f"/haccl_vllm_sem_r{self.rank}_p{os.getpid()}"
        kccl.comm_setup_ipc_sem(self.comm._comm, shm_name)

        my_info = (base64.b64encode(bytes(handle)).decode(), shm_name)
        all_info: list[tuple[str, str] | None] = [None] * self.world_size
        dist.all_gather_object(all_info, my_info, group=self.group)

        for peer in range(self.world_size):
            if peer == self.rank:
                continue
            peer_b64, peer_shm = all_info[peer]
            peer_handle = _CudaIpcMemHandle.from_buffer_copy(
                base64.b64decode(peer_b64)
            )
            mapped = ctypes.c_void_p()
            rc = self._cudart.cudaIpcOpenMemHandle(
                ctypes.byref(mapped),
                peer_handle,
                ctypes.c_uint(_CUDA_IPC_LAZY_ENABLE_PEER_ACCESS),
            )
            if rc != 0:
                raise RuntimeError(f"cudaIpcOpenMemHandle failed: CUDA error {rc}")
            self._peer_mapped_ptrs.append(mapped.value)
            # Keep the rank association: the hierarchy's level communicators
            # need to register a specific peer's scratch, not just "some peer".
            self._peer_scratch[peer] = mapped.value
            kccl._check(
                kccl._lib.kccl_comm_register_peer_buf(
                    self.comm._comm,
                    peer,
                    ctypes.c_void_p(mapped.value),
                    ctypes.c_size_t(self.max_size),
                ),
                "register_peer_buf",
            )
            kccl.comm_open_peer_ipc_sem(self.comm._comm, peer, peer_shm)

        # Explicit P2P channels make PUTs use cudaMemcpyPeerAsync (the NVLink
        # DMA path) instead of cudaMemcpyDefault.
        if _cfg("VLLM_HACCL_USE_P2P", True):
            kccl.comm_setup_p2p_channels(self.comm._comm)

        # Everyone is registered before the first collective runs.
        dist.barrier(group=self.group)
        self.comm.barrier()

        self._maybe_build_hierarchy(dev_ids)

    # ── topology hierarchy ───────────────────────────────────────────────

    def _maybe_build_hierarchy(self, dev_ids: list[int]) -> None:
        """Build level communicators when the group spans more than one clique.

        A flat ring is the right algorithm only while every rank sits on the
        same fastest link.  TP=4 on the evaluation node does not: the NV4
        cliques are {0,1} and {2,3} with PCIe between them, so a flat ring
        drags most of its traffic onto PCIe — measured 23.4 GB/s at 64 MB
        against NCCL's 43.8.  kccl_allreduce_hier reduce-scatters down the
        hierarchy instead, so only 1/m of the data ever crosses the slow level.

        Leaves the flat path in place (and logs why) whenever the topology does
        not decompose cleanly, rather than guessing at a hierarchy.

        KNOWN BUG — why this is gated off
        ---------------------------------
        Correct below ~2.5 MB and at >=8 MB, but produces wrong sums in a band
        around 3-4 MB (4 ranks, expected 10, observed 4). What has been ruled
        out, measured on the 4-GPU evaluation node:

        * Not KCCL's algorithm.  examples/allreduce_topo_intra.cu, whose level
          decomposition this mirrors exactly, is 20/20 correct at 3, 4 and 6 MB
          and 10/10 at 16 MB with the sequential schedule forced.
        * Not the level structure.  Cliques are detected correctly ({0,1},
          {2,3}) and the groups match the reference's rank = g1*n0 + g0
          decomposition, so paired ranks always hold the same window.
        * Not dtype.  fp32 fails too, just at a different size.
        * Not a size threshold.  At equal *bytes* fp16 fails at 3 MB where fp32
          passes, and the boundary moves between runs -- so this is a race, not
          a limit.  (>=8 MB passing is consistent: that is where KCCL switches
          to its pipelined schedule, a different code path.)
        * Not level scratch sizing.  Matching the reference's
          max_buffer_size = message for every level changed nothing.
        * Not rank->device ordering.  GPU channels are created lazily in
          setup_p2p_channels(), after set_rank_device().

        What is left, and where to look next: this is the only multi-*process*
        user of the hierarchy (the reference is multi-threaded in one process,
        so its semaphores are plain heap atomics in a shared address space,
        whereas here every level carries its own POSIX-shm IPC semaphore).  The
        prime suspect is therefore cross-process visibility between a level's
        P2P DMA and the next level's shm semaphore -- i.e. the level_barrier /
        level_handoff_flush boundary, which is what orders one level's writes
        against the next level's landing in the same recvbuf.
        """
        kccl = _kccl
        if self.world_size < 4:
            return  # one clique, or a 2-rank group: flat *is* the hierarchy

        if not _cfg("VLLM_HACCL_HIER", True):
            logger.info(
                "HACCL all-reduce: hierarchy disabled by VLLM_HACCL_HIER=0; "
                "the flat ring will carry part of its traffic over PCIe."
            )
            return

        comps = _nvlink_cliques(self._cudart, dev_ids)
        levels = _hier_levels(comps, self.rank)
        if levels is None:
            logger.info(
                "HACCL all-reduce: topology %s does not decompose into "
                "equal-sized cliques — keeping the flat ring.",
                comps,
            )
            return

        # Every level gets the full message, matching the known-good reference
        # bootstrap in examples/allreduce_topo_intra.cu (cfg.max_buffer_size =
        # nbytes for both levels). Sizing deeper levels down to the count/m
        # they actually touch looked safe -- level 0 holds the accumulator and
        # only it needs the whole buffer -- but it is a deviation, and while
        # this path is still wrong every deviation stays out.
        for lvl, group in enumerate(levels):
            nranks = len(group)
            local = group.index(self.rank)
            comm = kccl.KCCLComm(
                nranks, local, self._plugin,
                device=kccl.DEVICE_GPU,
                device_id=int(self.device_index),
                max_buffer_size=self.max_size,
            )
            # A level renumbers its members from 0, so local rank 1 of the
            # cross-clique level is device 2 — the plugin must be told.
            for i, r in enumerate(group):
                kccl.comm_set_rank_device(comm._comm, i, int(dev_ids[r]))
            shm = f"/haccl_vllm_sem_L{lvl}_r{self.rank}_p{os.getpid()}"
            kccl.comm_setup_ipc_sem(comm._comm, shm)
            self._level_comms.append(comm)
            self._level_groups.append(group)
            self._level_shm.append(shm)

        # One exchange for every level's semaphore name; publishing also fences
        # creation before any peer tries to open.
        all_shm: list[list[str] | None] = [None] * self.world_size
        dist.all_gather_object(all_shm, self._level_shm, group=self.group)

        for lvl, (comm, group) in enumerate(zip(self._level_comms,
                                                self._level_groups)):
            for i, r in enumerate(group):
                if r == self.rank:
                    continue
                ptr = self._peer_scratch.get(r)
                if ptr is None:
                    raise RuntimeError(
                        f"level {lvl}: no mapped scratch for rank {r}")
                kccl._check(
                    kccl._lib.kccl_comm_register_peer_buf(
                        comm._comm, i,
                        ctypes.c_void_p(ptr),
                        ctypes.c_size_t(self.max_size)),
                    "register_peer_buf(level)")
                kccl.comm_open_peer_ipc_sem(comm._comm, i, all_shm[r][lvl])
            if _cfg("VLLM_HACCL_USE_P2P", True):
                kccl.comm_setup_p2p_channels(comm._comm)

        dist.barrier(group=self.group)
        for comm in self._level_comms:
            comm.barrier()

        logger.info(
            "HACCL all-reduce: hierarchical over %d levels %s "
            "(NVLink cliques %s), used at >= %d KiB; smaller messages stay on "
            "the flat ring",
            len(self._level_groups), self._level_groups, comps,
            self._hier_min_bytes // 1024,
        )

    # ── dispatch gate ────────────────────────────────────────────────────

    def should_haccl_ar(self, inp: torch.Tensor) -> bool:
        """Whether HACCL serves this tensor.

        Every condition here is a property of dtype/shape/contiguity only, so
        all ranks of the TP group answer identically for a given collective.
        A rank-dependent answer would split the group between HACCL and NCCL
        and hang.
        """
        if self.disabled:
            return False
        if inp.dtype not in _torch_to_kccl_dtype():
            return False
        if not inp.is_contiguous():
            return False
        nbytes = inp.numel() * inp.element_size()
        if nbytes == 0:
            return False
        if nbytes > self.max_size:
            # Warn on the first one: a measurement run that quietly served
            # some all-reduces with NCCL must not be reported as pure HACCL,
            # and destroy() (where log_stats runs) is not always reached at
            # interpreter exit.
            if self.n_fallback == 0:
                logger.warning(
                    "HACCL all-reduce: tensor of %d bytes exceeds the %d-byte "
                    "scratch buffer and will be served by NCCL instead. Raise "
                    "VLLM_HACCL_MAX_SIZE_MB to keep every all-reduce on HACCL.",
                    nbytes,
                    self.max_size,
                )
            self.n_fallback += 1
            return False
        return True

    # ── the collective ───────────────────────────────────────────────────

    def _kccl_stream(self, raw: int):
        """KCCL handle for vLLM's stream, cached; None if KCCL cannot adopt.

        Adoption is what removes the two host drains this backend otherwise
        pays per call.  Without it KCCL runs on a stream of its own that vLLM's
        stream knows nothing about, so the operand has to be forced real before
        the call and the result forced real after it -- two full
        synchronisations around a collective that at decode sizes takes about
        as long as one.  With it, both ends are ordered by the stream itself.
        """
        if not self._adopt_supported:
            return None
        st = self._adopted_streams.get(raw)
        if st is None:
            st = self.comm.adopt_stream(raw)
            if st is None:                      # plugin without stream_adopt
                self._adopt_supported = False
                return None
            self._adopted_streams[raw] = st
        return st

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        """Out-of-place SUM all-reduce; returns a fresh tensor."""
        assert not self.disabled
        nbytes = inp.numel() * inp.element_size()
        stream = torch.cuda.current_stream()
        raw_stream = ctypes.c_void_p(stream.cuda_stream)
        kccl_stream = self._kccl_stream(stream.cuda_stream)

        # Only the hierarchy needs the host bridge in front: it is not
        # plumbed for an adopted stream, so KCCL reads `inp` on a stream of
        # its own and the producer has to be drained first.  The flat path
        # below hands KCCL vLLM's stream instead, where gpu_put() orders the
        # transfer behind the producer on the device.
        needs_host_bridge = kccl_stream is None or (
            self._level_comms and nbytes >= self._hier_min_bytes
        )
        if needs_host_bridge or self._adopt_front_drain:
            stream.synchronize()

        # Distinct send/recv buffers on purpose. KCCL only *reads* sendbuf
        # locally, so it can be vLLM's own tensor -- no registration needed --
        # while recvbuf must be the registered buffer peers PUT into. Passing
        # sendbuf == recvbuf instead would take KCCL's in-place path, which
        # needs an accumulator and pays a full-size sendbuf->work copy plus a
        # tail copy on every call (see kccl_collectives.c: "Out-of-place needs
        # no accumulator at all"). This is also the shape KCCL's own all-reduce
        # microbenchmarks measure, so the two sets of numbers stay comparable.
        if self._level_comms and nbytes >= self._hier_min_bytes:
            # Multi-clique group, message big enough to be worth descending the
            # hierarchy: keep all but 1/m of the traffic on NVLink. The size
            # floor also guarantees KCCL picks its pipelined schedule -- see
            # _hier_min_bytes. workbuf=NULL uses level 0's scratch as the
            # accumulator, which is correct while every level is intra-node.
            _kccl.allreduce_hier(
                inp.data_ptr(),
                self._scratch_ptr,
                inp.numel(),
                _torch_to_kccl_dtype()[inp.dtype],
                self._level_comms,
                _kccl.OP_SUM,
            )
        else:
            self.comm.allreduce(
                inp.data_ptr(),
                self._scratch_ptr,
                inp.numel(),
                _torch_to_kccl_dtype()[inp.dtype],
                _kccl.OP_SUM,
                stream=kccl_stream,
            )

        if needs_host_bridge:
            # KCCL ran on a stream of its own, so nothing on vLLM's stream is
            # ordered against its reduce kernels -- drain before reading the
            # result back.  Not needed for an adopted stream: the result and
            # the copy below are on the same stream.
            rc = self._cudart.cudaStreamSynchronize(None)
            if rc != 0:
                raise RuntimeError(f"cudaStreamSynchronize failed: CUDA error {rc}")

        out = torch.empty_like(inp)
        self._memcpy_d2d(out.data_ptr(), self._scratch_ptr, nbytes, raw_stream)
        self.n_haccl += 1
        return out

    def _memcpy_d2d(self, dst: int, src: int, nbytes: int, stream) -> None:
        rc = self._cudart.cudaMemcpyAsync(
            ctypes.c_void_p(dst),
            ctypes.c_void_p(src),
            ctypes.c_size_t(nbytes),
            _CUDA_MEMCPY_DEVICE_TO_DEVICE,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"cudaMemcpyAsync failed: CUDA error {rc}")

    # ── teardown ─────────────────────────────────────────────────────────

    def log_stats(self) -> None:
        """Report how many all-reduces actually went through HACCL.

        A non-zero fallback count means some tensors exceeded
        ``VLLM_HACCL_MAX_SIZE_MB`` and were served by NCCL instead -- it must
        be reported alongside any measurement taken with this backend.
        """
        if self.n_haccl or self.n_fallback:
            logger.info(
                "HACCL all-reduce: %d calls via HACCL, %d fell back to NCCL "
                "(oversized).",
                self.n_haccl,
                self.n_fallback,
            )

    def _cleanup(self) -> None:
        if self.comm is not None:
            for st in self._adopted_streams.values():
                try:
                    self.comm.release_stream(st)
                except Exception:
                    pass
        self._adopted_streams = {}
        for comm in self._level_comms:
            try:
                comm.destroy()
            except Exception:
                pass
        self._level_comms = []
        if self.comm is not None:
            try:
                self.comm.destroy()
            except Exception:
                pass
            self.comm = None
        if self._cudart is not None:
            for ptr in self._peer_mapped_ptrs:
                self._cudart.cudaIpcCloseMemHandle(ctypes.c_void_p(ptr))
            self._peer_mapped_ptrs = []
            if self._scratch_ptr is not None:
                self._cudart.cudaFree(ctypes.c_void_p(self._scratch_ptr))
                self._scratch_ptr = None

    def close(self) -> None:
        if self.disabled and self.comm is None:
            return
        self.log_stats()
        self.disabled = True
        self._cleanup()


_DTYPE_MAP: dict[torch.dtype, int] | None = None


def _torch_to_kccl_dtype() -> dict[torch.dtype, int]:
    """torch dtype -> KCCL dtype, for the types KCCL's SUM kernels cover."""
    global _DTYPE_MAP
    if _DTYPE_MAP is None:
        kccl = _import_kccl()
        _DTYPE_MAP = {
            torch.float16: kccl.DTYPE_FLOAT16,
            torch.bfloat16: kccl.DTYPE_BFLOAT16,
            torch.float32: kccl.DTYPE_FLOAT32,
        }
    return _DTYPE_MAP
