"""
kccl_torch.py — KCCL backend for torch.distributed

Registration::
    import torch.distributed as dist
    from kccl_torch import ProcessGroupKCCL, register_kccl_backend

    register_kccl_backend()   # one-time call, once per process

Usage (torchrun / torch.distributed.launch)::
    dist.init_process_group(backend="kccl", ...)
    # All-reduce in-place
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)

Usage (single-process simulation / tests)::
    from kccl_torch import _ThreadGroupBuilder
    builder = _ThreadGroupBuilder(nranks=2)
    pg0 = builder.build(rank=0, recvbuf_tensor=t0)
    pg1 = builder.build(rank=1, recvbuf_tensor=t1)
    # Then call pg0.allreduce([t0], ...) / pg1.allreduce([t1], ...) from threads

Topology-aware algorithm selection is done inside libkccl.so (L4), so
the Python layer is thin — it just translates PyTorch types to KCCL
enum values and manages communicator lifetime.
"""

from __future__ import annotations

import ctypes
import threading
from typing import List, Optional

import torch
import torch.distributed as dist
from torch.distributed import ReduceOp, Work

import os
import base64

try:
    from .kccl import (
        KCCLComm, KCCLPlugin, ThreadBootstrap, numpy_dtype_to_kccl,
        DEVICE_CPU, DEVICE_GPU,
        OP_SUM, OP_PROD, OP_MAX, OP_MIN, OP_AVG,
        DTYPE_FLOAT16, DTYPE_BFLOAT16, DTYPE_FLOAT32, DTYPE_FLOAT64,
        DTYPE_INT32, DTYPE_INT64, DTYPE_INT8,
        _lib, _SemHandle, _check,
        comm_setup_p2p_channels, comm_setup_ipc_sem, comm_open_peer_ipc_sem,
    )
except ImportError:
    from kccl import (
        KCCLComm, KCCLPlugin, ThreadBootstrap, numpy_dtype_to_kccl,
        DEVICE_CPU, DEVICE_GPU,
        OP_SUM, OP_PROD, OP_MAX, OP_MIN, OP_AVG,
        DTYPE_FLOAT16, DTYPE_BFLOAT16, DTYPE_FLOAT32, DTYPE_FLOAT64,
        DTYPE_INT32, DTYPE_INT64, DTYPE_INT8,
        _lib, _SemHandle, _check,
        comm_setup_p2p_channels, comm_setup_ipc_sem, comm_open_peer_ipc_sem,
    )

# ─────────────────────────────────────────────────────────────────────────────
# Type conversion helpers
# ─────────────────────────────────────────────────────────────────────────────

_TORCH_DTYPE_TO_KCCL = {
    torch.int8:    DTYPE_INT8,
    torch.int32:   DTYPE_INT32,
    torch.int64:   DTYPE_INT64,
    torch.float16: DTYPE_FLOAT16,
    torch.bfloat16: DTYPE_BFLOAT16,
    torch.float32: DTYPE_FLOAT32,
    torch.float64: DTYPE_FLOAT64,
}

_REDUCE_OP_TO_KCCL = {
    ReduceOp.SUM:     OP_SUM,
    ReduceOp.PRODUCT: OP_PROD,
    ReduceOp.MAX:     OP_MAX,
    ReduceOp.MIN:     OP_MIN,
    ReduceOp.AVG:     OP_AVG,
}

def _kccl_dtype(t: torch.Tensor) -> int:
    dt = t.dtype
    if dt not in _TORCH_DTYPE_TO_KCCL:
        raise ValueError(f"Unsupported tensor dtype for KCCL: {dt}")
    return _TORCH_DTYPE_TO_KCCL[dt]

_OP_NAME_TO_KCCL = {
    "SUM":     OP_SUM,
    "PRODUCT": OP_PROD,
    "PROD":    OP_PROD,
    "MAX":     OP_MAX,
    "MIN":     OP_MIN,
    "AVG":     OP_AVG,
}

def _kccl_op(op) -> int:
    # Older PyTorch: ReduceOp is IntEnum — direct dict lookup works
    if op in _REDUCE_OP_TO_KCCL:
        return _REDUCE_OP_TO_KCCL[op]
    # Newer PyTorch: opts.reduceOp returns a ReduceOp wrapper object with .op (RedOpType)
    inner = getattr(op, "op", None)
    if inner is not None and inner in _REDUCE_OP_TO_KCCL:
        return _REDUCE_OP_TO_KCCL[inner]
    # Fallback: match by name string (most version-agnostic)
    name = getattr(op, "name", None) or getattr(inner, "name", None)
    if name and name in _OP_NAME_TO_KCCL:
        return _OP_NAME_TO_KCCL[name]
    raise ValueError(f"Unsupported reduce op for KCCL: {op}")

def _data_ptr(t: torch.Tensor) -> int:
    return t.data_ptr()

# ─────────────────────────────────────────────────────────────────────────────
# Synchronous Work (KCCL collectives are synchronous for now)
# ─────────────────────────────────────────────────────────────────────────────

class _SyncWork(Work):
    """Dummy Work object for synchronous operations."""

    def __init__(self):
        try:
            super().__init__()
        except Exception:
            pass

    def is_completed(self) -> bool:
        return True

    def is_success(self) -> bool:
        return True

    def wait(self, timeout=None) -> bool:
        return True

    def get_future(self):
        import torch.futures as futures
        f = futures.Future()
        f.set_result(None)
        return f


# ─────────────────────────────────────────────────────────────────────────────
# ProcessGroupKCCL
# ─────────────────────────────────────────────────────────────────────────────

class ProcessGroupKCCL(dist.ProcessGroup):
    """
    KCCL backend for torch.distributed.

    Do not construct directly — use register_kccl_backend() and
    dist.init_process_group(backend="kccl", ...) instead.

    For single-process testing use _ThreadGroupBuilder.
    """

    def __init__(self, store: dist.Store, rank: int, world_size: int,
                 comm: KCCLComm):
        # PyTorch version compatibility: constructor signature differs across versions.
        # Try: (store, rank, world_size) → (rank, world_size) → (store, rank, world_size, opts)
        try:
            super().__init__(store, rank, world_size)
        except TypeError:
            try:
                super().__init__(rank, world_size)
            except TypeError:
                pg_opts = dist.ProcessGroup.Options(backend="kccl")
                super().__init__(store, rank, world_size, pg_opts)
        self._comm   = comm
        self._rank   = rank
        self._world  = world_size

    # ── Core collectives ─────────────────────────────────────────────────

    def allreduce(self, tensors: List[torch.Tensor],
                  opts=None) -> Work:
        op = _kccl_op(opts.reduceOp if opts else ReduceOp.SUM)
        for t in tensors:
            assert t.is_contiguous(), "KCCL requires contiguous tensors"
            dtype  = _kccl_dtype(t)
            count  = t.numel()
            nbytes = count * t.element_size()

            scratch_ptr = getattr(self._comm, '_ipc_scratch_ptr', None)
            if scratch_ptr is not None:
                # Inter-process GPU (torchrun): copy via IPC scratch buffer
                if nbytes > self._comm._ipc_scratch_bytes:
                    raise RuntimeError(
                        f"Tensor {nbytes} bytes > scratch buffer "
                        f"{self._comm._ipc_scratch_bytes} bytes. "
                        f"Increase max_buffer_bytes in register_kccl_backend().")
                cudart = self._comm._cudart
                D2D = ctypes.c_int(3)  # cudaMemcpyDeviceToDevice
                # tensor → scratch
                cudart.cudaMemcpy(
                    ctypes.c_void_p(scratch_ptr),
                    ctypes.c_void_p(_data_ptr(t)),
                    ctypes.c_size_t(nbytes), D2D)
                # ring allreduce on scratch
                self._comm.allreduce(scratch_ptr, scratch_ptr, count, dtype, op)
                # scratch → tensor
                cudart.cudaMemcpy(
                    ctypes.c_void_p(_data_ptr(t)),
                    ctypes.c_void_p(scratch_ptr),
                    ctypes.c_size_t(nbytes), D2D)
                torch.cuda.synchronize()
            else:
                # Intraprocess (thread-based) mode: direct
                self._comm.allreduce(_data_ptr(t), _data_ptr(t), count, dtype, op)
        return _SyncWork()

    def allgather(self, output_tensors: List[List[torch.Tensor]],
                  input_tensors: List[torch.Tensor],
                  opts=None) -> Work:
        for out_list, inp in zip(output_tensors, input_tensors):
            assert inp.is_contiguous()
            recv = torch.empty(
                inp.numel() * self._world,
                dtype=inp.dtype,
                device=inp.device,
            )
            dtype = _kccl_dtype(inp)
            self._comm.allgather(
                _data_ptr(inp), _data_ptr(recv),
                inp.numel(), dtype,
            )
            # split and copy into out_list
            chunks = recv.chunk(self._world)
            for dst, src in zip(out_list, chunks):
                dst.copy_(src.view_as(dst))
        return _SyncWork()

    def allgather_into_tensor(self, output: torch.Tensor,
                              input: torch.Tensor,
                              opts=None) -> Work:
        assert input.is_contiguous() and output.is_contiguous()
        dtype = _kccl_dtype(input)
        self._comm.allgather(
            _data_ptr(input), _data_ptr(output),
            input.numel(), dtype,
        )
        return _SyncWork()

    def reduce_scatter(self, output_tensors: List[torch.Tensor],
                       input_tensors: List[List[torch.Tensor]],
                       opts=None) -> Work:
        op = _kccl_op(opts.reduceOp if opts else ReduceOp.SUM)
        for out, inp_list in zip(output_tensors, input_tensors):
            inp_cat = torch.cat([t.contiguous().flatten() for t in inp_list])
            dtype   = _kccl_dtype(out)
            self._comm.reducescatter(
                _data_ptr(inp_cat), _data_ptr(out.contiguous()),
                out.numel(), dtype, op,
            )
        return _SyncWork()

    def reduce_scatter_tensor(self, output: torch.Tensor,
                              input: torch.Tensor,
                              opts=None) -> Work:
        op = _kccl_op(opts.reduceOp if opts else ReduceOp.SUM)
        assert input.is_contiguous() and output.is_contiguous()
        dtype = _kccl_dtype(output)
        self._comm.reducescatter(
            _data_ptr(input), _data_ptr(output),
            output.numel(), dtype, op,
        )
        return _SyncWork()

    def broadcast(self, tensors: List[torch.Tensor], opts=None) -> Work:
        root = opts.rootRank if opts else 0
        for t in tensors:
            assert t.is_contiguous()
            dtype = _kccl_dtype(t)
            self._comm.broadcast(_data_ptr(t), t.numel(), dtype, root)
        return _SyncWork()

    def barrier(self, opts=None) -> Work:
        self._comm.barrier()
        return _SyncWork()

    # ── Backend name (required by PyTorch 2.x destroy_process_group) ─────

    def getBackendName(self) -> str:
        return "kccl"

    # ── Unsupported stubs (raise clearly) ────────────────────────────────

    def alltoall(self, output_tensors, input_tensors, opts=None):
        raise NotImplementedError("kccl alltoall not yet wired to ProcessGroup")

    def reduce(self, tensors, opts=None):
        raise NotImplementedError("kccl reduce not yet wired to ProcessGroup")

    def send(self, tensors, dst_rank, tag=0):
        raise NotImplementedError("kccl send/recv P2P not supported")

    def recv(self, tensors, src_rank, tag=0):
        raise NotImplementedError("kccl send/recv P2P not supported")

    # ── Lifecycle ─────────────────────────────────────────────────────────

    def __del__(self):
        if not hasattr(self, "_comm") or self._comm is None:
            return
        # IPC cleanup for torchrun GPU mode
        ipc_free_fn    = getattr(self._comm, '_ipc_free_fn', None)
        ipc_scratch    = getattr(self._comm, '_ipc_scratch_ptr', None)
        ipc_close_fn   = getattr(self._comm, '_ipc_close_fn', None)
        ipc_peer_ptrs  = getattr(self._comm, '_ipc_peer_ptrs', [])
        if ipc_scratch and ipc_free_fn:
            ipc_free_fn(ipc_scratch)
        for ptr in ipc_peer_ptrs:
            if ipc_close_fn:
                try:
                    ipc_close_fn(ptr)
                except Exception:
                    pass
        self._comm.destroy()


# ─────────────────────────────────────────────────────────────────────────────
# Multi-thread builder — for single-process / unit test usage
# ─────────────────────────────────────────────────────────────────────────────

class _ThreadGroupBuilder:
    """
    Creates ProcessGroupKCCL objects inside a single process for testing.

    Usage (call from different threads, one per rank)::
        builder = _ThreadGroupBuilder(nranks=2, plugin_name="cpu")
        # From thread 0:
        pg0 = builder.build(rank=0, recvbuf=tensor0)
        # From thread 1:
        pg1 = builder.build(rank=1, recvbuf=tensor1)
        # All threads block in build() until bootstrap is complete
    """

    def __init__(self, nranks: int, plugin_name: str = "cpu",
                 device: int = DEVICE_CPU):
        self.nranks      = nranks
        self.plugin_name = plugin_name
        self.device      = device
        self._boot       = ThreadBootstrap(nranks)
        # Dummy store for ProcessGroup base class
        self._store      = dist.HashStore()

    def build(self, rank: int, recvbuf: torch.Tensor) -> ProcessGroupKCCL:
        """
        Blocks until all nranks have called build(), then returns the PG.
        recvbuf must stay alive for the lifetime of the returned PG.
        """
        assert recvbuf.is_contiguous()
        plugin = KCCLPlugin(self.plugin_name)
        buf_ptr  = recvbuf.data_ptr()
        buf_size = recvbuf.numel() * recvbuf.element_size()

        comm = KCCLComm.setup_intraprocess(
            nranks       = self.nranks,
            rank         = rank,
            plugin       = plugin,
            recvbuf_ptr  = buf_ptr,
            recvbuf_bytes= buf_size,
            boot         = self._boot,
            device       = self.device,
            device_id    = rank,          # rank i → GPU i (intranode assumption)
        )
        return ProcessGroupKCCL(self._store, rank, self.nranks, comm)


# ─────────────────────────────────────────────────────────────────────────────
# MPI-based bootstrap (optional — requires mpi4py)
# ─────────────────────────────────────────────────────────────────────────────

def _build_mpi_bootstrap(plugin_name: str = "cpu",
                          device: int = DEVICE_CPU) -> ProcessGroupKCCL:
    """
    Construct a ProcessGroupKCCL using MPI for bootstrap.

    Requires: mpi4py, torchrun-style launch with MPI or mpirun.

    Usage::
        from kccl_torch import _build_mpi_bootstrap
        pg = _build_mpi_bootstrap()
        dist.all_reduce(tensor, group=pg)
    """
    try:
        from mpi4py import MPI
    except ImportError:
        raise RuntimeError("mpi4py is required for MPI bootstrap")

    comm_world = MPI.COMM_WORLD
    rank       = comm_world.Get_rank()
    nranks     = comm_world.Get_size()

    plugin   = KCCLPlugin(plugin_name)
    kccl_comm = KCCLComm(nranks, rank, plugin, device=device)

    # Allocate a scratch recvbuf (user should replace with actual tensor ptr)
    import numpy as np
    scratch = np.zeros(1, dtype=np.float32)
    buf_ptr  = scratch.ctypes.data
    buf_size = scratch.nbytes

    # Use MPI allgather to exchange (ptr, size, sem)
    try:
        from .kccl import _lib, _SemHandle, _check
    except ImportError:
        from kccl import _lib, _SemHandle, _check
    import ctypes

    # Pack: [ptr(8), size(8)] per rank
    local_buf_info = (ctypes.c_uint64 * 2)(buf_ptr, buf_size)
    all_buf_info   = (ctypes.c_uint64 * (2 * nranks))()

    buf_bytes = bytes(local_buf_info)
    all_bytes = comm_world.allgather(buf_bytes)
    for i, b in enumerate(all_bytes):
        vals = (ctypes.c_uint64 * 2).from_buffer_copy(b)
        all_buf_info[2*i]   = vals[0]
        all_buf_info[2*i+1] = vals[1]

    # Exchange semaphore handles
    own_sem = _SemHandle()
    _check(_lib.kccl_comm_get_own_sem(kccl_comm._comm, ctypes.byref(own_sem)),
           "get_own_sem")
    sem_local  = bytes((ctypes.c_uint64 * 1)(own_sem.value or 0))
    all_sems_b = comm_world.allgather(sem_local)

    for peer in range(nranks):
        ptr_val  = all_buf_info[2*peer]
        size_val = all_buf_info[2*peer+1]
        # Our own buffer is registered too (broadcast / reduce-scatter need it).
        _check(_lib.kccl_comm_register_peer_buf(
            kccl_comm._comm, peer, ptr_val, size_val), "register_peer_buf")
        if peer == rank:
            continue
        sem_val = (ctypes.c_uint64 * 1).from_buffer_copy(all_sems_b[peer])[0]
        _check(_lib.kccl_comm_set_peer_sem(
            kccl_comm._comm, peer, sem_val), "set_peer_sem")

    comm_world.Barrier()
    store = dist.HashStore()
    return ProcessGroupKCCL(store, rank, nranks, kccl_comm)


# ─────────────────────────────────────────────────────────────────────────────
# Registration with torch.distributed
# ─────────────────────────────────────────────────────────────────────────────

_KCCL_BACKEND_NAME = "kccl"
_registered        = False


def _load_cudart():
    """Load libcudart.so for direct CUDA runtime calls."""
    for name in ("libcudart.so", "libcudart.so.12", "libcudart.so.11.0"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            pass
    raise RuntimeError("Cannot load libcudart.so — is CUDA installed?")


class _CudaIpcMemHandle(ctypes.Structure):
    """Mirror of cudaIpcMemHandle_t (64-byte opaque struct)."""
    _fields_ = [("internal", ctypes.c_char * 64)]


def _setup_cudart_ipc(cudart):
    """Set argtypes so cudaIpcOpenMemHandle receives its handle BY VALUE (64-byte struct).
    Without this, ctypes degrades (c_uint8*64) to a pointer — CUDA error 1."""
    cudart.cudaIpcGetMemHandle.argtypes = [
        ctypes.POINTER(_CudaIpcMemHandle),  # handle out
        ctypes.c_void_p,                    # devPtr
    ]
    cudart.cudaIpcGetMemHandle.restype = ctypes.c_int

    cudart.cudaIpcOpenMemHandle.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),    # devPtr out
        _CudaIpcMemHandle,                  # handle BY VALUE (64 bytes on stack)
        ctypes.c_uint,                      # flags
    ]
    cudart.cudaIpcOpenMemHandle.restype = ctypes.c_int

    cudart.cudaIpcCloseMemHandle.argtypes = [ctypes.c_void_p]
    cudart.cudaIpcCloseMemHandle.restype = ctypes.c_int

    cudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    cudart.cudaMalloc.restype = ctypes.c_int

    cudart.cudaFree.argtypes = [ctypes.c_void_p]
    cudart.cudaFree.restype = ctypes.c_int

    cudart.cudaMemcpy.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    cudart.cudaMemcpy.restype = ctypes.c_int


def register_kccl_backend(plugin_name: str = "cpu",
                           device: int = DEVICE_CPU,
                           use_p2p: bool = False,
                           max_buffer_bytes: int = 256 * 1024 * 1024):
    """
    Register KCCL as a torch.distributed backend.

    Args:
        plugin_name:     "cpu" or "gpu"
        device:          DEVICE_CPU or DEVICE_GPU
        use_p2p:         GPU only — True = cudaMemcpyPeer via NVLink (P2P mode)
                         False = cudaMemcpyDefault (IPC mode, auto transport)
        max_buffer_bytes: Size of per-rank IPC scratch buffer (GPU torchrun mode)

    Usage::
        register_kccl_backend(plugin_name="gpu", device=DEVICE_GPU, use_p2p=False)
        dist.init_process_group(backend="kccl", ...)
    """
    global _registered
    if _registered:
        return

    def _create_pg(store, rank, world_size, timeout):
        """Factory called by dist.init_process_group."""
        import struct

        local_rank = int(os.environ.get("LOCAL_RANK", rank))

        # ── GPU path: CUDA IPC inter-process bootstrap ─────────────────────
        if device == DEVICE_GPU:
            import torch
            torch.cuda.set_device(local_rank)
            _cudart = _load_cudart()
            _setup_cudart_ipc(_cudart)  # set argtypes before any IPC call

            def _cuda_malloc(nbytes):
                ptr = ctypes.c_void_p()
                rc = _cudart.cudaMalloc(ctypes.byref(ptr), nbytes)
                if rc != 0:
                    raise RuntimeError(f"cudaMalloc({nbytes}) failed: CUDA error {rc}")
                return ptr.value

            def _cuda_free(ptr):
                _cudart.cudaFree(ctypes.c_void_p(ptr))

            def _ipc_export(dev_ptr):
                handle = _CudaIpcMemHandle()
                rc = _cudart.cudaIpcGetMemHandle(
                    ctypes.byref(handle), ctypes.c_void_p(dev_ptr))
                if rc != 0:
                    raise RuntimeError(f"cudaIpcGetMemHandle failed: CUDA error {rc}")
                return bytes(handle)

            def _ipc_import(handle_bytes):
                # _CudaIpcMemHandle is a struct — ctypes passes it BY VALUE (64 bytes)
                # which is what cudaIpcOpenMemHandle expects (not a pointer)
                handle = _CudaIpcMemHandle.from_buffer_copy(handle_bytes)
                mapped = ctypes.c_void_p()
                rc = _cudart.cudaIpcOpenMemHandle(
                    ctypes.byref(mapped), handle,
                    ctypes.c_uint(1))   # cudaIpcMemLazyEnablePeerAccess
                if rc != 0:
                    raise RuntimeError(f"cudaIpcOpenMemHandle failed: CUDA error {rc}")
                return mapped.value

            def _ipc_close(mapped_ptr):
                _cudart.cudaIpcCloseMemHandle(ctypes.c_void_p(mapped_ptr))

            # Allocate scratch via direct cudaMalloc (IPC requires base alloc ptr)
            scratch_ptr   = _cuda_malloc(max_buffer_bytes)
            scratch_bytes = max_buffer_bytes

            # Export IPC handle for our scratch buffer
            my_ipc_bytes = _ipc_export(scratch_ptr)
            my_ipc_b64   = base64.b64encode(my_ipc_bytes).decode()

            # Create kccl comm
            plugin    = KCCLPlugin(plugin_name)
            kccl_comm = KCCLComm(world_size, rank, plugin,
                                  device         = device,
                                  device_id      = local_rank,
                                  max_buffer_size = max_buffer_bytes)

            # Replace heap semaphore with POSIX shm-backed IPC semaphore
            own_shm = f"/kccl_sem_r{rank}_p{os.getpid()}"
            comm_setup_ipc_sem(kccl_comm._comm, own_shm)

            # Publish to store
            store.set(f"kccl/ipc_scratch/{rank}", my_ipc_b64)
            store.set(f"kccl/ipc_sem/{rank}",     own_shm)

            all_keys = ([f"kccl/ipc_scratch/{r}" for r in range(world_size)] +
                        [f"kccl/ipc_sem/{r}"     for r in range(world_size)])
            store.wait(all_keys, timeout)

            # Import peer scratch buffers and IPC semaphores
            peer_mapped_ptrs = []
            # Our own scratch buffer is registered as well so the framework
            # knows where peers PUT into this rank (broadcast, reduce-scatter).
            _check(_lib.kccl_comm_register_peer_buf(
                kccl_comm._comm, rank,
                ctypes.c_void_p(scratch_ptr),
                ctypes.c_size_t(scratch_bytes)),
                "register_peer_buf(self)")
            for peer in range(world_size):
                if peer == rank:
                    continue
                # Data buffer
                peer_b64   = store.get(f"kccl/ipc_scratch/{peer}")
                if isinstance(peer_b64, bytes):
                    peer_b64 = peer_b64.decode()
                peer_mapped = _ipc_import(base64.b64decode(peer_b64))
                peer_mapped_ptrs.append(peer_mapped)
                _check(_lib.kccl_comm_register_peer_buf(
                    kccl_comm._comm, peer,
                    ctypes.c_void_p(peer_mapped),
                    ctypes.c_size_t(scratch_bytes)),
                    "register_peer_buf")
                # Semaphore
                peer_shm = store.get(f"kccl/ipc_sem/{peer}")
                if isinstance(peer_shm, bytes):
                    peer_shm = peer_shm.decode()
                comm_open_peer_ipc_sem(kccl_comm._comm, peer, peer_shm)

            # Optional: explicit P2P channels → cudaMemcpyPeer via NVLink
            if use_p2p:
                comm_setup_p2p_channels(kccl_comm._comm)

            # Attach IPC state to comm for allreduce and cleanup
            kccl_comm._ipc_scratch_ptr   = scratch_ptr
            kccl_comm._ipc_scratch_bytes = scratch_bytes
            kccl_comm._ipc_peer_ptrs     = peer_mapped_ptrs
            kccl_comm._ipc_shm_name      = own_shm
            kccl_comm._ipc_close_fn      = _ipc_close
            kccl_comm._ipc_free_fn       = _cuda_free
            kccl_comm._cudart            = _cudart

            return ProcessGroupKCCL(store, rank, world_size, kccl_comm)

        # ── CPU path: exchange via store (pointer-based, intraprocess pointers) ─
        else:
            plugin    = KCCLPlugin(plugin_name)
            kccl_comm = KCCLComm(world_size, rank, plugin, device=device)

            import numpy as np
            scratch  = np.zeros(1, dtype=np.float32)
            buf_ptr  = scratch.ctypes.data
            buf_size = scratch.nbytes

            own_sem = _SemHandle()
            _check(_lib.kccl_comm_get_own_sem(kccl_comm._comm, ctypes.byref(own_sem)),
                   "get_own_sem")

            packed = struct.pack("QQQ", buf_ptr, buf_size, own_sem.value or 0)
            store.set(f"kccl/rank{rank}/info", packed)

            for peer in range(world_size):
                if peer == rank:
                    continue
                raw      = store.get(f"kccl/rank{peer}/info")
                p, sz, sem = struct.unpack("QQQ", raw)
                _check(_lib.kccl_comm_register_peer_buf(
                    kccl_comm._comm, peer, p, sz), "register_peer_buf")
                _check(_lib.kccl_comm_set_peer_sem(
                    kccl_comm._comm, peer, sem), "set_peer_sem")

            kccl_comm._ipc_scratch_ptr = None
            return ProcessGroupKCCL(store, rank, world_size, kccl_comm)

    dist.Backend.register_backend(
        _KCCL_BACKEND_NAME,
        _create_pg,
        devices=["cpu", "cuda"],
    )
    _registered = True
