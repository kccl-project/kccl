"""
kccl.py — Python ctypes bindings for KCCL (Korean Collective Communication Library)

Usage (intra-process, 2 ranks):
    from multiprocessing import Process, Barrier
    import kccl

    def run(rank, barrier, bufs):
        comm = kccl.KCCLComm.create(nranks=2, rank=rank, device="cpu")
        buf = bufs[rank]      # pre-allocated numpy/ctypes buffer (shared)

        # Bootstrap: exchange buffer + semaphore addresses
        comm.exchange_peer_info_threaded(rank, bufs, barrier)

        # Allreduce
        comm.allreduce(buf, buf, n, kccl.DTYPE_FLOAT32, kccl.OP_SUM)

Inter-process bootstrap via MPI is shown in kccl_torch.py.
"""

import ctypes
import ctypes.util
import os
import sys
import numpy as np
import threading

# ─────────────────────────────────────────────────────────────────────────────
# Load libkccl.so
# ─────────────────────────────────────────────────────────────────────────────

def _load_kccl():
    search = [
        os.path.join(os.path.dirname(__file__), "../../build/libkccl.so"),
        "/usr/local/lib/kccl/libkccl.so",
        "/usr/lib/kccl/libkccl.so",
        "libkccl.so",
    ]
    for path in search:
        path = os.path.realpath(path)
        if os.path.isfile(path):
            return ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
    raise RuntimeError(
        "libkccl.so not found. Set LD_LIBRARY_PATH or install KCCL."
    )

def _load_plugin(name):
    """Load a KCCL plugin shared library (e.g. "cpu" or "gpu")."""
    search = [
        os.path.join(os.path.dirname(__file__),
                     f"../../build/libkccl_plugin_{name}.so"),
        f"/usr/local/lib/kccl/libkccl_plugin_{name}.so",
        f"libkccl_plugin_{name}.so",
    ]
    for path in search:
        path = os.path.realpath(path)
        if os.path.isfile(path):
            return ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
    raise RuntimeError(f"libkccl_plugin_{name}.so not found.")

_lib = _load_kccl()

# ─────────────────────────────────────────────────────────────────────────────
# Constants — mirror of kccl_types.h
# ─────────────────────────────────────────────────────────────────────────────

SUCCESS              = 0
ERR_INVALID_ARGUMENT = 1
ERR_NOT_INITIALIZED  = 2
ERR_OUT_OF_MEMORY    = 3
ERR_NOT_SUPPORTED    = 4
ERR_TRANSPORT        = 5
ERR_TIMEOUT          = 6
ERR_PLUGIN_LOAD      = 7
ERR_INTERNAL         = 8

DEVICE_CPU     = 0
DEVICE_GPU     = 1
DEVICE_KNPU    = 2
DEVICE_KDPU    = 3

DTYPE_INT8     = 0
DTYPE_INT32    = 1
DTYPE_INT64    = 2
DTYPE_FLOAT16  = 3
DTYPE_BFLOAT16 = 4
DTYPE_FLOAT32  = 5
DTYPE_FLOAT64  = 6

OP_SUM  = 0
OP_PROD = 1
OP_MAX  = 2
OP_MIN  = 3
OP_AVG  = 4

TRANSPORT_INTRA_NODE = 0
TRANSPORT_INTER_NODE = 1
TRANSPORT_AUTO       = 2

# ─────────────────────────────────────────────────────────────────────────────
# C struct mirrors
# ─────────────────────────────────────────────────────────────────────────────

class _KCCLConfig(ctypes.Structure):
    _fields_ = [
        ("device_type",         ctypes.c_int),
        ("device_id",           ctypes.c_int),
        ("preferred_transport", ctypes.c_int),
        ("max_buffer_size",     ctypes.c_size_t),
        ("num_threads",         ctypes.c_int),
        ("plugin_path",         ctypes.c_char_p),
    ]

# Opaque handles are just void*
_CommHandle      = ctypes.c_void_p
_SemHandle       = ctypes.c_void_p
_StreamHandle    = ctypes.c_void_p
_PluginOpsHandle = ctypes.c_void_p

# ─────────────────────────────────────────────────────────────────────────────
# Function signatures
# ─────────────────────────────────────────────────────────────────────────────

def _bind(func, restype, argtypes):
    func.restype  = restype
    func.argtypes = argtypes

_bind(_lib.kccl_init,        ctypes.c_int, [ctypes.POINTER(_KCCLConfig)])
_bind(_lib.kccl_finalize,    ctypes.c_int, [])
_bind(_lib.kccl_version,     ctypes.c_char_p, [])
_bind(_lib.kccl_result_str,  ctypes.c_char_p, [ctypes.c_int])

_bind(_lib.kccl_plugin_load,   ctypes.c_int,
      [ctypes.c_char_p, ctypes.POINTER(_PluginOpsHandle)])
_bind(_lib.kccl_plugin_unload, ctypes.c_int, [_PluginOpsHandle])

_bind(_lib.kccl_comm_create, ctypes.c_int, [
    ctypes.POINTER(_CommHandle),  # comm_out
    ctypes.c_int,                 # nranks
    ctypes.c_int,                 # rank
    _PluginOpsHandle,             # ops
    ctypes.POINTER(_KCCLConfig),  # cfg
])
_bind(_lib.kccl_comm_destroy, ctypes.c_int, [_CommHandle])

_bind(_lib.kccl_comm_register_peer_buf, ctypes.c_int, [
    _CommHandle, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t])
_bind(_lib.kccl_comm_set_peer_sem, ctypes.c_int, [
    _CommHandle, ctypes.c_int, _SemHandle])
_bind(_lib.kccl_comm_get_own_sem, ctypes.c_int, [
    _CommHandle, ctypes.POINTER(_SemHandle)])

_bind(_lib.kccl_stream_create,  ctypes.c_int,
      [ctypes.POINTER(_StreamHandle), _CommHandle])
_bind(_lib.kccl_stream_destroy, ctypes.c_int, [_StreamHandle])
_bind(_lib.kccl_stream_adopt,   ctypes.c_int,
      [ctypes.POINTER(_StreamHandle), _CommHandle, ctypes.c_void_p])
_bind(_lib.kccl_stream_release, ctypes.c_int, [_CommHandle, _StreamHandle])

_bind(_lib.kccl_allreduce, ctypes.c_int, [
    ctypes.c_void_p,   # sendbuf
    ctypes.c_void_p,   # recvbuf
    ctypes.c_size_t,   # count
    ctypes.c_int,      # dtype
    ctypes.c_int,      # op
    _CommHandle,       # comm
    _StreamHandle,     # stream (NULL ok)
])
_bind(_lib.kccl_allgather, ctypes.c_int, [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
    _CommHandle, _StreamHandle,
])
_bind(_lib.kccl_reducescatter, ctypes.c_int, [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
    _CommHandle, _StreamHandle,
])
_bind(_lib.kccl_broadcast, ctypes.c_int, [
    ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int,
    _CommHandle, _StreamHandle,
])
_bind(_lib.kccl_barrier, ctypes.c_int, [_CommHandle, _StreamHandle])

# Topology-aware hierarchical AllReduce.  level_comms[0] must group the ranks
# on the fastest link (an NVLink clique), level_comms[1] the next class out
# (cross-clique PCIe), and so on; only count/(n0*..*n_{l-1}) elements ever
# cross level l.  See kccl.h for the workbuf and level_flags contracts.
_bind(_lib.kccl_allreduce_hier, ctypes.c_int, [
    ctypes.c_void_p,               # sendbuf
    ctypes.c_void_p,               # recvbuf  (must be the registered buffer)
    ctypes.c_void_p,               # workbuf  (NULL = use level 0's scratch)
    ctypes.c_size_t,               # count
    ctypes.c_int,                  # dtype
    ctypes.c_int,                  # op
    ctypes.POINTER(_CommHandle),   # level_comms[nlevels]
    ctypes.POINTER(ctypes.c_uint), # level_flags (NULL = all RS/AG)
    ctypes.c_int,                  # nlevels
    _StreamHandle,                 # stream (NULL ok)
])
_bind(_lib.kccl_comm_set_rank_device, ctypes.c_int, [
    _CommHandle, ctypes.c_int, ctypes.c_int])

# IPC / P2P helpers
_bind(_lib.kccl_comm_setup_p2p_channels, ctypes.c_int, [_CommHandle])
_bind(_lib.kccl_comm_setup_ipc_sem,      ctypes.c_int, [_CommHandle, ctypes.c_char_p])
_bind(_lib.kccl_comm_open_peer_ipc_sem,  ctypes.c_int,
      [_CommHandle, ctypes.c_int, ctypes.c_char_p])

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _check(ret, name=""):
    if ret != SUCCESS:
        msg = _lib.kccl_result_str(ret)
        raise RuntimeError(f"KCCL error [{name}]: {msg.decode()}")

def version():
    return _lib.kccl_version().decode()

def comm_set_rank_device(comm_handle, rank: int, device_id: int):
    """Declare which CUDA device a rank of this communicator lives on.

    Required for sub-communicators: a level of a topology hierarchy groups a
    subset of the global ranks and renumbers them from 0, so local rank 1 of
    the cross-clique level may well be device 2.  Plugins resolve peer devices
    through this map, so it must be set before comm_setup_p2p_channels().
    """
    _check(_lib.kccl_comm_set_rank_device(comm_handle, rank, device_id),
           'set_rank_device')


def allreduce_hier(sendbuf: int, recvbuf: int, count: int, dtype: int,
                   comms, op: int = OP_SUM, workbuf: int = 0):
    """Hierarchical AllReduce over an ordered list of level communicators.

    comms[0] is the fastest link class (NVLink clique), comms[-1] the slowest.
    Each must already be bootstrapped — own semaphore, peer buffers pointing at
    the peers' `recvbuf`, P2P channels created.

    workbuf=0 (NULL) uses level 0's internal scratch as the accumulator, which
    is what an intra-node hierarchy wants; an inter-node level needs a
    transport-registered buffer passed explicitly.
    """
    n = len(comms)
    arr = (_CommHandle * n)(*[c._comm for c in comms])
    _check(_lib.kccl_allreduce_hier(
        ctypes.c_void_p(sendbuf), ctypes.c_void_p(recvbuf),
        ctypes.c_void_p(workbuf) if workbuf else None,
        count, dtype, op, arr, None, n, None), 'allreduce_hier')


def comm_setup_p2p_channels(comm_handle):
    """Enable explicit NVLink P2P channels for all peers (GPU only)."""
    _check(_lib.kccl_comm_setup_p2p_channels(comm_handle), 'setup_p2p_channels')

def comm_setup_ipc_sem(comm_handle, shm_name: str):
    """Replace own semaphore with a POSIX shm-backed IPC semaphore."""
    _check(_lib.kccl_comm_setup_ipc_sem(comm_handle, shm_name.encode()),
           'setup_ipc_sem')

def comm_open_peer_ipc_sem(comm_handle, peer: int, shm_name: str):
    """Open a peer's IPC semaphore created by comm_setup_ipc_sem."""
    _check(_lib.kccl_comm_open_peer_ipc_sem(comm_handle, peer, shm_name.encode()),
           'open_peer_ipc_sem')

# dtype conversions
_NP_TO_KCCL = {
    np.dtype("int8"):    DTYPE_INT8,
    np.dtype("int32"):   DTYPE_INT32,
    np.dtype("int64"):   DTYPE_INT64,
    np.dtype("float16"): DTYPE_FLOAT16,
    np.dtype("float32"): DTYPE_FLOAT32,
    np.dtype("float64"): DTYPE_FLOAT64,
}

def numpy_dtype_to_kccl(dt) -> int:
    dt = np.dtype(dt)
    if dt not in _NP_TO_KCCL:
        raise ValueError(f"Unsupported numpy dtype: {dt}")
    return _NP_TO_KCCL[dt]

# ─────────────────────────────────────────────────────────────────────────────
# Plugin wrapper
# ─────────────────────────────────────────────────────────────────────────────

class KCCLPlugin:
    """
    Wraps a loaded KCCL plugin (CPU, GPU, K-NPU, K-DPU).
    Obtains the ops handle by calling kccl_plugin_register() from the .so.
    """
    def __init__(self, name: str = "cpu"):
        self._lib_handle = _load_plugin(name)
        reg_fn = self._lib_handle.kccl_plugin_register
        reg_fn.restype  = _PluginOpsHandle
        reg_fn.argtypes = []
        self._ops = reg_fn()
        if not self._ops:
            raise RuntimeError(f"kccl_plugin_register() returned NULL for '{name}'")

    @property
    def ops(self) -> _PluginOpsHandle:
        return self._ops


# ─────────────────────────────────────────────────────────────────────────────
# Intra-process bootstrap shared state
# ─────────────────────────────────────────────────────────────────────────────

class _ThreadBootstrap:
    """
    Shared state for intra-process (multi-thread) bootstrap.
    Allows kccl_comm_exchange_peer_info equivalent without a C callback.
    """
    def __init__(self, nranks: int):
        self.nranks = nranks
        self._lock    = threading.Lock()
        self._barrier = threading.Barrier(nranks)
        self._bufs:  list = [None] * nranks   # (ptr, size)
        self._sems:  list = [None] * nranks   # SemHandle

    def publish_buf(self, rank: int, ptr: int, size: int):
        with self._lock:
            self._bufs[rank] = (ptr, size)

    def publish_sem(self, rank: int, sem: int):
        with self._lock:
            self._sems[rank] = sem

    def sync(self):
        self._barrier.wait()

    def get_peer_buf(self, peer: int):
        return self._bufs[peer]    # (ptr, size)

    def get_peer_sem(self, peer: int):
        return self._sems[peer]


# ─────────────────────────────────────────────────────────────────────────────
# KCCLComm — high-level communicator
# ─────────────────────────────────────────────────────────────────────────────

class KCCLComm:
    """
    High-level KCCL communicator.

    Lifecycle::
        plugin = KCCLPlugin("cpu")   # or "gpu"
        cfg    = KCCLConfig(device=DEVICE_CPU, ...)
        comm   = KCCLComm(nranks=2, rank=0, plugin=plugin)

        # Bootstrap (intra-process):
        boot = ThreadBootstrap(nranks=2)
        comm.bootstrap_publish(boot, my_recvbuf_ptr, my_recvbuf_bytes)
        boot.sync()   # wait for all ranks to publish
        comm.bootstrap_apply(boot)

        # Collective:
        comm.allreduce(sendbuf_ptr, recvbuf_ptr, count, DTYPE_FLOAT32, OP_SUM)
    """

    def __init__(self,
                 nranks: int,
                 rank: int,
                 plugin: KCCLPlugin,
                 device: int = DEVICE_CPU,
                 device_id: int = 0,
                 max_buffer_size: int = 64 * 1024 * 1024):
        cfg = _KCCLConfig(
            device_type         = device,
            device_id           = device_id,
            preferred_transport = TRANSPORT_INTRA_NODE,
            max_buffer_size     = max_buffer_size,
            num_threads         = 1,
            plugin_path         = None,
        )
        _check(_lib.kccl_init(ctypes.byref(cfg)), "kccl_init")

        self._comm = _CommHandle()
        _check(_lib.kccl_comm_create(
            ctypes.byref(self._comm),
            nranks, rank, plugin.ops,
            ctypes.byref(cfg)), "kccl_comm_create")

        self.rank   = rank
        self.nranks = nranks
        self._stream = None   # use NULL (synchronous)

    # ── Bootstrap (intra-process) ─────────────────────────────────────────

    def bootstrap_publish(self, boot: _ThreadBootstrap,
                          recvbuf_ptr: int, recvbuf_size: int):
        """Publish this rank's recvbuf ptr and own semaphore to the shared bootstrap."""
        boot.publish_buf(self.rank, recvbuf_ptr, recvbuf_size)
        own_sem = _SemHandle()
        _check(_lib.kccl_comm_get_own_sem(self._comm, ctypes.byref(own_sem)),
               "get_own_sem")
        boot.publish_sem(self.rank, own_sem.value)

    def bootstrap_apply(self, boot: _ThreadBootstrap):
        """Register all peer info gathered by bootstrap.

        Our own buffer is registered as well: that tells the framework where
        peers PUT into this rank, which broadcast and reduce-scatter need.
        """
        for peer in range(self.nranks):
            ptr, size = boot.get_peer_buf(peer)
            _check(_lib.kccl_comm_register_peer_buf(
                self._comm, peer, ptr, size), "register_peer_buf")
            if peer == self.rank:
                continue
            sem = boot.get_peer_sem(peer)
            _check(_lib.kccl_comm_set_peer_sem(
                self._comm, peer, sem), "set_peer_sem")

    @classmethod
    def setup_intraprocess(cls, nranks: int, rank: int, plugin: KCCLPlugin,
                           recvbuf_ptr: int, recvbuf_bytes: int,
                           boot: "_ThreadBootstrap",
                           **kwargs) -> "KCCLComm":
        """
        Convenience factory for intra-process multi-thread use.

        Call from every rank thread::
            boot = ThreadBootstrap(nranks)
            comm = KCCLComm.setup_intraprocess(nranks, rank, plugin,
                                               buf_ptr, buf_size, boot)
        """
        comm = cls(nranks, rank, plugin, **kwargs)
        comm.bootstrap_publish(boot, recvbuf_ptr, recvbuf_bytes)
        boot.sync()                 # wait for all ranks to publish
        comm.bootstrap_apply(boot)
        boot.sync()                 # fence before first collective
        return comm

    # ── Collectives ───────────────────────────────────────────────────────

    # ── Caller-owned streams ──────────────────────────────────────────────

    def adopt_stream(self, native_handle: int):
        """Wrap a CUDA stream you already own as a KCCL stream handle.

        Pass ``torch.cuda.current_stream().cuda_stream``.  0 is the legacy
        default stream and is adopted as such, not treated as "no stream".

        Handing KCCL the stream your tensors live on removes the two host
        drains a caller otherwise needs per collective -- one before, so the
        operand is real, one after, so the result is.  Cache the handle: it is
        valid for the life of the stream, and adopting per call would put the
        allocation back in the hot path.

        Returns None if the plugin does not support adoption.
        """
        st = _StreamHandle()
        rc = _lib.kccl_stream_adopt(ctypes.byref(st), self._comm,
                                    ctypes.c_void_p(native_handle))
        if rc == ERR_NOT_SUPPORTED:
            return None
        _check(rc, "stream_adopt")
        return st

    def release_stream(self, stream):
        """Free an adopt_stream() handle.  The CUDA stream itself is untouched."""
        if stream is not None:
            _check(_lib.kccl_stream_release(self._comm, stream),
                   "stream_release")

    def allreduce(self, sendbuf: int, recvbuf: int,
                  count: int, dtype: int, op: int = OP_SUM, stream=None):
        """
        AllReduce.

        sendbuf / recvbuf may be the same pointer (in-place).
        For CUDA tensors pass tensor.data_ptr(); for numpy pass arr.ctypes.data.
        recvbuf must be the SAME pointer registered with bootstrap.

        stream: an adopt_stream() handle, or None to let the plugin pick.
        """
        _check(_lib.kccl_allreduce(
            ctypes.c_void_p(sendbuf), ctypes.c_void_p(recvbuf),
            count, dtype, op, self._comm, stream), "allreduce")

    def allreduce_numpy(self, arr: np.ndarray, op: int = OP_SUM):
        """Convenience wrapper for numpy arrays (in-place)."""
        assert arr.flags["C_CONTIGUOUS"]
        dtype = numpy_dtype_to_kccl(arr.dtype)
        self.allreduce(arr.ctypes.data, arr.ctypes.data,
                       arr.size, dtype, op)

    def allgather(self, sendbuf: int, recvbuf: int,
                  count: int, dtype: int):
        _check(_lib.kccl_allgather(
            ctypes.c_void_p(sendbuf), ctypes.c_void_p(recvbuf),
            count, dtype, self._comm, None), "allgather")

    def reducescatter(self, sendbuf: int, recvbuf: int,
                      count: int, dtype: int, op: int = OP_SUM):
        _check(_lib.kccl_reducescatter(
            ctypes.c_void_p(sendbuf), ctypes.c_void_p(recvbuf),
            count, dtype, op, self._comm, None), "reducescatter")

    def broadcast(self, buf: int, count: int, dtype: int, root: int = 0):
        _check(_lib.kccl_broadcast(
            ctypes.c_void_p(buf), count, dtype, root,
            self._comm, None), "broadcast")

    def barrier(self):
        _check(_lib.kccl_barrier(self._comm, None), "barrier")

    def destroy(self):
        if self._comm:
            _lib.kccl_comm_destroy(self._comm)
            self._comm = None

    def __del__(self):
        self.destroy()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.destroy()


# Convenience alias
ThreadBootstrap = _ThreadBootstrap
