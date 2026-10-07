try:
    from .kccl import (
        KCCLComm, KCCLPlugin, ThreadBootstrap, version, numpy_dtype_to_kccl,
        SUCCESS, DEVICE_CPU, DEVICE_GPU,
        DTYPE_FLOAT32, DTYPE_FLOAT64, DTYPE_FLOAT16, DTYPE_BFLOAT16,
        DTYPE_INT8, DTYPE_INT32, DTYPE_INT64,
        OP_SUM, OP_PROD, OP_MAX, OP_MIN, OP_AVG,
    )
    from .kccl_torch import (
        ProcessGroupKCCL, register_kccl_backend, _ThreadGroupBuilder,
    )
except ImportError:
    from kccl import (
        KCCLComm, KCCLPlugin, ThreadBootstrap, version, numpy_dtype_to_kccl,
        SUCCESS, DEVICE_CPU, DEVICE_GPU,
        DTYPE_FLOAT32, DTYPE_FLOAT64, DTYPE_FLOAT16, DTYPE_BFLOAT16,
        DTYPE_INT8, DTYPE_INT32, DTYPE_INT64,
        OP_SUM, OP_PROD, OP_MAX, OP_MIN, OP_AVG,
    )
    from kccl_torch import (
        ProcessGroupKCCL, register_kccl_backend, _ThreadGroupBuilder,
    )
