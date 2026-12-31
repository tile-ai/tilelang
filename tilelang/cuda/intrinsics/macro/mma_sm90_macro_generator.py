from __future__ import annotations

from tvm import DataType

from .mma_macro_generator import TensorCoreIntrinEmitter


class TensorCoreIntrinEmitterSM90(TensorCoreIntrinEmitter):
    """SM90/Hopper-specific MMA shape policy.

    On Hopper (SM90), FP64 ``mma.sync.aligned.m8n8k4`` only achieves half of
    the FP64 Tensor Core peak throughput; SM90 adds native ``m16n8k4``,
    ``m16n8k8``, and ``m16n8k16`` FP64 MMA instructions that run at full rate.
    """

    def _initialize_k_dim(self, a_dtype="float16"):
        if isinstance(a_dtype, str):
            a_dtype = DataType(a_dtype)
        if a_dtype.bits == 64:
            self.k_dim = 8 if self.chunk % 8 == 0 else 4
        else:
            super()._initialize_k_dim(a_dtype)

    def _initialize_m_dim(self, a_dtype="float16"):
        if isinstance(a_dtype, str):
            a_dtype = DataType(a_dtype)
        if a_dtype.bits == 64:
            self.M_DIM = 16
        else:
            super()._initialize_m_dim(a_dtype)
