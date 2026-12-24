from tilelang.cuda.intrinsics.macro.mma_sm90_macro_generator import TensorCoreIntrinEmitterSM90

from .gemm_mma import GemmMMA


class GemmMMASm90(GemmMMA):
    intrin_emitter_cls = TensorCoreIntrinEmitterSM90
