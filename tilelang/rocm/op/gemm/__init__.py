from __future__ import annotations

from tilelang.tileop.gemm.registry import register_gemm_impl
from .gemm_mfma import GEMM_INST_MFMA, GemmMFMA
from .gemm_mfma_blockscaled import GEMM_INST_MFMA_BLOCK_SCALED, GemmMFMABlockScaled
from .gemm_wmma import GEMM_INST_WMMA, GemmWMMA
from tilelang.rocm.target import target_is_gfx950, target_is_hip


def _match_mfma(target) -> bool:
    return target_is_hip(target)


def _match_wmma(target) -> bool:
    return target_is_hip(target)


def _match_mfma_blockscaled(target) -> bool:
    return target_is_gfx950(target)


register_gemm_impl("rocm.mfma", GEMM_INST_MFMA, _match_mfma, GemmMFMA)
register_gemm_impl(
    "rocm.mfma.blockscaled",
    GEMM_INST_MFMA_BLOCK_SCALED,
    _match_mfma_blockscaled,
    GemmMFMABlockScaled,
)
register_gemm_impl("rocm.wmma", GEMM_INST_WMMA, _match_wmma, GemmWMMA)
