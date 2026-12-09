"""Sparse GEMM operators exposed on the TileLang language surface."""

from __future__ import annotations

from tvm_tirx import ir, tirx
from tvm_tirx.ir import Call, IntImm, Var

from tilelang._typing import BufferLikeType
from tilelang.language.frame import get_let_value, has_let_value
from tilelang.language.tir.op import call_intrin
from tilelang.language.utils import (
    _normalize_annotations,
    buffer_region_to_tile_region,
)
from tilelang.tileop.base import GemmWarpPolicy
from tilelang.utils.language import (
    prim_expr_equal,
    retrieve_shape,
    to_buffer_region,
)


def _gemm_sp_impl(
    op_key: str,
    A_sparse: BufferLikeType | Var,
    E: BufferLikeType | Var,
    B: BufferLikeType | Var,
    C: BufferLikeType | Var,
    transpose_A: bool = False,
    transpose_E: bool = False,
    transpose_B: bool = False,
    policy: GemmWarpPolicy = GemmWarpPolicy.Square,
    clear_accum: bool = False,
    annotations: dict | None = None,
) -> Call:
    """Shared sparse GEMM implementation."""

    def legalize_arguments(arg: BufferLikeType | Var) -> BufferLikeType:
        if isinstance(arg, Var) and not tirx.is_tensor_var(arg) and has_let_value(arg):
            val = get_let_value(arg)
            return getattr(val, "source", val)
        return arg

    annotations = _normalize_annotations(annotations)

    A_sparse = legalize_arguments(A_sparse)
    E = legalize_arguments(E)
    B = legalize_arguments(B)
    C = legalize_arguments(C)

    A_region = to_buffer_region(A_sparse)
    E_region = to_buffer_region(E)
    B_region = to_buffer_region(B)
    C_region = to_buffer_region(C)

    A_shape = retrieve_shape(A_sparse)
    E_shape = retrieve_shape(E)
    B_shape = retrieve_shape(B)
    C_shape = retrieve_shape(C)

    assert len(C_shape) == 2, "current only support C as a 2D tensor"
    assert len(A_shape) >= 2, "current only support A as a 2D or higher-order tensor"
    assert len(B_shape) >= 2, "current only support B as a 2D or higher-order tensor"
    if len(A_shape) > 2:
        for i in range(len(A_shape) - 2):
            assert A_shape[i] == 1, (
                "current only support A as a 2D or higher-order tensor with the last two dimensions being the matrix dimensions"
            )
    if len(B_shape) > 2:
        for i in range(len(B_shape) - 2):
            assert B_shape[i] == 1, (
                "current only support B as a 2D or higher-order tensor with the last two dimensions being the matrix dimensions"
            )

    M, N = C_shape
    K = 2 * (A_shape[-2] if transpose_A else A_shape[-1])
    K_B = B_shape[-1] if transpose_B else B_shape[-2]
    assert prim_expr_equal(K, K_B), f"T.gemm_sp K shape check failed: K_A (wo sparse) = {K}, K_B = {K_B}"

    for name, dim in (("M", M), ("N", N), ("K", K)):
        if not isinstance(dim, (IntImm, int)):
            raise ValueError(f"T.gemm_sp requires static tile dimensions, but {name} is symbolic: {dim}")

    A_arg = buffer_region_to_tile_region(A_region, "r", list(A_shape))
    E_arg = buffer_region_to_tile_region(E_region, "r", list(E_shape))
    B_arg = buffer_region_to_tile_region(B_region, "r", list(B_shape))
    C_arg = buffer_region_to_tile_region(C_region, "rw", list(C_shape))
    return call_intrin(
        "handle",
        ir.Op.get(op_key),
        A_arg,
        E_arg,
        B_arg,
        C_arg,
        transpose_A,
        transpose_E,
        transpose_B,
        M,
        N,
        K,
        policy,
        clear_accum,
        annotations=annotations,
    )


def gemm_sp(
    A_sparse: BufferLikeType | Var,
    E: BufferLikeType | Var,
    B: BufferLikeType | Var,
    C: BufferLikeType | Var,
    transpose_A: bool = False,
    transpose_E: bool = False,
    transpose_B: bool = False,
    policy: GemmWarpPolicy = GemmWarpPolicy.Square,
    clear_accum: bool = False,
    annotations: dict | None = None,
) -> Call:
    """TileLang sparse GEMM operator."""
    return _gemm_sp_impl(
        "tl.tileop.gemm_sp",
        A_sparse,
        E,
        B,
        C,
        transpose_A,
        transpose_E,
        transpose_B,
        policy,
        clear_accum,
        annotations=annotations,
    )


def wgmma_gemm_sp(
    A_sparse: BufferLikeType | Var,
    E: BufferLikeType | Var,
    B: BufferLikeType | Var,
    C: BufferLikeType | Var,
    transpose_A: bool = False,
    transpose_E: bool = False,
    transpose_B: bool = False,
    policy: GemmWarpPolicy = GemmWarpPolicy.Square,
    clear_accum: bool = False,
    annotations: dict | None = None,
) -> Call:
    """Explicit Hopper WGMMA sparse GEMM without an implicit wait."""
    ann = dict(annotations) if annotations is not None else {}
    # Explicit async WGMMA SP: never auto-emit the warpgroup wait.
    ann.setdefault("wg_wait", -1)
    return _gemm_sp_impl(
        "tl.tileop.wgmma_gemm_sp",
        A_sparse,
        E,
        B,
        C,
        transpose_A,
        transpose_E,
        transpose_B,
        policy,
        clear_accum,
        annotations=ann,
    )


def tcgen05_gemm_sp(
    A_sparse: BufferLikeType | Var,
    E: BufferLikeType | Var,
    B: BufferLikeType | Var,
    C: BufferLikeType | Var,
    transpose_A: bool = False,
    transpose_E: bool = False,
    transpose_B: bool = False,
    policy: GemmWarpPolicy = GemmWarpPolicy.Square,
    clear_accum: bool = False,
    annotations: dict | None = None,
) -> Call:
    """Explicit Blackwell TCGEN05 sparse GEMM without an implicit wait."""
    return _gemm_sp_impl(
        "tl.tileop.tcgen05_gemm_sp",
        A_sparse,
        E,
        B,
        C,
        transpose_A,
        transpose_E,
        transpose_B,
        policy,
        clear_accum,
        annotations=annotations,
    )
