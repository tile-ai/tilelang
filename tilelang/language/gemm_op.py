"""GEMM (General Matrix Multiplication) operators exposed on the TileLang language surface."""

from __future__ import annotations

from tvm_tirx import ir, sym, tirx
from tvm_tirx.ir import Expr, IntImm, TensorLoad, Var

from tilelang._typing import BarrierType, BufferLikeType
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


def _legalize_buffer_arg(arg: BufferLikeType | Var) -> BufferLikeType:
    """Convert let-bound variables to their corresponding tensor variables."""
    if isinstance(arg, Var) and not tirx.is_tensor_var(arg) and has_let_value(arg):
        val = get_let_value(arg)
        return getattr(val, "source", val)
    return arg


def _prove_equal(expr1, expr2) -> bool:
    return prim_expr_equal(expr1, expr2) or sym.Analyzer().can_prove_equal(expr1, expr2)


def _gemm_dense_slots(
    api_name: str,
    A: BufferLikeType,
    B: BufferLikeType,
    C: BufferLikeType,
    transpose_A: bool,
    transpose_B: bool,
    policy: GemmWarpPolicy,
    clear_accum: bool,
    mbar: BarrierType | None,
    use_2cta: bool,
) -> list:
    """Validate the A/B/C operands and build the 13 positional slots every GEMM
    tile op starts with (see the protocol documented at ``Gemm::Gemm``).

    ``api_name`` names the user-facing entry point in error messages.
    """
    A = _legalize_buffer_arg(A)
    B = _legalize_buffer_arg(B)
    C = _legalize_buffer_arg(C)
    mbar = _legalize_buffer_arg(mbar) if mbar is not None else None

    A_region = to_buffer_region(A)
    B_region = to_buffer_region(B)
    C_region = to_buffer_region(C)

    A_shape = retrieve_shape(A_region)
    B_shape = retrieve_shape(B_region)
    C_shape = retrieve_shape(C_region)

    for shape, name in ((A_shape, "A"), (B_shape, "B"), (C_shape, "C")):
        assert len(shape) >= 2, f"current only support {name} as a 2D or higher-order tensor"
        for i in range(len(shape) - 2):
            assert shape[i] == 1, (
                f"current only support {name} as a 2D or higher-order tensor with the last two dimensions being the matrix dimensions"
            )

    M, N = C_shape[-2], C_shape[-1]
    M_A = A_shape[-1] if transpose_A else A_shape[-2]
    K = A_shape[-2] if transpose_A else A_shape[-1]
    N_B = B_shape[-2] if transpose_B else B_shape[-1]
    K_B = B_shape[-1] if transpose_B else B_shape[-2]
    assert _prove_equal(M_A, M), f"{api_name} M shape check failed: M_A = {M_A}, M_C = {M}"
    assert _prove_equal(K, K_B), f"{api_name} K shape check failed: K_A = {K}, K_B = {K_B}"
    if use_2cta:
        # In 2CTA mode each CTA holds half of B along N, so N_B should be N // 2
        assert _prove_equal(N_B * 2, N), f"{api_name} N shape check failed for 2CTA: N_B = {N_B}, expected N_C / 2 = {N} / 2"
    else:
        assert _prove_equal(N_B, N), f"{api_name} N shape check failed: N_B = {N_B}, N_C = {N}"

    for name, dim in (("M", M), ("N", N), ("K", K)):
        if not isinstance(dim, (IntImm, int)):
            raise ValueError(f"{api_name} requires static tile dimensions, but {name} is symbolic: {dim}")

    if mbar is not None:
        assert tirx.is_tensor_var(mbar) or isinstance(mbar, TensorLoad), (
            f"mbar for {api_name} must be a TensorVar or TensorLoad, but got {type(mbar)}"
        )
        if tirx.is_tensor_var(mbar):
            mbar = TensorLoad(mbar, [ir.const(0, "int32")] * len(mbar.shape))
    C_coords = [r.begin for r in C_region.region[-2:]]
    A_arg = buffer_region_to_tile_region(A_region, "r", list(A_shape))
    B_arg = buffer_region_to_tile_region(B_region, "r", list(B_shape))
    C_arg = buffer_region_to_tile_region(C_region, "w" if isinstance(clear_accum, bool) and clear_accum else "rw", list(C_shape))
    mbar_arg = mbar if mbar is not None else ir.const(0, "int32")
    return [
        A_arg,
        B_arg,
        C_arg,
        transpose_A,
        transpose_B,
        M,
        N,
        K,
        policy,
        clear_accum,
        mbar_arg,
        C_coords[0],
        C_coords[1],
    ]


def _gemm_impl(
    op_key: str,
    A: BufferLikeType,
    B: BufferLikeType,
    C: BufferLikeType,
    transpose_A: bool = False,
    transpose_B: bool = False,
    policy: GemmWarpPolicy = GemmWarpPolicy.Square,
    clear_accum: bool = False,
    mbar: BarrierType | None = None,
    annotations: dict | None = None,
) -> Expr:
    """Shared GEMM implementation."""
    annotations = _normalize_annotations(annotations)
    slots = _gemm_dense_slots(
        "T.gemm",
        A,
        B,
        C,
        transpose_A,
        transpose_B,
        policy,
        clear_accum,
        mbar,
        use_2cta=bool(annotations.get("use_2cta", 0)),
    )
    return call_intrin("handle", ir.Op.get(op_key), *slots, annotations=annotations)


def gemm(
    A: BufferLikeType,
    B: BufferLikeType,
    C: BufferLikeType,
    transpose_A: bool = False,
    transpose_B: bool = False,
    policy: GemmWarpPolicy = GemmWarpPolicy.Square,
    clear_accum: bool = False,
    annotations: dict | None = None,
) -> Expr:
    """TileLang GEMM operator."""
    return _gemm_impl(
        "tl.tileop.gemm",
        A,
        B,
        C,
        transpose_A,
        transpose_B,
        policy,
        clear_accum,
        None,
        annotations=annotations,
    )


def _gemm_blockscaled_impl(
    op_key: str,
    A: BufferLikeType,
    B: BufferLikeType,
    C: BufferLikeType,
    SFA: BufferLikeType,
    SFB: BufferLikeType,
    transpose_A: bool,
    transpose_B: bool,
    policy: GemmWarpPolicy,
    clear_accum: bool,
    mbar: BarrierType | None,
    *,
    k_start: int | Expr,
    sf_a_granularity_k: int,
    sf_b_granularity_k: int,
    annotations: dict | None,
) -> Expr:
    """Shared block-scaled GEMM implementation."""
    ann = _normalize_annotations(annotations)
    ann["sf_a_granularity_k"] = int(sf_a_granularity_k)
    ann["sf_b_granularity_k"] = int(sf_b_granularity_k)

    slots = _gemm_dense_slots(
        "T.gemm_blockscaled",
        A,
        B,
        C,
        transpose_A,
        transpose_B,
        policy,
        clear_accum,
        mbar,
        use_2cta=bool(ann.get("use_2cta", 0)),
    )

    SFA_region = to_buffer_region(_legalize_buffer_arg(SFA))
    SFB_region = to_buffer_region(_legalize_buffer_arg(SFB))
    SFA_arg = buffer_region_to_tile_region(SFA_region, "r", list(retrieve_shape(SFA_region)))
    SFB_arg = buffer_region_to_tile_region(SFB_region, "r", list(retrieve_shape(SFB_region)))
    if not isinstance(k_start, Expr):
        k_start = ir.const(k_start, "int32")

    return call_intrin(
        "handle",
        ir.Op.get(op_key),
        *slots,
        SFA_arg,
        SFB_arg,
        k_start,
        annotations=ann,
    )


def gemm_blockscaled(
    A: BufferLikeType,
    B: BufferLikeType,
    C: BufferLikeType,
    SFA: BufferLikeType,
    SFB: BufferLikeType,
    transpose_A: bool = False,
    transpose_B: bool = False,
    policy: GemmWarpPolicy = GemmWarpPolicy.Square,
    clear_accum: bool = False,
    *,
    k_start: int | Expr,
    sf_a_granularity_k: int,
    sf_b_granularity_k: int,
    annotations: dict | None = None,
) -> Expr:
    """Target-neutral block-scaled GEMM: ``C (+)= (A * SFA) @ (B * SFB)``."""
    return _gemm_blockscaled_impl(
        "tl.tileop.gemm_blockscaled",
        A,
        B,
        C,
        SFA,
        SFB,
        transpose_A,
        transpose_B,
        policy,
        clear_accum,
        None,
        k_start=k_start,
        sf_a_granularity_k=sf_a_granularity_k,
        sf_b_granularity_k=sf_b_granularity_k,
        annotations=annotations,
    )
