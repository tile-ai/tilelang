"""Regression tests ensuring use_2cta=True never silently falls back to 1-CTA TCGEN5MMA."""

import pytest

import tilelang.language as T
from tilelang import tvm
from tvm import tirx


def _make_dense_gemm_op(m: int, n: int, k: int, ab_dtype: str, c_dtype: str, *, use_2cta: bool):
    a = tirx.decl_buffer((m, k), ab_dtype, name="A", scope="shared")
    b_n = n // 2 if use_2cta else n
    b = tirx.decl_buffer((b_n, k), ab_dtype, name="B", scope="shared")
    c = tirx.decl_buffer((m, n), c_dtype, name="C", scope="shared.tmem")
    done = tirx.decl_buffer((1,), "uint64", name="done", scope="shared.cluster_barrier")
    call = T.tcgen05_gemm(a, b, c, transpose_B=True, mbar=done[0], use_2cta=use_2cta)
    return call.op.get_attr("TLOpBuilder")(call.args, call.annotations)


def _make_blockscaled_gemm_op(m: int, n: int, k: int, *, use_2cta: bool, api: str = "tcgen05_gemm_blockscaled"):
    a = tirx.decl_buffer((m, k), "float8_e4m3fn", name="A", scope="shared")
    b_n = n // 2 if use_2cta else n
    b = tirx.decl_buffer((b_n, k), "float8_e4m3fn", name="B", scope="shared")
    c = tirx.decl_buffer((m, n), "float32", name="C", scope="shared.tmem")
    sfa = tirx.decl_buffer((m, 4), "uint32", name="SFA", scope="shared.tmem")
    sfb = tirx.decl_buffer((n, 4), "uint32", name="SFB", scope="shared.tmem")
    done = tirx.decl_buffer((1,), "uint64", name="done", scope="shared.cluster_barrier")
    call = getattr(T, api)(
        a,
        b,
        c,
        sfa,
        sfb,
        transpose_B=True,
        k_start=0,
        sf_a_granularity_k=128,
        sf_b_granularity_k=128,
        mbar=done[0],
        use_2cta=use_2cta,
    )
    return call.op.get_attr("TLOpBuilder")(call.args, call.annotations)


@pytest.mark.parametrize(
    "m, n, k, ab_dtype, c_dtype",
    [
        (128, 24, 32, "float8_e4m3fn", "float32"),
        (32, 128, 32, "float8_e4m3fn", "float32"),
        (128, 24, 16, "bfloat16", "float32"),
        (128, 16, 32, "int8", "int32"),
    ],
)
def test_dense_tcgen05_use_2cta_rejects_1cta_only_shapes(m, n, k, ab_dtype, c_dtype):
    """Explicit use_2cta=True must not silently fall back to a 1-CTA TCGEN5MMA atom."""
    op = _make_dense_gemm_op(m, n, k, ab_dtype, c_dtype, use_2cta=True)
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_100a"})
    with pytest.raises(Exception, match="TCGEN5MMA"):
        op._select_gemm_instruction(128, target)


def test_dense_tcgen05_use_2cta_accepts_valid_2cta_shape():
    op = _make_dense_gemm_op(128, 128, 32, "float8_e4m3fn", "float32", use_2cta=True)
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_100a"})
    assert op._select_gemm_instruction(128, target) == "cuda.tcgen05"


@pytest.mark.parametrize("api", ["tcgen05_gemm_blockscaled", "gemm_blockscaled"])
@pytest.mark.parametrize("m, n, k", [(128, 24, 32), (32, 128, 32)])
def test_blockscaled_tcgen05_use_2cta_rejects_1cta_only_shapes(api, m, n, k):
    """Block-scaled use_2cta=True must reject shapes that only have 1-CTA atoms."""
    op = _make_blockscaled_gemm_op(m, n, k, use_2cta=True, api=api)
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_100a"})
    with pytest.raises(Exception, match="Block-scaled GEMM requires"):
        op._select_gemm_instruction(128, target)


def test_blockscaled_tcgen05_rejects_ws_only_m32_shape():
    """Block-scaled TCGEN5MMA disables .ws atoms, so M=32 must be rejected at selection."""
    op = _make_blockscaled_gemm_op(32, 128, 32, use_2cta=False, api="gemm_blockscaled")
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_100a"})
    with pytest.raises(Exception, match="Block-scaled GEMM requires"):
        op._select_gemm_instruction(128, target)


def test_blockscaled_tcgen05_accepts_valid_2cta_shape():
    op = _make_blockscaled_gemm_op(128, 128, 32, use_2cta=True, api="tcgen05_gemm_blockscaled")
    target = tvm.target.Target({"kind": "cuda", "arch": "sm_100a"})
    assert op._select_gemm_instruction(128, target) == "cuda.tcgen05.blockscaled"
