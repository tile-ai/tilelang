"""Tests for the per-call ``nan_propagate`` kwarg on T.reduce_max / reduce_min /
reduce_absmax for float16 and bfloat16 buffers (CUDA only)."""

import math

import pytest

import torch

import tilelang
import tilelang.testing
import tilelang.language as T

_DTYPES = [("float16", T.float16, torch.float16), ("bfloat16", T.bfloat16, torch.bfloat16)]


def _compile(prim_func):
    return tilelang.compile(prim_func, out_idx=-1, target="cuda")


def _make_reduce_kernel(reduce_fn, length, dtype, *, nan_propagate):

    @T.prim_func
    def kernel(a: T.Tensor((length,), dtype), out: T.Tensor((1,), dtype)):
        with T.Kernel(1, threads=32):
            frag = T.alloc_fragment((length,), dtype)
            out_frag = T.alloc_fragment((1,), dtype)
            T.copy(a, frag)
            reduce_fn(frag, out_frag, nan_propagate=nan_propagate)
            T.copy(out_frag, out)

    return kernel


# ---------------------------------------------------------------------------
# Source-level checks: confirm the right reducer / intrinsic is emitted.
# ---------------------------------------------------------------------------


@tilelang.testing.requires_cuda
def test_reduce_max_default_uses_plain_op():
    k = _compile(_make_reduce_kernel(T.reduce_max, 64, T.float16, nan_propagate=False))
    src = k.get_kernel_source()
    assert "tl::MaxOp" in src and "MaxOpNan" not in src
    assert "__hmax(" in src and "__hmax_nan" not in src


@tilelang.testing.requires_cuda
def test_reduce_max_nan_propagate_uses_nan_op():
    k = _compile(_make_reduce_kernel(T.reduce_max, 64, T.float16, nan_propagate=True))
    src = k.get_kernel_source()
    assert "tl::MaxOpNan" in src
    assert "__hmax_nan" in src


@tilelang.testing.requires_cuda
def test_reduce_min_nan_propagate_uses_nan_op():
    k = _compile(_make_reduce_kernel(T.reduce_min, 64, T.bfloat16, nan_propagate=True))
    src = k.get_kernel_source()
    assert "tl::MinOpNan" in src
    assert "__hmin_nan" in src


@tilelang.testing.requires_cuda
def test_reduce_absmax_nan_propagate_uses_nan_op():
    k = _compile(_make_reduce_kernel(T.reduce_absmax, 64, T.float16, nan_propagate=True))
    src = k.get_kernel_source()
    assert "tl::MaxOpNan" in src
    assert "__hmax_nan" in src


# ---------------------------------------------------------------------------
# Runtime behavioral checks: NaN actually propagates only when requested.
# ---------------------------------------------------------------------------


@tilelang.testing.requires_cuda
def test_reduce_max_runtime_nan_behavior():
    for _, tl_dtype, torch_dtype in _DTYPES:
        length = 64
        a = torch.arange(length, dtype=torch.float32).to(torch_dtype).cuda()
        a[7] = float("nan")

        k_default = _compile(_make_reduce_kernel(T.reduce_max, length, tl_dtype, nan_propagate=False))
        k_nan = _compile(_make_reduce_kernel(T.reduce_max, length, tl_dtype, nan_propagate=True))

        out_default = k_default(a)
        out_nan = k_nan(a)

        assert not math.isnan(out_default.float().item()), f"{tl_dtype}: default reduce_max should ignore NaN, got {out_default}"
        assert math.isnan(out_nan.float().item()), f"{tl_dtype}: nan_propagate reduce_max should return NaN, got {out_nan}"


@tilelang.testing.requires_cuda
def test_reduce_min_runtime_nan_behavior():
    for _, tl_dtype, torch_dtype in _DTYPES:
        length = 64
        a = torch.arange(length, dtype=torch.float32).to(torch_dtype).cuda()
        a[13] = float("nan")

        k_default = _compile(_make_reduce_kernel(T.reduce_min, length, tl_dtype, nan_propagate=False))
        k_nan = _compile(_make_reduce_kernel(T.reduce_min, length, tl_dtype, nan_propagate=True))

        assert not math.isnan(k_default(a).float().item())
        assert math.isnan(k_nan(a).float().item())


# ---------------------------------------------------------------------------
# clear=False path: the write-back merge (MakeUpdate) must also honor
# nan_propagate.  See GH-2697.
# ---------------------------------------------------------------------------


def _make_reduce_clear_false_kernel(reduce_fn, length, dtype, *, nan_propagate):

    @T.prim_func
    def kernel(a: T.Tensor((length,), dtype), out: T.Tensor((1,), dtype)):
        with T.Kernel(1, threads=32):
            frag = T.alloc_fragment((length,), dtype)
            out_frag = T.alloc_fragment((1,), dtype)
            T.copy(a, frag)
            # Seed the output fragment with -1 so the NaN test is meaningful.
            out_frag[0] = -1.0
            reduce_fn(frag, out_frag, clear=False, nan_propagate=nan_propagate)
            T.copy(out_frag, out)

    return kernel


@tilelang.testing.requires_cuda
def test_reduce_max_clear_false_nan_propagate():
    """clear=False + nan_propagate=True must yield NaN (GH-2697)."""
    for _, tl_dtype, torch_dtype in _DTYPES:
        length = 64
        a = torch.arange(length, dtype=torch.float32).to(torch_dtype).cuda()
        a[7] = float("nan")

        k_nan = _compile(_make_reduce_clear_false_kernel(T.reduce_max, length, tl_dtype, nan_propagate=True))
        out = k_nan(a)
        assert math.isnan(out.float().item()), f"{tl_dtype}: reduce_max clear=False nan_propagate=True should return NaN, got {out.item()}"

        k_default = _compile(_make_reduce_clear_false_kernel(T.reduce_max, length, tl_dtype, nan_propagate=False))
        out = k_default(a)
        assert not math.isnan(out.float().item()), f"{tl_dtype}: reduce_max clear=False nan_propagate=False should not return NaN"


@tilelang.testing.requires_cuda
def test_reduce_min_clear_false_nan_propagate():
    for _, tl_dtype, torch_dtype in _DTYPES:
        length = 64
        a = torch.arange(length, dtype=torch.float32).to(torch_dtype).cuda()
        a[13] = float("nan")

        k_nan = _compile(_make_reduce_clear_false_kernel(T.reduce_min, length, tl_dtype, nan_propagate=True))
        out = k_nan(a)
        assert math.isnan(out.float().item()), f"{tl_dtype}: reduce_min clear=False nan_propagate=True should return NaN, got {out.item()}"

        k_default = _compile(_make_reduce_clear_false_kernel(T.reduce_min, length, tl_dtype, nan_propagate=False))
        out = k_default(a)
        assert not math.isnan(out.float().item())


@tilelang.testing.requires_cuda
def test_reduce_absmax_clear_false_nan_propagate():
    for _, tl_dtype, torch_dtype in _DTYPES:
        length = 64
        a = torch.arange(length, dtype=torch.float32).to(torch_dtype).cuda()
        a[13] = float("nan")

        k_nan = _compile(_make_reduce_clear_false_kernel(T.reduce_absmax, length, tl_dtype, nan_propagate=True))
        out = k_nan(a)
        assert math.isnan(out.float().item()), (
            f"{tl_dtype}: reduce_absmax clear=False nan_propagate=True should return NaN, got {out.item()}"
        )

        k_default = _compile(_make_reduce_clear_false_kernel(T.reduce_absmax, length, tl_dtype, nan_propagate=False))
        out = k_default(a)
        assert not math.isnan(out.float().item())


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(8, 0)
@pytest.mark.parametrize(("shape", "threads"), [((64,), 32), ((64, 64), 128)], ids=["1d", "2d"])
@pytest.mark.parametrize("clear", [True, False], ids=["clear", "accumulate"])
@pytest.mark.parametrize(
    ("dtype", "nan_propagate"),
    [(T.float16, False), (T.float16, True), (T.bfloat16, False), (T.bfloat16, True), (T.float32, False), (T.int32, False)],
)
def test_reduce_max_min_nvrtc(shape, threads, clear, dtype, nan_propagate):
    """GH-4425: NVRTC must compile the same reduction identities as NVCC."""
    pytest.importorskip("cuda.bindings.nvrtc")
    out_shape = shape[:-1] or (1,)

    @T.prim_func
    def kernel(a: T.Tensor(shape, dtype), lo: T.Tensor(out_shape, dtype), hi: T.Tensor(out_shape, dtype)):
        with T.Kernel(1, threads=threads):
            src = T.alloc_fragment(shape, dtype)
            lower = T.alloc_fragment(out_shape, dtype)
            upper = T.alloc_fragment(out_shape, dtype)
            T.copy(a, src)
            if not clear:
                T.fill(lower, 0)
                T.fill(upper, 0)
            T.reduce_min(src, lower, clear=clear, nan_propagate=nan_propagate)
            T.reduce_max(src, upper, clear=clear, nan_propagate=nan_propagate)
            T.copy(lower, lo)
            T.copy(upper, hi)

    nvrtc = tilelang.compile(kernel, out_idx=[1, 2], target="cuda", execution_backend="nvrtc")
    cython = tilelang.compile(kernel, out_idx=[1, 2], target="cuda", execution_backend="cython")

    # Positive and negative rows make the zero seed observable for both ops.
    rows = torch.arange(1, 65, device="cuda", dtype=getattr(torch, dtype)).repeat(64, 1)
    rows[1].neg_()
    limits = torch.finfo(rows.dtype) if rows.is_floating_point() else torch.iinfo(rows.dtype)
    rows[2, 0], rows[2, -1] = limits.min, limits.max
    if rows.is_floating_point():
        rows[3].fill_(-torch.inf)
        rows[4].fill_(torch.inf)
        rows[5, 7] = torch.nan
        rows[6].fill_(-0.0)
        rows[7].fill_(torch.nan)

    inputs = rows[:8] if len(shape) == 1 else [rows]
    for x in inputs:
        for actual, expected in zip(nvrtc(x), cython(x), strict=True):
            # Compare the raw bits, including NaN payloads and signed zero.
            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))


@pytest.mark.parametrize("reduce_fn", [T.reduce_max, T.reduce_min, T.reduce_absmax])
@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16, T.float32, T.float64, T.int32])
@pytest.mark.parametrize("clear", [False, True])
@pytest.mark.parametrize("nan_propagate", [False, True])
def test_reduce_nan_dtype_contract(reduce_fn, dtype, clear, nan_propagate):
    @T.prim_func
    def kernel(a: T.Tensor((4, 64), dtype), out: T.Tensor((4,), dtype)):
        with T.Kernel(1, threads=32):
            values = T.alloc_local((4, 64), dtype)
            result = T.alloc_local((4,), dtype)
            T.copy(a, values)
            T.fill(result, 0)
            reduce_fn(values, result, clear=clear, nan_propagate=nan_propagate)
            T.copy(result, out)

    target = tilelang.tvm.target.Target("c")
    mod = tilelang.tvm.IRModule({"main": kernel})
    mod = tilelang.tvm.tirx.transform.BindTarget(target)(mod)
    mod = tilelang.transform.MaterializeKernelLaunch()(mod)
    if nan_propagate and dtype not in (T.float16, T.bfloat16):
        with pytest.raises(ValueError, match=f"nan_propagate=True requires float16 or bfloat16 output, got {dtype}"):
            tilelang.transform.LayoutInference()(mod)
    else:
        tilelang.transform.LayoutInference()(mod)


if __name__ == "__main__":
    tilelang.testing.main()
