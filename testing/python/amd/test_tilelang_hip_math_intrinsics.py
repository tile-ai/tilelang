import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm

# Ops marked TVectorizable in TIR: T.Parallel(threads, lanes) vectorizes these
# across `lanes` (emitting `lanes` per-lane h* calls on __half / bfloat16_t).
# (op_name, lowered h* symbol, torch reference, input slot: 0=positive, 1=signed, 2=tan-bounded)
VECTORIZABLE_UNARY_MATH_OPS = (
    ("abs", "__habs", torch.abs, 1),
    ("exp", "hexp", torch.exp, 0),
    ("exp2", "hexp2", torch.exp2, 0),
    ("exp10", "hexp10", lambda x: torch.pow(10.0, x), 0),
    ("log", "hlog", torch.log, 0),
    ("log2", "hlog2", torch.log2, 0),
    ("log10", "hlog10", torch.log10, 0),
    ("sqrt", "hsqrt", torch.sqrt, 0),
    ("sin", "hsin", torch.sin, 1),
    ("cos", "hcos", torch.cos, 1),
    ("tan", "htan", torch.tan, 2),
    ("floor", "hfloor", torch.floor, 1),
    ("ceil", "hceil", torch.ceil, 1),
    ("round", "hrint", torch.round, 1),
    ("trunc", "htrunc", torch.trunc, 1),
    ("sinh", "hsinh", torch.sinh, 1),
    ("cosh", "hcosh", torch.cosh, 1),
    ("tanh", "htanh", torch.tanh, 1),
)

# Ops without TVectorizable in TIR: lowered per scalar element (half_t / bfloat16_t).
# Slots: 0=positive [0.3, 4.3), 1=signed (-4, 4), 2=unit (-1, 1), 3=acosh [1, 5).
SCALAR_UNARY_MATH_OPS = (
    ("rsqrt", "hrsqrt", torch.rsqrt, 0),
    ("nearbyint", "hnearbyint", torch.round, 1),
    ("atan", "hatan", torch.atan, 1),
    ("erf", "herf", torch.erf, 1),
    ("asin", "hasin", torch.asin, 2),
    ("acos", "hacos", torch.acos, 2),
    ("atanh", "hatanh", torch.atanh, 2),
    ("asinh", "hasinh", torch.asinh, 2),
    ("log1p", "hlog1p", torch.log1p, 2),
    ("acosh", "hacosh", torch.acosh, 3),
)


def _vectorizable_unary_kernel(dtype, threads, lanes):
    @T.prim_func
    def main(
        A: T.Tensor((threads, lanes), dtype),
        C: T.Tensor((threads, lanes), dtype),
        D: T.Tensor((threads, lanes), dtype),
        B: T.Tensor((len(VECTORIZABLE_UNARY_MATH_OPS), threads, lanes), dtype),
    ):
        with T.Kernel(1, threads=threads):
            for i, j in T.Parallel(threads, lanes):
                B[0, i, j] = T.abs(C[i, j])
                B[1, i, j] = T.exp(A[i, j])
                B[2, i, j] = T.exp2(A[i, j])
                B[3, i, j] = T.exp10(A[i, j])
                B[4, i, j] = T.log(A[i, j])
                B[5, i, j] = T.log2(A[i, j])
                B[6, i, j] = T.log10(A[i, j])
                B[7, i, j] = T.sqrt(A[i, j])
                B[8, i, j] = T.sin(C[i, j])
                B[9, i, j] = T.cos(C[i, j])
                B[10, i, j] = T.tan(D[i, j])
                B[11, i, j] = T.floor(C[i, j])
                B[12, i, j] = T.ceil(C[i, j])
                B[13, i, j] = T.round(C[i, j])
                B[14, i, j] = T.trunc(C[i, j])
                B[15, i, j] = T.sinh(C[i, j])
                B[16, i, j] = T.cosh(C[i, j])
                B[17, i, j] = T.tanh(C[i, j])

    return main


def _scalar_unary_kernel(dtype, n):
    @T.prim_func
    def main(
        A: T.Tensor((n,), dtype),
        C: T.Tensor((n,), dtype),
        U: T.Tensor((n,), dtype),
        G: T.Tensor((n,), dtype),
        B: T.Tensor((len(SCALAR_UNARY_MATH_OPS), n), dtype),
    ):
        with T.Kernel(1, threads=n):
            i = T.get_thread_binding()
            B[0, i] = T.rsqrt(A[i])
            B[1, i] = T.nearbyint(C[i])
            B[2, i] = T.atan(C[i])
            B[3, i] = T.erf(C[i])
            B[4, i] = T.asin(U[i])
            B[5, i] = T.acos(U[i])
            B[6, i] = T.atanh(U[i])
            B[7, i] = T.asinh(U[i])
            B[8, i] = T.log1p(U[i])
            B[9, i] = T.acosh(G[i])

    return main


def _binary_math_kernel(op_name, dtype, threads, lanes=1, rhs_dtype=None, rhs_const=None):
    fn = getattr(T, op_name)
    rhs_dtype = dtype if rhs_dtype is None else rhs_dtype

    @T.prim_func
    def main(
        A: T.Tensor((threads, lanes), dtype),
        C: T.Tensor((threads, lanes), rhs_dtype),
        B: T.Tensor((threads, lanes), dtype),
    ):
        with T.Kernel(1, threads=threads):
            for i, j in T.Parallel(threads, lanes):
                B[i, j] = fn(
                    A[i, j],
                    C[i, j] if rhs_const is None else rhs_const,
                )

    return main


def _explicit_fp16x2_intrin_kernel():
    @T.prim_func
    def main(
        A: T.Tensor((64,), T.float16),
        C: T.Tensor((64,), T.float16),
        G: T.Tensor((64,), T.float16),
        E: T.Tensor((64,), T.int32),
        W: T.Tensor((64,), T.float32),
        Out: T.Tensor((16, 64), T.float16),
    ):
        with T.Kernel(1, threads=32):
            tx = T.get_thread_binding()
            av = A[tx * 2 : tx * 2 + 2]
            cv = C[tx * 2 : tx * 2 + 2]
            gv = G[tx * 2 : tx * 2 + 2]
            ev = E[tx * 2 : tx * 2 + 2]
            wv = W[tx * 2 : tx * 2 + 2]
            Out[0, tx * 2 : tx * 2 + 2] = T.call_intrin("float16x2", "tirx.rsqrt", cv)
            Out[1, tx * 2 : tx * 2 + 2] = T.call_intrin("float16x2", "tirx.atan", cv)
            Out[2, tx * 2 : tx * 2 + 2] = T.call_intrin("float16x2", "tirx.erf", av)
            Out[3, tx * 2 : tx * 2 + 2] = T.call_intrin("float16x2", "tirx.nearbyint", cv)
            Out[4, tx * 2 : tx * 2 + 2] = T.call_intrin("float16x2", "tirx.asin", av)
            Out[5, tx * 2 : tx * 2 + 2] = T.call_intrin("float16x2", "tirx.acos", av)
            Out[6, tx * 2 : tx * 2 + 2] = T.call_intrin("float16x2", "tirx.asinh", av)
            Out[7, tx * 2 : tx * 2 + 2] = T.call_intrin("float16x2", "tirx.acosh", gv)
            Out[8, tx * 2 : tx * 2 + 2] = T.call_intrin("float16x2", "tirx.atanh", av)
            Out[9, tx * 2 : tx * 2 + 2] = T.call_intrin("float16x2", "tirx.log1p", av)
            Out[10, tx * 2 : tx * 2 + 2] = T.call_intrin("float16x2", "tirx.fmod", cv, av)
            Out[11, tx * 2 : tx * 2 + 2] = T.call_intrin("float16x2", "tirx.atan2", av, cv)
            Out[12, tx * 2 : tx * 2 + 2] = T.call_intrin("float16x2", "tirx.hypot", av, cv)
            Out[13, tx * 2 : tx * 2 + 2] = T.call_intrin("float16x2", "tirx.copysign", cv, av)
            Out[14, tx * 2 : tx * 2 + 2] = T.call_intrin("float16x2", "tirx.ldexp", cv, ev)
            Out[15, tx * 2 : tx * 2 + 2] = T.call_intrin("float16x2", "tirx.nextafter", cv, wv)

    return main


def _kernel_body(kernel):
    src = kernel.get_kernel_source()
    return src[src.rindex("__global__") :]


@tilelang.testing.requires_rocm(support_required="compile-only")
@pytest.mark.parametrize("mcpu", ["gfx942", "gfx950"])
@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16])
@pytest.mark.parametrize("lanes", [1, 2, 4])
def test_hip_half_math_offline_codegen(mcpu, dtype, lanes):
    if tvm.get_global_func("target.build.tilelang_hip_without_compile", allow_missing=True) is None:
        pytest.skip("TileLang HIP codegen is not enabled")

    target = tvm.target.Target({"kind": "hip", "mcpu": mcpu})
    with tvm.transform.PassContext(), target:
        vec_art = tilelang.lower(_vectorizable_unary_kernel(dtype, 32, lanes), target=target, enable_device_compile=False)
        if lanes == 1:
            scalar_art = tilelang.lower(_scalar_unary_kernel(dtype, 64), target=target, enable_device_compile=False)
            nextafter_art = tilelang.lower(
                _binary_math_kernel("nextafter", dtype, 64, 1, T.float64),
                target=target,
                enable_device_compile=False,
            )

        if lanes == 2 and dtype == T.float16:
            exp_vec_art = tilelang.lower(_explicit_fp16x2_intrin_kernel(), target=target, enable_device_compile=False)
            exp_vec_body = exp_vec_art.kernel_source[exp_vec_art.kernel_source.rindex("__global__") :]
            for sym in (
                "hrsqrt",
                "hatan",
                "herf",
                "hnearbyint",
                "hasin",
                "hacos",
                "hasinh",
                "hacosh",
                "hatanh",
                "hlog1p",
                "hfmod",
                "hatan2",
                "hhypot",
                "hcopysign",
                "hldexp",
                "hnextafter",
            ):
                assert exp_vec_body.count(f"{sym}(") == 2

    vec_body = vec_art.kernel_source[vec_art.kernel_source.rindex("__global__") :]
    for _, intrinsic, _, _ in VECTORIZABLE_UNARY_MATH_OPS:
        assert vec_body.count(f"{intrinsic}(") == lanes

    if lanes == 1:
        scalar_body = scalar_art.kernel_source[scalar_art.kernel_source.rindex("__global__") :]
        nextafter_body = nextafter_art.kernel_source[nextafter_art.kernel_source.rindex("__global__") :]
        for _, intrinsic, _, _ in SCALAR_UNARY_MATH_OPS:
            assert scalar_body.count(f"{intrinsic}(") == 1
        assert nextafter_body.count("hnextafter(") == 1


@tilelang.testing.requires_rocm
@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16])
@pytest.mark.parametrize("lanes", [1, 2, 4])
def test_hip_half_vectorizable_unary_math_intrinsics(dtype, lanes):
    threads = 64
    n = threads * lanes
    kernel = tilelang.compile(_vectorizable_unary_kernel(dtype, threads, lanes), target="hip")
    body = _kernel_body(kernel)

    torch_dtype = dtype.as_torch()
    idx = torch.arange(n, device="cuda", dtype=torch.float32) % 128
    # [0.3, 4.3) keeps exp10 finite in float16; mixed-sign inputs avoid integer rounding ties.
    a = (idx * 0.03125 + 0.3).to(torch_dtype).view(threads, lanes)
    c = ((idx - 63.5) * 0.0625).to(torch_dtype).view(threads, lanes)
    # Bounded away from +-pi/2 poles for tan.
    d = ((idx - 63.5) * 0.015625).to(torch_dtype).view(threads, lanes)
    b = torch.empty((len(VECTORIZABLE_UNARY_MATH_OPS), threads, lanes), device="cuda", dtype=torch_dtype)
    kernel(a, c, d, b)

    inputs = (a, c, d)
    for row, (name, intrinsic, ref_fn, slot) in enumerate(VECTORIZABLE_UNARY_MATH_OPS):
        assert body.count(f"{intrinsic}(") == lanes
        ref = ref_fn(inputs[slot].float()).to(torch_dtype)
        torch.testing.assert_close(
            b[row].float(),
            ref.float(),
            atol=2e-2,
            rtol=2e-2,
            msg=lambda base, name=name: f"T.{name} ({dtype}, lanes={lanes}) mismatch\n{base}",
        )


@tilelang.testing.requires_rocm
@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16])
def test_hip_half_scalar_unary_and_domain_math_intrinsics(dtype):
    n = 128
    kernel = tilelang.compile(_scalar_unary_kernel(dtype, n), target="hip")
    body = _kernel_body(kernel)

    torch_dtype = dtype.as_torch()
    idx = torch.arange(n, device="cuda", dtype=torch.float32)
    a = (idx * 0.03125 + 0.3).to(torch_dtype)
    c = ((idx - 63.5) * 0.0625).to(torch_dtype)
    u = ((idx - 63.5) * 0.015625).to(torch_dtype)
    g = (idx * 0.03125 + 1.0).to(torch_dtype)
    b = torch.empty((len(SCALAR_UNARY_MATH_OPS), n), device="cuda", dtype=torch_dtype)
    kernel(a, c, u, g, b)

    inputs = (a, c, u, g)
    for row, (name, intrinsic, ref_fn, slot) in enumerate(SCALAR_UNARY_MATH_OPS):
        assert body.count(f"{intrinsic}(") == 1
        ref = ref_fn(inputs[slot].float()).to(torch_dtype)
        torch.testing.assert_close(
            b[row].float(),
            ref.float(),
            atol=2e-2,
            rtol=2e-2,
            msg=lambda base, name=name: f"T.{name} ({dtype}) mismatch\n{base}",
        )


@tilelang.testing.requires_rocm
@pytest.mark.parametrize("lanes", [1, 2, 4])
def test_hip_float16_pow_fractional_exponents(lanes):
    """Regression for `#define hpow __ocml_pown_f16` (integer-exponent pown truncation)
    and missing vectorized `__half` overload on HIP."""
    threads = 64
    n = threads * lanes
    kernel = tilelang.compile(_binary_math_kernel("pow", T.float16, threads, lanes), target="hip")
    body = _kernel_body(kernel)
    assert body.count("hpow(") == lanes

    idx = torch.arange(n, device="cuda", dtype=torch.float32)
    # Fractional exponents (0.5, 1.5, -0.5, 0.25, 0.75, 2.25) distinguish pow from pown.
    bases = ((idx % 16) * 0.25 + 0.5).to(torch.float16)
    exps = (((idx % 6) - 1) * 0.5 + 0.25).to(torch.float16)
    bases[:4] = torch.tensor([4.0, 9.0, 16.0, 0.25], device="cuda", dtype=torch.float16)
    exps[:4] = torch.tensor([0.5, 0.5, 0.25, -0.5], device="cuda", dtype=torch.float16)

    out = torch.empty((threads, lanes), device="cuda", dtype=torch.float16)
    kernel(bases.view(threads, lanes), exps.view(threads, lanes), out)
    out = out.view(-1)

    ref = torch.pow(bases.float(), exps.float()).to(torch.float16)
    torch.testing.assert_close(out[:4].float(), torch.tensor([2.0, 3.0, 2.0, 2.0], device="cuda"), atol=0, rtol=0)
    torch.testing.assert_close(out.float(), ref.float(), atol=1e-2, rtol=1e-2)


BINARY_CASES = [
    (op_name, intrinsic, ref_fn, dtype, rhs_mode)
    for op_name, intrinsic, ref_fn in (
        ("fmod", "hfmod", torch.fmod),
        ("atan2", "hatan2", torch.atan2),
        ("hypot", "hhypot", torch.hypot),
        ("copysign", "hcopysign", torch.copysign),
    )
    for dtype in (T.float16, T.bfloat16)
    for rhs_mode in (("same",) if op_name == "fmod" else ("same", "float32", "constant"))
]


@tilelang.testing.requires_rocm
@pytest.mark.parametrize("name, intrinsic, ref_fn, dtype, rhs_mode", BINARY_CASES)
def test_hip_half_binary_math_intrinsics(name, intrinsic, ref_fn, dtype, rhs_mode):
    n = 128
    rhs_dtype = dtype if rhs_mode == "same" else T.float32
    rhs_const = -1.0001 if rhs_mode == "constant" else None
    kernel = tilelang.compile(_binary_math_kernel(name, dtype, n, 1, rhs_dtype, rhs_const), target="hip")
    body = _kernel_body(kernel)
    assert body.count(f"{intrinsic}(") == 1

    torch_dtype = dtype.as_torch()
    idx = torch.arange(n, device="cuda", dtype=torch.float32)
    a = ((idx - 64) * 0.25).to(torch_dtype)
    if name == "fmod":
        c = (((idx % 5) - 2.5) * 1.5).to(torch_dtype)
    else:
        c = (((idx % 9) - 4) * 2.0).to(torch_dtype)
    if rhs_mode == "float32":
        c = c.float() + 0.0001
    elif rhs_mode == "constant":
        c = torch.full((n,), rhs_const, device="cuda", dtype=torch.float32)

    b = torch.empty((n, 1), device="cuda", dtype=torch_dtype)
    kernel(a.view(n, 1), c.view(n, 1), b)
    b = b.view(-1)

    ref = ref_fn(a.float(), c.float()).to(torch_dtype)
    torch.testing.assert_close(
        b.float(),
        ref.float(),
        atol=2e-2,
        rtol=2e-2,
        msg=lambda base: f"T.{name} ({dtype}, rhs={rhs_mode}) mismatch\n{base}",
    )


@tilelang.testing.requires_rocm
@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16])
@pytest.mark.parametrize("rhs_dtype", [None, T.float32, T.float64])
def test_hip_half_copysign_special_values(dtype, rhs_dtype):
    actual_rhs_dtype = dtype if rhs_dtype is None else rhs_dtype

    def special_values(dt):
        int_dtype, width, inf, quiet = {
            T.float16: (torch.int16, 16, 0x7C00, 0x0200),
            T.bfloat16: (torch.int16, 16, 0x7F80, 0x0040),
            T.float32: (torch.int32, 32, 0x7F800000, 0x00400000),
            T.float64: (torch.int64, 64, 0x7FF0000000000000, 0x0008000000000000),
        }[dt]
        magnitudes = [0, 1, inf - 1, inf, inf | 1, inf | quiet, inf | quiet | 1, quiet]
        bits = [val + sign for val in magnitudes for sign in (0, -(1 << (width - 1)))]
        return torch.tensor(bits * 2, device="cuda", dtype=int_dtype).view(dt.as_torch()), int_dtype

    a, _ = special_values(dtype)
    c, rhs_int_dtype = special_values(actual_rhs_dtype)
    c = c.roll(3)
    n = a.numel()
    b = torch.empty((n, 1), device="cuda", dtype=dtype.as_torch())
    kernel = tilelang.compile(
        _binary_math_kernel("copysign", dtype, n, 1, actual_rhs_dtype),
        target="hip",
    )
    assert _kernel_body(kernel).count("hcopysign(") == 1
    kernel(a.view(n, 1), c.view(n, 1), b)
    b = b.view(-1)

    assert torch.equal(b.view(torch.int16) & 0x7FFF, a.view(torch.int16) & 0x7FFF)
    assert torch.equal(b.view(torch.int16) < 0, c.view(rhs_int_dtype) < 0)


@tilelang.testing.requires_rocm
@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16])
def test_hip_half_ldexp_intrinsic(dtype):
    n = 128
    kernel = tilelang.compile(_binary_math_kernel("ldexp", dtype, n, 1, T.int32), target="hip")
    assert _kernel_body(kernel).count("hldexp(") == 1

    torch_dtype = dtype.as_torch()
    idx = torch.arange(n, device="cuda", dtype=torch.float32)
    a = ((idx - 64) * 0.25).to(torch_dtype)
    exp_n = ((idx % 7) - 3).to(torch.int32)
    b = torch.empty((n, 1), device="cuda", dtype=torch_dtype)
    kernel(a.view(n, 1), exp_n.view(n, 1), b)
    b = b.view(-1)

    ref = torch.ldexp(a.float(), exp_n).to(torch_dtype)
    torch.testing.assert_close(b.float(), ref.float(), atol=0, rtol=0)


@tilelang.testing.requires_rocm
@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16])
@pytest.mark.parametrize("rhs_dtype, rhs_const", [(None, None), (T.float32, None), (T.float64, None), (T.float32, 1.0001)])
def test_hip_half_nextafter_intrinsic(dtype, rhs_dtype, rhs_const):
    n = 128
    actual_rhs_dtype = dtype if rhs_dtype is None else rhs_dtype
    kernel = tilelang.compile(
        _binary_math_kernel("nextafter", dtype, n, 1, actual_rhs_dtype, rhs_const),
        target="hip",
    )
    assert _kernel_body(kernel).count("hnextafter(") == 1

    torch_dtype = dtype.as_torch()
    idx = torch.arange(n, device="cuda", dtype=torch.float32)
    a = ((idx - 64) * 0.25).to(torch_dtype)
    c = (((idx % 9) - 4) * 2.0).to(torch_dtype)

    inf, nan = float("inf"), float("nan")
    big = torch.finfo(torch_dtype).max
    tiny = torch.tensor([1], dtype=torch.int16).view(torch_dtype).item()
    edge_a = [0.0, -0.0, 0.0, -0.0, tiny, -tiny, big, -big, inf, -inf, nan, 1.0]
    edge_c = [1.0, -1.0, -0.0, 0.0, -1.0, 1.0, inf, -inf, 0.0, 0.0, 1.0, nan]
    a[: len(edge_a)] = torch.tensor(edge_a, dtype=torch_dtype)
    c[: len(edge_c)] = torch.tensor(edge_c, dtype=torch_dtype)

    if rhs_const is not None:
        c = torch.full((n,), rhs_const, device="cuda", dtype=actual_rhs_dtype.as_torch())
    elif rhs_dtype is not None:
        direction = torch.where(idx % 2 == 0, inf, -inf).to(actual_rhs_dtype.as_torch())
        c = torch.nextafter(a.to(actual_rhs_dtype.as_torch()), direction)
        c[2], c[3] = -0.0, 0.0
        c[10], c[11] = 1.0, nan

    b = torch.empty((n, 1), device="cuda", dtype=torch_dtype)
    kernel(a.view(n, 1), c.view(n, 1), b)
    b = b.view(-1)

    if rhs_dtype is None:
        ref = torch.nextafter(a, c)
    else:
        wide_a, wide_c = a.double(), c.double()
        direction = torch.where(wide_a < wide_c, inf, -inf).to(torch_dtype)
        ref = torch.nextafter(a, direction)
        ref = torch.where(wide_a == wide_c, c.to(torch_dtype), ref)
        ref = torch.where(torch.isnan(a) | torch.isnan(c), nan, ref)

    non_nan = ~torch.isnan(ref)
    assert torch.equal(torch.isnan(b), ~non_nan)
    assert torch.equal(b.view(torch.int16)[non_nan], ref.view(torch.int16)[non_nan])


@tilelang.testing.requires_rocm
@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16])
@pytest.mark.parametrize("lanes", [1, 2, 4])
def test_hip_half_round_ties_to_even(dtype, lanes):
    threads = 64
    n = threads * lanes

    @T.prim_func
    def main(
        A: T.Tensor((threads, lanes), dtype),
        R: T.Tensor((threads, lanes), dtype),
    ):
        with T.Kernel(1, threads=threads):
            for i, j in T.Parallel(threads, lanes):
                R[i, j] = T.round(A[i, j])

    kernel = tilelang.compile(main, out_idx=[1], target="hip")
    assert _kernel_body(kernel).count("hrint(") == lanes

    values = [
        0.0,
        -0.0,
        0.5,
        -0.5,
        1.5,
        -1.5,
        2.5,
        -2.5,
        3.5,
        -3.5,
        4.5,
        -4.5,
        0.25,
        -0.25,
        0.75,
        -0.75,
        float("inf"),
        float("-inf"),
        float("nan"),
    ]
    data = (values * ((n + len(values) - 1) // len(values)))[:n]
    src = torch.tensor(data, dtype=dtype.as_torch(), device="cuda").view(threads, lanes)
    actual = kernel(src)
    expected = torch.round(src.float()).to(dtype.as_torch())
    zeros = expected == 0

    torch.testing.assert_close(actual.float(), expected.float(), rtol=0, atol=0, equal_nan=True)
    assert torch.equal(torch.signbit(actual[zeros]), torch.signbit(expected[zeros]))


@tilelang.testing.requires_rocm
def test_hip_fp32_newly_registered_intrinsics():
    """Verify hip.FLowerIntrinsic registrations for rsqrt and isfinite on float32
    (emitting native rsqrtf and isfinite rather than default 1/sqrtf or !isinf&&!isnan),
    alongside the scalarized TIR vector lowering path for newly registered ops."""
    n = 128

    @T.prim_func
    def main(
        A: T.Tensor((n,), T.float32),
        C: T.Tensor((n,), T.float32),
        E: T.Tensor((n,), T.int32),
        F: T.Tensor((n,), T.float32),
        Out: T.Tensor((12, n), T.float32),
        Fin: T.Tensor((n,), T.int32),
    ):
        with T.Kernel(1, threads=n):
            i = T.get_thread_binding()
            Out[0, i] = T.rsqrt(C[i])
            Out[1, i] = T.asin(A[i])
            Out[2, i] = T.acos(A[i])
            Out[3, i] = T.asinh(A[i])
            Out[4, i] = T.acosh(C[i])
            Out[5, i] = T.atanh(A[i])
            Out[6, i] = T.log1p(A[i])
            Out[7, i] = T.atan2(A[i], C[i])
            Out[8, i] = T.hypot(A[i], C[i])
            Out[9, i] = T.copysign(C[i], A[i])
            Out[10, i] = T.ldexp(C[i], E[i])
            Out[11, i] = T.nextafter(C[i], A[i])
            Fin[i] = T.if_then_else(T.isfinite(F[i]), 1, 0)

    kernel = tilelang.compile(main, target="hip")
    body = _kernel_body(kernel)
    for sym in (
        "rsqrtf",
        "asinf",
        "acosf",
        "asinhf",
        "acoshf",
        "atanhf",
        "log1pf",
        "atan2f",
        "hypotf",
        "copysignf",
        "ldexpf",
        "nextafterf",
        "isfinite",
    ):
        assert body.count(f"{sym}(") == 1

    idx = torch.arange(n, device="cuda", dtype=torch.float32)
    a = (idx - 63.5) * (1.0 / 128.0)
    c = idx * 0.0625 + 1.0
    e = ((idx % 7) - 3).to(torch.int32)
    f = c.clone()
    f[0] = float("inf")
    f[1] = float("-inf")
    f[2] = float("nan")
    out = torch.empty((12, n), device="cuda", dtype=torch.float32)
    fin = torch.empty(n, device="cuda", dtype=torch.int32)
    kernel(a, c, e, f, out, fin)

    refs = [
        torch.rsqrt(c),
        torch.asin(a),
        torch.acos(a),
        torch.asinh(a),
        torch.acosh(c),
        torch.atanh(a),
        torch.log1p(a),
        torch.atan2(a, c),
        torch.hypot(a, c),
        torch.copysign(c, a),
        torch.ldexp(c, e),
        torch.nextafter(c, a),
    ]
    for row, ref in enumerate(refs):
        torch.testing.assert_close(out[row], ref, atol=1e-5, rtol=1e-5)
    assert torch.equal(fin, torch.isfinite(f).to(torch.int32))


@tilelang.testing.requires_rocm
def test_hip_explicit_vector_intrin_lowering():
    """Exercise DispatchPureExternScalarized and `__half` vector-lane overloads
    directly via explicit `float16x2` TIR calls."""
    kernel = tilelang.compile(_explicit_fp16x2_intrin_kernel(), target="hip")
    body = _kernel_body(kernel)
    for sym in (
        "hrsqrt",
        "hatan",
        "herf",
        "hnearbyint",
        "hasin",
        "hacos",
        "hasinh",
        "hacosh",
        "hatanh",
        "hlog1p",
        "hfmod",
        "hatan2",
        "hhypot",
        "hcopysign",
        "hldexp",
        "hnextafter",
    ):
        assert body.count(f"{sym}(") == 2

    idx = torch.arange(64, device="cuda", dtype=torch.float32)
    a = ((idx - 31.5) * (1.0 / 64.0)).to(torch.float16)
    c = (idx * 0.0625 + 0.75).to(torch.float16)
    g = (idx * 0.03125 + 1.0).to(torch.float16)
    e = ((idx % 5) - 2).to(torch.int32)
    w = torch.where((idx % 3) == 0, c.float() - 0.01, torch.where((idx % 3) == 1, c.float(), c.float() + 0.01))
    out = torch.empty((16, 64), device="cuda", dtype=torch.float16)
    kernel(a, c, g, e, w, out)

    wide_c = c.double()
    wide_w = w.double()
    step_dir = torch.where(
        wide_c < wide_w,
        torch.full_like(c, float("inf")),
        torch.full_like(c, float("-inf")),
    )
    nextafter_ref = torch.where(wide_c == wide_w, c, torch.nextafter(c, step_dir))

    refs = [
        torch.rsqrt(c.float()).to(torch.float16),
        torch.atan(c.float()).to(torch.float16),
        torch.erf(a.float()).to(torch.float16),
        torch.round(c.float()).to(torch.float16),
        torch.asin(a.float()).to(torch.float16),
        torch.acos(a.float()).to(torch.float16),
        torch.asinh(a.float()).to(torch.float16),
        torch.acosh(g.float()).to(torch.float16),
        torch.atanh(a.float()).to(torch.float16),
        torch.log1p(a.float()).to(torch.float16),
        torch.fmod(c.float(), a.float()).to(torch.float16),
        torch.atan2(a.float(), c.float()).to(torch.float16),
        torch.hypot(a.float(), c.float()).to(torch.float16),
        torch.copysign(c, a),
        torch.ldexp(c.float(), e).to(torch.float16),
        nextafter_ref,
    ]
    for row in range(13):
        torch.testing.assert_close(out[row].float(), refs[row].float(), atol=2e-2, rtol=2e-2)
    for row in (13, 14, 15):
        assert torch.equal(out[row].view(torch.int16), refs[row].view(torch.int16))


@tilelang.testing.requires_rocm
@pytest.mark.parametrize("dtype", [T.float16, T.bfloat16])
def test_hip_half_mixed_integer_and_float_binary_operands(dtype):
    """Ensure 16-bit binary math bridges compile and execute accurately when
    TIR leaves integer or float32 second operands unpromoted."""
    n = 16
    torch_dtype = dtype.as_torch()

    @T.prim_func
    def main(
        X: T.Tensor((n,), dtype),
        Y64: T.Tensor((n,), T.int64),
        D64: T.Tensor((n,), T.float64),
        E64: T.Tensor((n,), T.int64),
        E8: T.Tensor((n,), T.int8),
        EU8: T.Tensor((n,), T.uint8),
        Out: T.Tensor((10, n), dtype),
    ):
        with T.Kernel(1, threads=64):
            for i in T.Parallel(n):
                Out[0, i] = T.copysign(X[i], -1)
                Out[1, i] = T.copysign(X[i], 0)
                Out[2, i] = T.nextafter(X[i], 0)
                Out[3, i] = T.nextafter(X[i], Y64[i])
                Out[4, i] = T.fmod(X[i], 2.5)
                Out[5, i] = T.ldexp(X[i], E64[i])
                Out[6, i] = T.ldexp(X[i], E8[i])
                Out[7, i] = T.ldexp(X[i], EU8[i])
                Out[8, i] = T.call_intrin(dtype, "tirx.fmod", X[i], D64[i])
                Out[9, i] = T.call_intrin(dtype, "tirx.fmod", X[i], Y64[i])

    kernel = tilelang.compile(main, target="hip")

    vals = [0.0, -0.0, 1.0, -1.0, 2.75, -2.75, 5.25, -5.25] + [1.0] * 8
    x = torch.tensor(vals, device="cuda", dtype=torch_dtype)
    y64 = torch.tensor([-2, -1, 1, 2, 2, 3, -5, 5] + [3] * 8, device="cuda", dtype=torch.int64)
    d64 = torch.tensor([2.5] * 8 + [1.0 + 2.0**-30] * 8, device="cuda", dtype=torch.float64)
    e64 = torch.tensor([1, -1, 2, -2, 1 << 40, -(1 << 40), 0, 3] + [0] * 8, device="cuda", dtype=torch.int64)
    e8 = torch.tensor([1, -1, 2, -2, 3, -3, 0, 1] * 2, device="cuda", dtype=torch.int8)
    eu8 = torch.tensor([1, 2, 3, 0, 1, 2, 3, 4] * 2, device="cuda", dtype=torch.uint8)
    if dtype == T.bfloat16:
        two_pow_54 = float(1 << 54)
        x[8:12] = torch.tensor([two_pow_54, two_pow_54, two_pow_54, float(1 << 25)], device="cuda", dtype=torch_dtype)
        y64[8:12] = torch.tensor([(1 << 54) - 1, 1 << 54, (1 << 54) + 1, (1 << 25) + 1], device="cuda", dtype=torch.int64)
        d64[8:12] = torch.tensor([float(1 << 55)] * 4, device="cuda", dtype=torch.float64)

    out = torch.empty((10, n), device="cuda", dtype=torch_dtype)
    kernel(x, y64, d64, e64, e8, eu8, out)

    ref_neg = torch.copysign(x, torch.full_like(x, -1.0))
    ref_pos = torch.copysign(x, torch.full_like(x, 1.0))
    ref_next_zero = torch.nextafter(x, torch.zeros_like(x))
    assert torch.equal(out[0].view(torch.int16), ref_neg.view(torch.int16))
    assert torch.equal(out[1].view(torch.int16), ref_pos.view(torch.int16))
    assert torch.equal(out[2].view(torch.int16), ref_next_zero.view(torch.int16))

    from fractions import Fraction
    import math

    pos_inf = torch.full_like(x, float("inf"))
    neg_inf = torch.full_like(x, float("-inf"))
    ref_next_y64 = x.clone()
    ref_ldexp = x.clone()
    ref_fmod_d64 = x.clone()
    ref_fmod_y64 = x.clone()
    for idx in range(n):
        xf = float(x[idx])
        yi = int(y64[idx])
        frac_x = Fraction(xf)
        if frac_x == yi:
            ref_next_y64[idx] = torch.tensor(0.0 if yi == 0 else xf, device="cuda", dtype=torch_dtype)
        elif frac_x < yi:
            ref_next_y64[idx] = torch.nextafter(x[idx : idx + 1], pos_inf[idx : idx + 1])[0]
        else:
            ref_next_y64[idx] = torch.nextafter(x[idx : idx + 1], neg_inf[idx : idx + 1])[0]

        ei = int(e64[idx])
        try:
            scaled = math.ldexp(xf, ei)
        except OverflowError:
            scaled = math.copysign(float("inf"), xf)
        ref_ldexp[idx] = torch.tensor(scaled, device="cuda", dtype=torch_dtype)

        rem_d = math.fmod(xf, float(d64[idx]))
        abs_rem_i = abs(frac_x) % abs(yi)
        rem_i = math.copysign(float(abs_rem_i), xf)
        ref_fmod_d64[idx] = torch.tensor(rem_d, device="cuda", dtype=torch_dtype)
        ref_fmod_y64[idx] = torch.tensor(rem_i, device="cuda", dtype=torch_dtype)

    assert torch.equal(out[3].view(torch.int16), ref_next_y64.view(torch.int16))

    ref_fmod = torch.fmod(x.float(), 2.5).to(torch_dtype)
    torch.testing.assert_close(out[4].float(), ref_fmod.float(), atol=1e-2, rtol=1e-2)
    assert torch.equal(out[5].view(torch.int16), ref_ldexp.view(torch.int16))

    ref_ldexp_i8 = torch.ldexp(x.float(), e8.to(torch.int32)).to(torch_dtype)
    ref_ldexp_u8 = torch.ldexp(x.float(), eu8.to(torch.int32)).to(torch_dtype)
    assert torch.equal(out[6].view(torch.int16), ref_ldexp_i8.view(torch.int16))
    assert torch.equal(out[7].view(torch.int16), ref_ldexp_u8.view(torch.int16))
    assert torch.equal(out[8].view(torch.int16), ref_fmod_d64.view(torch.int16))
    assert torch.equal(out[9].view(torch.int16), ref_fmod_y64.view(torch.int16))


if __name__ == "__main__":
    tilelang.testing.main()
