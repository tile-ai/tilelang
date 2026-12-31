"""Hardware-free coverage for gfx950 native block-scaled MFMA lowering."""

from __future__ import annotations

import os
from itertools import product
from pathlib import Path

import pytest

import tilelang
import tilelang.rocm.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.rocm.intrinsics.mfma_layout import (
    shared_16x128_to_local_64x32_layout_A,
    shared_16x128_to_local_64x32_layout_A_fp4,
    shared_128x16_to_local_64x32_layout_B,
    shared_128x16_to_local_64x32_layout_B_fp4,
    thread_id_shared_access_64x32_to_16x128_layout_A,
    thread_id_shared_access_64x32_to_16x128_layout_A_fp4,
    thread_id_shared_access_64x32_to_128x16_layout_B,
    thread_id_shared_access_64x32_to_128x16_layout_B_fp4,
)
from tilelang.rocm.intrinsics.mfma_macro_generator import MatrixCoreScaledIntrinEmitter
from tilelang.rocm.op.gemm.gemm_mfma_blockscaled import (
    GEMM_INST_MFMA_BLOCK_SCALED,
    GemmMFMABlockScaled,
)
from tilelang.tileop.gemm.registry import resolve_gemm_impl
from tvm import arith, tirx
from tvm.ir import Range
from tvm.tirx.stmt_functor import post_order_visit


_GFX950 = tvm.target.Target({"kind": "hip", "mcpu": "gfx950"})
_GFX942 = tvm.target.Target({"kind": "hip", "mcpu": "gfx942"})


def _ranges(mins, extents):
    return [Range.from_min_extent(minimum, extent) for minimum, extent in zip(mins, extents)]


def _make_blockscaled_op(
    *,
    m=32,
    n=32,
    k=256,
    a_dtype="float8_e4m3",
    b_dtype=None,
    c_dtype="float32",
    a_scope="shared",
    b_scope="shared",
    scale_dtype="uint8",
    scale_scope="shared",
    scale_rank=2,
    scale_stage_extent=1,
    scale_row_extent=None,
    scale_k_extent=None,
    scale_row_min=0,
    scale_k_min=0,
    k_start=256,
    sf_a_granularity_k=32,
    sf_b_granularity_k=32,
    sf_layout="rowmajor",
    k_pack=1,
):
    b_dtype = b_dtype or a_dtype
    scale_row_extent = m if scale_row_extent is None else scale_row_extent
    scale_k_extent = k // 32 if scale_k_extent is None else scale_k_extent

    a = tirx.decl_buffer((m, k), a_dtype, name="A", scope=a_scope)
    b = tirx.decl_buffer((k, n), b_dtype, name="B", scope=b_scope)
    c = tirx.decl_buffer((m, n), c_dtype, name="C", scope="local.fragment")
    if scale_rank == 2:
        scale_shape = (
            scale_row_min + max(scale_row_extent, n) + 1,
            scale_k_min + scale_k_extent + 1,
        )
        sfa = tirx.decl_buffer(scale_shape, scale_dtype, name="SFA", scope=scale_scope)
        sfb = tirx.decl_buffer(scale_shape, scale_dtype, name="SFB", scope=scale_scope)
        sfa_arg = tirx.BufferRegion(
            sfa,
            _ranges((scale_row_min, scale_k_min), (scale_row_extent, scale_k_extent)),
        )
        sfb_arg = tirx.BufferRegion(
            sfb,
            _ranges((scale_row_min, scale_k_min), (n, scale_k_extent)),
        )
    elif scale_rank == 3:
        # Multi-versioned scale buffer, as produced by T.Pipelined: stage 1 of 2.
        scale_shape = (2, max(scale_row_extent, n), scale_k_extent)
        sfa = tirx.decl_buffer(scale_shape, scale_dtype, name="SFA", scope=scale_scope)
        sfb = tirx.decl_buffer(scale_shape, scale_dtype, name="SFB", scope=scale_scope)
        stage_min = 2 - scale_stage_extent
        sfa_arg = tirx.BufferRegion(sfa, _ranges((stage_min, 0, 0), (scale_stage_extent, scale_row_extent, scale_k_extent)))
        sfb_arg = tirx.BufferRegion(sfb, _ranges((stage_min, 0, 0), (scale_stage_extent, n, scale_k_extent)))
    else:
        sfa = tirx.decl_buffer((scale_k_extent,), scale_dtype, name="SFA", scope=scale_scope)
        sfb = tirx.decl_buffer((scale_k_extent,), scale_dtype, name="SFB", scope=scale_scope)
        sfa_arg = tirx.BufferRegion(sfa, _ranges((0,), (scale_k_extent,)))
        sfb_arg = tirx.BufferRegion(sfb, _ranges((0,), (scale_k_extent,)))

    call = T.gemm_blockscaled(
        a,
        b,
        c,
        sfa_arg,
        sfb_arg,
        k_start=k_start,
        sf_a_granularity_k=sf_a_granularity_k,
        sf_b_granularity_k=sf_b_granularity_k,
        annotations={"sf_layout": sf_layout, "k_pack": k_pack},
    )
    return call.op.get_attr("TLOpBuilder")(call.args, call.annotations)


@pytest.mark.parametrize(
    ("forward", "reverse", "shape"),
    [
        (
            thread_id_shared_access_64x32_to_16x128_layout_A,
            shared_16x128_to_local_64x32_layout_A,
            (16, 128),
        ),
        (
            thread_id_shared_access_64x32_to_128x16_layout_B,
            shared_128x16_to_local_64x32_layout_B,
            (128, 16),
        ),
        (
            thread_id_shared_access_64x32_to_16x128_layout_A_fp4,
            shared_16x128_to_local_64x32_layout_A_fp4,
            (16, 128),
        ),
        (
            thread_id_shared_access_64x32_to_128x16_layout_B_fp4,
            shared_128x16_to_local_64x32_layout_B_fp4,
            (128, 16),
        ),
    ],
)
def test_scaled_mfma_operand_layouts_are_bijections(forward, reverse, shape):
    coordinates = set()
    for thread_id in range(64):
        for local_id in range(32):
            i, j = forward(thread_id, local_id)
            assert 0 <= i < shape[0]
            assert 0 <= j < shape[1]
            assert reverse(i, j) == (thread_id, local_id)
            coordinates.add((i, j))
    assert len(coordinates) == 16 * 128


@pytest.mark.parametrize(
    ("forward", "k_axis"),
    [
        (thread_id_shared_access_64x32_to_16x128_layout_A, 1),
        (thread_id_shared_access_64x32_to_128x16_layout_B, 0),
    ],
)
def test_scaled_mfma_fp8_lane_carrier_matches_cdna4_register_order(forward, k_axis):
    for thread_id in range(64):
        observed = [forward(thread_id, local_id)[k_axis] for local_id in range(32)]
        start = (thread_id // 16) * 16
        assert observed == list(range(start, start + 16)) + list(range(start + 64, start + 80))


@pytest.mark.parametrize(
    ("forward", "k_axis"),
    [
        (thread_id_shared_access_64x32_to_16x128_layout_A_fp4, 1),
        (thread_id_shared_access_64x32_to_128x16_layout_B_fp4, 0),
    ],
)
def test_scaled_mfma_fp4_lane_carrier_stays_within_one_microscale_block(forward, k_axis):
    for thread_id in range(64):
        observed = [forward(thread_id, local_id)[k_axis] for local_id in range(32)]
        start = (thread_id // 16) * 32
        assert observed == list(range(start, start + 32))


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [
        ("float8_e4m3", 0),
        ("float8_e4m3fn", 0),
        ("float8_e5m2", 1),
        ("float4_e2m1fn", 4),
    ],
)
def test_scaled_mfma_format_codes(dtype, expected):
    assert MatrixCoreScaledIntrinEmitter.format_code(dtype) == expected


def test_scaled_mfma_rejects_unknown_format():
    with pytest.raises(ValueError, match="supports float8_e4m3"):
        MatrixCoreScaledIntrinEmitter.format_code("float16")


def test_blockscaled_dispatch_is_gfx950_only():
    op = _make_blockscaled_op()
    assert op._select_gemm_instruction(64, _GFX950) == GEMM_INST_MFMA_BLOCK_SCALED
    assert resolve_gemm_impl(GEMM_INST_MFMA_BLOCK_SCALED, _GFX950) is GemmMFMABlockScaled
    with pytest.raises(Exception, match="requires gfx950 native scaled MFMA"):
        op._select_gemm_instruction(64, _GFX942)
    with pytest.raises(ValueError, match="No GEMM implementation registered"):
        resolve_gemm_impl(GEMM_INST_MFMA_BLOCK_SCALED, _GFX942)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"sf_layout": "columnmajor"}, "sf_layout='rowmajor' only"),
        ({"sf_a_granularity_k": 16}, "sf_a_granularity_k=sf_b_granularity_k=32"),
        ({"k_start": 64}, "k_start aligned to 128"),
        ({"k_start": tirx.Var("ko", "int32") * 128 + 64}, "k_start aligned to 128"),
        ({"k": 192}, "K a multiple of 128"),
        ({"a_scope": "local.fragment"}, "shared-memory A and B"),
        ({"c_dtype": "float16"}, "requires float32 C"),
        ({"scale_dtype": "uint32"}, "requires uint8 E8M0"),
        ({"scale_scope": "global"}, "requires SFA in shared memory"),
        ({"scale_rank": 1}, r"requires SFA\[\.\.\., row, k/32\]"),
        ({"scale_rank": 3, "scale_stage_extent": 2}, "unit extents in the leading SFA dimensions"),
        ({"scale_row_extent": 31}, "requires at least 32 SFA rows"),
        ({"scale_k_extent": 7}, "requires at least 8 SFA scale columns"),
    ],
)
def test_blockscaled_operand_validation(kwargs, message):
    impl = GemmMFMABlockScaled(_make_blockscaled_op(**kwargs))
    with pytest.raises(ValueError, match=message):
        impl._validate_operands()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"k_start": tirx.Var("k_start", "int32")},
        {"k_start": tirx.Var("ko", "int32") * 128},
        {"scale_rank": 3},
    ],
    ids=["symbolic_k_start", "tiled_k_start", "staged_3d_scales"],
)
def test_blockscaled_operand_validation_accepts(kwargs):
    GemmMFMABlockScaled(_make_blockscaled_op(**kwargs))._validate_operands()


def _enumerate_expr(expr, func, fixed=None):
    fixed = dict(fixed or {})
    loop_extents = {}

    def collect_loop(node):
        if isinstance(node, tirx.For) and isinstance(node.min, tirx.IntImm) and isinstance(node.extent, tirx.IntImm):
            loop_extents[node.loop_var] = range(int(node.min), int(node.min) + int(node.extent))

    post_order_visit(func.body, collect_loop)
    variables = [var for var in tirx.analysis.undefined_vars(expr) if var not in fixed]
    value_ranges = [loop_extents[var] for var in variables]
    analyzer = arith.Analyzer()
    values = set()
    for combination in product(*value_ranges):
        bindings = dict(fixed)
        bindings.update({var: tirx.const(value, var.dtype) for var, value in zip(variables, combination)})
        values.add(int(analyzer.simplify(tirx.stmt_functor.substitute(expr, bindings))))
    return values


def test_scale_regions_use_physical_window_and_byte0_selectors():
    op = _make_blockscaled_op(scale_row_min=2, scale_k_min=5, k_start=256)
    impl = GemmMFMABlockScaled(op)
    impl._validate_operands()
    tx = tirx.Var("tx", "int32")
    func = impl.lower({}, _GFX950, Range.from_min_extent(0, 64), tx)

    scale_loads = {"SFA": [], "SFB": []}
    calls = []

    def collect(node):
        if isinstance(node, tirx.BufferLoad) and node.buffer.name in scale_loads:
            scale_loads[node.buffer.name].append(node)
        if isinstance(node, tirx.Call) and getattr(node.op, "name", "") == "tl.tvm_mfma_scale":
            calls.append(node)

    post_order_visit(func.body, collect)
    assert calls and all(len(call.args) == 18 for call in calls)
    assert {int(call.args[6]) for call in calls} == {0}
    assert {int(call.args[7]) for call in calls} == {0}

    # The staged scale region starts at physical K column 5.  The two K=128
    # atoms therefore read columns 5 and 9 for lane 0, independent of the
    # logical global k_start=256.  Each lane holds its scale in byte 0, so
    # every scale-byte selector is 0.
    for loads in scale_loads.values():
        assert loads
        observed = set()
        for load in loads:
            observed.update(_enumerate_expr(load.indices[-1], func, {tx: tirx.const(0, "int32")}))
        assert observed == {5, 9}

    assert {int(call.args[14]) for call in calls} == {0}
    assert {int(call.args[16]) for call in calls} == {0}


def _raw_scaled_mfma_kernel(a_layout="row", b_layout="row"):
    @T.prim_func
    def main():
        with T.Kernel(1, threads=64):
            a = T.alloc_local((32,), T.float8_e4m3)
            b = T.alloc_local((32,), T.float8_e4m3)
            c = T.alloc_local((4,), T.float32)
            T.tvm_mfma_scale(
                "f32_16x16x128_f8f6f4",
                a_layout,
                b_layout,
                "float8_e4m3x32",
                "float8_e4m3x32",
                "float32x4",
                0,
                0,
                a.data,
                0,
                b.data,
                0,
                c.data,
                0,
                0,
                tirx.const(0x7F7F7F7F, "uint32"),
                0,
                tirx.const(0x7F7F7F7F, "uint32"),
                dtype="float32x4",
            )

    return main


def _blockscaled_codegen_kernel(dtype):
    @T.prim_func
    def main(C: T.Tensor((16, 16), T.float32)):
        with T.Kernel(1, threads=64):
            a = T.alloc_shared((16, 128), dtype)
            b = T.alloc_shared((128, 16), dtype)
            sfa = T.alloc_shared((16, 4), T.uint8)
            sfb = T.alloc_shared((16, 4), T.uint8)
            c = T.alloc_fragment((16, 16), T.float32)
            T.gemm_blockscaled(
                a,
                b,
                c,
                sfa,
                sfb,
                clear_accum=True,
                k_start=0,
                sf_a_granularity_k=32,
                sf_b_granularity_k=32,
                annotations={"sf_layout": "rowmajor"},
            )
            T.copy(c, C)

    return main


def _blockscaled_runtime_kernel(m, n, k, dtype, block_m=32, block_n=32):
    """Build a tiled global -> shared -> scaled-MFMA -> global kernel."""

    assert m % block_m == 0
    assert n % block_n == 0
    assert k % 128 == 0

    @T.prim_func
    def main(
        A: T.Tensor((m, k), dtype),
        B: T.Tensor((k, n), dtype),
        SFA: T.Tensor((m, k // 32), T.uint8),
        SFB: T.Tensor((n, k // 32), T.uint8),
        C: T.Tensor((m, n), T.float32),
    ):
        with T.Kernel(n // block_n, m // block_m, threads=64) as (bx, by):
            A_shared = T.alloc_shared((block_m, k), dtype)
            B_shared = T.alloc_shared((k, block_n), dtype)
            SFA_shared = T.alloc_shared((block_m, k // 32), T.uint8)
            SFB_shared = T.alloc_shared((block_n, k // 32), T.uint8)
            C_local = T.alloc_fragment((block_m, block_n), T.float32)

            T.copy(A[by * block_m : (by + 1) * block_m, :], A_shared)
            T.copy(B[:, bx * block_n : (bx + 1) * block_n], B_shared)
            T.copy(SFA[by * block_m : (by + 1) * block_m, :], SFA_shared)
            T.copy(SFB[bx * block_n : (bx + 1) * block_n, :], SFB_shared)
            T.gemm_blockscaled(
                A_shared,
                B_shared,
                C_local,
                SFA_shared,
                SFB_shared,
                clear_accum=True,
                k_start=0,
                sf_a_granularity_k=32,
                sf_b_granularity_k=32,
                annotations={"sf_layout": "rowmajor"},
            )
            T.copy(C_local, C[by * block_m : (by + 1) * block_m, bx * block_n : (bx + 1) * block_n])

    return main


def _blockscaled_pipelined_kernel(m, n, k, dtype, block_m=32, block_n=32, block_k=128, num_stages=2):
    """Tiled K-loop with a symbolic k_start and multi-versioned scale buffers.

    Passing ``k=None`` makes K dynamic, which exercises packed FP4 vector
    copies whose base is not provably aligned in codegen.
    """

    K = T.dynamic("K") if k is None else k

    @T.prim_func
    def main(
        A: T.Tensor((m, K), dtype),
        B: T.Tensor((K, n), dtype),
        SFA: T.Tensor((m, K // 32), T.uint8),
        SFB: T.Tensor((n, K // 32), T.uint8),
        C: T.Tensor((m, n), T.float32),
    ):
        T.assume(K % block_k == 0)
        with T.Kernel(n // block_n, m // block_m, threads=64) as (bx, by):
            A_shared = T.alloc_shared((block_m, block_k), dtype)
            B_shared = T.alloc_shared((block_k, block_n), dtype)
            SFA_shared = T.alloc_shared((block_m, block_k // 32), T.uint8)
            SFB_shared = T.alloc_shared((block_n, block_k // 32), T.uint8)
            C_local = T.alloc_fragment((block_m, block_n), T.float32)

            T.clear(C_local)
            for ko in T.Pipelined(T.ceildiv(K, block_k), num_stages=num_stages):
                T.copy(A[by * block_m, ko * block_k], A_shared)
                T.copy(B[ko * block_k, bx * block_n], B_shared)
                T.copy(SFA[by * block_m, ko * (block_k // 32)], SFA_shared)
                T.copy(SFB[bx * block_n, ko * (block_k // 32)], SFB_shared)
                T.gemm_blockscaled(
                    A_shared,
                    B_shared,
                    C_local,
                    SFA_shared,
                    SFB_shared,
                    k_start=ko * block_k,
                    sf_a_granularity_k=32,
                    sf_b_granularity_k=32,
                    annotations={"sf_layout": "rowmajor"},
                )
            T.copy(C_local, C[by * block_m, bx * block_n])

    return main


def _fp4_decode_tensor(packed, rows, cols):
    import torch

    values = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=packed.device,
        dtype=torch.float32,
    )
    data = packed.contiguous().view(torch.uint8).reshape(rows, cols // 2)
    result = torch.empty((rows, cols), device=packed.device, dtype=torch.float32)
    result[:, 0::2] = values[(data & 0xF).to(torch.long)]
    result[:, 1::2] = values[(data >> 4).to(torch.long)]
    return result


def _make_runtime_inputs(dtype, m, n, k):
    import torch

    if dtype == "float4_e2m1fn":
        generator = torch.Generator(device="cuda").manual_seed(0)
        A = torch.randint(0, 256, (m, k // 2), device="cuda", dtype=torch.uint8, generator=generator)
        B = torch.randint(0, 256, (k, n // 2), device="cuda", dtype=torch.uint8, generator=generator)
        A_ref = _fp4_decode_tensor(A, m, k)
        B_ref = _fp4_decode_tensor(B, k, n)
    else:
        torch_dtype = {
            "float8_e4m3": torch.float8_e4m3fn,
            "float8_e5m2": torch.float8_e5m2,
        }[dtype]
        generator = torch.Generator(device="cuda").manual_seed(0)
        A = (torch.randint(-4, 5, (m, k), device="cuda", generator=generator, dtype=torch.int32).float() * 0.5).to(torch_dtype)
        B = (torch.randint(-4, 5, (k, n), device="cuda", generator=generator, dtype=torch.int32).float() * 0.5).to(torch_dtype)
        A_ref = A.float()
        B_ref = B.float()

    rows_a = torch.arange(m, device="cuda", dtype=torch.int32)[:, None]
    rows_b = torch.arange(n, device="cuda", dtype=torch.int32)[:, None]
    groups = torch.arange(k // 32, device="cuda", dtype=torch.int32)[None, :]
    SFA = (127 + ((rows_a + groups) % 3 - 1)).to(torch.uint8)
    SFB = (127 + ((2 * rows_b + groups) % 3 - 1)).to(torch.uint8)
    return A, B, SFA, SFB, A_ref, B_ref


def _blockscaled_reference(A, B, SFA, SFB):
    import torch

    scale_a = torch.exp2(SFA.float() - 127.0).repeat_interleave(32, dim=1)
    scale_b = torch.exp2(SFB.float() - 127.0).repeat_interleave(32, dim=1).T
    return (A * scale_a) @ (B * scale_b)


def _hip_source(func):
    if tvm.get_global_func("target.build.tilelang_hip_without_compile", allow_missing=True) is None:
        pytest.skip("TileLang HIP codegen is not enabled")
    target = {"kind": "hip", "mcpu": "gfx950"}
    with tvm.transform.PassContext(opt_level=3), tvm.target.Target(target):
        return tilelang.lower(func, target=target).kernel_source


def test_raw_scaled_mfma_protocol_codegen():
    source = _hip_source(_raw_scaled_mfma_kernel())
    assert "__builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4" in source


@pytest.mark.parametrize(("a_layout", "b_layout"), [("col", "row"), ("row", "col")])
def test_scaled_mfma_codegen_requires_both_row_major(a_layout, b_layout):
    with pytest.raises(Exception, match="only supports row major"):
        _hip_source(_raw_scaled_mfma_kernel(a_layout, b_layout))


@pytest.mark.parametrize("dtype", ["float8_e4m3", "float8_e5m2", "float4_e2m1fn"])
def test_blockscaled_gemm_generates_native_gfx950_builtin(dtype):
    source = _hip_source(_blockscaled_codegen_kernel(dtype))
    assert "__builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4" in source
    assert "0x01010101" not in source
    if dtype == "float4_e2m1fn":
        assert "fp4_e2_32_t" in source
        assert "tl_mfma_fp4_operand" in source
        assert "alignas(16) fp4_e2_2_t" in source
    else:
        assert "tl_mfma_fp8_operand" in source
        assert "(const int32x8*)" not in source


@pytest.mark.parametrize("dtype", ["float8_e4m3", "float8_e5m2", "float4_e2m1fn"])
def test_tiled_blockscaled_gemm_codegen(dtype):
    source = _hip_source(_blockscaled_runtime_kernel(64, 64, 256, dtype))
    assert "__builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4" in source
    assert source.count("__builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4") >= 8


@pytest.mark.parametrize("k", [512, None], ids=["static_k", "dynamic_k"])
@pytest.mark.parametrize("dtype", ["float8_e4m3", "float8_e5m2", "float4_e2m1fn"])
def test_pipelined_blockscaled_gemm_codegen(dtype, k):
    source = _hip_source(_blockscaled_pipelined_kernel(64, 64, k, dtype))
    assert "__builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4" in source


@tilelang.testing.requires_gfx950
@pytest.mark.parametrize("dtype", ["float8_e4m3", "float8_e5m2", "float4_e2m1fn"])
def test_blockscaled_gemm_runtime_correctness(dtype):
    import torch

    m, n, k = 64, 64, 256
    program = _blockscaled_runtime_kernel(m, n, k, dtype)
    kernel = tilelang.compile(program, target={"kind": "hip", "mcpu": "gfx950"})
    A, B, SFA, SFB, A_ref, B_ref = _make_runtime_inputs(dtype, m, n, k)
    C = torch.empty((m, n), device="cuda", dtype=torch.float32)
    kernel(A, B, SFA, SFB, C)
    torch.testing.assert_close(C, _blockscaled_reference(A_ref, B_ref, SFA, SFB), rtol=0, atol=1e-4)


@tilelang.testing.requires_gfx950
@pytest.mark.parametrize("k", [512, None], ids=["static_k", "dynamic_k"])
@pytest.mark.parametrize("dtype", ["float8_e4m3", "float8_e5m2", "float4_e2m1fn"])
def test_pipelined_blockscaled_gemm_runtime_correctness(dtype, k):
    import torch

    m, n, k_run = 64, 64, 512
    program = _blockscaled_pipelined_kernel(m, n, k, dtype)
    kernel = tilelang.compile(program, target={"kind": "hip", "mcpu": "gfx950"})
    A, B, SFA, SFB, A_ref, B_ref = _make_runtime_inputs(dtype, m, n, k_run)
    C = torch.empty((m, n), device="cuda", dtype=torch.float32)
    kernel(A, B, SFA, SFB, C)
    torch.testing.assert_close(C, _blockscaled_reference(A_ref, B_ref, SFA, SFB), rtol=0, atol=1e-4)


@pytest.mark.skipif(os.getenv("TILELANG_RUN_GFX950_BLOCKSCALED_BENCH") != "1", reason="opt-in gfx950 performance qualification")
@tilelang.testing.requires_gfx950
@pytest.mark.parametrize("dtype", ["float8_e4m3", "float8_e5m2", "float4_e2m1fn"])
def test_blockscaled_gemm_runtime_benchmark(dtype):
    import torch

    from tilelang.profiler import do_bench

    m, n, k = 1024, 1024, 1024
    program = _blockscaled_runtime_kernel(m, n, k, dtype, block_m=64, block_n=64)
    kernel = tilelang.compile(program, target={"kind": "hip", "mcpu": "gfx950"})
    A, B, SFA, SFB, _, _ = _make_runtime_inputs(dtype, m, n, k)
    C = torch.empty((m, n), device="cuda", dtype=torch.float32)
    latency_ms = do_bench(lambda: kernel(A, B, SFA, SFB, C), warmup=25, rep=100)
    tflops = 2 * m * n * k / (latency_ms * 1e-3) / 1e12
    print(f"gfx950 blockscaled dtype={dtype} latency_ms={latency_ms:.6f} tflops={tflops:.3f}")
    assert latency_ms > 0


def test_fp4_mfma_operand_zero_extends_128bit_payload():
    repo_root = Path(__file__).resolve().parents[3]
    header = (repo_root / "src/tl_templates/hip/hip_fp4.h").read_text()
    assert "int32x8 result = {0, 0, 0, 0, 0, 0, 0, 0};" in header
    assert "__builtin_memcpy(&result, src, 16);" in header


def test_fp8_mfma_operand_avoids_underaligned_dereference():
    repo_root = Path(__file__).resolve().parents[3]
    header = (repo_root / "src/tl_templates/hip/common.h").read_text()
    assert "TL_DEVICE int32x8 tl_mfma_fp8_operand(const void *src)" in header
    assert "__builtin_memcpy(&result, src, 32);" in header


if __name__ == "__main__":
    tilelang.testing.main()
