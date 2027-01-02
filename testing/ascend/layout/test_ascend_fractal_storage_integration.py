"""Fractal storage integrates with version expansion and numerical copy tails."""

import pytest
import tilelang
import tilelang.ascend.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.layout import make_ascend_l0c_layout
from tvm import tirx
from testing.ascend._ir import allocated_buffer, calls, nodes, statements


def _nz_fixpipe_kernel(split, dtype="float32", n=64, alias=False):
    rows = 16 if split == "m" else 32
    cols = n // 2 if split == "n" else n

    @T.prim_func
    def main(A: T.Tensor((32, 16), "bfloat16"), B: T.Tensor((n, 16), "bfloat16"), C: T.Tensor((32, n), dtype)):
        with T.MixedKernel(1, sids=1 if split == "single" else 2) as (_, sid):
            a = T.alloc_l1((32, 16), "bfloat16")
            b = T.alloc_l1((n, 16), "bfloat16")
            acc = T.alloc_l0c((32, n), "float32")
            if alias:
                storage = T.alloc_shared((2 * 48 * 80,), dtype)
                ub = T.view(storage, (2, 48, 80))
            else:
                ub = T.alloc_shared((2, 48, 80), dtype)
            T.annotate_layout({ub: make_ascend_l0c_layout(ub)})
            T.copy(A, a)
            T.copy(B, b)
            T.gemm(a, b, acc, transpose_B=True, clear_accum=True)
            if split == "single":
                T.copy(acc, ub[1, 16 : 16 + rows, 16 : 16 + cols])
            else:
                T.dual_copy(acc, ub[1, 16 : 16 + rows, 16 : 16 + cols])
            with T.SimtVF(threads=128):
                for i, j in T.Parallel(rows, cols):
                    C[i + (sid * rows if split == "m" else 0), j + (sid * cols if split == "n" else 0)] = ub[1, 16 + i, 16 + j]

    return main


@pytest.mark.parametrize("alias", [False, True])
def test_nz_fixpipe_layout_survives_full_lowering(alias):
    snapshots = {}

    @tvm.ir.instrument.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            if info.name == "tl.AscendLowerTileOp":
                snapshots[info.name] = mod

    with tvm.target.Target("ascend"), tvm.transform.PassContext(instruments=[Capture()]):
        tilelang.lower(_nz_fixpipe_kernel("m", alias=alias), target="ascend")
    (copy,) = calls(snapshots["tl.AscendLowerTileOp"], "tl.ascend_copy_matrix_cc_to_ub")
    assert int(copy.args[5]) == 48 * 16
    assert int(copy.args[7]) == 1
    assert int(copy.args[14]) == 0


def test_nz_fixpipe_does_not_apply_nd_tail_padding():
    with tvm.target.Target("ascend"), pytest.raises(ValueError, match="aligned to 16 elements"):
        tilelang.lower(_nz_fixpipe_kernel("single", n=9), target="ascend")


@tilelang.testing.requires_ascend
@pytest.mark.parametrize(
    "split,dtype,alias",
    [("single", "float32", False), ("m", "float32", False), ("n", "float32", False), ("single", "bfloat16", False), ("m", "float32", True)],
)
def test_nz_fixpipe_logical_reads_npu(split, dtype, alias):
    import torch

    # Exact small inputs make addressing errors distinguishable from rounding.
    generator = torch.Generator().manual_seed(42)
    a = torch.randint(-4, 5, (32, 16), generator=generator).to(torch.bfloat16)
    b = torch.randint(-4, 5, (64, 16), generator=generator).to(torch.bfloat16)
    with tvm.target.Target("ascend"):
        kernel = tilelang.compile(_nz_fixpipe_kernel(split, dtype, alias=alias), out_idx=-1, target="ascend")
    expected = (a.float() @ b.float().T).to(getattr(torch, dtype))
    for _ in range(2):
        actual = kernel(a.npu(), b.npu())
        torch.npu.synchronize()
        torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


def test_padded_alias_storage_sets_the_physical_version_pitch():
    @T.prim_func
    def main(A: T.Tensor((60, 15), "bfloat16")):
        with T.Kernel(1):
            storage = T.alloc_l1((225,), "uint16")
            tile = T.view(storage, (15, 15), dtype="bfloat16")
            l0 = T.alloc_l0a((15, 15), "bfloat16")
            T.annotate_buffer_versions({tile: (2, "iteration")})
            for i in T.Pipelined(4, num_stages=2):
                T.copy(A[i * 15 : (i + 1) * 15, :], tile)
                T.copy(tile, l0)

    snapshots = {}

    @tvm.ir.instrument.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            if info.name in {"tl.MaterializeMultiBuffer", "tl.FlattenBuffer"}:
                snapshots[info.name] = mod

    with tvm.transform.PassContext(instruments=[Capture()]):
        tilelang.lower(main, target="ascend")
    assert int(allocated_buffer(snapshots["tl.MaterializeMultiBuffer"], "storage").strides[0]) == 256
    flat = snapshots["tl.FlattenBuffer"]
    (allocation,) = [node.buffer for node in nodes(flat, tirx.AllocBuffer) if node.buffer.scope() == "shared.l1"]
    assert int(allocation.shape[0]) == 512
    pointers = [call for call in calls(flat, "tirx.tvm_access_ptr") if call.args[1].type_annotation.storage_scope == "shared.l1"]
    assert len(pointers) == 2
    tvm.ir.assert_structural_equal(pointers[0].args[2], pointers[1].args[2])


def test_dynamic_fixpipe_padding_survives_full_lowering():
    @T.prim_func
    def main(A: T.Tensor((16, 16), "bfloat16"), B: T.Tensor((16, 16), "bfloat16"), C: T.Tensor((16, 4), "float32"), n: T.int32):
        with T.Kernel(1):
            T.assume(n >= 0)
            T.assume(n <= 4)
            a = T.alloc_l1((16, 16), "bfloat16")
            b = T.alloc_l1((16, 16), "bfloat16")
            accum = T.alloc_l0c((16, 16), "float32")
            ub = T.alloc_shared((16, 16), "float32")
            T.copy(A, a)
            T.copy(B, b)
            T.gemm(a, b, accum, transpose_B=True, clear_accum=True)
            T.copy(accum[:, :n], ub[:, :n])
            T.copy(ub[:, :n], C[:, :n])

    snapshots = {}

    @tvm.ir.instrument.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            if info.name == "tl.AscendLowerTileOp":
                snapshots[info.name] = mod

    with tvm.transform.PassContext(instruments=[Capture()]):
        tilelang.lower(main, target="ascend")
    lowered = snapshots["tl.AscendLowerTileOp"]
    (copy,) = calls(lowered, "tl.ascend_copy_matrix_cc_to_ub")
    (parents,) = [ancestors for stmt, ancestors in statements(lowered) if isinstance(stmt, tirx.Evaluate) and stmt.value.same_as(copy)]
    guard = next(parent.condition for parent in reversed(parents) if isinstance(parent, tirx.IfThenElse))
    n = lowered["main"].params[-1]
    analyzer = tvm.arith.Analyzer()
    for value in range(5):
        substitute = {n: tirx.IntImm("int32", value)}
        assert int(analyzer.simplify(tirx.stmt_functor.substitute(copy.args[3], substitute))) == (8 if value else 0)
        assert bool(analyzer.simplify(tirx.stmt_functor.substitute(guard, substitute))) == (value > 0)


@pytest.mark.parametrize("use_alias", [False, True])
def test_full_logical_tile_padding_npu(use_alias):
    import torch

    @T.prim_func
    def main(A: T.Tensor((31, 128), "bfloat16"), B: T.Tensor((16, 64), "bfloat16"), C: T.Tensor((31, 16), "float32")):
        with T.Kernel(1):
            if use_alias:
                a_storage = T.alloc_l1((31 * 64,), "bfloat16")
                a_l1 = T.reshape(a_storage, (31, 64))
            else:
                a_l1 = T.alloc_l1((31, 64), "bfloat16")
            b_l1 = T.alloc_l1((16, 64), "bfloat16")
            a_l0 = T.alloc_l0a((31, 64), "bfloat16")
            b_l0 = T.alloc_l0b((16, 64), "bfloat16")
            if use_alias:
                c_storage = T.alloc_l0c((31, 16), "float32")
                accum = T.view(c_storage, (31, 16))
                T.annotate_layout({accum: make_ascend_l0c_layout(accum)})
            else:
                accum = T.alloc_l0c((31, 16), "float32")
            T.copy(A[:, 112:176], a_l1)
            T.copy(B, b_l1)
            T.copy(a_l1, a_l0)
            T.copy(b_l1, b_l0)
            T.gemm(a_l0, b_l0, accum, transpose_B=True, clear_accum=True)
            T.copy(accum, C)

    kernel = tilelang.compile(main, out_idx=-1)
    torch.manual_seed(42)
    a = torch.randn((31, 128), device="npu", dtype=torch.bfloat16)
    b = torch.randn((16, 64), device="npu", dtype=torch.bfloat16)
    actual = kernel(a, b)
    torch.npu.synchronize()
    torch.testing.assert_close(actual, a[:, 112:128].float() @ b[:, :16].float().T, atol=1e-3, rtol=1e-3)


def test_short_k_slice_does_not_consume_neighboring_gm_values_npu():
    import torch

    @T.prim_func
    def main(A: T.Tensor((16, 32), "bfloat16"), B: T.Tensor((16, 32), "bfloat16"), C: T.Tensor((16, 16), "float32")):
        with T.Kernel(1):
            a_storage = T.alloc_l1((16 * 15,), "uint16")
            a_l1 = T.view(a_storage, (16, 15), dtype="bfloat16")
            b_l1 = T.alloc_l1((16, 15), "bfloat16")
            a_l0 = T.alloc_l0a((16, 15), "bfloat16")
            b_l0 = T.alloc_l0b((16, 15), "bfloat16")
            accum = T.alloc_l0c((16, 16), "float32")
            T.copy(A[:, :15], a_l1)
            T.copy(B[:, :15], b_l1)
            T.copy(a_l1, a_l0)
            T.copy(b_l1, b_l0)
            T.gemm(a_l0, b_l0, accum, transpose_B=True, clear_accum=True)
            T.copy(accum, C)

    torch.manual_seed(42)
    a = torch.randn((16, 32), device="npu", dtype=torch.bfloat16)
    b = torch.randn_like(a)
    a[:, 15:] = 128
    b[:, 15:] = 256
    result = tilelang.compile(main, out_idx=-1)(a, b)
    torch.npu.synchronize()
    torch.testing.assert_close(result, a[:, :15].float() @ b[:, :15].float().T, atol=1e-3, rtol=1e-3)


def _chained_gemm_l0c_to_l1_kernel(dtype: str, unit_flag_ctrl: int = 0):
    @T.prim_func
    def main(
        A: T.Tensor((32, 64), dtype),
        B: T.Tensor((64, 64), dtype),
        D: T.Tensor((64, 64), dtype),
        Out: T.Tensor((32, 64), "float32"),
    ):
        with T.Kernel(1):
            a_l1 = T.alloc_l1((32, 64), dtype)
            b_l1 = T.alloc_l1((64, 64), dtype)
            d_l1 = T.alloc_l1((64, 64), dtype)
            mid_l1 = T.alloc_l1((32, 64), dtype)
            a_l0 = T.alloc_l0a((32, 64), dtype)
            b_l0 = T.alloc_l0b((64, 64), dtype)
            mid_l0 = T.alloc_l0a((32, 64), dtype)
            d_l0 = T.alloc_l0b((64, 64), dtype)
            acc1 = T.alloc_l0c((32, 64), "float32")
            acc2 = T.alloc_l0c((32, 64), "float32")

            T.copy(A, a_l1)
            T.copy(B, b_l1)
            T.copy(D, d_l1)
            T.copy(a_l1, a_l0)
            T.copy(b_l1, b_l0)
            T.gemm(a_l0, b_l0, acc1, transpose_B=True, clear_accum=True, unit_flag_ctrl=unit_flag_ctrl)
            T.copy(acc1, mid_l1, unit_flag_ctrl=unit_flag_ctrl)
            T.copy(mid_l1, mid_l0)
            T.copy(d_l1, d_l0)
            T.gemm(mid_l0, d_l0, acc2, transpose_B=True, clear_accum=True)
            T.copy(acc2, Out)

    return main


@pytest.mark.parametrize("dtype", ["bfloat16", "float16", "float32"])
def test_l0c_to_l1_chained_gemm_codegen(dtype):
    artifact = tilelang.lower(_chained_gemm_l0c_to_l1_kernel(dtype), target="ascend")
    src = artifact.kernel_source
    assert "asc_set_l0c_copy_nz_para(1, 0, 0);" in src
    assert "asc_copy_l0c2l1(" in src
    assert "PIPE_FIX, PIPE_MTE1" in src


def test_l0c_to_l1_chained_gemm_unit_flag_keeps_fix_to_mte1_sync():
    artifact = tilelang.lower(_chained_gemm_l0c_to_l1_kernel("bfloat16", unit_flag_ctrl=3), target="ascend")
    src = artifact.kernel_source
    assert "asc_copy_l0c2l1(" in src
    assert "asc_sync_notify(PIPE_FIX, PIPE_MTE1," in src
    assert "asc_sync_wait(PIPE_FIX, PIPE_MTE1," in src


@tilelang.testing.requires_ascend
@pytest.mark.parametrize(
    "dtype,unit_flag_ctrl",
    [("bfloat16", 0), ("bfloat16", 3), ("float16", 0), ("float32", 0)],
)
def test_l0c_to_l1_chained_gemm_npu(dtype, unit_flag_ctrl):
    import torch

    torch_dtype = getattr(torch, dtype)
    torch.manual_seed(42)
    a = (torch.randn((32, 64), device="npu", dtype=torch_dtype) * 0.25).contiguous()
    b = (torch.randn((64, 64), device="npu", dtype=torch_dtype) * 0.25).contiguous()
    d = (torch.randn((64, 64), device="npu", dtype=torch_dtype) * 0.25).contiguous()
    result = tilelang.compile(_chained_gemm_l0c_to_l1_kernel(dtype, unit_flag_ctrl=unit_flag_ctrl), out_idx=-1)(a, b, d)
    torch.npu.synchronize()
    mid_ref = (a.float() @ b.float().T).to(torch_dtype)
    expected = mid_ref.float() @ d.float().T
    tol = 1e-2 if dtype == "bfloat16" else 1e-3
    torch.testing.assert_close(result, expected, atol=tol, rtol=tol)
