"""Regression tests for ROCm T.gemm warp partitioning (GitHub issue #2645, H1 & B1).

`ComputeDefaultWarpPartition` in `src/rocm/op/gemm.cc` previously accepted
wavefront partitions without checking `M % (m_warp * 16) == 0` and
`N % (n_warp * 16) == 0`, while the MFMA and WMMA macro emitters floor-divided
`warp_row_tiles // micro_size_x` and `warp_col_tiles // micro_size_y` a second
time without divisibility checks. Depending on shape and policy, this either
silently left trailing 16-column bands of `C` unwritten (while mis-indexing `B`
for `warp_n > 0`), failed `LayoutInference` with non-injective M-axis fragment
stores, or tripped an internal `ICHECK(m_warp * n_warp == num_warps)`.
"""

import contextlib
import pytest
import torch

import tilelang
from tilelang import tvm
import tilelang.language as T
import tilelang.testing
from tilelang.language import GemmWarpPolicy
from tilelang.rocm.intrinsics import MatrixCoreIntrinEmitter, WMMAIntrinEmitter

_REJECT = "No valid warp partition for T.gemm"


def _matmul(M: int, N: int, K: int, threads: int, policy: GemmWarpPolicy):
    @T.prim_func
    def main(
        A: T.Tensor((M, K), "float16"),
        B: T.Tensor((K, N), "float16"),
        C: T.Tensor((M, N), "float32"),
    ):
        with T.Kernel(1, 1, threads=threads):
            A_shared = T.alloc_shared((M, K), "float16")
            B_shared = T.alloc_shared((K, N), "float16")
            C_frag = T.alloc_fragment((M, N), "float32")
            T.clear(C_frag)
            T.copy(A, A_shared)
            T.copy(B, B_shared)
            T.gemm(A_shared, B_shared, C_frag, policy=policy)
            T.copy(C_frag, C)

    return main


def _eval_expr(expr, env: dict[str, int]) -> int:
    if isinstance(expr, tvm.tirx.IntImm):
        return int(expr.value)
    if isinstance(expr, tvm.tirx.Var):
        return env[expr.name]
    if isinstance(expr, tvm.tirx.Cast):
        return _eval_expr(expr.value, env)
    if isinstance(expr, tvm.tirx.Add):
        return _eval_expr(expr.a, env) + _eval_expr(expr.b, env)
    if isinstance(expr, tvm.tirx.Sub):
        return _eval_expr(expr.a, env) - _eval_expr(expr.b, env)
    if isinstance(expr, tvm.tirx.Mul):
        return _eval_expr(expr.a, env) * _eval_expr(expr.b, env)
    if isinstance(expr, tvm.tirx.FloorDiv):
        return _eval_expr(expr.a, env) // _eval_expr(expr.b, env)
    if isinstance(expr, tvm.tirx.FloorMod):
        return _eval_expr(expr.a, env) % _eval_expr(expr.b, env)
    if isinstance(expr, tvm.tirx.Call):
        op_name = getattr(expr.op, "name", "")
        if op_name == "tirx.shift_left":
            return _eval_expr(expr.args[0], env) << _eval_expr(expr.args[1], env)
        if op_name == "tirx.shift_right":
            return _eval_expr(expr.args[0], env) >> _eval_expr(expr.args[1], env)
        if op_name == "tirx.bitwise_and":
            return _eval_expr(expr.args[0], env) & _eval_expr(expr.args[1], env)
        if op_name == "tirx.bitwise_or":
            return _eval_expr(expr.args[0], env) | _eval_expr(expr.args[1], env)
        if op_name == "tirx.bitwise_xor":
            return _eval_expr(expr.args[0], env) ^ _eval_expr(expr.args[1], env)
    raise NotImplementedError(f"Unsupported TIR index expression: {type(expr)} ({expr})")


def _collect_c_store_offsets(stmt, env: dict[str, int], written: set[int]) -> None:
    if isinstance(stmt, tvm.tirx.SeqStmt):
        local_env = dict(env)
        for s in stmt.seq:
            _collect_c_store_offsets(s, local_env, written)
    elif isinstance(stmt, tvm.tirx.Bind):
        with contextlib.suppress(NotImplementedError):
            env[stmt.var.name] = _eval_expr(stmt.value, env)
    elif isinstance(stmt, tvm.tirx.AttrStmt):
        attr_env = dict(env)
        if stmt.attr_key == "thread_extent" and hasattr(stmt.node, "var") and hasattr(stmt.node, "thread_tag"):
            attr_env[stmt.node.var.name] = attr_env[stmt.node.thread_tag]
        _collect_c_store_offsets(stmt.body, attr_env, written)
    elif isinstance(stmt, tvm.tirx.For):
        if stmt.thread_binding is not None:
            loop_env = dict(env)
            loop_env[stmt.loop_var.name] = loop_env[stmt.thread_binding.thread_tag]
            _collect_c_store_offsets(stmt.body, loop_env, written)
        else:
            start = _eval_expr(stmt.min, env)
            extent = _eval_expr(stmt.extent, env)
            var_name = stmt.loop_var.name
            for val in range(start, start + extent):
                loop_env = dict(env)
                loop_env[var_name] = val
                _collect_c_store_offsets(stmt.body, loop_env, written)
    elif isinstance(stmt, tvm.tirx.IfThenElse):
        cond = _eval_expr(stmt.condition, env)
        if cond:
            _collect_c_store_offsets(stmt.then_case, dict(env), written)
        elif stmt.else_case is not None:
            _collect_c_store_offsets(stmt.else_case, dict(env), written)
    elif isinstance(stmt, tvm.tirx.BufferStore):
        if stmt.buffer.name == "C" or stmt.buffer.data.name == "C":
            assert len(stmt.indices) == 1
            idx = stmt.indices[0]
            if isinstance(idx, tvm.tirx.Ramp):
                base = _eval_expr(idx.base, env)
                stride = _eval_expr(idx.stride, env)
                lanes = int(idx.lanes)
                for lane in range(lanes):
                    written.add(base + lane * stride)
            else:
                written.add(_eval_expr(idx, env))
    elif hasattr(stmt, "body") and stmt.body is not None:
        _collect_c_store_offsets(stmt.body, dict(env), written)


def _lowered_c_written_offsets(
    M: int,
    N: int,
    K: int,
    threads: int,
    policy: GemmWarpPolicy,
    mcpu: str,
) -> set[int]:
    target = {"kind": "hip", "mcpu": mcpu}
    artifact = tilelang.lower(_matmul(M, N, K, threads, policy), target=target, enable_device_compile=False)
    funcs = [fn for fn in artifact.device_mod.functions.values() if isinstance(fn, tvm.tirx.PrimFunc)]
    assert len(funcs) == 1
    body = funcs[0].body
    written: set[int] = set()
    for tid in range(threads):
        _collect_c_store_offsets(
            body,
            {
                "threadIdx.x": tid,
                "threadIdx.y": 0,
                "threadIdx.z": 0,
                "blockIdx.x": 0,
                "blockIdx.y": 0,
                "blockIdx.z": 0,
            },
            written,
        )
    return written


# ---------------------------------------------------------------------------
# Compile-only lowering coverage: CDNA MFMA (H1) and RDNA WMMA (B1)
# ---------------------------------------------------------------------------


@tilelang.testing.requires_rocm(support_required="compile-only")
@pytest.mark.parametrize(
    "mcpu,M,N,K,threads,policy",
    [
        # Issue #2645 H1 (CDNA wave64, 4 wavefronts): Square previously chose
        # (2, 2) and left columns 32..47 unwritten; must pick (4, 1) and cover C.
        ("gfx942", 128, 48, 64, 256, GemmWarpPolicy.Square),
        ("gfx950", 128, 48, 64, 256, GemmWarpPolicy.Square),
        # M-axis sibling: Square previously chose (2, 2) (warp_rows = 1) and
        # failed LayoutInference with a non-injective fragment store layout.
        ("gfx950", 48, 128, 64, 256, GemmWarpPolicy.Square),
        # FullRow / FullCol fallbacks that previously hit ICHECK(3 * 1 == 4).
        ("gfx950", 48, 64, 32, 256, GemmWarpPolicy.FullRow),
        ("gfx950", 64, 48, 32, 256, GemmWarpPolicy.FullCol),
        # Issue #2645 B1 (RDNA wave32, 4 wavefronts): Square previously chose
        # (2, 2) and left columns 32..47 unwritten; must pick (4, 1) and cover C.
        ("gfx1100", 64, 48, 16, 128, GemmWarpPolicy.Square),
        ("gfx1200", 64, 48, 16, 128, GemmWarpPolicy.Square),
        # RDNA M-axis and FullRow / FullCol fallbacks.
        ("gfx1100", 48, 64, 16, 128, GemmWarpPolicy.Square),
        ("gfx1100", 48, 64, 16, 128, GemmWarpPolicy.FullRow),
        ("gfx1200", 64, 48, 16, 128, GemmWarpPolicy.FullCol),
    ],
)
def test_covering_warp_partition_writes_full_c_tile(mcpu, M, N, K, threads, policy):
    written = _lowered_c_written_offsets(M, N, K, threads, policy, mcpu)
    assert written == set(range(M * N)), (
        f"{mcpu} {M}x{N} (threads={threads}, policy={policy.name}) wrote {len(written)}/{M * N} elements of C"
    )


@tilelang.testing.requires_rocm(support_required="compile-only")
@pytest.mark.parametrize(
    "mcpu,M,N,K,threads,policy",
    [
        # Uncoverable 4-wavefront tiles (max_warps = 2 * 3 = 6 >= 4, so the
        # tile-size cap passes, yet no (m, n) factor pair of 4 divides (2, 3)).
        # Previously N=48 cases silently emitted kernels writing only columns
        # 0..31, while M=48 cases crashed LayoutInference on non-injective stores.
        ("gfx942", 32, 48, 32, 256, GemmWarpPolicy.Square),
        ("gfx950", 32, 48, 32, 256, GemmWarpPolicy.Square),
        ("gfx950", 48, 32, 32, 256, GemmWarpPolicy.Square),
        ("gfx950", 32, 48, 32, 256, GemmWarpPolicy.FullRow),
        ("gfx950", 48, 32, 32, 256, GemmWarpPolicy.FullCol),
        # RDNA wave32 (threads=128 -> 4 wavefronts) equivalents.
        ("gfx1100", 32, 48, 16, 128, GemmWarpPolicy.Square),
        ("gfx1200", 48, 32, 16, 128, GemmWarpPolicy.Square),
        ("gfx1100", 32, 48, 16, 128, GemmWarpPolicy.FullRow),
        ("gfx1200", 48, 32, 16, 128, GemmWarpPolicy.FullCol),
    ],
)
def test_uncoverable_warp_partition_rejected(mcpu, M, N, K, threads, policy):
    target = {"kind": "hip", "mcpu": mcpu}
    with pytest.raises(ValueError, match=_REJECT):
        tilelang.lower(_matmul(M, N, K, threads, policy), target=target, enable_device_compile=False)


@tilelang.testing.requires_rocm(support_required="compile-only")
@pytest.mark.parametrize(
    "warp_row_tiles,warp_col_tiles,mfma_shape,a_dtype,accum_dtype",
    [
        (16, 24, None, "float16", "float32"),
        (24, 16, None, "float16", "float32"),
        (0, 16, None, "float16", "float32"),
        (48, 32, (32, 32, 32), "int8", "int32"),
        (32, 48, (32, 32, 32), "int8", "int32"),
    ],
)
def test_mfma_emitter_rejects_non_divisible_warp_tiles(warp_row_tiles, warp_col_tiles, mfma_shape, a_dtype, accum_dtype):
    target = tvm.target.Target({"kind": "hip", "mcpu": "gfx950"})
    with pytest.raises(AssertionError, match="positive multiple of micro_size_"):
        MatrixCoreIntrinEmitter(
            a_dtype=a_dtype,
            b_dtype=a_dtype,
            accum_dtype=accum_dtype,
            warp_row_tiles=warp_row_tiles,
            warp_col_tiles=warp_col_tiles,
            chunk=32,
            target=target,
            mfma_shape=mfma_shape,
        )


@tilelang.testing.requires_rocm(support_required="compile-only")
@pytest.mark.parametrize("mcpu", ["gfx1100", "gfx1200"])
@pytest.mark.parametrize("warp_row_tiles,warp_col_tiles", [(16, 24), (24, 16), (0, 16)])
def test_wmma_emitter_rejects_non_divisible_warp_tiles(mcpu, warp_row_tiles, warp_col_tiles):
    target = tvm.target.Target({"kind": "hip", "mcpu": mcpu})
    with pytest.raises(AssertionError, match="positive multiple of [MN]_DIM"):
        WMMAIntrinEmitter(
            a_dtype="float16",
            b_dtype="float16",
            accum_dtype="float32",
            warp_row_tiles=warp_row_tiles,
            warp_col_tiles=warp_col_tiles,
            chunk=16,
            target=target,
        )


# ---------------------------------------------------------------------------
# Hardware execution on CDNA (pre-fills C with a non-zero sentinel so any
# unwritten row/column band is caught deterministically)
# ---------------------------------------------------------------------------


@tilelang.testing.requires_cdna
@pytest.mark.parametrize(
    "M,N,K,threads,policy",
    [
        # Issue #2645 H1 reproducer: previously left C[:, 32:48] unwritten.
        (128, 48, 64, 256, GemmWarpPolicy.Square),
        # M-axis sibling: previously chose (2, 2) and failed LayoutInference;
        # now selects (1, 4) and computes the full 48x128 tile.
        (48, 128, 64, 256, GemmWarpPolicy.Square),
        # 3-wavefront N=48 exact covering partition.
        (16, 48, 32, 192, GemmWarpPolicy.Square),
        # FullRow / FullCol fallbacks that previously crashed ICHECK.
        (48, 64, 32, 256, GemmWarpPolicy.FullRow),
        (64, 48, 32, 256, GemmWarpPolicy.FullCol),
        # Divisible control: (2, 2) partition conserved.
        (64, 64, 32, 256, GemmWarpPolicy.Square),
    ],
)
def test_cdna_gemm_warp_partition_numeric(M, N, K, threads, policy):
    kernel = tilelang.compile(_matmul(M, N, K, threads, policy), target="hip")
    torch.manual_seed(0)
    A = torch.randint(1, 4, (M, K), dtype=torch.float16, device="cuda")
    B = torch.randint(1, 4, (K, N), dtype=torch.float16, device="cuda")
    C = torch.full((M, N), -777.0, dtype=torch.float32, device="cuda")
    kernel(A, B, C)
    torch.cuda.synchronize()
    ref = A.float() @ B.float()
    torch.testing.assert_close(C, ref, atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
    tilelang.testing.main()
