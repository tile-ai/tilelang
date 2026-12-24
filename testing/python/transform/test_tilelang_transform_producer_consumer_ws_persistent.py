"""Repro/regression tests for ProducerConsumerWS on persistent pipelines.

The ``ProducerConsumerWarpSpecialized`` pass historically failed on any
persistent kernel whose top-level structure interposes a ``ForNode`` between
the block body and the inner ``T.Pipelined`` K-loop.

Two idiomatic TileLang patterns trigger this:

1. **``T.Persistent`` primitive** (see ``examples/gemm/example_gemm_persistent.py``)::

       for by, bx in T.Persistent([...], sm_num, block_id):
           for ko in T.Pipelined(num_k, num_stages=...):
               ...

   ``T.Persistent`` expands to ``SeqStmt(Bind, ..., For(kSerial, ...))``
   with the inner ``T.Pipelined`` sitting under an ``IfThenElse`` inside
   the ``For``'s body.

2. **Hand-written ``T.serial`` tile scheduler** (the ``use_persistent_primitive=False``
   fallback in the same example)::

       for tile_id in T.serial(total_tiles):
           for ko in T.Pipelined(num_k, num_stages=...):
               ...
"""

import pytest
import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm as tvm
from tilelang.backend.target import determine_target


def persistent_matmul_primitive(
    M=512,
    N=512,
    K=256,
    block_M=64,
    block_N=64,
    block_K=32,
    num_stages=2,
    dtype="float16",
    accum_dtype="float32",
    threads=128,
    sm_num=4,
):

    @T.prim_func
    def main(
        A: T.Buffer((M, K), dtype),
        B: T.Buffer((K, N), dtype),
        C: T.Buffer((M, N), dtype),
    ):
        with T.Kernel(sm_num, threads=threads) as (block_id,):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), accum_dtype)

            for by, bx in T.Persistent(
                [T.ceildiv(M, block_M), T.ceildiv(N, block_N)],
                sm_num,
                block_id,
            ):
                T.clear(C_local)
                for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                    T.copy(A[by * block_M, ko * block_K], A_shared)
                    T.copy(B[ko * block_K, bx * block_N], B_shared)
                    T.gemm(A_shared, B_shared, C_local)
                T.copy(C_local, C[by * block_M, bx * block_N])

    return main


def persistent_matmul_serial(
    M=256,
    N=256,
    K=256,
    block_M=64,
    block_N=64,
    block_K=32,
    num_stages=2,
    dtype="float16",
    threads=128,
):
    num_tiles_m = (M + block_M - 1) // block_M
    num_tiles_n = (N + block_N - 1) // block_N
    total_tiles = num_tiles_m * num_tiles_n
    num_k = (K + block_K - 1) // block_K

    @T.prim_func
    def main(
        A: T.Buffer((M, K), dtype),
        B: T.Buffer((K, N), dtype),
        C: T.Buffer((M, N), dtype),
    ):
        with T.Kernel(1, threads=threads) as _:
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), "float32")

            for tile_id in T.serial(total_tiles):
                by = tile_id // num_tiles_n
                bx = tile_id % num_tiles_n
                T.clear(C_local)
                for ko in T.Pipelined(num_k, num_stages=num_stages):
                    T.copy(A[by * block_M, ko * block_K], A_shared)
                    T.copy(B[ko * block_K, bx * block_N], B_shared)
                    T.gemm(A_shared, B_shared, C_local)
                T.copy(C_local, C[by * block_M, bx * block_N])

    return main


def persistent_matmul_serial_dynamic_bound(
    M=256,
    N=256,
    K=256,
    block_M=64,
    block_N=64,
    block_K=32,
    num_stages=2,
    dtype="float16",
    threads=128,
):
    """``T.serial`` persistent GEMM whose outer bound is symbolic.

    Guards against the fix accidentally depending on ``IntImm`` extents.
    """
    num_k = (K + block_K - 1) // block_K
    num_tiles_m_expr = T.ceildiv(M, block_M)
    num_tiles_n_expr = T.ceildiv(N, block_N)

    @T.prim_func
    def main(
        A: T.Buffer((M, K), dtype),
        B: T.Buffer((K, N), dtype),
        C: T.Buffer((M, N), dtype),
    ):
        with T.Kernel(1, threads=threads) as _:
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), "float32")

            for tile_id in T.serial(num_tiles_m_expr * num_tiles_n_expr):
                by = tile_id // num_tiles_n_expr
                bx = tile_id % num_tiles_n_expr
                T.clear(C_local)
                for ko in T.Pipelined(num_k, num_stages=num_stages):
                    T.copy(A[by * block_M, ko * block_K], A_shared)
                    T.copy(B[ko * block_K, bx * block_N], B_shared)
                    T.gemm(A_shared, B_shared, C_local)
                T.copy(C_local, C[by * block_M, bx * block_N])

    return main


def persistent_matmul_misaligned_k(
    M,
    N,
    K,
    block_M,
    block_N,
    block_K,
    num_stages,
    sm_num,
    dtype="float16",
    threads=128,
):
    """``T.Persistent`` GEMM whose K-trip is *not* a multiple of ``2 * num_stages``.

    Regression for reoLantern's report on PR #2674: the block-scoped
    mbarrier phase persists across outer persistent iterations, but the
    original fix drove barrier parity purely from the inner ``k`` index,
    so any wave after the first produced wrong results (or launch
    failures) whenever ``trip % (2 * num_stages) != 0``.
    """

    @T.prim_func
    def main(
        A: T.Buffer((M, K), dtype),
        B: T.Buffer((K, N), dtype),
        C: T.Buffer((M, N), dtype),
    ):
        with T.Kernel(sm_num, threads=threads) as (block_id,):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), "float32")

            for bx, by in T.Persistent(
                [T.ceildiv(M, block_M), T.ceildiv(N, block_N)],
                sm_num,
                block_id,
            ):
                T.clear(C_local)
                for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                    T.copy(A[bx * block_M, k * block_K], A_shared)
                    T.copy(B[k * block_K, by * block_N], B_shared)
                    T.gemm(A_shared, B_shared, C_local)
                T.copy(C_local, C[bx * block_M, by * block_N])

    return main


def persistent_matmul_guarded_body(
    guard_kind: str,
    M=64,
    N=64,
    K=128,
    block_K=32,
    num_stages=2,
    dtype="float16",
    threads=128,
    num_tiles=2,
):
    """Two-tile persistent matmul whose inner K-loop is conditionally guarded.

    ``guard_kind == "lt"`` uses ``if k < 2`` (Lyscoria repro #1: the
    ``PhaseCounter`` must survive across outer iterations so tile 1
    does not desync from the block-scoped mbarrier phase).

    ``guard_kind == "eq"`` uses ``if k == 0 or k == 2`` (Lyscoria repro
    #2: shared-buffer versioning inside the guarded body uses a
    MultiVersionBuffer-supplied compound stage expression, and it must
    be rewritten to the same counter that drives barrier parity).
    """
    assert guard_kind in ("lt", "eq")

    @T.prim_func
    def main(
        A: T.Buffer((num_tiles, M, K), dtype),
        B: T.Buffer((num_tiles, K, N), dtype),
        C: T.Buffer((num_tiles, M, N), dtype),
    ):
        with T.Kernel(1, threads=threads) as (block_id,):
            A_shared = T.alloc_shared((M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, N), dtype)
            C_local = T.alloc_fragment((M, N), "float32")

            for tile, _ in T.Persistent([num_tiles, 1], 1, block_id):
                T.clear(C_local)
                for k in T.Pipelined(K // block_K, num_stages=num_stages):
                    if guard_kind == "lt":
                        if k < 2:
                            T.copy(A[tile, 0, k * block_K], A_shared)
                            T.copy(B[tile, k * block_K, 0], B_shared)
                            T.gemm(A_shared, B_shared, C_local)
                    else:
                        if k == 0 or k == 2:
                            T.copy(A[tile, 0, k * block_K], A_shared)
                            T.copy(B[tile, k * block_K, 0], B_shared)
                            T.gemm(A_shared, B_shared, C_local)
                T.copy(C_local, C[tile, 0, 0])

    return main


def shifted_mod_guard_matmul(
    persistent: bool,
    M=64,
    N=64,
    K=128,
    block_K=32,
    num_stages=2,
    dtype="float16",
    threads=128,
    num_tiles=2,
):
    """GEMM whose user guard contains a modulo matching ``num_stages``."""

    @T.prim_func
    def main(
        A: T.Buffer((num_tiles, M, K), dtype),
        B: T.Buffer((num_tiles, K, N), dtype),
        C: T.Buffer((num_tiles, M, N), dtype),
    ):
        with T.Kernel(1, threads=threads) as (block_id,):
            A_shared = T.alloc_shared((M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, N), dtype)
            C_local = T.alloc_fragment((M, N), "float32")

            if persistent:
                for tile, _ in T.Persistent([num_tiles, 1], 1, block_id):
                    T.clear(C_local)
                    for k in T.Pipelined(K // block_K, num_stages=num_stages):
                        if (k + 1) % num_stages == 0:
                            T.copy(A[tile, 0, k * block_K], A_shared)
                            T.copy(B[tile, k * block_K, 0], B_shared)
                            T.gemm(A_shared, B_shared, C_local)
                    T.copy(C_local, C[tile, 0, 0])
            else:
                for tile in T.serial(num_tiles):
                    T.clear(C_local)
                    for k in T.Pipelined(K // block_K, num_stages=num_stages):
                        if (k + 1) % num_stages == 0:
                            T.copy(A[tile, 0, k * block_K], A_shared)
                            T.copy(B[tile, k * block_K, 0], B_shared)
                            T.gemm(A_shared, B_shared, C_local)
                    T.copy(C_local, C[tile, 0, 0])

    return main


def persistent_matmul_variable_stages(
    M,
    N,
    K,
    block_M,
    block_N,
    block_K,
    num_stages,
    sm_num,
    dtype="float16",
    threads=128,
):
    """``T.Persistent`` GEMM parameterised by ``num_stages``.

    Used to stress the phase-counter machinery at ``num_stages == 1``
    (where ``PhaseCounter::StageExpr`` short-circuits to zero and only
    ``ParityExpr`` drives barrier phases) and at ``num_stages >= 3``
    (where the counter must survive multiple outer waves without
    aliasing the block-scoped mbarrier phase).
    """

    @T.prim_func
    def main(
        A: T.Buffer((M, K), dtype),
        B: T.Buffer((K, N), dtype),
        C: T.Buffer((M, N), dtype),
    ):
        with T.Kernel(sm_num, threads=threads) as (block_id,):
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_local = T.alloc_fragment((block_M, block_N), "float32")

            for by, bx in T.Persistent(
                [T.ceildiv(M, block_M), T.ceildiv(N, block_N)],
                sm_num,
                block_id,
            ):
                T.clear(C_local)
                for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                    T.copy(A[by * block_M, k * block_K], A_shared)
                    T.copy(B[k * block_K, bx * block_N], B_shared)
                    T.gemm(A_shared, B_shared, C_local)
                T.copy(C_local, C[by * block_M, bx * block_N])

    return main


def persistent_matmul_guarded_deep_pipeline(
    M=64,
    N=64,
    K=192,
    block_K=32,
    num_stages=3,
    dtype="float16",
    threads=128,
    num_tiles=3,
):
    """Persistent + guarded body + deep (num_stages=3) pipeline combined.

    Stresses that the counter-based stage clock stays synchronised with
    the block-scoped mbarrier when all three features overlap:
      * multiple outer waves (Lyscoria repro #1 territory),
      * MVB-emitted compound stage expressions (Lyscoria repro #2),
      * num_stages >= 3 with parity flipping every ``num_stages`` steps.
    """

    @T.prim_func
    def main(
        A: T.Buffer((num_tiles, M, K), dtype),
        B: T.Buffer((num_tiles, K, N), dtype),
        C: T.Buffer((num_tiles, M, N), dtype),
    ):
        with T.Kernel(1, threads=threads) as (block_id,):
            A_shared = T.alloc_shared((M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, N), dtype)
            C_local = T.alloc_fragment((M, N), "float32")

            for tile, _ in T.Persistent([num_tiles, 1], 1, block_id):
                T.clear(C_local)
                for k in T.Pipelined(K // block_K, num_stages=num_stages):
                    if k < 5:
                        T.copy(A[tile, 0, k * block_K], A_shared)
                        T.copy(B[tile, k * block_K, 0], B_shared)
                        T.gemm(A_shared, B_shared, C_local)
                T.copy(C_local, C[tile, 0, 0])

    return main


def _apply_ws_pass(func, config=None):
    func = func.with_attr("global_symbol", "main")
    mod = tvm.IRModule.from_expr(func)
    target = determine_target({"kind": "cuda", "arch": "sm_90"}, return_object=True)
    mod = tvm.tirx.transform.BindTarget(target)(mod)
    mod = tilelang.transform.MaterializeKernelLaunch()(mod)
    if config:
        with tvm.transform.PassContext(config=config):
            return tilelang.cuda.transform.ProducerConsumerWarpSpecialized()(mod)
    return tilelang.cuda.transform.ProducerConsumerWarpSpecialized()(mod)


@tilelang.testing.requires_cuda
def test_ws_pass_applies_under_t_persistent_primitive():
    """WS must descend through the ``For`` node synthesized by ``T.Persistent``."""
    func = persistent_matmul_primitive()
    mod = _apply_ws_pass(func)
    script = mod["main"].script()
    assert "tl_tiled_ws_applied" in script


@tilelang.testing.requires_cuda
def test_ws_pass_applies_under_persistent_serial():
    """Same coverage gap exercised via a hand-written ``T.serial`` scheduler."""
    func = persistent_matmul_serial()
    mod = _apply_ws_pass(func)
    script = mod["main"].script()
    assert "tl_tiled_ws_applied" in script


@tilelang.testing.requires_cuda
def test_ws_pass_applies_under_persistent_dynamic_bound():
    """The outer ``T.serial`` bound may be symbolic; the fix must not depend on IntImm."""
    func = persistent_matmul_serial_dynamic_bound()
    mod = _apply_ws_pass(func)
    script = mod["main"].script()
    assert "tl_tiled_ws_applied" in script


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_ws_end_to_end_t_persistent_matmul_correctness():
    import torch

    M, N, K = 256, 256, 256
    func = persistent_matmul_primitive(M, N, K, 64, 64, 32, num_stages=2, sm_num=4)
    kernel = tilelang.compile(func, target=determine_target(), out_idx=[2])
    A = torch.randn(M, K, dtype=torch.float16, device="cuda")
    B = torch.randn(K, N, dtype=torch.float16, device="cuda")
    C = kernel(A, B)
    ref = A.float() @ B.float()
    torch.testing.assert_close(C.float(), ref, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_ws_end_to_end_persistent_serial_matmul_correctness():
    import torch

    M, N, K = 256, 256, 256
    func = persistent_matmul_serial(M, N, K, 64, 64, 32, num_stages=2)
    kernel = tilelang.compile(func, target=determine_target(), out_idx=[2])
    A = torch.randn(M, K, dtype=torch.float16, device="cuda")
    B = torch.randn(K, N, dtype=torch.float16, device="cuda")
    C = kernel(A, B)
    ref = A.float() @ B.float()
    torch.testing.assert_close(C.float(), ref, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_ws_persistent_misaligned_k_matches_wsoff_reference():
    """Every wave must be correct even when ``trip % (2 * num_stages) != 0``.

    Comparing against the non-WS reference (rather than a math oracle)
    keeps the tolerance tight and pinpoints WS-specific regressions.
    """
    import torch

    # sm_num=2 with 4 tiles => 2 waves, so mbarrier phase must survive the
    # wave boundary.  trip=3 with num_stages=2 gives trip % 4 == 3, i.e.
    # a phase misalignment that would silently corrupt wave 2 under the
    # original fix.
    sm_num = 2
    M = N = 128
    block_M = block_N = 64
    block_K = 64
    K = 3 * block_K  # trip = 3, 2*num_stages = 4, trip % 4 == 3
    num_stages = 2

    func = persistent_matmul_misaligned_k(M, N, K, block_M, block_N, block_K, num_stages, sm_num=sm_num)

    # Sanity: WS must actually be applied to this func, otherwise the
    # comparison below degenerates into wsoff-vs-wsoff and would happily
    # pass even if the pass silently declined the candidate.
    ws_mod = _apply_ws_pass(func)
    assert "tl_tiled_ws_applied" in ws_mod["main"].script()

    ref_kernel = tilelang.compile(
        func,
        target=determine_target(),
        out_idx=[2],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )
    ws_kernel = tilelang.compile(
        func,
        target=determine_target(),
        out_idx=[2],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False},
    )
    torch.manual_seed(0)
    A = torch.randn(M, K, dtype=torch.float16, device="cuda") * 0.125
    B = torch.randn(K, N, dtype=torch.float16, device="cuda") * 0.125
    ref = ref_kernel(A, B).float()
    got = ws_kernel(A, B).float()
    torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_ws_persistent_guarded_lt_matches_wsoff_reference():
    """``if k < 2`` guard: ``PhaseCounter`` must persist across outer tiles."""
    import torch

    func = persistent_matmul_guarded_body("lt")
    # Reference: non-WS compilation of the same source func.
    ref_kernel = tilelang.compile(
        func,
        target=determine_target(),
        out_idx=[2],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )
    ws_kernel = tilelang.compile(
        func,
        target=determine_target(),
        out_idx=[2],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False},
    )
    torch.manual_seed(0)
    A = torch.randn(2, 64, 128, dtype=torch.float16, device="cuda") * 0.125
    B = torch.randn(2, 128, 64, dtype=torch.float16, device="cuda") * 0.125
    ref = ref_kernel(A, B).float()
    got = ws_kernel(A, B).float()
    torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_ws_persistent_guarded_eq_matches_wsoff_reference():
    """``if k == 0 or k == 2`` guard: MVB compound stage expression must
    be rewritten to the same counter as the barrier parity.
    """
    import torch

    func = persistent_matmul_guarded_body("eq")
    ref_kernel = tilelang.compile(
        func,
        target=determine_target(),
        out_idx=[2],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )
    ws_kernel = tilelang.compile(
        func,
        target=determine_target(),
        out_idx=[2],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False},
    )
    torch.manual_seed(0)
    A = torch.randn(2, 64, 128, dtype=torch.float16, device="cuda") * 0.125
    B = torch.randn(2, 128, 64, dtype=torch.float16, device="cuda") * 0.125
    ref = ref_kernel(A, B).float()
    got = ws_kernel(A, B).float()
    torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)


def _check_shifted_mod_guard(persistent):
    import torch

    func = shifted_mod_guard_matmul(persistent)
    ws_mod = _apply_ws_pass(func)
    assert "tl_tiled_ws_applied" in ws_mod["main"].script()

    ref_kernel = tilelang.compile(
        func,
        target=determine_target(),
        out_idx=[2],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )
    ws_kernel = tilelang.compile(
        func,
        target=determine_target(),
        out_idx=[2],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False},
    )
    torch.manual_seed(0)
    A = torch.randn(2, 64, 128, dtype=torch.float16, device="cuda") * 0.125
    B = torch.randn(2, 128, 64, dtype=torch.float16, device="cuda") * 0.125
    ref = ref_kernel(A, B).float()
    got = ws_kernel(A, B).float()
    torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)

    source = ws_kernel.get_kernel_source()
    assert "if ((producer_phase_cnt[0] % 2) == 0)" not in source
    assert "if ((consumer_phase_cnt[0] % 2) == 0)" not in source


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_ws_nonpersistent_shifted_mod_guard_matches_wsoff_reference():
    _check_shifted_mod_guard(persistent=False)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_ws_persistent_shifted_mod_guard_matches_wsoff_reference():
    _check_shifted_mod_guard(persistent=True)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_ws_persistent_num_stages_one():
    """``num_stages == 1`` exercises the ``StageExpr`` short-circuit branch.

    With a single pipeline stage the counter's ``StageExpr`` is a
    compile-time zero, so barrier parity is driven purely by
    ``ParityExpr`` (``floormod(Load, 2)``).  Verify that outer-wave
    correctness still holds under this degenerate pipeline depth.
    """
    import torch

    sm_num = 2
    M = N = 128
    block_M = block_N = 64
    block_K = 64
    K = 4 * block_K
    func = persistent_matmul_variable_stages(M, N, K, block_M, block_N, block_K, num_stages=1, sm_num=sm_num)
    kernel = tilelang.compile(func, target=determine_target(), out_idx=[2])
    torch.manual_seed(0)
    A = torch.randn(M, K, dtype=torch.float16, device="cuda") * 0.125
    B = torch.randn(K, N, dtype=torch.float16, device="cuda") * 0.125
    C = kernel(A, B)
    ref = A.float() @ B.float()
    torch.testing.assert_close(C.float(), ref, rtol=5e-2, atol=5e-2)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_ws_persistent_deep_pipeline_num_stages_three():
    """``num_stages == 3`` deep pipeline across multiple persistent waves.

    Deep pipelines flip parity every ``num_stages`` iterations rather
    than every iteration, so an off-by-one in ``ParityExpr`` or a
    counter reset across outer tiles would immediately corrupt wave 2.
    """
    import torch

    sm_num = 2
    M = N = 128
    block_M = block_N = 64
    block_K = 64
    # trip = 5, 2*num_stages = 6 => phase-misaligned across waves.
    K = 5 * block_K
    func = persistent_matmul_variable_stages(M, N, K, block_M, block_N, block_K, num_stages=3, sm_num=sm_num)
    kernel = tilelang.compile(func, target=determine_target(), out_idx=[2])
    torch.manual_seed(0)
    A = torch.randn(M, K, dtype=torch.float16, device="cuda") * 0.125
    B = torch.randn(K, N, dtype=torch.float16, device="cuda") * 0.125
    C = kernel(A, B)
    ref = A.float() @ B.float()
    torch.testing.assert_close(C.float(), ref, rtol=5e-2, atol=5e-2)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_ws_persistent_guarded_deep_pipeline_matches_wsoff_reference():
    """Triple-stress: persistent outer + guarded inner + deep pipeline.

    Compares the WS build against the non-WS fallback of the *same*
    source function so any counter/parity/version desynchronisation
    surfaces as a bit-level mismatch rather than a math-oracle
    tolerance breach.
    """
    import torch

    func = persistent_matmul_guarded_deep_pipeline()
    ref_kernel = tilelang.compile(
        func,
        target=determine_target(),
        out_idx=[2],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True},
    )
    ws_kernel = tilelang.compile(
        func,
        target=determine_target(),
        out_idx=[2],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False},
    )
    torch.manual_seed(0)
    A = torch.randn(3, 64, 192, dtype=torch.float16, device="cuda") * 0.125
    B = torch.randn(3, 192, 64, dtype=torch.float16, device="cuda") * 0.125
    ref = ref_kernel(A, B).float()
    got = ws_kernel(A, B).float()
    torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)


def pipelined_matmul_under_while(K=128, block_K=32, num_stages=2):
    """A ``T.Pipelined`` loop with TMA copies nested in a ``while`` (stream-K shape)."""

    @T.prim_func
    def main(
        A: T.Tensor((64, K), T.float16),
        B: T.Tensor((64, K), T.float16),
        C: T.Tensor((64, 64), T.float32),
        n: T.int32,
    ):
        with T.Kernel(1, threads=128) as _:
            A_s = T.alloc_shared((64, block_K), T.float16)
            B_s = T.alloc_shared((64, block_K), T.float16)
            C_l = T.alloc_fragment((64, 64), T.float32)
            it = T.alloc_var(T.int32)
            it = 0
            T.clear(C_l)
            while it < n:
                for k in T.Pipelined(K // block_K, num_stages=num_stages):
                    T.copy(A[0, k * block_K], A_s)
                    T.copy(B[0, k * block_K], B_s)
                    T.gemm(A_s, B_s, C_l, transpose_B=True)
                it = it + 1
            T.copy(C_l, C[0, 0])

    return main


@tilelang.testing.requires_cuda
def test_ws_pass_declines_pipelined_loop_under_while():
    """WS cannot rebuild a ``while`` yet: it must decline (and drop the pipeline
    annotation) instead of failing with "failed to replace pipeline loop"."""
    mod = _apply_ws_pass(pipelined_matmul_under_while())
    script = mod["main"].script()
    assert "tl_tiled_ws_applied" not in script
    assert "num_stages" not in script


@tilelang.testing.requires_cuda
def test_ws_declined_while_kernel_matches_reference():
    import torch

    kernel = tilelang.compile(pipelined_matmul_under_while(), target=determine_target(), out_idx=[2])
    torch.manual_seed(0)
    A = torch.randn(64, 128, dtype=torch.float16, device="cuda")
    B = torch.randn(64, 128, dtype=torch.float16, device="cuda")
    ref = A.float() @ B.float().T
    for n in (0, 1, 3):
        torch.testing.assert_close(kernel(A, B, n), ref * n, rtol=1e-2, atol=1e-2)


def prelude_before_outer_serial():
    """A fill that runs once before the outer loop, overridden by every
    iteration's own clear (issue #3663)."""

    @T.prim_func
    def main(
        A: T.Tensor((64, 128), T.float16),
        B: T.Tensor((64, 128), T.float16),
        C: T.Tensor((128, 64), T.float32),
    ):
        with T.Kernel(1, threads=128) as _:
            A_s = T.alloc_shared((64, 32), T.float16)
            B_s = T.alloc_shared((64, 32), T.float16)
            C_l = T.alloc_fragment((64, 64), T.float32)
            T.fill(C_l, 7)
            for p in T.serial(2):
                T.clear(C_l)
                for k in T.Pipelined(4, num_stages=2):
                    T.copy(A[0, k * 32], A_s)
                    T.copy(B[0, k * 32], B_s)
                    T.gemm(A_s, B_s, C_l, transpose_B=True)
                T.copy(C_l, C[p * 64, 0])

    return main


def prelude_before_nested_serial():
    """Each level's prelude must run once per iteration of its own loop: the
    accumulator is cleared per ``q`` and accumulates across ``p``."""

    @T.prim_func
    def main(
        A: T.Tensor((64, 128), T.float16),
        B: T.Tensor((64, 128), T.float16),
        C: T.Tensor((256, 64), T.float32),
    ):
        with T.Kernel(1, threads=128) as _:
            A_s = T.alloc_shared((64, 32), T.float16)
            B_s = T.alloc_shared((64, 32), T.float16)
            C_l = T.alloc_fragment((64, 64), T.float32)
            T.fill(C_l, 7)
            for q in T.serial(2):
                T.clear(C_l)
                for p in T.serial(2):
                    for k in T.Pipelined(4, num_stages=2):
                        T.copy(A[0, k * 32], A_s)
                        T.copy(B[0, k * 32], B_s)
                        T.gemm(A_s, B_s, C_l, transpose_B=True)
                    T.copy(C_l, C[(q * 2 + p) * 64, 0])

    return main


def prelude_before_guarded_pipeline():
    """A prelude in front of a condition must still run when the condition
    skips the pipelined loop.

    Register reallocation stays off: ptxas cannot allocate registers for a
    consumer statement after the condition once setmaxnreg runs inside it
    (#3664).
    """

    @T.prim_func
    def main(
        A: T.Tensor((64, 128), T.float16),
        B: T.Tensor((64, 128), T.float16),
        C: T.Tensor((64, 64), T.float32),
        n: T.int32,
    ):
        with T.Kernel(1, threads=128) as _:
            A_s = T.alloc_shared((64, 32), T.float16)
            B_s = T.alloc_shared((64, 32), T.float16)
            C_l = T.alloc_fragment((64, 64), T.float32)
            T.disable_warp_group_reg_alloc()
            T.fill(C_l, 7)
            if n > 0:
                for k in T.Pipelined(4, num_stages=2):
                    T.copy(A[0, k * 32], A_s)
                    T.copy(B[0, k * 32], B_s)
                    T.gemm(A_s, B_s, C_l, transpose_B=True)
            T.copy(C_l, C[0, 0])

    return main


def producer_prelude_before_outer_serial():
    """A producer-only local defined before the outer loop."""

    @T.prim_func
    def main(
        A: T.Tensor((64, 160), T.float16),
        B: T.Tensor((64, 160), T.float16),
        C: T.Tensor((128, 64), T.float32),
    ):
        with T.Kernel(1, threads=128) as _:
            A_s = T.alloc_shared((64, 32), T.float16)
            B_s = T.alloc_shared((64, 32), T.float16)
            C_l = T.alloc_fragment((64, 64), T.float32)
            k_off = T.alloc_local((1,), T.int32)
            k_off[0] = 1
            for p in T.serial(2):
                T.clear(C_l)
                for k in T.Pipelined(4, num_stages=2):
                    T.copy(A[0, (k + k_off[0]) * 32], A_s)
                    T.copy(B[0, (k + k_off[0]) * 32], B_s)
                    T.gemm(A_s, B_s, C_l, transpose_B=True)
                T.copy(C_l, C[p * 64, 0])

    return main


def producer_prelude_only_before_outer_serial():
    """Only the producer has a prelude, and it sits before the outer loop.

    Nothing is extracted into a branch, so the rebuilt WS body is the only
    thing that can point the pipelined copy at the cloned local. The
    accumulator is never cleared here: this shape is for the transform's
    output, not for numerics.
    """

    @T.prim_func
    def main(
        A: T.Tensor((64, 160), T.float16),
        B: T.Tensor((64, 160), T.float16),
        C: T.Tensor((128, 64), T.float32),
    ):
        with T.Kernel(1, threads=128) as _:
            A_s = T.alloc_shared((64, 32), T.float16)
            B_s = T.alloc_shared((64, 32), T.float16)
            C_l = T.alloc_fragment((64, 64), T.float32)
            k_off = T.alloc_local((1,), T.int32)
            k_off[0] = 1
            for p in T.serial(2):
                for k in T.Pipelined(4, num_stages=2):
                    T.copy(A[0, (k + k_off[0]) * 32], A_s)
                    T.copy(B[0, (k + k_off[0]) * 32], B_s)
                    T.gemm(A_s, B_s, C_l, transpose_B=True)
                T.copy(C_l, C[p * 64, 0])

    return main


def producer_prelude_bind_before_outer_serial():
    """A ``T.bind`` that must stay in the shared prelude reads a block local.

    The pipeline loop sits under another loop, so the bind cannot be moved into
    a branch and stays where it is, reading the original ``k_off``. The producer
    partition uses that same local in its copy index, which is exactly the case
    where cloning it for the producer would leave the clone uninitialized.
    """

    @T.prim_func
    def main(
        A: T.Tensor((64, 160), T.float16),
        B: T.Tensor((64, 160), T.float16),
        C: T.Tensor((128, 64), T.float32),
    ):
        with T.Kernel(1, threads=128) as _:
            A_s = T.alloc_shared((64, 32), T.float16)
            B_s = T.alloc_shared((64, 32), T.float16)
            C_l = T.alloc_fragment((64, 64), T.float32)
            k_off = T.alloc_local((1,), T.int32)
            k_off[0] = 1
            shift = T.bind(k_off[0])
            for p in T.serial(2):
                T.clear(C_l)
                for k in T.Pipelined(4, num_stages=2):
                    T.copy(A[0, (k + k_off[0]) * 32], A_s)
                    T.copy(B[0, (k + shift) * 32], B_s)
                    T.gemm(A_s, B_s, C_l, transpose_B=True)
                T.copy(C_l, C[p * 64, 0])

    return main


def _compile_ws(func):
    assert "tl_tiled_ws_applied" in _apply_ws_pass(func)["main"].script()
    return tilelang.compile(
        func,
        target=determine_target(),
        out_idx=[2],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False},
    )


def _prelude_inputs(K=128):
    import torch

    torch.manual_seed(0)
    A = torch.randn(64, K, dtype=torch.float16, device="cuda")
    B = torch.randn(64, K, dtype=torch.float16, device="cuda")
    return A, B, A.float() @ B.float().T


@tilelang.testing.requires_cuda
def test_ws_prelude_only_before_outer_loop_uses_the_cloned_local():
    """The guarded prelude writes the cloned local, so the loop must read it."""
    script = _apply_ws_pass(producer_prelude_only_before_outer_serial())["main"].script()
    assert "tl_tiled_ws_applied" in script
    assert "k_off_producer_ws[0] = 1" in script, "guarded prelude does not initialize the clone"
    assert "k_off_producer_ws[0]) * 32" in script, "pipelined copy reads the original local"
    assert "k_off[0]) * 32" not in script


@tilelang.testing.requires_cuda
def test_ws_shared_prelude_bind_keeps_the_original_local():
    """The bind stays in the shared prelude, so its local must not be cloned."""
    script = _apply_ws_pass(producer_prelude_bind_before_outer_serial())["main"].script()
    assert "tl_tiled_ws_applied" in script
    assert "shift: T.int32 = k_off[0]" in script
    assert "k_off_producer_ws" not in script, "producer clone would never be initialized"


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_ws_shared_prelude_bind_runs():
    import torch

    kernel = _compile_ws(producer_prelude_bind_before_outer_serial())
    torch.manual_seed(0)
    A = torch.randn(64, 160, dtype=torch.float16, device="cuda")
    B = torch.randn(64, 160, dtype=torch.float16, device="cuda")
    # ``k_off`` is 1, so the copies read K tiles 1..4 instead of 0..3.
    ref = sum(A[:, (k + 1) * 32 : (k + 2) * 32].float() @ B[:, (k + 1) * 32 : (k + 2) * 32].float().T for k in range(4))
    torch.testing.assert_close(kernel(A, B), ref.repeat(2, 1), rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_cuda
def test_ws_pass_keeps_prelude_outside_outer_loop():
    script = _apply_ws_pass(prelude_before_outer_serial())["main"].script()
    assert "tl_tiled_ws_applied" in script
    fill = script.index("T.fill(T.region(C_l[0, 0], 2, 64, 64), 7)")
    assert fill < script.index("for p in range(2)")


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_ws_prelude_before_outer_loop_runs_once():
    import torch

    kernel = _compile_ws(prelude_before_outer_serial())
    A, B, ref = _prelude_inputs()
    torch_ref = ref.repeat(2, 1)
    torch.testing.assert_close(kernel(A, B), torch_ref, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_ws_prelude_of_each_nested_loop_level():
    import torch

    kernel = _compile_ws(prelude_before_nested_serial())
    A, B, ref = _prelude_inputs()
    torch_ref = torch.cat([ref, 2 * ref, ref, 2 * ref])
    torch.testing.assert_close(kernel(A, B), torch_ref, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_ws_prelude_before_condition_runs_when_loop_is_skipped():
    import torch

    kernel = _compile_ws(prelude_before_guarded_pipeline())
    A, B, ref = _prelude_inputs()
    for n in (0, 1):
        torch.testing.assert_close(kernel(A, B, n), ref * n + 7, rtol=1e-2, atol=1e-2)


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
def test_ws_producer_prelude_before_outer_loop():
    import torch

    kernel = _compile_ws(producer_prelude_before_outer_serial())
    A, B, _ = _prelude_inputs(K=160)
    ref = A[:, 32:].float() @ B[:, 32:].float().T
    torch.testing.assert_close(kernel(A, B), ref.repeat(2, 1), rtol=1e-2, atol=1e-2)


_PIPELINE_ANNO_KEYS = {
    "num_stages",
    "tl_pipeline_order",
    "tl_pipeline_stage",
    "software_pipeline_order",
    "software_pipeline_stage",
}


def _make_splitk_sync_grid_kernel(
    *,
    persistent: bool = True,
    num_ctas: int = 2,
    waves: int = 2,
    M: int = 64,
    N: int = 64,
    split_k: int = 64,
    block_K: int = 32,
    num_stages: int = 2,
    threads: int = 128,
):
    """Split-K GEMM with a post-loop ``T.sync_grid()`` and CTA-0 combine (#5412)."""
    num_splits = num_ctas * waves if persistent else num_ctas
    K = num_splits * split_k

    @T.prim_func
    def main(
        A: T.Tensor((M, K), T.float16),
        B: T.Tensor((N, K), T.float16),
        Partial: T.Tensor((num_splits, M, N), T.float32),
        Out: T.Tensor((M, N), T.float32),
    ):
        with T.Kernel(num_ctas, threads=threads) as (block_id,):
            A_s = T.alloc_shared((M, block_K), T.float16)
            B_s = T.alloc_shared((N, block_K), T.float16)
            C_l = T.alloc_fragment((M, N), T.float32)

            if persistent:
                for w in T.serial(waves):
                    sid = block_id + w * num_ctas
                    if sid < num_splits:
                        T.clear(C_l)
                        for k in T.Pipelined(split_k // block_K, num_stages=num_stages):
                            k_off = sid * split_k + k * block_K
                            T.copy(A[0, k_off], A_s)
                            T.copy(B[0, k_off], B_s)
                            T.gemm(A_s, B_s, C_l, transpose_B=True)
                        T.copy(C_l, Partial[sid, 0, 0])
            else:
                T.clear(C_l)
                for k in T.Pipelined(split_k // block_K, num_stages=num_stages):
                    k_off = block_id * split_k + k * block_K
                    T.copy(A[0, k_off], A_s)
                    T.copy(B[0, k_off], B_s)
                    T.gemm(A_s, B_s, C_l, transpose_B=True)
                T.copy(C_l, Partial[block_id, 0, 0])

            T.sync_grid()

            if block_id == 0:
                T.clear(C_l)
                for s in T.serial(num_splits):
                    for i, j in T.Parallel(M, N):
                        C_l[i, j] += Partial[s, i, j]
                T.copy(C_l, Out[0, 0])

    return main


def _analyze_ws_ir(prim_func):
    """Walk ``prim_func`` to record WS partition scope (none/producer/consumer) for ops."""
    tir = tvm.tirx
    events = []
    thread_var = None
    thread_extent = None
    pipeline_annos = set()

    def _walk(stmt, partition: str):
        nonlocal thread_var, thread_extent
        if stmt is None:
            return
        if isinstance(stmt, tir.AttrStmt):
            if stmt.attr_key == "thread_extent" and stmt.node.thread_tag == "threadIdx.x":
                thread_var = stmt.node.var
                thread_extent = int(stmt.value)
            _walk(stmt.body, partition)
        elif isinstance(stmt, tir.SBlockRealize):
            _walk(stmt.block, partition)
        elif isinstance(stmt, tir.SBlock):
            _walk(stmt.init, partition)
            _walk(stmt.body, partition)
        elif isinstance(stmt, tir.SeqStmt):
            for s in stmt.seq:
                _walk(s, partition)
        elif isinstance(stmt, tir.For):
            pipeline_annos.update(k for k in _PIPELINE_ANNO_KEYS if k in stmt.annotations)
            _walk(stmt.body, partition)
        elif isinstance(stmt, tir.While):
            _walk(stmt.body, partition)
        elif isinstance(stmt, tir.IfThenElse):
            then_part = else_part = partition
            if partition == "none" and thread_var is not None:
                c = stmt.condition
                if (isinstance(c, tir.GE) and c.a.same_as(thread_var)) or (isinstance(c, tir.LE) and c.b.same_as(thread_var)):
                    then_part, else_part = "consumer", "producer"
                elif (isinstance(c, tir.LT) and c.a.same_as(thread_var)) or (isinstance(c, tir.GT) and c.b.same_as(thread_var)):
                    then_part, else_part = "producer", "consumer"
            _walk(stmt.then_case, then_part)
            _walk(stmt.else_case, else_part)
        elif isinstance(stmt, tir.Bind):
            events.append(("bind", stmt.var.name, partition))
        elif isinstance(stmt, tir.BufferStore):
            events.append(("store", stmt.buffer.name, partition))
        elif isinstance(stmt, tir.Evaluate):
            val = stmt.value
            if isinstance(val, tir.Call) and hasattr(val.op, "name"):
                name = val.op.name
                if name == "tl.sync_grid":
                    events.append(("sync_grid", "", partition))
                elif name == "tirx.tvm_storage_sync" and len(val.args) == 1:
                    if isinstance(val.args[0], tir.StringImm) and val.args[0].value in ("shared", "shared.dyn"):
                        events.append(("sync_shared", "", partition))
                elif name == "tl.tileop.copy" and len(val.args) >= 2:
                    dst = val.args[1]
                    if isinstance(dst, tir.Call) and dst.op.name == "tl.region" and len(dst.args) >= 1:
                        events.append(("copy_dst", dst.args[0].buffer.name, partition))

    _walk(prim_func.body, "none")
    return {
        "ws_applied": bool(prim_func.attrs.get("tl_tiled_ws_applied", 0)),
        "thread_extent": thread_extent,
        "pipeline_annos": pipeline_annos,
        "events": events,
    }


def _assert_cuda_sync_grid_unguarded_with_ws(src: str):
    """Assert WS survived CUDA codegen and ``this_grid().sync()`` sits at kernel top level."""
    import re

    clean = re.sub(r"/\*.*?\*/|//[^\n]*", "", src, flags=re.S)
    assert "tl::tma_load(" in clean, f"Expected TMA/WS lowering in CUDA source:\n{src}"
    norm = re.sub(r"\(\s*(?:unsigned\s+)?int(?:32_t)?\s*\)", "", clean)
    assert re.search(r"(?:\(*\s*threadIdx\.x\s*\)*\s*<\s*\d+|\d+\s*<=\s*\(*\s*threadIdx\.x\s*\)*)", norm), (
        f"Expected WS partition predicate in CUDA source:\n{src}"
    )

    needle = "cooperative_groups::this_grid().sync();"
    depth, kernel_depth, wait_brace, sync_found, i, n = 0, None, False, 0, 0, len(clean)
    while i < n:
        if clean.startswith("__global__", i) and (i == 0 or not (clean[i - 1].isalnum() or clean[i - 1] == "_")):
            end_kw = i + 10
            if end_kw == n or not (clean[end_kw].isalnum() or clean[end_kw] == "_"):
                wait_brace = True
                i = end_kw
                continue
        if clean.startswith(needle, i):
            sync_found += 1
            assert kernel_depth is not None and depth == kernel_depth, (
                f"sync_grid() not at kernel top-level scope (depth={depth}, kernel_depth={kernel_depth}):\n{src}"
            )
            prev = clean[:i].rstrip()
            assert prev and prev[-1] in ";{}", f"sync_grid() has a braceless control-flow prefix:\n{src}"
            i += len(needle)
            continue
        if clean[i] == "{":
            depth += 1
            if wait_brace:
                kernel_depth, wait_brace = depth, False
        elif clean[i] == "}":
            if kernel_depth is not None and depth == kernel_depth:
                kernel_depth = None
            depth -= 1
        i += 1
    assert sync_found == 1, f"Expected 1 sync_grid(), found {sync_found} in:\n{src}"


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("persistent", [True, False])
def test_ws_keeps_postloop_sync_grid_unguarded(persistent):
    """Post-loop ``T.sync_grid()`` stays unguarded in persistent and non-persistent WS."""
    info = _analyze_ws_ir(_apply_ws_pass(_make_splitk_sync_grid_kernel(persistent=persistent))["main"])
    assert info["ws_applied"]
    assert info["thread_extent"] == 256
    assert not info["pipeline_annos"]

    events = info["events"]
    sync_indices = [i for i, e in enumerate(events) if e[0] == "sync_grid"]
    assert len(sync_indices) == 1, events
    sync_idx = sync_indices[0]
    assert events[sync_idx][2] == "none", events

    partial_stores = [i for i, e in enumerate(events) if e[0] in ("copy_dst", "store") and e[1] == "Partial"]
    out_stores = [i for i, e in enumerate(events) if e[0] in ("copy_dst", "store") and e[1] == "Out"]
    assert partial_stores and all(i < sync_idx and events[i][2] == "consumer" for i in partial_stores), events
    assert out_stores and all(i > sync_idx and events[i][2] == "consumer" for i in out_stores), events


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("barrier", ["sync_threads", "sync_grid"])
def test_ws_preserves_preloop_barrier_ordering(barrier):
    """Standalone pre-loop barriers preserve WS without moving earlier snapshots past them."""

    @T.prim_func
    def main(
        A: T.Tensor((64, 128), T.float16),
        B: T.Tensor((64, 128), T.float16),
        Out: T.Tensor((64, 64), T.float32),
    ):
        with T.Kernel(1, threads=128) as _:
            A_s = T.alloc_shared((64, 32), T.float16)
            B_s = T.alloc_shared((64, 32), T.float16)
            shared_flag = T.alloc_shared((1,), T.int32)
            C_l = T.alloc_fragment((64, 64), T.float32)

            shared_flag[0] = 0
            if barrier == "sync_grid":
                T.sync_grid()
            else:
                T.sync_threads()
            snap = T.bind(shared_flag[0])
            if barrier == "sync_grid":
                T.sync_grid()
            else:
                T.sync_threads()
            if T.get_thread_binding() == 0:
                shared_flag[0] = 1
            if barrier == "sync_grid":
                T.sync_grid()
            else:
                T.sync_threads()

            T.clear(C_l)
            for k in T.Pipelined(4, num_stages=2):
                T.copy(A[0, k * 32], A_s)
                T.copy(B[0, k * 32], B_s)
                T.gemm(A_s, B_s, C_l, transpose_B=True)
                for i, j in T.Parallel(64, 64):
                    C_l[i, j] += T.cast(snap, T.float32)
            T.copy(C_l, Out[0, 0])

    info = _analyze_ws_ir(_apply_ws_pass(main)["main"])
    assert info["ws_applied"]
    assert info["thread_extent"] == 256
    events = info["events"]
    kind = "sync_grid" if barrier == "sync_grid" else "sync_shared"
    snap_idx = events.index(("bind", "snap", "none"))
    barrier_indices = [i for i, e in enumerate(events) if e == (kind, "", "none")]
    assert len(barrier_indices) == 3, events
    assert barrier_indices[0] < snap_idx < barrier_indices[1], events


def _make_unsafe_collective_case(case: str):
    if case in ("syncthreads_count", "syncthreads_and", "syncthreads_or", "named_bar_2arg", "named_bar_zero"):

        @T.prim_func
        def main(
            A: T.Tensor((64, 128), T.float16),
            B: T.Tensor((64, 128), T.float16),
            Out: T.Tensor((64, 64), T.float32),
            out_i32: T.Tensor((1,), T.int32),
        ):
            with T.Kernel(1, threads=128) as _:
                A_s = T.alloc_shared((64, 32), T.float16)
                B_s = T.alloc_shared((64, 32), T.float16)
                C_l = T.alloc_fragment((64, 64), T.float32)
                T.clear(C_l)
                for k in T.Pipelined(4, num_stages=2):
                    T.copy(A[0, k * 32], A_s)
                    T.copy(B[0, k * 32], B_s)
                    T.gemm(A_s, B_s, C_l, transpose_B=True)
                T.copy(C_l, Out[0, 0])
                if case == "syncthreads_count":
                    out_i32[0] = T.syncthreads_count(1)
                if case == "syncthreads_and":
                    out_i32[0] = T.syncthreads_and(1)
                if case == "syncthreads_or":
                    out_i32[0] = T.syncthreads_or(1)
                if case == "named_bar_2arg":
                    T.sync_threads(1)
                if case == "named_bar_zero":
                    T.sync_threads(1, 0)

        return main

    @T.prim_func
    def main(
        A: T.Tensor((64, 128), T.float16),
        B: T.Tensor((64, 128), T.float16),
        Partial: T.Tensor((2, 64, 64), T.float32),
        Out: T.Tensor((64, 64), T.float32),
        param: T.int32,
    ):
        with T.Kernel(2, threads=128) as (block_id,):
            A_s = T.alloc_shared((64, 32), T.float16)
            B_s = T.alloc_shared((64, 32), T.float16)
            C_l = T.alloc_fragment((64, 64), T.float32)

            if case == "nested_postloop_sync_grid":
                T.clear(C_l)
                for k in T.Pipelined(4, num_stages=2, order=[0, 1, 2], stage=[0, 0, 1]):
                    T.copy(A[0, k * 32], A_s)
                    T.copy(B[0, k * 32], B_s)
                    T.gemm(A_s, B_s, C_l, transpose_B=True)
                if param > 0:
                    T.copy(C_l, Partial[block_id, 0, 0])
                    T.sync_grid()
                    if block_id == 0:
                        for i, j in T.Parallel(64, 64):
                            Out[i, j] = Partial[0, i, j] + Partial[1, i, j]
            if case == "compound_preloop_sync_grid":
                if param > 0:
                    T.clear(C_l)
                    T.sync_grid()
                T.clear(C_l)
                for k in T.Pipelined(4, num_stages=2):
                    T.copy(A[0, k * 32], A_s)
                    T.copy(B[0, k * 32], B_s)
                    T.gemm(A_s, B_s, C_l, transpose_B=True)
                T.copy(C_l, Out[0, 0])
            if case == "preloop_thread_bind_before_barrier":
                snap = T.bind(T.cast(A[0, T.get_thread_binding()], T.float32))
                T.sync_threads()
                T.clear(C_l)
                for k in T.Pipelined(4, num_stages=2):
                    T.copy(A[0, k * 32], A_s)
                    T.copy(B[0, k * 32], B_s)
                    T.gemm(A_s, B_s, C_l, transpose_B=True)
                    for i, j in T.Parallel(64, 64):
                        C_l[i, j] += snap
                T.copy(C_l, Out[0, 0])
            if case == "in_loop_sync_grid":
                T.clear(C_l)
                for k in T.Pipelined(4, num_stages=2):
                    T.copy(A[0, k * 32], A_s)
                    T.copy(B[0, k * 32], B_s)
                    T.gemm(A_s, B_s, C_l, transpose_B=True)
                    T.sync_grid()
                T.copy(C_l, Out[0, 0])
            if case == "preloop_continue":
                for w in T.serial(2):
                    if w == param:
                        T.clear(C_l)
                        continue
                    T.clear(C_l)
                    for k in T.Pipelined(4, num_stages=2):
                        T.copy(A[0, k * 32], A_s)
                        T.copy(B[0, k * 32], B_s)
                        T.gemm(A_s, B_s, C_l, transpose_B=True)
                    T.sync_grid()
                T.copy(C_l, Out[0, 0])
            if case == "postloop_continue":
                for w in T.serial(2):
                    T.clear(C_l)
                    for k in T.Pipelined(4, num_stages=2):
                        T.copy(A[0, k * 32], A_s)
                        T.copy(B[0, k * 32], B_s)
                        T.gemm(A_s, B_s, C_l, transpose_B=True)
                    if w == param:
                        continue
                    T.sync_grid()
                T.copy(C_l, Out[0, 0])
            if case == "crossing_bind":
                T.clear(C_l)
                for k in T.Pipelined(4, num_stages=2):
                    T.copy(A[0, k * 32], A_s)
                    T.copy(B[0, k * 32], B_s)
                    T.gemm(A_s, B_s, C_l, transpose_B=True)
                T.copy(C_l, Partial[block_id, 0, 0])
                saved = T.bind(C_l[0, 0])
                T.sync_grid()
                if block_id == 0:
                    for i, j in T.Parallel(64, 64):
                        Out[i, j] = Partial[0, i, j] + Partial[1, i, j] + saved

    return main


@tilelang.testing.requires_cuda
@pytest.mark.parametrize(
    "case",
    [
        "nested_postloop_sync_grid",
        "compound_preloop_sync_grid",
        "preloop_thread_bind_before_barrier",
        "in_loop_sync_grid",
        "postloop_continue",
        "preloop_continue",
        "crossing_bind",
        "syncthreads_count",
        "syncthreads_and",
        "syncthreads_or",
        "named_bar_2arg",
        "named_bar_zero",
    ],
)
def test_ws_declines_unsafe_collectives_and_strips_pipeline_annos(case):
    """Unsplittable or unsafe collective placements decline WS and strip all pipeline annos."""
    info = _analyze_ws_ir(_apply_ws_pass(_make_unsafe_collective_case(case))["main"])
    assert not info["ws_applied"]
    assert not info["pipeline_annos"]


@tilelang.testing.requires_cuda
def test_ws_fallback_preserves_unrelated_explicit_pipeline_schedule():
    """Declined WS fallback strips ``num_stages`` loops without dropping unrelated explicit schedules."""

    @T.prim_func
    def main(
        A: T.Tensor((64, 128), T.float16),
        B: T.Tensor((64, 128), T.float16),
        Partial: T.Tensor((2, 64, 64), T.float32),
        Out: T.Tensor((64, 64), T.float32),
        do_sync: T.int32,
    ):
        with T.Kernel(2, threads=128) as (block_id,):
            A_s = T.alloc_shared((64, 32), T.float16)
            B_s = T.alloc_shared((64, 32), T.float16)
            C_l = T.alloc_fragment((64, 64), T.float32)
            T.clear(C_l)
            for k in T.Pipelined(4, num_stages=2, order=[0, 1, 2], stage=[0, 0, 1]):
                T.copy(A[0, k * 32], A_s)
                T.copy(B[0, k * 32], B_s)
                T.gemm(A_s, B_s, C_l, transpose_B=True)
            if do_sync > 0:
                T.copy(C_l, Partial[block_id, 0, 0])
                T.sync_grid()
                if block_id == 0:
                    for s in T.serial(2, annotations={"tl_pipeline_order": [0], "tl_pipeline_stage": [0]}):
                        for i, j in T.Parallel(64, 64):
                            Out[i, j] = Partial[s, i, j]

    res = _apply_ws_pass(main)["main"]
    assert not bool(res.attrs.get("tl_tiled_ws_applied", 0))
    loop_annos = {}

    def _collect(node):
        if isinstance(node, tvm.tirx.For):
            loop_annos[node.loop_var.name] = set(node.annotations.keys())

    tvm.tirx.stmt_functor.post_order_visit(res.body, _collect)
    assert not (loop_annos["k"] & _PIPELINE_ANNO_KEYS), loop_annos
    assert {"tl_pipeline_order", "tl_pipeline_stage"}.issubset(loop_annos["s"]), loop_annos


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("disable_sync", [False, True])
def test_ws_postloop_sync_threads_thread_storage_sync_config(disable_sync):
    """Post-loop 1-arg ``T.sync_threads()`` stays unguarded only when ThreadSync is disabled."""

    @T.prim_func
    def main(
        A: T.Tensor((64, 128), T.float16),
        B: T.Tensor((64, 128), T.float16),
        C: T.Tensor((64, 64), T.float32),
    ):
        with T.Kernel(1, threads=128) as _:
            A_s = T.alloc_shared((64, 32), T.float16)
            B_s = T.alloc_shared((64, 32), T.float16)
            C_s = T.alloc_shared((64, 64), T.float32)
            C_l = T.alloc_fragment((64, 64), T.float32)
            T.clear(C_l)
            for k in T.Pipelined(4, num_stages=2):
                T.copy(A[0, k * 32], A_s)
                T.copy(B[0, k * 32], B_s)
                T.gemm(A_s, B_s, C_l, transpose_B=True)
            T.copy(C_l, C_s)
            T.sync_threads()
            T.copy(C_s, C[0, 0])

    config = {tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: disable_sync}
    info = _analyze_ws_ir(_apply_ws_pass(main, config=config)["main"])
    assert info["ws_applied"]
    sync_events = [e for e in info["events"] if e[0] == "sync_shared"]
    assert len(sync_events) == 1, info["events"]
    assert sync_events[0][2] == ("none" if disable_sync else "consumer"), info["events"]


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version(9, 0)
@pytest.mark.parametrize("persistent", [True, False])
def test_ws_end_to_end_persistent_sync_grid_correctness(persistent):
    """End-to-end SM90+ verification for persistent and non-persistent ``T.sync_grid()``."""
    import torch

    num_ctas, waves = 2, 2
    num_splits = num_ctas * waves if persistent else num_ctas
    K = num_splits * 64

    func = _make_splitk_sync_grid_kernel(persistent=persistent, num_ctas=num_ctas, waves=waves)
    kernel = tilelang.compile(
        func,
        target=determine_target(),
        out_idx=[3],
        pass_configs={tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: False},
    )
    _assert_cuda_sync_grid_unguarded_with_ws(kernel.get_kernel_source())

    torch.manual_seed(0)
    A = torch.randn(64, K, dtype=torch.float16, device="cuda") * 0.25
    B = torch.randn(64, K, dtype=torch.float16, device="cuda") * 0.25
    ref = A.float() @ B.float().T
    for trial in range(5):
        partial = torch.full((num_splits, 64, 64), 1e4, dtype=torch.float32, device="cuda")
        out = kernel(A, B, partial)
        if trial == 0:
            for s in range(num_splits):
                ref_s = A[:, s * 64 : (s + 1) * 64].float() @ B[:, s * 64 : (s + 1) * 64].float().T
                torch.testing.assert_close(partial[s], ref_s, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    tilelang.testing.main()
