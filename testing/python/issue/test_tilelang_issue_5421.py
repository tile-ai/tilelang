"""Shared memory reuse inside an outer serial loop (tile-ai/tilelang#5421).

The default shared memory planner used to give every buffer touched inside an
outer ``T.serial`` loop the lifetime of the whole loop, so tiles used one after
another in the loop body never shared storage. A buffer may now be reused
inside the loop only when each iteration overwrites all of it before any other
access; buffers whose value can be carried across iterations keep the
whole-loop lifetime.
"""

import torch

import tilelang
import tilelang.language as T
import tilelang.testing


# Keep every copy synchronous so the same plan is produced on all CUDA
# architectures; buffers touched by TMA keep the whole-loop lifetime.
SYNC = {"disable_tma": True}


def _dyn_smem_bytes(func):
    funcs = list(tilelang.lower(func, target="cuda").device_mod.functions.values())
    assert len(funcs) == 1
    return int(funcs[0].attrs["dyn_shared_memory_buf"])


def _compile(func, out_idx):
    return tilelang.compile(func, out_idx=out_idx, target="cuda")


def _input():
    return torch.arange(1024, device="cuda", dtype=torch.float16).view(64, 16) / 64


def _check(kernel, q, ref, runs=20):
    for _ in range(runs):
        torch.testing.assert_close(kernel(q), ref, rtol=0, atol=0)


@tilelang.testing.requires_cuda
def test_tiles_reloaded_every_iteration_share_storage():
    @T.prim_func
    def kernel(Q: T.Tensor((64, 16), T.float16), O: T.Tensor((64, 16), T.float16)):
        with T.Kernel(2, threads=32) as cta:
            for turn in T.serial(2):
                bx = 2 * cta + turn
                Q_shared = T.alloc_shared((16, 16), T.float16)
                O_shared = T.alloc_shared((16, 16), T.float16)
                acc = T.alloc_fragment((16, 16), T.float32)
                T.copy(Q[bx * 16 : (bx + 1) * 16, :], Q_shared, annotations=SYNC)
                for i, j in T.Parallel(16, 16):
                    acc[i, j] = 2 * T.cast(Q_shared[i, j], T.float32) + 1
                T.copy(acc, O_shared)
                T.copy(O_shared, O[bx * 16 : (bx + 1) * 16, :], annotations=SYNC)

    fn = _compile(kernel, [1])
    q = _input()
    _check(fn, q, (2 * q.float() + 1).half())
    assert _dyn_smem_bytes(kernel) == 512


@tilelang.testing.requires_cuda
def test_tile_loaded_before_loop_stays_live():
    # Q_shared is written once before the loop and read in every iteration, so
    # it must not share storage with O_shared.
    @T.prim_func
    def kernel(Q: T.Tensor((64, 16), T.float16), O: T.Tensor((64, 16), T.float16)):
        with T.Kernel(2, threads=32) as cta:
            Q_shared = T.alloc_shared((16, 16), T.float16)
            O_shared = T.alloc_shared((16, 16), T.float16)
            acc = T.alloc_fragment((16, 16), T.float32)
            T.copy(Q[cta * 16 : (cta + 1) * 16, :], Q_shared, annotations=SYNC)
            for turn in T.serial(2):
                for i, j in T.Parallel(16, 16):
                    acc[i, j] = T.cast(Q_shared[i, j], T.float32) + turn
                T.copy(acc, O_shared)
                T.copy(O_shared, O[(2 * cta + turn) * 16 : (2 * cta + turn + 1) * 16, :], annotations=SYNC)

    fn = _compile(kernel, [1])
    q = _input()
    ref = torch.empty_like(q)
    for cta in range(2):
        for turn in range(2):
            bx = 2 * cta + turn
            ref[bx * 16 : (bx + 1) * 16] = (q[cta * 16 : (cta + 1) * 16].float() + turn).half()
    _check(fn, q, ref)
    assert _dyn_smem_bytes(kernel) == 1024


@tilelang.testing.requires_cuda
def test_partially_overwritten_tile_stays_live():
    # Each iteration rewrites only half of Q_shared and reads all of it.
    @T.prim_func
    def kernel(Q: T.Tensor((64, 16), T.float16), O: T.Tensor((64, 16), T.float16)):
        with T.Kernel(2, threads=32) as cta:
            Q_shared = T.alloc_shared((16, 16), T.float16)
            O_shared = T.alloc_shared((16, 16), T.float16)
            acc = T.alloc_fragment((16, 16), T.float32)
            T.copy(Q[cta * 16 : (cta + 1) * 16, :], Q_shared, annotations=SYNC)
            for turn in T.serial(2):
                bx = 2 * cta + turn
                T.copy(Q[bx * 16 : bx * 16 + 8, :], Q_shared[0:8, :], annotations=SYNC)
                for i, j in T.Parallel(16, 16):
                    acc[i, j] = T.cast(Q_shared[i, j], T.float32)
                T.copy(acc, O_shared)
                T.copy(O_shared, O[bx * 16 : (bx + 1) * 16, :], annotations=SYNC)

    fn = _compile(kernel, [1])
    q = _input()
    ref = torch.empty_like(q)
    for cta in range(2):
        tile = q[cta * 16 : (cta + 1) * 16].clone()
        for turn in range(2):
            bx = 2 * cta + turn
            tile[0:8] = q[bx * 16 : bx * 16 + 8]
            ref[bx * 16 : (bx + 1) * 16] = tile
    _check(fn, q, ref)
    assert _dyn_smem_bytes(kernel) == 1024


@tilelang.testing.requires_cuda
def test_conditionally_loaded_tile_stays_live():
    # Q_shared is only reloaded in the first iteration.
    @T.prim_func
    def kernel(Q: T.Tensor((64, 16), T.float16), O: T.Tensor((64, 16), T.float16)):
        with T.Kernel(2, threads=32) as cta:
            Q_shared = T.alloc_shared((16, 16), T.float16)
            O_shared = T.alloc_shared((16, 16), T.float16)
            acc = T.alloc_fragment((16, 16), T.float32)
            for turn in T.serial(2):
                bx = 2 * cta + turn
                if turn == 0:
                    T.copy(Q[cta * 16 : (cta + 1) * 16, :], Q_shared, annotations=SYNC)
                for i, j in T.Parallel(16, 16):
                    acc[i, j] = T.cast(Q_shared[i, j], T.float32) + turn
                T.copy(acc, O_shared)
                T.copy(O_shared, O[bx * 16 : (bx + 1) * 16, :], annotations=SYNC)

    fn = _compile(kernel, [1])
    q = _input()
    ref = torch.empty_like(q)
    for cta in range(2):
        for turn in range(2):
            bx = 2 * cta + turn
            ref[bx * 16 : (bx + 1) * 16] = (q[cta * 16 : (cta + 1) * 16].float() + turn).half()
    _check(fn, q, ref)
    assert _dyn_smem_bytes(kernel) == 1024


@tilelang.testing.requires_cuda
def test_shared_accumulator_across_iterations_stays_live():
    # S_shared accumulates across iterations, so it is read before it is
    # written in every iteration but the first.
    @T.prim_func
    def kernel(Q: T.Tensor((64, 16), T.float16), O: T.Tensor((64, 16), T.float16)):
        with T.Kernel(1, threads=32):
            Q_shared = T.alloc_shared((16, 16), T.float16)
            S_shared = T.alloc_shared((16, 16), T.float16)
            T.clear(S_shared)
            for turn in T.serial(4):
                T.copy(Q[turn * 16 : (turn + 1) * 16, :], Q_shared, annotations=SYNC)
                for i, j in T.Parallel(16, 16):
                    S_shared[i, j] = S_shared[i, j] + Q_shared[i, j]
            T.copy(S_shared, O[0:16, :], annotations=SYNC)

    fn = _compile(kernel, [1])
    q = _input()
    ref = torch.zeros_like(q)
    acc = torch.zeros(16, 16, device="cuda", dtype=torch.float16)
    for turn in range(4):
        acc = acc + q[turn * 16 : (turn + 1) * 16]
    ref[0:16] = acc
    out = fn(q)
    torch.testing.assert_close(out[0:16], ref[0:16], rtol=0, atol=0)
    assert _dyn_smem_bytes(kernel) == 1024


if __name__ == "__main__":
    tilelang.testing.main()
