import pytest
import torch

import tilelang
import tilelang.cpu.language as T
import tilelang.testing
from tilelang import tvm
from tvm import tirx
from test_tilelang_llvm_atomic import _host_supports_atomicrmw

M = N = K = 256
BLOCK_M = BLOCK_N = 64
BLOCK_K = 32


@T.prim_func
def gemm(
    A: T.Tensor((M, K), dtype=T.float32),
    B: T.Tensor((K, N), dtype=T.float32),
    C: T.Tensor((M, N), dtype=T.float32),
):
    with T.Kernel(T.ceildiv(N, BLOCK_N), T.ceildiv(M, BLOCK_M)) as (bx, by):
        A_shared = T.alloc_buffer((BLOCK_M, BLOCK_K), dtype=T.float32, scope="shared")
        B_shared = T.alloc_buffer((BLOCK_K, BLOCK_N), dtype=T.float32, scope="shared")
        C_local = T.alloc_buffer((BLOCK_M, BLOCK_N), dtype=T.float32, scope="local")
        T.clear(C_local)
        for ko in T.Pipelined(K // BLOCK_K, num_stages=1):
            T.copy(A[by * BLOCK_M, ko * BLOCK_K], A_shared)
            T.copy(B[ko * BLOCK_K, bx * BLOCK_N], B_shared)
            T.gemm(A_shared, B_shared, C_local)
        T.copy(C_local, C[by * BLOCK_M, bx * BLOCK_N])


def _parallel_loop_count(func, pass_configs):
    with tvm.target.Target("llvm"), tvm.transform.PassContext(config=pass_configs):
        lowered = tilelang.lower(func, target="llvm")
    loops = []
    for mod in (lowered.host_mod, lowered.device_mod):
        for func in mod.functions.values():
            tirx.stmt_functor.post_order_visit(
                func.body, lambda node: loops.append(node) if isinstance(node, tirx.For) and node.kind == tirx.ForKind.PARALLEL else None
            )
    return len(loops)


@tilelang.testing.requires_llvm
@pytest.mark.parametrize("parallel", [False, True])
def test_llvm_cpu_parallel_gemm_correctness(parallel):
    pass_configs = {"tl.cpu_parallel": True} if parallel else {}
    assert (_parallel_loop_count(gemm, pass_configs) > 0) == parallel
    kernel = tilelang.compile(gemm, target="llvm", out_idx=-1, pass_configs=pass_configs)
    torch.manual_seed(0)
    A = torch.randn(M, K, dtype=torch.float32)
    B = torch.randn(K, N, dtype=torch.float32)
    torch.testing.assert_close(kernel(A, B), A @ B, rtol=1e-3, atol=1e-3)


@tilelang.testing.requires_llvm
def test_llvm_cpu_parallel_atomic_add_return_prev():
    n = 4096

    @T.prim_func
    def main(B: T.Tensor((1,), T.int32), P: T.Tensor((n,), T.int32)):
        with T.Kernel(n) as i:
            P[i] = T.atomic_add(B[0], 1, return_prev=True)

    configs = {"tl.cpu_parallel": True}
    assert (_parallel_loop_count(main, configs) > 0) == _host_supports_atomicrmw()
    kernel = tilelang.compile(main, target="llvm", out_idx=[1], pass_configs=configs)
    b = torch.zeros(1, dtype=torch.int32)
    prev = kernel(b)
    assert b.item() == n
    torch.testing.assert_close(prev.sort().values, torch.arange(n, dtype=torch.int32))


@tilelang.testing.requires_llvm
def test_llvm_cpu_parallel_atomic_ticket_store_index_stays_serial():
    @T.prim_func
    def main(counter: T.Tensor((1,), T.int32), out: T.Tensor((64,), T.int32)):
        with T.Kernel(32) as i:
            ticket = T.atomic_add(counter[0], 1, return_prev=True)
            out[i + ticket] = i

    assert _parallel_loop_count(main, {"tl.cpu_parallel": True}) == 0


@tilelang.testing.requires_llvm
def test_llvm_cpu_parallel_outer_grid_extent_reads_atomic_destination():
    @T.prim_func
    def main(B: T.Tensor((1,), T.int32)):
        with T.Kernel(B[0]):
            T.atomic_add(B[0], 1)

    assert _parallel_loop_count(main, {"tl.cpu_parallel": True}) == 0


@tilelang.testing.requires_llvm
def test_llvm_cpu_parallel_inner_grid_extent_reads_atomic_destination():
    @T.prim_func
    def main(B: T.Tensor((1,), T.int32)):
        with T.Kernel(32, B[0]):
            T.atomic_add(B[0], 1)

    assert _parallel_loop_count(main, {"tl.cpu_parallel": True}) == 0


@tilelang.testing.requires_llvm
def test_llvm_cpu_parallel_atomic_add_plain_read_stays_serial():
    @T.prim_func
    def main(B: T.Tensor((1,), T.int32)):
        with T.Kernel(32):
            T.atomic_add(B[0], B[0])

    assert _parallel_loop_count(main, {"tl.cpu_parallel": True}) == 0


@tilelang.testing.requires_llvm
@pytest.mark.parametrize("order", ["relaxed", "seq_cst"])
def test_llvm_cpu_parallel_region_atomic(order):
    N_ATOMIC = 256

    @T.prim_func
    def region_atomic(A: T.Tensor((N_ATOMIC,), T.float32), B: T.Tensor((N_ATOMIC,), T.float32)):
        for i in T.serial(N_ATOMIC):
            B[i] = 0.0
        with T.Kernel(N_ATOMIC):
            T.atomic_add(B, A, memory_order=order)

    pass_configs = {"tl.cpu_parallel": True}
    assert (_parallel_loop_count(region_atomic, pass_configs) > 0) == (order == "relaxed" and _host_supports_atomicrmw())
    kernel = tilelang.compile(region_atomic, target="llvm", out_idx=-1, pass_configs=pass_configs)
    torch.manual_seed(0)
    A = torch.randn(N_ATOMIC, dtype=torch.float32)
    torch.testing.assert_close(kernel(A), N_ATOMIC * A, rtol=1e-4, atol=1e-3)


if __name__ == "__main__":
    tilelang.testing.main()
