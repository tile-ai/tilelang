import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing
import tvm
from tvm.target import Target


def test_assume_remove_boundary_check():
    @tilelang.jit
    def kernel_with_assume():
        N = T.dynamic("N")

        @T.prim_func
        def main(A: T.Tensor((N,), T.float32), l: T.int32, r: T.int32):
            with T.Kernel(1, threads=32) as _:
                for i in T.serial(r - l + 1):
                    T.assume(l + i >= 0 and l + i < N)
                    A[l + i] = 0

        return main

    jit_kernel = kernel_with_assume()
    source = jit_kernel.get_kernel_source()

    assert "if (" not in source


def test_assume_enable_vectorization():
    @tilelang.jit
    def kernel_vectorize(M):
        N = T.dynamic("N")
        vectorize_size = 4

        @T.prim_func
        def main(
            A: T.Tensor((M, N), T.float32),
            B: T.Tensor((M, N), T.float32),
        ):
            with T.Kernel(1, threads=32) as _:
                tid = T.get_thread_binding()

                base_idx = tid * 4
                T.assume(N % vectorize_size == 0)

                for i in T.vectorized(vectorize_size):
                    T.assume(base_idx + i < N)
                    B[tid, base_idx + i] = A[tid, base_idx + i]

        return main

    jit_kernel = kernel_vectorize(128)
    source = jit_kernel.get_kernel_source()

    assert ("float4" in source) and ("if (" not in source)


def test_assume_complex_indexing():
    @tilelang.jit
    def kernel_complex():
        M = T.dynamic("M")
        N = T.dynamic("N")

        @T.prim_func
        def main(
            A: T.Tensor((M, N), T.float32),
            B: T.Tensor((M, N), T.float32),
        ):
            with T.Kernel(1, threads=32) as _:
                tid = T.get_thread_binding()
                for j in T.serial(N):
                    i_src = T.min(j + 233, tid + 2)
                    j_src = j * T.ceildiv(j, i_src) * j - 1

                    T.assume(i_src >= 0 and i_src < M)
                    T.assume(j_src >= 0 and j_src < N)

                    B[tid, j] = A[i_src, j_src]

        return main

    jit_kernel = kernel_complex()
    source = jit_kernel.get_kernel_source()

    assert "if (" not in source


def test_assume_on_alloc_var():
    # T.assume on a mutable T.alloc_var (local.var) variable is treated as an
    # axiom and must be propagated, removing the out-of-bounds check on A[x].
    @tilelang.jit
    def kernel_alloc_var():
        N = T.dynamic("N")

        @T.prim_func
        def main(A: T.Tensor((N,), T.float32), out: T.Tensor((1,), T.float32), l: T.int32):
            with T.Kernel(1, threads=32) as _:
                x = T.alloc_var(T.int32)
                x = l
                T.assume(x >= 0 and x < N)
                out[0] = A[x]

        return main

    jit_kernel = kernel_alloc_var()
    source = jit_kernel.get_kernel_source()

    assert "if (" not in source


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("trailing", [False, True])
def test_host_evaluable_assume_is_checked_at_runtime(trailing):
    @tilelang.jit
    def kernel_with_runtime_check(trailing):
        N = T.dynamic("N")

        @T.prim_func
        def main(A: T.Tensor((N,), T.float32)):
            with T.Kernel(1, threads=32):
                if not trailing:
                    T.assume(N % 4 == 0)
                tx = T.get_thread_binding()
                if tx < N:
                    A[tx] = 1.0
                if trailing:
                    # Ends the statement sequence (issue #5120).
                    T.assume(N % 4 == 0)

        return main

    jit_kernel = kernel_with_runtime_check(trailing)
    jit_kernel(torch.empty(4, device="cuda"))

    with pytest.raises(RuntimeError, match="Assume: N % 4 == 0"):
        jit_kernel(torch.empty(2, device="cuda"))


@tilelang.testing.requires_cuda
def test_assume_only_kernel_is_checked_at_runtime():
    # A statement sequence made only of T.assume calls has no statement to
    # mark, but its host-evaluable checks still run at the kernel entry.
    @tilelang.jit
    def kernel_with_only_assumes():
        N = T.dynamic("N")

        @T.prim_func
        def main(A: T.Tensor((N,), T.float32)):
            with T.Kernel(1, threads=32):
                T.assume(N > 0)
                T.assume(N % 4 == 0)

        return main

    jit_kernel = kernel_with_only_assumes()
    jit_kernel(torch.empty(4, device="cuda"))

    with pytest.raises(RuntimeError, match="Assume: N % 4 == 0"):
        jit_kernel(torch.empty(2, device="cuda"))


def test_trailing_assumes_lower_and_run():
    # Assumes at the end of a statement sequence have no statements to wrap
    # (https://github.com/tile-ai/tilelang/issues/5120). The C target needs no
    # GPU; the CUDA runtime check is covered by the test above.
    @tilelang.jit(target="c")
    def kernel_with_trailing_assumes():
        N = T.dynamic("N")

        @T.prim_func
        def main(A: T.Tensor((N,), T.float32)):
            with T.Kernel(1) as bx:
                A[bx] = 1.0
                T.assume(N > 0)
                T.assume(N % 4 == 0)

        return main

    A = torch.zeros(4)
    kernel_with_trailing_assumes()(A)
    assert A[0] == 1.0


@tilelang.testing.requires_cuda(support_required="compile-only")
@pytest.mark.parametrize("case", ["sequence", "lone", "outer"])
def test_assume_only_sequence_keeps_runtime_checks(case):
    # A sequence made only of assumes has no statement to carry the runtime
    # checks, and RemoveNoOp would drop markers on an empty body. The checks
    # must still reach the host entry. A lone assume is not in a sequence at
    # all. An assume before such a kernel scopes only the kernel, which
    # RemoveNoOp removes. Lowering without device compilation needs no GPU;
    # the CUDA test above runs them.
    N = T.dynamic("N")

    @T.prim_func
    def main(A: T.Tensor((N,), T.float32)):
        if case == "outer":
            T.assume(N > 0)
        with T.Kernel(1, threads=32):
            if case == "sequence":
                T.assume(N > 0)
            T.assume(N % 4 == 0)

    # The recorded checks must keep the IR printable between passes.
    mod = tilelang.transform.InjectAssumes()(tvm.IRModule({"main": main}))
    assert "tl.assume_entry_runtime_checks" in mod.script()

    target = Target({"kind": "cuda", "arch": "sm_80"})
    artifact = tilelang.lower(main, target=target, enable_device_compile=False)
    host = artifact.host_mod.script()
    assert ('"Assume: N > 0"' in host) == (case != "lone")
    assert '"Assume: N % 4 == 0"' in host


def test_lone_assumes_in_bodies_lower_and_run():
    # A T.assume(...) that is the only statement of a body is not in a
    # statement sequence; it used to reach codegen (host and device) as a
    # call to tirx.assume.
    @tilelang.jit(target="c")
    def kernel_with_lone_assumes():
        N = T.dynamic("N")

        @T.prim_func
        def main(A: T.Tensor((N,), T.float32), l: T.int32):
            if l > 0:
                T.assume(l < N)
            with T.Kernel(1) as bx:
                A[bx] = 1.0
                for i in T.serial(2):
                    T.assume(l + i < N)
                if l > 0:
                    T.assume(l < N)

        return main

    A = torch.zeros(4)
    kernel_with_lone_assumes()(A, 1)
    assert A[0] == 1.0


if __name__ == "__main__":
    tilelang.testing.main()
