import pytest

import tilelang
import tilelang.testing
from tilelang import language as T


def _compile_cuda(func):
    with tilelang.testing.without_kernel_cache():
        return tilelang.compile(func, target="cuda", execution_backend="tvm_ffi")


@tilelang.testing.requires_cuda
def test_sync_threads_with_variable_barrier_id():
    @T.prim_func
    def kernel():
        with T.Kernel(1, threads=256) as (bx,):
            barrier_id = T.int32(1)
            T.sync_threads(barrier_id)
            T.sync_threads(barrier_id, 128)

    kernel = _compile_cuda(kernel)
    src = kernel.get_kernel_source()
    assert "tl::__sync_thread_partial(" in src, src


@tilelang.testing.requires_cuda
def test_sync_threads_with_computed_barrier_id():
    @T.prim_func
    def kernel():
        with T.Kernel(1, threads=256) as (bx,):
            tx = T.launch_thread("threadIdx.x", 256)
            barrier_id = tx % 4
            T.sync_threads(barrier_id, 256)

    kernel = _compile_cuda(kernel)
    src = kernel.get_kernel_source()
    assert "tl::__sync_thread_partial(" in src, src


@tilelang.testing.requires_cuda
@pytest.mark.parametrize("barrier_id", [-1, 0, 15, 16])
@pytest.mark.parametrize("explicit_count", [False, True])
def test_sync_threads_codegen_checks_constant_id_range(barrier_id, explicit_count):
    @T.prim_func
    def kernel():
        with T.Kernel(1, threads=128):
            if explicit_count:
                T.sync_threads(barrier_id, 128)
            else:
                T.sync_threads(barrier_id)

    if barrier_id < 0 or barrier_id >= 16:
        with pytest.raises(Exception, match=r"storage_sync barrier_id must be in \[0, 15\]"):
            tilelang.lower(kernel, target="cuda")
    else:
        source = tilelang.lower(kernel, target="cuda").kernel_source
        assert f"tl::__sync_thread_partial({barrier_id}" in source


if __name__ == "__main__":
    tilelang.testing.main()
