"""Regression tests for `"memory"` clobbers on CUDA barrier inline asm in barrier.h.

CUDA barrier and fence inline `asm volatile` wrappers in `barrier.h` require
`: "memory"` clobbers to prevent compilers from reordering or CSE-ing
non-volatile shared/global memory accesses across synchronization boundaries.
These tests cover two-phase `mbarrier` handoffs and SM90+ helper compilation
and execution.
"""

import pytest
import torch

import tilelang
import tilelang.testing
import tilelang.language as T

_PRELUDE = """
#include <tl_templates/cuda/barrier.h>

template <int Mode>
TL_DEVICE int tl_barrier_two_phase_handoff() {
  __shared__ uint64_t full;
  __shared__ uint64_t empty;
  __shared__ int payload;
  if (threadIdx.x == 0) {
    tl::mbarrier_init(full, 1);
    tl::mbarrier_init(empty, 1);
  }
  __syncthreads();

  int warp = threadIdx.x >> 5;
  int lane = threadIdx.x & 31;
  int result = 0;

  if (warp == 0 && lane == 0) {
    payload = 11;
    if constexpr (Mode == 3) {
      tl::mbarrier_arrive_expect_tx(full, 0);
    } else {
      tl::mbarrier_arrive(full);
    }
    tl::mbarrier_wait(empty, 0);
    payload = 29;
    if constexpr (Mode == 3) {
      tl::mbarrier_arrive_expect_tx(full, 0);
    } else {
      tl::mbarrier_arrive(full);
    }
  } else if (warp == 1 && lane == 0) {
    if constexpr (Mode == 0) {
      tl::mbarrier_wait(full, 0);
    } else if constexpr (Mode == 1) {
      while (!tl::mbarrier_try_wait(full, 0)) {}
    } else if constexpr (Mode == 2) {
      tl::mbarrier_test_wait(full, 0);
    } else {
      while (!tl::mbarrier_test_wait(full, 0, 1u)) {}
    }
    int v0 = payload;
    tl::mbarrier_arrive(empty);

    if constexpr (Mode == 0) {
      tl::mbarrier_wait(full, 1);
    } else if constexpr (Mode == 1) {
      while (!tl::mbarrier_try_wait(full, 1)) {}
    } else if constexpr (Mode == 2) {
      tl::mbarrier_test_wait(full, 1);
    } else {
      while (!tl::mbarrier_test_wait(full, 1, 1u)) {}
    }
    int v1 = payload;
    result = v0 * 100 + v1;
  }
  __syncthreads();
  return result;
}

TL_DEVICE int tl_barrier_helpers_sm90_smoke() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  __shared__ uint64_t bar;
  if (threadIdx.x == 0) {
    tl::mbarrier_init(bar, blockDim.x);
    tl::fence_barrier_init();
    tl::mbarrier_expect_tx(bar, 0);
  }
  __syncthreads();
  tl::mbarrier_cp_async_arrive(bar);
  tl::mbarrier_cp_async_arrive_noinc(bar);
  tl::fence_proxy_async();
  tl::tma_store_arrive();
  tl::tma_store_wait<0>();
  tl::mbarrier_wait(bar, 0);
#endif
  return 1;
}
"""

_THREADS = 64
_CONSUMER_TID = 32


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(8, 0)
@pytest.mark.parametrize("mode", [0, 1, 2, 3])
def test_mbarrier_prevents_stale_shared_memory_load(mode):
    @T.prim_func
    def main(out: T.Tensor((_THREADS,), "int32")):
        with T.Kernel(1, threads=_THREADS, prelude=_PRELUDE):
            tid = T.get_thread_binding(0)
            out[tid] = T.call_extern("int32", f"tl_barrier_two_phase_handoff<{mode}>")

    out = torch.zeros(_THREADS, dtype=torch.int32, device="cuda")
    tilelang.compile(main, target="cuda")(out)
    assert out[_CONSUMER_TID].item() == 1129


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(9, 0)
def test_barrier_helpers_sm90_compile_and_run():
    @T.prim_func
    def main(out: T.Tensor((_THREADS,), "int32")):
        with T.Kernel(1, threads=_THREADS, prelude=_PRELUDE):
            tid = T.get_thread_binding(0)
            out[tid] = T.call_extern("int32", "tl_barrier_helpers_sm90_smoke")

    out = torch.zeros(_THREADS, dtype=torch.int32, device="cuda")
    tilelang.compile(main, target="cuda")(out)
    assert torch.equal(out, torch.ones_like(out))


if __name__ == "__main__":
    tilelang.testing.main()
