"""Regression for issue #5051: predicates and operands of the mbarrier helpers in barrier.h.

``tl::mbarrier_test_wait(bar, phase, pred)`` used to skip the barrier test for any pred other
than 1 and then return the uninitialized predicate register, and ``tl::syncthreads_partial`` wrote
into an input-only inline-asm operand. No TileLang op lowers to these helpers, so the kernels call
them from an imported device function.
"""

import torch

import tilelang
import tilelang.testing
import tilelang.language as T

# The generated source only includes barrier.h when a lowered op needs it.
_PRELUDE = """
#include <tl_templates/cuda/barrier.h>

TL_DEVICE int tl_5051_test_wait_bits() {
  __shared__ uint64_t done, pending;
  if (threadIdx.x == 0) {
    tl::mbarrier_init(done, 1);
    tl::mbarrier_init(pending, 1);
    tl::mbarrier_arrive(done);  // phase 0 of `done` completes; `pending` gets no arrival
  }
  __syncthreads();
  int bits = 0;
  bits |= tl::mbarrier_test_wait(done, 0, 1u) ? 1 : 0;
  bits |= tl::mbarrier_test_wait(pending, 0, 0u) ? 2 : 0;  // disabled: false
  bits |= tl::mbarrier_test_wait(done, 0, 2u) ? 4 : 0;     // any nonzero pred runs the test
  bits |= tl::mbarrier_test_wait(pending, 0, 2u) ? 8 : 0;
  return bits;
}

TL_DEVICE int tl_5051_syncthreads_partial_errors(int rounds) {
  __shared__ uint64_t bar;
  __shared__ int counter;
  if (threadIdx.x == 0) {
    tl::mbarrier_init(bar, blockDim.x);
    counter = 0;
  }
  __syncthreads();
  int wrong = 0;
  for (int r = 0; r < rounds; ++r) {
    if (threadIdx.x == 0) atomicAdd(&counter, 1);
    tl::syncthreads_partial(bar);
    if (counter != r + 1) wrong = 1;
    tl::syncthreads_partial(bar);
  }
  return wrong;
}
"""

_THREADS = 128


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(8, 0)
def test_mbarrier_test_wait_predicate():
    @T.prim_func
    def main(out: T.Tensor((_THREADS,), "int32")):
        with T.Kernel(1, threads=_THREADS, prelude=_PRELUDE):
            tid = T.get_thread_binding(0)
            out[tid] = T.call_extern("int32", "tl_5051_test_wait_bits")

    out = torch.zeros(_THREADS, dtype=torch.int32, device="cuda")
    tilelang.compile(main, target="cuda")(out)
    # completed/pred 1 -> true, pending/pred 0 -> false, completed/pred 2 -> true, pending/pred 2 -> false
    assert torch.equal(out, torch.full_like(out, 0b0101)), out.unique().tolist()


@tilelang.testing.requires_cuda
@tilelang.testing.requires_cuda_compute_version_ge(8, 0)
def test_syncthreads_partial_repeated():
    blocks = 64

    @T.prim_func
    def main(out: T.Tensor((blocks * _THREADS,), "int32")):
        with T.Kernel(blocks, threads=_THREADS, prelude=_PRELUDE) as bx:
            tid = T.get_thread_binding(0)
            out[bx * _THREADS + tid] = T.call_extern("int32", "tl_5051_syncthreads_partial_errors", 1000)

    out = torch.ones(blocks * _THREADS, dtype=torch.int32, device="cuda")
    tilelang.compile(main, target="cuda")(out)
    assert out.sum().item() == 0


if __name__ == "__main__":
    tilelang.testing.main()
