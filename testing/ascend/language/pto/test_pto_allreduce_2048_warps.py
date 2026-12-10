"""Regression tests for 2048-thread (64-warp) scale=1 SIMT cross-warp reductions."""

import pathlib
import re
import shutil
import subprocess

import pytest

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.target import normalize_pto_target
from tilelang.contrib.pto_toolchain import compile_ptodsl_to_pto, parse_pto_kernel_names

pytestmark = pytest.mark.pto


def _make_reduce_2048_kernel(op_name: str):
    reduce_fn = getattr(T, f"reduce_{op_name}")

    @T.prim_func
    def main(A: T.Tensor((1, 2048), "float32"), B: T.Tensor((1,), "float32")):
        with T.Kernel(1), T.SimtVF(threads=2048):
            ub_a = T.alloc_shared((1, 2048), "float32")
            ub_b = T.alloc_shared((1,), "float32")
            for j in T.Parallel(2048):
                ub_a[0, j] = A[0, j]
            reduce_fn(ub_a, ub_b, dim=1)
            if T.get_thread_binding(0) == 0:
                B[0] = ub_b[0]

    return main


@pytest.mark.parametrize(
    ("op_name", "combine_op", "redux_op"),
    [
        ("sum", "pto.addf", "pto.redux_addf"),
        ("max", "pto.maxf", "pto.redux_maxf"),
        ("min", "pto.minf", "pto.redux_minf"),
    ],
)
def test_pto_allreduce_2048_threads_scale1_folds_both_32_warp_chunks(op_name, combine_op, redux_op, tmp_path):
    pytest.importorskip("ptodsl")
    kernel = _make_reduce_2048_kernel(op_name)
    with normalize_pto_target("pto"), tilelang.transform.PassContext(config={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False}):
        source = tilelang.lower(kernel, target="pto", enable_device_compile=False).kernel_source

    pto_path = tmp_path / f"{op_name}.pto"
    compile_ptodsl_to_pto(source, parse_pto_kernel_names(source), tmp_path / f"{op_name}.py", pto_path)
    mlir = pto_path.read_text(encoding="utf-8")

    # Leader warp region must load two warp-partial slots per lane (0..31 and 32..63)
    # and combine them before the final 32-lane hardware reduction.
    leader_match = re.search(r"scf\.if %[\w]+ -> \(f32\) \{(.*?)scf\.yield", mlir, flags=re.S)
    assert leader_match is not None, mlir
    leader_body = leader_match.group(1)
    assert leader_body.count("pto.load ") == 2, leader_body
    assert combine_op in leader_body, leader_body
    assert redux_op in leader_body, leader_body


def test_ascendc_reduce_header_folds_all_64_warps_on_host_sim(tmp_path):
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("host C++ compiler not available")

    repo_root = pathlib.Path(__file__).resolve().parents[4]
    template_dir = repo_root / "src" / "tl_templates" / "ascend"

    harness = tmp_path / "sim_reduce_2048.cc"
    binary = tmp_path / "sim_reduce_2048"
    preamble = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <ucontext.h>
#include <vector>

#define __simt_callee__
#define __ubuf__

struct Dim3 { int x; };
static thread_local Dim3 threadIdx{0};

struct SimState {
  static constexpr int kThreads = 2048;
  static constexpr int kWarps = kThreads / 32;
  ucontext_t main_ctx;
  std::vector<ucontext_t> ctxs{kThreads};
  std::vector<std::vector<char>> stacks{kThreads, std::vector<char>(64 * 1024)};
  int current_tid = 0;
  bool hit_block_sync = false;
  float warp_vals[kWarps][32]{};
} G;

inline void warp_sync() {
  int tid = G.current_tid;
  G.hit_block_sync = false;
  swapcontext(&G.ctxs[tid], &G.main_ctx);
}

inline void asc_syncthreads() {
  int tid = G.current_tid;
  G.hit_block_sync = true;
  swapcontext(&G.ctxs[tid], &G.main_ctx);
}

namespace tl {
struct SumOp {
  template <typename T> T operator()(T a, T b) const { return a + b; }
};
struct MaxOp {
  template <typename T> T operator()(T a, T b) const { return a > b ? a : b; }
};
struct MinOp {
  template <typename T> T operator()(T a, T b) const { return a < b ? a : b; }
};

template <typename Reducer, typename T> struct HwReduce;
template <typename Reducer> struct HwReduce<Reducer, float> {
  static float call(float x) {
    int wid = G.current_tid >> 5;
    int lid = G.current_tid & 31;
    G.warp_vals[wid][lid] = x;
    warp_sync();
    Reducer op;
    float acc = G.warp_vals[wid][0];
    for (int i = 1; i < 32; ++i) acc = op(acc, G.warp_vals[wid][i]);
    warp_sync();
    return acc;
  }
};
template <typename T> struct ShflXor {
  static T call(T x, int mask) {
    int wid = G.current_tid >> 5;
    int lid = G.current_tid & 31;
    G.warp_vals[wid][lid] = x;
    warp_sync();
    T out = G.warp_vals[wid][lid ^ mask];
    warp_sync();
    return out;
  }
};
} // namespace tl
"""

    reduce_h = (template_dir / "reduce.h").read_text(encoding="utf-8")
    start = reduce_h.index("template <class Reducer, int threads, int scale = 1, int thread_offset = 0>")
    end = reduce_h.rindex("} // namespace tl")
    extracted = "namespace tl {\n" + reduce_h[start:end] + "\n} // namespace tl\n"

    driver = r"""
static float g_red_buf[2048];
static float g_out_sum[2048];
static float g_out_max[2048];
static float g_out_min[2048];

static void thread_entry(int tid) {
  G.current_tid = tid;
  threadIdx.x = tid;
  g_out_sum[tid] = tl::AscendAllReduce<tl::SumOp, 2048, 1, 0>::run(1.0f, g_red_buf);
  g_out_max[tid] = tl::AscendAllReduce<tl::MaxOp, 2048, 1, 0>::run(static_cast<float>(tid + 10), g_red_buf);
  g_out_min[tid] = tl::AscendAllReduce<tl::MinOp, 2048, 1, 0>::run(static_cast<float>(2048 - tid), g_red_buf);
  G.current_tid = -1;
}

int main() {
  std::vector<bool> done(SimState::kThreads, false);
  std::vector<bool> at_block_sync(SimState::kThreads, false);
  for (int t = 0; t < SimState::kThreads; ++t) {
    getcontext(&G.ctxs[t]);
    G.ctxs[t].uc_stack.ss_sp = G.stacks[t].data();
    G.ctxs[t].uc_stack.ss_size = G.stacks[t].size();
    G.ctxs[t].uc_link = &G.main_ctx;
    makecontext(&G.ctxs[t], reinterpret_cast<void (*)()>(thread_entry), 1, t);
  }
  while (true) {
    bool any_running = false;
    // Advance each warp together until every live thread reaches asc_syncthreads() or exits.
    for (int w = 0; w < SimState::kWarps; ++w) {
      while (true) {
        bool warp_progressed = false;
        for (int l = 0; l < 32; ++l) {
          int t = w * 32 + l;
          if (done[t] || at_block_sync[t]) continue;
          any_running = true;
          warp_progressed = true;
          G.current_tid = t;
          threadIdx.x = t;
          swapcontext(&G.main_ctx, &G.ctxs[t]);
          if (G.current_tid == -1) {
            done[t] = true;
          } else if (G.hit_block_sync) {
            at_block_sync[t] = true;
          }
        }
        if (!warp_progressed) break;
      }
    }
    if (!any_running && std::find(at_block_sync.begin(), at_block_sync.end(), true) == at_block_sync.end()) {
      break;
    }
    std::fill(at_block_sync.begin(), at_block_sync.end(), false);
  }
  assert(g_out_sum[0] == 2048.0f);
  assert(g_out_sum[2047] == 2048.0f);
  assert(g_out_max[0] == 2057.0f);
  assert(g_out_max[2047] == 2057.0f);
  assert(g_out_min[0] == 1.0f);
  assert(g_out_min[2047] == 1.0f);
  return 0;
}
"""
    harness.write_text(preamble + extracted + driver, encoding="utf-8")
    subprocess.run([cxx, "-std=c++20", "-O2", str(harness), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
