/*!
 * \file tl/rocm/op/gemm.cc
 * \brief ROCm implementation for tl.gemm instruction selection.
 */

#include "op/gemm.h"
#include "op/utils.h"
#include "support/check.h"
#include <tvm/runtime/logging.h>

#include "rocm/target_utils.h"

#include <cmath>
#include <limits>
#include <utility>

namespace tvm {
namespace tl {

using namespace tirx;

namespace rocm {

namespace {

constexpr const char *kROCmMFMA = "rocm.mfma";
constexpr const char *kROCmWMMA = "rocm.wmma";

bool IsFullSharedTile(const BufferRegion &region, int rows, int cols) {
  const Buffer &buffer = region->buffer;
  if (!IsSharedBuffer(buffer) || buffer->shape.size() != 2 ||
      !buffer->strides.empty() || buffer->data_alignment < 16 ||
      buffer->data_alignment % 16 != 0) {
    return false;
  }
  return is_const_int(buffer->shape[0], rows) &&
         is_const_int(buffer->shape[1], cols) && is_zero(buffer->elem_offset) &&
         is_zero(region->region[0]->min) && is_zero(region->region[1]->min) &&
         is_const_int(region->region[0]->extent, rows) &&
         is_const_int(region->region[1]->extent, cols);
}

std::pair<int, int>
ComputeDefaultWarpPartition(const GemmWarpPolicyNode &policy, int M, int N,
                            int num_warps) {
  int m_warp = 1, n_warp = 1;
  constexpr int kMPerWarp = 16;
  constexpr int kNPerWarp = 16;

  // Guard the callers that do not go through ComputeWarpPartition: a zero
  // warp count makes the modulo below divide by zero and kills the process.
  ICHECK_GT(num_warps, 0) << "num_warps must be positive, but got "
                          << num_warps;
  ICHECK(M % kMPerWarp == 0)
      << "M must be divisible by " << kMPerWarp << ", but got " << M;
  ICHECK(N % kNPerWarp == 0)
      << "N must be divisible by " << kNPerWarp << ", but got " << N;
  // Each wavefront owns at least one 16x16 MFMA output. Without this check a
  // small tile reaches the macro generator with zero rows or columns per warp
  // and fails there with "Divide by zero".
  const int max_warps = (M / kMPerWarp) * (N / kNPerWarp);
  CHECK_LE(num_warps, max_warps, ValueError)
      << "T.gemm cannot split a " << M << "x" << N << " tile among "
      << num_warps << " wavefronts: every wavefront needs at least "
      << kMPerWarp << "x" << kNPerWarp << ", so this tile allows at most "
      << max_warps << ". Use fewer threads or a larger tile.";

  auto is_valid = [&](int m, int n) {
    return m * n == num_warps && M % (m * kMPerWarp) == 0 &&
           N % (n * kNPerWarp) == 0;
  };

  bool found = false;
  if (policy.IsFullRow()) {
    for (int m = num_warps; m >= 1; m--) {
      if (num_warps % m != 0 || !is_valid(m, num_warps / m))
        continue;
      m_warp = m;
      n_warp = num_warps / m;
      found = true;
      break;
    }
  } else if (policy.IsFullCol()) {
    for (int n = num_warps; n >= 1; n--) {
      if (num_warps % n != 0 || !is_valid(num_warps / n, n))
        continue;
      n_warp = n;
      m_warp = num_warps / n;
      found = true;
      break;
    }
  } else if (policy.IsSquare()) {
    float ideal_ratio = N > 0 ? static_cast<float>(M) / N : 1.0f;

    float best_balance = std::numeric_limits<float>::max();
    for (int m = 1; m <= num_warps; m++) {
      if (num_warps % m != 0)
        continue;
      int n = num_warps / m;
      if (!is_valid(m, n))
        continue;

      float m_per_warp = static_cast<float>(M) / (m * kMPerWarp);
      float n_per_warp = static_cast<float>(N) / (n * kNPerWarp);
      float balance = std::abs(m_per_warp / n_per_warp - ideal_ratio);
      if (balance < best_balance) {
        best_balance = balance;
        m_warp = m;
        n_warp = n;
        found = true;
      }
    }
  } else {
    LOG(FATAL) << "Unknown GemmWarpPolicy";
  }

  CHECK(found, ValueError)
      << "No valid warp partition for T.gemm: M=" << M << ", N=" << N
      << " cannot be evenly covered by " << num_warps << " wavefronts (policy="
      << (policy.IsFullRow()   ? "FullRow"
          : policy.IsFullCol() ? "FullCol"
                               : "Square")
      << "). Each wavefront must own a multiple of " << kMPerWarp
      << " rows and " << kNPerWarp
      << " columns; adjust `threads` or the block tile shape.";

  ICHECK(m_warp * n_warp == num_warps)
      << "m_warp * n_warp must equal num_warps, m_warp: " << m_warp
      << ", n_warp: " << n_warp << ", num_warps: " << num_warps;
  policy.m_warp = m_warp;
  policy.n_warp = n_warp;
  return {m_warp, n_warp};
}

} // namespace

struct Gemm {
  static ffi::String SelectInst(const GemmNode &op, int block_size,
                                Target target) {
    (void)op;
    (void)block_size;

    if (TargetIsCDNA(target)) {
      return kROCmMFMA;
    }
    if (TargetIsRDNA(target)) {
      return kROCmWMMA;
    }
    LOG(FATAL) << "Unsupported ROCm target for gemm: " << target->str();
    return kROCmMFMA;
  }

  static std::pair<int, int>
  ComputeWarpPartition(const GemmWarpPolicyNode &policy, int M, int N,
                       int block_size, Target target, ffi::String gemm_inst) {
    (void)gemm_inst;
    const int warp_size = TargetRocmGetWarpSize(target);
    // A block narrower than one wavefront yields zero warps, which used to
    // reach ComputeDefaultWarpPartition and abort the process with SIGFPE on
    // its `M % (m_warp * kMPerWarp)`. Thread counts tuned for NVIDIA's 32-lane
    // warp hit this on CDNA, where the wavefront is 64 wide.
    ICHECK_GE(block_size, warp_size)
        << "T.gemm needs at least one full wavefront, but this block has only "
        << block_size << " threads while the wavefront size for "
        << target->str() << " is " << warp_size
        << ". Raise the kernel's thread count to a multiple of " << warp_size
        << ".";
    int num_warps = block_size / warp_size;
    return ComputeDefaultWarpPartition(policy, M, N, num_warps);
  }

  static bool ReuseExistingSharedLayout(ffi::String gemm_inst,
                                        const tvm::tl::Gemm &op,
                                        const Buffer &buffer,
                                        const Layout &layout,
                                        const Target &target) {
    if (gemm_inst != kROCmWMMA || !TargetIsGfx1200(target) || op->transA_ ||
        op->transB_ || op->kPack_ != 1 ||
        (!buffer.same_as(op->a_) && !buffer.same_as(op->b_)) ||
        op->a_->dtype != op->b_->dtype ||
        (op->a_->dtype != DataType::BFloat(16) &&
         op->a_->dtype != DataType::Float(16)) ||
        op->c_->dtype != DataType::Float(32) || op->m_ % 16 != 0 ||
        op->n_ % 16 != 0 || op->k_ % 16 != 0 ||
        !IsFullSharedTile(op->aRegion_, op->m_, op->k_) ||
        !IsFullSharedTile(op->bRegion_, op->k_, op->n_) ||
        layout.as<FragmentNode>()) {
      return false;
    }
    // Limit reuse to gfx1200, where these operand loads have been validated.
    // gfx1200 loads eight FP16/BF16 values per lane. With NN row-major storage,
    // A's K slice is contiguous and 16-byte aligned, while B's K slice is
    // strided and the existing emitter scalarizes its loads. Require the
    // complete physical mapping, not just matching logical tile dimensions.
    // Transposes, mixed shared/register operands and leading stage axes keep
    // their existing inferred-layout requirements.
    return layout->IsEqual(MakeLinearLayout(buffer->shape).operator->());
  }
};

} // namespace rocm

namespace {

bool MatchROCmGemmTarget(Target target) { return TargetIsRocm(target); }

bool RegisterROCmGemm() {
  RegisterGemmImpl(GemmImpl{
      "rocm.Gemm",
      MatchROCmGemmTarget,
      rocm::Gemm::SelectInst,
      rocm::Gemm::ComputeWarpPartition,
      rocm::Gemm::ReuseExistingSharedLayout,
  });
  return true;
}

const bool rocm_gemm_registered = RegisterROCmGemm();

} // namespace

} // namespace tl
} // namespace tvm
