/*!
 * \file tl/rocm/op/gemm_blockscaled.cc
 * \brief ROCm instruction selection for native gfx950 block-scaled GEMM.
 */

#include "op/gemm_blockscaled.h"

#include <tvm/runtime/logging.h>

#include "op/utils.h"
#include "rocm/target_utils.h"
#include "span_utils.h"

namespace tvm {
namespace tl {
namespace rocm {

namespace {

constexpr const char *kROCmMFMABlockScaled = "rocm.mfma.blockscaled";

bool IsScaledMFMAInput(DataType dtype) {
  return dtype.is_float4_e2m1fn() || dtype.is_float8_e4m3() ||
         dtype.is_float8_e4m3fn() || dtype.is_float8_e5m2();
}

ffi::String SelectBlockScaledGemmInst(const GemmBlockScaled &op,
                                      int /*block_size*/,
                                      const Target &target) {
  const bool supported =
      TargetIsGfx950(target) && IsSharedBuffer(op->a_) &&
      IsSharedBuffer(op->b_) && IsFragmentBuffer(op->c_) &&
      IsScaledMFMAInput(op->a_->dtype) && IsScaledMFMAInput(op->b_->dtype) &&
      op->c_->dtype == DataType::Float(32) && op->m_ % 16 == 0 &&
      op->n_ % 16 == 0 && op->k_ % 128 == 0 && op->kPack_ == 1;
  if (supported) {
    return kROCmMFMABlockScaled;
  }

  LOG(FATAL)
      << "ROCm block-scaled GEMM requires gfx950 native scaled MFMA, shared "
         "A/B, fragment float32 C, FP8/BF8/FP4 operands, M/N multiples of "
         "16, K a multiple of 128, and k_pack=1; got target="
      << target << ", A dtype/scope=" << op->a_->dtype << "/" << op->a_.scope()
      << ", B dtype/scope=" << op->b_->dtype << "/" << op->b_.scope()
      << ", C dtype/scope=" << op->c_->dtype << "/" << op->c_.scope()
      << ", M=" << op->m_ << ", N=" << op->n_ << ", K=" << op->k_
      << ", k_pack=" << op->kPack_
      << SpanHintSuffix({op->a_->span, op->b_->span, op->c_->span});
  return {};
}

bool MatchROCmBlockScaledGemmTarget(Target target) {
  return TargetIsRocm(target);
}

bool RegisterROCmGemmBlockScaled() {
  RegisterGemmBlockScaledImpl(GemmBlockScaledImpl{
      "rocm.GemmBlockScaled",
      MatchROCmBlockScaledGemmTarget,
      SelectBlockScaledGemmInst,
  });
  return true;
}

const bool rocm_gemm_blockscaled_registered = RegisterROCmGemmBlockScaled();

} // namespace

} // namespace rocm
} // namespace tl
} // namespace tvm
