/*!
 * \file tl/cuda/op/gemm_blockscaled.cc
 * \brief CUDA instruction selection for block-scaled GEMM.
 */

#include "op/gemm_blockscaled.h"

#include <cstdint>
#include <utility>

#include <tvm/ffi/dtype.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/op/attr.h>

#include "cuda/target_utils.h"
#include "op/tcgen5_meta.h"
#include "op/utils.h"
#include "span_utils.h"
#include "support/tirx_compat.h"

namespace tvm {
namespace tl {
namespace cuda {

// Instruction keys resolved by the Python registry
// (tilelang/cuda/op/gemm/__init__.py) to block-scaled implementation classes.
constexpr const char *kCudaTCGEN05BlockScaled = "cuda.tcgen05.blockscaled";
constexpr const char *kCudaMMABlockScaled = "cuda.mma.blockscaled";

namespace {

TileOperator
ApplyTcgen05BlockScaledBlockAnnotations(TileOperator op,
                                        BlockAnnotations block_annotations) {
  auto tags_opt = block_annotations.Get(kDtypeTagsAttr);
  if (!tags_opt.has_value()) {
    return op;
  }
  auto tags_map = tags_opt.value().try_cast<ffi::Map<Var, ffi::String>>();
  if (!tags_map.has_value() || tags_map.value().empty()) {
    return op;
  }
  TileOperator cloned = op->Clone();
  auto *node = const_cast<GemmNode *>(cloned.as<GemmNode>());
  ICHECK(node != nullptr);
  node->dtype_tags_ = tags_map.value();
  return cloned;
}

std::pair<PrimType, ffi::Optional<ffi::String>>
ParseDtypeAndTag(const ffi::AnyView &arg) {
  if (auto s = arg.try_cast<ffi::String>()) {
    if (s.value() == kFloat4E2M1UnpackedTag) {
      return {PrimType::UInt(8), ffi::String(kFloat4E2M1UnpackedTag)};
    }
    if (s.value() == kTFloat32Tag) {
      return {PrimType::Float(32), ffi::String(kTFloat32Tag)};
    }
    return {PrimType(ffi::StringToDLDataType(s.value())), std::nullopt};
  }
  if (auto pt = arg.try_cast<PrimType>()) {
    return {pt.value(), std::nullopt};
  }
  return {arg.cast<PrimType>(), std::nullopt};
}

ffi::String SelectBlockScaledGemmInst(const GemmBlockScaled &op,
                                      int /*block_size*/,
                                      const Target &target) {
  if (op->isWgmma_) {
    LOG(FATAL) << "Block-scaled GEMM does not support WGMMA lowering."
               << SpanHintSuffix({op->a_->loc, op->b_->loc, op->c_->loc});
  }

  bool use_2cta = false;
  if (auto val = TryGetIntAnnotation(op->annotations_, "use_2cta")) {
    use_2cta = (*val != 0);
  } else {
    ICHECK(!op->annotations_.count("use_2cta"))
        << "use_2cta annotation must be an integer";
  }

  // The block-scaled TCGEN05 emitter implements shared/shared operands only;
  // dense TCGEN05 also accepts TMEM A and therefore has a different contract.
  bool shared_operands = IsSharedBuffer(op->a_) && IsSharedBuffer(op->b_);
  if (TargetIsSm100(target) && shared_operands && IsTmemBuffer(op->c_) &&
      GetTCGEN5MMAMeta(op->m_, op->n_, op->k_, op->a_.dtype(), op->c_.dtype(),
                       /*disable_2cta=*/false, /*disable_ws=*/false,
                       op->GetDtypeTag(op->a_))
          .first) {
    return kCudaTCGEN05BlockScaled;
  }

  bool requires_tcgen05 = op->isTcgen05_ || use_2cta;
  bool matches_sm120_mma =
      TargetIsSM120(target) &&
      (IsSharedBuffer(op->a_) || IsFragmentBuffer(op->a_)) &&
      IsSharedBuffer(op->b_) && IsFragmentBuffer(op->c_);
  if (!requires_tcgen05 && matches_sm120_mma) {
    return kCudaMMABlockScaled;
  }

  const char *requirement =
      requires_tcgen05
          ? "Blackwell SM100 TCGEN5MMA (A/B in shared memory, C in tensor "
            "memory) when is_tcgen05 or use_2cta is set"
          : "either Blackwell SM100 TCGEN5MMA (A/B in shared memory, C in "
            "tensor memory) or SM120 mma.sync (A in shared memory or a "
            "fragment, "
            "B in shared memory, C in a fragment)";
  LOG(FATAL) << "Block-scaled GEMM requires " << requirement
             << ", but got target=" << target->str()
             << ", A scope=" << op->a_.scope() << ", B scope=" << op->b_.scope()
             << ", C scope=" << op->c_.scope() << ", M=" << op->m_
             << ", N=" << op->n_ << ", K=" << op->k_ << "."
             << SpanHintSuffix({op->a_->loc, op->b_->loc, op->c_->loc});
  return {};
}

bool MatchCudaBlockScaledGemmTarget(Target target) {
  return TargetIsCuda(target) || TargetIsCuTeDSL(target);
}

bool RegisterCudaGemmBlockScaled() {
  RegisterGemmBlockScaledImpl(GemmBlockScaledImpl{
      "cuda.GemmBlockScaled",
      MatchCudaBlockScaledGemmTarget,
      SelectBlockScaledGemmInst,
  });
  return true;
}

const bool cuda_gemm_blockscaled_registered = RegisterCudaGemmBlockScaled();

} // namespace

} // namespace cuda

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tl.tileop.tcgen05_gemm_blockscaled")
      .set_attr<OpBuilderFunc>(
          "TLOpBuilder",
          [](ffi::Array<Expr> args, OpAnnotations annotations) -> TileOperator {
            OpAnnotations ann = annotations;
            ann.Set("is_tcgen05", IntImm::Int32(1));
            return GemmBlockScaled(std::move(args), std::move(ann));
          },
          /*override=*/true)
      .set_attr<OpBlockAnnotationHandlerFunc>(
          kTLOpBlockAnnotationHandler,
          cuda::ApplyTcgen05BlockScaledBlockAnnotations,
          /*override=*/true)
      .set_attr(tvm::op_attr::kCallEffectKind, CallEffectKind::kOpaque,
                /*override=*/true)
      .expose();

  ffi::reflection::GlobalDef().def(
      "tl.get_tcgen5_blockscaled_instr_desc",
      [](int atom_m, int atom_n, ffi::AnyView a_dtype_arg,
         ffi::AnyView b_dtype_arg, bool a_is_k_major, bool b_is_k_major,
         int scale_in_a, int scale_in_b, int a_sf_id, int b_sf_id) {
        auto [a_dtype, a_tag] = cuda::ParseDtypeAndTag(a_dtype_arg);
        auto [b_dtype, b_tag] = cuda::ParseDtypeAndTag(b_dtype_arg);
        uint32_t desc = GetTCGEN5BlockScaledInstrDesc(
            atom_m, atom_n, a_dtype, b_dtype, a_is_k_major, b_is_k_major,
            scale_in_a, scale_in_b, a_sf_id, b_sf_id, a_tag, b_tag);
        return IntImm::Int64(static_cast<int64_t>(desc));
      });
}

} // namespace tl
} // namespace tvm
