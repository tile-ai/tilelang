/*!
 * \file tl/op/gemm_blockscaled.cc
 * \brief Common semantics and registration for block-scaled GEMM.
 */

#include "gemm_blockscaled.h"

#include <utility>
#include <vector>

#include <tvm/ffi/reflection/registry.h>
#include <tvm/runtime/logging.h>

#include "span_utils.h"
#include "op/tl_ops.h"
#include "support/printer_utils.h"
#include "utils.h"

namespace tvm {
namespace tl {

namespace {

std::vector<GemmBlockScaledImpl> &GemmBlockScaledImplRegistry() {
  static std::vector<GemmBlockScaledImpl> registry;
  return registry;
}

TileOperator
ApplyGemmBlockScaledBlockAnnotations(TileOperator op,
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

} // namespace

void RegisterGemmBlockScaledImpl(GemmBlockScaledImpl impl) {
  ICHECK(impl.name != nullptr);
  ICHECK(impl.match_target != nullptr);
  ICHECK(impl.select_inst != nullptr);
  GemmBlockScaledImplRegistry().push_back(impl);
}

const GemmBlockScaledImpl *ResolveGemmBlockScaledImpl(const Target &target) {
  const GemmBlockScaledImpl *matched = nullptr;
  for (const GemmBlockScaledImpl &impl : GemmBlockScaledImplRegistry()) {
    if (impl.match_target(target)) {
      ICHECK(matched == nullptr)
          << "tl.gemm_blockscaled found multiple target-specific "
             "implementations for "
          << target->str() << ": " << matched->name << " and " << impl.name;
      matched = &impl;
    }
  }
  return matched;
}

GemmBlockScaled::GemmBlockScaled(ffi::Array<Expr> args,
                                 OpAnnotations annotations) {
  ICHECK_EQ(args.size(), 16)
      << "tl.tileop.gemm_blockscaled expects the 13 dense GEMM slots followed "
         "by SFA, SFB and k_start, but got "
      << args.size() << " arguments.";
  auto node = ffi::make_object<GemmBlockScaledNode>();
  GemmNode::InitFromDenseArgs(node.get(), args, annotations);
  node->sfaRegion_ = NormalizeToBufferRegion(args[13]);
  node->sfbRegion_ = NormalizeToBufferRegion(args[14]);
  node->sfKStart_ = args[15].as_or_throw<PrimExpr>();
  ICHECK(node->sfaRegion_.defined() && node->sfbRegion_.defined())
      << "Block-scaled GEMM requires both SFA and SFB scale-factor regions.";
  data_ = std::move(node);
}

AccessRegions GemmBlockScaledNode::GetAccessRegions() const {
  AccessRegions result = GemmNode::GetAccessRegions();
  result.reads.push_back(sfaRegion_);
  result.reads.push_back(sfbRegion_);
  return result;
}

ffi::Array<TensorRegion>
GemmBlockScaledNode::GetReadBeforeWriteRegions() const {
  ffi::Array<TensorRegion> result = GemmNode::GetReadBeforeWriteRegions();
  result.push_back(sfaRegion_);
  result.push_back(sfbRegion_);
  return result;
}

TileOperator GemmBlockScaledNode::Clone() const {
  auto op = ffi::make_object<GemmBlockScaledNode>(*this);
  return GemmBlockScaled(op);
}

ffi::String GemmBlockScaledNode::GetGemmInstructionKey(int block_size,
                                                       Target target) const {
  const GemmBlockScaledImpl *impl = ResolveGemmBlockScaledImpl(target);
  if (impl == nullptr) {
    // Name the dense backend that owns this target so the message says which
    // backend lacks block-scaled support.
    LOG(FATAL) << "Block-scaled GEMM is not supported by the "
               << ResolveGemmImpl(target).name
               << " backend (target=" << target->str()
               << "); a dense GEMM lowering would silently drop the SFA/SFB "
                  "scale factors."
               << SpanHintSuffix({a_->loc, b_->loc, c_->loc});
  }
  return impl->select_inst(ffi::GetRef<GemmBlockScaled>(this), block_size,
                           target);
}

TIR_REGISTER_TL_TILE_OP(GemmBlockScaled, gemm_blockscaled)

TVM_FFI_STATIC_INIT_BLOCK() {
  OpDef("tl.tileop.gemm_blockscaled")
      .set_attr<OpBlockAnnotationHandlerFunc>(
          kTLOpBlockAnnotationHandler, ApplyGemmBlockScaledBlockAnnotations,
          /*override=*/true);
  GemmBlockScaledNode::RegisterReflection();
  RegisterMetadataDocTranslate<GemmBlockScaledNode>();
}

} // namespace tl
} // namespace tvm
