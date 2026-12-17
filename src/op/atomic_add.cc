/*!
 * \file tl/op/atomic_add.cc
 *
 * Define atomic add tile operator.
 */

#include "./atomic_add.h"

#include <vector>

#include "builtin.h"
#include "support/check.h"
#include "support/printer_utils.h"
#include "utils.h"

namespace tvm {
namespace tl {

using namespace tirx;

namespace {

std::vector<AtomicAddImpl> &AtomicAddImplRegistry() {
  static std::vector<AtomicAddImpl> registry;
  return registry;
}

const AtomicAddImpl &ResolveAtomicAddImpl(Target target) {
  const auto &registry = AtomicAddImplRegistry();
  const AtomicAddImpl *matched_impl = nullptr;
  for (const AtomicAddImpl &impl : registry) {
    if (impl.match_target(target)) {
      ICHECK(matched_impl == nullptr)
          << "tl.atomic_add found multiple target-specific implementations for "
          << target->str() << ": " << matched_impl->name << " and "
          << impl.name;
      matched_impl = &impl;
    }
  }
  ICHECK(matched_impl != nullptr)
      << "tl.atomic_add requires a target-specific implementation, but no "
         "atomic_add implementation is registered for "
      << target->str();
  return *matched_impl;
}

} // namespace

void RegisterAtomicAddImpl(AtomicAddImpl impl) {
  ICHECK(impl.name != nullptr);
  ICHECK(impl.match_target != nullptr);
  ICHECK(impl.infer_layout != nullptr);
  ICHECK(impl.lower != nullptr);
  AtomicAddImplRegistry().push_back(impl);
}

AtomicAdd::AtomicAdd(ffi::Array<Expr> args, OpAnnotations annotations) {
  ICHECK(args.size() >= 2)
      << "AtomicAdd expects at least 2 arguments (src, dst), got "
      << args.size();
  ffi::ObjectPtr<AtomicAddNode> node = tvm::ffi::make_object<AtomicAddNode>();
  std::vector<AccessRegion> access_regions;

  if (IsBufferLikeExpr(args[0])) {
    auto src_access = NormalizeToAccessRegion(args[0], kAccessRead);
    node->src = src_access.region->source.as_or_throw<tirx::TensorVar>();
    node->src_range = src_access.region->region;
    access_regions.push_back(std::move(src_access));
  } else {
    node->src_value = args[0].as_or_throw<PrimExpr>();
  }

  auto dst_access = NormalizeToAccessRegion(args[1], kAccessReadWrite);
  dst_access.access_mask = kAccessReadWrite;
  node->dst = dst_access.region->source.as_or_throw<tirx::TensorVar>();
  node->dst_range = dst_access.region->region;
  access_regions.push_back(std::move(dst_access));
  node->SetAccessRegions(std::move(access_regions));

  node->annotations = std::move(annotations);
  data_ = std::move(node);
}

TileOperator AtomicAddNode::Clone() const {
  auto op = tvm::ffi::make_object<AtomicAddNode>(*this);
  if (par_op_.defined()) {
    op->par_op_ = par_op_->Clone().as_or_throw<ParallelOp>();
  }
  return AtomicAdd(op);
}

const Op &AtomicAddNode::GetElemOp() const { return atomic_add_elem_op(); }

LayoutMap AtomicAddNode::InferLayout(const LayoutInferArgs &layout_args,
                                     InferLevel level) const {
  return ResolveAtomicAddImpl(layout_args.target)
      .infer_layout(*this, layout_args, level);
}

Stmt AtomicAddNode::Lower(const LowerArgs &lower_args,
                          AnalyzerContext *analyzer) const {
  return ResolveAtomicAddImpl(lower_args.target)
      .lower(*this, lower_args, analyzer);
}

TIR_REGISTER_TL_TILE_OP(AtomicAdd, atomicadd)

TVM_FFI_STATIC_INIT_BLOCK() {
  AtomicAddNode::RegisterReflection();
  RegisterMetadataDocTranslate<AtomicAddNode>();
}

} // namespace tl
} // namespace tvm
