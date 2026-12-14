/*!
 * \file tl/op/fill.cc
 *
 * Define element-wise fill operator.
 */

#include "fill.h"

#include <string>
#include <vector>

#include <tvm/ir/prim/op.h>

#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "support/printer_utils.h"
#include "utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

std::vector<FillImpl> &FillImplRegistry() {
  static std::vector<FillImpl> registry;
  return registry;
}

const FillImpl &ResolveFillImpl(Target target) {
  const auto &registry = FillImplRegistry();
  const FillImpl *matched_impl = nullptr;
  for (const FillImpl &impl : registry) {
    if (impl.match_target(target)) {
      ICHECK(matched_impl == nullptr)
          << "tl.fill found multiple target-specific implementations for "
          << target->str() << ": " << matched_impl->name << " and "
          << impl.name;
      matched_impl = &impl;
    }
  }
  ICHECK(matched_impl != nullptr)
      << "tl.fill requires a target-specific implementation, but no fill "
         "implementation is registered for "
      << target->str();
  return *matched_impl;
}

} // namespace

void RegisterFillImpl(FillImpl impl) {
  ICHECK(impl.name != nullptr);
  ICHECK(impl.match_target != nullptr);
  ICHECK(impl.lower != nullptr);
  FillImplRegistry().push_back(impl);
}

Fill::Fill(Array<Expr> args, OpAnnotations annotations) {
  ObjectPtr<FillNode> node = make_object<FillNode>();

  AccessRegion dst_access = NormalizeToAccessRegion(args[0], kAccessWrite);
  node->dst = dst_access.region->source.as_or_throw<tirx::TensorVar>();
  node->region = dst_access.region->region;
  node->SetAccessRegions({dst_access});

  PrimExpr val = args[1].as_or_throw<PrimExpr>();
  if (val.ty() != node->dst.dtype()) {
    node->value = prim::cast(val, node->dst.dtype());
  } else {
    node->value = val;
  }

  Array<PrimExpr> dst_shape = node->dst.shape();
  ICHECK(node->region.size() == dst_shape.size())
      << "region size = " << node->region.size() << " != " << dst_shape.size();
  for (size_t i = 0; i < node->region.size(); i++) {
    // Bound check if region is static. The region comes from the TileLang
    // program under compilation, so a region that does not fit is a frontend
    // validation failure rather than an internal invariant.
    if (auto min_opt = AsConstInt(node->region[i]->begin)) {
      int64_t min = *min_opt;
      CHECK(min >= 0, ValueError) << "region[" << i << "] = " << min << " < 0";
    }
    if (auto extent_opt = AsConstInt(node->region[i]->extent)) {
      // Only perform the upper-bound check when the destination shape
      // extent is also statically known. If the shape is symbolic (e.g., Var),
      // skip this static check to avoid invalid downcasts.
      if (auto shape_opt = AsConstInt(dst_shape[i])) {
        CHECK(*extent_opt <= *shape_opt, ValueError)
            << "region[" << i << "] = " << *extent_opt << " > " << dst_shape[i];
        // `extent <= shape` only bounds a region anchored at the start of the
        // buffer. A sliced region may start further in, so its end is what has
        // to fit: `As[6:12]` into a shape-8 buffer has a legal extent and still
        // writes four elements past the end.
        if (auto min_opt = AsConstInt(node->region[i]->begin)) {
          CHECK(*min_opt + *extent_opt <= *shape_opt, ValueError)
              << "region[" << i << "] = [" << *min_opt << ", "
              << *min_opt + *extent_opt << ") exceeds " << dst_shape[i];
        }
      }
    }
  }
  data_ = std::move(node);
}

TileOperator FillNode::Clone() const {
  auto op = make_object<FillNode>(*this);
  return Fill(op);
}

For FillNode::MakeSIMTLoop(AnalyzerContext *analyzer) const {
  int ndim = static_cast<int>(dst.shape().size());
  LoopVarRanges loop_vars;
  Array<PrimExpr> dst_indices;
  for (int i = 0; i < ndim; i++) {
    PrimVar var(std::string{static_cast<char>('i' + i)},
                region[i]->extent.ty());
    loop_vars.emplace_back(var, region[i]);
    // Offset the loop induction variable by region begin to honor sliced
    // regions.
    dst_indices.push_back(region[i]->begin + var);
  }
  Stmt body = TensorStore(dst, dst_indices, value);
  for (int i = ndim - 1; i >= 0; i--) {
    const PrimVar &var = loop_vars[i].first;
    const Range &dom = loop_vars[i].second;
    body = For(var, MakeZero(var.ty()), dom->extent, MakeOne(var.ty()),
               ForKind::kParallel, SeqStmt({body}));
  }
  return body.as_or_throw<For>();
}

Stmt FillNode::Lower(const LowerArgs &lower_args,
                     AnalyzerContext *analyzer) const {
  return ResolveFillImpl(lower_args.target).lower(*this, lower_args, analyzer);
}

LayoutMap FillNode::InferLayout(const LayoutInferArgs &layout_args,
                                InferLevel level) const {
  return {};
}

TIR_REGISTER_TL_TILE_OP(Fill, fill)

TVM_FFI_STATIC_INIT_BLOCK() {
  FillNode::RegisterReflection();
  RegisterMetadataDocTranslate<FillNode>();
}

} // namespace tl
} // namespace tvm
