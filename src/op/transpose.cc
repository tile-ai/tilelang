/*!
 * \file tl/op/transpose.cc
 * \brief Transpose operator that swaps the final two axes using SIMT loops.
 */

#include "transpose.h"

#include <string>
#include <vector>

#include <dlpack/dlpack.h>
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

size_t SourceAxisForDestinationAxis(size_t dst_axis, size_t rank) {
  ICHECK(rank >= 2) << "Transpose requires at least two dimensions";
  if (dst_axis == rank - 2)
    return rank - 1;
  if (dst_axis == rank - 1)
    return rank - 2;
  return dst_axis;
}

std::vector<int> MakeSourceAxisToIterVarMap(Array<Range> ranges,
                                            size_t iv_count) {
  std::vector<int> source_axis_to_iv(ranges.size(), -1);
  size_t iv_idx = 0;
  for (size_t axis = 0; axis < ranges.size(); axis++) {
    if (prim::IsOne(ranges[axis]->extent))
      continue;
    source_axis_to_iv[axis] = static_cast<int>(iv_idx++);
  }
  ICHECK_EQ(iv_idx, iv_count)
      << "Transpose: source nontrivial dimensions (" << iv_idx
      << ") != iterator count (" << iv_count << ")";
  return source_axis_to_iv;
}

std::vector<TransposeImpl> &TransposeImplRegistry() {
  static std::vector<TransposeImpl> registry;
  return registry;
}

const TransposeImpl &ResolveTransposeImpl(Target target) {
  const auto &registry = TransposeImplRegistry();
  const TransposeImpl *matched_impl = nullptr;
  for (const TransposeImpl &impl : registry) {
    if (impl.match_target(target)) {
      ICHECK(matched_impl == nullptr)
          << "tl.transpose found multiple target-specific implementations for "
          << target->str() << ": " << matched_impl->name << " and "
          << impl.name;
      matched_impl = &impl;
    }
  }
  ICHECK(matched_impl != nullptr)
      << "tl.transpose requires a target-specific implementation, but no "
         "transpose implementation is registered for "
      << target->str();
  return *matched_impl;
}

} // namespace

void RegisterTransposeImpl(TransposeImpl impl) {
  ICHECK(impl.name != nullptr);
  ICHECK(impl.match_target != nullptr);
  ICHECK(impl.lower != nullptr);
  TransposeImplRegistry().push_back(impl);
}

Transpose::Transpose(Array<Expr> args, OpAnnotations annotations) {
  ObjectPtr<TransposeNode> node = make_object<TransposeNode>();
  auto src_access = NormalizeToAccessRegion(args[0], kAccessRead);
  auto dst_access = NormalizeToAccessRegion(args[1], kAccessWrite);
  node->src = src_access.region->source.as_or_throw<tirx::TensorVar>();
  node->dst = dst_access.region->source.as_or_throw<tirx::TensorVar>();
  node->src_range = src_access.region->region;
  node->dst_range = dst_access.region->region;
  node->SetAccessRegions({src_access, dst_access});
  data_ = std::move(node);
}

TileOperator TransposeNode::Clone() const {
  auto op = make_object<TransposeNode>(*this);
  return Transpose(op);
}

LoopVarRanges TransposeNode::MakeIterVars() const {
  // Use src_range as the iteration domain (src is the "inner" side).
  LoopVarRanges loop_vars;
  size_t idx = 0;
  for (size_t i = 0; i < src_range.size(); i++) {
    if (prim::IsOne(src_range[i]->extent))
      continue;
    PrimVar var(std::string{static_cast<char>('i' + idx)},
                src_range[i]->extent.ty());
    idx++;
    loop_vars.emplace_back(
        var, Range::FromMinExtent(MakeZero(var.ty()), src_range[i]->extent));
  }
  return loop_vars;
}

Array<PrimExpr> TransposeNode::MakeIndices(const LoopVarRanges &ivs,
                                           int src_dst) const {
  Array<PrimExpr> indices;
  Array<Range> ranges = src_dst == 0 ? src_range : dst_range;

  if (src_dst == 1) {
    ICHECK_EQ(src_range.size(), ranges.size())
        << "Transpose source and destination ranks must match";
    std::vector<int> source_axis_to_iv =
        MakeSourceAxisToIterVarMap(src_range, ivs.size());
    for (size_t dst_axis = 0; dst_axis < ranges.size(); dst_axis++) {
      size_t src_axis = SourceAxisForDestinationAxis(dst_axis, ranges.size());
      int iv_idx = source_axis_to_iv[src_axis];
      if (iv_idx < 0)
        indices.push_back(ranges[dst_axis]->begin);
      else
        indices.push_back(ranges[dst_axis]->begin + ivs[iv_idx].first);
    }
  } else {
    // Source: direct mapping.
    size_t idx = 0;
    for (size_t i = 0; i < ranges.size(); i++) {
      if (prim::IsOne(ranges[i]->extent))
        indices.push_back(ranges[i]->begin);
      else {
        indices.push_back(ranges[i]->begin + ivs[idx].first);
        idx++;
      }
    }
    ICHECK(idx == ivs.size())
        << "idx = " << idx << ", ivs.size() = " << ivs.size()
        << " src name = " << src->name << ", dst name = " << dst->name;
  }
  return indices;
}

Optional<PrimExpr>
TransposeNode::MakePredicate(AnalyzerContext *analyzer,
                             const Array<PrimExpr> &indices,
                             const Array<PrimExpr> &extents) const {
  Array<PrimExpr> cond_list;
  ICHECK_EQ(indices.size(), extents.size())
      << "Transpose index rank (" << indices.size()
      << ") must match buffer rank (" << extents.size() << ")";
  for (size_t i = 0; i < indices.size(); i++) {
    PrimExpr cond = indices[i] < extents[i];
    if (!analyzer->CanProve(cond, sym::ProofStrength::kSymbolicBound)) {
      cond_list.push_back(cond);
    }
    cond = indices[i] >= MakeZero(indices[i].ty());
    if (!analyzer->CanProve(cond, sym::ProofStrength::kSymbolicBound)) {
      cond_list.push_back(cond);
    }
  }
  if (cond_list.empty())
    return std::nullopt;
  PrimExpr cond = cond_list[0];
  for (size_t i = 1; i < cond_list.size(); i++)
    cond = prim::And(cond, cond_list[i]);
  return cond;
}

For TransposeNode::MakeSIMTLoop(AnalyzerContext *analyzer) const {
  LoopVarRanges loop_vars = MakeIterVars();
  bool is_scalar = loop_vars.empty();

  for (const auto &[var, dom] : loop_vars)
    analyzer->Bind(var, dom);

  Array<PrimExpr> src_indices = MakeIndices(loop_vars, 0);
  Array<PrimExpr> dst_indices = MakeIndices(loop_vars, 1);

  Optional<PrimExpr> src_predicate =
      MakePredicate(analyzer, src_indices, src.shape());
  Optional<PrimExpr> dst_predicate =
      MakePredicate(analyzer, dst_indices, dst.shape());

  PrimExpr value = TensorLoad(src, src_indices);
  if (src.dtype() != dst.dtype())
    value = prim::cast(value, dst.dtype());
  if (src_predicate.has_value())
    value = tvm::if_then_else(src_predicate.value(), value,
                              MakeZero(dst.dtype()));

  Stmt body = TensorStore(dst, dst_indices, value);
  if (dst_predicate.has_value())
    body = If(dst_predicate.value(), SeqStmt({body}));
  if (is_scalar) {
    PrimVar i_var("i", PrimType::Int(32));
    return For(i_var, IntImm::Int32(0), IntImm::Int32(1), IntImm::Int32(1),
               ForKind::kDefault, SeqStmt({body}));
  }

  for (int i = static_cast<int>(loop_vars.size()) - 1; i >= 0; i--) {
    const PrimVar &var = loop_vars[i].first;
    const Range &dom = loop_vars[i].second;
    body = For(var, MakeZero(var.ty()), dom->extent, MakeOne(var.ty()),
               ForKind::kParallel, SeqStmt({body}));
  }
  return body.as_or_throw<For>();
}

Stmt TransposeNode::Lower(const LowerArgs &lower_args,
                          AnalyzerContext *analyzer) const {
  return ResolveTransposeImpl(lower_args.target)
      .lower(*this, lower_args, analyzer);
}

LayoutMap TransposeNode::InferLayout(const LayoutInferArgs &layout_args,
                                     InferLevel level) const {
  // Transpose always uses SIMT loops; no special layout inference needed.
  return {};
}

TIR_REGISTER_TL_TILE_OP(Transpose, transpose)

TVM_FFI_STATIC_INIT_BLOCK() {
  TransposeNode::RegisterReflection();
  RegisterMetadataDocTranslate<TransposeNode>();
}

} // namespace tl
} // namespace tvm
