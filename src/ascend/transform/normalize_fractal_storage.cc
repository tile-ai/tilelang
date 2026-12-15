/*!
 * \file normalize_fractal_storage.cc
 * \brief Normalize Cube storage and aliases before OOB handling and scheduling.
 *
 * This pass does not initialize the added padding. Copy/compute operations
 * must honor valid regions and their own padding requirements; consumers must
 * not assume all padded elements are zero.
 */
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/type.h>
#include <tvm/sym/analyzer.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/stmt_functor_with_constraint_context.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>
#include <unordered_map>
#include <unordered_set>

#include "ascend/layout/ascend_layouts.h"
#include "ascend/op/ascend_mte_plan.h"
#include "ascend/op/copy.h"
#include "ascend/op/utils.h"
#include "ascend/transform/attr.h"
#include "ascend/transform/auto_schedule/multi_buffer.h"
#include "ascend/transform/buffer_addresses.h"
#include "ascend/transform/buffer_alias.h"
#include "ascend/transform/buffer_version.h"
#include "op/builtin.h"
#include "op/copy.h"
#include "op/operator.h"
#include "op/tl_ops.h"
#include "op/utils.h"
#include "support/analyzer_context.h"
#include "support/prim_expr_utils.h"
#include "transform/common/access_ptr_utils.h"
#include "transform/common/attr.h"
#include "transform/common/stmt_attr_utils.h"

namespace tvm {
namespace tl {
using namespace ffi;
using namespace tirx;
namespace {

ffi::Optional<Var> ResolvePointerRootFromExpr(
    const Expr &expr,
    const std::unordered_map<const VarObj *, Var> &storage_roots) {
  if (auto var = expr.as<Var>()) {
    auto it = storage_roots.find(var.value().get());
    if (it != storage_roots.end()) {
      return it->second;
    }
    return var.value();
  }
  if (const auto *call = expr.as<CallObj>()) {
    if ((call->op.same_as(tirx::tensor_data_ptr_op()) ||
         call->op.same_as(tirx::reinterpret_op()) ||
         call->op.same_as(tirx::ptr_byte_offset_op()) ||
         call->op.same_as(tirx::handle_add_byte_offset_op())) &&
        !call->args.empty()) {
      return ResolvePointerRootFromExpr(call->args[0], storage_roots);
    }
    if (call->op.same_as(tirx::address_of_op()) && !call->args.empty()) {
      if (const auto *load = call->args[0].as<TensorLoadObj>()) {
        return ResolvePointerRootFromExpr(load->source, storage_roots);
      }
      return ResolvePointerRootFromExpr(call->args[0], storage_roots);
    }
  }
  return std::nullopt;
}

class BufferCollector : public StmtExprVisitor {
public:
  Map<Var, TensorVar> owners;
  LayoutMap layouts;
  std::unordered_map<const VarObj *, Var> storage_roots;
  std::unordered_set<TensorVar, ObjectPtrHash, ObjectPtrEqual> buffers;
  std::unordered_set<TensorVar, ObjectPtrHash, ObjectPtrEqual> used_buffers;

  void CollectFunction(const tirx::Function &func) {
    for (const Var &param : func->params) {
      if (auto tv = param.as<TensorVar>()) {
        buffers.insert(tv.value());
        owners.Set(tv.value(), tv.value());
        storage_roots.emplace(tv.value().get(), tv.value());
      }
    }
    if (auto value = func->GetAttr<LayoutMap>(attr::kLayoutMap)) {
      MergeLayoutMap(value.value());
    }
    Visit(func->body);
  }

  Var GetStorageRoot(const TensorVar &tv) const {
    auto it = storage_roots.find(tv.get());
    if (it != storage_roots.end()) {
      return it->second;
    }
    return tv;
  }

private:
  void MergeLayoutMap(const LayoutMap &layout_map) {
    for (const auto &[buffer, layout] : layout_map) {
      if (auto previous = layouts.Get(buffer)) {
        ICHECK(previous.value()->IsEqual(layout.get()))
            << "Conflicting layouts for " << buffer->name;
      }
      layouts.Set(buffer, layout);
      buffers.insert(buffer);
    }
  }

  Optional<VisitInterrupt> Visit_(const BindObj *op) final {
    if (auto tv = op->var.as<TensorVar>()) {
      buffers.insert(tv.value());
      if (const auto *call = op->value.as<CallObj>()) {
        if (call->op.same_as(tirx::alloc_tensor_op())) {
          owners.Set(tv.value(), tv.value());
          storage_roots.emplace(tv.value().get(), tv.value());
        } else if (call->op.same_as(tirx::decl_tensor_op())) {
          if (!call->args.empty()) {
            if (auto root =
                    ResolvePointerRootFromExpr(call->args[0], storage_roots)) {
              storage_roots.emplace(tv.value().get(), root.value());
            }
          }
          // Skip descending into decl_tensor args so raw pointer projections do
          // not falsely count as accesses when checking unused owners.
          return std::nullopt;
        }
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const TensorLoadObj *op) final {
    if (auto tv = op->source.as<TensorVar>()) {
      buffers.insert(tv.value());
      used_buffers.insert(tv.value());
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const TensorStoreObj *op) final {
    if (auto tv = op->dest.as<TensorVar>()) {
      buffers.insert(tv.value());
      used_buffers.insert(tv.value());
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const TensorRegionObj *op) final {
    if (auto tv = op->source.as<TensorVar>()) {
      buffers.insert(tv.value());
      used_buffers.insert(tv.value());
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const CallObj *op) final {
    if (op->op.same_as(tl::region())) {
      TensorRegion tr = NormalizeToBufferRegion(GetRef<Call>(op));
      if (auto tv = tr->source.as<TensorVar>()) {
        buffers.insert(tv.value());
        used_buffers.insert(tv.value());
      }
    } else if (op->op.same_as(tl::access_ptr()) && !op->args.empty()) {
      if (const auto *load = op->args[0].as<TensorLoadObj>()) {
        if (auto tv = load->source.as<TensorVar>()) {
          buffers.insert(tv.value());
          used_buffers.insert(tv.value());
        }
      }
    } else if ((op->op.same_as(tirx::masked_load_op()) ||
                op->op.same_as(tirx::masked_store_op())) &&
               !op->args.empty()) {
      if (auto root = ResolvePointerRootFromExpr(op->args[0], storage_roots)) {
        if (auto tv = root.value().as<TensorVar>()) {
          buffers.insert(tv.value());
          used_buffers.insert(tv.value());
        }
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    if (op->attrs.defined()) {
      if (auto value = op->attrs->dict.Get(attr::kLayoutMap)) {
        MergeLayoutMap(value.value().cast<LayoutMap>());
      }
    }
    return StmtExprVisitor::Visit_(op);
  }
};

// Layouts and padded matrix coordinates belong to each TensorVar. The storage
// root Var identifies the underlying allocation, whose physical size must agree
// across views. GM/UB and compact NZ geometry are untouched.
class FractalStorageNormalizer : public StmtExprMutatorWithConstraintContext {
public:
  static tirx::Function Rewrite(tirx::Function func) {
    auto collector = make_object<BufferCollector>();
    collector->CollectFunction(func);
    AnalyzerContext analyzer_ctx;
    auto rewriter =
        make_object<FractalStorageNormalizer>(collector->storage_roots);
    for (const Var &param : func->params) {
      if (auto tv = param.as<TensorVar>()) {
        for (const PrimExpr &dim : tv.value().shape()) {
          PrimExpr nonneg = dim >= MakeConst(dim.ty(), 0);
          analyzer_ctx.EnterConstraint(nonneg);
          rewriter->constraints->Append(sym::PredicateConstraint(nonneg));
        }
      }
    }
    rewriter->layouts_ = collector->layouts;
    for (const auto &[buffer, layout] : collector->layouts) {
      Var root = collector->GetStorageRoot(buffer);
      if (!IsAscendFractalLayout(layout) ||
          !(IsL1Buffer(buffer) || IsL0ABuffer(buffer) || IsL0BBuffer(buffer) ||
            IsL0CBuffer(buffer)) ||
          !collector->owners.count(root))
        continue;
      auto views =
          rewriter->matrix_views_.Get(root).value_or(Array<TensorVar>{});
      views.push_back(buffer);
      rewriter->matrix_views_.Set(root, views);
    }
    Map<Var, PrimExpr> storage_bits;
    for (const auto &[var, owner] : collector->owners) {
      if (collector->layouts.count(owner) ||
          rewriter->matrix_views_.count(var) || IsFragmentBuffer(owner))
        continue;
      // An unannotated memory owner keeps its ordinary allocation size.
      // A view annotation must not silently enlarge that storage.
      PrimExpr bits = MakeConst(PrimType::Int(64),
                                owner.dtype().bits() * owner.dtype().lanes());
      for (const PrimExpr &extent : owner.shape())
        bits = bits * prim::cast(extent, PrimType::Int(64));
      storage_bits.Set(var, bits);
    }
    for (const TensorVar &buffer : collector->buffers) {
      Var root = collector->GetStorageRoot(buffer);
      if (auto views = rewriter->matrix_views_.Get(root)) {
        TensorVar matrix = rewriter->FindMatrixView_(
            buffer, views.value(), collector->used_buffers.count(buffer),
            &analyzer_ctx);
        ICHECK(!collector->used_buffers.count(buffer) ||
               buffer.dtype() == matrix.dtype())
            << "Cube alias accesses must use the canonical operand dtype: "
            << buffer->name << " has " << buffer.dtype() << ", expected "
            << matrix.dtype();
        rewriter->RegisterBuffer_(buffer, matrix, collector->layouts[matrix],
                                  &analyzer_ctx);
      }
      TensorVar padded = rewriter->buffers_.Get(buffer).value_or(buffer);
      Optional<Layout> layout = rewriter->layouts_.Get(padded);
      if (!collector->owners.count(root) || !layout.has_value() ||
          layout.value().as<FragmentNode>())
        continue;
      PrimExpr bits = MakeConst(PrimType::Int(64),
                                padded.dtype().bits() * padded.dtype().lanes());
      for (const PrimExpr &extent : layout.value()->OutputShape())
        bits = bits * prim::cast(extent, PrimType::Int(64));
      if (auto previous = storage_bits.Get(root))
        ICHECK(analyzer_ctx.CanProveEqual(previous.value(), bits))
            << "Buffer views sharing storage require equal physical sizes "
               "including padding: "
            << root->name;
      storage_bits.Set(root, bits);
    }
    if (rewriter->buffers_.empty())
      return func;
    Stmt new_body = rewriter->Mutate(func->body, InplaceMode::kDisallow)
                        .ValueOrUnchanged(func->body);
    auto *f_ptr = func.CopyOnWrite();
    f_ptr->body = std::move(new_body);
    if (f_ptr->attrs.defined()) {
      f_ptr->attrs = rewriter->RemapAttrs_(f_ptr->attrs);
    }
    return func;
  }

  explicit FractalStorageNormalizer(
      std::unordered_map<const VarObj *, Var> storage_roots)
      : storage_roots_(std::move(storage_roots)) {}

private:
  using Parent = StmtExprMutatorWithConstraintContext;

  AnalyzerContext MakeAnalyzerContext() const {
    return AnalyzerContext(this->constraints);
  }

  TensorVar FindMatrixView_(const TensorVar &buffer,
                            const Array<TensorVar> &views, bool accessed,
                            AnalyzerContext *analyzer) {
    ICHECK_EQ(buffer.dtype().bits(), views[0].dtype().bits())
        << "Cube aliases must preserve element width: " << buffer->name
        << " has dtype " << buffer.dtype();
    Optional<Layout> layout = layouts_.Get(buffer);
    if (layout.has_value() && IsAscendFractalLayout(layout.value()))
      return buffer;
    ICHECK(layout.has_value() || !accessed)
        << "Cube view " << buffer->name
        << " needs its own layout; annotate this view explicitly";
    Optional<TensorVar> matrix;
    for (const TensorVar &view : views) {
      Layout candidate = layouts_[view]->Reshape(buffer.shape(), analyzer);
      if (layout.has_value() && !layout.value()->IsEqual(candidate.get()))
        continue;
      if (!matrix.has_value())
        matrix = view;
      // An unused owner only supplies allocation geometry. Accessed views
      // must supply their own layout or receive one from their TileOps.
      break;
    }
    ICHECK(matrix.has_value())
        << "Cube view layout must be a reshape of a canonical matrix layout: "
        << buffer->name;
    return matrix.value();
  }

  void RegisterBuffer_(const TensorVar &buffer, const TensorVar &matrix,
                       const Layout &layout, AnalyzerContext *analyzer) {
    ICHECK_EQ(buffer.dtype().lanes(), 1);
    auto pattern = tirx::MatchShapeStridePattern(buffer.ty());
    ICHECK(pattern.has_value() &&
           analyzer->CanProveEqual(pattern.value().get<2>(), 0))
        << "Ascend fractal buffers require a zero base and strided layout";
    const Array<PrimExpr> &strides = pattern.value().get<1>();
    if (!strides.empty()) {
      ICHECK_EQ(strides.size(), buffer.shape().size());
      PrimExpr stride = MakeOne(buffer.ty()->DefaultIndexType());
      for (int i = static_cast<int>(buffer.shape().size()) - 1; i >= 0; --i) {
        ICHECK(analyzer->CanProveEqual(buffer.shape()[i], 1) ||
               analyzer->CanProveEqual(strides[i], stride))
            << "Cube aliases require dense logical strides: " << buffer->name;
        stride = stride * buffer.shape()[i];
      }
    }
    Array<PrimVar> vars = MakeLayoutVars(matrix.shape().size());
    Array<PrimExpr> identity;
    identity.reserve(vars.size());
    for (const PrimVar &v : vars)
      identity.push_back(v);
    logical_maps_.Set(buffer, Layout(matrix.shape(), vars, identity)
                                  ->Reshape(buffer.shape(), analyzer));
    AscendFractalLayoutInfo info;
    ICHECK(TryExtractAscendFractalLayout(layout, matrix, &info));
    Array<PrimExpr> shape = matrix.shape();
    for (size_t axis = shape.size() - 2; axis < shape.size(); ++axis) {
      bool is_row = axis == shape.size() - 2;
      PrimExpr align = (is_row == (info.c0_axis == LogicalAxis::kRow))
                           ? info.c0
                           : info.row_frac;
      shape.Set(axis, analyzer->Simplify(
                          floordiv(shape[axis] + align - 1, align) * align));
    }
    // Preserve each view and the allocation owner's properties. An unused
    // equal-width backing allocation may adopt the operand dtype.
    TensorVar padded = buffer;
    if (!StructuralEqual()(padded.shape(), shape) ||
        padded.ty()->layout.has_value() || padded.dtype() != matrix.dtype()) {
      TensorType padded_ty(shape, matrix.dtype(), buffer.scope(),
                           buffer.ty()->data_alignment, std::nullopt,
                           buffer->loc);
      padded = TensorVar(buffer->name, padded_ty, buffer->loc);
      remapped_vars_.emplace(buffer.get(), padded);
    }
    Layout padded_layout;
    switch (info.kind) {
    case AscendFractalKind::kMajorK:
      padded_layout = MakeAscendMajorKLayout(padded);
      break;
    case AscendFractalKind::kMajorMN:
      padded_layout = MakeAscendMajorMNLayout(padded);
      break;
    case AscendFractalKind::kL0C:
      padded_layout = MakeAscendL0CLayout(padded);
      break;
    case AscendFractalKind::kSF:
      padded_layout = MakeAscendSFLayout(padded);
      break;
    }
    buffers_.Set(buffer, padded);
    logical_shapes_.Set(buffer, matrix.shape());
    layouts_.Set(padded, padded_layout);
  }

  Array<PrimExpr> RewriteIndices_(const TensorVar &buffer,
                                  const Array<PrimExpr> &indices,
                                  InplaceMode mode) {
    AnalyzerContext analyzer_ctx = MakeAnalyzerContext();
    Array<PrimExpr> rewritten = indices.Map([&](const PrimExpr &index) {
      return Mutate(index, mode).ValueOrUnchanged(index);
    });
    if (auto layout = logical_maps_.Get(buffer)) {
      return layout.value()->Forward(rewritten).Map(
          [&](const PrimExpr &index) { return analyzer_ctx.Simplify(index); });
    }
    return rewritten;
  }

  TensorRegion RewriteRegion_(const TensorRegion &region, InplaceMode mode) {
    AnalyzerContext analyzer_ctx = MakeAnalyzerContext();
    TensorVar buffer = region->source.as_or_throw<TensorVar>();
    Array<Range> ranges = region->region.Map([&](const Range &range) {
      PrimExpr begin =
          Mutate(range->begin, mode).ValueOrUnchanged(range->begin);
      PrimExpr extent =
          Mutate(range->extent, mode).ValueOrUnchanged(range->extent);
      return Range::FromMinExtent(std::move(begin), std::move(extent),
                                  range->loc);
    });
    if (!buffers_.count(buffer))
      return TensorRegion(buffer, ranges, region->ty, region->loc);
    if (!StructuralEqual()(buffer.shape(), logical_shapes_[buffer])) {
      // A dense reshape is injective only while trailing region extents do
      // not wrap across the original view's strides. Otherwise equal bounding
      // box volume alone can hide duplicated logical elements.
      for (size_t i = 1; i < ranges.size(); ++i)
        ICHECK(analyzer_ctx.CanProve(ranges[i]->extent <= buffer.shape()[i]))
            << "Cube region crosses an original reshape axis: " << region;
      Array<Range> mapped = logical_maps_[buffer]->MapRegionBounds(ranges);
      PrimExpr old_size = MakeConst(PrimType::Int(64), 1);
      PrimExpr new_size = MakeConst(PrimType::Int(64), 1);
      for (const Range &range : ranges)
        old_size = old_size * prim::cast(range->extent, PrimType::Int(64));
      for (const Range &range : mapped)
        new_size = new_size * prim::cast(range->extent, PrimType::Int(64));
      // A bounding box with holes cannot replace a tile operation's region.
      ICHECK(analyzer_ctx.CanProveEqual(old_size, new_size))
          << "Reshaped Cube region is not a contiguous rectangular matrix: "
          << region;
      ranges = mapped;
    }
    return TensorRegion(buffers_[buffer], ranges, region->ty, region->loc);
  }

  Expr MakeRegion_(const TensorRegion &region, const Expr &original) {
    if (original.as<TensorRegionObj>()) {
      return region;
    }
    if (const auto *call = original.as<CallObj>();
        call != nullptr && call->op.same_as(tl::region())) {
      Array<PrimExpr> mins;
      mins.reserve(region->region.size());
      for (const Range &range : region->region)
        mins.push_back(range->begin);
      Array<Expr> args{TensorLoad(region->source, mins), call->args[1]};
      for (const Range &range : region->region)
        args.push_back(range->extent);
      return Call(call->ty, call->op, std::move(args), call->attrs,
                  call->ty_args, call->loc);
    }
    return region;
  }

  Call NormalizeL0Copy_(Call call) {
    AnalyzerContext analyzer_ctx = MakeAnalyzerContext();
    AscendCopy copy(call->args, GetCallAnnotations(call.get()));
    for (const auto &ranges : {copy->src_range, copy->dst_range})
      for (const Range &range : ranges)
        if (analyzer_ctx.CanProve(range->extent <= 0))
          return call;
    TensorRegion source{UnsafeInit{}};
    Optional<TensorRegion> destination;
    Optional<PrimExpr> pitch;
    if (IsL0SFBuffer(copy->dst)) {
      // SF handles carry the effective shape of their bound data tile and
      // have no independent storage. Only the L1 source is a transfer region.
      source =
          ascend::GetL1ToL0SFSourceRegion(*copy.get(), layouts_, &analyzer_ctx);
    } else {
      auto regions =
          ascend::GetL1ToL0CopyRegions(*copy.get(), layouts_, &analyzer_ctx);
      source = regions.source;
      destination = regions.destination;
      pitch = regions.pitch;
    }
    Array<Expr> args = call->args;
    OpAnnotations annos = GetCallAnnotations(call.get());
    args.Set(0, MakeRegion_(source, args[0]));
    if (destination.has_value()) {
      args.Set(1, MakeRegion_(destination.value(), args[1]));
      // Preserve the original compact pitch if the destination was larger
      // than the actual transfer. This also makes repeated normalization
      // stable.
      AscendFractalRegionInfo normalized;
      ICHECK(TryExtractAscendFractalRegion(
          layouts_[copy->dst], destination.value()->region, &normalized));
      if (!analyzer_ctx.CanProveEqual(normalized.outer1->extent,
                                      pitch.value())) {
        annos.Set("l0_pitch", pitch.value());
      }
    }
    return Call(call->ty, call->op, std::move(args), MakeCallAttrs(annos),
                call->ty_args, call->loc);
  }

  Call NormalizeFixpipeCopy_(Call call) {
    constexpr int kFixpipeAlignmentBytes = 32;
    AnalyzerContext analyzer_ctx = MakeAnalyzerContext();
    AscendCopy rewritten(call->args, GetCallAnnotations(call.get()));
    // NZ output has a panel pitch and whole-column-panel requirements, not
    // ND's row pitch and 32-byte row padding. Copy lowering validates it.
    if (auto layout = layouts_.Get(rewritten->dst);
        layout && IsAscendFractalLayout(layout.value()))
      return call;
    ICHECK_GE(rewritten->src_range.size(), 2U);
    ICHECK_EQ(rewritten->src_range.size(), rewritten->src.shape().size());
    // Lowering skips the DMA if any source or destination extent is
    // nonpositive.
    for (const Array<Range> &ranges :
         {rewritten->src_range, rewritten->dst_range}) {
      for (const Range &range : ranges) {
        if (analyzer_ctx.CanProve(range->extent <= 0))
          return call;
      }
    }
    // Canonical L0C matrices use the trailing axes, as required by lowering.
    const size_t src_inner_axis = rewritten->src_range.size() - 1;

    // Use the same row/inner axes as lowering, including size-one UB views.
    // An unproven explicit stride must never fall back to dense geometry.
    auto dst_layout = TryNormalizeMTE2DLayout(
        rewritten->dst, rewritten->dst_range, &analyzer_ctx);
    if (!dst_layout) {
      auto pattern = tirx::MatchShapeStridePattern(rewritten->dst.ty());
      if (pattern.has_value()) {
        LOG(WARNING) << "Ascend L0C->UB copy: cannot prove a contiguous 2D "
                        "destination layout for "
                     << rewritten->dst->name << "; automatic padding skipped. "
                     << "Shape: " << rewritten->dst.shape()
                     << ", strides: " << pattern.value().get<1>() << ".";
      } else {
        LOG(WARNING) << "Ascend L0C->UB copy: cannot prove a contiguous 2D "
                        "destination layout for "
                     << rewritten->dst->name << "; automatic padding skipped. "
                     << "Shape: " << rewritten->dst.shape()
                     << ", strides: <non-strided>.";
      }
      return call;
    }
    const size_t dst_inner_axis = dst_layout->modes[0].axis;
    PrimExpr dst_row_stride = dst_layout->modes[1].stride;
    const int dst_elem_bits =
        rewritten->dst.dtype().bits() * rewritten->dst.dtype().lanes();
    PrimExpr dst_row_stride_bytes = analyzer_ctx.Simplify(
        AscendMTEBytesFromElements(dst_row_stride, dst_elem_bits));
    PrimExpr stride_remainder =
        tvm::floormod(dst_row_stride_bytes, MakeConst(dst_row_stride_bytes.ty(),
                                                      kFixpipeAlignmentBytes));
    // The descriptor's stride must be aligned even for a single-row copy.
    if (!analyzer_ctx.CanProveEqual(stride_remainder, 0)) {
      LOG(WARNING) << "Ascend L0C->UB copy: destination "
                   << rewritten->dst->name << " row stride is "
                   << dst_row_stride_bytes << " bytes; "
                   << (analyzer_ctx.CanProve(stride_remainder != 0)
                           ? "it is not a multiple of "
                           : "cannot prove it is a multiple of ")
                   << kFixpipeAlignmentBytes
                   << " bytes. Pad the UB row stride to a 32-byte boundary.";
    }

    // Preserve the N split point and its 2:1 region ratio.
    int dual_dst_ctl = rewritten->dual_dst_ctl;
    if (dual_dst_ctl == 2)
      return call;

    ICHECK_GT(dst_elem_bits, 0);
    ICHECK_LE(dst_elem_bits, kFixpipeAlignmentBytes * 8);
    ICHECK_EQ((kFixpipeAlignmentBytes * 8) % dst_elem_bits, 0)
        << "Ascend L0C->UB destination dtype must divide a 32-byte fixpipe "
           "write unit, got "
        << rewritten->dst.dtype();
    PrimExpr source_width = rewritten->src_range[src_inner_axis]->extent;
    PrimExpr destination_width = rewritten->dst_range[dst_inner_axis]->extent;
    // Normal copy takes n_size from UB; M-split takes it from L0C.
    PrimExpr transfer_width =
        dual_dst_ctl == 1 ? source_width : destination_width;
    PrimExpr alignment_elements = MakeConst(
        transfer_width.ty(), kFixpipeAlignmentBytes * 8 / dst_elem_bits);
    if (analyzer_ctx.CanProveEqual(
            tvm::floormod(transfer_width, alignment_elements), 0))
      return call;

    PrimExpr padded_width = analyzer_ctx.Simplify(
        tvm::floordiv(transfer_width + alignment_elements -
                          MakeOne(transfer_width.ty()),
                      alignment_elements) *
        alignment_elements);
    // Keep a larger source tile without enlarging the normal copy's n_size.
    auto widen_region = [&](const PrimExpr &width) {
      return analyzer_ctx.Simplify(
          tvm::max(width, prim::cast(padded_width, width.ty())));
    };
    PrimExpr padded_src =
        dual_dst_ctl == 1 ? padded_width : widen_region(source_width);
    PrimExpr padded_dst =
        dual_dst_ctl == 1 ? widen_region(destination_width) : padded_width;
    // A padded stride does not authorize writing beyond the logical shape
    // (in particular, beyond the last allocated row).
    PrimExpr dst_capacity =
        tvm::min(rewritten->dst.shape()[dst_inner_axis], dst_row_stride);
    auto fits = [&](const Range &range, const PrimExpr &width,
                    const PrimExpr &capacity) {
      return analyzer_ctx.CanProve(range->begin >= 0 &&
                                       range->begin + width <= capacity,
                                   sym::ProofStrength::kSymbolicBound);
    };
    // L0C's canonical shape already includes fractal padding and bounds reads.
    if (!fits(rewritten->src_range[src_inner_axis], padded_src,
              rewritten->src.shape()[src_inner_axis]) ||
        !fits(rewritten->dst_range[dst_inner_axis], padded_dst, dst_capacity)) {
      LOG(WARNING)
          << "Ascend L0C->UB copy: cannot prove padding n_size="
          << transfer_width << " to " << padded_width
          << " elements fits source " << rewritten->src->name << " (width "
          << rewritten->src.shape()[src_inner_axis] << ") and destination "
          << rewritten->dst->name << " (row capacity " << dst_capacity
          << "); automatic padding skipped. Ensure the regions "
             "fit the buffer shapes and UB row stride after 32-byte alignment.";
      return call;
    }

    // Select preserves empty copies and remains analyzable by layout bounds.
    auto pad_range = [&](const Range &range, const PrimExpr &width) {
      return Range::FromMinExtent(
          range->begin,
          analyzer_ctx.Simplify(prim::Select(
              range->extent > 0, prim::cast(width, range->extent.ty()),
              range->extent)));
    };
    Array<Range> src_ranges = rewritten->src_range;
    src_ranges.Set(src_inner_axis,
                   pad_range(src_ranges[src_inner_axis], padded_src));
    Array<Range> dst_ranges = rewritten->dst_range;
    dst_ranges.Set(dst_inner_axis,
                   pad_range(dst_ranges[dst_inner_axis], padded_dst));
    Array<Expr> args = call->args;
    args.Set(0, MakeRegion_(TensorRegion(rewritten->src, src_ranges,
                                         TensorRegionType()),
                            args[0]));
    args.Set(1, MakeRegion_(TensorRegion(rewritten->dst, dst_ranges,
                                         TensorRegionType()),
                            args[1]));
    return Call(call->ty, call->op, std::move(args), call->attrs, call->ty_args,
                call->loc);
  }

  TensorVar VisitBufferUse(const TensorVar &buffer) const {
    return buffers_.Get(buffer).value_or(buffer);
  }

  Var RemapVar(const Var &var) const {
    auto it = remapped_vars_.find(var.get());
    if (it != remapped_vars_.end()) {
      return it->second;
    }
    return var;
  }

  ffi::Map<Var, Var> BuildVarRemap() const {
    ffi::Map<Var, Var> vmap;
    for (const auto &[old_ptr, new_tv] : remapped_vars_) {
      vmap.Set(ffi::GetRef<Var>(old_ptr), new_tv);
    }
    return vmap;
  }

  template <typename MapVal, typename OnConflict>
  bool RemapVarMapAttr(Map<String, Any> *dict, const char *key,
                       OnConflict &&on_conflict) const {
    if (auto value = dict->Get(key)) {
      if (auto typed = value.value().try_cast<Map<Var, MapVal>>()) {
        Map<Var, MapVal> remapped;
        bool sub_changed = false;
        for (const auto &[k, v] : typed.value()) {
          Var nk = RemapVar(k);
          if (!nk.same_as(k)) {
            sub_changed = true;
          }
          if (auto existing = remapped.Get(nk)) {
            on_conflict(nk, existing.value(), v);
          }
          remapped.Set(std::move(nk), v);
        }
        if (sub_changed) {
          dict->Set(key, std::move(remapped));
          return true;
        }
      }
    }
    return false;
  }

  DictAttrs RemapAttrs_(const DictAttrs &attrs) const {
    if (!attrs.defined()) {
      return attrs;
    }
    Map<String, Any> dict = attrs->dict;
    bool changed = false;
    if (auto value = dict.Get(attr::kLayoutMap)) {
      LayoutMap new_layouts;
      bool sub_changed = false;
      for (const auto &[buffer, layout] : value.value().cast<LayoutMap>()) {
        TensorVar rewritten = VisitBufferUse(buffer);
        if (!rewritten.same_as(buffer) || layouts_.count(rewritten)) {
          sub_changed = true;
        }
        new_layouts.Set(rewritten, layouts_.Get(rewritten).value_or(layout));
      }
      if (sub_changed) {
        dict.Set(attr::kLayoutMap, std::move(new_layouts));
        changed = true;
      }
    }
    if (remapped_vars_.empty()) {
      return changed ? DictAttrs(std::move(dict)) : attrs;
    }
    if (auto value = dict.Get(kL0SFBindings)) {
      L0SFBindings new_bindings;
      bool sub_changed = false;
      for (const auto &[sf, data] : value.value().cast<L0SFBindings>()) {
        Var new_sf = RemapVar(sf);
        Var new_data = RemapVar(data);
        if (!new_sf.same_as(sf) || !new_data.same_as(data)) {
          sub_changed = true;
        }
        new_bindings.Set(std::move(new_sf), std::move(new_data));
      }
      if (sub_changed) {
        dict.Set(kL0SFBindings, std::move(new_bindings));
        changed = true;
      }
    }
    auto no_conflict = [](const Var &, const auto &, const auto &) {};
    changed |= RemapVarMapAttr<String>(&dict, kDtypeTagsAttr, no_conflict);
    changed |=
        RemapVarMapAttr<PrimExpr>(&dict, attr::kSafeValueMap, no_conflict);
    changed |=
        RemapVarMapAttr<PrimExpr>(&dict, attr::kLocalVarInit, no_conflict);
    changed |=
        RemapVarMapAttr<String>(&dict, "tl.simd_pointer_dtypes", no_conflict);
    changed |= RemapVarMapAttr<String>(&dict, attr::kVmiAllocKind, no_conflict);
    changed |= RemapVarMapAttr<int>(
        &dict, kBufferVersionsMap, [](const Var &nk, int prev, int cur) {
          ICHECK_EQ(prev, cur) << "Conflicting " << kBufferVersionsMap
                               << " after remapping " << nk;
        });
    changed |= RemapVarMapAttr<int>(
        &dict, kManualMultiBuffer, [](const Var &nk, int prev, int cur) {
          ICHECK_EQ(prev, cur) << "Conflicting " << kManualMultiBuffer
                               << " after remapping " << nk;
        });
    changed |= RemapVarMapAttr<int>(
        &dict, attr::kBufferVersion, [](const Var &nk, int prev, int cur) {
          ICHECK_EQ(prev, cur) << "Conflicting " << attr::kBufferVersion
                               << " after remapping " << nk;
        });
    changed |= RemapVarMapAttr<String>(
        &dict, ascend::kBufferVersionMode,
        [](const Var &nk, const String &prev, const String &cur) {
          ICHECK(prev == cur) << "Conflicting " << ascend::kBufferVersionMode
                              << " after remapping " << nk;
        });
    changed |= RemapVarMapAttr<IntImm>(
        &dict, kAivStorageMap,
        [](const Var &nk, const IntImm &prev, const IntImm &cur) {
          ICHECK_EQ(tl::IntImmVal(prev), tl::IntImmVal(cur))
              << "Conflicting " << kAivStorageMap << " after remapping " << nk;
        });
    if (auto value = dict.Get(kBufferAddresses)) {
      BufferAddresses addrs = value.value().cast<BufferAddresses>();
      bool any_remapped = false;
      for (const auto &[k, _] : addrs) {
        (void)_;
        if (remapped_vars_.count(k.get()) > 0) {
          any_remapped = true;
          break;
        }
      }
      if (any_remapped) {
        dict.Set(kBufferAddresses,
                 RemapBufferAddresses(addrs, BuildVarRemap()));
        changed = true;
      }
    }
    if (auto value = dict.Get(kBufferAliasMap)) {
      BufferAliasMap aliases = value.value().cast<BufferAliasMap>();
      bool any_remapped = false;
      for (const auto &[k, arr] : aliases) {
        if (remapped_vars_.count(k.get()) > 0) {
          any_remapped = true;
          break;
        }
        for (const Var &e : arr) {
          if (remapped_vars_.count(e.get()) > 0) {
            any_remapped = true;
            break;
          }
        }
        if (any_remapped) {
          break;
        }
      }
      if (any_remapped) {
        dict.Set(kBufferAliasMap,
                 RemapBufferAliasMap(aliases, BuildVarRemap()));
        changed = true;
      }
    }
    if (!changed) {
      return attrs;
    }
    return DictAttrs(std::move(dict));
  }

  UnchangedOr<Expr> Mutate_(const VarObj *op, InplaceMode mode) final {
    auto it = remapped_vars_.find(op);
    if (it != remapped_vars_.end()) {
      return Expr(it->second);
    }
    return Parent::Mutate_(op, mode);
  }

  UnchangedOr<Stmt> Mutate_(const BindObj *op, InplaceMode mode) final {
    Expr new_value = Mutate(op->value, mode).ValueOrUnchanged(op->value);
    Var new_var = op->var;
    if (auto tv = op->var.as<TensorVar>()) {
      TensorVar updated = VisitBufferUse(tv.value());
      if (!updated.same_as(tv.value())) {
        new_var = updated;
        if (const auto *call = new_value.as<CallObj>();
            call != nullptr && (call->op.same_as(tirx::alloc_tensor_op()) ||
                                call->op.same_as(tirx::decl_tensor_op()))) {
          new_value = Call(updated.ty(), call->op, call->args, call->attrs,
                           call->ty_args.empty() ? call->ty_args
                                                 : Array<Type>{updated.ty()},
                           call->loc);
        }
      }
    }
    if (new_var.same_as(op->var) && new_value.same_as(op->value)) {
      return Unchanged();
    }
    return Stmt(Bind(std::move(new_var), std::move(new_value), op->loc));
  }

  UnchangedOr<Stmt> Mutate_(const ForObj *op, InplaceMode mode) final {
    auto base = Parent::Mutate_(op, mode);
    const bool base_unchanged = base.IsUnchanged();
    For loop =
        std::move(base).ValueOrUnchanged(GetRef<Stmt>(op)).as_or_throw<For>();
    if (!remapped_vars_.empty()) {
      if (auto eligible = loop->annotations.Get(kMultiBufferEligible)) {
        Array<Var> new_arr;
        bool ann_changed = false;
        if (auto arr = eligible.value().try_cast<Array<Var>>()) {
          new_arr.reserve(arr.value().size());
          for (const Var &v : arr.value()) {
            Var nv = RemapVar(v);
            if (!nv.same_as(v)) {
              ann_changed = true;
            }
            new_arr.push_back(std::move(nv));
          }
        } else if (auto arr = eligible.value().try_cast<Array<Any>>()) {
          new_arr.reserve(arr.value().size());
          for (const Any &elem : arr.value()) {
            Var v = elem.as_or_throw<Var>();
            Var nv = RemapVar(v);
            if (!nv.same_as(v)) {
              ann_changed = true;
            }
            new_arr.push_back(std::move(nv));
          }
        }
        if (ann_changed) {
          loop.CopyOnWrite()->annotations.Set(kMultiBufferEligible,
                                              std::move(new_arr));
          return Stmt(std::move(loop));
        }
      }
    }
    return base_unchanged ? UnchangedOr<Stmt>(Unchanged())
                          : UnchangedOr<Stmt>(std::move(loop));
  }

  UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                InplaceMode mode) final {
    if (auto tv = op->source.as<TensorVar>();
        tv.has_value() && buffers_.count(tv.value())) {
      Array<PrimExpr> indices = RewriteIndices_(tv.value(), op->indices, mode);
      TensorVar source = VisitBufferUse(tv.value());
      return PrimExpr(TensorLoad(source, std::move(indices), op->loc));
    }
    return Parent::Mutate_(op, mode);
  }

  UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op, InplaceMode mode) final {
    if (auto tv = op->dest.as<TensorVar>();
        tv.has_value() && buffers_.count(tv.value())) {
      PrimExpr value = Mutate(op->value, mode).ValueOrUnchanged(op->value);
      Array<PrimExpr> indices = RewriteIndices_(tv.value(), op->indices, mode);
      TensorVar dest = VisitBufferUse(tv.value());
      return Stmt(
          TensorStore(dest, std::move(indices), std::move(value), op->loc));
    }
    return Parent::Mutate_(op, mode);
  }

  UnchangedOr<Expr> Mutate_(const TensorRegionObj *op, InplaceMode mode) final {
    if (auto tv = op->source.as<TensorVar>();
        tv.has_value() && buffers_.count(tv.value())) {
      return Expr(RewriteRegion_(GetRef<TensorRegion>(op), mode));
    }
    return Parent::Mutate_(op, mode);
  }

  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode mode) final {
    if (op->op.same_as(tl::region())) {
      TensorRegion buffer_region = NormalizeToBufferRegion(GetRef<Call>(op));
      if (auto tv = buffer_region->source.as<TensorVar>();
          tv.has_value() && buffers_.count(tv.value())) {
        return MakeRegion_(RewriteRegion_(buffer_region, mode),
                           GetRef<Expr>(op));
      }
    }
    if (IsAscendCopyCall(op)) {
      AnalyzerContext analyzer_ctx = MakeAnalyzerContext();
      Copy copy(op->args, GetCallAnnotations(op));
      Call call = Parent::Mutate_(op, mode)
                      .ValueOrUnchanged(GetRef<Expr>(op))
                      .as_or_throw<Call>();
      if (IsL1Buffer(copy->src) &&
          (IsL0ABuffer(copy->dst) || IsL0BBuffer(copy->dst) ||
           IsL0SFBuffer(copy->dst)))
        return Expr(NormalizeL0Copy_(call));
      if (IsL0CBuffer(copy->src) && IsSharedBuffer(copy->dst))
        return Expr(NormalizeFixpipeCopy_(call));
      if (!IsGlobalBuffer(copy->src) || !IsL1Buffer(copy->dst) ||
          !buffers_.count(copy->dst))
        return Expr(call);
      bool source_has_tail = false;
      for (size_t i = 0; i < copy->src_range.size(); ++i)
        source_has_tail |= !analyzer_ctx.CanProve(
            copy->src_range[i]->begin + copy->src_range[i]->extent <=
                copy->src.shape()[i],
            sym::ProofStrength::kSymbolicBound);
      if (source_has_tail) {
        // An OOB fill needs complete destination axes. Enlarge only axes
        // covering the whole original matrix, never a partial slice. Keep the
        // GM region unchanged: extra storage does not authorize an extra read.
        Copy rewritten(call->args, GetCallAnnotations(call.get()));
        Array<Range> ranges = rewritten->dst_range;
        const auto &logical_shape = logical_shapes_[copy->dst];
        for (size_t i = 0; i < ranges.size(); ++i) {
          if (analyzer_ctx.CanProveEqual(ranges[i]->begin, 0) &&
              analyzer_ctx.CanProveEqual(ranges[i]->extent, logical_shape[i]))
            ranges.Set(i, Range::FromMinExtent(ranges[i]->begin,
                                               rewritten->dst.shape()[i],
                                               ranges[i]->loc));
        }
        Array<Expr> args = call->args;
        args.Set(1, MakeRegion_(TensorRegion(rewritten->dst, ranges,
                                             TensorRegionType()),
                                args[1]));
        call = Call(call->ty, call->op, std::move(args), call->attrs,
                    call->ty_args, call->loc);
      }
      return Expr(call);
    }
    if (op->op.same_as(tl::access_ptr()) && op->args.size() == 3U &&
        op->args[0].as<TensorLoadObj>() == nullptr) {
      UnpackedPointerExpr unpacked = UnpackPointerExpr(op->args[0]);
      if (unpacked.var.has_value()) {
        if (auto root = ResolvePointerRootFromExpr(unpacked.var.value(),
                                                   storage_roots_)) {
          if (auto views_opt = matrix_views_.Get(root.value())) {
            const auto &views = views_opt.value();
            TensorVar matrix = views[0];
            for (const TensorVar &view : views)
              ICHECK(layouts_[matrix]->IsEqual(layouts_[view].get()))
                  << "Raw Cube pointers cannot select among distinct view "
                     "layouts; use T.access_ptr(view[...], ...)";
            PrimType ann_ty =
                GetPtrElementPrimType(op->ty).value_or(matrix.dtype());
            ICHECK(ann_ty == matrix.dtype())
                << "Cube raw pointer must use the canonical operand dtype "
                << matrix.dtype() << "; take the pointer through that view";
            TensorVar target = buffers_.Get(matrix).value_or(matrix);
            PrimExpr byte_off =
                unpacked.has_byte_offset
                    ? Mutate(unpacked.byte_offset, mode)
                          .ValueOrUnchanged(unpacked.byte_offset)
                    : MakeConst(PrimType::Int(32), 0);
            PrimExpr remaining = ByteOffsetToElemOffset(byte_off, ann_ty);
            Array<PrimExpr> indices(matrix.shape().size(),
                                    MakeConst(remaining.ty(), 0));
            for (int i = static_cast<int>(matrix.shape().size()) - 1; i >= 0;
                 --i) {
              PrimExpr dim = prim::cast(matrix.shape()[i], remaining.ty());
              indices.Set(i,
                          i == 0 ? remaining : tvm::floormod(remaining, dim));
              remaining = tvm::floordiv(remaining, dim);
            }
            // Preserve the caller's extent; only the logical base address
            // changes.
            return Expr(
                Call(target.ty()->DataPtrType(), tl::access_ptr(),
                     {TensorLoad(target, indices),
                      Mutate(op->args[1], mode).ValueOrUnchanged(op->args[1]),
                      Mutate(op->args[2], mode).ValueOrUnchanged(op->args[2])},
                     op->attrs, op->ty_args, op->loc));
          }
        }
      }
    }
    return Parent::Mutate_(op, mode);
  }

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op, InplaceMode mode) final {
    Optional<Any> orig_alias_map;
    Optional<Any> orig_sf_bindings;
    Optional<RegionStmt> stripped_region;
    const RegionStmtObj *target = op;
    if (!remapped_vars_.empty() && op->attrs.defined()) {
      orig_alias_map = op->attrs->dict.Get(kBufferAliasMap);
      orig_sf_bindings = op->attrs->dict.Get(kL0SFBindings);
      if (orig_alias_map.has_value() || orig_sf_bindings.has_value()) {
        // Prevent Parent::Mutate_ (StmtExprMutator::Mutate_) from rewriting
        // Var values inside Map<Var, ...> attrs before RemapAttrs_ remaps both
        // keys and values (which would otherwise break tl.buffer_alias_map
        // symmetry).
        Map<String, Any> stripped_dict = op->attrs->dict;
        stripped_dict.erase(kBufferAliasMap);
        stripped_dict.erase(kL0SFBindings);
        stripped_region = RegionStmt(op->op, op->args, op->body_params,
                                     DictAttrs(std::move(stripped_dict)),
                                     op->body, op->result_vars, op->loc);
        target = stripped_region.value().get();
      }
    }
    const bool stripped_attrs = stripped_region.has_value();
    auto body_res =
        Parent::Mutate_(target, stripped_attrs ? InplaceMode::kDisallow : mode);
    const bool body_unchanged = body_res.IsUnchanged();
    RegionStmt block =
        std::move(body_res)
            .ValueOrUnchanged(stripped_attrs ? Stmt(stripped_region.value())
                                             : GetRef<Stmt>(op))
            .as_or_throw<RegionStmt>();
    DictAttrs attrs_to_remap = block->attrs;
    if (stripped_attrs) {
      Map<String, Any> restored_dict =
          attrs_to_remap.defined() ? attrs_to_remap->dict : Map<String, Any>();
      if (orig_alias_map.has_value()) {
        restored_dict.Set(kBufferAliasMap, orig_alias_map.value());
      }
      if (orig_sf_bindings.has_value()) {
        restored_dict.Set(kL0SFBindings, orig_sf_bindings.value());
      }
      attrs_to_remap = DictAttrs(std::move(restored_dict));
    }
    DictAttrs new_attrs = RemapAttrs_(attrs_to_remap);
    if (body_unchanged && new_attrs.same_as(attrs_to_remap)) {
      return Unchanged();
    }
    block.CopyOnWrite()->attrs = std::move(new_attrs);
    return Stmt(std::move(block));
  }

  std::unordered_map<const VarObj *, Var> storage_roots_;
  std::unordered_map<const VarObj *, TensorVar> remapped_vars_;
  Map<Var, Array<TensorVar>> matrix_views_;
  Map<TensorVar, Array<PrimExpr>> logical_shapes_;
  Map<TensorVar, TensorVar> buffers_;
  LayoutMap layouts_;
  Map<TensorVar, Layout> logical_maps_;
};
} // namespace
namespace transform {
tirx::transform::Pass NormalizeAscendFractalStorage() {
  auto pass_func = [](tirx::Function func, const IRModule &,
                      const tirx::transform::PassContext &) {
    return FractalStorageNormalizer::Rewrite(std::move(func));
  };
  return tirx::transform::CreateFunctionPass(
      pass_func, 0, "tl.NormalizeAscendFractalStorage");
}
TVM_FFI_STATIC_INIT_BLOCK() {
  reflection::GlobalDef().def("tl.transform.NormalizeAscendFractalStorage",
                              NormalizeAscendFractalStorage);
}
} // namespace transform
} // namespace tl
} // namespace tvm
