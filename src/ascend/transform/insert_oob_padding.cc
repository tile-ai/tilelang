/*!
 * \file insert_oob_padding.cc
 * \brief Handle Ascend DMA copy out-of-bounds tails and GM->L1 padding before
 *        AutoSchedule.
 *
 * For GM-facing `tl.tileop.copy` paths that can cross a tensor boundary
 * (GM<->UB, GM->L1, L0C->GM), this pass clamps the out-of-bounds tail by
 * rewriting the copy's region args to semantic in-bounds ranges. It does not
 * insert copy control flow: LowerDMACopy derives both empty-tile and
 * fixed/singleton-axis in-bounds guards from the clamped ranges after
 * AutoSchedule. For a padded GM->L1 copy it appends the
 * padding fill(s) as semantic tl.fill statements. For FP8/FP4 L1 data consumed
 * by an MX scale-bearing L1->L0 copy, it also emits DeepGEMM-compatible
 * K-tail fills. Each copy and its padding form one MTE2 task, with any
 * MX tail predicate guarding only the fill inside that task.
 *
 * Doing this before AutoSchedule (rather than inside copy.cc's LowerTileOp
 * lowering, which runs after AutoSchedule) makes the fill visible to
 * pipe/barrier analysis: the copy task includes its padding writes and
 * completes before the MTE1 L1->L0 loads that read the padded buffer. copy.cc
 * lowering consumes the already-clamped ranges and inserts the final copy
 * guard.
 * Both stages share the clamp/fill helpers in oob_padding.h.
 */

#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/type.h>
#include <tvm/sym/analyzer.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/stmt_functor_with_constraint_context.h>
#include <tvm/tirx/transform.h>

#include <optional>
#include <unordered_map>
#include <vector>

#include "ascend/op/ascend_mte_plan.h"
#include "ascend/op/oob_padding.h"
#include "ascend/op/utils.h"
#include "ascend/transform/attr.h"
#include "layout/layout.h"
#include "op/copy.h"
#include "op/gemm.h"
#include "op/gemm_blockscaled.h"
#include "op/operator.h"
#include "op/tl_ops.h"
#include "op/utils.h"
#include "support/analyzer_context.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace tirx::transform;

namespace {

inline bool IsFloat8Type(const PrimType &ty) {
  return ty.MatchesCode(
      DLDataTypeCode::kDLFloat8_e3m4, DLDataTypeCode::kDLFloat8_e4m3,
      DLDataTypeCode::kDLFloat8_e4m3b11fnuz, DLDataTypeCode::kDLFloat8_e4m3fn,
      DLDataTypeCode::kDLFloat8_e4m3fnuz, DLDataTypeCode::kDLFloat8_e5m2,
      DLDataTypeCode::kDLFloat8_e5m2fnuz, DLDataTypeCode::kDLFloat8_e8m0fnu);
}

// Rebuild a region expression (TensorRegion or tl.region Call) from a buffer,
// its clamped per-axis ranges, and the access mask.
Expr MakeRegionExpr(const Expr &orig_region, const TensorVar &buffer,
                    const ffi::Array<Range> &ranges, int access_mask) {
  if (const auto *tr = orig_region.as<TensorRegionObj>()) {
    return TensorRegion(buffer, ranges, tr->ty, tr->loc);
  }
  static const Op &region_op = region();
  ffi::Array<PrimExpr> mins;
  ffi::Array<Expr> args;
  for (const auto &r : ranges)
    mins.push_back(r->begin);
  args.push_back(TensorLoad(buffer, mins, orig_region->loc));
  args.push_back(IntImm(PrimType::Int(32), access_mask));
  for (const auto &r : ranges)
    args.push_back(r->extent);
  if (const auto *call = orig_region.as<CallObj>()) {
    return Call(call->ty, region_op, std::move(args), call->attrs,
                call->ty_args, call->loc);
  }
  return Call(TensorRegionType(), region_op, std::move(args), std::nullopt, {},
              orig_region->loc);
}

// Build the standalone padding fill statements for a padded GM->L1 copy, or an
// empty vector when the copy needs no padding.
std::vector<Stmt> MakeL1PaddingStmts(const AscendCopyNode *copy,
                                     const LayoutMap &layout_map,
                                     AnalyzerContext *analyzer) {
  std::vector<Stmt> stmts;
  if (!(IsGlobalBuffer(copy->src) && IsL1Buffer(copy->dst)))
    return stmts;
  if (copy->dst_range.size() < 2 || copy->src_range.size() < 2)
    return stmts;

  ffi::Optional<Layout> layout =
      ascend::FindLayoutForBuffer(layout_map, copy->dst);
  if (!layout.has_value())
    return stmts;
  AscendFractalLayoutInfo dst_layout;
  if (!TryExtractAscendFractalLayout(layout.value(), copy->dst, &dst_layout))
    return stmts;
  if (!IsAscendMajorKind(dst_layout.kind))
    return stmts;

  ascend::BoundedDMACopyRanges bounded =
      ascend::ClampDMACopyTail(*copy, analyzer);
  if (!bounded.clamped)
    return stmts;
  auto [src_layout, dst_region_layout] = NormalizeGMToL1Copy(
      copy->src, copy->src_range, copy->dst, copy->dst_range, analyzer);
  size_t src_inner_axis = static_cast<size_t>(src_layout.modes[0].axis);
  size_t src_row_axis = static_cast<size_t>(src_layout.modes[1].axis);
  PrimExpr valid_src_rows = bounded.src[src_row_axis]->extent;
  PrimExpr valid_src_cols = bounded.src[src_inner_axis]->extent;

  bool needs_transpose = copy->transpose != 0;
  PrimExpr valid_rows = needs_transpose ? valid_src_cols : valid_src_rows;
  PrimExpr valid_cols = needs_transpose ? valid_src_rows : valid_src_cols;

  AscendCopy matrix_copy(*copy);
  if (dst_region_layout.modes.size() == 3) {
    int batch_axis = dst_region_layout.modes[2].axis;
    PrimExpr valid_batches = bounded.dst[batch_axis]->extent;
    if (analyzer->CanProve(valid_batches == MakeZero(valid_batches.ty())))
      return stmts;
    matrix_copy.CopyOnWrite()->dst_range.Set(batch_axis,
                                             bounded.dst[batch_axis]);
  }

  ffi::Optional<Stmt> col_padding = ascend::MakeL1ColPadding(
      *matrix_copy.get(), dst_layout, analyzer, valid_cols);
  if (col_padding.has_value())
    stmts.push_back(col_padding.value());

  ffi::Optional<Stmt> row_padding = ascend::MakeL1RowPadding(
      *matrix_copy.get(), dst_layout, analyzer, valid_rows);
  if (row_padding.has_value())
    stmts.push_back(row_padding.value());

  return stmts;
}

using VarAxisMap = std::unordered_map<Var, LogicalAxis, ffi::ObjectPtrHash,
                                      ffi::ObjectPtrEqual>;

void SetKAxis(VarAxisMap *axes, const TensorVar &buffer, LogicalAxis axis) {
  auto [it, inserted] = axes->emplace(buffer, axis);
  ICHECK(inserted || it->second == axis)
      << "Conflicting MX K-axis uses for buffer " << buffer->name;
}

// Match a dense or block-scaled GEMM tile op and parse the typed reference.
std::optional<Gemm> ParseGemmLikeCall(const CallObj *op) {
  static const Op &gemm_op = Op::Get("tl.tileop.gemm");
  static const Op &gemm_blockscaled_op = Op::Get("tl.tileop.gemm_blockscaled");
  auto annos = GetCallAnnotations(op);
  if (op->op.same_as(gemm_blockscaled_op))
    return GemmBlockScaled(op->args, annos);
  if (op->op.same_as(gemm_op))
    return Gemm(op->args, annos);
  return std::nullopt;
}

bool IsBlockScaledGemm(const Gemm &gemm) {
  return gemm->IsInstance<GemmBlockScaledNode>();
}

class MxOperandKAxisCollector : public StmtExprVisitor {
public:
  static VarAxisMap Collect(const Stmt &stmt) {
    auto collector = ffi::make_object<MxOperandKAxisCollector>();
    collector->Visit(stmt);
    return std::move(collector->result_);
  }

private:
  using StmtExprVisitor::Visit_;

  ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
    if (std::optional<Gemm> gemm_opt = ParseGemmLikeCall(op)) {
      const Gemm &gemm = *gemm_opt;
      if (IsBlockScaledGemm(gemm)) {
        SetKAxis(&result_, gemm->a_,
                 gemm->transA_ ? LogicalAxis::kRow : LogicalAxis::kCol);
        SetKAxis(&result_, gemm->b_,
                 gemm->transB_ ? LogicalAxis::kCol : LogicalAxis::kRow);
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  VarAxisMap result_;
};

class MxL1KAxisCollector : public StmtExprVisitor {
public:
  static VarAxisMap Collect(const Stmt &stmt) {
    VarAxisMap operand_axes = MxOperandKAxisCollector::Collect(stmt);
    auto collector = ffi::make_object<MxL1KAxisCollector>(operand_axes);
    collector->Visit(stmt);
    return std::move(collector->result_);
  }

  explicit MxL1KAxisCollector(const VarAxisMap &operand_axes)
      : operand_axes_(operand_axes) {}

private:
  using StmtExprVisitor::Visit_;

  ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
    if (IsAscendCopyCall(op)) {
      AscendCopy copy(op->args, GetCallAnnotations(op));
      auto it = operand_axes_.find(copy->dst);
      if (IsL1Buffer(copy->src) &&
          (IsL0ABuffer(copy->dst) || IsL0BBuffer(copy->dst)) &&
          it != operand_axes_.end()) {
        LogicalAxis src_k_axis = it->second;
        if (copy->transpose != 0) {
          src_k_axis = src_k_axis == LogicalAxis::kRow ? LogicalAxis::kCol
                                                       : LogicalAxis::kRow;
        }
        SetKAxis(&result_, copy->src, src_k_axis);
      }
    } else if (std::optional<Gemm> gemm_opt = ParseGemmLikeCall(op)) {
      const Gemm &gemm = *gemm_opt;
      if (IsL1Buffer(gemm->a_)) {
        auto it = operand_axes_.find(gemm->a_);
        if (it != operand_axes_.end())
          SetKAxis(&result_, gemm->a_, it->second);
      }
      if (IsL1Buffer(gemm->b_)) {
        auto it = operand_axes_.find(gemm->b_);
        if (it != operand_axes_.end())
          SetKAxis(&result_, gemm->b_, it->second);
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  const VarAxisMap &operand_axes_;
  VarAxisMap result_;
};

ffi::Optional<Stmt> MakeMxKTailFill(const Copy &copy,
                                    LogicalAxis semantic_k_axis,
                                    const LayoutMap &layout_map,
                                    AnalyzerContext *analyzer) {
  if (!IsGlobalBuffer(copy->src) || !IsL1Buffer(copy->dst)) {
    return std::nullopt;
  }
  const PrimType dst_dtype = copy->dst.dtype();
  if (!dst_dtype.IsScalar() ||
      (!IsFloat8Type(dst_dtype) &&
       !dst_dtype.MatchesCode(DLDataTypeCode::kDLFloat4_e2m1fn)) ||
      copy->dst_range.size() != copy->dst.shape().size() ||
      copy->dst_range.size() < 2) {
    return std::nullopt;
  }

  ffi::Optional<Layout> layout =
      ascend::FindLayoutForBuffer(layout_map, copy->dst);
  if (!layout.has_value())
    return std::nullopt;
  AscendFractalLayoutInfo info;
  if (!TryExtractAscendFractalLayout(layout.value(), copy->dst, &info) ||
      !IsAscendMajorKind(info.kind)) {
    return std::nullopt;
  }

  size_t ndim = copy->dst_range.size();
  size_t k_axis = semantic_k_axis == LogicalAxis::kRow ? ndim - 2 : ndim - 1;
  size_t mn_axis = semantic_k_axis == LogicalAxis::kRow ? ndim - 1 : ndim - 2;
  PrimExpr zero = MakeZero(copy->dst_range[k_axis]->begin.ty());
  if (!analyzer->CanProveEqual(copy->dst_range[k_axis]->begin, zero) ||
      !analyzer->CanProveEqual(
          copy->dst_range[mn_axis]->begin,
          MakeZero(copy->dst_range[mn_axis]->begin.ty()))) {
    return std::nullopt;
  }

  PrimExpr actual_k = analyzer->Simplify(copy->dst_range[k_axis]->extent);
  PrimExpr shape_k = copy->dst.shape()[k_axis];
  PrimExpr shape_mn = copy->dst.shape()[mn_axis];
  auto C = [&](int64_t value) { return MakeConst(actual_k.ty(), value); };
  if (shape_k.ty() != actual_k.ty()) {
    shape_k = prim::cast(shape_k, actual_k.ty());
  }
  if (shape_mn.ty() != actual_k.ty()) {
    shape_mn = prim::cast(shape_mn, actual_k.ty());
  }
  PrimExpr k64 =
      analyzer->Simplify(tvm::floordiv(actual_k + C(63), C(64)) * C(64));
  ICHECK(analyzer->CanProveEqual(tvm::floormod(shape_k, C(64)), C(0)))
      << "Ascend MX K-tail fill requires the L1 K allocation extent to "
         "be divisible by 64, got "
      << shape_k << " for buffer " << copy->dst->name << " with shape "
      << copy->dst.shape() << " and layout kind "
      << static_cast<int>(info.kind);

  bool is_k_major = semantic_k_axis == info.c0_axis;

  ffi::Array<Range> fill_region = copy->dst_range;
  PrimExpr needs_fill{ffi::UnsafeInit{}};
  if (is_k_major) {
    int64_t c0 = 256 / dst_dtype.bits();
    PrimExpr padded_k =
        analyzer->Simplify(tvm::floordiv(actual_k + C(c0 - 1), C(c0)) * C(c0));
    needs_fill = analyzer->Simplify(padded_k < k64);
    fill_region.Set(k_axis, Range::FromMinExtent(
                                padded_k, analyzer->Simplify(k64 - padded_k)));
    fill_region.Set(mn_axis, Range::FromMinExtent(C(0), shape_mn));
  } else {
    PrimExpr info_c0 = info.c0.ty() == actual_k.ty()
                           ? info.c0
                           : prim::cast(info.c0, actual_k.ty());
    ICHECK(analyzer->CanProveEqual(tvm::floormod(shape_mn, info_c0), C(0)))
        << "Ascend MX K-tail fill requires a MajorMN extent divisible by "
           "the operand C0 width, got MN="
        << shape_mn << " and C0=" << info.c0;
    PrimExpr tail_k = analyzer->Simplify(k64 - actual_k);
    needs_fill = analyzer->Simplify(actual_k < k64);
    fill_region.Set(k_axis, Range::FromMinExtent(actual_k, tail_k));
    fill_region.Set(mn_axis, Range::FromMinExtent(C(0), shape_mn));
  }

  if (prim::IsZero(needs_fill) || analyzer->CanProve(prim::Not(needs_fill)))
    return std::nullopt;

  Stmt fill = ascend::MakeL1Fill(copy->dst, fill_region, MakeZero(dst_dtype));
  if (!analyzer->CanProve(needs_fill))
    fill = If(needs_fill, SeqStmt(std::move(fill)));
  return fill;
}

class OOBPaddingInserter : public StmtExprMutatorWithConstraintContext {
public:
  using Parent = StmtExprMutatorWithConstraintContext;
  using Parent::Mutate;
  using Parent::Mutate_;

  static tirx::Function Apply(tirx::Function func) {
    auto inserter = ffi::make_object<OOBPaddingInserter>();
    inserter->GetSyncedAnalyzer()->z3_prover.SetRLimit(50000);
    inserter->AddParamConstraints(func);
    auto res = inserter->Mutate(func->body, ffi::InplaceMode::kDisallow);
    if (!res.UnchangedOrSameAs(func->body)) {
      func.CopyOnWrite()->body = std::move(res).ValueUnchecked();
    }
    return func;
  }

  OOBPaddingInserter() = default;

private:
  bool IsMxL1Data(const TensorVar &buffer) const {
    return mx_l1_k_axes_.count(buffer) != 0;
  }

  LogicalAxis GetMxKAxis(const TensorVar &buffer) const {
    auto it = mx_l1_k_axes_.find(buffer);
    ICHECK(it != mx_l1_k_axes_.end())
        << "Missing collected MX K axis for L1 buffer " << buffer->name;
    return it->second;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 ffi::InplaceMode mode) final {
    const bool is_task = op->op.same_as(region_op::code_block()) &&
                         op->attrs.defined() &&
                         op->attrs->dict.Get(attr::kAscendTask).has_value();
    LayoutMap saved = layout_map_;
    VarAxisMap saved_mx_l1_k_axes = mx_l1_k_axes_;
    if (op->attrs.defined()) {
      if (auto layout_map_ref = op->attrs->dict.Get(attr::kLayoutMap)) {
        if (auto map = layout_map_ref.value().try_cast<LayoutMap>()) {
          layout_map_ = map.value();
        }
      }
    }
    VarAxisMap local_mx_l1_k_axes = MxL1KAxisCollector::Collect(op->body);
    for (const auto &[data, axis] : local_mx_l1_k_axes) {
      auto [it, inserted] = mx_l1_k_axes_.emplace(data, axis);
      ICHECK(inserted || it->second == axis)
          << "Conflicting nested MX K-axis uses for L1 buffer data";
    }
    task_depth_ += is_task;
    auto stmt = Parent::Mutate_(op, mode);
    task_depth_ -= is_task;
    layout_map_ = std::move(saved);
    mx_l1_k_axes_ = std::move(saved_mx_l1_k_axes);
    return stmt;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const EvaluateObj *op,
                                 ffi::InplaceMode mode) final {
    const auto *call = op->value.as<CallObj>();
    if (!call || !IsAscendCopyCall(call)) {
      return Parent::Mutate_(op, mode);
    }

    auto annos = GetCallAnnotations(call);
    AscendCopy copy_obj(call->args, annos);
    const AscendCopyNode *copy = copy_obj.get();

    ascend::DMAPath dma_path = ascend::GetDMAPath(copy->src, copy->dst);
    bool clampable = dma_path == ascend::DMAPath::kGMToUB ||
                     dma_path == ascend::DMAPath::kUBToGM ||
                     dma_path == ascend::DMAPath::kGMToL1 ||
                     dma_path == ascend::DMAPath::kL0CToGM;
    if (!clampable) {
      return Parent::Mutate_(op, mode);
    }

    GetSyncedAnalyzer();
    AnalyzerContext analyzer_ctx(constraints);
    analyzer_ctx.RawAnalyzer()->z3_prover.SetRLimit(50000);

    ascend::BoundedDMACopyRanges bounded =
        ascend::ClampDMACopyTail(*copy, &analyzer_ctx);

    Stmt copy_stmt = ffi::GetRef<Stmt>(op);
    if (bounded.clamped) {
      int src_mask = NormalizeToAccessRegion(call->args[0]).access_mask;
      int dst_mask = NormalizeToAccessRegion(call->args[1]).access_mask;
      ffi::Array<Expr> new_args = call->args;
      new_args.Set(
          0, MakeRegionExpr(call->args[0], copy->src, bounded.src, src_mask));
      new_args.Set(
          1, MakeRegionExpr(call->args[1], copy->dst, bounded.dst, dst_mask));
      copy_stmt = Evaluate(Call(call->ty, call->op, std::move(new_args),
                                call->attrs, call->ty_args, call->loc),
                           op->loc);
    }

    std::vector<Stmt> fills =
        MakeL1PaddingStmts(copy, layout_map_, &analyzer_ctx);
    if (IsMxL1Data(copy->dst)) {
      ffi::Optional<Stmt> mx_fill = MakeMxKTailFill(
          copy_obj, GetMxKAxis(copy->dst), layout_map_, &analyzer_ctx);
      if (mx_fill.has_value())
        fills.push_back(mx_fill.value());
    }

    if (fills.empty()) {
      return bounded.clamped ? ffi::UnchangedOr<Stmt>(std::move(copy_stmt))
                             : ffi::UnchangedOr<Stmt>(ffi::Unchanged());
    }
    ffi::Array<Stmt> seq;
    seq.push_back(copy_stmt);
    for (auto &fill : fills)
      seq.push_back(fill);
    SeqStmt body(std::move(seq), op->loc);
    if (task_depth_ == 0) {
      ffi::Map<ffi::String, ffi::Any> task_attrs;
      task_attrs.Set(attr::kAscendTask, IntImm(PrimType::Int(32), 1));
      return Stmt(RegionStmt(region_op::code_block(), {}, {},
                             DictAttrs(std::move(task_attrs)), std::move(body),
                             {}, op->loc));
    }
    return Stmt(std::move(body));
  }

  int task_depth_{0};
  LayoutMap layout_map_;
  VarAxisMap mx_l1_k_axes_;
};

} // namespace

tvm::transform::Pass AscendInsertOOBPadding() {
  auto pass_func = [](tirx::Function func, const IRModule &mod,
                      const PassContext &ctx) {
    (void)mod;
    (void)ctx;
    return OOBPaddingInserter::Apply(std::move(func));
  };
  return CreateFunctionPass(pass_func, 0, "tl.AscendInsertOOBPadding");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.AscendInsertOOBPadding",
                        AscendInsertOOBPadding);
}

} // namespace tl
} // namespace tvm
