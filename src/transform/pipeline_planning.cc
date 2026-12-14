/*!
 * \file pipeline_planning.cc
 * \brief Software pipeline planning for TileLang loops on TIRx.
 */

#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/function.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/sym/analyzer.h>
#include <tvm/sym/int_set.h>
#include <tvm/target/target.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <algorithm>
#include <deque>
#include <map>
#include <numeric>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../op/builtin.h"
#include "../op/copy.h"
#include "../op/operator.h"
#include "../op/parallel.h"
#include "../op/utils.h"
#include "backend/common/target_utils.h"
#include "common/bind_utils.h"
#include "common/pipeline_utils.h"
#include "support/check.h"
#include "op/tl_ops.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

Array<IntImm> ExtractIntImmArray(const Any &val) {
  if (auto arr = val.try_cast<Array<IntImm>>()) {
    return arr.value();
  }
  auto any_arr = val.try_cast<Array<Any>>();
  ICHECK(any_arr.has_value()) << "Expected an array of integers, got "
                              << val.GetTypeKey();
  Array<IntImm> result;
  result.reserve(any_arr.value().size());
  for (const Any &elem : any_arr.value()) {
    if (const auto *imm = elem.as<IntImmObj>()) {
      result.push_back(GetRef<IntImm>(imm));
    } else if (auto i = elem.try_cast<int64_t>()) {
      result.push_back(IntImm::Int32(*i));
    } else {
      LOG(FATAL) << "Expected integer element in pipeline annotation array, "
                    "got "
                 << elem.GetTypeKey();
    }
  }
  return result;
}

TensorRegion PointTensorRegion(const TensorVar &tv,
                               const Array<PrimExpr> &indices,
                               const Location &loc) {
  Array<Range> ranges;
  ranges.reserve(indices.size());
  for (const PrimExpr &idx : indices) {
    ranges.push_back(Range::FromMinExtent(idx, MakeOne(idx.ty()), loc));
  }
  return TensorRegion(tv, std::move(ranges), TensorRegionType(), loc);
}

Optional<TensorVar> ResolveTensorFromExpr(
    const Expr &expr, const Map<Var, TensorVar> &buffer_data_to_buffer) {
  if (auto tv = expr.as<TensorVar>()) {
    return tv.value();
  }
  if (const auto *var = expr.as<VarObj>()) {
    if (auto it = buffer_data_to_buffer.Get(GetRef<Var>(var))) {
      return it.value();
    }
  }
  if (const auto *call = expr.as<CallObj>()) {
    if (call->op.same_as(tirx::tensor_data_ptr_op()) && !call->args.empty()) {
      return ResolveTensorFromExpr(call->args[0], buffer_data_to_buffer);
    }
  }
  return std::nullopt;
}

class BufferRegionCollector : public StmtExprVisitor {
 public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  BufferRegionCollector(Map<Var, TensorVar> buffer_data_to_buffer,
                        Target target)
      : buffer_data_to_buffer_(std::move(buffer_data_to_buffer)),
        target_(std::move(target)) {}

  Array<TensorRegion> GetReads() const { return reads_; }
  Array<TensorRegion> GetWrites() const { return writes_; }
  bool GetGlobalCopyPattern() const { return is_global_copy_pattern_; }
  bool GetTmaCopyPattern() const { return is_tma_copy_; }
  bool HasNonCopyTileOp() const { return has_non_copy_tile_op_; }

 private:
  static bool IsGlobalLikeBuffer(const TensorVar &buffer) {
    return IsGlobalBuffer(buffer) ||
           (buffer.defined() && buffer.scope().name().empty());
  }

  void HandleTileOp(const TileOperator &tile_op) {
    if (const auto *parallel = tile_op.as<ParallelOpNode>()) {
      auto nested = ffi::make_object<BufferRegionCollector>(
          buffer_data_to_buffer_, target_);
      nested->Visit(parallel->GetRoot());
      for (const TensorRegion &r : nested->GetReads()) reads_.push_back(r);
      for (const TensorRegion &w : nested->GetWrites()) writes_.push_back(w);
      is_global_copy_pattern_ =
          is_global_copy_pattern_ || nested->GetGlobalCopyPattern();
      is_tma_copy_ = is_tma_copy_ || nested->GetTmaCopyPattern();
      has_non_copy_tile_op_ =
          has_non_copy_tile_op_ || nested->HasNonCopyTileOp();
      return;
    }
    AccessRegions access = tile_op->GetAccessRegions();
    for (const TensorRegion &r : access.reads) reads_.push_back(r);
    for (const TensorRegion &w : access.writes) writes_.push_back(w);
    if (const auto *copy = tile_op.as<CopyNode>()) {
      if (IsGlobalLikeBuffer(copy->src) && IsSharedBuffer(copy->dst)) {
        is_global_copy_pattern_ = true;
      }
    }
    // Im2Col always uses TMA on Hopper.
    if (const auto *im2col = tile_op.as<Im2ColOpNode>()) {
      if (IsGlobalLikeBuffer(im2col->src_) && IsSharedBuffer(im2col->dst_)) {
        is_global_copy_pattern_ = true;
        if (TargetIsHopper(target_)) {
          is_tma_copy_ = true;
        }
      }
      return;
    }
    if (!tile_op.as<CopyNode>()) {
      has_non_copy_tile_op_ = true;
    }
  }

  Optional<VisitInterrupt> Visit_(const TensorStoreObj *op) final {
    if (auto tv = op->dest.as<TensorVar>()) {
      writes_.push_back(PointTensorRegion(tv.value(), op->indices, op->loc));
      is_global_read_ = false;
      Visit(op->value);
      if (is_global_read_ && IsSharedBuffer(tv.value())) {
        is_global_copy_pattern_ = true;
      }
      for (const PrimExpr &index : op->indices) {
        Visit(index);
      }
      is_global_read_ = false;
      return std::nullopt;
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const TensorLoadObj *op) final {
    if (auto tv = op->source.as<TensorVar>()) {
      reads_.push_back(PointTensorRegion(tv.value(), op->indices, op->loc));
      if (IsGlobalLikeBuffer(tv.value()) && !within_condition_expr_) {
        is_global_read_ = true;
      }
      bool saved_global_read = is_global_read_;
      for (const PrimExpr &index : op->indices) {
        Visit(index);
      }
      is_global_read_ = saved_global_read;
      return std::nullopt;
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const CallObj *op) final {
    if (op->op.same_as(tirx::masked_store_op()) && op->args.size() >= 4) {
      if (auto tv = op->args[0].as<TensorVar>()) {
        Array<PrimExpr> indices;
        for (size_t i = 2; i + 1 < op->args.size(); ++i) {
          indices.push_back(op->args[i].as_or_throw<PrimExpr>());
        }
        writes_.push_back(PointTensorRegion(tv.value(), indices, op->loc));
        is_global_read_ = false;
        Visit(op->args[1]);
        if (is_global_read_ && IsSharedBuffer(tv.value())) {
          is_global_copy_pattern_ = true;
        }
        for (size_t i = 2; i < op->args.size(); ++i) {
          Visit(op->args[i]);
        }
        is_global_read_ = false;
        return std::nullopt;
      }
    }
    if (op->op.same_as(tirx::masked_load_op()) && op->args.size() >= 3) {
      if (auto tv = op->args[0].as<TensorVar>()) {
        Array<PrimExpr> indices;
        for (size_t i = 1; i + 1 < op->args.size(); ++i) {
          indices.push_back(op->args[i].as_or_throw<PrimExpr>());
        }
        reads_.push_back(PointTensorRegion(tv.value(), indices, op->loc));
        if (IsGlobalLikeBuffer(tv.value()) && !within_condition_expr_) {
          is_global_read_ = true;
        }
        bool saved_global_read = is_global_read_;
        for (size_t i = 1; i < op->args.size(); ++i) {
          Visit(op->args[i]);
        }
        is_global_read_ = saved_global_read;
        return std::nullopt;
      }
    }
    if (auto tile_op = ParseOperator(GetRef<Call>(op)); tile_op.defined()) {
      HandleTileOp(tile_op);
      return StmtExprVisitor::Visit_(op);
    }
    if (op->op.same_as(tirx::address_of_op()) && !op->args.empty()) {
      Optional<TensorVar> tv;
      if (const auto *load = op->args[0].as<TensorLoadObj>()) {
        tv = load->source.as<TensorVar>();
      } else {
        tv = ResolveTensorFromExpr(op->args[0], buffer_data_to_buffer_);
      }
      if (tv.has_value()) {
        reads_.push_back(FullTensorRegion(tv.value(), op->loc));
      }
      return std::nullopt;
    }
    if (op->op.same_as(tl::access_ptr())) {
      ICHECK_EQ(op->args.size(), 3U);
      const auto *load = op->args[0].as<TensorLoadObj>();
      ICHECK(load) << "tl.access_ptr base must be a TensorLoad";
      TensorVar tv = load->source.as_or_throw<TensorVar>();
      const TensorRegion full_region = FullTensorRegion(tv, op->loc);
      const int access_mask =
          GetConservativeAccessMask(op->args[2].as_or_throw<PrimExpr>());
      if (access_mask & kAccessRead) {
        reads_.push_back(full_region);
      }
      if (access_mask & kAccessWrite) {
        writes_.push_back(full_region);
      }
      for (const PrimExpr &index : load->indices) {
        Visit(index);
      }
      Visit(op->args[1]);
      Visit(op->args[2]);
      return std::nullopt;
    }
    if (op->op.same_as(tl::tvm_access_ptr()) && op->args.size() >= 2) {
      if (auto tv = ResolveTensorFromExpr(op->args[1], buffer_data_to_buffer_)) {
        const TensorRegion full_region = FullTensorRegion(tv.value(), op->loc);
        const int access_mask =
            op->args.size() == 5U
                ? GetConservativeAccessMask(op->args[4].as_or_throw<PrimExpr>())
                : kAccessReadWrite;
        if (access_mask & kAccessRead) {
          reads_.push_back(full_region);
        }
        if (access_mask & kAccessWrite) {
          writes_.push_back(full_region);
        }
      }
      for (size_t i = 2; i < op->args.size(); ++i) {
        Visit(op->args[i]);
      }
      return std::nullopt;
    }
    if (op->op.same_as(prim::if_then_else_op()) && !op->args.empty()) {
      within_condition_expr_ = true;
      Visit(op->args[0]);
      within_condition_expr_ = false;
      for (size_t i = 1; i < op->args.size(); ++i) {
        Visit(op->args[i]);
      }
      return std::nullopt;
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const IfObj *op) final {
    within_condition_expr_ = true;
    Visit(op->condition);
    within_condition_expr_ = false;
    Visit(op->then_case);
    if (op->else_case.has_value()) {
      within_condition_expr_ = true;
      Visit(op->else_case.value());
      within_condition_expr_ = false;
    }
    return std::nullopt;
  }

  Map<Var, TensorVar> buffer_data_to_buffer_;
  Target target_;
  Array<TensorRegion> reads_;
  Array<TensorRegion> writes_;
  bool is_global_read_ = false;
  bool is_global_copy_pattern_ = false;
  bool is_tma_copy_ = false;
  bool has_non_copy_tile_op_ = false;
  bool within_condition_expr_ = false;
};

class PipelinePlanningBodyAnalyzer {
 public:
  PipelinePlanningBodyAnalyzer(Map<Var, TensorVar> buffer_data_to_buffer,
                               Target target)
      : buffer_data_to_buffer_(std::move(buffer_data_to_buffer)),
        target_(std::move(target)) {}

  std::pair<Array<TensorRegion>, Array<TensorRegion>> CollectStmtAccessRegions(
      const Stmt &stmt) const {
    auto collector = ffi::make_object<BufferRegionCollector>(
        buffer_data_to_buffer_, target_);
    collector->Visit(stmt);
    return {collector->GetReads(), collector->GetWrites()};
  }

  BufferSet CollectPipelineWriteBuffers(const Array<Stmt> &stmts) const {
    BufferSet write_buffers;
    for (const Stmt &stmt : stmts) {
      auto [_, writes] = CollectStmtAccessRegions(stmt);
      for (const TensorRegion &write : writes) {
        if (auto tv = write->source.as<TensorVar>()) {
          write_buffers.insert(tv.value());
        }
      }
    }
    return write_buffers;
  }

  bool IsReplayableScalarBindStmt(
      const Stmt &stmt, const BufferSet &pipeline_write_buffers) const {
    auto [reads, _] = CollectStmtAccessRegions(stmt);
    return IsReplayableScalarBind(stmt, reads, pipeline_write_buffers);
  }

  struct ScheduledStmtAnalysis {
    size_t original_stmt_count{0};
    size_t stage_stmt_count{0};
    Array<Stmt> scheduled_stmts;
    std::vector<size_t> scheduled_indices;
    std::vector<size_t> scheduled_stage_indices;
    Array<IntImm> replayable_bind_mask;
  };

  ScheduledStmtAnalysis AnalyzeScheduledStmts(const Array<Stmt> &stmts) const {
    BufferSet pipeline_write_buffers = CollectPipelineWriteBuffers(stmts);
    ScheduledStmtAnalysis analysis;
    analysis.original_stmt_count = stmts.size();
    analysis.replayable_bind_mask.reserve(stmts.size());
    size_t stage_stmt_index = 0;
    for (size_t i = 0; i < stmts.size(); ++i) {
      const Stmt &stmt = stmts[i];
      if (IsPipelineDeclarationStmt(stmt)) {
        continue;
      }
      bool replayable =
          IsReplayableScalarBindStmt(stmt, pipeline_write_buffers);
      analysis.replayable_bind_mask.push_back(
          IntImm::Int32(replayable ? 1 : 0));
      if (replayable) {
        ++stage_stmt_index;
        continue;
      }
      analysis.scheduled_indices.push_back(i);
      analysis.scheduled_stage_indices.push_back(stage_stmt_index);
      analysis.scheduled_stmts.push_back(stmt);
      ++stage_stmt_index;
    }
    analysis.stage_stmt_count = stage_stmt_index;
    return analysis;
  }

  Array<IntImm> FilterAnnotationsForScheduledStmts(
      const Array<IntImm> &annotations,
      const ScheduledStmtAnalysis &analysis) const {
    if (annotations.size() == analysis.scheduled_stmts.size()) {
      return annotations;
    }

    Array<IntImm> filtered;
    if (annotations.size() == analysis.stage_stmt_count) {
      for (size_t index : analysis.scheduled_stage_indices) {
        filtered.push_back(annotations[index]);
      }
    } else {
      ICHECK_EQ(annotations.size(), analysis.original_stmt_count)
          << "PipelinePlanning: expected pipeline annotation size to match "
             "the scheduled statement count, executable statement count, or "
             "original statement count";
      for (size_t index : analysis.scheduled_indices) {
        filtered.push_back(annotations[index]);
      }
    }
    ICHECK_EQ(filtered.size(), analysis.scheduled_stmts.size());
    return filtered;
  }

  static Array<Stmt> FlattenStmts(const Array<Stmt> &stmts) {
    Array<Stmt> flattened;
    std::function<void(const Stmt &)> append = [&](const Stmt &s) {
      if (const auto *seq = s.as<SeqStmtObj>()) {
        for (const Stmt &child : seq->seq) {
          append(child);
        }
      } else {
        flattened.push_back(s);
      }
    };
    for (const Stmt &stmt : stmts) {
      append(stmt);
    }
    return flattened;
  }

 private:
  Map<Var, TensorVar> buffer_data_to_buffer_;
  Target target_;
};

using ScalarVarSet = std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual>;

struct PipelineStageInfo {
  Array<TensorRegion> reads, writes;
  ScalarVarSet scalar_defs;
  ScalarVarSet scalar_uses;
  int original_stmt_index{};
  int order = -1, stage = -1;
  bool copy_stage = false;
  bool tma_copy = false;
  bool conditional_execution = false;
  bool producer_for_copy = false;
  int last_use_stmt_index = -1;
  int direct_copy_last_use_stmt_index = -1;

  bool IsFirstStage() const { return copy_stage || producer_for_copy; }
  bool IsCopyStage() const { return copy_stage; }
  bool IsTmaCopy() const { return tma_copy; }
  bool IsProducerForCopy() const { return producer_for_copy; }
  bool IsLastUseStmtIndexValid() const { return last_use_stmt_index != -1; }
};

class ScalarUseDefCollector : public StmtExprVisitor {
 public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  static std::pair<ScalarVarSet, ScalarVarSet> Collect(const Stmt &stmt) {
    auto collector = ffi::make_object<ScalarUseDefCollector>();
    collector->Visit(stmt);
    return {std::move(collector->scalar_defs_),
            std::move(collector->scalar_uses_)};
  }

 private:
  Optional<VisitInterrupt> Visit_(const BindObj *op) final {
    Visit(op->value);
    if (op->var->ty.as<TensorTypeObj>() == nullptr) {
      scalar_defs_.insert(op->var);
    }
    return std::nullopt;
  }

  Optional<VisitInterrupt> Visit_(const VarObj *op) final {
    if (def_region_kind() == kTVMFFIDefRegionKindNone) {
      scalar_uses_.insert(GetRef<Var>(op));
    }
    return std::nullopt;
  }

  ScalarVarSet scalar_defs_;
  ScalarVarSet scalar_uses_;
};

class PipelineStageAnalyzer {
 public:
  PipelineStageAnalyzer(Map<Var, TensorVar> buffer_data_to_buffer,
                        Target target, bool use_async_copy,
                        Map<Var, sym::IntSet> thread_domains)
      : buffer_data_to_buffer_(std::move(buffer_data_to_buffer)),
        target_(std::move(target)),
        use_async_copy_(use_async_copy),
        thread_domains_(std::move(thread_domains)) {}

  bool MayBeConditionallyExecuted(const Stmt &stmt) const {
    bool conditional = false;
    ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
        stmt, [&](const IfObj *) -> ffi::Expected<ffi::WalkResult> {
          conditional = true;
          return ffi::WalkResult::Interrupt();
        });
    return conditional;
  }

  bool IsAsyncProducerCandidate(const PipelineStageInfo &pinfo) const {
    if (pinfo.conditional_execution || pinfo.IsTmaCopy()) {
      return false;
    }
    return pinfo.IsCopyStage();
  }

  static bool IsGlobalLikeBuffer(const TensorVar &buffer) {
    return IsGlobalBuffer(buffer) ||
           (buffer.defined() && buffer.scope().name().empty());
  }

  bool IsPureCopyStmt(const Stmt &stmt) const {
    auto is_pure_raw_copy_value = [&](const PrimExpr &expr,
                                      const auto &self) -> bool {
      if (const auto *load = expr.as<TensorLoadObj>()) {
        if (auto tv = load->source.as<TensorVar>()) {
          return IsGlobalLikeBuffer(tv.value());
        }
        return false;
      }
      if (const auto *cast = expr.as<prim::CastObj>()) {
        return self(cast->value, self);
      }
      if (const auto *call = expr.as<CallObj>()) {
        if (call->op.same_as(tl_cast_op()) && !call->args.empty()) {
          if (auto pe = call->args[0].as<PrimExpr>()) {
            return self(pe.value(), self);
          }
        }
      }
      return false;
    };

    bool saw_copy = false;
    bool saw_non_copy_tile_op = false;
    bool saw_non_copy_buffer_store = false;
    ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
        stmt,
        [&](const TensorStoreObj *store) -> ffi::Expected<ffi::WalkResult> {
          if (saw_non_copy_tile_op || saw_non_copy_buffer_store) {
            return ffi::WalkResult::Interrupt();
          }
          saw_copy = true;
          auto tv = store->dest.as<TensorVar>();
          if (!tv.has_value() ||
              (!IsSharedBuffer(tv.value()) &&
               !IsLocalBuffer(tv.value(), /*allow_var=*/true)) ||
              !is_pure_raw_copy_value(store->value, is_pure_raw_copy_value)) {
            saw_non_copy_buffer_store = true;
            return ffi::WalkResult::Interrupt();
          }
          return ffi::WalkResult::Advance();
        },
        [&](const CallObj *call) -> ffi::Expected<ffi::WalkResult> {
          if (saw_non_copy_tile_op || saw_non_copy_buffer_store) {
            return ffi::WalkResult::Interrupt();
          }
          auto tile_op = ParseOperator(GetRef<Call>(call));
          if (!tile_op.defined()) {
            return ffi::WalkResult::Advance();
          }
          if (const auto *parallel = tile_op.as<ParallelOpNode>()) {
            if (IsPureCopyStmt(parallel->GetRoot())) {
              saw_copy = true;
            } else {
              saw_non_copy_tile_op = true;
              return ffi::WalkResult::Interrupt();
            }
            return ffi::WalkResult::Skip();
          }
          if (tile_op.as<CopyNode>() || tile_op.as<Im2ColOpNode>()) {
            saw_copy = true;
            return ffi::WalkResult::Skip();
          }
          saw_non_copy_tile_op = true;
          return ffi::WalkResult::Interrupt();
        });
    return saw_copy && !saw_non_copy_tile_op && !saw_non_copy_buffer_store;
  }

  Optional<TileOperator> GetSinglePureCopyTileOp(const Stmt &stmt) const {
    Optional<TileOperator> copy_tile_op;
    bool saw_non_copy_tile_op = false;
    bool saw_multiple_copy_ops = false;
    ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
        stmt, [&](const CallObj *call) -> ffi::Expected<ffi::WalkResult> {
          if (saw_non_copy_tile_op || saw_multiple_copy_ops) {
            return ffi::WalkResult::Interrupt();
          }
          auto tile_op = ParseOperator(GetRef<Call>(call));
          if (!tile_op.defined()) {
            return ffi::WalkResult::Advance();
          }
          if (tile_op.as<CopyNode>() || tile_op.as<Im2ColOpNode>()) {
            if (copy_tile_op.has_value()) {
              saw_multiple_copy_ops = true;
              copy_tile_op = std::nullopt;
              return ffi::WalkResult::Interrupt();
            }
            copy_tile_op = tile_op;
            return ffi::WalkResult::Skip();
          }
          saw_non_copy_tile_op = true;
          copy_tile_op = std::nullopt;
          return ffi::WalkResult::Interrupt();
        });
    if (saw_non_copy_tile_op || saw_multiple_copy_ops) {
      return std::nullopt;
    }
    return copy_tile_op;
  }

  void ClassifyCopyLikeStage(const Stmt &stmt, PipelineStageInfo *pinfo) const {
    ICHECK(pinfo != nullptr);
    if (pinfo->conditional_execution || pinfo->copy_stage) {
      return;
    }
    auto copy_tile_op = GetSinglePureCopyTileOp(stmt);
    if (!copy_tile_op.has_value()) {
      return;
    }
    if (const auto *copy = copy_tile_op.value().as<CopyNode>()) {
      if (!IsGlobalLikeBuffer(copy->src) || !IsSharedBuffer(copy->dst)) {
        return;
      }
      pinfo->copy_stage = true;
      return;
    }
    if (const auto *im2col = copy_tile_op.value().as<Im2ColOpNode>()) {
      if (!IsGlobalLikeBuffer(im2col->src_) || !IsSharedBuffer(im2col->dst_)) {
        return;
      }
      pinfo->copy_stage = true;
      pinfo->tma_copy = TargetIsHopper(target_);
    }
  }

  void AnalyzeCopyLastUse(
      std::vector<PipelineStageInfo> *pipeline_stage_infos) const {
    for (auto &pinfo : *pipeline_stage_infos) {
      if (!pinfo.IsCopyStage()) {
        continue;
      }

      for (int i = pinfo.original_stmt_index + 1;
           i < static_cast<int>(pipeline_stage_infos->size()); ++i) {
        for (const TensorRegion &read : (*pipeline_stage_infos)[i].reads) {
          if (std::find_if(pinfo.writes.begin(), pinfo.writes.end(),
                           [&](const TensorRegion &r) {
                             return PipelineRegionsMayConflict(r, read,
                                                               thread_domains_);
                           }) != pinfo.writes.end()) {
            pinfo.last_use_stmt_index = std::max(pinfo.last_use_stmt_index, i);
          }
        }

        for (const TensorRegion &write : (*pipeline_stage_infos)[i].writes) {
          if (std::find_if(pinfo.writes.begin(), pinfo.writes.end(),
                           [&](const TensorRegion &r) {
                             return PipelineRegionsMayConflict(r, write,
                                                               thread_domains_);
                           }) != pinfo.writes.end()) {
            String buf_name = "<tensor>";
            if (auto tv = write->source.as<TensorVar>()) {
              buf_name = tv.value()->name;
            }
            LOG(FATAL) << "Pipeline planning error: Multiple writes to "
                          "overlapping buffer regions detected. "
                       << "Stage " << pinfo.original_stmt_index << " and stage "
                       << i << " are both writing to buffer '" << buf_name
                       << "' with overlapping regions. This is not supported "
                          "in pipeline planning.";
          }
        }
      }
      pinfo.direct_copy_last_use_stmt_index = pinfo.last_use_stmt_index;
    }
  }

  using ScalarDefMap =
      std::unordered_map<Var, int, ObjectPtrHash, ObjectPtrEqual>;

  ScalarDefMap BuildScalarDefMap(
      const std::vector<PipelineStageInfo> &pipeline_stage_infos) const {
    ScalarDefMap scalar_def_to_stmt;
    for (int i = 0; i < static_cast<int>(pipeline_stage_infos.size()); ++i) {
      for (const Var &var : pipeline_stage_infos[i].scalar_defs) {
        scalar_def_to_stmt.emplace(var, i);
      }
    }
    return scalar_def_to_stmt;
  }

  std::vector<int> FindBufferProducerIndices(
      int consumer_idx,
      const std::vector<PipelineStageInfo> &pipeline_stage_infos) const {
    std::vector<int> producer_indices;
    const auto &consumer = pipeline_stage_infos[consumer_idx];
    for (int producer_idx = 0; producer_idx < consumer_idx; ++producer_idx) {
      const auto &producer = pipeline_stage_infos[producer_idx];
      bool conflicts = false;
      for (const TensorRegion &write : producer.writes) {
        for (const TensorRegion &read : consumer.reads) {
          if (PipelineRegionsMayConflict(write, read, thread_domains_)) {
            conflicts = true;
            break;
          }
        }
        if (conflicts) {
          break;
        }
      }
      if (conflicts) {
        producer_indices.push_back(producer_idx);
      }
    }
    return producer_indices;
  }

  std::vector<int> FindScalarProducerIndices(
      int consumer_idx, const ScalarDefMap &scalar_def_to_stmt,
      const std::vector<PipelineStageInfo> &pipeline_stage_infos) const {
    std::vector<int> producer_indices;
    for (const Var &var : pipeline_stage_infos[consumer_idx].scalar_uses) {
      auto it = scalar_def_to_stmt.find(var);
      if (it == scalar_def_to_stmt.end() || it->second >= consumer_idx) {
        continue;
      }
      if (std::find(producer_indices.begin(), producer_indices.end(),
                    it->second) == producer_indices.end()) {
        producer_indices.push_back(it->second);
      }
    }
    std::sort(producer_indices.begin(), producer_indices.end());
    return producer_indices;
  }

  bool PropagateProducersForCopy(
      std::vector<PipelineStageInfo> *pipeline_stage_infos) const {
    ScalarDefMap scalar_def_to_stmt = BuildScalarDefMap(*pipeline_stage_infos);
    std::vector<std::unordered_set<int>> anchor_candidates(
        pipeline_stage_infos->size());
    std::deque<std::pair<int, int>> worklist;

    for (int i = 0; i < static_cast<int>(pipeline_stage_infos->size()); ++i) {
      const auto &pinfo = (*pipeline_stage_infos)[i];
      if (pinfo.IsCopyStage() && pinfo.IsLastUseStmtIndexValid()) {
        anchor_candidates[i].insert(pinfo.last_use_stmt_index);
        worklist.emplace_back(i, pinfo.last_use_stmt_index);
      }
    }

    auto relax_producer = [&](int producer_idx, int root_anchor) {
      auto &producer = (*pipeline_stage_infos)[producer_idx];
      if (producer.IsTmaCopy()) {
        return false;
      }
      if (!producer.IsCopyStage()) {
        producer.producer_for_copy = true;
      }
      if (anchor_candidates[producer_idx].insert(root_anchor).second) {
        worklist.emplace_back(producer_idx, root_anchor);
      }
      return true;
    };

    while (!worklist.empty()) {
      auto [consumer_idx, root_anchor] = worklist.front();
      worklist.pop_front();

      for (int producer_idx : FindScalarProducerIndices(
               consumer_idx, scalar_def_to_stmt, *pipeline_stage_infos)) {
        if (!relax_producer(producer_idx, root_anchor)) {
          return false;
        }
      }
      for (int producer_idx :
           FindBufferProducerIndices(consumer_idx, *pipeline_stage_infos)) {
        if (!relax_producer(producer_idx, root_anchor)) {
          return false;
        }
      }
    }

    ResolveFirstStageAnchors(anchor_candidates, pipeline_stage_infos);
    return true;
  }

  void ResolveFirstStageAnchors(
      const std::vector<std::unordered_set<int>> &anchor_candidates,
      std::vector<PipelineStageInfo> *pipeline_stage_infos) const {
    const int num_stmts = static_cast<int>(pipeline_stage_infos->size());
    std::vector<int> resolved_anchors(num_stmts, -1);
    for (int i = num_stmts - 1; i >= 0; --i) {
      if (anchor_candidates[i].empty()) {
        continue;
      }

      int resolved_anchor = num_stmts;
      for (int anchor : anchor_candidates[i]) {
        ICHECK_GE(anchor, 0);
        ICHECK_LT(anchor, num_stmts);
        ICHECK_GT(anchor, i)
            << "Pipeline planning error: first-stage scheduling anchors must "
               "advance toward a consumer";
        const auto &anchor_info = (*pipeline_stage_infos)[anchor];
        if (anchor_info.IsFirstStage() && !anchor_candidates[anchor].empty()) {
          ICHECK_NE(resolved_anchors[anchor], -1);
          resolved_anchor = std::min(resolved_anchor, resolved_anchors[anchor]);
        } else {
          resolved_anchor = std::min(resolved_anchor, anchor);
        }
      }
      ICHECK_LT(resolved_anchor, num_stmts);
      resolved_anchors[i] = resolved_anchor;
      (*pipeline_stage_infos)[i].last_use_stmt_index = resolved_anchor;
    }
  }

  void ValidateScalarDependencies(
      const std::vector<PipelineStageInfo> &pipeline_stage_infos) const {
    auto scalar_def_to_stmt = BuildScalarDefMap(pipeline_stage_infos);
    for (int consumer_idx = 0;
         consumer_idx < static_cast<int>(pipeline_stage_infos.size());
         ++consumer_idx) {
      const auto &consumer = pipeline_stage_infos[consumer_idx];
      for (const Var &var : consumer.scalar_uses) {
        auto it = scalar_def_to_stmt.find(var);
        if (it == scalar_def_to_stmt.end() || it->second == consumer_idx) {
          continue;
        }
        const auto &producer = pipeline_stage_infos[it->second];
        ICHECK_EQ(producer.stage, consumer.stage)
            << "Pipeline planning error: scalar dependency from statement "
            << producer.original_stmt_index << " to statement "
            << consumer.original_stmt_index
            << " crosses pipeline stages. Scheduled scalar Bind statements "
               "must stay in the same stage as their consumers.";
        if (producer.stage == consumer.stage) {
          ICHECK_LT(producer.order, consumer.order)
              << "Pipeline planning error: scalar dependency from statement "
              << producer.original_stmt_index << " to statement "
              << consumer.original_stmt_index
              << " is reordered within the same pipeline stage.";
        }
      }
    }
  }

  bool EmitImplicitAsyncAnnotations(
      const std::vector<PipelineStageInfo> &pipeline_stage_infos,
      Map<String, Any> *annotations) const {
    if (!TargetHasAsyncCopy(target_) || !use_async_copy_) {
      return false;
    }

    std::vector<int> async_group_ids(pipeline_stage_infos.size(), -1);
    std::vector<int> stmt_indices_by_order(pipeline_stage_infos.size());
    std::iota(stmt_indices_by_order.begin(), stmt_indices_by_order.end(), 0);
    std::stable_sort(stmt_indices_by_order.begin(), stmt_indices_by_order.end(),
                     [&](int lhs, int rhs) {
                       if (pipeline_stage_infos[lhs].order !=
                           pipeline_stage_infos[rhs].order) {
                         return pipeline_stage_infos[lhs].order <
                                pipeline_stage_infos[rhs].order;
                       }
                       return lhs < rhs;
                     });

    int next_async_group_id = 0;
    std::map<std::pair<int, int>, int> implicit_group_ids;
    for (int stmt_idx : stmt_indices_by_order) {
      const auto &pinfo = pipeline_stage_infos[stmt_idx];
      if (!IsAsyncProducerCandidate(pinfo)) {
        continue;
      }
      auto producers =
          FindBufferProducerIndices(stmt_idx, pipeline_stage_infos);
      if (std::any_of(producers.begin(), producers.end(),
                      [&](int producer_idx) {
                        return IsAsyncProducerCandidate(
                            pipeline_stage_infos[producer_idx]);
                      })) {
        continue;
      }
      auto key =
          std::make_pair(pinfo.stage, pinfo.direct_copy_last_use_stmt_index);
      auto [it, inserted] =
          implicit_group_ids.emplace(key, next_async_group_id);
      if (inserted) {
        ++next_async_group_id;
      }
      async_group_ids[stmt_idx] = it->second;
    }

    if (next_async_group_id == 0) {
      return false;
    }

    Array<IntImm> async_producers;
    Array<IntImm> async_producer_groups;
    async_producers.reserve(pipeline_stage_infos.size());
    async_producer_groups.reserve(pipeline_stage_infos.size());
    std::unordered_set<int> async_stage_ids;
    for (size_t i = 0; i < pipeline_stage_infos.size(); ++i) {
      bool is_async_producer = async_group_ids[i] != -1;
      async_producers.push_back(IntImm::Int32(is_async_producer ? 1 : 0));
      async_producer_groups.push_back(IntImm::Int32(async_group_ids[i]));
      if (is_async_producer) {
        async_stage_ids.insert(pipeline_stage_infos[i].stage);
      }
    }

    annotations->Set(kPipelineAsyncProducers, std::move(async_producers));
    annotations->Set(kPipelineAsyncProducerGroups,
                     std::move(async_producer_groups));

    std::vector<int> sorted_async_stage_ids(async_stage_ids.begin(),
                                            async_stage_ids.end());
    std::sort(sorted_async_stage_ids.begin(), sorted_async_stage_ids.end());
    Array<IntImm> async_stages;
    async_stages.reserve(sorted_async_stage_ids.size());
    for (int stage_id : sorted_async_stage_ids) {
      async_stages.push_back(IntImm::Int32(stage_id));
    }
    annotations->Set(kSoftwarePipelineAsyncStages, std::move(async_stages));
    return true;
  }

  void MaybeAnnotateLegacyAsyncPipelineLoop(const Array<Stmt> &pipeline_stmts,
                                            const Array<IntImm> &order_array,
                                            const Array<IntImm> &stage_array,
                                            Map<String, Any> *annotations) {
    if (!TargetHasAsyncCopy(target_) || !use_async_copy_) {
      return;
    }
    ICHECK_EQ(pipeline_stmts.size(), order_array.size());
    ICHECK_EQ(pipeline_stmts.size(), stage_array.size());

    std::vector<PipelineStageInfo> pipeline_stage_infos;
    pipeline_stage_infos.reserve(pipeline_stmts.size());
    for (size_t i = 0; i < pipeline_stmts.size(); ++i) {
      auto pinfo =
          MakePipelineStageInfo(pipeline_stmts[i], static_cast<int>(i));
      ClassifyCopyLikeStage(pipeline_stmts[i], &pinfo);
      pinfo.order = static_cast<int>(IntImmVal(order_array[i]));
      pinfo.stage = static_cast<int>(IntImmVal(stage_array[i]));
      if (!pinfo.IsCopyStage() && !pinfo.conditional_execution &&
          pinfo.stage == 0) {
        bool reads_global = false;
        bool writes_shared = false;
        for (const TensorRegion &read : pinfo.reads) {
          if (auto tv = read->source.as<TensorVar>();
              tv.has_value() && IsGlobalLikeBuffer(tv.value())) {
            reads_global = true;
            break;
          }
        }
        for (const TensorRegion &write : pinfo.writes) {
          if (auto tv = write->source.as<TensorVar>();
              tv.has_value() && IsSharedBuffer(tv.value())) {
            writes_shared = true;
            break;
          }
        }
        if (reads_global && writes_shared) {
          pinfo.copy_stage = true;
        }
      }
      pipeline_stage_infos.push_back(std::move(pinfo));
    }

    AnalyzeCopyLastUse(&pipeline_stage_infos);
    EmitImplicitAsyncAnnotations(pipeline_stage_infos, annotations);
  }

  PipelineStageInfo MakePipelineStageInfo(const Stmt &stmt, int idx) {
    auto collector = ffi::make_object<BufferRegionCollector>(
        buffer_data_to_buffer_, target_);
    collector->Visit(stmt);
    PipelineStageInfo pinfo;
    pinfo.reads = collector->GetReads();
    pinfo.writes = collector->GetWrites();
    auto [scalar_defs, scalar_uses] = ScalarUseDefCollector::Collect(stmt);
    pinfo.scalar_defs = std::move(scalar_defs);
    pinfo.scalar_uses = std::move(scalar_uses);
    pinfo.original_stmt_index = idx;
    pinfo.conditional_execution = MayBeConditionallyExecuted(stmt);
    bool pure_copy_stage =
        collector->GetGlobalCopyPattern() && IsPureCopyStmt(stmt);
    pinfo.copy_stage = pure_copy_stage;
    pinfo.tma_copy = pure_copy_stage && !pinfo.conditional_execution &&
                     collector->GetTmaCopyPattern();
    ClassifyCopyLikeStage(stmt, &pinfo);
    return pinfo;
  }

 private:
  Map<Var, TensorVar> buffer_data_to_buffer_;
  Target target_;
  bool use_async_copy_{};
  Map<Var, sym::IntSet> thread_domains_;
};

class PipelinePlanner : public StmtExprMutator {
 public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static SeqStmt Substitute(const tirx::Function &f,
                            bool use_async_copy = true) {
    auto target_opt = f->GetAttr(tvm::attr::kTarget);
    ICHECK(target_opt.has_value())
        << "PipelinePlanning: Require the target attribute";
    auto substituter =
        ffi::make_object<PipelinePlanner>(target_opt.value(), use_async_copy);
    substituter->thread_domains_ = CollectPipelineThreadDomains(f->body);
    for (const Var &param : f->params) {
      if (auto tv = param.as<TensorVar>()) {
        substituter->buffer_data_to_buffer_.Set(param, tv.value());
      }
    }
    return substituter->Mutate(f->body, InplaceMode::kDisallow)
        .ValueOrUnchanged(f->body);
  }

  PipelinePlanner(Target target, bool use_async_copy)
      : target_(std::move(target)), use_async_copy_(use_async_copy) {}

 private:
  using ScheduledStmtAnalysis =
      PipelinePlanningBodyAnalyzer::ScheduledStmtAnalysis;

  PipelineStageAnalyzer MakeStageAnalyzer() const {
    return PipelineStageAnalyzer(buffer_data_to_buffer_, target_,
                                 use_async_copy_, thread_domains_);
  }

  PipelinePlanningBodyAnalyzer MakeBodyAnalyzer() const {
    return PipelinePlanningBodyAnalyzer(buffer_data_to_buffer_, target_);
  }

  UnchangedOr<Any> Mutate(AnyView input, InplaceMode inplace_mode) override {
    if (input.as<ExprObj>()) return ffi::Unchanged();
    return StmtExprMutator::Mutate(input, inplace_mode);
  }

  UnchangedOr<Stmt> Mutate_(const BindObj *op,
                            InplaceMode inplace_mode) final {
    if (auto tv = op->var.as<TensorVar>()) {
      buffer_data_to_buffer_.Set(op->var, tv.value());
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  UnchangedOr<Stmt> Mutate_(const ForObj *loop,
                            InplaceMode inplace_mode) final {
    auto order_anno = loop->annotations.Get("tl_pipeline_order");
    auto stage_anno = loop->annotations.Get("tl_pipeline_stage");
    auto num_stages_anno = loop->annotations.Get("num_stages");
    auto body_analyzer = MakeBodyAnalyzer();
    auto stage_analyzer = MakeStageAnalyzer();

    if (order_anno.has_value() && stage_anno.has_value()) {
      Array<IntImm> order_array = ExtractIntImmArray(order_anno.value());
      Array<IntImm> stage_array = ExtractIntImmArray(stage_anno.value());

      Map<String, Any> annotations;
      for (const auto &[key, value] : loop->annotations) {
        if (key != "tl_pipeline_order" && key != "tl_pipeline_stage") {
          annotations.Set(key, value);
        }
      }
      if (TargetHasAsyncCopy(target_) && use_async_copy_) {
        annotations.Set(kSoftwarePipelineAsyncStages,
                        Array<IntImm>{IntImm::Int32(0)});
      }
      Array<Stmt> pipeline_body_stmts = NormalizePipelineBody(loop->body);
      Array<Stmt> pipeline_stmts =
          PipelinePlanningBodyAnalyzer::FlattenStmts(pipeline_body_stmts);
      ScheduledStmtAnalysis analysis =
          body_analyzer.AnalyzeScheduledStmts(pipeline_stmts);
      ICHECK(!analysis.scheduled_stmts.empty())
          << "PipelinePlanning: explicit pipeline annotations have no "
             "schedulable statements after removing replayable scalar Bind "
             "statements";
      Array<IntImm> filtered_order_array =
          body_analyzer.FilterAnnotationsForScheduledStmts(order_array,
                                                           analysis);
      Array<IntImm> filtered_stage_array =
          body_analyzer.FilterAnnotationsForScheduledStmts(stage_array,
                                                           analysis);
      annotations.Set(kSoftwarePipelineOrder, filtered_order_array);
      annotations.Set(kSoftwarePipelineStage, filtered_stage_array);

      if (pipeline_stmts.size() == pipeline_body_stmts.size()) {
        bool flatten_preserved_original_order = true;
        for (size_t i = 0; i < pipeline_stmts.size(); ++i) {
          if (!pipeline_stmts[i].same_as(pipeline_body_stmts[i])) {
            flatten_preserved_original_order = false;
            break;
          }
        }
        if (flatten_preserved_original_order &&
            std::any_of(analysis.replayable_bind_mask.begin(),
                        analysis.replayable_bind_mask.end(),
                        [](const IntImm &v) { return IntImmVal(v) != 0; })) {
          annotations.Set(kPipelineReplayableScalarBinds,
                          analysis.replayable_bind_mask);
        }
      }
      stage_analyzer.MaybeAnnotateLegacyAsyncPipelineLoop(
          analysis.scheduled_stmts, filtered_order_array, filtered_stage_array,
          &annotations);
      auto for_node = GetRef<For>(loop);
      auto *n = for_node.CopyOnWrite();
      n->annotations = std::move(annotations);
      n->body = SeqStmt(MakePipelineBody(pipeline_body_stmts));
      return for_node;
    }

    if (!num_stages_anno.has_value()) {
      return StmtExprMutator::Mutate_(loop, inplace_mode);
    }
    auto num_stages_opt = TryGetIntAnnotation(loop->annotations, "num_stages");
    ICHECK(num_stages_opt.has_value());
    int num_stages = static_cast<int>(*num_stages_opt);

    if (TargetIsRocm(target_) && !TargetIsGfx950(target_) && num_stages >= 1) {
      For stripped = GetRef<For>(loop);
      Map<String, Any> annotations;
      for (const auto &[key, value] : loop->annotations) {
        if (key != "num_stages") {
          annotations.Set(key, value);
        }
      }
      stripped.CopyOnWrite()->annotations = std::move(annotations);
      auto body_mut =
          StmtExprMutator::Mutate_(stripped.get(), InplaceMode::kDisallow);
      return std::move(body_mut).ValueOrUnchanged(stripped);
    }

    Array<Stmt> pipeline_body_stmts = NormalizePipelineBody(loop->body);
    ICHECK(num_stages >= 1);
    ICHECK(loop->kind == ForKind::kDefault);

    Array<Stmt> flat_stmts =
        PipelinePlanningBodyAnalyzer::FlattenStmts(pipeline_body_stmts);
    ScheduledStmtAnalysis analysis =
        body_analyzer.AnalyzeScheduledStmts(flat_stmts);
    ICHECK(!analysis.scheduled_stmts.empty())
        << "PipelinePlanning: loop has no schedulable statements after "
           "removing replayable scalar Bind statements";

    std::vector<PipelineStageInfo> pipeline_stage_infos;
    pipeline_stage_infos.reserve(analysis.scheduled_stmts.size());
    for (size_t i = 0; i < analysis.scheduled_stmts.size(); ++i) {
      pipeline_stage_infos.push_back(stage_analyzer.MakePipelineStageInfo(
          analysis.scheduled_stmts[i], static_cast<int>(i)));
    }

    stage_analyzer.AnalyzeCopyLastUse(&pipeline_stage_infos);

    if (!stage_analyzer.PropagateProducersForCopy(&pipeline_stage_infos)) {
      For sequential = GetRef<For>(loop);
      sequential.CopyOnWrite()->annotations.erase("num_stages");
      auto body_mut =
          StmtExprMutator::Mutate_(sequential.get(), InplaceMode::kDisallow);
      return std::move(body_mut).ValueOrUnchanged(sequential);
    }

    // Stage 1: create pipeline stages and assign order.
    int order_idx = 0;
    for (auto &pinfo : pipeline_stage_infos) {
      if (pinfo.IsFirstStage() && pinfo.IsLastUseStmtIndexValid()) {
        continue;
      }
      pinfo.order = order_idx++;
      pinfo.stage = num_stages;

      for (auto &pinfo_1 : pipeline_stage_infos) {
        if (pinfo_1.IsFirstStage() &&
            pinfo_1.last_use_stmt_index == pinfo.original_stmt_index) {
          pinfo_1.order = order_idx++;
          pinfo_1.stage = 0;
        }
      }
    }

    ICHECK(static_cast<size_t>(order_idx) == pipeline_stage_infos.size())
        << "The number of stages should be equal to the number of pipeline "
           "stages. Got "
        << order_idx << " stages and " << pipeline_stage_infos.size()
        << " pipeline stages.";

    // Step 2: if all copies are at the end, rotate them to the start and
    // decrement non-copy stage indices.
    int copy_stage_at_end = [&]() {
      int copy_stage_cnt = 0;
      int copy_order_min = static_cast<int>(pipeline_stage_infos.size());
      int non_copy_order_max = 0;
      for (const auto &pinfo : pipeline_stage_infos) {
        if (pinfo.IsFirstStage()) {
          copy_stage_cnt++;
          copy_order_min = std::min(copy_order_min, pinfo.order);
        } else {
          non_copy_order_max = std::max(non_copy_order_max, pinfo.order);
        }
      }
      if (copy_order_min > non_copy_order_max) {
        return copy_stage_cnt;
      }
      return -1;
    }();
    if (copy_stage_at_end > 0 && num_stages >= 2) {
      for (auto &pinfo : pipeline_stage_infos) {
        pinfo.order = (pinfo.order + copy_stage_at_end) %
                      static_cast<int>(pipeline_stage_infos.size());
        if (!pinfo.IsCopyStage() && !pinfo.IsProducerForCopy()) {
          pinfo.stage--;
        }
      }
    }

    stage_analyzer.ValidateScalarDependencies(pipeline_stage_infos);

    Map<String, Any> annotations;
    for (const auto &[key, value] : loop->annotations) {
      if (key != "num_stages") {
        annotations.Set(key, value);
      }
    }
    annotations.Set("tl_pipelined_num_stages", IntImm::Int32(num_stages));

    Array<IntImm> orders, stages;
    orders.reserve(pipeline_stage_infos.size());
    stages.reserve(pipeline_stage_infos.size());
    for (const auto &pinfo : pipeline_stage_infos) {
      orders.push_back(IntImm::Int32(pinfo.order));
      stages.push_back(IntImm::Int32(pinfo.stage));
    }

    annotations.Set(kSoftwarePipelineStage, std::move(stages));
    annotations.Set(kSoftwarePipelineOrder, std::move(orders));
    if (std::any_of(analysis.replayable_bind_mask.begin(),
                    analysis.replayable_bind_mask.end(),
                    [](const IntImm &v) { return IntImmVal(v) != 0; })) {
      annotations.Set(kPipelineReplayableScalarBinds,
                      analysis.replayable_bind_mask);
    }

    {
      Array<IntImm> tma_copies;
      tma_copies.reserve(pipeline_stage_infos.size());
      bool has_tma_copy = false;
      for (const auto &pinfo : pipeline_stage_infos) {
        bool is_tma = pinfo.IsTmaCopy();
        has_tma_copy = has_tma_copy || is_tma;
        tma_copies.push_back(IntImm::Int32(is_tma ? 1 : 0));
      }
      if (has_tma_copy) {
        annotations.Set(kPipelineTmaCopies, std::move(tma_copies));
      }
    }

    stage_analyzer.EmitImplicitAsyncAnnotations(pipeline_stage_infos,
                                                &annotations);

    SeqStmt new_body = SeqStmt(MakePipelineBody(flat_stmts));
    return For(loop->var, loop->begin, loop->end, loop->step, loop->kind,
               std::move(new_body), std::move(annotations), loop->loc);
  }

  Map<Var, TensorVar> buffer_data_to_buffer_;
  Target target_;
  bool use_async_copy_{true};
  Map<Var, sym::IntSet> thread_domains_;
};

}  // namespace

tvm::transform::Pass PipelinePlanning() {
  using namespace tirx::transform;
  auto pass_func = [=](tirx::Function f, const IRModule &m, PassContext ctx) {
    (void)m;
    bool use_async_copy =
        ctx->GetConfig<bool>("tirx.use_async_copy").value_or(true);
    SeqStmt new_body = PipelinePlanner::Substitute(f, use_async_copy);
    if (!new_body.same_as(f->body)) {
      f.CopyOnWrite()->body = std::move(new_body);
    }
    return f;
  };
  return CreateFunctionPass(pass_func, 0, "tl.PipelinePlanning");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.PipelinePlanning", PipelinePlanning);
}

}  // namespace tl
}  // namespace tvm
