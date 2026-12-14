/*!
 * \brief Inject eligible global->shared copies into PTX cp.async intrinsics.
 * \file cuda/transform/ptx_async_copy_injector.cc
 */
#include "cuda/transform/ptx_async_copy_injector.h"

#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/prim/vector_expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/stmt_functor.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "cuda/op/builtin.h"
#include "op/utils.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

class PTXAsyncCopyInjector : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit PTXAsyncCopyInjector(bool async_without_async_commit_wait)
      : async_without_async_commit_wait_(async_without_async_commit_wait) {}

  bool InjectedPTXAsyncCopy() const { return injected_ptx_async_copy_; }

  Stmt Finalize(Stmt body) {
    if (!pending_sync_copies_ || UseExplicitAsyncSemantics()) {
      pending_sync_copies_ = false;
      uncommitted_sync_copies_ = false;
      return body;
    }

    Array<Stmt> seq;
    seq.reserve(3);
    seq.push_back(std::move(body));
    AppendSyncVisibility(&seq, uncommitted_sync_copies_);
    pending_sync_copies_ = false;
    uncommitted_sync_copies_ = false;
    return SeqStmt(std::move(seq));
  }

  UnchangedOr<Stmt> Mutate_(const ForObj *op, InplaceMode inplace_mode) final {
    int previous_vectorized_lanes = current_vectorized_lanes_;
    bool pushed_vectorized_loop = false;
    if (op->kind == ForKind::kVectorized) {
      PrimExpr extent = Range::GetExtentFromBeginEnd(op->begin, op->end);
      auto extent_val = AsConstInt(extent);
      ICHECK(extent_val.has_value())
          << "Vectorized loops must have constant extent, but got " << extent;
      int lanes = static_cast<int>(*extent_val);
      if (lanes > 1 && current_vectorized_lanes_ <=
                           std::numeric_limits<int>::max() / lanes) {
        current_vectorized_lanes_ *= lanes;
        active_vectorized_loops_.push_back({op->var, lanes});
        pushed_vectorized_loop = true;
      }
    }
    auto res = StmtExprMutator::Mutate_(op, inplace_mode);
    if (pushed_vectorized_loop) {
      active_vectorized_loops_.pop_back();
    }
    current_vectorized_lanes_ = previous_vectorized_lanes;
    return res;
  }

  Optional<Stmt> TryInjectPTX(const TensorLoadObj *load,
                              const TensorStoreObj *store,
                              bool predicated = false,
                              const Optional<PrimExpr> &predicate_value =
                                  std::nullopt) {
    std::optional<CopyIndexInfo> index_info = PrepareCopyIndexInfo(load, store);
    if (!index_info.has_value()) {
      return std::nullopt;
    }

    TensorVar store_tv = store->dest.as_or_throw<TensorVar>();
    TensorVar load_tv = load->source.as_or_throw<TensorVar>();

    if (index_info->index_lanes == 1) {
      if (current_vectorized_lanes_ > 1 &&
          !HasContiguousVectorizedOffsets(index_info->src_index,
                                          index_info->dst_index)) {
        return std::nullopt;
      }
      return MakeCPAsyncStmtFromLoads(
          store_tv, TensorLoad(store_tv, store->indices),
          TensorLoad(load_tv, load->indices), index_info->per_access_num_elems,
          predicated, predicate_value);
    }

    Optional<Array<PrimExpr>> src_base_indices =
        ExtractVectorBaseIndices(load->indices);
    Optional<Array<PrimExpr>> dst_base_indices =
        ExtractVectorBaseIndices(store->indices);
    if (!src_base_indices.has_value() || !dst_base_indices.has_value()) {
      if (predicated) {
        LOG(WARNING)
            << "Cannot extract base indices from vectorized accesses for "
               "predicated cp.async; falling back to regular tensor store/load";
      }
      return std::nullopt;
    }
    return MakeCPAsyncStmtFromLoads(
        store_tv, TensorLoad(store_tv, dst_base_indices.value()),
        TensorLoad(load_tv, src_base_indices.value()),
        index_info->per_access_num_elems, predicated, predicate_value);
  }

  UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op,
                            InplaceMode inplace_mode) final {
    if (UseExplicitAsyncSemantics()) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }

    Array<Stmt> out;
    out.reserve(op->seq.size() + 2);

    CopySyncState sync_state{pending_sync_copies_, uncommitted_sync_copies_};
    pending_sync_copies_ = false;
    uncommitted_sync_copies_ = false;

    for (const Stmt &stmt : op->seq) {
      VisitedStmtInfo visited_info = VisitAndAnalyzeStmt(stmt, inplace_mode);
      bool stmt_is_pure_copy_region = visited_info.analysis.is_pure_copy_region;

      if (sync_state.open_copy_region && !stmt_is_pure_copy_region) {
        AppendSyncVisibility(&out, sync_state.uncommitted_transfers);
        sync_state.open_copy_region = false;
        sync_state.uncommitted_transfers = false;
      }

      if (sync_state.open_copy_region && sync_state.uncommitted_transfers &&
          visited_info.analysis.wait > 0) {
        out.push_back(MakeCommitGroupStmt());
        sync_state.uncommitted_transfers = false;
      }

      out.push_back(visited_info.visited);

      if (visited_info.opens_copy_region) {
        sync_state.open_copy_region = true;
        sync_state.uncommitted_transfers =
            sync_state.uncommitted_transfers ||
            visited_info.has_uncommitted_transfers;
      }

      if (visited_info.analysis.commit > 0) {
        sync_state.uncommitted_transfers = false;
      }

      if (visited_info.analysis.wait > 0) {
        sync_state.open_copy_region = false;
        sync_state.uncommitted_transfers = false;
      }
    }

    pending_sync_copies_ = sync_state.open_copy_region;
    uncommitted_sync_copies_ = sync_state.uncommitted_transfers;

    if (out.empty()) {
      return Evaluate(0);
    }
    return SeqStmt(std::move(out), op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const IfObj *op, InplaceMode inplace_mode) final {
    if (UseExplicitAsyncSemantics()) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }

    bool pending_before = pending_sync_copies_;
    bool uncommitted_before = uncommitted_sync_copies_;

    pending_sync_copies_ = pending_before;
    uncommitted_sync_copies_ = uncommitted_before;
    SeqStmt then_case =
        this->Mutate(op->then_case, inplace_mode).ValueOrUnchanged(op->then_case);
    bool pending_then = pending_sync_copies_;
    bool uncommitted_then = uncommitted_sync_copies_;

    bool pending_else = pending_before;
    bool uncommitted_else = uncommitted_before;
    Optional<SeqStmt> else_case;
    if (op->else_case.has_value()) {
      pending_sync_copies_ = pending_before;
      uncommitted_sync_copies_ = uncommitted_before;
      else_case = this->Mutate(op->else_case.value(), inplace_mode)
                      .ValueOrUnchanged(op->else_case.value());
      pending_else = pending_sync_copies_;
      uncommitted_else = uncommitted_sync_copies_;
    }

    pending_sync_copies_ = pending_then || pending_else;
    uncommitted_sync_copies_ = uncommitted_then || uncommitted_else;

    if (then_case.same_as(op->then_case) &&
        (!else_case.has_value() ||
         else_case.value().same_as(op->else_case.value()))) {
      return ffi::Unchanged();
    }
    return If(op->condition, std::move(then_case), std::move(else_case),
              op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const TensorStoreObj *store,
                            InplaceMode inplace_mode) final {
    auto store_tv = store->dest.as<TensorVar>();
    if (!store_tv.has_value() || !IsSharedBuffer(store_tv.value())) {
      return StmtExprMutator::Mutate_(store, inplace_mode);
    }

    Optional<PrimExpr> predicate = std::nullopt;
    const TensorLoadObj *load =
        MatchZeroFillBufferLoad(store->value, &predicate);
    if (load != nullptr) {
      Optional<Stmt> injected =
          TryInjectPTX(load, store, predicate.has_value(), predicate);
      if (injected.has_value()) {
        injected_ptx_async_copy_ = true;
        if (!UseExplicitAsyncSemantics()) {
          pending_sync_copies_ = true;
          uncommitted_sync_copies_ = true;
        }
        return injected.value();
      }
    }

    return StmtExprMutator::Mutate_(store, inplace_mode);
  }

private:
  bool UseExplicitAsyncSemantics() const {
    return async_without_async_commit_wait_;
  }

  struct CopyIndexInfo {
    PrimExpr src_index{UnsafeInit{}};
    PrimExpr dst_index{UnsafeInit{}};
    int index_lanes{1};
    int per_access_num_elems{0};
  };

  struct CopySyncState {
    bool open_copy_region{false};
    bool uncommitted_transfers{false};
  };

  struct ActiveVectorizedLoop {
    PrimVar loop_var{UnsafeInit{}};
    int extent{1};
  };

  static const TensorLoadObj *
  MatchZeroFillBufferLoad(const PrimExpr &value,
                          Optional<PrimExpr> *predicate) {
    if (const auto *load = value.as<TensorLoadObj>()) {
      return load;
    }

    const auto *call = value.as<CallObj>();
    if (!call || !call->op.same_as(prim::if_then_else_op()) ||
        call->args.size() != 3U) {
      return nullptr;
    }
    auto else_pe = call->args[2].as<PrimExpr>();
    if (!else_pe.has_value() || !IsZeroBitPattern(else_pe.value())) {
      return nullptr;
    }
    auto then_pe = call->args[1].as<PrimExpr>();
    if (!then_pe.has_value()) {
      return nullptr;
    }

    const TensorLoadObj *load =
        MatchZeroFillBufferLoad(then_pe.value(), predicate);
    if (load == nullptr) {
      return nullptr;
    }

    PrimExpr cond = call->args[0].as_or_throw<PrimExpr>();
    *predicate = predicate->has_value()
                     ? Optional<PrimExpr>(prim::And(cond, predicate->value()))
                     : Optional<PrimExpr>(cond);
    return load;
  }

  static Optional<PrimExpr>
  FlattenToLinearOffset(const TensorVar &buf, const Array<PrimExpr> &indices) {
    Array<PrimExpr> physical = buf.ty()->ElemOffset(indices);
    if (physical.empty()) {
      return std::nullopt;
    }
    if (physical.size() == 1U) {
      return physical[0];
    }
    if (physical.size() != buf.shape().size()) {
      return std::nullopt;
    }
    PrimExpr linear = physical[0];
    for (size_t i = 1; i < physical.size(); ++i) {
      linear = linear * buf.shape()[i] + physical[i];
    }
    return linear;
  }

  std::optional<CopyIndexInfo>
  PrepareCopyIndexInfo(const TensorLoadObj *load,
                       const TensorStoreObj *store) {
    auto load_tv = load->source.as<TensorVar>();
    auto store_tv = store->dest.as<TensorVar>();
    if (!load_tv.has_value() || !store_tv.has_value() ||
        !IsGlobalBuffer(load_tv.value())) {
      return std::nullopt;
    }

    Optional<PrimExpr> src_index_opt =
        FlattenToLinearOffset(load_tv.value(), load->indices);
    Optional<PrimExpr> dst_index_opt =
        FlattenToLinearOffset(store_tv.value(), store->indices);
    if (!src_index_opt.has_value() || !dst_index_opt.has_value()) {
      return std::nullopt;
    }

    PrimExpr src_index = src_index_opt.value();
    PrimExpr dst_index = dst_index_opt.value();
    if (src_index.ty().lanes() != dst_index.ty().lanes()) {
      return std::nullopt;
    }

    const int index_lanes = src_index.ty().lanes();
    PrimType load_ty = load->ty.as_or_throw<PrimType>();
    const int value_lanes = load_ty.lanes();
    if (value_lanes > 1 && index_lanes > 1 && value_lanes != index_lanes) {
      return std::nullopt;
    }

    const int effective_lanes = std::max(value_lanes, index_lanes);
    const int per_access_bits = effective_lanes * load_ty.bits();
    const int total_bits = per_access_bits * current_vectorized_lanes_;
    if (total_bits % 8 != 0) {
      return std::nullopt;
    }
    const int total_bytes = total_bits / 8;
    if (!IsValidCPAsyncTransferBytes(total_bytes)) {
      return std::nullopt;
    }

    CopyIndexInfo info;
    info.src_index = std::move(src_index);
    info.dst_index = std::move(dst_index);
    info.index_lanes = index_lanes;
    info.per_access_num_elems = effective_lanes;
    return info;
  }

  static Optional<PrimExpr> ExtractVectorBase(const PrimExpr &index) {
    if (index.ty().lanes() == 1) {
      return index;
    }
    if (const auto *broadcast = index.as<prim::BroadcastObj>()) {
      return broadcast->value;
    }
    if (const auto *ramp = index.as<prim::RampObj>()) {
      if (!prim::IsOne(ramp->stride)) {
        return std::nullopt;
      }
      return ramp->base;
    }

    const auto *add = index.as<prim::AddObj>();
    if (!add) {
      return std::nullopt;
    }

    const PrimExpr &lhs = add->a;
    const PrimExpr &rhs = add->b;
    if (const auto *lhs_ramp = lhs.as<prim::RampObj>()) {
      if (!prim::IsOne(lhs_ramp->stride)) {
        return std::nullopt;
      }
      if (const auto *rhs_broadcast = rhs.as<prim::BroadcastObj>()) {
        return prim::Add(lhs_ramp->base, rhs_broadcast->value);
      }
    }
    if (const auto *rhs_ramp = rhs.as<prim::RampObj>()) {
      if (!prim::IsOne(rhs_ramp->stride)) {
        return std::nullopt;
      }
      if (const auto *lhs_broadcast = lhs.as<prim::BroadcastObj>()) {
        return prim::Add(rhs_ramp->base, lhs_broadcast->value);
      }
    }
    return std::nullopt;
  }

  static Optional<Array<PrimExpr>>
  ExtractVectorBaseIndices(const Array<PrimExpr> &indices) {
    Array<PrimExpr> base_indices;
    base_indices.reserve(indices.size());
    for (const PrimExpr &index : indices) {
      Optional<PrimExpr> base = ExtractVectorBase(index);
      if (!base.has_value()) {
        return std::nullopt;
      }
      base_indices.push_back(base.value());
    }
    return base_indices;
  }

  static Expr MakeAccessPtrFromLoad(const TensorLoad &base_load, int extent,
                                    int rw_mask) {
    TensorVar tv = base_load->source.as_or_throw<TensorVar>();
    return Call(tv.ty()->DataPtrType(), tvm::tl::access_ptr(),
                {base_load, IntImm::Int32(extent), IntImm::Int32(rw_mask)});
  }

  static Optional<Stmt>
  MakeCPAsyncStmtFromLoads(const TensorVar &store_tv,
                           const TensorLoad &dst_base_load,
                           const TensorLoad &src_base_load, int num_elems,
                           bool predicated,
                           const Optional<PrimExpr> &predicate_value) {
    Expr dst_access_ptr =
        MakeAccessPtrFromLoad(dst_base_load, num_elems, /*rw_mask=*/2);
    Expr src_access_ptr =
        MakeAccessPtrFromLoad(src_base_load, num_elems, /*rw_mask=*/1);

    Array<Expr> cp_async_args;
    if (predicated) {
      ICHECK(predicate_value.has_value());
      cp_async_args = {dst_access_ptr, src_access_ptr, IntImm::Int32(num_elems),
                       predicate_value.value()};
    } else {
      cp_async_args = {dst_access_ptr, src_access_ptr, IntImm::Int32(num_elems)};
    }
    return Evaluate(
        Call(store_tv.dtype(), tvm::tl::ptx_cp_async(), std::move(cp_async_args)));
  }

  static Stmt MakeCommitGroupStmt() {
    return Evaluate(Call(PrimType::Void(), tl::ptx_commit_group(), {}));
  }

  static Stmt MakeWaitGroupStmt(int n) {
    return Evaluate(
        Call(PrimType::Void(), tl::ptx_wait_group(), {IntImm::Int32(n)}));
  }

  bool HasUnitStrideForVectorizedLoop(const PrimExpr &expr,
                                      const ActiveVectorizedLoop &loop) {
    PrimExpr prev = analyzer_.Simplify(SubstituteMap(
        expr, {{loop.loop_var, IntImm(loop.loop_var.ty(), 0)}}));

    int64_t stride = 0;
    for (int value = 1; value < loop.extent; ++value) {
      PrimExpr curr = analyzer_.Simplify(SubstituteMap(
          expr, {{loop.loop_var, IntImm(loop.loop_var.ty(), value)}}));
      PrimExpr delta = analyzer_.Simplify(curr - prev);
      auto delta_val = AsConstInt(delta);
      if (!delta_val.has_value()) {
        return false;
      }
      if (value == 1) {
        stride = *delta_val;
      } else if (*delta_val != stride) {
        return false;
      }
      prev = curr;
    }

    return stride == 1;
  }

  bool HasContiguousVectorizedOffsets(const PrimExpr &src_index,
                                      const PrimExpr &dst_index) {
    for (const auto &loop : active_vectorized_loops_) {
      if (!HasUnitStrideForVectorizedLoop(src_index, loop) ||
          !HasUnitStrideForVectorizedLoop(dst_index, loop)) {
        return false;
      }
    }
    return true;
  }

  struct CopyRegionAnalysis {
    bool is_pure_copy_region = true;
    int commit = 0;
    int wait = 0;
  };

  struct VisitedStmtInfo {
    Stmt visited{UnsafeInit{}};
    CopyRegionAnalysis analysis;
    bool opens_copy_region{false};
    bool has_uncommitted_transfers{false};
  };

  static CopyRegionAnalysis
  MergeCopyRegionAnalysis(CopyRegionAnalysis a, const CopyRegionAnalysis &b) {
    a.is_pure_copy_region = a.is_pure_copy_region && b.is_pure_copy_region;
    a.commit += b.commit;
    a.wait += b.wait;
    return a;
  }

  static CopyRegionAnalysis AnalyzeCopyRegion(const Stmt &stmt) {
    CopyRegionAnalysis out;
    if (!stmt.defined()) {
      return out;
    }
    if (const auto *seq = stmt.as<SeqStmtObj>()) {
      for (const Stmt &s : seq->seq) {
        out = MergeCopyRegionAnalysis(out, AnalyzeCopyRegion(s));
      }
      return out;
    }
    if (const auto *ite = stmt.as<IfObj>()) {
      out = MergeCopyRegionAnalysis(out, AnalyzeCopyRegion(ite->then_case));
      if (ite->else_case.has_value()) {
        out = MergeCopyRegionAnalysis(
            out, AnalyzeCopyRegion(ite->else_case.value()));
      }
      return out;
    }
    if (const auto *eval = stmt.as<EvaluateObj>()) {
      if (auto pe = eval->value.as<PrimExpr>()) {
        if (AsConstInt(pe.value()).has_value()) {
          return out;
        }
      }
      const auto *call = eval->value.as<CallObj>();
      if (!call) {
        out.is_pure_copy_region = false;
        return out;
      }
      if (call->op.same_as(tl::ptx_cp_async())) {
        return out;
      }
      if (call->op.same_as(tl::ptx_commit_group())) {
        out.commit += 1;
        return out;
      }
      if (call->op.same_as(tl::ptx_wait_group())) {
        out.wait += 1;
        return out;
      }
      out.is_pure_copy_region = false;
      return out;
    }
    if (stmt.as<BindObj>()) {
      out.is_pure_copy_region = false;
      return out;
    }
    if (const auto *region = stmt.as<RegionStmtObj>()) {
      return AnalyzeCopyRegion(region->body);
    }
    if (const auto *loop = stmt.as<ForObj>()) {
      return AnalyzeCopyRegion(loop->body);
    }
    out.is_pure_copy_region = false;
    return out;
  }

  VisitedStmtInfo VisitAndAnalyzeStmt(const Stmt &stmt,
                                      InplaceMode inplace_mode) {
    pending_sync_copies_ = false;
    uncommitted_sync_copies_ = false;

    Stmt visited = this->Mutate(stmt, inplace_mode).ValueOrUnchanged(stmt);
    VisitedStmtInfo out;
    out.visited = visited;
    out.analysis = AnalyzeCopyRegion(visited);
    out.opens_copy_region = pending_sync_copies_;
    out.has_uncommitted_transfers = uncommitted_sync_copies_;
    return out;
  }

  void AppendSyncVisibility(Array<Stmt> *seq, bool include_commit) const {
    if (include_commit) {
      seq->push_back(MakeCommitGroupStmt());
    }
    seq->push_back(MakeWaitGroupStmt(0));
  }

  bool async_without_async_commit_wait_{false};
  int current_vectorized_lanes_{1};
  std::vector<ActiveVectorizedLoop> active_vectorized_loops_;
  AnalyzerContext analyzer_;
  bool injected_ptx_async_copy_{false};
  bool pending_sync_copies_{false};
  bool uncommitted_sync_copies_{false};
};

PTXAsyncCopyInjectResult
InjectPTXAsyncCopy(const Stmt &body, bool async_without_async_commit_wait) {
  auto injector =
      ffi::make_object<PTXAsyncCopyInjector>(async_without_async_commit_wait);
  Stmt injected =
      injector->Mutate(body, InplaceMode::kDisallow).ValueOrUnchanged(body);
  return {injector->Finalize(std::move(injected)),
          injector->InjectedPTXAsyncCopy()};
}

} // namespace tl
} // namespace tvm
