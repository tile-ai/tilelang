/*!
 * \file producer_consumer_ws.cc
 * \brief Warp-specialized producer/consumer rewriting at the tile-op level.
 */

#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/target/target.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/gpu.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <algorithm>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cuda/op/builtin.h"
#include "cuda/op/copy.h"
#include "cuda/target_utils.h"
#include "layout/cute_layout.h"
#include "multi_version_buffer_rewriter.h"
#include "op/copy.h"
#include "op/fill.h"
#include "op/gemm.h"
#include "op/gemm_blockscaled.h"
#include "op/operator.h"
#include "op/tl_ops.h"
#include "op/utils.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "transform/common/attr.h"
#include "transform/common/mbarrier.h"
#include "transform/common/pipeline_utils.h"
#include "transform/common/stmt_attr_utils.h"
#include "ws_analysis.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

// ---------------------------------------------------------------------------
// Utilities
// ---------------------------------------------------------------------------

void FlattenSeqStmt(const Stmt &s, Array<Stmt> *out) {
  if (const auto *seq = s.as<SeqStmtObj>()) {
    for (const Stmt &sub : seq->seq) {
      FlattenSeqStmt(sub, out);
    }
  } else {
    out->push_back(s);
  }
}

static constexpr const char *kTiledWSApplied = "tl_tiled_ws_applied";

// ---------------------------------------------------------------------------
// PhaseCounter: local counter for correct barrier parity in guarded loops
// ---------------------------------------------------------------------------
struct PhaseCounter {
  TensorVar buf{UnsafeInit{}};

  static PhaseCounter Create(const std::string &name) {
    TensorType ty({IntImm::Int32(1)}, PrimType::Int(32),
                  runtime::MemoryScope::Get("local"));
    return {TensorVar(name, std::move(ty))};
  }

  PrimExpr Load() const { return TensorLoad(buf, {IntImm::Int32(0)}); }

  Stmt Init() const {
    return TensorStore(buf, {IntImm::Int32(0)}, IntImm::Int32(0));
  }

  Stmt Increment() const {
    return TensorStore(buf, {IntImm::Int32(0)}, Load() + IntImm::Int32(1));
  }

  Stmt WrapLoopWithAlloc(Stmt loop) const {
    return SeqStmt({MakeAllocTensorStmt(buf), Init(), std::move(loop)});
  }

  Stmt AllocOnly() const { return MakeAllocTensorStmt(buf); }
  Stmt InitStmt() const { return Init(); }

  PrimExpr StageExpr(int num_stages) const {
    return prim::FloorMod(Load(), IntImm::Int32(num_stages));
  }

  PrimExpr ParityExpr(int num_stages) const {
    PrimExpr stages = IntImm::Int32(num_stages);
    return prim::FloorMod(prim::FloorDiv(Load(), stages), IntImm::Int32(2));
  }
};

// ---------------------------------------------------------------------------
// MVBStageIndexReplacer: rewrite compiler-generated version indices
// ---------------------------------------------------------------------------
class MVBStageIndexReplacer : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit MVBStageIndexReplacer(Optional<PrimExpr> replacement)
      : replacement_(std::move(replacement)) {}

  static Stmt Replace(const Stmt &stmt, Optional<PrimExpr> replacement) {
    auto r = ffi::make_object<MVBStageIndexReplacer>(std::move(replacement));
    return r->Mutate(stmt, InplaceMode::kDisallow).ValueOrUnchanged(stmt);
  }

private:
  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode inplace_mode) final {
    if (op->op.same_as(mvb_stage_index())) {
      ICHECK_EQ(op->args.size(), 1U)
          << "tl.mvb_stage_index expects one argument";
      if (replacement_.has_value()) {
        PrimExpr repl = replacement_.value();
        PrimType dst_ty = op->ty.as_or_throw<PrimType>();
        if (repl.ty() != dst_ty) {
          repl = prim::cast(repl, dst_ty);
        }
        return repl;
      }
      return this->Mutate(op->args[0], inplace_mode)
          .ValueOrUnchanged(op->args[0]);
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  Optional<PrimExpr> replacement_;
};

// ---------------------------------------------------------------------------
// Statement classification & local access tracking
// ---------------------------------------------------------------------------

using BufferDataToBufferMap =
    std::unordered_map<Var, TensorVar, ObjectPtrHash, ObjectPtrEqual>;
using BufferSet = std::unordered_set<TensorVar, ObjectPtrHash, ObjectPtrEqual>;
using VarSet = std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual>;
using StmtRewriteMap =
    std::unordered_map<Stmt, Stmt, ObjectPtrHash, ObjectPtrEqual>;

struct LocalAccessSummary {
  BufferSet read_buffers;
  BufferSet write_buffers;
  VarSet read_vars;
  VarSet def_vars;

  bool HasTrackedDefs() const {
    return !write_buffers.empty() || !def_vars.empty();
  }
};

struct LocalLiveSet {
  BufferSet buffers;
  VarSet vars;

  bool NeedsAnyDef(const LocalAccessSummary &summary) const {
    for (const auto &buf : summary.write_buffers) {
      if (buffers.count(buf)) {
        return true;
      }
    }
    for (const auto &var : summary.def_vars) {
      if (vars.count(var)) {
        return true;
      }
    }
    return false;
  }

  void AddUses(const LocalAccessSummary &summary) {
    buffers.insert(summary.read_buffers.begin(), summary.read_buffers.end());
    vars.insert(summary.read_vars.begin(), summary.read_vars.end());
  }
};

void MergeLocalAccessSummary(LocalAccessSummary *dst,
                             const LocalAccessSummary &src) {
  dst->read_buffers.insert(src.read_buffers.begin(), src.read_buffers.end());
  dst->write_buffers.insert(src.write_buffers.begin(), src.write_buffers.end());
  dst->read_vars.insert(src.read_vars.begin(), src.read_vars.end());
  dst->def_vars.insert(src.def_vars.begin(), src.def_vars.end());
}

TensorVar CloneBranchPrivateBuffer(const TensorVar &buffer,
                                   const std::string &suffix) {
  TensorType old_ty = buffer.ty();
  runtime::MemoryScope new_scope = IsFragmentBuffer(buffer)
                                       ? runtime::MemoryScope::Get("local")
                                       : old_ty->scope;
  TensorType new_ty(old_ty->shape, old_ty->dtype, new_scope,
                    old_ty->data_alignment, old_ty->layout, old_ty->loc);
  return TensorVar(String(std::string(buffer->name) + suffix),
                   std::move(new_ty), buffer->loc);
}

Optional<TensorVar> ExtractTensorVarFromData(const Expr &expr) {
  if (auto tv = expr.as<TensorVar>()) {
    return tv.value();
  }
  if (const auto *call = expr.as<CallObj>()) {
    if ((call->op.same_as(tirx::tensor_data_ptr_op()) ||
         call->op.same_as(tirx::ptr_byte_offset_op()) ||
         call->op.same_as(tirx::handle_add_byte_offset_op()) ||
         call->op.same_as(tirx::reinterpret_op())) &&
        !call->args.empty()) {
      return ExtractTensorVarFromData(call->args[0]);
    }
  }
  return std::nullopt;
}

class BufferDataToBufferCollector : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  static BufferDataToBufferMap Collect(const Stmt &stmt) {
    auto collector = ffi::make_object<BufferDataToBufferCollector>();
    collector->Visit(stmt);
    return std::move(collector->result_);
  }

private:
  ffi::Optional<ffi::VisitInterrupt> Visit_(const BindObj *op) final {
    if (auto tv = op->var.as<TensorVar>()) {
      result_.emplace(op->var, tv.value());
    }
    return StmtExprVisitor::Visit_(op);
  }

  BufferDataToBufferMap result_;
};

class LocalAccessCollector : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  explicit LocalAccessCollector(const BufferDataToBufferMap &buffer_map)
      : buffer_data_to_buffer_(buffer_map) {}

  static LocalAccessSummary Collect(const Stmt &stmt,
                                    const BufferDataToBufferMap &buffer_map) {
    auto collector = ffi::make_object<LocalAccessCollector>(buffer_map);
    collector->Visit(stmt);
    return std::move(collector->summary_);
  }

private:
  static bool IsBranchPrivateBuffer(const TensorVar &buffer) {
    return IsFragmentBuffer(buffer) || IsLocalBuffer(buffer, true);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const BindObj *op) final {
    // Tensor allocations are declarations, not executable scalar defs.
    if (IsPipelineDeclarationStmt(GetRef<Stmt>(op))) {
      return std::nullopt;
    }
    if (auto intr = this->Visit(op->value)) {
      return intr;
    }
    summary_.def_vars.insert(op->var);
    bound_vars_.insert(op->var);
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const ForObj *op) final {
    if (auto intr = this->Visit(op->begin)) {
      return intr;
    }
    if (auto intr = this->Visit(op->end)) {
      return intr;
    }
    if (auto intr = this->Visit(op->step)) {
      return intr;
    }
    bound_vars_.insert(op->var);
    if (!op->annotations.empty()) {
      VisitAnnotationsMapWith(
          op->annotations, [this](const Expr &e) { this->Visit(e); },
          [this](const Var &v) { this->Visit(v); });
    }
    auto intr = this->Visit(op->body);
    bound_vars_.erase(op->var);
    return intr;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorLoadObj *op) final {
    if (auto tv = op->source.as<TensorVar>()) {
      if (IsBranchPrivateBuffer(tv.value())) {
        summary_.read_buffers.insert(tv.value());
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorStoreObj *op) final {
    if (auto tv = op->dest.as<TensorVar>()) {
      if (IsBranchPrivateBuffer(tv.value())) {
        summary_.write_buffers.insert(tv.value());
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const VarObj *op) final {
    Var var = GetRef<Var>(op);
    if (bound_vars_.count(var) || buffer_data_to_buffer_.count(var) ||
        var.as<TensorVar>().has_value()) {
      return std::nullopt;
    }
    summary_.read_vars.insert(var);
    return std::nullopt;
  }

  void VisitCallAttrs(const CallObj *op) {
    if (!op->attrs.has_value()) {
      return;
    }
    VisitCallAttrsWith(
        op->attrs, [this](const Expr &e) { this->Visit(e); },
        [this](const Var &v) { this->Visit(v); });
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
    if (auto tile_op = ParseOperator(GetRef<Call>(op)); tile_op.defined()) {
      if (const auto *copy = tile_op.as<CopyNode>()) {
        if (IsBranchPrivateBuffer(copy->src)) {
          summary_.read_buffers.insert(copy->src);
        }
        if (IsBranchPrivateBuffer(copy->dst)) {
          summary_.write_buffers.insert(copy->dst);
        }
        for (const auto &range : copy->src_range) {
          this->Visit(range->begin);
          this->Visit(range->extent);
        }
        for (const auto &range : copy->dst_range) {
          this->Visit(range->begin);
          this->Visit(range->extent);
        }
        VisitCallAttrs(op);
        return std::nullopt;
      }
      if (const auto *fill = tile_op.as<FillNode>()) {
        if (IsBranchPrivateBuffer(fill->dst)) {
          summary_.write_buffers.insert(fill->dst);
        }
        this->Visit(fill->value);
        for (const auto &range : fill->region) {
          this->Visit(range->begin);
          this->Visit(range->extent);
        }
        VisitCallAttrs(op);
        return std::nullopt;
      }
      if (const auto *gemm = tile_op.as<GemmNode>()) {
        if (IsBranchPrivateBuffer(gemm->a_)) {
          summary_.read_buffers.insert(gemm->a_);
        }
        for (const auto &range : gemm->aRegion_->region) {
          this->Visit(range->begin);
          this->Visit(range->extent);
        }
        if (IsBranchPrivateBuffer(gemm->b_)) {
          summary_.read_buffers.insert(gemm->b_);
        }
        for (const auto &range : gemm->bRegion_->region) {
          this->Visit(range->begin);
          this->Visit(range->extent);
        }
        if (IsBranchPrivateBuffer(gemm->c_)) {
          summary_.write_buffers.insert(gemm->c_);
          if (!prim::IsOne(gemm->clearAccum_)) {
            summary_.read_buffers.insert(gemm->c_);
          }
        }
        for (const auto &range : gemm->cRegion_->region) {
          this->Visit(range->begin);
          this->Visit(range->extent);
        }
        if (const auto *bs = AsGemmBlockScaled(*gemm)) {
          if (auto sfa_tv = bs->sfaRegion_->source.as<TensorVar>()) {
            if (IsBranchPrivateBuffer(sfa_tv.value())) {
              summary_.read_buffers.insert(sfa_tv.value());
            }
          }
          for (const auto &range : bs->sfaRegion_->region) {
            this->Visit(range->begin);
            this->Visit(range->extent);
          }
          if (auto sfb_tv = bs->sfbRegion_->source.as<TensorVar>()) {
            if (IsBranchPrivateBuffer(sfb_tv.value())) {
              summary_.read_buffers.insert(sfb_tv.value());
            }
          }
          for (const auto &range : bs->sfbRegion_->region) {
            this->Visit(range->begin);
            this->Visit(range->extent);
          }
          this->Visit(bs->sfKStart_);
        }
        this->Visit(gemm->clearAccum_);
        if (gemm->mbar_.has_value()) {
          this->Visit(gemm->mbar_.value());
        }
        VisitCallAttrs(op);
        return std::nullopt;
      }
    }

    if (op->op.same_as(tl::access_ptr())) {
      ICHECK_EQ(op->args.size(), 3U);
      if (const auto *base_load = op->args[0].as<TensorLoadObj>()) {
        if (auto tv = base_load->source.as<TensorVar>()) {
          if (IsBranchPrivateBuffer(tv.value())) {
            int rw_mask =
                GetConstAccessMask(op->args[2].as_or_throw<PrimExpr>());
            if (rw_mask & 1) {
              summary_.read_buffers.insert(tv.value());
            }
            if (rw_mask & 2) {
              summary_.write_buffers.insert(tv.value());
            }
          }
        }
        for (const auto &index : base_load->indices) {
          this->Visit(index);
        }
      } else {
        if (Optional<TensorVar> tv = ExtractTensorVarFromData(op->args[0])) {
          if (IsBranchPrivateBuffer(tv.value())) {
            int rw_mask =
                GetConstAccessMask(op->args[2].as_or_throw<PrimExpr>());
            if (rw_mask & 1) {
              summary_.read_buffers.insert(tv.value());
            }
            if (rw_mask & 2) {
              summary_.write_buffers.insert(tv.value());
            }
          }
        }
        this->Visit(op->args[0]);
      }
      this->Visit(op->args[1]);
      VisitCallAttrs(op);
      return std::nullopt;
    }

    VisitCallAttrs(op);
    return StmtExprVisitor::Visit_(op);
  }

  static int GetConstAccessMask(const PrimExpr &expr) {
    if (auto imm = AsConstInt(expr)) {
      return static_cast<int>(*imm);
    }
    return 3;
  }

  const BufferDataToBufferMap &buffer_data_to_buffer_;
  LocalAccessSummary summary_;
  VarSet bound_vars_;
};

enum class PreludeStmtPlacement : uint8_t {
  kKeepSharedPrelude,
  kProducerOnly,
  kConsumerOnly,
  kDuplicateToBoth,
};

PreludeStmtPlacement
ClassifyPreludeStmt(const Stmt &stmt, const BufferDataToBufferMap &buffer_map,
                    const LocalLiveSet &shared_live_seed,
                    const LocalLiveSet &producer_live_seed,
                    const LocalLiveSet &consumer_live_seed) {
  if (IsPipelineDeclarationStmt(stmt)) {
    return PreludeStmtPlacement::kKeepSharedPrelude;
  }
  LocalAccessSummary summary = LocalAccessCollector::Collect(stmt, buffer_map);
  if (!summary.HasTrackedDefs()) {
    return PreludeStmtPlacement::kKeepSharedPrelude;
  }
  if (shared_live_seed.NeedsAnyDef(summary)) {
    return PreludeStmtPlacement::kKeepSharedPrelude;
  }

  bool producer_needs = producer_live_seed.NeedsAnyDef(summary);
  bool consumer_needs = consumer_live_seed.NeedsAnyDef(summary);
  if (producer_needs && consumer_needs) {
    return PreludeStmtPlacement::kDuplicateToBoth;
  }
  if (producer_needs) {
    return PreludeStmtPlacement::kProducerOnly;
  }
  if (consumer_needs) {
    return PreludeStmtPlacement::kConsumerOnly;
  }
  return PreludeStmtPlacement::kKeepSharedPrelude;
}

bool HasGlobalToSharedCopyShape(const CopyNode *copy) {
  return copy != nullptr && IsGlobalBuffer(copy->src) &&
         IsSharedBuffer(copy->dst) && copy->src.dtype() == copy->dst.dtype();
}

bool CheckPipelineManagedCPAsyncCopy(const CopyNode *copy, Target target) {
  if (copy == nullptr) {
    return false;
  }
  return cuda::IsPipelineManagedCPAsyncCopy(*copy, target);
}

bool IsSyncGlobalToSharedCopyLikeStmt(const Stmt &stmt, Target target) {
  Optional<Call> call = GetEvaluateCallInSimpleWrapper(stmt);
  if (!call.has_value()) {
    return false;
  }
  auto tile_op = ParseOperator(call.value());
  if (!tile_op.defined()) {
    return false;
  }
  const auto *copy = tile_op.as<CopyNode>();
  if (copy == nullptr) {
    return false;
  }

  cuda::CopyInstSelection result =
      cuda::ClassifyWarpSpecializedCopy(*copy, target);
  return HasGlobalToSharedCopyShape(copy) && result.supported &&
         !cuda::CopyInstIsTMALoad(result.inst) &&
         !cuda::CopyInstIsTMAStore(result.inst) &&
         !cuda::CopyInstIsCPAsync(result.inst);
}

bool IsProducerMovableLoopPrefixStmt(const Stmt &stmt, Target target) {
  if (IsSyncGlobalToSharedCopyLikeStmt(stmt, target)) {
    return true;
  }

  bool has_allowed_work = false;
  bool has_disallowed = false;

  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      stmt, [&](const CallObj *call) -> ffi::Expected<ffi::WalkResult> {
        if (has_disallowed) {
          return ffi::WalkResult::Interrupt();
        }
        if (call->op.same_as(tirx::gpu_storage_sync_op())) {
          const auto *scope =
              call->args.empty() ? nullptr : call->args[0].as<StringImmObj>();
          if (!scope ||
              (scope->value != "shared" && scope->value != "shared.dyn")) {
            has_disallowed = true;
            return ffi::WalkResult::Interrupt();
          }
          has_allowed_work = true;
          return ffi::WalkResult::Advance();
        }
        if (IsBarrierOrTmaControlCall(call)) {
          has_disallowed = true;
          return ffi::WalkResult::Interrupt();
        }
        return ffi::WalkResult::Advance();
      });

  if (has_disallowed) {
    return false;
  }

  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      stmt, [&](const TensorLoadObj *ld) -> ffi::Expected<ffi::WalkResult> {
        if (has_disallowed) {
          return ffi::WalkResult::Interrupt();
        }
        if (auto tv = ld->source.as<TensorVar>()) {
          if (IsSharedBuffer(tv.value()) || IsLocalBuffer(tv.value(), true)) {
            has_disallowed = true;
            return ffi::WalkResult::Interrupt();
          }
          if (IsGlobalBuffer(tv.value())) {
            has_allowed_work = true;
          }
        }
        return ffi::WalkResult::Advance();
      });

  if (has_disallowed) {
    return false;
  }

  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      stmt, [&](const TensorStoreObj *st) -> ffi::Expected<ffi::WalkResult> {
        if (has_disallowed) {
          return ffi::WalkResult::Interrupt();
        }
        if (auto tv = st->dest.as<TensorVar>()) {
          if (IsSharedBuffer(tv.value())) {
            has_allowed_work = true;
            return ffi::WalkResult::Advance();
          }
        }
        has_disallowed = true;
        return ffi::WalkResult::Interrupt();
      });

  return has_allowed_work && !has_disallowed;
}

// ---------------------------------------------------------------------------
// Helpers: create barrier IR nodes
// ---------------------------------------------------------------------------

Stmt MakeParityWait(const TensorVar &barrier_buf, PrimExpr barrier_id,
                    PrimExpr parity) {
  PrimExpr ref = MakeBarrierRef(barrier_buf, std::move(barrier_id));
  return Evaluate(
      Call(PrimType::Void(), mbarrier_wait_parity(), {ref, std::move(parity)}));
}

Stmt MakeArriveBarrier(const TensorVar &barrier_buf, PrimExpr barrier_id) {
  PrimExpr ref = MakeBarrierRef(barrier_buf, std::move(barrier_id));
  return Evaluate(Call(PrimType::Void(), tl::ptx_arrive_barrier(), {ref}));
}

Call RewriteCopyToTmaCopy(const Call &copy_call, const TensorVar &barrier_buf,
                          PrimExpr barrier_id) {
  static const Op tma_copy_op = Op::Get("tl.tileop.tma_copy");
  Map<String, Any> new_annotations = GetCallAnnotations(copy_call.get());
  new_annotations.Set("barrier", MakeBarrierRef(barrier_buf, barrier_id));
  new_annotations.Set("is_tma_copy", IntImm::Int32(1));
  return Call(copy_call->ty, tma_copy_op, copy_call->args,
              MakeCallAttrs(new_annotations), copy_call->ty_args,
              copy_call->loc);
}

class SimtProducerAnnotator : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit SimtProducerAnnotator(Target target) : target_(std::move(target)) {}

  static Stmt Annotate(const Stmt &stmt, Target target) {
    auto a = ffi::make_object<SimtProducerAnnotator>(std::move(target));
    return a->Mutate(stmt, InplaceMode::kDisallow).ValueOrUnchanged(stmt);
  }

private:
  UnchangedOr<Stmt> Mutate_(const ForObj *op, InplaceMode inplace_mode) final {
    SeqStmt body =
        this->Mutate(op->body, inplace_mode).ValueOrUnchanged(op->body);
    Map<String, Any> annotations = op->annotations;
    annotations.Set(attr::kParallelAsyncWithoutAsyncCommitWait, true);
    return For(op->var, op->begin, op->end, op->step, op->kind, std::move(body),
               std::move(annotations), op->loc);
  }

  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode inplace_mode) final {
    static const Op copy_op = Op::Get("tl.tileop.copy");
    auto mutated = StmtExprMutator::Mutate_(op, inplace_mode);
    const bool is_unchanged = mutated.IsUnchanged();
    Expr e = std::move(mutated).ValueOrUnchanged(GetRef<Expr>(op));
    Call call = e.as_or_throw<Call>();
    if (!call->op.same_as(copy_op) || !CanUsePipelineManagedCPAsyncCopy(call)) {
      return is_unchanged ? UnchangedOr<Expr>(ffi::Unchanged())
                          : UnchangedOr<Expr>(std::move(call));
    }
    Map<String, Any> annotations = GetCallAnnotations(call.get());
    annotations.Set(attr::kAsyncCopyNoImplicitCommitWait, IntImm::Int32(1));
    return Call(call->ty, call->op, call->args, MakeCallAttrs(annotations),
                call->ty_args, call->loc);
  }

  bool CanUsePipelineManagedCPAsyncCopy(const Call &call) const {
    auto tile_op = ParseOperator(call);
    const auto *copy = tile_op.as<CopyNode>();
    if (copy == nullptr) {
      return false;
    }
    return CheckPipelineManagedCPAsyncCopy(copy, target_);
  }

  Target target_;
};

class TileOpMbarPhaseAnnotator : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit TileOpMbarPhaseAnnotator(PrimExpr phase_expr)
      : phase_expr_(std::move(phase_expr)) {}

  static Stmt Annotate(const Stmt &stmt, PrimExpr phase_expr) {
    auto annotator =
        ffi::make_object<TileOpMbarPhaseAnnotator>(std::move(phase_expr));
    return annotator->Mutate(stmt, InplaceMode::kDisallow)
        .ValueOrUnchanged(stmt);
  }

private:
  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode inplace_mode) final {
    auto mutated = StmtExprMutator::Mutate_(op, inplace_mode);
    const bool is_unchanged = mutated.IsUnchanged();
    Expr e = std::move(mutated).ValueOrUnchanged(GetRef<Expr>(op));
    Call call = e.as_or_throw<Call>();
    if (!IsMbarPhaseConsumer(call)) {
      return is_unchanged ? UnchangedOr<Expr>(ffi::Unchanged())
                          : UnchangedOr<Expr>(std::move(call));
    }
    Map<String, Any> annotations = GetCallAnnotations(call.get());
    if (annotations.count(attr::kPipelineMbarPhaseExpr)) {
      return is_unchanged ? UnchangedOr<Expr>(ffi::Unchanged())
                          : UnchangedOr<Expr>(std::move(call));
    }
    annotations.Set(attr::kPipelineMbarPhaseExpr, phase_expr_);
    return Call(call->ty, call->op, call->args, MakeCallAttrs(annotations),
                call->ty_args, call->loc);
  }

  static bool IsMbarPhaseConsumer(const Call &call) {
    auto tile_op = ParseOperator(call);
    return tile_op.defined() && (tile_op.as<CopyNode>() != nullptr ||
                                 tile_op.as<Im2ColOpNode>() != nullptr ||
                                 tile_op.as<GemmNode>() != nullptr);
  }

  PrimExpr phase_expr_;
};

Call AnnotateTileOpBarrier(const Call &tile_call, const TensorVar &barrier_buf,
                           PrimExpr barrier_id) {
  Map<String, Any> new_annotations = GetCallAnnotations(tile_call.get());
  new_annotations.Set("barrier", MakeBarrierRef(barrier_buf, barrier_id));
  return Call(tile_call->ty, tile_call->op, tile_call->args,
              MakeCallAttrs(new_annotations), tile_call->ty_args,
              tile_call->loc);
}

struct BufferDataAccessInfo {
  bool read{false};
  bool write{false};

  bool HasAnyAccess() const { return read || write; }
};

struct PreludeTmaLoadPlan {
  Stmt stmt{UnsafeInit{}};
  int wait_pos{-1};
};

BufferDataAccessInfo AnalyzeBufferDataAccess(const Stmt &stmt,
                                             const Var &buffer_data) {
  class BufferDataAccessDetector : public StmtExprVisitor {
  public:
    using StmtExprVisitor::Visit;
    using StmtExprVisitor::Visit_;

    explicit BufferDataAccessDetector(const Var &buffer_data)
        : buffer_data_(buffer_data) {}

    BufferDataAccessInfo Result() const { return result_; }

  private:
    ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorLoadObj *op) final {
      if (op->source.same_as(buffer_data_)) {
        result_.read = true;
      }
      return StmtExprVisitor::Visit_(op);
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorStoreObj *op) final {
      if (op->dest.same_as(buffer_data_)) {
        result_.write = true;
      }
      return StmtExprVisitor::Visit_(op);
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorRegionObj *op) final {
      if (op->source.same_as(buffer_data_)) {
        result_.read = true;
      }
      return StmtExprVisitor::Visit_(op);
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
      if (op->op.same_as(tl::access_ptr())) {
        ICHECK_EQ(op->args.size(), 3U);
        if (const auto *base_load = op->args[0].as<TensorLoadObj>()) {
          if (base_load->source.same_as(buffer_data_)) {
            MarkAccess(op->args[2].as_or_throw<PrimExpr>());
          }
          for (const auto &index : base_load->indices) {
            this->Visit(index);
          }
        } else {
          if (Optional<TensorVar> tv = ExtractTensorVarFromData(op->args[0])) {
            if (tv.value().same_as(buffer_data_)) {
              MarkAccess(op->args[2].as_or_throw<PrimExpr>());
            }
          }
          this->Visit(op->args[0]);
        }
        this->Visit(op->args[1]);
        return std::nullopt;
      }

      return StmtExprVisitor::Visit_(op);
    }

    void MarkAccess(const PrimExpr &rw_expr) {
      int rw_mask = 3;
      if (auto imm = AsConstInt(rw_expr)) {
        rw_mask = static_cast<int>(*imm);
      }
      if (rw_mask & 1) {
        result_.read = true;
      }
      if (rw_mask & 2) {
        result_.write = true;
      }
    }

    Var buffer_data_;
    BufferDataAccessInfo result_;
  };

  auto detector = ffi::make_object<BufferDataAccessDetector>(buffer_data);
  detector->Visit(stmt);
  return detector->Result();
}

Optional<Array<Stmt>>
CollectPreludeStmtsToPipelineLoopImpl(const Stmt &stmt,
                                      const For &pipeline_loop) {
  if (stmt.same_as(pipeline_loop)) {
    return Array<Stmt>();
  }
  if (const auto *seq = stmt.as<SeqStmtObj>()) {
    for (int i = 0; i < static_cast<int>(seq->seq.size()); ++i) {
      Optional<Array<Stmt>> nested_prelude =
          CollectPreludeStmtsToPipelineLoopImpl(seq->seq[i], pipeline_loop);
      if (!nested_prelude.has_value()) {
        continue;
      }
      Array<Stmt> prelude_stmts;
      for (int j = 0; j < i; ++j) {
        prelude_stmts.push_back(seq->seq[j]);
      }
      for (const Stmt &s : nested_prelude.value()) {
        prelude_stmts.push_back(s);
      }
      return prelude_stmts;
    }
    return std::nullopt;
  }
  if (const auto *region = stmt.as<RegionStmtObj>()) {
    return CollectPreludeStmtsToPipelineLoopImpl(region->body, pipeline_loop);
  }
  if (const auto *if_node = stmt.as<IfObj>()) {
    Optional<Array<Stmt>> then_prelude = CollectPreludeStmtsToPipelineLoopImpl(
        if_node->then_case, pipeline_loop);
    if (then_prelude.has_value()) {
      return then_prelude;
    }
    if (if_node->else_case.has_value()) {
      return CollectPreludeStmtsToPipelineLoopImpl(if_node->else_case.value(),
                                                   pipeline_loop);
    }
    return std::nullopt;
  }
  return std::nullopt;
}

Array<Stmt> CollectPreludeStmtsToPipelineLoop(const Stmt &stmt,
                                              const For &pipeline_loop) {
  Optional<Array<Stmt>> prelude_stmts =
      CollectPreludeStmtsToPipelineLoopImpl(stmt, pipeline_loop);
  return prelude_stmts.has_value() ? prelude_stmts.value() : Array<Stmt>();
}

Optional<Var> ExtractProducerWriteBufferData(const Stmt &stmt) {
  Optional<Call> call = GetEvaluateCallInSimpleWrapper(stmt);
  if (!call.has_value()) {
    return std::nullopt;
  }
  auto tile_op = ParseOperator(call.value());
  if (!tile_op.defined()) {
    return std::nullopt;
  }
  if (const auto *copy = tile_op.as<CopyNode>()) {
    if (IsSharedBuffer(copy->dst)) {
      return copy->dst;
    }
  }
  if (const auto *im2col = tile_op.as<Im2ColOpNode>()) {
    if (IsSharedBuffer(im2col->dst_)) {
      return im2col->dst_;
    }
  }
  return std::nullopt;
}

int FindFirstAsyncProducerConsumerRead(
    const Stmt &producer_stmt, const Array<Stmt> &consumer_compute_stmts) {
  int earliest_read = static_cast<int>(consumer_compute_stmts.size());
  auto update_earliest_read = [&](const Var &buffer_data) {
    for (size_t ci = 0; ci < static_cast<size_t>(earliest_read); ++ci) {
      BufferDataAccessInfo access =
          AnalyzeBufferDataAccess(consumer_compute_stmts[ci], buffer_data);
      if (access.read) {
        earliest_read = static_cast<int>(ci);
        return;
      }
    }
  };
  if (Optional<Var> write_buffer_data =
          ExtractProducerWriteBufferData(producer_stmt)) {
    update_earliest_read(write_buffer_data.value());
  }
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      producer_stmt,
      [&](const TensorStoreObj *store) -> ffi::Expected<ffi::WalkResult> {
        if (earliest_read == 0) {
          return ffi::WalkResult::Interrupt();
        }
        if (auto tv = store->dest.as<TensorVar>()) {
          if (IsSharedBuffer(tv.value())) {
            update_earliest_read(tv.value());
          }
        }
        return ffi::WalkResult::Advance();
      });
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      producer_stmt,
      [&](const CallObj *call) -> ffi::Expected<ffi::WalkResult> {
        if (earliest_read == 0) {
          return ffi::WalkResult::Interrupt();
        }
        if (!call->op.same_as(tl::ptx_cp_async()) || call->args.empty()) {
          return ffi::WalkResult::Advance();
        }
        ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
            call->args[0],
            [&](const TensorLoadObj *load) -> ffi::Expected<ffi::WalkResult> {
              if (earliest_read == 0) {
                return ffi::WalkResult::Interrupt();
              }
              if (auto tv = load->source.as<TensorVar>()) {
                if (IsSharedBuffer(tv.value())) {
                  update_earliest_read(tv.value());
                }
              }
              return ffi::WalkResult::Advance();
            });
        ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
            call->args[0],
            [&](const CallObj *ptr_call) -> ffi::Expected<ffi::WalkResult> {
              if (earliest_read == 0) {
                return ffi::WalkResult::Interrupt();
              }
              if (ptr_call->op.same_as(tl::access_ptr()) &&
                  ptr_call->args.size() >= 1U &&
                  ptr_call->args[0].as<TensorLoadObj>() == nullptr) {
                if (Optional<TensorVar> tv =
                        ExtractTensorVarFromData(ptr_call->args[0])) {
                  if (IsSharedBuffer(tv.value())) {
                    update_earliest_read(tv.value());
                  }
                }
              }
              return ffi::WalkResult::Advance();
            });
        return ffi::WalkResult::Advance();
      });
  return earliest_read;
}

Stmt RewritePreludeTmaProducerStmt(const Stmt &stmt,
                                   const TensorVar &barrier_buf,
                                   PrimExpr barrier_id) {
  class PreludeTmaProducerRewriter : public StmtExprMutator {
  public:
    using StmtExprMutator::Mutate;
    using StmtExprMutator::Mutate_;

    PreludeTmaProducerRewriter(TensorVar barrier_buf, PrimExpr barrier_id)
        : barrier_buf_(std::move(barrier_buf)),
          barrier_id_(std::move(barrier_id)) {}

  private:
    UnchangedOr<Expr> Mutate_(const CallObj *op,
                              InplaceMode inplace_mode) final {
      auto mutated = StmtExprMutator::Mutate_(op, inplace_mode);
      const bool is_unchanged = mutated.IsUnchanged();
      Expr e = std::move(mutated).ValueOrUnchanged(GetRef<Expr>(op));
      Call call = e.as_or_throw<Call>();
      if (rewritten_) {
        return is_unchanged ? UnchangedOr<Expr>(ffi::Unchanged())
                            : UnchangedOr<Expr>(std::move(call));
      }
      auto tile_op = ParseOperator(call);
      if (!tile_op.defined()) {
        return is_unchanged ? UnchangedOr<Expr>(ffi::Unchanged())
                            : UnchangedOr<Expr>(std::move(call));
      }
      Optional<Call> new_call;
      if (tile_op.as<CopyNode>()) {
        new_call = RewriteCopyToTmaCopy(call, barrier_buf_, barrier_id_);
      } else if (tile_op.as<Im2ColOpNode>()) {
        new_call = AnnotateTileOpBarrier(call, barrier_buf_, barrier_id_);
      } else {
        return is_unchanged ? UnchangedOr<Expr>(ffi::Unchanged())
                            : UnchangedOr<Expr>(std::move(call));
      }
      Map<String, Any> annotations = GetCallAnnotations(new_call.value().get());
      annotations.Set("emit_arrive", IntImm::Int32(1));
      rewritten_ = true;
      return Call(new_call.value()->ty, new_call.value()->op,
                  new_call.value()->args, MakeCallAttrs(annotations),
                  new_call.value()->ty_args, new_call.value()->loc);
    }

    TensorVar barrier_buf_;
    PrimExpr barrier_id_;
    bool rewritten_{false};
  };

  auto rewriter = ffi::make_object<PreludeTmaProducerRewriter>(
      barrier_buf, std::move(barrier_id));
  return rewriter->Mutate(stmt, InplaceMode::kDisallow).ValueOrUnchanged(stmt);
}

RegionStmt MakeWSScopeRegion(const Array<IntImm> &ws_partition, Stmt ws_body) {
  Map<String, Any> attrs;
  attrs.Set(attr::kWarpSpecializationScope, IntImm::Int32(0));
  attrs.Set("ws_partition", ws_partition);
  return RegionStmt(region_op::warp_specialize(), {}, {},
                    DictAttrs(std::move(attrs)), SeqStmt(std::move(ws_body)));
}

// ---------------------------------------------------------------------------
// Main rewriter
// ---------------------------------------------------------------------------

class ProducerConsumerWSRewriter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit ProducerConsumerWSRewriter(Target target)
      : target_(std::move(target)) {}

  static tirx::Function Substitute(tirx::Function f) {
    auto target = f->GetAttr<Target>(tvm::attr::kTarget);
    ICHECK(target.has_value())
        << "ProducerConsumerWS: target attribute is required";

    auto rewriter =
        ffi::make_object<ProducerConsumerWSRewriter>(target.value());
    auto new_body = rewriter->Mutate(
        f->body, f.unique() ? InplaceMode::kAllow : InplaceMode::kDisallow);
    if (!new_body.UnchangedOrSameAs(f->body)) {
      f.CopyOnWrite()->body = std::move(new_body).ValueUnchecked();
    }

    if (rewriter->ws_transformed_) {
      f = WithAttr(std::move(f), kTiledWSApplied, true);
    }
    return f;
  }

private:
  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                            InplaceMode inplace_mode) final {
    if (op->op.same_as(tirx::launch_thread_op()) && op->args.size() >= 2U &&
        !op->body_params.empty()) {
      if (const auto *tag_imm = op->args[0].as<StringImmObj>()) {
        if (tag_imm->value == "threadIdx.x") {
          Optional<PrimVar> prev_thread_var = thread_var_;
          Optional<PrimExpr> prev_thread_extent = thread_extent_;
          Optional<PrimExpr> prev_num_threads = num_threads_;

          thread_var_ = op->body_params[0].as<PrimVar>();
          thread_extent_ = op->args[1].as<PrimExpr>();
          num_threads_ = std::nullopt;

          SeqStmt body =
              this->Mutate(op->body, inplace_mode).ValueOrUnchanged(op->body);
          Optional<PrimExpr> updated_nt = num_threads_;

          thread_var_ = std::move(prev_thread_var);
          thread_extent_ = std::move(prev_thread_extent);
          num_threads_ = std::move(prev_num_threads);

          if (updated_nt.has_value()) {
            Array<Expr> new_args = op->args;
            new_args.Set(1, updated_nt.value());
            return RegionStmt(op->op, std::move(new_args), op->body_params,
                              op->attrs, std::move(body), op->result_vars,
                              op->loc);
          }
          if (body.same_as(op->body)) {
            return ffi::Unchanged();
          }
          return RegionStmt(op->op, op->args, op->body_params, op->attrs,
                            std::move(body), op->result_vars, op->loc);
        }
      }
    }

    if (!IsKernelRootRegion(op) || !thread_var_.has_value() ||
        !thread_extent_.has_value()) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }

    RegionStmt orig_region = GetRef<RegionStmt>(op);

    // Find the pipelined loop.
    PipelineLoopFinder::Result loop_result =
        FindPipelineLoopWithNesting(orig_region->body);
    if (!loop_result.pipeline_loop.has_value()) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }
    For pipeline_loop = loop_result.pipeline_loop.value();
    bool pipeline_under_outer_for = loop_result.under_outer_for;

    auto num_stages_opt =
        TryGetIntAnnotation(pipeline_loop->annotations, "num_stages");
    if (!num_stages_opt.has_value() || *num_stages_opt < 1) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }
    int num_stages = static_cast<int>(*num_stages_opt);

    if (!ContainsPipelineLoop(orig_region->body, pipeline_loop)) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }

    // Flatten the loop body.
    Array<Stmt> flat_stmts;
    Stmt loop_body = pipeline_loop->body;
    // Peel leading scalar BindObj nodes that dominate the whole loop body.
    std::vector<std::pair<Var, Expr>> outer_leading_bindings;
    if (const auto *seq = loop_body.as<SeqStmtObj>()) {
      size_t start = 0;
      while (start < seq->seq.size()) {
        if (const auto *bind = seq->seq[start].as<BindObj>()) {
          if (!IsPipelineDeclarationStmt(seq->seq[start])) {
            outer_leading_bindings.emplace_back(bind->var, bind->value);
            ++start;
            continue;
          }
        }
        break;
      }
      if (start > 0 && start < seq->seq.size()) {
        if (start + 1 == seq->seq.size()) {
          loop_body = seq->seq[start];
        } else {
          Array<Stmt> remaining(seq->seq.begin() + start, seq->seq.end());
          loop_body = SeqStmt(std::move(remaining));
        }
      }
    }

    // Unwrap a single If (without else) so TMA producers inside conditional
    // loop bodies can be classified.
    Optional<PrimExpr> loop_body_condition;
    std::vector<std::pair<Var, Expr>> inner_leading_bindings;
    const IfObj *if_stmt = loop_body.as<IfObj>();
    if (if_stmt == nullptr) {
      if (const auto *seq = loop_body.as<SeqStmtObj>()) {
        if (seq->size() == 1U) {
          if_stmt = seq->seq[0].as<IfObj>();
        }
      }
    }
    if (if_stmt != nullptr && !if_stmt->else_case.has_value()) {
      Stmt inner = if_stmt->then_case;
      if (const auto *seq = inner.as<SeqStmtObj>()) {
        size_t start = 0;
        while (start < seq->seq.size()) {
          if (const auto *bind = seq->seq[start].as<BindObj>()) {
            if (!IsPipelineDeclarationStmt(seq->seq[start])) {
              inner_leading_bindings.emplace_back(bind->var, bind->value);
              ++start;
              continue;
            }
          }
          break;
        }
        if (start > 0 && start < seq->seq.size()) {
          if (start + 1 == seq->seq.size()) {
            inner = seq->seq[start];
          } else {
            Array<Stmt> remaining(seq->seq.begin() + start, seq->seq.end());
            inner = SeqStmt(std::move(remaining));
          }
        }
      }
      loop_body_condition = if_stmt->condition;
      loop_body = inner;
    }

    FlattenSeqStmt(loop_body, &flat_stmts);

    std::vector<TileStmtKind> kinds;
    int num_tma = 0;
    for (const Stmt &s : flat_stmts) {
      auto k = ClassifyStmt(s, target_);
      kinds.push_back(k);
      if (k == TileStmtKind::kTmaProducer) {
        ++num_tma;
      }
    }

    if (num_tma == 0) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }

    return BuildWSBlock(orig_region, pipeline_loop, num_stages, flat_stmts,
                        kinds, outer_leading_bindings, inner_leading_bindings,
                        loop_body_condition, pipeline_under_outer_for);
  }

  Stmt
  BuildWSBlock(const RegionStmt &orig_region, const For &pipeline_loop,
               int num_stages, const Array<Stmt> &flat_stmts,
               const std::vector<TileStmtKind> &kinds,
               const std::vector<std::pair<Var, Expr>> &outer_leading_bindings,
               const std::vector<std::pair<Var, Expr>> &inner_leading_bindings,
               Optional<PrimExpr> loop_body_condition = std::nullopt,
               bool pipeline_under_outer_for = false) {
    PrimVar loop_var = pipeline_loop->var;
    PrimExpr loop_begin = pipeline_loop->begin;
    PrimExpr loop_end = pipeline_loop->end;
    PrimExpr loop_step = pipeline_loop->step;
    PrimType pipeline_iter_dtype = loop_var.ty();
    PrimExpr typed_begin = loop_begin.ty() == pipeline_iter_dtype
                               ? loop_begin
                               : prim::cast(loop_begin, pipeline_iter_dtype);
    PrimExpr linear_idx = loop_var - typed_begin;
    PrimExpr stages = MakeConst(linear_idx.ty(), num_stages);
    PrimExpr mod_stage = prim::FloorMod(linear_idx, stages);
    PrimExpr base_stage_expr = mod_stage.ty() == PrimType::Int(32)
                                   ? mod_stage
                                   : prim::cast(mod_stage, PrimType::Int(32));
    PrimExpr two = MakeConst(linear_idx.ty(), 2);
    PrimExpr parity_raw =
        prim::FloorMod(prim::FloorDiv(linear_idx, stages), two);
    PrimExpr base_parity_expr = parity_raw.ty() == PrimType::Int(32)
                                    ? parity_raw
                                    : prim::cast(parity_raw, PrimType::Int(32));

    bool needs_phase_counter =
        loop_body_condition.has_value() || pipeline_under_outer_for;
    std::optional<PhaseCounter> producer_phase_counter;
    std::optional<PhaseCounter> consumer_phase_counter;
    PrimExpr p_stage_expr = base_stage_expr;
    PrimExpr p_parity_expr = base_parity_expr;
    PrimExpr c_stage_expr = base_stage_expr;
    PrimExpr c_parity_expr = base_parity_expr;
    if (needs_phase_counter) {
      producer_phase_counter = PhaseCounter::Create("producer_phase_cnt");
      consumer_phase_counter = PhaseCounter::Create("consumer_phase_cnt");
      p_stage_expr = producer_phase_counter->StageExpr(num_stages);
      p_parity_expr = producer_phase_counter->ParityExpr(num_stages);
      c_stage_expr = consumer_phase_counter->StageExpr(num_stages);
      c_parity_expr = consumer_phase_counter->ParityExpr(num_stages);
    }

    PrimVar tx = thread_var_.value();
    PrimExpr consumer_extent = thread_extent_.value();
    PrimExpr producer_extent = MakeConst(consumer_extent.ty(), 128);
    common_prelude_rewrites_.clear();

    bool has_simt_producer = false;
    bool has_cp_async_producer = false;
    int num_producer_groups = 0;
    for (auto k : kinds) {
      if (k == TileStmtKind::kTmaProducer) {
        ++num_producer_groups;
      }
      if (k == TileStmtKind::kSimtProducer) {
        has_simt_producer = true;
      }
      if (k == TileStmtKind::kCpAsyncProducer ||
          k == TileStmtKind::kCpAsyncRaw) {
        has_cp_async_producer = true;
      }
    }

    int num_fwd = num_producer_groups * num_stages;
    int num_bp = num_producer_groups * num_stages;

    buffer_data_to_buffer_ =
        BufferDataToBufferCollector::Collect(orig_region->body);
    Array<Stmt> hoisted_shared_allocs;
    Array<Stmt> consumer_compute_stmts;
    for (size_t i = 0; i < flat_stmts.size(); ++i) {
      if (!IsProducer(kinds[i])) {
        if (const auto *bind = flat_stmts[i].as<BindObj>()) {
          if (const auto *call = bind->value.as<CallObj>()) {
            if (call->op.same_as(tirx::alloc_tensor_op())) {
              if (auto tv = bind->var.as<TensorVar>()) {
                const String &scope = tv.value().scope().name();
                if (scope == "shared" || scope == "shared.dyn" ||
                    scope == "shared.tmem" || scope == "shared.barrier") {
                  hoisted_shared_allocs.push_back(flat_stmts[i]);
                  continue;
                }
              }
            }
          }
        }
        consumer_compute_stmts.push_back(flat_stmts[i]);
      }
    }

    Array<Stmt> prelude_stmts =
        CollectPreludeStmtsToPipelineLoop(orig_region->body, pipeline_loop);
    std::vector<PreludeTmaLoadPlan> prelude_tma_plans;
    for (const Stmt &stmt : prelude_stmts) {
      if (ClassifyStmt(stmt, target_) != TileStmtKind::kTmaProducer) {
        continue;
      }
      Optional<Var> write_buffer_data = ExtractProducerWriteBufferData(stmt);
      if (!write_buffer_data.has_value()) {
        continue;
      }
      int first_read = -1;
      for (size_t ci = 0; ci < consumer_compute_stmts.size(); ++ci) {
        BufferDataAccessInfo access = AnalyzeBufferDataAccess(
            consumer_compute_stmts[ci], write_buffer_data.value());
        if (access.read) {
          first_read = static_cast<int>(ci);
          break;
        }
      }
      if (first_read < 0) {
        continue;
      }
      prelude_tma_plans.push_back({stmt, first_read});
    }

    int total_barriers =
        num_fwd + num_bp + static_cast<int>(prelude_tma_plans.size());
    TensorVar barrier_buf =
        CreateMBarrierBuffer(injected_mbarrier_name_, total_barriers);

    std::vector<int> wait_insert_pos(num_producer_groups, 0);
    std::vector<int> arrive_insert_pos(
        num_producer_groups, static_cast<int>(consumer_compute_stmts.size()));
    int access_group_idx = 0;
    for (size_t i = 0; i < flat_stmts.size(); ++i) {
      if (kinds[i] != TileStmtKind::kTmaProducer) {
        continue;
      }
      Optional<Var> write_buffer_data =
          ExtractProducerWriteBufferData(flat_stmts[i]);
      if (write_buffer_data.has_value()) {
        int first_read = -1;
        int last_access = -1;
        for (size_t ci = 0; ci < consumer_compute_stmts.size(); ++ci) {
          BufferDataAccessInfo access = AnalyzeBufferDataAccess(
              consumer_compute_stmts[ci], write_buffer_data.value());
          if (access.read && first_read < 0) {
            first_read = static_cast<int>(ci);
          }
          if (access.HasAnyAccess()) {
            last_access = static_cast<int>(ci);
          }
        }
        if (first_read >= 0) {
          wait_insert_pos[access_group_idx] = first_read;
          arrive_insert_pos[access_group_idx] = last_access + 1;
        } else if (last_access >= 0) {
          wait_insert_pos[access_group_idx] = 0;
          arrive_insert_pos[access_group_idx] = last_access + 1;
        }
      }
      ++access_group_idx;
    }

    if (has_simt_producer || has_cp_async_producer) {
      int earliest_async_read = static_cast<int>(consumer_compute_stmts.size());
      for (size_t i = 0; i < flat_stmts.size(); ++i) {
        if (kinds[i] != TileStmtKind::kSimtProducer &&
            kinds[i] != TileStmtKind::kCpAsyncProducer &&
            kinds[i] != TileStmtKind::kCpAsyncRaw) {
          continue;
        }
        int first_read = FindFirstAsyncProducerConsumerRead(
            flat_stmts[i], consumer_compute_stmts);
        earliest_async_read = std::min(earliest_async_read, first_read);
      }
      for (int g = 0; g < num_producer_groups; ++g) {
        wait_insert_pos[g] = std::min(wait_insert_pos[g], earliest_async_read);
      }
    }

    bool can_merge_tma_barriers = (num_producer_groups > 1) &&
                                  !has_simt_producer && !has_cp_async_producer;
    if (can_merge_tma_barriers) {
      for (int g = 1; g < num_producer_groups; ++g) {
        if (wait_insert_pos[g] != wait_insert_pos[0] ||
            arrive_insert_pos[g] != arrive_insert_pos[0]) {
          can_merge_tma_barriers = false;
          break;
        }
      }
    }
    if (can_merge_tma_barriers) {
      num_fwd = num_stages;
      num_bp = num_stages;
      total_barriers =
          num_fwd + num_bp + static_cast<int>(prelude_tma_plans.size());
      barrier_buf =
          CreateMBarrierBuffer(injected_mbarrier_name_, total_barriers);
    }

    std::vector<Array<Stmt>> producer_loop_prefix_stmts(num_producer_groups);
    std::vector<bool> moved_compute_stmts(consumer_compute_stmts.size(), false);
    std::vector<LocalAccessSummary> consumer_compute_summaries;
    consumer_compute_summaries.reserve(consumer_compute_stmts.size());
    for (const auto &stmt : consumer_compute_stmts) {
      consumer_compute_summaries.push_back(
          LocalAccessCollector::Collect(stmt, buffer_data_to_buffer_));
    }
    LocalLiveSet producer_body_live;
    for (size_t i = 0; i < flat_stmts.size(); ++i) {
      if (IsProducer(kinds[i])) {
        producer_body_live.AddUses(LocalAccessCollector::Collect(
            flat_stmts[i], buffer_data_to_buffer_));
      }
    }
    int compute_cursor = 0;
    for (int ti = 0; ti < num_producer_groups; ++ti) {
      int wait_pos = wait_insert_pos[ti];
      if (wait_pos <= compute_cursor) {
        compute_cursor = std::max(compute_cursor, wait_pos);
        continue;
      }
      bool all_movable = true;
      LocalLiveSet movable_probe_live = producer_body_live;
      for (int ci = compute_cursor; ci < wait_pos; ++ci) {
        const LocalAccessSummary &summary = consumer_compute_summaries[ci];
        if (consumer_compute_stmts[ci].as<BindObj>() &&
            !IsPipelineDeclarationStmt(consumer_compute_stmts[ci])) {
          if (!movable_probe_live.NeedsAnyDef(summary)) {
            all_movable = false;
            break;
          }
          movable_probe_live.AddUses(summary);
          continue;
        }
        if (!IsProducerMovableLoopPrefixStmt(consumer_compute_stmts[ci],
                                             target_)) {
          all_movable = false;
          break;
        }
        movable_probe_live.AddUses(summary);
      }
      if (all_movable) {
        std::vector<bool> add_to_producer(consumer_compute_stmts.size(), false);
        LocalLiveSet producer_live = producer_body_live;
        LocalLiveSet consumer_live;
        for (int ci = wait_pos;
             ci < static_cast<int>(consumer_compute_stmts.size()); ++ci) {
          if (!moved_compute_stmts[ci]) {
            consumer_live.AddUses(consumer_compute_summaries[ci]);
          }
        }
        for (int ci = wait_pos - 1; ci >= compute_cursor; --ci) {
          const LocalAccessSummary &summary = consumer_compute_summaries[ci];
          const bool is_bind =
              consumer_compute_stmts[ci].as<BindObj>() != nullptr &&
              !IsPipelineDeclarationStmt(consumer_compute_stmts[ci]);
          if (!is_bind) {
            add_to_producer[ci] = true;
            moved_compute_stmts[ci] = true;
            producer_live.AddUses(summary);
            continue;
          }

          bool producer_needs = producer_live.NeedsAnyDef(summary);
          bool consumer_needs = consumer_live.NeedsAnyDef(summary);
          if (producer_needs) {
            add_to_producer[ci] = true;
            producer_live.AddUses(summary);
          }
          if (!producer_needs || consumer_needs) {
            consumer_live.AddUses(summary);
          } else {
            moved_compute_stmts[ci] = true;
          }
        }
        for (int ci = compute_cursor; ci < wait_pos; ++ci) {
          if (add_to_producer[ci]) {
            producer_loop_prefix_stmts[ti].push_back(
                consumer_compute_stmts[ci]);
          }
        }
      }
      compute_cursor = wait_pos;
    }

    bool producer_needs_full_thread_extent = false;
    for (size_t i = 0;
         i < flat_stmts.size() && !producer_needs_full_thread_extent; ++i) {
      if (kinds[i] == TileStmtKind::kSimtProducer ||
          IsSyncGlobalToSharedCopyLikeStmt(flat_stmts[i], target_)) {
        producer_needs_full_thread_extent = true;
      }
    }
    if (!producer_needs_full_thread_extent) {
      for (const auto &prefix_stmts : producer_loop_prefix_stmts) {
        for (const auto &stmt : prefix_stmts) {
          if (IsSyncGlobalToSharedCopyLikeStmt(stmt, target_)) {
            producer_needs_full_thread_extent = true;
            break;
          }
        }
        if (producer_needs_full_thread_extent) {
          break;
        }
      }
    }
    if (producer_needs_full_thread_extent) {
      producer_extent = consumer_extent;
    }

    bool has_async_producer = has_simt_producer || has_cp_async_producer;
    bool has_producer_prefix =
        !outer_leading_bindings.empty() || !inner_leading_bindings.empty();
    for (const auto &prefix : producer_loop_prefix_stmts) {
      has_producer_prefix |= !prefix.empty();
    }
    bool producer_is_single_warp = !has_async_producer &&
                                   !has_producer_prefix &&
                                   !loop_body_condition.has_value();
    PrimExpr fwd_arrive_count =
        producer_is_single_warp
            ? IntImm::Int32(1)
            : (producer_extent.ty() == PrimType::Int(32)
                   ? producer_extent
                   : prim::cast(producer_extent, PrimType::Int(32)));
    PrimExpr bp_arrive_count =
        consumer_extent.ty() == PrimType::Int(32)
            ? consumer_extent
            : prim::cast(consumer_extent, PrimType::Int(32));
    Array<PrimExpr> arrive_counts;
    for (int i = 0; i < num_fwd; ++i) {
      arrive_counts.push_back(fwd_arrive_count);
    }
    for (int i = 0; i < num_bp; ++i) {
      arrive_counts.push_back(bp_arrive_count);
    }
    for (size_t i = 0; i < prelude_tma_plans.size(); ++i) {
      arrive_counts.push_back(IntImm::Int32(1));
    }

    std::vector<Array<Stmt>> prelude_waits_before_consumer(
        consumer_compute_stmts.size());
    PrimExpr prelude_wait_guard =
        needs_phase_counter
            ? (consumer_phase_counter->Load() == IntImm::Int32(0))
            : (loop_var == typed_begin);
    int prelude_barrier_base = num_fwd + num_bp;
    for (size_t i = 0; i < prelude_tma_plans.size(); ++i) {
      PrimExpr barrier_id =
          IntImm::Int32(prelude_barrier_base + static_cast<int>(i));
      Stmt rewritten_prelude = RewritePreludeTmaProducerStmt(
          prelude_tma_plans[i].stmt, barrier_buf, barrier_id);
      common_prelude_rewrites_.emplace(prelude_tma_plans[i].stmt,
                                       rewritten_prelude);
      int wait_pos = prelude_tma_plans[i].wait_pos;
      ICHECK_GE(wait_pos, 0);
      ICHECK_LT(wait_pos, static_cast<int>(consumer_compute_stmts.size()));
      prelude_waits_before_consumer[wait_pos].push_back(If(
          prelude_wait_guard,
          SeqStmt(MakeParityWait(barrier_buf, barrier_id, IntImm::Int32(0)))));
    }

    // --- Build producer body ---
    Array<Stmt> simt_producer_stmts;
    for (size_t i = 0; i < flat_stmts.size(); ++i) {
      if (kinds[i] == TileStmtKind::kSimtProducer) {
        simt_producer_stmts.push_back(
            SimtProducerAnnotator::Annotate(flat_stmts[i], target_));
      } else if (kinds[i] == TileStmtKind::kCpAsyncProducer ||
                 kinds[i] == TileStmtKind::kCpAsyncRaw) {
        simt_producer_stmts.push_back(flat_stmts[i]);
      }
    }

    Array<Stmt> producer_stmts;
    int tma_idx = 0;
    int last_tma_idx = num_producer_groups - 1;
    bool simt_stmts_emitted = false;
    for (size_t i = 0; i < flat_stmts.size(); ++i) {
      if (kinds[i] == TileStmtKind::kTmaProducer) {
        int barrier_group = can_merge_tma_barriers ? 0 : tma_idx;
        int fwd_base = barrier_group * num_stages;
        int bp_base = num_fwd + barrier_group * num_stages;
        PrimExpr fwd_id = IntImm::Int32(fwd_base) + p_stage_expr;
        PrimExpr bp_id = IntImm::Int32(bp_base) + p_stage_expr;

        if (!can_merge_tma_barriers || tma_idx == 0) {
          producer_stmts.push_back(MakeParityWait(
              barrier_buf, bp_id,
              prim::BitwiseXor(p_parity_expr, IntImm::Int32(1))));
        }

        if (!simt_stmts_emitted && !simt_producer_stmts.empty()) {
          for (const auto &s : simt_producer_stmts) {
            producer_stmts.push_back(s);
          }
          if (has_simt_producer || has_cp_async_producer) {
            producer_stmts.push_back(
                Evaluate(Call(PrimType::Void(), tl::ptx_commit_group(), {})));
          }
          simt_stmts_emitted = true;
        }

        for (const auto &stmt : producer_loop_prefix_stmts[tma_idx]) {
          producer_stmts.push_back(stmt);
        }

        const auto *eval = flat_stmts[i].as<EvaluateObj>();
        ICHECK(eval != nullptr);
        Call tile_call = eval->value.as_or_throw<Call>();
        auto tile_op = ParseOperator(tile_call);
        bool emit_arrive_on_this =
            producer_is_single_warp &&
            (!can_merge_tma_barriers || tma_idx == last_tma_idx);

        Call tma_call =
            (tile_op.defined() && tile_op.as<CopyNode>())
                ? RewriteCopyToTmaCopy(tile_call, barrier_buf, fwd_id)
                : AnnotateTileOpBarrier(tile_call, barrier_buf, fwd_id);
        if (emit_arrive_on_this) {
          Map<String, Any> annos = GetCallAnnotations(tma_call.get());
          annos.Set("emit_arrive", IntImm::Int32(1));
          tma_call =
              Call(tma_call->ty, tma_call->op, tma_call->args,
                   MakeCallAttrs(annos), tma_call->ty_args, tma_call->loc);
        }
        producer_stmts.push_back(Evaluate(std::move(tma_call)));
        ++tma_idx;
      }
    }

    if (!simt_stmts_emitted && !simt_producer_stmts.empty()) {
      for (const auto &s : simt_producer_stmts) {
        producer_stmts.push_back(s);
      }
    }

    if (!producer_is_single_warp) {
      for (int fwd_base = 0; fwd_base < num_fwd; fwd_base += num_stages) {
        PrimExpr fwd_id = IntImm::Int32(fwd_base) + p_stage_expr;
        if (!has_async_producer) {
          producer_stmts.push_back(MakeArriveBarrier(barrier_buf, fwd_id));
        } else if (!has_producer_prefix) {
          producer_stmts.push_back(
              Evaluate(Call(PrimType::Void(), tl::ptx_cp_async_barrier_noinc(),
                            {MakeBarrierRef(barrier_buf, fwd_id)})));
        } else {
          producer_stmts.push_back(
              Evaluate(Call(PrimType::Void(), tl::ptx_cp_async_barrier(),
                            {MakeBarrierRef(barrier_buf, fwd_id)})));
          producer_stmts.push_back(MakeArriveBarrier(barrier_buf, fwd_id));
        }
      }
    }
    if (needs_phase_counter) {
      producer_stmts.push_back(producer_phase_counter->Increment());
    }

    // --- Build consumer body ---
    int consumer_barrier_groups =
        can_merge_tma_barriers ? 1 : num_producer_groups;
    Array<Stmt> consumer_stmts;
    std::vector<bool> arrive_emitted(consumer_barrier_groups, false);
    for (size_t ci = 0; ci < consumer_compute_stmts.size(); ++ci) {
      for (const auto &stmt : prelude_waits_before_consumer[ci]) {
        consumer_stmts.push_back(stmt);
      }
      for (int g = 0; g < consumer_barrier_groups; ++g) {
        if (wait_insert_pos[g] == static_cast<int>(ci)) {
          int fwd_base = g * num_stages;
          PrimExpr fwd_id = IntImm::Int32(fwd_base) + c_stage_expr;
          consumer_stmts.push_back(
              MakeParityWait(barrier_buf, fwd_id, c_parity_expr));
        }
      }
      if (!moved_compute_stmts[ci]) {
        consumer_stmts.push_back(consumer_compute_stmts[ci]);
      }
      for (int g = 0; g < consumer_barrier_groups; ++g) {
        if (arrive_insert_pos[g] == static_cast<int>(ci + 1)) {
          int bp_base = num_fwd + g * num_stages;
          PrimExpr bp_id = IntImm::Int32(bp_base) + c_stage_expr;
          consumer_stmts.push_back(MakeArriveBarrier(barrier_buf, bp_id));
          arrive_emitted[g] = true;
        }
      }
    }
    if (consumer_compute_stmts.empty()) {
      for (int g = 0; g < consumer_barrier_groups; ++g) {
        int fwd_base = g * num_stages;
        PrimExpr fwd_id = IntImm::Int32(fwd_base) + c_stage_expr;
        consumer_stmts.push_back(
            MakeParityWait(barrier_buf, fwd_id, c_parity_expr));
      }
    }
    for (int g = 0; g < consumer_barrier_groups; ++g) {
      if (!arrive_emitted[g] &&
          arrive_insert_pos[g] ==
              static_cast<int>(consumer_compute_stmts.size())) {
        int bp_base = num_fwd + g * num_stages;
        PrimExpr bp_id = IntImm::Int32(bp_base) + c_stage_expr;
        consumer_stmts.push_back(MakeArriveBarrier(barrier_buf, bp_id));
      }
    }
    if (needs_phase_counter) {
      consumer_stmts.push_back(consumer_phase_counter->Increment());
    }

    auto prepend_bindings =
        [](SeqStmt body,
           const std::vector<std::pair<Var, Expr>> &bindings) -> SeqStmt {
      if (bindings.empty()) {
        return body;
      }
      Array<Stmt> seq;
      seq.reserve(bindings.size() + body->size());
      for (const auto &[var, val] : bindings) {
        seq.push_back(Bind(var, val));
      }
      for (const Stmt &s : body->seq) {
        seq.push_back(s);
      }
      return SeqStmt(std::move(seq));
    };

    SeqStmt producer_body = prepend_bindings(SeqStmt(std::move(producer_stmts)),
                                             inner_leading_bindings);
    SeqStmt consumer_body = prepend_bindings(SeqStmt(std::move(consumer_stmts)),
                                             inner_leading_bindings);

    if (loop_body_condition.has_value()) {
      producer_body = SeqStmt(If(loop_body_condition.value(), producer_body));
      consumer_body = SeqStmt(If(loop_body_condition.value(), consumer_body));
    }

    producer_body = prepend_bindings(producer_body, outer_leading_bindings);
    consumer_body = prepend_bindings(consumer_body, outer_leading_bindings);

    Optional<PrimExpr> producer_stage_replacement;
    Optional<PrimExpr> consumer_stage_replacement;
    if (needs_phase_counter) {
      producer_stage_replacement =
          producer_phase_counter->StageExpr(num_stages);
      consumer_stage_replacement =
          consumer_phase_counter->StageExpr(num_stages);
    }
    producer_body = SeqStmt(MVBStageIndexReplacer::Replace(
        producer_body, std::move(producer_stage_replacement)));
    consumer_body = SeqStmt(MVBStageIndexReplacer::Replace(
        consumer_body, std::move(consumer_stage_replacement)));
    producer_body = SeqStmt(
        TileOpMbarPhaseAnnotator::Annotate(producer_body, p_parity_expr));
    consumer_body = SeqStmt(
        TileOpMbarPhaseAnnotator::Annotate(consumer_body, c_parity_expr));

    Map<String, Any> loop_annos;
    for (const auto &[key, value] : pipeline_loop->annotations) {
      if (key != "num_stages" && key != "tl_pipeline_order" &&
          key != "tl_pipeline_stage" && key != "software_pipeline_order" &&
          key != "software_pipeline_stage") {
        loop_annos.Set(key, value);
      }
    }

    // Renew all local definitions in the producer loop so producer and
    // consumer loops never share Var definitions (strict SSA).
    For producer_loop(loop_var, loop_begin, loop_end, loop_step,
                      ForKind::kDefault, std::move(producer_body), loop_annos,
                      pipeline_loop->loc);
    Stmt renewed_producer_loop = RenewStmtDefs(producer_loop);
    For consumer_loop(loop_var, loop_begin, loop_end, loop_step,
                      ForKind::kDefault, std::move(consumer_body), loop_annos,
                      pipeline_loop->loc);

    Stmt final_producer_loop = renewed_producer_loop;
    Stmt final_consumer_loop = consumer_loop;
    if (needs_phase_counter && !pipeline_under_outer_for) {
      final_producer_loop =
          producer_phase_counter->WrapLoopWithAlloc(final_producer_loop);
      final_consumer_loop =
          consumer_phase_counter->WrapLoopWithAlloc(final_consumer_loop);
    }

    PrimExpr typed_prod_ext = producer_extent.ty() == tx.ty()
                                  ? producer_extent
                                  : prim::cast(producer_extent, tx.ty());

    Stmt rewritten_producer = final_producer_loop;
    if (producer_is_single_warp) {
      rewritten_producer =
          If(tx < MakeConst(tx.ty(), 32), SeqStmt(rewritten_producer));
    }
    Stmt rewritten_consumer = PCThreadIdxRewriter::Rewrite(
        final_consumer_loop, tx, tx - typed_prod_ext);

    shared_prelude_live_seed_ = {};
    producer_prelude_live_seed_ = {};
    consumer_prelude_live_seed_ = {};
    shared_prelude_buffers_ = {};
    producer_prelude_live_seed_.AddUses(LocalAccessCollector::Collect(
        rewritten_producer, buffer_data_to_buffer_));
    consumer_prelude_live_seed_.AddUses(LocalAccessCollector::Collect(
        rewritten_consumer, buffer_data_to_buffer_));

    extracted_producer_init_ = {};
    extracted_consumer_init_ = {};
    guarded_producer_prelude_ = {};
    producer_prelude_var_remap_ = {};

    auto prod_ext_imm = AsConstInt(producer_extent);
    auto cons_ext_imm = AsConstInt(consumer_extent);
    ICHECK(prod_ext_imm.has_value() && cons_ext_imm.has_value())
        << "ProducerConsumerWS requires constant thread extents";
    Array<IntImm> ws_partition = {
        IntImm::Int32(static_cast<int>(*prod_ext_imm)),
        IntImm::Int32(static_cast<int>(*cons_ext_imm))};

    Stmt dummy_ws = MakeWSScopeRegion(
        ws_partition, If(tx < typed_prod_ext, SeqStmt(rewritten_producer),
                         SeqStmt(rewritten_consumer)));
    Optional<Stmt> replaced = ReplacePipelineLoopInStmt(
        orig_region->body, pipeline_loop, dummy_ws, typed_prod_ext);
    ICHECK(replaced.has_value())
        << "ProducerConsumerWS: failed to replace pipeline loop";
    Stmt replaced_stmt = replaced.value();

    // Clone branch-private local/fragment tensors touched by the producer.
    BufferRemap producer_buffer_remap;
    Array<TensorVar> producer_private_buffers;
    {
      BufferSet block_alloc_buffers;
      for (const Stmt &s : orig_region->body->seq) {
        if (const auto *bind = s.as<BindObj>()) {
          if (const auto *call = bind->value.as<CallObj>()) {
            if (call->op.same_as(tirx::alloc_tensor_op())) {
              if (auto tv = bind->var.as<TensorVar>()) {
                block_alloc_buffers.insert(tv.value());
              }
            }
          }
        }
      }
      LocalAccessSummary producer_access = LocalAccessCollector::Collect(
          rewritten_producer, buffer_data_to_buffer_);
      for (const auto &stmt : extracted_producer_init_) {
        MergeLocalAccessSummary(
            &producer_access,
            LocalAccessCollector::Collect(stmt, buffer_data_to_buffer_));
      }
      for (const auto &guard : guarded_producer_prelude_) {
        MergeLocalAccessSummary(&producer_access,
                                LocalAccessCollector::Collect(
                                    guard->then_case, buffer_data_to_buffer_));
      }
      auto maybe_clone = [&](const TensorVar &buffer) {
        if (!buffer.defined() ||
            !(IsFragmentBuffer(buffer) || IsLocalBuffer(buffer)) ||
            !block_alloc_buffers.count(buffer) ||
            shared_prelude_buffers_.count(buffer) ||
            producer_buffer_remap.count(buffer)) {
          return;
        }
        TensorVar cloned = CloneBranchPrivateBuffer(buffer, "_producer_ws");
        producer_buffer_remap.emplace(buffer, cloned);
        producer_private_buffers.push_back(cloned);
      };
      for (const auto &buffer : producer_access.read_buffers) {
        maybe_clone(buffer);
      }
      for (const auto &buffer : producer_access.write_buffers) {
        maybe_clone(buffer);
      }
    }

    if (!producer_buffer_remap.empty()) {
      rewritten_producer =
          RemapBuffers(rewritten_producer, producer_buffer_remap);
      Array<Stmt> remapped_producer_init;
      for (const auto &stmt : extracted_producer_init_) {
        remapped_producer_init.push_back(
            RemapBuffers(stmt, producer_buffer_remap));
      }
      extracted_producer_init_ = std::move(remapped_producer_init);
    }

    StmtRewriteMap final_stmts;
    if (!producer_buffer_remap.empty()) {
      for (const auto &guard : guarded_producer_prelude_) {
        final_stmts.emplace(
            guard,
            If(guard->condition,
               SeqStmt(RemapBuffers(guard->then_case, producer_buffer_remap)),
               std::nullopt, guard->loc));
      }
    }

    if (!producer_buffer_remap.empty() || !extracted_producer_init_.empty() ||
        !extracted_consumer_init_.empty() ||
        !producer_prelude_var_remap_.empty()) {
      if (!producer_prelude_var_remap_.empty()) {
        rewritten_producer = SubstituteStmtWithCallAttrs(
            rewritten_producer, producer_prelude_var_remap_);
      }
      Array<Stmt> producer_parts;
      for (const auto &s : extracted_producer_init_) {
        producer_parts.push_back(s);
      }
      producer_parts.push_back(rewritten_producer);
      SeqStmt enriched_producer(std::move(producer_parts));

      Array<Stmt> consumer_parts;
      for (const auto &s : extracted_consumer_init_) {
        consumer_parts.push_back(
            PCThreadIdxRewriter::Rewrite(s, tx, tx - typed_prod_ext));
      }
      consumer_parts.push_back(rewritten_consumer);
      SeqStmt enriched_consumer(std::move(consumer_parts));

      Stmt ws_body = MakeWSScopeRegion(
          ws_partition, If(tx < typed_prod_ext, std::move(enriched_producer),
                           std::move(enriched_consumer)));
      final_stmts.emplace(dummy_ws, std::move(ws_body));
    }

    if (!final_stmts.empty()) {
      class SubstPlaceholders : public StmtExprMutator {
      public:
        using StmtExprMutator::Mutate;
        using StmtExprMutator::Mutate_;

        explicit SubstPlaceholders(const StmtRewriteMap &final_stmts)
            : final_stmts_(final_stmts) {}

        UnchangedOr<Any> Mutate(AnyView input, InplaceMode inplace_mode) final {
          if (auto s = input.try_cast<Stmt>()) {
            if (auto it = final_stmts_.find(s.value());
                it != final_stmts_.end()) {
              return Any(it->second);
            }
          }
          return StmtExprMutator::Mutate(input, inplace_mode);
        }

        const StmtRewriteMap &final_stmts_;
      };
      auto subst = ffi::make_object<SubstPlaceholders>(final_stmts);
      replaced_stmt = subst->Mutate(replaced_stmt, InplaceMode::kDisallow)
                          .ValueOrUnchanged(replaced_stmt);
    }

    Stmt new_block_body =
        SinkGuardedConsumerPostlude::Rewrite(replaced_stmt, tx, typed_prod_ext);

    // Prepend hoisted loop-body shared allocations and newly allocated
    // TensorVar declarations at the top of the kernel_root region so they
    // strictly dominate both producer and consumer branches.
    Array<Stmt> final_region_stmts;
    for (const Stmt &alloc_stmt : hoisted_shared_allocs) {
      final_region_stmts.push_back(alloc_stmt);
    }
    for (const TensorVar &buffer : producer_private_buffers) {
      final_region_stmts.push_back(MakeAllocTensorStmt(buffer));
    }
    final_region_stmts.push_back(MakeAllocTensorStmt(barrier_buf));
    if (needs_phase_counter && pipeline_under_outer_for) {
      final_region_stmts.push_back(producer_phase_counter->AllocOnly());
      final_region_stmts.push_back(consumer_phase_counter->AllocOnly());
      final_region_stmts.push_back(producer_phase_counter->InitStmt());
      final_region_stmts.push_back(consumer_phase_counter->InitStmt());
    }
    FlattenSeqStmt(new_block_body, &final_region_stmts);

    // Update barrier_init annotation on kernel_root.
    Map<Var, Array<PrimExpr>> barrier_init_map;
    barrier_init_map.Set(barrier_buf, arrive_counts);
    Map<String, Any> ann = orig_region->attrs.defined()
                               ? orig_region->attrs->dict
                               : Map<String, Any>();
    if (ann.count("barrier_init")) {
      if (auto existing =
              ann.at("barrier_init").try_cast<Map<Var, Array<PrimExpr>>>()) {
        for (const auto &[k, v] : existing.value()) {
          barrier_init_map.Set(k, v);
        }
      }
    }
    ann.Set("barrier_init", std::move(barrier_init_map));

    num_threads_ = consumer_extent + producer_extent;
    ws_transformed_ = true;

    return RegionStmt(
        orig_region->op, orig_region->args, orig_region->body_params,
        DictAttrs(std::move(ann)),
        SeqStmt(std::move(final_region_stmts), orig_region->body->loc),
        orig_region->result_vars, orig_region->loc);
  }

  class PipelineLoopFinder : public StmtExprVisitor {
  public:
    using StmtExprVisitor::Visit;
    using StmtExprVisitor::Visit_;

    struct Result {
      Optional<For> pipeline_loop;
      bool under_outer_for = false;
    };

    static Result Find(const Stmt &stmt) {
      auto finder = ffi::make_object<PipelineLoopFinder>();
      finder->Visit(stmt);
      return {finder->pipeline_loop_, finder->under_outer_for_};
    }

  private:
    ffi::Optional<ffi::VisitInterrupt> Visit_(const ForObj *op) final {
      if (pipeline_loop_.has_value()) {
        return std::nullopt;
      }
      if (op->annotations.Get("num_stages").has_value()) {
        pipeline_loop_ = GetRef<For>(op);
        return std::nullopt;
      }
      bool prev_under_outer = under_outer_for_;
      under_outer_for_ = true;
      auto intr = StmtExprVisitor::Visit_(op);
      if (!pipeline_loop_.has_value()) {
        under_outer_for_ = prev_under_outer;
      }
      return intr;
    }

    Optional<For> pipeline_loop_;
    bool under_outer_for_ = false;
  };

  static PipelineLoopFinder::Result
  FindPipelineLoopWithNesting(const Stmt &stmt) {
    return PipelineLoopFinder::Find(stmt);
  }

  class SinkGuardedConsumerPostlude : public StmtExprMutator {
  public:
    using StmtExprMutator::Mutate;
    using StmtExprMutator::Mutate_;

    SinkGuardedConsumerPostlude(PrimVar thread_var, PrimExpr producer_extent)
        : thread_var_(std::move(thread_var)),
          producer_extent_(std::move(producer_extent)) {}

    static Stmt Rewrite(const Stmt &stmt, PrimVar thread_var,
                        PrimExpr producer_extent) {
      auto sinker = ffi::make_object<SinkGuardedConsumerPostlude>(
          std::move(thread_var), std::move(producer_extent));
      return sinker->Mutate(stmt, InplaceMode::kDisallow)
          .ValueOrUnchanged(stmt);
    }

  private:
    static bool SameExpr(const PrimExpr &lhs, const PrimExpr &rhs) {
      return prim::ExprDeepEqual()(lhs, rhs);
    }

    bool IsWSBranchStmt(const Stmt &stmt, Optional<If> *branch) const {
      const auto *if_node = stmt.as<IfObj>();
      if (if_node == nullptr) {
        if (const auto *seq = stmt.as<SeqStmtObj>()) {
          if (seq->size() == 1U) {
            if_node = seq->seq[0].as<IfObj>();
          }
        }
      }
      if (!if_node || !if_node->else_case.has_value()) {
        return false;
      }
      const auto *lt = if_node->condition.as<prim::LTObj>();
      if (!lt) {
        return false;
      }
      const auto *lhs = lt->a.as<VarObj>();
      if (!lhs || !GetRef<Var>(lhs).same_as(thread_var_)) {
        return false;
      }
      if (!SameExpr(lt->b, producer_extent_)) {
        return false;
      }
      *branch = GetRef<If>(if_node);
      return true;
    }

    bool IsWSBranch(const Stmt &stmt, Optional<Stmt> *container,
                    Optional<If> *branch) const {
      if (IsWSBranchStmt(stmt, branch)) {
        *container = stmt;
        return true;
      }
      const auto *region = stmt.as<RegionStmtObj>();
      if (!region || !region->op.same_as(region_op::warp_specialize()) ||
          !region->attrs.defined() ||
          !region->attrs->dict.count(attr::kWarpSpecializationScope)) {
        return false;
      }
      if (!IsWSBranchStmt(region->body, branch)) {
        return false;
      }
      *container = stmt;
      return true;
    }

    bool IsGuardedConsumerStmt(const Stmt &stmt,
                               Optional<SeqStmt> *body) const {
      const auto *if_node = stmt.as<IfObj>();
      if (!if_node || if_node->else_case.has_value()) {
        return false;
      }
      const auto *ge = if_node->condition.as<prim::GEObj>();
      if (!ge) {
        return false;
      }
      const auto *lhs = ge->a.as<VarObj>();
      if (!lhs || !GetRef<Var>(lhs).same_as(thread_var_)) {
        return false;
      }
      if (!SameExpr(ge->b, producer_extent_)) {
        return false;
      }
      *body = if_node->then_case;
      return true;
    }

    static SeqStmt AppendToSeq(const SeqStmt &stmt, const Array<Stmt> &suffix) {
      if (suffix.empty()) {
        return stmt;
      }
      Array<Stmt> seq;
      for (const Stmt &s : stmt->seq) {
        seq.push_back(s);
      }
      for (const Stmt &s : suffix) {
        FlattenSeqStmt(s, &seq);
      }
      return SeqStmt(std::move(seq), stmt->loc);
    }

    static Stmt UpdateWSBranchContainer(const Stmt &container, const If &branch,
                                        const Array<Stmt> &consumer_postlude) {
      ICHECK(branch->else_case.has_value());
      SeqStmt new_else =
          AppendToSeq(branch->else_case.value(), consumer_postlude);
      If new_branch(branch->condition, branch->then_case, std::move(new_else),
                    branch->loc);
      if (container.same_as(branch)) {
        return new_branch;
      }
      const auto *region = container.as<RegionStmtObj>();
      ICHECK(region != nullptr);
      return RegionStmt(region->op, region->args, region->body_params,
                        region->attrs, SeqStmt(std::move(new_branch)),
                        region->result_vars, region->loc);
    }

    UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op,
                              InplaceMode inplace_mode) final {
      Array<Stmt> visited;
      visited.reserve(op->seq.size());
      for (const Stmt &stmt : op->seq) {
        visited.push_back(
            this->Mutate(stmt, inplace_mode).ValueOrUnchanged(stmt));
      }

      Array<Stmt> rebuilt;
      for (int i = 0; i < static_cast<int>(visited.size()); ++i) {
        Optional<Stmt> ws_container;
        Optional<If> ws_branch;
        if (!IsWSBranch(visited[i], &ws_container, &ws_branch)) {
          rebuilt.push_back(visited[i]);
          continue;
        }

        Array<Stmt> consumer_postlude;
        int j = i + 1;
        for (; j < static_cast<int>(visited.size()); ++j) {
          Optional<SeqStmt> body;
          if (!IsGuardedConsumerStmt(visited[j], &body)) {
            break;
          }
          consumer_postlude.push_back(body.value());
        }
        if (consumer_postlude.empty()) {
          rebuilt.push_back(visited[i]);
          continue;
        }

        rebuilt.push_back(UpdateWSBranchContainer(
            ws_container.value(), ws_branch.value(), consumer_postlude));
        i = j - 1;
      }

      return SeqStmt(std::move(rebuilt), op->loc);
    }

    PrimVar thread_var_;
    PrimExpr producer_extent_;
  };

  static bool ContainsPipelineLoop(const Stmt &stmt, const For &pipeline_loop) {
    if (stmt.same_as(pipeline_loop)) {
      return true;
    }
    if (const auto *seq = stmt.as<SeqStmtObj>()) {
      for (const Stmt &s : seq->seq) {
        if (ContainsPipelineLoop(s, pipeline_loop)) {
          return true;
        }
      }
      return false;
    }
    if (const auto *region = stmt.as<RegionStmtObj>()) {
      return ContainsPipelineLoop(region->body, pipeline_loop);
    }
    if (const auto *if_node = stmt.as<IfObj>()) {
      if (ContainsPipelineLoop(if_node->then_case, pipeline_loop)) {
        return true;
      }
      return if_node->else_case.has_value() &&
             ContainsPipelineLoop(if_node->else_case.value(), pipeline_loop);
    }
    if (const auto *loop = stmt.as<ForObj>()) {
      return ContainsPipelineLoop(loop->body, pipeline_loop);
    }
    return false;
  }

  class PipelineLoopInStmtReplacer {
  public:
    PipelineLoopInStmtReplacer(ProducerConsumerWSRewriter *rewriter,
                               For pipeline_loop, Stmt ws_body,
                               PrimExpr producer_extent)
        : rewriter_(rewriter), pipeline_loop_(std::move(pipeline_loop)),
          ws_body_(std::move(ws_body)),
          producer_extent_(std::move(producer_extent)) {}

    Optional<Stmt> Replace(const Stmt &stmt) {
      if (stmt.same_as(pipeline_loop_)) {
        return ws_body_;
      }
      if (const auto *seq = stmt.as<SeqStmtObj>()) {
        return ReplaceSeq(seq);
      }
      if (const auto *region = stmt.as<RegionStmtObj>()) {
        Optional<Stmt> body = Replace(region->body);
        if (!body.has_value()) {
          return std::nullopt;
        }
        return RegionStmt(region->op, region->args, region->body_params,
                          region->attrs, SeqStmt(std::move(body).value()),
                          region->result_vars, region->loc);
      }
      if (const auto *if_node = stmt.as<IfObj>()) {
        Optional<Stmt> then_result = Replace(if_node->then_case);
        Optional<SeqStmt> new_else = if_node->else_case;
        bool found = then_result.has_value();
        if (!found && if_node->else_case.has_value()) {
          Optional<Stmt> else_result = Replace(if_node->else_case.value());
          if (else_result.has_value()) {
            new_else = SeqStmt(std::move(else_result).value());
            found = true;
          }
        }
        if (!found) {
          return std::nullopt;
        }
        crossed_control_flow_ = true;
        SeqStmt new_then = then_result.has_value()
                               ? SeqStmt(std::move(then_result).value())
                               : if_node->then_case;
        return If(if_node->condition, std::move(new_then), std::move(new_else),
                  if_node->loc);
      }
      if (const auto *loop = stmt.as<ForObj>()) {
        Optional<Stmt> body = Replace(loop->body);
        if (!body.has_value()) {
          return std::nullopt;
        }
        crossed_control_flow_ = true;
        return For(loop->var, loop->begin, loop->end, loop->step, loop->kind,
                   SeqStmt(std::move(body).value()), loop->annotations,
                   loop->loc);
      }
      return std::nullopt;
    }

  private:
    Optional<Stmt> ReplaceSeq(const SeqStmtObj *op) {
      Array<Stmt> new_seq;
      int loop_idx = -1;
      for (int i = 0; i < static_cast<int>(op->seq.size()); ++i) {
        if (ContainsPipelineLoop(op->seq[i], pipeline_loop_)) {
          loop_idx = i;
          break;
        }
      }
      if (loop_idx < 0) {
        return std::nullopt;
      }

      Optional<Stmt> rewritten_loop = Replace(op->seq[loop_idx]);
      ICHECK(rewritten_loop.has_value())
          << "ProducerConsumerWS: failed to replace pipeline loop child";
      bool across_control_flow = crossed_control_flow_;

      PropagatePreludeLiveness(op, loop_idx, across_control_flow);
      AppendClassifiedPrelude(op, loop_idx, across_control_flow, &new_seq);

      new_seq.push_back(rewritten_loop.value());

      for (int i = loop_idx + 1; i < static_cast<int>(op->seq.size()); ++i) {
        new_seq.push_back(GuardConsumerOnly(op->seq[i]));
      }
      return SeqStmt(std::move(new_seq), op->loc);
    }

    Stmt GuardConsumerOnly(const Stmt &stmt) const {
      PrimVar tx = rewriter_->thread_var_.value();
      Stmt rewritten =
          PCThreadIdxRewriter::Rewrite(stmt, tx, tx - producer_extent_);
      return If(tx >= producer_extent_, SeqStmt(std::move(rewritten)));
    }

    void PropagatePreludeLiveness(const SeqStmtObj *op, int loop_idx,
                                  bool across_control_flow) {
      LocalLiveSet shared_live = rewriter_->shared_prelude_live_seed_;
      LocalLiveSet producer_live = rewriter_->producer_prelude_live_seed_;
      LocalLiveSet consumer_live = rewriter_->consumer_prelude_live_seed_;
      for (int i = loop_idx + 1; i < static_cast<int>(op->seq.size()); ++i) {
        LocalAccessSummary summary = LocalAccessCollector::Collect(
            op->seq[i], rewriter_->buffer_data_to_buffer_);
        shared_live.vars.insert(summary.read_vars.begin(),
                                summary.read_vars.end());
        consumer_live.buffers.insert(summary.read_buffers.begin(),
                                     summary.read_buffers.end());
      }
      for (int i = loop_idx - 1; i >= 0; --i) {
        if (IsPipelineDeclarationStmt(op->seq[i])) {
          continue;
        }
        LocalAccessSummary summary = LocalAccessCollector::Collect(
            op->seq[i], rewriter_->buffer_data_to_buffer_);
        if (!summary.HasTrackedDefs() ||
            (across_control_flow && op->seq[i].as<BindObj>() != nullptr)) {
          shared_live.AddUses(summary);
          continue;
        }
        bool shared_needs = shared_live.NeedsAnyDef(summary);
        bool producer_needs = producer_live.NeedsAnyDef(summary);
        bool consumer_needs = consumer_live.NeedsAnyDef(summary);
        if (shared_needs || (!producer_needs && !consumer_needs)) {
          shared_live.AddUses(summary);
        }
        if (producer_needs) {
          producer_live.AddUses(summary);
        }
        if (consumer_needs) {
          consumer_live.AddUses(summary);
        }
      }
      rewriter_->shared_prelude_live_seed_ = std::move(shared_live);
      rewriter_->producer_prelude_live_seed_ = std::move(producer_live);
      rewriter_->consumer_prelude_live_seed_ = std::move(consumer_live);
    }

    void AppendClassifiedPrelude(const SeqStmtObj *op, int loop_idx,
                                 bool across_control_flow,
                                 Array<Stmt> *new_seq) {
      PrimVar tx = rewriter_->thread_var_.value();
      for (int i = 0; i < loop_idx; ++i) {
        const Stmt &stmt = op->seq[i];
        // Keep flat TIRx tensor allocation declarations in place without
        // marking them as shared-prelude accesses.
        if (IsPipelineDeclarationStmt(stmt)) {
          new_seq->push_back(stmt);
          continue;
        }
        PreludeStmtPlacement placement =
            ClassifyPreludeStmt(stmt, rewriter_->buffer_data_to_buffer_,
                                rewriter_->shared_prelude_live_seed_,
                                rewriter_->producer_prelude_live_seed_,
                                rewriter_->consumer_prelude_live_seed_);
        if (across_control_flow && stmt.as<BindObj>() != nullptr) {
          placement = PreludeStmtPlacement::kKeepSharedPrelude;
        }
        bool to_producer = placement == PreludeStmtPlacement::kProducerOnly ||
                           placement == PreludeStmtPlacement::kDuplicateToBoth;
        bool to_consumer = placement == PreludeStmtPlacement::kConsumerOnly ||
                           placement == PreludeStmtPlacement::kDuplicateToBoth;
        bool duplicated = placement == PreludeStmtPlacement::kDuplicateToBoth;

        if (placement == PreludeStmtPlacement::kKeepSharedPrelude) {
          Stmt kept = stmt;
          if (auto it = rewriter_->common_prelude_rewrites_.find(stmt);
              it != rewriter_->common_prelude_rewrites_.end()) {
            kept = it->second;
          }
          LocalAccessSummary kept_access = LocalAccessCollector::Collect(
              kept, rewriter_->buffer_data_to_buffer_);
          rewriter_->shared_prelude_buffers_.insert(
              kept_access.read_buffers.begin(), kept_access.read_buffers.end());
          rewriter_->shared_prelude_buffers_.insert(
              kept_access.write_buffers.begin(),
              kept_access.write_buffers.end());
          new_seq->push_back(kept);
          continue;
        }
        auto build_producer_stmt = [&](const Stmt &s) -> Stmt {
          Stmt prod_stmt = rewriter_->producer_prelude_var_remap_.empty()
                               ? s
                               : SubstituteStmtWithCallAttrs(
                                     s, rewriter_->producer_prelude_var_remap_);
          if (duplicated) {
            Stmt renewed = RenewStmtDefs(prod_stmt);
            if (const auto *orig_bind = prod_stmt.as<BindObj>()) {
              if (const auto *new_bind = renewed.as<BindObj>()) {
                if (!new_bind->var.same_as(orig_bind->var)) {
                  if (auto new_pv = new_bind->var.as<PrimExpr>()) {
                    rewriter_->producer_prelude_var_remap_.Set(orig_bind->var,
                                                               new_pv.value());
                  }
                }
              }
            }
            prod_stmt = std::move(renewed);
          }
          return prod_stmt;
        };
        if (!across_control_flow) {
          if (to_producer) {
            rewriter_->extracted_producer_init_.push_back(
                build_producer_stmt(stmt));
          }
          if (to_consumer) {
            rewriter_->extracted_consumer_init_.push_back(stmt);
          }
          continue;
        }
        if (to_producer) {
          Stmt prod_stmt = build_producer_stmt(stmt);
          If guard(tx < producer_extent_, SeqStmt(std::move(prod_stmt)));
          rewriter_->guarded_producer_prelude_.push_back(guard);
          new_seq->push_back(std::move(guard));
        }
        if (to_consumer) {
          new_seq->push_back(GuardConsumerOnly(stmt));
        }
      }
    }

    ProducerConsumerWSRewriter *rewriter_;
    For pipeline_loop_;
    Stmt ws_body_;
    PrimExpr producer_extent_;
    bool crossed_control_flow_{false};
  };

  Optional<Stmt> ReplacePipelineLoopInStmt(const Stmt &stmt,
                                           const For &pipeline_loop,
                                           const Stmt &ws_body,
                                           PrimExpr producer_extent) {
    PipelineLoopInStmtReplacer replacer(this, pipeline_loop, ws_body,
                                        std::move(producer_extent));
    return replacer.Replace(stmt);
  }

  class PCThreadIdxRewriter : public StmtExprMutator {
  public:
    using StmtExprMutator::Mutate;
    using StmtExprMutator::Mutate_;

    PCThreadIdxRewriter(PrimVar thread_var, PrimExpr replaced)
        : thread_var_(std::move(thread_var)), replaced_(std::move(replaced)) {}

    static Stmt Rewrite(Stmt stmt, PrimVar thread_var, PrimExpr replaced) {
      auto r = ffi::make_object<PCThreadIdxRewriter>(std::move(thread_var),
                                                     std::move(replaced));
      return r->Mutate(stmt, InplaceMode::kDisallow).ValueOrUnchanged(stmt);
    }

  private:
    UnchangedOr<Expr> Mutate_(const VarObj *var,
                              InplaceMode inplace_mode) final {
      (void)inplace_mode;
      if (GetRef<Var>(var).same_as(thread_var_)) {
        return replaced_;
      }
      return ffi::Unchanged();
    }

    UnchangedOr<Expr> Mutate_(const CallObj *op,
                              InplaceMode inplace_mode) final {
      return MutateCallWithAttrs(
          StmtExprMutator::Mutate_(op, inplace_mode), op,
          [this](const Expr &e) {
            return Mutate(e, InplaceMode::kDisallow).ValueOrUnchanged(e);
          },
          [](const Var &) -> Optional<Var> { return std::nullopt; });
    }

    UnchangedOr<Stmt> Mutate_(const ForObj *op,
                              InplaceMode inplace_mode) final {
      return MutateForWithAnnotations(
          StmtExprMutator::Mutate_(op, inplace_mode), op,
          [this](const Expr &e) {
            return Mutate(e, InplaceMode::kDisallow).ValueOrUnchanged(e);
          },
          [](const Var &) -> Optional<Var> { return std::nullopt; });
    }

    PrimVar thread_var_;
    PrimExpr replaced_;
  };

  Target target_;
  Optional<PrimVar> thread_var_;
  Optional<PrimExpr> thread_extent_;
  Optional<PrimExpr> num_threads_;
  bool ws_transformed_{false};
  BufferDataToBufferMap buffer_data_to_buffer_;
  StmtRewriteMap common_prelude_rewrites_;
  LocalLiveSet shared_prelude_live_seed_;
  LocalLiveSet producer_prelude_live_seed_;
  LocalLiveSet consumer_prelude_live_seed_;
  Array<Stmt> extracted_producer_init_;
  Array<Stmt> extracted_consumer_init_;
  Array<If> guarded_producer_prelude_;
  Map<Var, PrimExpr> producer_prelude_var_remap_;
  BufferSet shared_prelude_buffers_;
};

// ---------------------------------------------------------------------------
// Pre-scan candidate check
// ---------------------------------------------------------------------------

class TiledWSCandidate : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  explicit TiledWSCandidate(Target target) : target_(std::move(target)) {}

  static bool Check(const Stmt &stmt, Target target) {
    auto c = ffi::make_object<TiledWSCandidate>(std::move(target));
    c->Visit(stmt);
    return c->has_pipeline_loop_ && c->has_tma_tile_op_;
  }

private:
  ffi::Optional<ffi::VisitInterrupt> Visit_(const ForObj *op) final {
    bool old = in_pipeline_;
    if (auto num = TryGetIntAnnotation(op->annotations, "num_stages")) {
      if (*num >= 1) {
        has_pipeline_loop_ = true;
        in_pipeline_ = true;
      }
    }
    auto intr = StmtExprVisitor::Visit_(op);
    in_pipeline_ = old;
    return intr;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
    if (in_pipeline_ && !has_tma_tile_op_) {
      auto tile_op = ParseOperator(GetRef<Call>(op));
      if (const auto *copy = tile_op.as<CopyNode>()) {
        if (ClassifyCopy(copy, target_) == TileStmtKind::kTmaProducer) {
          if (HasTmaCompatibleLayout(copy->dst)) {
            has_tma_tile_op_ = true;
          }
        }
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    CollectAnnotatedLayouts(GetRef<RegionStmt>(op), layout_map_);
    return StmtExprVisitor::Visit_(op);
  }

  bool HasTmaCompatibleLayout(const TensorVar &dst) const {
    auto it = layout_map_.find(dst);
    if (it == layout_map_.end()) {
      return true;
    }
    const auto &[buf, layout] = it->second;
    if (!layout.defined()) {
      return false;
    }
    return IsTmaCompatibleLayout(layout, buf);
  }

  Target target_;
  bool in_pipeline_{false};
  bool has_pipeline_loop_{false};
  bool has_tma_tile_op_{false};
  BufferLayoutMap layout_map_;
};

class StripPipelineAnnotation : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  UnchangedOr<Stmt> Mutate_(const ForObj *op, InplaceMode inplace_mode) final {
    auto mutated = StmtExprMutator::Mutate_(op, inplace_mode);
    const bool is_unchanged = mutated.IsUnchanged();
    Stmt s = std::move(mutated).ValueOrUnchanged(GetRef<Stmt>(op));
    For loop = s.as_or_throw<For>();
    if (loop->annotations.count("num_stages")) {
      Map<String, Any> ann = loop->annotations;
      ann.erase("num_stages");
      return For(loop->var, loop->begin, loop->end, loop->step, loop->kind,
                 loop->body, std::move(ann), loop->loc);
    }
    return is_unchanged ? UnchangedOr<Stmt>(ffi::Unchanged())
                        : UnchangedOr<Stmt>(std::move(loop));
  }
};

} // namespace

// ---------------------------------------------------------------------------
// Pass registration
// ---------------------------------------------------------------------------

tvm::transform::Pass ProducerConsumerWarpSpecialized() {
  using namespace tirx::transform;
  auto pass_func = [](tirx::Function f, IRModule m, const PassContext &ctx) {
    (void)m;
    if (ctx->GetConfig<bool>(kDisableWarpSpecialized).value_or(false)) {
      return f;
    }
    if (HasManualWarpSpecialization(f->body)) {
      return f;
    }
    auto target = f->GetAttr<Target>(tvm::attr::kTarget);
    if (!target.has_value() || !TargetHasBulkCopy(target.value())) {
      return f;
    }
    if (!TiledWSCandidate::Check(f->body, target.value())) {
      DLOG(WARNING) << "[WS] skipped: no TMA copies in pipeline loop";
      return f;
    }
    DLOG(WARNING) << "[WS] candidate found, applying MVB + WS";
    tirx::Function original_f = f;
    f = ApplyMultiVersionBufferRewriter(std::move(f));
    tirx::Function result =
        ProducerConsumerWSRewriter::Substitute(std::move(f));
    if (!result->HasNonzeroAttr(kTiledWSApplied)) {
      DLOG(WARNING) << "[WS] rewriter did not fire, falling back";
      auto stripper = ffi::make_object<StripPipelineAnnotation>();
      auto stripped = stripper->Mutate(
          original_f->body,
          original_f.unique() ? InplaceMode::kAllow : InplaceMode::kDisallow);
      if (!stripped.UnchangedOrSameAs(original_f->body)) {
        original_f.CopyOnWrite()->body = std::move(stripped).ValueUnchecked();
      }
      return original_f;
    }
    Stmt cleaned_body =
        MVBStageIndexReplacer::Replace(result->body, std::nullopt);
    result.CopyOnWrite()->body = SeqStmt(std::move(cleaned_body));
    DLOG(WARNING) << "[WS] transformation applied successfully";
    return result;
  };
  return CreateFunctionPass(pass_func, 0, "tl.ProducerConsumerWarpSpecialized");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.cuda.transform.ProducerConsumerWarpSpecialized",
                        ProducerConsumerWarpSpecialized);
}

} // namespace tl
} // namespace tvm
