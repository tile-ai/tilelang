/*!
 * \file producer_consumer_ws.cc
 * \brief Warp-specialized producer/consumer rewriting at the tile-op level.
 *
 * This pass runs **before** LayoutInference and LowerTileOp, operating on
 * high-level tile ops (`tl.tileop.copy`, `tl.tileop.gemm`, etc.).
 * It recognizes pipelined producer/consumer structure directly from tile-op
 * semantics and splits eligible loops into warp-specialized branches with
 * explicit barrier synchronization.
 *
 * The output IR is equivalent to a hand-written warp-specialized kernel:
 *   - TMA-annotated copies become `tl.tileop.tma_copy` with barrier refs
 *   - Barriers (`mbarrier_wait_parity`, `ptx_arrive_barrier`) are inserted
 *   - The loop body is wrapped in `if (threadIdx.x < producer_extent)`
 *
 * Limitations (v1):
 *   - Pure TMA pipelines only (no mixed TMA + cp.async)
 *   - No conditionally guarded loop bodies (phase counters)
 *   - Single pipelined loop per block
 *   - No pre-loop TMA prefetch / prologue optimizations
 */

#include "support/check.h"
#include <algorithm>
#include <limits>
#include <tvm/arith/analyzer.h>
#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ir/cast.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>
#include <utility>

#include "backend/common/target_utils.h"
#include "cuda/op/builtin.h"
#include "cuda/op/copy.h"
#include "layout/cute_layout.h"
#include "multi_version_buffer_rewriter.h"
#include "op/copy.h"
#include "op/fill.h"
#include "op/gemm.h"
#include "op/gemm_blockscaled.h"
#include "op/operator.h"
#include "op/utils.h"
#include "transform/common/mbarrier.h"
#include "transform/common/pipeline_utils.h"
#include "ws_analysis.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

// ---------------------------------------------------------------------------
// Utility: flatten SeqStmt recursively
// ---------------------------------------------------------------------------
void FlattenSeqStmt(const Stmt &s, Array<Stmt> *out) {
  if (auto *seq = s.as<SeqStmtNode>()) {
    for (const auto &sub : seq->seq) {
      FlattenSeqStmt(sub, out);
    }
  } else {
    out->push_back(s);
  }
}

/// Annotation key marking that this function was transformed by the tiled WS
/// pass, so downstream passes can skip redundant transformations.
static constexpr const char *kTiledWSApplied = "tl_tiled_ws_applied";

// ---------------------------------------------------------------------------
// PhaseCounter: local counter for correct barrier parity in guarded loops
// ---------------------------------------------------------------------------
struct PhaseCounter {
  Buffer buf;

  static PhaseCounter Create(const std::string &name) {
    return {decl_buffer({IntImm(DataType::Int(32), 1)}, DataType::Int(32), name,
                        "local")};
  }

  PrimExpr Load() const {
    return BufferLoad(buf, {IntImm(DataType::Int(32), 0)});
  }

  Stmt Init() const {
    return BufferStore(buf, IntImm(DataType::Int(32), 0),
                       {IntImm(DataType::Int(32), 0)});
  }

  Stmt Increment() const {
    return BufferStore(buf, Load() + 1, {IntImm(DataType::Int(32), 0)});
  }

  Stmt WrapLoopWithAlloc(Stmt loop) const {
    Stmt body = SeqStmt({Init(), std::move(loop)});
    return SeqStmt({AllocBuffer(buf), body});
  }

  Stmt AllocOnly() const { return AllocBuffer(buf); }
  Stmt InitStmt() const { return Init(); }

  PrimExpr StageExpr(int num_stages) const {
    return FloorMod(Load(), IntImm(DataType::Int(32), num_stages));
  }

  PrimExpr ParityExpr(int num_stages) const {
    PrimExpr stages = IntImm(DataType::Int(32), num_stages);
    return FloorMod(FloorDiv(Load(), stages), IntImm(DataType::Int(32), 2));
  }
};

// ---------------------------------------------------------------------------
// MVBStageIndexReplacer: rewrite compiler-generated version indices
// ---------------------------------------------------------------------------
class MVBStageIndexReplacer : public StmtExprMutator {
public:
  static Stmt Replace(const Stmt &stmt, Optional<PrimExpr> replacement) {
    MVBStageIndexReplacer r(std::move(replacement));
    return r.VisitStmt(stmt);
  }

private:
  explicit MVBStageIndexReplacer(Optional<PrimExpr> replacement)
      : replacement_(std::move(replacement)) {}

  PrimExpr VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(mvb_stage_index())) {
      ICHECK_EQ(op->args.size(), 1U)
          << "tl.mvb_stage_index expects one argument";
      if (replacement_.defined()) {
        PrimExpr repl = replacement_.value();
        if (repl.dtype() != op->dtype) {
          repl = tvm::cast(op->dtype, repl);
        }
        return repl;
      }
      return VisitExpr(op->args[0]);
    }
    return StmtExprMutator::VisitExpr_(op);
  }

  Optional<PrimExpr> replacement_;
};

// ---------------------------------------------------------------------------
// Statement classification
// ---------------------------------------------------------------------------

// BufferLayoutMap / TileStmtKind and the statement classifiers live in
// ws_analysis.h, shared with the automatic schedulers.
using BufferDataToBufferMap =
    std::unordered_map<Var, Buffer, ObjectPtrHash, ObjectPtrEqual>;
using BufferSet = std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual>;
using VarSet = std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual>;
using VarExprMap =
    std::unordered_map<Var, PrimExpr, ObjectPtrHash, ObjectPtrEqual>;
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

static void MergeLocalAccessSummary(LocalAccessSummary *dst,
                                    const LocalAccessSummary &src) {
  dst->read_buffers.insert(src.read_buffers.begin(), src.read_buffers.end());
  dst->write_buffers.insert(src.write_buffers.begin(), src.write_buffers.end());
  dst->read_vars.insert(src.read_vars.begin(), src.read_vars.end());
  dst->def_vars.insert(src.def_vars.begin(), src.def_vars.end());
}

static Buffer CloneBranchPrivateBuffer(const Buffer &buffer,
                                       const std::string &suffix) {
  Type new_type = buffer->data->type_annotation;
  if (IsFragmentBuffer(buffer)) {
    const auto *ptr_type = buffer->data->type_annotation.as<PointerTypeNode>();
    ICHECK(ptr_type);
    new_type = PointerType(ptr_type->element_type, "local");
  }
  Var new_var(buffer->data->name_hint + suffix, new_type);
  return Buffer(new_var, buffer->dtype, buffer->shape, buffer->strides,
                buffer->elem_offset, buffer->name + suffix,
                buffer->data_alignment, buffer->offset_factor,
                buffer->buffer_type);
}

class BufferDataToBufferCollector : public StmtExprVisitor {
public:
  static BufferDataToBufferMap Collect(const Stmt &stmt) {
    BufferDataToBufferCollector collector;
    collector.VisitStmt(stmt);
    return collector.result_;
  }

private:
  void VisitStmt_(const SBlockRealizeNode *op) final {
    CollectBuffers(op->block);
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const SBlockNode *op) final {
    CollectBuffers(GetRef<SBlock>(op));
    StmtExprVisitor::VisitStmt_(op);
  }

  void CollectBuffers(const SBlock &block) {
    for (const auto &buffer : block->alloc_buffers) {
      result_.emplace(buffer->data, buffer);
    }
  }

  BufferDataToBufferMap result_;
};

class LocalAccessCollector : public StmtExprVisitor {
public:
  static LocalAccessSummary Collect(const Stmt &stmt,
                                    const BufferDataToBufferMap &buffer_map) {
    LocalAccessCollector collector(buffer_map);
    collector.VisitStmt(stmt);
    return std::move(collector.summary_);
  }

private:
  explicit LocalAccessCollector(const BufferDataToBufferMap &buffer_map)
      : buffer_data_to_buffer_(buffer_map) {}

  static bool IsBranchPrivateBuffer(const Buffer &buffer) {
    return IsFragmentBuffer(buffer) || IsLocalBuffer(buffer, true);
  }

  // A T.view alias has a different Buffer handle but shares the base
  // allocation's data Var. Track accesses under the allocated buffer so
  // liveness and initialization placement match a read through the view
  // (e.g. `page = table[V[0]]`) to the base buffer's initializer
  // (`B[0] = 1`); handle identity would leave the producer reading
  // uninitialized storage while the initializer goes only to the consumer.
  Buffer CanonicalBuffer(const Buffer &buffer) const {
    auto it = buffer_data_to_buffer_.find(buffer->data);
    return it != buffer_data_to_buffer_.end() ? it->second : buffer;
  }

  void TrackRead(const Buffer &buffer) {
    Buffer canonical = CanonicalBuffer(buffer);
    if (IsBranchPrivateBuffer(canonical) || IsBranchPrivateBuffer(buffer)) {
      summary_.read_buffers.insert(canonical);
    }
  }

  void TrackWrite(const Buffer &buffer) {
    Buffer canonical = CanonicalBuffer(buffer);
    if (IsBranchPrivateBuffer(canonical) || IsBranchPrivateBuffer(buffer)) {
      summary_.write_buffers.insert(canonical);
    }
  }

  void VisitStmt_(const BindNode *op) final {
    VisitExpr(op->value);
    summary_.def_vars.insert(op->var);
    bound_vars_.insert(op->var);
  }

  void VisitStmt_(const ForNode *op) final {
    VisitExpr(op->min);
    VisitExpr(op->extent);
    bound_vars_.insert(op->loop_var);
    VisitStmt(op->body);
    bound_vars_.erase(op->loop_var);
  }

  void VisitExpr_(const BufferLoadNode *op) final {
    TrackRead(op->buffer);
    StmtExprVisitor::VisitExpr_(op);
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    TrackWrite(op->buffer);
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitExpr_(const VarNode *op) final {
    Var var = GetRef<Var>(op);
    if (bound_vars_.count(var) || buffer_data_to_buffer_.count(var)) {
      return;
    }
    summary_.read_vars.insert(var);
  }

  void VisitExpr_(const CallNode *op) final {
    if (auto tile_op = ParseOperator(GetRef<Call>(op)); tile_op.defined()) {
      // Every tile op reports its buffer accesses through
      // GetAccessRegions() (copy/fill/gemm, but also reduce, scan,
      // transpose, atomics, ...). Recording only a hand-picked subset
      // left e.g. a suffix T.reduce writing local state invisible to
      // the conflict gates, so the producer kept reading its stale
      // clone. Region ranges are visited so index dependencies are
      // captured; the call arguments are then visited with access_ptr
      // tracking suppressed, since the regions already recorded those
      // buffers with the correct direction and the arguments only add
      // scalar/index expressions (fill value, clearAccum, ...).
      AccessRegions regions = tile_op->GetAccessRegions();
      for (const auto &region : regions.reads) {
        TrackRead(region->buffer);
        for (const auto &range : region->region) {
          VisitExpr(range->min);
          VisitExpr(range->extent);
        }
      }
      for (const auto &region : regions.writes) {
        TrackWrite(region->buffer);
        for (const auto &range : region->region) {
          VisitExpr(range->min);
          VisitExpr(range->extent);
        }
      }
      bool old_suppress = suppress_access_ptr_;
      suppress_access_ptr_ = true;
      for (const auto &arg : op->args) {
        VisitExpr(arg);
      }
      suppress_access_ptr_ = old_suppress;
      return;
    }

    if (op->op.same_as(tl::access_ptr())) {
      ICHECK_EQ(op->args.size(), 3);
      const auto *base_load = op->args[0].as<BufferLoadNode>();
      ICHECK(base_load);
      // Canonicalize like BufferLoad/BufferStore: a T.view alias shares
      // the base allocation's data Var, so recording the alias handle
      // would separate a producer read through the view from an
      // initializer that writes through access_ptr (and vice versa),
      // leaving the producer reading uninitialized cloned storage.
      int rw_mask = GetConstAccessMask(op->args[2]);
      if (!suppress_access_ptr_) {
        if (rw_mask & 1) {
          TrackRead(base_load->buffer);
        }
        if (rw_mask & 2) {
          TrackWrite(base_load->buffer);
        }
      }
      for (const auto &index : base_load->indices) {
        VisitExpr(index);
      }
      VisitExpr(op->args[1]);
      return;
    }

    if (op->op.same_as(builtin::tvm_access_ptr())) {
      ICHECK_EQ(op->args.size(), 5);
      const auto *var = op->args[1].as<VarNode>();
      ICHECK(var);
      auto it = buffer_data_to_buffer_.find(GetRef<Var>(var));
      if (!suppress_access_ptr_ && it != buffer_data_to_buffer_.end() &&
          IsBranchPrivateBuffer(it->second)) {
        int rw_mask = GetConstAccessMask(op->args[4]);
        if (rw_mask & 1) {
          summary_.read_buffers.insert(it->second);
        }
        if (rw_mask & 2) {
          summary_.write_buffers.insert(it->second);
        }
      }
      VisitExpr(op->args[2]);
      VisitExpr(op->args[3]);
      return;
    }

    StmtExprVisitor::VisitExpr_(op);
  }

  int GetConstAccessMask(const PrimExpr &expr) const {
    if (const int64_t *imm = as_const_int(expr)) {
      return static_cast<int>(*imm);
    }
    return 3;
  }

  const BufferDataToBufferMap &buffer_data_to_buffer_;
  LocalAccessSummary summary_;
  VarSet bound_vars_;
  bool suppress_access_ptr_{false};
};

enum class PreludeStmtPlacement : uint8_t {
  kKeepSharedPrelude,
  kProducerOnly,
  kConsumerOnly,
  kDuplicateToBoth,
};

static PreludeStmtPlacement
ClassifyPreludeStmt(const Stmt &stmt, const BufferDataToBufferMap &buffer_map,
                    const LocalLiveSet &shared_live_seed,
                    const LocalLiveSet &producer_live_seed,
                    const LocalLiveSet &consumer_live_seed) {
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

static bool HasGlobalToSharedCopyShape(const CopyNode *copy) {
  return copy != nullptr && IsGlobalBuffer(copy->src) &&
         IsSharedBuffer(copy->dst) && copy->src->dtype == copy->dst->dtype;
}

static bool CheckPipelineManagedCPAsyncCopy(const CopyNode *copy,
                                            Target target) {
  if (copy == nullptr) {
    return false;
  }
  return cuda::IsPipelineManagedCPAsyncCopy(*copy, target);
}

static bool IsSyncGlobalToSharedCopyLikeStmt(const Stmt &stmt, Target target) {
  Optional<Call> call = GetEvaluateCallInSimpleWrapper(stmt);
  if (!call.defined()) {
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

static bool IsProducerMovableLoopPrefixStmt(const Stmt &stmt, Target target) {
  if (IsSyncGlobalToSharedCopyLikeStmt(stmt, target)) {
    return true;
  }

  bool has_allowed_work = false;
  bool has_disallowed = false;
  PostOrderVisit(stmt, [&](const ObjectRef &node) {
    if (has_disallowed) {
      return;
    }
    if (const auto *call = node.as<CallNode>()) {
      if (call->op.same_as(builtin::tvm_storage_sync())) {
        const auto *scope = call->args[0].as<StringImmNode>();
        if (!scope ||
            (scope->value != "shared" && scope->value != "shared.dyn")) {
          has_disallowed = true;
          return;
        }
        has_allowed_work = true;
        return;
      }
      if (IsBarrierOrTmaControlCall(call)) {
        has_disallowed = true;
        return;
      }
    }
    if (const auto *ld = node.as<BufferLoadNode>()) {
      if (IsSharedBuffer(ld->buffer) || IsLocalBuffer(ld->buffer, true)) {
        has_disallowed = true;
        return;
      }
      if (IsGlobalBuffer(ld->buffer)) {
        has_allowed_work = true;
      }
    }
    if (const auto *st = node.as<BufferStoreNode>()) {
      if (IsSharedBuffer(st->buffer)) {
        has_allowed_work = true;
        return;
      }
      has_disallowed = true;
    }
  });
  return has_allowed_work && !has_disallowed;
}

// A simple local/fragment store (e.g. `valid = 1` for an alloc_var flag) is
// not producer-movable, but it also does not need to block producer-prefix
// movement: it can stay in the consumer while later bindings the producer
// needs (e.g. `page = table[idx]`) are still collected. Only stores whose
// value/indices are free of calls and shared-buffer loads qualify, so every
// access they make is tracked by LocalAccessSummary and can be checked for
// conflicts against the statements moved to the producer.
static bool IsSkippableLocalStoreStmt(const Stmt &stmt) {
  const auto *store = stmt.as<BufferStoreNode>();
  if (store == nullptr) {
    return false;
  }
  if (!IsFragmentBuffer(store->buffer) && !IsLocalBuffer(store->buffer, true)) {
    return false;
  }
  bool skippable = true;
  PostOrderVisit(stmt, [&](const ObjectRef &node) {
    if (!skippable) {
      return;
    }
    if (node.as<CallNode>()) {
      skippable = false;
      return;
    }
    if (const auto *ld = node.as<BufferLoadNode>()) {
      if (IsSharedBuffer(ld->buffer)) {
        skippable = false;
      }
    }
  });
  return skippable;
}

// Same idea for an independent accumulator fill: `T.clear(acc)` between the
// producer copy and the first consumer wait lowers to `T.fill` on a local
// fragment. It is not producer-movable, but it can stay in the consumer
// while the scalar bindings behind it (e.g. `page = table[idx]`) are still
// collected for the producer; declining warp specialization for the whole
// block over the fill loses the TMA loads. Only fills whose destination is
// fragment/local and whose value/region expressions are free of calls and
// shared-buffer loads qualify, so every access is tracked by
// LocalAccessSummary (which already records a fill's write and its
// value/region reads) and checked by the same conflict gates as a kept
// store. A shared/global destination does not qualify: reordering a shared
// write against the producer is outside those gates.
static bool IsSkippableLocalFillStmt(const Stmt &stmt) {
  const auto *eval = stmt.as<EvaluateNode>();
  if (eval == nullptr) {
    return false;
  }
  const auto *call = eval->value.as<CallNode>();
  if (call == nullptr) {
    return false;
  }
  auto tile_op = ParseOperator(GetRef<Call>(call));
  if (!tile_op.defined()) {
    return false;
  }
  const auto *fill = tile_op.as<FillNode>();
  if (fill == nullptr) {
    return false;
  }
  if (!IsFragmentBuffer(fill->dst) && !IsLocalBuffer(fill->dst, true)) {
    return false;
  }
  bool skippable = true;
  auto check_expr = [&](const PrimExpr &expr) {
    PostOrderVisit(expr, [&](const ObjectRef &node) {
      if (!skippable) {
        return;
      }
      if (node.as<CallNode>()) {
        skippable = false;
        return;
      }
      if (const auto *ld = node.as<BufferLoadNode>()) {
        if (IsSharedBuffer(ld->buffer)) {
          skippable = false;
        }
      }
    });
  };
  check_expr(fill->value);
  for (const auto &range : fill->region) {
    check_expr(range->min);
    check_expr(range->extent);
  }
  return skippable;
}

// True when two tracked local/fragment access summaries conflict: a write in
// one against a read or write of the same storage in the other. Read/read is
// not a conflict. Storage is identified by the buffer's data Var, not the
// Buffer handle: a T.view alias has a different handle but shares the data
// Var, so handle comparison would miss a binding that reads through the
// alias past a kept consumer store and let the producer read an unwritten
// value.
static bool LocalAccessConflicts(const LocalAccessSummary &a,
                                 const LocalAccessSummary &b) {
  auto data_vars = [](const BufferSet &buffers) {
    VarSet vars;
    for (const auto &buf : buffers) {
      vars.insert(buf->data);
    }
    return vars;
  };
  const VarSet a_write = data_vars(a.write_buffers);
  const VarSet a_read = data_vars(a.read_buffers);
  const VarSet b_write = data_vars(b.write_buffers);
  const VarSet b_read = data_vars(b.read_buffers);
  for (const auto &var : a_write) {
    if (b_read.count(var) || b_write.count(var)) {
      return true;
    }
  }
  for (const auto &var : b_write) {
    if (a_read.count(var)) {
      return true;
    }
  }
  return false;
}

// Shared-memory accesses are invisible to LocalAccessSummary (which only
// tracks branch-private local/fragment storage), but reordering producer
// statements around SIMT/cp.async producers can still change semantics
// through shared memory: e.g. emitting the first prefix early moves a
// synchronous copy updating a shared index `S[0]` ahead of a cp.async that
// reads `aux[page + S[0], 0]`, so the cp.async copies the row selected by
// the updated index instead of the original one. Collect shared reads and
// writes (identified by data Var, so views alias correctly) for every
// statement shape that can appear in a producer prefix or a SIMT/cp.async
// producer, so such reorderings can be declined instead.
struct SharedAccessSummary {
  VarSet read_vars;
  VarSet write_vars;
  bool has_sync = false;
};

class SharedAccessCollector : public StmtExprVisitor {
public:
  static SharedAccessSummary Collect(const Stmt &stmt,
                                     const BufferDataToBufferMap &buffer_map) {
    SharedAccessCollector collector(buffer_map);
    collector.VisitStmt(stmt);
    return std::move(collector.summary_);
  }

private:
  explicit SharedAccessCollector(const BufferDataToBufferMap &buffer_map)
      : buffer_data_to_buffer_(buffer_map) {}

  void TrackRead(const Buffer &buffer) {
    if (IsSharedBuffer(buffer)) {
      summary_.read_vars.insert(buffer->data);
    }
  }

  void TrackWrite(const Buffer &buffer) {
    if (IsSharedBuffer(buffer)) {
      summary_.write_vars.insert(buffer->data);
    }
  }

  void VisitExpr_(const BufferLoadNode *op) final {
    TrackRead(op->buffer);
    StmtExprVisitor::VisitExpr_(op);
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    TrackWrite(op->buffer);
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(builtin::tvm_storage_sync())) {
      summary_.has_sync = true;
      return;
    }
    if (auto tile_op = ParseOperator(GetRef<Call>(op)); tile_op.defined()) {
      if (const auto *copy = tile_op.as<CopyNode>()) {
        TrackRead(copy->src);
        TrackWrite(copy->dst);
      } else if (const auto *fill = tile_op.as<FillNode>()) {
        TrackWrite(fill->dst);
      } else if (const auto *gemm = tile_op.as<GemmNode>()) {
        TrackRead(gemm->aRegion_->buffer);
        TrackRead(gemm->bRegion_->buffer);
        TrackWrite(gemm->cRegion_->buffer);
        if (!is_one(gemm->clearAccum_)) {
          TrackRead(gemm->cRegion_->buffer);
        }
        if (const auto *bs = AsGemmBlockScaled(*gemm)) {
          TrackRead(bs->sfaRegion_->buffer);
          TrackRead(bs->sfbRegion_->buffer);
        }
      }
      // Fall through so index expressions (e.g. a shared index load in a
      // copy region) are visited as ordinary BufferLoads.
    }
    if (op->op.same_as(tl::access_ptr())) {
      ICHECK_EQ(op->args.size(), 3);
      const auto *base_load = op->args[0].as<BufferLoadNode>();
      ICHECK(base_load);
      int rw_mask = 3;
      if (const int64_t *imm = as_const_int(op->args[2])) {
        rw_mask = static_cast<int>(*imm);
      }
      if (rw_mask & 1) {
        TrackRead(base_load->buffer);
      }
      if (rw_mask & 2) {
        TrackWrite(base_load->buffer);
      }
      for (const auto &index : base_load->indices) {
        VisitExpr(index);
      }
      VisitExpr(op->args[1]);
      return;
    }
    if (op->op.same_as(builtin::tvm_access_ptr())) {
      ICHECK_EQ(op->args.size(), 5);
      const auto *var = op->args[1].as<VarNode>();
      ICHECK(var);
      auto it = buffer_data_to_buffer_.find(GetRef<Var>(var));
      if (it != buffer_data_to_buffer_.end()) {
        int rw_mask = 3;
        if (const int64_t *imm = as_const_int(op->args[4])) {
          rw_mask = static_cast<int>(*imm);
        }
        if (rw_mask & 1) {
          TrackRead(it->second);
        }
        if (rw_mask & 2) {
          TrackWrite(it->second);
        }
      }
      VisitExpr(op->args[2]);
      VisitExpr(op->args[3]);
      return;
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  const BufferDataToBufferMap &buffer_data_to_buffer_;
  SharedAccessSummary summary_;
};

static bool SharedAccessConflicts(const SharedAccessSummary &a,
                                  const SharedAccessSummary &b) {
  // A storage sync in the (reordered) prefix must not move across the
  // SIMT/cp.async producers; a sync inside the SIMT block itself keeps
  // its relative order and is fine.
  if (a.has_sync) {
    return true;
  }
  for (const auto &var : a.write_vars) {
    if (b.read_vars.count(var) || b.write_vars.count(var)) {
      return true;
    }
  }
  for (const auto &var : b.write_vars) {
    if (a.read_vars.count(var)) {
      return true;
    }
  }
  return false;
}

// All-scope access summary: every buffer scope (local/fragment, shared,
// global) identified by data Var, so T.view aliases and access_ptr forms
// share one identity. The local summary above deliberately tracks only
// branch-private storage for liveness/cloning; conflict gates between the
// concurrently running producer and consumer branches need the full
// picture: a suffix store incrementing a shared/global index, a kept fill
// writing state a later segment's binding reads, or a moved binding
// reading a tile whose TMA/cp.async transfer has not completed are all
// invisible to the local summary. Tile ops report accesses through
// GetAccessRegions(), covering reduce/scan/transpose/atomics as well as
// copy/fill/gemm.
struct AllAccessSummary {
  VarSet read_vars;
  VarSet write_vars;
  // Vars accessed through a multi-versioned (stage-indexed) index; stage
  // versioning plus the back-pressure barrier order producer writes
  // against consumer reads of the same data Var.
  VarSet staged_vars;
  BufferSet read_buffers;
  BufferSet write_buffers;
  bool has_sync = false;
  bool has_unknown_side_effect = false;
};

static void MergeAllAccessSummary(AllAccessSummary *dst,
                                  const AllAccessSummary &src) {
  dst->read_vars.insert(src.read_vars.begin(), src.read_vars.end());
  dst->write_vars.insert(src.write_vars.begin(), src.write_vars.end());
  dst->staged_vars.insert(src.staged_vars.begin(), src.staged_vars.end());
  dst->read_buffers.insert(src.read_buffers.begin(), src.read_buffers.end());
  dst->write_buffers.insert(src.write_buffers.begin(), src.write_buffers.end());
  dst->has_sync |= src.has_sync;
  dst->has_unknown_side_effect |= src.has_unknown_side_effect;
}

static bool ExprContainsMvbStageIndex(const PrimExpr &expr) {
  bool found = false;
  PostOrderVisit(expr, [&](const ObjectRef &node) {
    if (const auto *call = node.as<CallNode>()) {
      if (call->op.same_as(mvb_stage_index())) {
        found = true;
      }
    }
  });
  return found;
}

class AllAccessCollector : public StmtExprVisitor {
public:
  static AllAccessSummary Collect(const Stmt &stmt,
                                  const BufferDataToBufferMap &buffer_map) {
    AllAccessCollector collector(buffer_map);
    collector.VisitStmt(stmt);
    return std::move(collector.summary_);
  }

  static AllAccessSummary CollectExpr(const PrimExpr &expr,
                                      const BufferDataToBufferMap &buffer_map) {
    AllAccessCollector collector(buffer_map);
    collector.VisitExpr(expr);
    return std::move(collector.summary_);
  }

private:
  explicit AllAccessCollector(const BufferDataToBufferMap &buffer_map)
      : buffer_data_to_buffer_(buffer_map) {}

  void TrackRead(const Buffer &buffer, bool staged = false) {
    summary_.read_vars.insert(buffer->data);
    summary_.read_buffers.insert(buffer);
    if (staged) {
      summary_.staged_vars.insert(buffer->data);
    }
  }

  void TrackWrite(const Buffer &buffer, bool staged = false) {
    summary_.write_vars.insert(buffer->data);
    summary_.write_buffers.insert(buffer);
    if (staged) {
      summary_.staged_vars.insert(buffer->data);
    }
  }

  void VisitExpr_(const BufferLoadNode *op) final {
    bool staged = false;
    for (const auto &index : op->indices) {
      staged |= ExprContainsMvbStageIndex(index);
    }
    TrackRead(op->buffer, staged);
    StmtExprVisitor::VisitExpr_(op);
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    bool staged = false;
    for (const auto &index : op->indices) {
      staged |= ExprContainsMvbStageIndex(index);
    }
    TrackWrite(op->buffer, staged);
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(builtin::tvm_storage_sync())) {
      summary_.has_sync = true;
      return;
    }
    if (auto tile_op = ParseOperator(GetRef<Call>(op)); tile_op.defined()) {
      AccessRegions regions = tile_op->GetAccessRegions();
      for (const auto &region : regions.reads) {
        bool staged = false;
        for (const auto &range : region->region) {
          staged |= ExprContainsMvbStageIndex(range->min);
          VisitExpr(range->min);
          VisitExpr(range->extent);
        }
        TrackRead(region->buffer, staged);
      }
      for (const auto &region : regions.writes) {
        bool staged = false;
        for (const auto &range : region->region) {
          staged |= ExprContainsMvbStageIndex(range->min);
          VisitExpr(range->min);
          VisitExpr(range->extent);
        }
        TrackWrite(region->buffer, staged);
      }
      // Arguments add scalar/index expressions; their access_ptr region
      // roots are already recorded above with the correct direction.
      bool old_suppress = suppress_access_ptr_;
      suppress_access_ptr_ = true;
      for (const auto &arg : op->args) {
        VisitExpr(arg);
      }
      suppress_access_ptr_ = old_suppress;
      return;
    }
    if (op->op.same_as(tl::access_ptr())) {
      ICHECK_EQ(op->args.size(), 3);
      const auto *base_load = op->args[0].as<BufferLoadNode>();
      ICHECK(base_load);
      if (!suppress_access_ptr_) {
        int rw_mask = GetConservativeAccessMask(op->args[2]);
        bool staged = false;
        for (const auto &index : base_load->indices) {
          staged |= ExprContainsMvbStageIndex(index);
        }
        if (rw_mask & 1) {
          TrackRead(base_load->buffer, staged);
        }
        if (rw_mask & 2) {
          TrackWrite(base_load->buffer, staged);
        }
      }
      for (const auto &index : base_load->indices) {
        VisitExpr(index);
      }
      VisitExpr(op->args[1]);
      return;
    }
    if (op->op.same_as(builtin::tvm_access_ptr())) {
      ICHECK_EQ(op->args.size(), 5);
      const auto *var = op->args[1].as<VarNode>();
      ICHECK(var);
      if (!suppress_access_ptr_) {
        // Record by data Var even when the allocation lives outside the
        // collected blocks, so conflicts still match other accesses to
        // the same storage.
        int rw_mask = GetConservativeAccessMask(op->args[4]);
        Var data_var = GetRef<Var>(var);
        auto it = buffer_data_to_buffer_.find(data_var);
        if (rw_mask & 1) {
          summary_.read_vars.insert(data_var);
          if (it != buffer_data_to_buffer_.end()) {
            summary_.read_buffers.insert(it->second);
          }
        }
        if (rw_mask & 2) {
          summary_.write_vars.insert(data_var);
          if (it != buffer_data_to_buffer_.end()) {
            summary_.write_buffers.insert(it->second);
          }
        }
      }
      VisitExpr(op->args[2]);
      VisitExpr(op->args[3]);
      return;
    }
    if ((op->op.same_as(builtin::call_extern()) ||
         op->op.same_as(builtin::tvm_call_packed())) &&
        op->dtype.is_handle()) {
      // Void extern/packed calls may have side effects beyond the
      // pointer arguments visited below (pure math externs return a
      // value and are not flagged).
      summary_.has_unknown_side_effect = true;
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  const BufferDataToBufferMap &buffer_data_to_buffer_;
  AllAccessSummary summary_;
  bool suppress_access_ptr_{false};
};

// Write-vs-read/write conflict between two all-scope summaries, ignoring
// accesses to exempt vars (e.g. stage-versioned producer destinations
// whose ordering the barriers already guarantee).
static bool AllAccessConflicts(const AllAccessSummary &a,
                               const AllAccessSummary &b,
                               const VarSet &exempt_vars = {}) {
  for (const auto &var : a.write_vars) {
    if (!exempt_vars.count(var) &&
        (b.read_vars.count(var) || b.write_vars.count(var))) {
      return true;
    }
  }
  for (const auto &var : b.write_vars) {
    if (!exempt_vars.count(var) && a.read_vars.count(var)) {
      return true;
    }
  }
  return false;
}

// True when `writer` writes storage `reader` reads (exempt vars ignored).
static bool AllAccessWriteReadConflict(const AllAccessSummary &writer,
                                       const AllAccessSummary &reader,
                                       const VarSet &exempt_vars = {}) {
  for (const auto &var : writer.write_vars) {
    if (!exempt_vars.count(var) && reader.read_vars.count(var)) {
      return true;
    }
  }
  return false;
}

static bool SummaryWritesSharedOrGlobal(const AllAccessSummary &summary) {
  for (const auto &buffer : summary.write_buffers) {
    if (IsSharedBuffer(buffer) || IsGlobalBuffer(buffer)) {
      return true;
    }
  }
  return false;
}

// True when a shared/global write in `stmt` is indexed by the thread
// variable: executing it under the widened WS thread extent (or in only
// one partition) changes which elements are written, e.g. `S[tx] = 1`
// for a 128-element shared buffer writes out of bounds for tx >= 128.
static bool HasThreadIndexedSharedOrGlobalWrite(const Stmt &stmt,
                                                const Var &thread_var) {
  bool found = false;
  auto expr_uses_thread = [&](const PrimExpr &expr) {
    bool uses = false;
    PostOrderVisit(expr, [&](const ObjectRef &node) {
      if (const auto *var = node.as<VarNode>()) {
        if (GetRef<Var>(var).same_as(thread_var)) {
          uses = true;
        }
      }
    });
    return uses;
  };
  PostOrderVisit(stmt, [&](const ObjectRef &node) {
    if (found) {
      return;
    }
    if (const auto *store = node.as<BufferStoreNode>()) {
      if (IsSharedBuffer(store->buffer) || IsGlobalBuffer(store->buffer)) {
        for (const auto &index : store->indices) {
          found |= expr_uses_thread(index);
        }
      }
      return;
    }
    const auto *call = node.as<CallNode>();
    if (!call) {
      return;
    }
    if (auto tile_op = ParseOperator(GetRef<Call>(call)); tile_op.defined()) {
      for (const auto &region : tile_op->GetAccessRegions().writes) {
        if (IsSharedBuffer(region->buffer) || IsGlobalBuffer(region->buffer)) {
          for (const auto &range : region->region) {
            found |= expr_uses_thread(range->min);
          }
        }
      }
      return;
    }
    if (call->op.same_as(tl::access_ptr()) && call->args.size() == 3) {
      const auto *base_load = call->args[0].as<BufferLoadNode>();
      if (base_load &&
          (IsSharedBuffer(base_load->buffer) ||
           IsGlobalBuffer(base_load->buffer)) &&
          (GetConservativeAccessMask(call->args[2]) & 2)) {
        for (const auto &index : base_load->indices) {
          found |= expr_uses_thread(index);
        }
      }
    }
  });
  return found;
}

static bool StmtUsesVar(const Stmt &stmt, const Var &var) {
  bool uses = false;
  PostOrderVisit(stmt, [&](const ObjectRef &node) {
    if (const auto *v = node.as<VarNode>()) {
      if (GetRef<Var>(v).same_as(var)) {
        uses = true;
      }
    }
  });
  return uses;
}

// ---------------------------------------------------------------------------
// Helpers: create barrier IR nodes
// ---------------------------------------------------------------------------

static Stmt MakeParityWait(const Buffer &barrier_buf, PrimExpr barrier_id,
                           PrimExpr parity) {
  auto ref = MakeBarrierRef(barrier_buf, std::move(barrier_id));
  return Evaluate(Call(DataType::Handle(), mbarrier_wait_parity(),
                       {ref, std::move(parity)}));
}

static Stmt MakeArriveBarrier(const Buffer &barrier_buf, PrimExpr barrier_id) {
  auto ref = MakeBarrierRef(barrier_buf, std::move(barrier_id));
  return Evaluate(
      Call(DataType::Handle(), builtin::ptx_arrive_barrier(), {ref}));
}

// ---------------------------------------------------------------------------
// Convert tl.tileop.copy → tl.tileop.tma_copy with barrier annotation
// ---------------------------------------------------------------------------

/// Rewrite a `tl.tileop.copy` Call into a `tl.tileop.tma_copy` Call with
/// barrier reference.  The args (src/dst regions) are preserved; only the op
/// and annotations change.
static PrimExpr RewriteCopyToTmaCopy(const Call &copy_call,
                                     const Buffer &barrier_buf,
                                     PrimExpr barrier_id) {
  static const Op &tma_copy_op = Op::Get("tl.tileop.tma_copy");
  auto new_annotations = copy_call->annotations;
  new_annotations.Set("barrier", MakeBarrierRef(barrier_buf, barrier_id));
  new_annotations.Set("is_tma_copy", IntImm(DataType::Int(32), 1));
  return Call(copy_call->dtype, tma_copy_op, copy_call->args, new_annotations,
              copy_call->span);
}

/// Annotate SIMT producer statements so the enclosing transform owns cp.async
/// synchronization.
/// - ForNodes get `kParallelAsyncWithoutAsyncCommitWait = true` so
///   InjectPTXAsyncCopy does not emit commit_group + wait_group(0).
/// - Tile-op copy calls get `kAsyncCopyNoImplicitCommitWait` so copy.cc does
///   not emit its own implicit commit/wait either.
/// This allows the WS pass to emit its own commit_group +
/// async arrival, tying cp.async completion to the forward mbarrier.
class SimtProducerAnnotator : public StmtExprMutator {
public:
  static Stmt Annotate(const Stmt &stmt, Target target) {
    SimtProducerAnnotator a(std::move(target));
    return a.VisitStmt(stmt);
  }

private:
  explicit SimtProducerAnnotator(Target target) : target_(std::move(target)) {}

  Stmt VisitStmt_(const ForNode *op) final {
    Stmt body = VisitStmt(op->body);
    auto annotations = op->annotations;
    annotations.Set(attr::kParallelAsyncWithoutAsyncCommitWait, Bool(true));
    return For(op->loop_var, op->min, op->extent, op->kind, body,
               op->thread_binding, annotations, op->step, op->span);
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    static const Op &copy_op = Op::Get("tl.tileop.copy");
    Call call = Downcast<Call>(StmtExprMutator::VisitExpr_(op));
    if (!call->op.same_as(copy_op) || !CanUsePipelineManagedCPAsyncCopy(call)) {
      return call;
    }
    auto annotations = call->annotations;
    annotations.Set(attr::kAsyncCopyNoImplicitCommitWait,
                    IntImm(DataType::Int(32), 1));
    return Call(call->dtype, call->op, call->args, annotations, call->span);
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
  static Stmt Annotate(const Stmt &stmt, PrimExpr phase_expr) {
    TileOpMbarPhaseAnnotator annotator(std::move(phase_expr));
    return annotator.VisitStmt(stmt);
  }

private:
  explicit TileOpMbarPhaseAnnotator(PrimExpr phase_expr)
      : phase_expr_(std::move(phase_expr)) {}

  PrimExpr VisitExpr_(const CallNode *op) final {
    Call call = Downcast<Call>(StmtExprMutator::VisitExpr_(op));
    if (!IsMbarPhaseConsumer(call)) {
      return call;
    }
    if (call->annotations.count(attr::kPipelineMbarPhaseExpr)) {
      return call;
    }
    auto annotations = call->annotations;
    annotations.Set(attr::kPipelineMbarPhaseExpr, phase_expr_);
    return Call(call->dtype, call->op, call->args, annotations, call->span);
  }

  bool IsMbarPhaseConsumer(const Call &call) const {
    auto tile_op = ParseOperator(call);
    return tile_op.defined() && (tile_op.as<CopyNode>() != nullptr ||
                                 tile_op.as<Im2ColOpNode>() != nullptr ||
                                 tile_op.as<GemmNode>() != nullptr);
  }

  PrimExpr phase_expr_;
};

/// Annotate a tile-op Call (e.g., im2col) with a barrier reference.
/// The tile-op's Lower() is expected to check for the "barrier" annotation
/// and use it instead of allocating its own mbarrier.
static PrimExpr AnnotateTileOpBarrier(const Call &tile_call,
                                      const Buffer &barrier_buf,
                                      PrimExpr barrier_id) {
  auto new_annotations = tile_call->annotations;
  new_annotations.Set("barrier", MakeBarrierRef(barrier_buf, barrier_id));
  return Call(tile_call->dtype, tile_call->op, tile_call->args, new_annotations,
              tile_call->span);
}

struct BufferDataAccessInfo {
  bool read{false};
  bool write{false};

  bool HasAnyAccess() const { return read || write; }
};

struct PreludeTmaLoadPlan {
  Stmt stmt;
  int wait_pos{-1};
};

static BufferDataAccessInfo
AnalyzeBufferDataAccess(const Stmt &stmt, const Var &buffer_data,
                        const BufferDataToBufferMap &buffer_map) {
  class BufferDataAccessDetector : public StmtExprVisitor {
  public:
    BufferDataAccessDetector(const Var &buffer_data,
                             const BufferDataToBufferMap &buffer_map)
        : buffer_data_(buffer_data), buffer_map_(buffer_map) {}

    BufferDataAccessInfo Result() const { return result_; }

  private:
    void VisitExpr_(const BufferLoadNode *op) final {
      if (op->buffer->data.same_as(buffer_data_)) {
        result_.read = true;
      }
      StmtExprVisitor::VisitExpr_(op);
    }

    void VisitStmt_(const BufferStoreNode *op) final {
      if (op->buffer->data.same_as(buffer_data_)) {
        result_.write = true;
      }
      StmtExprVisitor::VisitStmt_(op);
    }

    void VisitExpr_(const CallNode *op) final {
      if (op->op.same_as(tl::access_ptr())) {
        ICHECK_EQ(op->args.size(), 3);
        const auto *base_load = op->args[0].as<BufferLoadNode>();
        ICHECK(base_load);
        if (base_load->buffer->data.same_as(buffer_data_)) {
          MarkAccess(op->args[2]);
        }
        for (const auto &index : base_load->indices) {
          VisitExpr(index);
        }
        VisitExpr(op->args[1]);
        return;
      }

      if (op->op.same_as(builtin::tvm_access_ptr())) {
        ICHECK_EQ(op->args.size(), 5);
        const auto *var = op->args[1].as<VarNode>();
        ICHECK(var);
        auto it = buffer_map_.find(GetRef<Var>(var));
        if (it != buffer_map_.end() && it->second->data.same_as(buffer_data_)) {
          MarkAccess(op->args[4]);
        }
        VisitExpr(op->args[2]);
        VisitExpr(op->args[3]);
        return;
      }

      StmtExprVisitor::VisitExpr_(op);
    }

    void MarkAccess(const PrimExpr &rw_expr) {
      int rw_mask = 3;
      if (const int64_t *imm = as_const_int(rw_expr)) {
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
    const BufferDataToBufferMap &buffer_map_;
    BufferDataAccessInfo result_;
  };

  BufferDataAccessDetector detector(buffer_data, buffer_map);
  detector(stmt);
  return detector.Result();
}

class PreludeStmtsToPipelineLoopCollector
    : public StmtFunctor<Optional<Array<Stmt>>(const Stmt &)> {
public:
  using Base = StmtFunctor<Optional<Array<Stmt>>(const Stmt &)>;

  explicit PreludeStmtsToPipelineLoopCollector(For pipeline_loop)
      : pipeline_loop_(std::move(pipeline_loop)) {}

  Optional<Array<Stmt>> VisitStmt(const Stmt &stmt) final {
    if (stmt.same_as(pipeline_loop_)) {
      return Array<Stmt>();
    }
    return Base::VisitStmt(stmt);
  }

  Optional<Array<Stmt>> VisitStmt_(const SeqStmtNode *op) final {
    for (int i = 0; i < static_cast<int>(op->seq.size()); ++i) {
      Optional<Array<Stmt>> nested_prelude = VisitStmt(op->seq[i]);
      if (!nested_prelude.defined()) {
        continue;
      }

      Array<Stmt> prelude_stmts;
      for (int j = 0; j < i; ++j) {
        prelude_stmts.push_back(op->seq[j]);
      }
      prelude_stmts.insert(prelude_stmts.end(), nested_prelude.value().begin(),
                           nested_prelude.value().end());
      return prelude_stmts;
    }
    return Optional<Array<Stmt>>();
  }

  Optional<Array<Stmt>> VisitStmt_(const SBlockRealizeNode *op) final {
    return VisitStmt(op->block->body);
  }

  Optional<Array<Stmt>> VisitStmt_(const SBlockNode *op) final {
    return VisitStmt(op->body);
  }

  Optional<Array<Stmt>> VisitStmt_(const AttrStmtNode *op) final {
    return VisitStmt(op->body);
  }

  Optional<Array<Stmt>> VisitStmt_(const IfThenElseNode *op) final {
    Optional<Array<Stmt>> then_prelude = VisitStmt(op->then_case);
    if (then_prelude.defined()) {
      return then_prelude;
    }
    if (op->else_case.defined()) {
      return VisitStmt(op->else_case.value());
    }
    return Optional<Array<Stmt>>();
  }

  Optional<Array<Stmt>> VisitStmtDefault_(const Object *) final {
    return Optional<Array<Stmt>>();
  }

private:
  For pipeline_loop_;
};

static Array<Stmt> CollectPreludeStmtsToPipelineLoop(const Stmt &stmt,
                                                     const For &pipeline_loop) {
  PreludeStmtsToPipelineLoopCollector collector(pipeline_loop);
  Optional<Array<Stmt>> prelude_stmts = collector(stmt);
  return prelude_stmts.defined() ? prelude_stmts.value() : Array<Stmt>();
}

static Optional<Var> ExtractProducerWriteBufferData(const Stmt &stmt) {
  Optional<Call> call = GetEvaluateCallInSimpleWrapper(stmt);
  if (!call.defined()) {
    return Optional<Var>();
  }
  auto tile_op = ParseOperator(call.value());
  if (!tile_op.defined()) {
    return Optional<Var>();
  }
  if (const auto *copy = tile_op.as<CopyNode>()) {
    if (IsSharedBuffer(copy->dst)) {
      return copy->dst->data;
    }
  }
  if (const auto *im2col = tile_op.as<Im2ColOpNode>()) {
    if (IsSharedBuffer(im2col->dst_)) {
      return im2col->dst_->data;
    }
  }
  return Optional<Var>();
}

static int
FindFirstAsyncProducerConsumerRead(const Stmt &producer_stmt,
                                   const Array<Stmt> &consumer_compute_stmts,
                                   const BufferDataToBufferMap &buffer_map) {
  int earliest_read = static_cast<int>(consumer_compute_stmts.size());
  auto update_earliest_read = [&](const Var &buffer_data) {
    for (size_t ci = 0; ci < static_cast<size_t>(earliest_read); ++ci) {
      BufferDataAccessInfo access = AnalyzeBufferDataAccess(
          consumer_compute_stmts[ci], buffer_data, buffer_map);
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
  PostOrderVisit(producer_stmt, [&](const ObjectRef &obj) {
    if (earliest_read == 0) {
      return;
    }
    if (const auto *store = obj.as<BufferStoreNode>()) {
      if (IsSharedBuffer(store->buffer)) {
        update_earliest_read(store->buffer->data);
      }
      return;
    }
    const auto *call = obj.as<CallNode>();
    if (!call || !(call->op.same_as(builtin::ptx_cp_async()) ||
                   call->op.same_as(tl::ptx_cp_async()))) {
      return;
    }
    PostOrderVisit(call->args[0], [&](const ObjectRef &ptr_obj) {
      if (earliest_read == 0) {
        return;
      }
      if (const auto *load = ptr_obj.as<BufferLoadNode>()) {
        if (IsSharedBuffer(load->buffer)) {
          update_earliest_read(load->buffer->data);
        }
        return;
      }
      const auto *ptr_call = ptr_obj.as<CallNode>();
      if (!ptr_call || !ptr_call->op.same_as(builtin::tvm_access_ptr())) {
        return;
      }
      const auto *var = ptr_call->args[1].as<VarNode>();
      if (!var) {
        return;
      }
      auto it = buffer_map.find(ffi::GetRef<Var>(var));
      if (it != buffer_map.end() && IsSharedBuffer(it->second)) {
        update_earliest_read(it->second->data);
      }
    });
  });
  return earliest_read;
}

static Stmt RewritePreludeTmaProducerStmt(const Stmt &stmt,
                                          const Buffer &barrier_buf,
                                          PrimExpr barrier_id) {
  class PreludeTmaProducerRewriter : public StmtExprMutator {
  public:
    PreludeTmaProducerRewriter(Buffer barrier_buf, PrimExpr barrier_id)
        : barrier_buf_(std::move(barrier_buf)),
          barrier_id_(std::move(barrier_id)) {}

    Stmt Rewrite(const Stmt &stmt) { return VisitStmt(stmt); }

  private:
    PrimExpr VisitExpr_(const CallNode *op) final {
      Call call = Downcast<Call>(StmtExprMutator::VisitExpr_(op));
      if (rewritten_) {
        return call;
      }
      auto tile_op = ParseOperator(call);
      if (!tile_op.defined()) {
        return call;
      }
      PrimExpr rewritten_call;
      if (tile_op.as<CopyNode>()) {
        rewritten_call = RewriteCopyToTmaCopy(call, barrier_buf_, barrier_id_);
      } else if (tile_op.as<Im2ColOpNode>()) {
        rewritten_call = AnnotateTileOpBarrier(call, barrier_buf_, barrier_id_);
      } else {
        return call;
      }
      Call new_call = Downcast<Call>(rewritten_call);
      auto annotations = new_call->annotations;
      annotations.Set("emit_arrive", IntImm(DataType::Int(32), 1));
      rewritten_ = true;
      return Call(new_call->dtype, new_call->op, new_call->args, annotations,
                  new_call->span);
    }

    Buffer barrier_buf_;
    PrimExpr barrier_id_;
    bool rewritten_{false};
  };

  PreludeTmaProducerRewriter rewriter(barrier_buf, std::move(barrier_id));
  return rewriter.Rewrite(stmt);
}

// ---------------------------------------------------------------------------
// Main rewriter
// ---------------------------------------------------------------------------

class ProducerConsumerWSRewriter : public StmtExprMutator {
public:
  static PrimFunc Substitute(PrimFunc f) {
    auto target = f->GetAttr<Target>(tvm::attr::kTarget);
    ICHECK(target.defined())
        << "ProducerConsumerWS: target attribute is required";

    ProducerConsumerWSRewriter T;
    T.target_ = target.value();
    f.CopyOnWrite()->body = T(f->body);
    // Mixed declined/specialized loops fall back per thread-extent
    // scope (see the AttrStmt visitor), not for the whole PrimFunc:
    // separate T.Kernel launches have separate thread extents and a
    // launch boundary between them, so a declined loop in one launch
    // must not undo warp specialization in another.
    if (T.ws_transformed_) {
      f = WithAttr(std::move(f), kTiledWSApplied, IntImm(DataType::Int(32), 1));
    }
    return f;
  }

private:
  // --- Track threadIdx.x binding ---
  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == tirx::attr::thread_extent) {
      IterVar iv = Downcast<IterVar>(op->node);
      if (iv->thread_tag == "threadIdx.x") {
        thread_iv_ = iv;
        Optional<PrimExpr> old_num_threads = num_threads_;
        num_threads_ = std::nullopt;
        // Scope the mixed declined/specialized fallback to this
        // thread extent (one T.Kernel launch). Within a launch, a
        // declined loop cannot safely coexist with a specialized
        // sibling: specializing widens the thread extent
        // (128 -> 128+128), so the declined loop's unguarded
        // statements would also run for the producer partition
        // (e.g. `touched[threadIdx.x] = 1` writing 128-255), and the
        // sibling producer would run concurrently with the declined
        // loop over shared buffers. Such a launch falls back as a
        // whole, keeping its original thread extent. A declined
        // loop in a *separate* launch (e.g. a one-stage combine
        // pipeline with no TMA producer) has its own thread extent
        // and a launch boundary before it, so it must not undo warp
        // specialization in an earlier launch.
        bool prev_transformed = ws_transformed_;
        int prev_declined = declined_loops_;
        ws_transformed_ = false;
        declined_loops_ = 0;
        AttrStmt attr = Downcast<AttrStmt>(StmtExprMutator::VisitStmt_(op));
        bool scope_transformed = ws_transformed_;
        int scope_declined = declined_loops_;
        if (scope_transformed && scope_declined > 0 && !decline_all_) {
          ProducerConsumerWSRewriter fallback;
          fallback.target_ = target_;
          fallback.decline_all_ = true;
          attr = Downcast<AttrStmt>(
              fallback(GetRef<AttrStmt>(op)).as<AttrStmtNode>());
          scope_transformed = false;
          num_threads_ = std::nullopt;
        } else if (num_threads_.defined()) {
          PrimExpr nt = num_threads_.value();
          thread_iv_.CopyOnWrite()->dom = {0, nt};
          attr.CopyOnWrite()->node = thread_iv_;
          attr.CopyOnWrite()->value = nt;
        }
        ws_transformed_ = prev_transformed || scope_transformed;
        declined_loops_ = prev_declined + scope_declined;
        num_threads_ = old_num_threads;
        thread_iv_ = {};
        return attr;
      }
    }
    return StmtExprMutator::VisitStmt_(op);
  }

  // --- Find the block containing the pipeline loop ---
  Stmt VisitStmt_(const SBlockRealizeNode *op) final {
    if (!thread_iv_.defined())
      return StmtExprMutator::VisitStmt_(op);

    const SBlock &orig_block = op->block;

    // Find the pipelined loop.
    PipelineLoopFinder::Result loop_result =
        FindPipelineLoopWithNesting(orig_block->body);
    if (!loop_result.pipeline_loop.defined())
      return StmtExprMutator::VisitStmt_(op);
    For pipeline_loop = loop_result.pipeline_loop.value();
    bool pipeline_under_outer_for = loop_result.under_outer_for;

    auto num_stages_anno = pipeline_loop->annotations.Get("num_stages");
    if (!num_stages_anno)
      return StmtExprMutator::VisitStmt_(op);
    // Same parser as every other stage-count reader (IntImm or POD
    // int64, ICHECK on anything else / < 1), so the barrier depth
    // built here always matches the MVB versioning depth.
    int num_stages = static_cast<int>(
        ParsePipelineNumStages(num_stages_anno.value(), "num_stages"));
    // The loop finder descends through every statement kind, but the WS block
    // can only be rebuilt through the kinds ReplacePipelineLoopInStmt handles
    // (no While yet). Decline so the pass falls back instead of failing.
    if (!PipelineLoopContainmentChecker::Contains(orig_block->body,
                                                  pipeline_loop))
      return DeclineWSBlock(op, pipeline_loop);

    // Flatten the loop body.
    Array<Stmt> flat_stmts;
    Stmt loop_body = pipeline_loop->body;
    if (auto *realize = loop_body.as<SBlockRealizeNode>()) {
      loop_body = realize->block->body;
    }
    // Peel leading BindNodes that dominate the whole loop body.
    std::vector<std::pair<Var, PrimExpr>> outer_leading_bindings;
    if (const auto *seq = loop_body.as<SeqStmtNode>()) {
      size_t start = 0;
      while (start < seq->seq.size()) {
        if (const auto *bind = seq->seq[start].as<BindNode>()) {
          outer_leading_bindings.emplace_back(bind->var, bind->value);
          ++start;
        } else {
          break;
        }
      }
      if (start > 0) {
        if (start + 1 == seq->seq.size()) {
          loop_body = seq->seq[start];
        } else {
          Array<Stmt> remaining(seq->seq.begin() + start, seq->seq.end());
          loop_body = SeqStmt(remaining);
        }
      }
    }
    // Unwrap a single IfThenElse wrapper (no else branch) so that
    // TMA producers inside conditional loop bodies can be classified.
    // Keep leading BindNodes inside the conditional separate so they stay
    // dominated by the original guard after rebuilding WS branches.
    Optional<PrimExpr> loop_body_condition;
    std::vector<std::pair<Var, PrimExpr>> inner_leading_bindings;
    if (const auto *if_stmt = loop_body.as<IfThenElseNode>()) {
      if (!if_stmt->else_case.defined()) {
        // Peel leading BindNodes from inside the conditional body. These
        // bindings must remain inside the guarded region.
        Stmt inner = if_stmt->then_case;
        if (const auto *seq = inner.as<SeqStmtNode>()) {
          size_t start = 0;
          while (start < seq->seq.size()) {
            if (const auto *bind = seq->seq[start].as<BindNode>()) {
              inner_leading_bindings.emplace_back(bind->var, bind->value);
              ++start;
            } else {
              break;
            }
          }
          if (start > 0) {
            if (start + 1 == seq->seq.size()) {
              inner = seq->seq[start];
            } else {
              Array<Stmt> remaining(seq->seq.begin() + start, seq->seq.end());
              inner = SeqStmt(remaining);
            }
          }
        }
        loop_body_condition = if_stmt->condition;
        loop_body = inner;
      }
    }
    FlattenSeqStmt(loop_body, &flat_stmts);

    // Classify statements into producer (TMA/SIMT copy) and consumer.
    std::vector<TileStmtKind> kinds;
    int num_tma = 0;
    int num_simt = 0;
    for (const Stmt &s : flat_stmts) {
      auto k = ClassifyStmt(s, target_);
      kinds.push_back(k);
      if (k == TileStmtKind::kTmaProducer)
        ++num_tma;
      if (k == TileStmtKind::kSimtProducer)
        ++num_simt;
    }

    // Require at least one TMA producer. Decline (rather than silently
    // returning) so the loop is counted and stripped: a specialized
    // sibling would otherwise widen the thread extent under this loop
    // while it still carries pipeline annotations.
    if (num_tma == 0)
      return DeclineWSBlock(op, pipeline_loop);

    // --- Build the WS transformation ---
    return BuildWSBlock(op, orig_block, pipeline_loop, num_stages, flat_stmts,
                        kinds, outer_leading_bindings, inner_leading_bindings,
                        loop_body_condition, pipeline_under_outer_for);
  }

  // Decline warp specialization for this loop, returning the original
  // block with the loop's pipeline annotations stripped (the same six
  // keys the specialized path strips), so it cannot reach pipeline
  // planning as a non-WS TMA pipeline. If another loop in the same
  // thread-extent scope specializes, that scope falls back as a whole
  // (see the AttrStmt visitor), so a declined loop never runs under a
  // widened thread extent; a separate launch is unaffected.
  Stmt DeclineWSBlock(const SBlockRealizeNode *orig_realize,
                      const For &pipeline_loop) {
    ++declined_loops_;
    class NumStagesStripper : public StmtExprMutator {
    public:
      explicit NumStagesStripper(For target) : target_(std::move(target)) {}
      Stmt VisitStmt_(const ForNode *op) final {
        if (GetRef<For>(op).same_as(target_)) {
          For new_for = GetRef<For>(op);
          auto *annotations = &new_for.CopyOnWrite()->annotations;
          annotations->erase("num_stages");
          annotations->erase("tl_pipeline_order");
          annotations->erase("tl_pipeline_stage");
          annotations->erase("software_pipeline_order");
          annotations->erase("software_pipeline_stage");
          annotations->erase("tl_pipelined_num_stages");
          return new_for;
        }
        return StmtExprMutator::VisitStmt_(op);
      }

    private:
      For target_;
    };
    Stmt stripped =
        NumStagesStripper(pipeline_loop)(GetRef<SBlockRealize>(orig_realize));
    return StmtExprMutator::VisitStmt_(stripped.as<SBlockRealizeNode>());
  }

  Stmt BuildWSBlock(
      const SBlockRealizeNode *orig_realize, const SBlock &orig_block,
      const For &pipeline_loop, int num_stages, const Array<Stmt> &flat_stmts,
      const std::vector<TileStmtKind> &kinds,
      const std::vector<std::pair<Var, PrimExpr>> &outer_leading_bindings,
      const std::vector<std::pair<Var, PrimExpr>> &inner_leading_bindings,
      Optional<PrimExpr> loop_body_condition = Optional<PrimExpr>(),
      bool pipeline_under_outer_for = false) {
    if (decline_all_) {
      return DeclineWSBlock(orig_realize, pipeline_loop);
    }
    Var loop_var = pipeline_loop->loop_var;
    PrimExpr loop_min = pipeline_loop->min;
    PrimExpr loop_extent = pipeline_loop->extent;
    DataType pipeline_iter_dtype = loop_var.dtype();
    PrimExpr linear_idx = loop_var - tvm::cast(pipeline_iter_dtype, loop_min);
    PrimExpr stages = make_const(linear_idx.dtype(), num_stages);
    PrimExpr base_stage_expr =
        tvm::cast(DataType::Int(32), FloorMod(linear_idx, stages));
    PrimExpr two = make_const(linear_idx.dtype(), 2);
    PrimExpr base_parity_expr = tvm::cast(
        DataType::Int(32), FloorMod(FloorDiv(linear_idx, stages), two));

    // When to switch from loop-var-based to counter-based stage/parity:
    //   (a) `loop_body_condition.defined()`: the pipeline body is guarded
    //       and some iterations may skip barrier arrive/wait entirely, so
    //       the loop variable no longer counts real transactions.
    //   (b) `pipeline_under_outer_for`: the pipeline loop is nested
    //       inside an outer `T.Persistent` / `T.serial` scheduler.  The
    //       block-scoped mbarrier phase persists across outer iterations
    //       while the inner loop variable resets every iteration, so a
    //       counter that is live across the whole `SBlock` is required
    //       to keep barrier parity consistent (see PR discussion).
    // When (b) triggers, the counter's allocation is hoisted out of the
    // inner pipeline loop into `SBlock::alloc_buffers` and its `Init()`
    // becomes a one-shot prelude at the top of the block body — see the
    // assembly block near the end of this function.
    bool needs_phase_counter =
        loop_body_condition.defined() || pipeline_under_outer_for;
    Optional<PhaseCounter> producer_phase_counter;
    Optional<PhaseCounter> consumer_phase_counter;
    PrimExpr p_stage_expr = base_stage_expr;
    PrimExpr p_parity_expr = base_parity_expr;
    PrimExpr c_stage_expr = base_stage_expr;
    PrimExpr c_parity_expr = base_parity_expr;
    if (needs_phase_counter) {
      producer_phase_counter = PhaseCounter::Create("producer_phase_cnt");
      consumer_phase_counter = PhaseCounter::Create("consumer_phase_cnt");
      p_stage_expr = producer_phase_counter.value().StageExpr(num_stages);
      p_parity_expr = producer_phase_counter.value().ParityExpr(num_stages);
      c_stage_expr = consumer_phase_counter.value().StageExpr(num_stages);
      c_parity_expr = consumer_phase_counter.value().ParityExpr(num_stages);
    }

    PrimExpr consumer_extent = thread_iv_->dom->extent;
    PrimExpr producer_extent = IntImm(DataType::Int(32), 128);
    common_prelude_rewrites_.clear();
    prelude_decline_needed_ = false;

    bool has_simt_producer = false;
    bool has_cp_async_producer = false;
    int num_producer_groups = 0;
    for (auto k : kinds) {
      if (k == TileStmtKind::kTmaProducer)
        ++num_producer_groups;
      if (k == TileStmtKind::kSimtProducer)
        has_simt_producer = true;
      if (k == TileStmtKind::kCpAsyncProducer || k == TileStmtKind::kCpAsyncRaw)
        has_cp_async_producer = true;
    }

    // --- Barrier allocation ---
    // Layout: [fwd_0..fwd_{G*S-1}] [bp_0..bp_{G*S-1}]
    // where G = num_producer_groups (one per TMA copy), S = num_stages.
    // When SIMT producers are present, all producer types share the same
    // barrier group — the last forward arrive covers everything.
    int num_fwd = num_producer_groups * num_stages;
    int num_bp = num_producer_groups * num_stages;

    buffer_data_to_buffer_ =
        BufferDataToBufferCollector::Collect(orig_block->body);
    // The collector only sees nested blocks in the body; the pipeline
    // block's own allocations (the common case) must be registered too,
    // or a T.view alias of one of them cannot be canonicalized to the
    // allocated buffer.
    for (const auto &buffer : orig_block->alloc_buffers) {
      buffer_data_to_buffer_.emplace(buffer->data, buffer);
    }
    Array<Stmt> consumer_compute_stmts;
    for (size_t i = 0; i < flat_stmts.size(); ++i) {
      if (!IsProducer(kinds[i])) {
        consumer_compute_stmts.push_back(flat_stmts[i]);
      }
    }

    Array<Stmt> prelude_stmts =
        CollectPreludeStmtsToPipelineLoop(orig_block->body, pipeline_loop);
    std::vector<PreludeTmaLoadPlan> prelude_tma_plans;
    for (const Stmt &stmt : prelude_stmts) {
      if (ClassifyStmt(stmt, target_) != TileStmtKind::kTmaProducer) {
        continue;
      }
      Optional<Var> write_buffer_data = ExtractProducerWriteBufferData(stmt);
      if (!write_buffer_data.defined()) {
        continue;
      }
      int first_read = -1;
      for (size_t ci = 0; ci < consumer_compute_stmts.size(); ++ci) {
        BufferDataAccessInfo access = AnalyzeBufferDataAccess(
            consumer_compute_stmts[ci], write_buffer_data.value(),
            buffer_data_to_buffer_);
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

    int total_barriers = num_fwd + num_bp + prelude_tma_plans.size();
    Buffer barrier_buf =
        CreateMBarrierBuffer(injected_mbarrier_name_, total_barriers);
    // arrive_counts are computed later (after producer_extent is finalized).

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
      if (write_buffer_data.defined()) {
        int first_read = -1;
        int last_access = -1;
        for (size_t ci = 0; ci < consumer_compute_stmts.size(); ++ci) {
          BufferDataAccessInfo access = AnalyzeBufferDataAccess(
              consumer_compute_stmts[ci], write_buffer_data.value(),
              buffer_data_to_buffer_);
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

    // --- Adjust wait positions for SIMT/cp.async producers ---
    // SIMT and cp.async producers tie their completion to all forward barriers.
    // If a consumer reads any such shared destination before the first TMA
    // read, pull all waits earlier so the async producer is also covered.
    if (has_simt_producer || has_cp_async_producer) {
      int earliest_async_read = static_cast<int>(consumer_compute_stmts.size());
      for (size_t i = 0; i < flat_stmts.size(); ++i) {
        if (kinds[i] != TileStmtKind::kSimtProducer &&
            kinds[i] != TileStmtKind::kCpAsyncProducer &&
            kinds[i] != TileStmtKind::kCpAsyncRaw) {
          continue;
        }
        int first_read = FindFirstAsyncProducerConsumerRead(
            flat_stmts[i], consumer_compute_stmts, buffer_data_to_buffer_);
        earliest_async_read = std::min(earliest_async_read, first_read);
      }
      // Pull all wait positions earlier if needed.
      for (int g = 0; g < num_producer_groups; ++g) {
        wait_insert_pos[g] = std::min(wait_insert_pos[g], earliest_async_read);
      }
    }

    // --- Determine if TMA barriers can be merged ---
    // When all pure-TMA producers wait at the same consumer position and
    // release at the same position, forward and back-pressure barriers can
    // be shared across all TMA copies, reducing from 2*G*S to 2*S barriers.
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
      // Re-compute barrier layout with a single merged group.
      num_fwd = num_stages;
      num_bp = num_stages;
      total_barriers = num_fwd + num_bp + prelude_tma_plans.size();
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
    LocalAccessSummary producer_body_summary;
    for (size_t i = 0; i < flat_stmts.size(); ++i) {
      if (IsProducer(kinds[i])) {
        LocalAccessSummary summary = LocalAccessCollector::Collect(
            flat_stmts[i], buffer_data_to_buffer_);
        producer_body_live.AddUses(summary);
        MergeLocalAccessSummary(&producer_body_summary, summary);
      }
    }
    // The peeled leading bindings and the loop-body guard are also
    // duplicated into the producer branch (see the branch assembly below),
    // so their local accesses belong in the producer conflict summary too.
    // Otherwise a kept consumer store updating local state read by a peeled
    // binding (e.g. `idx = state[0]`) or by the guard would be invisible to
    // the kept-store conflict gate, and the producer's copy of that state
    // would never advance.
    for (const auto &bindings :
         {outer_leading_bindings, inner_leading_bindings}) {
      for (const auto &[var, value] : bindings) {
        MergeLocalAccessSummary(&producer_body_summary,
                                LocalAccessCollector::Collect(
                                    Bind(var, value), buffer_data_to_buffer_));
      }
    }
    if (loop_body_condition.defined()) {
      MergeLocalAccessSummary(
          &producer_body_summary,
          LocalAccessCollector::Collect(Evaluate(loop_body_condition.value()),
                                        buffer_data_to_buffer_));
    }
    // All-scope summaries for the producer/consumer conflict gates.
    // producer_all_summary covers everything duplicated into or executed
    // by the producer branch (producer statements, peeled bindings, loop
    // guard) across every buffer scope, identified by data Var.
    std::vector<AllAccessSummary> consumer_all_summaries;
    consumer_all_summaries.reserve(consumer_compute_stmts.size());
    for (const auto &stmt : consumer_compute_stmts) {
      consumer_all_summaries.push_back(
          AllAccessCollector::Collect(stmt, buffer_data_to_buffer_));
    }
    AllAccessSummary producer_all_summary;
    AllAccessSummary peeled_guard_all_summary;
    for (const auto &bindings :
         {outer_leading_bindings, inner_leading_bindings}) {
      for (const auto &[var, value] : bindings) {
        MergeAllAccessSummary(&peeled_guard_all_summary,
                              AllAccessCollector::Collect(
                                  Bind(var, value), buffer_data_to_buffer_));
      }
    }
    if (loop_body_condition.defined()) {
      MergeAllAccessSummary(
          &peeled_guard_all_summary,
          AllAccessCollector::CollectExpr(loop_body_condition.value(),
                                          buffer_data_to_buffer_));
    }
    MergeAllAccessSummary(&producer_all_summary, peeled_guard_all_summary);
    // Destinations of asynchronous producer transfers (TMA, SIMT/cp.async,
    // prelude TMA). Reading one before its completion wait observes stale
    // or uninitialized shared memory; the back-pressure wait only guards
    // stage reuse, and explicit TMA lowering emits no completion wait in
    // the producer.
    VarSet async_producer_write_vars;
    for (const auto &plan : prelude_tma_plans) {
      if (Optional<Var> dst = ExtractProducerWriteBufferData(plan.stmt)) {
        async_producer_write_vars.insert(dst.value());
      }
    }
    {
      VarSet async_written_so_far = async_producer_write_vars;
      for (size_t i = 0; i < flat_stmts.size(); ++i) {
        if (!IsProducer(kinds[i])) {
          continue;
        }
        AllAccessSummary summary =
            AllAccessCollector::Collect(flat_stmts[i], buffer_data_to_buffer_);
        // A producer statement reading an earlier asynchronous
        // destination (e.g. the second TMA copy indexed by tile1[0, 0])
        // races the unfinished transfer.
        for (const auto &var : summary.read_vars) {
          if (async_written_so_far.count(var)) {
            return DeclineWSBlock(orig_realize, pipeline_loop);
          }
        }
        MergeAllAccessSummary(&producer_all_summary, summary);
        if (kinds[i] == TileStmtKind::kTmaProducer) {
          if (Optional<Var> dst =
                  ExtractProducerWriteBufferData(flat_stmts[i])) {
            async_producer_write_vars.insert(dst.value());
            async_written_so_far.insert(dst.value());
          }
        } else {
          // SIMT/cp.async producer destinations are likewise incomplete
          // until the forward barrier.
          async_producer_write_vars.insert(summary.write_vars.begin(),
                                           summary.write_vars.end());
          async_written_so_far.insert(summary.write_vars.begin(),
                                      summary.write_vars.end());
        }
      }
    }
    // Peeled bindings and the guard are evaluated in both branches before
    // any wait, so they must not read an asynchronous destination either.
    for (const auto &var : peeled_guard_all_summary.read_vars) {
      if (async_producer_write_vars.count(var)) {
        return DeclineWSBlock(orig_realize, pipeline_loop);
      }
    }
    // Void extern/packed calls in the loop body may touch state the
    // summaries cannot see; running them concurrently with the producer
    // (or duplicated into it) is not provably safe.
    if (producer_all_summary.has_unknown_side_effect) {
      return DeclineWSBlock(orig_realize, pipeline_loop);
    }
    for (const auto &summary : consumer_all_summaries) {
      if (summary.has_unknown_side_effect) {
        return DeclineWSBlock(orig_realize, pipeline_loop);
      }
    }
    // Kept/moved summaries from earlier producer groups: a fill kept in
    // the first segment is invisible to later segments' scans once
    // compute_cursor advances, yet a binding moved for a later group can
    // read the state it writes (the producer clone never observes the
    // fill). Retain them across groups and check every later selection.
    std::vector<LocalAccessSummary> earlier_kept_summaries;
    std::vector<AllAccessSummary> earlier_kept_all_summaries;
    std::vector<AllAccessSummary> earlier_moved_all_summaries;
    std::vector<bool> added_compute_stmts(consumer_compute_stmts.size(), false);
    // Producer group whose prefix each added statement was selected
    // into (-1 = not added); the final gate checks a selected
    // definition is emitted no later than its earliest producer use.
    std::vector<int> added_group(consumer_compute_stmts.size(), -1);
    // Suffix conflict gate, shared by both segment paths: suffix
    // statements (from wait_pos on, not already moved) run after this
    // group's wait but concurrently with the producer's later
    // iterations, so a suffix write against producer/moved reads or
    // writes is loop-carried state the producer never observes.
    // Reads of asynchronous destinations are the intended
    // producer->consumer channel (ordered by the forward wait), and
    // stage-versioned accesses are ordered by versioning plus the
    // back-pressure barrier, so those vars are exempt on the read
    // side; suffix writes to asynchronous destinations are likewise
    // stage reuse guarded by the back-pressure arrive. The
    // segment-stays-in-consumer path passes an empty moved summary:
    // nothing moves for this group, but suffix writes must still be
    // checked against the producer body and earlier moved summaries.
    // Vars whose producer writes the consumer may read without racing:
    // asynchronous destinations (the intended producer->consumer
    // channel, ordered by the forward barrier wait) and
    // stage-versioned storage (ordered by versioning plus the
    // back-pressure barrier). Shared by the suffix gate and the
    // segment/resident gates below so the exemption cannot drift
    // between them.
    auto producer_channel_exempt = [&](const AllAccessSummary &consumer) {
      VarSet exempt = async_producer_write_vars;
      exempt.insert(consumer.staged_vars.begin(), consumer.staged_vars.end());
      exempt.insert(producer_all_summary.staged_vars.begin(),
                    producer_all_summary.staged_vars.end());
      return exempt;
    };
    // Directional conflict check for a consumer segment that stays in
    // the consumer branch (resident statements, or a whole segment
    // that could not move) against the producer body. Consumer writes
    // against producer reads/writes are checked in full: a segment
    // writing shared state the producer reads, or writing an
    // asynchronous destination itself, still races. Only the
    // producer-write -> consumer-read direction is exempt for
    // channel vars: the segment sits before this group's wait, so a
    // read of an asynchronous destination there can only be an
    // earlier group's tile whose wait already ordered it (the wait
    // is inserted at the destination's first consumer read, so the
    // segment cannot contain the first read of this or a later
    // group's tile). Producer synchronous writes (prefix sync
    // copies, non-async SIMT writes) against segment reads still
    // conflict.
    auto consumer_segment_vs_producer_conflicts =
        [&](const AllAccessSummary &segment) {
          if (AllAccessWriteReadConflict(segment, producer_all_summary)) {
            return true;
          }
          for (const auto &var : segment.write_vars) {
            if (producer_all_summary.write_vars.count(var)) {
              return true;
            }
          }
          return AllAccessWriteReadConflict(producer_all_summary, segment,
                                            producer_channel_exempt(segment));
        };
    auto check_suffix_conflicts = [&](int wait_pos,
                                      const AllAccessSummary &moved_summary,
                                      bool *suffix_producer_conflicts,
                                      bool *suffix_moved_conflicts) {
      *suffix_producer_conflicts = false;
      *suffix_moved_conflicts = false;
      for (int ci = wait_pos;
           ci < static_cast<int>(consumer_compute_stmts.size()); ++ci) {
        if (moved_compute_stmts[ci]) {
          continue;
        }
        const AllAccessSummary &suffix = consumer_all_summaries[ci];
        VarSet exempt = producer_channel_exempt(suffix);
        if (AllAccessWriteReadConflict(suffix, producer_all_summary, exempt) ||
            AllAccessWriteReadConflict(producer_all_summary, suffix, exempt)) {
          *suffix_producer_conflicts = true;
        }
        for (const auto &var : suffix.write_vars) {
          if (!exempt.count(var) &&
              producer_all_summary.write_vars.count(var)) {
            *suffix_producer_conflicts = true;
          }
        }
        VarSet moved_exempt = exempt;
        moved_exempt.insert(moved_summary.staged_vars.begin(),
                            moved_summary.staged_vars.end());
        // Suffix writes vs moved reads/writes: loop-carried conflict.
        // Suffix reads of moved writes are the producer channel.
        if (AllAccessWriteReadConflict(suffix, moved_summary, moved_exempt)) {
          *suffix_moved_conflicts = true;
        }
        for (const auto &var : suffix.write_vars) {
          if (!moved_exempt.count(var) && moved_summary.write_vars.count(var)) {
            *suffix_moved_conflicts = true;
          }
        }
        for (const auto &earlier_moved : earlier_moved_all_summaries) {
          VarSet earlier_exempt = moved_exempt;
          earlier_exempt.insert(earlier_moved.staged_vars.begin(),
                                earlier_moved.staged_vars.end());
          if (AllAccessWriteReadConflict(suffix, earlier_moved,
                                         earlier_exempt)) {
            *suffix_moved_conflicts = true;
          }
          for (const auto &var : suffix.write_vars) {
            if (!earlier_exempt.count(var) &&
                earlier_moved.write_vars.count(var)) {
              *suffix_moved_conflicts = true;
            }
          }
        }
      }
    };
    int compute_cursor = 0;
    for (int ti = 0; ti < num_producer_groups; ++ti) {
      // Even when this group's wait is at or before the cursor (e.g. the
      // first consumer statement reads the tile, or a SIMT destination
      // read pulls the wait to 0), the suffix conflict gates below must
      // still run: a suffix increment of shared/global state read by a
      // peeled binding is loop-carried regardless of segment shape.
      int wait_pos = std::max(wait_insert_pos[ti], compute_cursor);
      // Does the producer body need a definition from this prefix segment?
      // If so, refusing prefix movement is not a valid fallback: warp
      // specialization would still run and the producer would read the
      // value unbound. Such loops must skip warp specialization entirely.
      bool producer_needs_prefix_def = false;
      {
        LocalLiveSet needed_live = producer_body_live;
        for (int ci = wait_pos - 1; ci >= compute_cursor; --ci) {
          const LocalAccessSummary &summary = consumer_compute_summaries[ci];
          if (needed_live.NeedsAnyDef(summary)) {
            producer_needs_prefix_def = true;
            needed_live.AddUses(summary);
          }
        }
      }
      bool all_movable = true;
      // Simple local/fragment stores in the prefix stay in the consumer
      // instead of blocking movement of the bindings behind them.
      std::vector<bool> keep_in_consumer(consumer_compute_stmts.size(), false);
      LocalLiveSet movable_probe_live = producer_body_live;
      for (int ci = compute_cursor; ci < wait_pos; ++ci) {
        const LocalAccessSummary &summary = consumer_compute_summaries[ci];
        if (consumer_compute_stmts[ci].as<BindNode>()) {
          if (!movable_probe_live.NeedsAnyDef(summary)) {
            all_movable = false;
            break;
          }
          movable_probe_live.AddUses(summary);
          continue;
        }
        if (IsProducerMovableLoopPrefixStmt(consumer_compute_stmts[ci],
                                            target_)) {
          movable_probe_live.AddUses(summary);
          continue;
        }
        if (IsSkippableLocalStoreStmt(consumer_compute_stmts[ci]) ||
            IsSkippableLocalFillStmt(consumer_compute_stmts[ci])) {
          keep_in_consumer[ci] = true;
          continue;
        }
        all_movable = false;
        break;
      }
      if (!all_movable && producer_needs_prefix_def) {
        return DeclineWSBlock(orig_realize, pipeline_loop);
      }
      if (all_movable) {
        std::vector<bool> add_to_producer(consumer_compute_stmts.size(), false);
        std::vector<bool> move_from_consumer(consumer_compute_stmts.size(),
                                             false);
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
          if (keep_in_consumer[ci]) {
            // Executed once, in the consumer; only its uses keep earlier
            // bindings alive on the consumer side.
            consumer_live.AddUses(summary);
            continue;
          }
          const bool is_bind =
              consumer_compute_stmts[ci].as<BindNode>() != nullptr;
          if (!is_bind) {
            add_to_producer[ci] = true;
            move_from_consumer[ci] = true;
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
            move_from_consumer[ci] = true;
          }
        }
        // Conflict gates, all-scope (local/fragment, shared and global
        // storage by data Var). Statements kept in the consumer segment
        // and consumer-resident bindings run concurrently with the
        // producer branch; suffix statements run after this group's wait
        // but concurrently with the producer's later iterations. A kept
        // store/fill writing state the producer (or a moved binding)
        // reads, a suffix store updating shared/global/local state the
        // producer reads, or a moved binding reading an unfinished
        // asynchronous destination all observe stale or racy values.
        // Refusing movement alone would leave the producer reading a
        // prefix definition unbound, so decline warp specialization for
        // the loop instead. Independent kept/suffix stores (e.g. a flag
        // or an accumulator clear whose address bindings only read
        // global inputs) do not conflict and still specialize.
        bool any_add_to_producer = false;
        AllAccessSummary moved_all_summary;
        AllAccessSummary resident_all_summary;
        for (int ci = compute_cursor; ci < wait_pos; ++ci) {
          any_add_to_producer |= add_to_producer[ci];
          if (add_to_producer[ci]) {
            MergeAllAccessSummary(&moved_all_summary,
                                  consumer_all_summaries[ci]);
          }
          if (!move_from_consumer[ci]) {
            MergeAllAccessSummary(&resident_all_summary,
                                  consumer_all_summaries[ci]);
          }
        }
        // Resident segment vs producer body: unsafe whether or not any
        // statement moves, since the branches run concurrently. The
        // directional check exempts only producer-write -> resident
        // reads of channel vars (an earlier group's tile read after
        // its wait); resident writes are checked in full.
        bool resident_producer_conflicts =
            consumer_segment_vs_producer_conflicts(resident_all_summary);
        // Moved statements must not read an asynchronous destination
        // whose transfer has not completed (e.g. `offset = tile1[0, 0]`
        // between two TMA copies, or a binding reading a cp.async
        // destination), nor conflict with resident or earlier-kept
        // statements.
        bool moved_conflicts = false;
        for (const auto &var : moved_all_summary.read_vars) {
          if (async_producer_write_vars.count(var)) {
            moved_conflicts = true;
          }
        }
        if (AllAccessConflicts(resident_all_summary, moved_all_summary)) {
          // A duplicated binding appears in both summaries; read/read
          // sharing of its inputs is not a conflict, and AllAccess-
          // Conflicts only fires on a write against a read/write.
          moved_conflicts = true;
        }
        for (size_t ei = 0; ei < earlier_kept_all_summaries.size(); ++ei) {
          if (AllAccessConflicts(earlier_kept_all_summaries[ei],
                                 moved_all_summary)) {
            moved_conflicts = true;
          }
          for (int cj = compute_cursor; cj < wait_pos; ++cj) {
            if (add_to_producer[cj] &&
                LocalAccessConflicts(earlier_kept_summaries[ei],
                                     consumer_compute_summaries[cj])) {
              moved_conflicts = true;
            }
          }
        }
        for (const auto &earlier_moved : earlier_moved_all_summaries) {
          if (AllAccessConflicts(resident_all_summary, earlier_moved)) {
            resident_producer_conflicts = true;
          }
        }
        bool suffix_producer_conflicts = false;
        bool suffix_moved_conflicts = false;
        check_suffix_conflicts(wait_pos, moved_all_summary,
                               &suffix_producer_conflicts,
                               &suffix_moved_conflicts);
        if (resident_producer_conflicts || suffix_producer_conflicts) {
          return DeclineWSBlock(orig_realize, pipeline_loop);
        }
        if ((moved_conflicts || suffix_moved_conflicts) &&
            (any_add_to_producer || producer_needs_prefix_def)) {
          return DeclineWSBlock(orig_realize, pipeline_loop);
        }
        if (!moved_conflicts && !suffix_moved_conflicts) {
          for (int ci = compute_cursor; ci < wait_pos; ++ci) {
            if (move_from_consumer[ci]) {
              moved_compute_stmts[ci] = true;
            }
            if (add_to_producer[ci]) {
              added_compute_stmts[ci] = true;
              added_group[ci] = ti;
              producer_loop_prefix_stmts[ti].push_back(
                  consumer_compute_stmts[ci]);
            }
            if (keep_in_consumer[ci]) {
              earlier_kept_summaries.push_back(consumer_compute_summaries[ci]);
              earlier_kept_all_summaries.push_back(consumer_all_summaries[ci]);
            }
          }
          if (any_add_to_producer) {
            earlier_moved_all_summaries.push_back(moved_all_summary);
          }
        }
      } else {
        // The segment stays in the consumer and runs concurrently with
        // the producer branch. If it writes storage the producer reads
        // or writes (e.g. a shared fill initializing an index the TMA
        // copy reads directly), or reads storage the producer writes
        // synchronously, warp specialization would race; the local
        // producer-needs-def check above cannot see shared/global
        // storage. Reading an earlier producer group's asynchronous
        // destination here (e.g. the first GEMM reading K_shared
        // between the K and V copies) is the intended channel: that
        // tile's forward wait precedes the segment and stage
        // versioning protects reuse, so the directional check exempts
        // it instead of declining the whole block.
        AllAccessSummary segment_all_summary;
        for (int ci = compute_cursor; ci < wait_pos; ++ci) {
          MergeAllAccessSummary(&segment_all_summary,
                                consumer_all_summaries[ci]);
        }
        if (consumer_segment_vs_producer_conflicts(segment_all_summary)) {
          return DeclineWSBlock(orig_realize, pipeline_loop);
        }
        for (const auto &earlier_moved : earlier_moved_all_summaries) {
          if (AllAccessConflicts(segment_all_summary, earlier_moved)) {
            return DeclineWSBlock(orig_realize, pipeline_loop);
          }
        }
        // The suffix gate runs on this path too (with an empty moved
        // summary): a suffix write to state the producer or an
        // earlier moved binding reads is loop-carried regardless of
        // whether this segment moved.
        bool suffix_producer_conflicts = false;
        bool suffix_moved_conflicts = false;
        check_suffix_conflicts(wait_pos, AllAccessSummary{},
                               &suffix_producer_conflicts,
                               &suffix_moved_conflicts);
        if (suffix_producer_conflicts || suffix_moved_conflicts) {
          return DeclineWSBlock(orig_realize, pipeline_loop);
        }
        // Record the resident segment as earlier-kept so a binding
        // moved for a later group is checked against the state this
        // segment writes (the producer clone never observes it).
        for (int ci = compute_cursor; ci < wait_pos; ++ci) {
          earlier_kept_summaries.push_back(consumer_compute_summaries[ci]);
          earlier_kept_all_summaries.push_back(consumer_all_summaries[ci]);
        }
      }
      compute_cursor = wait_pos;
    }

    {
      // Every definition the producer branch needs must actually have
      // been selected into a producer prefix (or be a peeled binding,
      // duplicated into both branches), and the selecting segment's
      // group must be no later than the using group: prefix[g] is
      // emitted immediately before group g's TMA copy, so a definition
      // selected into a later group's prefix (e.g. `page1` when the
      // first tile is dead, its wait is 0, and both page bindings land
      // in group 1's segment) would be read by group 0's copy before
      // it is defined. Tag each needed definition with its earliest
      // using group and walk the consumer statements backwards; a
      // selected definition's own uses inherit its group. Peeled
      // bindings and the guard are duplicated ahead of every prefix,
      // so definitions they need may be selected into any group
      // (matching the original order, where the segment followed
      // them); SIMT/cp.async producers are emitted with group 0.
      constexpr int kAnyGroup = std::numeric_limits<int>::max();
      std::unordered_map<Buffer, int, ObjectPtrHash, ObjectPtrEqual>
          needed_buffer_group;
      std::unordered_map<Var, int, ObjectPtrHash, ObjectPtrEqual>
          needed_var_group;
      auto record_uses = [&](const LocalAccessSummary &summary, int group) {
        for (const auto &buf : summary.read_buffers) {
          auto [it, inserted] = needed_buffer_group.emplace(buf, group);
          if (!inserted) {
            it->second = std::min(it->second, group);
          }
        }
        for (const auto &var : summary.read_vars) {
          auto [it, inserted] = needed_var_group.emplace(var, group);
          if (!inserted) {
            it->second = std::min(it->second, group);
          }
        }
      };
      {
        int tma_group = 0;
        for (size_t i = 0; i < flat_stmts.size(); ++i) {
          if (!IsProducer(kinds[i])) {
            continue;
          }
          int group = kinds[i] == TileStmtKind::kTmaProducer ? tma_group++ : 0;
          record_uses(LocalAccessCollector::Collect(flat_stmts[i],
                                                    buffer_data_to_buffer_),
                      group);
        }
        for (const auto &bindings :
             {outer_leading_bindings, inner_leading_bindings}) {
          for (const auto &[var, value] : bindings) {
            record_uses(LocalAccessCollector::Collect(Bind(var, value),
                                                      buffer_data_to_buffer_),
                        kAnyGroup);
          }
        }
        if (loop_body_condition.defined()) {
          record_uses(LocalAccessCollector::Collect(
                          Evaluate(loop_body_condition.value()),
                          buffer_data_to_buffer_),
                      kAnyGroup);
        }
      }
      for (int ci = static_cast<int>(consumer_compute_stmts.size()) - 1;
           ci >= 0; --ci) {
        const LocalAccessSummary &summary = consumer_compute_summaries[ci];
        int use_group = kAnyGroup;
        bool needed = false;
        for (const auto &buf : summary.write_buffers) {
          auto it = needed_buffer_group.find(buf);
          if (it != needed_buffer_group.end()) {
            needed = true;
            use_group = std::min(use_group, it->second);
          }
        }
        for (const auto &var : summary.def_vars) {
          auto it = needed_var_group.find(var);
          if (it != needed_var_group.end()) {
            needed = true;
            use_group = std::min(use_group, it->second);
          }
        }
        if (!needed) {
          continue;
        }
        if (!added_compute_stmts[ci] || added_group[ci] > use_group) {
          return DeclineWSBlock(orig_realize, pipeline_loop);
        }
        record_uses(summary, added_group[ci]);
      }
      // All-scope companion: a statement selected into a later
      // group's prefix that writes storage an earlier producer group
      // (or an earlier prefix) reads executes after that read in the
      // producer branch, so the read observes the previous
      // iteration's value (e.g. a sync copy writing a shared index
      // selected past the TMA copy indexed by it). No staged
      // exemption: the write is not ordered by versioning against a
      // same-iteration read in an earlier group.
      std::vector<AllAccessSummary> group_read_summaries(num_producer_groups);
      {
        int tma_group = 0;
        for (size_t i = 0; i < flat_stmts.size(); ++i) {
          if (!IsProducer(kinds[i])) {
            continue;
          }
          int group = kinds[i] == TileStmtKind::kTmaProducer ? tma_group++ : 0;
          if (group < num_producer_groups) {
            MergeAllAccessSummary(&group_read_summaries[group],
                                  AllAccessCollector::Collect(
                                      flat_stmts[i], buffer_data_to_buffer_));
          }
        }
        for (int ci = 0; ci < static_cast<int>(consumer_compute_stmts.size());
             ++ci) {
          if (added_compute_stmts[ci]) {
            MergeAllAccessSummary(&group_read_summaries[added_group[ci]],
                                  consumer_all_summaries[ci]);
          }
        }
      }
      for (int ci = 0; ci < static_cast<int>(consumer_compute_stmts.size());
           ++ci) {
        if (!added_compute_stmts[ci]) {
          continue;
        }
        for (int group = 0; group < added_group[ci]; ++group) {
          if (AllAccessWriteReadConflict(consumer_all_summaries[ci],
                                         group_read_summaries[group])) {
            return DeclineWSBlock(orig_realize, pipeline_loop);
          }
        }
      }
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
      // LowerTileOp will materialize these producer-side sync copies into
      // explicit SIMT global->shared loops. Keep the producer partition at the
      // original thread extent so the lowered thread mapping stays valid.
      producer_extent = consumer_extent;
    }

    // --- Compute arrive_counts (after producer_extent is finalized) ---
    bool has_async_producer = has_simt_producer || has_cp_async_producer;
    bool has_producer_prefix =
        !outer_leading_bindings.empty() || !inner_leading_bindings.empty();
    for (const auto &prefix : producer_loop_prefix_stmts)
      has_producer_prefix |= !prefix.empty();
    bool producer_is_single_warp = !has_async_producer &&
                                   !has_producer_prefix &&
                                   !loop_body_condition.defined();
    PrimExpr fwd_arrive_count = producer_is_single_warp
                                    ? IntImm(DataType::Int(32), 1)
                                    : producer_extent;
    Array<PrimExpr> arrive_counts;
    for (int i = 0; i < num_fwd; ++i) {
      arrive_counts.push_back(fwd_arrive_count);
    }
    for (int i = 0; i < num_bp; ++i) {
      arrive_counts.push_back(consumer_extent);
    }
    for (size_t i = 0; i < prelude_tma_plans.size(); ++i) {
      arrive_counts.push_back(IntImm(DataType::Int(32), 1));
    }

    std::vector<Array<Stmt>> prelude_waits_before_consumer(
        consumer_compute_stmts.size());
    PrimExpr prelude_wait_guard;
    if (needs_phase_counter) {
      prelude_wait_guard = EQ(consumer_phase_counter.value().Load(),
                              IntImm(DataType::Int(32), 0));
    } else {
      prelude_wait_guard = EQ(loop_var, tvm::cast(loop_var.dtype(), loop_min));
    }
    int prelude_barrier_base = num_fwd + num_bp;
    for (size_t i = 0; i < prelude_tma_plans.size(); ++i) {
      PrimExpr barrier_id = IntImm(DataType::Int(32), prelude_barrier_base + i);
      Stmt rewritten_prelude = RewritePreludeTmaProducerStmt(
          prelude_tma_plans[i].stmt, barrier_buf, barrier_id);
      common_prelude_rewrites_.emplace(prelude_tma_plans[i].stmt,
                                       rewritten_prelude);
      int wait_pos = prelude_tma_plans[i].wait_pos;
      ICHECK_GE(wait_pos, 0);
      ICHECK_LT(wait_pos, static_cast<int>(consumer_compute_stmts.size()));
      prelude_waits_before_consumer[wait_pos].push_back(IfThenElse(
          prelude_wait_guard, MakeParityWait(barrier_buf, barrier_id,
                                             IntImm(DataType::Int(32), 0))));
    }

    // --- Build producer body ---
    // Producer structure (mixed TMA + SIMT/cp.async):
    //   bp_wait → SIMT copies (all threads, async) → TMA copies (leader) →
    //   completion tracking.
    // SIMT copies are placed after bp_wait but before TMA so cp.async
    // and TMA can overlap.

    // First pass: collect SIMT/cp.async producer stmts separately.
    Array<Stmt> simt_producer_stmts;
    for (size_t i = 0; i < flat_stmts.size(); ++i) {
      if (kinds[i] == TileStmtKind::kSimtProducer) {
        // Annotate ForNodes with kParallelAsyncWithoutAsyncCommitWait so
        // InjectPTXAsyncCopy (called from LowerTileOp) does not insert
        // commit+wait — the WS pass will emit its own commit+barrier_noinc.
        simt_producer_stmts.push_back(
            SimtProducerAnnotator::Annotate(flat_stmts[i], target_));
      } else if (kinds[i] == TileStmtKind::kCpAsyncProducer ||
                 kinds[i] == TileStmtKind::kCpAsyncRaw) {
        simt_producer_stmts.push_back(flat_stmts[i]);
      }
    }

    // SIMT/cp.async producers are emitted right after the first
    // back-pressure wait, before the first TMA group's prefix. If they
    // use a definition from that prefix (e.g. `page = table[idx]` moved
    // past a kept consumer store, then `cp.async(..., aux[page, 0])`),
    // the prefix must be emitted first or the use precedes its
    // definition. A use of a later group's prefix cannot be hoisted
    // past that group's back-pressure wait, and a prefix that itself
    // depends on the SIMT statements cannot move before them; decline
    // warp specialization for those loops instead of emitting an
    // invalid producer body.
    bool emit_first_prefix_before_simt = false;
    if (!simt_producer_stmts.empty() && num_producer_groups > 0) {
      LocalAccessSummary simt_summary;
      for (const auto &stmt : simt_producer_stmts) {
        MergeLocalAccessSummary(
            &simt_summary,
            LocalAccessCollector::Collect(stmt, buffer_data_to_buffer_));
      }
      LocalLiveSet simt_live;
      simt_live.AddUses(simt_summary);
      auto prefix_summary = [&](int group) {
        LocalAccessSummary summary;
        for (const auto &stmt : producer_loop_prefix_stmts[group]) {
          MergeLocalAccessSummary(&summary, LocalAccessCollector::Collect(
                                                stmt, buffer_data_to_buffer_));
        }
        return summary;
      };
      for (int group = 1; group < num_producer_groups; ++group) {
        if (simt_live.NeedsAnyDef(prefix_summary(group))) {
          return DeclineWSBlock(orig_realize, pipeline_loop);
        }
      }
      // The SIMT/cp.async block and every producer prefix are emitted in
      // an order chosen by this pass, not necessarily the original one
      // (the first prefix may move ahead of the SIMT block, and the SIMT
      // block always precedes later groups' prefixes). Local-access
      // summaries cannot see shared memory, so a prefix updating a
      // shared index that a cp.async reads (or vice versa) would
      // silently change which row is copied. Decline when any prefix
      // conflicts with the SIMT block on shared storage, or carries a
      // storage sync that would move across it.
      {
        SharedAccessSummary simt_shared;
        for (const auto &stmt : simt_producer_stmts) {
          SharedAccessSummary summary =
              SharedAccessCollector::Collect(stmt, buffer_data_to_buffer_);
          simt_shared.read_vars.insert(summary.read_vars.begin(),
                                       summary.read_vars.end());
          simt_shared.write_vars.insert(summary.write_vars.begin(),
                                        summary.write_vars.end());
        }
        for (int group = 0; group < num_producer_groups; ++group) {
          SharedAccessSummary prefix_shared;
          for (const auto &stmt : producer_loop_prefix_stmts[group]) {
            SharedAccessSummary summary =
                SharedAccessCollector::Collect(stmt, buffer_data_to_buffer_);
            prefix_shared.read_vars.insert(summary.read_vars.begin(),
                                           summary.read_vars.end());
            prefix_shared.write_vars.insert(summary.write_vars.begin(),
                                            summary.write_vars.end());
            prefix_shared.has_sync |= summary.has_sync;
          }
          if (SharedAccessConflicts(prefix_shared, simt_shared)) {
            return DeclineWSBlock(orig_realize, pipeline_loop);
          }
          // Same check across every scope: a prefix writing global or
          // local storage the SIMT/cp.async block reads (or vice versa)
          // is reordered just as surely as a shared-memory write.
          AllAccessSummary prefix_all;
          for (const auto &stmt : producer_loop_prefix_stmts[group]) {
            MergeAllAccessSummary(
                &prefix_all,
                AllAccessCollector::Collect(stmt, buffer_data_to_buffer_));
          }
          AllAccessSummary simt_all;
          for (const auto &stmt : simt_producer_stmts) {
            MergeAllAccessSummary(&simt_all, AllAccessCollector::Collect(
                                                 stmt, buffer_data_to_buffer_));
          }
          if (AllAccessConflicts(prefix_all, simt_all)) {
            return DeclineWSBlock(orig_realize, pipeline_loop);
          }
        }
      }
      LocalAccessSummary first_prefix_summary = prefix_summary(0);
      if (simt_live.NeedsAnyDef(first_prefix_summary)) {
        LocalLiveSet prefix_live;
        prefix_live.AddUses(first_prefix_summary);
        if (prefix_live.NeedsAnyDef(simt_summary) ||
            LocalAccessConflicts(first_prefix_summary, simt_summary)) {
          return DeclineWSBlock(orig_realize, pipeline_loop);
        }
        emit_first_prefix_before_simt = true;
      }
    }

    // Second pass: build the producer body with correct ordering.
    Array<Stmt> producer_stmts;
    int tma_idx = 0;
    int last_tma_idx = num_producer_groups - 1;
    bool simt_stmts_emitted = false;
    for (size_t i = 0; i < flat_stmts.size(); ++i) {
      if (kinds[i] == TileStmtKind::kTmaProducer) {
        int barrier_group = can_merge_tma_barriers ? 0 : tma_idx;
        int fwd_base = barrier_group * num_stages;
        int bp_base = num_fwd + barrier_group * num_stages;
        PrimExpr fwd_id = IntImm(DataType::Int(32), fwd_base) + p_stage_expr;
        PrimExpr bp_id = IntImm(DataType::Int(32), bp_base) + p_stage_expr;

        // Back-pressure wait (only once when barriers are merged)
        if (!can_merge_tma_barriers || tma_idx == 0) {
          producer_stmts.push_back(MakeParityWait(
              barrier_buf, bp_id,
              bitwise_xor(p_parity_expr, IntImm(DataType::Int(32), 1))));
        }

        // After the first bp_wait, emit all SIMT/cp.async producers
        // followed immediately by commit_group so the hardware can start
        // the async transfers as early as possible, overlapping with TMA.
        if (!simt_stmts_emitted && !simt_producer_stmts.empty()) {
          if (emit_first_prefix_before_simt) {
            for (const auto &stmt : producer_loop_prefix_stmts[0]) {
              producer_stmts.push_back(stmt);
            }
          }
          for (const auto &s : simt_producer_stmts) {
            producer_stmts.push_back(s);
          }
          // Commit cp.async group right after issuing — the earlier the
          // commit, the more overlap with subsequent TMA loads.
          if (has_simt_producer || has_cp_async_producer) {
            producer_stmts.push_back(Evaluate(
                Call(DataType::Handle(), builtin::ptx_commit_group(), {})));
          }
          simt_stmts_emitted = true;
        }

        if (!(tma_idx == 0 && emit_first_prefix_before_simt)) {
          for (const auto &stmt : producer_loop_prefix_stmts[tma_idx]) {
            producer_stmts.push_back(stmt);
          }
        }
        // Convert copy → tma_copy with barrier, or annotate non-copy
        // TMA tile-ops (e.g. im2col) with barrier reference.
        const auto *eval = flat_stmts[i].as<EvaluateNode>();
        ICHECK(eval);
        Call tile_call = Downcast<Call>(eval->value);
        auto tile_op = ParseOperator(tile_call);
        PrimExpr tma_call;
        // For pure TMA, tell LowerTileOp to emit arrive inside the same
        // tl_shuffle_elect block (via emit_arrive annotation), producing
        // arrive_and_expect_tx instead of separate expect_tx + arrive.
        // When merged barriers, only the last TMA copy should arrive.
        bool emit_arrive_on_this =
            producer_is_single_warp &&
            (!can_merge_tma_barriers || tma_idx == last_tma_idx);

        if (tile_op.defined() && tile_op.as<CopyNode>()) {
          tma_call = RewriteCopyToTmaCopy(tile_call, barrier_buf, fwd_id);
        } else {
          // Non-copy TMA producer (e.g. Im2ColOp): annotate with
          // barrier so Lower() uses the WS barrier instead of its own.
          tma_call = AnnotateTileOpBarrier(tile_call, barrier_buf, fwd_id);
        }
        if (emit_arrive_on_this) {
          auto call = Downcast<Call>(tma_call);
          auto annos = call->annotations;
          annos.Set("emit_arrive", IntImm(DataType::Int(32), 1));
          tma_call = Call(call->dtype, call->op, call->args, annos, call->span);
        }
        producer_stmts.push_back(Evaluate(tma_call));
        ++tma_idx;
      }
      // SIMT/cp.async producers are handled above (after first bp_wait).
      // Consumer/Other statements are skipped in producer.
    }
    // Fallback: if there were no TMA producers to anchor the bp_wait,
    // emit SIMT stmts now (shouldn't happen in the mixed path).
    if (!simt_stmts_emitted && !simt_producer_stmts.empty()) {
      for (const auto &s : simt_producer_stmts) {
        producer_stmts.push_back(s);
      }
    }
    // Async-only producers already contribute one completion per thread.
    // With a prefix, also publish any synchronous writes by a regular release.
    if (!producer_is_single_warp) {
      for (int fwd_base = 0; fwd_base < num_fwd; fwd_base += num_stages) {
        PrimExpr fwd_id = IntImm(DataType::Int(32), fwd_base) + p_stage_expr;
        if (!has_async_producer) {
          // No async copy: each thread publishes its writes and arrives.
          producer_stmts.push_back(MakeArriveBarrier(barrier_buf, fwd_id));
        } else if (!has_producer_prefix) {
          // Async copy only: completion consumes the thread's arrival credit.
          producer_stmts.push_back(Evaluate(
              Call(DataType::Handle(), tl::ptx_cp_async_barrier_noinc(),
                   {MakeBarrierRef(barrier_buf, fwd_id)})));
        } else {
          // Async copy with prefix: reserve completion, then publish writes.
          producer_stmts.push_back(
              Evaluate(Call(DataType::Handle(), builtin::ptx_cp_async_barrier(),
                            {MakeBarrierRef(barrier_buf, fwd_id)})));
          producer_stmts.push_back(MakeArriveBarrier(barrier_buf, fwd_id));
        }
      }
    }
    // Phase counter increment at end of producer guarded iteration
    if (needs_phase_counter) {
      producer_stmts.push_back(producer_phase_counter.value().Increment());
    }

    // --- Build consumer body ---
    // When barriers are merged, iterate over a single effective group.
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
          PrimExpr fwd_id = IntImm(DataType::Int(32), fwd_base) + c_stage_expr;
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
          PrimExpr bp_id = IntImm(DataType::Int(32), bp_base) + c_stage_expr;
          consumer_stmts.push_back(MakeArriveBarrier(barrier_buf, bp_id));
          arrive_emitted[g] = true;
        }
      }
    }
    if (consumer_compute_stmts.empty()) {
      for (int g = 0; g < consumer_barrier_groups; ++g) {
        int fwd_base = g * num_stages;
        PrimExpr fwd_id = IntImm(DataType::Int(32), fwd_base) + c_stage_expr;
        consumer_stmts.push_back(
            MakeParityWait(barrier_buf, fwd_id, c_parity_expr));
      }
    }
    for (int g = 0; g < consumer_barrier_groups; ++g) {
      if (!arrive_emitted[g] &&
          arrive_insert_pos[g] ==
              static_cast<int>(consumer_compute_stmts.size())) {
        int bp_base = num_fwd + g * num_stages;
        PrimExpr bp_id = IntImm(DataType::Int(32), bp_base) + c_stage_expr;
        consumer_stmts.push_back(MakeArriveBarrier(barrier_buf, bp_id));
      }
    }
    // Phase counter increment at end of consumer guarded iteration
    if (needs_phase_counter) {
      consumer_stmts.push_back(consumer_phase_counter.value().Increment());
    }

    // --- Prepend leading bindings and optional condition ---
    auto prepend_bindings =
        [&](Stmt body,
            const std::vector<std::pair<Var, PrimExpr>> &bindings) -> Stmt {
      for (auto it = bindings.rbegin(); it != bindings.rend(); ++it) {
        body = SeqStmt({tirx::Bind(it->first, it->second), body});
      }
      return body;
    };

    Stmt producer_body =
        prepend_bindings(SeqStmt(producer_stmts), inner_leading_bindings);
    Stmt consumer_body =
        prepend_bindings(SeqStmt(consumer_stmts), inner_leading_bindings);

    // Wrap in original condition if the loop body was guarded.
    if (loop_body_condition.defined()) {
      producer_body = IfThenElse(loop_body_condition.value(), producer_body);
      consumer_body = IfThenElse(loop_body_condition.value(), consumer_body);
    }

    producer_body = prepend_bindings(producer_body, outer_leading_bindings);
    consumer_body = prepend_bindings(consumer_body, outer_leading_bindings);

    // Rewrite only the shared-buffer version indices marked by MVB. User
    // expressions that happen to depend on the loop variable must retain their
    // original semantics.
    Optional<PrimExpr> producer_stage_replacement;
    Optional<PrimExpr> consumer_stage_replacement;
    if (needs_phase_counter) {
      producer_stage_replacement =
          producer_phase_counter.value().StageExpr(num_stages);
      consumer_stage_replacement =
          consumer_phase_counter.value().StageExpr(num_stages);
    }
    producer_body = MVBStageIndexReplacer::Replace(
        producer_body, std::move(producer_stage_replacement));
    consumer_body = MVBStageIndexReplacer::Replace(
        consumer_body, std::move(consumer_stage_replacement));
    producer_body =
        TileOpMbarPhaseAnnotator::Annotate(producer_body, p_parity_expr);
    consumer_body =
        TileOpMbarPhaseAnnotator::Annotate(consumer_body, c_parity_expr);

    // --- Build loops (strip pipeline annotations) ---
    // WS handles pipeline overlap via barriers, so strip all pipeline-
    // related annotations to prevent PipelinePlanning / InjectSoftware-
    // Pipeline from re-pipelining the already WS-transformed loops.
    Map<String, Any> loop_annos;
    for (const auto &[key, value] : pipeline_loop->annotations) {
      if (key != "num_stages" && key != "tl_pipeline_order" &&
          key != "tl_pipeline_stage" && key != "software_pipeline_order" &&
          key != "software_pipeline_stage" &&
          key != "tl_pipelined_num_stages") {
        loop_annos.Set(key, value);
      }
    }

    For producer_loop(loop_var, loop_min, loop_extent, ForKind::kSerial,
                      producer_body, Optional<IterVar>(), loop_annos);
    For consumer_loop(loop_var, loop_min, loop_extent, ForKind::kSerial,
                      consumer_body, Optional<IterVar>(), loop_annos);

    // Wrap loops with phase counter allocation when needed.
    Stmt final_producer_loop = producer_loop;
    Stmt final_consumer_loop = consumer_loop;
    if (needs_phase_counter && !pipeline_under_outer_for) {
      // Local scope: alloc + init live right around the pipeline loop.
      final_producer_loop =
          producer_phase_counter.value().WrapLoopWithAlloc(producer_loop);
      final_consumer_loop =
          consumer_phase_counter.value().WrapLoopWithAlloc(consumer_loop);
    }

    // --- Rewrite threadIdx.x for WS partitions ---
    // Producer owns the low partition and already sees [0, producer_extent).
    Stmt rewritten_producer = final_producer_loop;
    if (producer_is_single_warp) {
      rewritten_producer = IfThenElse(
          LT(thread_iv_->var, make_const(thread_iv_->var.dtype(), 32)),
          rewritten_producer);
    }
    // Consumer owns the high partition and is remapped back to
    // [0, consumer_extent) for existing tile-op layout assumptions.
    Stmt rewritten_consumer = PCThreadIdxRewriter::Rewrite(
        final_consumer_loop, thread_iv_->var, thread_iv_->var - producer_extent,
        consumer_extent, false);

    producer_access_vars_ = producer_all_summary.read_vars;
    producer_access_vars_.insert(producer_all_summary.write_vars.begin(),
                                 producer_all_summary.write_vars.end());
    shared_prelude_live_seed_ = {};
    producer_prelude_live_seed_ = {};
    consumer_prelude_live_seed_ = {};
    shared_prelude_buffers_ = {};
    producer_prelude_live_seed_.AddUses(LocalAccessCollector::Collect(
        rewritten_producer, buffer_data_to_buffer_));
    consumer_prelude_live_seed_.AddUses(LocalAccessCollector::Collect(
        rewritten_consumer, buffer_data_to_buffer_));

    // Move pre-loop branch-private initialization next to the branch that
    // consumes it. Classification is based on downstream producer/consumer
    // uses of the values defined by each prelude statement.
    extracted_producer_init_ = {};
    extracted_consumer_init_ = {};
    guarded_producer_prelude_ = {};

    Array<IntImm> ws_partition = {Downcast<IntImm>(producer_extent),
                                  Downcast<IntImm>(consumer_extent)};

    // First pass: find and extract consumer-only pre-loop statements
    // by doing a dry replacement that populates extracted_consumer_init_.
    Stmt dummy_producer = rewritten_producer;
    const Stmt &dummy_consumer = rewritten_consumer;
    Stmt dummy_ws = IfThenElse(LT(thread_iv_->var, producer_extent),
                               dummy_producer, dummy_consumer);
    dummy_ws =
        AttrStmt(ws_partition, attr::kWarpSpecializationScope, 0, dummy_ws);
    Optional<Stmt> replaced =
        ReplacePipelineLoopInStmt(orig_block->body, pipeline_loop, dummy_ws,
                                  producer_extent, consumer_extent);
    ICHECK(replaced.defined())
        << "ProducerConsumerWS: failed to replace pipeline loop";
    if (prelude_decline_needed_) {
      return DeclineWSBlock(orig_realize, pipeline_loop);
    }
    Stmt replaced_stmt = replaced.value();

    // Producer and consumer partitions cannot safely share the same block-level
    // local/fragment buffers after tiled WS is introduced before
    // LayoutInference: a single fragment layout cannot represent both thread
    // ranges. Clone every branch-private buffer touched by the producer so
    // LayoutInference can infer an independent producer-side thread range.
    BufferRemap producer_buffer_remap;
    Array<Buffer> producer_private_buffers;
    {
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
      auto maybe_clone = [&](const Buffer &buffer) {
        // Clone branch-private buffers allocated anywhere in the block
        // body, including nested blocks: canonicalization already maps
        // nested allocations (and their views) to the allocated handle,
        // so refusing to clone them would leave producer and consumer
        // sharing one local/fragment buffer across partitions. The
        // clone is added to the outer block's allocations below.
        auto alloc_it = buffer_data_to_buffer_.find(buffer->data);
        if (!buffer.defined() ||
            !(IsFragmentBuffer(buffer) || IsLocalBuffer(buffer)) ||
            alloc_it == buffer_data_to_buffer_.end() ||
            !alloc_it->second.same_as(buffer) ||
            shared_prelude_buffers_.count(buffer) ||
            producer_buffer_remap.count(buffer)) {
          return;
        }
        Buffer cloned = CloneBranchPrivateBuffer(buffer, "_producer_ws");
        producer_buffer_remap.emplace(buffer, cloned);
        producer_private_buffers.push_back(cloned);
      };
      for (const auto &buffer : producer_access.read_buffers) {
        maybe_clone(buffer);
      }
      for (const auto &buffer : producer_access.write_buffers) {
        maybe_clone(buffer);
      }
      // T.view aliases of a cloned buffer have a different handle but
      // share its data Var; remapping only the allocated handle would
      // leave producer reads through the view pointing at the original
      // (consumer) storage while the producer initializer writes the
      // clone. Map every alias handle in the producer branch to a view
      // of the clone with the alias's shape/strides/scope.
      if (!producer_buffer_remap.empty()) {
        std::unordered_map<Var, Buffer, ObjectPtrHash, ObjectPtrEqual>
            clone_by_data;
        for (const auto &[orig, cloned] : producer_buffer_remap) {
          clone_by_data.emplace(orig->data, cloned);
        }
        auto collect_aliases = [&](const Stmt &stmt) {
          // Every buffer handle the producer branch touches, across all
          // tile ops (reduce/scan/transpose/atomics included, via
          // GetAccessRegions) and access_ptr forms.
          AllAccessSummary access =
              AllAccessCollector::Collect(stmt, buffer_data_to_buffer_);
          BufferSet handles = access.read_buffers;
          handles.insert(access.write_buffers.begin(),
                         access.write_buffers.end());
          for (const Buffer &alias : handles) {
            if (producer_buffer_remap.count(alias)) {
              continue;
            }
            auto it = clone_by_data.find(alias->data);
            if (it == clone_by_data.end()) {
              continue;
            }
            const Buffer &cloned = it->second;
            producer_buffer_remap.emplace(
                alias,
                Buffer(cloned->data, alias->dtype, alias->shape, alias->strides,
                       alias->elem_offset, alias->name, alias->data_alignment,
                       alias->offset_factor, alias->buffer_type));
          }
        };
        collect_aliases(rewritten_producer);
        for (const auto &stmt : extracted_producer_init_) {
          collect_aliases(stmt);
        }
        for (const auto &guard : guarded_producer_prelude_) {
          collect_aliases(guard->then_case);
        }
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
      extracted_producer_init_ = remapped_producer_init;
    }

    // Placeholder statements of the first-pass result and their final form.
    StmtRewriteMap final_stmts;
    if (!producer_buffer_remap.empty()) {
      for (const auto &guard : guarded_producer_prelude_) {
        final_stmts.emplace(
            guard,
            IfThenElse(guard->condition,
                       RemapBuffers(guard->then_case, producer_buffer_remap)));
      }
    }

    // If branch-local prelude init/copy was extracted, rebuild with it inside
    // the corresponding WS branch so each branch initializes its own local
    // state before entering the pipelined loop. The same rebuild is needed
    // when only the producer's buffers were cloned: the placeholder still
    // holds the pre-remap loop, which would read the original buffers while
    // the guarded prelude writes the clones.
    if (!producer_buffer_remap.empty() || !extracted_producer_init_.empty() ||
        !extracted_consumer_init_.empty()) {
      Stmt enriched_producer = rewritten_producer;
      if (!extracted_producer_init_.empty()) {
        Array<Stmt> producer_parts;
        for (const auto &s : extracted_producer_init_) {
          producer_parts.push_back(s);
        }
        producer_parts.push_back(rewritten_producer);
        enriched_producer = producer_parts.size() == 1
                                ? producer_parts[0]
                                : SeqStmt(producer_parts);
      }
      Array<Stmt> consumer_parts;
      for (const auto &s : extracted_consumer_init_) {
        consumer_parts.push_back(PCThreadIdxRewriter::Rewrite(
            s, thread_iv_->var, thread_iv_->var - producer_extent,
            consumer_extent, false));
      }
      consumer_parts.push_back(rewritten_consumer);
      Stmt enriched_consumer = consumer_parts.size() == 1
                                   ? consumer_parts[0]
                                   : SeqStmt(consumer_parts);
      Stmt scoped_producer = enriched_producer;
      const Stmt &scoped_consumer = enriched_consumer;
      Stmt ws_body = IfThenElse(LT(thread_iv_->var, producer_extent),
                                scoped_producer, scoped_consumer);
      ws_body =
          AttrStmt(ws_partition, attr::kWarpSpecializationScope, 0, ws_body);
      final_stmts.emplace(dummy_ws, ws_body);
    }
    // Second pass: substitute the placeholders in the first-pass result.
    // Each of them appears exactly once there.
    if (!final_stmts.empty()) {
      class SubstPlaceholders : public StmtExprMutator {
      public:
        explicit SubstPlaceholders(const StmtRewriteMap &final_stmts)
            : final_stmts_(final_stmts) {}
        Stmt VisitStmt(const Stmt &stmt) final {
          if (auto it = final_stmts_.find(stmt); it != final_stmts_.end()) {
            return it->second;
          }
          return StmtExprMutator::VisitStmt(stmt);
        }
        const StmtRewriteMap &final_stmts_;
      };
      replaced_stmt = SubstPlaceholders(final_stmts)(replaced_stmt);
    }
    Stmt new_block_body = SinkGuardedConsumerPostlude::Rewrite(
        replaced_stmt, thread_iv_->var, producer_extent);

    if (needs_phase_counter && pipeline_under_outer_for) {
      Array<Stmt> block_prelude;
      block_prelude.push_back(producer_phase_counter.value().InitStmt());
      block_prelude.push_back(consumer_phase_counter.value().InitStmt());
      block_prelude.push_back(new_block_body);
      new_block_body = SeqStmt(block_prelude);
    }

    // --- Update block ---
    SBlock new_block = orig_block;
    auto *block_ptr = new_block.CopyOnWrite();
    block_ptr->body = new_block_body;
    for (const auto &buffer : producer_private_buffers) {
      block_ptr->alloc_buffers.push_back(buffer);
    }

    // Add barrier buffer to alloc_buffers.
    block_ptr->alloc_buffers.push_back(barrier_buf);
    if (needs_phase_counter && pipeline_under_outer_for) {
      block_ptr->alloc_buffers.push_back(producer_phase_counter.value().buf);
      block_ptr->alloc_buffers.push_back(consumer_phase_counter.value().buf);
    }

    // Add barrier_init annotation.
    Map<Var, Array<PrimExpr>> barrier_init_map;
    barrier_init_map.Set(barrier_buf->data, arrive_counts);
    auto ann = block_ptr->annotations;
    if (ann.count("barrier_init")) {
      auto existing =
          Downcast<Map<Var, Array<PrimExpr>>>(ann.Get("barrier_init").value());
      for (auto [k, v] : existing) {
        barrier_init_map.Set(k, v);
      }
    }
    ann.Set("barrier_init", barrier_init_map);
    block_ptr->annotations = std::move(ann);

    // Update thread extent at the tiled WS level so LayoutInference sees
    // the producer branch as live and can analyze explicit TMA copies.
    num_threads_ = consumer_extent + producer_extent;
    ws_transformed_ = true;

    // Rebuild SBlockRealize.
    SBlockRealize new_realize = GetRef<SBlockRealize>(orig_realize);
    new_realize.CopyOnWrite()->block = new_block;
    return new_realize;
  }

  class PipelineLoopFinder : public StmtVisitor {
  public:
    struct Result {
      Optional<For> pipeline_loop;
      bool under_outer_for = false;
    };

    static Result Find(const Stmt &stmt) {
      PipelineLoopFinder finder;
      finder(stmt);
      return {finder.pipeline_loop_, finder.under_outer_for_};
    }

  private:
    void VisitStmt(const Stmt &stmt) final {
      if (pipeline_loop_.defined()) {
        return;
      }
      StmtVisitor::VisitStmt(stmt);
    }

    void VisitStmt_(const ForNode *op) final {
      if (op->annotations.Get("num_stages")) {
        pipeline_loop_ = ffi::GetRef<For>(op);
        return;
      }
      bool prev_under_outer = under_outer_for_;
      under_outer_for_ = true;
      StmtVisitor::VisitStmt_(op);
      if (!pipeline_loop_.defined()) {
        under_outer_for_ = prev_under_outer;
      }
    }

    Optional<For> pipeline_loop_;
    bool under_outer_for_ = false;
  };

  Optional<For> FindPipelineLoop(const Stmt &stmt) {
    return PipelineLoopFinder::Find(stmt).pipeline_loop;
  }

  PipelineLoopFinder::Result FindPipelineLoopWithNesting(const Stmt &stmt) {
    return PipelineLoopFinder::Find(stmt);
  }

  class SinkGuardedConsumerPostlude : public StmtExprMutator {
  public:
    static Stmt Rewrite(const Stmt &stmt, Var thread_var,
                        PrimExpr producer_extent) {
      SinkGuardedConsumerPostlude sinker(std::move(thread_var),
                                         std::move(producer_extent));
      return sinker.VisitStmt(stmt);
    }

  private:
    SinkGuardedConsumerPostlude(Var thread_var, PrimExpr producer_extent)
        : thread_var_(std::move(thread_var)),
          producer_extent_(std::move(producer_extent)) {}

    static bool SameExpr(const PrimExpr &lhs, const PrimExpr &rhs) {
      return ExprDeepEqual()(lhs, rhs);
    }

    bool IsWSBranchStmt(const Stmt &stmt, IfThenElse *branch) const {
      const auto *if_node = stmt.as<IfThenElseNode>();
      if (!if_node || !if_node->else_case.defined()) {
        return false;
      }
      const auto *lt = if_node->condition.as<LTNode>();
      if (!lt) {
        return false;
      }
      const auto *lhs = lt->a.as<VarNode>();
      if (!lhs || !ffi::GetRef<Var>(lhs).same_as(thread_var_)) {
        return false;
      }
      if (!SameExpr(lt->b, producer_extent_)) {
        return false;
      }
      *branch = GetRef<IfThenElse>(if_node);
      return true;
    }

    bool IsWSBranch(const Stmt &stmt, Stmt *container,
                    IfThenElse *branch) const {
      if (IsWSBranchStmt(stmt, branch)) {
        *container = stmt;
        return true;
      }
      const auto *attr_node = stmt.as<AttrStmtNode>();
      if (!attr_node || attr_node->attr_key != attr::kWarpSpecializationScope) {
        return false;
      }
      if (!IsWSBranchStmt(attr_node->body, branch)) {
        return false;
      }
      *container = stmt;
      return true;
    }

    bool IsGuardedConsumerStmt(const Stmt &stmt, Stmt *body) const {
      const auto *if_node = stmt.as<IfThenElseNode>();
      if (!if_node || if_node->else_case.defined()) {
        return false;
      }
      const auto *ge = if_node->condition.as<GENode>();
      if (!ge) {
        return false;
      }
      const auto *lhs = ge->a.as<VarNode>();
      if (!lhs || !ffi::GetRef<Var>(lhs).same_as(thread_var_)) {
        return false;
      }
      if (!SameExpr(ge->b, producer_extent_)) {
        return false;
      }
      *body = if_node->then_case;
      return true;
    }

    static Stmt AppendToStmt(const Stmt &stmt, const Array<Stmt> &suffix) {
      if (suffix.empty()) {
        return stmt;
      }
      Array<Stmt> seq;
      if (const auto *seq_stmt = stmt.as<SeqStmtNode>()) {
        for (const auto &s : seq_stmt->seq) {
          seq.push_back(s);
        }
      } else {
        seq.push_back(stmt);
      }
      for (const auto &s : suffix) {
        seq.push_back(s);
      }
      return seq.size() == 1 ? seq[0] : SeqStmt(seq);
    }

    Stmt UpdateWSBranchContainer(const Stmt &container,
                                 const IfThenElse &branch,
                                 const Array<Stmt> &consumer_postlude) const {
      auto *branch_ptr = const_cast<IfThenElse &>(branch).CopyOnWrite();
      ICHECK(branch_ptr->else_case.defined());
      branch_ptr->else_case =
          AppendToStmt(branch_ptr->else_case.value(), consumer_postlude);
      if (container.same_as(branch)) {
        return branch;
      }
      AttrStmt attr = Downcast<AttrStmt>(container);
      attr.CopyOnWrite()->body = branch;
      return attr;
    }

    Stmt VisitStmt_(const SeqStmtNode *op) final {
      Array<Stmt> visited;
      for (const auto &stmt : op->seq) {
        visited.push_back(VisitStmt(stmt));
      }

      Array<Stmt> rebuilt;
      for (int i = 0; i < static_cast<int>(visited.size()); ++i) {
        Stmt ws_container;
        IfThenElse ws_branch;
        if (!IsWSBranch(visited[i], &ws_container, &ws_branch)) {
          rebuilt.push_back(visited[i]);
          continue;
        }

        Array<Stmt> consumer_postlude;
        int j = i + 1;
        for (; j < static_cast<int>(visited.size()); ++j) {
          Stmt body;
          if (!IsGuardedConsumerStmt(visited[j], &body)) {
            break;
          }
          consumer_postlude.push_back(body);
        }
        if (consumer_postlude.empty()) {
          rebuilt.push_back(visited[i]);
          continue;
        }

        rebuilt.push_back(UpdateWSBranchContainer(ws_container, ws_branch,
                                                  consumer_postlude));
        i = j - 1;
      }

      return rebuilt.size() == 1 ? rebuilt[0] : SeqStmt(rebuilt);
    }

    Var thread_var_;
    PrimExpr producer_extent_;
  };

  class PipelineLoopContainmentChecker
      : public StmtFunctor<bool(const Stmt &)> {
  public:
    using Base = StmtFunctor<bool(const Stmt &)>;

    static bool Contains(const Stmt &stmt, const For &pipeline_loop) {
      PipelineLoopContainmentChecker checker(pipeline_loop);
      return checker(stmt);
    }

    explicit PipelineLoopContainmentChecker(For pipeline_loop)
        : pipeline_loop_(std::move(pipeline_loop)) {}

    bool VisitStmt(const Stmt &stmt) final {
      if (stmt.same_as(pipeline_loop_)) {
        return true;
      }
      return Base::VisitStmt(stmt);
    }

    bool VisitStmt_(const SeqStmtNode *op) final {
      for (const Stmt &stmt : op->seq) {
        if (VisitStmt(stmt)) {
          return true;
        }
      }
      return false;
    }

    bool VisitStmt_(const SBlockRealizeNode *op) final {
      return VisitStmt(op->block->body);
    }

    bool VisitStmt_(const SBlockNode *op) final { return VisitStmt(op->body); }

    bool VisitStmt_(const AttrStmtNode *op) final {
      return VisitStmt(op->body);
    }

    bool VisitStmt_(const IfThenElseNode *op) final {
      if (VisitStmt(op->then_case)) {
        return true;
      }
      return op->else_case.defined() && VisitStmt(op->else_case.value());
    }

    bool VisitStmt_(const ForNode *op) final { return VisitStmt(op->body); }

    bool VisitStmtDefault_(const Object *) final { return false; }

  private:
    For pipeline_loop_;
  };

  class PipelineLoopInStmtReplacer
      : public StmtFunctor<Optional<Stmt>(const Stmt &)> {
  public:
    using Base = StmtFunctor<Optional<Stmt>(const Stmt &)>;

    PipelineLoopInStmtReplacer(ProducerConsumerWSRewriter *rewriter,
                               For pipeline_loop, Stmt ws_body,
                               PrimExpr producer_extent,
                               PrimExpr consumer_extent)
        : rewriter_(rewriter), pipeline_loop_(std::move(pipeline_loop)),
          ws_body_(std::move(ws_body)),
          producer_extent_(std::move(producer_extent)),
          consumer_extent_(std::move(consumer_extent)) {}

    Optional<Stmt> VisitStmt(const Stmt &stmt) final {
      if (stmt.same_as(pipeline_loop_)) {
        return ws_body_;
      }
      return Base::VisitStmt(stmt);
    }

    Optional<Stmt> VisitStmt_(const SeqStmtNode *op) final {
      Array<Stmt> new_seq;
      int loop_idx = -1;
      for (int i = 0; i < static_cast<int>(op->seq.size()); ++i) {
        if (PipelineLoopContainmentChecker::Contains(op->seq[i],
                                                     pipeline_loop_)) {
          loop_idx = i;
          break;
        }
      }
      if (loop_idx < 0) {
        return Optional<Stmt>();
      }

      Optional<Stmt> rewritten_loop = VisitStmt(op->seq[loop_idx]);
      ICHECK(rewritten_loop.defined())
          << "ProducerConsumerWS: failed to replace pipeline loop child";
      bool across_control_flow = crossed_control_flow_;

      // Rewrite the child containing the pipeline loop before classifying this
      // level's prelude.  The recursive rewrite propagates liveness from
      // nested post-loop consumers, which outer prelude BindNodes need in
      // order to stay shared when they feed both pre-loop shared work and the
      // producer/consumer branches.
      PropagatePreludeLiveness(op, loop_idx, across_control_flow);
      AppendClassifiedPrelude(op, loop_idx, across_control_flow, &new_seq);

      new_seq.push_back(rewritten_loop.value());

      for (int i = loop_idx + 1; i < static_cast<int>(op->seq.size()); ++i) {
        new_seq.push_back(GuardConsumerOnly(op->seq[i]));
      }
      return new_seq.size() == 1 ? new_seq[0] : SeqStmt(new_seq);
    }

    Optional<Stmt> VisitStmt_(const SBlockRealizeNode *op) final {
      Optional<Stmt> body = VisitStmt(op->block->body);
      if (!body.defined()) {
        return Optional<Stmt>();
      }
      SBlock block = op->block;
      block.CopyOnWrite()->body = body.value();
      SBlockRealize new_realize = GetRef<SBlockRealize>(op);
      new_realize.CopyOnWrite()->block = block;
      return new_realize;
    }

    Optional<Stmt> VisitStmt_(const SBlockNode *op) final {
      Optional<Stmt> body = VisitStmt(op->body);
      if (!body.defined()) {
        return Optional<Stmt>();
      }
      SBlock new_block = GetRef<SBlock>(op);
      new_block.CopyOnWrite()->body = body.value();
      return new_block;
    }

    Optional<Stmt> VisitStmt_(const AttrStmtNode *op) final {
      Optional<Stmt> body = VisitStmt(op->body);
      if (!body.defined()) {
        return Optional<Stmt>();
      }
      AttrStmt new_attr = GetRef<AttrStmt>(op);
      new_attr.CopyOnWrite()->body = body.value();
      return new_attr;
    }

    Optional<Stmt> VisitStmt_(const IfThenElseNode *op) final {
      Optional<Stmt> then_result = VisitStmt(op->then_case);
      Optional<Stmt> new_else = op->else_case;
      bool found = then_result.defined();
      if (!found && op->else_case.defined()) {
        Optional<Stmt> else_result = VisitStmt(op->else_case.value());
        if (else_result.defined()) {
          new_else = else_result.value();
          found = true;
        }
      }
      if (!found) {
        return Optional<Stmt>();
      }
      crossed_control_flow_ = true;
      Stmt new_then =
          then_result.defined() ? then_result.value() : op->then_case;
      return IfThenElse(op->condition, new_then, new_else, op->span);
    }

    Optional<Stmt> VisitStmt_(const ForNode *op) final {
      Optional<Stmt> body = VisitStmt(op->body);
      if (!body.defined()) {
        return Optional<Stmt>();
      }
      crossed_control_flow_ = true;
      For new_for = GetRef<For>(op);
      new_for.CopyOnWrite()->body = body.value();
      return new_for;
    }

    Optional<Stmt> VisitStmtDefault_(const Object *) final {
      return Optional<Stmt>();
    }

  private:
    Stmt GuardConsumerOnly(const Stmt &stmt) const {
      Stmt rewritten = PCThreadIdxRewriter::Rewrite(
          stmt, rewriter_->thread_iv_->var,
          rewriter_->thread_iv_->var - producer_extent_, consumer_extent_,
          false);
      return IfThenElse(GE(rewriter_->thread_iv_->var, producer_extent_),
                        rewritten);
    }

    void PropagatePreludeLiveness(const SeqStmtNode *op, int loop_idx,
                                  bool across_control_flow) {
      LocalLiveSet shared_live = rewriter_->shared_prelude_live_seed_;
      LocalLiveSet producer_live = rewriter_->producer_prelude_live_seed_;
      LocalLiveSet consumer_live = rewriter_->consumer_prelude_live_seed_;
      for (int i = loop_idx + 1; i < static_cast<int>(op->seq.size()); ++i) {
        // Post-loop siblings are later sunk into the consumer branch by
        // SinkGuardedConsumerPostlude.  Keep scalar/index dependencies in
        // the enclosing prelude so existing shared-prelude index math stays
        // common, but treat branch-private buffer uses as consumer-only so
        // their local/fragment initialization does not leak into producer.
        LocalAccessSummary summary = LocalAccessCollector::Collect(
            op->seq[i], rewriter_->buffer_data_to_buffer_);
        shared_live.vars.insert(summary.read_vars.begin(),
                                summary.read_vars.end());
        consumer_live.buffers.insert(summary.read_buffers.begin(),
                                     summary.read_buffers.end());
      }
      for (int i = loop_idx - 1; i >= 0; --i) {
        LocalAccessSummary summary = LocalAccessCollector::Collect(
            op->seq[i], rewriter_->buffer_data_to_buffer_);
        // Across control flow, bindings stay in place for every thread (see
        // AppendClassifiedPrelude), so whatever they read is shared too.
        if (!summary.HasTrackedDefs() ||
            (across_control_flow && op->seq[i].as<BindNode>())) {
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
      rewriter_->shared_prelude_live_seed_ = shared_live;
      rewriter_->producer_prelude_live_seed_ = producer_live;
      rewriter_->consumer_prelude_live_seed_ = consumer_live;
    }

    void AppendClassifiedPrelude(const SeqStmtNode *op, int loop_idx,
                                 bool across_control_flow,
                                 Array<Stmt> *new_seq) {
      // Classify pre-loop statements using branch-private def/use sets.
      // Shared-prelude statements stay in place; branch-private definitions
      // move next to the branch that consumes them, or are duplicated when
      // both producer and consumer need the same definition.
      //
      // Moving a statement into the WS branches is only valid when no loop or
      // condition separates it from the pipeline loop: otherwise it would run
      // once per outer iteration (after that iteration's own prelude) or be
      // skipped together with the loop.  Such statements stay in place and
      // are guarded to the partition that needs them instead.
      for (int i = 0; i < loop_idx; ++i) {
        const Stmt &stmt = op->seq[i];
        PreludeStmtPlacement placement =
            ClassifyPreludeStmt(stmt, rewriter_->buffer_data_to_buffer_,
                                rewriter_->shared_prelude_live_seed_,
                                rewriter_->producer_prelude_live_seed_,
                                rewriter_->consumer_prelude_live_seed_);
        if (across_control_flow && stmt.as<BindNode>()) {
          placement = PreludeStmtPlacement::kKeepSharedPrelude;
        }
        bool to_producer = placement == PreludeStmtPlacement::kProducerOnly ||
                           placement == PreludeStmtPlacement::kDuplicateToBoth;
        bool to_consumer = placement == PreludeStmtPlacement::kConsumerOnly ||
                           placement == PreludeStmtPlacement::kDuplicateToBoth;
        {
          AllAccessSummary prelude_all = AllAccessCollector::Collect(
              stmt, rewriter_->buffer_data_to_buffer_);
          if (placement == PreludeStmtPlacement::kKeepSharedPrelude) {
            // Shared-prelude statements run for every thread under the
            // widened extent before the split. A thread-indexed
            // shared/global write (e.g. `S[tx] = 1`) would write the
            // producer partition's extra indices, and a branch-private
            // definition whose value depends on tx would be computed
            // with the widened index for consumer threads.
            if (HasThreadIndexedSharedOrGlobalWrite(
                    stmt, rewriter_->thread_iv_->var)) {
              rewriter_->prelude_decline_needed_ = true;
            }
            LocalAccessSummary prelude_local = LocalAccessCollector::Collect(
                stmt, rewriter_->buffer_data_to_buffer_);
            if (prelude_local.HasTrackedDefs() &&
                StmtUsesVar(stmt, rewriter_->thread_iv_->var)) {
              rewriter_->prelude_decline_needed_ = true;
            }
            // A tvm_access_ptr initializer for storage allocated
            // outside the collected blocks is invisible to local
            // liveness: it would stay in the shared prelude writing the
            // original buffer while the producer reads its clone.
            PostOrderVisit(stmt, [&](const ObjectRef &node) {
              const auto *call = node.as<CallNode>();
              if (!call || !call->op.same_as(builtin::tvm_access_ptr()) ||
                  call->args.size() != 5) {
                return;
              }
              const auto *var = call->args[1].as<VarNode>();
              if (!var) {
                return;
              }
              Var data_var = GetRef<Var>(var);
              if (!rewriter_->buffer_data_to_buffer_.count(data_var) &&
                  rewriter_->producer_access_vars_.count(data_var) &&
                  (GetConservativeAccessMask(call->args[4]) & 2)) {
                rewriter_->prelude_decline_needed_ = true;
              }
            });
          } else if (SummaryWritesSharedOrGlobal(prelude_all)) {
            // Extracting or duplicating a statement that writes
            // shared/global storage would run that write in only one
            // partition, or twice, instead of once for all threads.
            rewriter_->prelude_decline_needed_ = true;
          }
        }
        if (placement == PreludeStmtPlacement::kKeepSharedPrelude) {
          Stmt kept = stmt;
          if (auto it = rewriter_->common_prelude_rewrites_.find(stmt);
              it != rewriter_->common_prelude_rewrites_.end()) {
            kept = it->second;
          }
          // The statement runs for every thread before the split, so the
          // buffers it touches keep their block-wide layout and must not be
          // cloned for the producer.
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
        if (!across_control_flow) {
          if (to_producer) {
            rewriter_->extracted_producer_init_.push_back(stmt);
          }
          if (to_consumer) {
            rewriter_->extracted_consumer_init_.push_back(stmt);
          }
          continue;
        }
        if (to_producer) {
          // Producer-private buffers are cloned only after replacement, so
          // BuildWSBlock remaps the body of this guard afterwards.
          IfThenElse guard(LT(rewriter_->thread_iv_->var, producer_extent_),
                           stmt);
          rewriter_->guarded_producer_prelude_.push_back(guard);
          new_seq->push_back(guard);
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
    PrimExpr consumer_extent_;
    // Set once the pipeline loop was found under a For or IfThenElse below
    // the statement being visited.
    bool crossed_control_flow_{false};
  };

  Optional<Stmt> ReplacePipelineLoopInStmt(const Stmt &stmt,
                                           const For &pipeline_loop,
                                           const Stmt &ws_body,
                                           PrimExpr producer_extent,
                                           PrimExpr consumer_extent) {
    PipelineLoopInStmtReplacer replacer(this, pipeline_loop, ws_body,
                                        std::move(producer_extent),
                                        std::move(consumer_extent));
    return replacer(stmt);
  }

  // --- PCThreadIdxRewriter (simplified for tile-op level) ---
  class PCThreadIdxRewriter : public StmtExprMutator {
  public:
    static Stmt Rewrite(Stmt stmt, Var thread_var, PrimExpr replaced,
                        PrimExpr thread_extent, bool do_shuffle) {
      PCThreadIdxRewriter r(std::move(thread_var), std::move(replaced),
                            std::move(thread_extent));
      return r(std::move(stmt));
    }

  private:
    PCThreadIdxRewriter(Var thread_var, PrimExpr replaced,
                        PrimExpr thread_extent)
        : thread_var_(std::move(thread_var)), replaced_(std::move(replaced)),
          thread_extent_(std::move(thread_extent)) {}

    PrimExpr VisitExpr_(const VarNode *var) final {
      if (ffi::GetRef<Var>(var).same_as(thread_var_)) {
        return replaced_;
      }
      return StmtExprMutator::VisitExpr_(var);
    }

    Var thread_var_;
    PrimExpr replaced_;
    PrimExpr thread_extent_;
  };

  // State
  Target target_;
  IterVar thread_iv_;
  Optional<PrimExpr> num_threads_; // total (consumer + producer)
  bool ws_transformed_{false};
  bool decline_all_{false};
  int declined_loops_{0};
  BufferDataToBufferMap buffer_data_to_buffer_;
  StmtRewriteMap common_prelude_rewrites_;
  LocalLiveSet shared_prelude_live_seed_;
  LocalLiveSet producer_prelude_live_seed_;
  LocalLiveSet consumer_prelude_live_seed_;
  Array<Stmt> extracted_producer_init_;
  Array<Stmt> extracted_consumer_init_;
  Array<IfThenElse> guarded_producer_prelude_;
  // Buffers touched by statements that stay in the shared prelude. They cannot
  // be cloned for the producer: the shared statement runs before the partition
  // split, so both branches must keep pointing at the same buffer.
  BufferSet shared_prelude_buffers_;
  // Set during prelude classification when a pre-loop statement cannot
  // safely run under the widened thread extent or be extracted/
  // duplicated into a partition (thread-indexed shared/global write, or
  // a shared/global write that would be duplicated or partition-only).
  bool prelude_decline_needed_{false};
  // Producer branch read/write data Vars, for prelude classification
  // checks that need to know what the producer consumes.
  VarSet producer_access_vars_;
};

// ---------------------------------------------------------------------------
// Detect if manual WS is already present (skip if so)
// ---------------------------------------------------------------------------

/// Quick pre-scan: check if the function contains a pipelined loop (num_stages
/// >= 1) with at least one TMA load producer tile op and no manual layout
/// annotations (which are incompatible with early MVB expansion).
class TiledWSCandidate : public StmtExprVisitor {
public:
  static bool Check(const Stmt &stmt, Target target) {
    TiledWSCandidate c;
    c.target_ = target;
    c(stmt);
    return c.has_pipeline_loop_ && c.has_tma_tile_op_;
  }

private:
  void VisitStmt_(const ForNode *op) final {
    bool old = in_pipeline_;
    if (auto anno = op->annotations.Get("num_stages")) {
      // The frontend emits IntImm for T.Pipelined but a POD int64 for
      // hand-written serial-loop annotations; parse both through the
      // shared helper (malformed / < 1 ICHECK-fails there), or such a
      // loop bypasses the pass (and its decline stripping) entirely
      // while downstream readers disagree about its depth.
      ParsePipelineNumStages(anno.value(), "num_stages");
      has_pipeline_loop_ = true;
      in_pipeline_ = true;
    }
    StmtExprVisitor::VisitStmt_(op);
    in_pipeline_ = old;
  }

  void VisitExpr_(const CallNode *op) final {
    if (in_pipeline_ && !has_tma_tile_op_) {
      auto tile_op = ParseOperator(GetRef<Call>(op));
      if (auto *copy = tile_op.as<CopyNode>()) {
        if (ClassifyCopy(copy, target_) == TileStmtKind::kTmaProducer) {
          // If the destination buffer has a layout annotation, verify
          // that the layout is TMA-compatible (swizzle or linear).
          // Copies whose layout is incompatible with TMA cannot become
          // TMA producers.
          if (HasTmaCompatibleLayout(copy->dst)) {
            has_tma_tile_op_ = true;
          }
        }
      }
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  void VisitStmt_(const SBlockNode *op) final {
    // Collect layout_map entries so we can cross-check TMA copy targets.
    CollectAnnotatedLayouts(GetRef<SBlock>(op), layout_map_);
    StmtExprVisitor::VisitStmt_(op);
  }

  /// A copy destination is TMA-compatible if it has no layout annotation,
  /// or its annotated layout is a recognised swizzle / linear layout.
  bool HasTmaCompatibleLayout(const Buffer &dst) const {
    auto it = layout_map_.find(dst->data);
    if (it == layout_map_.end()) {
      return true; // no annotation → identity layout → TMA OK
    }
    const auto &[buf, layout] = it->second;
    if (!layout.defined()) {
      return false; // annotation present but layout not parseable
    }
    return IsTmaCompatibleLayout(layout, buf);
  }

  Target target_;
  bool in_pipeline_{false};
  bool has_pipeline_loop_{false};
  bool has_tma_tile_op_{false};
  // Map from buffer data Var to (Buffer, Layout) for layout_map entries.
  BufferLayoutMap layout_map_;
};

} // namespace

// ---------------------------------------------------------------------------
// Pass registration
// ---------------------------------------------------------------------------

tvm::transform::Pass ProducerConsumerWarpSpecialized() {
  using namespace tirx::transform;
  auto pass_func = [=](PrimFunc f, const IRModule &m, const PassContext &ctx) {
    // Skip if disabled.
    if (ctx->GetConfig(kDisableWarpSpecialized, Optional<Bool>())
            .value_or(false)) {
      return f;
    }
    // Skip if the function already has manual WS.
    if (HasManualWarpSpecialization(f->body)) {
      return f;
    }
    // Skip if TMA is not available.
    auto target = f->GetAttr<Target>(tvm::attr::kTarget);
    if (!target.defined() || !TargetHasBulkCopy(target.value())) {
      return f;
    }
    // Only apply MVB + WS if the function is a tiled WS candidate.
    if (!TiledWSCandidate::Check(f->body, target.value())) {
      DLOG(WARNING) << "[WS] skipped: no TMA copies in pipeline loop";
      return f;
    }
    DLOG(WARNING) << "[WS] candidate found, applying MVB + WS";
    // Expand shared buffers for pipelining before the WS split.
    // Keep the original so we can fall back if the WS rewriter doesn't fire
    // (e.g. non-tile-op consumers in the loop body).
    PrimFunc original_f = f;
    f = ApplyMultiVersionBufferRewriter(std::move(f));
    PrimFunc result = ProducerConsumerWSRewriter::Substitute(std::move(f));
    if (!result->HasNonzeroAttr(kTiledWSApplied)) {
      DLOG(WARNING) << "[WS] rewriter did not fire, falling back";
      // The TMA kernel needs warp specialization for correct pipelined
      // execution.  Since the tiled rewriter could not apply WS (e.g.
      // conditional loop body), strip pipeline annotations so that
      // PipelinePlanning / InjectSoftwarePipeline do not generate
      // broken non-WS TMA pipeline code.
      class StripPipelineAnnotation : public tirx::StmtExprMutator {
      public:
        tirx::Stmt VisitStmt_(const tirx::ForNode *op) final {
          auto stmt = tirx::StmtExprMutator::VisitStmt_(op);
          const auto *for_node = stmt.as<tirx::ForNode>();
          ICHECK(for_node);
          if (for_node->annotations.count("num_stages")) {
            tirx::For new_for = Downcast<tirx::For>(stmt);
            auto *n = new_for.CopyOnWrite();
            n->annotations.erase("num_stages");
            n->annotations.erase("tl_pipeline_order");
            n->annotations.erase("tl_pipeline_stage");
            n->annotations.erase("software_pipeline_order");
            n->annotations.erase("software_pipeline_stage");
            n->annotations.erase("tl_pipelined_num_stages");
            return std::move(new_for);
          }
          return stmt;
        }
      };
      StripPipelineAnnotation stripper;
      auto stripped = stripper(original_f->body);
      auto *fn = original_f.CopyOnWrite();
      fn->body = stripped;
      return original_f;
    }
    Stmt cleaned_body =
        MVBStageIndexReplacer::Replace(result->body, Optional<PrimExpr>());
    result.CopyOnWrite()->body = std::move(cleaned_body);
    DLOG(WARNING) << "[WS] transformation applied successfully";
    return result;
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.ProducerConsumerWarpSpecialized",
                            {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.cuda.transform.ProducerConsumerWarpSpecialized",
                        ProducerConsumerWarpSpecialized);
}

} // namespace tl
} // namespace tvm
