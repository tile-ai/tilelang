/*!
 * \file rewrite_flag_to_buf.cc
 * \brief Normalize each hard_event's synchronization into the 8-slot flag
 * namespace, spilling excess blocks to the shared asc_lock/asc_unlock mutex
 * pool.
 *
 * A set_flag/wait_flag event-pair (hard_event) owns only 8 event_id slots. A
 * sparse layout may use at most 8 slots while still containing an out-of-range
 * id, so every such layout is compacted into [0,8). When a hard_event's sync
 * points need more than 8 slots in total, some must spill to the shared 32-slot
 * asc_lock/asc_unlock mutex pool. To waste as few flag slots as possible, we
 * treat each sync point as an indivisible block (a contiguous event_id range of
 * size = its version count, since a dynamic event_id = iter%nv + base cannot be
 * split across the 8-boundary at runtime) and run a 0/1 knapsack (capacity 8)
 * per hard_event: the subset of blocks that fills the 8 flag slots best is KEPT
 * as set_flag/wait_flag (renumbered into [0,8)); the rest SPILL to the mutex
 * pool.
 *
 * Spill lowering (hard_event = "PROD_CONS", split at '_'):
 *   set_flag<PROD_CONS>(id):  asc_lock(PIPE_PROD, buf, ASC_LOCK_NON_BLOCK);
 *                             asc_unlock(PIPE_PROD, buf, ASC_LOCK_NON_BLOCK);
 *   wait_flag<PROD_CONS>(id): asc_lock(PIPE_CONS, buf, ASC_LOCK_BLOCK);
 *                             asc_unlock(PIPE_CONS, buf, ASC_LOCK_BLOCK);
 *
 * A hard_event whose sync points are already within [0,8) is unchanged. A
 * sparse hard_event with at most 8 live slots but an out-of-range id is
 * compacted without spilling.
 *
 * Must run after InferBufferAliases for manual schedules, because that pass
 * relies on set_flag/wait_flag as liveness-graph anchors and cannot model
 * asc_lock/asc_unlock. The standard pipeline places this after
 * MergeUBAllocations.
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/type.h>
#include <tvm/sym/analyzer.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <algorithm>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "ascend/op/builtin.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "transform/common/constr_visitor.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

// Total shared asc_lock/asc_unlock mutex slots available on the hardware.
constexpr int kMaxBufId = 32;

// Number of event_id slots a single set_flag/wait_flag event-pair supports.
constexpr int kFlagSlotsPerPair = 8;

// gemm_l1 / blockscaled_gemm_l1 templates hold a 2-slot double-buffer window
// [buf_offset, buf_offset+1] in the mutex pool (see src/tl_templates/ascend/
// gemm.h, sk & 1). Spilled flags must not reuse those slots.
constexpr int kGemmL1BufSlots = 2;

// Arg index of the buf_offset operand in each gemm_l1 intrinsic call.
constexpr int kGemmL1BufOffsetArg = 10;
constexpr int kBlockscaledGemmL1BufOffsetArg = 14;

// Split "PROD_CONS" -> {"PIPE_PROD", "PIPE_CONS"}.
std::pair<std::string, std::string> SplitHardEvent(const std::string &he) {
  size_t pos = he.find('_');
  ICHECK(pos != std::string::npos)
      << "RewriteFlagToBuf: malformed hard_event '" << he << "'";
  return {"PIPE_" + he.substr(0, pos), "PIPE_" + he.substr(pos + 1)};
}

std::optional<std::string> GetFlagHardEvent(const CallObj *call) {
  if (call == nullptr)
    return std::nullopt;
  if (!call->op.same_as(ascend_set_flag()) &&
      !call->op.same_as(ascend_wait_flag()))
    return std::nullopt;
  ICHECK_EQ(call->args.size(), 2u)
      << "RewriteFlagToBuf: set_flag/wait_flag expects 2 args";
  const auto *he = call->args[0].as<StringImmObj>();
  ICHECK(he) << "RewriteFlagToBuf: hard_event arg must be a StringImm";
  return std::string(he->value);
}

// A sync-point block: a contiguous [lo, hi] range of event_ids that must be
// placed together (all in flags, or all in the mutex pool).
struct Block {
  int64_t lo;
  int64_t hi;
  int64_t size() const { return hi - lo + 1; }
};

// Resolution for one block: whether it stays as flags, and the delta to add to
// the original event_id (new_id = event_id + delta).
struct BlockAssign {
  int64_t lo;
  int64_t hi;
  bool kept;
  int64_t delta;
};

using EventIdBounds = std::pair<int64_t, int64_t>;
using FlagCallRanges =
    std::unordered_map<const CallObj *, std::vector<EventIdBounds>>;

// Populate the complete lexical context so const_int_bound resolves dynamic
// event_ids through enclosing loops, flat Bind declarations, branch guards,
// and assumptions.
EventIdBounds EventIdRange(const ConstrSet &constraints, const std::string &he,
                           const PrimExpr &event_id) {
  AnalyzerContext analyzer;
  constraints.Populate(analyzer);
  sym::ConstIntBound bound = analyzer.ConstIntBound(event_id);
  ICHECK(bound->min_value != sym::ConstIntBound::kNegInf &&
         bound->max_value != sym::ConstIntBound::kPosInf)
      << "RewriteFlagToBuf: cannot bound event_id for hard_event '" << he
      << "'";
  ICHECK_GE(bound->min_value, 0)
      << "RewriteFlagToBuf: negative event_id for hard_event '" << he << "'";
  return {bound->min_value, bound->max_value};
}

// Phase A: collect, per hard_event, the raw event_id ranges of every flag call.
// Also tracks the highest buf_id reserved by gemm_l1 intrinsics so spilled
// flags can start allocating past them.
class FlagUsageCollector : public ConstrVisitor {
public:
  std::unordered_map<std::string, std::vector<EventIdBounds>> ranges;
  std::vector<std::string> order; // first-encounter order
  FlagCallRanges call_ranges;
  int64_t reserved_hwm = 0;

  ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
    if (std::optional<std::string> he = GetFlagHardEvent(op)) {
      EventIdBounds range = EventIdRange(GetConstrSet(), *he,
                                         op->args[1].as_or_throw<PrimExpr>());
      call_ranges[op].push_back(range);
      auto it = ranges.find(*he);
      if (it == ranges.end()) {
        order.push_back(*he);
        ranges[*he] = {range};
      } else {
        it->second.push_back(range);
      }
    } else {
      ReserveGemmL1Bufs(op);
    }
    return ConstrVisitor::Visit_(op);
  }

private:
  // gemm_l1 templates internally occupy buf_ids [buf_offset, buf_offset+1].
  void ReserveGemmL1Bufs(const CallObj *op) {
    int arg_idx;
    if (op->op.same_as(ascend_gemm_l1())) {
      arg_idx = kGemmL1BufOffsetArg;
    } else if (op->op.same_as(ascend_blockscaled_gemm_l1())) {
      arg_idx = kBlockscaledGemmL1BufOffsetArg;
    } else {
      return;
    }
    ICHECK_LT(static_cast<size_t>(arg_idx), op->args.size())
        << "RewriteFlagToBuf: gemm_l1 call missing buf_offset arg";
    const auto *off = op->args[arg_idx].as<IntImmObj>();
    ICHECK(off) << "RewriteFlagToBuf: gemm_l1 buf_offset must be a constant";
    reserved_hwm = std::max(reserved_hwm, IntImmVal(off) + kGemmL1BufSlots);
  }
};

std::vector<Block>
CoalesceBlocks(std::vector<std::pair<int64_t, int64_t>> ranges) {
  std::sort(ranges.begin(), ranges.end());
  std::vector<Block> blocks;
  for (const auto &r : ranges) {
    if (!blocks.empty() && r.first <= blocks.back().hi) {
      blocks.back().hi = std::max(blocks.back().hi, r.second);
    } else {
      blocks.push_back(Block{r.first, r.second});
    }
  }
  return blocks;
}

std::vector<bool> KnapsackKeep(const std::vector<Block> &blocks) {
  const int cap = kFlagSlotsPerPair;
  int n = static_cast<int>(blocks.size());
  std::vector<int> parent(cap + 1, -2);
  std::vector<int> prev_sum(cap + 1, -1);
  parent[0] = -1;
  for (int i = 0; i < n; ++i) {
    int wi = static_cast<int>(blocks[i].size());
    if (wi > cap)
      continue;
    for (int w = cap; w >= wi; --w) {
      if (parent[w] == -2 && parent[w - wi] != -2) {
        parent[w] = i;
        prev_sum[w] = w - wi;
      }
    }
  }
  int best_w = 0;
  for (int w = cap; w >= 0; --w) {
    if (parent[w] != -2) {
      best_w = w;
      break;
    }
  }
  std::vector<bool> kept(n, false);
  for (int w = best_w; w > 0;) {
    int i = parent[w];
    kept[i] = true;
    w = prev_sum[w];
  }
  return kept;
}

// Phase B: rewrite each flag call per its block assignment.
class FlagToBufRewriter : public StmtExprMutator {
public:
  FlagToBufRewriter(
      std::unordered_map<std::string, std::vector<BlockAssign>> assign,
      FlagCallRanges call_ranges)
      : assign_(std::move(assign)), call_ranges_(std::move(call_ranges)) {}

private:
  using StmtExprMutator::Mutate_;

  ffi::UnchangedOr<Stmt> Mutate_(const EvaluateObj *op,
                                 ffi::InplaceMode mode) final {
    const auto *call = op->value.as<CallObj>();
    if (call == nullptr)
      return StmtExprMutator::Mutate_(op, mode);
    bool is_set = call->op.same_as(ascend_set_flag());
    bool is_wait = call->op.same_as(ascend_wait_flag());
    if (!is_set && !is_wait)
      return StmtExprMutator::Mutate_(op, mode);

    const std::string &he = call->args[0].as_or_throw<StringImm>()->value;
    auto it = assign_.find(he);
    // hard_events that fit within 8 flag slots are untouched.
    if (it == assign_.end())
      return StmtExprMutator::Mutate_(op, mode);

    PrimExpr event_id = call->args[1].as_or_throw<PrimExpr>();
    auto range_it = call_ranges_.find(call);
    ICHECK(range_it != call_ranges_.end())
        << "RewriteFlagToBuf: missing collected range for flag call";
    size_t &range_index = call_range_indices_[call];
    ICHECK_LT(range_index, range_it->second.size())
        << "RewriteFlagToBuf: exhausted collected ranges for flag call";
    const EventIdBounds &range = range_it->second[range_index++];
    const BlockAssign *b = nullptr;
    for (const auto &ba : it->second) {
      if (ba.lo <= range.first && range.second <= ba.hi) {
        b = &ba;
        break;
      }
    }
    ICHECK(b != nullptr) << "RewriteFlagToBuf: event_id range [" << range.first
                         << "," << range.second
                         << "] not covered by any block for '" << he << "'";

    PrimExpr new_id = b->delta == 0
                          ? event_id
                          : event_id + MakeConst(event_id.ty(), b->delta);

    if (b->kept) {
      // Stay as a flag, only renumbered into [0,8).
      Op op_id = is_set ? ascend_set_flag() : ascend_wait_flag();
      return Stmt(Evaluate(Call(call->ty, op_id, {StringImm(he), new_id},
                                call->attrs, call->ty_args, call->loc),
                           op->loc));
    }
    // Spill to the mutex pool as a back-to-back asc_lock/asc_unlock pair.
    auto pipes = SplitHardEvent(he);
    std::string pipe = is_set ? pipes.first : pipes.second;
    int mode_val = is_set ? 1 : 0;
    return Stmt(
        SeqStmt({MakeBufOp(ascend_get_buf(), pipe, new_id, mode_val, op->loc),
                 MakeBufOp(ascend_rls_buf(), pipe, new_id, mode_val, op->loc)},
                op->loc));
  }

  static Stmt MakeBufOp(const Op &op, const std::string &pipe,
                        const PrimExpr &buf_id, int mode, const Location &loc) {
    return Evaluate(
        Call(PrimType::Void(), op,
             {StringImm(pipe), buf_id, IntImm(PrimType::Int(32), mode)},
             std::nullopt, {}, loc),
        loc);
  }

  std::unordered_map<std::string, std::vector<BlockAssign>> assign_;
  FlagCallRanges call_ranges_;
  std::unordered_map<const CallObj *, size_t> call_range_indices_;
};

tirx::Function RewriteFlagToBufFn(tirx::Function f) {
  auto collector = ffi::make_object<FlagUsageCollector>();
  collector->Visit(f->body);
  if (collector->order.empty())
    return f;

  std::unordered_map<std::string, std::vector<BlockAssign>> assign;
  int mutex_running = static_cast<int>(collector->reserved_hwm);
  bool has_spill = false;
  std::ostringstream layout;
  for (const std::string &he : collector->order) {
    std::vector<Block> blocks = CoalesceBlocks(collector->ranges[he]);
    int64_t total = 0;
    bool already_legal = true;
    for (const auto &b : blocks) {
      total += b.size();
      already_legal &= b.hi < kFlagSlotsPerPair;
    }
    if (total <= kFlagSlotsPerPair && already_legal)
      continue;

    std::vector<bool> kept = total <= kFlagSlotsPerPair
                                 ? std::vector<bool>(blocks.size(), true)
                                 : KnapsackKeep(blocks);
    std::vector<BlockAssign> he_assign;
    int flag_running = 0;
    for (size_t i = 0; i < blocks.size(); ++i) {
      const Block &b = blocks[i];
      if (kept[i]) {
        ICHECK_LE(static_cast<int64_t>(flag_running) + b.size(),
                  static_cast<int64_t>(kFlagSlotsPerPair))
            << "RewriteFlagToBuf: compacted flag range exceeds [0,8) for '"
            << he << "'";
        he_assign.push_back(BlockAssign{b.lo, b.hi, true, flag_running - b.lo});
        flag_running += static_cast<int>(b.size());
      } else {
        has_spill = true;
        he_assign.push_back(
            BlockAssign{b.lo, b.hi, false, mutex_running - b.lo});
        layout << "\n  " << he << ": event_id[" << b.lo << ".." << b.hi
               << "] -> buf_id[" << mutex_running << ".."
               << (mutex_running + b.size() - 1) << "]";
        mutex_running += static_cast<int>(b.size());
      }
    }
    assign[he] = std::move(he_assign);
  }

  if (assign.empty())
    return f;
  if (has_spill) {
    ICHECK_LE(mutex_running, kMaxBufId)
        << "RewriteFlagToBuf: total spilled mutex slots (" << mutex_running
        << ") exceed the shared pool of " << kMaxBufId << "." << layout.str();
  }

  auto rewriter = ffi::make_object<FlagToBufRewriter>(
      std::move(assign), std::move(collector->call_ranges));
  auto res = rewriter->Mutate(f->body, ffi::InplaceMode::kDisallow);
  if (!res.UnchangedOrSameAs(f->body)) {
    f.CopyOnWrite()->body = std::move(res).ValueUnchecked();
  }
  return f;
}

} // namespace

using namespace tirx::transform;

tvm::transform::Pass RewriteFlagToBuf() {
  auto pass_func = [=](tirx::Function f, const IRModule &m,
                       const PassContext &ctx) {
    (void)m;
    (void)ctx;
    return RewriteFlagToBufFn(std::move(f));
  };
  return CreateFunctionPass(pass_func, 0, "tl.RewriteFlagToBuf");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.RewriteFlagToBuf", RewriteFlagToBuf);
}

} // namespace tl
} // namespace tvm
