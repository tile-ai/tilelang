/*!
 * \file merge_shared_memory_allocations.cc
 * \brief Each GPU kernel is allowed to have only one dynamic or static shared
 * memory allocation. This pass merges multiple TIR-level dynamic or static
 * shared memory allocations into one allocation.
 */
#include "support/check.h"
#include <tvm/ir/cast.h>
#include <tvm/runtime/logging.h>
#include <tvm/s_tir/stmt.h>
#include <tvm/target/target.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <algorithm>
#include <functional>
#include <limits>
#include <optional>
#include <queue>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "common/storage_size.h"
#include "cuda/op/builtin.h"
#include "runtime/thread_storage_scope.h"
#include "tir/transforms/ir_utils.h"
#include <tvm/tirx/function.h>
#include <tvm/tirx/stmt.h>

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

using runtime::StorageRank;
using runtime::StorageScope;

static bool IsDynamicSharedMemory(Var buffer_var) {
  StorageScope storage_scope =
      runtime::StorageScope::Create(GetPtrStorageScope(std::move(buffer_var)));
  return storage_scope.rank == runtime::StorageRank::kShared &&
         storage_scope.tag == ".dyn";
}

static bool IsStaticSharedMemory(Var buffer_var) {
  StorageScope storage_scope =
      runtime::StorageScope::Create(GetPtrStorageScope(std::move(buffer_var)));
  return storage_scope.rank == runtime::StorageRank::kShared &&
         storage_scope.tag.empty();
}

// Scalar packed NVFP4 stores two logical elements per byte, and its buffer
// shapes are expressed in logical elements.  Storage sizing is handled by the
// shared GetBufferStorageSizeBytes helper; the byte-offset -> logical-index
// conversion below is the remaining NVFP4-specific piece of this pass.
static bool IsPackedScalarFp4(DataType dtype) {
  return dtype.is_float4_e2m1fn() && dtype.is_scalar();
}

static PrimExpr SharedByteOffsetToLogicalIndexOffset(PrimExpr byte_offset,
                                                     DataType dtype) {
  // buffer_byte_offsets_ stores byte offsets into the merged uint8 arena, but
  // the non-alias rewrite still indexes the original typed buffer. Convert the
  // byte offset back to that buffer's logical element index.  Packed scalar
  // NVFP4 has two logical elements per byte.
  if (IsPackedScalarFp4(dtype)) {
    return byte_offset * make_const(byte_offset.dtype(), 2);
  }
  return indexdiv(byte_offset, dtype.bytes() * dtype.lanes());
}

/*!
 * \brief collect the mapping from the buffer var to its allocate
 */
class AllocateCollector : public StmtExprVisitor {
public:
  void VisitStmt_(const AllocBufferNode *op) final {
    if (IsDynamicSharedMemory(op->buffer->data)) {
      dyn_shmem_allocs_[op->buffer->data.get()] = op;
    } else if (IsStaticSharedMemory(op->buffer->data)) {
      static_shmem_allocs_[op->buffer->data.get()] = op;
    }
    StmtExprVisitor::VisitStmt_(op);
  }
  // The dynamic mapping from the original buffer var to its allocate
  std::unordered_map<const VarNode *, const AllocBufferNode *>
      dyn_shmem_allocs_;
  // The static mapping from the original buffer var to its allocate
  std::unordered_map<const VarNode *, const AllocBufferNode *>
      static_shmem_allocs_;
};

// ---------------------------------------------------------------------------
// Loop-carried liveness for the default (non-aggressive) planner.
//
// StorageRewrite hoists shared allocations to the thread scope, so a tile that
// is reloaded in every iteration of an outer serial loop still has its
// allocation outside that loop.  The default planner attributes every touch to
// the frame directly below the allocation, which then is the whole loop: all
// tiles used inside the loop get the same lifetime and can never share storage
// (tile-ai/tilelang#5421).
//
// The planner may look inside a serial loop for a buffer only when no value of
// that buffer can flow from one iteration into the next one (or into the code
// after the loop through a partial write).  We prove this conservatively: the
// first access of the buffer in the loop body has to be an unconditional store
// nest that writes every element of the buffer.  Any other buffer keeps the
// previous whole-loop lifetime, so the result is never worse than before.
// ---------------------------------------------------------------------------

/*!
 * \brief Evaluate an integer index expression for concrete loop and thread
 *  variable values. Returns std::nullopt for anything it does not model.
 */
static std::optional<int64_t>
EvalConstIndex(const PrimExpr &expr,
               const std::unordered_map<const VarNode *, int64_t> &env) {
  if (const auto *imm = expr.as<IntImmNode>()) {
    return imm->value;
  }
  if (const auto *var = expr.as<VarNode>()) {
    auto it = env.find(var);
    if (it == env.end()) {
      return std::nullopt;
    }
    return it->second;
  }
  if (const auto *cast = expr.as<CastNode>()) {
    // Narrowing casts could wrap; index arithmetic is 32 or 64 bit.
    if ((!cast->dtype.is_int() && !cast->dtype.is_uint()) ||
        cast->dtype.bits() < 32) {
      return std::nullopt;
    }
    return EvalConstIndex(cast->value, env);
  }
  auto binary = [&](const PrimExpr &a, const PrimExpr &b,
                    auto fn) -> std::optional<int64_t> {
    auto lhs = EvalConstIndex(a, env);
    if (!lhs) {
      return std::nullopt;
    }
    auto rhs = EvalConstIndex(b, env);
    if (!rhs) {
      return std::nullopt;
    }
    return fn(*lhs, *rhs);
  };
  using Res = std::optional<int64_t>;
  if (const auto *op = expr.as<AddNode>()) {
    return binary(op->a, op->b,
                  [](int64_t x, int64_t y) -> Res { return x + y; });
  }
  if (const auto *op = expr.as<SubNode>()) {
    return binary(op->a, op->b,
                  [](int64_t x, int64_t y) -> Res { return x - y; });
  }
  if (const auto *op = expr.as<MulNode>()) {
    return binary(op->a, op->b,
                  [](int64_t x, int64_t y) -> Res { return x * y; });
  }
  if (const auto *op = expr.as<MinNode>()) {
    return binary(op->a, op->b,
                  [](int64_t x, int64_t y) -> Res { return std::min(x, y); });
  }
  if (const auto *op = expr.as<MaxNode>()) {
    return binary(op->a, op->b,
                  [](int64_t x, int64_t y) -> Res { return std::max(x, y); });
  }
  if (const auto *op = expr.as<DivNode>()) {
    return binary(op->a, op->b, [](int64_t x, int64_t y) -> Res {
      if (y == 0) {
        return std::nullopt;
      }
      return x / y;
    });
  }
  if (const auto *op = expr.as<ModNode>()) {
    return binary(op->a, op->b, [](int64_t x, int64_t y) -> Res {
      if (y == 0) {
        return std::nullopt;
      }
      return x % y;
    });
  }
  if (const auto *op = expr.as<FloorDivNode>()) {
    return binary(op->a, op->b, [](int64_t x, int64_t y) -> Res {
      if (y == 0) {
        return std::nullopt;
      }
      int64_t q = x / y;
      return (x % y != 0 && ((x < 0) != (y < 0))) ? q - 1 : q;
    });
  }
  if (const auto *op = expr.as<FloorModNode>()) {
    return binary(op->a, op->b, [](int64_t x, int64_t y) -> Res {
      if (y == 0) {
        return std::nullopt;
      }
      int64_t r = x % y;
      return (r != 0 && ((r < 0) != (y < 0))) ? r + y : r;
    });
  }
  if (const auto *call = expr.as<CallNode>()) {
    if (call->args.size() != 2) {
      return std::nullopt;
    }
    if (call->op.same_as(builtin::bitwise_and())) {
      return binary(call->args[0], call->args[1],
                    [](int64_t x, int64_t y) -> Res { return x & y; });
    }
    if (call->op.same_as(builtin::bitwise_or())) {
      return binary(call->args[0], call->args[1],
                    [](int64_t x, int64_t y) -> Res { return x | y; });
    }
    if (call->op.same_as(builtin::bitwise_xor())) {
      return binary(call->args[0], call->args[1],
                    [](int64_t x, int64_t y) -> Res { return x ^ y; });
    }
    if (call->op.same_as(builtin::shift_left())) {
      return binary(call->args[0], call->args[1],
                    [](int64_t x, int64_t y) -> Res {
                      if (y < 0 || y >= 63 || x < 0) {
                        return std::nullopt;
                      }
                      return x << y;
                    });
    }
    if (call->op.same_as(builtin::shift_right())) {
      return binary(call->args[0], call->args[1],
                    [](int64_t x, int64_t y) -> Res {
                      if (y < 0 || y >= 63 || x < 0) {
                        return std::nullopt;
                      }
                      return x >> y;
                    });
    }
  }
  return std::nullopt;
}

/*! \brief Whether a call starts or waits on asynchronous shared memory work. */
static bool IsAsyncSharedMemoryOp(const CallNode *call) {
  const auto *op = call->op.as<OpNode>();
  if (op == nullptr) {
    return false;
  }
  // Async copies and async MMAs keep reading or writing shared memory after
  // the statement that issued them, so lexical order does not bound their
  // lifetime.  Match by name to cover the CUDA, Hopper and Blackwell variants.
  static const char *kAsyncMarkers[] = {"cp_async", "tma_",    "wgmma",
                                        "tcgen05",  "utcmma",  "bulk",
                                        "async",    "mbarrier"};
  const std::string name = op->name;
  for (const char *marker : kAsyncMarkers) {
    if (name.find(marker) != std::string::npos) {
      return true;
    }
  }
  return false;
}

/*!
 * \brief Find the shared buffers whose value may be carried across the
 *  iterations of a serial loop, or out of the loop through a partial write.
 *
 * A buffer is safe (not carried) when its first access in the loop body, in
 * program order and outside any conditional, is a store nest that overwrites
 * every element of the buffer. Buffers touched by asynchronous operations in
 * the body are always treated as carried.
 */
class LoopCarriedBufferFinder : public StmtExprVisitor {
public:
  struct Context {
    // Whether the variable is a shared buffer handled by the current planner.
    std::function<bool(const VarNode *)> is_tracked;
    // Allocation size in bytes, for buffers with a constant size.
    std::function<std::optional<int64_t>(const VarNode *)> alloc_bytes;
    // threadIdx.* variables with constant extents.
    std::vector<std::pair<const VarNode *, int64_t>> thread_extents;
  };

  static std::unordered_set<const VarNode *> Find(const ForNode *loop,
                                                  const Context &ctx) {
    LoopCarriedBufferFinder finder(ctx);
    finder.VisitStmt(loop->body);
    return std::move(finder.carried_);
  }

private:
  explicit LoopCarriedBufferFinder(const Context &ctx) : ctx_(ctx) {}

  // Upper bound on the iteration points enumerated to prove a full overwrite.
  static constexpr int64_t kMaxEnumeratedPoints = int64_t(1) << 20;

  void Access(const VarNode *buf) {
    if (ctx_.is_tracked(buf) && !covered_.count(buf)) {
      carried_.insert(buf);
    }
  }

  void VisitStmt(const Stmt &stmt) final {
    if (cond_depth_ == 0 && !in_full_overwrite_) {
      if (const VarNode *buf = MatchFullOverwrite(stmt)) {
        if (!carried_.count(buf)) {
          covered_.insert(buf);
        }
        in_full_overwrite_ = true;
        StmtExprVisitor::VisitStmt(stmt);
        in_full_overwrite_ = false;
        return;
      }
    }
    StmtExprVisitor::VisitStmt(stmt);
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    StmtExprVisitor::VisitStmt_(op);
    Access(op->buffer->data.get());
  }

  void VisitExpr_(const BufferLoadNode *op) final {
    StmtExprVisitor::VisitExpr_(op);
    Access(op->buffer->data.get());
  }

  void VisitExpr_(const VarNode *op) final { Access(op); }

  void VisitExpr_(const CallNode *op) final {
    if (IsAsyncSharedMemoryOp(op)) {
      for (const PrimExpr &arg : op->args) {
        PostOrderVisit(arg, [&](const ObjectRef &node) {
          const VarNode *var = nullptr;
          if (const auto *v = node.as<VarNode>()) {
            var = v;
          } else if (const auto *load = node.as<BufferLoadNode>()) {
            var = load->buffer->data.get();
          }
          if (var != nullptr && ctx_.is_tracked(var)) {
            carried_.insert(var);
          }
        });
      }
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  void VisitStmt_(const IfThenElseNode *op) final {
    VisitExpr(op->condition);
    ++cond_depth_;
    VisitStmt(op->then_case);
    if (op->else_case.defined()) {
      VisitStmt(op->else_case.value());
    }
    --cond_depth_;
  }

  void VisitStmt_(const ForNode *op) final {
    // A loop that may run zero times does not guarantee the stores below it.
    const auto *extent = op->extent.as<IntImmNode>();
    bool may_skip = extent == nullptr || extent->value <= 0;
    cond_depth_ += may_skip;
    StmtExprVisitor::VisitStmt_(op);
    cond_depth_ -= may_skip;
  }

  void VisitStmt_(const WhileNode *op) final {
    ++cond_depth_;
    StmtExprVisitor::VisitStmt_(op);
    --cond_depth_;
  }

  void VisitStmt_(const AttrStmtNode *op) final {
    // Warp-specialized branches run concurrently, so program order means
    // nothing inside them.
    if (op->attr_key == "kWarpSpecializationScope") {
      ++cond_depth_;
      StmtExprVisitor::VisitStmt_(op);
      --cond_depth_;
      return;
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  /*!
   * \brief Flatten a straight-line block of stores (and local allocations)
   *  into `stores`. Returns false on any control flow or other statement.
   */
  static bool
  CollectStraightLineStores(const Stmt &stmt,
                            std::vector<const BufferStoreNode *> *stores) {
    if (const auto *store = stmt.as<BufferStoreNode>()) {
      stores->push_back(store);
      return true;
    }
    if (const auto *seq = stmt.as<SeqStmtNode>()) {
      for (const Stmt &sub : seq->seq) {
        if (!CollectStraightLineStores(sub, stores)) {
          return false;
        }
      }
      return true;
    }
    if (const auto *attr = stmt.as<AttrStmtNode>()) {
      return CollectStraightLineStores(attr->body, stores);
    }
    return stmt->IsInstance<AllocBufferNode>() ||
           stmt->IsInstance<DeclBufferNode>();
  }

  /*!
   * \brief Match a perfect loop nest of constant extent whose body is straight
   *  line code with exactly one unpredicated store to a tracked buffer, which
   *  writes every element of that buffer, and no read of that buffer.
   *  Returns the buffer var, or nullptr.
   */
  const VarNode *MatchFullOverwrite(const Stmt &stmt) const {
    struct Iter {
      const VarNode *var;
      int64_t min;
      int64_t extent;
    };
    std::vector<Iter> iters;
    for (const auto &[var, extent] : ctx_.thread_extents) {
      iters.push_back({var, 0, extent});
    }
    Stmt body = stmt;
    while (const auto *loop = body.as<ForNode>()) {
      const auto *min = loop->min.as<IntImmNode>();
      const auto *extent = loop->extent.as<IntImmNode>();
      if (loop->kind == ForKind::kThreadBinding || min == nullptr ||
          extent == nullptr || extent->value <= 0) {
        return nullptr;
      }
      iters.push_back({loop->loop_var.get(), min->value, extent->value});
      body = loop->body;
    }
    // The loop body may stage the value through local buffers first, e.g.
    // `local[...] = cast(frag[...]); shared[...] = local[...]`.
    std::vector<const BufferStoreNode *> stores;
    if (!CollectStraightLineStores(body, &stores)) {
      return nullptr;
    }
    const BufferStoreNode *store = nullptr;
    for (const BufferStoreNode *candidate : stores) {
      if (ctx_.is_tracked(candidate->buffer->data.get())) {
        if (store != nullptr) {
          return nullptr;
        }
        store = candidate;
      }
    }
    if (store == nullptr || store->predicate.defined() ||
        store->indices.size() != 1) {
      return nullptr;
    }
    const VarNode *buf = store->buffer->data.get();
    std::optional<int64_t> bytes = ctx_.alloc_bytes(buf);
    DataType elem = store->buffer->dtype;
    if (!bytes || elem.bits() < 8 || elem.lanes() != 1 ||
        *bytes % elem.bytes() != 0 || !is_zero(store->buffer->elem_offset)) {
      return nullptr;
    }
    bool reads_self = false;
    for (const BufferStoreNode *other : stores) {
      PostOrderVisit(other->value, [&](const ObjectRef &node) {
        if (node.get() == buf) {
          reads_self = true;
        } else if (const auto *load = node.as<BufferLoadNode>()) {
          reads_self |= load->buffer->data.get() == buf;
        }
      });
    }
    if (reads_self) {
      return nullptr;
    }
    PrimExpr base = store->indices[0];
    int64_t lanes = 1;
    int64_t stride = 0;
    if (const auto *ramp = base.as<RampNode>()) {
      const auto *ramp_stride = ramp->stride.as<IntImmNode>();
      const auto *ramp_lanes = ramp->lanes.as<IntImmNode>();
      if (ramp_stride == nullptr || ramp_lanes == nullptr) {
        return nullptr;
      }
      stride = ramp_stride->value;
      lanes = ramp_lanes->value;
      base = ramp->base;
    } else if (base.dtype().lanes() != 1) {
      return nullptr;
    }
    const int64_t num_elems = *bytes / elem.bytes();
    int64_t points = lanes;
    for (const Iter &iter : iters) {
      points *= iter.extent;
      if (points > kMaxEnumeratedPoints) {
        return nullptr;
      }
    }
    if (points < num_elems) {
      return nullptr;
    }
    std::vector<bool> hit(num_elems, false);
    int64_t num_hit = 0;
    std::unordered_map<const VarNode *, int64_t> env;
    std::vector<int64_t> counter(iters.size(), 0);
    for (size_t i = 0; i < iters.size(); ++i) {
      env[iters[i].var] = iters[i].min;
    }
    while (true) {
      std::optional<int64_t> value = EvalConstIndex(base, env);
      if (!value) {
        return nullptr;
      }
      for (int64_t lane = 0; lane < lanes; ++lane) {
        int64_t index = *value + lane * stride;
        if (index < 0 || index >= num_elems) {
          return nullptr;
        }
        if (!hit[index]) {
          hit[index] = true;
          ++num_hit;
        }
      }
      // Advance the mixed-radix counter over all iteration variables.
      size_t dim = 0;
      for (; dim < iters.size(); ++dim) {
        if (++counter[dim] < iters[dim].extent) {
          env[iters[dim].var] = iters[dim].min + counter[dim];
          break;
        }
        counter[dim] = 0;
        env[iters[dim].var] = iters[dim].min;
      }
      if (dim == iters.size()) {
        break;
      }
    }
    return num_hit == num_elems ? buf : nullptr;
  }

  const Context &ctx_;
  // Number of enclosing conditionals inside the loop body.
  int cond_depth_{0};
  // Whether we are inside a statement already matched as a full overwrite.
  bool in_full_overwrite_{false};
  // Buffers fully overwritten before any other access in this iteration.
  std::unordered_set<const VarNode *> covered_;
  // Buffers that may carry a value across iterations.
  std::unordered_set<const VarNode *> carried_;
};

// Find a linear pattern of storage access
// Used for liveness analysis.
// "linear" means fitting a complex access pattern into an array of StmtEntry
//
// Define "scope" as the body of For/thread_launch/IfThenElse
// Composite scopes(loop/thread_launch/IfThen) is represented by three
// StmtEntry: before_scope -> scope_body -> after_scope
//
// This pass tries to detect last point that we need to keep memory
// alive under the same scope as Allocate.
// The storage need to be kept alive between Allocate and last access.
// The free point is only inserted at the same scope of Allocate.
//
class SharedMemLinearAccessPatternFinder final : public StmtExprVisitor {
public:
  explicit SharedMemLinearAccessPatternFinder(
      bool is_dynamic = true, bool enable_aggressive_merge = false,
      bool verbose = false)
      : is_dynamic_(is_dynamic),
        enable_aggressive_merge_(enable_aggressive_merge), verbose_(verbose) {}
  /*! \brief record the touch list of statement. */
  struct StmtEntry {
    // The statement
    const Object *stmt{};
    // The index in the linear_seq_ to point to end of the nested scope.
    // This is only set to non-zero if stmt is a nested scope.
    // if offset > 0, means this is the begin, the end entry is current_index +
    // offset if offset < 0, means this is the end, the begin entry is
    // current_index + offset
    int64_t scope_pair_offset{0};
    // The buffer variables this statement touched.
    std::vector<const VarNode *> touched;
  };
  // The scope of each allocation
  struct AllocEntry {
    // the level in the scope stack
    size_t level{0};
    // allocation stmt
    const AllocBufferNode *alloc{nullptr};
  };

  struct StmtAttr {
    // the level in the scope stack
    size_t level{0};
  };

  void UpdateStmtAttr(const Object *stmt, size_t level) {
    if (stmt_attrs_.find(stmt) == stmt_attrs_.end()) {
      stmt_attrs_[stmt] = StmtAttr{level};
    } else {
      stmt_attrs_[stmt].level = level;
    }
  }

  void VisitStmt_(const AllocBufferNode *op) final {
    size_t level = scope_.size();
    const VarNode *buf = op->buffer->data.get();
    alloc_info_[buf].alloc = op;
    alloc_info_[buf].level = level;
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    PushFrame(nullptr);
    // visit subexpr
    StmtExprVisitor::VisitStmt_(op);
    // Add write access.
    const VarNode *buf = op->buffer->data.get();
    auto it = alloc_info_.find(buf);
    if (it != alloc_info_.end() && it->second.alloc) {
      ICHECK_LT(it->second.level, scope_.size());
      if (IsAppropriateSharedMemory(GetRef<Var>(buf))) {
        // set into scope_.size() - 1 for aggressive memory reuse
        auto enable_aggressive_merge = enable_aggressive_merge_;
        if (enable_aggressive_merge) {
          scope_[scope_.size() - 1].touched.push_back(buf);
        } else {
          scope_[AttributionLevel(buf, it->second.level)].touched.push_back(
              buf);
        }
      }
    }

    StmtEntry e = PopFrame();
    if (!e.touched.empty()) {
      e.stmt = op;
      UpdateStmtAttr(op, scope_level_);
      linear_seq_.push_back(e);
    }
  }

  void VisitStmt_(const EvaluateNode *op) final {
    PushFrame(nullptr);
    // visit subexpr
    StmtExprVisitor::VisitStmt_(op);
    StmtEntry e = PopFrame();
    if (!e.touched.empty()) {
      e.stmt = op;
      UpdateStmtAttr(op, scope_level_);
      linear_seq_.push_back(e);
    }
  }

  void VisitExpr_(const BufferLoadNode *op) final {
    // Add write access.
    StmtExprVisitor::VisitExpr_(op);
    const VarNode *buf = op->buffer->data.get();
    auto it = alloc_info_.find(buf);
    if (it != alloc_info_.end() && it->second.alloc) {
      // Earlier we required `alloc_level < scope_.size()`, assuming every load
      // would occur strictly inside a nested scope.  In practice the lowering
      // pipeline may materialise reads in the very same frame that owns the
      // allocation (e.g. when the buffer value is passed directly to a call),
      // which used to trigger the invariant check.  Treat same-level accesses
      // as valid so the merged allocator can reason about their lifetime
      // correctly.
      ICHECK_LE(it->second.level, scope_.size())
          << "Load memory in places other than store.";
      if (IsAppropriateSharedMemory(GetRef<Var>(buf))) {
        auto enable_aggressive_merge = enable_aggressive_merge_;
        if (enable_aggressive_merge) {
          scope_[scope_.size() - 1].touched.push_back(buf);
        } else {
          // When the access happens in the same scope frame as the allocation
          // we attribute it to that frame instead of the outer parent.  This
          // keeps the liveness window tight while still accounting for nested
          // scopes that legitimately touch the buffer deeper in the tree.
          scope_[AttributionLevel(buf, it->second.level)].touched.push_back(
              buf);
        }
      }
    }
  }

  void VisitExpr_(const VarNode *buf) final {
    // Directly reference to the variable count as a read.
    auto it = alloc_info_.find(buf);
    if (it != alloc_info_.end() && it->second.alloc) {
      // Same rationale as the BufferLoad path above: direct references can be
      // emitted at the allocation level after flattening, so accept them and
      // record the touch for liveness planning.
      ICHECK_LE(it->second.level, scope_.size());
      if (IsAppropriateSharedMemory(GetRef<Var>(buf))) {
        auto enable_aggressive_merge = enable_aggressive_merge_;
        if (enable_aggressive_merge) {
          scope_[scope_.size() - 1].touched.push_back(buf);
        } else {
          // Attribute same-level uses to the allocation frame, mirroring the
          // BufferLoad handling to keep reuse decisions consistent.
          scope_[AttributionLevel(buf, it->second.level)].touched.push_back(
              buf);
        }
      }
    }
  }

  template <typename T> void VisitNewScope(const T *op) {
    PushFrame(op);
    StmtEntry e;
    e.stmt = op;
    UpdateStmtAttr(op, scope_level_);
    int64_t begin_index = static_cast<int64_t>(linear_seq_.size());
    // before scope.
    linear_seq_.push_back(e);
    StmtExprVisitor::VisitStmt_(op);
    // after scope.
    e.touched = std::move(PopFrame().touched);
    int64_t end_index = static_cast<int64_t>(linear_seq_.size());
    ICHECK_GT(end_index, begin_index);
    // The paired entries serve as scope sentinels once we flatten the
    // control-flow tree.
    e.scope_pair_offset = begin_index - end_index;
    linear_seq_.push_back(e);
    // record the pointer to end index.
    ICHECK_NE(end_index, 0U);
    linear_seq_[begin_index].scope_pair_offset = end_index - begin_index;
  }

  void VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == tirx::attr::thread_extent) {
      RecordThreadExtent(op);
    }
    // Only record the outer most thread extent.
    if (op->attr_key == tirx::attr::thread_extent && !in_thread_env_) {
      in_thread_env_ = true;
      VisitNewScope(op);
      in_thread_env_ = false;
    } else if (op->attr_key == tirx::attr::extern_scope) {
      VisitNewScope(op);
    } else if (op->attr_key == s_tir::attr::virtual_thread) {
      VisitNewScope(op);
    } else if (op->attr_key == "kWarpSpecializationScope") {
      VisitWarpSpecializationBody(op->body);
    } else {
      StmtExprVisitor::VisitStmt_(op);
    }
  }

  void VisitStmt_(const IfThenElseNode *op) final { VisitNewScope(op); }

  bool ContainsSeqStmt(const Stmt &stmt) {
    if (stmt->IsInstance<SeqStmtNode>()) {
      return true;
    }
    if (const auto *if_node = stmt.as<IfThenElseNode>()) {
      return ContainsSeqStmt(if_node->then_case) ||
             (if_node->else_case.defined() &&
              ContainsSeqStmt(if_node->else_case.value()));
    }
    return false;
  }

  void VisitStmt_(const ForNode *op) final {
    if (op->kind == ForKind::kThreadBinding || IsThreadVariant(op->min) ||
        IsThreadVariant(op->extent)) {
      thread_variant_vars_.insert(op->loop_var.get());
    }
    if (ContainsSeqStmt(op->body)) {
      scope_level_++;
      VisitNewScope(op);
      scope_level_--;
    } else {
      VisitNewScope(op);
    }
  }

  void VisitStmt_(const WhileNode *op) final { VisitNewScope(op); }

  void VisitStmt_(const AssertStmtNode *op) final { VisitNewScope(op); }

  void VisitStmt_(const BindNode *op) final {
    if (IsThreadVariant(op->value)) {
      thread_variant_vars_.insert(op->var.get());
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  // linearized access sequence.
  std::vector<StmtEntry> linear_seq_;
  // The storage scope of each buffer
  std::unordered_map<const VarNode *, AllocEntry> alloc_info_;
  // The attribute of each statement
  std::unordered_map<const Object *, StmtAttr> stmt_attrs_;

private:
  void PushFrame(const Object *stmt) {
    scope_.push_back(StmtEntry());
    frame_stmts_.push_back(stmt);
  }

  StmtEntry PopFrame() {
    StmtEntry e = std::move(scope_.back());
    scope_.pop_back();
    frame_stmts_.pop_back();
    return e;
  }

  void RecordThreadExtent(const AttrStmtNode *op) {
    const auto *iv = op->node.as<IterVarNode>();
    if (iv == nullptr) {
      return;
    }
    std::string tag = iv->thread_tag;
    if (tag.rfind("threadIdx", 0) != 0) {
      return;
    }
    if (!thread_variant_vars_.insert(iv->var.get()).second) {
      return;
    }
    if (const auto *extent = op->value.as<IntImmNode>()) {
      thread_extents_.emplace_back(iv->var.get(), extent->value);
    }
  }

  /*!
   * \brief Whether an expression may differ between the threads of a block.
   *  Loads from non-global buffers are treated as thread variant.
   */
  bool IsThreadVariant(const PrimExpr &expr) const {
    bool variant = false;
    PostOrderVisit(expr, [&](const ObjectRef &node) {
      if (const auto *var = node.as<VarNode>()) {
        variant |= thread_variant_vars_.count(var) > 0;
      } else if (const auto *load = node.as<BufferLoadNode>()) {
        variant |= GetPtrStorageScope(load->buffer->data) != "global";
      } else if (const auto *call = node.as<CallNode>()) {
        variant |= SideEffect(GetRef<PrimExpr>(call)) > CallEffectKind::kPure;
      }
    });
    return variant;
  }

  /*!
   * \brief Whether the default planner may look inside this loop: a serial
   *  loop that every thread of the block runs with the same trip count.
   */
  bool IsUniformSerialLoop(const ForNode *loop) {
    auto it = uniform_serial_loop_.find(loop);
    if (it != uniform_serial_loop_.end()) {
      return it->second;
    }
    bool uniform =
        (loop->kind == ForKind::kSerial || loop->kind == ForKind::kUnrolled) &&
        !IsThreadVariant(loop->min) && !IsThreadVariant(loop->extent);
    if (uniform) {
      PostOrderVisit(loop->body, [&](const ObjectRef &node) {
        if (const auto *attr = node.as<AttrStmtNode>()) {
          uniform &= attr->attr_key != "kWarpSpecializationScope";
        }
      });
    }
    uniform_serial_loop_[loop] = uniform;
    return uniform;
  }

  const std::unordered_set<const VarNode *> &
  LoopCarriedBuffers(const ForNode *loop) {
    auto it = loop_carried_.find(loop);
    if (it != loop_carried_.end()) {
      return it->second;
    }
    LoopCarriedBufferFinder::Context ctx;
    ctx.is_tracked = [this](const VarNode *var) {
      auto it = alloc_info_.find(var);
      return it != alloc_info_.end() && it->second.alloc != nullptr &&
             IsAppropriateSharedMemory(GetRef<Var>(var));
    };
    ctx.alloc_bytes = [this](const VarNode *var) -> std::optional<int64_t> {
      auto it = alloc_info_.find(var);
      if (it == alloc_info_.end() || it->second.alloc == nullptr) {
        return std::nullopt;
      }
      PrimExpr bytes = GetBufferStorageSizeBytes(it->second.alloc->buffer);
      if (const auto *imm = bytes.as<IntImmNode>()) {
        return imm->value;
      }
      return std::nullopt;
    };
    ctx.thread_extents = thread_extents_;
    return loop_carried_[loop] = LoopCarriedBufferFinder::Find(loop, ctx);
  }

  /*!
   * \brief The scope frame a default-mode touch of `buf` is attributed to.
   *
   * Starting from the frame directly below the allocation, step into nested
   * uniform serial loops as long as `buf` is not carried across their
   * iterations. A buffer that is carried stays attributed to the whole loop.
   */
  size_t AttributionLevel(const VarNode *buf, size_t alloc_level) {
    size_t level = std::min(alloc_level, scope_.size() - 1);
    while (level + 1 < scope_.size()) {
      const Object *frame = frame_stmts_[level];
      const auto *loop = frame != nullptr && frame->IsInstance<ForNode>()
                             ? static_cast<const ForNode *>(frame)
                             : nullptr;
      if (loop == nullptr || !IsUniformSerialLoop(loop) ||
          LoopCarriedBuffers(loop).count(buf)) {
        break;
      }
      ++level;
    }
    return level;
  }

  void VisitWarpSpecializationBody(const Stmt &stmt) {
    if (const auto *seq = stmt.as<SeqStmtNode>()) {
      for (const auto &sub_stmt : seq->seq) {
        VisitWarpSpecializationBody(sub_stmt);
      }
      return;
    }
    if (const auto *if_node = stmt.as<IfThenElseNode>()) {
      this->VisitStmt(if_node->then_case);
      if (if_node->else_case.defined()) {
        this->VisitStmt(if_node->else_case.value());
      }
      return;
    }
    if (const auto *attr = stmt.as<AttrStmtNode>()) {
      VisitWarpSpecializationBody(attr->body);
      return;
    }
    StmtExprVisitor::VisitStmt(stmt);
  }

  // Wrapper function to determine if the shared memory allocation for a
  // variable is appropriate.
  bool IsAppropriateSharedMemory(const Var &var) {
    return is_dynamic_ ? IsDynamicSharedMemory(var) : IsStaticSharedMemory(var);
  }
  // Whether do dynamic analysis.
  bool is_dynamic_{true};
  // Whether do aggressive merge.
  bool enable_aggressive_merge_{false};
  // Whether do verbose logging.
  bool verbose_{false};
  // Whether already in thread env.
  bool in_thread_env_{false};
  // The scope stack.
  std::vector<StmtEntry> scope_;
  // The statement that opened each frame of scope_ (nullptr for leaves).
  std::vector<const Object *> frame_stmts_;
  // threadIdx.* variables and their constant extents.
  std::vector<std::pair<const VarNode *, int64_t>> thread_extents_;
  // Variables whose value may differ between the threads of a block.
  std::unordered_set<const VarNode *> thread_variant_vars_;
  // Memoized per-loop analysis for the default planner.
  std::unordered_map<const ForNode *, bool> uniform_serial_loop_;
  std::unordered_map<const ForNode *, std::unordered_set<const VarNode *>>
      loop_carried_;
  // The size of the scope.
  size_t scope_level_{0};
};

class SharedMemoryAlignmentPlanner : public StmtExprVisitor {

public:
  // explicit_alignments carries the per-buffer requirements recorded by op
  // lowering (kSmemAlignmentMap); the scan below adds a conservative fallback
  // for shared vars that reach swizzle-sensitive instructions without an
  // explicit entry.
  static std::unordered_map<const VarNode *, int>
  Plan(const Stmt &stmt,
       const std::unordered_map<const VarNode *, int> &explicit_alignments) {
    SharedMemoryAlignmentPlanner planner;
    planner.shmem_alignment_map_ = explicit_alignments;
    planner.explicit_alignment_map_ = &explicit_alignments;
    planner(stmt);
    return planner.shmem_alignment_map_;
  }

private:
  // Helper to record alignment for a shared/shared.dyn Var under alignment
  // scope
  void MarkSharedVarIfNeeded(const VarNode *op) {
    if (!op || !under_alignment_scope_)
      return;
    auto ptr_type = op->type_annotation.as<PointerTypeNode>();
    if (!ptr_type)
      return;
    auto scope = GetPtrStorageScope(GetRef<Var>(op));
    if (scope == "shared" || scope == "shared.dyn") {
      // An explicit requirement recorded at lowering time is exact; keep it.
      if (explicit_alignment_map_->count(op))
        return;
      // TMA bulk-copy and MMA-descriptor operands have stricter shared-memory
      // alignment than ordinary shared accesses, and the exact requirement
      // depends on the operand's swizzle mode (up to 1024B for 128B swizzle).
      // Buffers without an explicit kSmemAlignmentMap entry get the worst
      // case: a misaligned base is not a launch error but silent data
      // corruption, so never under-align here.
      int &slot = shmem_alignment_map_[op];
      slot = std::max(slot, 1024);
    }
  }

  void VisitExpr_(const CallNode *op) {
    if (op->op.same_as(tl::tma_load()) || op->op.same_as(tl::tma_store()) ||
        op->op.same_as(tl::initialize_wgmma_descriptor()) ||
        op->op.same_as(tl::initialize_tcgen05_descriptor())) {
      // These intrinsics introduce stricter SMEM alignment requirements; mark
      // the subtree.
      under_alignment_scope_ = true;
      StmtExprVisitor::VisitExpr_(op);
      under_alignment_scope_ = false;
    } else {
      StmtExprVisitor::VisitExpr_(op);
    }
  }

  void VisitExpr_(const VarNode *op) {
    MarkSharedVarIfNeeded(op);
    StmtExprVisitor::VisitExpr_(op);
  }

  void VisitExpr_(const BufferLoadNode *op) {
    // If we encounter address_of(BufferLoad(...)) or any direct BufferLoad
    // within an alignment scope, make sure we mark the underlying shared var.
    if (op && under_alignment_scope_) {
      const VarNode *data_var = op->buffer->data.get();
      MarkSharedVarIfNeeded(data_var);
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  bool under_alignment_scope_{false};

  const std::unordered_map<const VarNode *, int> *explicit_alignment_map_{
      nullptr};
  std::unordered_map<const VarNode *, int> shmem_alignment_map_;
};

/*!
 * \brief merge the buffers whose live range has no intersection and rewrite the
 * body
 */
class SharedMemoryRewriter : public StmtExprMutator {
public:
  explicit SharedMemoryRewriter(
      const std::unordered_map<const VarNode *, const AllocBufferNode *>
          &shmem_allocs,
      bool is_dynamic = true, bool verbose = false, int align_bytes = 0,
      bool preserve_aliases = true)
      : is_dynamic_{is_dynamic}, shmem_allocs_{shmem_allocs}, verbose_{verbose},
        align_bytes_{align_bytes}, preserve_aliases_{preserve_aliases} {
    if (!is_dynamic) {
      merged_buf_var_ =
          Var("buf_shmem", PointerType(PrimType(DataType::UInt(8)), "shared"));
    }
  }

  /*!
   * \brief plan the memory reuse for all the buffer allocated in the statement
   * \param stmt the statement
   */
  void PlanReuse(const Stmt &stmt, bool is_dynamic = true,
                 bool enable_aggressive_merge = false, bool verbose = false,
                 bool disable_reuse = false,
                 const std::unordered_map<const VarNode *, int>
                     &explicit_alignments = {}) {
    SharedMemLinearAccessPatternFinder finder(is_dynamic,
                                              enable_aggressive_merge, verbose);
    finder(stmt);
    shmem_alignment_map_ =
        SharedMemoryAlignmentPlanner::Plan(stmt, explicit_alignments);
    if (disable_reuse) {
      this->PlanSequentialLayout();
    } else {
      // First compute liveness over the flattened schedule, then feed it into
      // the arena packer.
      this->LivenessAnalysis(finder.linear_seq_, finder.stmt_attrs_);
      this->PlanMemory(finder.linear_seq_, finder.stmt_attrs_);
    }
    // Post-condition: every buffer with an alignment requirement must have
    // been placed on a conforming offset. A violation here would surface as
    // silent data corruption at runtime (TMA/MMA swizzle phase mismatch), so
    // fail loudly at compile time instead.
    for (const auto &[var, required] : shmem_alignment_map_) {
      auto offset_it = buffer_byte_offsets_.find(var);
      if (offset_it == buffer_byte_offsets_.end())
        continue;
      if (const auto *imm = offset_it->second.as<IntImmNode>()) {
        ICHECK_EQ(imm->value % required, 0)
            << "Shared memory buffer " << var->name_hint << " placed at byte "
            << "offset " << imm->value << ", which violates its required "
            << required << "-byte alignment (TMA/MMA swizzle constraint)";
      }
    }
  }

private:
  std::vector<Stmt> MakeAliasBindings() const {
    struct AliasInfo {
      const VarNode *var{nullptr};
      PrimExpr byte_offset;
    };

    std::vector<AliasInfo> aliases;
    aliases.reserve(buffer_byte_offsets_.size());
    for (const auto &pair : buffer_byte_offsets_) {
      if (shmem_allocs_.count(pair.first) == 0) {
        continue;
      }
      aliases.push_back(AliasInfo{pair.first, pair.second});
    }

    std::sort(aliases.begin(), aliases.end(),
              [](const AliasInfo &lhs, const AliasInfo &rhs) {
                const auto *lhs_offset = lhs.byte_offset.as<IntImmNode>();
                const auto *rhs_offset = rhs.byte_offset.as<IntImmNode>();
                if (lhs_offset != nullptr && rhs_offset != nullptr &&
                    lhs_offset->value != rhs_offset->value) {
                  return lhs_offset->value < rhs_offset->value;
                }
                return lhs.var->name_hint < rhs.var->name_hint;
              });

    std::vector<Stmt> bindings;
    bindings.reserve(aliases.size());
    for (const AliasInfo &alias : aliases) {
      Var buffer_var = GetRef<Var>(alias.var);
      PrimExpr alias_ptr =
          Call(DataType::Handle(), builtin::handle_add_byte_offset(),
               {merged_buf_var_, alias.byte_offset});
      bindings.push_back(tirx::Bind(buffer_var, alias_ptr));
    }
    return bindings;
  }

  /*!
   * \brief Lay out all shared memory buffers sequentially without any reuse.
   * Each buffer gets its own dedicated region in the merged allocation.
   */
  void PlanSequentialLayout() {
    buffer_byte_offsets_.clear();

    if (shmem_allocs_.empty()) {
      merged_alloc_size_ = make_const(DataType::Int(64), 0);
      return;
    }

    // Sort allocations deterministically by name.
    std::vector<const VarNode *> sorted_vars;
    sorted_vars.reserve(shmem_allocs_.size());
    for (const auto &kv : shmem_allocs_) {
      sorted_vars.push_back(kv.first);
    }
    std::sort(sorted_vars.begin(), sorted_vars.end(),
              [](const VarNode *a, const VarNode *b) {
                return a->name_hint < b->name_hint;
              });

    DataType offset_dtype = DataType::Int(32);
    PrimExpr cursor = make_const(offset_dtype, 0);
    PrimExpr total_size = make_const(offset_dtype, 0);

    for (const VarNode *var : sorted_vars) {
      const AllocBufferNode *alloc = shmem_allocs_.at(var);
      PrimExpr size_expr = GetBufferStorageSizeBytes(alloc->buffer);

      int alignment = align_bytes_;
      auto align_it = shmem_alignment_map_.find(var);
      if (align_it != shmem_alignment_map_.end()) {
        alignment = std::max(alignment, align_it->second);
      }

      cursor = AlignPrimExpr(cursor, alignment);
      if (size_expr.dtype() != offset_dtype) {
        size_expr = cast(offset_dtype, size_expr);
      }
      buffer_byte_offsets_[var] = cursor;
      PrimExpr buf_end = cursor + size_expr;
      total_size = max(total_size, buf_end);
      cursor = buf_end;
    }

    merged_alloc_size_ = AlignPrimExpr(total_size, align_bytes_);
  }

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == tirx::attr::thread_extent && !allocated_) {
      // Allocate one dynamic shared memory allocation at the beginning of
      // thread scope

      if (verbose_) {

        LOG(DEBUG) << "Memory Allocation Plan for "
                   << (is_dynamic_ ? "Dynamic" : "Static") << " Shared Memory:";
        LOG(DEBUG) << "  Merged Buffer Name: " << merged_buf_var_->name_hint;
        LOG(DEBUG) << "  Total Merged Size: " << merged_alloc_size_ << " bytes";
        LOG(DEBUG) << "  Individual Buffer Allocations:";
        for (const auto &pair : buffer_byte_offsets_) {
          const VarNode *buffer_var_node = pair.first;
          PrimExpr byte_offset = pair.second;
          auto alloc_it = shmem_allocs_.find(buffer_var_node);
          if (alloc_it != shmem_allocs_.end()) {
            const AllocBufferNode *alloc = alloc_it->second;
            PrimExpr buffer_size_bytes =
                GetBufferStorageSizeBytes(alloc->buffer);
            LOG(DEBUG) << "    Buffer: " << buffer_var_node->name_hint
                       << " (Type: " << alloc->buffer->dtype << ")"
                       << ", Start Offset: " << byte_offset
                       << ", Size: " << buffer_size_bytes << " bytes"
                       << ", End Offset: "
                       << (byte_offset + buffer_size_bytes - 1);
          } else {
            LOG(DEBUG) << "    Buffer: " << buffer_var_node->name_hint
                       << ", Start Offset: " << byte_offset
                       << " (Original allocation info not found)";
          }
        }
        LOG(DEBUG) << "End of Memory Allocation Plan.";
      }

      allocated_ = true;
      Buffer merged_buf(merged_buf_var_, DataType::UInt(8),
                        {merged_alloc_size_}, {}, PrimExpr(),
                        merged_buf_var_->name_hint, 0, 0, kDefault);
      Array<Stmt> seq;
      seq.push_back(AllocBuffer(merged_buf));
      if (preserve_aliases_) {
        for (const Stmt &alias_binding : MakeAliasBindings()) {
          seq.push_back(alias_binding);
        }
      }
      seq.push_back(StmtExprMutator::VisitStmt(op->body));
      Stmt new_body = SeqStmt(seq);
      return AttrStmt(op->node, op->attr_key, op->value, new_body, op->span);
    }
    return StmtMutator::VisitStmt_(op);
  }

  Stmt VisitStmt_(const AllocBufferNode *op) final {
    if (IsAppropriateSharedMemory(op->buffer->data)) {
      // In the new flat model, AllocBuffer has no body.
      // Simply remove this node from the tree (its sibling statements
      // will be visited by the SeqStmt visitor).
      return Evaluate(0);
    }
    return StmtExprMutator::VisitStmt_(op);
  }

  Stmt VisitStmt_(const DeclBufferNode *op) final {
    auto node = Downcast<DeclBuffer>(StmtExprMutator::VisitStmt_(op));
    if (!preserve_aliases_) {
      auto new_buf = GetUpdatedBuffer(node->buffer);
      if (!new_buf.same_as(node->buffer)) {
        node.CopyOnWrite()->buffer = new_buf;
      }
    }
    return std::move(node);
  }

  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    auto node = Downcast<BufferLoad>(StmtExprMutator::VisitExpr_(op));
    return VisitBufferAccess(std::move(node));
  }

  Stmt VisitStmt_(const BufferStoreNode *op) final {
    auto node = Downcast<BufferStore>(StmtExprMutator::VisitStmt_(op));
    return VisitBufferAccess(std::move(node));
  }

  template <typename Node> Node VisitBufferAccess(Node node) {
    if (IsAppropriateSharedMemory(node->buffer->data)) {
      ICHECK_EQ(node->indices.size(), 1)
          << "MergeSharedMemoryAllocations expects flat memory buffers, "
          << "and is to be run after "
          << "StorageFlatten (TE schedules) or FlattenBuffer (TIR schedules)";
      if (!preserve_aliases_) {
        Array<PrimExpr> indices = {
            node->indices[0] +
            this->GetBufferOffset(node->buffer->data, node->buffer->dtype)};

        auto writer = node.CopyOnWrite();
        writer->buffer = GetUpdatedBuffer(node->buffer);
        writer->indices = indices;
      }
    }

    return node;
  }

  Buffer GetUpdatedBuffer(Buffer buffer) {
    auto key = buffer.get();
    auto it = buffer_remap_.find(key);
    if (it != buffer_remap_.end()) {
      return it->second;
    }

    if (IsAppropriateSharedMemory(buffer->data)) {
      ICHECK_EQ(buffer->shape.size(), 1)
          << "Buffer " << buffer << " has shape " << buffer->shape << ".  "
          << "MergeSharedMemoryAllocations expects flat memory buffers, "
          << "and is to be run after "
          << "StorageFlatten (TE schedules) or FlattenBuffer (TIR schedules)";
      auto writer = buffer.CopyOnWrite();
      writer->data = merged_buf_var_;
    }

    buffer_remap_[key] = buffer;
    return buffer;
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    if (preserve_aliases_) {
      return StmtExprMutator::VisitExpr_(op);
    }
    if (op->op.same_as(builtin::tvm_access_ptr())) {
      ICHECK_EQ(op->args.size(), 5U);
      DataType dtype = op->args[0].dtype();
      Var buffer = Downcast<Var>(op->args[1]);
      if (!IsAppropriateSharedMemory(buffer)) {
        return StmtExprMutator::VisitExpr_(op);
      }
      if (!IsManagedAllocation(buffer)) {
        return StmtExprMutator::VisitExpr_(op);
      }
      ICHECK(HasBufferOffset(buffer))
          << "Shared memory allocation " << buffer->name_hint
          << " was collected for merging but was not assigned an offset.";
      PrimExpr extra_offset = GetBufferOffset(buffer, dtype);

      PrimExpr offset = this->VisitExpr(op->args[2]);
      PrimExpr extent = this->VisitExpr(op->args[3]);
      return Call(op->dtype, op->op,
                  {op->args[0], merged_buf_var_, extra_offset + offset, extent,
                   op->args[4]});
    } else if (op->op.same_as(builtin::ptx_cp_async()) ||
               op->op.same_as(tl::ptx_cp_async())) {
      ICHECK(op->args.size() == 3U || op->args.size() == 4U)
          << "ptx_cp_async expects 3 or 4 arguments (dst_access_ptr, "
             "src_access_ptr, count[, predicate])";

      // Extract dst_access_ptr and check if it needs merging
      Call dst_access_ptr = Downcast<Call>(op->args[0]);
      ICHECK(dst_access_ptr->op.same_as(builtin::tvm_access_ptr()))
          << "First argument must be tvm_access_ptr";

      // tvm_access_ptr(ptype, data, offset, extent, rw_mask)
      Var buffer = Downcast<Var>(dst_access_ptr->args[1]);
      if (!IsAppropriateSharedMemory(buffer)) {
        return StmtExprMutator::VisitExpr_(op);
      }
      if (!IsManagedAllocation(buffer)) {
        return StmtExprMutator::VisitExpr_(op);
      }
      ICHECK(HasBufferOffset(buffer))
          << "Shared memory allocation " << buffer->name_hint
          << " was collected for merging but was not assigned an offset.";

      DataType dtype = op->dtype;
      DataType ptr_dtype = dst_access_ptr->args[0].dtype();
      PrimExpr extra_offset = GetBufferOffset(buffer, ptr_dtype);
      PrimExpr offset = this->VisitExpr(dst_access_ptr->args[2]);

      // Create new dst_access_ptr with merged buffer and adjusted offset
      auto new_dst_access_ptr =
          Call(DataType::Handle(), builtin::tvm_access_ptr(),
               {
                   dst_access_ptr->args[0], // ptype
                   merged_buf_var_,         // merged buffer
                   extra_offset + offset,   // adjusted offset
                   dst_access_ptr->args[3], // extent
                   dst_access_ptr->args[4]  // rw_mask
               });

      Array<PrimExpr> cp_async_args = {new_dst_access_ptr, op->args[1],
                                       op->args[2]};
      if (op->args.size() == 4U) {
        cp_async_args.push_back(op->args[3]);
      }
      return Call(dtype, op->op, cp_async_args);
    }
    return StmtExprMutator::VisitExpr_(op);
  }

  PrimExpr GetBufferOffset(const Var &buffer_var, DataType dtype) {
    auto it = buffer_byte_offsets_.find(buffer_var.get());
    ICHECK(it != buffer_byte_offsets_.end())
        << "buffer_var = " << buffer_var->name_hint << ", dtype = " << dtype;
    return SharedByteOffsetToLogicalIndexOffset(it->second, dtype);
  }

  bool HasBufferOffset(const Var &buffer_var) {
    return buffer_byte_offsets_.find(buffer_var.get()) !=
           buffer_byte_offsets_.end();
  }

  bool IsManagedAllocation(const Var &buffer_var) {
    return shmem_allocs_.find(buffer_var.get()) != shmem_allocs_.end();
  }

  // Wrapper function to determine if the shared memory allocation for a
  // variable is appropriate.
  bool IsAppropriateSharedMemory(const Var &var) {
    return is_dynamic_ ? IsDynamicSharedMemory(var) : IsStaticSharedMemory(var);
  }

  using StmtEntry = SharedMemLinearAccessPatternFinder::StmtEntry;
  using StmtAttr = SharedMemLinearAccessPatternFinder::StmtAttr;

  // Metadata about a single shared-memory allocation prior to merging.  This
  // is used to build lifetimes, alignment requirements, and final offsets.
  struct BufInfo {
    const VarNode *var{nullptr};
    std::string name;
    PrimExpr size_expr;
    std::optional<int64_t> const_size_bytes; // in bytes if compile-time known.
    int alignment{0};                        // required byte alignment.
    int start{0}; // first statement index touching the buf.
    int end{0};   // one-past-last statement index.
    DataType size_dtype{DataType::Int(32)};
  };

  // Interval describing the liveness window of a (constant-sized) allocation.
  struct Interval {
    int start{0};
    int end{0};
    size_t size_bytes{0};
    int alignment{0};
    const VarNode *var{nullptr};
  };

  // Result of a linear-scan arena packing.  Offsets contain the byte offset for
  // each constant-sized buffer, arena_size is the total constant footprint.
  struct ArenaPlan {
    size_t arena_size{0};
    std::unordered_map<const VarNode *, size_t> offsets;
  };

  static size_t AlignUpSize(size_t value, size_t alignment) {
    if (alignment == 0) {
      return value;
    }
    size_t remainder = value % alignment;
    if (remainder == 0) {
      return value;
    }
    return value + (alignment - remainder);
  }

  struct FreeBlock {
    size_t offset{0};
    size_t size{0};
  };

  class FreeList {
  public:
    std::optional<size_t> Allocate(size_t need, size_t alignment) {
      // Best-fit search: pick the slot that wastes the least space after
      // alignment.
      int best = -1;
      size_t best_waste = std::numeric_limits<size_t>::max();
      for (int i = 0, n = static_cast<int>(blocks_.size()); i < n; ++i) {
        size_t aligned = AlignUpSize(blocks_[i].offset, alignment);
        size_t head = aligned - blocks_[i].offset;
        if (head > blocks_[i].size)
          continue;
        size_t usable = blocks_[i].size - head;
        if (usable < need)
          continue;
        size_t waste = blocks_[i].size - need;
        if (waste < best_waste) {
          best_waste = waste;
          best = i;
        }
      }
      if (best < 0)
        return std::nullopt;
      return CarveBlock(best, need, alignment);
    }

    // Try to allocate from the free block whose end touches arena_top.
    // The block may be smaller than need; the caller grows the arena to
    // cover the deficit.  Returns the aligned start offset on success.
    std::optional<size_t> AllocateFromTail(size_t need, size_t alignment,
                                           size_t arena_top) {
      if (blocks_.empty())
        return std::nullopt;
      int tail_idx = static_cast<int>(blocks_.size()) - 1;
      if (blocks_[tail_idx].offset + blocks_[tail_idx].size != arena_top)
        return std::nullopt;

      size_t aligned = AlignUpSize(blocks_[tail_idx].offset, alignment);
      if (aligned >= arena_top)
        return std::nullopt;

      FreeBlock blk = blocks_[tail_idx];
      size_t head = aligned - blk.offset;

      blocks_.erase(blocks_.begin() + tail_idx);
      if (head) {
        InsertBlock(blk.offset, head);
      }
      return aligned;
    }

    void Free(size_t offset, size_t size) {
      if (size == 0)
        return;
      InsertBlock(offset, size);
    }

  private:
    // Insert a block at the correct sorted position and merge with adjacent
    // neighbours so the sorted-and-coalesced invariant is preserved.
    void InsertBlock(size_t offset, size_t size) {
      FreeBlock entry{offset, size};
      auto it = std::lower_bound(
          blocks_.begin(), blocks_.end(), offset,
          [](const FreeBlock &b, size_t off) { return b.offset < off; });
      it = blocks_.insert(it, entry);

      // Merge with the next neighbour.
      auto next = std::next(it);
      if (next != blocks_.end() && it->offset + it->size >= next->offset) {
        size_t merged_end =
            std::max(it->offset + it->size, next->offset + next->size);
        it->size = merged_end - it->offset;
        blocks_.erase(next);
      }
      // Merge with the previous neighbour.
      if (it != blocks_.begin()) {
        auto prev = std::prev(it);
        if (prev->offset + prev->size >= it->offset) {
          size_t merged_end =
              std::max(prev->offset + prev->size, it->offset + it->size);
          prev->size = merged_end - prev->offset;
          blocks_.erase(it);
        }
      }
    }

    // Remove blocks_[idx], allocate `need` bytes at the aligned offset
    // within it, and return any head/tail fragments to the free list.
    size_t CarveBlock(int idx, size_t need, size_t alignment) {
      FreeBlock blk = blocks_[idx];
      blocks_.erase(blocks_.begin() + idx);

      size_t aligned = AlignUpSize(blk.offset, alignment);
      size_t head = aligned - blk.offset;
      size_t tail = blk.size - head - need;

      // InsertBlock uses lower_bound + coalesce, so insertion order is
      // irrelevant for correctness.
      if (tail)
        InsertBlock(aligned + need, tail);
      if (head)
        InsertBlock(blk.offset, head);
      return aligned;
    }

    std::vector<FreeBlock> blocks_;
  };

  struct ActiveInterval {
    int end{0};
    size_t offset{0};
    size_t size{0};
    const VarNode *var{nullptr};
    bool operator>(const ActiveInterval &other) const {
      return end > other.end;
    }
  };

  static ArenaPlan LinearScanPack(std::vector<Interval> intervals) {
    // Process intervals in program order so lifetimes correspond to the
    // linearised CFG.
    std::sort(intervals.begin(), intervals.end(),
              [](const Interval &lhs, const Interval &rhs) {
                if (lhs.start != rhs.start) {
                  return lhs.start < rhs.start;
                }
                if (lhs.size_bytes != rhs.size_bytes) {
                  return lhs.size_bytes > rhs.size_bytes;
                }
                return lhs.var->name_hint < rhs.var->name_hint;
              });

    std::priority_queue<ActiveInterval, std::vector<ActiveInterval>,
                        std::greater<ActiveInterval>>
        active;
    FreeList freelist;
    size_t arena_top = 0;
    std::unordered_map<const VarNode *, size_t> offsets;

    auto retire = [&](int pc) {
      while (!active.empty() && active.top().end <= pc) {
        const ActiveInterval top = active.top();
        active.pop();
        freelist.Free(top.offset, top.size);
      }
    };

    for (const Interval &interval : intervals) {
      retire(interval.start);
      size_t offset = 0;
      // 1) Reuse a fully fitting free block (best-fit).
      // 2) Extend the tail free block that touches arena_top.
      // 3) Bump-allocate at arena_top (reclaim alignment gap).
      if (auto slot =
              freelist.Allocate(interval.size_bytes, interval.alignment)) {
        offset = slot.value();
      } else if (auto tail_slot = freelist.AllocateFromTail(
                     interval.size_bytes, interval.alignment, arena_top)) {
        offset = tail_slot.value();
        arena_top = offset + interval.size_bytes;
      } else {
        offset = AlignUpSize(arena_top, interval.alignment);
        // Reclaim the alignment gap [arena_top, offset) so future small
        // allocations can reuse it.
        if (offset > arena_top) {
          freelist.Free(arena_top, offset - arena_top);
        }
        arena_top = offset + interval.size_bytes;
      }
      active.push(ActiveInterval{interval.end, offset, interval.size_bytes,
                                 interval.var});
      offsets[interval.var] = offset;
    }

    return ArenaPlan{arena_top, std::move(offsets)};
  }

  PrimExpr AlignPrimExpr(const PrimExpr &value, int alignment) const {
    if (alignment <= 1) {
      return value;
    }
    DataType dtype = value.dtype();
    ICHECK(dtype.is_int() || dtype.is_uint())
        << "Expected integer dtype for alignment, but got " << dtype;
    PrimExpr align_expr = make_const(dtype, alignment);
    PrimExpr adjust = make_const(dtype, alignment - 1);
    return indexdiv(value + adjust, align_expr) * align_expr;
  }

  // Event entry in liveness analysis
  struct EventEntry {
    // variables we generate
    std::vector<const VarNode *> gen;
    // variables we kill
    std::vector<const VarNode *> kill;
  };

  /*!
   * \brief Liveness analysis to find gen and kill point of each variable.
   * \param seq the linear pattern of storage access
   */
  void LivenessAnalysis(
      const std::vector<StmtEntry> &seq,
      const std::unordered_map<const Object *, StmtAttr> &stmt_attrs) {
    // find kill point, do a reverse linear scan.
    std::unordered_set<const VarNode *> touched;
    for (size_t i = seq.size(); i != 0; --i) {
      const StmtEntry &s = seq[i - 1];
      for (const VarNode *buffer : s.touched) {
        if (!touched.count(buffer)) {
          touched.insert(buffer);
          event_map_[s.stmt].kill.push_back(buffer);
        }
      }
    }
    // find gen point, do forward scan
    touched.clear();
    for (size_t i = 0; i < seq.size(); ++i) {
      int64_t offset = seq[i].scope_pair_offset;
      if (offset < 0)
        continue;
      const StmtEntry &s = seq[i + offset];
      for (const VarNode *buffer : s.touched) {
        if (!touched.count(buffer)) {
          touched.insert(buffer);
          event_map_[s.stmt].gen.push_back(buffer);
        }
      }
    }

    if (verbose_) {
      std::vector<const Object *> stmt_keys;
      for (const auto &stmt_entry : seq) {
        auto stmt = stmt_entry.stmt;
        if (std::find(stmt_keys.begin(), stmt_keys.end(), stmt) ==
            stmt_keys.end()) {
          stmt_keys.push_back(stmt);
        }
      }
      LOG(DEBUG) << "Before reorder kill points, Liveness Analysis Results for "
                 << (is_dynamic_ ? "Dynamic" : "Static") << " Shared Memory:";
      for (const auto &stmt_key : stmt_keys) {
        auto it = event_map_.find(stmt_key);
        if (it == event_map_.end())
          continue;

        const EventEntry &entry = it->second;
        if (entry.gen.empty() && entry.kill.empty())
          continue;
        ICHECK(stmt_attrs.count(stmt_key))
            << "stmt_key = " << stmt_key->GetTypeKey();
        auto level = stmt_attrs.at(stmt_key).level;
        LOG(DEBUG) << "  Statement: " << stmt_key->GetTypeKey()
                   << " (scope_level: " << level << ")";

        std::stringstream gen_vars_ss;
        bool x_generated = false;
        for (const VarNode *var : entry.gen) {
          gen_vars_ss << var->name_hint << " ";
          if (var->name_hint == "x") {
            x_generated = true;
          }
        }
        if (!entry.gen.empty()) {
          std::string gen_log_msg = "    GEN: " + gen_vars_ss.str();
          if (x_generated) {
            gen_log_msg += " <-- Buffer 'x' generated";
          }
          LOG(DEBUG) << gen_log_msg;
        }

        std::stringstream kill_vars_ss;
        bool x_killed = false;
        for (const VarNode *var : entry.kill) {
          kill_vars_ss << var->name_hint << " ";
          if (var->name_hint == "x") {
            x_killed = true;
          }
        }
        if (!entry.kill.empty()) {
          std::string kill_log_msg = "    KILL: " + kill_vars_ss.str();
          if (x_killed) {
            kill_log_msg += " <-- Buffer 'x' killed";
          }
          LOG(DEBUG) << kill_log_msg;
        }
      }
      LOG(DEBUG) << "End of Liveness Analysis Results.";
    }

    // Reorder kill points:
    // For each buffer, if its kill statement is at a deeper scope level than
    // its gen statement, we need to move the kill point to the end of the gen
    // statement's scope level. This ensures proper memory deallocation at the
    // right scope boundary.
    std::vector<StmtEntry> gen_kill_seq;
    for (const auto &stmt_entry : seq) {
      // if has gen and kill, add to gen_kill_seq
      if (!event_map_[stmt_entry.stmt].gen.empty() ||
          !event_map_[stmt_entry.stmt].kill.empty()) {
        gen_kill_seq.push_back(stmt_entry);
      }
    }

    // Pending kill insertions are deferred until after the per-event loop
    // below: ``event_map_[last_stmt_at_level].kill.push_back(...)`` may
    // target the very same vector we are currently iterating, in which case
    // the push_back can reallocate the underlying storage and invalidate
    // ``it``. MSVC's debug iterator verification catches this on the next
    // ``it != event.kill.end()`` check ("vector iterators incompatible");
    // release builds silently dereference freed memory. Buffering the
    // push-backs and applying them later removes the aliasing entirely.
    std::vector<std::pair<const Object *, const VarNode *>>
        pending_kill_inserts;

    for (auto &event_pair : event_map_) {
      const Object *stmt = event_pair.first;
      EventEntry &event = event_pair.second;

      // Skip if no kill points to process
      if (event.kill.empty())
        continue;

      // Get scope level of current statement
      ICHECK(stmt_attrs.count(stmt));
      int kill_level = stmt_attrs.at(stmt).level;

      std::unordered_set<const VarNode *> visited_buffers;

      // For each killed buffer, find its gen statement and check scope levels
      for (auto it = event.kill.begin(); it != event.kill.end();) {
        const VarNode *buffer = *it;
        bool found_gen = false;
        int gen_level = 0;

        // Find the gen statement for this buffer
        for (const auto &gen_pair : event_map_) {
          const auto &gen_event = gen_pair.second;
          if (std::find(gen_event.gen.begin(), gen_event.gen.end(), buffer) !=
              gen_event.gen.end()) {
            found_gen = true;
            gen_level = stmt_attrs.at(gen_pair.first).level;
            break;
          }
        }

        if (found_gen && kill_level > gen_level) {
          if (visited_buffers.count(buffer)) {
            ++it;
            continue;
          }
          // Need to move kill point - remove from current event
          it = event.kill.erase(it);

          // Find the last statement at gen_level and add kill point there
          // Find the last statement at gen_level in the sequence
          const Object *last_stmt_at_level = nullptr;
          auto stmt_it = gen_kill_seq.begin();
          for (; stmt_it != gen_kill_seq.end(); ++stmt_it) {
            if (stmt_it->stmt == stmt) {
              break;
            }
          }
          // start from current statement and find the last statement at
          // gen_level

          for (; stmt_it != gen_kill_seq.end(); ++stmt_it) {
            auto next_it = stmt_it + 1;
            if (next_it == gen_kill_seq.end() ||
                stmt_attrs.at(next_it->stmt).level == gen_level) {
              last_stmt_at_level = stmt_it->stmt;
              break;
            }
          }
          if (last_stmt_at_level) {
            // Defer: pushing into event.kill (the vector ``it`` iterates) or
            // into any other event.kill while the outer ``event_map_`` range
            // loop is live can invalidate iterators / dangling references.
            pending_kill_inserts.emplace_back(last_stmt_at_level, buffer);
            visited_buffers.insert(buffer);
          }
        } else {
          ++it;
        }
      }
    }

    // Apply deferred kill insertions now that no iterator into ``event_map_``
    // / ``event.kill`` is live.
    for (const auto &insert : pending_kill_inserts) {
      event_map_[insert.first].kill.push_back(insert.second);
    }

    std::vector<const Object *> stmt_keys;
    for (const auto &stmt_entry : seq) {
      auto stmt = stmt_entry.stmt;
      if (std::find(stmt_keys.begin(), stmt_keys.end(), stmt) ==
          stmt_keys.end()) {
        stmt_keys.push_back(stmt);
      }
    }

    if (verbose_) {
      LOG(DEBUG) << "Liveness Analysis Results for "
                 << (is_dynamic_ ? "Dynamic" : "Static") << " Shared Memory:";
      for (const auto &stmt_key : stmt_keys) {
        auto it = event_map_.find(stmt_key);
        if (it == event_map_.end())
          continue;

        const EventEntry &entry = it->second;
        if (entry.gen.empty() && entry.kill.empty())
          continue;
        ICHECK(stmt_attrs.count(stmt_key))
            << "stmt_key = " << stmt_key->GetTypeKey();
        auto level = stmt_attrs.at(stmt_key).level;
        LOG(DEBUG) << "  Statement: " << stmt_key->GetTypeKey()
                   << " (scope_level: " << level << ")";

        std::stringstream gen_vars_ss;
        bool x_generated = false;
        for (const VarNode *var : entry.gen) {
          gen_vars_ss << var->name_hint << " ";
          if (var->name_hint == "x") {
            x_generated = true;
          }
        }
        if (!entry.gen.empty()) {
          std::string gen_log_msg = "    GEN: " + gen_vars_ss.str();
          if (x_generated) {
            gen_log_msg += " <-- Buffer 'x' generated";
          }
          LOG(DEBUG) << gen_log_msg;
        }

        std::stringstream kill_vars_ss;
        bool x_killed = false;
        for (const VarNode *var : entry.kill) {
          kill_vars_ss << var->name_hint << " ";
          if (var->name_hint == "x") {
            x_killed = true;
          }
        }
        if (!entry.kill.empty()) {
          std::string kill_log_msg = "    KILL: " + kill_vars_ss.str();
          if (x_killed) {
            kill_log_msg += " <-- Buffer 'x' killed";
          }
          LOG(DEBUG) << kill_log_msg;
        }
      }
      LOG(DEBUG) << "End of Liveness Analysis Results.";
    }
  }

  /*!
   * \brief Memory plan algorithm
   * \param seq the linear pattern of storage access
   * \param alloc_info
   */
  void
  PlanMemory(const std::vector<StmtEntry> &seq,
             const std::unordered_map<const Object *, StmtAttr> &stmt_attrs) {
    buffer_byte_offsets_.clear();
    (void)stmt_attrs;

    if (shmem_allocs_.empty()) {
      merged_alloc_size_ = make_const(DataType::Int(64), 0);
      return;
    }

    // Discover the first and last touch for every allocation.
    std::unordered_map<const VarNode *, int> start_index;
    std::unordered_map<const VarNode *, int> end_index;

    for (size_t i = 0; i < seq.size(); ++i) {
      auto it = event_map_.find(seq[i].stmt);
      if (it == event_map_.end())
        continue;
      for (const VarNode *var : it->second.gen) {
        start_index.emplace(var, static_cast<int>(i));
      }
      for (const VarNode *var : it->second.kill) {
        end_index[var] = std::max(end_index[var], static_cast<int>(i) + 1);
      }
    }

    const int seq_len = static_cast<int>(seq.size());
    for (const auto &kv : start_index) {
      if (!end_index.count(kv.first)) {
        end_index[kv.first] = seq_len;
      }
    }

    // Create a sorted vector of keys from shmem_allocs_ for deterministic
    // iteration
    std::vector<const VarNode *> sorted_vars;
    sorted_vars.reserve(shmem_allocs_.size());
    for (const auto &kv : shmem_allocs_) {
      sorted_vars.push_back(kv.first);
    }
    std::sort(sorted_vars.begin(), sorted_vars.end(),
              [](const VarNode *a, const VarNode *b) {
                return a->name_hint < b->name_hint;
              });

    std::vector<BufInfo> buf_infos;
    buf_infos.reserve(shmem_allocs_.size());
    // Build a BufInfo for all allocations that participate in liveness.
    for (const VarNode *var : sorted_vars) {
      auto start_it = start_index.find(var);
      if (start_it == start_index.end()) {
        continue;
      }

      BufInfo info;
      info.var = var;
      info.name = var->name_hint;
      info.start = start_it->second;
      info.end = std::max(end_index[var], info.start + 1);
      info.alignment = align_bytes_;
      auto align_it = shmem_alignment_map_.find(var);
      if (align_it != shmem_alignment_map_.end()) {
        info.alignment = std::max(info.alignment, align_it->second);
      }

      const AllocBufferNode *alloc = shmem_allocs_.at(var);
      PrimExpr size_expr = GetBufferStorageSizeBytes(alloc->buffer);
      info.size_dtype = size_expr.dtype();
      info.size_expr = size_expr;

      auto const_size = GetRef<AllocBuffer>(alloc).ConstantAllocationSize();
      if (const_size.has_value()) {
        info.const_size_bytes = GetBufferStorageSizeBytes(
            static_cast<int64_t>(const_size.value()), alloc->buffer->dtype);
      }

      buf_infos.push_back(std::move(info));
    }

    // Stable order so the later passes have deterministic behaviour.
    std::sort(buf_infos.begin(), buf_infos.end(),
              [](const BufInfo &a, const BufInfo &b) {
                if (a.start != b.start)
                  return a.start < b.start;
                if (a.end != b.end)
                  return a.end < b.end;
                return a.name < b.name;
              });

    std::vector<Interval> intervals;
    intervals.reserve(buf_infos.size());
    for (const BufInfo &info : buf_infos) {
      if (!info.const_size_bytes.has_value())
        continue;
      // Only constant-sized buffers participate in the arena packing because
      // dynamic sizes must be placed sequentially later.
      Interval interval;
      interval.start = info.start;
      interval.end = info.end;
      interval.size_bytes = static_cast<size_t>(
          std::max<int64_t>(0, info.const_size_bytes.value()));
      interval.alignment = info.alignment;
      interval.var = info.var;
      intervals.push_back(interval);
    }

    ArenaPlan plan = LinearScanPack(std::move(intervals));
    size_t arena_size_const = plan.arena_size;

    if (verbose_) {
      LOG(DEBUG) << "ArenaPlan (constant buffers): arena_size="
                 << arena_size_const;
      for (const auto &kv : plan.offsets) {
        const VarNode *var = kv.first;
        LOG(DEBUG) << "  " << var->name_hint << " -> offset=" << kv.second;
      }
    }

    // Cursor tracks the running byte offset within the merged arena.
    DataType offset_dtype =
        buf_infos.empty() ? DataType::Int(32) : buf_infos.front().size_dtype;
    PrimExpr total_size = make_const(offset_dtype, 0);
    PrimExpr cursor = AlignPrimExpr(
        make_const(offset_dtype, static_cast<int64_t>(arena_size_const)),
        align_bytes_);

    auto CastToOffset = [&](PrimExpr expr) -> PrimExpr {
      if (expr.dtype() == offset_dtype) {
        return expr;
      }
      return cast(offset_dtype, expr);
    };

    for (const BufInfo &info : buf_infos) {
      PrimExpr offset_expr;
      auto it = plan.offsets.find(info.var);
      if (it != plan.offsets.end()) {
        offset_expr =
            make_const(offset_dtype, static_cast<int64_t>(it->second));
      } else {
        // Dynamic-sized buffers are appended after the constant arena.
        cursor = AlignPrimExpr(cursor, info.alignment);
        PrimExpr size_expr = CastToOffset(info.size_expr);
        offset_expr = cursor;
        cursor = offset_expr + size_expr;
      }

      buffer_byte_offsets_[info.var] = offset_expr;
      PrimExpr buf_end = offset_expr + CastToOffset(info.size_expr);
      total_size = max(total_size, buf_end);
    }

    merged_alloc_size_ = buf_infos.empty()
                             ? make_const(offset_dtype, 0)
                             : AlignPrimExpr(total_size, align_bytes_);

    bool overlap_detected = false;

    if (verbose_) {
      LOG(DEBUG) << "Memory Allocation Plan for "
                 << (is_dynamic_ ? "Dynamic" : "Static") << " Shared Memory:";
      LOG(DEBUG) << "  Total Merged Size (aligned): " << merged_alloc_size_;
      for (const BufInfo &info : buf_infos) {
        const PrimExpr &offset = buffer_byte_offsets_.at(info.var);
        LOG(DEBUG) << "    Buffer: " << info.name << " start=" << info.start
                   << " end=" << info.end << " alignment=" << info.alignment
                   << " offset=" << offset << " size=" << info.size_expr;
      }
      // Sanity check for overlapping constant buffers.
      for (size_t i = 0; i < buf_infos.size(); ++i) {
        const BufInfo &a = buf_infos[i];
        auto a_off_imm = buffer_byte_offsets_.at(a.var).as<IntImmNode>();
        if (!a.const_size_bytes.has_value() || a_off_imm == nullptr)
          continue;
        int64_t a_off = a_off_imm->value;
        int64_t a_end = a_off + a.const_size_bytes.value();
        for (size_t j = i + 1; j < buf_infos.size(); ++j) {
          const BufInfo &b = buf_infos[j];
          auto b_off_imm = buffer_byte_offsets_.at(b.var).as<IntImmNode>();
          if (!b.const_size_bytes.has_value() || b_off_imm == nullptr)
            continue;
          bool live_overlap = !(a.end <= b.start || b.end <= a.start);
          if (!live_overlap)
            continue;
          int64_t b_off = b_off_imm->value;
          int64_t b_end = b_off + b.const_size_bytes.value();
          bool mem_overlap = !(a_end <= b_off || b_end <= a_off);
          if (mem_overlap) {
            overlap_detected = true;
            LOG(WARNING) << "Buffer overlap detected between " << a.name
                         << " and " << b.name << " (lifetime overlap with "
                         << "offset ranges [" << a_off << ", " << a_end
                         << ") and [" << b_off << ", " << b_end << ")).";
          }
        }
      }
    }

    if (overlap_detected) {
      LOG(WARNING) << "Detected overlapping constant buffers; falling back to "
                   << "sequential allocation without reuse.";
      buffer_byte_offsets_.clear();
      // In the fallback path we simply lay buffers out sequentially.
      PrimExpr new_cursor = make_const(offset_dtype, 0);
      PrimExpr new_total = make_const(offset_dtype, 0);
      for (const BufInfo &info : buf_infos) {
        new_cursor = AlignPrimExpr(new_cursor, info.alignment);
        PrimExpr size_expr = CastToOffset(info.size_expr);
        buffer_byte_offsets_[info.var] = new_cursor;
        PrimExpr buf_end = new_cursor + size_expr;
        new_total = max(new_total, buf_end);
        new_cursor = buf_end;
      }
      merged_alloc_size_ = buf_infos.empty()
                               ? make_const(offset_dtype, 0)
                               : AlignPrimExpr(new_total, align_bytes_);
    }
  }

  // Whether enable dynamic analysis.
  bool is_dynamic_{true};

  // Whether enable verbose logging.
  bool verbose_{false};
  // The alignment bytes for the merged buffer
  int align_bytes_{16};
  // The var for the merged buffer
  Var merged_buf_var_{"buf_dyn_shmem",
                      PointerType(PrimType(DataType::UInt(8)), "shared.dyn")};
  // The mapping from the original buffer var to its allocate
  std::unordered_map<const VarNode *, const AllocBufferNode *> shmem_allocs_;
  // The size of the merged buffer
  PrimExpr merged_alloc_size_{0};
  // The mapping from the original buffer var to its offset in the merged buffer
  std::unordered_map<const VarNode *, PrimExpr> buffer_byte_offsets_;
  // The mapping from the original buffer objects to their location in the
  // merged buffer.
  std::unordered_map<const BufferNode *, Buffer> buffer_remap_;
  // The flag indicating whether the merged buffer has been allocated
  bool allocated_{false};
  // Locations of free ops.
  std::unordered_map<const Object *, EventEntry> event_map_;
  // The mapping of buffer bytes alignment
  std::unordered_map<const VarNode *, int> shmem_alignment_map_;
  // Whether to preserve original buffer vars as handle aliases of the merged
  // allocation. Some backends, such as WebGPU, cannot print handle-valued Bind
  // nodes and use the direct merged-buffer rewrite path instead.
  bool preserve_aliases_{true};
};

Stmt MergeSharedMemoryAllocations(Stmt stmt, bool merge_static_smem,
                                  bool enable_aggressive_merge,
                                  int align_bytes = 16, bool verbose = false,
                                  bool preserve_aliases = true,
                                  bool disable_reuse = false,
                                  const std::unordered_map<std::string, int>
                                      &explicit_alignments_by_name = {}) {
  AllocateCollector collector;
  collector(stmt);
  // The kSmemAlignmentMap attribute is keyed by buffer-var name (names are
  // stable across the pass pipeline while Var nodes may be rebuilt); resolve
  // to the VarNodes of the collected allocations. Names of distinct shared
  // allocations are unique within a kernel, and a collision could only
  // over-align.
  auto resolve =
      [&](const std::unordered_map<const VarNode *, const AllocBufferNode *>
              &allocs) {
        std::unordered_map<const VarNode *, int> resolved;
        for (const auto &[var, alloc] : allocs) {
          auto it =
              explicit_alignments_by_name.find(std::string(var->name_hint));
          if (it != explicit_alignments_by_name.end()) {
            resolved[var] = it->second;
          }
        }
        return resolved;
      };
  if (collector.dyn_shmem_allocs_.size() > 1) {
    SharedMemoryRewriter rewriter(collector.dyn_shmem_allocs_, true, verbose,
                                  align_bytes, preserve_aliases);
    rewriter.PlanReuse(stmt, true,
                       disable_reuse ? false : enable_aggressive_merge, false,
                       disable_reuse, resolve(collector.dyn_shmem_allocs_));
    stmt = rewriter(std::move(stmt));
  }
  if (merge_static_smem && collector.static_shmem_allocs_.size() > 1) {
    SharedMemoryRewriter rewriter(collector.static_shmem_allocs_, false,
                                  verbose, align_bytes, preserve_aliases);
    rewriter.PlanReuse(stmt, false,
                       disable_reuse ? false : enable_aggressive_merge, false,
                       disable_reuse, resolve(collector.static_shmem_allocs_));
    stmt = rewriter(std::move(stmt));
  }
  return stmt;
}

using namespace tirx::transform;

namespace transform {

Pass MergeSharedMemoryAllocations(bool enable_aggressive_merge = false,
                                  int align_bytes = 16,
                                  bool disable_reuse = false) {
  auto pass_func = [enable_aggressive_merge, align_bytes, disable_reuse](
                       PrimFunc f, const IRModule &m, PassContext ctx) {
    bool merge_static_smem =
        ctx->GetConfig<Bool>("tirx.merge_static_smem", Bool(false)).value();
    bool debug_merge_shared_memory_allocations =
        ctx->GetConfig<Bool>(kDebugMergeSharedMemoryAllocations, Bool(false))
            .value();
    bool preserve_aliases = true;
    if (auto target = f->GetAttr<Target>(tvm::attr::kTarget)) {
      preserve_aliases = target.value()->kind->name != "webgpu";
    }
    // Per-buffer alignment requirements recorded by op lowering
    // (swizzle-dependent TMA/MMA constraints), propagated onto the device
    // kernel by SplitHostDevice.
    std::unordered_map<std::string, int> explicit_alignments;
    if (auto opt = f->GetAttr<Map<String, IntImm>>(kSmemAlignmentMap)) {
      for (const auto &[name, align] : opt.value()) {
        explicit_alignments[std::string(name)] = static_cast<int>(align->value);
      }
    }
    auto *n = f.CopyOnWrite();
    n->body = tl::MergeSharedMemoryAllocations(
        std::move(n->body), merge_static_smem, enable_aggressive_merge,
        align_bytes, debug_merge_shared_memory_allocations, preserve_aliases,
        disable_reuse, explicit_alignments);
    return f;
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.MergeSharedMemoryAllocations",
                            {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.MergeSharedMemoryAllocations",
                        MergeSharedMemoryAllocations);
}

} // namespace transform
} // namespace tl
} // namespace tvm
