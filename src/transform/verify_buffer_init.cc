/*!
 * \file verify_buffer_init.cc
 *
 * Warn when a non-global-scope buffer is read before anything writes it.
 *
 * Reading a shared-memory or register buffer that nothing has written yields
 * whatever those locations last held. That is undefined behaviour: it can
 * silently produce correct results on one architecture and NaN on another
 * (see issue #2936). This pass reports it at compile time.
 *
 * The analysis is deliberately imprecise in one direction: a write anywhere
 * earlier in execution order counts, even under a conditional the read is not
 * guarded by. It detects "nothing writes this buffer at all", and nothing
 * finer. That keeps false positives rare enough for the check to be on by
 * default.
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/analysis.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/location.h>
#include <tvm/ir/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/abi.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <exception>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../op/builtin.h"
#include "../op/gemm.h"
#include "../op/gemm_sp.h"
#include "../op/operator.h"
#include "span_utils.h"
#include "support/prim_expr_utils.h"

namespace tvm::tl {

using namespace tirx;
using namespace ffi;

namespace {

/*!
 * \brief Scopes this check does not report.
 *
 * Global memory is the caller's responsibility. Barrier scopes hold mbarrier
 * state established by intrinsics the pass does not model, and reading them
 * before any visible write is normal (cf. inject_pipeline.cc).
 */
bool IsExemptScope(const String &scope) {
  return scope == "global" || scope == "shared.barrier" ||
         scope == "shared.cluster_barrier";
}

/*!
 * \brief Whether reads of this scope must ignore source order.
 *
 * Shared memory is written by one group of threads and read by another, with
 * correctness established by barriers rather than by program order. A
 * warp-specialized kernel routinely places the producer branch after the
 * consumer branch in the body, so "written earlier in the body" says nothing
 * about what has run. Per-thread storage has no such excuse: source order is
 * that thread's execution order.
 */
bool IsCrossThreadScope(const String &scope) {
  const std::string s = scope;
  return s.rfind("shared", 0) == 0;
}

/*! \brief Parse a call as a tile op, or return null if it cannot be. */
TileOperator TryParseOperator(const Call &call) {
  try {
    return ParseOperator(call);
  } catch (const std::exception &) {
    return TileOperator();
  }
}

/*! \brief Whether this call is a tile op, however well-formed. */
bool IsTileOpCall(const CallObj *op) {
  auto opt_op = op->op.as<Op>();
  if (!opt_op.has_value()) {
    return false;
  }
  const std::string name = opt_op.value()->name;
  return name.rfind("tl.tileop.", 0) == 0;
}

/*! \brief Whether this call may write through one of its arguments.
 *
 * A pure op only reads what it is given, so its TensorLoad arguments are
 * ordinary reads. Anything at kUpdateState (== kOpaque) or beyond may write,
 * as may an op that never registered an effect kind, or a call to something
 * other than an Op at all.
 */
bool MayWriteThroughArgs(const CallObj *op) {
  static const auto effect_map = Op::GetAttrMap(tvm::op_attr::kCallEffectKind);
  auto opt_op = op->op.as<Op>();
  if (!opt_op.has_value()) {
    return true;
  }
  Op call_op = opt_op.value();
  if (!effect_map.count(call_op)) {
    return true;
  }
  return effect_map[call_op] >= CallEffectKind::kUpdateState;
}

/*! \brief Whether a buffer reaching this call may be written by it. */
bool EscapesThroughArgs(const CallObj *op) {
  return op->op.same_as(tirx::address_of_op()) ||
         op->op.same_as(tl::tvm_access_ptr()) ||
         op->op.same_as(tl::access_ptr()) ||
         op->op.same_as(tirx::call_extern_op()) || IsTileOpCall(op) ||
         MayWriteThroughArgs(op);
}

/*!
 * \brief Report every buffer variable an uninterpretable call may write.
 *
 * A buffer whose pointer escapes into an opaque call may be written by it.
 * Assuming it is written trades recall for precision, which is the trade this
 * check is built on. The two walks below both route through here, so their
 * notions of what a call may write cannot drift apart.
 */
template <typename F>
void ForEachOpaqueWrite(const CallObj *op, const F &record) {
  if (op->op.same_as(tirx::address_of_op())) {
    if (!op->args.empty()) {
      if (const auto *load = op->args[0].as<TensorLoadObj>()) {
        if (auto tv = load->source.as<Var>()) {
          record(tv.value());
        }
      }
    }
    return;
  }
  if (op->op.same_as(tirx::tensor_data_ptr_op())) {
    if (!op->args.empty()) {
      if (auto tv = op->args[0].as<Var>()) {
        record(tv.value());
      }
    }
    return;
  }
  if (op->op.same_as(tl::access_ptr())) {
    // access_ptr(base_load, extent, rw_mask)
    if (op->args.size() >= 3) {
      if (auto mask_expr = op->args[2].as<PrimExpr>()) {
        if (GetConservativeAccessMask(mask_expr.value()) & kAccessWrite) {
          if (const auto *load = op->args[0].as<TensorLoadObj>()) {
            if (auto tv = load->source.as<Var>()) {
              record(tv.value());
            }
          }
        }
      }
    }
    return;
  }
  if (op->op.same_as(tl::tvm_access_ptr())) {
    // args: [type_hint, data_expr, offset, extent, rw_mask]
    if (op->args.size() >= 5) {
      if (auto mask_expr = op->args[4].as<PrimExpr>()) {
        if (GetConservativeAccessMask(mask_expr.value()) & kAccessWrite) {
          if (const auto *var = op->args[1].as<VarObj>()) {
            record(GetRef<Var>(var));
          } else if (const auto *call = op->args[1].as<CallObj>()) {
            ForEachOpaqueWrite(call, record);
          }
        }
      }
    }
    return;
  }
  for (const Expr &arg : op->args) {
    if (const auto *var = arg.as<VarObj>()) {
      if (var->ty.as<TensorTypeObj>() != nullptr || IsHandleType(var->ty)) {
        record(GetRef<Var>(var));
      }
    } else if (const auto *load = arg.as<TensorLoadObj>()) {
      if (auto tv = load->source.as<Var>()) {
        record(tv.value());
      }
    } else if (const auto *reg = arg.as<TensorRegionObj>()) {
      if (auto tv = reg->source.as<Var>()) {
        record(tv.value());
      }
    } else if (const auto *call = arg.as<CallObj>()) {
      // Nested address_of / tensor_data_ptr / tvm_access_ptr inside an extern
      // argument list.
      ForEachOpaqueWrite(call, record);
    }
  }
}

/*! \brief Collects every buffer a function potentially writes.
 *
 * Records which node performed each write so that a read can discount the
 * reading operation's own write: a gemm that accumulates into an otherwise
 * untouched buffer must still be reported.
 */
struct PotentialWriteCollector : public StmtExprVisitor {
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  std::unordered_map<const VarObj *, std::vector<const Object *>> writers;

  void Record(const Var &var, const Object *writer) {
    writers[var.get()].push_back(writer);
  }

  Optional<VisitInterrupt> Visit_(const TensorStoreObj *op) final {
    if (auto tv = op->dest.as<Var>()) {
      Record(tv.value(), op);
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const CallObj *op) final {
    if (op->op.same_as(tirx::masked_store_op()) && !op->args.empty()) {
      if (auto tv = op->args[0].as<Var>()) {
        Record(tv.value(), op);
      }
    }
    if (TileOperator tile_op = TryParseOperator(GetRef<Call>(op));
        tile_op.defined()) {
      for (const TensorRegion &region : tile_op->GetAccessRegions().writes) {
        if (auto tv = region->source.as<Var>()) {
          Record(tv.value(), op);
        }
      }
      return std::nullopt;
    }
    if (EscapesThroughArgs(op)) {
      ForEachOpaqueWrite(op, [&](const Var &var) { Record(var, op); });
    }
    return StmtExprVisitor::Visit_(op);
  }
};

struct BufferInitVerifier : public StmtExprVisitor {
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  /*! \brief Which remedy the warning should suggest. */
  enum class Kind { kGeneric, kGemmAccum };

  struct Report {
    TensorVar buffer;
    Location loc;
    Kind kind;
  };

  std::vector<Report> reports_;
  std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual> written_;
  /*! \brief Buffers the caller established, written by no node here. */
  std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual> params_;
  std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual> reported_;
  std::unordered_map<const VarObj *, std::vector<const Object *>>
      potential_writers_;
  Location current_loc_{UnknownLoc()};
  /*! \brief The store whose subexpressions are being visited, if any. */
  const Object *active_store_ = nullptr;

  /*! \brief Treat every parameter tensor as written by the caller.
   *
   * Recorded separately as well: the caller is not a node in this body, so a
   * cross-thread scope asking who else writes the buffer would never find it.
   */
  void SeedParams(const tirx::Function &f) {
    for (const Var &param : f->params) {
      if (param->ty.as<TensorTypeObj>() != nullptr || IsHandleType(param->ty)) {
        written_.insert(param);
        params_.insert(param);
      }
    }
  }

  /*! \brief Record what the whole function potentially writes. */
  void CollectPotentialWrites(const tirx::Function &f) {
    auto collector = ffi::make_object<PotentialWriteCollector>();
    collector->Visit(f->body);
    potential_writers_ = std::move(collector->writers);
  }

  /*! \brief Whether some node other than \p reader writes \p var. */
  bool WrittenByAnotherNode(const Var &var, const Object *reader) const {
    auto it = potential_writers_.find(var.get());
    if (it == potential_writers_.end()) {
      return false;
    }
    for (const Object *writer : it->second) {
      if (writer != reader) {
        return true;
      }
    }
    return false;
  }

  /*! \brief Record a read, reporting it if nothing has written the buffer.
   *
   * Each buffer is reported at most once, however many times it is read.
   */
  void CheckRead(const TensorVar &buffer, Kind kind = Kind::kGeneric,
                 const Object *reader = nullptr) {
    const String scope = buffer.scope().name();
    if (IsExemptScope(scope)) {
      return;
    }
    const Var &var = buffer;
    if (reported_.count(var)) {
      return;
    }
    // A parameter arrives written whatever its scope; only buffers the body
    // has to establish itself go through the scope-dependent question.
    const bool satisfied =
        params_.count(var) > 0 ||
        (IsCrossThreadScope(scope) ? WrittenByAnotherNode(var, reader)
                                   : written_.count(var) > 0);
    if (satisfied) {
      return;
    }
    reported_.insert(var);
    reports_.push_back({buffer, current_loc_, kind});
  }

  Optional<VisitInterrupt> Visit_(const EvaluateObj *op) final {
    Location saved = current_loc_;
    if (ExtractSourceLoc(op->loc) != nullptr) {
      current_loc_ = op->loc;
    }
    auto intr = StmtExprVisitor::Visit_(op);
    current_loc_ = saved;
    return intr;
  }

  /*! \brief A direct store initializes, but only after it has been evaluated.
   *
   * The destination is recorded last, so `x[i] = x[i] + 1` reports x when
   * nothing wrote it earlier.
   */
  Optional<VisitInterrupt> Visit_(const TensorStoreObj *op) final {
    Location saved_loc = current_loc_;
    if (ExtractSourceLoc(op->loc) != nullptr) {
      current_loc_ = op->loc;
    }
    const Object *saved = active_store_;
    active_store_ = op;
    auto intr = StmtExprVisitor::Visit_(op);
    active_store_ = saved;
    current_loc_ = saved_loc;
    if (auto tv = op->dest.as<Var>()) {
      written_.insert(tv.value());
    }
    return intr;
  }

  Optional<VisitInterrupt> Visit_(const TensorLoadObj *op) final {
    // Discounting the enclosing store only affects loads of its own
    // destination; it is recorded as a writer of nothing else.
    if (auto tv = op->source.as<TensorVar>()) {
      CheckRead(tv.value(), Kind::kGeneric, active_store_);
    }
    return StmtExprVisitor::Visit_(op);
  }

  Optional<VisitInterrupt> Visit_(const CallObj *op) final {
    if (op->op.same_as(tirx::masked_load_op()) && !op->args.empty()) {
      if (auto tv = op->args[0].as<TensorVar>()) {
        CheckRead(tv.value(), Kind::kGeneric, active_store_);
      }
      return StmtExprVisitor::Visit_(op);
    }
    if (op->op.same_as(tirx::masked_store_op()) && !op->args.empty()) {
      const Object *saved = active_store_;
      active_store_ = op;
      auto intr = StmtExprVisitor::Visit_(op);
      active_store_ = saved;
      if (auto tv = op->args[0].as<Var>()) {
        written_.insert(tv.value());
      }
      return intr;
    }
    if (TileOperator tile_op = TryParseOperator(GetRef<Call>(op));
        tile_op.defined()) {
      VisitTileOp(tile_op, op);
      // Do not recurse. A tl.region argument wraps a TensorLoad that marks the
      // region, not a real read; visiting it would double-count and ignore the
      // op's own semantics.
      return std::nullopt;
    }
    if (EscapesThroughArgs(op)) {
      ForEachOpaqueWrite(op, [&](const Var &var) { written_.insert(var); });
      return std::nullopt;
    }
    return StmtExprVisitor::Visit_(op);
  }

  /*! \brief Check an op's definite reads, then apply its writes.
   *
   * Reads before writes, so a read-modify-write region (a gemm accumulating
   * into C) is reported when nothing wrote it earlier.
   */
  void VisitTileOp(const TileOperator &tile_op, const Object *reader) {
    // The analysis below is op-agnostic; this lookup only selects which remedy
    // the warning suggests.
    Optional<TensorVar> accum;
    if (const auto *gemm = tile_op.as<GemmNode>()) {
      accum = gemm->cRegion_->source.as<TensorVar>();
    } else if (const auto *gemm_sp = tile_op.as<GemmSPNode>()) {
      accum = gemm_sp->cRegion_->source.as<TensorVar>();
    }
    for (const TensorRegion &region : tile_op->GetReadBeforeWriteRegions()) {
      if (auto tv = region->source.as<TensorVar>()) {
        Kind kind = (accum.has_value() && tv.value().same_as(accum.value()))
                        ? Kind::kGemmAccum
                        : Kind::kGeneric;
        CheckRead(tv.value(), kind, reader);
      }
    }
    for (const TensorRegion &region : tile_op->GetAccessRegions().writes) {
      if (auto tv = region->source.as<Var>()) {
        written_.insert(tv.value());
      }
    }
  }

  /*! \brief Emit all findings as one aggregated warning. */
  void EmitReport() const {
    if (reports_.empty()) {
      return;
    }
    std::ostringstream os;
    os << "Buffer read before initialization: " << reports_.size()
       << " buffer(s) read before anything writes them\n";
    for (size_t k = 0; k < reports_.size(); ++k) {
      const Report &report = reports_[k];
      os << "  [" << k + 1 << "] `" << report.buffer->name
         << "` is read before anything writes it"
         << SpanHintSuffix({report.loc}) << "\n";
      if (report.kind == Kind::kGemmAccum) {
        os << "      T.gemm accumulates into C, so an uninitialized "
              "accumulator adds into stale contents. Add `T.clear(C)` before "
              "the gemm, or pass `clear_accum=True`.\n";
      }
    }
    os << "Initialize the buffer before its first read (for example with "
          "`T.clear`, `T.fill`, or a `T.copy` into it). If you believe this "
          "is a false positive, disable the check by setting "
          "`PassConfigKey.TL_DISABLE_BUFFER_INIT_CHECK` in the pass config.";
    LOG(WARNING) << os.str();
  }
};

using namespace tirx::transform;

tvm::transform::Pass VerifyBufferInit() {
  auto pass_func = [=](tirx::Function f, IRModule m, PassContext ctx) {
    (void)m;
    // Enabled by default. The analysis reports buffers that nothing writes at
    // all, plus order-sensitive cases in per-thread storage where the only
    // write comes after the read, which keeps false positives rare enough to
    // warrant it; users can opt out through this pass config.
    if (ctx->GetConfig<bool>(kDisableBufferInitCheck).value_or(false)) {
      return f;
    }
    auto verifier = ffi::make_object<BufferInitVerifier>();
    verifier->SeedParams(f);
    verifier->CollectPotentialWrites(f);
    verifier->Visit(f->body);
    verifier->EmitReport();
    return f;
  };
  return CreateFunctionPass(pass_func, 0, "tl.VerifyBufferInit");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.VerifyBufferInit", VerifyBufferInit);
}

}  // namespace

}  // namespace tvm::tl
