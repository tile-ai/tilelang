/*!
 * \file canonicalize_legacy_reducer.cc
 * \brief Rewrite legacy (v1) reducer syntax into first-class reducer v2 ops.
 *
 * Legacy form (deprecated):
 *   acc = T.alloc_reducer(shape, dtype, op, replication="all"/"none")
 *   T.clear(acc)                      # or T.fill(acc, value)
 *   acc[i] += v                       # sum; T.max/T.min RMW for max/min
 *   T.finalize_reducer(acc)           # in-place
 *   ... reads of acc ...
 *
 * The same legacy syntax is also accepted on a v2 allocation
 * (T.alloc_reducer without `replication`, the pre-v2 default): a
 * `local.reducer` tensor that is never touched by any first-class v2 op
 * is canonicalized under the same whitelist, keeping code written against
 * the old default compiling. Mixing v2 ops and legacy syntax on one tensor
 * is not canonicalized and fails in VerifyReducerEpoch.
 *
 * Canonical v2 form produced by this pass:
 *   local.reducer allocation + reducer_info_v2 annotation
 *   tl.reducer_init(acc)
 *   tl.reducer_update(acc[i], v)
 *   tl.finalize_reducer_v2(acc, dst)  # fresh dst fragment
 *   ... reads redirected to dst ...
 */

#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../op/builtin.h"
#include "../op/fill.h"
#include "../op/reducer.h"
#include "../op/utils.h"
#include "op/tl_ops.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

/*! \brief Build a tl.region(...) call for `buffer[mins]` with the given
 * extents. */
Expr MakeRegionCall(const TensorVar &buffer, const Array<PrimExpr> &mins,
                    const Array<PrimExpr> &extents, int access_mask) {
  Array<Expr> args;
  args.push_back(TensorLoad(buffer, mins));
  args.push_back(IntImm::Int32(access_mask));
  for (const auto &extent : extents) {
    args.push_back(extent);
  }
  return Call(PtrType::VoidPtrType(), region(), std::move(args));
}

Expr MakeFullRegionCall(const TensorVar &buffer, int access_mask) {
  Array<PrimExpr> zeros;
  zeros.reserve(buffer.shape().size());
  for (const PrimExpr &ext : buffer.shape()) {
    zeros.push_back(MakeZero(ext.ty()));
  }
  return MakeRegionCall(buffer, zeros, buffer.shape(), access_mask);
}

/*! \brief Extract the underlying VarObj* from a region / load argument. */
const VarObj *ExtractRegionArgVar(const Expr &arg) {
  if (const auto *reg = arg.as<TensorRegionObj>()) {
    return reg->source.as<VarObj>();
  }
  if (const auto *call = arg.as<CallObj>()) {
    if (call->op.same_as(region()) && !call->args.empty()) {
      if (const auto *load = call->args[0].as<TensorLoadObj>()) {
        return load->source.as<VarObj>();
      }
    }
  }
  if (const auto *load = arg.as<TensorLoadObj>()) {
    return load->source.as<VarObj>();
  }
  return nullptr;
}

/*! \brief Evaluate a (possibly cast-wrapped) constant expression as double. */
std::optional<double> TryConstValue(PrimExpr e) {
  while (const auto *cast = e.as<prim::CastObj>()) {
    e = cast->value;
  }
  if (auto i = AsConstInt(e)) {
    return static_cast<double>(*i);
  }
  if (const auto *f = e.as<FloatImmObj>()) {
    return f->value;
  }
  return std::nullopt;
}

/*! \brief Collect the tensor vars referenced by any first-class v2 reducer
 *  op. A v2-allocated reducer outside this set only ever appears in legacy
 *  syntax and is eligible for canonicalization. */
class ReducerV2OpUseCollector : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  static std::unordered_set<const VarObj *> Collect(const SeqStmt &body) {
    auto collector = make_object<ReducerV2OpUseCollector>();
    collector->Visit(body);
    return std::move(collector->used_);
  }

private:
  Optional<VisitInterrupt> Visit_(const CallObj *op) final {
    if (op->op.same_as(ReducerInitOp::Get()) ||
        op->op.same_as(FinalizeReducerV2Op::Get())) {
      if (!op->args.empty()) {
        if (const VarObj *var = ExtractRegionArgVar(op->args[0])) {
          used_.insert(var);
        }
      }
    } else if (op->op.same_as(reducer_update())) {
      if (!op->args.empty()) {
        if (const auto *load = op->args[0].as<TensorLoadObj>()) {
          if (const auto *var = load->source.as<VarObj>()) {
            used_.insert(var);
          }
        }
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  std::unordered_set<const VarObj *> used_;
};

class LegacyReducerCanonicalizer : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static tirx::Function Substitute(tirx::Function f) {
    auto canonicalizer = make_object<LegacyReducerCanonicalizer>();
    canonicalizer->v2_op_used_ = ReducerV2OpUseCollector::Collect(f->body);
    auto body_res = canonicalizer->Mutate(f->body, InplaceMode::kDisallow);
    if (!body_res.UnchangedOrSameAs(f->body)) {
      f.CopyOnWrite()->body = std::move(body_res).ValueUnchecked();
    }
    return f;
  }

private:
  enum class Phase : int { kAllocated, kActive, kFinalized };

  struct LegacyReducer {
    TensorVar old_buffer{UnsafeInit{}};
    TensorVar acc{UnsafeInit{}}; // new local.reducer handle
    TensorVar dst{UnsafeInit{}}; // out-of-place finalize destination
    ReducerV2OpType op{ReducerV2OpType::kSum};
    Optional<PrimExpr> seed;
    Phase phase{Phase::kAllocated};
    bool was_v2{false}; // v2 allocation used with legacy syntax only
  };

  // ---- allocation & annotation rewrite ------------------------------------

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op, InplaceMode mode) final {
    std::vector<const VarObj *> declared_in_region;
    bool had_legacy_attr = false;
    if (op->attrs.defined()) {
      if (auto anno = op->attrs->dict.Get(tl::attr::kReducerInfo)) {
        had_legacy_attr = true;
        auto map = anno.value().as<Map<Var, Map<String, String>>>();
        ICHECK(map) << "malformed reducer_info annotation";
        for (const auto &[var, info] : map.value()) {
          legacy_op_.emplace(var.get(),
                             ParseReducerV2OpType(info.Get("op").value()));
          declared_in_region.push_back(var.get());
        }
      }
      // A v2 allocation never touched by a first-class v2 op carries the old
      // default of pre-v2 T.alloc_reducer: canonicalize its legacy syntax too.
      if (auto anno = op->attrs->dict.Get(attr::kReducerInfoV2)) {
        auto map = anno.value().as<Map<Var, Map<String, Any>>>();
        ICHECK(map) << "malformed reducer_info_v2 annotation";
        for (const auto &[var, info] : map.value()) {
          if (v2_op_used_.count(var.get())) {
            continue;
          }
          auto op_str = info.Get("op");
          ICHECK(op_str) << "reducer_info_v2 for `" << var
                         << "` is missing the combine op";
          legacy_v2_op_.emplace(
              var.get(), ParseReducerV2OpType(op_str.value().cast<String>()));
          declared_in_region.push_back(var.get());
        }
      }
    }

    // Mutate args and body explicitly without traversing op->attrs (which maps
    // original reducer TensorVars in reducer_info / reducer_info_v2).
    Array<Expr> new_args;
    new_args.reserve(op->args.size());
    bool args_changed = false;
    for (const Expr &arg : op->args) {
      Expr updated = Mutate(arg, InplaceMode::kDisallow).ValueOrUnchanged(arg);
      if (!updated.same_as(arg))
        args_changed = true;
      new_args.push_back(std::move(updated));
    }
    auto body_res = Mutate(op->body, mode);
    bool body_changed = !body_res.UnchangedOrSameAs(op->body);
    SeqStmt new_body = std::move(body_res).ValueOrUnchanged(op->body);

    Map<String, Any> attrs =
        op->attrs.defined() ? op->attrs->dict : Map<String, Any>();
    Map<Var, Map<String, Any>> v2_info;
    if (auto anno = attrs.Get(attr::kReducerInfoV2)) {
      if (auto as_map = anno.value().as<Map<Var, Map<String, Any>>>()) {
        v2_info = as_map.value();
      }
    }

    bool attrs_changed = false;
    for (const VarObj *var_ptr : declared_in_region) {
      auto it = reducers_.find(var_ptr);
      if (it == reducers_.end()) {
        continue;
      }
      const LegacyReducer &entry = it->second;
      ICHECK(entry.phase == Phase::kFinalized)
          << "legacy reducer `" << entry.old_buffer
          << "` has no T.finalize_reducer; cannot canonicalize.";
      attrs_changed = true;
      if (entry.was_v2) {
        // The allocation and its reducer_info_v2 entry are already correct;
        // only the finalize destination is new.
        continue;
      }
      Map<String, Any> info;
      switch (entry.op) {
      case ReducerV2OpType::kSum:
        info.Set("op", String("sum"));
        break;
      case ReducerV2OpType::kMax:
        info.Set("op", String("max"));
        break;
      case ReducerV2OpType::kMin:
        info.Set("op", String("min"));
        break;
      default:
        LOG(FATAL) << "legacy (v1) reducers only support sum/max/min";
      }
      v2_info.Set(entry.acc, info);
    }

    if (attrs_changed || had_legacy_attr) {
      if (!v2_info.empty()) {
        attrs.Set(attr::kReducerInfoV2, v2_info);
      }
      attrs.erase(tl::attr::kReducerInfo);
      // Keep logical dtype tags consistent if any legacy reducer carried one.
      if (auto tags_raw = attrs.Get(kDtypeTagsAttr)) {
        if (auto tags = tags_raw.value().as<Map<Var, String>>()) {
          Map<Var, String> updated_tags = tags.value();
          bool tags_changed = false;
          for (const VarObj *var_ptr : declared_in_region) {
            auto it = reducers_.find(var_ptr);
            if (it == reducers_.end() || it->second.was_v2)
              continue;
            if (auto tag = updated_tags.Get(it->second.old_buffer)) {
              updated_tags.erase(it->second.old_buffer);
              updated_tags.Set(it->second.acc, tag.value());
              updated_tags.Set(it->second.dst, tag.value());
              tags_changed = true;
            }
          }
          if (tags_changed) {
            attrs.Set(kDtypeTagsAttr, std::move(updated_tags));
          }
        }
      }
      attrs_changed = true;
    }

    if (!args_changed && !body_changed && !attrs_changed) {
      return Unchanged();
    }
    return RegionStmt(op->op, std::move(new_args), op->body_params,
                      DictAttrs(std::move(attrs)), std::move(new_body),
                      op->result_vars, op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const BindObj *op, InplaceMode mode) final {
    if (const auto *call = op->value.as<CallObj>();
        call != nullptr && call->op.same_as(tirx::alloc_tensor_op())) {
      if (auto tv_opt = op->var.as<TensorVar>()) {
        const TensorVar &buffer = tv_opt.value();
        TensorType old_ty = buffer.ty();
        LegacyReducer entry;
        bool matched = false;

        auto it = legacy_op_.find(buffer.get());
        if (it != legacy_op_.end()) {
          // v1 allocation: retype the handle into the local.reducer scope.
          entry.op = it->second;
          TensorType acc_ty(old_ty->shape, old_ty->dtype,
                            runtime::MemoryScope::Get("local.reducer"),
                            old_ty->data_alignment, old_ty->layout,
                            old_ty->loc);
          entry.acc = TensorVar(buffer->name, acc_ty, buffer->loc);
          matched = true;
        } else {
          auto v2_it = legacy_v2_op_.find(buffer.get());
          if (v2_it != legacy_v2_op_.end()) {
            // v2 allocation used with legacy syntax only: keep the tensor var.
            entry.op = v2_it->second;
            entry.acc = buffer;
            entry.was_v2 = true;
            matched = true;
          }
        }

        if (matched) {
          entry.old_buffer = buffer;
          TensorType dst_ty(old_ty->shape, old_ty->dtype,
                            runtime::MemoryScope::Get("local.fragment"),
                            old_ty->data_alignment, old_ty->layout,
                            old_ty->loc);
          entry.dst = TensorVar(buffer->name + "_result", dst_ty, buffer->loc);
          Map<String, Any> orig_annos = GetCallAnnotations(call);

          Stmt acc_alloc = entry.was_v2
                               ? GetRef<Stmt>(op)
                               : MakeAllocTensorStmt(
                                     entry.acc, std::move(orig_annos), op->loc);
          Stmt dst_alloc = MakeAllocTensorStmt(entry.dst, {}, op->loc);
          reducers_.emplace(buffer.get(), std::move(entry));
          return SeqStmt({std::move(acc_alloc), std::move(dst_alloc)}, op->loc);
        }
      }
    }
    return StmtExprMutator::Mutate_(op, mode);
  }

  // ---- epoch statement rewrites --------------------------------------------

  UnchangedOr<Stmt> Mutate_(const EvaluateObj *op, InplaceMode mode) final {
    const auto *call = op->value.as<CallObj>();
    if (call == nullptr) {
      return StmtExprMutator::Mutate_(op, mode);
    }
    // T.clear / T.fill on a legacy reducer opens the epoch.
    if (call->op.same_as(Fill::Get()) && call->args.size() >= 2U) {
      if (LegacyReducer *entry = FindReducerInRegionArg(call->args[0])) {
        ICHECK(entry->phase == Phase::kAllocated)
            << "second T.clear/T.fill on legacy reducer `" << entry->old_buffer
            << "`: one allocation supports exactly one reduction epoch.";
        PrimType dtype = entry->old_buffer.dtype();
        PrimExpr identity = ReducerV2Identity(entry->op, dtype);
        PrimExpr fill_val = call->args[1].as_or_throw<PrimExpr>();
        auto fill_const = TryConstValue(fill_val);
        auto identity_const = TryConstValue(identity);
        bool is_identity = fill_const.has_value() &&
                           identity_const.has_value() &&
                           *fill_const == *identity_const;
        if (!is_identity) {
          if (entry->op == ReducerV2OpType::kSum) {
            LOG(FATAL) << "legacy reducer `" << entry->old_buffer
                       << "` (op=sum) is filled with a non-zero value; its v1 "
                          "behavior depended on the physical thread count. Use "
                          "T.reducer_init(acc, value) with the v2 API "
                          "instead.";
          }
          // max/min are idempotent: a per-partial clamp equals a one-time
          // seed, so the v1 fill value is forwarded as the epoch seed
          // (normalized to the reducer dtype).
          if (fill_const.has_value()) {
            entry->seed = prim::MakeConst(dtype, *fill_const);
          } else {
            PrimExpr mutated_val = Mutate(fill_val, InplaceMode::kDisallow)
                                       .ValueOrUnchanged(fill_val);
            if (mutated_val.ty() == dtype) {
              entry->seed = std::move(mutated_val);
            } else {
              entry->seed = prim::cast(std::move(mutated_val), dtype);
            }
          }
        }
        entry->phase = Phase::kActive;
        // The non-identity fill value (idempotent combines only) rides as
        // the epoch's logical init value on the synthesized reducer_init.
        Array<Expr> init_args = {MakeFullRegionCall(entry->acc, kAccessWrite)};
        if (entry->seed.has_value()) {
          init_args.push_back(entry->seed.value());
        }
        return Evaluate(Call(PtrType::VoidPtrType(), ReducerInitOp::Get(),
                             std::move(init_args), std::nullopt, {}, call->loc),
                        op->loc);
      }
    }
    // In-place T.finalize_reducer(acc) becomes out-of-place v2 finalize.
    if (call->op.same_as(FinalizeReducerOp::Get()) && call->args.size() == 1U) {
      if (LegacyReducer *entry = FindReducerInRegionArg(call->args[0])) {
        ICHECK(entry->phase == Phase::kActive)
            << "T.finalize_reducer on legacy reducer `" << entry->old_buffer
            << "` without a preceding T.clear/T.fill.";
        entry->phase = Phase::kFinalized;
        return Evaluate(Call(PtrType::VoidPtrType(), FinalizeReducerV2Op::Get(),
                             {MakeFullRegionCall(entry->acc, kAccessReadWrite),
                              MakeFullRegionCall(entry->dst, kAccessWrite)},
                             MakeCallAttrs(GetCallAnnotations(call)), {},
                             call->loc),
                        op->loc);
      }
    }
    return StmtExprMutator::Mutate_(op, mode);
  }

  UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op, InplaceMode mode) final {
    const auto *dest_var = op->dest.as<VarObj>();
    auto it = dest_var != nullptr ? reducers_.find(dest_var) : reducers_.end();
    if (it == reducers_.end()) {
      return StmtExprMutator::Mutate_(op, mode);
    }
    LegacyReducer &entry = it->second;
    ICHECK(entry.phase == Phase::kActive)
        << "store to legacy reducer `" << entry.old_buffer
        << (entry.phase == Phase::kFinalized ? "` after T.finalize_reducer."
                                             : "` before T.clear/T.fill.");
    Optional<PrimExpr> contribution_opt = MatchUpdate(entry, op);
    ICHECK(contribution_opt.has_value())
        << "unsupported store to legacy reducer `" << entry.old_buffer
        << "`: expected `acc[i] += v` (sum) or "
           "`acc[i] = T.max/T.min(acc[i], v)` matching the declared op, got "
        << GetRef<Stmt>(op)
        << ". Rewrite with the v2 API (T.reducer_update) if this is a "
           "different access pattern.";
    PrimExpr contribution =
        Mutate(contribution_opt.value(), InplaceMode::kDisallow)
            .ValueOrUnchanged(contribution_opt.value());
    Array<PrimExpr> new_indices;
    new_indices.reserve(op->indices.size());
    for (const PrimExpr &idx : op->indices) {
      new_indices.push_back(
          Mutate(idx, InplaceMode::kDisallow).ValueOrUnchanged(idx));
    }
    return Evaluate(
        Call(PtrType::VoidPtrType(), reducer_update(),
             {TensorLoad(entry.acc, std::move(new_indices), op->loc),
              std::move(contribution)},
             std::nullopt, {}, op->loc),
        op->loc);
  }

  // ---- post-finalize redirection & opaqueness ------------------------------

  UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                InplaceMode mode) final {
    const auto *src_var = op->source.as<VarObj>();
    auto it = src_var != nullptr ? reducers_.find(src_var) : reducers_.end();
    if (it == reducers_.end()) {
      return StmtExprMutator::Mutate_(op, mode);
    }
    const LegacyReducer &entry = it->second;
    ICHECK(entry.phase == Phase::kFinalized)
        << "read of legacy reducer `" << entry.old_buffer
        << "` before T.finalize_reducer; partial values are not readable.";
    Array<PrimExpr> new_indices;
    new_indices.reserve(op->indices.size());
    for (const PrimExpr &idx : op->indices) {
      new_indices.push_back(
          Mutate(idx, InplaceMode::kDisallow).ValueOrUnchanged(idx));
    }
    return TensorLoad(entry.dst, std::move(new_indices), op->loc);
  }

  UnchangedOr<Expr> Mutate_(const VarObj *op, InplaceMode mode) final {
    if (def_region_kind() == kTVMFFIDefRegionKindNone) {
      auto it = reducers_.find(op);
      if (it != reducers_.end()) {
        const LegacyReducer &entry = it->second;
        ICHECK(entry.phase == Phase::kFinalized)
            << "unsupported use of legacy reducer handle `" << op->name
            << "` inside its reduction epoch.";
        return Expr(entry.dst);
      }
    }
    return StmtExprMutator::Mutate_(op, mode);
  }

  // ---- helpers --------------------------------------------------------------

  LegacyReducer *FindReducerInRegionArg(const Expr &arg) {
    if (const VarObj *var = ExtractRegionArgVar(arg)) {
      auto it = reducers_.find(var);
      if (it != reducers_.end()) {
        return &it->second;
      }
    }
    return nullptr;
  }

  /*! \brief Match `combine(acc[idx], v)` against the declared combine op and
   *  return the contribution `v`, or nullopt on mismatch. */
  Optional<PrimExpr> MatchUpdate(const LegacyReducer &entry,
                                 const TensorStoreObj *op) {
    auto is_self_load = [&](const PrimExpr &expr) {
      const auto *load = expr.as<TensorLoadObj>();
      return load != nullptr &&
             load->source.as<VarObj>() == entry.old_buffer.get() &&
             StructuralEqual()(load->indices, op->indices);
    };
    auto match_binary = [&](const PrimExpr &a,
                            const PrimExpr &b) -> Optional<PrimExpr> {
      if (is_self_load(a)) {
        return b;
      }
      if (is_self_load(b)) {
        return a;
      }
      return std::nullopt;
    };
    switch (entry.op) {
    case ReducerV2OpType::kSum:
      if (const auto *add = op->value.as<prim::AddObj>()) {
        return match_binary(add->a, add->b);
      }
      break;
    case ReducerV2OpType::kMax:
      if (const auto *max = op->value.as<prim::MaxObj>()) {
        return match_binary(max->a, max->b);
      }
      break;
    case ReducerV2OpType::kMin:
      if (const auto *min = op->value.as<prim::MinObj>()) {
        return match_binary(min->a, min->b);
      }
      break;
    default:
      break; // legacy (v1) reducers only support sum/max/min
    }
    return std::nullopt;
  }

  std::unordered_map<const VarObj *, ReducerV2OpType> legacy_op_;
  std::unordered_map<const VarObj *, ReducerV2OpType> legacy_v2_op_;
  std::unordered_set<const VarObj *> v2_op_used_;
  std::unordered_map<const VarObj *, LegacyReducer> reducers_;
};

} // namespace

using namespace tirx::transform;

tvm::transform::Pass CanonicalizeLegacyReducer() {
  auto pass_func = [](tirx::Function f, IRModule m, PassContext ctx) {
    (void)m;
    (void)ctx;
    return LegacyReducerCanonicalizer::Substitute(std::move(f));
  };
  return CreateFunctionPass(pass_func, 0, "tl.CanonicalizeLegacyReducer");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.CanonicalizeLegacyReducer",
                        CanonicalizeLegacyReducer);
}

} // namespace tl
} // namespace tvm
