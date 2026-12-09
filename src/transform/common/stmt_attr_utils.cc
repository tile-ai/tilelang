/*!
 * \file stmt_attr_utils.cc
 * \brief Implementation of RenewStmtDefs and SubstituteStmtWithCallAttrs.
 */
#include "stmt_attr_utils.h"

#include <tvm/ir/prim/expr.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt_functor.h>

#include <unordered_map>
#include <utility>
#include <vector>

#include "op/utils.h"
#include "support/check.h"
#include "support/tirx_compat.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

/*!
 * \brief Clone every locally-defined Var (Bind, For, RegionStmt::body_params,
 *        RegionStmt::result_vars, prim::Let, LambdaExpr) inside a Stmt and
 *        remap all uses inside its scope, ensuring strict SSA when subtrees
 *        are duplicated across prologue/body/epilogue, peeled iterations, or
 *        warp-specialized branches.
 *
 * Free variables defined outside \p stmt are preserved untouched.
 */
class StmtDefRenewer : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static Stmt Renew(const Stmt &stmt) {
    auto renewer = make_object<StmtDefRenewer>();
    renewer->scope_frames_.emplace_back();
    Stmt out =
        renewer->Mutate(stmt, InplaceMode::kDisallow).ValueOrUnchanged(stmt);
    renewer->PopScopeFrame();
    return out;
  }

private:
  using SavedBinding = std::pair<const VarObj *, Optional<Var>>;

  void PushScopeFrame() { scope_frames_.emplace_back(); }

  void PopScopeFrame() {
    ICHECK(!scope_frames_.empty());
    auto &frame = scope_frames_.back();
    for (auto it = frame.rbegin(); it != frame.rend(); ++it) {
      if (it->second.has_value()) {
        var_remap_.insert_or_assign(it->first, it->second.value());
      } else {
        var_remap_.erase(it->first);
      }
    }
    scope_frames_.pop_back();
  }

  void RecordBinding(const Var &old_var, const Var &new_var) {
    ICHECK(!scope_frames_.empty());
    Optional<Var> prev;
    if (auto it = var_remap_.find(old_var.get()); it != var_remap_.end()) {
      prev = it->second;
    }
    scope_frames_.back().emplace_back(old_var.get(), std::move(prev));
    var_remap_.insert_or_assign(old_var.get(), new_var);
  }

  Type MutateType(const Type &ty) {
    if (const auto *tty = ty.as<TensorTypeObj>()) {
      bool changed = false;
      Array<PrimExpr> new_shape;
      new_shape.reserve(tty->shape.size());
      for (const PrimExpr &dim : tty->shape) {
        PrimExpr new_dim =
            Mutate(dim, InplaceMode::kDisallow).ValueOrUnchanged(dim);
        changed = changed || !new_dim.same_as(dim);
        new_shape.push_back(std::move(new_dim));
      }
      if (!changed) {
        return ty;
      }
      return TensorType(std::move(new_shape), tty->dtype, tty->scope,
                        tty->data_alignment, tty->layout, tty->loc);
    }
    return ty;
  }

  Var CloneDefVar(const Var &old_var) {
    Type new_ty = MutateType(old_var->ty);
    return old_var.CopyWithType(std::move(new_ty));
  }

  Map<String, Any> MutateAnnotationsMap(const Map<String, Any> &annos,
                                        bool *out_changed) {
    return MutateAnnotationsMapWith(
        annos,
        [this](const Expr &e) {
          return Mutate(e, InplaceMode::kDisallow).ValueOrUnchanged(e);
        },
        [this](const Var &v) -> Optional<Var> {
          if (auto it = var_remap_.find(v.get()); it != var_remap_.end()) {
            return it->second;
          }
          return std::nullopt;
        },
        out_changed);
  }

  UnchangedOr<Any> Mutate(AnyView value, InplaceMode mode) final {
    if (const auto *lam = value.as<LambdaExprObj>()) {
      PushScopeFrame();
      Array<Var> new_vars;
      new_vars.reserve(lam->vars.size());
      for (const Var &v : lam->vars) {
        Var nv = CloneDefVar(v);
        RecordBinding(v, nv);
        new_vars.push_back(std::move(nv));
      }
      Expr new_body =
          Mutate(lam->body, InplaceMode::kDisallow).ValueOrUnchanged(lam->body);
      PopScopeFrame();
      return Expr(LambdaExpr(std::move(new_vars), std::move(new_body), lam->loc));
    }
    return StmtExprMutator::Mutate(value, mode);
  }

  UnchangedOr<Expr> Mutate_(const VarObj *op, InplaceMode mode) final {
    (void)mode;
    if (auto it = var_remap_.find(op); it != var_remap_.end()) {
      return Expr(it->second);
    }
    return Unchanged();
  }

  UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op, InplaceMode mode) final {
    (void)mode;
    PushScopeFrame();
    Array<Stmt> new_seq;
    new_seq.reserve(op->seq.size());
    bool changed = false;
    for (const Stmt &s : op->seq) {
      Stmt ns = Mutate(s, InplaceMode::kDisallow).ValueOrUnchanged(s);
      changed = changed || !ns.same_as(s);
      new_seq.push_back(std::move(ns));
    }
    PopScopeFrame();
    if (!changed) {
      return Unchanged();
    }
    return SeqStmt(std::move(new_seq), op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const BindObj *op, InplaceMode mode) final {
    (void)mode;
    Expr new_value =
        Mutate(op->value, InplaceMode::kDisallow).ValueOrUnchanged(op->value);
    Var new_var = CloneDefVar(op->var);
    if (const auto *call = new_value.as<CallObj>()) {
      if ((call->op.same_as(tirx::alloc_tensor_op()) ||
           call->op.same_as(tirx::decl_tensor_op())) &&
          new_var->ty.as<TensorTypeObj>() != nullptr &&
          !new_var->ty.same_as(op->var->ty)) {
        new_value = Call(new_var->ty, call->op, call->args, call->attrs,
                         {new_var->ty}, call->loc);
      }
    }
    RecordBinding(op->var, new_var);
    return Bind(std::move(new_var), std::move(new_value), op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const ForObj *op, InplaceMode mode) final {
    (void)mode;
    PrimExpr new_begin =
        Mutate(op->begin, InplaceMode::kDisallow).ValueOrUnchanged(op->begin);
    PrimExpr new_end =
        Mutate(op->end, InplaceMode::kDisallow).ValueOrUnchanged(op->end);
    PrimExpr new_step =
        Mutate(op->step, InplaceMode::kDisallow).ValueOrUnchanged(op->step);
    PushScopeFrame();
    PrimVar new_var = op->var.CopyWithSuffix("");
    RecordBinding(op->var, new_var);
    bool ann_changed = false;
    Map<String, Any> new_annos =
        MutateAnnotationsMap(op->annotations, &ann_changed);
    SeqStmt new_body =
        Mutate(op->body, InplaceMode::kDisallow).ValueOrUnchanged(op->body);
    PopScopeFrame();
    return For(std::move(new_var), std::move(new_begin), std::move(new_end),
               std::move(new_step), op->kind, std::move(new_body),
               std::move(new_annos), op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op, InplaceMode mode) final {
    (void)mode;
    Array<Expr> new_args;
    new_args.reserve(op->args.size());
    bool args_changed = false;
    for (const Expr &arg : op->args) {
      Expr na = Mutate(arg, InplaceMode::kDisallow).ValueOrUnchanged(arg);
      args_changed = args_changed || !na.same_as(arg);
      new_args.push_back(std::move(na));
    }

    PushScopeFrame();
    Array<Var> new_body_params;
    new_body_params.reserve(op->body_params.size());
    for (const Var &p : op->body_params) {
      Var np = CloneDefVar(p);
      RecordBinding(p, np);
      new_body_params.push_back(std::move(np));
    }
    // Mutate body statements directly inside this region's scope frame so any
    // TensorVar allocations bound at the top of op->body are visible when
    // renewing Var-keyed region annotations (e.g. barrier_init, layout_map).
    Array<Stmt> new_seq;
    new_seq.reserve(op->body->seq.size());
    bool body_changed = false;
    for (const Stmt &s : op->body->seq) {
      Stmt ns = Mutate(s, InplaceMode::kDisallow).ValueOrUnchanged(s);
      body_changed = body_changed || !ns.same_as(s);
      new_seq.push_back(std::move(ns));
    }
    SeqStmt new_body =
        body_changed ? SeqStmt(std::move(new_seq), op->body->loc) : op->body;

    bool attrs_changed = false;
    Map<String, Any> new_attrs_dict =
        MutateAnnotationsMap(op->attrs->dict, &attrs_changed);
    PopScopeFrame();

    Array<Var> new_result_vars;
    new_result_vars.reserve(op->result_vars.size());
    for (const Var &rv : op->result_vars) {
      Var nrv = CloneDefVar(rv);
      RecordBinding(rv, nrv);
      new_result_vars.push_back(std::move(nrv));
    }

    if (!args_changed && !attrs_changed && op->body_params.empty() &&
        op->result_vars.empty() && !body_changed) {
      return Unchanged();
    }
    return RegionStmt(
        op->op, std::move(new_args), std::move(new_body_params),
        attrs_changed ? DictAttrs(std::move(new_attrs_dict)) : op->attrs,
        std::move(new_body), std::move(new_result_vars), op->loc);
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::LetObj *op,
                                InplaceMode mode) final {
    (void)mode;
    PrimExpr new_val =
        Mutate(op->value, InplaceMode::kDisallow).ValueOrUnchanged(op->value);
    PushScopeFrame();
    Var new_var = CloneDefVar(op->var);
    RecordBinding(op->var, new_var);
    PrimExpr new_body =
        Mutate(op->body, InplaceMode::kDisallow).ValueOrUnchanged(op->body);
    PopScopeFrame();
    return prim::Let(std::move(new_var), std::move(new_val),
                     std::move(new_body), op->loc);
  }

  UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                InplaceMode mode) final {
    (void)mode;
    Expr new_src =
        Mutate(op->source, InplaceMode::kDisallow).ValueOrUnchanged(op->source);
    Array<PrimExpr> new_indices;
    new_indices.reserve(op->indices.size());
    bool changed = !new_src.same_as(op->source);
    for (const PrimExpr &idx : op->indices) {
      PrimExpr ni = Mutate(idx, InplaceMode::kDisallow).ValueOrUnchanged(idx);
      changed = changed || !ni.same_as(idx);
      new_indices.push_back(std::move(ni));
    }
    if (!changed) {
      return Unchanged();
    }
    return TensorLoad(std::move(new_src), std::move(new_indices), op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op, InplaceMode mode) final {
    (void)mode;
    Expr new_dest =
        Mutate(op->dest, InplaceMode::kDisallow).ValueOrUnchanged(op->dest);
    Array<PrimExpr> new_indices;
    new_indices.reserve(op->indices.size());
    bool changed = !new_dest.same_as(op->dest);
    for (const PrimExpr &idx : op->indices) {
      PrimExpr ni = Mutate(idx, InplaceMode::kDisallow).ValueOrUnchanged(idx);
      changed = changed || !ni.same_as(idx);
      new_indices.push_back(std::move(ni));
    }
    PrimExpr new_val =
        Mutate(op->value, InplaceMode::kDisallow).ValueOrUnchanged(op->value);
    changed = changed || !new_val.same_as(op->value);
    if (!changed) {
      return Unchanged();
    }
    return TensorStore(std::move(new_dest), std::move(new_indices),
                       std::move(new_val), op->loc);
  }

  UnchangedOr<Expr> Mutate_(const TensorRegionObj *op, InplaceMode mode) final {
    (void)mode;
    Expr new_src =
        Mutate(op->source, InplaceMode::kDisallow).ValueOrUnchanged(op->source);
    Array<Range> new_region;
    new_region.reserve(op->region.size());
    bool changed = !new_src.same_as(op->source);
    for (const Range &r : op->region) {
      PrimExpr nb =
          Mutate(r->begin, InplaceMode::kDisallow).ValueOrUnchanged(r->begin);
      PrimExpr ne =
          Mutate(r->extent, InplaceMode::kDisallow).ValueOrUnchanged(r->extent);
      if (!nb.same_as(r->begin) || !ne.same_as(r->extent)) {
        changed = true;
        new_region.push_back(Range::FromMinExtent(nb, ne, r->loc));
      } else {
        new_region.push_back(r);
      }
    }
    if (!changed) {
      return Unchanged();
    }
    return TensorRegion(std::move(new_src), std::move(new_region), op->ty,
                        op->loc);
  }

  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode mode) final {
    (void)mode;
    Expr new_op =
        Mutate(op->op, InplaceMode::kDisallow).ValueOrUnchanged(op->op);
    Array<Expr> new_args;
    new_args.reserve(op->args.size());
    bool changed = !new_op.same_as(op->op);
    for (const Expr &arg : op->args) {
      Expr na = Mutate(arg, InplaceMode::kDisallow).ValueOrUnchanged(arg);
      changed = changed || !na.same_as(arg);
      new_args.push_back(std::move(na));
    }
    bool ann_changed = false;
    Optional<Attrs> new_attrs = MutateCallAttrsWith(
        op->attrs,
        [this](const Expr &e) {
          return Mutate(e, InplaceMode::kDisallow).ValueOrUnchanged(e);
        },
        [this](const Var &v) -> Optional<Var> {
          if (auto it = var_remap_.find(v.get()); it != var_remap_.end()) {
            return it->second;
          }
          return std::nullopt;
        },
        &ann_changed);
    changed = changed || ann_changed;
    if (!changed) {
      return Unchanged();
    }
    return Call(op->ty, std::move(new_op), std::move(new_args),
                std::move(new_attrs), op->ty_args, op->loc);
  }

  std::unordered_map<const VarObj *, Var> var_remap_;
  std::vector<std::vector<SavedBinding>> scope_frames_;
};

// Substitute variables across a Stmt AND any Expr/Array/Map values embedded in
// CallObj DictAttrs (e.g. "barrier", kPipelineMbarPhaseExpr, "gather4_rows"),
// ForObj annotations (e.g. kParallelLoopPredicate), and RegionStmtObj attrs.
class CallAttrSubstitutor : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit CallAttrSubstitutor(const Map<Var, PrimExpr> &vmap) : vmap_(vmap) {}

  static Stmt Apply(const Stmt &stmt, const Map<Var, PrimExpr> &vmap) {
    if (vmap.empty()) {
      return stmt;
    }
    Stmt sub = SubstituteMap(stmt, vmap);
    auto mut = make_object<CallAttrSubstitutor>(vmap);
    return mut->Mutate(sub, InplaceMode::kDisallow).ValueOrUnchanged(sub);
  }

private:
  Expr MutateAttrExpr(const Expr &e) const {
    if (auto pe = e.as<PrimExpr>()) {
      return SubstituteMap(pe.value(), vmap_);
    }
    if (auto reg = e.as<TensorRegion>()) {
      bool changed = false;
      Array<Range> new_ranges;
      new_ranges.reserve(reg.value()->region.size());
      for (const Range &r : reg.value()->region) {
        PrimExpr nb = SubstituteMap(r->begin, vmap_);
        PrimExpr ne = SubstituteMap(r->extent, vmap_);
        if (!nb.same_as(r->begin) || !ne.same_as(r->extent)) {
          changed = true;
          new_ranges.push_back(Range::FromMinExtent(nb, ne, r->loc));
        } else {
          new_ranges.push_back(r);
        }
      }
      if (changed) {
        return TensorRegion(reg.value()->source, std::move(new_ranges),
                            reg.value()->ty, reg.value()->loc);
      }
    }
    return e;
  }

  Optional<Var> LookupAttrVar(const Var &v) const {
    if (auto rep = vmap_.Get(v)) {
      if (auto var_rep = rep.value().as<Var>()) {
        return var_rep;
      }
    }
    return std::nullopt;
  }

  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode mode) final {
    return MutateCallWithAttrs(
        StmtExprMutator::Mutate_(op, mode), op,
        [this](const Expr &e) { return MutateAttrExpr(e); },
        [this](const Var &v) { return LookupAttrVar(v); });
  }

  UnchangedOr<Stmt> Mutate_(const ForObj *op, InplaceMode mode) final {
    return MutateForWithAnnotations(
        StmtExprMutator::Mutate_(op, mode), op,
        [this](const Expr &e) { return MutateAttrExpr(e); },
        [this](const Var &v) { return LookupAttrVar(v); });
  }

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op, InplaceMode mode) final {
    auto mutated = StmtExprMutator::Mutate_(op, mode);
    const bool base_unchanged = mutated.IsUnchanged();
    RegionStmt reg = std::move(mutated)
                         .ValueOrUnchanged(GetRef<Stmt>(op))
                         .as_or_throw<RegionStmt>();
    bool ann_changed = false;
    Optional<Attrs> new_attrs = MutateCallAttrsWith(
        reg->attrs,
        [this](const Expr &e) { return MutateAttrExpr(e); },
        [this](const Var &v) { return LookupAttrVar(v); }, &ann_changed);
    if (!ann_changed) {
      return base_unchanged ? UnchangedOr<Stmt>(Unchanged())
                          : UnchangedOr<Stmt>(std::move(reg));
    }
    return RegionStmt(reg->op, reg->args, reg->body_params,
                      new_attrs.value().as_or_throw<DictAttrs>(), reg->body,
                      reg->result_vars, reg->loc);
  }

  const Map<Var, PrimExpr> &vmap_;
};

} // namespace

Stmt RenewStmtDefs(const Stmt &stmt) { return StmtDefRenewer::Renew(stmt); }

Stmt SubstituteStmtWithCallAttrs(const Stmt &stmt,
                                 const Map<Var, PrimExpr> &vmap) {
  return CallAttrSubstitutor::Apply(stmt, vmap);
}

} // namespace tl
} // namespace tvm
