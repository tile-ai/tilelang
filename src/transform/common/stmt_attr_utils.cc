/*!
 * \file stmt_attr_utils.cc
 * \brief Implementation of RenewStmtDefs and SubstituteStmtWithCallAttrs.
 */
#include "stmt_attr_utils.h"

#include <tvm/ir/prim/expr.h>
#include <tvm/tirx/layout.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/type.h>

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

  static Stmt Renew(const Stmt &stmt,
                    std::vector<std::pair<Var, Var>> *out_var_remaps) {
    auto renewer = make_object<StmtDefRenewer>(out_var_remaps);
    renewer->scope_frames_.emplace_back();
    Stmt out =
        renewer->Mutate(stmt, InplaceMode::kDisallow).ValueOrUnchanged(stmt);
    renewer->PopScopeFrame();
    return out;
  }

  explicit StmtDefRenewer(std::vector<std::pair<Var, Var>> *out_var_remaps)
      : out_var_remaps_(out_var_remaps) {}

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
    if (out_var_remaps_ != nullptr) {
      out_var_remaps_->emplace_back(old_var, new_var);
    }
  }

  Type MutateType(const Type &ty) {
    if (ty.as<PrimTypeObj>() != nullptr) {
      return ty;
    }
    auto mutated_u = Mutate(AnyView(ty), InplaceMode::kDisallow);
    Type mutated = mutated_u.IsUnchanged()
                       ? ty
                       : std::move(mutated_u).ValueUnchecked().cast<Type>();
    if (const auto *tty = mutated.as<TensorTypeObj>()) {
      if (const auto *compose = tty->layout.as<ComposeLayoutObj>()) {
        auto tile_u =
            Mutate(AnyView(compose->tile_layout), InplaceMode::kDisallow);
        if (!tile_u.IsUnchanged()) {
          TileLayout new_tile =
              std::move(tile_u).ValueUnchecked().cast<TileLayout>();
          if (!new_tile.same_as(compose->tile_layout)) {
            tirx::Layout new_compose = ComposeLayout(
                compose->per_element, compose->swizzle_len, compose->atom_len,
                std::move(new_tile), compose->swizzle_inner);
            return TensorType(tty->shape, tty->dtype, tty->scope,
                              tty->data_alignment, std::move(new_compose),
                              tty->loc);
          }
        }
      }
    }
    return mutated;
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
    Var new_var = op->var->ty.same_as(op->value->ty)
                      ? op->var.CopyWithType(new_value->ty)
                      : CloneDefVar(op->var);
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
    Type new_ty = MutateType(op->ty);
    Array<Range> new_region;
    new_region.reserve(op->region.size());
    bool changed = !new_src.same_as(op->source) || !new_ty.same_as(op->ty);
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
    return TensorRegion(std::move(new_src), std::move(new_region),
                        std::move(new_ty), op->loc);
  }

  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode mode) final {
    (void)mode;
    Type new_ty = MutateType(op->ty);
    Expr new_op =
        Mutate(op->op, InplaceMode::kDisallow).ValueOrUnchanged(op->op);
    Array<Expr> new_args;
    new_args.reserve(op->args.size());
    bool changed = !new_ty.same_as(op->ty) || !new_op.same_as(op->op);
    for (const Expr &arg : op->args) {
      Expr na = Mutate(arg, InplaceMode::kDisallow).ValueOrUnchanged(arg);
      changed = changed || !na.same_as(arg);
      new_args.push_back(std::move(na));
    }
    Array<Type> new_ty_args;
    if (!op->ty_args.empty()) {
      new_ty_args.reserve(op->ty_args.size());
      for (const Type &ta : op->ty_args) {
        Type nta = ta.same_as(op->ty) ? new_ty : MutateType(ta);
        changed = changed || !nta.same_as(ta);
        new_ty_args.push_back(std::move(nta));
      }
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
    return Call(std::move(new_ty), std::move(new_op), std::move(new_args),
                std::move(new_attrs),
                op->ty_args.empty() ? op->ty_args : std::move(new_ty_args),
                op->loc);
  }

  std::unordered_map<const VarObj *, Var> var_remap_;
  std::vector<std::vector<SavedBinding>> scope_frames_;
  std::vector<std::pair<Var, Var>> *out_var_remaps_{nullptr};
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

Stmt RenewStmtDefs(const Stmt &stmt,
                   std::vector<std::pair<Var, Var>> *out_var_remaps) {
  return StmtDefRenewer::Renew(stmt, out_var_remaps);
}

namespace {

template <typename KeyType, typename ValType>
bool PropagateVarMapEntries(const std::vector<std::pair<Var, Var>> &remaps,
                            Map<KeyType, ValType> *map) {
  if (map->empty()) {
    return false;
  }
  bool changed = false;
  for (const auto &[old_var, new_var] : remaps) {
    if (old_var.same_as(new_var)) {
      continue;
    }
    auto old_key = old_var.as<KeyType>();
    auto new_key = new_var.as<KeyType>();
    if (!old_key.has_value() || !new_key.has_value()) {
      continue;
    }
    if (auto val = map->Get(old_key.value())) {
      map->Set(new_key.value(), val.value());
      changed = true;
    }
  }
  return changed;
}

} // namespace

bool PropagateRenewedVarAnnotations(
    const std::vector<std::pair<Var, Var>> &remaps,
    Map<String, Any> *annos) {
  if (remaps.empty() || annos == nullptr || annos->empty()) {
    return false;
  }
  bool changed = false;
  Array<String> keys;
  keys.reserve(annos->size());
  for (const auto &[k, _] : *annos) {
    keys.push_back(k);
  }
  for (const String &k : keys) {
    Any v = annos->at(k);
    if (auto m = v.as<Map<Var, String>>()) {
      Map<Var, String> updated = m.value();
      if (PropagateVarMapEntries(remaps, &updated)) {
        annos->Set(k, std::move(updated));
        changed = true;
      }
    } else if (auto m = v.as<Map<Var, IntImm>>()) {
      Map<Var, IntImm> updated = m.value();
      if (PropagateVarMapEntries(remaps, &updated)) {
        annos->Set(k, std::move(updated));
        changed = true;
      }
    } else if (auto m = v.as<Map<Var, PrimExpr>>()) {
      Map<Var, PrimExpr> updated = m.value();
      if (PropagateVarMapEntries(remaps, &updated)) {
        annos->Set(k, std::move(updated));
        changed = true;
      }
    } else if (auto m = v.as<Map<Var, Array<PrimExpr>>>()) {
      Map<Var, Array<PrimExpr>> updated = m.value();
      if (PropagateVarMapEntries(remaps, &updated)) {
        annos->Set(k, std::move(updated));
        changed = true;
      }
    } else if (auto m = v.as<Map<TensorVar, tl::Layout>>()) {
      Map<TensorVar, tl::Layout> updated = m.value();
      if (PropagateVarMapEntries(remaps, &updated)) {
        annos->Set(k, std::move(updated));
        changed = true;
      }
    } else if (auto m = v.as<Map<Var, tl::Layout>>()) {
      Map<Var, tl::Layout> updated = m.value();
      if (PropagateVarMapEntries(remaps, &updated)) {
        annos->Set(k, std::move(updated));
        changed = true;
      }
    } else if (auto m = v.as<Map<Var, Var>>()) {
      Map<Var, Var> updated = m.value();
      if (PropagateVarMapEntries(remaps, &updated)) {
        annos->Set(k, std::move(updated));
        changed = true;
      }
    }
  }
  return changed;
}

Stmt SubstituteStmtWithCallAttrs(const Stmt &stmt,
                                 const Map<Var, PrimExpr> &vmap) {
  return CallAttrSubstitutor::Apply(stmt, vmap);
}

} // namespace tl
} // namespace tvm
