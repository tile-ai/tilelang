/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*!
 * \file unroll_loop_skip_vf.cc
 * \brief Explicitly unroll requested loops outside Ascend VF blocks.
 */
#include "support/check.h"

#include <tvm/ffi/cast.h>
#include <tvm/ffi/extra/structural_mutate.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/scope_stack.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/sym/analyzer.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <cstdint>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ascend/transform/attr.h"
#include "ascend/transform/vf_regions.h"
#include "ascend/transform/vmi_alloc.h"
#include "support/tirx_compat.h"
#include "transform/common/stmt_attr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

/*! \brief Context label used in every diagnostic of this pass. */
constexpr const char *kContext = "UnrollLoopSkipVF";

void FlattenSeqAppend(const Stmt &stmt, Array<Stmt> *out) {
  if (const auto *seq = stmt.as<SeqStmtObj>()) {
    for (const Stmt &s : seq->seq) {
      FlattenSeqAppend(s, out);
    }
  } else {
    out->push_back(stmt);
  }
}

Stmt MakeStmtUniqueLocal(Stmt stmt) {
  std::unordered_set<const StmtObj *> seen;
  auto visit = [&](const Stmt &node,
                   ffi::StructuralMutatorObj *mutator) -> ffi::Any {
    bool repeated = !seen.insert(node.get()).second;
    auto result =
        mutator->DefaultMutateExpected(node, InplaceMode::kDisallow).value();
    if (!repeated || !result.UnchangedOrSameAs(node)) {
      return result;
    }
    static const ffi::reflection::TypeAttrColumn shallow_copy(
        ffi::type_attr::kShallowCopy);
    return shallow_copy[node->type_index()].cast<ffi::Function>()(node);
  };
  auto keep_expr = [](const Expr &, ffi::StructuralMutatorObj *) {
    return ffi::Unchanged();
  };
  return ffi::StructuralMutate(std::move(stmt), visit, keep_expr).cast<Stmt>();
}

// Renames Var definitions in each unrolled body copy so every iteration gets
// fresh SSA identities and distinct StmtObj pointers.
class UnrolledBodyDefFreshener : public StmtExprMutator {
 public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static Stmt Apply(const Stmt &stmt,
                    std::vector<std::pair<Var, Var>> *out_var_remaps = nullptr) {
    auto freshener = ffi::make_object<UnrolledBodyDefFreshener>(out_var_remaps);
    return freshener->Mutate(stmt, InplaceMode::kDisallow)
        .ValueOrUnchanged(stmt);
  }

  explicit UnrolledBodyDefFreshener(
      std::vector<std::pair<Var, Var>> *out_var_remaps)
      : out_var_remaps_(out_var_remaps) {}

  UnchangedOr<Expr> Mutate_(const VarObj *op, InplaceMode inplace_mode) final {
    (void)inplace_mode;
    if (def_region_kind() != kTVMFFIDefRegionKindNone) {
      Type new_ty =
          Mutate(op->ty, InplaceMode::kDisallow)
              .as_or_throw<UnchangedOr<Type>>()
              .ValueOrUnchanged(op->ty);
      Var fresh(op->name, std::move(new_ty), op->loc);
      scope_.Current().insert_or_assign(op, fresh);
      if (out_var_remaps_ != nullptr) {
        out_var_remaps_->emplace_back(ffi::GetRef<Var>(op), fresh);
      }
      return fresh;
    }
    if (auto repl = Lookup(op)) {
      return repl.value();
    }
    return ffi::Unchanged();
  }

  UnchangedOr<Stmt> Mutate_(const IfObj *op, InplaceMode inplace_mode) final {
    (void)inplace_mode;
    PrimExpr cond = Mutate(op->condition, InplaceMode::kDisallow)
                        .ValueOrUnchanged(op->condition);
    SeqStmt then_case = scope_.WithNewScope([&]() {
      return Mutate(op->then_case, InplaceMode::kDisallow)
          .ValueOrUnchanged(op->then_case);
    });
    Optional<SeqStmt> else_case;
    if (op->else_case.has_value()) {
      else_case = scope_.WithNewScope([&]() {
        return Mutate(op->else_case.value(), InplaceMode::kDisallow)
            .ValueOrUnchanged(op->else_case.value());
      });
    }
    return If(std::move(cond), std::move(then_case), std::move(else_case),
              op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const ForObj *op, InplaceMode inplace_mode) final {
    (void)inplace_mode;
    PrimExpr begin =
        Mutate(op->begin, InplaceMode::kDisallow).ValueOrUnchanged(op->begin);
    PrimExpr end =
        Mutate(op->end, InplaceMode::kDisallow).ValueOrUnchanged(op->end);
    PrimExpr step =
        Mutate(op->step, InplaceMode::kDisallow).ValueOrUnchanged(op->step);
    return scope_.WithNewScope([&]() -> Stmt {
      Var new_var = WithDefRegionKind(kTVMFFIDefRegionKindSimple, [&]() {
        return Mutate(Var(op->var), InplaceMode::kDisallow)
            .as_or_throw<UnchangedOr<Var>>()
            .ValueOrUnchanged(op->var);
      });
      SeqStmt body =
          Mutate(op->body, InplaceMode::kDisallow).ValueOrUnchanged(op->body);
      bool ann_changed = false;
      Map<String, Any> new_annos = MutateAnnotationsMapWith(
          op->annotations,
          [this](const Expr &e) {
            return Mutate(e, InplaceMode::kDisallow).ValueOrUnchanged(e);
          },
          [this](const Var &v) -> Optional<Var> { return Lookup(v.get()); },
          &ann_changed);
      auto copy = ffi::make_object<ForObj>(*op);
      copy->var = new_var.as_or_throw<PrimVar>();
      copy->begin = std::move(begin);
      copy->end = std::move(end);
      copy->step = std::move(step);
      if (ann_changed) {
        copy->annotations = std::move(new_annos);
      }
      copy->body = std::move(body);
      return For(std::move(copy));
    });
  }

  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode inplace_mode) final {
    return MutateCallWithAttrs(
        StmtExprMutator::Mutate_(op, inplace_mode), op,
        [this](const Expr &e) {
          return Mutate(e, InplaceMode::kDisallow).ValueOrUnchanged(e);
        },
        [this](const Var &v) -> Optional<Var> { return Lookup(v.get()); });
  }

  UnchangedOr<Stmt> Mutate_(const WhileObj *op, InplaceMode inplace_mode) final {
    (void)inplace_mode;
    PrimExpr cond = Mutate(op->condition, InplaceMode::kDisallow)
                        .ValueOrUnchanged(op->condition);
    return scope_.WithNewScope([&]() -> Stmt {
      SeqStmt body =
          Mutate(op->body, InplaceMode::kDisallow).ValueOrUnchanged(op->body);
      return While(std::move(cond), std::move(body), op->loc);
    });
  }

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                            InplaceMode inplace_mode) final {
    (void)inplace_mode;
    Optional<Var> carrier_data;
    if (vmi::IsAllocKindCarrier(op)) {
      ffi::String kind;
      carrier_data = vmi::DecodeAllocKindCarrier(op, &kind, kContext);
    }
    const bool had_outer_carrier_remap =
        carrier_data.has_value() &&
        Lookup(carrier_data.value().get()).has_value();

    Array<Expr> args = Mutate(op->args, InplaceMode::kDisallow)
                           .as_or_throw<UnchangedOr<Array<Expr>>>()
                           .ValueOrUnchanged(op->args);
    Array<Var> params;
    DictAttrs attrs = op->attrs;
    Optional<Var> body_carrier_remap;
    SeqStmt body = scope_.WithNewScope([&]() -> SeqStmt {
      params = WithDefRegionKind(kTVMFFIDefRegionKindSimple, [&]() {
        return Mutate(op->body_params, InplaceMode::kDisallow)
            .as_or_throw<UnchangedOr<Array<Var>>>()
            .ValueOrUnchanged(op->body_params);
      });
      SeqStmt new_body =
          Mutate(op->body, InplaceMode::kDisallow).ValueOrUnchanged(op->body);
      bool ann_changed = false;
      Optional<Attrs> new_attrs = MutateCallAttrsWith(
          op->attrs,
          [this](const Expr &e) {
            return Mutate(e, InplaceMode::kDisallow).ValueOrUnchanged(e);
          },
          [this](const Var &v) -> Optional<Var> { return Lookup(v.get()); },
          &ann_changed);
      if (ann_changed) {
        attrs = new_attrs.value().as_or_throw<DictAttrs>();
      }
      if (carrier_data.has_value() && !had_outer_carrier_remap) {
        body_carrier_remap = Lookup(carrier_data.value().get());
      }
      return new_body;
    });
    if (body_carrier_remap.has_value() && !args.empty()) {
      args.Set(0, body_carrier_remap.value());
    }
    Array<Var> results = WithDefRegionKind(kTVMFFIDefRegionKindSimple, [&]() {
      return Mutate(op->result_vars, InplaceMode::kDisallow)
          .as_or_throw<UnchangedOr<Array<Var>>>()
          .ValueOrUnchanged(op->result_vars);
    });
    return RegionStmt(op->op, std::move(args), std::move(params),
                      std::move(attrs), std::move(body), std::move(results),
                      op->loc);
  }

 private:
  Optional<Var> Lookup(const VarObj *var) const {
    for (auto it = scope_.rbegin(); it != scope_.rend(); ++it) {
      if (auto found = it->find(var); found != it->end()) {
        return found->second;
      }
    }
    return std::nullopt;
  }

  ScopeStack<std::unordered_map<const VarObj *, Var>> scope_;
  std::vector<std::pair<Var, Var>> *out_var_remaps_{nullptr};
};

class ExplicitLoopUnroller : public StmtExprMutator {
 public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit ExplicitLoopUnroller(
      std::vector<std::pair<Var, Var>> *out_var_remaps = nullptr)
      : out_var_remaps_(out_var_remaps) {}

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                            InplaceMode inplace_mode) final {
    // VF bodies are consumed by their dedicated lowering. Returning the region
    // unchanged also preserves explicit unroll loops nested anywhere in the body.
    if (ascend::IsVFRegion(op) || ascend::IsVFScopeMarker(op)) {
      return ffi::Unchanged();
    }
    size_t remap_mark = var_remaps_.size();
    auto base = StmtExprMutator::Mutate_(op, inplace_mode);
    if (var_remaps_.size() > remap_mark) {
      RegionStmt reg = std::move(base)
                           .ValueOrUnchanged(ffi::GetRef<Stmt>(op))
                           .as_or_throw<RegionStmt>();
      if (reg->attrs.defined() && !reg->attrs->dict.empty()) {
        std::vector<std::pair<Var, Var>> scope_remaps(
            var_remaps_.begin() + static_cast<ptrdiff_t>(remap_mark),
            var_remaps_.end());
        Map<String, Any> updated_attrs = reg->attrs->dict;
        if (PropagateRenewedVarAnnotations(scope_remaps, &updated_attrs)) {
          return RegionStmt(reg->op, reg->args, reg->body_params,
                            DictAttrs(std::move(updated_attrs)), reg->body,
                            reg->result_vars, reg->loc);
        }
      }
      return reg.same_as(ffi::GetRef<Stmt>(op))
                 ? UnchangedOr<Stmt>(ffi::Unchanged())
                 : UnchangedOr<Stmt>(std::move(reg));
    }
    return base;
  }

  UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op,
                            InplaceMode inplace_mode) final {
    (void)inplace_mode;
    Array<Stmt> seq;
    bool changed = false;
    for (const Stmt &child : op->seq) {
      auto result = this->Mutate(child, InplaceMode::kDisallow);
      changed |= !result.UnchangedOrSameAs(child);
      Stmt mutated = std::move(result).ValueOrUnchanged(child);
      FlattenSeqAppend(mutated, &seq);
    }
    if (!changed && seq.size() == op->seq.size()) {
      return ffi::Unchanged();
    }
    return SeqStmt(std::move(seq), op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const ForObj *op,
                            InplaceMode inplace_mode) final {
    // Process nested loops first so every explicit request outside a VF block
    // is materialized, including requests nested under a preserved loop.
    auto result = StmtExprMutator::Mutate_(op, inplace_mode);
    const ForObj *loop =
        result.IsUnchanged()
            ? op
            : ffi::AnyView(result).as<ForObj>();
    ICHECK(loop != nullptr);
    if (!IsExplicitUnroll(loop)) {
      return result;
    }
    return Unroll(loop);
  }

 private:
  static bool ParseBoolAnnotation(const Any &val, const char *key_name) {
    if (auto explicit_unroll = val.try_cast<bool>()) {
      return explicit_unroll.value();
    }
    if (const auto *imm = val.as<IntImmObj>()) {
      int64_t v = IntImmVal(imm);
      ICHECK(v == 0 || v == 1) << key_name << " must be a boolean";
      return v != 0;
    }
    if (auto v = val.try_cast<int64_t>()) {
      ICHECK(v.value() == 0 || v.value() == 1)
          << key_name << " must be a boolean";
      return v.value() != 0;
    }
    ICHECK(false) << key_name << " must be a boolean";
    return false;
  }

  static bool IsExplicitUnroll(const ForObj *op) {
    if (op->kind != ForKind::kUnrolled) {
      return false;
    }
    if (auto it = op->annotations.find(tvm::tirx::attr::kUnrollExplicit.name);
        it != op->annotations.end()) {
      return ParseBoolAnnotation((*it).second, "unroll_explicit");
    }
    if (auto it = op->annotations.find("pragma_unroll_explicit");
        it != op->annotations.end()) {
      return ParseBoolAnnotation((*it).second, "pragma_unroll_explicit");
    }
    return false;
  }

  int64_t GetExtent(const ForObj *op) {
    PrimExpr extent =
        analyzer_->Simplify(Range::GetExtentFromBeginEnd(op->begin, op->end));
    auto value = AsConstInt(extent);
    ICHECK(value.has_value())
        << "T.unroll(..., explicit=True) requires a constant loop extent";
    ICHECK_GE(*value, 0)
        << "T.unroll(..., explicit=True) requires a non-negative loop extent";
    ICHECK_LE(*value, std::numeric_limits<int>::max())
        << "T.unroll(..., explicit=True) loop extent is too large";
    return *value;
  }

  int64_t GetStep(const ForObj *op) {
    PrimExpr step_expr = analyzer_->Simplify(op->step);
    auto step = AsConstInt(step_expr);
    ICHECK(step.has_value())
        << "T.unroll(..., explicit=True) requires a constant loop step";
    ICHECK_GT(*step, 0)
        << "T.unroll(..., explicit=True) requires a positive loop step";
    return *step;
  }

  Stmt Unroll(const ForObj *op) {
    int64_t extent = GetExtent(op);
    if (extent == 0) {
      return Evaluate(IntImm::Int32(0), op->loc);
    }
    int64_t step = GetStep(op);
    int64_t trip_count = 1 + (extent - 1) / step;

    Map<Var, PrimExpr> substitutions;
    Array<Stmt> unrolled;
    unrolled.reserve(static_cast<size_t>(trip_count));
    for (int64_t i = 0; i < trip_count; ++i) {
      PrimExpr iteration =
          op->begin + MakeConst(op->var.ty(), i * step, op->loc);
      substitutions.Set(op->var, std::move(iteration));
      Stmt body = SubstituteStmtWithCallAttrs(op->body, substitutions);
      size_t mark = var_remaps_.size();
      body = UnrolledBodyDefFreshener::Apply(body, &var_remaps_);
      if (out_var_remaps_ != nullptr && var_remaps_.size() > mark) {
        out_var_remaps_->insert(out_var_remaps_->end(),
                                var_remaps_.begin() +
                                    static_cast<ptrdiff_t>(mark),
                                var_remaps_.end());
      }
      FlattenSeqAppend(body, &unrolled);
    }
    return SeqStmt(std::move(unrolled), op->loc);
  }

  sym::Analyzer analyzer_;
  std::vector<std::pair<Var, Var>> var_remaps_;
  std::vector<std::pair<Var, Var>> *out_var_remaps_{nullptr};
};

Stmt UnrollLoopSkipVF(
    Stmt stmt, std::vector<std::pair<Var, Var>> *out_var_remaps = nullptr) {
  auto unroller = ffi::make_object<ExplicitLoopUnroller>(out_var_remaps);
  auto result = unroller->Mutate(stmt, InplaceMode::kDisallow);
  if (!result.UnchangedOrSameAs(stmt)) {
    return MakeStmtUniqueLocal(std::move(result).ValueUnchecked());
  }
  return stmt;
}

}  // namespace

namespace transform {

using namespace tirx::transform;

Pass UnrollLoopSkipVF() {
  auto pass_func = [](tirx::Function f, IRModule, PassContext) {
    if (f->GetAttr(tvm::attr::kDeclaration).value_or(false)) {
      return f;
    }
    std::vector<std::pair<Var, Var>> var_remaps;
    Stmt new_body = tl::UnrollLoopSkipVF(f->body, &var_remaps);
    if (!new_body.same_as(f->body)) {
      f.CopyOnWrite()->body = SeqStmt(std::move(new_body));
    }
    if (!var_remaps.empty() && f->attrs.defined() && !f->attrs->dict.empty()) {
      Map<String, Any> func_attrs = f->attrs->dict;
      if (PropagateRenewedVarAnnotations(var_remaps, &func_attrs)) {
        f.CopyOnWrite()->attrs = DictAttrs(std::move(func_attrs));
      }
    }
    return f;
  };
  return CreateFunctionPass(pass_func, 0, "tl.UnrollLoopSkipVF");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.UnrollLoopSkipVF", UnrollLoopSkipVF);
}

}  // namespace transform

}  // namespace tl
}  // namespace tvm
