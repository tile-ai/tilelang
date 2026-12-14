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

// Update VMI alloc-kind carrier regions whose args[0] references a TensorVar
// defined inside the carrier's own body (and therefore renewed after args[0]
// was visited by RenewStmtDefs).
class VMIAllocKindCarrierRemapper : public StmtExprMutator {
 public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit VMIAllocKindCarrierRemapper(
      const std::unordered_map<const VarObj *, Var> &remaps)
      : remaps_(remaps) {}

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                            InplaceMode inplace_mode) final {
    auto base = StmtExprMutator::Mutate_(op, inplace_mode);
    RegionStmt reg = std::move(base)
                         .ValueOrUnchanged(ffi::GetRef<Stmt>(op))
                         .as_or_throw<RegionStmt>();
    if (vmi::IsAllocKindCarrier(reg.get()) && !reg->args.empty()) {
      ffi::String kind;
      Var carrier_data = vmi::DecodeAllocKindCarrier(reg.get(), &kind, kContext);
      if (auto it = remaps_.find(carrier_data.get()); it != remaps_.end()) {
        Array<Expr> new_args = reg->args;
        new_args.Set(0, it->second);
        return RegionStmt(reg->op, std::move(new_args), reg->body_params,
                          reg->attrs, reg->body, reg->result_vars, reg->loc);
      }
    }
    return reg.same_as(ffi::GetRef<Stmt>(op)) ? UnchangedOr<Stmt>(ffi::Unchanged())
                                              : UnchangedOr<Stmt>(std::move(reg));
  }

 private:
  const std::unordered_map<const VarObj *, Var> &remaps_;
};

Stmt RemapVMIAllocKindCarriers(
    const Stmt &stmt, const std::vector<std::pair<Var, Var>> &remaps,
    size_t start_idx) {
  std::unordered_map<const VarObj *, Var> map;
  map.reserve(remaps.size() - start_idx);
  for (size_t i = start_idx; i < remaps.size(); ++i) {
    map.insert_or_assign(remaps[i].first.get(), remaps[i].second);
  }
  auto mut = ffi::make_object<VMIAllocKindCarrierRemapper>(map);
  return mut->Mutate(stmt, InplaceMode::kDisallow).ValueOrUnchanged(stmt);
}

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
      body = RenewStmtDefs(body, &var_remaps_);
      if (var_remaps_.size() > mark) {
        body = RemapVMIAllocKindCarriers(body, var_remaps_, mark);
        if (out_var_remaps_ != nullptr) {
          out_var_remaps_->insert(out_var_remaps_->end(),
                                  var_remaps_.begin() +
                                      static_cast<ptrdiff_t>(mark),
                                  var_remaps_.end());
        }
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
    return MakeStmtUnique(std::move(result).ValueUnchecked());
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
