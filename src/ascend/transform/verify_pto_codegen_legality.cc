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
 * \file verify_pto_codegen_legality.cc
 * \brief Verify PTO requirements before code generation without modifying IR.
 *
 * This pass consumes the final device TIR after LowerDeviceKernelLaunch and
 * the final layout and UB rewrites. It currently checks destination alignment
 * for ordinary explicit-mask VMI stores of b8/b16/b32 data.
 * Ordinary masked stores require provable 32-byte alignment. Stores selected
 * for 1PT_B8/B16/B32 writeback require natural element alignment (1/2/4 bytes):
 * the value must have 1/2/4/8 lanes and the mask must be a recognized
 * full-active seed with the same lane count. Bool data is excluded from this
 * check. The checker resolves byte addresses using the Analyzer facts at each
 * access. Shapes, layouts, masks and addresses are never modified. Functions
 * without a PTO target pass through unchanged.
 */

#include <tvm/ir/expr.h>
#include <tvm/ir/op.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/type.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/sym/analyzer.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/annotation.h>
#include <tvm/tirx/op/attr.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "../target_utils.h"
#include "ascend/op/builtin.h"
#include "op/builtin.h"
#include "op/operator.h"
#include "support/analyzer_context.h"
#include "op/tl_ops.h"
#include "support/prim_expr_utils.h"
#include "transform/common/stmt_attr_utils.h"

namespace tvm {
namespace tl {
namespace transform {

using namespace tirx;

namespace {

constexpr int kOrdinaryMaskedStoreAlignment = 32;

enum class StoreMode {
  kOrdinaryMasked,
  kPointStores,
};

enum class Outcome {
  kAligned,
  kMisaligned,
  kUnknown,
};

struct ByteAddress {
  enum class Kind {
    kUbRoot,
    kIntegerBase,
    kUnknown,
  };
  Kind kind = Kind::kUnknown;
  const VarObj *root = nullptr;
  PrimExpr base_bytes{ffi::UnsafeInit{}};
  PrimExpr offset_bytes{ffi::UnsafeInit{}};
  std::string error;
};

struct StoreMatch {
  bool checked = false;
  StoreMode mode = StoreMode::kOrdinaryMasked;
  const char *mode_name = "";
  int required_alignment = kOrdinaryMaskedStoreAlignment;
  int elem_bytes = 0;
  PrimType value_dtype = PrimType::Void();
  // Element type of the pointer that reaches the store after descriptor,
  // address_of, typed Var/make_tensor and pure alias resolution.  It is the
  // unit of the instruction offset; it is never defaulted to float32.
  std::optional<PrimType> pointer_dtype;
  bool has_descriptor = false;
  PrimType descriptor_dtype = PrimType::Float(32);
  PrimExpr descriptor_offset{ffi::UnsafeInit{}};
  PrimExpr instruction_offset{ffi::UnsafeInit{}};
};

struct SeedInfo {
  bool recognized = false;
  bool full_active = false;
  int64_t mask_lanes = 0;
};

struct Proof {
  Outcome outcome = Outcome::kUnknown;
  PrimExpr byte_offset{ffi::UnsafeInit{}};
  PrimExpr remainder{ffi::UnsafeInit{}};
  std::string error;
};

PrimExpr ExtractRealCondition(const PrimExpr &cond) {
  if (const auto *call = cond.as<CallObj>()) {
    if (call->op.same_as(prim::likely_op()) && call->args.size() == 1U) {
      return call->args[0].as_or_throw<PrimExpr>();
    }
  }
  return cond;
}

} // namespace

/*! Checker for ordinary explicit-mask VMI stores.  Traversal is scoped:
 * loop/branch/region bodies push and pop the pointer/pure-definition
 * maps, and the AnalyzerContext provides the existing range/condition facts. */
class PTOMaskedStoreAlignmentChecker final : public StmtExprVisitor {
public:
  explicit PTOMaskedStoreAlignmentChecker(std::string function_name)
      : function_name_(std::move(function_name)) {}

  using Base = StmtExprVisitor;
  using Base::Visit_;

  static void Run(const tirx::Function &func, std::string function_name) {
    auto checker =
        ffi::make_object<PTOMaskedStoreAlignmentChecker>(std::move(function_name));
    for (const Var &p : func->params) {
      if (const auto *tt = p->ty.as<TensorTypeObj>()) {
        for (const PrimExpr &dim : tt->shape) {
          checker->analyzer_.EnterConstraint(dim >= MakeZero(dim.ty()),
                                             /*assume_always=*/true);
        }
      }
    }
    checker->Visit(func->body);
  }

  // UB arena roots: PTO codegen materializes the merged dyn-shared
  // allocation at UB byte address 0, and MergeUBAllocations aligns the arena
  // to 32 bytes.  Only allocations known to feed that arena are roots; a raw
  // handle is never assumed aligned.  Roots are recorded in lexical order
  // during the single statement walk, so expression DAGs are never re-walked
  // by a whole-body pre-scan.
  ffi::Optional<ffi::VisitInterrupt> Visit_(const ForObj *op) final {
    auto scope = analyzer_.WithScope();
    PrimExpr extent = Range::GetExtentFromBeginEnd(op->begin, op->end);
    analyzer_.Bind(op->var, Range::FromMinExtent(op->begin, extent),
                   /*allow_override=*/true);
    analyzer_.EnterConstraint(extent > MakeZero(extent.ty()));
    if (const auto *step = op->step.as<IntImmObj>()) {
      int64_t step_val = IntImmVal(step);
      if (step_val > 1) {
        // Record the real iteration congruence so a positive constant step
        // such as i = 0, 8, 16, ... can be proven.
        analyzer_.EnterConstraint(
            tvm::floormod(op->var - op->begin,
                          MakeConst(op->var.ty(), step_val)) ==
            MakeZero(op->var.ty()));
      }
    }
    AliasScope saved = SaveAliases();
    auto res = Base::Visit_(op);
    RestoreAliases(std::move(saved));
    return res;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    auto scope = analyzer_.WithScope();
    if (op->op.same_as(tirx::launch_thread_op()) && op->args.size() >= 2U &&
        !op->body_params.empty()) {
      PrimExpr extent = op->args[1].as_or_throw<PrimExpr>();
      analyzer_.Bind(op->body_params[0],
                     Range::FromMinExtent(MakeZero(extent.ty()), extent),
                     /*allow_override=*/true);
    }
    AliasScope saved = SaveAliases();
    auto res = Base::Visit_(op);
    RestoreAliases(std::move(saved));
    return res;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const IfObj *op) final {
    Visit(op->condition);
    PrimExpr real_condition = ExtractRealCondition(op->condition);
    {
      auto then_scope = analyzer_.WithConstraint(real_condition);
      AliasScope saved = SaveAliases();
      Visit(op->then_case);
      RestoreAliases(std::move(saved));
    }
    if (op->else_case.has_value()) {
      auto else_scope = analyzer_.WithConstraint(
          analyzer_.RewriteSimplify(prim::Not(real_condition)));
      AliasScope saved = SaveAliases();
      Visit(op->else_case.value());
      RestoreAliases(std::move(saved));
    }
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const EvaluateObj *op) final {
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(tirx::assume_always_op()) &&
          call->args.size() == 1U) {
        if (auto cond = call->args[0].as<PrimExpr>()) {
          analyzer_.EnterConstraint(cond.value(), /*assume_always=*/true);
        }
      }
    }
    return Base::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const BindObj *op) final {
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(tirx::alloc_tensor_op())) {
        if (auto tv = op->var.as<TensorVar>()) {
          const ffi::String scope = tv.value().scope().name();
          if (scope == "shared.dyn" || scope == "shared") {
            ub_roots_.insert(tv.value().get());
          }
        }
        for (const Expr &arg : call->args) {
          Visit(arg);
        }
        return std::nullopt;
      } else if (call->op.same_as(tirx::decl_tensor_op()) &&
                 !call->args.empty()) {
        pointer_defs_.insert_or_assign(op->var.get(), call->args[0]);
        Visit(call->args[0]);
        return std::nullopt;
      }
    }
    std::unordered_set<const VarObj *> visiting{op->var.get()};
    ExprMemo memo;
    ScalarFacts facts = AnalyzeScalar(op->value, &visiting, &memo);
    if (facts.needs_generic_visit) {
      Visit(op->value);
    }
    RegisterDefinition(op->var.get(), op->value, facts);
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const prim::LetObj *op) final {
    std::unordered_set<const VarObj *> visiting{op->var.get()};
    ExprMemo value_memo;
    ScalarFacts value_facts = AnalyzeScalar(op->value, &visiting, &value_memo);
    if (value_facts.needs_generic_visit) {
      Visit(op->value);
    }
    auto scope = analyzer_.WithScope();
    AliasScope saved = SaveAliases();
    RegisterDefinition(op->var.get(), op->value, value_facts);
    std::unordered_set<const VarObj *> body_visiting{op->var.get()};
    ExprMemo body_memo;
    ScalarFacts body_facts =
        AnalyzeScalar(op->body, &body_visiting, &body_memo);
    if (body_facts.needs_generic_visit) {
      Visit(op->body);
    }
    RestoreAliases(std::move(saved));
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
    if (op->op.same_as(tl::vmi_vstore())) {
      CheckStore(op);
    }
    auto res = Base::Visit_(op);
    if (op->attrs.has_value()) {
      tl::VisitCallAttrsWith(
          op->attrs, [this](const Expr &e) { this->Visit(e); },
          [](const Var &) {});
    }
    return res;
  }

private:
  struct AliasScope {
    std::unordered_map<const VarObj *, Expr> pointer_defs;
    std::unordered_map<const VarObj *, PrimExpr> value_defs;
  };

  AliasScope SaveAliases() const {
    return AliasScope{pointer_defs_, value_defs_};
  }

  void RestoreAliases(AliasScope saved) {
    pointer_defs_ = std::move(saved.pointer_defs);
    value_defs_ = std::move(saved.value_defs);
  }

  struct ScalarFacts {
    bool origin_safe = false;
    bool needs_generic_visit = false;
    bool has_shared_node = false;
    bool has_tl_cast = false;
  };
  using ExprMemo = std::unordered_map<const ffi::Object *, ScalarFacts>;
  using CanonMemo = std::unordered_map<const ffi::Object *, PrimExpr>;

  static bool IsAnalyzerSafeTlCast(const CallObj *call) {
    if (call == nullptr || !call->op.same_as(tl::tl_cast_op()) ||
        call->args.size() != 1U) {
      return false;
    }
    auto dst_ty = call->ty.as<PrimType>();
    auto src_expr = call->args[0].as<PrimExpr>();
    if (!dst_ty.has_value() || !src_expr.has_value()) {
      return false;
    }
    const PrimType dst = dst_ty.value();
    const PrimType src = src_expr.value().ty();
    if (!(IsIntType(dst) || IsUIntType(dst)) ||
        !(IsIntType(src) || IsUIntType(src)) || !dst.IsScalar() ||
        !src.IsScalar() || dst.bits() < 8 || src.bits() < 8) {
      return false;
    }
    const bool is_lossless =
        (IsIntType(dst) && dst.bits() > src.bits()) ||
        (IsIntType(dst) == IsIntType(src) && dst.bits() >= src.bits());
    if (!is_lossless) {
      return false;
    }
    if (call->attrs.has_value()) {
      auto annos = tl::GetCallAnnotations(call);
      if (annos.Get("round").has_value() ||
          annos.Get("tl.cast_dtype").has_value()) {
        return false;
      }
      if (auto sat = annos.Get("sat")) {
        if (!sat.value().as<IntImmObj>() &&
            !sat.value().try_cast<int64_t>() &&
            !sat.value().try_cast<bool>()) {
          return false;
        }
      }
    }
    return true;
  }

  ScalarFacts AnalyzeScalar(const Expr &value,
                            std::unordered_set<const VarObj *> *visiting,
                            ExprMemo *memo, int depth = 0) {
    constexpr int kMaxExpressionRecursionGuard = 4096;
    if (depth > kMaxExpressionRecursionGuard) {
      return ScalarFacts{false, true, false, false};
    }
    auto prim_opt = value.as<PrimExpr>();
    if (!prim_opt.has_value()) {
      return ScalarFacts{false, true, false, false};
    }
    const PrimExpr &prim_value = prim_opt.value();
    const PrimType dtype = prim_value.ty();
    if (value.as<IntImmObj>() || value.as<FloatImmObj>() ||
        value.as<StringImmObj>()) {
      return ScalarFacts{true, false, false, false};
    }
    if (const auto *var = value.as<VarObj>()) {
      if (visiting->count(var) != 0) {
        return ScalarFacts{false, false, false, false};
      }
      auto safe_it = var_origin_safe_.find(var);
      if (safe_it != var_origin_safe_.end()) {
        return ScalarFacts{safe_it->second, false, false, false};
      }
      auto def_it = value_defs_.find(var);
      if (def_it == value_defs_.end()) {
        return ScalarFacts{true, false, false, false};
      }
      visiting->insert(var);
      ExprMemo def_memo;
      ScalarFacts def_facts =
          AnalyzeScalar(def_it->second, visiting, &def_memo, depth + 1);
      visiting->erase(var);
      var_origin_safe_[var] = def_facts.origin_safe;
      return ScalarFacts{def_facts.origin_safe, false, false, false};
    }
    auto memo_it = memo->find(value.get());
    if (memo_it != memo->end()) {
      return ScalarFacts{memo_it->second.origin_safe,
                         memo_it->second.needs_generic_visit, true,
                         memo_it->second.has_tl_cast};
    }
    auto child = [&](const Expr &expr) {
      return AnalyzeScalar(expr, visiting, memo, depth + 1);
    };
    const bool scalar_root = !IsHandleType(dtype) && dtype.IsScalar();
    auto binary = [&](const Expr &a, const Expr &b) {
      ScalarFacts fa = child(a);
      ScalarFacts fb = child(b);
      ScalarFacts out;
      out.origin_safe = scalar_root && fa.origin_safe && fb.origin_safe;
      out.needs_generic_visit =
          fa.needs_generic_visit || fb.needs_generic_visit;
      out.has_shared_node = fa.has_shared_node || fb.has_shared_node;
      out.has_tl_cast = fa.has_tl_cast || fb.has_tl_cast;
      return out;
    };
    auto ternary = [&](const Expr &a, const Expr &b, const Expr &c) {
      ScalarFacts fa = child(a);
      ScalarFacts fb = child(b);
      ScalarFacts fc = child(c);
      ScalarFacts out;
      out.origin_safe =
          scalar_root && fa.origin_safe && fb.origin_safe && fc.origin_safe;
      out.needs_generic_visit = fa.needs_generic_visit ||
                                fb.needs_generic_visit ||
                                fc.needs_generic_visit;
      out.has_shared_node =
          fa.has_shared_node || fb.has_shared_node || fc.has_shared_node;
      out.has_tl_cast = fa.has_tl_cast || fb.has_tl_cast || fc.has_tl_cast;
      return out;
    };
    ScalarFacts facts;
    if (const auto *node = value.as<prim::CastObj>()) {
      ScalarFacts c = child(node->value);
      facts.origin_safe = scalar_root && c.origin_safe;
      facts.needs_generic_visit = c.needs_generic_visit;
      facts.has_shared_node = c.has_shared_node;
      facts.has_tl_cast = c.has_tl_cast;
    } else if (const auto *call = value.as<CallObj>()) {
      if (call->op.same_as(tl::tl_cast_op()) && call->args.size() == 1U) {
        ScalarFacts c = child(call->args[0]);
        facts.origin_safe = scalar_root && c.origin_safe;
        facts.needs_generic_visit = c.needs_generic_visit;
        facts.has_shared_node = c.has_shared_node;
        facts.has_tl_cast = c.has_tl_cast || IsAnalyzerSafeTlCast(call);
      } else {
        facts = ScalarFacts{false, true, false, false};
      }
    } else if (const auto *node = value.as<prim::AddObj>()) {
      facts = binary(node->a, node->b);
    } else if (const auto *node = value.as<prim::SubObj>()) {
      facts = binary(node->a, node->b);
    } else if (const auto *node = value.as<prim::MulObj>()) {
      facts = binary(node->a, node->b);
    } else if (const auto *node = value.as<prim::DivObj>()) {
      facts = binary(node->a, node->b);
    } else if (const auto *node = value.as<prim::FloorDivObj>()) {
      facts = binary(node->a, node->b);
    } else if (const auto *node = value.as<prim::ModObj>()) {
      facts = binary(node->a, node->b);
    } else if (const auto *node = value.as<prim::FloorModObj>()) {
      facts = binary(node->a, node->b);
    } else if (const auto *node = value.as<prim::MinObj>()) {
      facts = binary(node->a, node->b);
    } else if (const auto *node = value.as<prim::MaxObj>()) {
      facts = binary(node->a, node->b);
    } else if (const auto *node = value.as<prim::SelectObj>()) {
      facts = ternary(node->condition, node->true_value, node->false_value);
    } else if (const auto *node = value.as<prim::LEObj>()) {
      facts = binary(node->a, node->b);
    } else if (const auto *node = value.as<prim::LTObj>()) {
      facts = binary(node->a, node->b);
    } else if (const auto *node = value.as<prim::GTObj>()) {
      facts = binary(node->a, node->b);
    } else if (const auto *node = value.as<prim::GEObj>()) {
      facts = binary(node->a, node->b);
    } else if (const auto *node = value.as<prim::EQObj>()) {
      facts = binary(node->a, node->b);
    } else if (const auto *node = value.as<prim::NEObj>()) {
      facts = binary(node->a, node->b);
    } else if (const auto *node = value.as<prim::AndObj>()) {
      facts = binary(node->a, node->b);
    } else if (const auto *node = value.as<prim::OrObj>()) {
      facts = binary(node->a, node->b);
    } else if (const auto *node = value.as<prim::NotObj>()) {
      ScalarFacts c = child(node->a);
      facts.origin_safe = scalar_root && c.origin_safe;
      facts.needs_generic_visit = c.needs_generic_visit;
      facts.has_shared_node = c.has_shared_node;
      facts.has_tl_cast = c.has_tl_cast;
    } else if (const auto *node = value.as<TensorLoadObj>()) {
      bool needs = false;
      bool shared = false;
      for (const auto &index : node->indices) {
        ScalarFacts f = child(index);
        needs = needs || f.needs_generic_visit;
        shared = shared || f.has_shared_node;
      }
      facts = ScalarFacts{false, needs, shared, false};
    } else if (const auto *node = value.as<prim::RampObj>()) {
      ScalarFacts f = binary(node->base, node->stride);
      facts = ScalarFacts{false, f.needs_generic_visit, f.has_shared_node,
                          false};
    } else if (const auto *node = value.as<prim::BroadcastObj>()) {
      ScalarFacts f = child(node->value);
      facts = ScalarFacts{false, f.needs_generic_visit, f.has_shared_node,
                          false};
    } else if (const auto *node = value.as<prim::ShuffleObj>()) {
      bool needs = false;
      bool shared = false;
      for (const auto &vector : node->vectors) {
        ScalarFacts f = child(vector);
        needs = needs || f.needs_generic_visit;
        shared = shared || f.has_shared_node;
      }
      for (const auto &index : node->indices) {
        ScalarFacts f = child(index);
        needs = needs || f.needs_generic_visit;
        shared = shared || f.has_shared_node;
      }
      facts = ScalarFacts{false, needs, shared, false};
    } else {
      facts = ScalarFacts{false, true, false, false};
    }
    (*memo)[value.get()] = facts;
    return facts;
  }

  PrimExpr CanonicalizeForAnalyzer(const PrimExpr &value, CanonMemo *memo) {
    if (value.as<IntImmObj>() || value.as<FloatImmObj>() ||
        value.as<StringImmObj>() || value.as<VarObj>()) {
      return value;
    }
    auto memo_it = memo->find(value.get());
    if (memo_it != memo->end()) {
      return memo_it->second;
    }
    auto canon = [&](const PrimExpr &expr) {
      return CanonicalizeForAnalyzer(expr, memo);
    };
    PrimExpr rebuilt{ffi::UnsafeInit{}};
    if (const auto *node = value.as<prim::CastObj>()) {
      rebuilt = prim::Cast(value.ty(), canon(node->value), node->loc);
    } else if (const auto *call = value.as<CallObj>()) {
      if (IsAnalyzerSafeTlCast(call)) {
        rebuilt = prim::Cast(call->ty.as_or_throw<PrimType>(),
                             canon(call->args[0].as_or_throw<PrimExpr>()),
                             call->loc);
      } else if (call->op.same_as(tl::tl_cast_op()) &&
                 call->args.size() == 1U) {
        if (auto inner = call->args[0].as<PrimExpr>()) {
          rebuilt = Call(call->ty, call->op, {canon(inner.value())},
                         call->attrs, call->ty_args, call->loc)
                        .as_or_throw<PrimExpr>();
        }
      }
    } else if (const auto *node = value.as<prim::AddObj>()) {
      rebuilt = prim::Add(canon(node->a), canon(node->b), node->loc);
    } else if (const auto *node = value.as<prim::SubObj>()) {
      rebuilt = prim::Sub(canon(node->a), canon(node->b), node->loc);
    } else if (const auto *node = value.as<prim::MulObj>()) {
      rebuilt = prim::Mul(canon(node->a), canon(node->b), node->loc);
    } else if (const auto *node = value.as<prim::DivObj>()) {
      rebuilt = prim::Div(canon(node->a), canon(node->b), node->loc);
    } else if (const auto *node = value.as<prim::FloorDivObj>()) {
      rebuilt = prim::FloorDiv(canon(node->a), canon(node->b), node->loc);
    } else if (const auto *node = value.as<prim::ModObj>()) {
      rebuilt = prim::Mod(canon(node->a), canon(node->b), node->loc);
    } else if (const auto *node = value.as<prim::FloorModObj>()) {
      rebuilt = prim::FloorMod(canon(node->a), canon(node->b), node->loc);
    } else if (const auto *node = value.as<prim::MinObj>()) {
      rebuilt = prim::Min(canon(node->a), canon(node->b), node->loc);
    } else if (const auto *node = value.as<prim::MaxObj>()) {
      rebuilt = prim::Max(canon(node->a), canon(node->b), node->loc);
    } else if (const auto *node = value.as<prim::SelectObj>()) {
      rebuilt = prim::Select(canon(node->condition), canon(node->true_value),
                             canon(node->false_value), node->loc);
    } else if (const auto *node = value.as<prim::LEObj>()) {
      rebuilt = prim::LE(canon(node->a), canon(node->b), node->loc);
    } else if (const auto *node = value.as<prim::LTObj>()) {
      rebuilt = prim::LT(canon(node->a), canon(node->b), node->loc);
    } else if (const auto *node = value.as<prim::GTObj>()) {
      rebuilt = prim::GT(canon(node->a), canon(node->b), node->loc);
    } else if (const auto *node = value.as<prim::GEObj>()) {
      rebuilt = prim::GE(canon(node->a), canon(node->b), node->loc);
    } else if (const auto *node = value.as<prim::EQObj>()) {
      rebuilt = prim::EQ(canon(node->a), canon(node->b), node->loc);
    } else if (const auto *node = value.as<prim::NEObj>()) {
      rebuilt = prim::NE(canon(node->a), canon(node->b), node->loc);
    } else if (const auto *node = value.as<prim::AndObj>()) {
      rebuilt = prim::And(canon(node->a), canon(node->b), node->loc);
    } else if (const auto *node = value.as<prim::OrObj>()) {
      rebuilt = prim::Or(canon(node->a), canon(node->b), node->loc);
    } else if (const auto *node = value.as<prim::NotObj>()) {
      rebuilt = prim::Not(canon(node->a), node->loc);
    }
    if (!rebuilt.defined()) {
      memo->insert_or_assign(value.get(), value);
      return value;
    }
    PrimVar fresh("__pto_align_dag_" + std::to_string(next_dag_symbol_++),
                  rebuilt.ty());
    analyzer_.Bind(fresh, rebuilt, /*allow_override=*/true);
    memo->insert_or_assign(value.get(), fresh);
    return fresh;
  }

  void RegisterDefinition(const VarObj *var, const Expr &value,
                          const ScalarFacts &facts) {
    if (IsHandleType(value->ty) || value->ty.as<TensorTypeObj>()) {
      pointer_defs_.insert_or_assign(var, value);
      return;
    }
    auto prim_opt = value.as<PrimExpr>();
    if (!prim_opt.has_value()) {
      return;
    }
    const PrimExpr &prim_value = prim_opt.value();
    value_defs_.insert_or_assign(var, prim_value);
    const PrimType value_ty = prim_value.ty();
    const bool safe =
        value_ty.IsScalar() && !IsHandleType(value_ty) && facts.origin_safe;
    var_origin_safe_[var] = safe;
    if (!safe) {
      return;
    }
    Var var_ref = ffi::GetRef<Var>(var);
    if (facts.has_shared_node || facts.has_tl_cast) {
      CanonMemo canon_memo;
      PrimExpr canonical = CanonicalizeForAnalyzer(prim_value, &canon_memo);
      analyzer_.Bind(var_ref, canonical, /*allow_override=*/true);
    } else {
      analyzer_.Bind(var_ref, prim_value, /*allow_override=*/true);
    }
  }

  std::optional<int64_t> ResolveMaskActiveCount(const PrimExpr &expr) const {
    PrimExpr current = expr;
    std::unordered_set<const VarObj *> seen;
    while (const auto *var = current.as<VarObj>()) {
      if (!seen.insert(var).second) {
        return std::nullopt;
      }
      auto it = value_defs_.find(var);
      if (it == value_defs_.end()) {
        return std::nullopt;
      }
      current = it->second;
    }
    if (const auto *imm = current.as<IntImmObj>()) {
      return IntImmVal(imm);
    }
    return std::nullopt;
  }

  PrimExpr ResolvePureAlias(const PrimExpr &expr) const {
    PrimExpr current = expr;
    std::unordered_set<const VarObj *> seen;
    while (const auto *var = current.as<VarObj>()) {
      if (!seen.insert(var).second) {
        return current;
      }
      auto it = value_defs_.find(var);
      if (it == value_defs_.end()) {
        return current;
      }
      current = it->second;
    }
    return current;
  }

  SeedInfo ClassifyMaskSeed(const PrimExpr &mask) const {
    SeedInfo info;
    const PrimType mask_dtype = mask.ty();
    if (!IsBoolType(mask_dtype) || mask_dtype.IsScalableVector()) {
      return info;
    }
    const int64_t lanes = mask_dtype.lanes();
    if (lanes <= 0) {
      return info;
    }
    info.mask_lanes = lanes;
    PrimExpr resolved = ResolvePureAlias(mask);
    const auto *call = resolved.as<CallObj>();
    if (call == nullptr) {
      return info;
    }
    auto opt_op = call->op.as<Op>();
    if (!opt_op.has_value()) {
      return info;
    }
    const std::string &name = opt_op.value()->name;
    if (name == "tl.vmi.create_mask") {
      info.recognized = true;
      if (!call->args.empty()) {
        if (auto arg0 = call->args[0].as<PrimExpr>()) {
          std::optional<int64_t> active = ResolveMaskActiveCount(arg0.value());
          info.full_active = active.has_value() && *active >= info.mask_lanes;
        }
      }
      return info;
    }
    if (name == "tl.vmi.pset" && !call->args.empty()) {
      if (const auto *dist = call->args[0].as<StringImmObj>()) {
        if (dist->value == "PAT_ALL") {
          info.recognized = true;
          info.full_active = true;
        }
      }
    }
    return info;
  }

  std::optional<PrimType> DecodeAccessDType(const Expr &annotation) const {
    const auto *call = annotation.as<CallObj>();
    if (call == nullptr) {
      return std::nullopt;
    }
    std::string n;
    if (!call->args.empty()) {
      if (const auto *name = call->args[0].as<StringImmObj>()) {
        n = name->value;
      }
    }
    if (n.empty()) {
      bool is_type_ann = call->op.same_as(tl::type_annotation());
      if (!is_type_ann) {
        if (auto opt_op = call->op.as<Op>()) {
          const std::string &op_name = opt_op.value()->name;
          is_type_ann = (op_name == "tl.type_annotation" ||
                         op_name == "tirx.type_annotation");
        }
      }
      if (!is_type_ann) {
        return std::nullopt;
      }
      auto prim_opt = call->ty.as<PrimType>();
      if (!prim_opt.has_value()) {
        return std::nullopt;
      }
      const PrimType &annotated = prim_opt.value();
      if (IsHandleType(annotated) || annotated.IsVoid() ||
          !annotated.IsScalar()) {
        return std::nullopt;
      }
      return annotated;
    }
    if (n == "float" || n == "float32")
      return PrimType::Float(32);
    if (n == "half" || n == "float16")
      return PrimType::Float(16);
    if (n == "bfloat16" || n == "bfloat16_t")
      return PrimType::BFloat(16);
    if (n == "float8_e4m3" || n == "float8_e4m3fn") {
      return PrimType(DLDataTypeCode::kDLFloat8_e4m3fn, 8, 1);
    }
    if (n == "float8_e5m2")
      return PrimType(DLDataTypeCode::kDLFloat8_e5m2, 8, 1);
    if (n == "int8")
      return PrimType::Int(8);
    if (n == "uint8")
      return PrimType::UInt(8);
    if (n == "int16")
      return PrimType::Int(16);
    if (n == "uint16")
      return PrimType::UInt(16);
    if (n == "int32")
      return PrimType::Int(32);
    if (n == "uint32")
      return PrimType::UInt(32);
    if (n == "int64")
      return PrimType::Int(64);
    if (n == "uint64")
      return PrimType::UInt(64);
    return std::nullopt;
  }

  std::optional<PrimType>
  PointerAnnotationElementType(const VarObj *var) const {
    if (const auto *tt = var->ty.as<TensorTypeObj>()) {
      const PrimType &dtype = tt->dtype;
      if (dtype.IsVoid() || IsHandleType(dtype) || !dtype.IsScalar()) {
        return std::nullopt;
      }
      return dtype;
    }
    const auto *ptr = var->ty.as<PtrTypeObj>();
    if (ptr == nullptr) {
      return std::nullopt;
    }
    const auto *prim = ptr->element_type.as<PrimTypeObj>();
    if (prim == nullptr) {
      return std::nullopt;
    }
    PrimType dtype = ffi::GetRef<PrimType>(prim);
    if (dtype.IsVoid() || IsHandleType(dtype) || !dtype.IsScalar()) {
      return std::nullopt;
    }
    return dtype;
  }

  std::optional<PrimType>
  ResolvePointerElementType(const Expr &ptr,
                            std::unordered_set<const VarObj *> *visiting,
                            int nesting = 0) const {
    constexpr int kMaxPointerExpressionNesting = 4096;
    if (nesting > kMaxPointerExpressionNesting) {
      return std::nullopt;
    }
    const VarObj *defining_var = nullptr;
    Expr current = ptr;
    while (const auto *var = current.as<VarObj>()) {
      if (!visiting->insert(var).second) {
        return std::nullopt;
      }
      auto def_it = pointer_defs_.find(var);
      if (def_it == pointer_defs_.end()) {
        return PointerAnnotationElementType(var);
      }
      defining_var = var;
      current = def_it->second;
    }
    if (const auto *call = current.as<CallObj>()) {
      if (call->op.same_as(tl::tvm_access_ptr())) {
        if (!call->args.empty()) {
          return DecodeAccessDType(call->args[0]);
        }
        return std::nullopt;
      }
      if (call->op.same_as(tl::access_ptr())) {
        if (!call->args.empty()) {
          if (const auto *load = call->args[0].as<TensorLoadObj>()) {
            if (auto prim = load->ty.as<PrimType>()) {
              PrimType dtype = ElementOf(prim.value());
              if (!dtype.IsVoid() && !IsHandleType(dtype)) {
                return dtype;
              }
            }
          }
        }
        return std::nullopt;
      }
      if (call->op.same_as(tirx::address_of_op())) {
        if (call->args.size() == 1U) {
          if (const auto *load = call->args[0].as<TensorLoadObj>()) {
            if (auto prim = load->ty.as<PrimType>()) {
              PrimType dtype = ElementOf(prim.value());
              if (!dtype.IsVoid() && !IsHandleType(dtype)) {
                return dtype;
              }
            }
          }
        }
        return std::nullopt;
      }
      if (call->op.same_as(tirx::tensor_data_ptr_op()) &&
          call->args.size() == 1U) {
        return ResolvePointerElementType(call->args[0], visiting, nesting + 1);
      }
      if (call->op.same_as(tirx::ptr_byte_offset_op()) &&
          call->args.size() == 2U) {
        if (const auto *pt = call->ty.as<PtrTypeObj>()) {
          if (const auto *prim = pt->element_type.as<PrimTypeObj>()) {
            PrimType dtype = ffi::GetRef<PrimType>(prim);
            if (!dtype.IsVoid() && !IsHandleType(dtype) && dtype.IsScalar()) {
              return dtype;
            }
          }
        }
        return ResolvePointerElementType(call->args[0], visiting, nesting + 1);
      }
      if (call->op.same_as(tirx::handle_add_byte_offset_op()) &&
          call->args.size() == 2U) {
        return ResolvePointerElementType(call->args[0], visiting, nesting + 1);
      }
      if (call->op.same_as(tirx::reinterpret_op()) &&
          call->args.size() == 1U) {
        if (IsHandleType(call->args[0]->ty)) {
          return ResolvePointerElementType(call->args[0], visiting,
                                           nesting + 1);
        }
        if (defining_var != nullptr) {
          return PointerAnnotationElementType(defining_var);
        }
        return std::nullopt;
      }
    }
    return std::nullopt;
  }

  StoreMatch MatchStore(const CallObj *op) const {
    StoreMatch match;
    auto annotations = tl::GetCallAnnotations(op);
    for (const auto &entry : annotations) {
      const std::string key = entry.first;
      if (key == "dist_mode" || key == "group" || key == "stride" ||
          key == "block_stride" || key == "repeat_stride" || key == "pmode") {
        return match;
      }
    }
    // Masked ordinary form is (value, ptr, instruction_offset, mask).
    if (op->args.size() != 4U) {
      return match;
    }
    auto val_prim = op->args[0].as<PrimExpr>();
    auto instr_off = op->args[2].as<PrimExpr>();
    auto mask_prim = op->args[3].as<PrimExpr>();
    if (!val_prim.has_value() || !instr_off.has_value() ||
        !mask_prim.has_value()) {
      return match;
    }
    const PrimType value_dtype = val_prim.value().ty();
    const PrimType elem = ElementOf(value_dtype);
    if (IsBoolType(elem)) {
      return match;
    }
    const int bits = elem.bits();
    if (bits != 8 && bits != 16 && bits != 32) {
      return match;
    }
    const PrimType mask_dtype = mask_prim.value().ty();
    if (!IsBoolType(mask_dtype)) {
      return match;
    }
    match.checked = true;
    match.value_dtype = value_dtype;
    match.elem_bytes = bits / 8;
    if (const auto *ptr_call = op->args[1].as<CallObj>()) {
      if (ptr_call->op.same_as(tl::tvm_access_ptr()) &&
          ptr_call->args.size() == 5U) {
        match.has_descriptor = true;
        match.descriptor_offset = ptr_call->args[2].as_or_throw<PrimExpr>();
        if (auto dtype = DecodeAccessDType(ptr_call->args[0])) {
          match.descriptor_dtype = dtype.value();
        }
      }
    }
    match.instruction_offset = instr_off.value();
    const int64_t lanes = value_dtype.lanes();
    const bool point_candidate =
        lanes == 1 || lanes == 2 || lanes == 4 || lanes == 8;
    const SeedInfo seed = ClassifyMaskSeed(mask_prim.value());
    if (point_candidate && seed.recognized && seed.full_active &&
        seed.mask_lanes == lanes) {
      match.mode = StoreMode::kPointStores;
      match.mode_name = "point";
      match.required_alignment = bits / 8;
    } else {
      match.mode = StoreMode::kOrdinaryMasked;
      match.mode_name = "ordinary masked";
      match.required_alignment = kOrdinaryMaskedStoreAlignment;
    }
    return match;
  }

  ByteAddress UnknownAddress(const std::string &why) const {
    ByteAddress addr;
    addr.kind = ByteAddress::Kind::kUnknown;
    addr.error = why;
    return addr;
  }

  ByteAddress ResolveAddress(const Expr &ptr,
                             std::unordered_set<const VarObj *> *visiting,
                             int nesting = 0) {
    constexpr int kMaxPointerExpressionNesting = 4096;
    if (nesting > kMaxPointerExpressionNesting) {
      return UnknownAddress(
          "pointer expression nesting exceeds the stack-safety guard");
    }
    Expr current = ptr;
    while (const auto *var = current.as<VarObj>()) {
      if (!visiting->insert(var).second) {
        return UnknownAddress("pointer alias cycle at `" +
                              std::string(var->name) + "`");
      }
      auto def_it = pointer_defs_.find(var);
      if (def_it == pointer_defs_.end()) {
        break;
      }
      current = def_it->second;
    }
    if (const auto *var = current.as<VarObj>()) {
      if (ub_roots_.count(var) != 0) {
        ByteAddress addr;
        addr.kind = ByteAddress::Kind::kUbRoot;
        addr.root = var;
        addr.base_bytes = IntImm(PrimType::Int(64), 0);
        addr.offset_bytes = IntImm(PrimType::Int(64), 0);
        return addr;
      }
      return UnknownAddress("pointer origin unavailable for `" +
                            std::string(var->name) + "`");
    }
    if (const auto *call = current.as<CallObj>()) {
      if (call->op.same_as(tl::tvm_access_ptr())) {
        TVM_FFI_ICHECK_EQ(call->args.size(), 5U)
            << "tvm_access_ptr expects 5 arguments";
        auto dtype = DecodeAccessDType(call->args[0]);
        if (!dtype.has_value()) {
          return UnknownAddress("access pointer element type is unavailable");
        }
        ByteAddress base = ResolveAddress(call->args[1], visiting, nesting + 1);
        if (base.kind == ByteAddress::Kind::kUnknown) {
          return base;
        }
        PrimExpr offset = call->args[2].as_or_throw<PrimExpr>();
        base.offset_bytes = analyzer_.Simplify(
            base.offset_bytes +
            prim::cast(offset * IntImm(PrimType::Int(64),
                                      dtype.value().bits() / 8),
                      PrimType::Int(64)));
        return base;
      }
      if (call->op.same_as(tirx::tensor_data_ptr_op()) &&
          call->args.size() == 1U) {
        return ResolveAddress(call->args[0], visiting, nesting + 1);
      }
      if ((call->op.same_as(tirx::ptr_byte_offset_op()) ||
           call->op.same_as(tirx::handle_add_byte_offset_op())) &&
          call->args.size() == 2U) {
        ByteAddress base = ResolveAddress(call->args[0], visiting, nesting + 1);
        if (base.kind == ByteAddress::Kind::kUnknown) {
          return base;
        }
        PrimExpr byte_off = call->args[1].as_or_throw<PrimExpr>();
        base.offset_bytes = analyzer_.Simplify(
            base.offset_bytes + prim::cast(byte_off, PrimType::Int(64)));
        return base;
      }
      if (call->op.same_as(tirx::address_of_op())) {
        if (call->args.size() != 1U) {
          return UnknownAddress("address_of expects one argument");
        }
        const auto *load = call->args[0].as<TensorLoadObj>();
        if (load == nullptr) {
          return UnknownAddress("address_of expects a TensorLoad");
        }
        if (load->indices.size() != 1U) {
          return UnknownAddress(
              "address_of with a non-flat index is unsupported");
        }
        ByteAddress base = ResolveAddress(load->source, visiting, nesting + 1);
        if (base.kind == ByteAddress::Kind::kUnknown) {
          return base;
        }
        PrimExpr load_ty_bits =
            IntImm(PrimType::Int(64), load->ty.as_or_throw<PrimType>().bits() / 8);
        base.offset_bytes = analyzer_.Simplify(
            base.offset_bytes +
            prim::cast(load->indices[0] * load_ty_bits, PrimType::Int(64)));
        return base;
      }
      if (call->op.same_as(tirx::reinterpret_op()) &&
          call->args.size() == 1U && IsHandleType(current->ty)) {
        if (IsHandleType(call->args[0]->ty)) {
          return ResolveAddress(call->args[0], visiting, nesting + 1);
        }
        if (auto prim = call->args[0].as<PrimExpr>();
            prim.has_value() && prim.value().ty().IsScalar()) {
          ByteAddress addr;
          addr.kind = ByteAddress::Kind::kIntegerBase;
          addr.base_bytes = prim::cast(prim.value(), PrimType::Int(64));
          addr.offset_bytes = IntImm(PrimType::Int(64), 0);
          return addr;
        }
      }
    }
    return UnknownAddress("unrecognized pointer expression");
  }

  PrimExpr NormalizeTlCastForAnalyzer(const PrimExpr &expr, CanonMemo *memo) {
    if (expr.as<IntImmObj>() || expr.as<FloatImmObj>() ||
        expr.as<StringImmObj>() || expr.as<VarObj>()) {
      return expr;
    }
    auto it = memo->find(expr.get());
    if (it != memo->end()) {
      return it->second;
    }
    auto norm = [&](const PrimExpr &e) {
      return NormalizeTlCastForAnalyzer(e, memo);
    };
    PrimExpr out = expr;
    if (const auto *call = expr.as<CallObj>()) {
      if (IsAnalyzerSafeTlCast(call)) {
        out = prim::Cast(call->ty.as_or_throw<PrimType>(),
                         norm(call->args[0].as_or_throw<PrimExpr>()),
                         call->loc);
      }
    } else if (const auto *node = expr.as<prim::CastObj>()) {
      PrimExpr v = norm(node->value);
      if (!v.same_as(node->value)) {
        out = prim::Cast(expr.ty(), std::move(v), node->loc);
      }
    } else if (const auto *node = expr.as<prim::AddObj>()) {
      PrimExpr a = norm(node->a);
      PrimExpr b = norm(node->b);
      if (!a.same_as(node->a) || !b.same_as(node->b)) {
        out = prim::Add(std::move(a), std::move(b), node->loc);
      }
    } else if (const auto *node = expr.as<prim::SubObj>()) {
      PrimExpr a = norm(node->a);
      PrimExpr b = norm(node->b);
      if (!a.same_as(node->a) || !b.same_as(node->b)) {
        out = prim::Sub(std::move(a), std::move(b), node->loc);
      }
    } else if (const auto *node = expr.as<prim::MulObj>()) {
      PrimExpr a = norm(node->a);
      PrimExpr b = norm(node->b);
      if (!a.same_as(node->a) || !b.same_as(node->b)) {
        out = prim::Mul(std::move(a), std::move(b), node->loc);
      }
    } else if (const auto *node = expr.as<prim::FloorDivObj>()) {
      PrimExpr a = norm(node->a);
      PrimExpr b = norm(node->b);
      if (!a.same_as(node->a) || !b.same_as(node->b)) {
        out = prim::FloorDiv(std::move(a), std::move(b), node->loc);
      }
    } else if (const auto *node = expr.as<prim::FloorModObj>()) {
      PrimExpr a = norm(node->a);
      PrimExpr b = norm(node->b);
      if (!a.same_as(node->a) || !b.same_as(node->b)) {
        out = prim::FloorMod(std::move(a), std::move(b), node->loc);
      }
    }
    memo->insert_or_assign(expr.get(), out);
    return out;
  }

  Proof Prove(const ByteAddress &address, const PrimExpr &extra_bytes,
              int required_alignment) {
    Proof proof;
    if (required_alignment <= 1) {
      proof.outcome = Outcome::kAligned;
      return proof;
    }
    if (address.kind == ByteAddress::Kind::kUnknown) {
      proof.outcome = Outcome::kUnknown;
      proof.error = address.error;
      return proof;
    }
    PrimExpr base = address.base_bytes.defined()
                        ? address.base_bytes
                        : PrimExpr(IntImm(PrimType::Int(64), 0));
    CanonMemo norm_memo;
    PrimExpr raw_total =
        prim::cast(base, PrimType::Int(64)) +
        NormalizeTlCastForAnalyzer(address.offset_bytes, &norm_memo) +
        NormalizeTlCastForAnalyzer(extra_bytes, &norm_memo);
    PrimExpr total = analyzer_.Simplify(raw_total);
    proof.byte_offset = total;
    PrimExpr remainder = analyzer_.Simplify(
        tvm::floormod(total, IntImm(PrimType::Int(64), required_alignment)));
    proof.remainder = remainder;
    if (analyzer_.CanProve(remainder == IntImm(PrimType::Int(64), 0))) {
      proof.outcome = Outcome::kAligned;
    } else if (analyzer_.CanProve(remainder != IntImm(PrimType::Int(64), 0))) {
      proof.outcome = Outcome::kMisaligned;
    } else {
      proof.outcome = Outcome::kUnknown;
      proof.error = "cannot prove alignment for every execution";
    }
    return proof;
  }

  void ReportFailure(const StoreMatch &match, size_t store_index,
                     const ByteAddress &address, const Proof &proof) const {
    std::ostringstream oss;
    oss << "[VerifyPTOCodegenLegality] kernel=" << function_name_ << ", store=#"
        << store_index << ": ";
    if (proof.outcome == Outcome::kMisaligned) {
      oss << "destination is misaligned: byte remainder=" << proof.remainder
          << ", required alignment=" << match.required_alignment;
    } else {
      oss << "cannot prove destination alignment: "
          << (proof.error.empty() ? "alignment is not provable" : proof.error)
          << ", required alignment=" << match.required_alignment;
    }
    oss << "\n  mode=" << match.mode_name
        << " vstore, dtype=" << match.value_dtype
        << ", element bytes=" << match.elem_bytes;
    if (match.has_descriptor) {
      oss << "\n  descriptor offset=" << match.descriptor_offset << " (unit "
          << match.descriptor_dtype << ")";
    } else {
      oss << "\n  descriptor offset=<none>";
    }
    oss << ", instruction offset=" << match.instruction_offset << " (unit ";
    if (match.pointer_dtype.has_value()) {
      oss << match.pointer_dtype.value();
    } else {
      oss << "<unresolved>";
    }
    oss << ")";
    if (proof.byte_offset.defined()) {
      oss << "\n  normalized byte offset=" << proof.byte_offset;
    }
    if (address.root != nullptr) {
      oss << "\n  root=" << address.root->name;
    } else if (address.kind == ByteAddress::Kind::kIntegerBase) {
      oss << "\n  base byte address=" << address.base_bytes;
    } else if (!address.error.empty()) {
      oss << "\n  address resolution: " << address.error;
    }
    if (match.mode == StoreMode::kPointStores) {
      oss << "\n  point-writeback explicit-mask vstore requires a destination "
             "aligned to the stored element width ("
          << match.required_alignment
          << " bytes); check the starting byte address and offsets";
    } else {
      oss << "\n  ordinary explicit-mask vstore requires a provably 32-byte "
             "aligned destination; consider a physical row stride whose byte "
             "size is a multiple of 32 and check the starting "
             "column/elem_offset";
    }
    LOG(FATAL) << oss.str();
  }

  void CheckStore(const CallObj *op) {
    StoreMatch match = MatchStore(op);
    if (!match.checked) {
      return;
    }
    const size_t store_index = next_store_index_++;
    std::unordered_set<const VarObj *> visiting;
    ByteAddress address = ResolveAddress(op->args[1], &visiting);
    std::unordered_set<const VarObj *> dtype_visiting;
    match.pointer_dtype =
        ResolvePointerElementType(op->args[1], &dtype_visiting);
    Proof proof;
    if (match.required_alignment > 1) {
      std::string dtype_error;
      if (!match.pointer_dtype.has_value()) {
        dtype_error = "resulting pointer element type is unavailable";
      } else {
        const PrimType ptr_dtype = match.pointer_dtype.value();
        const int ptr_bits = ptr_dtype.bits();
        if (ptr_bits < 8 || ptr_bits % 8 != 0) {
          dtype_error =
              "resulting pointer element type is not byte-addressable";
        } else {
          const PrimExpr instruction_bytes = prim::cast(
              op->args[2].as_or_throw<PrimExpr>() *
                  IntImm(PrimType::Int(64), ptr_bits / 8),
              PrimType::Int(64));
          proof = Prove(address, instruction_bytes, match.required_alignment);
        }
      }
      if (!dtype_error.empty()) {
        proof.outcome = Outcome::kUnknown;
        proof.error = dtype_error;
        proof.byte_offset = PrimExpr{ffi::UnsafeInit{}};
      }
    } else {
      // A one-byte natural requirement holds for every byte address.
      proof.outcome = Outcome::kAligned;
    }
    if (proof.outcome == Outcome::kAligned) {
      return;
    }
    ReportFailure(match, store_index, address, proof);
  }

  std::string function_name_;
  size_t next_store_index_{0};
  tl::AnalyzerContext analyzer_;
  std::unordered_set<const VarObj *> ub_roots_;
  std::unordered_map<const VarObj *, Expr> pointer_defs_;
  std::unordered_map<const VarObj *, PrimExpr> value_defs_;
  std::unordered_map<const VarObj *, bool> var_origin_safe_;
  size_t next_dag_symbol_{0};
};

tvm::transform::Pass VerifyPTOCodegenLegality() {
  auto pass_func = [](tirx::Function f, const IRModule &m,
                      const tvm::transform::PassContext &ctx) {
    (void)m;
    (void)ctx;
    auto target = f->GetAttr<Target>(tvm::attr::kTarget);
    if (!target.has_value() || !TargetIsPTO(target.value())) {
      return f;
    }
    std::string name = "?";
    if (auto symbol = f->GetAttr<ffi::String>(tvm::attr::kGlobalSymbol)) {
      name = symbol.value();
    }
    PTOMaskedStoreAlignmentChecker::Run(f, std::move(name));
    return f;
  };
  return tvm::tirx::transform::CreateFunctionPass(
      pass_func, 0, "tl.VerifyPTOCodegenLegality");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.VerifyPTOCodegenLegality",
                        VerifyPTOCodegenLegality);
}

} // namespace transform
} // namespace tl
} // namespace tvm
