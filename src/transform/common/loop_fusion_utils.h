/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership. The ASF licenses this file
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
 * \file loop_fusion_utils.h
 * \brief Parallel loop fusion utilities for TL transforms.
 */
#ifndef TVM_TL_TRANSFORM_COMMON_LOOP_FUSION_UTILS_H_
#define TVM_TL_TRANSFORM_COMMON_LOOP_FUSION_UTILS_H_

#include <tvm/ir/prim/op.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>

#include <string>
#include <utility>
#include <vector>

#include "layout/layout.h"
#include "op/utils.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;

class FragmentAccessDetector {
public:
  FragmentAccessDetector() : impl_(ffi::make_object<Impl>()) {}

  void Collect(const Stmt &stmt) { impl_->Visit(stmt); }

  bool HasFragmentAccess() const { return impl_->has_fragment_access_; }

  static bool Detect(const Stmt &stmt) {
    FragmentAccessDetector detector;
    detector.Collect(stmt);
    return detector.HasFragmentAccess();
  }

private:
  class Impl : public tirx::StmtExprVisitor {
  public:
    using tirx::StmtExprVisitor::Visit;
    using tirx::StmtExprVisitor::Visit_;

    ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorLoadObj *op) final {
      if (auto tv = op->source.as<tirx::TensorVar>()) {
        if (IsFragmentBuffer(tv.value())) {
          has_fragment_access_ = true;
        }
      }
      return tirx::StmtExprVisitor::Visit_(op);
    }

    ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorStoreObj *op) final {
      if (auto tv = op->dest.as<tirx::TensorVar>()) {
        if (IsFragmentBuffer(tv.value())) {
          has_fragment_access_ = true;
        }
      }
      return tirx::StmtExprVisitor::Visit_(op);
    }

    bool has_fragment_access_{false};
  };

  ffi::ObjectPtr<Impl> impl_;
};

/*!
 * \brief ParallelLoopFuser
 * This class is used to fuse a chain of parallel loops into one loop.
 * The loops must:
 *  - All be parallel (ForKind::kParallel)
 *  - Have bounds from 0 to their extent with unit step
 * Once fused, a single loop variable will replace the chain, and the
 * original loop variables will be derived by division and modulo operations.
 *
 * Allocate subclasses with `ffi::make_object<Derived>(analyzer)`.
 */
class ParallelLoopFuser : public tirx::StmtExprMutator {
public:
  using tirx::StmtExprMutator::Mutate;
  using tirx::StmtExprMutator::Mutate_;

  explicit ParallelLoopFuser(AnalyzerContext *analyzer = nullptr)
      : analyzer_(analyzer != nullptr ? analyzer : &owned_analyzer_) {}

  static Stmt Fuse(const Stmt &stmt) {
    AnalyzerContext analyzer;
    auto fuser = ffi::make_object<ParallelLoopFuser>(&analyzer);
    return fuser->Mutate(stmt).ValueOrUnchanged(stmt);
  }

protected:
  virtual bool PreserveParallelLoopNest(const ForObj *) const { return false; }

  ffi::UnchangedOr<Stmt> Mutate_(const ForObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    if (FragmentAccessDetector::Detect(op->body) ||
        PreserveParallelLoopNest(op)) {
      return tirx::StmtExprMutator::Mutate_(op, inplace_mode);
    }

    // Gather consecutive parallel loops starting at zero with unit step.
    std::vector<const ForObj *> loop_chain;
    const ForObj *current = op;
    while (true) {
      if (current->kind != ForKind::kParallel) {
        break;
      }
      if (!prim::IsZero(current->begin) || !prim::IsOne(current->step)) {
        break;
      }
      loop_chain.push_back(current);

      ffi::Optional<For> inner_for = UnwrapSingleFor(current->body);
      if (!inner_for.has_value()) {
        break;
      }
      current = inner_for.value().get();
    }

    // If only one loop found, no fusion needed.
    if (loop_chain.size() <= 1) {
      return tirx::StmtExprMutator::Mutate_(op, inplace_mode);
    }

    // If any loop extent is not a positive power of 2, do not fuse.
    std::vector<PrimExpr> extents;
    extents.reserve(loop_chain.size());
    for (const ForObj *l : loop_chain) {
      PrimExpr extent =
          analyzer_->Simplify(Range::GetExtentFromBeginEnd(l->begin, l->end));
      auto value = AsConstInt(extent);
      if (!value.has_value() || *value <= 0 || ((*value) & (*value - 1)) != 0) {
        return tirx::StmtExprMutator::Mutate_(op, inplace_mode);
      }
      extents.push_back(std::move(extent));
    }

    PrimExpr fused_extent = IntImm::Int32(1);
    for (auto it = extents.rbegin(); it != extents.rend(); ++it) {
      fused_extent = analyzer_->Simplify(fused_extent * (*it));
    }

    std::string fused_name;
    for (const ForObj *l : loop_chain) {
      fused_name += std::string(l->var->name) + "_";
    }
    fused_name += "fused";

    PrimType index_ty = fused_extent.ty();
    PrimVar fused_var(fused_name, index_ty);

    // Compute stride products: stride[i] = product of extents after i.
    std::vector<PrimExpr> strides(loop_chain.size(), MakeOne(index_ty));
    for (int i = static_cast<int>(loop_chain.size()) - 2; i >= 0; --i) {
      strides[i] = analyzer_->Simplify(strides[i + 1] * extents[i + 1]);
    }

    ffi::Map<Var, PrimExpr> var_map;
    for (size_t i = 0; i < loop_chain.size(); ++i) {
      const ForObj *loop = loop_chain[i];
      PrimExpr idx_expr =
          prim::FloorMod(prim::FloorDiv(fused_var, strides[i]), extents[i]);
      idx_expr = analyzer_->Simplify(idx_expr);
      if (idx_expr.ty() != loop->var.ty()) {
        idx_expr = prim::cast(idx_expr, loop->var.ty());
      }
      var_map.Set(loop->var, std::move(idx_expr));
    }

    const ForObj *innermost_loop = loop_chain.back();
    Stmt sub_body = SubstituteMap(innermost_loop->body, var_map);
    SeqStmt new_body = sub_body.as<SeqStmt>().value_or(SeqStmt({sub_body}));

    ffi::Map<ffi::String, ffi::Any> new_annos = op->annotations;
    // If the outermost loop carried a parallel loop layout annotation,
    // reshape it to the fused 1D domain so the fused loop's layout remains
    // valid.
    if (auto layout_opt = new_annos.Get(attr::kParallelLoopLayout)) {
      Fragment old_layout = layout_opt.value().cast<Fragment>();
      if (old_layout->InputDim() == loop_chain.size()) {
        ffi::Array<PrimExpr> new_shape = {fused_extent};
        Fragment fused_layout =
            old_layout->Reshape(new_shape, analyzer_).as_or_throw<Fragment>();
        new_annos.Set(attr::kParallelLoopLayout, std::move(fused_layout));
      } else {
        new_annos.erase(attr::kParallelLoopLayout);
      }
    }

    return For(std::move(fused_var), MakeZero(index_ty),
               std::move(fused_extent), MakeOne(index_ty), ForKind::kParallel,
               std::move(new_body), std::move(new_annos), op->loc);
  }

  AnalyzerContext owned_analyzer_;
  AnalyzerContext *analyzer_;
};

} // namespace tl
} // namespace tvm

#endif // TVM_TL_TRANSFORM_COMMON_LOOP_FUSION_UTILS_H_
