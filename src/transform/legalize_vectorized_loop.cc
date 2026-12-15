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
 * \file legalize_vectorized_loop.cc
 * \brief Legalize vectorized loops into valid vectorization plans.
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor_with_constraint_context.h>
#include <tvm/tirx/transform.h>

#include <utility>

#include "../op/parallel.h"
#include "loop_partition.h"
#include "loop_vectorize.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;

class LoopVectorizedLegalizer : public StmtExprMutatorWithConstraintContext {
public:
  using Parent = StmtExprMutatorWithConstraintContext;
  using Parent::Mutate;
  using Parent::Mutate_;

  explicit LoopVectorizedLegalizer(ffi::Optional<Target> target)
      : target_(std::move(target)) {}

  static tirx::Function Substitute(tirx::Function f) {
    auto legalizer = ffi::make_object<LoopVectorizedLegalizer>(
        f->GetAttr<Target>(tvm::attr::kTarget));
    legalizer->AddParamConstraints(f);
    auto body_res = legalizer->Mutate(f->body, ffi::InplaceMode::kDisallow);
    if (!body_res.UnchangedOrSameAs(f->body)) {
      f.CopyOnWrite()->body = std::move(body_res).ValueUnchecked();
    }
    return f;
  }

private:
  static bool IsNonTrivialVectorizedLoop(const For &loop,
                                         AnalyzerContext *analyzer) {
    PrimExpr extent = analyzer->Simplify(
        Range::GetExtentFromBeginEnd(loop->begin, loop->end));
    auto extent_as_int = AsConstInt(extent);
    return !extent_as_int.has_value() || *extent_as_int > 1;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const ForObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    auto res = Parent::Mutate_(op, inplace_mode);
    For for_node = std::move(res)
                       .ValueOrUnchanged(ffi::GetRef<Stmt>(op))
                       .as_or_throw<For>();
    if (for_node->kind != ForKind::kVectorized) {
      if (for_node.get() == op) {
        return ffi::Unchanged();
      }
      return for_node;
    }

    AnalyzerContext analyzer(this->constraints);
    // Change the loop kind from vectorized to default (serial) before planning.
    for_node.CopyOnWrite()->kind = ForKind::kDefault;
    int vectorize_size =
        GetVectorizeSize(for_node, &analyzer, {},
                         /*defer_cast_constraints=*/false, target_);
    if (vectorize_size <= 1 &&
        IsNonTrivialVectorizedLoop(for_node, &analyzer)) {
      PrimExpr extent =
          Range::GetExtentFromBeginEnd(for_node->begin, for_node->end);
      LOG(WARNING) << "T.vectorized loop over `" << for_node->var
                   << "` with extent " << extent
                   << " is lowered as a serial loop because TileLang could "
                   << "not find a valid vectorization plan. Scalar accumulator "
                   << "updates inside the loop are a common cause; move "
                   << "reductions to T.unroll or T.serial if this is intended.";
    }
    return VectorizeLoop(for_node, &analyzer, {}, vectorize_size, target_);
  }

  ffi::Optional<Target> target_;
};

tvm::transform::Pass LegalizeVectorizedLoop() {
  using namespace tirx::transform;
  auto pass_func = [](tirx::Function f, IRModule m,
                      tvm::transform::PassContext ctx) {
    (void)m;
    (void)ctx;
    return LoopVectorizedLegalizer::Substitute(std::move(f));
  };
  return CreateFunctionPass(pass_func, 0, "tl.LegalizeVectorizedLoop");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.LegalizeVectorizedLoop",
                        LegalizeVectorizedLoop);
}

} // namespace tl
} // namespace tvm
