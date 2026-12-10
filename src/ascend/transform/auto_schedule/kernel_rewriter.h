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
 * \file kernel_rewriter.h
 * \brief Shared traversal for rewriting every TileLang kernel in a Function.
 */

#pragma once

#include <functional>
#include <utility>
#include <vector>

#include <tvm/ffi/optional.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>

#include "support/check.h"
#include "support/tirx_compat.h"
#include "transform/common/attr.h"
#include "transform/common/constr_visitor.h"

namespace tvm {
namespace tl {
namespace ascend {

struct TilelangKernelContext {
  RegionStmt root{ffi::UnsafeInit{}};
  // Constraints established by statements that enclose this root.
  ConstrSet outer_ctx;
  ffi::Optional<Var> outer_sid;
};

using TilelangKernelRewrite =
    std::function<RegionStmt(const TilelangKernelContext &)>;

// Walk the complete Function and rewrite every tilelang_root independently.
// This preserves arbitrary outer wrappers and naturally supports both single-
// and multi-kernel functions. When require_kernel is true, the pass fails if
// no tilelang_root is found.
tirx::Function RewriteTilelangKernels(tirx::Function func,
                                      const char *pass_name,
                                      const TilelangKernelRewrite &rewrite,
                                      bool require_kernel = true);

// Inline implementation.

using namespace tirx;
using ffi::GetRef;
using ffi::Optional;

namespace kernel_rewriter_detail {

// Reuse ConstrVisitor's scope rules instead of duplicating them in the
// mutating traversal below. Contexts are consumed in the same traversal order.
class TilelangKernelContextCollector : public ConstrVisitor {
public:
  using ConstrVisitor::Visit;
  using ConstrVisitor::Visit_;

  static std::vector<TilelangKernelContext> Collect(const Stmt &stmt) {
    auto collector = ffi::make_object<TilelangKernelContextCollector>();
    collector->Visit(stmt);
    return std::move(collector->contexts_);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    if (op->op.same_as(tirx::launch_thread_op())) {
      Optional<Var> outer_sid = sid_;
      if (!op->args.empty() && !op->body_params.empty()) {
        if (const auto *tag = op->args[0].as<StringImmObj>()) {
          if (tag->value == "cthread") {
            sid_ = op->body_params[0];
          }
        }
      }
      auto intr = ConstrVisitor::Visit_(op);
      sid_ = std::move(outer_sid);
      return intr;
    }
    if (!tl::IsDeviceMainBlock(op)) {
      return ConstrVisitor::Visit_(op);
    }
    contexts_.push_back({GetRef<RegionStmt>(op), GetConstrSet(), sid_});
    return std::nullopt;
  }

private:
  Optional<Var> sid_;
  std::vector<TilelangKernelContext> contexts_;
};

class TilelangKernelRewriter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  TilelangKernelRewriter(
      const TilelangKernelRewrite &rewrite,
      const std::vector<TilelangKernelContext> &kernel_contexts)
      : rewrite_(rewrite), kernel_contexts_(kernel_contexts) {}

  Stmt Rewrite(const Stmt &stmt) {
    return Mutate(stmt).ValueOrUnchanged(stmt);
  }
  int NumRewrittenKernels() const { return num_rewritten_kernels_; }

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 ffi::InplaceMode inplace_mode) final {
    if (!tl::IsDeviceMainBlock(op))
      return StmtExprMutator::Mutate_(op, inplace_mode);
    ICHECK_LT(static_cast<size_t>(num_rewritten_kernels_),
              kernel_contexts_.size())
        << "TileLang kernel rewrite encountered an uncollected tilelang_root";
    const TilelangKernelContext &context =
        kernel_contexts_[num_rewritten_kernels_];
    ICHECK(context.root.same_as(GetRef<RegionStmt>(op)))
        << "TileLang kernel context traversal order mismatch";
    ++num_rewritten_kernels_;
    RegionStmt rewritten = rewrite_(context);
    ICHECK(rewritten.defined()) << "TileLang kernel rewrite returned null";
    return Stmt(rewritten);
  }

private:
  const TilelangKernelRewrite &rewrite_;
  const std::vector<TilelangKernelContext> &kernel_contexts_;
  int num_rewritten_kernels_{0};
};

} // namespace kernel_rewriter_detail

inline tirx::Function RewriteTilelangKernels(tirx::Function func,
                                             const char *pass_name,
                                             const TilelangKernelRewrite &rewrite,
                                             bool require_kernel) {
  std::vector<TilelangKernelContext> kernel_contexts =
      kernel_rewriter_detail::TilelangKernelContextCollector::Collect(
          func->body);
  auto rewriter = ffi::make_object<kernel_rewriter_detail::TilelangKernelRewriter>(
      rewrite, kernel_contexts);
  Stmt body = rewriter->Rewrite(func->body);
  ICHECK_EQ(static_cast<size_t>(rewriter->NumRewrittenKernels()),
            kernel_contexts.size())
      << "TileLang kernel rewrite did not consume every collected context";
  if (require_kernel) {
    ICHECK_GT(rewriter->NumRewrittenKernels(), 0)
        << pass_name << " could not find a tilelang_root";
  }
  func.CopyOnWrite()->body = SeqStmt(std::move(body));
  return func;
}

} // namespace ascend
} // namespace tl
} // namespace tvm
