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
 * \file loop_vectorize.cc
 * \brief A tool to automatically vectorize a for loop
 */

#include "loop_vectorize.h"

#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/op.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/prim/vector_expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/runtime/logging.h>
#include <tvm/sym/analyzer.h>
#include <tvm/sym/iter_affine_map.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op/attr.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/type.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../config.h"
#include "../op/builtin.h"
#include "../op/reducer.h"
#include "../op/utils.h"
#include "backend/common/target_utils.h"
#include "common/access_ptr_utils.h"
#include "common/int64_promoter.h"
#include "common/loop_vectorization_utils.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "op/tl_ops.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

PrimExpr SimplifyExprForAnalyzer(const PrimExpr &expr, int scale,
                                 AnalyzerContext *analyzer);

int GetDefaultMaxAtomicVectorSize(const PrimType &dtype) {
  if (dtype.lanes() != 1) {
    return 1;
  }
  if (dtype.MatchesElementType(DLDataTypeCode::kDLFloat, 16) ||
      dtype.MatchesElementType(DLDataTypeCode::kDLBfloat, 16)) {
    return 2;
  }
  return 1;
}

} // namespace

/*!
 * \brief Check if tensor layout represents a contiguous (row-major) layout.
 * \param buffer The tensor to check.
 * \param analyzer The analyzer for symbolic comparison.
 * \return True if the tensor has an implicit or provably row-major layout.
 */
bool IsBufferContiguous(const TensorVar &buffer, AnalyzerContext *analyzer) {
  return buffer.ty()->HasDefaultLayout(analyzer->RawAnalyzer());
}

struct VectorizePlanResult {
  int vector_size;
  bool dynamic;
  PrimExpr condition{UnsafeInit{}};
};

enum class VectorConstraintKind {
  kMustScalarize,
  kCall,
  kCast,
  kLocal,
  kMemory,
  kBroadcastLoad,
};

struct VectorSizeConstraint {
  int vector_size;
  bool requires_scalarization;
};

struct BufferVectorInfo {
  Optional<TensorVar> buffer;
  int vector_size;
  bool is_store;
  Array<PrimExpr> indices;
  bool is_cast = false; // true for Cast constraints (vs Call)
  bool requires_scalarization = false;
};

struct VectorConstraintSummary {
  explicit VectorConstraintSummary(int initial_vector_size)
      : local_min(initial_vector_size), memory_min(initial_vector_size),
        broadcast_load_min(initial_vector_size), call_min(initial_vector_size),
        non_cast_call_min(initial_vector_size) {}

  int local_min;
  int memory_min;
  int broadcast_load_min;
  int call_min;
  int non_cast_call_min;
  bool requires_scalarization = false;
  bool has_memory_access = false;
  std::vector<BufferVectorInfo> deferred_accesses;
};

Array<PrimExpr> GetBufferStrides(const TensorVar &buffer) {
  if (auto pattern = tirx::MatchShapeStridePattern(buffer.ty())) {
    return pattern.value().get<1>();
  }
  const Array<PrimExpr> &shape = buffer.shape();
  if (shape.empty()) {
    return {};
  }
  Array<PrimExpr> strides;
  strides.reserve(shape.size());
  PrimExpr stride = MakeOne(buffer.ty()->DefaultIndexType());
  for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
    strides.push_back(stride);
    stride = stride * shape[i];
  }
  return Array<PrimExpr>{strides.rbegin(), strides.rend()};
}

PrimExpr GetBufferElemOffset(const TensorVar &buffer) {
  if (auto pattern = tirx::MatchShapeStridePattern(buffer.ty())) {
    return pattern.value().get<2>();
  }
  return MakeZero(buffer.ty()->DefaultIndexType());
}

Optional<TensorLoad> ExtractBufferLoadForAtomic(const Expr &expr) {
  if (const auto *call = expr.as<CallObj>();
      call != nullptr && (call->op.same_as(tirx::address_of_op()) ||
                          call->op.same_as(tl::access_ptr()))) {
    ICHECK_EQ(call->args.size(),
              call->op.same_as(tirx::address_of_op()) ? 1U : 3U);
    return call->args[0].as<TensorLoad>();
  }
  return expr.as<TensorLoad>();
}

int GetMaxAtomicVectorSize(const PrimType &dtype, const String &storage_scope,
                           const Target &target) {
  if (dtype.lanes() != 1) {
    return 1;
  }
  if (dtype.MatchesElementType(DLDataTypeCode::kDLFloat, 16) ||
      dtype.MatchesElementType(DLDataTypeCode::kDLBfloat, 16)) {
    return 2;
  }
  if (dtype.MatchesElementType(DLDataTypeCode::kDLFloat, 32) &&
      TargetHasSMVersionGE(target, 90) &&
      (storage_scope.empty() || storage_scope == "global")) {
    // CUDA's float2/float4 atomicAdd overloads support global memory only.
    // An empty pointer storage scope denotes global memory.
    return 4;
  }
  return 1;
}

class VectorizeFindMemoryAccess : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  VectorizeFindMemoryAccess() = default;

  bool HasGlobalAccess(const Stmt &stmt) {
    this->Visit(stmt);
    return has_global_access_;
  }

  bool HasSharedAccess(const Stmt &stmt) {
    this->Visit(stmt);
    return has_shared_access_;
  }

  static bool MaySupportVectorize256(const Stmt &stmt) {
    auto visitor = ffi::make_object<VectorizeFindMemoryAccess>();
    visitor->Visit(stmt);
    return visitor->has_global_access_ && !visitor->has_shared_access_;
  }

private:
  bool has_global_access_ = false;
  bool has_shared_access_ = false;

  Optional<VisitInterrupt> Visit_(const TensorStoreObj *node) final {
    if (auto tv = node->dest.as<TensorVar>()) {
      if (IsGlobalBuffer(tv.value())) {
        has_global_access_ = true;
      }
      if (IsSharedBuffer(tv.value())) {
        has_shared_access_ = true;
      }
    }
    return StmtExprVisitor::Visit_(node);
  }

  Optional<VisitInterrupt> Visit_(const TensorLoadObj *node) final {
    if (auto tv = node->source.as<TensorVar>()) {
      if (IsGlobalBuffer(tv.value())) {
        has_global_access_ = true;
      }
      if (IsSharedBuffer(tv.value())) {
        has_shared_access_ = true;
      }
    }
    return StmtExprVisitor::Visit_(node);
  }
};

/*!
 * \brief Check if a For loop body contains multiple executable statements.
 *
 * When the For body has multiple statements, the vectorization analysis is
 * more complex and we should be conservative - treating local buffers the same
 * as memory buffers instead of ignoring their constraints.
 */
bool ForBodyContainsSeqStmt(const For &loop) {
  // Ignore flat scalar Bind nodes (SSA value defs): a single store wrapped in
  // leading scalar Binds is not multi-stmt. Keeps this in sync with
  // DecoupleTypeCast.
  bool has_seq_stmt = false;
  ffi::StructuralWalk<ffi::WalkOrder::kPostOrder>(
      loop->body,
      [&](const SeqStmtObj *seq) -> ffi::Expected<ffi::WalkResult> {
        int num_real_stmts = 0;
        for (const Stmt &s : seq->seq) {
          if (const auto *bind = s.as<BindObj>()) {
            const auto *call = bind->value.as<CallObj>();
            bool is_tensor_decl =
                call != nullptr &&
                (call->op.same_as(tirx::alloc_tensor_op()) ||
                 call->op.same_as(tirx::decl_tensor_op()));
            if (!is_tensor_decl) {
              continue;
            }
          }
          ++num_real_stmts;
        }
        if (num_real_stmts >= 2) {
          has_seq_stmt = true;
          return ffi::WalkResult::Interrupt();
        }
        return ffi::WalkResult::Advance();
      });
  return has_seq_stmt;
}

class VectorizePlanner : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  explicit VectorizePlanner(AnalyzerContext *analyzer,
                            const LayoutMap &layout_map = {},
                            Optional<Target> target = std::nullopt)
      : analyzer_(analyzer), layout_map_(layout_map),
        target_(std::move(target)) {}

  int Plan(const For &node, bool defer_cast_constraints) {
    bool verbose = tl_config::VectorizePlannerVerboseEnabled();

    bool global_only = VectorizeFindMemoryAccess::MaySupportVectorize256(node);
    vector_load_bits_max_ = initial_vector_size_ = loop_extent_vector_size_ =
        target_.has_value() ? MaxVectorLoadBits(target_.value(), global_only)
                            : 128;

    bool has_seq_stmt = ForBodyContainsSeqStmt(node);

    // Clear previous buffer info and collect new ones.
    buffer_vector_infos_.clear();
    bind_map_ = {};
    visited_binds_.clear();
    skip_cast_width_constraints_ = false;
    inner_for_ = std::nullopt;
    inner_for_extent_ = std::nullopt;
    this->Visit(node);

    if (verbose) {
      std::cerr << "=== VectorizePlanner: Collected buffer vector sizes ==="
                << "\n";
      std::cerr << "  initial_vector_size=" << initial_vector_size_
                << ", loop_extent_vector_size=" << loop_extent_vector_size_
                << ", has_seq_stmt=" << (has_seq_stmt ? "true" : "false")
                << "\n";
    }

    VectorConstraintSummary constraints = SummarizeConstraints(verbose);
    vector_size_ = SelectVectorSize(constraints, has_seq_stmt, verbose);
    if (!defer_cast_constraints) {
      vector_size_ =
          static_cast<int>(std::gcd(vector_size_, constraints.call_min));
    }

    // The vector width must divide the innermost loop's trip count.
    vector_size_ =
        static_cast<int>(std::gcd(loop_extent_vector_size_, vector_size_));

    if (verbose) {
      std::cerr << "=== Final vector_size: " << vector_size_ << " ===" << "\n";
    }
    return vector_size_;
  }

private:
  static const char *ConstraintKindName(VectorConstraintKind kind) {
    switch (kind) {
    case VectorConstraintKind::kMustScalarize:
      return "must-scalarize";
    case VectorConstraintKind::kCall:
      return "call";
    case VectorConstraintKind::kCast:
      return "cast";
    case VectorConstraintKind::kLocal:
      return "local";
    case VectorConstraintKind::kMemory:
      return "memory";
    case VectorConstraintKind::kBroadcastLoad:
      return "broadcast-load";
    }
    LOG(FATAL) << "Unknown vector constraint kind";
    return "unknown";
  }

  bool IsBroadcastLoad(const BufferVectorInfo &info) const {
    if (info.is_store || info.indices.empty() || !info.buffer.has_value() ||
        !inner_for_.has_value() || !inner_for_extent_.has_value()) {
      return false;
    }
    const TensorVar &buffer = info.buffer.value();
    Array<PrimExpr> strides = GetBufferStrides(buffer);
    PrimExpr elem_offset = MakeZero(buffer.ty()->DefaultIndexType());
    for (size_t i = 0; i < info.indices.size(); ++i) {
      elem_offset = elem_offset + info.indices[i] * strides[i];
    }
    return IsExprInvariantInVectorBoundary(
        elem_offset, Var(inner_for_.value()->var), inner_for_extent_.value(),
        initial_vector_size_, analyzer_, inner_for_.value()->begin);
  }

  VectorConstraintKind ClassifyConstraint(const BufferVectorInfo &info) const {
    if (info.requires_scalarization) {
      return VectorConstraintKind::kMustScalarize;
    }
    if (!info.buffer.has_value()) {
      return info.is_cast ? VectorConstraintKind::kCast
                          : VectorConstraintKind::kCall;
    }
    const TensorVar &buf = info.buffer.value();
    if (IsLocalBuffer(buf, /*allow_var=*/true) || IsFragmentBuffer(buf)) {
      return VectorConstraintKind::kLocal;
    }
    if (IsBroadcastLoad(info)) {
      return VectorConstraintKind::kBroadcastLoad;
    }
    return VectorConstraintKind::kMemory;
  }

  void LogConstraint(const BufferVectorInfo &info,
                     VectorConstraintKind kind) const {
    if (info.buffer.has_value()) {
      std::cerr << "  Buffer: " << info.buffer.value()->name
                << " (scope=" << info.buffer.value().scope().name() << ")"
                << " -> vector_size=" << info.vector_size
                << (info.is_store ? " [store]" : " [load]");
    } else {
      std::cerr << "  [" << (info.is_cast ? "cast" : "call")
                << "] -> vector_size=" << info.vector_size;
    }
    if (kind != VectorConstraintKind::kCall &&
        kind != VectorConstraintKind::kCast) {
      std::cerr << " [constraint=" << ConstraintKindName(kind) << "]";
    }
    std::cerr << "\n";
  }

  VectorConstraintSummary SummarizeConstraints(bool verbose) const {
    VectorConstraintSummary summary(initial_vector_size_);
    for (const BufferVectorInfo &info : buffer_vector_infos_) {
      VectorConstraintKind kind = ClassifyConstraint(info);
      if (verbose) {
        LogConstraint(info, kind);
      }
      switch (kind) {
      case VectorConstraintKind::kMustScalarize:
        summary.requires_scalarization = true;
        break;
      case VectorConstraintKind::kCall:
        summary.call_min =
            static_cast<int>(std::gcd(summary.call_min, info.vector_size));
        summary.non_cast_call_min = static_cast<int>(
            std::gcd(summary.non_cast_call_min, info.vector_size));
        break;
      case VectorConstraintKind::kCast:
        summary.call_min =
            static_cast<int>(std::gcd(summary.call_min, info.vector_size));
        break;
      case VectorConstraintKind::kLocal:
        summary.local_min =
            static_cast<int>(std::gcd(summary.local_min, info.vector_size));
        summary.deferred_accesses.push_back(info);
        break;
      case VectorConstraintKind::kMemory:
        summary.memory_min = static_cast<int>(
            std::gcd(summary.memory_min, info.vector_size));
        summary.has_memory_access = true;
        break;
      case VectorConstraintKind::kBroadcastLoad:
        summary.broadcast_load_min = static_cast<int>(
            std::gcd(summary.broadcast_load_min, info.vector_size));
        summary.deferred_accesses.push_back(info);
        break;
      }
    }
    if (verbose) {
      int legacy_local_fragment_min = static_cast<int>(
          std::gcd(summary.local_min, summary.broadcast_load_min));
      std::cerr << "  Computed mins: local_fragment_min="
                << legacy_local_fragment_min
                << ", memory_min=" << summary.memory_min
                << ", call_node_min=" << summary.call_min << "\n";
      std::cerr << "  Classified constraints: must_scalarize="
                << (summary.requires_scalarization ? "true" : "false")
                << ", local=" << summary.local_min
                << ", broadcast_load=" << summary.broadcast_load_min << "\n";
    }
    return summary;
  }

  int RevalidateDeferredAccesses(int vector_size,
                                 const std::vector<BufferVectorInfo> &accesses,
                                 bool verbose) const {
    if (!inner_for_.has_value() || !inner_for_extent_.has_value()) {
      return vector_size;
    }
    for (const BufferVectorInfo &info : accesses) {
      if (vector_size <= info.vector_size || info.indices.empty() ||
          !info.buffer.has_value()) {
        continue;
      }
      const TensorVar &buffer = info.buffer.value();
      Array<PrimExpr> strides = GetBufferStrides(buffer);
      PrimExpr elem_offset = MakeZero(buffer.ty()->DefaultIndexType());
      for (size_t i = 0; i < info.indices.size(); ++i) {
        elem_offset = elem_offset + info.indices[i] * strides[i];
      }
      if (!IndicesCanVectorize(elem_offset, Var(inner_for_.value()->var),
                               inner_for_extent_.value(), vector_size,
                               analyzer_, /*allow_broadcast=*/true,
                               inner_for_.value()->begin)) {
        int old_vector_size = vector_size;
        vector_size =
            static_cast<int>(std::gcd(vector_size, info.vector_size));
        if (verbose) {
          std::cerr << "  [Re-validate] Local buffer '" << buffer->name
                    << "' not invariant at vector_size=" << old_vector_size
                    << ", GCD with " << info.vector_size
                    << " -> vector_size=" << vector_size << "\n";
        }
      }
    }
    return vector_size;
  }

  int SelectVectorSize(const VectorConstraintSummary &summary,
                       bool has_seq_stmt, bool verbose) const {
    if (summary.requires_scalarization) {
      if (verbose) {
        std::cerr << "  [Strategy] Semantic constraint requires scalarization"
                  << " -> vector_size=1\n";
      }
      return 1;
    }
    int deferred_min = static_cast<int>(
        std::gcd(summary.local_min, summary.broadcast_load_min));
    int selected;
    if (has_seq_stmt) {
      selected = static_cast<int>(std::gcd(
          std::gcd(deferred_min, summary.memory_min), summary.call_min));
      if (verbose) {
        std::cerr << "  [Strategy] Has SeqStmt, using conservative GCD of all"
                  << " -> vector_size=" << selected << "\n";
      }
    } else if (summary.has_memory_access) {
      selected = static_cast<int>(
          std::gcd(summary.memory_min, summary.non_cast_call_min));
      if (verbose) {
        std::cerr << "  [Strategy] Has memory buffers (simple case), using "
                  << "memory_min=" << summary.memory_min
                  << ", non_cast_call_node_min=" << summary.non_cast_call_min
                  << " (ignoring local/fragment_min=" << deferred_min << ")"
                  << "\n";
      }
      selected = RevalidateDeferredAccesses(selected, summary.deferred_accesses,
                                            verbose);
    } else {
      selected =
          static_cast<int>(std::gcd(deferred_min, summary.call_min));
      if (verbose) {
        std::cerr << "  [Strategy] Only local/fragment buffers, using "
                     "GCD(local_fragment_min, call_node_min)="
                  << selected << "\n";
      }
    }
    return selected;
  }

  Optional<VisitInterrupt> Visit_(const ForObj *node) final {
    inner_for_ = GetRef<For>(node);
    PrimExpr extent = analyzer_->Simplify(node->end - node->begin);
    inner_for_extent_ = extent;

    bool contains_nested_for = tirx::ContainsNode<ForObj>(node->body);
    if (!contains_nested_for) {
      auto extent_opt = AsConstInt(extent);
      // Splitting currently requires a unit step and a static, positive extent.
      if (!node->HasTrivialStep() || !extent_opt.has_value() ||
          *extent_opt <= 0) {
        loop_extent_vector_size_ = 1;
        return std::nullopt;
      }
      loop_extent_vector_size_ =
          static_cast<int>(std::gcd(initial_vector_size_, *extent_opt));
    }

    auto scope = analyzer_->WithScope();
    analyzer_->Bind(node->var, Range(node->begin, node->end),
                    /*allow_override=*/true);
    return this->Visit(node->body);
  }

  Optional<VisitInterrupt> Visit_(const SeqStmtObj *node) final {
    auto scope = analyzer_->WithScope();
    return StmtExprVisitor::Visit_(node);
  }

  Optional<VisitInterrupt> Visit_(const RegionStmtObj *node) final {
    if (node->op.same_as(tirx::launch_thread_op()) && node->args.size() >= 2U &&
        !node->body_params.empty()) {
      auto scope = analyzer_->WithScope();
      PrimExpr extent = node->args[1].as_or_throw<PrimExpr>();
      analyzer_->Bind(node->body_params[0],
                      Range::FromMinExtent(MakeZero(extent.ty()), extent),
                      /*allow_override=*/true);
      return this->Visit(node->body);
    }
    return StmtExprVisitor::Visit_(node);
  }

  Optional<VisitInterrupt> Visit_(const prim::LetObj *node) final {
    auto scope = analyzer_->WithScope();
    this->Visit(node->value);
    if (SideEffect(node->value) <= CallEffectKind::kPure) {
      analyzer_->Bind(node->var, ExpandBoundVars_(node->value),
                      /*allow_override=*/true);
    }
    return this->Visit(node->body);
  }

  Optional<VisitInterrupt> Visit_(const TensorLoadObj *node) final {
    auto tv_opt = node->source.as<TensorVar>();
    if (!tv_opt.has_value()) {
      return StmtExprVisitor::Visit_(node);
    }
    const TensorVar &buffer = tv_opt.value();
    if (IsSharedBuffer(buffer) || IsGlobalBuffer(buffer)) {
      has_nonlocal_memory_access_ = true;
    }
    if (buffer.shape().size() == 1U && IsConstInt(buffer.shape()[0], 1)) {
      VisitWithoutCastWidthConstraints_(node->indices);
      return std::nullopt;
    }
    UpdateVectorSize(node->indices, buffer, false);
    VisitWithoutCastWidthConstraints_(node->indices);
    return std::nullopt;
  }

  Optional<VisitInterrupt> Visit_(const TensorStoreObj *node) final {
    auto tv_opt = node->dest.as<TensorVar>();
    if (!tv_opt.has_value()) {
      return StmtExprVisitor::Visit_(node);
    }
    const TensorVar &buffer = tv_opt.value();
    if (IsSharedBuffer(buffer) || IsGlobalBuffer(buffer)) {
      has_nonlocal_memory_access_ = true;
    }
    UpdateVectorSize(node->indices, buffer, true);
    this->Visit(node->value);
    VisitWithoutCastWidthConstraints_(node->indices);
    return std::nullopt;
  }

  template <typename TExpr>
  void VisitWithoutCastWidthConstraints_(const Array<TExpr> &exprs) {
    bool was_skipping_cast_width_constraints = skip_cast_width_constraints_;
    skip_cast_width_constraints_ = true;
    for (const TExpr &expr : exprs) {
      this->Visit(expr);
    }
    skip_cast_width_constraints_ = was_skipping_cast_width_constraints;
  }

  PrimExpr ExpandBoundVars_(const PrimExpr &expr) const {
    if (bind_map_.empty()) {
      return expr;
    }
    PrimExpr current = expr;
    for (int depth = 0; depth < 16; ++depth) {
      bool has_bound_var = false;
      ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
          current,
          [&](const VarObj *v,
              TVMFFIDefRegionKind kind) -> ffi::Expected<ffi::WalkResult> {
            if (kind == kTVMFFIDefRegionKindNone) {
              if (bind_map_.count(GetRef<Var>(v))) {
                has_bound_var = true;
                return ffi::WalkResult::Interrupt();
              }
              return ffi::WalkResult::Skip();
            }
            return ffi::WalkResult::Advance();
          });
      if (!has_bound_var) {
        break;
      }
      current = SubstituteMap(current, bind_map_);
    }
    return current;
  }

  Optional<VisitInterrupt> Visit_(const VarObj *node) final {
    if (def_region_kind() != kTVMFFIDefRegionKindNone) {
      return std::nullopt;
    }
    Var var = GetRef<Var>(node);
    auto it = bind_map_.find(var);
    if (it != bind_map_.end()) {
      uint8_t mask = skip_cast_width_constraints_ ? 2U : 1U;
      if ((visited_binds_[var] & mask) == 0U) {
        visited_binds_[var] |= mask;
        this->Visit((*it).second);
      }
    }
    return std::nullopt;
  }

  template <typename FVisit>
  void WithBranchCondition_(const PrimExpr &condition, FVisit &&visit) {
    if (condition.ty().IsScalar() && IsBoolType(condition.ty()) &&
        SideEffect(condition) <= CallEffectKind::kPure) {
      auto guard = analyzer_->WithConstraint(condition);
      visit();
    } else {
      auto guard = analyzer_->WithScope();
      visit();
    }
  }

  Optional<VisitInterrupt> Visit_(const IfObj *node) final {
    CheckConditionVectorized(node->condition);
    VisitWithoutCastWidthConstraints_(Array<PrimExpr>{node->condition});
    PrimExpr condition = ExpandBoundVars_(node->condition);
    if (const auto *call = condition.as<CallObj>();
        call != nullptr && call->op.same_as(prim::likely_op()) &&
        !call->args.empty()) {
      condition = call->args[0].as_or_throw<PrimExpr>();
    }
    WithBranchCondition_(condition, [&]() { this->Visit(node->then_case); });
    if (node->else_case.has_value()) {
      WithBranchCondition_(
          analyzer_->RewriteSimplify(prim::Not(condition)),
          [&]() { this->Visit(node->else_case.value()); });
    }
    return std::nullopt;
  }

  Optional<VisitInterrupt> Visit_(const prim::SelectObj *node) final {
    bool vector_predicate =
        target_.has_value() &&
        target_.value()->GetAttr<bool>("supports_vector_predicate", false).value();
    if (vector_predicate) {
      return StmtExprVisitor::Visit_(node);
    }
    CheckConditionVectorized(node->condition);
    if (!node->condition.ty().IsScalar()) {
      return StmtExprVisitor::Visit_(node);
    }
    VisitWithoutCastWidthConstraints_(Array<PrimExpr>{node->condition});
    PrimExpr condition = ExpandBoundVars_(node->condition);
    WithBranchCondition_(condition, [&]() { this->Visit(node->true_value); });
    WithBranchCondition_(analyzer_->RewriteSimplify(prim::Not(condition)),
                         [&]() { this->Visit(node->false_value); });
    return std::nullopt;
  }

  static std::optional<int> GetAccessPtrElementBits(const Expr &expr) {
    const auto *ptr_call = expr.as<CallObj>();
    if (ptr_call == nullptr) {
      return std::nullopt;
    }
    if (ptr_call->op.same_as(tl::access_ptr())) {
      ICHECK_EQ(ptr_call->args.size(), 3U)
          << "tl.access_ptr expects 3 args: (base, extent, rw_mask)";
      if (auto elem_ty = GetPtrElementPrimType(ptr_call->ty);
          elem_ty.has_value() && !elem_ty.value().IsVoid()) {
        return elem_ty.value().bits() * elem_ty.value().lanes();
      }
      if (const auto *buffer_load = ptr_call->args[0].as<TensorLoadObj>()) {
        PrimType dtype = buffer_load->source.as_or_throw<TensorVar>().dtype();
        return dtype.bits() * dtype.lanes();
      }
      if (auto root = ExtractPointerRootVar(ptr_call->args[0])) {
        if (auto tv = root.value().as<TensorVar>()) {
          PrimType dtype = tv.value().dtype();
          return dtype.bits() * dtype.lanes();
        }
      }
    }
    return std::nullopt;
  }

  static std::optional<int> GetCPAsyncBitsPerCall(const CallObj *node) {
    ICHECK_GE(node->args.size(), 3U)
        << "cp.async expects at least 3 arguments, but got " << node->args;
    auto count_opt = AsConstInt(node->args[2].as_or_throw<PrimExpr>());
    ICHECK(count_opt.has_value())
        << "cp.async transfer count must be IntImm, but got " << node->args[2];
    int count = static_cast<int>(*count_opt);
    if (count <= 0) {
      return std::nullopt;
    }
    ICHECK(node->op.same_as(tl::ptx_cp_async()));
    auto dst_elem_bits = GetAccessPtrElementBits(node->args[0]);
    auto src_elem_bits = GetAccessPtrElementBits(node->args[1]);
    if (!dst_elem_bits.has_value() || !src_elem_bits.has_value()) {
      return std::nullopt;
    }
    int dst_total_bits = count * dst_elem_bits.value();
    int src_total_bits = count * src_elem_bits.value();
    ICHECK_EQ(dst_total_bits, src_total_bits)
        << "tl.ptx_cp_async requires src/dst transfer widths to match, but got "
        << dst_total_bits << " vs " << src_total_bits << " bits";
    return dst_total_bits;
  }

  static int GetMaxCPAsyncVectorizeLength(int per_call_bits) {
    if (per_call_bits <= 0) {
      return 1;
    }
    int vectorize_length = 1;
    for (int target_bytes : {16, 8, 4}) {
      int target_bits = target_bytes * 8;
      if (target_bits % per_call_bits == 0) {
        vectorize_length =
            std::max(vectorize_length, target_bits / per_call_bits);
      }
    }
    return vectorize_length;
  }

  void RecordCastConstraint(const PrimType &target_ty,
                            const PrimType &source_ty,
                            const Optional<PrimExpr> &rbits_opt) {
    if (skip_cast_width_constraints_ && !rbits_opt.has_value()) {
      return;
    }
    int cast_vector_size = initial_vector_size_;
    if (!skip_cast_width_constraints_) {
      int target_lanes = vector_load_bits_max_ / target_ty.bits();
      int source_bits = source_ty.bits();
      int max_lanes = target_lanes;
      if (source_bits > 0) {
        int source_lanes = vector_load_bits_max_ / source_bits;
        max_lanes = std::min(target_lanes, source_lanes);
      }
      cast_vector_size =
          static_cast<int>(std::gcd(max_lanes, initial_vector_size_));
    }
    if (inner_for_.has_value() && inner_for_extent_.has_value() &&
        rbits_opt.has_value()) {
      PrimExpr rbits = ExpandBoundVars_(rbits_opt.value());
      while (cast_vector_size > 1 &&
             !IsExprInvariantInVectorBoundary(
                 rbits, Var(inner_for_.value()->var), inner_for_extent_.value(),
                 cast_vector_size, analyzer_, inner_for_.value()->begin)) {
        cast_vector_size /= 2;
      }
    }
    buffer_vector_infos_.push_back(
        {std::nullopt, cast_vector_size, false, {}, /*is_cast=*/true});
  }

  Optional<VisitInterrupt> Visit_(const CallObj *node) final {
    if (node->op.same_as(prim::if_then_else_op()) && node->args.size() == 3U) {
      PrimExpr cond_arg = node->args[0].as_or_throw<PrimExpr>();
      CheckConditionVectorized(cond_arg);
      VisitWithoutCastWidthConstraints_(Array<PrimExpr>{cond_arg});
      PrimExpr condition = ExpandBoundVars_(cond_arg);
      WithBranchCondition_(condition, [&]() { this->Visit(node->args[1]); });
      WithBranchCondition_(prim::Not(condition),
                           [&]() { this->Visit(node->args[2]); });
      return std::nullopt;
    } else if (node->op.same_as(tl::tl_cast_op()) && !node->args.empty() &&
               node->ty.as<PrimTypeObj>() != nullptr) {
      PrimType target_ty = node->ty.as_or_throw<PrimType>();
      PrimExpr src_val = node->args[0].as_or_throw<PrimExpr>();
      Optional<PrimExpr> rbits_opt = std::nullopt;
      if (node->args.size() >= 2U) {
        rbits_opt = node->args[1].as_or_throw<PrimExpr>();
      } else {
        Map<String, Any> annos = GetCallAnnotations(node);
        if (auto it = annos.find("rbits"); it != annos.end()) {
          rbits_opt = (*it).second.as_or_throw<PrimExpr>();
        }
      }
      RecordCastConstraint(target_ty, src_val.ty(), rbits_opt);
      return StmtExprVisitor::Visit_(node);
    } else if (node->op.same_as(tl::rng_rand_float())) {
      PrimType ty = node->ty.as_or_throw<PrimType>();
      int value_bits = ty.bits() * ty.lanes();
      ICHECK_GT(value_bits, 0)
          << "tl.rng_rand_float requires a fixed-width result dtype, got "
          << ty;
      int vectorize_length =
          std::max(1, std::min(4, vector_load_bits_max_ / value_bits));
      buffer_vector_infos_.push_back(
          {std::nullopt, vectorize_length, false, {}, /*is_cast=*/false});
      return StmtExprVisitor::Visit_(node);
    } else if (node->op.same_as(tl::atomic_add_elem_op())) {
      ICHECK_GE(node->args.size(), 2U)
          << "atomic_add_elem_op requires at least 2 args (dst and src)";
      buffer_vector_infos_.push_back(
          {std::nullopt, ComputeAtomicVectorSize(node->args[0]), false, {}});
      return StmtExprVisitor::Visit_(node);
    } else if (node->op.same_as(tl::ptx_cp_async())) {
      int vectorize_length =
          GetMaxCPAsyncVectorizeLength(GetCPAsyncBitsPerCall(node).value_or(0));
      buffer_vector_infos_.push_back(
          {std::nullopt, vectorize_length, false, {}});
      return StmtExprVisitor::Visit_(node);
    } else if (node->op.same_as(tirx::address_of_op())) {
      VisitWithoutCastWidthConstraints_(node->args);
      return std::nullopt;
    } else if (node->op.same_as(tl::access_ptr())) {
      if (!node->args.empty() && node->args[0].as<TensorLoadObj>() == nullptr) {
        HandleForm2AccessPtr(node);
        UnpackedPointerExpr unpacked = UnpackPointerExpr(node->args[0]);
        if (unpacked.has_byte_offset) {
          VisitWithoutCastWidthConstraints_(Array<Expr>{unpacked.byte_offset});
        }
        return std::nullopt;
      }
      VisitWithoutCastWidthConstraints_(node->args);
      return std::nullopt;
    } else if (node->op.same_as(tl::reducer_update())) {
      return StmtExprVisitor::Visit_(node);
    }

    // Check TVectorizable attribute.
    OpAttrMap<bool> op_vectorizable =
        Op::GetAttrMap<bool>(tirx::op_attr::kVectorizable);
    auto optional_op = node->op.as<Op>();
    auto opt_prim_ty = node->ty.as<PrimType>();
    bool vectorizable = optional_op.has_value() && opt_prim_ty.has_value() &&
                        op_vectorizable.get(optional_op.value(), false) &&
                        !opt_prim_ty.value().IsScalableVector();
    if (vectorizable) {
      return StmtExprVisitor::Visit_(node);
    }

    // For other call nodes, walk to check buffer accesses and determine the
    // largest vector size where all accesses are invariant.
    auto check_buffer_access_invariant = [&](int target_vec_size) -> bool {
      if (!inner_for_.has_value() || !inner_for_extent_.has_value()) {
        return true;
      }
      bool all_invariant = true;
      ffi::StructuralWalk<ffi::WalkOrder::kPostOrder>(
          GetRef<Expr>(node),
          [&](const TensorLoadObj *load) -> ffi::Expected<ffi::WalkResult> {
            if (!all_invariant) {
              return ffi::WalkResult::Interrupt();
            }
            if (auto tv = load->source.as<TensorVar>()) {
              auto transformed_indices =
                  TransformIndices(load->indices, tv.value());
              Array<PrimExpr> strides = GetBufferStrides(tv.value());
              PrimExpr elem_offset =
                  MakeZero(tv.value().ty()->DefaultIndexType());
              for (size_t i = 0; i < transformed_indices.size(); ++i) {
                elem_offset = elem_offset + transformed_indices[i] * strides[i];
              }
              if (!IsExprInvariantInVectorBoundary(
                      elem_offset, Var(inner_for_.value()->var),
                      inner_for_extent_.value(), target_vec_size, analyzer_,
                      inner_for_.value()->begin)) {
                all_invariant = false;
                return ffi::WalkResult::Interrupt();
              }
            }
            return ffi::WalkResult::Advance();
          },
          [&](const TensorStoreObj *store) -> ffi::Expected<ffi::WalkResult> {
            if (!all_invariant) {
              return ffi::WalkResult::Interrupt();
            }
            if (auto tv = store->dest.as<TensorVar>()) {
              auto transformed_indices =
                  TransformIndices(store->indices, tv.value());
              Array<PrimExpr> strides = GetBufferStrides(tv.value());
              PrimExpr elem_offset =
                  MakeZero(tv.value().ty()->DefaultIndexType());
              for (size_t i = 0; i < transformed_indices.size(); ++i) {
                elem_offset = elem_offset + transformed_indices[i] * strides[i];
              }
              if (!IsExprInvariantInVectorBoundary(
                      elem_offset, Var(inner_for_.value()->var),
                      inner_for_extent_.value(), target_vec_size, analyzer_,
                      inner_for_.value()->begin)) {
                all_invariant = false;
                return ffi::WalkResult::Interrupt();
              }
            }
            return ffi::WalkResult::Advance();
          },
          [&](const CallObj *call) -> ffi::Expected<ffi::WalkResult> {
            if (!all_invariant) {
              return ffi::WalkResult::Interrupt();
            }
            if ((call->op.same_as(tirx::ptr_byte_offset_op()) ||
                 call->op.same_as(tirx::handle_add_byte_offset_op())) &&
                call->args.size() >= 2U) {
              PrimExpr offset = call->args[1].as_or_throw<PrimExpr>();
              if (!IsExprInvariantInVectorBoundary(
                      offset, Var(inner_for_.value()->var),
                      inner_for_extent_.value(), target_vec_size, analyzer_,
                      inner_for_.value()->begin)) {
                all_invariant = false;
                return ffi::WalkResult::Interrupt();
              }
            }
            return ffi::WalkResult::Advance();
          });
      return all_invariant;
    };

    int call_node_vector_size = loop_extent_vector_size_;
    while (call_node_vector_size > 1) {
      if (check_buffer_access_invariant(call_node_vector_size)) {
        break;
      }
      call_node_vector_size /= 2;
    }
    buffer_vector_infos_.push_back(
        {std::nullopt, call_node_vector_size, false, {}});
    return StmtExprVisitor::Visit_(node);
  }

  int ComputeAtomicVectorSize(const Expr &destination) {
    ICHECK(inner_for_.has_value() && inner_for_extent_.has_value())
        << "Atomic vectorization analysis requires a loop context";

    PrimType dtype = PrimType::Void();
    String storage_scope;
    PrimExpr offset{UnsafeInit{}};
    if (auto load = ExtractBufferLoadForAtomic(destination); load.has_value()) {
      TensorVar buffer = load.value()->source.as_or_throw<TensorVar>();
      dtype = buffer.dtype();
      storage_scope = buffer.scope().name();
      Array<PrimExpr> indices = TransformIndices(load.value()->indices, buffer);
      Array<PrimExpr> strides = GetBufferStrides(buffer);
      offset = GetBufferElemOffset(buffer);
      for (size_t i = 0; i < indices.size(); ++i) {
        offset = offset + indices[i] * strides[i];
      }
    } else {
      Call ptr = destination.as_or_throw<Call>();
      ICHECK(ptr->op.same_as(tl::access_ptr()))
          << "Unsupported atomic destination: " << destination;
      ICHECK_EQ(ptr->args.size(), 3U)
          << "tl.access_ptr expects (base, extent, rw_mask)";
      UnpackedPointerExpr unpacked = UnpackPointerExpr(ptr->args[0]);
      Optional<PrimType> elem_dtype = GetPtrElementPrimType(ptr->ty);
      if (const auto *ptr_ty = ptr->ty.as<PtrTypeObj>()) {
        storage_scope = ptr_ty->scope.name();
      }
      if (unpacked.var.has_value()) {
        Var data_var = unpacked.var.value();
        if (auto tv = data_var.as<TensorVar>()) {
          if (!elem_dtype.has_value() || elem_dtype.value().IsVoid()) {
            elem_dtype = tv.value().dtype();
          }
          if (storage_scope.empty()) {
            storage_scope = tv.value().scope().name();
          }
        } else if (const auto *ptr_ty = data_var->ty.as<PtrTypeObj>();
                   ptr_ty != nullptr && storage_scope.empty()) {
          storage_scope = ptr_ty->scope.name();
        }
      }
      ICHECK(elem_dtype.has_value() && !elem_dtype.value().IsVoid())
          << "Cannot determine element dtype for atomic destination: "
          << destination;
      dtype = elem_dtype.value();
      offset =
          unpacked.has_byte_offset
              ? analyzer_->Simplify(ByteOffsetToElemOffset(
                    ExpandBoundVars_(unpacked.byte_offset), dtype))
              : MakeZero(inner_for_.value()->var.ty());
    }

    offset = ExpandBoundVars_(offset);
    int max_atomic = target_.has_value()
                         ? GetMaxAtomicVectorSize(dtype, storage_scope,
                                                  target_.value())
                         : GetDefaultMaxAtomicVectorSize(dtype);
    int vector_size =
        static_cast<int>(std::gcd(loop_extent_vector_size_, max_atomic));
    while (vector_size > 1 &&
           !IndicesCanVectorize(offset, Var(inner_for_.value()->var),
                                inner_for_extent_.value(), vector_size,
                                analyzer_, /*allow_broadcast=*/false,
                                inner_for_.value()->begin)) {
      vector_size /= 2;
    }
    return vector_size;
  }

  void CheckConditionVectorized(const PrimExpr &cond) {
    if (!inner_for_.has_value() || !inner_for_extent_.has_value()) {
      return;
    }
    int condition_vector_size = loop_extent_vector_size_;
    PrimExpr condition = ExpandBoundVars_(cond);
    if (condition_vector_size > 1) {
      condition =
          SimplifyExprForAnalyzer(condition, condition_vector_size, analyzer_);
    }
    while (condition_vector_size > 1 &&
           !IsExprInvariantInVectorBoundary(
               condition, Var(inner_for_.value()->var),
               inner_for_extent_.value(), condition_vector_size, analyzer_,
               inner_for_.value()->begin)) {
      condition_vector_size /= 2;
    }
    buffer_vector_infos_.push_back(
        {std::nullopt, condition_vector_size, false, {}});
  }

  void HandleForm2AccessPtr(const CallObj *node) {
    // Form 2 tl.access_ptr format: (native_ptr_expr, extent, rw_mask)
    if (!inner_for_.has_value() || !inner_for_extent_.has_value()) {
      return;
    }
    ICHECK_EQ(node->args.size(), 3U)
        << "tl.access_ptr requires 3 args: (base, extent, rw_mask)";

    UnpackedPointerExpr unpacked = UnpackPointerExpr(node->args[0]);
    if (!unpacked.var.has_value()) {
      return;
    }
    Var data_var = unpacked.var.value();
    Optional<PrimType> dtype_opt = GetPtrElementPrimType(node->ty);

    Optional<TensorVar> buffer_opt;
    Optional<Layout> layout_opt;

    if (auto tv = data_var.as<TensorVar>()) {
      buffer_opt = tv.value();
      if (!dtype_opt.has_value() || dtype_opt.value().IsVoid()) {
        dtype_opt = tv.value().dtype();
      }
      if (auto it = layout_map_.find(tv.value()); it != layout_map_.end()) {
        layout_opt = (*it).second;
      }
    } else {
      for (const auto &[buf, layout] : layout_map_) {
        if (buf.same_as(data_var)) {
          buffer_opt = buf;
          layout_opt = layout;
          if (!dtype_opt.has_value() || dtype_opt.value().IsVoid()) {
            dtype_opt = buf.dtype();
          }
          break;
        }
      }
    }
    if (!dtype_opt.has_value() || dtype_opt.value().IsVoid()) {
      return;
    }
    PrimType dtype = dtype_opt.value();
    PrimExpr offset =
        unpacked.has_byte_offset
            ? analyzer_->Simplify(ByteOffsetToElemOffset(
                  ExpandBoundVars_(unpacked.byte_offset), dtype))
            : MakeZero(inner_for_.value()->var.ty());

    int access_vec_size = loop_extent_vector_size_;
    int dtype_bits = dtype.bits() * dtype.lanes();
    if (dtype_bits > 0) {
      int dtype_lane_bound = vector_load_bits_max_ / dtype_bits;
      if (dtype_lane_bound <= 0) {
        dtype_lane_bound = 1;
      }
      access_vec_size =
          static_cast<int>(std::gcd(access_vec_size, dtype_lane_bound));
    }

    if (layout_opt.has_value()) {
      Array<PrimExpr> out_shape = layout_opt.value()->OutputShape();
      if (!out_shape.empty()) {
        PrimExpr contig = analyzer_->Simplify(out_shape.back());
        if (auto contig_int = AsConstInt(contig);
            contig_int.has_value() && *contig_int > 1) {
          access_vec_size =
              static_cast<int>(std::gcd(access_vec_size, *contig_int));
        }
      }
    }

    PrimExpr offset_s = offset;
    if (access_vec_size > 1) {
      offset_s = SimplifyExprForAnalyzer(offset, access_vec_size, analyzer_);
    }
    while (access_vec_size > 1 &&
           !IndicesCanVectorize(offset_s, Var(inner_for_.value()->var),
                                inner_for_extent_.value(), access_vec_size,
                                analyzer_, /*allow_broadcast=*/true,
                                inner_for_.value()->begin)) {
      access_vec_size /= 2;
    }
    buffer_vector_infos_.push_back({buffer_opt, access_vec_size, false, {}});
  }

  Array<PrimExpr> TransformIndices(const Array<PrimExpr> &indices,
                                   const TensorVar &buffer) {
    Array<PrimExpr> transformed_indices = indices;
    if (auto it = layout_map_.find(buffer); it != layout_map_.end()) {
      ICHECK(IsBufferContiguous(buffer, analyzer_))
          << buffer
          << " has non-contiguous strides, but layout map is provided.";
      Layout layout = (*it).second;
      transformed_indices = layout->Forward(indices);
      if (transformed_indices.size() != buffer.shape().size()) {
        Array<PrimExpr> output_shape = layout->OutputShape();
        ICHECK_EQ(transformed_indices.size(), output_shape.size())
            << "Forward indices size " << transformed_indices.size()
            << " != OutputShape size " << output_shape.size();
        PrimType idx_ty = buffer.ty()->DefaultIndexType();
        PrimExpr linear_offset = MakeZero(idx_ty);
        PrimExpr stride = MakeOne(idx_ty);
        for (int i = static_cast<int>(output_shape.size()) - 1; i >= 0; --i) {
          linear_offset = linear_offset + transformed_indices[i] * stride;
          stride = stride * output_shape[i];
        }
        Array<PrimExpr> new_indices;
        new_indices.reserve(buffer.shape().size());
        for (int i = static_cast<int>(buffer.shape().size()) - 1; i >= 0; --i) {
          new_indices.push_back(tvm::floormod(linear_offset, buffer.shape()[i]));
          linear_offset = tvm::floordiv(linear_offset, buffer.shape()[i]);
        }
        transformed_indices =
            Array<PrimExpr>{new_indices.rbegin(), new_indices.rend()};
      }
    }
    return transformed_indices;
  }

  Optional<VisitInterrupt> Visit_(const prim::CastObj *node) final {
    PrimType target_ty = node->ty.as_or_throw<PrimType>();
    RecordCastConstraint(target_ty, node->value.ty(), std::nullopt);
    return StmtExprVisitor::Visit_(node);
  }

  VectorSizeConstraint ComputeBufferVectorSize(const Array<PrimExpr> &indices,
                                               const TensorVar &buffer,
                                               bool is_store) {
    if (!inner_for_.has_value() || !inner_for_extent_.has_value()) {
      return {initial_vector_size_, /*requires_scalarization=*/false};
    }

    int buffer_vec_size = loop_extent_vector_size_;
    Array<PrimExpr> transformed_indices = TransformIndices(indices, buffer);
    Array<PrimExpr> strides = GetBufferStrides(buffer);

    PrimExpr elem_offset = MakeZero(buffer.ty()->DefaultIndexType());
    for (size_t i = 0; i < transformed_indices.size(); ++i) {
      elem_offset = elem_offset + transformed_indices[i] * strides[i];
    }

    int elem_bits = buffer.dtype().bits() * buffer.dtype().lanes();
    int min_vec_size = static_cast<int>(std::gcd(
        buffer_vec_size, elem_bits > 0 ? (vector_load_bits_max_ / elem_bits) : 1));
    if (min_vec_size <= 0) {
      min_vec_size = 1;
    }

    bool is_invariant = false;
    int try_vec_size = buffer_vec_size;
    while (try_vec_size >= min_vec_size) {
      is_invariant = IsExprInvariantInVectorBoundary(
          elem_offset, Var(inner_for_.value()->var), inner_for_extent_.value(),
          try_vec_size, analyzer_, inner_for_.value()->begin);
      if (is_invariant) {
        buffer_vec_size = try_vec_size;
        break;
      }
      try_vec_size /= 2;
    }
    if (!is_invariant) {
      buffer_vec_size = min_vec_size;
    }

    bool is_independent = CanProveIndependent(
        elem_offset, Var(inner_for_.value()->var), analyzer_);
    if (is_store && (is_invariant || is_independent)) {
      return {1, /*requires_scalarization=*/true};
    }
    if (is_independent) {
      return {buffer_vec_size, /*requires_scalarization=*/false};
    }

    while (buffer_vec_size > 1 &&
           !IndicesCanVectorize(elem_offset, Var(inner_for_.value()->var),
                                inner_for_extent_.value(), buffer_vec_size,
                                analyzer_, /*allow_broadcast=*/true,
                                inner_for_.value()->begin)) {
      buffer_vec_size /= 2;
    }
    return {buffer_vec_size, /*requires_scalarization=*/false};
  }

  void UpdateVectorSize(const Array<PrimExpr> &indices, const TensorVar &buffer,
                        bool is_store) {
    Array<PrimExpr> expanded_indices;
    expanded_indices.reserve(indices.size());
    for (const PrimExpr &index : indices) {
      expanded_indices.push_back(ExpandBoundVars_(index));
    }
    VectorSizeConstraint constraint =
        ComputeBufferVectorSize(expanded_indices, buffer, is_store);
    buffer_vector_infos_.push_back({buffer, constraint.vector_size, is_store,
                                    expanded_indices, /*is_cast=*/false,
                                    constraint.requires_scalarization});
  }

  Optional<VisitInterrupt> Visit_(const BindObj *op) final {
    if (auto prim_val = op->value.as<PrimExpr>()) {
      if (SideEffect(prim_val.value()) <= CallEffectKind::kPure) {
        bind_map_.Set(op->var, prim_val.value());
        visited_binds_.erase(op->var);
        analyzer_->Bind(op->var, ExpandBoundVars_(prim_val.value()),
                        /*allow_override=*/true);
        return std::nullopt;
      }
      return this->Visit(prim_val.value());
    }
    return StmtExprVisitor::Visit_(op);
  }

  AnalyzerContext *analyzer_;
  LayoutMap layout_map_;
  Optional<Target> target_;

  int vector_load_bits_max_ = 128;
  int initial_vector_size_ = 128;
  int loop_extent_vector_size_ = 128;

  Optional<For> inner_for_;
  Optional<PrimExpr> inner_for_extent_;
  Map<Var, PrimExpr> bind_map_;
  std::unordered_map<Var, uint8_t, ObjectPtrHash, ObjectPtrEqual>
      visited_binds_;
  bool skip_cast_width_constraints_ = false;
  bool has_nonlocal_memory_access_ = false;
  int vector_size_ = 128;
  std::vector<BufferVectorInfo> buffer_vector_infos_;
};

class VectorizeRewriter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  VectorizeRewriter(int vector_size, AnalyzerContext *analyzer)
      : vector_size_(vector_size), analyzer_(analyzer) {}

private:
  UnchangedOr<Stmt> Mutate_(const ForObj *node,
                            InplaceMode inplace_mode) final {
    inner_for_ = GetRef<For>(node);
    Stmt ret = StmtExprMutator::Mutate_(node, inplace_mode)
                   .ValueOrUnchanged(GetRef<Stmt>(node));
    if (inner_for_.has_value() && inner_for_.value().get() == node) {
      For fnode = ret.as_or_throw<For>();
      PrimVar old_var = fnode->var;
      ICHECK(fnode->HasTrivialStep())
          << "Vectorization currently requires a unit loop step";
      PrimExpr simplified_extent =
          analyzer_->Simplify(fnode->end - fnode->begin);
      auto extent_opt = AsConstInt(simplified_extent);
      ICHECK(extent_opt.has_value()) << simplified_extent;
      int64_t extent = *extent_opt;
      ICHECK(extent % vector_size_ == 0)
          << "extent: " << extent << " vector_size_: " << vector_size_
          << " for loop: " << fnode;
      PrimType dtype = old_var.ty();
      PrimExpr zero = MakeZero(dtype);
      PrimExpr one = MakeOne(dtype);
      PrimExpr width = MakeConst(dtype, vector_size_);
      PrimVar inner_var("vec", dtype);
      if (extent == vector_size_) {
        Stmt body = SubstituteMap(
            fnode->body, {{Var(old_var), fnode->begin + inner_var}});
        return For(inner_var, zero, width, one, ForKind::kVectorized,
                   SeqStmt(std::move(body)), fnode->annotations, fnode->loc);
      } else {
        PrimVar outer_var(old_var->name, dtype);
        Map<Var, PrimExpr> vmap;
        vmap.Set(Var(old_var), fnode->begin + (outer_var * width + inner_var));
        Stmt body = SubstituteMap(fnode->body, vmap);
        Stmt inner_loop = For(inner_var, zero, width, one, ForKind::kVectorized,
                              SeqStmt(std::move(body)), {}, fnode->loc);
        // TileLang uses ForKind::kParallel in frontend SIMT loops. After
        // vectorization, downgrade to kDefault (serial) so subsequent passes
        // (e.g. pragma-unroll) can run.
        ForKind outer_kind = fnode->kind;
        if (outer_kind == ForKind::kParallel) {
          outer_kind = ForKind::kDefault;
        }
        return For(outer_var, zero, MakeConst(dtype, extent / vector_size_),
                   one, outer_kind, SeqStmt(std::move(inner_loop)),
                   fnode->annotations, fnode->loc);
      }
    } else {
      For loop = ret.as_or_throw<For>();
      if (loop->kind == ForKind::kParallel) {
        loop.CopyOnWrite()->kind = ForKind::kDefault;
      }
      return loop;
    }
  }

  Optional<For> inner_for_;
  const int vector_size_;
  AnalyzerContext *analyzer_;
};

int GetVectorizeSize(const For &loop, const LayoutMap &layout_map,
                     bool defer_cast_constraints, Optional<Target> target) {
  AnalyzerContext analyzer;
  auto planner = ffi::make_object<VectorizePlanner>(&analyzer, layout_map,
                                                    std::move(target));
  return planner->Plan(loop, defer_cast_constraints);
}

int GetVectorizeSize(const For &loop, const AnalyzerContext *analyzer,
                     const LayoutMap &layout_map, bool defer_cast_constraints,
                     Optional<Target> target) {
  // Planning is a query: visiting the loop must not install its local
  // definitions in the caller's context, which may later analyze a rewrite.
  AnalyzerContext local_analyzer =
      analyzer != nullptr ? *analyzer : AnalyzerContext();
  auto planner = ffi::make_object<VectorizePlanner>(&local_analyzer, layout_map,
                                                    std::move(target));
  return planner->Plan(loop, defer_cast_constraints);
}

namespace {

bool ScaledIntSubexprMayOverflow(const PrimExpr &expr, int scale,
                                 AnalyzerContext *analyzer) {
  ICHECK_GE(scale, 1);
  bool may_overflow = false;
  ffi::StructuralWalk<ffi::WalkOrder::kPostOrder>(
      expr, [&](const PrimExpr &subexpr) -> ffi::Expected<ffi::WalkResult> {
        if (may_overflow) {
          return ffi::WalkResult::Interrupt();
        }
        PrimType dtype = subexpr.ty();
        if (!IsIntType(dtype) || dtype.bits() >= 64 || dtype.lanes() != 1) {
          return ffi::WalkResult::Advance();
        }

        sym::ConstIntBound bound = analyzer->ConstIntBound(subexpr);
        const int64_t type_max = (1LL << (dtype.bits() - 1)) - 1;
        const int64_t type_min = -(1LL << (dtype.bits() - 1));
        may_overflow = bound->max_value > type_max / scale ||
                       bound->min_value < type_min / scale;
        if (may_overflow) {
          return ffi::WalkResult::Interrupt();
        }
        return ffi::WalkResult::Advance();
      });
  return may_overflow;
}

PrimExpr PrepareExprForAnalyzer(const PrimExpr &expr, int scale,
                                AnalyzerContext *analyzer) {
  if (!ScaledIntSubexprMayOverflow(expr, scale, analyzer)) {
    return expr;
  }
  Int64Promoter promoter;
  return promoter(expr);
}

PrimExpr SimplifyExprForAnalyzer(const PrimExpr &expr, int scale,
                                 AnalyzerContext *analyzer) {
  return analyzer->Simplify(PrepareExprForAnalyzer(expr, scale, analyzer));
}

} // namespace

bool CanProveIndependent(const PrimExpr &expr, Var var,
                         AnalyzerContext *analyzer) {
  // 1. If var doesn't exist, it is independent.
  bool used_var =
      UsesVar(expr, [&](const VarObj *v) { return v == var.get(); });
  if (!used_var) {
    return true;
  }
  // 2. If \forall v_1, v_2, f(v_1) == f(v_2), f is independent of v.
  PrimVar var_1("_t", var->ty.as_or_throw<PrimType>());
  PrimExpr expr_1 = SubstituteMap(expr, {{var, PrimExpr(var_1)}});
  PrimExpr equality = PrepareExprForAnalyzer(expr == expr_1, 1, analyzer);
  if (const auto *equality_node = equality.as<prim::EQObj>()) {
    return analyzer->CanProveEqual(equality_node->a, equality_node->b);
  }
  return analyzer->CanProve(equality);
}

bool IsExprInvariantInVectorBoundary(const PrimExpr &expr, const Var &var,
                                     const PrimExpr &extent,
                                     int target_vectorized_size,
                                     AnalyzerContext *analyzer,
                                     const PrimExpr &min) {
  PrimType var_ty = var->ty.as_or_throw<PrimType>();
  PrimVar ordinal("ordinal", var_ty);
  PrimExpr analysis_expr =
      PrepareExprForAnalyzer(expr, target_vectorized_size, analyzer);
  analysis_expr =
      SubstituteMap(analysis_expr, {{var, prim::cast(min, var_ty) + ordinal}});
  auto scope = analyzer->WithScope();
  analyzer->Bind(ordinal, Range::FromMinExtent(MakeZero(var_ty), extent));
  PrimExpr width = MakeConst(var_ty, target_vectorized_size);
  PrimExpr aligned = tvm::floordiv(ordinal, width) * width;
  PrimExpr expr_aligned = SubstituteMap(analysis_expr, {{Var(ordinal), aligned}});
  return analyzer->CanProveEqual(analysis_expr, expr_aligned);
}

bool IndicesCanVectorize(const PrimExpr &expr, const Var &var,
                         const PrimExpr &extent, int target_vectorized_size,
                         AnalyzerContext *analyzer, bool allow_broadcast,
                         const PrimExpr &min) {
  ICHECK_GE(target_vectorized_size, 1);
  if (target_vectorized_size == 1) {
    return true;
  }
  // The extent must be divisible by the selected vector width.
  PrimExpr target_size_for_iter =
      MakeConst(extent.ty(), target_vectorized_size);
  if (!analyzer->CanProveEqual(tvm::floormod(extent, target_size_for_iter),
                               MakeZero(extent.ty()))) {
    return false;
  }

  if (allow_broadcast &&
      IsExprInvariantInVectorBoundary(expr, var, extent, target_vectorized_size,
                                      analyzer, min)) {
    return true;
  }

  PrimType var_ty = var->ty.as_or_throw<PrimType>();
  PrimVar ordinal("ordinal", var_ty);
  PrimExpr analysis_expr =
      PrepareExprForAnalyzer(expr, target_vectorized_size, analyzer);
  analysis_expr =
      SubstituteMap(analysis_expr, {{var, prim::cast(min, var_ty) + ordinal}});
  PrimExpr target_size_for_expr =
      MakeConst(analysis_expr.ty(), target_vectorized_size);
  PrimExpr target_size_for_ordinal =
      MakeConst(ordinal.ty(), target_vectorized_size);
  PrimExpr zero_ordinal = MakeZero(ordinal.ty());
  PrimExpr zero_expr = MakeZero(analysis_expr.ty());

  PrimExpr simplified_expr = analyzer->Simplify(
      SubstituteMap(analysis_expr, {{Var(ordinal), zero_ordinal}}));
  // The base offset must be divisible.
  if (!analyzer->CanProveEqual(
          tvm::floormod(simplified_expr, target_size_for_expr), zero_expr)) {
    return false;
  }

  // Bind split loop ranges.
  auto scope = analyzer->WithScope();
  PrimVar v0("v0", ordinal.ty()), v1("v1", ordinal.ty());
  analyzer->Bind(v0, Range(zero_ordinal, target_size_for_ordinal));
  PrimExpr v1_end =
      analyzer->Simplify(tvm::floordiv(extent, target_size_for_iter));
  if (v1_end.ty() != ordinal.ty()) {
    v1_end = prim::cast(v1_end, ordinal.ty());
  }
  analyzer->Bind(v1, Range(zero_ordinal, v1_end));
  PrimExpr expr_transformed = analyzer->Simplify(SubstituteMap(
      analysis_expr, {{Var(ordinal), v1 * target_size_for_ordinal + v0}}));
  Vectorizer vectorizer(Var(v0), target_size_for_ordinal);
  PrimExpr expr_vectorized = vectorizer.VisitExpr(expr_transformed);

  // This simplify is necessary for thread region specified optimizations.
  expr_vectorized = analyzer->Simplify(expr_vectorized);
  const auto *ramp_node = expr_vectorized.as<prim::RampObj>();
  if (ramp_node == nullptr) {
    return allow_broadcast && expr_vectorized.ty().lanes() == 1;
  }
  if (!prim::IsOne(ramp_node->stride)) {
    return false;
  }
  return allow_broadcast ||
         analyzer->CanProveEqual(
             tvm::floormod(ramp_node->base, target_size_for_expr), zero_expr);
}

int MaxVectorLoadBits(const Target &target, bool global_only_access) {
  if (auto it = target->attrs.find("max_vector_bits");
      it != target->attrs.end()) {
    const Any &val = (*it).second;
    if (const auto *imm = val.as<IntImmObj>()) {
      return static_cast<int>(IntImmVal(imm));
    }
    if (auto v = val.try_cast<int64_t>()) {
      return static_cast<int>(*v);
    }
  }
  if (TargetSupportVectorize256(target) && !tl_config::Vectorize256Disabled() &&
      global_only_access) {
    return 256;
  }
  return 128;
}

namespace {

/*!
 * \brief Convert TIR parallel loops into serial (kDefault) loops.
 */
class ParallelToSerialRewriter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

private:
  UnchangedOr<Stmt> Mutate_(const ForObj *node,
                            InplaceMode inplace_mode) final {
    Stmt visited = StmtExprMutator::Mutate_(node, inplace_mode)
                       .ValueOrUnchanged(GetRef<Stmt>(node));
    For loop = visited.as_or_throw<For>();
    if (loop->kind == ForKind::kParallel) {
      loop.CopyOnWrite()->kind = ForKind::kDefault;
    }
    return loop;
  }
};

For ParallelToSerial(const For &loop) {
  auto rewriter = ffi::make_object<ParallelToSerialRewriter>();
  return rewriter->Mutate(Stmt(loop), InplaceMode::kDisallow)
      .ValueOrUnchanged(Stmt(loop))
      .as_or_throw<For>();
}

} // namespace

For VectorizeLoop(const For &loop, const LayoutMap &layout_map,
                  int vectorize_hint, Optional<Target> target) {
  AnalyzerContext analyzer;
  return VectorizeLoop(loop, &analyzer, layout_map, vectorize_hint,
                       std::move(target));
}

For VectorizeLoop(const For &loop, const AnalyzerContext *analyzer,
                  const LayoutMap &layout_map, int vectorize_hint,
                  Optional<Target> target) {
  if (vectorize_hint <= 0) {
    vectorize_hint = GetVectorizeSize(loop, analyzer, layout_map,
                                      /*defer_cast_constraints=*/true,
                                      std::move(target));
  }
  if (vectorize_hint == 1) {
    return ParallelToSerial(loop);
  }
  AnalyzerContext local_analyzer =
      analyzer != nullptr ? *analyzer : AnalyzerContext();
  auto rewriter =
      ffi::make_object<VectorizeRewriter>(vectorize_hint, &local_analyzer);
  return rewriter->Mutate(Stmt(loop), InplaceMode::kDisallow)
      .ValueOrUnchanged(Stmt(loop))
      .as_or_throw<For>();
}

} // namespace tl
} // namespace tvm
