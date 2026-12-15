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
 * \file rewrite_dual_copy.cc
 * \brief Lower Ascend dual-copy operations using the enclosing cthread sid.
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/type.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <utility>

#include "ascend/op/builtin.h"
#include "ascend/op/copy.h"
#include "ascend/op/utils.h"
#include "op/copy.h"
#include "op/tl_ops.h"
#include "op/utils.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "transform/common/attr.h"

namespace tvm {
namespace tl {

using namespace tirx;
using ffi::Array;
using ffi::Map;
using ffi::Optional;
using ffi::String;

namespace {

Expr RewriteRegion(const Expr &region_expr, int split_axis,
                   const PrimExpr &offset, const PrimExpr &split_extent) {
  AccessRegion access = NormalizeToAccessRegion(region_expr, kAccessReadWrite);
  TensorRegion tensor_region = access.region;
  TensorVar tensor = tensor_region->source.as_or_throw<TensorVar>();
  Array<Range> ranges = tensor_region->region;
  ICHECK_GE(split_axis, 0);
  ICHECK_LT(split_axis, static_cast<int>(ranges.size()));

  if (const auto *tr = region_expr.as<TensorRegionObj>()) {
    Array<Range> new_ranges;
    new_ranges.reserve(ranges.size());
    for (size_t dimension = 0; dimension < ranges.size(); ++dimension) {
      if (static_cast<int>(dimension) == split_axis) {
        new_ranges.push_back(Range::FromMinExtent(
            ranges[dimension]->begin + offset, split_extent));
      } else {
        new_ranges.push_back(ranges[dimension]);
      }
    }
    return TensorRegion(tensor, std::move(new_ranges), tr->ty, tr->loc);
  }

  const auto *region_call = region_expr.as<CallObj>();
  ICHECK(region_call != nullptr);

  Array<PrimExpr> indices;
  indices.reserve(ranges.size());
  for (size_t dimension = 0; dimension < ranges.size(); ++dimension) {
    PrimExpr index = ranges[dimension]->begin;
    if (static_cast<int>(dimension) == split_axis)
      index = index + offset;
    indices.push_back(index);
  }

  Array<Expr> arguments = {TensorLoad(tensor, indices, region_expr->loc),
                           IntImm(PrimType::Int(32), access.access_mask)};
  for (size_t dimension = 0; dimension < ranges.size(); ++dimension) {
    arguments.push_back(static_cast<int>(dimension) == split_axis
                            ? split_extent
                            : ranges[dimension]->extent);
  }
  return Call(region_call->ty, region(), std::move(arguments),
              region_call->attrs, region_call->ty_args, region_call->loc);
}

Optional<Attrs> StripDualCopyAnnotations(const Optional<Attrs> &attrs,
                                         bool strip_double) {
  Map<String, ffi::Any> annotations = GetCallAnnotations(nullptr);
  if (attrs.has_value()) {
    if (const auto *dict = attrs.value().as<DictAttrsObj>()) {
      annotations = dict->dict;
    }
  }
  Map<String, ffi::Any> result;
  for (const auto &[key, value] : annotations) {
    if (key == "dual_dst_ctl" || key == "unit_flag_ctrl" ||
        (strip_double && key == "double"))
      continue;
    result.Set(key, value);
  }
  return MakeCallAttrs(result);
}

enum class DualCopyPath {
  kNotDualCopy,
  kHardwareL0CToUB,
  kSoftwareGMToUB,
  kSoftwareUBToGM,
  kSoftwareUBToL1,
  kUnsupported,
};

DualCopyPath ClassifyDualCopy(const AscendCopy &copy) {
  if (!copy->annotations.Get("dual_dst_ctl"))
    return DualCopyPath::kNotDualCopy;

  int dual_control = copy->dual_dst_ctl;
  if (dual_control != 1 && dual_control != 2)
    return DualCopyPath::kUnsupported;

  bool destination_is_double = copy->annotations.Get("double").has_value();
  if (!destination_is_double && IsL0CBuffer(copy->src) &&
      IsSharedBuffer(copy->dst)) {
    return DualCopyPath::kHardwareL0CToUB;
  }
  if (!destination_is_double && IsGlobalBuffer(copy->src) &&
      IsSharedBuffer(copy->dst)) {
    return DualCopyPath::kSoftwareGMToUB;
  }
  if (destination_is_double && IsSharedBuffer(copy->src) &&
      IsGlobalBuffer(copy->dst)) {
    return DualCopyPath::kSoftwareUBToGM;
  }
  if (destination_is_double && IsSharedBuffer(copy->src) &&
      IsL1Buffer(copy->dst)) {
    return DualCopyPath::kSoftwareUBToL1;
  }
  return DualCopyPath::kUnsupported;
}

bool IsSoftwareDualCopy(DualCopyPath path) {
  return path == DualCopyPath::kSoftwareGMToUB ||
         path == DualCopyPath::kSoftwareUBToGM ||
         path == DualCopyPath::kSoftwareUBToL1;
}

int SplitAxis(const Array<Range> &ranges, int dual_control, DualCopyPath path) {
  TVM_FFI_CHECK(!ranges.empty(), ValueError)
      << "dual_copy requires at least one-dimensional regions.";
  if (ranges.size() == 1) {
    TVM_FFI_CHECK(IsSoftwareDualCopy(path), ValueError)
        << "Ascend L0C->UB hardware dual_copy requires at least "
           "two-dimensional regions.";
    return 0;
  }
  return static_cast<int>(ranges.size()) - 2 + (dual_control == 1 ? 0 : 1);
}

void ValidateStaticSplitConstraints(const AscendCopy &copy, DualCopyPath path,
                                    const Call &call) {
  int dual_control = copy->dual_dst_ctl;
  int source_axis = SplitAxis(copy->src_range, dual_control, path);
  int destination_axis = SplitAxis(copy->dst_range, dual_control, path);
  auto source_extent = AsConstInt(copy->src_range[source_axis]->extent);
  auto destination_extent =
      AsConstInt(copy->dst_range[destination_axis]->extent);
  if (!source_extent.has_value() || !destination_extent.has_value())
    return;

  bool source_is_full = path == DualCopyPath::kHardwareL0CToUB ||
                        path == DualCopyPath::kSoftwareGMToUB;
  int64_t full_extent = source_is_full ? *source_extent : *destination_extent;
  int64_t half_extent = source_is_full ? *destination_extent : *source_extent;
  TVM_FFI_CHECK(full_extent % 2 == 0 && full_extent / 2 == half_extent,
                ValueError)
      << "dual_copy requires an exact 2:1 extent ratio on its split axis, "
         "but got source extent "
      << *source_extent << " and destination extent " << *destination_extent
      << ". Operation: " << call;

  if (path == DualCopyPath::kHardwareL0CToUB && dual_control == 2) {
    TVM_FFI_CHECK(*source_extent % 32 == 0, ValueError)
        << "Ascend L0C->UB N-split dual_copy requires the source N extent "
           "to be a multiple of 32, but got "
        << *source_extent << ". Operation: " << call;
  }
}

bool CallNeedsSoftwareSid(const CallObj *op) {
  auto annos = GetCallAnnotations(op);
  if (!IsAscendCopyCall(op) || !annos.Get("dual_dst_ctl").has_value())
    return false;

  AscendCopy copy(op->args, annos);
  return IsSoftwareDualCopy(ClassifyDualCopy(copy));
}

bool IsCthreadLaunch(const RegionStmtObj *op) {
  if (!op->op.same_as(tirx::launch_thread_op()) || op->args.empty()) {
    return false;
  }
  const auto *tag = op->args[0].as<StringImmObj>();
  return tag != nullptr && tag->value == "cthread";
}

bool IsVectorCodeBlock(const RegionStmtObj *op) {
  if (!op->op.same_as(region_op::code_block()) || !op->attrs.defined()) {
    return false;
  }
  if (auto name_any = op->attrs->dict.Get(kBlockNameAttr)) {
    if (auto name = name_any.value().try_cast<String>()) {
      return name.value() == "VECTOR";
    }
  }
  return false;
}

class UnscopedDualCopyFinder : public StmtExprVisitor {
public:
  static bool NeedsSid(const Stmt &stmt) {
    auto finder = ffi::make_object<UnscopedDualCopyFinder>();
    finder->Visit(stmt);
    return finder->needs_sid_;
  }

private:
  using StmtExprVisitor::Visit_;

  ffi::Optional<ffi::VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    bool is_cthread = IsCthreadLaunch(op);
    if (is_cthread)
      ++cthread_depth_;
    auto res = StmtExprVisitor::Visit_(op);
    if (is_cthread)
      --cthread_depth_;
    return res;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
    if (cthread_depth_ == 0 && CallNeedsSoftwareSid(op)) {
      needs_sid_ = true;
      return std::nullopt;
    }
    return StmtExprVisitor::Visit_(op);
  }

  int cthread_depth_{0};
  bool needs_sid_{false};
};

class DualCopyRewriter : public StmtExprMutator {
public:
  explicit DualCopyRewriter(bool allow_root_sid_synthesis)
      : allow_root_sid_synthesis_(allow_root_sid_synthesis) {}

private:
  using StmtExprMutator::Mutate_;

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 ffi::InplaceMode mode) final {
    if (IsCthreadLaunch(op)) {
      ICHECK_GE(op->args.size(), 2U);
      ICHECK(!op->body_params.empty());
      bool is_unscoped_cthread = vector_block_depth_ == 0;
      if (is_unscoped_cthread)
        ++unscoped_cthread_depth_;
      Optional<Var> outer_sid = sid_;
      Optional<PrimExpr> outer_sid_extent = sid_extent_;
      sid_ = op->body_params[0];
      sid_extent_ = op->args[1].as_or_throw<PrimExpr>();
      auto res = StmtExprMutator::Mutate_(op, mode);
      sid_ = std::move(outer_sid);
      sid_extent_ = std::move(outer_sid_extent);
      if (is_unscoped_cthread)
        --unscoped_cthread_depth_;
      return res;
    }

    if (IsVectorCodeBlock(op)) {
      ++vector_block_depth_;
      auto res = StmtExprMutator::Mutate_(op, mode);
      --vector_block_depth_;
      return res;
    }

    if (allow_root_sid_synthesis_ && tl::IsDeviceMainBlock(op) &&
        !sid_.has_value() &&
        UnscopedDualCopyFinder::NeedsSid(ffi::GetRef<Stmt>(op))) {
      PrimVar sid("sid", PrimType::Int(32));
      PrimExpr extent = IntImm(PrimType::Int(32), 2);
      sid_ = sid;
      sid_extent_ = extent;
      auto body_res = StmtExprMutator::Mutate_(op, mode);
      sid_ = std::nullopt;
      sid_extent_ = std::nullopt;
      Stmt inner = std::move(body_res).ValueOrUnchanged(ffi::GetRef<Stmt>(op));
      return Stmt(RegionStmt(tirx::launch_thread_op(),
                             {StringImm("cthread"), extent}, {sid}, DictAttrs(),
                             SeqStmt(std::move(inner)), {}, op->loc));
    }

    return StmtExprMutator::Mutate_(op, mode);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const EvaluateObj *op,
                                 ffi::InplaceMode mode) final {
    auto rewritten_or = StmtExprMutator::Mutate_(op, mode);
    Stmt rewritten =
        std::move(rewritten_or).ValueOrUnchanged(ffi::GetRef<Stmt>(op));
    const auto *evaluate = rewritten.as<EvaluateObj>();
    ICHECK(evaluate != nullptr);
    const auto *call_node = evaluate->value.as<CallObj>();
    if (call_node == nullptr) {
      return rewritten.same_as(ffi::GetRef<Stmt>(op))
                 ? ffi::UnchangedOr<Stmt>(ffi::Unchanged())
                 : ffi::UnchangedOr<Stmt>(std::move(rewritten));
    }
    Call call = ffi::GetRef<Call>(call_node);

    if (!IsAscendCopyCall(call_node)) {
      return rewritten.same_as(ffi::GetRef<Stmt>(op))
                 ? ffi::UnchangedOr<Stmt>(ffi::Unchanged())
                 : ffi::UnchangedOr<Stmt>(std::move(rewritten));
    }
    auto annos = GetCallAnnotations(call_node);
    AscendCopy copy(call->args, annos);
    DualCopyPath path = ClassifyDualCopy(copy);
    if (path == DualCopyPath::kNotDualCopy) {
      return rewritten.same_as(ffi::GetRef<Stmt>(op))
                 ? ffi::UnchangedOr<Stmt>(ffi::Unchanged())
                 : ffi::UnchangedOr<Stmt>(std::move(rewritten));
    }
    TVM_FFI_CHECK(path != DualCopyPath::kUnsupported, ValueError)
        << "RewriteDualCopy supports only L0C->UB and GM->UB dual_copy "
           "operations whose source is the full tile, and UB->GM and UB->L1 "
           "operations whose destination is the full tile; got "
        << copy->src.scope() << " -> " << copy->dst.scope()
        << ". Operation: " << call;

    ValidateStaticSplitConstraints(copy, path, call);
    if (path == DualCopyPath::kHardwareL0CToUB) {
      return rewritten.same_as(ffi::GetRef<Stmt>(op))
                 ? ffi::UnchangedOr<Stmt>(ffi::Unchanged())
                 : ffi::UnchangedOr<Stmt>(std::move(rewritten));
    }

    Var sid = RequireSid(call);
    int dual_control = copy->dual_dst_ctl;
    int source_axis = SplitAxis(copy->src_range, dual_control, path);
    int destination_axis = SplitAxis(copy->dst_range, dual_control, path);
    if (path == DualCopyPath::kSoftwareGMToUB) {
      PrimExpr split_extent = copy->dst_range[destination_axis]->extent;
      PrimExpr sid_expr = sid.as_or_throw<PrimExpr>();
      if (sid_expr.ty() != split_extent.ty()) {
        sid_expr = prim::cast(sid_expr, split_extent.ty());
      }
      Expr source = RewriteRegion(call->args[0], source_axis,
                                  sid_expr * split_extent, split_extent);
      return Stmt(Evaluate(Call(call->ty, call->op, {source, call->args[1]},
                                StripDualCopyAnnotations(call->attrs, false),
                                call->ty_args, call->loc),
                           evaluate->loc));
    }

    PrimExpr split_extent = copy->src_range[source_axis]->extent;
    PrimExpr sid_expr = sid.as_or_throw<PrimExpr>();
    if (sid_expr.ty() != split_extent.ty()) {
      sid_expr = prim::cast(sid_expr, split_extent.ty());
    }
    Expr destination = RewriteRegion(call->args[1], destination_axis,
                                     sid_expr * split_extent, split_extent);
    return Stmt(Evaluate(Call(call->ty, call->op, {call->args[0], destination},
                              StripDualCopyAnnotations(call->attrs, true),
                              call->ty_args, call->loc),
                         evaluate->loc));
  }

  Var RequireSid(const Call &call) const {
    if (!allow_root_sid_synthesis_ &&
        (vector_block_depth_ == 0 || unscoped_cthread_depth_ != 0)) {
      TVM_FFI_THROW(ValueError)
          << "RewriteDualCopy requires software dual_copy operations in a "
             "manual Ascend pipeline to be inside an explicit T.Vector() "
             "block within T.Kernel(); T.MixedKernel is not supported in "
             "manual mode. Operation: "
          << call;
    }
    TVM_FFI_CHECK(sid_.has_value(), ValueError)
        << "RewriteDualCopy found a dual-copy operation outside a cthread "
           "scope and outside a tilelang_root where one can be created. "
           "Operation: "
        << call;
    auto extent = sid_extent_.has_value() ? AsConstInt(sid_extent_.value())
                                          : std::nullopt;
    TVM_FFI_CHECK(extent.has_value() && *extent == 2, ValueError)
        << "RewriteDualCopy requires a cthread extent of 2, got "
        << (sid_extent_.has_value() ? sid_extent_.value() : PrimExpr(0))
        << ". Operation: " << call;
    return sid_.value();
  }

  Optional<Var> sid_;
  Optional<PrimExpr> sid_extent_;
  int vector_block_depth_{0};
  int unscoped_cthread_depth_{0};
  bool allow_root_sid_synthesis_;
};

} // namespace

tvm::transform::Pass RewriteDualCopy() {
  auto pass_func = [](tirx::Function func, const IRModule &,
                      const tvm::transform::PassContext &pass_context) {
    bool enable_auto_schedule =
        pass_context->GetConfig<bool>(kEnableAutoSchedule).value_or(true);
    auto rewriter = ffi::make_object<DualCopyRewriter>(enable_auto_schedule);
    auto res = rewriter->Mutate(func->body, ffi::InplaceMode::kDisallow);
    if (!res.UnchangedOrSameAs(func->body)) {
      func.CopyOnWrite()->body = std::move(res).ValueUnchecked();
    }
    return func;
  };
  return tirx::transform::CreateFunctionPass(pass_func, 0,
                                             "tl.RewriteDualCopy");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.RewriteDualCopy", RewriteDualCopy);
}

} // namespace tl
} // namespace tvm
