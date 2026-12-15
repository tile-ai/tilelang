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
 * \file split_host_device.cc
 * \brief Split device function from host.
 */

#include <tvm/ffi/extra/structural_mutate.h>
#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/analysis.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/function.h>
#include <tvm/ir/location.h>
#include <tvm/ir/module.h>
#include <tvm/ir/op.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/ir/unique_name_supply.h>
#include <tvm/runtime/logging.h>
#include <tvm/target/target.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/annotation.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include <algorithm>
#include <functional>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../cuda/op/builtin.h"
#include "../op/builtin.h"
#include "../op/utils.h"
#include "common/assume.h"
#include "common/attr.h"
#include "common/stmt_attr_utils.h"
#include "op/tl_ops.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace ffi;
using namespace tirx;

namespace {

const Op &DeviceScopeOp() {
  static const Op op = Op::Get("tirx.device_scope");
  return op;
}

bool IsNoOpStmt(const Stmt &stmt) {
  if (const auto *seq = stmt.as<SeqStmtObj>()) {
    for (const Stmt &s : seq->seq) {
      if (!IsNoOpStmt(s))
        return false;
    }
    return true;
  }
  if (const auto *eval = stmt.as<EvaluateObj>()) {
    if (eval->value.as<IntImmObj>() != nullptr) {
      return true;
    }
  }
  return false;
}

Optional<String> TryExtractString(const Any &val) {
  if (auto s = val.try_cast<String>()) {
    return s.value();
  }
  if (const auto *imm = val.as<StringImmObj>()) {
    return imm->value;
  }
  return std::nullopt;
}

/*!
 * \brief Check if a boolean PrimExpr can be evaluated on the host using only
 *        scalar kernel parameters.
 */
class HostEvaluableConditionChecker : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  explicit HostEvaluableConditionChecker(const Array<Var> &params) {
    for (const Var &param : params) {
      if (param->ty.as<PrimTypeObj>() != nullptr) {
        params_.insert(param);
      }
    }
  }

  bool Check(const PrimExpr &condition) {
    if (!IsBoolType(condition.ty()) || !condition.ty().IsScalar()) {
      return false;
    }
    Visit(condition);
    return is_host_evaluable_;
  }

private:
  Optional<VisitInterrupt> Visit_(const VarObj *op) final {
    if (def_region_kind() == kTVMFFIDefRegionKindNone &&
        !params_.count(GetRef<Var>(op))) {
      is_host_evaluable_ = false;
    }
    return std::nullopt;
  }

  Optional<VisitInterrupt> Visit_(const TensorLoadObj *) final {
    is_host_evaluable_ = false;
    return std::nullopt;
  }

  Optional<VisitInterrupt> Visit_(const CallObj *) final {
    // Device intrinsics and memory-dependent calls cannot be evaluated by
    // the host launcher. Keep this deliberately conservative; ordinary
    // shape constraints use arithmetic expression nodes rather than calls.
    is_host_evaluable_ = false;
    return std::nullopt;
  }

  std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual> params_;
  bool is_host_evaluable_{true};
};

struct RuntimeCheckInfo {
  PrimExpr condition;
  Optional<String> message;
  Location loc;
};

struct HostAssumeInfo {
  PrimExpr condition;
  Optional<String> message;
  Location loc;
};

/*!
 * \brief Collect unconditional host-evaluable runtime checks from a device
 * body.
 */
class DeviceRuntimeCheckCollector : public StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  static std::vector<RuntimeCheckInfo> Collect(const Stmt &body,
                                               const Array<Var> &params) {
    auto collector = ffi::make_object<DeviceRuntimeCheckCollector>(params);
    collector->Visit(body);
    return std::move(collector->runtime_checks_);
  }

  explicit DeviceRuntimeCheckCollector(const Array<Var> &params)
      : params_(params) {}

private:
  Optional<VisitInterrupt> Visit(AnyView value) override {
    if (value.as<ExprObj>())
      return std::nullopt;
    return StmtExprVisitor::Visit(value);
  }

  Optional<VisitInterrupt> Visit_(const EvaluateObj *op) final {
    if (conditional_scope_depth_ == 0) {
      if (const auto *call = op->value.as<CallObj>()) {
        if (call->op.same_as(tirx::assume_always_op()) &&
            AssumeRequiresRuntimeCheck(call) && !call->args.empty()) {
          if (auto cond = call->args[0].as<PrimExpr>()) {
            auto checker =
                ffi::make_object<HostEvaluableConditionChecker>(params_);
            if (checker->Check(cond.value())) {
              Optional<String> msg = GetAssumeMessage(call);
              if (!msg.has_value()) {
                std::ostringstream os;
                os << "Assume: " << cond.value();
                msg = String(os.str());
              }
              runtime_checks_.push_back({cond.value(), msg, op->loc});
            }
          }
        }
      }
    }
    return std::nullopt;
  }

  Optional<VisitInterrupt> Visit_(const IfObj *op) final {
    ++conditional_scope_depth_;
    auto intr = StmtExprVisitor::Visit_(op);
    --conditional_scope_depth_;
    return intr;
  }

  Optional<VisitInterrupt> Visit_(const ForObj *op) final {
    ++conditional_scope_depth_;
    auto intr = StmtExprVisitor::Visit_(op);
    --conditional_scope_depth_;
    return intr;
  }

  Optional<VisitInterrupt> Visit_(const WhileObj *op) final {
    ++conditional_scope_depth_;
    auto intr = StmtExprVisitor::Visit_(op);
    --conditional_scope_depth_;
    return intr;
  }

  Array<Var> params_;
  std::vector<RuntimeCheckInfo> runtime_checks_;
  int conditional_scope_depth_{0};
};

/*!
 * \brief Strip runtime-check markers from device-side `assume_always` calls,
 *        keeping them as pure optimizer assumptions.
 */
class RuntimeCheckMarkerRemover : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static Stmt Remove(const Stmt &body) {
    auto remover = ffi::make_object<RuntimeCheckMarkerRemover>();
    return remover->Mutate(body, InplaceMode::kDisallow).ValueOrUnchanged(body);
  }

  UnchangedOr<Any> Mutate(AnyView input, InplaceMode inplace_mode) override {
    if (input.as<ExprObj>())
      return ffi::Unchanged();
    return StmtExprMutator::Mutate(input, inplace_mode);
  }

  UnchangedOr<Stmt> Mutate_(const EvaluateObj *op,
                            InplaceMode inplace_mode) final {
    (void)inplace_mode;
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(tirx::assume_always_op()) &&
          AssumeRequiresRuntimeCheck(call) && !call->args.empty()) {
        if (auto cond = call->args[0].as<PrimExpr>()) {
          return MakeAssumeAlwaysStmt(cond.value(),
                                      /*requires_runtime_check=*/false,
                                      GetAssumeMessage(call), op->loc);
        }
      }
    }
    return ffi::Unchanged();
  }
};

/*!
 * \brief Extract `tl.kernel_name`, `code_block_source`, and
 *        `code_block_entry_name` from RegionStmt nodes inside a device region
 *        and strip nested `tirx.device_scope` regions.
 */
class DeviceKernelAttrExtractor : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static Stmt Extract(const Stmt &body, Optional<String> *code_block_source,
                      Optional<String> *code_block_entry_name,
                      Optional<String> *kernel_name) {
    auto extractor = ffi::make_object<DeviceKernelAttrExtractor>(
        code_block_source, code_block_entry_name, kernel_name);
    return extractor->Mutate(body, InplaceMode::kDisallow)
        .ValueOrUnchanged(body);
  }

  DeviceKernelAttrExtractor(Optional<String> *code_block_source,
                            Optional<String> *code_block_entry_name,
                            Optional<String> *kernel_name)
      : code_block_source_(code_block_source),
        code_block_entry_name_(code_block_entry_name),
        kernel_name_(kernel_name) {}

  UnchangedOr<Any> Mutate(AnyView input, InplaceMode inplace_mode) override {
    if (input.as<ExprObj>())
      return ffi::Unchanged();
    return StmtExprMutator::Mutate(input, inplace_mode);
  }

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                            InplaceMode inplace_mode) final {
    if (op->op.same_as(DeviceScopeOp())) {
      return Mutate(op->body, inplace_mode).ValueOrUnchanged(op->body);
    }

    // Extract kernel_name / code_block_source / code_block_entry_name from
    // RegionStmt attrs (e.g. tl.code_block or tl.kernel_root).
    bool attrs_modified = false;
    Map<String, Any> new_dict = op->attrs->dict;
    if (auto val = new_dict.Get(tl::attr::kKernelName)) {
      auto name = TryExtractString(val.value());
      ICHECK(name.has_value()) << "Expected `" << tl::attr::kKernelName
                               << "` attribute to carry a string kernel name";
      ICHECK(!kernel_name_->has_value() ||
             kernel_name_->value() == name.value())
          << "Multiple kernel names in a single device region";
      *kernel_name_ = name.value();
      new_dict.erase(tl::attr::kKernelName);
      attrs_modified = true;
    }
    if (auto val = new_dict.Get(tl::attr::kCodeBlockSource)) {
      auto src = TryExtractString(val.value());
      ICHECK(src.has_value()) << "Expected `" << tl::attr::kCodeBlockSource
                              << "` attribute to carry a string value";
      *code_block_source_ = src.value();
      new_dict.erase(tl::attr::kCodeBlockSource);
      attrs_modified = true;
    }
    if (auto val = new_dict.Get(tl::attr::kCodeBlockEntryName)) {
      auto entry = TryExtractString(val.value());
      ICHECK(entry.has_value()) << "Expected `" << tl::attr::kCodeBlockEntryName
                                << "` attribute to carry a string value";
      *code_block_entry_name_ = entry.value();
      new_dict.erase(tl::attr::kCodeBlockEntryName);
      attrs_modified = true;
    }

    SeqStmt new_body =
        Mutate(op->body, inplace_mode).ValueOrUnchanged(op->body);
    if (attrs_modified && op->op.same_as(region_op::code_block()) &&
        new_dict.empty() && op->args.empty() && op->body_params.empty() &&
        op->result_vars.empty()) {
      return Stmt(std::move(new_body));
    }
    if (!attrs_modified && new_body.same_as(op->body)) {
      return ffi::Unchanged();
    }
    return RegionStmt(op->op, op->args, op->body_params,
                      attrs_modified ? DictAttrs(std::move(new_dict))
                                     : op->attrs,
                      std::move(new_body), op->result_vars, op->loc);
  }

private:
  Optional<String> *code_block_source_;
  Optional<String> *code_block_entry_name_;
  Optional<String> *kernel_name_;
};

// Rewrite variable uses across an IR subtree using an explicit Var -> Var map.
class DeviceVarRemapper : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit DeviceVarRemapper(std::unordered_map<const VarObj *, Var> var_remap)
      : var_remap_(std::move(var_remap)) {}

  UnchangedOr<Expr> Mutate_(const VarObj *op, InplaceMode inplace_mode) final {
    if (def_region_kind() == kTVMFFIDefRegionKindNone) {
      auto it = var_remap_.find(op);
      if (it != var_remap_.end()) {
        return it->second;
      }
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  Optional<Var> LookupVarRemap(const Var &v) const {
    auto it = var_remap_.find(v.get());
    if (it != var_remap_.end()) {
      return it->second;
    }
    return std::nullopt;
  }

  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode inplace_mode) final {
    return MutateCallWithAttrs(
        StmtExprMutator::Mutate_(op, inplace_mode), op,
        [this](const Expr &e) {
          return Mutate(e, InplaceMode::kDisallow).ValueOrUnchanged(e);
        },
        [this](const Var &v) { return LookupVarRemap(v); });
  }

  UnchangedOr<Stmt> Mutate_(const ForObj *op, InplaceMode inplace_mode) final {
    return MutateForWithAnnotations(
        StmtExprMutator::Mutate_(op, inplace_mode), op,
        [this](const Expr &e) {
          return Mutate(e, InplaceMode::kDisallow).ValueOrUnchanged(e);
        },
        [this](const Var &v) { return LookupVarRemap(v); });
  }

private:
  std::unordered_map<const VarObj *, Var> var_remap_;
};

void SortDeviceParams(std::vector<Var> *params) {
  std::sort(params->begin(), params->end(), [](const Var &a, const Var &b) {
    auto sort_key = [](const Var &var) {
      bool is_handle = var->ty.as<PtrTypeObj>() != nullptr ||
                       var->ty.as<TensorTypeObj>() != nullptr ||
                       var->ty.as<TensorMapTypeObj>() != nullptr;
      return std::tuple{!is_handle, var->name};
    };
    return sort_key(a) < sort_key(b);
  });
}

void FlattenAppendStmt(const Stmt &stmt, Array<Stmt> *out) {
  if (const auto *seq = stmt.as<SeqStmtObj>()) {
    for (const Stmt &s : seq->seq) {
      FlattenAppendStmt(s, out);
    }
  } else {
    out->push_back(stmt);
  }
}

class HostDeviceSplitter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit HostDeviceSplitter(
      IRModule *device_mod,
      std::function<GlobalVar(Optional<String>)> var_supply,
      tirx::Function cur_func)
      : device_mod_(device_mod), var_supply_(std::move(var_supply)),
        cur_func_(std::move(cur_func)) {}

  void SetNonRestrictParams(Array<Var> params) {
    non_restrict_params_ = std::move(params);
  }

  void SetClusterDims(Array<Any> cluster_dims) {
    cluster_dims_ = std::move(cluster_dims);
  }

  void SetSmemAlignmentMap(Map<String, Any> smem_alignment_map) {
    smem_alignment_map_ = std::move(smem_alignment_map);
  }

  void SetDtypeTags(Map<Var, String> dtype_tags) {
    dtype_tags_ = std::move(dtype_tags);
  }

  void SetLocalVarInit(Map<Var, PrimExpr> local_var_init) {
    local_var_init_ = std::move(local_var_init);
  }

  void SetAscendBufferAddresses(Map<Var, IntImm> ascend_buffer_addresses) {
    ascend_buffer_addresses_ = std::move(ascend_buffer_addresses);
  }

  void SetAivStorageMap(Map<Var, IntImm> aiv_storage_map) {
    aiv_storage_map_ = std::move(aiv_storage_map);
    has_aiv_storage_map_ = true;
  }

  void SetBufferAliasMap(Map<Var, Array<Var>> buffer_alias_map) {
    buffer_alias_map_ = std::move(buffer_alias_map);
    has_buffer_alias_map_ = true;
  }

  void SetDefaultDeviceTarget(Target device_target) {
    default_device_target_ = std::move(device_target);
  }

  UnchangedOr<Any> Mutate(AnyView input, InplaceMode inplace_mode) override {
    if (input.as<ExprObj>())
      return ffi::Unchanged();
    return StmtExprMutator::Mutate(input, inplace_mode);
  }

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                            InplaceMode inplace_mode) final {
    if (op->op.same_as(DeviceScopeOp())) {
      Optional<Target> device_target;
      if (auto target_opt = op->attrs->dict.Get(tvm::attr::kTarget.name)) {
        device_target = target_opt.value().as_or_throw<Target>().WithoutHost();
      } else if (default_device_target_.has_value()) {
        device_target = default_device_target_;
      }
      if (!device_target.has_value()) {
        return Mutate(op->body, inplace_mode).ValueOrUnchanged(op->body);
      }
      found_device_region_ = true;
      return SplitDeviceFunc(op->body, std::move(device_target).value(), op);
    }
    if (default_device_target_.has_value() &&
        (op->op.same_as(tirx::launch_thread_op()) ||
         op->op.same_as(tirx::device_entry_op()) ||
         op->op.same_as(tl::region_op::pipeline_exec_scope()) ||
         op->op.same_as(tl::region_op::grid_launch()))) {
      found_device_region_ = true;
      return SplitDeviceFunc(SeqStmt(ffi::GetRef<Stmt>(op)),
                             default_device_target_.value(), nullptr);
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  UnchangedOr<Stmt> Mutate_(const BindObj *op, InplaceMode inplace_mode) final {
    if (const auto *call = op->value.as<CallObj>();
        call != nullptr && call->op.same_as(tirx::decl_tensor_op()) &&
        !call->args.empty()) {
      Expr base = call->args[0];
      while (const auto *inner = base.as<CallObj>()) {
        if ((inner->op.same_as(tirx::tensor_data_ptr_op()) ||
             inner->op.same_as(tirx::reinterpret_op()) ||
             inner->op.same_as(tirx::ptr_byte_offset_op())) &&
            !inner->args.empty()) {
          base = inner->args[0];
        } else {
          break;
        }
      }
      if (const auto *src_var = base.as<VarObj>()) {
        const VarObj *root = src_var;
        for (auto it = host_alias_origin_.find(root);
             it != host_alias_origin_.end();
             it = host_alias_origin_.find(root)) {
          root = it->second;
        }
        host_alias_origin_[op->var.get()] = root;
      }
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  UnchangedOr<Stmt> Mutate_(const EvaluateObj *op,
                            InplaceMode inplace_mode) final {
    Stmt stmt = GetRef<Stmt>(op);
    ICHECK(!IsAssumeInEvaluateForm(stmt))
        << "Unexpected assume in evaluate form. Please run InjectAssumes pass "
           "first.";
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(tirx::assume_always_op()) && !call->args.empty()) {
        if (auto cond = call->args[0].as<PrimExpr>()) {
          if (!found_device_region_) {
            host_assumes_.push_back(
                {cond.value(), GetAssumeMessage(call), op->loc});
          }
        }
      }
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  Stmt ForceSplit(const SeqStmt &body, Target device_target) {
    return SplitDeviceFunc(body, std::move(device_target), nullptr);
  }

  bool found_device_region() const { return found_device_region_; }

private:
  std::tuple<Array<Var>, Array<TensorVar>>
  CollectSourceKernelSignature() const {
    std::vector<Var> params;
    Array<TensorVar> tensors;
    std::unordered_set<const VarObj *> seen;

    auto push = [&](const Var &var) {
      if (seen.insert(var.get()).second) {
        params.push_back(var);
        if (auto tv = var.as<TensorVar>()) {
          tensors.push_back(tv.value());
        }
      }
    };

    for (const Var &param : cur_func_->params) {
      push(param);
      if (auto tv = param.as<TensorVar>()) {
        for (const Var &sym : UndefinedVars(tv.value().ty())) {
          push(sym);
        }
      }
    }
    SortDeviceParams(&params);
    return {Array<Var>(params.begin(), params.end()), tensors};
  }

  Array<Stmt> BuildDeviceHostAssumes(
      const std::unordered_map<std::string, Var> &name_to_var) const {
    Array<Stmt> assume_stmts;
    auto substitute_func =
        [&name_to_var](const Var &var) -> Optional<PrimExpr> {
      auto it = name_to_var.find(std::string(var->name));
      if (it != name_to_var.end()) {
        if (auto pe = it->second.as<PrimExpr>()) {
          return pe.value();
        }
      }
      return std::nullopt;
    };

    for (const HostAssumeInfo &info : host_assumes_) {
      PrimExpr substituted = tirx::SubstituteWithDataTypeLegalization(
          info.condition, substitute_func);
      // Only include host assumes whose free vars are all defined in device
      // kernel parameters.
      bool all_defined = true;
      for (const Var &v : UndefinedVars(substituted)) {
        auto it = name_to_var.find(std::string(v->name));
        if (it == name_to_var.end() || !it->second.same_as(v)) {
          all_defined = false;
          break;
        }
      }
      if (all_defined) {
        assume_stmts.push_back(MakeAssumeAlwaysStmt(
            std::move(substituted), /*requires_runtime_check=*/false,
            info.message, info.loc));
      }
    }
    return assume_stmts;
  }

  static Stmt WrapHostCallWithRuntimeChecks(
      Stmt host_call, const std::vector<RuntimeCheckInfo> &runtime_checks) {
    if (runtime_checks.empty()) {
      return host_call;
    }
    Array<Stmt> seq;
    seq.reserve(runtime_checks.size() + 1);
    for (const RuntimeCheckInfo &check : runtime_checks) {
      seq.push_back(MakeAssumeAlwaysStmt(check.condition,
                                         /*requires_runtime_check=*/true,
                                         check.message, check.loc));
    }
    FlattenAppendStmt(host_call, &seq);
    return SeqStmt(std::move(seq));
  }

  Stmt SplitDeviceFunc(SeqStmt body_seq, Target device_target,
                       const RegionStmtObj *region) {
    Optional<String> code_block_source;
    Optional<String> code_block_entry_name;
    Optional<String> kernel_name;
    Stmt body = DeviceKernelAttrExtractor::Extract(
        body_seq, &code_block_source, &code_block_entry_name, &kernel_name);

    // Normal kernels infer device parameters from free variables of the device
    // body. Source kernels have no meaningful DSL body, so their signature is
    // reconstructed explicitly from the host Function signature.
    auto [old_params, tensors_to_declare] =
        [&]() -> std::tuple<Array<Var>, Array<TensorVar>> {
      if (code_block_source.has_value()) {
        return CollectSourceKernelSignature();
      }

      Array<Var> undefined = UndefinedVars(body);
      // Include symbolic variables referenced by TensorType shapes/layouts of
      // captured TensorVars so decl_tensor in the device kernel has no
      // undefined shape vars.
      std::unordered_set<const VarObj *> seen;
      std::vector<Var> params;
      Array<TensorVar> tensors;
      auto push = [&](const Var &v) {
        if (seen.insert(v.get()).second) {
          params.push_back(v);
        }
      };
      for (const Var &var : undefined) {
        push(var);
        if (auto tv = var.as<TensorVar>()) {
          tensors.push_back(tv.value());
          for (const Var &sym : UndefinedVars(tv.value().ty())) {
            push(sym);
          }
        }
      }
      SortDeviceParams(&params);
      return {Array<Var>(params.begin(), params.end()), tensors};
    }();

    // Preserve host-evaluable runtime checks on the host side before stripping
    // the runtime-check marker from the device body.
    std::vector<RuntimeCheckInfo> host_runtime_checks =
        DeviceRuntimeCheckCollector::Collect(body, old_params);
    body = RuntimeCheckMarkerRemover::Remove(body);

    // Map scalar/pointer params first so TensorType shapes can be rewritten
    // in terms of the fresh device scalar params.
    std::unordered_map<const VarObj *, Var> scalar_remap;
    Map<Var, PrimExpr> scalar_prim_remap;
    for (const Var &old_var : old_params) {
      if (old_var->ty.as<TensorTypeObj>() == nullptr) {
        Var new_var(old_var->name, old_var->ty, old_var->loc);
        scalar_remap.emplace(old_var.get(), new_var);
        if (auto pe = new_var.as<PrimExpr>()) {
          scalar_prim_remap.Set(old_var, pe.value());
        }
      }
    }

    // Build device kernel params (physical pointers for TensorVars, fresh vars
    // for scalars/handles) and host call arguments.
    Array<Var> kernel_params;
    Array<Expr> call_args;
    std::unordered_map<const VarObj *, Var> full_var_remap = scalar_remap;
    std::unordered_map<const VarObj *, Var> tensor_data_params;
    std::unordered_map<const VarObj *, TensorVar> remapped_tensors;
    std::unordered_map<std::string, Var> name_to_device_var;

    for (const Var &old_var : old_params) {
      if (auto tv_opt = old_var.as<TensorVar>()) {
        TensorVar old_tv = tv_opt.value();
        TensorType new_ty = old_tv.ty();
        if (!scalar_prim_remap.empty()) {
          auto f_sub = [&scalar_prim_remap](const Var &v,
                                            TVMFFIDefRegionKind kind)
              -> ffi::Expected<ffi::UnchangedOr<Any>> {
            if (kind != kTVMFFIDefRegionKindNone)
              return ffi::Unchanged();
            if (auto repl = scalar_prim_remap.Get(v)) {
              return Any(*std::move(repl));
            }
            return ffi::Unchanged();
          };
          new_ty = ffi::StructuralMap<ffi::WalkOrder::kPostOrder>(new_ty, f_sub)
                       .as_or_throw<TensorType>();
        }
        TensorVar kernel_tensor(old_tv->name, new_ty, old_tv->loc);
        Var data_param(old_tv->name, new_ty->DataPtrType(), old_tv->loc);
        kernel_params.push_back(data_param);
        call_args.push_back(old_tv.data());
        tensor_data_params.emplace(old_var.get(), data_param);
        remapped_tensors.emplace(old_var.get(), kernel_tensor);
        full_var_remap.emplace(old_var.get(), kernel_tensor);
        name_to_device_var.insert_or_assign(std::string(old_tv->name),
                                            kernel_tensor);
      } else {
        Var new_var = scalar_remap.at(old_var.get());
        kernel_params.push_back(new_var);
        call_args.push_back(old_var);
        name_to_device_var.insert_or_assign(std::string(old_var->name),
                                            new_var);
      }
    }

    // Substitute captured vars in the device body.
    {
      auto remapper = ffi::make_object<DeviceVarRemapper>(full_var_remap);
      body =
          remapper->Mutate(body, InplaceMode::kDisallow).ValueOrUnchanged(body);
    }

    bool can_propagate_errors = [&]() {
      if (auto status_return =
              device_target->GetAttr<bool>("supports_kernel_status_return")) {
        return status_return.value();
      }
      auto kind = device_target->GetTargetDeviceType();
      return kind == kDLCPU || kind == kDLExtDev || kind == kDLHexagon;
    }();
    IntImm success = IntImm::Int32(0);
    Type kernel_ret_type =
        can_propagate_errors ? Type(PrimType::Int(32)) : Type(VoidType());

    // Build device body:
    //   1. host-side optimizer assumes remapped to device params
    //   2. decl_tensor bindings recovering typed TensorVars from data_params
    //   3. device body statements
    //   4. Return(0) if can_propagate_errors
    Array<Stmt> device_stmts = BuildDeviceHostAssumes(name_to_device_var);
    for (const TensorVar &old_tv : tensors_to_declare) {
      auto data_it = tensor_data_params.find(old_tv.get());
      auto kt_it = remapped_tensors.find(old_tv.get());
      ICHECK(data_it != tensor_data_params.end() &&
             kt_it != remapped_tensors.end())
          << "Undefined tensor " << old_tv->name
          << " was not captured as a kernel parameter";
      const TensorVar &kernel_tensor = kt_it->second;
      device_stmts.push_back(
          Bind(kernel_tensor,
               Call(kernel_tensor.ty(), tirx::decl_tensor_op(),
                    {data_it->second}, std::nullopt, {kernel_tensor.ty()}),
               kernel_tensor->loc));
    }
    FlattenAppendStmt(body, &device_stmts);
    if (can_propagate_errors) {
      device_stmts.push_back(Return(success));
    }
    SeqStmt device_body(std::move(device_stmts));

    // Map original host TensorVars (before FlattenBuffer decl_tensor aliases)
    // to their device kernel parameters and tensors.
    std::unordered_map<const VarObj *, std::vector<Var>> origin_to_data_params;
    std::unordered_map<const VarObj *, std::vector<TensorVar>>
        origin_to_tensors;
    for (const auto &[old_var_ptr, data_param] : tensor_data_params) {
      if (auto it = host_alias_origin_.find(old_var_ptr);
          it != host_alias_origin_.end()) {
        origin_to_data_params[it->second].push_back(data_param);
      }
    }
    for (const auto &[old_var_ptr, kernel_tensor] : remapped_tensors) {
      if (auto it = host_alias_origin_.find(old_var_ptr);
          it != host_alias_origin_.end()) {
        origin_to_tensors[it->second].push_back(kernel_tensor);
      }
    }

    // Remap non_restrict_params to the device kernel parameters.
    Array<Var> remapped_non_restrict_params;
    std::unordered_set<const VarObj *> remapped_non_restrict_seen;
    auto push_non_restrict = [&](const Var &v) {
      if (remapped_non_restrict_seen.insert(v.get()).second) {
        remapped_non_restrict_params.push_back(v);
      }
    };
    for (const Var &old_var : non_restrict_params_) {
      if (auto dp = tensor_data_params.find(old_var.get());
          dp != tensor_data_params.end()) {
        push_non_restrict(dp->second);
      } else if (auto orig = origin_to_data_params.find(old_var.get());
                 orig != origin_to_data_params.end()) {
        for (const Var &dp_var : orig->second) {
          push_non_restrict(dp_var);
        }
      } else if (auto it = full_var_remap.find(old_var.get());
                 it != full_var_remap.end()) {
        push_non_restrict(it->second);
      } else {
        push_non_restrict(old_var);
      }
    }

    tirx::Function device_func(kernel_params, device_body, kernel_ret_type,
                               DictAttrs(), cur_func_->loc);
    Map<String, Any> device_attrs = {
        {tvm::attr::kTarget.name, device_target},
        {tirx::attr::kNoAlias.name, true},
        {tirx::attr::kIsGlobalFunc.name, true},
        {tl::attr::kNonRestrictParams, remapped_non_restrict_params},
    };
    if (cluster_dims_.has_value()) {
      device_attrs.Set("cluster_dims", cluster_dims_.value());
    }
    if (!smem_alignment_map_.empty()) {
      device_attrs.Set(tl::kSmemAlignmentMap, smem_alignment_map_);
    }
    if (!dtype_tags_.empty()) {
      Map<Var, String> remapped_tags;
      for (const auto &[var, tag] : dtype_tags_) {
        if (auto kt = remapped_tensors.find(var.get());
            kt != remapped_tensors.end()) {
          remapped_tags.Set(kt->second, tag);
          if (auto dp = tensor_data_params.find(var.get());
              dp != tensor_data_params.end()) {
            remapped_tags.Set(dp->second, tag);
          }
        } else if (auto orig_kt = origin_to_tensors.find(var.get());
                   orig_kt != origin_to_tensors.end()) {
          for (const TensorVar &kt_var : orig_kt->second) {
            remapped_tags.Set(kt_var, tag);
          }
          if (auto orig_dp = origin_to_data_params.find(var.get());
              orig_dp != origin_to_data_params.end()) {
            for (const Var &dp_var : orig_dp->second) {
              remapped_tags.Set(dp_var, tag);
            }
          }
        } else if (auto it = full_var_remap.find(var.get());
                   it != full_var_remap.end()) {
          remapped_tags.Set(it->second, tag);
        } else {
          remapped_tags.Set(var, tag);
        }
      }
      device_attrs.Set(tl::kDtypeTagsAttr, std::move(remapped_tags));
    }
    if (!local_var_init_.empty()) {
      device_attrs.Set(tl::attr::kLocalVarInit, local_var_init_);
    }
    auto remap_device_var = [&](const Var &v) -> Var {
      if (auto it = full_var_remap.find(v.get()); it != full_var_remap.end()) {
        return it->second;
      }
      return v;
    };
    if (!ascend_buffer_addresses_.empty()) {
      Map<Var, IntImm> remapped_addrs;
      for (const auto &[k, v] : ascend_buffer_addresses_) {
        remapped_addrs.Set(remap_device_var(k), v);
      }
      device_attrs.Set(tl::attr::kAscendBufferAddresses,
                       std::move(remapped_addrs));
    }
    if (has_aiv_storage_map_ || !aiv_storage_map_.empty()) {
      Map<Var, IntImm> remapped_aiv;
      for (const auto &[k, v] : aiv_storage_map_) {
        remapped_aiv.Set(remap_device_var(k), v);
      }
      device_attrs.Set(tl::attr::kAivStorageMap, std::move(remapped_aiv));
    }
    if (has_buffer_alias_map_ || !buffer_alias_map_.empty()) {
      Map<Var, Array<Var>> remapped_aliases;
      for (const auto &[k, arr] : buffer_alias_map_) {
        Array<Var> new_arr;
        new_arr.reserve(arr.size());
        for (const Var &v : arr) {
          new_arr.push_back(remap_device_var(v));
        }
        remapped_aliases.Set(remap_device_var(k), std::move(new_arr));
      }
      device_attrs.Set(tl::attr::kBufferAliasMap, std::move(remapped_aliases));
    }
    if (auto has_tma = cur_func_->attrs->dict.Get(tl::kHasTMA)) {
      device_attrs.Set(tl::kHasTMA, has_tma.value());
    }
    if (auto min_blocks =
            cur_func_->attrs->dict.Get(tl::attr::kMinBlocksPerSM)) {
      device_attrs.Set(tl::attr::kMinBlocksPerSM, min_blocks.value());
    }
    if (auto launch_params =
            cur_func_->attrs->dict.Get(tirx::attr::kKernelLaunchParams.name)) {
      device_attrs.Set(tirx::attr::kKernelLaunchParams.name,
                       launch_params.value());
    }
    std::optional<Any> backend_config;
    if (region != nullptr) {
      backend_config = region->attrs->dict.Get("backend_config");
    }
    if (!backend_config.has_value()) {
      backend_config = cur_func_->attrs->dict.Get("backend_config");
    }
    if (backend_config.has_value()) {
      device_attrs.Set("backend_config", backend_config.value());
    }
    if (auto ns = cur_func_->GetAttr(tvm::attr::kScriptNamespace)) {
      device_attrs.Set(tvm::attr::kScriptNamespace.name, ns.value());
    }
    if (code_block_source.has_value()) {
      device_attrs.Set(tl::attr::kCodeBlockSource, code_block_source.value());
    }
    if (code_block_entry_name.has_value()) {
      device_attrs.Set(tl::attr::kCodeBlockEntryName,
                       code_block_entry_name.value());
    }
    device_func = WithAttrs(std::move(device_func), std::move(device_attrs));

    GlobalVar kernel_symbol_global = var_supply_(kernel_name);
    if (code_block_entry_name.has_value()) {
      kernel_symbol_global = GlobalVar(code_block_entry_name.value());
    }

    (*device_mod_)->Add(kernel_symbol_global, device_func);

    Stmt host_call = [&]() -> Stmt {
      if (can_propagate_errors) {
        PrimVar kernel_error_code("kernel_error_code", success.ty());
        Call kernel_call(success.ty(), kernel_symbol_global, call_args);
        AssertStmt assert_success(
            kernel_error_code == success, StringImm("RuntimeError"),
            {StringImm("Error executing compute kernel")});
        return SeqStmt({Bind(kernel_error_code, kernel_call), assert_success});
      }
      return Evaluate(Call(PrimType::Void(), kernel_symbol_global, call_args));
    }();
    return WrapHostCallWithRuntimeChecks(std::move(host_call),
                                         host_runtime_checks);
  }

  IRModule *device_mod_;
  std::function<GlobalVar(Optional<String>)> var_supply_;
  tirx::Function cur_func_;
  Optional<Target> default_device_target_{std::nullopt};
  bool found_device_region_{false};
  Array<Var> non_restrict_params_;
  Optional<Array<Any>> cluster_dims_{std::nullopt};
  Map<String, Any> smem_alignment_map_;
  Map<Var, String> dtype_tags_;
  Map<Var, PrimExpr> local_var_init_;
  Map<Var, IntImm> ascend_buffer_addresses_;
  Map<Var, IntImm> aiv_storage_map_;
  bool has_aiv_storage_map_{false};
  Map<Var, Array<Var>> buffer_alias_map_;
  bool has_buffer_alias_map_{false};
  std::vector<HostAssumeInfo> host_assumes_;
  std::unordered_map<const VarObj *, const VarObj *> host_alias_origin_;
};

} // namespace

tirx::Function
SplitHostDevice(tirx::Function func, IRModule *device_mod,
                std::function<GlobalVar(Optional<String>)> var_supply) {
  auto splitter = ffi::make_object<HostDeviceSplitter>(
      device_mod, std::move(var_supply), func);

  // Propagate non-restrict parameter list from host func to device kernels.
  if (auto opt = func->GetAttr<Array<Var>>(tl::attr::kNonRestrictParams)) {
    splitter->SetNonRestrictParams(opt.value());
  }
  // Propagate cluster_dims from host func to device kernel.
  if (auto opt = func->attrs->dict.Get("cluster_dims")) {
    if (auto arr = opt.value().try_cast<Array<Any>>()) {
      splitter->SetClusterDims(arr.value());
    }
  }
  // Propagate per-buffer shared-memory alignment requirements onto the device
  // kernel, where MergeSharedMemoryAllocations consumes them.
  if (auto opt = func->GetAttr<Map<String, Any>>(tl::kSmemAlignmentMap)) {
    splitter->SetSmemAlignmentMap(opt.value());
  }
  // Propagate logical dtype tags onto the device kernel.
  if (auto opt = func->GetAttr<Map<Var, String>>(tl::kDtypeTagsAttr)) {
    splitter->SetDtypeTags(opt.value());
  }
  // Propagate local_var_init map onto the device kernel.
  if (auto opt = func->GetAttr<Map<Var, PrimExpr>>(tl::attr::kLocalVarInit)) {
    splitter->SetLocalVarInit(opt.value());
  }
  // Propagate Ascend on-chip buffer contracts onto the device kernel and strip
  // them from the host wrapper once a device split actually occurs.
  if (auto opt =
          func->GetAttr<Map<Var, IntImm>>(tl::attr::kAscendBufferAddresses)) {
    splitter->SetAscendBufferAddresses(opt.value());
  }
  if (auto opt = func->GetAttr<Map<Var, IntImm>>(tl::attr::kAivStorageMap)) {
    splitter->SetAivStorageMap(opt.value());
  }
  if (auto opt =
          func->GetAttr<Map<Var, Array<Var>>>(tl::attr::kBufferAliasMap)) {
    splitter->SetBufferAliasMap(opt.value());
  }

  Optional<Target> default_device_target;
  if (auto opt_target = func->GetAttr(tvm::attr::kTarget)) {
    if (opt_target.value()->GetHost().has_value()) {
      default_device_target = opt_target.value().WithoutHost();
      splitter->SetDefaultDeviceTarget(default_device_target.value());
    }
  }

  bool did_split = false;
  if (default_device_target.has_value() &&
      default_device_target.value()->kind->name == "c") {
    Stmt split_body =
        splitter->ForceSplit(func->body, default_device_target.value());
    func.CopyOnWrite()->body = SeqStmt(std::move(split_body));
    did_split = true;
  } else {
    auto body_result =
        splitter->Mutate(func->body, func.unique() ? InplaceMode::kAllow
                                                   : InplaceMode::kDisallow);
    did_split = splitter->found_device_region();
    if (!body_result.UnchangedOrSameAs(func->body)) {
      func.CopyOnWrite()->body =
          SeqStmt(std::move(body_result).ValueUnchecked());
    } else if (!splitter->found_device_region() &&
               default_device_target.has_value()) {
      if (func->GetAttr(tirx::attr::kIsEntryFunc).value_or(false) &&
          IsNoOpStmt(func->body)) {
        Stmt forced =
            splitter->ForceSplit(func->body, default_device_target.value());
        if (!forced.same_as(func->body)) {
          func.CopyOnWrite()->body = SeqStmt(std::move(forced));
          did_split = true;
        }
      }
    }
  }
  if (did_split && func->attrs.defined()) {
    for (const char *key :
         {tl::attr::kNonRestrictParams, "cluster_dims", tl::kSmemAlignmentMap,
          tl::attr::kAscendBufferAddresses, tl::attr::kAivStorageMap,
          tl::attr::kBufferAliasMap}) {
      if (func->attrs->dict.count(key) > 0) {
        func = tvm::WithoutAttr(std::move(func), key);
      }
    }
  }
  return func;
}

namespace transform {

tvm::transform::Pass SplitHostDevice() {
  auto pass_func = [](IRModule mod, tvm::transform::PassContext ctx) {
    (void)ctx;
    UniqueNameSupply global_names(
        mod->functions.begin(), mod->functions.end(),
        [](const auto &kv) { return kv.first->name_hint; });

    IRModule device_mod = IRModule(Map<GlobalVar, BaseFunc>({}));
    IRModule updates = IRModule(Map<GlobalVar, BaseFunc>({}));

    for (const auto &[gvar, base_func] : mod->functions) {
      if (auto opt = base_func.as<tirx::Function>()) {
        tirx::Function func = opt.value();
        if (func->GetAttr(tvm::attr::kDeclaration).value_or(false))
          continue;

        auto global_symbol = func->GetAttr(tvm::attr::kGlobalSymbol);
        String name_prefix = global_symbol.value_or(gvar->name_hint);
        String kernel_name = name_prefix + "_kernel";
        auto var_supply = [&global_names, &kernel_name](
                              Optional<String> requested_name) -> GlobalVar {
          return GlobalVar(global_names->FreshName(
              requested_name.value_or(kernel_name), false));
        };

        func = ::tvm::tl::SplitHostDevice(std::move(func), &device_mod,
                                          var_supply);
        if (!func.same_as(base_func)) {
          updates->Add(gvar, func);
        }
      }
    }
    mod.CopyOnWrite()->Update(updates);
    mod.CopyOnWrite()->Update(device_mod);
    return tirx::transform::ConvertSSA()(mod);
  };

  return tvm::transform::CreateModulePass(pass_func, 0, "tl.SplitHostDevice");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.SplitHostDevice", SplitHostDevice);
}

} // namespace transform
} // namespace tl
} // namespace tvm
