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
 * \file lower_opaque_block.cc
 * \brief Unwrap TileLang structural region blocks, hoist kernel-level metadata
 *        onto tirx::Function attributes, attach per-allocation annotations onto
 *        tirx.alloc_tensor calls, and eliminate trivial unit loops.
 */

#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/function.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../op/builtin.h"
#include "common/attr.h"
#include "support/check.h"
#include "op/tl_ops.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

constexpr const char* kBufferDimAlignAttr = "buffer_dim_align";
constexpr const char* kStorageAlignAttr = "storage_align";
constexpr const char* kMinBlocksPerSMAttr = "tl.min_blocks_per_sm";

bool IsPragmaKey(const std::string& key) {
  return key.compare(0, 7, "pragma_") == 0;
}

bool IsPreservedCodeBlockAttr(const std::string& key, bool is_code_block) {
  if (IsPragmaKey(key) || tl::attr::IsCodeBlockKey(key) || key == "metal_context" ||
      key == "tl.simtvf_scope" || key == "tl.simdvf_scope" ||
      key == "threadblock_swizzle_pattern") {
    return true;
  }
  if (is_code_block) {
    return key == tl::kBlockNameAttr || key == "vector_count" || key == "tl.vf_source_index" ||
           key == "tl.simdvf_lanes" || key == "tl.vf_latency" || key == "tl.vmi.alloc_kind";
  }
  return false;
}

void MergeBufferAliasMap(Map<Var, Array<Var>>* dst, const Map<Var, Array<Var>>& src) {
  for (const auto& [k, arr] : src) {
    Array<Var> merged = dst->Get(k).value_or(Array<Var>());
    for (const Var& v : arr) {
      bool exists = false;
      for (const Var& cur : merged) {
        if (cur.same_as(v)) {
          exists = true;
          break;
        }
      }
      if (!exists) {
        merged.push_back(v);
      }
    }
    dst->Set(k, std::move(merged));
  }
}

Array<IntImm> ExtractClusterDims(const Any& raw) {
  if (auto arr = raw.try_cast<Array<IntImm>>()) {
    return arr.value();
  }
  if (auto arr = raw.try_cast<Array<Any>>()) {
    Array<IntImm> result;
    result.reserve(arr.value().size());
    for (const Any& elem : arr.value()) {
      if (const auto* imm = elem.as<IntImmObj>()) {
        result.push_back(GetRef<IntImm>(imm));
      } else if (auto v = elem.try_cast<int64_t>()) {
        result.push_back(IntImm::Int32(v.value()));
      } else {
        LOG(FATAL) << "Expected `cluster_dims` entries to be integers, but got "
                   << elem.GetTypeKey();
      }
    }
    return result;
  }
  LOG(FATAL) << "Expected `cluster_dims` to be an Array<IntImm>, but got " << raw.GetTypeKey();
  return {};
}

// Collect direct `Bind(tv, alloc_tensor(...))` TensorVars inside a region body.
Array<TensorVar> CollectDirectAllocTensors(const SeqStmt& body) {
  Array<TensorVar> allocs;
  for (const Stmt& stmt : body->seq) {
    if (const auto* bind = stmt.as<BindObj>()) {
      if (const auto* call = bind->value.as<CallObj>();
          call != nullptr && call->op.same_as(tirx::alloc_tensor_op())) {
        if (auto tv = bind->var.as<TensorVar>()) {
          allocs.push_back(tv.value());
        }
      }
    }
  }
  return allocs;
}

// Pre-pass collector for storage alignment annotations (`buffer_dim_align` /
// `storage_align`) attached to RegionStmt nodes so they can be forwarded onto
// matching `Bind(tv, alloc_tensor(...))` DictAttrs.
using StorageAlignMap =
    std::unordered_map<const VarObj*, std::vector<std::pair<String, Any>>>;

void RecordStorageAlignFromAttr(const String& key, const Any& val,
                                const Array<TensorVar>& local_allocs,
                                StorageAlignMap* out) {
  // Form 1: Map<Var, Any> mapping TensorVar -> alignment payload.
  if (auto map_opt = val.try_cast<Map<Var, Any>>()) {
    for (const auto& [var, align_payload] : map_opt.value()) {
      (*out)[var.get()].emplace_back(key, align_payload);
    }
    return;
  }
  // Form 2: Array of tuples/arrays: [var_or_buffer_idx, axis, factor, offset].
  if (auto arr_opt = val.try_cast<Array<Any>>()) {
    std::unordered_map<const VarObj*, Array<Any>> grouped;
    std::vector<const VarObj*> order;
    for (const Any& entry : arr_opt.value()) {
      auto tuple_opt = entry.try_cast<Array<Any>>();
      if (!tuple_opt.has_value() || tuple_opt.value().size() < 4U) {
        continue;
      }
      Array<Any> tuple = tuple_opt.value();
      const VarObj* target_var = nullptr;
      if (const auto* v = tuple[0].as<VarObj>()) {
        target_var = v;
      } else if (const auto* imm = tuple[0].as<IntImmObj>()) {
        int64_t idx = IntImmVal(imm);
        if (idx >= 0 && static_cast<size_t>(idx) < local_allocs.size()) {
          target_var = local_allocs[static_cast<size_t>(idx)].get();
        }
      } else if (auto idx_opt = tuple[0].try_cast<int64_t>()) {
        int64_t idx = *idx_opt;
        if (idx >= 0 && static_cast<size_t>(idx) < local_allocs.size()) {
          target_var = local_allocs[static_cast<size_t>(idx)].get();
        }
      }
      if (target_var == nullptr) {
        continue;
      }
      // Normalize buffer selector slot to -1 on the per-allocation annotation,
      // matching legacy LowerOpaqueBlock convention.
      tuple.Set(0, IntImm::Int32(-1));
      if (!grouped.count(target_var)) {
        order.push_back(target_var);
      }
      grouped[target_var].push_back(tuple);
    }
    for (const VarObj* v : order) {
      (*out)[v].emplace_back(key, grouped[v]);
    }
  }
}

StorageAlignMap CollectStorageAlignAnnotations(const SeqStmt& body) {
  StorageAlignMap result;
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      body, [&](const RegionStmtObj* op) -> ffi::Expected<ffi::WalkResult> {
        if (op->attrs.defined()) {
          Array<TensorVar> local_allocs;
          bool collected_allocs = false;
          auto get_local_allocs = [&]() -> const Array<TensorVar>& {
            if (!collected_allocs) {
              local_allocs = CollectDirectAllocTensors(op->body);
              collected_allocs = true;
            }
            return local_allocs;
          };
          if (auto val = op->attrs->dict.Get(kBufferDimAlignAttr)) {
            RecordStorageAlignFromAttr(kBufferDimAlignAttr, val.value(), get_local_allocs(),
                                       &result);
          }
          if (auto val = op->attrs->dict.Get(kStorageAlignAttr)) {
            RecordStorageAlignFromAttr(kStorageAlignAttr, val.value(), get_local_allocs(),
                                       &result);
          }
        }
        return ffi::WalkResult::Advance();
      });
  return result;
}

/*!
 * \brief Lower TileLang opaque region blocks and unit loops.
 */
class OpaqueBlockLower : public StmtExprMutator {
 public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static tirx::Function Rewrite(tirx::Function f) {
    auto lower = make_object<OpaqueBlockLower>();
    if (auto existing = f->GetAttr<Map<Var, PrimExpr>>(tl::attr::kLocalVarInit)) {
      lower->local_var_init_map_ = existing.value();
    }
    if (auto existing_tags = f->GetAttr<Map<Var, String>>(tl::kDtypeTagsAttr)) {
      lower->dtype_tags_ = existing_tags.value();
    }
    if (f->attrs.defined()) {
      if (auto existing_cluster = f->attrs->dict.Get("cluster_dims")) {
        lower->cluster_dims_ = ExtractClusterDims(existing_cluster.value());
      }
      if (auto existing_min_blocks = f->attrs->dict.Get(kMinBlocksPerSMAttr)) {
        lower->min_blocks_per_sm_ = existing_min_blocks.value();
      }
      if (auto existing_non_restrict = f->GetAttr<Array<Var>>(tl::attr::kNonRestrictParams)) {
        for (const Var& v : existing_non_restrict.value()) {
          if (lower->non_restrict_seen_.insert(v.get()).second) {
            lower->non_restrict_params_.push_back(v);
          }
        }
      }
      if (auto existing_addrs = f->GetAttr<Map<Var, IntImm>>(tl::attr::kAscendBufferAddresses)) {
        lower->ascend_buffer_addresses_ = existing_addrs.value();
      }
      if (auto existing_aiv = f->GetAttr<Map<Var, IntImm>>(tl::attr::kAivStorageMap)) {
        lower->aiv_storage_map_ = existing_aiv.value();
        lower->has_aiv_storage_map_ = true;
      }
      if (auto existing_aliases = f->GetAttr<Map<Var, Array<Var>>>(tl::attr::kBufferAliasMap)) {
        lower->buffer_alias_map_ = existing_aliases.value();
        lower->has_buffer_alias_map_ = true;
      }
      if (auto existing_versions = f->GetAttr<Map<Var, int>>(tl::attr::kBufferVersion)) {
        lower->buffer_version_map_ = existing_versions.value();
      }
    }

    lower->storage_align_ = CollectStorageAlignAnnotations(f->body);

    auto body_res = lower->Mutate(f->body, InplaceMode::kDisallow);
    if (!body_res.UnchangedOrSameAs(f->body)) {
      f.CopyOnWrite()->body = std::move(body_res).ValueUnchecked();
    }

    if (!lower->local_var_init_map_.empty()) {
      f = WithAttr(std::move(f), tl::attr::kLocalVarInit, lower->local_var_init_map_);
    }
    if (lower->cluster_dims_.has_value()) {
      f = WithAttr(std::move(f), "cluster_dims", lower->cluster_dims_.value());
    }
    if (!lower->dtype_tags_.empty()) {
      f = WithAttr(std::move(f), tl::kDtypeTagsAttr, lower->dtype_tags_);
    }
    if (lower->min_blocks_per_sm_.has_value()) {
      f = WithAttr(std::move(f), kMinBlocksPerSMAttr, lower->min_blocks_per_sm_.value());
    }
    if (!lower->non_restrict_params_.empty()) {
      f = WithAttr(std::move(f), tl::attr::kNonRestrictParams, lower->non_restrict_params_);
    }
    if (!lower->ascend_buffer_addresses_.empty()) {
      f = WithAttr(std::move(f), tl::attr::kAscendBufferAddresses, lower->ascend_buffer_addresses_);
    }
    if (lower->has_aiv_storage_map_ || !lower->aiv_storage_map_.empty()) {
      f = WithAttr(std::move(f), tl::attr::kAivStorageMap, lower->aiv_storage_map_);
    }
    if (lower->has_buffer_alias_map_ || !lower->buffer_alias_map_.empty()) {
      f = WithAttr(std::move(f), tl::attr::kBufferAliasMap, lower->buffer_alias_map_);
    }
    if (!lower->buffer_version_map_.empty()) {
      f = WithAttr(std::move(f), tl::attr::kBufferVersion, lower->buffer_version_map_);
    }
    return f;
  }

 private:
  UnchangedOr<Stmt> Mutate_(const RegionStmtObj* op, InplaceMode mode) final {
    const bool is_kernel_root = op->op.same_as(tl::region_op::kernel_root());
    const bool is_code_block = op->op.same_as(tl::region_op::code_block());
    if (!is_kernel_root && !is_code_block) {
      // Preserve tl.lexical_alloc_scope, tirx.launch_thread, tl.grid_launch,
      // tl.volatile_scope, tl.kernel_name, etc., while mutating their children.
      return StmtExprMutator::Mutate_(op, mode);
    }

    // Extract region-level metadata before recursing into `op->body` so
    // `local_var_init_map_` is populated before visiting inner `alloc_tensor`
    // Bind statements.
    bool has_lexical_alloc_scope = false;
    bool is_stmt_group = false;
    Optional<Any> kernel_name_val;
    Map<String, Any> preserved_code_block_attrs;
    Array<TensorVar> local_allocs;
    bool collected_local_allocs = false;
    auto get_local_allocs = [&]() -> const Array<TensorVar>& {
      if (!collected_local_allocs) {
        local_allocs = CollectDirectAllocTensors(op->body);
        collected_local_allocs = true;
      }
      return local_allocs;
    };

    if (op->attrs.defined()) {
      for (const auto& [key, val] : op->attrs->dict) {
        std::string key_str(key);
        if (key_str == "stmt_group") {
          is_stmt_group = true;
        } else if (key_str == tl::attr::kLexicalAllocScope) {
          has_lexical_alloc_scope = true;
        } else if (key_str == tl::attr::kLocalVarInit) {
          if (auto local_init_map = val.try_cast<Map<Var, PrimExpr>>()) {
            for (const auto& pair : local_init_map.value()) {
              local_var_init_map_.Set(pair.first, pair.second);
            }
          } else if (auto init_expr = val.try_cast<PrimExpr>()) {
            Optional<TensorVar> target = ResolveLocalVarTensor(get_local_allocs());
            if (!target.has_value()) {
              LOG(WARNING) << "Failed to resolve tensor for `" << tl::attr::kLocalVarInit
                           << "` annotation";
            } else {
              local_var_init_map_.Set(target.value(), init_expr.value());
            }
          } else {
            LOG(FATAL) << "Expected `" << tl::attr::kLocalVarInit
                       << "` to be a PrimExpr or Map<Var, PrimExpr>, but got "
                       << val.GetTypeKey();
          }
        } else if (key_str == "cluster_dims") {
          cluster_dims_ = ExtractClusterDims(val);
        } else if (key_str == tl::kDtypeTagsAttr) {
          if (auto tag_map = val.try_cast<Map<Var, String>>()) {
            for (const auto& pair : tag_map.value()) {
              dtype_tags_.Set(pair.first, pair.second);
            }
          } else {
            LOG(FATAL) << "Expected `" << tl::kDtypeTagsAttr
                       << "` to be a Map<Var, String>, but got " << val.GetTypeKey();
          }
        } else if (key_str == kMinBlocksPerSMAttr) {
          min_blocks_per_sm_ = val;
        } else if (key_str == tl::attr::kNonRestrictParams) {
          if (auto arr = val.try_cast<Array<Var>>()) {
            for (const Var& v : arr.value()) {
              if (non_restrict_seen_.insert(v.get()).second) {
                non_restrict_params_.push_back(v);
              }
            }
          }
        } else if (key_str == tl::attr::kKernelName) {
          kernel_name_val = val;
        } else if (key_str == tl::attr::kAscendBufferAddresses) {
          if (auto addr_map = val.try_cast<Map<Var, IntImm>>()) {
            for (const auto& pair : addr_map.value()) {
              ascend_buffer_addresses_.Set(pair.first, pair.second);
            }
          }
        } else if (key_str == tl::attr::kAivStorageMap) {
          if (auto aiv_map = val.try_cast<Map<Var, IntImm>>()) {
            has_aiv_storage_map_ = true;
            for (const auto& pair : aiv_map.value()) {
              aiv_storage_map_.Set(pair.first, pair.second);
            }
          }
        } else if (key_str == tl::attr::kBufferAliasMap) {
          if (auto alias_map = val.try_cast<Map<Var, Array<Var>>>()) {
            has_buffer_alias_map_ = true;
            MergeBufferAliasMap(&buffer_alias_map_, alias_map.value());
          }
        } else if (key_str == tl::attr::kBufferVersion) {
          if (auto version_map = val.try_cast<Map<Var, int>>()) {
            for (const auto& pair : version_map.value()) {
              buffer_version_map_.Set(pair.first, pair.second);
            }
          }
        } else if (key_str == kBufferDimAlignAttr || key_str == kStorageAlignAttr) {
          // Handled via `storage_align_` onto matching alloc_tensor Bind nodes.
        } else if (IsPreservedCodeBlockAttr(key_str, is_code_block)) {
          preserved_code_block_attrs.Set(key, val);
        }
      }
    }

    SeqStmt body = Mutate(op->body, mode).ValueOrUnchanged(op->body);
    if (is_code_block && is_stmt_group) {
      return Stmt(std::move(body));
    }

    Stmt result = std::move(body);
    if (has_lexical_alloc_scope) {
      result = RegionStmt(tl::region_op::lexical_alloc_scope(), {}, {},
                          DictAttrs({{tl::attr::kLexicalAllocScope, IntImm::Int32(1)}}),
                          SeqStmt(std::move(result)), {}, op->loc);
    }
    if (kernel_name_val.has_value()) {
      result = RegionStmt(tl::region_op::kernel_name(), {}, {},
                          DictAttrs({{tl::attr::kKernelName, kernel_name_val.value()}}),
                          SeqStmt(std::move(result)), {}, op->loc);
    }
    // Preserve code_block wrappers only when they carry codegen/split-host-device
    // load-bearing attributes (e.g. pragma_import_c, code_block_source,
    // code_block_entry_name, metal_context, Ascend VF args).
    if (!preserved_code_block_attrs.empty() || (is_code_block && !op->args.empty())) {
      Array<Expr> new_args;
      new_args.reserve(op->args.size());
      for (const Expr& arg : op->args) {
        new_args.push_back(Mutate(arg, InplaceMode::kDisallow).ValueOrUnchanged(arg));
      }
      result = RegionStmt(tl::region_op::code_block(), std::move(new_args), op->body_params,
                          DictAttrs(std::move(preserved_code_block_attrs)),
                          SeqStmt(std::move(result)), op->result_vars, op->loc);
    }
    return result;
  }

  UnchangedOr<Stmt> Mutate_(const BindObj* op, InplaceMode mode) final {
    if (const auto* call = op->value.as<CallObj>();
        call != nullptr && call->op.same_as(tirx::alloc_tensor_op())) {
      Map<String, Any> annos =
          (call->attrs.has_value() && call->attrs.value().as<DictAttrsObj>() != nullptr)
              ? call->attrs.value().as<DictAttrsObj>()->dict
              : Map<String, Any>();
      bool attrs_changed = false;

      if (auto it = storage_align_.find(op->var.get()); it != storage_align_.end()) {
        for (const auto& [align_key, align_val] : it->second) {
          annos.Set(align_key, align_val);
          attrs_changed = true;
        }
      }
      if (auto init_opt = local_var_init_map_.Get(op->var)) {
        PrimExpr init =
            Mutate(init_opt.value(), InplaceMode::kDisallow).ValueOrUnchanged(init_opt.value());
        annos.Set(tl::attr::kLocalVarInit, std::move(init));
        attrs_changed = true;
      }

      auto base_res = StmtExprMutator::Mutate_(op, mode);
      if (!attrs_changed) {
        return base_res;
      }
      Stmt base_stmt = std::move(base_res).ValueOrUnchanged(GetRef<Stmt>(op));
      const auto* new_bind = base_stmt.as<BindObj>();
      ICHECK(new_bind != nullptr);
      const auto* new_call = new_bind->value.as<CallObj>();
      ICHECK(new_call != nullptr);
      Call updated_call(new_call->ty, new_call->op, new_call->args,
                        DictAttrs(std::move(annos)), new_call->ty_args, new_call->loc);
      return Bind(new_bind->var, std::move(updated_call), new_bind->loc);
    }
    return StmtExprMutator::Mutate_(op, mode);
  }

  UnchangedOr<Stmt> Mutate_(const ForObj* op, InplaceMode mode) final {
    PrimExpr begin = Mutate(op->begin, InplaceMode::kDisallow).ValueOrUnchanged(op->begin);
    PrimExpr end = Mutate(op->end, InplaceMode::kDisallow).ValueOrUnchanged(op->end);
    PrimExpr step = Mutate(op->step, InplaceMode::kDisallow).ValueOrUnchanged(op->step);
    PrimExpr extent = Range::GetExtentFromBeginEnd(begin, end);

    bool is_unit_loop = op->HasTrivialStep() &&
                        (prim::IsOne(extent) || IsConstInt(extent, 1)) &&
                        IsEffectivelyEmptyAnnotation(op->annotations) &&
                        !ContainsLoopBreak(op->body);
    if (is_unit_loop) {
      unit_loop_vars_.insert_or_assign(op->var.get(), begin);
      SeqStmt body = Mutate(op->body, mode).ValueOrUnchanged(op->body);
      unit_loop_vars_.erase(op->var.get());
      return Stmt(std::move(body));
    }

    SeqStmt body = Mutate(op->body, mode).ValueOrUnchanged(op->body);
    if (begin.same_as(op->begin) && end.same_as(op->end) && step.same_as(op->step) &&
        body.same_as(op->body)) {
      return Unchanged();
    }
    return For(op->var, std::move(begin), std::move(end), std::move(step), op->kind,
               std::move(body), op->annotations, op->loc);
  }

  // Treat annotations as empty if they are truly empty or contain only
  // the unroll hint `pragma_unroll_explicit` / `tirx.unroll_explicit`.
  static bool IsEffectivelyEmptyAnnotation(const Map<String, Any>& annotations) {
    if (annotations.empty()) {
      return true;
    }
    if (annotations.size() == 1U) {
      if (annotations.count("pragma_unroll_explicit") ||
          annotations.count(tirx::attr::kUnrollExplicit.name)) {
        return true;
      }
    }
    return false;
  }

  // Whether `stmt` contains a `tl.loop_break` call or native `Break`. Used to
  // prevent unit-loop flattening from orphaning a `break;`.
  static bool ContainsLoopBreak(const SeqStmt& stmt) {
    bool found = false;
    ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
        stmt,
        [&](const CallObj* call) -> ffi::Expected<ffi::WalkResult> {
          if (call->op.same_as(tl::loop_break())) {
            found = true;
            return ffi::WalkResult::Interrupt();
          }
          return ffi::WalkResult::Advance();
        },
        [&](const BreakObj*) -> ffi::Expected<ffi::WalkResult> {
          found = true;
          return ffi::WalkResult::Interrupt();
        });
    return found;
  }

  UnchangedOr<Expr> Mutate_(const VarObj* op, InplaceMode mode) final {
    if (def_region_kind() == kTVMFFIDefRegionKindNone) {
      auto it = unit_loop_vars_.find(op);
      if (it != unit_loop_vars_.end()) {
        PrimExpr expr = it->second;
        if (auto var_ty = op->ty.as<PrimType>()) {
          if (expr.ty() != var_ty.value()) {
            expr = prim::cast(expr, var_ty.value());
          }
        }
        return Expr(std::move(expr));
      }
    }
    return StmtExprMutator::Mutate_(op, mode);
  }

  static Optional<TensorVar> ResolveLocalVarTensor(const Array<TensorVar>& allocs) {
    for (const TensorVar& tv : allocs) {
      std::string scope(tv.scope().name());
      if (scope.find("local.var") != std::string::npos) {
        return tv;
      }
    }
    if (!allocs.empty()) {
      return allocs.back();
    }
    return std::nullopt;
  }

  /*! \brief Record the loop_var and loop start value of unit loops. */
  std::unordered_map<const VarObj*, PrimExpr> unit_loop_vars_;

  /*! \brief Map from TensorVar to its storage alignment annotations. */
  StorageAlignMap storage_align_;

  /*! \brief Local var initializers collected from region annotations. */
  Map<Var, PrimExpr> local_var_init_map_;

  /*! \brief Scheme A dtype tags collected from region annotations. */
  Map<Var, String> dtype_tags_;

  /*! \brief Cluster dims collected from kernel_root annotations. */
  Optional<Array<IntImm>> cluster_dims_{std::nullopt};

  /*! \brief Minimum blocks per SM hint collected from kernel_root annotations. */
  Optional<Any> min_blocks_per_sm_{std::nullopt};

  /*! \brief Non-restrict tensor parameters collected from region annotations. */
  Array<Var> non_restrict_params_;
  std::unordered_set<const VarObj*> non_restrict_seen_;

  /*! \brief Ascend buffer contracts hoisted onto Function attrs. */
  Map<Var, IntImm> ascend_buffer_addresses_;
  Map<Var, IntImm> aiv_storage_map_;
  bool has_aiv_storage_map_{false};
  Map<Var, Array<Var>> buffer_alias_map_;
  bool has_buffer_alias_map_{false};
  Map<Var, int> buffer_version_map_;
};

class LexicalAllocScopeUnwrapper : public StmtExprMutator {
 public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static tirx::Function Rewrite(tirx::Function f) {
    auto unwrapper = make_object<LexicalAllocScopeUnwrapper>();
    auto body_res = unwrapper->Mutate(f->body, InplaceMode::kDisallow);
    if (!body_res.UnchangedOrSameAs(f->body)) {
      f.CopyOnWrite()->body = std::move(body_res).ValueUnchecked();
    }
    return f;
  }

 private:
  UnchangedOr<Stmt> Mutate_(const RegionStmtObj* op, InplaceMode mode) final {
    if (op->op.same_as(tl::region_op::lexical_alloc_scope())) {
      SeqStmt body = Mutate(op->body, mode).ValueOrUnchanged(op->body);
      return Stmt(std::move(body));
    }
    return StmtExprMutator::Mutate_(op, mode);
  }
};

}  // namespace

tirx::Function TLLowerOpaqueBlock(tirx::Function f) {
  return OpaqueBlockLower::Rewrite(std::move(f));
}

tvm::transform::Pass LowerOpaqueBlock() {
  using namespace tirx::transform;
  auto pass_func = [](tirx::Function f, IRModule m, PassContext ctx) {
    (void)m;
    (void)ctx;
    return TLLowerOpaqueBlock(std::move(f));
  };
  return CreateFunctionPass(pass_func, 0, "tl.LowerOpaqueBlock");
}

tvm::transform::Pass UnwrapLexicalAllocScope() {
  using namespace tirx::transform;
  auto pass_func = [](tirx::Function f, IRModule m, PassContext ctx) {
    (void)m;
    (void)ctx;
    return LexicalAllocScopeUnwrapper::Rewrite(std::move(f));
  };
  return CreateFunctionPass(pass_func, 0, "tl.UnwrapLexicalAllocScope");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef()
      .def("tl.transform.LowerOpaqueBlock", LowerOpaqueBlock)
      .def("tl.transform.UnwrapLexicalAllocScope", UnwrapLexicalAllocScope);
}

}  // namespace tl
}  // namespace tvm
