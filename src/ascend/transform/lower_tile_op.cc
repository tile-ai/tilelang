/*!
 * \file tl/ascend/transform/lower_tile_op.cc
 * \brief Ascend fork of LowerTileOp (VF region scopes, buffer-version remap).
 */

#include <tvm/ffi/cast.h>
#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/sym/analyzer.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "ascend/layout/ascend_layouts.h"
#include "ascend/op/copy.h"
#include "ascend/op/utils.h"
#include "ascend/transform/buffer_addresses.h"
#include "ascend/transform/buffer_alias.h"
#include "ascend/transform/buffer_version.h"
#include "ascend/transform/vf_regions.h"
#include "cuda/op/builtin.h"
#include "layout/layout.h"
#include "layout/utils.h"
#include "op/gemm.h"
#include "op/gemm_blockscaled.h"
#include "op/gemm_sp.h"
#include "op/operator.h"
#include "op/reducer.h"
#include "op/tl_ops.h"
#include "op/utils.h"
#include "span_utils.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "transform/common/access_ptr_utils.h"
#include "transform/common/assume.h"
#include "transform/common/attr.h"
#include "transform/common/mbarrier.h"
#include "transform/common/pipeline_utils.h"
#include "transform/common/stmt_attr_utils.h"
#include "transform/loop_partition.h"

namespace tvm {
namespace tl {
namespace ascend {

using namespace tirx;
using namespace ffi;

namespace {

bool CanProveShapeEqual(const Array<PrimExpr> &lhs, const Array<PrimExpr> &rhs,
                        AnalyzerContext *analyzer) {
  if (lhs.size() != rhs.size()) {
    return false;
  }
  for (size_t i = 0; i < lhs.size(); ++i) {
    if (!analyzer->CanProveEqual(lhs[i], rhs[i])) {
      return false;
    }
  }
  return true;
}

std::optional<int> TryExtractClusterSize(const Any &raw) {
  if (auto arr = raw.try_cast<Array<Any>>()) {
    int sz = 1;
    for (const Any &elem : arr.value()) {
      if (const auto *imm = elem.as<IntImmObj>()) {
        sz *= static_cast<int>(IntImmVal(imm));
      } else if (auto v = elem.try_cast<int64_t>()) {
        sz *= static_cast<int>(v.value());
      } else {
        return std::nullopt;
      }
    }
    return sz;
  }
  return std::nullopt;
}

template <typename TVal>
Map<Var, TVal> RemapVarKeyedMap(const Map<Var, TVal> &src,
                                const Map<TensorVar, TensorVar> &buffer_remap) {
  if (src.empty() || buffer_remap.empty()) {
    return src;
  }
  Map<Var, TVal> result;
  for (const auto &[var, val] : src) {
    const Var &var_ref = var;
    if (auto tv = var_ref.as<TensorVar>()) {
      if (auto it = buffer_remap.find(tv.value()); it != buffer_remap.end()) {
        result.Set((*it).second, val);
        continue;
      }
    }
    result.Set(var, val);
  }
  return result;
}

// Memory views keep their storage identity, including an unannotated owner.
// Only Fragment lowering changes the pointer's storage scope.
TensorVar makeBufferWithLayout(const TensorVar &buffer, const Layout &layout,
                               Map<Var, TensorVar> &var_remap) {
  runtime::MemoryScope new_scope = IsFragmentBuffer(buffer)
                                       ? runtime::MemoryScope::Get("local")
                                       : buffer.scope();
  Array<PrimExpr> layout_shape = layout->OutputShape();
  Array<PrimExpr> output_shape = layout_shape;
  if (IsSharedBuffer(buffer)) {
    int64_t buffer_extent = 1;
    for (const PrimExpr &shape : buffer.shape()) {
      auto extent = AsConstInt(shape);
      if (!extent.has_value()) {
        TVM_FFI_THROW(ValueError)
            << "Shared buffer `" << buffer->name << "` has symbolic extent "
            << shape << ", but a layout on a shared buffer requires "
            << "compile-time constant tile extents. Allocate the tile with "
            << "static extents, or drop the layout on it.";
      }
      buffer_extent *= *extent;
    }
    int64_t layout_extent = 1;
    for (const PrimExpr &shape : layout_shape) {
      auto extent = AsConstInt(shape);
      if (!extent.has_value()) {
        TVM_FFI_THROW(ValueError)
            << "Layout for shared buffer `" << buffer->name
            << "` has symbolic output extent " << shape
            << ", but shared layouts require compile-time constant extents.";
      }
      layout_extent *= *extent;
    }
    int64_t replicate_extent = buffer_extent / layout_extent;
    if (replicate_extent > 1) {
      output_shape.insert(
          output_shape.begin(),
          MakeConst(buffer.ty()->DefaultIndexType(), replicate_extent));
    }
  }

  TensorType old_ty = buffer.ty();
  TensorType new_ty(std::move(output_shape), old_ty->dtype,
                    std::move(new_scope), old_ty->data_alignment, std::nullopt,
                    old_ty->loc);

  if (auto it = var_remap.find(buffer); it != var_remap.end()) {
    return (*it).second;
  }
  TensorVar new_buf(buffer->name, std::move(new_ty), buffer->loc);
  var_remap.Set(buffer, new_buf);
  return new_buf;
}

class LayoutRemapRewriter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit LayoutRemapRewriter(LayoutMap layout_remap)
      : layout_remap_(std::move(layout_remap)) {}

  static SeqStmt Substitute(const SeqStmt &stmt, LayoutMap layout_remap) {
    auto substituter =
        ffi::make_object<LayoutRemapRewriter>(std::move(layout_remap));
    return substituter->Mutate(stmt, InplaceMode::kDisallow)
        .ValueOrUnchanged(stmt);
  }

private:
  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                            InplaceMode inplace_mode) final {
    RegionStmt region = StmtExprMutator::Mutate_(op, inplace_mode)
                            .ValueOrUnchanged(GetRef<Stmt>(op))
                            .as_or_throw<RegionStmt>();
    if (IsKernelRootRegion(region.get()) && region->attrs.defined() &&
        region->attrs->dict.count(attr::kLayoutMap)) {
      DictAttrs new_attrs = region->attrs;
      new_attrs.CopyOnWrite()->dict.Set(attr::kLayoutMap, layout_remap_);
      return RegionStmt(region->op, region->args, region->body_params,
                        std::move(new_attrs), region->body, region->result_vars,
                        region->loc);
    }
    return region.get() == op ? UnchangedOr<Stmt>(Unchanged())
                              : UnchangedOr<Stmt>(std::move(region));
  }

  LayoutMap layout_remap_;
};

/*!
 * \brief Rewrite buffer-keyed region annotations (safe_value_map,
 *        tl.dtype_tags) after buffer remapping.
 */
class RemapBufferRewriter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  explicit RemapBufferRewriter(Map<TensorVar, TensorVar> buffer_remap)
      : remap_(std::move(buffer_remap)) {}

  static SeqStmt Substitute(const SeqStmt &stmt,
                            const Map<TensorVar, TensorVar> &buffer_remap) {
    if (buffer_remap.empty()) {
      return stmt;
    }
    auto substituter = ffi::make_object<RemapBufferRewriter>(buffer_remap);
    return substituter->Mutate(stmt, InplaceMode::kDisallow)
        .ValueOrUnchanged(stmt);
  }

private:
  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                            InplaceMode inplace_mode) final {
    RegionStmt region = StmtExprMutator::Mutate_(op, inplace_mode)
                            .ValueOrUnchanged(GetRef<Stmt>(op))
                            .as_or_throw<RegionStmt>();
    if (!region->attrs.defined()) {
      return region.get() == op ? UnchangedOr<Stmt>(Unchanged())
                                : UnchangedOr<Stmt>(std::move(region));
    }

    DictAttrs new_attrs = region->attrs;
    bool attrs_updated = false;
    if (auto safe_opt = new_attrs->dict.Get(attr::kSafeValueMap)) {
      auto old_map = safe_opt.value().as_or_throw<Map<Var, PrimExpr>>();
      Map<Var, PrimExpr> new_map = RemapVarKeyedMap(old_map, remap_);
      new_attrs.CopyOnWrite()->dict.Set(attr::kSafeValueMap,
                                        std::move(new_map));
      attrs_updated = true;
    }
    if (auto tags_opt = new_attrs->dict.Get(kDtypeTagsAttr)) {
      auto old_tags = tags_opt.value().as_or_throw<Map<Var, String>>();
      Map<Var, String> new_tags = RemapVarKeyedMap(old_tags, remap_);
      new_attrs.CopyOnWrite()->dict.Set(kDtypeTagsAttr, std::move(new_tags));
      attrs_updated = true;
    }
    if (attrs_updated) {
      return RegionStmt(region->op, region->args, region->body_params,
                        std::move(new_attrs), region->body, region->result_vars,
                        region->loc);
    }
    return region.get() == op ? UnchangedOr<Stmt>(Unchanged())
                              : UnchangedOr<Stmt>(std::move(region));
  }

  Map<TensorVar, TensorVar> remap_;
};

class RootBlockInjector : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  RootBlockInjector(TensorVar barrier_buf, Array<PrimExpr> arrive_counts)
      : barrier_buf_(std::move(barrier_buf)),
        arrive_counts_(std::move(arrive_counts)) {}

  bool injected{false};

private:
  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                            InplaceMode inplace_mode) final {
    if (injected || !IsKernelRootRegion(op) || IsHostMainBlock(op)) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }
    injected = true;
    Array<Stmt> new_seq;
    new_seq.reserve(op->body->seq.size() + 1);
    new_seq.push_back(MakeAllocTensorStmt(barrier_buf_));
    for (const Stmt &s : op->body->seq) {
      new_seq.push_back(s);
    }

    DictAttrs new_attrs = op->attrs.defined() ? op->attrs : DictAttrs();
    Map<Var, Array<PrimExpr>> barrier_init_map;
    if (auto existing = new_attrs->dict.Get("barrier_init")) {
      barrier_init_map =
          existing.value().as_or_throw<Map<Var, Array<PrimExpr>>>();
    }
    barrier_init_map.Set(barrier_buf_, arrive_counts_);
    new_attrs.CopyOnWrite()->dict.Set("barrier_init",
                                      std::move(barrier_init_map));

    return RegionStmt(op->op, op->args, op->body_params, std::move(new_attrs),
                      SeqStmt(std::move(new_seq), op->body->loc),
                      op->result_vars, op->loc);
  }

  TensorVar barrier_buf_;
  Array<PrimExpr> arrive_counts_;
};

tirx::Function RemapFunctionAttrs(
    tirx::Function f, const Map<TensorVar, TensorVar> &buffer_remap,
    const std::unordered_set<const VarObj *> &func_param_tensors) {
  if (buffer_remap.empty() || !f->attrs.defined()) {
    return f;
  }
  Map<Var, Var> storage_remap;
  for (const auto &[old_tv, new_tv] : buffer_remap) {
    storage_remap.Set(old_tv, new_tv);
  }

  Map<String, Any> dict = f->attrs->dict;
  bool attrs_updated = false;

  if (auto tags_opt = dict.Get(kDtypeTagsAttr)) {
    auto tags = tags_opt.value().try_cast<Map<Var, String>>();
    ICHECK(tags.has_value()) << "'" << kDtypeTagsAttr
                             << "' Function attr must be a Map<Var, String>";
    Map<Var, String> new_tags;
    bool map_changed = false;
    for (const auto &[k, tag] : tags.value()) {
      if (func_param_tensors.count(k.get()) > 0) {
        new_tags.Set(k, tag);
        if (auto repl = storage_remap.Get(k)) {
          new_tags.Set(repl.value(), tag);
          if (!tags.value().Get(repl.value()).has_value()) {
            map_changed = true;
          }
        }
      } else {
        Var nk = storage_remap.Get(k).value_or(k);
        if (!nk.same_as(k)) {
          map_changed = true;
        }
        new_tags.Set(nk, tag);
      }
    }
    if (map_changed) {
      dict.Set(kDtypeTagsAttr, std::move(new_tags));
      attrs_updated = true;
    }
  }

  if (auto ver_opt = dict.Get(tl::attr::kBufferVersion)) {
    auto versions = ver_opt.value().try_cast<BufferVersionMap>();
    ICHECK(versions.has_value())
        << "'" << tl::attr::kBufferVersion
        << "' Function attr must be a buffer version map";
    BufferVersionMap remapped_versions;
    bool map_changed = false;
    for (const auto &[data, version] : versions.value()) {
      Var remapped_data = storage_remap.Get(data).value_or(data);
      if (!remapped_data.same_as(data)) {
        map_changed = true;
      }
      auto existing = remapped_versions.find(remapped_data);
      ICHECK(existing == remapped_versions.end() ||
             (*existing).second == version)
          << "Conflicting buffer version counts after storage remapping for "
          << remapped_data;
      remapped_versions.Set(std::move(remapped_data), version);
    }
    if (map_changed) {
      dict.Set(tl::attr::kBufferVersion, std::move(remapped_versions));
      attrs_updated = true;
    }
  }

  if (auto aiv_opt = dict.Get(kAivStorageMap)) {
    auto aiv_map = aiv_opt.value().try_cast<AivStorageMap>();
    ICHECK(aiv_map.has_value()) << "'" << kAivStorageMap
                                << "' Function attr must be an AIV storage map";
    AivStorageMap remapped;
    bool map_changed = false;
    for (const auto &[storage, sid] : aiv_map.value()) {
      Var data = storage_remap.Get(storage).value_or(storage);
      if (!data.same_as(storage)) {
        map_changed = true;
      }
      if (auto existing = remapped.Get(data)) {
        ICHECK_EQ(IntImmVal(existing.value()), IntImmVal(sid));
      }
      remapped.Set(std::move(data), sid);
    }
    if (map_changed) {
      dict.Set(kAivStorageMap, std::move(remapped));
      attrs_updated = true;
    }
  }

  if (auto alias_opt = dict.Get(kBufferAliasMap)) {
    auto aliases = alias_opt.value().try_cast<BufferAliasMap>();
    ICHECK(aliases.has_value()) << "'" << kBufferAliasMap
                                << "' Function attr must be a buffer alias map";
    bool any_remapped = false;
    for (const auto &[k, arr] : aliases.value()) {
      if (storage_remap.Get(k).has_value()) {
        any_remapped = true;
        break;
      }
      for (const Var &e : arr) {
        if (storage_remap.Get(e).has_value()) {
          any_remapped = true;
          break;
        }
      }
      if (any_remapped) {
        break;
      }
    }
    if (any_remapped) {
      dict.Set(kBufferAliasMap,
               RemapBufferAliasMap(aliases.value(), storage_remap));
      attrs_updated = true;
    }
  }

  if (auto addr_opt = dict.Get(kBufferAddresses)) {
    BufferAddresses addrs = ParseBufferAddresses(addr_opt.value());
    bool any_remapped = false;
    for (const auto &[k, _] : addrs) {
      (void)_;
      if (storage_remap.Get(k).has_value()) {
        any_remapped = true;
        break;
      }
    }
    if (any_remapped) {
      dict.Set(kBufferAddresses, RemapBufferAddresses(addrs, storage_remap));
      attrs_updated = true;
    }
  }

  if (auto init_opt = dict.Get(tl::attr::kLocalVarInit)) {
    auto init_map = init_opt.value().try_cast<Map<Var, PrimExpr>>();
    ICHECK(init_map.has_value())
        << "'" << tl::attr::kLocalVarInit
        << "' Function attr must be a Map<Var, PrimExpr>";
    bool map_changed = false;
    for (const auto &[k, _] : init_map.value()) {
      (void)_;
      if (storage_remap.Get(k).has_value()) {
        map_changed = true;
        break;
      }
    }
    if (map_changed) {
      dict.Set(tl::attr::kLocalVarInit,
               RemapVarKeyedMap(init_map.value(), buffer_remap));
      attrs_updated = true;
    }
  }

  if (auto safe_opt = dict.Get(attr::kSafeValueMap)) {
    auto safe_map = safe_opt.value().try_cast<Map<Var, PrimExpr>>();
    ICHECK(safe_map.has_value())
        << "'" << attr::kSafeValueMap
        << "' Function attr must be a Map<Var, PrimExpr>";
    bool map_changed = false;
    for (const auto &[k, _] : safe_map.value()) {
      (void)_;
      if (storage_remap.Get(k).has_value()) {
        map_changed = true;
        break;
      }
    }
    if (map_changed) {
      dict.Set(attr::kSafeValueMap,
               RemapVarKeyedMap(safe_map.value(), buffer_remap));
      attrs_updated = true;
    }
  }

  if (attrs_updated) {
    f.CopyOnWrite()->attrs = DictAttrs(std::move(dict));
  }
  return f;
}

class LowerTileOpPass : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  LowerTileOpPass(AnalyzerContext *analyzer, Target target)
      : analyzer_(analyzer), target_(std::move(target)) {}

  static tirx::Function Substitute(tirx::Function f) {
    auto target = f->GetAttr<Target>(tvm::attr::kTarget);
    ICHECK(target.has_value())
        << "LowerTileOpPass: Require the target attribute";

    AnalyzerContext analyzer;
    auto substituter =
        ffi::make_object<LowerTileOpPass>(&analyzer, target.value());

    // Register tensor parameters for lookup, storage dtype, and view binding.
    for (const Var &param : f->params) {
      if (auto tv = param.as<TensorVar>()) {
        substituter->buffer_map_.insert({tv.value(), tv.value()});
        substituter->func_param_tensors_.insert(tv.value().get());
        substituter->tensor_storage_dtype_.emplace(tv.value().get(),
                                                   tv.value().dtype());
      }
    }

    if (auto tags_opt = f->GetAttr<Map<Var, String>>(kDtypeTagsAttr)) {
      substituter->dtype_tags_ = tags_opt.value();
    }
    if (f->attrs.defined()) {
      if (auto raw_cluster = f->attrs->dict.Get("cluster_dims")) {
        if (auto sz = TryExtractClusterSize(raw_cluster.value())) {
          substituter->cluster_size_ = *sz;
        }
      }
    }
    substituter->mx_sf_bindings_ = CollectL0SFBindings(f->body);
    substituter->PreCollectTensors(f->body);

    SeqStmt new_body = substituter->Mutate(f->body, InplaceMode::kDisallow)
                           .ValueOrUnchanged(f->body);
    for (const auto &[k, v] : substituter->buffer_remap_) {
      substituter->all_buffer_remap_.Set(k, v);
    }
    new_body = RemapBufferRewriter::Substitute(new_body,
                                               substituter->all_buffer_remap_);
    new_body = LayoutRemapRewriter::Substitute(
        new_body, std::move(substituter->layout_remap_));
    f.CopyOnWrite()->body = std::move(new_body);

    if (!substituter->all_buffer_remap_.empty() && f->attrs.defined()) {
      f = RemapFunctionAttrs(std::move(f), substituter->all_buffer_remap_,
                             substituter->func_param_tensors_);
    }

    f = WithAttr(std::move(f), kHasTMA, substituter->has_tma_);
    if (!substituter->smem_alignment_map_.empty()) {
      f = WithAttr(std::move(f), kSmemAlignmentMap,
                   substituter->smem_alignment_map_);
    }

    if (substituter->mbarrier_count_ > 0) {
      ICHECK(substituter->mbarrier_buffer_.has_value())
          << "mbarrier_buffer_ must have been created by alloc_mbarrier "
             "callback";
      TensorVar mbar_buf = substituter->mbarrier_buffer_.value();
      TensorType old_mbar_ty = mbar_buf.ty();
      TensorType new_mbar_ty({IntImm::Int32(substituter->mbarrier_count_)},
                             old_mbar_ty->dtype, old_mbar_ty->scope,
                             old_mbar_ty->data_alignment, std::nullopt,
                             old_mbar_ty->loc);
      mbar_buf->ty = std::move(new_mbar_ty);

      Array<PrimExpr> counts;
      counts.reserve(substituter->mbarrier_count_);
      for (int c : substituter->mbarrier_arrive_counts_) {
        counts.push_back(IntImm::Int32(c));
      }

      auto injector =
          ffi::make_object<RootBlockInjector>(mbar_buf, std::move(counts));
      SeqStmt injected_body = injector->Mutate(f->body, InplaceMode::kDisallow)
                                  .ValueOrUnchanged(f->body);
      ICHECK(injector->injected)
          << "Failed to find root kernel_root RegionStmt for barrier injection";
      f.CopyOnWrite()->body = std::move(injected_body);
    }

    return f;
  }

private:
  Optional<PrimType> ResolveBackingStorageDType(const Expr &expr) const {
    if (auto tv = expr.as<TensorVar>()) {
      if (auto it = tensor_storage_dtype_.find(tv.value().get());
          it != tensor_storage_dtype_.end()) {
        return it->second;
      }
      return tv.value().dtype();
    }
    if (const auto *var = expr.as<VarObj>()) {
      if (auto it = tensor_storage_dtype_.find(var);
          it != tensor_storage_dtype_.end()) {
        return it->second;
      }
      if (const auto *pt = var->ty.as<PtrTypeObj>()) {
        if (auto ptype = pt->element_type.as<PrimType>()) {
          return ptype.value();
        }
      } else if (const auto *tt = var->ty.as<TensorTypeObj>()) {
        return tt->dtype;
      }
    }
    if (const auto *load = expr.as<TensorLoadObj>()) {
      return ResolveBackingStorageDType(load->source);
    }
    if (const auto *call = expr.as<CallObj>()) {
      if ((call->op.same_as(tirx::tensor_data_ptr_op()) ||
           call->op.same_as(tirx::decl_tensor_op()) ||
           call->op.same_as(tirx::reinterpret_op()) ||
           call->op.same_as(tirx::ptr_byte_offset_op()) ||
           call->op.same_as(tirx::handle_add_byte_offset_op()) ||
           call->op.same_as(tl::access_ptr())) &&
          !call->args.empty()) {
        return ResolveBackingStorageDType(call->args[0]);
      }
    }
    return std::nullopt;
  }

  void RecordTensorBinding(const BindObj *bind) {
    const auto *call = bind->value.as<CallObj>();
    if (!call) {
      return;
    }
    if (call->op.same_as(tirx::alloc_tensor_op())) {
      if (auto tv = bind->var.as<TensorVar>()) {
        buffer_map_.insert({tv.value(), tv.value()});
        tensor_storage_dtype_.insert_or_assign(tv.value().get(),
                                               tv.value().dtype());
      }
    } else if (call->op.same_as(tirx::decl_tensor_op())) {
      if (auto tv = bind->var.as<TensorVar>()) {
        buffer_map_.insert({tv.value(), tv.value()});
        Optional<PrimType> backing_dtype;
        if (!call->args.empty()) {
          backing_dtype = ResolveBackingStorageDType(call->args[0]);
        }
        tensor_storage_dtype_.insert_or_assign(
            tv.value().get(), backing_dtype.value_or(tv.value().dtype()));
      }
    }
  }

  void PreCollectTensors(const SeqStmt &body) {
    ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
        body, [&](const BindObj *bind) -> ffi::Expected<ffi::WalkResult> {
          RecordTensorBinding(bind);
          return ffi::WalkResult::Advance();
        });
  }

  Map<Var, Var> BuildStorageRemap() const {
    Map<Var, Var> storage_remap;
    for (const auto &[old_var, new_tv] : var_remap_) {
      storage_remap.Set(old_var, new_tv);
    }
    return storage_remap;
  }

  UnchangedOr<Stmt> Mutate_(const SeqStmtObj *op,
                            InplaceMode inplace_mode) final {
    auto scope = analyzer_->WithScope();
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  UnchangedOr<Stmt> Mutate_(const IfObj *op, InplaceMode inplace_mode) final {
    PrimExpr cond = this->Mutate(op->condition, inplace_mode)
                        .ValueOrUnchanged(op->condition);
    bool can_constrain = cond.ty().IsScalar() && IsBoolType(cond.ty()) &&
                         SideEffect(cond) <= CallEffectKind::kPure;

    SeqStmt then_case = [&]() {
      auto guard = can_constrain ? std::optional<AnalyzerContext::ScopeGuard>(
                                       analyzer_->WithConstraint(cond))
                                 : std::nullopt;
      return this->Mutate(op->then_case, inplace_mode)
          .ValueOrUnchanged(op->then_case);
    }();

    Optional<SeqStmt> else_case = std::nullopt;
    if (op->else_case.has_value()) {
      auto guard = can_constrain
                       ? std::optional<AnalyzerContext::ScopeGuard>(
                             analyzer_->WithConstraint(
                                 analyzer_->RewriteSimplify(prim::Not(cond))))
                       : std::nullopt;
      else_case = this->Mutate(op->else_case.value(), inplace_mode)
                      .ValueOrUnchanged(op->else_case.value());
    }

    if (cond.same_as(op->condition) && then_case.same_as(op->then_case) &&
        else_case.same_as(op->else_case)) {
      return Unchanged();
    }
    return If(std::move(cond), std::move(then_case), std::move(else_case),
              op->loc);
  }

  Range GetActiveThreadBounds() const {
    if (!region_thread_scope_stack_.empty()) {
      return region_thread_scope_stack_.back().thread_bounds;
    }
    return ComputeThreadBounds(thread_binding_, *analyzer_);
  }

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                            InplaceMode inplace_mode) final {
    if ((op->op.same_as(tirx::launch_thread_op()) ||
         op->op.same_as(region_op::grid_launch())) &&
        op->args.size() >= 2U && !op->body_params.empty()) {
      Optional<PrimVar> prev_thread_binding = thread_binding_;
      size_t prev_thread_block_size = thread_block_size_;
      PrimExpr extent = op->args[1].as_or_throw<PrimExpr>();
      PrimVar bound_var = op->body_params[0].as_or_throw<PrimVar>();
      PrimVar prev_scope_var{ffi::UnsafeInit{}};
      Range prev_scope_bounds{ffi::UnsafeInit{}};
      bool updated_region_scope = false;

      if (op->op.same_as(tirx::launch_thread_op())) {
        if (const auto *tag_imm = op->args[0].as<StringImmObj>()) {
          ICHECK_NE(tag_imm->value.size(), 0U);
          if (tag_imm->value == "threadIdx.x") {
            thread_binding_ = bound_var;
            // Ascend thread extents may be symbolic, so tolerate non-constant
            // extents here instead of asserting IntImm.
            if (auto ext_val = AsConstInt(extent)) {
              thread_block_size_ = static_cast<size_t>(*ext_val);
            }
            if (!region_thread_scope_stack_.empty()) {
              updated_region_scope = true;
              prev_scope_var = region_thread_scope_stack_.back().thread_var;
              prev_scope_bounds =
                  region_thread_scope_stack_.back().thread_bounds;
              region_thread_scope_stack_.back().thread_var = bound_var;
              region_thread_scope_stack_.back().thread_bounds =
                  Range::FromMinExtent(MakeZero(extent.ty()), extent);
            }
          }
        }
      }

      auto scope = analyzer_->WithScope();
      analyzer_->Bind(op->body_params[0],
                      Range::FromMinExtent(MakeZero(extent.ty()), extent),
                      /*allow_override=*/true);
      auto res = StmtExprMutator::Mutate_(op, inplace_mode);
      if (updated_region_scope) {
        region_thread_scope_stack_.back().thread_var = prev_scope_var;
        region_thread_scope_stack_.back().thread_bounds = prev_scope_bounds;
      }
      thread_binding_ = std::move(prev_thread_binding);
      thread_block_size_ = prev_thread_block_size;
      return res;
    }

    DictAttrs attrs = op->attrs.defined() ? op->attrs : DictAttrs();
    const bool is_kernel_root = IsKernelRootRegion(op);
    if (is_kernel_root) {
      ICHECK(!attrs->dict.count(kBufferAddresses))
          << kBufferAddresses << " requires the Ascend scheduled pipeline; "
          << "enable TL_ENABLE_AUTO_SCHEDULE";
    }
    auto vf_scope = VFRegionScope(op);
    const bool has_region_meta =
        vf_scope.has_value() || attrs->dict.count(attr::kLayoutMap) ||
        attrs->dict.count(attr::kSafeValueMap) ||
        attrs->dict.count(kDtypeTagsAttr) || attrs->dict.count(kL0SFBindings) ||
        attrs->dict.count(kBufferAddresses) ||
        attrs->dict.count(kAivStorageMap) ||
        attrs->dict.count(kBufferAliasMap) ||
        attrs->dict.count(tl::attr::kBufferVersion) ||
        attrs->dict.count("cluster_dims");
    if (!is_kernel_root && !has_region_meta) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }

    auto scope = analyzer_->WithScope();
    Map<String, Any> previous_block_annotations = block_annotations_;
    Map<Var, PrimExpr> previous_safe_value_map = safe_value_map_;
    Map<Var, String> previous_dtype_tags = dtype_tags_;
    LayoutMap previous_layout_map = layout_map_;
    Map<TensorVar, TensorVar> previous_buffer_remap = buffer_remap_;
    auto previous_buffer_map = buffer_map_;
    int previous_cluster_size = cluster_size_;

    bool pushed_region_scope = false;
    Optional<PrimVar> saved_thread_var;
    if (vf_scope.has_value()) {
      saved_thread_var = thread_binding_;
      region_thread_scope_stack_.push_back({vf_scope->first, vf_scope->second});
      pushed_region_scope = true;
    }

    for (const auto &[k, v] : attrs->dict) {
      block_annotations_.Set(k, v);
    }
    RecordSafeValueAnnotations(attrs->dict);
    if (!safe_value_map_.empty()) {
      block_annotations_.Set(attr::kSafeValueMap, safe_value_map_);
    } else {
      block_annotations_.erase(attr::kSafeValueMap);
    }
    if (auto tags_opt = attrs->dict.Get(kDtypeTagsAttr)) {
      if (auto tags_map = tags_opt.value().try_cast<Map<Var, String>>()) {
        for (const auto &[var, tag] : tags_map.value()) {
          dtype_tags_.Set(var, tag);
        }
      }
    }
    if (!dtype_tags_.empty()) {
      block_annotations_.Set(kDtypeTagsAttr, dtype_tags_);
    }

    Array<Stmt> global_decl_stmts;
    DictAttrs new_attrs = attrs;
    bool attrs_updated = false;
    if (auto lm_opt = attrs->dict.Get(attr::kLayoutMap)) {
      LayoutMap layout_map;
      if (auto lm_tv = lm_opt.value().try_cast<LayoutMap>()) {
        layout_map = lm_tv.value();
      } else if (auto lm_var = lm_opt.value().try_cast<Map<Var, Layout>>()) {
        for (const auto &[var, layout] : lm_var.value()) {
          layout_map.Set(var.as_or_throw<TensorVar>(), layout);
        }
      } else {
        LOG(FATAL) << "Expected kLayoutMap to be Map<TensorVar, Layout>, got "
                   << lm_opt.value().GetTypeKey();
      }
      LayoutMap remapped_region_layout_map;
      for (const auto &[buffer, layout] : layout_map) {
        buffer_map_.insert({buffer, buffer});
        TensorVar new_buf = makeBufferWithLayout(buffer, layout, var_remap_);
        buffer_remap_.Set(buffer, new_buf);
        all_buffer_remap_.Set(buffer, new_buf);
        layout_map_.Set(buffer, layout);
        remapped_region_layout_map.Set(new_buf, layout);
        if (is_kernel_root && func_param_tensors_.count(buffer.get())) {
          global_decl_stmts.push_back(
              Bind(new_buf,
                   Call(new_buf.ty(), tirx::decl_tensor_op(), {buffer.data()},
                        std::nullopt, {new_buf.ty()}, buffer->loc),
                   buffer->loc));
        }
      }
      if (!is_kernel_root) {
        new_attrs.CopyOnWrite()->dict.Set(
            attr::kLayoutMap, std::move(remapped_region_layout_map));
        attrs_updated = true;
      }
    }

    if (auto cluster_opt = attrs->dict.Get("cluster_dims")) {
      if (auto sz = TryExtractClusterSize(cluster_opt.value())) {
        cluster_size_ = *sz;
      }
    }
    if (is_kernel_root) {
      workspace_stack_.emplace_back();
    }

    SeqStmt new_body =
        this->Mutate(op->body, inplace_mode).ValueOrUnchanged(op->body);

    if (is_kernel_root) {
      Array<TensorVar> workspaces;
      if (!workspace_stack_.empty()) {
        workspaces = std::move(workspace_stack_.back());
        workspace_stack_.pop_back();
      }
      if (!global_decl_stmts.empty() || !workspaces.empty()) {
        Array<Stmt> combined;
        combined.reserve(global_decl_stmts.size() + workspaces.size() +
                         new_body->seq.size());
        for (const Stmt &s : global_decl_stmts) {
          combined.push_back(s);
        }
        for (const TensorVar &ws : workspaces) {
          combined.push_back(MakeAllocTensorStmt(ws));
        }
        for (const Stmt &s : new_body->seq) {
          combined.push_back(s);
        }
        new_body = SeqStmt(std::move(combined), new_body->loc);
      }

      if (!barrier_arrive_updates_.empty() &&
          new_attrs->dict.count("barrier_init")) {
        auto barrier_init_map = new_attrs->dict.at("barrier_init")
                                    .as_or_throw<Map<Var, Array<PrimExpr>>>();
        bool updated = false;
        for (auto it = barrier_arrive_updates_.begin();
             it != barrier_arrive_updates_.end();) {
          if (barrier_init_map.count(it->first)) {
            auto old_counts = barrier_init_map.at(it->first);
            Array<PrimExpr> new_counts;
            new_counts.reserve(old_counts.size());
            for (size_t i = 0; i < old_counts.size(); ++i) {
              new_counts.push_back(it->second);
            }
            barrier_init_map.Set(it->first, std::move(new_counts));
            updated = true;
            it = barrier_arrive_updates_.erase(it);
          } else {
            ++it;
          }
        }
        if (updated) {
          new_attrs.CopyOnWrite()->dict.Set("barrier_init",
                                            std::move(barrier_init_map));
          attrs_updated = true;
        }
      }
    }

    if (new_attrs->dict.count(kL0SFBindings)) {
      new_attrs.CopyOnWrite()->dict.erase(kL0SFBindings);
      attrs_updated = true;
    }

    Map<Var, Var> storage_remap;
    auto get_storage_remap = [&]() -> const Map<Var, Var> & {
      if (storage_remap.empty() && !var_remap_.empty()) {
        storage_remap = BuildStorageRemap();
      }
      return storage_remap;
    };

    if (!is_kernel_root) {
      if (auto addr_opt = new_attrs->dict.Get(kBufferAddresses)) {
        new_attrs.CopyOnWrite()->dict.Set(
            kBufferAddresses,
            RemapBufferAddresses(ParseBufferAddresses(addr_opt.value()),
                                 get_storage_remap()));
        attrs_updated = true;
      }
    }
    if (auto aiv_opt = new_attrs->dict.Get(kAivStorageMap)) {
      AivStorageMap remapped;
      for (const auto &[storage, sid] :
           aiv_opt.value().as_or_throw<AivStorageMap>()) {
        Var data = storage;
        if (auto it = var_remap_.find(storage); it != var_remap_.end()) {
          data = (*it).second;
        }
        if (auto existing = remapped.Get(data)) {
          ICHECK_EQ(IntImmVal(existing.value()), IntImmVal(sid));
        }
        remapped.Set(data, sid);
      }
      new_attrs.CopyOnWrite()->dict.Set(kAivStorageMap, std::move(remapped));
      attrs_updated = true;
    }
    if (auto alias_opt = new_attrs->dict.Get(kBufferAliasMap)) {
      auto aliases = alias_opt.value().try_cast<BufferAliasMap>();
      ICHECK(aliases.has_value())
          << "'" << kBufferAliasMap
          << "' RegionStmt attr must be a buffer alias map";
      new_attrs.CopyOnWrite()->dict.Set(
          kBufferAliasMap,
          RemapBufferAliasMap(aliases.value(), get_storage_remap()));
      attrs_updated = true;
    }
    if (auto ver_opt = new_attrs->dict.Get(tl::attr::kBufferVersion)) {
      auto versions = ver_opt.value().try_cast<BufferVersionMap>();
      ICHECK(versions.has_value())
          << "'" << tl::attr::kBufferVersion
          << "' RegionStmt attr must be a buffer version map";
      BufferVersionMap remapped_versions;
      for (const auto &[data, version] : versions.value()) {
        Var remapped_data = data;
        if (auto remap = var_remap_.find(data); remap != var_remap_.end()) {
          remapped_data = (*remap).second;
        }
        auto existing = remapped_versions.find(remapped_data);
        ICHECK(existing == remapped_versions.end() ||
               (*existing).second == version)
            << "Conflicting buffer version counts after storage remapping "
            << "for " << remapped_data;
        remapped_versions.Set(std::move(remapped_data), version);
      }
      new_attrs.CopyOnWrite()->dict.Set(tl::attr::kBufferVersion,
                                        std::move(remapped_versions));
      attrs_updated = true;
    }

    if (pushed_region_scope) {
      region_thread_scope_stack_.pop_back();
      thread_binding_ = saved_thread_var;
    }
    for (const auto &[k, v] : buffer_remap_) {
      all_buffer_remap_.Set(k, v);
    }
    block_annotations_ = std::move(previous_block_annotations);
    safe_value_map_ = std::move(previous_safe_value_map);
    dtype_tags_ = std::move(previous_dtype_tags);
    layout_map_ = std::move(previous_layout_map);
    buffer_remap_ = std::move(previous_buffer_remap);
    buffer_map_ = std::move(previous_buffer_map);
    cluster_size_ = previous_cluster_size;

    if (!attrs_updated && new_body.same_as(op->body)) {
      return Unchanged();
    }
    return RegionStmt(op->op, op->args, op->body_params, std::move(new_attrs),
                      std::move(new_body), op->result_vars, op->loc);
  }

  Array<PrimExpr> RemapAccessIndices(const Array<PrimExpr> &indices,
                                     const Array<PrimExpr> &old_shape,
                                     const Array<PrimExpr> &new_shape,
                                     const Layout &layout,
                                     const Optional<PrimExpr> &offset) {
    ICHECK_EQ(indices.size(), old_shape.size())
        << "The access rank must match the original buffer rank, but got "
        << indices << " and " << old_shape;
    ICHECK(!old_shape.empty())
        << "Layout-remapped access pointers do not support scalar buffers";
    const Array<PrimExpr> input_shape = layout->InputShape();
    const Array<PrimExpr> output_shape = layout->OutputShape();
    ICHECK(CanProveShapeEqual(old_shape, input_shape, analyzer_))
        << "The original buffer shape must match the layout input shape, but "
           "got "
        << old_shape << " and " << input_shape;
    ICHECK(CanProveShapeEqual(new_shape, output_shape, analyzer_))
        << "The remapped buffer shape must match the layout output shape, but "
           "got "
        << new_shape << " and " << output_shape;

    // Delinearize only the additional offset. Keeping the original indices in
    // multidimensional form preserves slice-local expressions for the layout.
    PrimExpr remaining_offset =
        analyzer_->Simplify(offset.value_or(MakeZero(indices[0].ty())));
    Array<PrimExpr> multi_dim_indices;
    for (int i = static_cast<int>(old_shape.size()) - 1; i >= 0; --i) {
      PrimExpr dim = old_shape[i];
      if (dim.ty() != remaining_offset.ty()) {
        dim = prim::cast(dim, remaining_offset.ty());
      }
      multi_dim_indices.insert(multi_dim_indices.begin(),
                               tvm::floormod(remaining_offset, dim));
      remaining_offset = tvm::floordiv(remaining_offset, dim);
    }
    for (size_t i = 0; i < indices.size(); ++i) {
      PrimExpr idx = indices[i];
      PrimExpr m = multi_dim_indices[i];
      if (m.ty() != idx.ty()) {
        m = prim::cast(m, idx.ty());
      }
      multi_dim_indices.Set(i, analyzer_->Simplify(idx + m));
    }
    // Layout input placeholders may be int32 while Ascend pipelines offsets in
    // int64 before NarrowDataType runs. Coerce derived indices to the layout
    // placeholder dtype so Layout::Forward does not hit a dtype mismatch.
    const Array<PrimVar> input_vars = layout->InputVars();
    for (size_t i = 0; i < multi_dim_indices.size(); ++i) {
      if (i < input_vars.size() &&
          multi_dim_indices[i].ty() != input_vars[i].ty()) {
        multi_dim_indices.Set(
            i, prim::cast(multi_dim_indices[i], input_vars[i].ty()));
      }
    }
    return layout->Forward(multi_dim_indices);
  }

  PrimExpr ComputeLinearOffsetWithL0Pitch(const TensorVar &tensor,
                                          const Array<PrimExpr> &indices,
                                          const PrimExpr &pitch_expr) {
    ICHECK(IsL0ABuffer(tensor) || IsL0BBuffer(tensor));
    Array<PrimExpr> shape = tensor.shape();
    size_t n = shape.size();
    ICHECK_GE(n, 4U);
    ICHECK_EQ(indices.size(), n);
    PrimType idx_ty = indices[0].ty();
    PrimExpr new_offset = MakeZero(idx_ty);
    PrimExpr stride = MakeOne(idx_ty);
    for (size_t i = n; i > 0; --i) {
      PrimExpr idx = indices[i - 1];
      if (idx.ty() != idx_ty) {
        idx = prim::cast(idx, idx_ty);
      }
      PrimExpr dim = shape[i - 1];
      if (dim.ty() != idx_ty) {
        dim = prim::cast(dim, idx_ty);
      }
      new_offset = new_offset + idx * stride;
      stride = stride * dim;
    }
    PrimExpr pitch = pitch_expr;
    if (pitch.ty() != idx_ty) {
      pitch = prim::cast(pitch, idx_ty);
    }
    PrimExpr outer_idx = indices[n - 4];
    if (outer_idx.ty() != idx_ty) {
      outer_idx = prim::cast(outer_idx, idx_ty);
    }
    PrimExpr d3 = shape[n - 3];
    PrimExpr d2 = shape[n - 2];
    PrimExpr d1 = shape[n - 1];
    if (d3.ty() != idx_ty)
      d3 = prim::cast(d3, idx_ty);
    if (d2.ty() != idx_ty)
      d2 = prim::cast(d2, idx_ty);
    if (d1.ty() != idx_ty)
      d1 = prim::cast(d1, idx_ty);
    // Only the matrix's outer0 stride changes. Leading planes keep the full
    // allocation size, so compact tails cannot alias adjacent slots.
    return analyzer_->Simplify(new_offset + outer_idx * (pitch - d3) * d2 * d1);
  }

  struct AccessPtrResult {
    Expr expr{ffi::UnsafeInit{}};
    bool rewritten{false};
  };

  bool IsAlreadyRemapped(const Var &var) const {
    for (const auto &[old_buf, new_buf] : buffer_remap_) {
      if (new_buf.same_as(var) && !old_buf.same_as(var)) {
        return true;
      }
    }
    return false;
  }

  AccessPtrResult
  HandleAccessPtrAndOffset(const Expr &access_ptr,
                           const Optional<PrimExpr> &offset = std::nullopt) {
    AccessPtrResult result{access_ptr, false};
    ICHECK(access_ptr.as<CallObj>() != nullptr)
        << "Invalid access ptr for permuted layout: " << access_ptr;
    Call access_ptr_call = access_ptr.as_or_throw<Call>();

    if (access_ptr_call->op.same_as(tirx::address_of_op())) {
      Optional<PrimExpr> resolved = ResolveBufferLoad(access_ptr_call->args[0]);
      ICHECK(resolved.has_value())
          << "Invalid access op for permuted layout: " << access_ptr;
      PrimExpr load_expr = resolved.value();
      if (!load_expr.same_as(access_ptr_call->args[0])) {
        access_ptr_call = Call(access_ptr_call->ty, access_ptr_call->op,
                               {load_expr}, access_ptr_call->attrs,
                               access_ptr_call->ty_args, access_ptr_call->loc);
      }
      TensorLoad load = access_ptr_call->args[0].as_or_throw<TensorLoad>();
      TensorVar buf = load->source.as_or_throw<TensorVar>();
      if (IsAlreadyRemapped(buf)) {
        return result;
      }
      Array<PrimExpr> indices = load->indices;
      Array<PrimExpr> old_shape = buf.shape();

      ICHECK_EQ(indices.size(), old_shape.size())
          << "Indices size and shape size must match for general N-dimensional "
             "buffer, got indices size: "
          << indices.size() << " and shape size: " << old_shape.size();

      TensorVar remap_key = FindRemapBuffer(buf).value_or(buf);
      Optional<Layout> layout = FindLayout(remap_key);
      if (!layout.has_value() || !buffer_map_.count(remap_key)) {
        return result;
      }
      TensorVar new_buffer =
          buffer_remap_.count(remap_key) ? buffer_remap_[remap_key] : buf;
      Array<PrimExpr> new_shape = new_buffer.shape();
      Type new_ret_ty = access_ptr_call->ty.as<PtrTypeObj>() != nullptr
                            ? Type(new_buffer.ty()->DataPtrType())
                            : access_ptr_call->ty;

      if (in_tma_context_) {
        Array<Expr> new_args = {TensorLoad(new_buffer, indices, load->loc)};
        if (buffer_remap_.count(remap_key)) {
          layout_remap_.Set(new_buffer, layout.value());
        }
        result.rewritten = true;
        result.expr = Call(new_ret_ty, access_ptr_call->op, std::move(new_args),
                           access_ptr_call->attrs, access_ptr_call->ty_args,
                           access_ptr_call->loc);
        return result;
      }

      Array<PrimExpr> new_indices = RemapAccessIndices(
          indices, old_shape, new_shape, layout.value(), offset);
      Array<Expr> new_args = {
          TensorLoad(new_buffer, std::move(new_indices), load->loc)};
      if (buffer_remap_.count(remap_key)) {
        layout_remap_.Set(new_buffer, layout.value());
      }
      result.rewritten = true;
      result.expr = Call(new_ret_ty, access_ptr_call->op, std::move(new_args),
                         access_ptr_call->attrs, access_ptr_call->ty_args,
                         access_ptr_call->loc);
      return result;
    } else if (access_ptr_call->op.same_as(tl::access_ptr())) {
      // tl.access_ptr format: (base_load_or_ptr, extent, rw_mask)
      ICHECK_EQ(access_ptr_call->args.size(), 3U)
          << "tl.access_ptr expects 3 args: (base, extent, rw_mask)";
      Optional<PrimExpr> resolved = ResolveBufferLoad(access_ptr_call->args[0]);
      if (!resolved.has_value()) {
        // Form 2: tl.access_ptr(ptr_byte_offset / tensor_data_ptr, extent,
        // rw_mask)
        UnpackedPointerExpr unpacked =
            UnpackPointerExpr(access_ptr_call->args[0]);
        if (!unpacked.var.has_value()) {
          return result;
        }
        Var buffer_var = unpacked.var.value();
        if (IsAlreadyRemapped(buffer_var)) {
          return result;
        }
        Optional<TensorVar> orig_buf_opt;
        if (auto it = buffer_map_.find(buffer_var); it != buffer_map_.end()) {
          orig_buf_opt = it->second;
        } else if (auto tv = buffer_var.as<TensorVar>()) {
          orig_buf_opt = FindRemapBuffer(tv.value());
        }
        if (!orig_buf_opt.has_value()) {
          return result;
        }
        TensorVar original_buffer = orig_buf_opt.value();
        Optional<Layout> layout_opt = FindLayout(original_buffer);
        if (!layout_opt.has_value() || !buffer_map_.count(original_buffer)) {
          return result;
        }
        Layout layout = layout_opt.value();
        TensorVar new_buffer = buffer_remap_.count(original_buffer)
                                   ? buffer_remap_[original_buffer]
                                   : original_buffer;
        Type new_ret_ty = access_ptr_call->ty;
        if (const auto *ptr_ty = access_ptr_call->ty.as<PtrTypeObj>()) {
          new_ret_ty = PtrType(ptr_ty->element_type, new_buffer.scope());
        }
        Expr extent =
            this->Mutate(access_ptr_call->args[1], InplaceMode::kDisallow)
                .ValueOrUnchanged(access_ptr_call->args[1]);
        Expr rw_mask =
            this->Mutate(access_ptr_call->args[2], InplaceMode::kDisallow)
                .ValueOrUnchanged(access_ptr_call->args[2]);
        PrimExpr byte_off =
            unpacked.has_byte_offset
                ? this->Mutate(unpacked.byte_offset, InplaceMode::kDisallow)
                      .ValueOrUnchanged(unpacked.byte_offset)
                : MakeZero(PrimType::Int(32));

        if (in_tma_context_) {
          Expr new_base = MakePtrByteOffset(new_ret_ty, new_buffer.data(),
                                            std::move(byte_off),
                                            access_ptr_call->args[0]->loc);
          if (buffer_remap_.count(original_buffer)) {
            layout_remap_.Set(new_buffer, layout);
          }
          result.rewritten = true;
          result.expr =
              Call(new_ret_ty, access_ptr_call->op,
                   {std::move(new_base), std::move(extent), std::move(rw_mask)},
                   access_ptr_call->attrs, access_ptr_call->ty_args,
                   access_ptr_call->loc);
          return result;
        }

        PrimType access_dtype = GetPtrElementPrimType(access_ptr_call->ty)
                                    .value_or(original_buffer.dtype());
        PrimExpr elem_offset = ByteOffsetToElemOffset(byte_off, access_dtype);
        if (offset.has_value()) {
          PrimExpr extra = offset.value();
          if (extra.ty() != elem_offset.ty()) {
            extra = prim::cast(extra, elem_offset.ty());
          }
          elem_offset = elem_offset + extra;
        }
        Array<PrimExpr> old_shape = original_buffer.shape();
        Array<PrimExpr> new_shape = new_buffer.shape();
        Layout access_layout = layout;
        int buffer_bits =
            original_buffer.dtype().bits() * original_buffer.dtype().lanes();
        int access_bits = access_dtype.bits() * access_dtype.lanes();
        if (access_bits != buffer_bits) {
          PrimExpr elements = MakeOne(elem_offset.ty());
          for (const PrimExpr &ext_dim : old_shape) {
            PrimExpr ext = ext_dim.ty() == elem_offset.ty()
                               ? ext_dim
                               : prim::cast(ext_dim, elem_offset.ty());
            elements = elements * ext;
          }
          old_shape = {analyzer_->Simplify(
              tvm::floordiv(elements * MakeConst(elem_offset.ty(), buffer_bits),
                            MakeConst(elem_offset.ty(), access_bits)))};
          access_layout =
              layout->Reshape(old_shape, analyzer_, IntImm::Int32(buffer_bits),
                              IntImm::Int32(access_bits));
          new_shape = access_layout->OutputShape();
        }
        Array<PrimExpr> zero_indices;
        zero_indices.reserve(old_shape.size());
        for (size_t i = 0; i < old_shape.size(); ++i) {
          zero_indices.push_back(MakeZero(elem_offset.ty()));
        }
        Array<PrimExpr> forward_indices = RemapAccessIndices(
            zero_indices, old_shape, new_shape, access_layout, elem_offset);
        PrimExpr new_offset = MakeZero(elem_offset.ty());
        PrimExpr stride_offset = MakeOne(elem_offset.ty());
        for (int i = static_cast<int>(new_shape.size()) - 1; i >= 0; --i) {
          PrimExpr fi = forward_indices[i];
          if (fi.ty() != new_offset.ty()) {
            fi = prim::cast(fi, new_offset.ty());
          }
          PrimExpr ns = new_shape[i];
          if (ns.ty() != stride_offset.ty()) {
            ns = prim::cast(ns, stride_offset.ty());
          }
          new_offset = new_offset + fi * stride_offset;
          stride_offset = stride_offset * ns;
        }
        auto pitch =
            GetCallAnnotations(access_ptr_call.get()).Get(attr::kL0AccessPitch);
        if (pitch.has_value()) {
          ICHECK(IsL0ABuffer(original_buffer) || IsL0BBuffer(original_buffer));
          ICHECK_GE(new_shape.size(), 4U);
          size_t n = new_shape.size();
          PrimExpr fi = forward_indices[n - 4];
          if (fi.ty() != new_offset.ty()) {
            fi = prim::cast(fi, new_offset.ty());
          }
          PrimExpr pitch_expr =
              this->Mutate(pitch.value().as_or_throw<PrimExpr>(),
                           InplaceMode::kDisallow)
                  .ValueOrUnchanged(pitch.value().as_or_throw<PrimExpr>());
          if (pitch_expr.ty() != new_offset.ty()) {
            pitch_expr = prim::cast(pitch_expr, new_offset.ty());
          }
          PrimExpr d3 = new_shape[n - 3];
          PrimExpr d2 = new_shape[n - 2];
          PrimExpr d1 = new_shape[n - 1];
          if (d3.ty() != new_offset.ty())
            d3 = prim::cast(d3, new_offset.ty());
          if (d2.ty() != new_offset.ty())
            d2 = prim::cast(d2, new_offset.ty());
          if (d1.ty() != new_offset.ty())
            d1 = prim::cast(d1, new_offset.ty());
          new_offset = new_offset + fi * (pitch_expr - d3) * d2 * d1;
        }
        new_offset = analyzer_->Simplify(new_offset);
        PrimExpr new_byte_off = analyzer_->Simplify(
            ElemOffsetToByteOffset(new_offset, access_dtype));
        if (buffer_remap_.count(original_buffer)) {
          layout_remap_.Set(new_buffer, layout);
        }
        Expr new_base =
            MakePtrByteOffset(new_ret_ty, new_buffer.data(),
                              std::move(new_byte_off), access_ptr_call->loc);
        result.rewritten = true;
        result.expr =
            Call(new_ret_ty, tl::access_ptr(),
                 {std::move(new_base), std::move(extent), std::move(rw_mask)},
                 pitch.has_value() ? Optional<Attrs>(std::nullopt)
                                   : access_ptr_call->attrs,
                 access_ptr_call->ty_args, access_ptr_call->loc);
        return result;
      }

      // Form 1: tl.access_ptr(TensorLoad(tv, indices), extent, rw_mask)
      PrimExpr load_expr = resolved.value();
      if (!load_expr.same_as(access_ptr_call->args[0])) {
        Array<Expr> new_args = access_ptr_call->args;
        new_args.Set(0, load_expr);
        access_ptr_call = Call(access_ptr_call->ty, access_ptr_call->op,
                               std::move(new_args), access_ptr_call->attrs,
                               access_ptr_call->ty_args, access_ptr_call->loc);
      }

      TensorLoad load = access_ptr_call->args[0].as_or_throw<TensorLoad>();
      Expr extent =
          this->Mutate(access_ptr_call->args[1], InplaceMode::kDisallow)
              .ValueOrUnchanged(access_ptr_call->args[1]);
      Expr rw_mask =
          this->Mutate(access_ptr_call->args[2], InplaceMode::kDisallow)
              .ValueOrUnchanged(access_ptr_call->args[2]);

      Array<PrimExpr> indices;
      indices.reserve(load->indices.size());
      for (const PrimExpr &index : load->indices) {
        indices.push_back(this->Mutate(index, InplaceMode::kDisallow)
                              .ValueOrUnchanged(index));
      }

      TensorVar buf = load->source.as_or_throw<TensorVar>();
      Array<PrimExpr> old_shape = buf.shape();

      ICHECK_EQ(indices.size(), old_shape.size())
          << "Indices size and shape size must match for general N-dimensional "
             "buffer, got indices size: "
          << indices.size() << " and shape size: " << old_shape.size();

      bool already_remapped = IsAlreadyRemapped(buf);
      TensorVar remap_key =
          already_remapped ? buf : FindRemapBuffer(buf).value_or(buf);
      Optional<Layout> layout = already_remapped
                                    ? Optional<Layout>(std::nullopt)
                                    : FindLayout(remap_key);
      auto pitch =
          GetCallAnnotations(access_ptr_call.get()).Get(attr::kL0AccessPitch);
      if (!layout.has_value() || !buffer_map_.count(remap_key)) {
        if (!pitch.has_value()) {
          return result;
        }
        // Lower tl.access_ptr with kL0AccessPitch directly to Form 2
        // tl.access_ptr(ptr_byte_offset(buf.data(), byte_off), extent, rw_mask)
        // with pitch-adjusted offset even without a layout map entry.
        PrimExpr pitch_expr =
            this->Mutate(pitch.value().as_or_throw<PrimExpr>(),
                         InplaceMode::kDisallow)
                .ValueOrUnchanged(pitch.value().as_or_throw<PrimExpr>());
        PrimExpr new_offset =
            ComputeLinearOffsetWithL0Pitch(buf, indices, pitch_expr);
        Type ret_ty = access_ptr_call->ty.as<PtrTypeObj>() != nullptr
                          ? Type(buf.ty()->DataPtrType())
                          : access_ptr_call->ty;
        PrimExpr byte_off = analyzer_->Simplify(
            ElemOffsetToByteOffset(new_offset, buf.dtype()));
        Expr base = MakePtrByteOffset(ret_ty, buf.data(), std::move(byte_off),
                                      access_ptr_call->loc);
        result.rewritten = true;
        result.expr =
            Call(ret_ty, tl::access_ptr(),
                 {std::move(base), std::move(extent), std::move(rw_mask)},
                 std::nullopt, {}, access_ptr_call->loc);
        return result;
      }

      TensorVar new_buffer =
          buffer_remap_.count(remap_key) ? buffer_remap_[remap_key] : buf;
      Array<PrimExpr> new_shape = new_buffer.shape();
      Type new_ret_ty = access_ptr_call->ty.as<PtrTypeObj>() != nullptr
                            ? Type(new_buffer.ty()->DataPtrType())
                            : access_ptr_call->ty;

      if (in_tma_context_) {
        Array<Expr> new_args = {TensorLoad(new_buffer, indices, load->loc),
                                extent, rw_mask};
        if (buffer_remap_.count(remap_key)) {
          layout_remap_.Set(new_buffer, layout.value());
        }
        result.rewritten = true;
        result.expr = Call(new_ret_ty, access_ptr_call->op, std::move(new_args),
                           access_ptr_call->attrs, access_ptr_call->ty_args,
                           access_ptr_call->loc);
        return result;
      }

      Array<PrimExpr> new_indices = RemapAccessIndices(
          indices, old_shape, new_shape, layout.value(), offset);

      if (pitch.has_value()) {
        if (buffer_remap_.count(remap_key)) {
          layout_remap_.Set(new_buffer, layout.value());
        }
        PrimExpr pitch_expr =
            this->Mutate(pitch.value().as_or_throw<PrimExpr>(),
                         InplaceMode::kDisallow)
                .ValueOrUnchanged(pitch.value().as_or_throw<PrimExpr>());
        PrimExpr new_offset =
            ComputeLinearOffsetWithL0Pitch(new_buffer, new_indices, pitch_expr);
        PrimExpr byte_off = analyzer_->Simplify(
            ElemOffsetToByteOffset(new_offset, new_buffer.dtype()));
        Expr base =
            MakePtrByteOffset(new_ret_ty, new_buffer.data(),
                              std::move(byte_off), access_ptr_call->loc);
        result.rewritten = true;
        result.expr =
            Call(new_ret_ty, tl::access_ptr(),
                 {std::move(base), std::move(extent), std::move(rw_mask)},
                 std::nullopt, {}, access_ptr_call->loc);
        return result;
      }

      Array<Expr> new_args = {
          TensorLoad(new_buffer, std::move(new_indices), load->loc), extent,
          rw_mask};
      if (buffer_remap_.count(remap_key)) {
        layout_remap_.Set(new_buffer, layout.value());
      }
      result.rewritten = true;
      result.expr = Call(new_ret_ty, access_ptr_call->op, std::move(new_args),
                         access_ptr_call->attrs, access_ptr_call->ty_args,
                         access_ptr_call->loc);
      return result;
    } else {
      LOG(FATAL) << "Invalid access op for permuted layout: " << access_ptr;
    }

    return result;
  }

  Optional<PrimExpr> ResolveBufferLoad(const Expr &expr) const {
    if (auto load = expr.as<TensorLoad>()) {
      return load.value();
    }
    if (const auto *var_node = expr.as<VarObj>()) {
      Var var = GetRef<Var>(var_node);
      auto it = bind_var_to_expr_.find(var);
      if (it != bind_var_to_expr_.end()) {
        return it->second;
      }
    }
    return std::nullopt;
  }

  Optional<TensorVar> FindRemapBuffer(const TensorVar &buffer) const {
    if (buffer_remap_.count(buffer)) {
      return buffer;
    }
    auto it = buffer_map_.find(buffer);
    if (it != buffer_map_.end() && buffer_remap_.count(it->second)) {
      return it->second;
    }
    for (const auto &[old_buf, new_buf] : buffer_remap_) {
      if (old_buf.same_as(buffer) || new_buf.same_as(buffer)) {
        return old_buf;
      }
      if (old_buf->name == buffer->name) {
        return old_buf;
      }
    }
    return std::nullopt;
  }

  Optional<Layout> FindLayout(const TensorVar &buffer) const {
    if (layout_map_.count(buffer)) {
      return layout_map_[buffer];
    }
    auto it = buffer_map_.find(buffer);
    if (it != buffer_map_.end() && layout_map_.count(it->second)) {
      return layout_map_[it->second];
    }
    for (const auto &[buf, layout] : layout_map_) {
      if (buf.same_as(buffer)) {
        return layout;
      }
      if (buf->name == buffer->name) {
        return layout;
      }
    }
    return std::nullopt;
  }

  void RewritePTXAccessArg(Call &call, size_t ptr_arg_idx,
                           Optional<size_t> offset_arg_idx) {
    Expr access_ptr = call->args[ptr_arg_idx];
    Call access_ptr_call = access_ptr.as_or_throw<Call>();
    Optional<PrimExpr> smem_offset = std::nullopt;
    if (offset_arg_idx.has_value()) {
      smem_offset = call->args[offset_arg_idx.value()].as_or_throw<PrimExpr>();
    }

    if (access_ptr_call->op.same_as(tirx::address_of_op())) {
      Optional<PrimExpr> resolved = ResolveBufferLoad(access_ptr_call->args[0]);
      ICHECK(resolved.has_value())
          << "Invalid address_of argument for permuted layout: "
          << access_ptr_call->args[0];
      PrimExpr load_expr = resolved.value();
      if (!load_expr.same_as(access_ptr_call->args[0])) {
        auto *call_node = call.CopyOnWrite();
        call_node->args.Set(
            ptr_arg_idx, Call(access_ptr_call->ty, access_ptr_call->op,
                              {load_expr}, access_ptr_call->attrs,
                              access_ptr_call->ty_args, access_ptr_call->loc));
        access_ptr = call->args[ptr_arg_idx];
      }
    } else if (!access_ptr_call->op.same_as(tl::access_ptr())) {
      LOG(FATAL) << "Invalid access ptr for permuted layout: " << access_ptr;
    }

    AccessPtrResult new_access_ptr =
        HandleAccessPtrAndOffset(access_ptr, smem_offset);
    if (new_access_ptr.rewritten) {
      auto *new_call = call.CopyOnWrite();
      new_call->args.Set(ptr_arg_idx, new_access_ptr.expr);
      if (offset_arg_idx.has_value()) {
        new_call->args.Set(offset_arg_idx.value(),
                           MakeZero(smem_offset.value().ty()));
      }
    }
  }

  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode inplace_mode) final {
    if (op->op.same_as(tl::tma_load()) ||
        op->op.same_as(tl::tma_load_im2col()) ||
        op->op.same_as(tl::tma_load_multicast()) ||
        op->op.same_as(tl::tma_store()) ||
        op->op.same_as(tl::tma_load_gather4()) ||
        op->op.same_as(tl::tma_store_scatter4())) {
      has_tma_ = true;
      bool prev_in_tma = in_tma_context_;
      in_tma_context_ = true;
      auto res = StmtExprMutator::Mutate_(op, inplace_mode);
      in_tma_context_ = prev_in_tma;
      return res;
    }
    if (op->op.same_as(tl::tma_store_cluster())) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }

    if (is_ptx_) {
      return Unchanged();
    }

    if (op->op.same_as(tirx::tensor_data_ptr_op()) && op->args.size() == 1U) {
      Expr new_arg =
          this->Mutate(op->args[0], inplace_mode).ValueOrUnchanged(op->args[0]);
      if (new_arg.same_as(op->args[0])) {
        return Unchanged();
      }
      if (auto tv = new_arg.as<TensorVar>()) {
        return tv.value().data();
      }
      return Call(op->ty, op->op, {std::move(new_arg)}, op->attrs, op->ty_args,
                  op->loc);
    }

    if (op->op.same_as(tl::ptx_ldmatrix())) {
      is_ptx_ = true;
      Call call = StmtExprMutator::Mutate_(op, inplace_mode)
                      .ValueOrUnchanged(GetRef<Expr>(op))
                      .as_or_throw<Call>();
      is_ptx_ = false;
      if (call->args.size() >= 7U) {
        RewritePTXAccessArg(call, /*ptr_arg_idx=*/5U, /*offset_arg_idx=*/6U);
      } else {
        ICHECK_GE(call->args.size(), 3U);
        RewritePTXAccessArg(call, /*ptr_arg_idx=*/2U, std::nullopt);
      }
      return call;
    }

    if (op->op.same_as(tl::ptx_stmatrix())) {
      is_ptx_ = true;
      Call call = StmtExprMutator::Mutate_(op, inplace_mode)
                      .ValueOrUnchanged(GetRef<Expr>(op))
                      .as_or_throw<Call>();
      is_ptx_ = false;
      ICHECK_GE(call->args.size(), 3U);
      RewritePTXAccessArg(call, /*ptr_arg_idx=*/2U, std::nullopt);
      return call;
    }

    if (op->op.same_as(tl::mma_store())) {
      is_ptx_ = true;
      Call call = StmtExprMutator::Mutate_(op, inplace_mode)
                      .ValueOrUnchanged(GetRef<Expr>(op))
                      .as_or_throw<Call>();
      is_ptx_ = false;
      ICHECK_GE(call->args.size(), 3U);
      AccessPtrResult new_access_ptr =
          HandleAccessPtrAndOffset(call->args[2], std::nullopt);
      if (new_access_ptr.rewritten) {
        call.CopyOnWrite()->args.Set(2, new_access_ptr.expr);
      }
      return call;
    }

    // Preserve the typed base until its view-specific layout and compact L0
    // pitch have both been applied. Visiting TensorLoad first loses that view.
    if (op->op.same_as(tl::access_ptr())) {
      auto rewritten = HandleAccessPtrAndOffset(GetRef<Call>(op));
      if (rewritten.rewritten) {
        return rewritten.expr;
      }
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }

    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                InplaceMode inplace_mode) final {
    Array<PrimExpr> new_indices;
    new_indices.reserve(op->indices.size());
    bool indices_changed = false;
    for (const PrimExpr &idx : op->indices) {
      PrimExpr mutated = this->Mutate(idx, inplace_mode).ValueOrUnchanged(idx);
      if (!mutated.same_as(idx)) {
        indices_changed = true;
      }
      new_indices.push_back(std::move(mutated));
    }
    if (is_ptx_) {
      if (!indices_changed) {
        return Unchanged();
      }
      return TensorLoad(op->source, std::move(new_indices), op->loc);
    }
    if (auto tv_opt = op->source.as<TensorVar>()) {
      const TensorVar &buffer = tv_opt.value();
      if (auto remap_it = buffer_remap_.find(buffer);
          remap_it != buffer_remap_.end()) {
        TensorVar new_buffer = (*remap_it).second;
        if (auto layout_it = layout_map_.find(buffer);
            layout_it != layout_map_.end()) {
          Array<PrimExpr> fwd_indices =
              (*layout_it).second->Forward(new_indices);
          layout_remap_.Set(new_buffer, (*layout_it).second);
          return TensorLoad(std::move(new_buffer), std::move(fwd_indices),
                            op->loc);
        }
        return TensorLoad(std::move(new_buffer), std::move(new_indices),
                          op->loc);
      }
    }
    if (!indices_changed) {
      return Unchanged();
    }
    return TensorLoad(op->source, std::move(new_indices), op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op,
                            InplaceMode inplace_mode) final {
    Array<PrimExpr> new_indices;
    new_indices.reserve(op->indices.size());
    bool indices_changed = false;
    for (const PrimExpr &idx : op->indices) {
      PrimExpr mutated = this->Mutate(idx, inplace_mode).ValueOrUnchanged(idx);
      if (!mutated.same_as(idx)) {
        indices_changed = true;
      }
      new_indices.push_back(std::move(mutated));
    }
    PrimExpr new_value =
        this->Mutate(op->value, inplace_mode).ValueOrUnchanged(op->value);
    if (auto tv_opt = op->dest.as<TensorVar>()) {
      const TensorVar &buffer = tv_opt.value();
      if (auto remap_it = buffer_remap_.find(buffer);
          remap_it != buffer_remap_.end()) {
        TensorVar new_buffer = (*remap_it).second;
        if (auto layout_it = layout_map_.find(buffer);
            layout_it != layout_map_.end()) {
          Array<PrimExpr> fwd_indices =
              (*layout_it).second->Forward(new_indices);
          layout_remap_.Set(new_buffer, (*layout_it).second);
          return TensorStore(std::move(new_buffer), std::move(fwd_indices),
                             std::move(new_value), op->loc);
        }
        return TensorStore(std::move(new_buffer), std::move(new_indices),
                           std::move(new_value), op->loc);
      }
    }
    if (!indices_changed && new_value.same_as(op->value)) {
      return Unchanged();
    }
    return TensorStore(op->dest, std::move(new_indices), std::move(new_value),
                       op->loc);
  }

  UnchangedOr<Expr> Mutate_(const VarObj *op, InplaceMode mode) final {
    if (def_region_kind() != kTVMFFIDefRegionKindNone) {
      return Unchanged();
    }
    Var var = GetRef<Var>(op);
    if (auto tv = var.as<TensorVar>()) {
      if (auto it = buffer_remap_.find(tv.value()); it != buffer_remap_.end()) {
        return (*it).second;
      }
    }
    if (auto it = var_remap_.find(var); it != var_remap_.end()) {
      return (*it).second;
    }
    return StmtExprMutator::Mutate_(op, mode);
  }

  TensorVar RemapOrConvertFragmentTensor(const TensorVar &buffer) {
    if (auto it = buffer_remap_.find(buffer); it != buffer_remap_.end()) {
      return (*it).second;
    }
    if (IsFragmentBuffer(buffer)) {
      if (auto it = var_remap_.find(buffer); it != var_remap_.end()) {
        buffer_remap_.Set(buffer, (*it).second);
        all_buffer_remap_.Set(buffer, (*it).second);
        return (*it).second;
      }
      TensorType old_ty = buffer.ty();
      TensorType new_ty(old_ty->shape, old_ty->dtype,
                        runtime::MemoryScope::Get("local"),
                        old_ty->data_alignment, old_ty->layout, old_ty->loc);
      TensorVar new_buf(buffer->name, std::move(new_ty), buffer->loc);
      var_remap_.Set(buffer, new_buf);
      buffer_remap_.Set(buffer, new_buf);
      all_buffer_remap_.Set(buffer, new_buf);
      return new_buf;
    }
    return buffer;
  }

  UnchangedOr<Stmt> Mutate_(const BindObj *op, InplaceMode inplace_mode) final {
    if (const auto *call = op->value.as<CallObj>(); call != nullptr) {
      if (call->op.same_as(tirx::alloc_tensor_op())) {
        if (auto tv_opt = op->var.as<TensorVar>()) {
          const TensorVar &buffer = tv_opt.value();
          // MX scale-factor handles (shared.l0a.sf/.l0b.sf) never materialize
          // storage: scale-load lowering resolved accesses over the bound data
          // tile, so drop their allocations before storage planning sees them.
          if (IsL0SFBuffer(buffer)) {
            return Evaluate(IntImm::Int32(0), op->loc);
          }
          buffer_map_.insert({buffer, buffer});
          tensor_storage_dtype_.insert_or_assign(buffer.get(), buffer.dtype());
          TensorVar new_buf = RemapOrConvertFragmentTensor(buffer);
          if (!new_buf.same_as(buffer)) {
            return Bind(new_buf,
                        Call(new_buf.ty(), tirx::alloc_tensor_op(), call->args,
                             call->attrs, {new_buf.ty()}, call->loc),
                        op->loc);
          }
        }
        return StmtExprMutator::Mutate_(op, inplace_mode);
      }
      if (call->op.same_as(tirx::decl_tensor_op())) {
        if (auto tv_opt = op->var.as<TensorVar>()) {
          const TensorVar &buffer = tv_opt.value();
          buffer_map_.insert({buffer, buffer});
          if (!call->args.empty()) {
            if (auto backing_dtype =
                    ResolveBackingStorageDType(call->args[0])) {
              tensor_storage_dtype_.insert_or_assign(buffer.get(),
                                                     backing_dtype.value());
            } else {
              tensor_storage_dtype_.insert_or_assign(buffer.get(),
                                                     buffer.dtype());
            }
          }
          TensorVar new_buf = RemapOrConvertFragmentTensor(buffer);
          Array<Expr> new_args;
          new_args.reserve(call->args.size());
          bool args_changed = false;
          for (const Expr &arg : call->args) {
            Expr mutated =
                this->Mutate(arg, inplace_mode).ValueOrUnchanged(arg);
            if (!mutated.same_as(arg)) {
              args_changed = true;
            }
            new_args.push_back(std::move(mutated));
          }
          if (!new_buf.same_as(buffer) || args_changed) {
            return Bind(new_buf,
                        Call(new_buf.ty(), tirx::decl_tensor_op(),
                             std::move(new_args), call->attrs, {new_buf.ty()},
                             call->loc),
                        op->loc);
          }
          return Unchanged();
        }
        return StmtExprMutator::Mutate_(op, inplace_mode);
      }
    }

    if (auto prim_val = op->value.as<PrimExpr>()) {
      PrimExpr value = this->Mutate(prim_val.value(), inplace_mode)
                           .ValueOrUnchanged(prim_val.value());
      if (value.as<TensorLoadObj>() != nullptr) {
        bind_var_to_expr_.insert_or_assign(op->var, value);
      }
      if (SideEffect(value) <= CallEffectKind::kPure) {
        analyzer_->Bind(op->var, value, /*allow_override=*/true);
      }
      if (value.same_as(op->value)) {
        return Unchanged();
      }
      return Bind(op->var, std::move(value), op->loc);
    }

    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  UnchangedOr<Stmt> Mutate_(const AssertStmtObj *op,
                            InplaceMode inplace_mode) final {
    PrimExpr cond = this->Mutate(op->condition, inplace_mode)
                        .ValueOrUnchanged(op->condition);
    if (cond.ty().IsScalar() && IsBoolType(cond.ty()) &&
        SideEffect(cond) <= CallEffectKind::kPure && !prim::IsOne(cond)) {
      analyzer_->EnterConstraint(cond, /*assume_always=*/false);
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  UnchangedOr<Stmt> Mutate_(const EvaluateObj *op,
                            InplaceMode inplace_mode) final {
    Stmt stmt = GetRef<Stmt>(op);
    if (auto assume = GetAssumeAlwaysExpr(stmt)) {
      PrimExpr cond = this->Mutate(assume.value(), inplace_mode)
                          .ValueOrUnchanged(assume.value());
      if (cond.ty().IsScalar() && IsBoolType(cond.ty()) && !prim::IsOne(cond)) {
        analyzer_->EnterConstraint(cond, /*assume_always=*/true);
      }
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }
    if (auto assume = GetAssumeExprInEvaluateForm(stmt)) {
      PrimExpr cond = this->Mutate(assume.value(), inplace_mode)
                          .ValueOrUnchanged(assume.value());
      if (cond.ty().IsScalar() && IsBoolType(cond.ty()) && !prim::IsOne(cond)) {
        analyzer_->EnterConstraint(cond, /*assume_always=*/true);
      }
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }

    const CallObj *call = op->value.as<CallObj>();
    // Do not analyze call nodes to a global function.
    if (call != nullptr && call->op.as<GlobalVarObj>() != nullptr) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }

    auto tile_op = ParseOperator(GetRef<Stmt>(op), block_annotations_);
    if (!tile_op.defined()) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }

    if (auto gbs = tile_op.as<GemmBlockScaled>()) {
      ValidateL0SFGemm(gbs.value(), mx_sf_bindings_, analyzer_);
    }
    if (const auto *copy = tile_op.as<CopyNode>()) {
      Optional<PrimType> src_storage_dtype;
      if (copy->src.dtype().MatchesCode(DLDataTypeCode::kDLFloat4_e2m1fn)) {
        if (auto it = tensor_storage_dtype_.find(copy->src.get());
            it != tensor_storage_dtype_.end()) {
          src_storage_dtype = it->second;
        }
      }
      if (IsL0SFBuffer(copy->dst) || src_storage_dtype.has_value()) {
        AscendCopy bound_copy = tile_op.as<AscendCopyNode>()
                                    ? tile_op.as_or_throw<AscendCopy>()
                                    : AscendCopy(*copy);
        if (IsL0SFBuffer(copy->dst)) {
          auto bound = mx_sf_bindings_.Get(copy->dst);
          ICHECK(bound.has_value()) << "L0 SF copy has no allocation binding";
          Optional<TensorVar> data = bound.value().as<TensorVar>();
          if (!data.has_value()) {
            if (auto it = buffer_map_.find(bound.value());
                it != buffer_map_.end()) {
              data = it->second;
            }
          }
          ICHECK(data.has_value())
              << "L0 SF binding refers to an unavailable data allocation";
          bound_copy.CopyOnWrite()->mx_sf_data = data.value();
        }
        if (src_storage_dtype.has_value()) {
          bound_copy.CopyOnWrite()->src_storage_dtype =
              src_storage_dtype.value();
        }
        tile_op = std::move(bound_copy);
      }
    }

    Range thread_bounds = GetActiveThreadBounds();

    Map<Var, PrimExpr> bind_var_to_expr;
    for (const auto &[var, expr] : bind_var_to_expr_) {
      bind_var_to_expr.Set(var, expr);
    }

    AddWorkspaceCallback add_workspace_callback =
        [this](int num_elem, PrimType dtype) -> Expr {
      TensorType ws_ty({IntImm::Int32(num_elem)}, dtype,
                       runtime::MemoryScope::Get("shared.dyn"));
      TensorVar workspace("workspace", std::move(ws_ty));
      if (!workspace_stack_.empty()) {
        workspace_stack_.back().push_back(workspace);
      } else {
        workspace_stack_.emplace_back(Array<TensorVar>{workspace});
      }
      return Call(workspace.ty()->DataPtrType(), tl::access_ptr(),
                  {TensorLoad(workspace, {IntImm::Int32(0)}),
                   IntImm::Int32(num_elem), IntImm::Int32(kAccessReadWrite)});
    };

    AllocMBarrierCallback mbarrier_callback =
        [this](int arrive_count, std::optional<std::string> name) -> int {
      if (!mbarrier_buffer_.has_value()) {
        mbarrier_buffer_ =
            CreateMBarrierBuffer(name.value_or(injected_mbarrier_name_), 1);
      }
      int id = mbarrier_count_++;
      mbarrier_arrive_counts_.push_back(arrive_count);
      return id;
    };

    UpdateBarrierArriveCallback barrier_arrive_callback = [this](Var data_var,
                                                                 PrimExpr n) {
      barrier_arrive_updates_.insert_or_assign(std::move(data_var),
                                               std::move(n));
    };

    RequireSmemAlignmentCallback require_smem_alignment_callback =
        [this](Var data_var, int alignment) {
          String key = data_var->name;
          auto it = smem_alignment_map_.find(key);
          int64_t prev =
              it != smem_alignment_map_.end() ? IntImmVal((*it).second) : 0;
          if (alignment > prev) {
            smem_alignment_map_.Set(key, IntImm::Int32(alignment));
          }
        };

    LowerArgs lower_args;
    lower_args.target = target_;
    lower_args.thread_bounds = thread_bounds;
    lower_args.thread_index = CurrentThreadIndex();
    lower_args.layout_map = layout_map_;
    lower_args.buffer_remap = buffer_remap_;
    lower_args.bind_var_to_expr = std::move(bind_var_to_expr);
    lower_args.mbar_phase_expr = loop_mbar_phase_stack_.empty()
                                     ? PrimExpr(IntImm::Int32(0))
                                     : loop_mbar_phase_stack_.back();
    lower_args.mbarrier_buffer = &mbarrier_buffer_;
    lower_args.cluster_size = cluster_size_;
    lower_args.add_workspace = std::move(add_workspace_callback);
    lower_args.alloc_mbarrier = std::move(mbarrier_callback);
    lower_args.update_barrier_arrive = std::move(barrier_arrive_callback);
    lower_args.require_smem_alignment =
        std::move(require_smem_alignment_callback);
    lower_args.dtype_tags = dtype_tags_;

    Stmt lowered = tile_op->Lower(lower_args, analyzer_);
    StampSubtreeSpans(lowered, op->loc);
    return this->Mutate(lowered, inplace_mode).ValueOrUnchanged(lowered);
  }

  UnchangedOr<Stmt> Mutate_(const ForObj *op, InplaceMode inplace_mode) final {
    bool pushed_loop_mbar_phase = false;
    if (op->kind == ForKind::kDefault) {
      // Compiler-generated barriers are allocated per lowered tile-op site, so
      // their phase follows this loop's invocation count, not pipeline depth.
      PrimType loop_dtype = op->var.ty();
      PrimExpr loop_epoch =
          analyzer_->Simplify(tvm::floordiv(op->var - op->begin, op->step));
      PrimExpr phase = analyzer_->Simplify(
          tvm::floormod(loop_epoch, MakeConst(loop_dtype, 2)));
      loop_mbar_phase_stack_.push_back(phase);
      pushed_loop_mbar_phase = true;
    }

    AnalyzerContext lowering_analyzer = *analyzer_;
    For for_node = [&]() {
      auto scope = analyzer_->WithScope();
      analyzer_->Bind(op->var, Range(op->begin, op->end),
                      /*allow_override=*/true);
      return StmtExprMutator::Mutate_(op, inplace_mode)
          .ValueOrUnchanged(GetRef<Stmt>(op))
          .as_or_throw<For>();
    }();
    if (pushed_loop_mbar_phase) {
      loop_mbar_phase_stack_.pop_back();
    }

    if (op->kind != ForKind::kParallel) {
      return for_node.get() == op ? UnchangedOr<Stmt>(Unchanged())
                                  : UnchangedOr<Stmt>(std::move(for_node));
    }

    if (!op->annotations.count(attr::kParallelLoopLayout)) {
      return for_node.get() == op ? UnchangedOr<Stmt>(Unchanged())
                                  : UnchangedOr<Stmt>(std::move(for_node));
    }

    Fragment loop_layout =
        op->annotations.at(attr::kParallelLoopLayout).as_or_throw<Fragment>();
    Optional<PrimExpr> predicate = std::nullopt;
    if (auto pred_opt = op->annotations.Get(attr::kParallelLoopPredicate)) {
      predicate = pred_opt.value().as_or_throw<PrimExpr>();
    }
    bool require_padding_guard = false;
    if (auto padding_guard_anno =
            op->annotations.Get(attr::kParallelLoopRequiresPaddingGuard)) {
      if (auto b = padding_guard_anno.value().try_cast<bool>()) {
        require_padding_guard = *b;
      } else if (const auto *imm = padding_guard_anno.value().as<IntImmObj>()) {
        require_padding_guard = IntImmVal(imm) != 0;
      } else {
        LOG(WARNING) << "Loop annotation `"
                     << attr::kParallelLoopRequiresPaddingGuard
                     << "` expects Bool value (True/False), but got "
                     << padding_guard_anno.value().GetTypeKey()
                     << ". Ignore override.";
      }
    }

    For root = GetRef<For>(op);
    bool has_non_local_store = false;
    bool has_fragment_access = false;
    auto check_tensor_write = [&](const TensorVar &tv) {
      if (IsFragmentBuffer(tv)) {
        has_fragment_access = true;
      }
      if (!IsLocalBuffer(tv)) {
        has_non_local_store = true;
      }
    };

    ffi::StructuralWalk<ffi::WalkOrder::kPostOrder>(
        root,
        [&](const TensorLoadObj *load) -> ffi::Expected<ffi::WalkResult> {
          if (auto tv = load->source.as<TensorVar>()) {
            if (IsFragmentBuffer(tv.value())) {
              has_fragment_access = true;
            }
          }
          return ffi::WalkResult::Advance();
        },
        [&](const TensorStoreObj *store) -> ffi::Expected<ffi::WalkResult> {
          if (auto tv = store->dest.as<TensorVar>()) {
            check_tensor_write(tv.value());
          }
          return ffi::WalkResult::Advance();
        },
        [&](const CallObj *call) -> ffi::Expected<ffi::WalkResult> {
          if ((call->op.same_as(tl::access_ptr()) ||
               call->op.same_as(tirx::address_of_op())) &&
              !call->args.empty()) {
            if (auto var = ExtractPointerRootVar(call->args[0])) {
              if (auto tv = var.value().as<TensorVar>()) {
                check_tensor_write(tv.value());
              } else if (auto it = buffer_map_.find(var.value());
                         it != buffer_map_.end()) {
                check_tensor_write(it->second);
              }
            }
          }
          return ffi::WalkResult::Advance();
        });

    bool parallel_loop = has_non_local_store || has_fragment_access;

    Stmt lowered = LowerParallelLoop(
        for_node, loop_layout, CurrentThreadIndex(), &lowering_analyzer,
        layout_map_, predicate, parallel_loop, require_padding_guard, target_);

    // The shared pass runs CUDA's PTX cp.async injection here; Ascend has no
    // async-copy post-processing for lowered parallel loops.
    StampSubtreeSpans(lowered, op->loc);
    return lowered;
  }

  Range CurrentThreadBounds() const {
    if (!region_thread_scope_stack_.empty()) {
      return region_thread_scope_stack_.back().thread_bounds;
    }
    return ComputeThreadBounds(thread_binding_, *analyzer_);
  }

  // Logical thread index handed to lowering helpers: the real threadIdx.x
  // PrimVar when a launch_thread binding exists, otherwise constant 0 (e.g.
  // CPU serial launch). Never an unbound synthetic Var.
  PrimExpr CurrentThreadIndex() const {
    if (!region_thread_scope_stack_.empty()) {
      return region_thread_scope_stack_.back().thread_var;
    }
    if (thread_binding_.has_value()) {
      return thread_binding_.value();
    }
    return IntImm::Int32(0);
  }

  void RecordSafeValueAnnotations(const Map<String, Any> &annotations) {
    if (auto opt = annotations.Get(attr::kSafeValueMap)) {
      auto map = opt.value().as_or_throw<Map<Var, PrimExpr>>();
      for (const auto &[var, safe_value] : map) {
        safe_value_map_.Set(var, safe_value);
      }
    }
  }

  AnalyzerContext *analyzer_;
  Target target_;
  Map<String, Any> block_annotations_;
  // Allocation binding; SF handles and data remain separate logical storages.
  L0SFBindings mx_sf_bindings_;

  Map<Var, PrimExpr> safe_value_map_;
  Map<Var, String> dtype_tags_;
  LayoutMap layout_map_;
  LayoutMap layout_remap_;
  Map<TensorVar, TensorVar> buffer_remap_;
  Map<TensorVar, TensorVar> all_buffer_remap_;
  // Real threadIdx.x PrimVar of the enclosing launch_thread scope, when one
  // exists. Stays std::nullopt for targets without thread bindings (e.g. CPU).
  Optional<PrimVar> thread_binding_;
  std::vector<RegionThreadScope> region_thread_scope_stack_;
  size_t thread_block_size_{0};
  // Product of cluster_dims from block annotation (default 1).
  int cluster_size_{1};
  std::vector<Array<TensorVar>> workspace_stack_;
  int mbarrier_count_{0};
  std::vector<int> mbarrier_arrive_counts_;
  Optional<TensorVar> mbarrier_buffer_;
  std::vector<PrimExpr> loop_mbar_phase_stack_;
  bool is_ptx_{false};
  std::unordered_map<Var, PrimExpr, ObjectPtrHash, ObjectPtrEqual>
      bind_var_to_expr_;
  std::unordered_map<Var, TensorVar, ObjectPtrHash, ObjectPtrEqual> buffer_map_;
  std::unordered_set<const VarObj *> func_param_tensors_;
  std::unordered_map<const VarObj *, PrimType> tensor_storage_dtype_;
  Map<Var, TensorVar> var_remap_;
  bool has_tma_{false};
  bool in_tma_context_{false};
  std::unordered_map<Var, PrimExpr, ObjectPtrHash, ObjectPtrEqual>
      barrier_arrive_updates_;
  Map<String, IntImm> smem_alignment_map_;
};

} // namespace

namespace transform {

using namespace tirx::transform;

tvm::transform::Pass AscendLowerTileOp() {
  auto pass_func = [=](tirx::Function f, const IRModule &m,
                       const PassContext &ctx) {
    (void)m;
    (void)ctx;
    return LowerTileOpPass::Substitute(std::move(f));
  };
  return CreateFunctionPass(pass_func, 0, "tl.AscendLowerTileOp");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.AscendLowerTileOp", AscendLowerTileOp);
}
} // namespace transform

} // namespace ascend
} // namespace tl
} // namespace tvm
