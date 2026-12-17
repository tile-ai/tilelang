/*!
 * \file lower_tile_op.cc
 * \brief Lower the tile op for further codegen.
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
#include <tvm/runtime/memory_scope.h>
#include <tvm/sym/analyzer.h>
#include <tvm/target/target.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../layout/layout.h"
#include "../layout/utils.h"
#include "../op/builtin.h"
#include "../op/gemm.h"
#include "../op/gemm_sp.h"
#include "../op/operator.h"
#include "../op/reducer.h"
#include "../op/utils.h"
#include "../span_utils.h"
#include "common/access_ptr_utils.h"
#include "common/assume.h"
#include "common/attr.h"
#include "common/mbarrier.h"
#include "common/pipeline_utils.h"
#include "cuda/op/builtin.h"
#include "cuda/target_utils.h"
#include "loop_partition.h"
#include "lower_tile_op.h"
#include "op/tl_ops.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

#include "cuda/transform/ptx_async_copy_injector.h"

namespace tvm {
namespace tl {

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

TensorVar makeBufferWithLayout(const TensorVar &buffer, const Layout &layout,
                               Map<Var, TensorVar> &var_remap) {
  runtime::MemoryScope new_scope = IsFragmentBuffer(buffer)
                                       ? runtime::MemoryScope::Get("local")
                                       : buffer.scope();
  Array<PrimExpr> layout_shape = layout->OutputShape();
  Array<PrimExpr> output_shape = layout_shape;
  if (IsSharedBuffer(buffer)) {
    // A shared tile only carries a layout with compile-time extents: the
    // replication factor below, swizzles, TMA boxes and the shared-memory
    // budget all need constant sizes. Symbolic extents reach here both from
    // T.annotate_layout and from ops that infer shared layouts (scan), so the
    // check lives at the remap site rather than on the annotation path.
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
 * \brief Stamp required shared-memory byte alignments directly onto
 *        TensorType::data_alignment for alloc_tensor bindings and remap uses.
 */
class SmemAlignmentRewriter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static SeqStmt
  Apply(const SeqStmt &stmt,
        const std::unordered_map<const VarObj *, int> &req_alignments,
        Map<TensorVar, TensorVar> *out_remap) {
    if (req_alignments.empty()) {
      return stmt;
    }
    std::unordered_map<const VarObj *, const VarObj *> decl_root;
    std::unordered_map<const VarObj *, TensorVar> alloc_tvs;
    ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
        stmt, [&](const BindObj *op) -> ffi::Expected<ffi::WalkResult> {
          if (const auto *call = op->value.as<CallObj>()) {
            if (call->op.same_as(tirx::alloc_tensor_op())) {
              if (auto tv = op->var.as<TensorVar>()) {
                alloc_tvs.emplace(tv.value().get(), tv.value());
              }
            } else if (call->op.same_as(tirx::decl_tensor_op()) &&
                       !call->args.empty()) {
              if (auto root = ExtractPointerRootVar(call->args[0])) {
                const VarObj *r = root.value().get();
                if (auto it = decl_root.find(r); it != decl_root.end()) {
                  r = it->second;
                }
                decl_root.emplace(op->var.get(), r);
              }
            }
          }
          return ffi::WalkResult::Advance();
        });

    std::unordered_map<const VarObj *, int> resolved_align;
    for (const auto &[var, align] : req_alignments) {
      const VarObj *root = var;
      if (auto it = decl_root.find(root); it != decl_root.end()) {
        root = it->second;
      }
      int &slot = resolved_align[root];
      slot = std::max(slot, align);
    }

    std::unordered_map<const VarObj *, TensorVar> remap_by_ptr;
    for (const auto &[var, req_align] : resolved_align) {
      auto alloc_it = alloc_tvs.find(var);
      if (alloc_it == alloc_tvs.end()) {
        continue;
      }
      const TensorVar &old_tv = alloc_it->second;
      TensorType old_ty = old_tv.ty();
      if (req_align <= old_ty->data_alignment) {
        continue;
      }
      TensorType new_ty(old_ty->shape, old_ty->dtype, old_ty->scope, req_align,
                        old_ty->layout, old_ty->loc);
      TensorVar new_tv(old_tv->name, std::move(new_ty), old_tv->loc);
      remap_by_ptr.emplace(old_tv.get(), new_tv);
      if (out_remap != nullptr) {
        out_remap->Set(old_tv, new_tv);
      }
    }
    if (remap_by_ptr.empty()) {
      return stmt;
    }
    auto rewriter =
        ffi::make_object<SmemAlignmentRewriter>(std::move(remap_by_ptr));
    return rewriter->Mutate(stmt, InplaceMode::kDisallow)
        .ValueOrUnchanged(stmt);
  }

  explicit SmemAlignmentRewriter(
      std::unordered_map<const VarObj *, TensorVar> remap_by_ptr)
      : remap_by_ptr_(std::move(remap_by_ptr)) {}

private:
  UnchangedOr<Stmt> Mutate_(const BindObj *op, InplaceMode inplace_mode) final {
    if (const auto *call = op->value.as<CallObj>();
        call != nullptr && call->op.same_as(tirx::alloc_tensor_op())) {
      if (auto it = remap_by_ptr_.find(op->var.get());
          it != remap_by_ptr_.end()) {
        const TensorVar &new_tv = it->second;
        return Stmt(Bind(new_tv,
                         Call(new_tv.ty(), call->op, call->args, call->attrs,
                              {new_tv.ty()}, call->loc),
                         op->loc));
      }
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  UnchangedOr<Expr> Mutate_(const VarObj *op, InplaceMode inplace_mode) final {
    if (def_region_kind() == kTVMFFIDefRegionKindNone) {
      if (auto it = remap_by_ptr_.find(op); it != remap_by_ptr_.end()) {
        return Expr(it->second);
      }
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  std::unordered_map<const VarObj *, TensorVar> remap_by_ptr_;
};

/*!
 * \brief Rewrite buffer-keyed region annotations (safe_value_map,
 *        tl.dtype_tags) after buffer remapping.
 */
class RemapBufferRewriter : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  RemapBufferRewriter(Map<TensorVar, TensorVar> buffer_remap,
                      const LowerTileOpHooks *hooks)
      : remap_(std::move(buffer_remap)), hooks_(hooks) {
    for (const auto &[old_tv, new_tv] : remap_) {
      var_remap_.Set(old_tv, new_tv);
    }
  }

  static SeqStmt Substitute(const SeqStmt &stmt,
                            Map<TensorVar, TensorVar> buffer_remap,
                            const LowerTileOpHooks *hooks) {
    if (buffer_remap.empty()) {
      return stmt;
    }
    auto substituter =
        ffi::make_object<RemapBufferRewriter>(std::move(buffer_remap), hooks);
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

    if (hooks_ && hooks_->remap_storage_attrs) {
      Map<String, Any> dict = region->attrs->dict;
      if (hooks_->remap_storage_attrs(&dict, var_remap_, nullptr, false)) {
        return RegionStmt(region->op, region->args, region->body_params,
                          DictAttrs(std::move(dict)), region->body,
                          region->result_vars, region->loc);
      }
      return region.get() == op ? UnchangedOr<Stmt>(Unchanged())
                                : UnchangedOr<Stmt>(std::move(region));
    }

    bool attrs_updated = false;
    DictAttrs new_attrs = region->attrs;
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
  Map<Var, Var> var_remap_;
  const LowerTileOpHooks *hooks_;
};

/*!
 * \brief Walk the body to find the inner device "tilelang_root" kernel_root
 *        RegionStmt and inject the compiler-generated mbarrier allocation +
 *        barrier_init annotation.
 */
class RootBlockInjector : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  RootBlockInjector(TensorVar old_barrier_buf, TensorVar new_barrier_buf,
                    Array<PrimExpr> arrive_counts)
      : old_barrier_buf_(std::move(old_barrier_buf)),
        barrier_buf_(std::move(new_barrier_buf)),
        arrive_counts_(std::move(arrive_counts)) {}

  bool injected{false};

private:
  UnchangedOr<Expr> Mutate_(const VarObj *op, InplaceMode inplace_mode) final {
    if (op == old_barrier_buf_.get() &&
        !old_barrier_buf_.same_as(barrier_buf_)) {
      return Expr(barrier_buf_);
    }
    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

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
      new_seq.push_back(this->Mutate(s, inplace_mode).ValueOrUnchanged(s));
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

  TensorVar old_barrier_buf_;
  TensorVar barrier_buf_;
  Array<PrimExpr> arrive_counts_;
};

class LowerTileOpPass : public StmtExprMutator {
public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  LowerTileOpPass(AnalyzerContext *analyzer, Target target,
                  const LowerTileOpHooks *hooks)
      : analyzer_(analyzer), target_(std::move(target)), hooks_(hooks) {}

  static tirx::Function Substitute(tirx::Function f,
                                   const LowerTileOpHooks &hooks) {
    auto target = f->GetAttr<Target>(tvm::attr::kTarget);
    ICHECK(target.has_value())
        << "LowerTileOpPass: Require the target attribute";

    AnalyzerContext analyzer;
    auto substituter =
        ffi::make_object<LowerTileOpPass>(&analyzer, target.value(), &hooks);

    if (hooks.on_start) {
      hooks.on_start(f);
    }

    // Register tensor parameters for lookup and global-layout view binding.
    for (const Var &param : f->params) {
      if (auto tv = param.as<TensorVar>()) {
        substituter->buffer_map_.insert({tv.value(), tv.value()});
        substituter->func_param_tensors_.insert(tv.value().get());
        if (hooks.on_tensor_bind) {
          hooks.on_tensor_bind(tv.value(), std::nullopt);
        }
      }
    }

    // Seed dtype tags and cluster dims from Function attributes if present.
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
    substituter->PreCollectTensors(f->body);

    SeqStmt body = substituter->Mutate(f->body, InplaceMode::kDisallow)
                       .ValueOrUnchanged(f->body);
    for (const auto &[k, v] : substituter->buffer_remap_) {
      substituter->all_buffer_remap_.Set(k, v);
    }
    if (!substituter->smem_alignment_map_.empty()) {
      Map<TensorVar, TensorVar> aligned_remap;
      body = SmemAlignmentRewriter::Apply(
          body, substituter->smem_alignment_map_, &aligned_remap);
      if (!aligned_remap.empty()) {
        Map<TensorVar, TensorVar> composed_remap;
        for (const auto &[k, v] : substituter->all_buffer_remap_) {
          if (auto it = aligned_remap.find(v); it != aligned_remap.end()) {
            composed_remap.Set(k, (*it).second);
          } else {
            composed_remap.Set(k, v);
          }
        }
        for (const auto &[k, v] : aligned_remap) {
          composed_remap.Set(k, v);
        }
        substituter->all_buffer_remap_ = std::move(composed_remap);
        for (const auto &[old_tv, new_tv] : aligned_remap) {
          if (auto it = substituter->layout_remap_.find(old_tv);
              it != substituter->layout_remap_.end()) {
            Layout layout = (*it).second;
            substituter->layout_remap_.erase(old_tv);
            substituter->layout_remap_.Set(new_tv, std::move(layout));
          }
        }
      }
    }
    body = RemapBufferRewriter::Substitute(body, substituter->all_buffer_remap_,
                                           &hooks);
    body = LayoutRemapRewriter::Substitute(body, substituter->layout_remap_);
    f.CopyOnWrite()->body = std::move(body);

    // Keep Function-level attrs synchronized with remapped TensorVars.
    if (!substituter->all_buffer_remap_.empty() && f->attrs.defined()) {
      if (hooks.remap_storage_attrs) {
        Map<Var, Var> storage_remap;
        for (const auto &[old_tv, new_tv] : substituter->all_buffer_remap_) {
          storage_remap.Set(old_tv, new_tv);
        }
        Map<String, Any> dict = f->attrs->dict;
        if (hooks.remap_storage_attrs(&dict, storage_remap,
                                      &substituter->func_param_tensors_,
                                      /*is_kernel_root=*/false)) {
          f.CopyOnWrite()->attrs = DictAttrs(std::move(dict));
        }
      } else if (auto tags_opt = f->GetAttr<Map<Var, String>>(kDtypeTagsAttr)) {
        Map<Var, String> remapped_tags =
            RemapVarKeyedMap(tags_opt.value(), substituter->all_buffer_remap_);
        f = WithAttr(std::move(f), kDtypeTagsAttr, std::move(remapped_tags));
      }
    }

    // Record whether TMA was actually used as a Function attribute so later
    // phases (OptimizeForTarget) can choose the right pass pipeline.
    f = WithAttr(std::move(f), kHasTMA, substituter->has_tma_);

    // If any tile ops allocated mbarriers, inject their barrier tensor into
    // the tilelang_root RegionStmt.
    if (substituter->mbarrier_count_ > 0) {
      ICHECK(substituter->mbarrier_buffer_.has_value())
          << "mbarrier_buffer_ must have been created by alloc_mbarrier "
             "callback";
      TensorVar old_mbar_buf = substituter->mbarrier_buffer_.value();
      TensorType old_mbar_ty = old_mbar_buf.ty();
      TensorType new_mbar_ty({IntImm::Int32(substituter->mbarrier_count_)},
                             old_mbar_ty->dtype, old_mbar_ty->scope,
                             old_mbar_ty->data_alignment, std::nullopt,
                             old_mbar_ty->loc);
      TensorVar mbar_buf =
          substituter->mbarrier_count_ == 1
              ? old_mbar_buf
              : TensorVar(old_mbar_buf->name, new_mbar_ty, old_mbar_buf->loc);

      Array<PrimExpr> counts;
      counts.reserve(substituter->mbarrier_count_);
      for (int c : substituter->mbarrier_arrive_counts_) {
        counts.push_back(IntImm::Int32(c));
      }

      auto injector = ffi::make_object<RootBlockInjector>(
          old_mbar_buf, mbar_buf, std::move(counts));
      SeqStmt injected_body = injector->Mutate(f->body, InplaceMode::kDisallow)
                                  .ValueOrUnchanged(f->body);
      ICHECK(injector->injected)
          << "Failed to find root kernel_root RegionStmt for barrier injection";
      f.CopyOnWrite()->body = std::move(injected_body);
    }

    return f;
  }

private:
  void PreCollectTensors(const SeqStmt &body) {
    ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
        body, [&](const BindObj *bind) -> ffi::Expected<ffi::WalkResult> {
          if (const auto *call = bind->value.as<CallObj>();
              call != nullptr && (call->op.same_as(tirx::alloc_tensor_op()) ||
                                  call->op.same_as(tirx::decl_tensor_op()))) {
            if (auto tv = bind->var.as<TensorVar>()) {
              buffer_map_.insert({tv.value(), tv.value()});
              if (hooks_->on_tensor_bind) {
                Optional<Expr> ptr_arg =
                    (call->op.same_as(tirx::decl_tensor_op()) &&
                     !call->args.empty())
                        ? Optional<Expr>(call->args[0])
                        : std::nullopt;
                hooks_->on_tensor_bind(tv.value(), ptr_arg);
              }
            }
          }
          return ffi::WalkResult::Advance();
        });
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

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                            InplaceMode inplace_mode) final {
    // Handle launch_thread and grid_launch thread/block bindings.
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
            if (auto ext_val = AsConstInt(extent)) {
              thread_block_size_ = static_cast<size_t>(*ext_val);
            }
            if (!region_thread_scope_stack_.empty()) {
              updated_region_scope = true;
              prev_scope_var = region_thread_scope_stack_.back().first;
              prev_scope_bounds = region_thread_scope_stack_.back().second;
              region_thread_scope_stack_.back().first = bound_var;
              region_thread_scope_stack_.back().second =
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
        region_thread_scope_stack_.back().first = prev_scope_var;
        region_thread_scope_stack_.back().second = prev_scope_bounds;
      }
      thread_binding_ = std::move(prev_thread_binding);
      thread_block_size_ = prev_thread_block_size;
      return res;
    }

    DictAttrs attrs = op->attrs.defined() ? op->attrs : DictAttrs();
    const bool is_kernel_root = IsKernelRootRegion(op);
    if (is_kernel_root && hooks_->validate_kernel_root) {
      hooks_->validate_kernel_root(op);
    }
    std::optional<std::pair<PrimVar, Range>> region_scope;
    if (hooks_->get_region_thread_scope) {
      region_scope = hooks_->get_region_thread_scope(op);
    }
    const bool has_region_meta = region_scope.has_value() ||
                                 attrs->dict.count(attr::kLayoutMap) ||
                                 attrs->dict.count(attr::kSafeValueMap) ||
                                 attrs->dict.count(kDtypeTagsAttr) ||
                                 attrs->dict.count("cluster_dims") ||
                                 (hooks_->has_backend_region_meta &&
                                  hooks_->has_backend_region_meta(attrs));
    if (!is_kernel_root && !has_region_meta) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }

    // Save enclosing scope state.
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
    if (region_scope.has_value()) {
      saved_thread_var = thread_binding_;
      region_thread_scope_stack_.push_back(std::move(*region_scope));
      pushed_region_scope = true;
    }

    if (is_kernel_root) {
      block_annotations_ = attrs->dict;
    } else {
      for (const auto &[k, v] : attrs->dict) {
        block_annotations_.Set(k, v);
      }
    }

    // Pre-collect tensors allocated or declared inside this block so access_ptr
    // / parallel-loop scans can resolve every TensorVar in scope.
    PreCollectTensors(op->body);

    // Record safe_value_map annotations.
    RecordSafeValueAnnotations(attrs->dict);
    if (!safe_value_map_.empty()) {
      block_annotations_.Set(attr::kSafeValueMap, safe_value_map_);
    } else {
      block_annotations_.erase(attr::kSafeValueMap);
    }

    // Merge tl.dtype_tags from region attrs and propagate to
    // block_annotations_.
    if (auto tags_opt = attrs->dict.Get(kDtypeTagsAttr)) {
      if (auto region_tags = tags_opt.value().try_cast<Map<Var, String>>()) {
        for (const auto &[var, tag] : region_tags.value()) {
          dtype_tags_.Set(var, tag);
        }
      }
    }
    if (!dtype_tags_.empty()) {
      block_annotations_.Set(kDtypeTagsAttr, dtype_tags_);
    }

    // Extract layout_map and prepare remapped TensorVars.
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
        // If a function-parameter tensor received a layout, materialize a
        // decl_tensor view so the remapped TensorVar has an SSA definition.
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
      // Attach any workspaces requested within this block (and any parameter
      // decl_tensor views) at the start of the region body.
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

      // Apply arrive-count overrides before LowerSharedBarrier consumes them.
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

    if (hooks_->post_process_region_attrs) {
      Map<String, Any> dict = new_attrs->dict;
      if (hooks_->post_process_region_attrs(&dict)) {
        new_attrs = DictAttrs(std::move(dict));
        attrs_updated = true;
      }
    }

    if (hooks_->remap_storage_attrs && !var_remap_.empty()) {
      Map<Var, Var> storage_remap;
      for (const auto &[old_var, new_tv] : var_remap_) {
        storage_remap.Set(old_var, new_tv);
      }
      Map<String, Any> dict = new_attrs->dict;
      if (hooks_->remap_storage_attrs(&dict, storage_remap,
                                      &func_param_tensors_, is_kernel_root)) {
        new_attrs = DictAttrs(std::move(dict));
        attrs_updated = true;
      }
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

  struct AccessPtrResult {
    Expr expr{UnsafeInit{}};
    bool rewritten{false};
  };

  static Type RemapAccessPtrType(const Type &orig_ty, const TensorVar &old_tv,
                                 const TensorVar &new_tv) {
    const auto *ptr = orig_ty.as<PtrTypeObj>();
    if (!ptr) {
      return orig_ty;
    }
    if (auto elem = ptr->element_type.as<PrimType>();
        elem.has_value() && elem->IsVoid()) {
      return new_tv.ty()->DataPtrType();
    }
    if (ffi::StructuralEqual()(orig_ty, old_tv.ty()->DataPtrType())) {
      return new_tv.ty()->DataPtrType();
    }
    if (ptr->scope == new_tv.scope()) {
      return orig_ty;
    }
    return PtrType(ptr->element_type, new_tv.scope());
  }

  Expr MutatePointerOffsetsOnly(const Expr &expr, InplaceMode inplace_mode) {
    const auto *call = expr.as<CallObj>();
    if (!call) {
      return expr;
    }
    if ((call->op.same_as(tirx::ptr_byte_offset_op()) ||
         call->op.same_as(tirx::handle_add_byte_offset_op())) &&
        call->args.size() == 2U) {
      Expr new_base = MutatePointerOffsetsOnly(call->args[0], inplace_mode);
      Expr new_off = this->Mutate(call->args[1], inplace_mode)
                         .ValueOrUnchanged(call->args[1]);
      if (new_base.same_as(call->args[0]) && new_off.same_as(call->args[1])) {
        return expr;
      }
      return Call(call->ty, call->op, {std::move(new_base), std::move(new_off)},
                  call->attrs, call->ty_args, call->loc);
    }
    if (call->op.same_as(tirx::reinterpret_op()) && call->args.size() == 1U) {
      Expr new_inner = MutatePointerOffsetsOnly(call->args[0], inplace_mode);
      if (new_inner.same_as(call->args[0])) {
        return expr;
      }
      return Call(call->ty, call->op, {std::move(new_inner)}, call->attrs,
                  call->ty_args, call->loc);
    }
    return expr;
  }

  Expr MakeLinearTmaBasePtr(const TensorVar &old_buf, const TensorVar &new_buf,
                            const Array<PrimExpr> &indices, const Type &ptr_ty,
                            const Location &loc) {
    PrimType idx_ty = old_buf.ty()->DefaultIndexType();
    for (const PrimExpr &idx : indices) {
      if (idx.ty().bits() > idx_ty.bits()) {
        idx_ty = idx.ty();
      }
    }
    auto cast_idx = [&](const PrimExpr &e) -> PrimExpr {
      return e.ty() == idx_ty ? e : prim::cast(e, idx_ty);
    };
    PrimExpr elem_offset = MakeZero(idx_ty);
    if (auto matched = tirx::MatchShapeStridePattern(old_buf.ty())) {
      Array<PrimExpr> strides = matched.value().get<1>();
      elem_offset = cast_idx(matched.value().get<2>());
      for (size_t i = 0; i < indices.size(); ++i) {
        elem_offset = elem_offset + cast_idx(indices[i]) * cast_idx(strides[i]);
      }
    } else {
      Array<PrimExpr> old_shape = old_buf.shape();
      PrimExpr stride = MakeConst(idx_ty, 1);
      for (size_t i = indices.size(); i > 0; --i) {
        elem_offset = elem_offset + cast_idx(indices[i - 1]) * stride;
        stride = stride * cast_idx(old_shape[i - 1]);
      }
    }
    PrimExpr byte_offset = analyzer_->Simplify(ElemOffsetToByteOffset(
        analyzer_->Simplify(elem_offset), old_buf.dtype()));
    return MakePtrByteOffset(ptr_ty, new_buf.data(), std::move(byte_offset),
                             loc);
  }

  AccessPtrResult
  HandleAccessPtrAndOffset(const Expr &access_ptr,
                           const Optional<PrimExpr> &offset = std::nullopt,
                           const Optional<PrimExpr> &l0_pitch = std::nullopt) {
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
      Array<PrimExpr> indices = load->indices;
      Array<PrimExpr> old_shape = buf.shape();

      TensorVar remap_key = FindRemapBuffer(buf).value_or(buf);
      Optional<Layout> layout = FindLayout(remap_key);
      if (!layout.has_value() || !buffer_map_.count(remap_key)) {
        return result;
      }
      if (buffer_remap_.count(remap_key) &&
          buffer_remap_[remap_key].same_as(buf) && !remap_key.same_as(buf)) {
        layout_remap_.Set(buf, layout.value());
        return result;
      }

      ICHECK_EQ(indices.size(), old_shape.size())
          << "Indices size and shape size must match for general N-dimensional "
             "buffer, got indices size: "
          << indices.size() << " and shape size: " << old_shape.size();

      TensorVar new_buffer =
          buffer_remap_.count(remap_key) ? buffer_remap_[remap_key] : buf;
      Array<PrimExpr> new_shape = new_buffer.shape();
      Type new_ret_ty =
          RemapAccessPtrType(access_ptr_call->ty, remap_key, new_buffer);

      if (in_tma_context_) {
        if (buffer_remap_.count(remap_key)) {
          layout_remap_.Set(new_buffer, layout.value());
        }
        result.rewritten = true;
        if (CanProveShapeEqual(old_shape, new_shape, analyzer_)) {
          Array<Expr> new_args = {TensorLoad(new_buffer, indices, load->loc)};
          result.expr = Call(new_ret_ty, access_ptr_call->op,
                             std::move(new_args), access_ptr_call->attrs,
                             access_ptr_call->ty_args, access_ptr_call->loc);
        } else {
          result.expr = MakeLinearTmaBasePtr(buf, new_buffer, indices,
                                             new_ret_ty, load->loc);
        }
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
      // tl.access_ptr format: (base, extent, rw_mask)
      ICHECK_EQ(access_ptr_call->args.size(), 3U)
          << "tl.access_ptr expects 3 args: (base, extent, rw_mask)";
      Expr extent = access_ptr_call->args[1];
      Expr rw_mask = access_ptr_call->args[2];

      // Form 1: base is TensorLoad (or a bind var resolving to TensorLoad).
      Optional<PrimExpr> resolved = ResolveBufferLoad(access_ptr_call->args[0]);
      if (resolved.has_value() &&
          resolved.value().as<TensorLoadObj>() != nullptr) {
        PrimExpr load_expr = resolved.value();
        if (!load_expr.same_as(access_ptr_call->args[0])) {
          Array<Expr> new_args = access_ptr_call->args;
          new_args.Set(0, load_expr);
          access_ptr_call =
              Call(access_ptr_call->ty, access_ptr_call->op,
                   std::move(new_args), access_ptr_call->attrs,
                   access_ptr_call->ty_args, access_ptr_call->loc);
        }

        TensorLoad load = access_ptr_call->args[0].as_or_throw<TensorLoad>();
        TensorVar buf = load->source.as_or_throw<TensorVar>();
        Array<PrimExpr> indices = load->indices;
        Array<PrimExpr> old_shape = buf.shape();

        TensorVar remap_key = FindRemapBuffer(buf).value_or(buf);
        Optional<Layout> layout = FindLayout(remap_key);
        bool already_remapped = buffer_remap_.count(remap_key) &&
                                buffer_remap_[remap_key].same_as(buf) &&
                                !remap_key.same_as(buf);
        if (already_remapped || !layout.has_value() ||
            !buffer_map_.count(remap_key)) {
          if (already_remapped && layout.has_value()) {
            layout_remap_.Set(buf, layout.value());
          }
          if (l0_pitch.has_value() && hooks_->rewrite_pitched_access_ptr) {
            Type ret_ty = access_ptr_call->ty.as<PtrTypeObj>() != nullptr
                              ? Type(buf.ty()->DataPtrType())
                              : access_ptr_call->ty;
            result.rewritten = true;
            result.expr = hooks_->rewrite_pitched_access_ptr(
                buf, indices, l0_pitch.value(), extent, rw_mask, ret_ty,
                access_ptr_call->loc, analyzer_);
          }
          return result;
        }

        ICHECK_EQ(indices.size(), old_shape.size())
            << "Indices size and shape size must match for general "
               "N-dimensional buffer, got indices size: "
            << indices.size() << " and shape size: " << old_shape.size();

        TensorVar new_buffer =
            buffer_remap_.count(remap_key) ? buffer_remap_[remap_key] : buf;
        Array<PrimExpr> new_shape = new_buffer.shape();
        Type new_ret_ty =
            RemapAccessPtrType(access_ptr_call->ty, remap_key, new_buffer);

        if (in_tma_context_) {
          Expr new_base = CanProveShapeEqual(old_shape, new_shape, analyzer_)
                              ? Expr(TensorLoad(new_buffer, indices, load->loc))
                              : MakeLinearTmaBasePtr(buf, new_buffer, indices,
                                                     new_ret_ty, load->loc);
          Array<Expr> new_args = {std::move(new_base), extent, rw_mask};
          if (buffer_remap_.count(remap_key)) {
            layout_remap_.Set(new_buffer, layout.value());
          }
          result.rewritten = true;
          result.expr = Call(new_ret_ty, access_ptr_call->op,
                             std::move(new_args), access_ptr_call->attrs,
                             access_ptr_call->ty_args, access_ptr_call->loc);
          return result;
        }

        Array<PrimExpr> new_indices = RemapAccessIndices(
            indices, old_shape, new_shape, layout.value(), offset);
        if (buffer_remap_.count(remap_key)) {
          layout_remap_.Set(new_buffer, layout.value());
        }
        if (l0_pitch.has_value() && hooks_->rewrite_pitched_access_ptr) {
          result.rewritten = true;
          result.expr = hooks_->rewrite_pitched_access_ptr(
              new_buffer, new_indices, l0_pitch.value(), extent, rw_mask,
              new_ret_ty, access_ptr_call->loc, analyzer_);
          return result;
        }
        Array<Expr> new_args = {
            TensorLoad(new_buffer, std::move(new_indices), load->loc), extent,
            rw_mask};
        result.rewritten = true;
        result.expr = Call(new_ret_ty, access_ptr_call->op, std::move(new_args),
                           access_ptr_call->attrs, access_ptr_call->ty_args,
                           access_ptr_call->loc);
        return result;
      }

      // Form 2: base is a native pointer expression (tensor_data_ptr,
      // ptr_byte_offset, handle_add_byte_offset, reinterpret, or Var).
      UnpackedPointerExpr unpacked =
          UnpackPointerExpr(access_ptr_call->args[0]);
      if (!unpacked.var.has_value()) {
        return result;
      }
      Var buffer_var = unpacked.var.value();
      Optional<TensorVar> buf_opt;
      if (auto tv = buffer_var.as<TensorVar>()) {
        buf_opt = tv.value();
      } else if (auto it = buffer_map_.find(buffer_var);
                 it != buffer_map_.end()) {
        buf_opt = it->second;
      } else if (auto it2 = var_remap_.find(buffer_var);
                 it2 != var_remap_.end()) {
        buf_opt = (*it2).second;
      }
      if (!buf_opt.has_value()) {
        return result;
      }
      TensorVar buf = buf_opt.value();
      TensorVar remap_key = FindRemapBuffer(buf).value_or(buf);
      Optional<Layout> layout = FindLayout(remap_key);
      if (!layout.has_value() || !buffer_map_.count(remap_key)) {
        return result;
      }
      if (buffer_remap_.count(remap_key) &&
          buffer_remap_[remap_key].same_as(buf) && !remap_key.same_as(buf)) {
        layout_remap_.Set(buf, layout.value());
        return result;
      }

      TensorVar original_buffer = remap_key;
      TensorVar new_buffer =
          buffer_remap_.count(remap_key) ? buffer_remap_[remap_key] : buf;
      Type new_ret_ty =
          RemapAccessPtrType(access_ptr_call->ty, original_buffer, new_buffer);

      // In TMA context, swizzle is encoded in TMA descriptor parameters
      // rather than in memory indices, so only swap the buffer and preserve
      // byte_offset.
      if (in_tma_context_) {
        Expr new_base = MakePtrByteOffset(new_ret_ty, new_buffer.data(),
                                          unpacked.byte_offset,
                                          access_ptr_call->args[0]->loc);
        if (buffer_remap_.count(remap_key)) {
          layout_remap_.Set(new_buffer, layout.value());
        }
        result.rewritten = true;
        result.expr =
            Call(new_ret_ty, access_ptr_call->op,
                 {std::move(new_base), extent, rw_mask}, access_ptr_call->attrs,
                 access_ptr_call->ty_args, access_ptr_call->loc);
        return result;
      }

      PrimType access_dtype =
          GetPtrElementPrimType(new_ret_ty).value_or(original_buffer.dtype());
      if (access_dtype.IsVoid()) {
        access_dtype = original_buffer.dtype();
      }
      int buffer_bits =
          original_buffer.dtype().bits() * original_buffer.dtype().lanes();
      int access_bits = access_dtype.bits() * access_dtype.lanes();
      PrimExpr elem_offset =
          unpacked.has_byte_offset
              ? analyzer_->Simplify(
                    ByteOffsetToElemOffset(unpacked.byte_offset, access_dtype))
              : MakeZero(original_buffer.ty()->DefaultIndexType());
      if (offset.has_value()) {
        elem_offset =
            analyzer_->Simplify(AddByteOffsets(elem_offset, offset.value()));
      }
      Array<PrimExpr> old_shape = original_buffer.shape();
      Array<PrimExpr> new_shape = new_buffer.shape();
      Layout access_layout = layout.value();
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
        access_layout = layout.value()->Reshape(old_shape, analyzer_,
                                                IntImm::Int32(buffer_bits),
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
      if (buffer_remap_.count(remap_key)) {
        layout_remap_.Set(new_buffer, layout.value());
      }

      if (l0_pitch.has_value() && hooks_->rewrite_pitched_access_ptr) {
        result.rewritten = true;
        result.expr = hooks_->rewrite_pitched_access_ptr(
            new_buffer, forward_indices, l0_pitch.value(), extent, rw_mask,
            new_ret_ty, access_ptr_call->loc, analyzer_);
        return result;
      }

      if (access_bits != buffer_bits) {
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
        PrimExpr new_byte_off = analyzer_->Simplify(ElemOffsetToByteOffset(
            analyzer_->Simplify(new_offset), access_dtype));
        Expr new_base =
            MakePtrByteOffset(new_ret_ty, new_buffer.data(),
                              std::move(new_byte_off), access_ptr_call->loc);
        result.rewritten = true;
        result.expr =
            Call(new_ret_ty, access_ptr_call->op,
                 {std::move(new_base), extent, rw_mask}, access_ptr_call->attrs,
                 access_ptr_call->ty_args, access_ptr_call->loc);
        return result;
      }

      TensorLoad new_load(new_buffer, std::move(forward_indices),
                          access_ptr_call->args[0]->loc);
      result.rewritten = true;
      result.expr =
          Call(new_ret_ty, access_ptr_call->op,
               {std::move(new_load), extent, rw_mask}, access_ptr_call->attrs,
               access_ptr_call->ty_args, access_ptr_call->loc);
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

  UnchangedOr<Expr>
  MutateAccessPtrCall(const CallObj *op, InplaceMode inplace_mode,
                      const Optional<PrimExpr> &l0_pitch = std::nullopt) {
    ICHECK_EQ(op->args.size(), 3U)
        << "tl.access_ptr expects 3 args: (base, extent, rw_mask)";
    Expr orig_base = op->args[0];
    Expr new_extent =
        this->Mutate(op->args[1], inplace_mode).ValueOrUnchanged(op->args[1]);
    Expr new_rw_mask =
        this->Mutate(op->args[2], inplace_mode).ValueOrUnchanged(op->args[2]);

    Expr base_sub_mutated = orig_base;
    if (const auto *load = orig_base.as<TensorLoadObj>()) {
      Array<PrimExpr> new_indices;
      new_indices.reserve(load->indices.size());
      bool indices_changed = false;
      for (const PrimExpr &idx : load->indices) {
        PrimExpr mutated =
            this->Mutate(idx, inplace_mode).ValueOrUnchanged(idx);
        if (!mutated.same_as(idx)) {
          indices_changed = true;
        }
        new_indices.push_back(std::move(mutated));
      }
      if (indices_changed) {
        base_sub_mutated =
            TensorLoad(load->source, std::move(new_indices), load->loc);
      }
    } else {
      base_sub_mutated = MutatePointerOffsetsOnly(orig_base, inplace_mode);
    }

    Call candidate =
        (base_sub_mutated.same_as(orig_base) &&
         new_extent.same_as(op->args[1]) && new_rw_mask.same_as(op->args[2]))
            ? GetRef<Call>(op)
            : Call(op->ty, op->op, {base_sub_mutated, new_extent, new_rw_mask},
                   op->attrs, op->ty_args, op->loc);

    AccessPtrResult new_access_ptr =
        HandleAccessPtrAndOffset(candidate, std::nullopt, l0_pitch);
    if (new_access_ptr.rewritten) {
      return new_access_ptr.expr;
    }

    // Not layout-rewritten (either no layout or already remapped).
    // Still apply non-layout buffer_remap_ / var_remap_ (e.g. local.fragment
    // -> local) when the base buffer is an unremapped key.
    if (const auto *load = base_sub_mutated.as<TensorLoadObj>()) {
      if (auto tv_opt = load->source.as<TensorVar>()) {
        if (auto it = buffer_remap_.find(tv_opt.value());
            it != buffer_remap_.end()) {
          TensorVar new_buf = (*it).second;
          Type new_ret_ty =
              RemapAccessPtrType(candidate->ty, tv_opt.value(), new_buf);
          TensorLoad new_load(new_buf, load->indices, load->loc);
          return Call(std::move(new_ret_ty), candidate->op,
                      {std::move(new_load), new_extent, new_rw_mask},
                      candidate->attrs, candidate->ty_args, candidate->loc);
        }
      }
    } else {
      UnpackedPointerExpr unpacked = UnpackPointerExpr(base_sub_mutated);
      if (!unpacked.var.has_value()) {
        Expr final_base =
            this->Mutate(orig_base, inplace_mode).ValueOrUnchanged(orig_base);
        if (!final_base.same_as(orig_base)) {
          return Call(candidate->ty, candidate->op,
                      {std::move(final_base), new_extent, new_rw_mask},
                      candidate->attrs, candidate->ty_args, candidate->loc);
        }
      } else {
        Optional<TensorVar> remapped_tv;
        Optional<TensorVar> orig_tv;
        if (auto tv_opt = unpacked.var.value().as<TensorVar>()) {
          if (auto it = buffer_remap_.find(tv_opt.value());
              it != buffer_remap_.end()) {
            orig_tv = tv_opt.value();
            remapped_tv = (*it).second;
          }
        }
        if (!remapped_tv.has_value()) {
          if (auto it = var_remap_.find(unpacked.var.value());
              it != var_remap_.end()) {
            remapped_tv = (*it).second;
          }
        }
        if (remapped_tv.has_value()) {
          Type new_ret_ty =
              orig_tv.has_value()
                  ? RemapAccessPtrType(candidate->ty, orig_tv.value(),
                                       remapped_tv.value())
                  : candidate->ty;
          Expr final_base =
              MakePtrByteOffset(new_ret_ty, remapped_tv.value().data(),
                                unpacked.byte_offset, orig_base->loc);
          return Call(std::move(new_ret_ty), candidate->op,
                      {std::move(final_base), new_extent, new_rw_mask},
                      candidate->attrs, candidate->ty_args, candidate->loc);
        }
      }
    }

    return candidate.get() == op ? UnchangedOr<Expr>(Unchanged())
                                 : UnchangedOr<Expr>(std::move(candidate));
  }

  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode inplace_mode) final {
    if (hooks_->is_pitched_l0_load && hooks_->is_pitched_l0_load(op->op) &&
        op->args.size() >= 8U) {
      if (const auto *dst_ptr_call = op->args[0].as<CallObj>();
          dst_ptr_call != nullptr &&
          dst_ptr_call->op.same_as(tl::access_ptr()) &&
          dst_ptr_call->args.size() == 3U) {
        Array<Expr> new_args;
        new_args.reserve(op->args.size());
        new_args.push_back(op->args[0]);
        bool changed = false;
        for (size_t i = 1; i < op->args.size(); ++i) {
          Expr arg = this->Mutate(op->args[i], inplace_mode)
                         .ValueOrUnchanged(op->args[i]);
          if (!arg.same_as(op->args[i])) {
            changed = true;
          }
          new_args.push_back(std::move(arg));
        }
        Optional<PrimExpr> l0_pitch = new_args[7].as<PrimExpr>();
        Expr new_dst = MutateAccessPtrCall(dst_ptr_call, inplace_mode, l0_pitch)
                           .ValueOrUnchanged(op->args[0]);
        if (!new_dst.same_as(op->args[0])) {
          changed = true;
          new_args.Set(0, std::move(new_dst));
        }
        if (!changed) {
          return Unchanged();
        }
        return Call(op->ty, op->op, std::move(new_args), op->attrs, op->ty_args,
                    op->loc);
      }
    }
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

    // Keep tensor_data_ptr result pointer type synchronized when its TensorVar
    // changes storage scope (e.g. local.fragment -> local).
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

    if (op->op.same_as(tirx::ptr_byte_offset_op()) && op->args.size() == 2U) {
      Expr new_base =
          this->Mutate(op->args[0], inplace_mode).ValueOrUnchanged(op->args[0]);
      Expr new_off =
          this->Mutate(op->args[1], inplace_mode).ValueOrUnchanged(op->args[1]);
      Type new_ty = op->ty;
      if (const auto *old_ptr = op->ty.as<PtrTypeObj>()) {
        if (const auto *base_ptr = new_base->ty.as<PtrTypeObj>()) {
          if (old_ptr->scope != base_ptr->scope) {
            new_ty = PtrType(old_ptr->element_type, base_ptr->scope);
          }
        }
      }
      if (new_base.same_as(op->args[0]) && new_off.same_as(op->args[1]) &&
          new_ty.same_as(op->ty)) {
        return Unchanged();
      }
      return MakePtrByteOffset(new_ty, std::move(new_base),
                               new_off.as_or_throw<PrimExpr>(), op->loc);
    }

    // Handle tl::ptx_ldmatrix and tl::ptx_stmatrix.
    if (op->op.same_as(tl::ptx_ldmatrix()) ||
        op->op.same_as(tl::ptx_stmatrix())) {
      is_ptx_ = true;
      Call call = StmtExprMutator::Mutate_(op, inplace_mode)
                      .ValueOrUnchanged(GetRef<Expr>(op))
                      .as_or_throw<Call>();
      is_ptx_ = false;
      ICHECK_GE(call->args.size(), 3U);
      RewritePTXAccessArg(call, /*ptr_arg_idx=*/2U, std::nullopt);
      return call;
    }

    // Handle tl::mma_store.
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

    // Handle standalone tl::access_ptr calls BEFORE recursing via
    // StmtExprMutator::Mutate_ so Mutate_(TensorLoadObj) / Mutate_(VarObj) do
    // not remap args[0] a first time before HandleAccessPtrAndOffset remaps it
    // (or respects in_tma_context_).
    if (op->op.same_as(tl::access_ptr()) && op->args.size() == 3U) {
      return MutateAccessPtrCall(op, inplace_mode);
    }

    return StmtExprMutator::Mutate_(op, inplace_mode);
  }

  UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                InplaceMode inplace_mode) final {
    // Mutate indices only; do NOT let Mutate_(VarObj) rewrite op->source
    // before we inspect buffer_remap_ and apply layout->Forward(indices).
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
    // Mutate indices and value only; do NOT rewrite op->dest before checking
    // buffer_remap_ and applying layout->Forward(indices).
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
          if (hooks_->should_drop_alloc && hooks_->should_drop_alloc(buffer)) {
            return Evaluate(IntImm::Int32(0), op->loc);
          }
          buffer_map_.insert({buffer, buffer});
          if (hooks_->on_tensor_bind) {
            hooks_->on_tensor_bind(buffer, std::nullopt);
          }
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
          if (hooks_->on_tensor_bind) {
            Optional<Expr> ptr_arg = !call->args.empty()
                                         ? Optional<Expr>(call->args[0])
                                         : std::nullopt;
            hooks_->on_tensor_bind(buffer, ptr_arg);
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

    TileOperator tile_op = ParseOperator(GetRef<Stmt>(op), block_annotations_);
    if (!tile_op.defined()) {
      return StmtExprMutator::Mutate_(op, inplace_mode);
    }

    if (hooks_->prepare_tile_op) {
      tile_op =
          hooks_->prepare_tile_op(std::move(tile_op), analyzer_, buffer_map_);
    }

    Range thread_bounds = CurrentThreadBounds();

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
          int &slot = smem_alignment_map_[data_var.get()];
          slot = std::max(slot, alignment);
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
      PrimType loop_dtype = op->var.ty();
      PrimExpr loop_epoch =
          analyzer_->Simplify(tvm::floordiv(op->var - op->begin, op->step));
      PrimExpr phase = analyzer_->Simplify(
          tvm::floormod(loop_epoch, MakeConst(loop_dtype, 2)));
      loop_mbar_phase_stack_.push_back(phase);
      pushed_loop_mbar_phase = true;
    }

    // Save the enclosing bindings before visiting the body.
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

    // Only process parallel loops.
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

    auto read_bool_loop_anno = [&](const char *key) -> bool {
      if (auto anno = op->annotations.Get(key)) {
        if (auto b = anno.value().try_cast<bool>()) {
          return *b;
        }
        if (const auto *imm = anno.value().as<IntImmObj>()) {
          return IntImmVal(imm) != 0;
        }
        LOG(WARNING) << "Loop annotation `" << key
                     << "` expects Bool value (True/False), but got "
                     << anno.value().GetTypeKey() << ". Ignore override.";
      }
      return false;
    };

    bool require_padding_guard =
        read_bool_loop_anno(attr::kParallelLoopRequiresPaddingGuard);
    bool parallel_prefer_async = read_bool_loop_anno(attr::kLoopPreferAsync);
    bool parallel_async_without_async_commit_wait =
        read_bool_loop_anno(attr::kParallelAsyncWithoutAsyncCommitWait);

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
            if (auto root_var = ExtractPointerRootVar(call->args[0])) {
              if (auto tv = root_var.value().as<TensorVar>()) {
                check_tensor_write(tv.value());
              } else if (auto it = buffer_map_.find(root_var.value());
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
        layout_map_, /*predicate=*/std::nullopt, parallel_loop,
        require_padding_guard, target_);

    if (TargetCudaHasAsyncCopy(target_)) {
      tvm::transform::PassContext ctx = tvm::transform::PassContext::Current();
      bool auto_async_copy_enabled =
          ctx->GetConfig<bool>(kEnableAsyncCopy).value_or(true);
      bool should_inject_async_copy =
          parallel_prefer_async ||
          (auto_async_copy_enabled && parallel_async_without_async_commit_wait);
      if (should_inject_async_copy) {
        auto inject_result = InjectPTXAsyncCopy(
            lowered, parallel_async_without_async_commit_wait);
        lowered = inject_result.stmt;
      }
    }
    StampSubtreeSpans(lowered, op->loc);
    return lowered;
  }

  Range CurrentThreadBounds() const {
    if (!region_thread_scope_stack_.empty()) {
      return region_thread_scope_stack_.back().second;
    }
    return ComputeThreadBounds(thread_binding_, *analyzer_);
  }

  PrimExpr CurrentThreadIndex() const {
    if (!region_thread_scope_stack_.empty()) {
      return region_thread_scope_stack_.back().first;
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
  const LowerTileOpHooks *hooks_;
  Map<String, Any> block_annotations_;
  Map<Var, PrimExpr> safe_value_map_;
  Map<Var, String> dtype_tags_;
  LayoutMap layout_map_;
  LayoutMap layout_remap_;
  Map<TensorVar, TensorVar> buffer_remap_;
  Map<TensorVar, TensorVar> all_buffer_remap_;
  // Real threadIdx.x PrimVar of the enclosing launch_thread scope, when one
  // exists. Stays std::nullopt for targets without thread bindings (e.g. CPU).
  Optional<PrimVar> thread_binding_;
  std::vector<std::pair<PrimVar, Range>> region_thread_scope_stack_;
  size_t thread_block_size_{0};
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
  Map<Var, TensorVar> var_remap_;
  bool has_tma_{false};
  bool in_tma_context_{false};
  std::unordered_map<Var, PrimExpr, ObjectPtrHash, ObjectPtrEqual>
      barrier_arrive_updates_;
  std::unordered_map<const VarObj *, int> smem_alignment_map_;
};

} // namespace

tirx::Function RunLowerTileOp(tirx::Function f, const LowerTileOpHooks &hooks) {
  return LowerTileOpPass::Substitute(std::move(f), hooks);
}

namespace transform {

using namespace tirx::transform;

tvm::transform::Pass LowerTileOp() {
  auto pass_func = [](tirx::Function f, IRModule m, PassContext ctx) {
    (void)m;
    (void)ctx;
    return RunLowerTileOp(std::move(f));
  };
  return tirx::transform::CreateFunctionPass(pass_func, 0, "tl.LowerTileOp");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.transform.LowerTileOp", LowerTileOp);
}

} // namespace transform
} // namespace tl
} // namespace tvm
