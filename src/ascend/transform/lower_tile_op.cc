/*!
 * \file ascend/transform/lower_tile_op.cc
 * \brief Ascend adapter for the shared TileLang LowerTileOp pass.
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/module.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include <memory>
#include <unordered_map>
#include <utility>

#include "ascend/op/copy.h"
#include "ascend/op/utils.h"
#include "ascend/transform/buffer_addresses.h"
#include "ascend/transform/buffer_alias.h"
#include "ascend/transform/buffer_version.h"
#include "ascend/transform/storage_attr_remap.h"
#include "ascend/transform/vf_regions.h"
#include "op/builtin.h"
#include "op/gemm_blockscaled.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "transform/common/access_ptr_utils.h"
#include "transform/common/attr.h"
#include "transform/lower_tile_op.h"

namespace tvm {
namespace tl {
namespace ascend {

using namespace tirx;
using namespace ffi;

namespace {

struct AscendLowerTileOpState {
  L0SFBindings mx_sf_bindings;
  std::unordered_map<const VarObj *, PrimType> tensor_storage_dtype;

  Optional<PrimType> ResolveBackingStorageDType(const Expr &expr) const {
    if (auto tv = expr.as<TensorVar>()) {
      if (auto it = tensor_storage_dtype.find(tv.value().get());
          it != tensor_storage_dtype.end()) {
        return it->second;
      }
      return tv.value().dtype();
    }
    if (const auto *var = expr.as<VarObj>()) {
      if (auto it = tensor_storage_dtype.find(var);
          it != tensor_storage_dtype.end()) {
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
};

PrimExpr ComputeLinearOffsetWithL0Pitch(const TensorVar &tensor,
                                        const Array<PrimExpr> &indices,
                                        const PrimExpr &pitch_expr,
                                        AnalyzerContext *analyzer) {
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
  return analyzer->Simplify(new_offset + outer_idx * (pitch - d3) * d2 * d1);
}

LowerTileOpHooks MakeAscendLowerTileOpHooks() {
  auto state = std::make_shared<AscendLowerTileOpState>();
  LowerTileOpHooks hooks;

  hooks.on_start = [state](const tirx::Function &f) {
    state->mx_sf_bindings = CollectL0SFBindings(f->body);
    state->tensor_storage_dtype.clear();
  };

  hooks.on_tensor_bind = [state](const TensorVar &tv,
                                 const Optional<Expr> &ptr_arg) {
    if (ptr_arg.has_value()) {
      Optional<PrimType> backing =
          state->ResolveBackingStorageDType(ptr_arg.value());
      state->tensor_storage_dtype.insert_or_assign(
          tv.get(), backing.value_or(tv.dtype()));
    } else {
      state->tensor_storage_dtype.insert_or_assign(tv.get(), tv.dtype());
    }
  };

  hooks.should_drop_alloc = [](const TensorVar &tv) {
    return IsL0SFBuffer(tv);
  };

  hooks.validate_kernel_root = [](const RegionStmtObj *op) {
    if (op->attrs.defined()) {
      ICHECK(!op->attrs->dict.count(kBufferAddresses))
          << kBufferAddresses << " requires the Ascend scheduled pipeline; "
          << "enable TL_ENABLE_AUTO_SCHEDULE";
    }
  };

  hooks.get_region_thread_scope = [](const RegionStmtObj *op) {
    return VFRegionScope(op);
  };

  hooks.has_backend_region_meta = [](const DictAttrs &attrs) {
    return attrs->dict.count(kL0SFBindings) ||
           attrs->dict.count(kBufferAddresses) ||
           attrs->dict.count(kAivStorageMap) ||
           attrs->dict.count(kBufferAliasMap) ||
           attrs->dict.count(tl::attr::kBufferVersion);
  };

  hooks.post_process_region_attrs = [](Map<String, Any> *dict) -> bool {
    if (dict->count(kL0SFBindings)) {
      dict->erase(kL0SFBindings);
      return true;
    }
    return false;
  };

  hooks.remap_storage_attrs =
      [](Map<String, Any> *dict, const Map<Var, Var> &storage_remap,
         const std::unordered_set<const VarObj *> *preserve_param_dtype_tags,
         bool is_kernel_root) -> bool {
    AscendStorageAttrRemapOptions opts;
    opts.preserve_param_dtype_tags = preserve_param_dtype_tags;
    opts.skip_buffer_addresses = is_kernel_root;
    return RemapAscendStorageAttrs(dict, storage_remap, opts);
  };

  hooks.prepare_tile_op =
      [state](TileOperator tile_op, AnalyzerContext *analyzer,
              const LowerTileOpHooks::BufferMap &buffer_map) -> TileOperator {
    if (auto gbs = tile_op.as<GemmBlockScaled>()) {
      ValidateL0SFGemm(gbs.value(), state->mx_sf_bindings, analyzer);
    }
    if (const auto *copy = tile_op.as<CopyNode>()) {
      Optional<PrimType> src_storage_dtype;
      if (copy->src.dtype().MatchesCode(DLDataTypeCode::kDLFloat4_e2m1fn)) {
        if (auto it = state->tensor_storage_dtype.find(copy->src.get());
            it != state->tensor_storage_dtype.end()) {
          src_storage_dtype = it->second;
        }
      }
      if (IsL0SFBuffer(copy->dst) || src_storage_dtype.has_value()) {
        AscendCopy bound_copy = tile_op.as<AscendCopyNode>()
                                    ? tile_op.as_or_throw<AscendCopy>()
                                    : AscendCopy(*copy);
        if (IsL0SFBuffer(copy->dst)) {
          auto bound = state->mx_sf_bindings.Get(copy->dst);
          ICHECK(bound.has_value()) << "L0 SF copy has no allocation binding";
          Optional<TensorVar> data = bound.value().as<TensorVar>();
          if (!data.has_value()) {
            if (auto it = buffer_map.find(bound.value());
                it != buffer_map.end()) {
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
    return tile_op;
  };

  hooks.try_rewrite_pitched_access_ptr =
      [](const Call &access_ptr_call, const TensorVar &tensor,
         const Array<PrimExpr> &indices, const Expr &extent,
         const Expr &rw_mask, const Type &ret_ty, AnalyzerContext *analyzer,
         const std::function<PrimExpr(const PrimExpr &)> &mutate_prim)
      -> Optional<Expr> {
    auto pitch =
        GetCallAnnotations(access_ptr_call.get()).Get(attr::kL0AccessPitch);
    if (!pitch.has_value()) {
      return std::nullopt;
    }
    PrimExpr pitch_expr = mutate_prim(pitch.value().as_or_throw<PrimExpr>());
    PrimExpr new_offset =
        ComputeLinearOffsetWithL0Pitch(tensor, indices, pitch_expr, analyzer);
    PrimType access_dtype =
        GetPtrElementPrimType(ret_ty).value_or(tensor.dtype());
    PrimExpr byte_off =
        analyzer->Simplify(ElemOffsetToByteOffset(new_offset, access_dtype));
    Expr base = MakePtrByteOffset(ret_ty, tensor.data(), std::move(byte_off),
                                  access_ptr_call->loc);
    return Call(ret_ty, tl::access_ptr(), {std::move(base), extent, rw_mask},
                std::nullopt, {}, access_ptr_call->loc);
  };

  return hooks;
}

} // namespace

namespace transform {

using namespace tirx::transform;

tvm::transform::Pass AscendLowerTileOp() {
  auto pass_func = [](tirx::Function f, const IRModule &m,
                      const PassContext &ctx) {
    (void)m;
    (void)ctx;
    return RunLowerTileOp(std::move(f), MakeAscendLowerTileOpHooks());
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
