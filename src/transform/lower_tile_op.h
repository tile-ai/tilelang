/*!
 * \file transform/lower_tile_op.h
 * \brief Shared TileLang LowerTileOp pass entrypoint and backend hooks.
 */
#ifndef TVM_TL_TRANSFORM_LOWER_TILE_OP_H_
#define TVM_TL_TRANSFORM_LOWER_TILE_OP_H_

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/map.h>
#include <tvm/ffi/optional.h>
#include <tvm/ffi/string.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/type.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/stmt.h>

#include <functional>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "op/operator.h"
#include "support/analyzer_context.h"

namespace tvm {
namespace tl {

struct LowerTileOpHooks {
  using BufferMap = std::unordered_map<Var, tirx::TensorVar, ffi::ObjectPtrHash,
                                       ffi::ObjectPtrEqual>;

  // Called once at the start of LowerTileOpPass::Substitute(f).
  std::function<void(const tirx::Function &)> on_start;

  // Called when a tensor param, alloc_tensor, or decl_tensor binding is seen.
  // For params/alloc_tensor, `value` is nullopt; for decl_tensor, `value` is
  // the pointer argument `call->args[0]` (if present).
  std::function<void(const tirx::TensorVar &, const ffi::Optional<Expr> &)>
      on_tensor_bind;

  // Return true if an alloc_tensor Bind should be dropped (replaced with
  // Evaluate(0)), e.g. Ascend MX scale-factor virtual handles.
  std::function<bool(const tirx::TensorVar &)> should_drop_alloc;

  // Validate a kernel_root RegionStmt before lowering its body.
  std::function<void(const RegionStmtObj *)> validate_kernel_root;

  // Return an optional region-local (thread_var, thread_bounds) scope when
  // entering a backend region (e.g. Ascend SIMT_VF).
  std::function<std::optional<std::pair<PrimVar, Range>>(const RegionStmtObj *)>
      get_region_thread_scope;

  // Return true if a RegionStmt carries backend-specific region metadata.
  std::function<bool(const DictAttrs &)> has_backend_region_meta;

  // Strip/post-process region attrs right before storage-attr remapping.
  // Returns true if `dict` was modified.
  std::function<bool(ffi::Map<ffi::String, ffi::Any> *)>
      post_process_region_attrs;

  // Remap backend storage-attr Var keys on RegionStmt or Function attrs.
  // Returns true if `dict` was modified.
  std::function<bool(
      ffi::Map<ffi::String, ffi::Any> *, const ffi::Map<Var, Var> &,
      const std::unordered_set<const VarObj *> *, bool is_kernel_root)>
      remap_storage_attrs;

  // Enrich/validate a parsed TileOperator before Lower().
  std::function<TileOperator(TileOperator, AnalyzerContext *,
                             const BufferMap &)>
      prepare_tile_op;

  // Optional hook identifying calls whose args[0] access_ptr uses args[7] as
  // an L0 pitch (e.g., Ascend ascend_load_cbuf_to_ca / ascend_load_cbuf_to_cb).
  std::function<bool(const Expr &)> is_pitched_l0_load;

  // Optional custom pitched access_ptr rewrite given the mutated pitch
  // PrimExpr.
  std::function<Expr(const tirx::TensorVar &, const ffi::Array<PrimExpr> &,
                     const PrimExpr &, const Expr &, const Expr &, const Type &,
                     const Location &, AnalyzerContext *)>
      rewrite_pitched_access_ptr;
};

tirx::Function RunLowerTileOp(tirx::Function f,
                              const LowerTileOpHooks &hooks = {});

} // namespace tl
} // namespace tvm

#endif // TVM_TL_TRANSFORM_LOWER_TILE_OP_H_
