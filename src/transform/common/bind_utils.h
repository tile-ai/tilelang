/*!
 * \file bind_utils.h
 * \brief Shared helpers for scalar Bind analysis.
 */
#ifndef TVM_TL_TRANSFORM_COMMON_BIND_UTILS_H_
#define TVM_TL_TRANSFORM_COMMON_BIND_UTILS_H_

#include <tvm/ffi/container/array.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/type.h>
#include <tvm/tirx/expr.h>

#include <unordered_set>

namespace tvm {
namespace tl {

using namespace tirx;

using BufferSet = std::unordered_set<tirx::TensorVar, ffi::ObjectPtrHash,
                                     ffi::ObjectPtrEqual>;

inline bool IsReplayableScalarBind(const Stmt &stmt,
                                   const ffi::Array<TensorRegion> &reads,
                                   const BufferSet &write_buffers) {
  const auto *bind = stmt.as<BindObj>();
  if (bind == nullptr) {
    return false;
  }
  auto var_ty = bind->var->ty.as<PrimType>();
  if (!var_ty.has_value() || !var_ty.value().IsScalar() ||
      var_ty.value().IsVoid() ||
      var_ty.value().MatchesCode(DLDataTypeCode::kDLOpaqueHandle)) {
    return false;
  }
  auto val_ty = bind->value->ty.as<PrimType>();
  if (!val_ty.has_value() || !val_ty.value().IsScalar() ||
      val_ty.value().IsVoid() ||
      val_ty.value().MatchesCode(DLDataTypeCode::kDLOpaqueHandle)) {
    return false;
  }
  // A bind value that carries a side effect (e.g. an atomic RMW returning the
  // previous value, or any opaque call) must be materialized exactly once:
  // replaying it at every use site re-executes the side effect and silently
  // corrupts results. Pure and read-only values remain replayable; read
  // consistency is guaranteed by the read/write disjointness check below.
  if (SideEffect(bind->value) > CallEffectKind::kReadState) {
    return false;
  }
  for (const TensorRegion &read : reads) {
    if (auto tv = read->source.as<tirx::TensorVar>()) {
      if (write_buffers.count(tv.value())) {
        return false;
      }
    }
  }
  return true;
}

} // namespace tl
} // namespace tvm

#endif // TVM_TL_TRANSFORM_COMMON_BIND_UTILS_H_
