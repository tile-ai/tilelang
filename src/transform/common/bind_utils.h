/*!
 * \file bind_utils.h
 * \brief Shared helpers for scalar Bind analysis.
 */
#ifndef TVM_TL_TRANSFORM_COMMON_BIND_UTILS_H_
#define TVM_TL_TRANSFORM_COMMON_BIND_UTILS_H_

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/optional.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/type.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op/memory.h>

#include <unordered_set>

namespace tvm {
namespace tl {

using namespace tirx;

using BufferSet = std::unordered_set<tirx::TensorVar, ffi::ObjectPtrHash,
                                     ffi::ObjectPtrEqual>;

inline bool IsAllocTensorBind(const BindObj *bind) {
  if (bind == nullptr) {
    return false;
  }
  const auto *call = bind->value.as<CallObj>();
  return call != nullptr && call->op.same_as(tirx::alloc_tensor_op());
}

inline bool IsAllocTensorBind(const Stmt &stmt) {
  return IsAllocTensorBind(stmt.as<BindObj>());
}

inline bool IsDeclTensorBind(const BindObj *bind) {
  if (bind == nullptr) {
    return false;
  }
  const auto *call = bind->value.as<CallObj>();
  return call != nullptr && call->op.same_as(tirx::decl_tensor_op());
}

inline bool IsDeclTensorBind(const Stmt &stmt) {
  return IsDeclTensorBind(stmt.as<BindObj>());
}

inline bool IsTensorAllocOrDeclBind(const Stmt &stmt) {
  const auto *bind = stmt.as<BindObj>();
  return IsAllocTensorBind(bind) || IsDeclTensorBind(bind);
}

inline ffi::Optional<tirx::TensorVar> AsAllocTensorBind(const Stmt &stmt) {
  const auto *bind = stmt.as<BindObj>();
  if (!IsAllocTensorBind(bind)) {
    return std::nullopt;
  }
  return bind->var.as<tirx::TensorVar>();
}

inline bool IsReplayableScalarBind(const Stmt &stmt,
                                   const ffi::Array<TensorRegion> &reads,
                                   const BufferSet &write_buffers) {
  const auto *bind = stmt.as<BindObj>();
  if (bind == nullptr) {
    return false;
  }
  auto var_ty = bind->var->ty.as<PrimType>();
  if (!var_ty.has_value() || !var_ty.value().IsScalar() ||
      var_ty.value().IsVoid()) {
    return false;
  }
  auto val_ty = bind->value->ty.as<PrimType>();
  if (!val_ty.has_value() || !val_ty.value().IsScalar() ||
      val_ty.value().IsVoid()) {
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
