/*!
 * \file tl/op/builtin_registry.h
 * \brief Internal registration helper for TileLang intrinsic Ops.
 */

#ifndef TVM_TL_OP_BUILTIN_REGISTRY_H_
#define TVM_TL_OP_BUILTIN_REGISTRY_H_

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/op.h>

#define TL_DEFINE_BUILTIN_ACCESSOR(OpName)                                     \
  const Op &OpName() {                                                         \
    static const Op op = Op::Get("tl." #OpName);                               \
    return op;                                                                 \
  }

#define TIR_DEFINE_TL_BUILTIN(OpName, EffectKind)                              \
  TL_DEFINE_BUILTIN_ACCESSOR(OpName)                                           \
  TVM_FFI_STATIC_INIT_BLOCK() {                                                \
    OpDef("tl." #OpName)                                                       \
        .set_attr(tvm::op_attr::kCallEffectKind, (EffectKind),                 \
                  /*override=*/true)                                           \
        .expose();                                                             \
  }

#endif // TVM_TL_OP_BUILTIN_REGISTRY_H_
