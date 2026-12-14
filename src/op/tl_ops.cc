/*!
 * \file op/tl_ops.cc
 * \brief Static registration of TileLang custom MemoryScopes, RegionStmt ops,
 *        and core custom intrinsic ops (tl.cast, tl.isfinite).
 */
#include "op/tl_ops.h"

#include <tvm/ffi/reflection/enum_def.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/tirx/op/attr.h>

#include <utility>

namespace tvm {
namespace tl {

namespace {

void RegisterScopeIfMissing(const char* name, runtime::MemoryAllocProperty prop) {
  if (!runtime::MemoryScope::IsDefined(name)) {
    ffi::reflection::EnumDef<runtime::MemoryScopeObj>(name).set_attr(
        runtime::attr::kMemoryAllocProperty, static_cast<int>(prop));
  }
}

void RegisterTileLangMemoryScopes() {
  using Prop = runtime::MemoryAllocProperty;
  // Register TileLang-specific scopes; built-ins (global, shared, shared.dyn,
  // warp, local) are already registered by tvm_runtime.
  const std::pair<const char*, Prop> kScopes[] = {
      // Local / register scopes
      {"local.fragment", Prop::kSeparateAllocations},
      {"local.var", Prop::kSeparateAllocations},
      {"local.reducer", Prop::kSeparateAllocations},
      {"local.descriptor", Prop::kSeparateAllocations},
      {"local.descriptor.wgmma", Prop::kSeparateAllocations},
      {"local.descriptor.tcgen05_smem", Prop::kSeparateAllocations},
      {"local.descriptor.tcgen05_instr", Prop::kSeparateAllocations},
      // Shared / barrier / TMEM scopes
      {"shared.tmem", Prop::kNormal},
      {"shared.barrier", Prop::kNormal},
      {"shared.cluster_barrier", Prop::kNormal},
      // WMMA legacy scopes
      {"wmma.matrix_a", Prop::kSeparateAllocations},
      {"wmma.matrix_b", Prop::kSeparateAllocations},
      {"wmma.accumulator", Prop::kSeparateAllocations},
      // CUDA grid constant (TMA TensorMap) & texture scopes
      {"grid_constant", Prop::kNormal},
      {"global.texture", Prop::kNormal},
      // Ascend NPU memory hierarchy scopes
      {"shared.l1", Prop::kNormal},
      {"shared.l1.dyn", Prop::kSingleAllocation},
      {"shared.l0a", Prop::kNormal},
      {"shared.l0a.dyn", Prop::kSingleAllocation},
      {"shared.l0a.sf", Prop::kNormal},
      {"shared.l0b", Prop::kNormal},
      {"shared.l0b.dyn", Prop::kSingleAllocation},
      {"shared.l0b.sf", Prop::kNormal},
      {"shared.l0c", Prop::kNormal},
      {"shared.l0c.dyn", Prop::kSingleAllocation},
      {"shared.ub", Prop::kNormal},
      {"shared.ub.dyn", Prop::kSingleAllocation},
      {"shared.ss", Prop::kNormal},
      {"shared.ss.dyn", Prop::kSingleAllocation},
      {"shared.bt", Prop::kNormal},
      {"shared.fp", Prop::kNormal},
      {"shared.aiv0", Prop::kNormal},
      {"shared.aiv1", Prop::kNormal},
      {"local.l0c", Prop::kSeparateAllocations},
  };
  for (const auto& [name, prop] : kScopes) {
    RegisterScopeIfMissing(name, prop);
  }
}

ffi::Array<Var> EmptyRegionBodyParams(const CallObj*) { return {}; }

void ValidateNoResultRegion(const RegionStmtObj* region) {
  TVM_FFI_CHECK(region->result_vars.empty(), ValueError)
      << region->op->name << " expects no result variables";
}

ffi::Array<Var> GridLaunchBodyParams(const CallObj* call) {
  // args are {StringImm(thread_tag), PrimExpr(extent)} with 1 body_param (the grid index var).
  PrimType ty = PrimType::Int(32);
  if (call->args.size() >= 2) {
    if (auto pe = call->args[1].as<PrimExpr>()) {
      ty = pe.value().ty();
    }
  } else if (call->args.size() == 1) {
    if (auto pe = call->args[0].as<PrimExpr>()) {
      ty = pe.value().ty();
    }
  }
  return {PrimVar("b0", ty)};
}

}  // namespace

namespace region_op {

#define DEFINE_TL_REGION_OP(fn_name, op_name) \
  const Op& fn_name() {                       \
    static const Op op = Op::Get(op_name);    \
    return op;                                \
  }

DEFINE_TL_REGION_OP(kernel_root, "tl.kernel_root")
DEFINE_TL_REGION_OP(grid_launch, "tl.grid_launch")
DEFINE_TL_REGION_OP(warp_specialize, "tl.warp_specialize")
DEFINE_TL_REGION_OP(volatile_scope, "tl.volatile_scope")
DEFINE_TL_REGION_OP(pipeline_exec_scope, "tl.pipeline_exec_scope")
DEFINE_TL_REGION_OP(kernel_name, "tl.kernel_name")
DEFINE_TL_REGION_OP(code_block, "tl.code_block")
DEFINE_TL_REGION_OP(lexical_alloc_scope, "tl.lexical_alloc_scope")

#undef DEFINE_TL_REGION_OP

}  // namespace region_op

const Op& tl_cast_op() {
  static const Op op = Op::Get("tl.cast");
  return op;
}

const Op& tl_isfinite_op() {
  static const Op op = Op::Get("tl.isfinite");
  return op;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  RegisterTileLangMemoryScopes();

  auto register_seq_region = [](const char* name, const char* doc) {
    OpDef(name, doc)
        .signature(sig::var_args("args"), sig::call_attrs<DictAttrsObj>())
        .set_attr(tvm::op_attr::kRegionIsSequentialScope, true)
        .set_native_fn_attr<&EmptyRegionBodyParams>(tvm::op_attr::kRegionGetBodyParams)
        .set_native_fn_attr<&ValidateNoResultRegion>(tvm::op_attr::kRegionValidate)
        .expose();
  };

  register_seq_region("tl.kernel_root",
                      "TileLang root kernel/host block carrying layout and schedule metadata.");
  register_seq_region("tl.warp_specialize", "TileLang warp-specialization region.");
  register_seq_region("tl.volatile_scope", "Mark tensor accesses inside body as volatile.");
  register_seq_region("tl.pipeline_exec_scope", "TileLang pipeline execution stage scope.");
  register_seq_region("tl.kernel_name", "Attach a device kernel symbol name to a launch region.");
  register_seq_region("tl.code_block", "Raw target source code block region.");
  register_seq_region("tl.lexical_alloc_scope", "Lexical scope bounding local allocations.");

  OpDef("tl.grid_launch", "Target-neutral TileLang grid launch region.")
      .signature(sig::var_args("args"), sig::call_attrs<DictAttrsObj>())
      .set_native_fn_attr<&GridLaunchBodyParams>(tvm::op_attr::kRegionGetBodyParams)
      .set_native_fn_attr<&ValidateNoResultRegion>(tvm::op_attr::kRegionValidate)
      .expose();

  OpDef("tl.cast", "TileLang annotated cast (rounding/saturation/rbits/tfloat32).")
      .signature(sig::var_args("args"), sig::call_attrs<DictAttrsObj>())
      .set_attr(tvm::op_attr::kCallEffectKind, tvm::CallEffectKind::kPure)
      .expose();

  OpDef("tl.isfinite", "Return whether a floating-point value is finite.")
      .signature(sig::arg<PrimExpr>("x"))
      .set_attr(tvm::op_attr::kCallEffectKind, tvm::CallEffectKind::kPure)
      .set_attr(tvm::tirx::op_attr::kVectorizable, true)
      .expose();
}

}  // namespace tl
}  // namespace tvm
