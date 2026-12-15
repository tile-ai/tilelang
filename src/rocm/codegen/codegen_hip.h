/*!
 * \file rocm/codegen/codegen_hip.h
 * \brief Utility to generate HIP/ROCm code for TileLang on external tvm-tirx.
 */
#ifndef TVM_TL_TARGET_CODEGEN_HIP_H_
#define TVM_TL_TARGET_CODEGEN_HIP_H_

#include <tvm/codegen/codegen.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/map.h>
#include <tvm/ffi/optional.h>
#include <tvm/ffi/string.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/target/target.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/attr.h>
#include <tvm/tirx/stmt.h>

#include <string>
#include <unordered_map>

#include "backend/common/codegen/codegen_c_base.h"
#include "support/check.h"

namespace tvm {
namespace codegen {

class CodeGenTileLangHIP final : public tl::codegen::CodeGenTileLangCBase {
public:
  CodeGenTileLangHIP();

  void SetTarget(Target target) {
    default_target_ = std::move(target);
    current_target_ = default_target_;
  }

  using CodeGenC::Dispatch_;
  using CodeGenSourceBase::PrintType;

  // Override behavior
  void InitFuncState(const tirx::Function &f) final;
  void PrintFuncPrefix(std::ostream &os) final;
  void PrintExtraAttrs(const tirx::Function &f, std::ostream &os) final;
  void PrintStorageSync(const CallObj *op) final;
  void PrintStorageScope(const runtime::MemoryScope &scope,
                         std::ostream &os) final; // NOLINT(*)
  void PrintVecBinaryOp(const std::string &op, const PrimType &t, PrimExpr lhs,
                        PrimExpr rhs,
                        std::ostream &os) final;             // NOLINT(*)
  void PrintType(const PrimType &t, std::ostream &os) final; // NOLINT(*)
  void PrintVecElemLoad(const std::string &vec, const PrimType &t, int i,
                        std::ostream &os) final; // NOLINT(*)
  void PrintVecElemStore(const std::string &vec, const PrimType &t, int i,
                         const std::string &value) final;
  void BindThreadIndex(const PrimVar &var,
                       const ffi::String &thread_tag) final; // NOLINT(*)
  void PrintVecElemLoadExpr(const PrimType &t, int i, const std::string &value,
                            std::ostream &os) final;
  std::string CastFromTo(std::string value, const PrimType &from,
                         const PrimType &target) final;

  // Expression visitors
  void Dispatch_(const prim::RampObj *op, std::ostream &os) final; // NOLINT(*)
  void Dispatch_(const prim::BroadcastObj *op,
                 std::ostream &os) final; // NOLINT(*)
  void Dispatch_(const FloatImmObj *op, std::ostream &os) final;
  void Dispatch_(const CallObj *op, std::ostream &os) final;
  void Dispatch_(const prim::CastObj *op, std::ostream &os) final;
  void Dispatch_(const prim::NotObj *op, std::ostream &os) final;
  void Dispatch_(const prim::SelectObj *op, std::ostream &os) final;
  void Dispatch_(const prim::ShuffleObj *op,
                 std::ostream &os) final;                          // NOLINT(*)
  void Dispatch_(const TensorLoadObj *op, std::ostream &os) final; // NOLINT(*)

  // Statement visitors
  void Dispatch_(const ForObj *op) final;
  void Dispatch_(const BindObj *op) final;
  void Dispatch_(const RegionStmtObj *op) final;
  void Dispatch_(const TensorStoreObj *op) final;
  void Dispatch_(const AssertStmtObj *op) final;
  void Dispatch_(const EvaluateObj *op) final;

  // Override function emission for __grid_constant__, non-restrict, etc.
  void AddFunction(const GlobalVar &gvar, const tirx::Function &f) final;
  void PrintFunctionSignature(const ffi::String &function_name,
                              const tirx::Function &func,
                              std::ostream &os) final;

protected:
  void EmitPreamble_(std::ostream &os) const final;
  void ReserveKeywordsAsUnique_();
  std::string GetBufferRef(const PrimType &t, const VarObj *buffer,
                           PrimExpr index) final;
  void PrintCallExtern(Type ret_type, ffi::String global_symbol,
                       const ffi::Array<Expr> &args, bool skip_first_arg,
                       std::ostream &os) final; // NOLINT(*)

private:
  // Handle volatile loads
  void HandleVolatileLoads(const std::string &value, const TensorLoadObj *op,
                           std::ostream &os) final;
  void DispatchAllocTensorHIP_(const BindObj *op, const CallObj *buffer_call);
  void DispatchDeclTensorHIP_(const BindObj *op, const CallObj *buffer_call);
  void EmitCast_(const PrimExpr &value, const PrimType &target_ty,
                 const ffi::Map<ffi::String, ffi::Any> &annos,
                 std::ostream &os);

  // Whether scope such as "__shared__" or "__constant__" is part of type.
  bool IsScopePartOfType() const final { return false; }

  friend void PrintConst(const FloatImmObj *op, std::ostream &os,
                         CodeGenTileLangHIP *p);

  // whether need hip_cooperative_groups.h
  bool need_cooperative_groups_{false};
  // whether need math_constants.h
  bool need_math_constants_h_{false};
  // whether need mfma.h
  bool need_wmma_h_{false};
  // whether need fp8.h
  bool enable_fp8_{false};
  // whether need hip_fp4.h (gfx950 only)
  bool enable_fp4_{false};
  // Map from FP4 buffer Var to packed buffer variable name (gfx950)
  std::unordered_map<Var, std::string, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>
      fp4_packed_buffers_;
  // The size of the barrier array in shared memory
  int barrier_count_ = -1;
  // whether need mma.h
  bool need_mma_h_{false};
  // whether need cast_smem_ptr_to_int helper function
  bool need_cast_smem_ptr_to_int_{false};
  // The name of the barrier array in shared memory
  const std::string barrier_name_ = "barrier";
  // The alignment of the barrier array in shared memory
  // Set to 16 to maintain minimum alignment requirements for async bulk copy
  const int barrier_alignment_bytes_ = 16;
  // Targets
  ffi::Optional<Target> default_target_;
  ffi::Optional<Target> current_target_;
  // logical dtype tags (tfloat32 / float4_e2m1_unpacked) per Var.
  ffi::Map<Var, ffi::String> dtype_tags_;
  // Function-level local.var initializer fallback (from tl.local_var_init).
  ffi::Map<Var, PrimExpr> local_var_init_map_;
};

} // namespace codegen
} // namespace tvm

#endif // TVM_TL_TARGET_CODEGEN_HIP_H_
