/*!
 * \file cuda/codegen/codegen_cuda.h
 * \brief Utility to generate CUDA code for TileLang on tvm-tirx.
 */
#ifndef TVM_TL_TARGET_CODEGEN_CUDA_H_
#define TVM_TL_TARGET_CODEGEN_CUDA_H_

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
#include <tvm/tirx/stmt.h>

#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "backend/common/codegen/codegen_c_base.h"
#include "support/check.h"

namespace tvm {
namespace codegen {

class CodeGenTileLangCUDA final : public tl::codegen::CodeGenTileLangCBase {
public:
  CodeGenTileLangCUDA();

  void SetTarget(Target target) { default_target_ = std::move(target); }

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
  void PrintType(const Type &t, std::ostream &os) final;     // NOLINT(*)
  void PrintVecConstructor(const PrimType &t,
                           std::ostream &os) final; // NOLINT(*)
  void PrintVecElemLoad(const std::string &vec, const PrimType &t, int i,
                        std::ostream &os) final; // NOLINT(*)
  void PrintVecElemStore(const std::string &vec, const PrimType &t, int i,
                         const std::string &value) final;
  std::string GetVecLoad(const PrimType &t, const VarObj *buffer,
                         PrimExpr base) final;
  void PrintVecStore(const VarObj *buffer, const PrimType &t, PrimExpr base,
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
                 std::ostream &os) final;                          // NOLINT(*)
  void Dispatch_(const FloatImmObj *op, std::ostream &os) final;   // NOLINT(*)
  void Dispatch_(const CallObj *op, std::ostream &os) final;       // NOLINT(*)
  void Dispatch_(const prim::CastObj *op, std::ostream &os) final; // NOLINT(*)
  void Dispatch_(const prim::ShuffleObj *op,
                 std::ostream &os) final;                         // NOLINT(*)
  void Dispatch_(const prim::MinObj *op, std::ostream &os) final; // NOLINT(*)
  void Dispatch_(const prim::MaxObj *op, std::ostream &os) final; // NOLINT(*)
  void Dispatch_(const prim::NotObj *op, std::ostream &os) final; // NOLINT(*)
  void Dispatch_(const prim::BitwiseNotObj *op,
                 std::ostream &os) final;                          // NOLINT(*)
  void Dispatch_(const TensorLoadObj *op, std::ostream &os) final; // NOLINT(*)
  void Dispatch_(const prim::SelectObj *op,
                 std::ostream &os) final; // NOLINT(*)

  // Statement visitors
  void Dispatch_(const ForObj *op) final;
  void Dispatch_(const AssertStmtObj *op) final;
  void Dispatch_(const EvaluateObj *op) final;
  void Dispatch_(const BindObj *op) final;
  void Dispatch_(const RegionStmtObj *op) final;
  void Dispatch_(const TensorStoreObj *op) final;

  // Override function emission for __grid_constant__, PDL, non-restrict, etc.
  void AddFunction(const GlobalVar &gvar, const tirx::Function &f) final;
  void PrintFunctionSignature(const ffi::String &function_name,
                              const tirx::Function &func,
                              std::ostream &os) final;
  void PrintFunctionParameters(const tirx::Function &func,
                               std::ostream &os) final;

protected:
  void EmitPreamble_(std::ostream &os) const final;
  void ReserveKeywordsAsUnique() final;
  std::string GetBufferRef(const PrimType &t, const VarObj *buffer,
                           PrimExpr index) final;
  void PrintCallExtern(Type ret_type, ffi::String global_symbol,
                       const ffi::Array<Expr> &args, bool skip_first_arg,
                       std::ostream &os) final; // NOLINT(*)

private:
  void HandleVolatileLoads(const std::string &value, const TensorLoadObj *op,
                           std::ostream &os) final;
  void DispatchAllocTensorCUDA_(const BindObj *op, const CallObj *buffer_call);
  void DispatchDeclTensorCUDA_(const BindObj *op, const CallObj *buffer_call);
  void EmitCast_(const PrimExpr &value, const PrimType &target_ty,
                 const ffi::Map<ffi::String, ffi::Any> &annos,
                 ffi::Optional<PrimExpr> rbits_arg, std::ostream &os);
  bool HandleLateIntrinsicCall(const CallObj *op, std::ostream &os);
  bool TryEmitPackedBinaryOp_(const std::string &op,
                              const PrimType &result_type, const PrimExpr &lhs,
                              const PrimExpr &rhs, std::ostream &os);
  bool TryEmitPackedComparison_(const std::string &op,
                                const PrimType &result_type,
                                const PrimType &lhs_type,
                                const PrimType &rhs_type,
                                const std::string &lhs, const std::string &rhs,
                                const std::string &result);
  void EmitScalarizedBinaryOp_(const std::string &op,
                               const PrimType &result_type,
                               const PrimType &lhs_type,
                               const PrimType &rhs_type, const std::string &lhs,
                               const std::string &rhs,
                               const std::string &result);
  bool TryEmitFastMathCall_(const Call &call, std::ostream &os);
  bool TryEmitIEEEMathCall_(const Call &call, std::ostream &os);
  bool TryEmitPackedMathCall_(const Call &call, std::ostream &os);
  // Emit a vector op of dtype t as lanes/2 packed x2 calls (tl::mul2,
  // tl::fma2, ...). All args must already have dtype t; requires
  // CanEmitPackedX2Math(t).
  void EmitPackedX2Call(const std::string &tl_func, const PrimType &t,
                        const std::vector<PrimExpr> &args, std::ostream &os);
  // Emit a vector op of dtype t as one scalar call per lane.
  void EmitPerLaneScalarCall(const std::string &func_name, const PrimType &t,
                             const std::vector<PrimExpr> &args,
                             std::ostream &os);

  // Whether scope such as "__shared__" or "__constant__" is part of type.
  bool IsScopePartOfType() const final { return false; }

  friend void PrintConst(const FloatImmObj *op, std::ostream &os,
                         CodeGenTileLangCUDA *p);

  void PrintWmmaScope(const std::string &scope, const PrimType &t,
                      const VarObj *variable, std::ostream &os);
  int32_t GetWmmaFragmentSize(const std::string &scope, const VarObj *variable,
                              int32_t size);

  // Global curand state
  std::string curand_random_generator_state;
  std::string curand_random_generator_state_type;
  // Function-scope curand state declarations: tl.rng_init call node -> var
  // name. States are declared at kernel top (see AddFunction) because
  // sync-insertion passes may split the block containing rng_init across
  // __syncthreads(), which would put a call-site declaration out of scope
  // for later rng_rand / rng_rand_float uses.
  std::unordered_map<const CallObj *, std::string> rng_state_name_map_;

  // Feature / header flags
  bool enable_fp16_{false};
  bool enable_bf16_{false};
  bool enable_fp8_{false};
  bool enable_fp6_{false};
  bool enable_fp4_{false};
  bool enable_int8_{false};
  bool enable_sparse_gemm_{false};
  bool enable_warp_shuffle_{false};
  bool need_math_constants_h_{false};
  bool need_math_h_{false};
  bool need_copy_h_{false};
  bool need_copy_sm90_h_{false};
  bool need_copy_sm100_h_{false};
  bool need_barrier_h_{false};
  bool need_mma_h_{false};
  bool need_mma_instruction_h_{false};
  bool need_mma_block_scale_instruction_h_{false};
  bool need_wgmma_instruction_h_{false};
  bool need_tcgen05mma_instruction_h_{false};
  bool need_mma_sm70_instruction_h_{false};
  bool need_mma_sp_instruction_h_{false};
  bool need_wgmma_sp_instruction_h_{false};
  bool need_tcgen05_common_h_{false};
  bool need_intrin_h_{false};
  bool need_atomic_h_{false};
  bool need_cast_smem_ptr_to_int_{false};
  bool need_cooperative_groups_{false};
  bool need_curand_kernel_h_{false};
  bool need_cluster_h_{false};

  // The name of the barrier array in shared memory
  const std::string barrier_name_ = "barrier";
  // The size of the barrier array in shared memory
  int barrier_count_ = -1;
  // The name of the mbarrier array in shared memory
  // The same as injected_mbarrier_name_ in transform/common/mbarrier.h
  const std::string mbarrier_name_ = "mbarrier";
  // The type name of the mbarrier array
  const std::string mbarrier_dtype_ = "Barrier";
  // The alignment of the barrier array in shared memory
  // Set to 16 to maintain minimum alignment requirements for async bulk copy
  const int barrier_alignment_bytes_ = 16;

  std::unordered_map<const VarObj *, std::string> fragment_shapes;
  std::unordered_map<const VarObj *, std::string> fragment_layouts;
  std::unordered_map<const VarObj *, int64_t> unroll_factor;
  ffi::Optional<Target> default_target_;
  ffi::Optional<Target> current_target_;
  std::optional<std::tuple<int64_t, int64_t, int64_t>> cluster_dims;
  // logical dtype tags (tfloat32 / float4_e2m1_unpacked) per Var.
  ffi::Map<Var, ffi::String> dtype_tags_;
  // Per-buffer explicit shared memory byte alignment (from
  // tl.smem_alignment_map).
  std::unordered_map<std::string, int> smem_alignment_map_;
  // Function-level local.var initializer fallback (from tl.local_var_init).
  ffi::Map<Var, PrimExpr> local_var_init_map_;
  // Physical backing variable name for each packed local FP4 buffer.
  std::unordered_map<Var, std::string, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>
      fp4_packed_buffers_;

  std::vector<std::string> eviction_policy_names_ = {
      "EVICT_NORMAL", "EVICT_FIRST", "EVICT_LAST"};
  std::unordered_set<std::string> bf16_supported_ops_ = {
      "bf1622float2", "bf1622int16", "float22bf162", "bf162bf162"};
};

} // namespace codegen
} // namespace tvm

#endif // TVM_TL_TARGET_CODEGEN_CUDA_H_
