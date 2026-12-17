/*!
 * \file cuda/codegen/codegen_cutedsl.h
 * \brief Utility to generate CuTeDSL code for TileLang on tvm-tirx.
 */
#ifndef TVM_TL_TARGET_CODEGEN_CUTEDSL_H_
#define TVM_TL_TARGET_CODEGEN_CUTEDSL_H_

#include <tvm/codegen/codegen.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/map.h>
#include <tvm/ffi/optional.h>
#include <tvm/ffi/string.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/runtime/memory_scope.h>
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

#include "backend/common/codegen/codegen_py.h"
#include "support/check.h"

namespace tvm {
namespace codegen {

class CodeGenTileLangCuTeDSL final : public CodeGenTileLangPY {
public:
  CodeGenTileLangCuTeDSL();

  using CodeGenSourceBase::PrintType;
  using CodeGenTileLangPY::Dispatch_;

protected:
  void InitFuncState_(const tirx::Function &f) override;

  void PrintFuncDecorator_(std::ostream &os) override; // NOLINT(*)
  void PreFunctionBody_(const tirx::Function &f) override;

protected:
  void PrintType(const PrimType &t, std::ostream &os) override; // NOLINT(*)

  void Dispatch_(const prim::BroadcastObj *op,
                 std::ostream &os) override;                        // NOLINT(*)
  void Dispatch_(const FloatImmObj *op, std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const IntImmObj *op, std::ostream &os) override;   // NOLINT(*)
  void Dispatch_(const prim::CastObj *op,
                 std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::DivObj *op,
                 std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::MinObj *op,
                 std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::MaxObj *op,
                 std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::BitwiseNotObj *op,
                 std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::LShiftObj *op,
                 std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::RShiftObj *op,
                 std::ostream &os) override;                    // NOLINT(*)
  void Dispatch_(const CallObj *op, std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::SelectObj *op,
                 std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::LetObj *op,
                 std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::RampObj *op,
                 std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::ShuffleObj *op,
                 std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const TensorLoadObj *op,
                 std::ostream &os) override; // NOLINT(*)

  void Dispatch_(const TensorStoreObj *op) override;
  void Dispatch_(const BindObj *op) override;
  void DispatchAllocTensor_(const BindObj *op,
                            const CallObj *buffer_call) override;
  void DispatchDeclTensor_(const BindObj *op,
                           const CallObj *buffer_call) override;
  void Dispatch_(const RegionStmtObj *op) override;
  void Dispatch_(const ForObj *op) override;
  void Dispatch_(const IfObj *op) override;
  void Dispatch_(const BreakObj *op) override;
  void Dispatch_(const EvaluateObj *op) override;
  void Dispatch_(const SeqStmtObj *op) override;

protected:
  void EmitCast_(const PrimExpr &value, const PrimType &target_ty,
                 std::ostream &os);

  virtual void PrintVecElemLoad_(const std::string &vec, const PrimType &t,
                                 int i,
                                 std::ostream &os); // NOLINT(*)
  virtual void PrintVecElemStore_(const std::string &vec, const PrimType &t,
                                  int i, const std::string &value);
  virtual void PrintVecStore_(const VarObj *buffer, const PrimType &t,
                              PrimExpr base, const std::string &value);
  std::string PrintLoopBounds_(PrimExpr begin, PrimExpr end, PrimExpr step);
  void PrintVecBinaryOp_(const std::string &opstr, const PrimType &dtype,
                         PrimExpr lhs, PrimExpr rhs,
                         std::ostream &os); // NOLINT(*)
  void PrintBinaryExpr_(const std::string &opstr, const PrimType &dtype,
                        PrimExpr lhs, PrimExpr rhs,
                        std::ostream &os) override; // NOLINT(*)
  // Binds a TensorSSA-valued helper call to an rmem tensor so stores see a
  // `.load()` value instead of re-evaluating the call per lane. With
  // `keep_tensor` the rmem tensor itself is the result.
  void PrintVecHelperResult_(const PrimType &dtype, const std::string &call,
                             std::ostream &os,
                             bool keep_tensor = false); // NOLINT(*)
  void PrintBinaryIntrinsic_(const CallObj *op, const char *opstr,
                             std::ostream &os) override; // NOLINT(*)

  void PrintCallExtern_(Type ret_type, ffi::String global_symbol,
                        const ffi::Array<Expr> &args, bool skip_first_arg,
                        std::ostream &os) override; // NOLINT(*)

  std::string GetBasePtr_(const VarObj *var, const std::string &vid,
                          const std::string &scope, bool allow_barrier) const;
  std::string GetRecastPtr_(const VarObj *var, const std::string &vid,
                            const std::string &scope, const PrimType &dtype,
                            bool is_fp4_unpacked, bool allow_barrier,
                            bool type_matches) const;
  std::string GetBufferPtr_(const TensorVar &buffer, PrimExpr index);
  std::string GetSubByteBufferPtrAsByte_(const TensorVar &buffer,
                                         PrimExpr index);
  std::string PrintBytePointerExpr_(const Expr &expr);
  std::string GetBufferRef_(const PrimType &t, const VarObj *buffer,
                            PrimExpr index) override;
  PrimExpr LinearizeBufferIndices_(const TensorVar &buffer,
                                   const ffi::Array<PrimExpr> &indices);

  // Get pointer string from a Var expression (local buffer -> vid.iterator)
  std::string GetVarPtr_(const Expr &expr);

  virtual void BindThreadIndex_(const PrimVar &var,
                                const ffi::String &thread_tag); // NOLINT(*)

  virtual void PrintStorageSync_(const CallObj *op);

  std::string
  CanonicalizeFastmathFunctionName_(const std::string &func_name) const;
  bool IsFloat4E2M1UnpackedVar_(const VarObj *var) const;

private:
  // The name of the mbarrier array in shared memory
  const std::string mbarrier_name_ = "mbarrier";

  std::unordered_map<const VarObj *, int64_t> unroll_factor_;

  std::unordered_set<const VarObj *> raw_pointer_vars_;
  std::unordered_set<const VarObj *> zero_like_vars_;

  // logical dtype tags (tfloat32 / float4_e2m1_unpacked) per Var.
  ffi::Map<Var, ffi::String> dtype_tags_;
  // Function-level local.var initializer fallback (from tl.local_var_init).
  ffi::Map<Var, PrimExpr> local_var_init_map_;

  // Name of the register-resident RNG state declared by T.rng_init.
  const std::string rng_state_name_ = "__rng_state";
  bool rng_state_declared_ = false;

  std::vector<std::string> eviction_policy_names_ = {
      "EVICT_NORMAL", "EVICT_FIRST", "EVICT_LAST"};

  std::optional<std::tuple<int64_t, int64_t, int64_t>> cluster_dims_;

  // Fastmath configuration (read from PassContext)
  bool enable_fastmath_ = false;

  // Loop-break guard transformation state
  // When a for-loop contains loop_break() / BreakObj, we replace `break` with
  // a guard variable pattern since CuTeDSL doesn't support early exit (break).
  bool in_break_loop_ = false;
  int loop_break_counter_ = 0;
  int current_break_id_ = -1;
  // Set to true when loop_break() replacement is emitted within current SeqStmt
  bool break_emitted_in_seq_ = false;
};

} // namespace codegen
} // namespace tvm

#endif // TVM_TL_TARGET_CODEGEN_CUTEDSL_H_
