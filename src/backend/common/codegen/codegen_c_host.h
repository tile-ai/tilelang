/*!
 * \file codegen_c_host.h
 * \brief Generate C host code with TVM FFI when Host CodeGen is enabled.
 */
#ifndef TVM_TL_CODEGEN_C_HOST_H_
#define TVM_TL_CODEGEN_C_HOST_H_

#include <tvm/codegen/codegen.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/string.h>
#include <tvm/ir/module.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/target/target.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>

#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "backend/common/codegen/codegen_c_base.h"
#include "support/check.h"
#include "support/tl_export.h"

namespace tvm {
namespace tl {

// TileLang copy of TVM's CodeGenCHost, under the tl namespace.
class TL_DLL CodeGenCHost : public tvm::tl::codegen::CodeGenTileLangCBase {
 public:
  CodeGenCHost();
  void Init(bool output_ssa, bool emit_asserts, bool emit_fwd_func_decl,
            std::string target_str,
            const std::unordered_set<std::string>& devices);

  void InitGlobalContext();

  void AddFunction(const tvm::GlobalVar& gvar,
                   const tvm::tirx::Function& f) override;
  void AddFunction(const tvm::GlobalVar& gvar, const tvm::tirx::Function& f,
                   bool emit_fwd_func_decl);
  /*!
   * \brief Add functions from the (unordered) range to the current module in a
   * deterministic order. This helps with debugging.
   *
   * \param functions A vector of unordered range of current module.
   */
  void AddFunctionsOrdered(
      std::vector<std::pair<tvm::GlobalVar, tvm::BaseFunc>> functions);
  void DefineModuleName();

  using tvm::tl::codegen::CodeGenTileLangCBase::Dispatch;
  using tvm::tl::codegen::CodeGenTileLangCBase::Dispatch_;
  using tvm::tl::codegen::CodeGenTileLangCBase::PrintType;

  void PrintType(const PrimType& t, std::ostream& os) final;  // NOLINT(*)
  void PrintType(const Type& type, std::ostream& os) override;
  void PrintFuncPrefix(std::ostream& os) final;  // NOLINT(*)

  // overload visitor functions
  void Dispatch_(const prim::BroadcastObj* op,
                 std::ostream& os) final;  // NOLINT(*)
  void Dispatch_(const CallObj* op,
                 std::ostream& os) override;  // NOLINT(*)
  void Dispatch_(const FloatImmObj* op,
                 std::ostream& os) final;  // NOLINT(*)
  // overload min and max to use the ternary operator, so we don't rely on the
  // standard library implementations
  void Dispatch_(const prim::MinObj* op,
                 std::ostream& os) final;  // NOLINT(*)
  void Dispatch_(const prim::MaxObj* op,
                 std::ostream& os) final;  // NOLINT(*)

  void Dispatch_(const EvaluateObj* op) final;    // NOLINT(*)
  void Dispatch_(const AssertStmtObj* op) final;  // NOLINT(*)
  void Dispatch_(const RegionStmtObj* op) final;  // NOLINT(*)

  void GenerateForwardFunctionDeclarations(
      ffi::String global_symbol, const ffi::Array<tvm::Type>& arg_types,
      const tvm::Type& ret_type) override;
  ffi::Array<ffi::String> GetFunctionNames() { return function_names_; }

 protected:
  void EmitFrameCleanup(const std::string& scratch_result = {});
  void DeclareFrameCleanup();
  void InitFuncState(const tvm::tirx::Function& func) final;
  // Plain C has no address-space qualifiers. Buffer storage scopes still
  // control allocation lowering, but are not part of emitted pointer types.
  bool IsScopePartOfType() const final { return false; }

 private:
  std::string object_frame_ = "NULL";
  std::string any_frame_ = "NULL";
  int64_t object_frame_count_ = 0;
  int64_t any_frame_count_ = 0;
  bool managed_cleanup_declared_ = false;

  void CheckRuntimeStatus(const std::string& call,
                          const std::string& scratch_result = {});
  void EmitAllocObjectFrame(const CallObj* op, std::ostream& os);
  void EmitAllocAnyFrame(const CallObj* op, std::ostream& os);
  void EmitRetainAnySlot(const CallObj* op, std::ostream& os);
  void EmitDropObjectSlot(const CallObj* op, std::ostream& os);
  void EmitDropAnySlot(const CallObj* op, std::ostream& os);
  std::string EmitClearSlot(const CallObj* op, const char* type,
                            const char* empty);
  void EmitConditionalDecRef(const std::string& object,
                             const std::string& condition);
  std::string EmitFrameArray(const char* name, const char* type,
                             const char* empty, int64_t count);

  std::string module_name_;
  struct PackedGlobalNames {
    std::string handle;
    std::string initializer;
  };
  /* \brief mapping global packed func to its unique handle and initializer */
  std::unordered_map<std::string, PackedGlobalNames> packed_globals_;
  /* \brief names of the functions declared in this module */
  ffi::Array<ffi::String> function_names_;
  /*! \brief whether to emit asserts in the resulting C code */
  bool emit_asserts_{false};
  /*! \brief whether to emit forwarded function declarations in the resulting C
   * code */
  bool emit_fwd_func_decl_{false};
  bool is_in_metal_context{false};

  std::string PrintGetFuncFromBackend(const std::string& func_name);
  void PrintCallPacked(const CallObj* op, std::ostream& os);
  /*!
   * \brief Print min/max, propagating floating-point NaNs and selecting rhs on
   * ties. Forces the operands to be in SSA form.
   */
  void PrintMinMax(const PrimExpr& lhs, const PrimExpr& rhs, bool is_min,
                   std::ostream& os);  // NOLINT(*)

  template <typename... Args>
  void PrintLine(Args&&... args) {
    this->PrintIndent();
    (this->stream << ... << args) << '\n';
  }
};

/*!
 * \brief Build a TileLang C host module for the given IRModule and target.
 * Also handles Metal target through is_in_metal_context flag in IR.
 */
TL_DLL ffi::Module BuildTileLangCHost(::tvm::IRModule mod,
                                      ::tvm::Target target);

}  // namespace tl
}  // namespace tvm

#endif  // TVM_TL_CODEGEN_C_HOST_H_
