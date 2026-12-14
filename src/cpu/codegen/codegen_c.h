/*!
 * \file cpu/codegen/codegen_c.h
 * \brief Generate C code when target is c (CPU).
 */
#ifndef TILELANG_CPU_CODEGEN_CODEGEN_C_H_
#define TILELANG_CPU_CODEGEN_CODEGEN_C_H_

#include <tvm/codegen/codegen.h>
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
namespace codegen {

class TL_DLL CodeGenTileLangC : public tl::codegen::CodeGenTileLangCBase {
 public:
  CodeGenTileLangC();
  void Init(bool output_ssa, bool emit_asserts, bool emit_fwd_func_decl, std::string target_str,
            const std::unordered_set<std::string>& devices);

  void InitGlobalContext();
  void AddFunction(const GlobalVar& gvar, const tirx::Function& f) override;
  void AddFunction(const tirx::Function& f);

  void DefineModuleName();

  using CodeGenC::PrintType;
  void PrintType(const PrimType& t, std::ostream& os) final;
  void PrintType(const Type& t, std::ostream& os) final;
  void PrintFuncPrefix(std::ostream& os) final;

  // overload visitor functions
  void Dispatch_(const prim::BroadcastObj* op, std::ostream& os) final;
  void Dispatch_(const CallObj* op, std::ostream& os) override;
  void Dispatch_(const prim::MinObj* op, std::ostream& os) final;
  void Dispatch_(const prim::MaxObj* op, std::ostream& os) final;
  void Dispatch_(const FloatImmObj* op, std::ostream& os) final;

  void Dispatch_(const AssertStmtObj* op) final;
  void Dispatch_(const BindObj* op) final;
  /*! \brief Emit `#pragma omp parallel for [collapse(n)] [num_threads(m)]`
   * for kParallel loops (CPU OpenMP lowering); other kinds go to the base
   * printer, which is kind-agnostic. */
  void Dispatch_(const ForObj* op) final;

  void GenerateForwardFunctionDeclarations(ffi::String global_symbol,
                                           const ffi::Array<Type>& arg_types,
                                           const Type& ret_type) override;
  ffi::Array<ffi::String> GetFunctionNames() { return function_names_; }

 protected:
  bool IsScopePartOfType() const final { return false; }
  void EmitPreamble_(std::ostream& os) const final;

 private:
  struct FunctionInfo {
    std::string func_name;
    int64_t num_args;
    std::string resource_handle_name;
  };
  std::string module_name_;
  std::unordered_map<std::string, std::string> declared_globals_;
  ffi::Array<ffi::String> function_names_;
  bool emit_asserts_{false};
  bool emit_fwd_func_decl_{true};
  bool uses_half_{false};
  std::unordered_set<const ForObj*> omp_chain_members_;

  FunctionInfo GetFunctionInfo(const CallObj* op, bool has_resource_handle);
  std::string GetPackedName(const CallObj* op);
  void PrintGetFuncFromBackend(const std::string& func_name, const std::string& packed_func_name);
  void PrintFuncCall(const std::string& packed_func_name, int num_args);
  void PrintFuncCallC(const std::string& packed_func_name, int num_args,
                      const std::string& resource_handle_name);

  template <typename T>
  inline void PrintTernaryCondExpr(const T* op, const char* compare, std::ostream& os);
};

}  // namespace codegen
}  // namespace tvm

#endif  // TILELANG_CPU_CODEGEN_CODEGEN_C_H_
