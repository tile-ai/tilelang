/*!
 * \file cpu/codegen/codegen_c.h
 * \brief Generate C code when target is c (CPU).
 */
#ifndef TILELANG_CPU_CODEGEN_CODEGEN_C_H_
#define TILELANG_CPU_CODEGEN_CODEGEN_C_H_

#include "support/check.h"
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "backend/common/codegen/codegen_c_base.h"
#include "tvm/target/codegen.h"
#include <tvm/tirx/expr.h>

namespace tvm {
namespace codegen {

class CodeGenTileLangC : public CodeGenTileLangCBase {
public:
  CodeGenTileLangC();
  void Init(bool output_ssa, bool emit_asserts, bool emit_fwd_func_decl,
            std::string target_str,
            const std::unordered_set<std::string> &devices);

  void InitGlobalContext();
  // Override this as a work around for non tvm runtime code generations
  void AddFunction(const PrimFunc &f);

  /*!
   * \brief Add functions from the (unordered) range to the current module in a
   * deterministic order. This helps with debugging.
   *
   * \param functions A vector of unordered range of current module.
   */
  void AddFunctionsOrdered(
      std::vector<std::pair<tvm::GlobalVar, tvm::BaseFunc>> functions);
  void DefineModuleName();

  using CodeGenC::PrintType;
  void PrintType(DataType t, std::ostream &os) final; // NOLINT(*)
  void PrintFuncPrefix(std::ostream &os) final;       // NOLINT(*)

  // overload visitor functions
  void VisitExpr_(const BroadcastNode *op, std::ostream &os) final; // NOLINT(*)
  void VisitExpr_(const CallNode *op, std::ostream &os) override;   // NOLINT(*)
  // overload comparisons, logical ops, min, max, and select for scalar ternary
  // and SIMD vector helpers
  void VisitExpr_(const LTNode *op, std::ostream &os) final;       // NOLINT(*)
  void VisitExpr_(const LENode *op, std::ostream &os) final;       // NOLINT(*)
  void VisitExpr_(const GTNode *op, std::ostream &os) final;       // NOLINT(*)
  void VisitExpr_(const GENode *op, std::ostream &os) final;       // NOLINT(*)
  void VisitExpr_(const EQNode *op, std::ostream &os) final;       // NOLINT(*)
  void VisitExpr_(const NENode *op, std::ostream &os) final;       // NOLINT(*)
  void VisitExpr_(const AndNode *op, std::ostream &os) final;      // NOLINT(*)
  void VisitExpr_(const OrNode *op, std::ostream &os) final;       // NOLINT(*)
  void VisitExpr_(const NotNode *op, std::ostream &os) final;      // NOLINT(*)
  void VisitExpr_(const MinNode *op, std::ostream &os) final;      // NOLINT(*)
  void VisitExpr_(const MaxNode *op, std::ostream &os) final;      // NOLINT(*)
  void VisitExpr_(const SelectNode *op, std::ostream &os) final;   // NOLINT(*)
  void VisitExpr_(const ShuffleNode *op, std::ostream &os) final;  // NOLINT(*)
  void VisitExpr_(const FloatImmNode *op, std::ostream &os) final; // NOLINT(*)
  void PrintVecElemLoad(const std::string &vec, DataType t, int i,
                        std::ostream &os) final; // NOLINT(*)
  void PrintVecElemStore(const std::string &vec, DataType t, int i,
                         const std::string &value) final;       // NOLINT(*)
  void PrintVecConstructor(DataType t, std::ostream &os) final; // NOLINT(*)
  std::string GetVecLoad(DataType t, const BufferNode *buffer,
                         PrimExpr base) final; // NOLINT(*)
  void PrintVecStore(const BufferNode *buffer, DataType t, PrimExpr base,
                     const std::string &value) final; // NOLINT(*)
  std::string CastFromTo(std::string value, DataType from,
                         DataType target) final; // NOLINT(*)
  void PrintVecElemLoadExpr(DataType t, int i, const std::string &value,
                            std::ostream &os) final; // NOLINT(*)

  void VisitStmt_(const AssertStmtNode *op) final;  // NOLINT(*)
  void VisitStmt_(const AllocBufferNode *op) final; // NOLINT(*)
  /*! \brief Emit `#pragma omp parallel for [collapse(n)] [num_threads(m)]`
   * for kParallel loops (CPU OpenMP lowering); other kinds go to the base
   * printer, which is kind-agnostic. */
  void VisitStmt_(const ForNode *op) final; // NOLINT(*)

  void GenerateForwardFunctionDeclarations(ffi::String global_symbol,
                                           const ffi::Array<Type> &arg_types,
                                           const Type &ret_type) override;
  ffi::Array<ffi::String> GetFunctionNames() { return function_names_; }

protected:
  void EmitPreamble_(std::ostream &os) const final;

private:
  /* \brief Internal structure to store information about function calls */
  struct FunctionInfo {
    /* \brief function name */
    std::string func_name;
    /* number of arguments required by the function */
    int64_t num_args;
    /* \brief name of resource_handle to pass */
    std::string resource_handle_name;
  };
  std::string module_name_;
  /* \brief mapping global packed func to the unique name */
  std::unordered_map<std::string, std::string> declared_globals_;
  /* \brief names of the functions declared in this module */
  ffi::Array<ffi::String> function_names_;
  /*! \brief whether to emit asserts in the resulting C code */
  bool emit_asserts_;
  /*! \brief whether to emit forward function declarations in the resulting C
   * code */
  bool emit_fwd_func_decl_;
  /*! \brief whether a `half` type was printed, which common.h provides only
   * under TL_ENABLE_FP16 */
  bool uses_half_{false};
  /*! \brief For-node identities of the kParallel loops that are members of
   * the `#pragma omp parallel for [collapse(n)]` chain currently being
   * printed; they must not re-emit the pragma. Identity-based so that a
   * different kParallel loop reached through wrapper statements inside the
   * chain body still gets its own pragma. */
  std::unordered_set<const ForNode *> omp_chain_members_;

  FunctionInfo GetFunctionInfo(const CallNode *op, bool has_resource_handle);
  std::string GetPackedName(const CallNode *op);
  void PrintGetFuncFromBackend(const std::string &func_name,
                               const std::string &packed_func_name);
  void PrintFuncCall(const std::string &packed_func_name, int num_args);
  void PrintFuncCallC(const std::string &packed_func_name, int num_args,
                      const std::string &resource_handle_name);

  /*!
   * \brief Print ternary conditional operator implementing binary `op`
   * Forces the operands to be in SSA form.
   * \param op binary operator being expressed
   * \param compare string representation of comparison operator
   * \param os stream reference to print into
   */
  template <typename T>
  inline void PrintTernaryCondExpr(const T *op, const char *compare,
                                   std::ostream &os); // NOLINT(*)

  /*! \brief True when `t` is a vector type backed by `struct vec_type`
   * (fp16 `half` or non-GNU/Clang compilers) rather than a native
   * `vector_size` type. */
  static bool UsesStructVecType(DataType t);
  /*! \brief Format an element pointer expression `ptr + index` for `buffer` at
   * `base` for unaligned-safe native vector loads/stores. */
  std::string GetVecPtr(const BufferNode *buffer, PrimExpr base);
};

} // namespace codegen
} // namespace tvm

#endif // TILELANG_CPU_CODEGEN_CODEGEN_C_H_
