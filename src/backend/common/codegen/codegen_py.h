/*!
 * \file codegen_py.h
 * \brief Common utilities to generate simple Python code.
 */
#ifndef TVM_TL_TARGET_CODEGEN_PY_H_
#define TVM_TL_TARGET_CODEGEN_PY_H_

#include <tvm/codegen/codegen.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/string.h>
#include <tvm/ir/expr_functor.h>
#include <tvm/ir/op.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/unique_name_supply.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/abi.h>
#include <tvm/tirx/op/attr.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/type.h>

#include <sstream>
#include <string>
#include <unordered_map>

#include "backend/common/codegen/codegen_source_base.h"
#include "support/check.h"
#include "support/tl_export.h"

namespace tvm {
namespace codegen {

using namespace tirx;

/*!
 * \brief A base class to generate simple Python code.
 */
class TL_DLL CodeGenTileLangPY
    : public tvm::ExprFunctor<void(const Expr &, std::ostream &)>,
      public StmtFunctor<void(const Stmt &)>,
      public tl::codegen::CodeGenSourceBase {
public:
  using tvm::ExprFunctor<void(const Expr &, std::ostream &)>::Dispatch;
  using tvm::ExprFunctor<void(const Expr &, std::ostream &)>::Dispatch_;
  using StmtFunctor::Dispatch;
  using StmtFunctor::Dispatch_;

  /*!
   * \brief Add the function definition to the generated module.
   * \param gvar The GlobalVar representing the function.
   * \param func The function to be compiled.
   */
  virtual void AddFunction(const GlobalVar &gvar, const tirx::Function &func);

  /*!
   * \brief Finalize the compilation and return the code.
   * \return The code.
   */
  virtual std::string Finish();

protected:
  /*!
   * \brief Get the name of a declared function
   * \param gvar The GlobalVar of the function
   * \returns The string name of the function
   */
  ffi::String GetFunctionName_(const GlobalVar &gvar);

  /*!
   * \brief Reserve the function name in the generated module.
   *
   * \param gvar The GlobalVar representing the function.
   * \param func The function to be compiled.
   */
  virtual void RegisterFunction_(const GlobalVar &gvar,
                                 const tirx::Function &func);

  /*!
   * \brief Initialize codegen state for generating f.
   * \param f The function to be compiled.
   */
  virtual void InitFuncState_(const tirx::Function &f);

  /*! \brief Print the function signature before ":"
   * \param function_name The name of the function
   * \param func The function whose signature should be printed
   * \param os The output stream
   */
  virtual void PrintFunctionSignature_(const ffi::String &function_name,
                                       const tirx::Function &func,
                                       std::ostream &os); // NOLINT(*)

  /*!
   * \brief Print the function decorator
   * \param os The output stream
   */
  virtual void PrintFuncDecorator_(std::ostream &os) {} // NOLINT(*)

  /*!
   * \brief Insert statement before function body.
   * \param f The function to be compiled.
   */
  virtual void PreFunctionBody_(const tirx::Function &f) {}

protected:
  /*! \brief reserves common Python keywords */
  void ReserveKeywordsAsUnique_();

  void PrintSSAAssign(const std::string &target, const std::string &src,
                      const Type &t) override;

protected:
  using CodeGenSourceBase::PrintType;
  /*!
   * \brief Print the type representation.
   * \param type The type representation.
   * \param os The output stream
   */
  void PrintType(const PrimType &type, std::ostream &os) override; // NOLINT(*)

  /*!
   * \brief Print the Stmt n to CodeGenTileLangPY->stream
   * \param n The statement to be printed.
   */
  void PrintStmt_(const Stmt &n) { Dispatch(n); }
  /*!
   * \brief Print the expression n into os
   * \param n The expression to be printed.
   * \param os The output stream
   */
  void PrintExpr_(const PrimExpr &n, std::ostream &os) { // NOLINT(*)
    Dispatch(n, os);
  }
  void PrintExpr_(const Expr &n, std::ostream &os) { // NOLINT(*)
    Dispatch(n, os);
  }
  /*!
   * \brief Same as PrintExpr_, but simply returns result string
   * \param n The expression to be printed.
   */
  std::string PrintExpr_(const PrimExpr &n) {
    std::ostringstream os;
    PrintExpr_(n, os);
    return os.str();
  }
  std::string PrintExpr_(const Expr &n) {
    std::ostringstream os;
    PrintExpr_(n, os);
    return os.str();
  }

  // expression
  void Dispatch_(const VarObj *op, std::ostream &os) override;      // NOLINT(*)
  void Dispatch_(const IntImmObj *op, std::ostream &os) override;   // NOLINT(*)
  void Dispatch_(const FloatImmObj *op, std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const StringImmObj *op,
                 std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::CastObj *op,
                 std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::AddObj *op,
                 std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::SubObj *op,
                 std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::MulObj *op,
                 std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::DivObj *op,
                 std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::ModObj *op,
                 std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::MinObj *op,
                 std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::MaxObj *op,
                 std::ostream &os) override;                        // NOLINT(*)
  void Dispatch_(const prim::EQObj *op, std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::NEObj *op, std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::LTObj *op, std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::LEObj *op, std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::GTObj *op, std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::GEObj *op, std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::AndObj *op,
                 std::ostream &os) override;                        // NOLINT(*)
  void Dispatch_(const prim::OrObj *op, std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::NotObj *op,
                 std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::LShiftObj *op,
                 std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::RShiftObj *op,
                 std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::BitwiseAndObj *op,
                 std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::BitwiseOrObj *op,
                 std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::BitwiseXorObj *op,
                 std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::BitwiseNotObj *op,
                 std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::SelectObj *op,
                 std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const prim::RampObj *op,
                 std::ostream &os) override;                    // NOLINT(*)
  void Dispatch_(const CallObj *op, std::ostream &os) override; // NOLINT(*)
  void Dispatch_(const TensorLoadObj *op,
                 std::ostream &os) override; // NOLINT(*)

  // statement
  void Dispatch_(const TensorStoreObj *op) override;
  void Dispatch_(const BindObj *op) override;
  virtual void DispatchAllocTensor_(const BindObj *op,
                                    const CallObj *buffer_call);
  virtual void DispatchDeclTensor_(const BindObj *op,
                                   const CallObj *buffer_call);
  void Dispatch_(const RegionStmtObj *op) override;
  void Dispatch_(const ForObj *op) override;
  void Dispatch_(const WhileObj *op) override;
  void Dispatch_(const ReturnObj *op) override;
  void Dispatch_(const BreakObj *op) override;
  void Dispatch_(const ContinueObj *op) override;
  void Dispatch_(const IfObj *op) override;
  void Dispatch_(const SeqStmtObj *op) override;
  void Dispatch_(const EvaluateObj *op) override;
  void Dispatch_(const AssertStmtObj *op) override;

protected:
  // Get a string of type casting
  virtual std::string CastFromTo_(const std::string &value,
                                  const PrimType &from, const PrimType &target);

  virtual void PrintBinaryExpr_(const std::string &opstr, const PrimType &dtype,
                                PrimExpr lhs, PrimExpr rhs,
                                std::ostream &os); // NOLINT(*)
  virtual void PrintBinaryIntrinsic_(const CallObj *op, const char *opstr,
                                     std::ostream &os); // NOLINT(*)

  /*!
   * \brief Print external function call.
   * \param ret_type The return type.
   * \param global_symbol The symbolic name of the target function.
   * \param args The arguments to the function.
   * \param skip_first_arg Whether to skip the first arguments.
   * \param os The output stream.
   */
  virtual void PrintCallExtern_(Type ret_type, ffi::String global_symbol,
                                const ffi::Array<Expr> &args,
                                bool skip_first_arg,
                                std::ostream &os); // NOLINT(*)

  // Print reference to a tensor buffer as type t in index.
  virtual std::string GetBufferRef_(const PrimType &t, const VarObj *buffer,
                                    PrimExpr index);

  /*!
   * \brief Register the data type of buf_var
   * \param buf_var The buffer variable.
   * \param t The type to be checked.
   */
  void RegisterHandleType_(const VarObj *buf_var, const PrimType &t);

  /*!
   * \brief If buffer is allocated as type t.
   * \param buf_var The buffer variable.
   * \param t The type to be checked.
   */
  bool HandleTypeMatch_(const VarObj *buf_var, const PrimType &t) const;

protected:
  /*! \brief the storage scope of allocation */
  std::unordered_map<const VarObj *, runtime::MemoryScope> alloc_storage_scope_;

  /*! \brief Record of ops that have pre-defined global symbol. */
  decltype(Op::GetAttrMap(
      tvm::tirx::op_attr::kGlobalSymbol)) op_attr_global_symbol_ =
      Op::GetAttrMap(tvm::tirx::op_attr::kGlobalSymbol);

  // cache commonly used ops
  const Op &builtin_call_extern_ = tirx::call_extern_op();
  const Op &builtin_call_pure_extern_ = tirx::call_pure_extern_op();

private:
  /*! \brief the data type of allocated buffers */
  std::unordered_map<const VarObj *, PrimType> handle_data_type_;

  /* \brief Map of GlobalVar to their symbol.
   *
   * For externally-exposed functions, this is given by the
   * tvm::attr::kGlobalSymbol attribute of the tirx::Function. For internal
   * functions, this is the name of the function's GlobalVar, possibly
   * altered to prevent duplicate names.
   */
  std::unordered_map<GlobalVar, ffi::String> internal_functions_;

  /* \brief Name supply to generate unique function names */
  UniqueNameSupply func_name_supply_;

  /*!
   * \brief Escape a string to be a valid Python double-quoted string literal.
   * \param s The input string to escape.
   * \param os The output stream to write the escaped string to.
   */
  void EscapeStringLiteral_(const std::string &s, std::ostream &os);
};

} // namespace codegen
} // namespace tvm
#endif // TVM_TL_TARGET_CODEGEN_PY_H_
