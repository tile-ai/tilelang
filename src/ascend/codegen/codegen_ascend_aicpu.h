/*!
 * \file ascend/codegen/codegen_ascend_aicpu.h
 * \brief Scalar AI CPU code generator using the raw_args_v1 launch ABI.
 */
#ifndef TVM_TL_ASCEND_CODEGEN_CODEGEN_ASCEND_AICPU_H_
#define TVM_TL_ASCEND_CODEGEN_CODEGEN_ASCEND_AICPU_H_

#include <iosfwd>
#include <string>

#include "backend/common/codegen/codegen_c_base.h"

namespace tvm {
namespace codegen {

class CodeGenTileLangAscendAicpu final : public CodeGenTileLangCBase {
public:
  using CodeGenC::PrintType;

  void Initialize();
  void AddFunction(const GlobalVar &gvar, const PrimFunc &func) final;
  void PrintFuncPrefix(std::ostream &os) final;
  void PrintStorageScope(const std::string &scope, std::ostream &os) final;
  void BindThreadIndex(const IterVar &iv) final;
  void VisitStmt_(const AssertStmtNode *op) final;
  void VisitExpr_(const MinNode *op, std::ostream &os) final;
  void VisitExpr_(const MaxNode *op, std::ostream &os) final;

private:
  template <typename T>
  void PrintTernaryCondExpr_(const T *op, const char *compare,
                             std::ostream &os);
  void EmitKernelEntry(const PrimFunc &func);
};

} // namespace codegen
} // namespace tvm

#endif // TVM_TL_ASCEND_CODEGEN_CODEGEN_ASCEND_AICPU_H_
