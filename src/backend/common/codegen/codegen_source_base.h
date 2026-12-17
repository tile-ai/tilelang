/*!
 * \file backend/common/codegen/codegen_source_base.h
 * \brief Self-hosted source codegen base class (zero dependency on private
 *        tvm-tirx/src/* headers).
 */
#ifndef TILELANG_BACKEND_COMMON_CODEGEN_CODEGEN_SOURCE_BASE_H_
#define TILELANG_BACKEND_COMMON_CODEGEN_CODEGEN_SOURCE_BASE_H_

#include <tvm/codegen/codegen.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/string.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/type.h>
#include <tvm/ir/unique_name_supply.h>
#include <tvm/runtime/memory_scope.h>

#include <functional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "support/prim_expr_utils.h"
#include "support/tl_export.h"

namespace tvm {
namespace tl {
namespace codegen {

/*!
 * \brief Base class for text-based code generators (SSA/scope/identifier
 * management).
 */
class TL_DLL CodeGenSourceBase {
public:
  virtual ~CodeGenSourceBase() = default;

  /*! \brief Register constant value to avoid creating redundant SSA bindings.
   */
  void MarkConst(std::string value);

  /*! \brief Print C type representation of a PrimType. */
  virtual void PrintType(const PrimType &type, std::ostream &os);

  /*! \brief Print C type representation of a general Type. */
  virtual void PrintType(const Type &type, std::ostream &os);

protected:
  struct SSAEntry {
    std::string vid;
    int scope_id;
  };

  void ClearFuncState();
  void PrintIndent();
  std::string AllocVarID(const tvm::VarObj *v);
  std::string AllocVarID(const tvm::VarObj *v, std::string name_hint);
  std::string GetVarID(const tvm::VarObj *v) const;
  ffi::Optional<runtime::MemoryScope>
  GetStorageScope(const tvm::VarObj *var) const {
    if (auto it = alloc_storage_scope_.find(var);
        it != alloc_storage_scope_.end()) {
      return it->second;
    }
    return tl::GetVarMemoryScope(var);
  }
  std::string SSAGetID(std::string src, const Type &t, bool can_reuse = true);
  int BeginScope();
  void EndScope(int scope_id);

  virtual void PrintSSAAssign(const std::string &target, const std::string &src,
                              const Type &t) = 0;

  std::ostringstream decl_stream;
  std::ostringstream stream;
  std::ostringstream fwd_decl_stream;
  std::unordered_map<const tvm::VarObj *, std::string> var_idmap_;
  std::unordered_map<const tvm::VarObj *, runtime::MemoryScope>
      alloc_storage_scope_;
  UniqueNameSupply name_supply_;
  int indent_{0};

private:
  std::unordered_map<std::string, SSAEntry> ssa_assign_map_;
  std::vector<bool> scope_mark_;
};

/*! \brief Create a source module via tvm-tirx's registered FFI factory. */
TL_DLL ffi::Module SourceModuleCreate(std::string code, std::string fmt);

/*! \brief Create a C source module via tvm-tirx's registered FFI factory. */
TL_DLL ffi::Module
CSourceModuleCreate(const ffi::String &code, const ffi::String &fmt,
                    const ffi::Array<ffi::String> &func_names,
                    const ffi::Array<ffi::String> &const_vars = {});

} // namespace codegen
} // namespace tl
} // namespace tvm

#endif // TILELANG_BACKEND_COMMON_CODEGEN_CODEGEN_SOURCE_BASE_H_
