/*!
 * \file ascend/codegen/codegen_ascend_aicpu.cc
 * \brief Scalar body and device entry emission for AI CPU metadata.
 */
#include "codegen_ascend_aicpu.h"
#include "ascend/runtime/ascend_aicpu_arg_pack.h"
#include "support/check.h"

#include <algorithm>
#include <sstream>
#include <string>

#include <tvm/ir/type_functor.h>
#include <tvm/tirx/expr.h>

namespace tvm {
namespace codegen {

void CodeGenTileLangAscendAicpu::Initialize() {
  Init(false);
  preamble_stream_
      << "#include <stdint.h>\n#include <math.h>\n"
         "#include <string.h>\n#include <assert.h>\n#include "
         "\"aicpu_api.h\"\n"
         "template<typename T> static T tl_aicpu_arg(const unsigned char* "
         "data) {\n"
         "  T value; memcpy(&value, data, sizeof(T)); return value;\n}\n";
}

/*!
 * \brief Give the generated tl_aicpu_body helper internal linkage.
 * The device entry is emitted separately by EmitKernelEntry; static here only
 * controls the typed computation helper's visibility in this translation unit.
 */
void CodeGenTileLangAscendAicpu::PrintFuncPrefix(std::ostream &os) {
  os << "static ";
}

/*!
 * \brief Validate AI CPU storage scopes without emitting address qualifiers.
 * GM pointers and local storage use ordinary C++ declarations, so global,
 * local, local.var and the default scope need no qualifier. Other scopes are
 * rejected. This overrides CodeGenC's global-only check to allow supported
 * local storage.
 */
void CodeGenTileLangAscendAicpu::PrintStorageScope(const std::string &scope,
                                                   std::ostream &) {
  ICHECK(scope.empty() || scope == "global" ||
         (scope == "local" || scope == "local.var"))
      << "ascend_aicpu cannot use storage scope " << scope;
}

/*!
 * \brief Bind residual unit thread axes to the sole logical index, zero.
 * The AI CPU validator permits only unit thread extents. This maps TIR
 * execution coordinates, not OS threads or physical CPU cores; serial loop
 * variables are unaffected.
 * Override CodeGenC's unimplemented binding for surviving thread_extent nodes.
 * This override can be removed if lowering eliminates those bindings first.
 */
void CodeGenTileLangAscendAicpu::BindThreadIndex(const IterVar &iv) {
  var_idmap_[iv->var.get()] = "0";
}

void CodeGenTileLangAscendAicpu::VisitStmt_(const AssertStmtNode *op) {
  std::string condition = PrintExpr(op->condition);
  PrintIndent();
  stream << "assert(" << condition << ");\n";
}

template <typename T>
void CodeGenTileLangAscendAicpu::PrintTernaryCondExpr_(const T *op,
                                                       const char *compare,
                                                       std::ostream &os) {
  // Materialize each operand independently; expression text may refer to
  // mutable GM state or an impure call.
  std::ostringstream temp_a;
  VisitExpr(op->a, temp_a);
  std::string a_id = name_supply_->FreshName("v_");
  PrintSSAAssign(a_id, temp_a.str(), op->a.dtype());
  std::ostringstream temp_b;
  VisitExpr(op->b, temp_b);
  std::string b_id = name_supply_->FreshName("v_");
  PrintSSAAssign(b_id, temp_b.str(), op->b.dtype());
  os << "((" << a_id << ") " << compare << " (" << b_id << ") ? (" << a_id
     << ") : (" << b_id << "))";
}

void CodeGenTileLangAscendAicpu::VisitExpr_(const MinNode *op,
                                            std::ostream &os) {
  PrintTernaryCondExpr_(op, "<", os);
}

void CodeGenTileLangAscendAicpu::VisitExpr_(const MaxNode *op,
                                            std::ostream &os) {
  PrintTernaryCondExpr_(op, ">", os);
}

void CodeGenTileLangAscendAicpu::AddFunction(const GlobalVar &gvar,
                                             const PrimFunc &func) {
  PrimFunc body =
      WithAttr(func, tvm::attr::kGlobalSymbol, ffi::String("tl_aicpu_body"));
  // Aliasing is allowed unless proven by an explicit contract.
  body = WithoutAttr(body, tirx::attr::kNoAlias);
  CodeGenC::AddFunction(gvar, body);
  EmitKernelEntry(func);
}

/*!
 * \brief Decode the shared ACL Host parameter layout for the typed body.
 */
void CodeGenTileLangAscendAicpu::EmitKernelEntry(const PrimFunc &func) {
  ffi::Array<DLDataType> types;
  for (const Var &var : func->params)
    types.push_back(var.dtype());
  // Match the Ascend layout rules through the AI CPU planner shared with Host.
  auto plan = ascend::MakeAicpuArgPackPlan(types, "tl_aicpu_kernel_entry");
  std::ostringstream entry;
  // The header embeds the ABI and total size as ELF data for loading checks.
  // C linkage fixes the entry symbol registered through aclrtRegisterCpuFunc.
  entry << "\n#define TL_AICPU_ARG_BYTES " << plan.buffer_size
        << "\n#include <tl_templates/ascend/aicpu_abi.h>\n"
        << "extern \"C\" __global__ __aicpu__ uint32_t "
           "tl_aicpu_kernel_entry(void* raw) {\n"
        << "  const auto* args = static_cast<const unsigned char*>(raw);\n"
        << "  tl_aicpu_body(";
  // Preserve FunctionInfo parameter order and the planner's byte offsets.
  for (size_t i = 0; i < func->params.size(); ++i) {
    const Var &var = func->params[i];
    DataType dtype = var.dtype();
    ICHECK(dtype.lanes() == 1 &&
           (dtype.is_handle() || dtype.is_bool() ||
            ((dtype.is_int() || dtype.is_uint()) &&
             (dtype.bits() == 32 || dtype.bits() == 64)) ||
            (dtype.is_float() && dtype.bits() == 32)))
        << "ascend_aicpu unsupported argument dtype: " << dtype;
    if (i)
      entry << ", ";
    std::ostringstream type;
    // Retain pointer element types; dtype alone only identifies a handle.
    PrintType(GetType(var), type);
    // memcpy restores pointers/scalars without numeric conversion, unaligned
    // loads or aliasing violations. Float32 keeps its IEEE representation and
    // boolean bytes have already been normalized by the shared Host packer.
    entry << "tl_aicpu_arg<" << type.str() << ">(args + " << plan.args[i].offset
          << ")";
  }
  entry << ");\n  AscendC::DataStoreBarrier();\n  return 0;\n}\n";
  BeginRawSource();
  stream << entry.str();
  EndRawSource();
}

} // namespace codegen
} // namespace tvm
