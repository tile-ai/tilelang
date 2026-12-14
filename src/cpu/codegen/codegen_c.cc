/*!
 * \file cpu/codegen/codegen_c.cc
 */
#include "codegen_c.h"

#include <tvm/codegen/codegen.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/module.h>
#include <tvm/ir/function.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/op/abi.h>
#include <tvm/tirx/op/memory.h>

#include <cmath>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>

#include "backend/common/codegen/codegen_utils.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "transform/common/attr.h"

namespace tvm {
namespace codegen {

namespace {
constexpr const char* kCPUNumThreadsAttr = "tl.cpu_num_threads";
constexpr const char* kNonRestrictParamsAttr = "tl.non_restrict_params";

const ForObj* UnwrapSingleFor(const SeqStmt& body) {
  if (body->seq.size() == 1) {
    return body->seq[0].as<ForObj>();
  }
  return nullptr;
}
}  // namespace

using namespace ffi;

CodeGenTileLangC::CodeGenTileLangC() {
  module_name_ = name_supply_->FreshName(ffi::symbol::tvm_ffi_library_ctx);
}

void CodeGenTileLangC::Init(bool output_ssa, bool emit_asserts, bool emit_fwd_func_decl,
                            std::string target_str,
                            const std::unordered_set<std::string>& devices) {
  (void)devices;
  emit_asserts_ = emit_asserts;
  emit_fwd_func_decl_ = emit_fwd_func_decl;
  declared_globals_.clear();
  preamble_stream_ << "// tilelang target: " << target_str << "\n";
  CodeGenC::Init(output_ssa);
}

void CodeGenTileLangC::EmitPreamble_(std::ostream& os) const {
  if (uses_half_ || HasImportedC()) {
    os << "#define TL_ENABLE_FP16 1\n";
  }
  os << "#include <tl_templates/cpu/common.h>\n\n";
}

void CodeGenTileLangC::InitGlobalContext() {
  decl_stream << "void* " << ffi::symbol::tvm_ffi_library_ctx << " = NULL;\n";
}

void CodeGenTileLangC::DefineModuleName() {
  decl_stream << "void* " << module_name_ << " = NULL;\n";
}

void CodeGenTileLangC::GenerateForwardFunctionDeclarations(String global_symbol,
                                                           const Array<Type>& arg_types,
                                                           const Type& ret_type) {
  if (!emit_fwd_func_decl_) {
    return;
  }
  for (const auto& func_already_defined : GetFunctionNames()) {
    if (global_symbol == func_already_defined) {
      return;
    }
  }
  this->PrintFuncPrefix(fwd_decl_stream);
  this->PrintType(ret_type, fwd_decl_stream);
  fwd_decl_stream << " " << global_symbol << "(";
  for (size_t i = 0; i < arg_types.size(); ++i) {
    if (i > 0) {
      fwd_decl_stream << ", ";
    }
    this->PrintType(arg_types[i], fwd_decl_stream);
  }
  fwd_decl_stream << ");\n";
}

void CodeGenTileLangC::PrintFuncPrefix(std::ostream& os) {
  os << "#ifdef __cplusplus\n"
     << "extern \"C\"\n"
     << "#endif\n";
}

void CodeGenTileLangC::PrintType(const Type& t, std::ostream& os) {
  if (const auto* ptr = t.as<PtrTypeObj>()) {
    if (const auto* elem = ptr->element_type.as<PrimTypeObj>();
        elem != nullptr && ffi::GetRef<PrimType>(elem) == PrimType::Bool()) {
      os << "int8_t*";
      return;
    }
  }
  CodeGenC::PrintType(t, os);
}

void CodeGenTileLangC::PrintType(const PrimType& t, std::ostream& os) {
  if (t.IsVoid()) {
    os << "void";
    return;
  }
  int lanes = t.lanes();
  if (t.MatchesCode(DLDataTypeCode::kDLOpaqueHandle)) {
    ICHECK_EQ(lanes, 1) << "does not support vector types";
    os << "void*";
    return;
  }
  if (t.MatchesCode(DLDataTypeCode::kDLBool) && lanes == 1) {
    os << "bool";
    return;
  }
  bool fail = false;
  if (t.MatchesCode(DLDataTypeCode::kDLFloat)) {
    switch (t.bits()) {
      case 16:
        uses_half_ = true;
        os << "half";
        break;
      case 32:
        os << "float";
        break;
      case 64:
        os << "double";
        break;
      default:
        fail = true;
        break;
    }
    if (!fail && lanes == 1) return;
    if (!fail && (lanes >= 2 && lanes <= 16)) {
      os << lanes;
      return;
    }
  } else if (t.MatchesCode(DLDataTypeCode::kDLUInt) || t.MatchesCode(DLDataTypeCode::kDLInt)) {
    if (t.MatchesCode(DLDataTypeCode::kDLUInt)) {
      os << 'u';
    }
    switch (t.bits()) {
      case 8:
        os << "int8_t";
        break;
      case 16:
        os << "int16_t";
        break;
      case 32:
        os << "int32_t";
        break;
      case 64:
        os << "int64_t";
        break;
      case 1:
        os << "int32_t";
        break;
      default:
        fail = true;
        break;
    }
    if (!fail && lanes == 1) return;
    if (!fail && (lanes >= 2 && lanes <= 16)) {
      os << lanes;
      return;
    }
  }
  LOG(FATAL) << "Cannot convert type " << t << " to C type";
}

void CodeGenTileLangC::Dispatch_(const prim::BroadcastObj* op, std::ostream& os) {
  std::string v = PrintExpr(op->value);
  PrimType dtype = op->ty.as_or_throw<PrimType>();
  int lanes = dtype.lanes();
  os << "((";
  PrintType(dtype, os);
  os << ")(";
  for (int i = 0; i < lanes; ++i) {
    if (i != 0) os << ", ";
    os << v;
  }
  os << "))";
}

void CodeGenTileLangC::PrintGetFuncFromBackend(const std::string& func_name,
                                               const std::string& packed_func_name) {
  this->PrintIndent();
  this->stream << "if (" << packed_func_name << " == NULL) {\n";
  int packed_func_if_scope = this->BeginScope();
  this->PrintIndent();
  this->stream << "if (TVMBackendGetFuncFromEnv(" << module_name_ << ", \"" << func_name
               << "\", &" << packed_func_name << ") != 0) {\n";
  int get_func_env_scope = this->BeginScope();
  this->PrintIndent();
  this->stream << "return -1;\n";
  this->EndScope(get_func_env_scope);
  this->PrintIndent();
  this->stream << "}\n";
  this->EndScope(packed_func_if_scope);
  this->PrintIndent();
  this->stream << "}\n";
}

void CodeGenTileLangC::PrintFuncCall(const std::string& packed_func_name, int num_args) {
  this->PrintIndent();
  std::string ret_val = name_supply_->FreshName("ret_val");
  std::string ret_type_code = name_supply_->FreshName("ret_type_code");
  this->stream << "TVMFFIAny " << ret_val << ";\n";
  this->PrintIndent();
  this->stream << "int " << ret_type_code << ";\n";
  this->PrintIndent();
  this->stream << "if (TVMFuncCall(" << packed_func_name << ", (TVMFFIAny*) stack_value"
               << ", (int*) stack_tcode, " << num_args << ", &" << ret_val << ", &"
               << ret_type_code << ") != 0) {\n";
  int func_call_scope = this->BeginScope();
  this->PrintIndent();
  this->stream << "return -1;\n";
  this->EndScope(func_call_scope);
  this->PrintIndent();
  this->stream << "}\n";
}

void CodeGenTileLangC::PrintFuncCallC(const std::string& packed_func_name, int num_args,
                                      const std::string& resource_handle_name) {
  this->PrintIndent();
  std::string ret_val = name_supply_->FreshName("ret_val");
  std::string ret_type_code = name_supply_->FreshName("ret_type_code");
  this->stream << "TVMFFIAny " << ret_val << ";\n";
  this->PrintIndent();
  this->stream << "int " << ret_type_code << ";\n";
  this->PrintIndent();
  this->stream << "if (" << packed_func_name << "( (TVMFFIAny*) stack_value "
               << ", (int*) stack_tcode, " << num_args << ", &" << ret_val << ", &"
               << ret_type_code << ", " << resource_handle_name << ") != 0){\n";
  int func_call_scope = this->BeginScope();
  this->PrintIndent();
  this->stream << "return -1;\n";
  this->EndScope(func_call_scope);
  this->PrintIndent();
  this->stream << "}\n";
}

void CodeGenTileLangC::AddFunction(const GlobalVar& gvar, const tirx::Function& f) {
  RegisterFunctionName(gvar, f);
  AddFunction(f);
}

void CodeGenTileLangC::AddFunction(const tirx::Function& f) {
  this->InitFuncState(f);
  ReserveKeywordsAsUnique();

  auto global_symbol = f->GetAttr<String>(tvm::attr::kGlobalSymbol);
  ICHECK(global_symbol) << "CodeGenC: Expect tirx::Function to have the global_symbol attribute";
  function_names_.push_back(global_symbol.value());
  bool no_alias = f->HasNonzeroAttr(tirx::attr::kNoAlias.name);
  std::unordered_set<const VarObj*> non_restrict;
  if (auto opt = f->GetAttr<Array<Var>>(kNonRestrictParamsAttr)) {
    for (const Var& v : opt.value()) {
      non_restrict.insert(v.get());
    }
  }

  this->PrintFuncPrefix(stream);
  this->PrintType(f->ret_type, stream);
  this->PrintExtraAttrs(f, stream);
  this->stream << " " << static_cast<std::string>(global_symbol.value()) << "(";

  for (size_t i = 0; i < f->params.size(); ++i) {
    Var v = f->params[i];
    std::string vid = AllocVarID(v.get());
    if (i != 0) stream << ", ";
    Type vty = v->ty;
    if (const auto* tensor_ty = vty.as<tirx::TensorTypeObj>()) {
      vty = tensor_ty->DataPtrType();
    }
    if (const auto* ptr = vty.as<PtrTypeObj>()) {
      if (ptr->scope == runtime::MemoryScope::Get("grid_constant")) {
        stream << "__grid_constant__ const ";
        this->PrintType(ptr->element_type, stream);
        stream << ' ' << vid;
        continue;
      }
      auto it = alloc_storage_scope_.find(v.get());
      if (it != alloc_storage_scope_.end()) {
        PrintStorageScope(it->second, stream);
      }
      this->PrintType(vty, stream);
      if (const auto* prim = ptr->element_type.as<PrimTypeObj>()) {
        RegisterHandleType(v.get(), GetRef<PrimType>(prim));
      }
      if (no_alias && !non_restrict.count(v.get())) {
        PrintRestrict(v, stream);
      }
    } else if (auto prim = vty.as<PrimType>();
               prim && prim.value().MatchesCode(DLDataTypeCode::kDLOpaqueHandle)) {
      this->PrintType(vty, stream);
      if (no_alias && !non_restrict.count(v.get())) {
        PrintRestrict(v, stream);
      }
    } else {
      this->PrintType(vty, stream);
    }
    stream << ' ' << vid;
  }
  stream << ") {\n";
  this->PreFunctionBody(f);
  int func_scope = this->BeginScope();
  this->PrintStmt(f->body);
  this->EndScope(func_scope);
  this->PrintIndent();
  this->stream << "}\n\n";
}

std::string CodeGenTileLangC::GetPackedName(const CallObj* op) {
  const StringImmObj* s = op->args[0].as<StringImmObj>();
  ICHECK(s != nullptr) << "call_packed_lowered expects first argument as function name";
  std::string func_name = s->value;
  std::string packed_func_name = func_name + "_packed";
  std::string unique_name;
  auto it = declared_globals_.find(packed_func_name);
  if (it != declared_globals_.end()) {
    unique_name = it->second;
  } else {
    unique_name = name_supply_->FreshName(packed_func_name);
    declared_globals_[packed_func_name] = unique_name;
    decl_stream << "static void* " << unique_name << " = NULL;\n";
  }
  return unique_name;
}

CodeGenTileLangC::FunctionInfo CodeGenTileLangC::GetFunctionInfo(const CallObj* op,
                                                                 bool has_resource_handle) {
  const StringImmObj* s = op->args[0].as<StringImmObj>();
  ICHECK(s != nullptr) << "call_[c]packed_lowered expects first argument as function name";
  int64_t begin = tl::IntImmVal(op->args[2].as_or_throw<IntImm>());
  int64_t end = tl::IntImmVal(op->args[3].as_or_throw<IntImm>());
  int64_t num_args = end - begin;
  ICHECK_GE(num_args, 0);
  std::string func_name = s->value;

  if (has_resource_handle && op->args.size() > 5) {
    if (const auto* resource_handle_var = op->args[5].as<StringImmObj>()) {
      return {func_name, num_args - 1, resource_handle_var->value};
    }
  }
  return {func_name, num_args, "NULL"};
}

void CodeGenTileLangC::Dispatch_(const CallObj* op, std::ostream& os) {
  if (op->op.same_as(tirx::stack_alloca_op())) {
    std::string stack_name = name_supply_->FreshName("stack");
    const std::string type = op->args[0].as_or_throw<StringImm>()->value;
    const int64_t num = tl::IntImmVal(op->args[1].as_or_throw<IntImm>());
    static_assert(alignof(TVMFFIAny) % alignof(DLTensor) == 0, "invariant");
    size_t unit = sizeof(TVMFFIAny);
    size_t size = 0;
    if (type == "shape") {
      size = (static_cast<size_t>(num) * sizeof(int64_t) + unit - 1) / unit;
    } else if (type == "arg_value" || type == "tvm_ffi_any") {
      size = (static_cast<size_t>(num) * sizeof(TVMFFIAny) + unit - 1) / unit;
    } else if (type == "arg_tcode") {
      size = (static_cast<size_t>(num) * sizeof(int) + unit - 1) / unit;
    } else if (type == "array" || type == "dltensor") {
      size = (static_cast<size_t>(num) * sizeof(DLTensor) + unit - 1) / unit;
    } else if (type == "tensormap") {
      size = (static_cast<size_t>(num) * 128 + unit - 1) / unit;
    } else {
      LOG(FATAL) << "Unknown stack alloca type " << type;
    }
    this->PrintIndent();
    if (type == "arg_value" || type == "tvm_ffi_any" || type == "tensormap") {
      this->stream << "alignas(128) TVMFFIAny " << stack_name << "[" << size << "];\n";
    } else {
      this->stream << "TVMFFIAny " << stack_name << "[" << size << "];\n";
    }
    os << stack_name;
  } else if (op->op.same_as(tirx::call_packed_lowered_op())) {
    auto function_info = GetFunctionInfo(op, false);
    std::string func_name_packed = GetPackedName(op);
    this->PrintGetFuncFromBackend(function_info.func_name, func_name_packed);
    this->PrintFuncCall(func_name_packed, function_info.num_args);
  } else if (op->op.same_as(tirx::call_cpacked_lowered_op())) {
    auto function_info = GetFunctionInfo(op, true);
    this->PrintFuncCallC(function_info.func_name, function_info.num_args,
                         function_info.resource_handle_name);
  } else if (op->op.same_as(tirx::throw_last_error_op())) {
    this->PrintIndent();
    this->stream << "return -1;\n";
  } else {
    CodeGenC::Dispatch_(op, os);
  }
}

void CodeGenTileLangC::Dispatch_(const AssertStmtObj* op) {
  if (emit_asserts_) {
    std::string cond = PrintExpr(op->condition);
    PrintIndent();
    stream << "if (!(" << cond << ")) {\n";
    int assert_if_scope = this->BeginScope();
    PrintIndent();
    std::string joined_msg;
    for (const auto& part : op->message_parts) {
      joined_msg += part->value;
    }
    stream << "TVMAPISetLastError(\"" << StrEscape(joined_msg) << "\");\n";
    PrintIndent();
    stream << "return -1;\n";
    this->EndScope(assert_if_scope);
    PrintIndent();
    stream << "}\n";
  }
}

void CodeGenTileLangC::Dispatch_(const BindObj* op) {
  if (const auto* call = op->value.as<CallObj>();
      call && call->op.same_as(tirx::alloc_tensor_op())) {
    auto tensor_ty = call->ty_args[0].as_or_throw<tirx::TensorType>();
    std::string vid = AllocVarID(op->var.get());
    this->PrintIndent();
    PrintType(tensor_ty->dtype, stream);
    size_t constant_size = 1;
    for (const auto& dim : tensor_ty->shape) {
      const IntImmObj* dim_imm = dim.as<IntImmObj>();
      ICHECK(dim_imm) << "Can only handle constant size stack allocation for now";
      constant_size *= static_cast<size_t>(tl::IntImmVal(dim_imm));
    }
    ICHECK_GT(constant_size, 0) << "Can only handle constant size stack allocation for now";
    stream << ' ' << vid << '[' << constant_size << "];\n";
    RegisterHandleType(op->var.get(), tensor_ty->dtype);
    return;
  }
  CodeGenC::Dispatch_(op);
}

void CodeGenTileLangC::Dispatch_(const ForObj* op) {
  if (op->kind == ForKind::kParallel && omp_chain_members_.count(op) == 0) {
    auto saved_members = omp_chain_members_;
    int depth = 1;
    for (const ForObj* child = UnwrapSingleFor(op->body);
         child && child->kind == ForKind::kParallel;
         child = UnwrapSingleFor(child->body)) {
      omp_chain_members_.insert(child);
      ++depth;
    }
    this->PrintIndent();
    stream << "#pragma omp parallel for";
    if (depth > 1) {
      stream << " collapse(" << depth << ")";
    }
    if (auto num_threads = op->annotations.Get(kCPUNumThreadsAttr)) {
      if (auto imm = num_threads.value().try_cast<IntImm>()) {
        stream << " num_threads(" << tl::IntImmVal(imm.value()) << ")";
      } else if (auto iv = num_threads.value().try_cast<int64_t>()) {
        stream << " num_threads(" << iv.value() << ")";
      }
    }
    stream << "\n";
    CodeGenC::Dispatch_(op);
    omp_chain_members_ = std::move(saved_members);
    return;
  }
  CodeGenC::Dispatch_(op);
}

void CodeGenTileLangC::Dispatch_(const prim::MinObj* op, std::ostream& os) {
  PrintTernaryCondExpr(op, "<", os);
}

void CodeGenTileLangC::Dispatch_(const prim::MaxObj* op, std::ostream& os) {
  PrintTernaryCondExpr(op, ">", os);
}

void CodeGenTileLangC::Dispatch_(const FloatImmObj* op, std::ostream& os) {
  if (std::isinf(op->value)) {
    std::ostringstream temp;
    if (op->value < 0) {
      temp << "-";
    }
    temp << "INFINITY";
    MarkConst(temp.str());
    os << temp.str();
  } else if (std::isnan(op->value)) {
    MarkConst("NAN");
    os << "NAN";
  } else {
    CodeGenC::Dispatch_(op, os);
  }
}

template <typename T>
inline void CodeGenTileLangC::PrintTernaryCondExpr(const T* op, const char* compare,
                                                   std::ostream& os) {
  std::ostringstream temp_a;
  PrintExpr(op->a, temp_a);
  std::string a_id = SSAGetID(temp_a.str(), op->a.ty());
  std::ostringstream temp_b;
  PrintExpr(op->b, temp_b);
  std::string b_id = SSAGetID(temp_b.str(), op->b.ty());

  os << "((" << a_id << ") " << compare << " (" << b_id << ") "
     << "? (" << a_id << ") : (" << b_id << "))";
}

}  // namespace codegen
}  // namespace tvm
