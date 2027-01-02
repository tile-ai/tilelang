/*!
 * \file cpu/codegen/codegen_c.cc
 */
#include "codegen_c.h"
#include "support/check.h"
#include <tvm/runtime/logging.h>

#include <tvm/runtime/module.h>
#include <tvm/target/codegen.h>

#include <string>
#include <unordered_set>
#include <utility>

#include "cpu/op/builtin.h"
#include "support/str_escape.h"
#include "target/build_common.h"
#include "target/source/codegen_params.h"
#include "transform/common/attr.h"

#include <cmath>
#include <sstream>

namespace tvm {
namespace codegen {

using namespace ffi;

CodeGenTileLangC::CodeGenTileLangC() {
  module_name_ = name_supply_->FreshName("__tvm_ffi_library_ctx");
}

void CodeGenTileLangC::Init(bool output_ssa, bool emit_asserts,
                            bool emit_fwd_func_decl, std::string target_str,
                            const std::unordered_set<std::string> &devices) {
  emit_asserts_ = emit_asserts;
  emit_fwd_func_decl_ = emit_fwd_func_decl;
  declared_globals_.clear();
  preamble_stream_ << "// tilelang target: " << target_str << "\n";
  CodeGenC::Init(output_ssa);
}

// half.hpp costs most of the JIT compile time of a CPU kernel, so common.h
// provides the `half` types only under TL_ENABLE_FP16. Define it for code that
// prints a `half` type or imports C source, which may depend on one.
void CodeGenTileLangC::EmitPreamble_(std::ostream &os) const {
  if (uses_half_ || HasImportedC()) {
    os << "#define TL_ENABLE_FP16 1\n";
  }
  os << "#include <tl_templates/cpu/common.h>\n\n";
}

void CodeGenTileLangC::InitGlobalContext() {
  decl_stream << "void* " << symbol::tvm_ffi_library_ctx << " = NULL;\n";
}

void CodeGenTileLangC::DefineModuleName() {
  decl_stream << "void* " << module_name_ << " = NULL;\n";
}

void CodeGenTileLangC::GenerateForwardFunctionDeclarations(
    String global_symbol,

    const Array<Type> &arg_types, const Type &ret_type) {
  if (!emit_fwd_func_decl_) {
    return;
  }
  for (auto &func_already_defined : GetFunctionNames()) {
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
    CodeGenSourceBase::PrintType(arg_types[i], fwd_decl_stream);
  }
  fwd_decl_stream << ");\n";
}

void CodeGenTileLangC::PrintFuncPrefix(std::ostream &os) { // NOLINT(*)
  os << "#ifdef __cplusplus\n"
     << "extern \"C\"\n"
     << "#endif\n";
}

void CodeGenTileLangC::PrintType(DataType t, std::ostream &os) { // NOLINT(*)
  int lanes = t.lanes();
  if (t.is_handle()) {
    ICHECK_EQ(lanes, 1) << "does not support vector types";
    os << "void*";
    return;
  }
  if (t.is_void()) {
    os << "void";
    return;
  }
  if (t.is_bool()) {
    if (t.lanes() == 1) {
      os << "bool";
    } else if (t.lanes() >= 2 && t.lanes() <= 16) {
      os << "uint32_t" << t.lanes();
    } else {
      LOG(FATAL) << "Cannot convert type " << t << " to C type";
    }
    return;
  }
  bool fail = false;
  if (t.is_float()) {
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
    if (!fail && lanes == 1)
      return;
    if (!fail && (lanes >= 2 && lanes <= 16)) {
      os << lanes;
      return;
    }
  } else if (t.is_uint() || t.is_int()) {
    if (t.is_uint()) {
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
    if (!fail && lanes == 1)
      return;
    if (!fail && (lanes >= 2 && lanes <= 16)) {
      os << lanes;
      return;
    }
  }
  LOG(FATAL) << "Cannot convert type " << t << " to C type";
}

bool CodeGenTileLangC::UsesStructVecType(DataType t) {
  if (t.lanes() <= 1) {
    return false;
  }
#if (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
  return t.element_of() == DataType::Float(16);
#else
  return true;
#endif
}

void CodeGenTileLangC::PrintVecElemLoad(const std::string &vec, DataType t,
                                        int i,
                                        std::ostream &os) { // NOLINT(*)
  (void)t;
  os << vec << "[" << i << "]";
}

void CodeGenTileLangC::PrintVecElemStore(
    const std::string &vec, DataType t, int i,
    const std::string &value) { // NOLINT(*)
  (void)t;
  this->PrintIndent();
  stream << vec << "[" << i << "] = " << value << ";\n";
}

void CodeGenTileLangC::PrintVecConstructor(DataType t,
                                           std::ostream &os) { // NOLINT(*)
  if (UsesStructVecType(t)) {
    os << "tl_vec_make_";
    PrintType(t, os);
  } else {
    PrintType(t, os);
  }
}

std::string CodeGenTileLangC::GetVecPtr(const BufferNode *buffer,
                                        PrimExpr base) {
  const VarNode *buffer_var = buffer->data.get();
  std::string vid = GetVarID(buffer_var);
  std::string index_str = PrintExpr(base);
  std::ostringstream os;
  if (!HandleTypeMatch(buffer_var, buffer->dtype)) {
    std::string scope;
    if (alloc_storage_scope_.count(buffer_var)) {
      scope = alloc_storage_scope_.at(buffer_var);
    }
    os << "((";
    if (!scope.empty() && IsScopePartOfType()) {
      PrintStorageScope(scope, os);
    }
    PrintType(buffer->dtype, os);
    os << "*)" << vid << ")";
  } else {
    os << vid;
  }
  os << " + " << index_str;
  return os.str();
}

std::string CodeGenTileLangC::GetVecLoad(DataType t, const BufferNode *buffer,
                                         PrimExpr base) { // NOLINT(*)
  if (t.lanes() > 1 && !UsesStructVecType(t) &&
      !IsVolatile(buffer->data.get()) && buffer->dtype.bits() >= 8 &&
      t.bits() >= 8) {
    std::ostringstream os;
    os << "tl_vec_load<";
    PrintType(t, os);
    os << ">(" << GetVecPtr(buffer, base) << ")";
    return os.str();
  }
  return CodeGenC::GetVecLoad(t, buffer, base);
}

void CodeGenTileLangC::PrintVecStore(const BufferNode *buffer, DataType t,
                                     PrimExpr base,
                                     const std::string &value) { // NOLINT(*)
  if (t.lanes() > 1 && !UsesStructVecType(t) &&
      !IsVolatile(buffer->data.get()) && buffer->dtype.bits() >= 8 &&
      t.bits() >= 8) {
    this->PrintIndent();
    stream << "tl_vec_store<";
    PrintType(t, stream);
    stream << ">(" << GetVecPtr(buffer, base) << ", " << value << ");\n";
    return;
  }
  CodeGenC::PrintVecStore(buffer, t, base, value);
}

void CodeGenTileLangC::PrintVecElemLoadExpr(DataType t, int i,
                                            const std::string &value,
                                            std::ostream &os) { // NOLINT(*)
  ICHECK_GT(t.lanes(), 1);
  if (UsesStructVecType(t)) {
    if (i == 0) {
      PrintVecConstructor(t, os);
      os << "(" << value;
    } else {
      os << ", " << value;
    }
    if (i == t.lanes() - 1) {
      os << ")";
    }
    return;
  }
  if (i == 0) {
    os << "((";
    PrintType(t, os);
    os << "){" << value;
  } else {
    os << ", " << value;
  }
  if (i == t.lanes() - 1) {
    os << "})";
  }
}

std::string CodeGenTileLangC::CastFromTo(std::string value, DataType from,
                                         DataType target) { // NOLINT(*)
  if (from == target) {
    return value;
  }
  if (from.lanes() > 1 && target.lanes() == from.lanes() &&
      from.element_of() != target.element_of()) {
    std::ostringstream os;
    if (target.is_bool()) {
      if (UsesStructVecType(from)) {
        os << "tl_vec_to_bool<";
        this->PrintType(target, os);
        os << ", ";
        this->PrintType(from, os);
        os << ">(" << value << ")";
      } else {
        os << "((uint32_t" << target.lanes() << ")(__builtin_convertvector((("
           << value << ") != ((";
        this->PrintType(from, os);
        os << "){})) & 1, uint32_t" << target.lanes() << ")))";
      }
      return os.str();
    }
    if (UsesStructVecType(target) || UsesStructVecType(from)) {
      os << "tl_vec_convert<";
      this->PrintType(target, os);
      os << ", ";
      this->PrintType(from, os);
      os << ">(" << value << ")";
    } else {
      os << "(__builtin_convertvector(" << value << ", ";
      this->PrintType(target, os);
      os << "))";
    }
    return os.str();
  }
  return CodeGenC::CastFromTo(std::move(value), from, target);
}

void CodeGenTileLangC::VisitExpr_(const BroadcastNode *op,
                                  std::ostream &os) { // NOLINT(*)
  std::string v = PrintExpr(op->value);
  DataType t = op->dtype;
  int lanes = t.lanes();
  if (UsesStructVecType(t)) {
    os << "tl_vec_splat_";
    PrintType(t, os);
    os << "(" << v << ")";
    return;
  }
  os << "((";
  PrintType(t, os);
  os << "){";
  for (int i = 0; i < lanes; ++i) {
    if (i != 0) {
      os << ", ";
    }
    os << v;
  }
  os << "})";
}

void CodeGenTileLangC::PrintGetFuncFromBackend(
    const std::string &func_name, const std::string &packed_func_name) {
  this->PrintIndent();
  this->stream << "if (" << packed_func_name << " == NULL) {\n";
  int packed_func_if_scope = this->BeginScope();
  this->PrintIndent();
  this->stream << "if (TVMBackendGetFuncFromEnv(" << module_name_ << ", \""
               << func_name << "\""
               << ", &" << packed_func_name << ") != 0) {\n";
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

void CodeGenTileLangC::PrintFuncCall(const std::string &packed_func_name,
                                     int num_args) {
  this->PrintIndent();
  std::string ret_val = name_supply_->FreshName("ret_val");
  std::string ret_type_code = name_supply_->FreshName("ret_type_code");
  this->stream << "TVMFFIAny " << ret_val << ";\n";
  this->PrintIndent();
  this->stream << "int " << ret_type_code << ";\n";
  this->PrintIndent();
  this->stream << "if (TVMFuncCall(" << packed_func_name << ", "
               << "(TVMFFIAny*) stack_value"
               << ", "
               << "(int*) stack_tcode"
               << ", " << num_args << ", "
               << "&" << ret_val << ", "
               << "&" << ret_type_code << ") != 0) {\n";
  int func_call_scope = this->BeginScope();
  this->PrintIndent();
  this->stream << "return -1;\n";
  this->EndScope(func_call_scope);
  this->PrintIndent();
  this->stream << "}\n";
}

void CodeGenTileLangC::PrintFuncCallC(const std::string &packed_func_name,
                                      int num_args,
                                      const std::string &resource_handle_name) {
  this->PrintIndent();
  std::string ret_val = name_supply_->FreshName("ret_val");
  std::string ret_type_code = name_supply_->FreshName("ret_type_code");
  this->stream << "TVMFFIAny " << ret_val << ";\n";
  this->PrintIndent();
  this->stream << "int " << ret_type_code << ";\n";
  this->PrintIndent();

  this->stream << "if (" << packed_func_name << "( "
               << "(TVMFFIAny*) stack_value "
               << ", "
               << "(int*) stack_tcode"
               << ", " << num_args << ", "
               << "&" << ret_val << ", "
               << "&" << ret_type_code << ", " << resource_handle_name
               << ") != 0){\n";

  int func_call_scope = this->BeginScope();
  this->PrintIndent();
  this->stream << "return -1;\n";
  this->EndScope(func_call_scope);
  this->PrintIndent();
  this->stream << "}\n";
}

void CodeGenTileLangC::AddFunction(const PrimFunc &f) {
  // clear previous generated state.
  this->InitFuncState(f);
  // reserve keywords
  ReserveKeywordsAsUnique();

  auto global_symbol = f->GetAttr<String>(tvm::attr::kGlobalSymbol);
  ICHECK(global_symbol)
      << "CodeGenC: Expect PrimFunc to have the global_symbol attribute";
  bool no_alias = f->HasNonzeroAttr(tirx::attr::kNoAlias);
  std::unordered_set<const VarNode *> non_restrict;
  if (auto opt = f->GetAttr<Array<tirx::Var>>(tl::attr::kNonRestrictParams)) {
    for (const tirx::Var &v : opt.value())
      non_restrict.insert(v.get());
  }

  this->PrintFuncPrefix(stream);
  CodeGenC::PrintType(f->ret_type, stream);
  this->PrintExtraAttrs(f, stream);
  this->stream << " " << static_cast<std::string>(global_symbol.value()) << "(";

  for (size_t i = 0; i < f->params.size(); ++i) {
    tirx::Var v = f->params[i];
    std::string vid = AllocVarID(v.get());
    if (i != 0)
      stream << ", ";
    if (v.dtype().is_handle()) {
      // work around for grid constant parameters.
      if (auto *ptr = v->type_annotation.as<PointerTypeNode>()) {
        if (ptr->storage_scope == "grid_constant") {
          stream << "__grid_constant__ const ";
          CodeGenC::PrintType(ptr->element_type, stream);
          stream << ' ' << vid;
          continue;
        }
      }

      auto it = alloc_storage_scope_.find(v.get());
      if (it != alloc_storage_scope_.end()) {
        PrintStorageScope(it->second, stream);
      }

      CodeGenC::PrintType(GetType(v), stream);
      if (auto *ptr = v->type_annotation.as<PointerTypeNode>()) {
        if (auto *prim = ptr->element_type.as<PrimTypeNode>()) {
          RegisterHandleType(v.get(), prim->dtype);
        }
      }

      if (no_alias && !non_restrict.count(v.get())) {
        PrintRestrict(v, stream);
      }
    } else {
      CodeGenC::PrintType(GetType(v), stream);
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

std::string CodeGenTileLangC::GetPackedName(const CallNode *op) {
  const StringImmNode *s = op->args[0].as<StringImmNode>();
  ICHECK(s != nullptr)
      << "tvm_call_packed_lowered expects first argument as function name";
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

CodeGenTileLangC::FunctionInfo
CodeGenTileLangC::GetFunctionInfo(const CallNode *op,
                                  bool has_resource_handle) {
  const StringImmNode *s = op->args[0].as<StringImmNode>();
  ICHECK(s != nullptr)
      << "tvm_call_[c]packed_lowered expects first argument as function name";
  int64_t begin = op->args[3].as<IntImmNode>()->value;
  int64_t end = op->args[4].as<IntImmNode>()->value;
  int64_t num_args = end - begin;
  ICHECK_GE(num_args, 0);
  std::string func_name = s->value;

  if (has_resource_handle) {
    const StringImmNode *resource_handle_var = op->args[5].as<StringImmNode>();
    if (resource_handle_var != nullptr) {
      std::string resource_handle_name = resource_handle_var->value;
      return {func_name, num_args - 1, resource_handle_name};
    } else {
      // The final arg should be "(void*) NULL" to indicate the empty
      // resource_handle.
      num_args--;

      const CallNode *reinterpret_call = op->args[5].as<CallNode>();
      ICHECK_NE(reinterpret_call, (void *)nullptr)
          << "At CallNode to " << s
          << "arg 5: Expect either StringImm naming the resource_handle var "
             "from interface API or "
          << "reinterpret(0); got: " << op->args[5];
      ICHECK_EQ(reinterpret_call->op, builtin::reinterpret())
          << "At CallNode to " << s
          << "arg 5: Expect either StringImm naming the resource_handle var "
             "from interface API or "
          << "reinterpret(0); got: " << op->args[5];
      ICHECK(is_zero(reinterpret_call->args[0]))
          << "At CallNode to " << s
          << " arg 5: Expect either StringImm naming the "
             "resource_handle var from interface API, or "
          << "zero; got " << op->args[5];
    }
  }
  return {func_name, num_args, "NULL"};
}

void CodeGenTileLangC::VisitExpr_(const CallNode *op,
                                  std::ostream &os) { // NOLINT(*)
  if (op->op.same_as(builtin::tvm_stack_alloca())) {
    std::string stack_name = name_supply_->FreshName("stack");
    const std::string &type = op->args[0].as<StringImmNode>()->value;
    const IntImmNode *num = op->args[1].as<IntImmNode>();
    ICHECK(num != nullptr);
    static_assert(alignof(TVMFFIAny) % alignof(DLTensor) == 0, "invariant");
    size_t unit = sizeof(TVMFFIAny);
    size_t size = 0;
    if (type == "shape") {
      size = (num->value * sizeof(int64_t) + unit - 1) / unit;
    } else if (type == "arg_value") {
      size = (num->value * sizeof(TVMFFIAny) + unit - 1) / unit;
    } else if (type == "arg_tcode") {
      size = (num->value * sizeof(int) + unit - 1) / unit;
    } else if (type == "array") {
      size = (num->value * sizeof(DLTensor) + unit - 1) / unit;
    } else {
      LOG(FATAL) << "Unknown stack alloca type " << type;
    }
    this->PrintIndent();
    if (type == "arg_value") {
      this->stream << "alignas(128) TVMFFIAny " << stack_name << "[" << size
                   << "];\n";
    } else {
      this->stream << "TVMFFIAny " << stack_name << "[" << size << "];\n";
    }
    os << stack_name;
  } else if (op->op.same_as(builtin::tvm_call_packed_lowered())) {
    auto function_info = GetFunctionInfo(op, false /* has_resource_handle */);
    std::string func_name_packed = GetPackedName(op);
    this->PrintGetFuncFromBackend(function_info.func_name, func_name_packed);
    this->PrintFuncCall(func_name_packed, function_info.num_args);
  } else if (op->op.same_as(builtin::tvm_call_cpacked_lowered())) {
    auto function_info = GetFunctionInfo(op, true /* has_resource_handle */);
    this->PrintFuncCallC(function_info.func_name, function_info.num_args,
                         function_info.resource_handle_name);
  } else if (op->op.same_as(builtin::tvm_throw_last_error())) {
    this->PrintIndent();
    this->stream << "return -1;\n";
  } else {
    CodeGenC::VisitExpr_(op, os);
  }
}

void CodeGenTileLangC::VisitStmt_(const AssertStmtNode *op) { // NOLINT(*)
  if (emit_asserts_) {
    std::string cond = PrintExpr(op->condition);
    PrintIndent();
    stream << "if (!(" << cond << ")) {\n";
    int assert_if_scope = this->BeginScope();
    PrintIndent();
    // Join message_parts into a single string
    std::string joined_msg;
    for (const auto &part : op->message_parts) {
      joined_msg += part->value;
    }
    stream << "TVMAPISetLastError(\"" << joined_msg << "\");\n";
    PrintIndent();
    stream << "return -1;\n";
    this->EndScope(assert_if_scope);
    PrintIndent();
    stream << "}\n";
  }
}

void CodeGenTileLangC::VisitStmt_(const AllocBufferNode *op) {
  std::string vid = AllocVarID(op->buffer->data.get());

  this->PrintIndent();
  std::string scope = GetPtrStorageScope(op->buffer->data);

  PrintType(op->buffer->dtype, stream);
  const auto &shape = op->buffer->shape;
  size_t constant_size = 1;
  for (const auto &dim : shape) {
    const IntImmNode *dim_imm = dim.as<IntImmNode>();
    ICHECK(dim_imm) << "Can only handle constant size stack allocation for now";
    constant_size *= dim_imm->value;
  }
  ICHECK_GT(constant_size, 0)
      << "Can only handle constant size stack allocation for now";

  stream << ' ' << vid << '[' << constant_size << "];\n";

  RegisterHandleType(op->buffer->data.get(), op->buffer->dtype);
}

void CodeGenTileLangC::VisitStmt_(const ForNode *op) {
  if (op->kind == ForKind::kParallel && omp_chain_members_.count(op) == 0) {
    // Head of a parallel chain: count the perfectly-nested kParallel body
    // loops for the collapse(n) clause, then print serially via the base
    // class. Chain members are remembered by node identity so that a
    // *different* kParallel loop reached through wrapper statements
    // (IfThenElse / AttrStmt / SeqStmt) inside the chain body still gets
    // its own pragma instead of being mistaken for a member.
    auto saved_members = omp_chain_members_;
    int depth = 1;
    for (const ForNode *child = op->body.as<ForNode>();
         child && child->kind == ForKind::kParallel;
         child = child->body.as<ForNode>()) {
      omp_chain_members_.insert(child);
      ++depth;
    }
    this->PrintIndent();
    stream << "#pragma omp parallel for";
    if (depth > 1) {
      stream << " collapse(" << depth << ")";
    }
    if (auto num_threads = op->annotations.Get(tl::attr::kCPUNumThreads)) {
      if (const auto *imm = num_threads->as<IntImmNode>()) {
        stream << " num_threads(" << imm->value << ")";
      }
    }
    stream << "\n";
    CodeGenC::VisitStmt_(op);
    omp_chain_members_ = std::move(saved_members);
    return;
  }
  if (op->kind == ForKind::kParallel) {
    // Continuation of an already-annotated chain: print serially.
    CodeGenC::VisitStmt_(op);
    return;
  }
  CodeGenC::VisitStmt_(op);
}

void CodeGenTileLangC::VisitExpr_(const LTNode *op,
                                  std::ostream &os) { // NOLINT(*)
  if (op->dtype.lanes() > 1 && !UsesStructVecType(op->a.dtype()) &&
      !UsesStructVecType(op->b.dtype())) {
    std::string a_id = SSAGetID(PrintExpr(op->a), op->a.dtype());
    std::string b_id = SSAGetID(PrintExpr(op->b), op->b.dtype());
    os << "((uint32_t" << op->dtype.lanes() << ")(__builtin_convertvector((("
       << a_id << ") < (" << b_id << ")) & 1, uint32_t" << op->dtype.lanes()
       << ")))";
    return;
  }
  CodeGenC::VisitExpr_(op, os);
}

void CodeGenTileLangC::VisitExpr_(const LENode *op,
                                  std::ostream &os) { // NOLINT(*)
  if (op->dtype.lanes() > 1 && !UsesStructVecType(op->a.dtype()) &&
      !UsesStructVecType(op->b.dtype())) {
    std::string a_id = SSAGetID(PrintExpr(op->a), op->a.dtype());
    std::string b_id = SSAGetID(PrintExpr(op->b), op->b.dtype());
    os << "((uint32_t" << op->dtype.lanes() << ")(__builtin_convertvector((("
       << a_id << ") <= (" << b_id << ")) & 1, uint32_t" << op->dtype.lanes()
       << ")))";
    return;
  }
  CodeGenC::VisitExpr_(op, os);
}

void CodeGenTileLangC::VisitExpr_(const GTNode *op,
                                  std::ostream &os) { // NOLINT(*)
  if (op->dtype.lanes() > 1 && !UsesStructVecType(op->a.dtype()) &&
      !UsesStructVecType(op->b.dtype())) {
    std::string a_id = SSAGetID(PrintExpr(op->a), op->a.dtype());
    std::string b_id = SSAGetID(PrintExpr(op->b), op->b.dtype());
    os << "((uint32_t" << op->dtype.lanes() << ")(__builtin_convertvector((("
       << a_id << ") > (" << b_id << ")) & 1, uint32_t" << op->dtype.lanes()
       << ")))";
    return;
  }
  CodeGenC::VisitExpr_(op, os);
}

void CodeGenTileLangC::VisitExpr_(const GENode *op,
                                  std::ostream &os) { // NOLINT(*)
  if (op->dtype.lanes() > 1 && !UsesStructVecType(op->a.dtype()) &&
      !UsesStructVecType(op->b.dtype())) {
    std::string a_id = SSAGetID(PrintExpr(op->a), op->a.dtype());
    std::string b_id = SSAGetID(PrintExpr(op->b), op->b.dtype());
    os << "((uint32_t" << op->dtype.lanes() << ")(__builtin_convertvector((("
       << a_id << ") >= (" << b_id << ")) & 1, uint32_t" << op->dtype.lanes()
       << ")))";
    return;
  }
  CodeGenC::VisitExpr_(op, os);
}

void CodeGenTileLangC::VisitExpr_(const EQNode *op,
                                  std::ostream &os) { // NOLINT(*)
  if (op->dtype.lanes() > 1 && !UsesStructVecType(op->a.dtype()) &&
      !UsesStructVecType(op->b.dtype())) {
    std::string a_id = SSAGetID(PrintExpr(op->a), op->a.dtype());
    std::string b_id = SSAGetID(PrintExpr(op->b), op->b.dtype());
    os << "((uint32_t" << op->dtype.lanes() << ")(__builtin_convertvector((("
       << a_id << ") == (" << b_id << ")) & 1, uint32_t" << op->dtype.lanes()
       << ")))";
    return;
  }
  CodeGenC::VisitExpr_(op, os);
}

void CodeGenTileLangC::VisitExpr_(const NENode *op,
                                  std::ostream &os) { // NOLINT(*)
  if (op->dtype.lanes() > 1 && !UsesStructVecType(op->a.dtype()) &&
      !UsesStructVecType(op->b.dtype())) {
    std::string a_id = SSAGetID(PrintExpr(op->a), op->a.dtype());
    std::string b_id = SSAGetID(PrintExpr(op->b), op->b.dtype());
    os << "((uint32_t" << op->dtype.lanes() << ")(__builtin_convertvector((("
       << a_id << ") != (" << b_id << ")) & 1, uint32_t" << op->dtype.lanes()
       << ")))";
    return;
  }
  CodeGenC::VisitExpr_(op, os);
}

void CodeGenTileLangC::VisitExpr_(const AndNode *op,
                                  std::ostream &os) { // NOLINT(*)
  if (op->dtype.lanes() > 1 && op->dtype.is_bool() &&
      !UsesStructVecType(op->dtype)) {
    std::string a_id = SSAGetID(PrintExpr(op->a), op->a.dtype());
    std::string b_id = SSAGetID(PrintExpr(op->b), op->b.dtype());
    os << "((uint32_t" << op->dtype.lanes() << ")(__builtin_convertvector((((("
       << a_id << ") != 0) & ((" << b_id << ") != 0)) & 1), uint32_t"
       << op->dtype.lanes() << ")))";
    return;
  }
  CodeGenC::VisitExpr_(op, os);
}

void CodeGenTileLangC::VisitExpr_(const OrNode *op,
                                  std::ostream &os) { // NOLINT(*)
  if (op->dtype.lanes() > 1 && op->dtype.is_bool() &&
      !UsesStructVecType(op->dtype)) {
    std::string a_id = SSAGetID(PrintExpr(op->a), op->a.dtype());
    std::string b_id = SSAGetID(PrintExpr(op->b), op->b.dtype());
    os << "((uint32_t" << op->dtype.lanes() << ")(__builtin_convertvector((((("
       << a_id << ") != 0) | ((" << b_id << ") != 0)) & 1), uint32_t"
       << op->dtype.lanes() << ")))";
    return;
  }
  CodeGenC::VisitExpr_(op, os);
}

void CodeGenTileLangC::VisitExpr_(const NotNode *op,
                                  std::ostream &os) { // NOLINT(*)
  if (op->dtype.lanes() > 1 && op->dtype.is_bool() &&
      !UsesStructVecType(op->dtype)) {
    std::string a_id = SSAGetID(PrintExpr(op->a), op->a.dtype());
    os << "((uint32_t" << op->dtype.lanes() << ")(__builtin_convertvector(((("
       << a_id << ") == 0) & 1), uint32_t" << op->dtype.lanes() << ")))";
    return;
  }
  CodeGenC::VisitExpr_(op, os);
}

void CodeGenTileLangC::VisitExpr_(const MinNode *op,
                                  std::ostream &os) { // NOLINT(*)
  if (op->dtype.lanes() > 1 && UsesStructVecType(op->dtype)) {
    std::string a_id = SSAGetID(PrintExpr(op->a), op->a.dtype());
    std::string b_id = SSAGetID(PrintExpr(op->b), op->b.dtype());
    os << "tl_vec_min_";
    PrintType(op->dtype, os);
    os << "(" << a_id << ", " << b_id << ")";
    return;
  }
  PrintTernaryCondExpr(op, "<", os);
}

void CodeGenTileLangC::VisitExpr_(const MaxNode *op,
                                  std::ostream &os) { // NOLINT(*)
  if (op->dtype.lanes() > 1 && UsesStructVecType(op->dtype)) {
    std::string a_id = SSAGetID(PrintExpr(op->a), op->a.dtype());
    std::string b_id = SSAGetID(PrintExpr(op->b), op->b.dtype());
    os << "tl_vec_max_";
    PrintType(op->dtype, os);
    os << "(" << a_id << ", " << b_id << ")";
    return;
  }
  PrintTernaryCondExpr(op, ">", os);
}

void CodeGenTileLangC::VisitExpr_(const SelectNode *op,
                                  std::ostream &os) { // NOLINT(*)
  if (op->dtype.lanes() > 1) {
    std::string cond_id =
        SSAGetID(PrintExpr(op->condition), op->condition.dtype());
    std::string t_id =
        SSAGetID(PrintExpr(op->true_value), op->true_value.dtype());
    std::string f_id =
        SSAGetID(PrintExpr(op->false_value), op->false_value.dtype());
    if (op->condition.dtype().lanes() == 1) {
      os << "((" << cond_id << ") ? (" << t_id << ") : (" << f_id << "))";
      return;
    }
    if (op->condition.dtype() == op->dtype) {
      if (UsesStructVecType(op->dtype)) {
        os << "tl_vec_select_";
        PrintType(op->dtype, os);
        os << "(" << cond_id << ", " << t_id << ", " << f_id << ")";
        return;
      }
      os << "((" << cond_id << ") != ((";
      PrintType(op->condition.dtype(), os);
      os << "){}) ? (" << t_id << ") : (" << f_id << "))";
      return;
    }
    if (!UsesStructVecType(op->dtype) &&
        !UsesStructVecType(op->condition.dtype())) {
      os << "((";
      os << CastFromTo(cond_id, op->condition.dtype(), op->dtype);
      os << ") != ((";
      PrintType(op->dtype, os);
      os << "){}) ? (" << t_id << ") : (" << f_id << "))";
      return;
    }
    os << "tl_vec_select_convert<";
    PrintType(op->dtype, os);
    os << ", ";
    PrintType(op->condition.dtype(), os);
    os << ">(" << cond_id << ", " << t_id << ", " << f_id << ")";
    return;
  }
  CodeGenC::VisitExpr_(op, os);
}

void CodeGenTileLangC::VisitExpr_(const ShuffleNode *op,
                                  std::ostream &os) { // NOLINT(*)
  if (op->indices.size() == 1) {
    int64_t idx = Downcast<IntImm>(op->indices[0])->value;
    int64_t offset = 0;
    for (const PrimExpr &vec : op->vectors) {
      int lanes = static_cast<int>(vec.dtype().lanes());
      if (idx < offset + lanes) {
        std::string vec_val = "(" + PrintExpr(vec) + ")";
        if (lanes == 1) {
          os << vec_val;
        } else {
          os << vec_val << "[" << (idx - offset) << "]";
        }
        return;
      }
      offset += lanes;
    }
    ICHECK_LT(idx, offset);
  }
  std::vector<std::string> concat_vec;
  for (const PrimExpr &vec : op->vectors) {
    std::string vec_val = this->PrintExpr(vec);
    int lanes = static_cast<int>(vec.dtype().lanes());
    if (lanes == 1) {
      concat_vec.push_back(vec_val);
    } else if (op->vectors.size() == 1) {
      std::string parenthesized = "(" + vec_val + ")";
      for (int i = 0; i < lanes; ++i) {
        std::ostringstream elem;
        PrintVecElemLoad(parenthesized, vec.dtype(), i, elem);
        concat_vec.push_back(elem.str());
      }
    } else {
      for (int i = 0; i < lanes; ++i) {
        std::ostringstream elem;
        elem << vec_val << "[" << i << "]";
        concat_vec.push_back(elem.str());
      }
    }
  }
  if (UsesStructVecType(op->dtype)) {
    os << "tl_vec_make_";
    PrintType(op->dtype, os);
    os << "(";
  } else {
    os << "((";
    PrintType(op->dtype, os);
    os << "){";
  }
  for (size_t i = 0; i < op->indices.size(); ++i) {
    if (i != 0) {
      os << ", ";
    }
    int64_t idx = Downcast<IntImm>(op->indices[i])->value;
    ICHECK_LT(idx, static_cast<int64_t>(concat_vec.size()));
    os << concat_vec[idx];
  }
  os << (UsesStructVecType(op->dtype) ? ")" : "})");
}

void CodeGenTileLangC::VisitExpr_(const FloatImmNode *op,
                                  std::ostream &os) { // NOLINT(*)
  // Only intercept inf/nan: the TVM base class prints the IEEE text ("-inf")
  // then appends the float suffix ('f'), producing "-inff" / "nanf", which
  // C/C++ compilers reject (no inf/nan literal with a float suffix). Emit the
  // C99 macros INFINITY / NAN for those two cases.
  //
  // Finite values delegate to the base class so its per-bit-width formatting
  // is preserved. In particular fp16 keeps the legal cast form
  // `(half)1.5e+00f`. The 'h' suffix copied from Metal (codegen_metal.cc)
  // is MSL-only and invalid in C/C++ (g++: "no matching literal operator
  // ... operator""h"), so it must not be replicated here. The base class
  // default branch also throws InternalError on bad bit-widths, which a
  // hand-rolled else would silently drop.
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
    CodeGenC::VisitExpr_(op, os);
  }
}

template <typename T>
inline void
CodeGenTileLangC::PrintTernaryCondExpr(const T *op, const char *compare,
                                       std::ostream &os) { // NOLINT(*)
  std::ostringstream temp_a;
  VisitExpr(op->a, temp_a);
  std::string a_id = SSAGetID(temp_a.str(), op->a.dtype());
  std::ostringstream temp_b;
  VisitExpr(op->b, temp_b);
  std::string b_id = SSAGetID(temp_b.str(), op->b.dtype());

  os << "((" << a_id << ") " << compare << " (" << b_id << ") "
     << "? (" << a_id << ") : (" << b_id << "))";
}

} // namespace codegen
} // namespace tvm
