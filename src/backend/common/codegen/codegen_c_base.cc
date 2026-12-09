/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*!
 * \file codegen_c.cc
 */
#include "backend/common/codegen/codegen_c_base.h"

#include <tvm/ffi/cast.h>
#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ir/function.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/prim/pattern_match.h>
#include <tvm/ir/unique_name_supply.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/sym/analyzer.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/abi.h>
#include <tvm/tirx/op/annotation.h>
#include <tvm/tirx/op/gpu.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/type.h>

#include <cctype>
#include <iomanip>
#include <limits>
#include <utility>

#include "op/builtin.h"


namespace tvm {
namespace codegen {
using namespace tvm::prim;

using namespace tirx;

void CodeGenC::Init(bool output_ssa) { print_ssa_form_ = output_ssa; }

void CodeGenC::InitFuncState(const Function& f) {
  thread_extents_.clear();
  alloc_storage_scope_.clear();
  handle_data_type_.clear();
  pointer_offset_vars_.clear();
  let_binding_.clear();
  CodeGenSourceBase::ClearFuncState();
  ReserveKeywordsAsUnique();
}

void CodeGenC::ReserveKeywordsAsUnique() {
  // skip the first underscore, so SSA variable starts from _1
  name_supply_->ReserveName("_");
  name_supply_->ReserveName("extern");
  name_supply_->ReserveName("void");
  name_supply_->ReserveName("int");
  name_supply_->ReserveName("float");
  name_supply_->ReserveName("double");
  name_supply_->ReserveName("char");
  name_supply_->ReserveName("unsigned");
  name_supply_->ReserveName("short");
  name_supply_->ReserveName("long");
  name_supply_->ReserveName("if");
  name_supply_->ReserveName("else");
  name_supply_->ReserveName("switch");
  name_supply_->ReserveName("case");
  name_supply_->ReserveName("default");
  name_supply_->ReserveName("for");
  name_supply_->ReserveName("do");
  name_supply_->ReserveName("while");
  name_supply_->ReserveName("goto");
  name_supply_->ReserveName("register");
  name_supply_->ReserveName("continue");
  name_supply_->ReserveName("break");
  name_supply_->ReserveName("typedef");
  name_supply_->ReserveName("struct");
  name_supply_->ReserveName("enum");
  name_supply_->ReserveName("union");
  name_supply_->ReserveName("return");
}

void CodeGenC::PrintFunctionSignature(const ffi::String& function_name, const Function& func,
                                      std::ostream& os) {
  PrintFuncPrefix(os);
  PrintType(func->ret_type, os);
  PrintExtraAttrs(func, os);
  os << " " << function_name;
  PrintFunctionParameters(func, os);
}

void CodeGenC::PrintFunctionParameters(const Function& func, std::ostream& os) {
  os << "(";
  for (size_t i = 0; i < func->params.size(); ++i) {
    tvm::Var v = func->params[i];

    if (i > 0) {
      os << ", ";
    }

    PrintStorageQualifier(v.get(), os);

    auto is_tensormap_ptr = [&]() -> bool {
      if (auto* ptr = v->ty.as<PtrTypeObj>()) {
        return ptr->element_type.as<tirx::TensorMapTypeObj>();
      }
      return false;
    };
    if (is_tensormap_ptr()) {
      os << "const __grid_constant__ CUtensorMap";
    } else {
      PrintType(v->ty, os);
    }

    bool no_alias = func->HasNonzeroAttr(tvm::tirx::attr::kNoAlias.name);
    bool is_handle = v->ty.as<PtrTypeObj>();
    auto* ptr = v->ty.as<PtrTypeObj>();
    if (ptr && ptr->element_type.as<tirx::TensorMapTypeObj>()) {
      is_handle = false;
    }
    if (no_alias && is_handle) {
      PrintRestrict(v, os);
    }

    os << " " << AllocVarID(v.get());
  }
  os << ")";

  // Register handle data type
  // TODO(tvm-team): consider simply keep type info in the
  // type annotation(via a normalizing rewriting).
  for (const auto& param : func->params) {
    if (auto* ptr = param->ty.as<PtrTypeObj>()) {
      if (auto* prim = ptr->element_type.as<PrimTypeObj>()) {
        RegisterHandleType(param.get(), ffi::GetRef<PrimType>(prim));
      }
    }
  }
}

bool CodeGenC::RegisterFunctionName(const GlobalVar& gvar, const Function& func) {
  TVM_FFI_CHECK(!func->GetAttr(tvm::attr::kDeclaration).value_or(false) || func->body->seq.empty(),
                ValueError)
      << "Function declaration " << gvar->name_hint << " must have an empty body";
  if (internal_functions_.count(gvar)) return false;

  auto function_name = [&]() -> ffi::String {
    if (auto global_symbol = func->GetAttr(tvm::attr::kGlobalSymbol)) {
      auto name = global_symbol.value();
      TVM_FFI_ICHECK(!func_name_supply_->ContainsName(name))
          << "Function " << gvar << " must use global symbol " << name
          << ", but this name has already been used.";
      func_name_supply_->ReserveName(name);
      return name;
    } else {
      func_name_supply_->ReserveName(gvar->name_hint);
      return gvar->name_hint;
    }
  }();
  if (function_name == ffi::symbol::tvm_ffi_main) {
    has_tvm_ffi_main_func_ = true;
  }
  internal_functions_.insert({gvar, function_name});
  return true;
}

void CodeGenC::DeclareFunction(const GlobalVar& gvar, const Function& func) {
  if (!RegisterFunctionName(gvar, func)) return;
  InitFuncState(func);
  PrintFunctionSignature(GetFunctionName(gvar), func, fwd_decl_stream);
  fwd_decl_stream << ";\n";
}

ffi::String CodeGenC::GetFunctionName(const GlobalVar& gvar) {
  auto it = internal_functions_.find(gvar);
  TVM_FFI_ICHECK(it != internal_functions_.end())
      << "Attempted to find name of " << gvar
      << ", but no function with this GlobalVar has been declared";
  return it->second;
}

void CodeGenC::AddFunction(const GlobalVar& gvar, const Function& f) {
  // If the function has already been forward-declared, this is a
  // no-op.
  DeclareFunction(gvar, f);
  if (f->GetAttr(tvm::attr::kDeclaration).value_or(false)) return;
  auto function_name = GetFunctionName(gvar);

  // clear previous generated state.
  InitFuncState(f);

  PrintFunctionSignature(function_name, f, stream);
  stream << " {\n";
  this->PreFunctionBody(f);
  int func_scope = this->BeginScope();
  this->PrintStmt(f->body);
  this->EndScope(func_scope);
  this->PrintIndent();
  this->stream << "}\n\n";
}

void CodeGenC::PrintFuncPrefix(std::ostream& os) {}

void CodeGenC::PrintExtraAttrs(const Function& f, std::ostream& os) {}

std::string CodeGenC::Finish() {
  std::ostringstream code;
  code << decl_stream.str();
  code << fwd_decl_stream.str();
  code << stream.str();
  return code.str();
}

void CodeGenC::PrintExpr(const PrimExpr& n, std::ostream& os) {  // NOLINT(*)
  if (print_ssa_form_) {
    std::ostringstream temp;
    Dispatch(n, temp);
    os << SSAGetID(temp.str(), n.ty(), SideEffect(n) == CallEffectKind::kPure);
  } else {
    Dispatch(n, os);
  }
}

std::string CodeGenC::PrintExprToSSA(const Expr& expr) {
  std::string source = PrintExpr(expr);
  bool can_reuse = SideEffect(expr) == CallEffectKind::kPure;
  // Emit a declaration if needed; the caller prints the returned variable or literal.
  return CodeGenSourceBase::SSAGetID(std::move(source), expr->ty, can_reuse);
}

void CodeGenC::PrintExpr(const Expr& n, std::ostream& os) {  // NOLINT(*)
  if (auto prim = n.as<PrimExpr>()) {
    PrintExpr(prim.value(), os);
  } else if (auto* var = n.as<VarObj>()) {
    Dispatch_(var, os);
  } else if (auto* str = n.as<StringImmObj>()) {
    Dispatch_(str, os);
  } else if (auto* call = n.as<CallObj>()) {
    Dispatch_(call, os);
  } else {
    TVM_FFI_THROW(TypeError) << "CodeGenC cannot print non-primitive expression " << n.GetTypeKey();
  }
}

static bool CheckOutermostBracketMatch(const std::string& s);

void CodeGenC::PrintSSAAssign(const std::string& target, const std::string& src, const Type& t) {
  PrintType(t, stream);
  stream << ' ' << target << " = ";
  if (CheckOutermostBracketMatch(src)) {
    stream << src.substr(1, src.length() - 2);
  } else {
    stream << src;
  }
  stream << ";\n";
}

// Print a reference expression to a buffer.
std::string CodeGenC::GetBufferRef(const PrimType& t, const VarObj* buffer, PrimExpr index) {
  const VarObj* buffer_var = buffer;
  std::ostringstream os;
  std::string vid = GetVarID(buffer_var);
  ffi::Optional<runtime::MemoryScope> scope;
  if (alloc_storage_scope_.count(buffer_var)) {
    scope = alloc_storage_scope_.at(buffer_var);
  }
  bool is_vol = IsVolatile(buffer_var);

  auto ptr_cast = [this, is_vol, scope](const PrimType& pointed_to) {
    std::ostringstream ptr_os;
    ptr_os << "(";
    if (is_vol) {
      ptr_os << "volatile ";
    }
    if (scope.has_value() && IsScopePartOfType()) {
      PrintStorageScope(*scope, ptr_os);
    }
    PrintType(pointed_to, ptr_os);
    ptr_os << "*)";
    return ptr_os.str();
  };

  const PrimType& buffer_element_dtype = ffi::GetRef<Var>(buffer).as_or_throw<TensorVar>().dtype();

  std::string buffer_str = vid;
  if (!HandleTypeMatch(buffer_var, buffer_element_dtype) || is_vol) {
    std::stringstream temp;
    temp << "(" << ptr_cast(buffer_element_dtype) << vid << ")";
    buffer_str = temp.str();
  }

  std::string index_str = PrintExpr(index);
  if ((t.bits() == 4 && !t.MatchesCode(DLDataTypeCode::kDLFloat4_e2m1fn)) ||
      (t.bits() == 1 && t.MatchesCode(DLDataTypeCode::kDLInt))) {
    // This is a special case, because CodegenCUDA::PrintType()
    // returns "int" for bool and for 4-bit integers. In most cases,
    // we divide by the number of lanes to determine the index.
    // However, the backing type for scalar int4 and scalar bool is
    // int32.  Therefore, we need to divide by the ratio of their
    // sizes in that case.
    int div_factor = (t.lanes() == 1) ? (32 / t.bits()) : t.lanes();

    os << "*("
       << "(" << ptr_cast(t) << vid << ")"
       << " + " << index_str << " / " << div_factor << ")";
  } else if (t.MatchesCode(DLDataTypeCode::kDLFloat4_e2m1fn) && t.lanes() == 1) {
    // float4_e2m1fn: sizeof(__nv_fp4_e2m1) = 1 byte, but data is packed
    // 2 elements per byte.  Divide element index by 2 to get byte offset.
    // This returns an lvalue so it works for address_of() and stores.
    // Nibble extraction (for loads) is handled in Dispatch_(TensorLoadObj*).
    os << "*(" << ptr_cast(t) << "(" << vid << " + " << index_str << " / 2))";
  } else if (t == buffer_element_dtype) {
    os << buffer_str << "[" << index_str << "]";
  } else {
    os << "*" << ptr_cast(t) << "(" << buffer_str << " + " << index_str << ")";
  }

  return os.str();
}

// Print a reference expression to a buffer.
std::string CodeGenC::GetStructRef(const Type& t, const Expr& buffer, const PrimExpr& index,
                                   int kind) {
  if (kind < tirx::kDLTensorKindBound_) {
    std::ostringstream os;
    os << "(((DLTensor*)";
    this->PrintExpr(buffer, os);
    os << ")";
    if (kind == tirx::kDLTensorAddr) {
      os << " + ";
      this->PrintExpr(index, os);
      os << ")";
      return os.str();
    }
    os << '[';
    this->PrintExpr(index, os);
    os << "].";
    // other case: get fields.
    switch (kind) {
      case tirx::kDLTensorData:
        os << "data";
        break;
      case tirx::kDLTensorShape:
        os << "shape";
        break;
      case tirx::kDLTensorStrides:
        os << "strides";
        break;
      case tirx::kDLTensorNDim:
        os << "ndim";
        break;
      case tirx::kDLTensorTypeCode:
        os << "dtype.code";
        break;
      case tirx::kDLTensorTypeBits:
        os << "dtype.bits";
        break;
      case tirx::kDLTensorByteOffset:
        os << "byte_offset";
        break;
      case tirx::kDLTensorTypeLanes:
        os << "dtype.lanes";
        break;
      case tirx::kDLTensorDeviceId:
        os << "device.device_id";
        break;
      case tirx::kDLTensorDeviceType:
        os << "device.device_type";
        break;
      default:
        TVM_FFI_THROW(InternalError) << "unknown field code";
    }
    os << ')';
    return os.str();
  } else if (kind == tirx::kTVMFFIAnyTypeIndex || kind == tirx::kTVMFFIObjectTypeIndex) {
    std::ostringstream os;
    os << "(((" << (kind == tirx::kTVMFFIAnyTypeIndex ? "TVMFFIAny" : "TVMFFIObject") << "*)";
    this->PrintExpr(buffer, os);
    os << ")[";
    this->PrintExpr(index, os);
    os << "].type_index)";
    return os.str();
  } else if (kind == tirx::kTVMFFIAnyZeroPadding) {
    std::ostringstream os;
    os << "(((TVMFFIAny*)";
    this->PrintExpr(buffer, os);
    os << ")[" << index << "].zero_padding)";
    return os.str();
  } else if (kind == tirx::kTVMFFIAnyUnionValue) {
    std::ostringstream os;
    os << "(((TVMFFIAny*)";
    this->PrintExpr(buffer, os);
    os << ")[";
    this->PrintExpr(index, os);
    os << "].";
    if (t.as<ObjectTypeObj>()) {
      os << "v_obj";
    } else if (t.as<PtrTypeObj>()) {
      os << "v_ptr";
    } else if (PrimType prim_type = t.as_or_throw<PrimType>();
               prim_type.MatchesCode(DLDataTypeCode::kDLFloat)) {
      os << "v_float64";
    } else if (prim_type.MatchesCode(DLDataTypeCode::kDLInt)) {
      os << "v_int64";
    } else {
      TVM_FFI_THROW(InternalError) << "Do not know how to handle type" << t;
    }
    os << ")";
    return os.str();
  } else if (kind == tirx::kTVMFFIAnyValue || kind == tirx::kTVMFFIObjectHandle) {
    std::ostringstream os;
    os << "(((" << (kind == tirx::kTVMFFIAnyValue ? "TVMFFIAny" : "TVMFFIObjectHandle") << "*)";
    this->PrintExpr(buffer, os);
    os << ")[";
    this->PrintExpr(index, os);
    os << "])";
    return os.str();
  } else if (kind == tirx::kInt64ArrayElem) {
    std::ostringstream os;
    os << "(((int64_t*)";
    this->PrintExpr(buffer, os);
    os << ")[";
    this->PrintExpr(index, os);
    os << "])";
    return os.str();
  } else {
    TVM_FFI_THROW(RuntimeError) << "Unsupported type index: " << kind;
    TVM_FFI_UNREACHABLE();
  }
}

bool CodeGenC::HandleTypeMatch(const VarObj* buf_var, const PrimType& t) const {
  auto it = handle_data_type_.find(buf_var);
  if (it == handle_data_type_.end()) return false;
  return it->second == t;
}

void CodeGenC::RegisterHandleType(const VarObj* buf_var, const PrimType& t) {
  auto it = handle_data_type_.find(buf_var);
  if (it == handle_data_type_.end()) {
    handle_data_type_.emplace(buf_var, t);
  } else {
    TVM_FFI_ICHECK(it->second == t) << "conflicting buf var type";
  }
}

void CodeGenC::RegisterHandleTypeFromPointer(const tvm::Var& var, const Expr* value) {
  if (value == nullptr) return;
  const auto* pointer_type = (*value)->ty.as<PtrTypeObj>();
  if (!pointer_type) return;
  const auto* value_dtype = pointer_type->element_type.as<PrimTypeObj>();
  if (!value_dtype) return;
  auto* call = value->as<CallObj>();
  if (call != nullptr && call->op.same_as(tirx::ptr_byte_offset_op())) {
    pointer_offset_vars_.insert(var.get());
  }
  RegisterHandleType(var.get(), ffi::GetRef<PrimType>(value_dtype));
}

void CodeGenC::PrintVecElemLoad(const std::string& vec, const PrimType& t, int i,
                                std::ostream& os) {  // NOLINT(*)
  os << vec << ".s" << std::hex << i << std::dec;
}

void CodeGenC::PrintVecElemStore(const std::string& vec, const PrimType& t, int i,
                                 const std::string& value) {
  this->PrintIndent();
  stream << vec << ".s" << std::hex << i << " = " << value << ";\n" << std::dec;
}

std::string CodeGenC::GetVecLoad(const PrimType& t, const VarObj* buffer, PrimExpr base) {
  return GetBufferRef(t, buffer, base);
}

void CodeGenC::PrintVecStore(const VarObj* buffer, const PrimType& t, PrimExpr base,
                             const std::string& value) {
  std::string ref = GetBufferRef(t, buffer, base);
  this->PrintIndent();
  stream << ref << " = " << value << ";\n";
}

void CodeGenC::PrintVecConstructor(const PrimType& t, std::ostream& os) {  // NOLINT(*)
  PrintType(t, os);
}

std::string CodeGenC::CastFromTo(std::string value, const PrimType& from, const PrimType& target) {
  if (from == target) return value;
  std::ostringstream os;
  os << "((";
  this->PrintType(target, os);
  os << ")" << value << ")";
  return os.str();
}

void CodeGenC::BindThreadIndex(const PrimVar& var, const ffi::String& thread_tag) {
  TVM_FFI_THROW(InternalError) << "not implemented";
}

void CodeGenC::PrintStorageSync(const CallObj* op) {  // NOLINT(*)
}

void CodeGenC::PrintStorageQualifier(const VarObj* var, std::ostream& os) {
  if (auto it = alloc_storage_scope_.find(var); it != alloc_storage_scope_.end()) {
    PrintStorageScope(it->second, os);
  }
}

void CodeGenC::PrintStorageScope(const runtime::MemoryScope& scope,
                                 std::ostream& os) {  // NOLINT(*)
  TVM_FFI_ICHECK(scope == runtime::MemoryScope::Global());
}

inline void PrintConst(const IntImmObj* op, std::ostream& os, CodeGenC* p) {  // NOLINT(*)
  PrimType dtype = op->ty.as_or_throw<PrimType>();
  TVM_FFI_ICHECK_GT(dtype.bits(), 0);
  TVM_FFI_ICHECK_LE(dtype.bits(), 64) << "Unsupported C integer immediate type " << dtype;
  std::ostringstream temp;
  if (dtype.MatchesCode(DLDataTypeCode::kDLUInt)) {
    auto value = op->value.as<uint64_t>();
    TVM_FFI_ICHECK(value.has_value()) << "C integer immediate exceeds uint64: " << op->value;
    if (dtype.bits() < 64) {
      TVM_FFI_ICHECK_LT(value.value(), uint64_t{1} << dtype.bits())
          << "Integer immediate does not fit " << dtype;
    }
    temp << value.value();
    if (dtype.bits() == 64) temp << "ULL";
  } else {
    auto value = op->value.as<int64_t>();
    TVM_FFI_ICHECK(value.has_value()) << "C integer immediate exceeds int64: " << op->value;
    if (dtype.bits() == 1 || dtype.MatchesCode(DLDataTypeCode::kDLBool)) {
      TVM_FFI_ICHECK(value.value() == 0 || value.value() == 1)
          << "Integer immediate does not fit " << dtype;
    } else if (dtype.bits() < 64) {
      int64_t bound = int64_t{1} << (dtype.bits() - 1);
      TVM_FFI_ICHECK_GE(value.value(), -bound) << "Integer immediate does not fit " << dtype;
      TVM_FFI_ICHECK_LT(value.value(), bound) << "Integer immediate does not fit " << dtype;
    }
    if (value.value() == std::numeric_limits<int64_t>::min()) {
      temp << "(-9223372036854775807LL - 1LL)";
    } else {
      temp << value.value();
    }
  }
  if (dtype == PrimType::Int(32)) {
    p->MarkConst(temp.str());
  } else {
    os << "(";
    p->PrintType(dtype, os);
    os << ")";
  }
  os << temp.str();
}

inline void PrintConst(const FloatImmObj* op, std::ostream& os, CodeGenC* p) {  // NOLINT(*)
  switch (op->ty.as_or_throw<PrimType>().bits()) {
    case 64:
    case 32: {
      std::ostringstream temp;
      temp << std::scientific << op->value;
      if (op->ty.as_or_throw<PrimType>().bits() == 32) temp << 'f';
      p->MarkConst(temp.str());
      os << temp.str();
      break;
    }
    case 16: {
      os << '(';
      p->PrintType(op->ty.as_or_throw<PrimType>(), os);
      os << ')' << std::scientific << op->value << 'f';
      break;
    }
    default:
      TVM_FFI_THROW(InternalError)
          << "Bad bit-width for float: " << op->ty.as_or_throw<PrimType>()->dtype << "\n";
  }
}

void CodeGenC::Dispatch_(const IntImmObj* op, std::ostream& os) {  // NOLINT(*)
  PrintConst(op, os, this);
}

void CodeGenC::Dispatch_(const FloatImmObj* op, std::ostream& os) {  // NOLINT(*)
  PrintConst(op, os, this);
}
void CodeGenC::Dispatch_(const StringImmObj* op, std::ostream& os) {  // NOLINT(*)
  PrintEscapedCString(op->value, os);
}

template <typename T>
inline void PrintBinaryExpr(const T* op, const char* opstr,
                            std::ostream& os,  // NOLINT(*)
                            CodeGenC* p) {
  PrimType op_ty = op->ty.template as_or_throw<PrimType>();
  if (op_ty.lanes() == 1) {
    if (isalpha(opstr[0])) {
      os << opstr << '(';
      p->PrintExpr(op->a, os);
      os << ", ";
      p->PrintExpr(op->b, os);
      os << ')';
    } else {
      os << '(';
      p->PrintExpr(op->a, os);
      os << ' ' << opstr << ' ';
      p->PrintExpr(op->b, os);
      os << ')';
    }
  } else {
    p->PrintVecBinaryOp(opstr, op->ty.template as_or_throw<PrimType>(), op->a, op->b, os);
  }
}

void CodeGenC::Dispatch_(const prim::CastObj* op, std::ostream& os) {  // NOLINT(*)
  std::stringstream value;
  this->PrintExpr(op->value, value);
  os << CastFromTo(value.str(), op->value.ty(), op->ty.as_or_throw<PrimType>());
}
void CodeGenC::Dispatch_(const VarObj* op, std::ostream& os) {  // NOLINT(*)
  os << GetVarID(op);
}
void CodeGenC::Dispatch_(const prim::AddObj* op, std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr(op, "+", os, this);
}
void CodeGenC::Dispatch_(const prim::SubObj* op, std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr(op, "-", os, this);
}
void CodeGenC::Dispatch_(const prim::MulObj* op, std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr(op, "*", os, this);
}
void CodeGenC::Dispatch_(const prim::DivObj* op, std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr(op, "/", os, this);
}
void CodeGenC::Dispatch_(const prim::ModObj* op, std::ostream& os) {  // NOLINT(*)
  PrimType op_ty = op->ty.as_or_throw<PrimType>();
  if (op_ty.MatchesCode(DLDataTypeCode::kDLInt, DLDataTypeCode::kDLUInt)) {
    PrintBinaryExpr(op, "%", os, this);
  } else {
    TVM_FFI_ICHECK(op_ty.MatchesCode(DLDataTypeCode::kDLFloat))
        << "Expected floating point or integer dtype in Mod, but got "
        << op->ty.as_or_throw<PrimType>()->dtype;
    if (op_ty.bits() == 32) {
      PrintBinaryExpr(op, "fmodf", os, this);
    } else if (op_ty.bits() == 64) {
      PrintBinaryExpr(op, "fmod", os, this);
    } else {
      TVM_FFI_ICHECK(false)
          << "Non single or double precision floating point in Mod, expected 32 or 64 bits but got "
          << op_ty.bits() << " bits.";
    }
  }
}
void CodeGenC::Dispatch_(const prim::MinObj* op, std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr(op, "min", os, this);
}
void CodeGenC::Dispatch_(const prim::MaxObj* op, std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr(op, "max", os, this);
}
void CodeGenC::Dispatch_(const prim::EQObj* op, std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr(op, "==", os, this);
}
void CodeGenC::Dispatch_(const prim::NEObj* op, std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr(op, "!=", os, this);
}
void CodeGenC::Dispatch_(const prim::LTObj* op, std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr(op, "<", os, this);
}
void CodeGenC::Dispatch_(const prim::LEObj* op, std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr(op, "<=", os, this);
}
void CodeGenC::Dispatch_(const prim::GTObj* op, std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr(op, ">", os, this);
}
void CodeGenC::Dispatch_(const prim::GEObj* op, std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr(op, ">=", os, this);
}
void CodeGenC::Dispatch_(const prim::AndObj* op, std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr(op, "&&", os, this);
}
void CodeGenC::Dispatch_(const prim::OrObj* op, std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr(op, "||", os, this);
}
void CodeGenC::Dispatch_(const prim::NotObj* op, std::ostream& os) {  // NOLINT(*)
  os << '!';
  PrintExpr(op->a, os);
}

void CodeGenC::Dispatch_(const prim::LShiftObj* op, std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr(op, "<<", os, this);
}
void CodeGenC::Dispatch_(const prim::RShiftObj* op, std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr(op, ">>", os, this);
}
void CodeGenC::Dispatch_(const prim::BitwiseAndObj* op, std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr(op, "&", os, this);
}
void CodeGenC::Dispatch_(const prim::BitwiseOrObj* op, std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr(op, "|", os, this);
}
void CodeGenC::Dispatch_(const prim::BitwiseXorObj* op, std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr(op, "^", os, this);
}
void CodeGenC::Dispatch_(const prim::BitwiseNotObj* op, std::ostream& os) {  // NOLINT(*)
  if (op->a.ty().MatchesCode(DLDataTypeCode::kDLBool)) {
    // C promotes ~bool to int. Comparing against false preserves the boolean
    // complement and uses the target's elementwise path for vector operands.
    PrintExpr(prim::EQ(op->a, prim::MakeConst(op->a.ty(), false)), os);
    return;
  }
  os << "(~";
  PrintExpr(op->a, os);
  os << ')';
}

void CodeGenC::PrintCallExtern(Type ret_type, ffi::String global_symbol,
                               const ffi::Array<Expr>& args, bool skip_first_arg,
                               std::ostream& os) {  // NOLINT(*)
  bool cast_pointer_return = ret_type.as<PtrTypeObj>();
  if (cast_pointer_return) {
    os << "((";
    PrintType(ret_type, os);
    os << ")";
  }
  os << global_symbol << "(";
  for (size_t i = static_cast<size_t>(skip_first_arg); i < args.size(); ++i) {
    this->PrintExpr(args[i], os);
    if (i < args.size() - 1) {
      os << ", ";
    }
  }
  os << ")";
  if (cast_pointer_return) {
    os << ")";
  }
}

void CodeGenC::Dispatch_(const CallObj* op, std::ostream& os) {  // NOLINT(*)
  TVM_FFI_ICHECK(!op->op.same_as(tirx::masked_load_op()))
      << "Predicated buffer load is not supported.";
  TVM_FFI_ICHECK(!op->op.same_as(tirx::masked_store_op()))
      << "Predicated buffer store is not supported.";
  if (auto opt_call_op = op->op.as<Op>()) {
    auto call_op = opt_call_op.value();

    if (op->op.same_as(tl::tl_isfinite_op())) {
      TVM_FFI_ICHECK_EQ(op->args.size(), 1U);
      os << "isfinite(";
      this->PrintExpr(op->args[0], os);
      os << ")";
    } else if (op->op.same_as(tl::tl_cast_op())) {
      TVM_FFI_ICHECK_GE(op->args.size(), 1U);
      auto target_ty = op->ty.as_or_throw<PrimType>();
      auto src_ty = op->args[0].as_or_throw<PrimExpr>().ty();
      std::string val = this->PrintExpr(op->args[0]);
      os << CastFromTo(val, src_ty, target_ty);
    } else if (op->op.same_as(tirx::tensor_data_ptr_op())) {
      TVM_FFI_ICHECK_EQ(op->args.size(), 1U);
      const auto* buffer = op->args[0].as<VarObj>();
      TVM_FFI_ICHECK(buffer && buffer->ty.as<TensorTypeObj>())
          << "tensor_data_ptr expects a Var with TensorType";
      os << GetVarID(buffer);
    } else if (op->op.same_as(tl::tvm_access_ptr())) {
      TVM_FFI_ICHECK_EQ(op->args.size(), 5U);
      PrimType dtype = op->args[0].as_or_throw<PrimExpr>().ty();
      const VarObj* buffer_var = op->args[1].as<VarObj>();
      if (const auto* dcall = op->args[1].as<CallObj>();
          dcall && dcall->op.same_as(tirx::tensor_data_ptr_op()) && dcall->args.size() == 1U) {
        buffer_var = dcall->args[0].as<VarObj>();
      }
      PrimExpr offset = op->args[2].as_or_throw<PrimExpr>();
      std::string vid = buffer_var != nullptr ? GetVarID(buffer_var) : PrintExpr(op->args[1]);
      ffi::Optional<runtime::MemoryScope> scope;
      if (buffer_var != nullptr && alloc_storage_scope_.count(buffer_var)) {
        scope = alloc_storage_scope_.at(buffer_var);
      }
      bool is_vol = buffer_var != nullptr && IsVolatile(buffer_var);
      bool type_matches = buffer_var != nullptr && HandleTypeMatch(buffer_var, dtype);
      std::string base_ptr;
      if (type_matches && !is_vol) {
        base_ptr = vid;
      } else {
        std::ostringstream ptr_os;
        ptr_os << "((";
        if (is_vol) {
          ptr_os << "volatile ";
        }
        if (scope.has_value() && IsScopePartOfType()) {
          PrintStorageScope(*scope, ptr_os);
        }
        PrintType(dtype, ptr_os);
        ptr_os << "*)" << vid << ")";
        base_ptr = ptr_os.str();
      }
      if (tl::IsConstInt(offset, 0)) {
        os << base_ptr;
      } else {
        os << "(" << base_ptr << " + " << PrintExpr(offset) << ")";
      }
    } else if (op->op.same_as(builtin_call_extern_) || op->op.same_as(builtin_call_pure_extern_)) {
      TVM_FFI_ICHECK_GE(op->args.size(), 1U);
      auto func = op->args[0].as_or_throw<StringImm>();
      ffi::Array<Expr> args = op->args;
      this->PrintCallExtern(op->ty, func->value, args, true, os);

      // A system header can express const and opaque pointer types absent from host IR.
      // Calls into the IRModule already have declarations emitted by DeclareFunction.
      const auto* attrs = op->attrs.as<DictAttrsObj>();
      if (attrs && attrs->dict.count("c_header")) {
        std::string header = attrs->dict.at("c_header").cast<ffi::String>();
        TVM_FFI_CHECK(!header.empty() && header.find_first_of(">\r\n") == std::string::npos &&
                          header.find('\0') == std::string::npos,
                      ValueError)
            << "Invalid C header name: " << header;
        if (extern_headers_.insert(header).second) decl_stream << "#include <" << header << ">\n";
      } else if (!func_name_supply_->ContainsName(func->value)) {
        ffi::Array<Type> arg_types;
        for (size_t i = 1; i < op->args.size(); i++) {
          arg_types.push_back(op->args[i]->ty);
        }
        Type ret_type = op->ty;
        this->GenerateForwardFunctionDeclarations(func->value, arg_types, ret_type);
      }
    } else if (op_attr_global_symbol_.count(call_op)) {
      // call extern if the op itself have a global symbol.
      ffi::Array<Expr> args = op->args;
      this->PrintCallExtern(op->ty, op_attr_global_symbol_[call_op], args, false, os);
    } else if (op->op.same_as(prim::if_then_else_op())) {
      // conditional that skips eval if cond evals to false
      std::string result = name_supply_->FreshName("condval");
      std::string cond = PrintExpr(op->args[0]);
      this->PrintIndent();
      PrintType(op->ty, this->stream);
      this->stream << " " << result << ";\n";
      this->PrintIndent();
      if (cond[0] == '(' && cond[cond.length() - 1] == ')') {
        this->stream << "if " << cond << " {\n";
      } else {
        this->stream << "if (" << cond << ") {\n";
      }
      {
        int then_scope = this->BeginScope();
        std::string true_val = PrintExpr(op->args[1]);
        this->PrintIndent();
        this->stream << result << " = " << true_val << ";\n";
        this->EndScope(then_scope);
        this->PrintIndent();
        this->stream << "} else {\n";
      }
      {
        int else_scope = this->BeginScope();
        std::string false_val = PrintExpr(op->args[2]);
        this->PrintIndent();
        this->stream << result << " = " << false_val << ";\n";
        this->EndScope(else_scope);
        this->PrintIndent();
        this->stream << "}\n";
      }
      os << result;
    } else if (op->op.same_as(tirx::address_of_op())) {
      const TensorLoadObj* load = op->args[0].as<TensorLoadObj>();
      TVM_FFI_ICHECK(op->args.size() == 1);
      if (load) {
        TVM_FFI_ICHECK_EQ(load->indices.size(), 1)
            << "CodeGenC only supports flat memory allocations.";
        PrimExpr index = load->indices[0];
        // A vector TensorLoad uses a Ramp to describe its lane indices.  The
        // address of that load is the address of its first lane.
        if (const prim::RampObj* ramp = index.as<prim::RampObj>()) {
          index = ramp->base;
        }
        const VarObj* data = load->source.as_or_throw<tvm::tirx::TensorVar>().get();
        if (pointer_offset_vars_.count(data) &&
            HandleTypeMatch(data, load->source.as_or_throw<tvm::tirx::TensorVar>().dtype()) &&
            !IsVolatile(data)) {
          os << "(" << GetVarID(data) << " + ";
          this->PrintExpr(index, os);
          os << ")";
        } else {
          os << "(&("
             << GetBufferRef(load->ty.as_or_throw<PrimType>(),
                             load->source.as_or_throw<tvm::tirx::TensorVar>().get(), index)
             << "))";
        }
      } else {
        auto* var = op->args[0].as<tvm::VarObj>();
        TVM_FFI_ICHECK(var)
            << "Builtin address_of() expects the argument to be a TensorLoad or Var, but "
            << "received argument " << op->args[0];
        if (auto* ptr = var->ty.as<PtrTypeObj>()) {
          if (ptr->element_type.as<tirx::TensorMapTypeObj>()) {
            os << "((unsigned long long)(&(";
            this->PrintExpr(op->args[0], os);
            os << ")))";
          } else {
            os << "(&(";
            this->PrintExpr(op->args[0], os);
            os << "))";
          }
        } else {
          os << "(&(";
          this->PrintExpr(op->args[0], os);
          os << "))";
        }
      }
    } else if (op->op.same_as(tirx::abi_field_get_op())) {
      TVM_FFI_ICHECK_EQ(op->args.size(), 3U);
      os << GetStructRef(op->ty, op->args[0], op->args[1].as_or_throw<PrimExpr>(),
                         op->args[2].as<IntImmObj>()->value.as<int>().value());
    } else if (op->op.same_as(tirx::isnullptr_op())) {
      TVM_FFI_ICHECK_EQ(op->args.size(), 1U);
      os << "(";
      this->PrintExpr(op->args[0], os);
      os << " == NULL)";
    } else if (op->op.same_as(tirx::ptr_byte_offset_op())) {
      TVM_FFI_ICHECK_EQ(op->args.size(), 2U);
      const auto& pointer_type = op->ty.as_or_throw<PtrType>();
      os << "((";
      if (IsScopePartOfType()) PrintStorageScope(pointer_type->scope, os);
      PrintType(pointer_type->element_type, os);
      os << "*)(((";
      if (IsScopePartOfType()) PrintStorageScope(pointer_type->scope, os);
      os << "char*)";
      this->PrintExpr(op->args[0], os);
      os << ") + ";
      this->PrintExpr(op->args[1], os);
      os << "))";
    } else if (op->op.same_as(tirx::handle_add_byte_offset_op())) {
      TVM_FFI_ICHECK_EQ(op->args.size(), 2U);
      os << "((void*)((char*)";
      this->PrintExpr(op->args[0], os);
      os << " + ";
      this->PrintExpr(op->args[1], os);
      os << "))";
    } else if (op->op.same_as(tirx::reinterpret_op())) {
      if (const auto* pointer_type = op->ty.as<PtrTypeObj>()) {
        os << "((";
        if (IsScopePartOfType()) {
          PrintStorageScope(pointer_type->scope, os);
        }
        if (const auto* element_type = pointer_type->element_type.as<PrimTypeObj>()) {
          this->PrintType(ffi::GetRef<PrimType>(element_type), os);
        } else {
          os << "void";
        }
        os << "*)";
        this->PrintExpr(op->args[0], os);
        os << ")";
        return;
      }
      PrimType target_dtype = op->ty.as_or_throw<PrimType>();
      if (op->args[0]->ty.as<PtrTypeObj>()) {
        TVM_FFI_ICHECK(target_dtype.IsScalar() && target_dtype.bits() == 64 &&
                       target_dtype.MatchesCode(DLDataTypeCode::kDLInt, DLDataTypeCode::kDLUInt))
            << "Pointer reinterpret requires a scalar 64-bit integer target, but got "
            << target_dtype;
        os << "((";
        this->PrintType(target_dtype, os);
        os << ")(uintptr_t)(";
        this->PrintExpr(op->args[0], os);
        os << "))";
        return;
      }
      PrimType source_dtype = op->args[0].as_or_throw<PrimExpr>().ty();
      TVM_FFI_ICHECK_EQ(target_dtype.lanes() * target_dtype.bits(),
                        source_dtype.lanes() * source_dtype.bits())
          << "reinterpret expects source and target to have the same number of bits";
      int ssa_scope = BeginScope();
      std::string rhs = PrintExprToSSA(op->args[0]);
      os << "(*(";
      this->PrintType(target_dtype, os);
      os << " *)(&(" << rhs << ")))";
      EndScope(ssa_scope);
    } else if (op->op.same_as(prim::isnan_op())) {
      std::string value = PrintExprToSSA(op->args[0]);
      os << "(" << value << " != " << value << ")";
    } else if (op->op.same_as(tirx::gpu_thread_invariant_op())) {
      os << "(";
      this->PrintExpr(op->args[0], os);
      os << ")";
    } else {
      TVM_FFI_THROW(InternalError) << "Unresolved call " << op->op;
    }
  } else if (auto opt = op->op.as<GlobalVar>()) {
    auto gvar = opt.value();
    auto callee_name = GetFunctionName(gvar);
    ffi::Array<Expr> args = op->args;
    PrintCallExtern(op->ty, callee_name, args, false, os);
  } else {
    TVM_FFI_THROW(InternalError) << "CodeGenC: Unknown operation " << op->op
                                 << " is neither a recognized built-in, "
                                 << "nor a GlobalVar reference to another function in the IRModule";
  }
}

void CodeGenC::PrintVecBinaryOp(const std::string& op, const PrimType& t, PrimExpr lhs,
                                PrimExpr rhs, std::ostream& os) {  // NOLINT(*)
  if (isalpha(op[0])) {
    os << op << "(";
    this->PrintExpr(lhs, os);
    os << ", ";
    this->PrintExpr(rhs, os);
    os << ")";
  } else {
    os << "(";
    this->PrintExpr(lhs, os);
    os << ' ' << op << ' ';
    this->PrintExpr(rhs, os);
    os << ")";
  }
}

void CodeGenC::DispatchDeclTensor(const BindObj* op, const CallObj* buffer_call) {
  Expr data = buffer_call->args[0];
  DLDataType dtype = buffer_call->ty_args[0].as_or_throw<tirx::TensorType>()->dtype->dtype;
  runtime::MemoryScope scope = buffer_call->ty_args[0].as_or_throw<tirx::TensorType>()->scope;
  TensorVar buffer = op->var.as_or_throw<TensorVar>();
  const VarObj* source = data.as<VarObj>();
  if (const auto* call = data.as<CallObj>();
      call && call->op.same_as(tirx::tensor_data_ptr_op()) && call->args.size() == 1) {
    source = call->args[0].as<VarObj>();
  }
  if (source && var_idmap_.count(source)) {
    TVM_FFI_ICHECK(!var_idmap_.count(buffer.get()));
    if (auto it = alloc_storage_scope_.find(source); it != alloc_storage_scope_.end()) {
      scope = it->second;
    }
    if (IsVolatile(source)) {
      MarkVolatile(buffer.get());
    }
    // Reuse the name only when it already has the view's element type.
    // Otherwise declare a typed view without changing the backing allocation.
    if (HandleTypeMatch(source, PrimType(dtype))) {
      var_idmap_[buffer.get()] = GetVarID(source);
      alloc_storage_scope_[buffer.get()] = scope;
      RegisterHandleType(buffer.get(), PrimType(dtype));
      return;
    }
  }

  alloc_storage_scope_[buffer.get()] = scope;
  PtrType pointer_type(PrimType(dtype), scope);
  // Packed argument decoding may already have established this typed view.
  const auto* cast = data.as<CallObj>();
  Expr initializer = data;
  if (!(cast && cast->op.same_as(tirx::reinterpret_op()) &&
        ffi::StructuralEqual()(cast->ty, pointer_type))) {
    initializer = Call(pointer_type, tirx::reinterpret_op(), {data});
  }
  // An initializer such as stack_alloca emits preparation statements. Emit
  // those before starting the declaration so they cannot split its initializer.
  std::string value = PrintExpr(initializer);
  this->PrintIndent();
  if (IsScopePartOfType()) {
    PrintStorageScope(scope, stream);
  }
  PrintType(pointer_type, stream);
  stream << ' ' << AllocVarID(buffer.get()) << " = " << value << ";\n";
  RegisterHandleType(buffer.get(), PrimType(dtype));
}

void CodeGenC::Dispatch_(const TensorLoadObj* op, std::ostream& os) {  // NOLINT(*)
  TVM_FFI_ICHECK_EQ(op->indices.size(), 1) << "Load from non-flat memory not supported.";

  PrimType value_ty = op->ty.as_or_throw<PrimType>();
  PrimExpr index = op->indices[0];
  Var buffer_var = op->source.as_or_throw<tvm::tirx::TensorVar>();
  const PrimType& element_ty = op->source.as_or_throw<tvm::tirx::TensorVar>().dtype();

  int lanes = value_ty.lanes();
  // delcare type.
  if (value_ty.lanes() == element_ty.lanes()) {
    std::string ref = GetBufferRef(op->ty.as_or_throw<PrimType>(),
                                   op->source.as_or_throw<tvm::tirx::TensorVar>().get(), index);
    if (value_ty.MatchesCode(DLDataTypeCode::kDLFloat4_e2m1fn) && value_ty.lanes() == 1) {
      // GetBufferRef returns an lvalue: *(ptr + index/2), which reads the
      // full byte.  Extract the correct nibble (low for even, high for odd).
      std::string index_str = PrintExpr(index);
      std::ostringstream nibble;
      nibble << "([](__nv_fp4_storage_t v) { __nv_fp4_e2m1 t; t.__x = v; return t; })"
             << "(((" << ref << ").__x >> ((" << index_str << " % 2) * 4)) & 0xF)";
      HandleVolatileLoads(nibble.str(), op, os);
    } else {
      HandleVolatileLoads(ref, op, os);
    }
  } else {
    bool can_vector_load = false;
    tvm::PVar<PrimExpr> base;
    if (tvm::ramp(base, 1, value_ty.lanes()).Match(index)) {
      const prim::RampObj* ramp = index.as<prim::RampObj>();
      TVM_FFI_ICHECK(ramp);
      sym::ModularSet me = sym::Analyzer()->modular_set(ramp->base);
      // The condition: {k * coeff + base} divisible by the alignment for any k
      if (me->coeff % value_ty.lanes() == 0 && me->base % value_ty.lanes() == 0) {
        can_vector_load = true;
      }
    }

    if (value_ty.MatchesCode(DLDataTypeCode::kDLFloat4_e2m1fn) && lanes != 1) {
      // A float4_e2m1fn element has 4 bits, which is an incomplete byte.
      // So we cannot vector load it.
      can_vector_load = false;
    }
    if (can_vector_load) {
      std::string ref =
          GetVecLoad(op->ty.as_or_throw<PrimType>(),
                     op->source.as_or_throw<tvm::tirx::TensorVar>().get(), base.Eval());
      HandleVolatileLoads(ref, op, os);
    } else {
      std::ostringstream svalue_expr;
      std::string sindex = PrintExprToSSA(index);
      std::string vid = GetVarID(buffer_var.get());
      PrimType elem_type = value_ty.WithLanes(1);
      for (int i = 0; i < lanes; ++i) {
        std::ostringstream value_temp;
        if (!HandleTypeMatch(buffer_var.get(), elem_type)) {
          value_temp << "((";
          if (buffer_var->ty.as<PtrTypeObj>()) {
            auto it = alloc_storage_scope_.find(buffer_var.get());
            if (it != alloc_storage_scope_.end()) {
              PrintStorageScope(it->second, value_temp);
            }
          }
          PrintType(elem_type, value_temp);
          value_temp << "*)" << vid << ')';
        } else {
          value_temp << vid;
        }
        value_temp << '[';
        PrintVecElemLoad(sindex, index.ty(), i, value_temp);
        value_temp << ']';
        PrintVecElemLoadExpr(op->ty.as_or_throw<PrimType>(), i, value_temp.str(), svalue_expr);
      }
      os << svalue_expr.str();
    }
  }
}

void CodeGenC::Dispatch_(const TensorStoreObj* op) {
  TVM_FFI_ICHECK_EQ(op->indices.size(), 1) << "Store to non-flat memory not supported.";

  PrimType value_ty = op->value.ty();
  const PrimType& element_ty = op->dest.as_or_throw<TensorVar>().dtype();
  PrimExpr index_expr = op->indices[0];
  Var buffer_var = op->dest.as_or_throw<TensorVar>();

  if (value_ty.lanes() == element_ty.lanes()) {
    std::string value = this->PrintExpr(op->value);
    std::string ref =
        this->GetBufferRef(value_ty, op->dest.as_or_throw<TensorVar>().get(), index_expr);
    this->PrintIndent();
    stream << ref << " = " << value << ";\n";
  } else {
    tvm::PVar<PrimExpr> base;

    if (tvm::ramp(base, 1, value_ty.lanes()).Match(index_expr) &&
        value_ty.code() != DLDataTypeCode::kDLFloat4_e2m1fn) {
      std::string value = this->PrintExpr(op->value);
      this->PrintVecStore(op->dest.as_or_throw<TensorVar>().get(), value_ty, base.Eval(), value);
    } else {
      // The assignment below introduces side-effect, and the resulting value cannot
      // be reused across multiple expression, thus a new scope is needed
      int vec_scope = BeginScope();

      // store elements separately
      std::string index = PrintExprToSSA(index_expr);
      std::string value = PrintExprToSSA(op->value);
      std::string vid = GetVarID(buffer_var.get());
      for (int i = 0; i < value_ty.lanes(); ++i) {
        this->PrintIndent();
        PrimType elem_type = value_ty.WithLanes(1);
        if (!HandleTypeMatch(buffer_var.get(), elem_type)) {
          stream << "((";
          if (buffer_var->ty.as<PtrTypeObj>()) {
            auto it = alloc_storage_scope_.find(buffer_var.get());
            if (it != alloc_storage_scope_.end()) {
              PrintStorageScope(it->second, stream);
            }
          }
          PrintType(elem_type, stream);
          stream << "*)" << vid << ')';
        } else {
          stream << vid;
        }
        stream << '[';
        PrintVecElemLoad(index, index_expr.ty(), i, stream);
        stream << "] = ";
        PrintVecElemLoad(value, op->value.ty(), i, stream);
        stream << ";\n";
      }
      EndScope(vec_scope);
    }
  }
}

void CodeGenC::Dispatch_(const prim::LetObj* op, std::ostream& os) {  // NOLINT(*)
  auto it = let_binding_.find(op->var);
  if (it != let_binding_.end()) {
    TVM_FFI_ICHECK(deep_equal_(it->second->value, op->value))
        << "Let cannot bind the same var to two different values";
  } else {
    let_binding_[op->var] = op;
  }
  RegisterHandleTypeFromPointer(op->var, &op->value);
  std::string value = PrintExpr(op->value);
  if (print_ssa_form_) {
    TVM_FFI_ICHECK(!var_idmap_.count(op->var.get()));
    var_idmap_[op->var.get()] = value;
  } else {
    PrintIndent();
    bool is_pointer = op->var->ty.as<PtrTypeObj>();
    if (is_pointer && handle_data_type_.count(op->var.get())) {
      PrintType(handle_data_type_.at(op->var.get()), this->stream);
      this->stream << "* " << AllocVarID(op->var.get()) << " = (";
      PrintType(handle_data_type_.at(op->var.get()), this->stream);
      this->stream << "*)" << value << ";\n";
    } else {
      PrintType(op->var->ty, this->stream);
      this->stream << ' ' << AllocVarID(op->var.get()) << " = " << value << ";\n";
    }
  }
  os << PrintExpr(op->body);
  // Pop the defined var from var_idmap when exiting its scope.
  // We do this because it is hard to completely avoid a same LetObj appearing
  // at different places.
  bool removed = var_idmap_.erase(op->var.get());
  TVM_FFI_ICHECK(removed);
}

void CodeGenC::Dispatch_(const prim::RampObj* op, std::ostream& os) {  // NOLINT(*)
  std::string base = PrintExprToSSA(op->base);
  std::string stride = PrintExprToSSA(op->stride);
  // NOTE: C have comma expression so cannot use (int2)(v0, v1)
  // instead should use int2(v0, v1)
  PrintType(op->ty.as_or_throw<PrimType>(), os);
  int lanes = op->ty.as_or_throw<PrimType>().lanes();
  os << "(";
  for (int i = 0; i < lanes; i++) {
    os << "(" << base << ")+(" << stride << "*" << i << ")";
    if (i != lanes - 1) os << ", ";
  }
  os << ")";
}

void CodeGenC::Dispatch_(const prim::ShuffleObj* op, std::ostream& os) {  // NOLINT(*)
  // Shuffle support
  // vec = concat(vectors)
  // result = (vec[indices[0]], vec[indices[1]], ...)
  //
  // print shuffle as:
  // target_dtype(e0, e1, e2, .. en)

  // construct the concat
  std::vector<std::string> concat_vec;
  // NOTE: important to print expr first
  // in case each expr have their own nested expressions
  // print each elements
  if (op->vectors.size() > 1) {
    for (const PrimExpr& vec : op->vectors) {
      std::string vec_value = PrintExprToSSA(vec);
      if (vec.ty().lanes() == 1) {
        concat_vec.push_back(vec_value);
      } else {
        // print out each element
        for (int i = 0; i < vec.ty().lanes(); ++i) {
          // access i-th element of each vector
          std::ostringstream vec_elem_strm;
          vec_elem_strm << vec_value << "[" << i << "]";
          concat_vec.push_back(vec_elem_strm.str());
        }
      }
    }
  } else {
    // Extract elements from a single vector-type value.
    std::string vec_value = "(" + PrintExprToSSA(op->vectors[0]) + ")";
    if (op->vectors[0].ty().lanes() == 1) {
      concat_vec.push_back(vec_value);
    } else {
      // print out each element
      for (int i = 0; i < op->vectors[0].ty().lanes(); ++i) {
        // access i-th element of each vector
        std::ostringstream vec_elem_strm;
        PrintVecElemLoad(vec_value, op->vectors[0].ty(), i, vec_elem_strm);
        concat_vec.push_back(vec_elem_strm.str());
      }
    }
  }
  if (op->indices.size() == 1) {
    // This is an extract element
    TVM_FFI_ICHECK(op->indices[0]->IsInstance<IntImmObj>())
        << "The ShuffleObj indices are expected to be constants at codegen time. However, "
        << "a non-constant index is " << op->indices[0]
        << ". Please avoid using ShuffleObj or eliminate the ShuffleObj with loop unroll or "
        << "vectorize.";
    int64_t idx = static_cast<int64_t>(op->indices[0].as_or_throw<IntImm>()->value);
    TVM_FFI_ICHECK_LT(idx, concat_vec.size());
    os << concat_vec[idx];
  } else {
    // Print the shuffle as vector constructor
    // vec(e0, e1, e2, .. en)
    PrintVecConstructor(op->ty.as_or_throw<PrimType>(), os);
    os << '(';
    for (size_t i = 0; i < op->indices.size(); ++i) {
      if (i != 0) os << ", ";
      TVM_FFI_ICHECK(op->indices[i]->IsInstance<IntImmObj>())
          << "The ShuffleObj indices are expected to be constants at codegen time. However, "
          << "a non-constant index is " << op->indices[i]
          << ". Please avoid using ShuffleObj or eliminate the ShuffleObj with loop unroll or "
          << "vectorize.";
      os << concat_vec[op->indices[i].as_or_throw<IntImm>()->value.as<size_t>().value()];
    }
    os << ')';
  }
}

void CodeGenC::Dispatch_(const prim::BroadcastObj* op, std::ostream& os) {  // NOLINT(*)
  TVM_FFI_THROW(InternalError) << "Broadcast: not supported ";
}

void CodeGenC::Dispatch_(const prim::SelectObj* op, std::ostream& os) {  // NOLINT(*)
  os << "(";
  PrintExpr(op->condition, os);
  os << " ? ";
  PrintExpr(op->true_value, os);
  os << " : ";
  PrintExpr(op->false_value, os);
  os << ")";
}

void CodeGenC::Dispatch_(const BindObj* op) {
  if (const auto* call = op->value.as<CallObj>(); call) {
    if (call->op.same_as(tirx::alloc_tensor_op())) return DispatchAllocTensor(op, call);
    if (call->op.same_as(tirx::decl_tensor_op())) return DispatchDeclTensor(op, call);
  }
  RegisterHandleTypeFromPointer(op->var, &op->value);
  std::string value = PrintExpr(op->value);
  if (print_ssa_form_) {
    TVM_FFI_ICHECK(!var_idmap_.count(op->var.get()));
    var_idmap_[op->var.get()] = value;
  } else {
    PrintIndent();
    bool is_pointer = op->var->ty.as<PtrTypeObj>();
    if (is_pointer && handle_data_type_.count(op->var.get())) {
      PrintType(handle_data_type_.at(op->var.get()), stream);
      stream << "* " << AllocVarID(op->var.get()) << " = (";
      PrintType(handle_data_type_.at(op->var.get()), stream);
      stream << "*)" << value << ";\n";
    } else {
      PrintType(op->var->ty, this->stream);
      this->stream << ' ' << AllocVarID(op->var.get()) << " = " << value << ";\n";
    }
  }
}

void CodeGenC::DispatchAllocTensor(const BindObj* op, const CallObj* buffer_call) {
  tvm::Tuple shape = tvm::Tuple(buffer_call->ty_args[0].as_or_throw<tirx::TensorType>()->shape);
  DLDataType dtype = buffer_call->ty_args[0].as_or_throw<tirx::TensorType>()->dtype->dtype;
  runtime::MemoryScope scope = buffer_call->ty_args[0].as_or_throw<tirx::TensorType>()->scope;
  TensorVar buffer = op->var.as_or_throw<TensorVar>();
  DictAttrs annotations = buffer_call->attrs.as_or_throw<DictAttrs>();
  TVM_FFI_ICHECK(buffer.defined());
  std::string vid = AllocVarID(buffer.get(), buffer->name + "_ptr");

  this->PrintIndent();
  size_t constant_size = 1;
  for (const auto& dim : shape->fields) {
    const IntImmObj* dim_imm = dim.as<IntImmObj>();
    TVM_FFI_ICHECK(dim_imm) << "Can only handle constant size stack allocation for now";
    constant_size *= dim_imm->value.as<size_t>().value();
  }
  TVM_FFI_ICHECK_GT(constant_size, 0) << "Can only handle constant size stack allocation for now";

  alloc_storage_scope_[buffer.get()] = scope;
  PrintStorageScope(scope, stream);

  PrintType(PrimType(dtype), stream);
  stream << ' ' << vid << '[' << constant_size << "];\n";

  RegisterHandleType(buffer.get(), PrimType(dtype));
  if (annotations->dict.count(tvm::tirx::attr::kVolatile.name)) {
    MarkVolatile(buffer.get());
  }
}

void CodeGenC::Dispatch_(const RegionStmtObj* op) {
  if (op->op.same_as(tirx::launch_thread_op())) {
    TVM_FFI_CHECK(std::string(op->args[0].as_or_throw<StringImm>()->value).rfind("vthread", 0) != 0,
                  ValueError)
        << "Virtual thread launches must be lowered before code generation";
    PrimVar var = op->body_params[0].as_or_throw<PrimVar>();
    ffi::String tag = op->args[0].as_or_throw<StringImm>()->value;
    PrimExpr extent = op->args[1].as_or_throw<PrimExpr>();
    auto [it, inserted] = thread_extents_.emplace(tag, extent);
    sym::Analyzer analyzer;
    TVM_FFI_CHECK(inserted || analyzer->CanProveEqual(it->second, extent), ValueError)
        << "Conflicting launch extents for " << tag;
    TVM_FFI_ICHECK(!var_idmap_.count(var.get())) << "Launch variable is already defined";
    BindThreadIndex(var, tag);
    this->PrintStmt(op->body);
    var_idmap_.erase(var.get());
  } else if (op->op.same_as(tirx::device_context_op()) ||
             op->op.same_as(tirx::compute_scope_op()) ||
             op->op.same_as(tirx::parallel_launch_op()) ||
             op->op.same_as(tl::region_op::kernel_root()) ||
             op->op.same_as(tl::region_op::warp_specialize()) ||
             op->op.same_as(tl::region_op::coproc_scope()) ||
             op->op.same_as(tl::region_op::pipeline_exec_scope()) ||
             op->op.same_as(tl::region_op::kernel_name()) ||
             op->op.same_as(tl::region_op::lexical_alloc_scope()) ||
             op->op.same_as(tl::region_op::code_block())) {
    this->PrintStmt(op->body);
  } else if (op->op.same_as(tl::region_op::volatile_scope())) {
    for (const Expr& arg : op->args) {
      if (const auto* var = arg.as<VarObj>()) {
        MarkVolatile(var);
      }
    }
    this->PrintStmt(op->body);
  } else {
    TVM_FFI_THROW(ValueError) << "Unsupported region op " << op->op;
  }
}

void CodeGenC::PrintEscapedCString(const std::string& str, std::ostream& os) {
  os << "\"";
  for (unsigned char c : str) {
    switch (c) {
      case '"':
        os << "\\\"";
        break;
      case '\\':
        os << "\\\\";
        break;
      case '?':
        // Prevent C trigraph replacement before string literals are parsed.
        os << "\\?";
        break;
      case '\n':
        os << "\\n";
        break;
      case '\t':
        os << "\\t";
        break;
      case '\r':
        os << "\\r";
        break;
      case '\a':
        os << "\\a";
        break;
      case '\b':
        os << "\\b";
        break;
      case '\f':
        os << "\\f";
        break;
      case '\v':
        os << "\\v";
        break;
      case '\0':
        os << "\\000";
        break;
      default:
        if (c < 0x20 || c >= 0x7f) {
          // Three octal digits encode exactly one byte. Hex escapes can
          // consume following hex digits, including ordinary ASCII text.
          os << '\\' << static_cast<char>('0' + ((c >> 6) & 7))
             << static_cast<char>('0' + ((c >> 3) & 7)) << static_cast<char>('0' + (c & 7));
        } else {
          os << static_cast<char>(c);
        }
        break;
    }
  }
  os << "\"";
}

void CodeGenC::Dispatch_(const AssertStmtObj* op) {
  std::string cond = PrintExpr(op->condition);
  PrintIndent();
  int num_parts = static_cast<int>(op->message_parts.size());
  if (num_parts > 0) {
    stream << "if (!(" << cond << ")) {\n";
    int assert_if_scope = this->BeginScope();
    PrintIndent();
    stream << "const char* __tvm_assert_parts[" << num_parts << "] = {";
    for (int i = 0; i < num_parts; ++i) {
      if (i > 0) stream << ", ";
      PrintEscapedCString(op->message_parts[i]->value, stream);
    }
    stream << "};\n";
    PrintIndent();
    stream << "TVMFFIErrorSetRaisedFromCStrParts(";
    PrintEscapedCString(op->error_kind->value, stream);
    stream << ", __tvm_assert_parts, " << num_parts << ");\n";
    PrintIndent();
    stream << "return -1;\n";
    this->EndScope(assert_if_scope);
    PrintIndent();
    stream << "}\n";
  } else {
    stream << "assert(" << cond << ");\n";
  }
}

void CodeGenC::Dispatch_(const ForObj* op) {
  std::string begin_str = PrintExpr(op->begin);
  std::string end_str = PrintExpr(op->end);
  std::string step_str = op->HasTrivialStep() ? "" : PrintExpr(op->step);
  PrintIndent();
  std::string vid = AllocVarID(op->var.get());
  stream << "for (";
  PrintType(op->var.ty(), stream);
  stream << ' ' << vid << " = " << begin_str << "; " << vid << " < " << end_str << "; ";
  if (step_str.empty()) {
    stream << "++" << vid;
  } else {
    stream << vid << " += " << step_str;
  }
  stream << ") {\n";
  int for_scope = BeginScope();
  PrintStmt(op->body);
  this->EndScope(for_scope);
  PrintIndent();
  stream << "}\n";
}

void CodeGenC::Dispatch_(const WhileObj* op) {
  PrintIndent();
  stream << "#pragma unroll 1\n";
  PrintIndent();
  stream << "while (1) {\n";
  int while_scope = BeginScope();
  std::string cond = PrintExpr(op->condition);
  PrintIndent();
  stream << "if (!(" << cond << ")) { break; }\n";
  PrintStmt(op->body);
  this->EndScope(while_scope);
  PrintIndent();
  stream << "}\n";
}

void CodeGenC::Dispatch_(const ReturnObj* op) {
  auto value = PrintExpr(op->value);
  PrintIndent();
  stream << "return " << value << ";\n";
}

void CodeGenC::Dispatch_(const BreakObj* op) {
  PrintIndent();
  stream << "break;\n";
}

void CodeGenC::Dispatch_(const ContinueObj* op) {
  PrintIndent();
  stream << "continue;\n";
}

void CodeGenC::Dispatch_(const IfObj* op) {
  std::string cond = PrintExpr(op->condition);
  PrintIndent();
  if (cond[0] == '(' && cond[cond.length() - 1] == ')') {
    stream << "if " << cond << " {\n";
  } else {
    stream << "if (" << cond << ") {\n";
  }
  int then_scope = BeginScope();
  PrintStmt(op->then_case);
  this->EndScope(then_scope);

  if (op->else_case) {
    PrintIndent();
    stream << "} else {\n";
    int else_scope = BeginScope();
    PrintStmt(op->else_case.value());
    this->EndScope(else_scope);
  }
  PrintIndent();
  stream << "}\n";
}

void CodeGenC::Dispatch_(const SeqStmtObj* op) {
  for (Stmt stmt : op->seq) {
    PrintStmt(stmt);
  }
}

void CodeGenC::Dispatch_(const EvaluateObj* op) {
  if (auto value = op->value.as<PrimExpr>(); value && IsConstInt(value.value())) return;
  const CallObj* call = op->value.as<CallObj>();
  if (call) {
    if (call->op.same_as(tirx::assume_aligned_op()) || call->op.same_as(tirx::assume_always_op())) {
      // Assumption metadata does not require a runtime statement on C-family targets.
      return;
    }
    if (call->op.same_as(tirx::gpu_storage_sync_op())) {
      this->PrintStorageSync(call);
      return;
    } else if (call->op.same_as(tirx::abi_field_set_op())) {
      TVM_FFI_ICHECK_EQ(call->args.size(), 4);
      int kind = call->args[2].as<IntImmObj>()->value.as<int>().value();
      Type store_ty = call->args[3]->ty;
      std::string ref =
          GetStructRef(store_ty, call->args[0], call->args[1].as_or_throw<PrimExpr>(), kind);
      std::string value = PrintExpr(call->args[3]);
      std::string cast;

      auto store_prim_type = store_ty.as<PrimType>();
      bool clears_union = store_ty.as<PtrTypeObj>() || store_ty.as<ObjectTypeObj>() ||
                          (store_prim_type && store_prim_type.value().bits() < 64);
      if (kind == tirx::kTVMFFIAnyUnionValue && clears_union) {
        this->PrintIndent();
        // when we set any union value, we need to be careful to
        // clear off the union value to zero if the set size is less than 64 bits
        this->stream << GetStructRef(PrimType::Int(64), call->args[0],
                                     call->args[1].as_or_throw<PrimExpr>(), kind)
                     << " = 0;\n";
      }

      if (kind == tirx::kDLTensorStrides) {
        // cast void* to int64_t*
        cast = store_ty.as<PtrTypeObj>() ? "(int64_t*)" : "";
      } else if (kind == tirx::kDLTensorDeviceType) {
        // cast int to enum
        cast = "(DLDeviceType)";
      }
      this->PrintIndent();
      this->stream << ref << " = " << cast << value << ";\n";
      return;
    }
  }
  std::string vid = this->PrintExpr(op->value);
  if (vid != "") {
    this->PrintIndent();
    this->stream << vid << ";\n";
  }
}

void CodeGenC::PrintVecElemLoadExpr(const PrimType& t, int i, const std::string& value,
                                    std::ostream& os) {
  int lanes = t.lanes();
  TVM_FFI_ICHECK_GT(lanes, 1);
  if (t.bits() == 8 && t.MatchesCode(DLDataTypeCode::kDLInt, DLDataTypeCode::kDLUInt)) {
    if (i != 0) {
      os << "|";
    }
    os << "((0x000000ff << " << i * 8 << ") & (" << value << " << " << i * 8 << "))";
    return;
  }

  if (i == 0) {
    // NOTE: C have comma expression so cannot use (float2)(v0, v1)
    // instead should use float2(v0, v1)
    os << "(";
    PrintType(t, os);
    os << "(";
  }
  os << value;
  if (i != lanes - 1) {
    os << ",";
  } else {
    os << "))";
  }
  return;
}

void CodeGenC::PrintRestrict(const Var& v, std::ostream& os) {
  if (restrict_keyword_.length() != 0) {
    os << ' ' << restrict_keyword_;
  }
}

static bool CheckOutermostBracketMatch(const std::string& s) {
  if (!s.empty() && s.front() == '(' && s.back() == ')') {
    size_t len = s.size();
    int n_unmatched = 0;
    for (size_t i = 0; i < len; ++i) {
      if (s[i] == '(') {
        n_unmatched++;
      } else if (s[i] == ')') {
        n_unmatched--;
      }
      if (n_unmatched == 0) {
        return i == len - 1;
      }
    }
  }
  return false;
}

}  // namespace codegen
}  // namespace tvm
