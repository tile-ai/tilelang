/*!
 * \file codegen_py.cc
 */
#include "backend/common/codegen/codegen_py.h"

#include <tvm/ir/function.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/unique_name_supply.h>
#include <tvm/tirx/op/abi.h>
#include <tvm/tirx/op/annotation.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/type.h>

#include <cctype>

#include "backend/common/codegen/codegen_utils.h"
#include "support/check.h"
#include "op/tl_ops.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace codegen {

void CodeGenTileLangPY::AddFunction(const GlobalVar& gvar,
                                    const tirx::Function& f) {
  RegisterFunction_(gvar, f);
  auto function_name = GetFunctionName_(gvar);

  // clear previous generated state.
  InitFuncState_(f);

  PrintFuncDecorator_(stream);
  PrintFunctionSignature_(function_name, f, stream);
  stream << ":\n";

  int func_scope = BeginScope();
  PreFunctionBody_(f);
  PrintStmt_(f->body);
  EndScope(func_scope);
}

std::string CodeGenTileLangPY::Finish() {
  std::ostringstream code;
  code << decl_stream.str();
  code << stream.str();
  return code.str();
}

ffi::String CodeGenTileLangPY::GetFunctionName_(const GlobalVar& gvar) {
  auto it = internal_functions_.find(gvar);
  ICHECK(it != internal_functions_.end())
      << "Attempted to find name of " << gvar
      << ", but no function with this GlobalVar has been declared";
  return it->second;
}

void CodeGenTileLangPY::RegisterFunction_(const GlobalVar& gvar,
                                          const tirx::Function& func) {
  if (internal_functions_.count(gvar)) {
    return;
  }

  auto function_name = [&]() -> ffi::String {
    if (auto global_symbol = func->GetAttr(tvm::attr::kGlobalSymbol)) {
      auto name = global_symbol.value();
      ICHECK(!func_name_supply_->ContainsName(name))
          << "Function " << gvar << " must use global symbol " << name
          << ", but this name has already been used.";
      func_name_supply_->ReserveName(name);
      return name;
    } else {
      ICHECK(!func_name_supply_->ContainsName(gvar->name_hint))
          << "Function " << gvar << " must use name hint " << gvar->name_hint
          << ", but this name has already been used.";
      func_name_supply_->ReserveName(gvar->name_hint);
      return gvar->name_hint;
    }
  }();
  internal_functions_.insert({gvar, function_name});
}

void CodeGenTileLangPY::InitFuncState_(const tirx::Function& f) {
  (void)f;
  alloc_storage_scope_.clear();
  handle_data_type_.clear();
  CodeGenSourceBase::ClearFuncState();
  ReserveKeywordsAsUnique_();
}

void CodeGenTileLangPY::PrintFunctionSignature_(
    const ffi::String& function_name, const tirx::Function& func,
    std::ostream& os) {  // NOLINT(*)
  os << "def " << function_name << "(";
  for (size_t i = 0; i < func->params.size(); ++i) {
    tvm::Var v = func->params[i];
    if (i > 0) {
      os << ", ";
    }
    os << AllocVarID(v.get());
  }
  os << ")";

  // Register handle data type and storage scope
  for (const auto& param : func->params) {
    if (const auto* tensor_ty = param->ty.as<TensorTypeObj>()) {
      RegisterHandleType_(param.get(), tensor_ty->dtype);
      alloc_storage_scope_[param.get()] = tensor_ty->scope;
    } else if (const auto* ptr = param->ty.as<PtrTypeObj>()) {
      if (const auto* prim = ptr->element_type.as<PrimTypeObj>()) {
        RegisterHandleType_(param.get(), ffi::GetRef<PrimType>(prim));
      }
      alloc_storage_scope_[param.get()] = ptr->scope;
    }
  }
}

void CodeGenTileLangPY::ReserveKeywordsAsUnique_() {
  // skip the first underscore, so SSA variable starts from _1
  name_supply_->ReserveName("_");
  name_supply_->ReserveName("False");
  name_supply_->ReserveName("None");
  name_supply_->ReserveName("True");
  name_supply_->ReserveName("and");
  name_supply_->ReserveName("as");
  name_supply_->ReserveName("assert");
  name_supply_->ReserveName("async");
  name_supply_->ReserveName("await");
  name_supply_->ReserveName("break");
  name_supply_->ReserveName("class");
  name_supply_->ReserveName("continue");
  name_supply_->ReserveName("def");
  name_supply_->ReserveName("del");
  name_supply_->ReserveName("elif");
  name_supply_->ReserveName("else");
  name_supply_->ReserveName("except");
  name_supply_->ReserveName("finally");
  name_supply_->ReserveName("for");
  name_supply_->ReserveName("from");
  name_supply_->ReserveName("global");
  name_supply_->ReserveName("if");
  name_supply_->ReserveName("import");
  name_supply_->ReserveName("in");
  name_supply_->ReserveName("is");
  name_supply_->ReserveName("lambda");
  name_supply_->ReserveName("nonlocal");
  name_supply_->ReserveName("not");
  name_supply_->ReserveName("or");
  name_supply_->ReserveName("pass");
  name_supply_->ReserveName("raise");
  name_supply_->ReserveName("return");
  name_supply_->ReserveName("try");
  name_supply_->ReserveName("while");
  name_supply_->ReserveName("with");
  name_supply_->ReserveName("yield");

  name_supply_->ReserveName("void");
  name_supply_->ReserveName("int");
  name_supply_->ReserveName("float");
  name_supply_->ReserveName("double");
  name_supply_->ReserveName("char");
  name_supply_->ReserveName("unsigned");
  name_supply_->ReserveName("short");
  name_supply_->ReserveName("long");

  name_supply_->ReserveName("cutlass");
  name_supply_->ReserveName("cute");
  name_supply_->ReserveName("tl");
}

void CodeGenTileLangPY::PrintSSAAssign(const std::string& target,
                                       const std::string& src, const Type& t) {
  (void)t;
  PrintIndent();
  stream << target << " = " << RemoveOutermostParentheses(src) << "\n";
}

void CodeGenTileLangPY::PrintType(const PrimType& type,
                                  std::ostream& os) {  // NOLINT(*)
  if (type.MatchesCode(DLDataTypeCode::kDLBool)) {
    os << "bool";
  } else if (type.MatchesCode(DLDataTypeCode::kDLFloat)) {
    if (type.bits() == 16 || type.bits() == 32 || type.bits() == 64) {
      os << "float";
    } else {
      TVM_FFI_THROW(InternalError)
          << "Cannot convert float" << type.bits() << " to Python type";
    }
  } else if (type.MatchesCode(DLDataTypeCode::kDLUInt)) {
    switch (type.bits()) {
      case 8:
      case 16:
      case 32:
      case 64:
        os << "int";
        break;
      case 1:
        os << "bool";
        break;
      default:
        TVM_FFI_THROW(InternalError)
            << "Cannot convert uint" << type.bits() << " to Python type";
    }
  } else if (type.MatchesCode(DLDataTypeCode::kDLInt)) {
    switch (type.bits()) {
      case 8:
      case 16:
      case 32:
      case 64:
        os << "int";
        break;
      case 1:
        os << "bool";
        break;
      default:
        TVM_FFI_THROW(InternalError)
            << "Cannot convert int" << type.bits() << " to Python type";
    }
  } else {
    TVM_FFI_THROW(InternalError)
        << "Cannot convert type " << type << " to Python type";
  }
}

void CodeGenTileLangPY::Dispatch_(const VarObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  os << GetVarID(op);
}

void CodeGenTileLangPY::Dispatch_(const IntImmObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  PrimType dtype = op->ty.as_or_throw<PrimType>();
  if (dtype.MatchesCode(DLDataTypeCode::kDLBool)) {
    os << (op->value != 0 ? "True" : "False");
  } else {
    std::ostringstream temp;
    temp << op->value;
    MarkConst(temp.str());
    os << temp.str();
  }
}

void CodeGenTileLangPY::Dispatch_(const FloatImmObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  PrimType dtype = op->ty.as_or_throw<PrimType>();
  switch (dtype.bits()) {
    case 64:
    case 32: {
      std::ostringstream temp;
      temp << "float.fromhex('" << FlexibleHexFormat(op->value) << "')";
      MarkConst(temp.str());
      os << temp.str();
      break;
    }
    case 16: {
      PrintType(dtype, os);
      os << "(float.fromhex('" << FlexibleHexFormat(op->value) << "'))";
      break;
    }
    default:
      TVM_FFI_THROW(InternalError)
          << "Bad bit-width for float: " << dtype << "\n";
  }
}

void CodeGenTileLangPY::Dispatch_(const StringImmObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  EscapeStringLiteral_(op->value, os);
}

void CodeGenTileLangPY::Dispatch_(const prim::CastObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  std::stringstream value;
  PrintExpr_(op->value, value);
  os << CastFromTo_(value.str(), op->value.ty(),
                    op->ty.as_or_throw<PrimType>());
}

void CodeGenTileLangPY::Dispatch_(const prim::AddObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr_("+", op->ty.as_or_throw<PrimType>(), op->a, op->b, os);
}
void CodeGenTileLangPY::Dispatch_(const prim::SubObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr_("-", op->ty.as_or_throw<PrimType>(), op->a, op->b, os);
}
void CodeGenTileLangPY::Dispatch_(const prim::MulObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr_("*", op->ty.as_or_throw<PrimType>(), op->a, op->b, os);
}
void CodeGenTileLangPY::Dispatch_(const prim::DivObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  PrimType dtype = op->ty.as_or_throw<PrimType>();
  if (dtype.MatchesCode(DLDataTypeCode::kDLInt, DLDataTypeCode::kDLUInt)) {
    PrintBinaryExpr_("//", dtype, op->a, op->b, os);
  } else {
    PrintBinaryExpr_("/", dtype, op->a, op->b, os);
  }
}
void CodeGenTileLangPY::Dispatch_(const prim::ModObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  PrimType dtype = op->ty.as_or_throw<PrimType>();
  ICHECK(dtype.MatchesCode(DLDataTypeCode::kDLInt, DLDataTypeCode::kDLUInt,
                           DLDataTypeCode::kDLFloat))
      << "Expected floating point or integer dtype in Mod, but got " << dtype;
  PrintBinaryExpr_("%", dtype, op->a, op->b, os);
}

void CodeGenTileLangPY::Dispatch_(const prim::MinObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr_("min", op->ty.as_or_throw<PrimType>(), op->a, op->b, os);
}
void CodeGenTileLangPY::Dispatch_(const prim::MaxObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr_("max", op->ty.as_or_throw<PrimType>(), op->a, op->b, os);
}
void CodeGenTileLangPY::Dispatch_(const prim::EQObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr_("==", op->ty.as_or_throw<PrimType>(), op->a, op->b, os);
}
void CodeGenTileLangPY::Dispatch_(const prim::NEObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr_("!=", op->ty.as_or_throw<PrimType>(), op->a, op->b, os);
}
void CodeGenTileLangPY::Dispatch_(const prim::LTObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr_("<", op->ty.as_or_throw<PrimType>(), op->a, op->b, os);
}
void CodeGenTileLangPY::Dispatch_(const prim::LEObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr_("<=", op->ty.as_or_throw<PrimType>(), op->a, op->b, os);
}
void CodeGenTileLangPY::Dispatch_(const prim::GTObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr_(">", op->ty.as_or_throw<PrimType>(), op->a, op->b, os);
}
void CodeGenTileLangPY::Dispatch_(const prim::GEObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr_(">=", op->ty.as_or_throw<PrimType>(), op->a, op->b, os);
}
void CodeGenTileLangPY::Dispatch_(const prim::AndObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr_("and", op->ty.as_or_throw<PrimType>(), op->a, op->b, os);
}
void CodeGenTileLangPY::Dispatch_(const prim::OrObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr_("or", op->ty.as_or_throw<PrimType>(), op->a, op->b, os);
}
void CodeGenTileLangPY::Dispatch_(const prim::NotObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  os << "(not ";
  PrintExpr_(op->a, os);
  os << ")";
}
void CodeGenTileLangPY::Dispatch_(const prim::LShiftObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr_("<<", op->ty.as_or_throw<PrimType>(), op->a, op->b, os);
}
void CodeGenTileLangPY::Dispatch_(const prim::RShiftObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr_(">>", op->ty.as_or_throw<PrimType>(), op->a, op->b, os);
}
void CodeGenTileLangPY::Dispatch_(const prim::BitwiseAndObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr_("&", op->ty.as_or_throw<PrimType>(), op->a, op->b, os);
}
void CodeGenTileLangPY::Dispatch_(const prim::BitwiseOrObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr_("|", op->ty.as_or_throw<PrimType>(), op->a, op->b, os);
}
void CodeGenTileLangPY::Dispatch_(const prim::BitwiseXorObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  PrintBinaryExpr_("^", op->ty.as_or_throw<PrimType>(), op->a, op->b, os);
}
void CodeGenTileLangPY::Dispatch_(const prim::BitwiseNotObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  os << "~";
  PrintExpr_(op->a, os);
}

void CodeGenTileLangPY::Dispatch_(const prim::SelectObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  os << "(";
  PrintExpr_(op->true_value, os);
  os << " if ";
  PrintExpr_(op->condition, os);
  os << " else ";
  PrintExpr_(op->false_value, os);
  os << ")";
}

void CodeGenTileLangPY::Dispatch_(const prim::RampObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  int lanes = op->ty.as_or_throw<PrimType>().lanes();
  os << "(";
  for (int i = 0; i < lanes; i++) {
    os << "(" << PrintExpr_(op->base) << ")"
       << "+(" << PrintExpr_(op->stride) << "*" << i << ")";
    if (i != lanes - 1) os << ", ";
  }
  os << ")";
}

void CodeGenTileLangPY::Dispatch_(const CallObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  if (auto opt_call_op = op->op.as<Op>()) {
    const auto& call_op = opt_call_op.value();

    if (op->op.same_as(tirx::tensor_data_ptr_op())) {
      ICHECK_EQ(op->args.size(), 1U);
      const auto* buffer = op->args[0].as<VarObj>();
      ICHECK(buffer && buffer->ty.as<TensorTypeObj>())
          << "tensor_data_ptr expects a Var with TensorType";
      os << GetVarID(buffer);
    } else if (op->op.same_as(tl::tl_cast_op())) {
      ICHECK_GE(op->args.size(), 1U);
      PrimType target_ty = op->ty.as_or_throw<PrimType>();
      PrimType src_ty = op->args[0].as_or_throw<PrimExpr>().ty();
      std::string val = PrintExpr_(op->args[0]);
      os << CastFromTo_(val, src_ty, target_ty);
    } else if (op->op.same_as(builtin_call_extern_) ||
               op->op.same_as(builtin_call_pure_extern_)) {
      ICHECK_GE(op->args.size(), 1U);
      auto func = op->args[0].as_or_throw<StringImm>();
      PrintCallExtern_(op->ty, func->value, op->args, true, os);
    } else if (op_attr_global_symbol_.count(call_op)) {
      // call extern if the op itself has a global symbol.
      PrintCallExtern_(op->ty, op_attr_global_symbol_[call_op], op->args, false,
                       os);
    } else if (op->op.same_as(prim::if_then_else_op())) {
      std::string cond = PrintExpr_(op->args[0]);
      std::string true_val = PrintExpr_(op->args[1]);
      std::string false_val = PrintExpr_(op->args[2]);
      os << "(" << true_val << " if " << cond << " else " << false_val << ")";
    } else if (op->op.same_as(tirx::isnullptr_op())) {
      ICHECK_EQ(op->args.size(), 1U);
      os << "(";
      PrintExpr_(op->args[0], os);
      os << " is None)";
    } else if (op->op.same_as(prim::isnan_op())) {
      os << "(";
      PrintExpr_(op->args[0], os);
      os << " != ";
      PrintExpr_(op->args[0], os);
      os << ")";
    } else {
      TVM_FFI_THROW(InternalError) << "Unresolved call " << op->op;
    }
  } else if (auto opt = op->op.as<GlobalVar>()) {
    const auto& gvar = opt.value();
    auto callee_name = GetFunctionName_(gvar);
    PrintCallExtern_(op->ty, callee_name, op->args, false, os);
  } else {
    TVM_FFI_THROW(InternalError)
        << "CodeGenTileLangPY: Unknown operation " << op->op
        << " is neither a recognized built-in, "
        << "nor a GlobalVar reference to another function in the IRModule";
  }
}

void CodeGenTileLangPY::Dispatch_(const TensorLoadObj* op,
                                  std::ostream& os) {  // NOLINT(*)
  ICHECK_EQ(op->indices.size(), 1)
      << "Load from non-flat memory not supported.";

  PrimType value_dtype = op->ty.as_or_throw<PrimType>();
  PrimExpr index = op->indices[0];
  TensorVar tensor = op->source.as_or_throw<TensorVar>();
  PrimType element_dtype = tensor.dtype();

  ICHECK_EQ(value_dtype, element_dtype)
      << "value_dtype and element_dtype must be same for a TensorLoadObj";
  std::string ref = GetBufferRef_(value_dtype, tensor.get(), index);
  os << ref;
}

void CodeGenTileLangPY::Dispatch_(const TensorStoreObj* op) {
  ICHECK_EQ(op->indices.size(), 1) << "Store to non-flat memory not supported.";

  PrimType value_dtype = op->value.ty();
  TensorVar tensor = op->dest.as_or_throw<TensorVar>();
  PrimType element_dtype = tensor.dtype();
  PrimExpr index_expr = op->indices[0];

  ICHECK_EQ(value_dtype, element_dtype)
      << "value_dtype and element_dtype must be same for a TensorStoreObj";
  std::string value = PrintExpr_(op->value);
  std::string ref = GetBufferRef_(value_dtype, tensor.get(), index_expr);
  PrintIndent();
  stream << ref << " = " << RemoveOutermostParentheses(value) << "\n";
}

void CodeGenTileLangPY::Dispatch_(const BindObj* op) {
  if (const auto* call = op->value.as<CallObj>()) {
    if (call->op.same_as(tirx::alloc_tensor_op())) {
      DispatchAllocTensor_(op, call);
      return;
    }
    if (call->op.same_as(tirx::decl_tensor_op())) {
      DispatchDeclTensor_(op, call);
      return;
    }
  }
  std::string value = PrintExpr_(op->value);
  PrintIndent();
  stream << AllocVarID(op->var.get()) << " = " << value << "\n";
}

void CodeGenTileLangPY::DispatchAllocTensor_(const BindObj* op,
                                             const CallObj* buffer_call) {
  TensorType tensor_ty = buffer_call->ty_args[0].as_or_throw<TensorType>();
  TensorVar buffer = op->var.as_or_throw<TensorVar>();
  std::string vid = AllocVarID(buffer.get());

  auto opt_size = tensor_ty->ConstantAllocationSize();
  ICHECK(opt_size.has_value())
      << "Can only handle constant size stack allocation for now";
  size_t constant_size = static_cast<size_t>(opt_size.value());

  alloc_storage_scope_[buffer.get()] = tensor_ty->scope;

  PrintIndent();
  stream << vid << " = [None] * " << constant_size << "\n";

  RegisterHandleType_(buffer.get(), tensor_ty->dtype);
}

void CodeGenTileLangPY::DispatchDeclTensor_(const BindObj* op,
                                            const CallObj* buffer_call) {
  Expr data = buffer_call->args[0];
  TensorType tensor_ty = buffer_call->ty_args[0].as_or_throw<TensorType>();
  TensorVar buffer = op->var.as_or_throw<TensorVar>();
  runtime::MemoryScope scope = tensor_ty->scope;

  const VarObj* source = data.as<VarObj>();
  if (const auto* call = data.as<CallObj>();
      call && call->op.same_as(tirx::tensor_data_ptr_op()) &&
      call->args.size() == 1) {
    source = call->args[0].as<VarObj>();
  }
  if (source && var_idmap_.count(source)) {
    ICHECK(!var_idmap_.count(buffer.get()));
    if (auto it = alloc_storage_scope_.find(source);
        it != alloc_storage_scope_.end()) {
      scope = it->second;
    }
    var_idmap_[buffer.get()] = GetVarID(source);
    alloc_storage_scope_[buffer.get()] = scope;
    RegisterHandleType_(buffer.get(), tensor_ty->dtype);
    return;
  }

  std::string value = PrintExpr_(data);
  PrintIndent();
  stream << AllocVarID(buffer.get()) << " = " << value << "\n";
  alloc_storage_scope_[buffer.get()] = scope;
  RegisterHandleType_(buffer.get(), tensor_ty->dtype);
}

void CodeGenTileLangPY::Dispatch_(const RegionStmtObj* op) {
  PrintStmt_(op->body);
}

void CodeGenTileLangPY::Dispatch_(const ForObj* op) {
  PrintIndent();
  std::string vid = AllocVarID(op->var.get());
  stream << "for " << vid << " in range(";
  if (tl::IsConstInt(op->begin, 0) && op->HasTrivialStep()) {
    PrintExpr_(op->end, stream);
  } else {
    PrintExpr_(op->begin, stream);
    stream << ", ";
    PrintExpr_(op->end, stream);
    if (!op->HasTrivialStep()) {
      stream << ", ";
      PrintExpr_(op->step, stream);
    }
  }
  stream << "):\n";
  int for_scope = BeginScope();
  PrintStmt_(op->body);
  EndScope(for_scope);
}

void CodeGenTileLangPY::Dispatch_(const WhileObj* op) {
  std::string cond = PrintExpr_(op->condition);
  PrintIndent();
  stream << "while " << RemoveOutermostParentheses(cond) << ":\n";
  int while_scope = BeginScope();
  PrintStmt_(op->body);
  EndScope(while_scope);
}

void CodeGenTileLangPY::Dispatch_(const ReturnObj* op) {
  PrintIndent();
  stream << "return " << RemoveOutermostParentheses(PrintExpr_(op->value))
         << "\n";
}

void CodeGenTileLangPY::Dispatch_(const BreakObj* op) {
  (void)op;
  PrintIndent();
  stream << "break\n";
}

void CodeGenTileLangPY::Dispatch_(const ContinueObj* op) {
  (void)op;
  PrintIndent();
  stream << "continue\n";
}

void CodeGenTileLangPY::Dispatch_(const IfObj* op) {
  std::string cond = PrintExpr_(op->condition);
  PrintIndent();
  stream << "if " << RemoveOutermostParentheses(cond) << ":\n";
  int then_scope = BeginScope();
  PrintStmt_(op->then_case);
  EndScope(then_scope);

  if (op->else_case) {
    PrintIndent();
    stream << "else:\n";
    int else_scope = BeginScope();
    PrintStmt_(op->else_case.value());
    EndScope(else_scope);
  }
}

void CodeGenTileLangPY::Dispatch_(const SeqStmtObj* op) {
  for (const Stmt& stmt : op->seq) {
    PrintStmt_(stmt);
  }
}

void CodeGenTileLangPY::Dispatch_(const EvaluateObj* op) {
  if (auto prim = op->value.as<PrimExpr>();
      prim && prim::IsConstInt(prim.value())) {
    return;
  }
  if (const auto* call = op->value.as<CallObj>();
      call != nullptr && (call->op.same_as(tirx::assume_aligned_op()) ||
                          call->op.same_as(tirx::assume_always_op()))) {
    return;
  }

  std::string vid = PrintExpr_(op->value);
  if (!vid.empty()) {
    PrintIndent();
    stream << vid << "\n";
  }
}

void CodeGenTileLangPY::Dispatch_(const AssertStmtObj* op) {
  std::string cond = PrintExpr_(op->condition);
  PrintIndent();
  if (!op->message_parts.empty()) {
    std::string joined_msg;
    for (const auto& part : op->message_parts) {
      joined_msg += static_cast<std::string>(part->value);
    }
    stream << "assert " << cond << ", ";
    EscapeStringLiteral_(joined_msg, stream);
    stream << "\n";
  } else {
    stream << "assert " << cond << "\n";
  }
}

std::string CodeGenTileLangPY::CastFromTo_(const std::string& value,
                                           const PrimType& from,
                                           const PrimType& target) {
  if (from == target) return value;
  std::ostringstream os;
  PrintType(target, os);
  os << "(" << value << ")";
  return os.str();
}

void CodeGenTileLangPY::PrintBinaryExpr_(const std::string& opstr,
                                         const PrimType& dtype, PrimExpr lhs,
                                         PrimExpr rhs,
                                         std::ostream& os) {  // NOLINT(*)
  ICHECK_EQ(dtype.lanes(), 1);
  if (isalpha(opstr[0]) && opstr != "and" && opstr != "or") {
    os << opstr << '(';
    PrintExpr_(lhs, os);
    os << ", ";
    PrintExpr_(rhs, os);
    os << ')';
  } else {
    os << '(';
    PrintExpr_(lhs, os);
    os << ' ' << opstr << ' ';
    PrintExpr_(rhs, os);
    os << ')';
  }
}

void CodeGenTileLangPY::PrintBinaryIntrinsic_(const CallObj* op,
                                              const char* opstr,
                                              std::ostream& os) {  // NOLINT(*)
  ICHECK_EQ(op->ty.as_or_throw<PrimType>().lanes(), 1);
  ICHECK_EQ(op->args.size(), 2U);
  os << '(';
  PrintExpr_(op->args[0], os);
  os << ' ' << opstr << ' ';
  PrintExpr_(op->args[1], os);
  os << ')';
}

void CodeGenTileLangPY::PrintCallExtern_(Type ret_type,
                                         ffi::String global_symbol,
                                         const ffi::Array<Expr>& args,
                                         bool skip_first_arg,
                                         std::ostream& os) {  // NOLINT(*)
  (void)ret_type;
  os << global_symbol << "(";
  for (size_t i = static_cast<size_t>(skip_first_arg); i < args.size(); ++i) {
    PrintExpr_(args[i], os);
    if (i < args.size() - 1) {
      os << ", ";
    }
  }
  os << ")";
}

// Print a reference expression to a tensor buffer.
std::string CodeGenTileLangPY::GetBufferRef_(const PrimType& t,
                                             const VarObj* buffer,
                                             PrimExpr index) {
  std::string vid = GetVarID(buffer);
  PrimType buffer_element_dtype =
      ffi::GetRef<Var>(buffer).as_or_throw<TensorVar>().dtype();

  ICHECK(HandleTypeMatch_(buffer, buffer_element_dtype));
  ICHECK_EQ(t, buffer_element_dtype);

  std::string index_str = PrintExpr_(index);
  return vid + "[" + index_str + "]";
}

void CodeGenTileLangPY::RegisterHandleType_(const VarObj* buf_var,
                                            const PrimType& t) {
  auto it = handle_data_type_.find(buf_var);
  if (it == handle_data_type_.end()) {
    handle_data_type_.emplace(buf_var, t);
  } else {
    ICHECK(it->second == t) << "conflicting buf var type";
  }
}

bool CodeGenTileLangPY::HandleTypeMatch_(const VarObj* buf_var,
                                         const PrimType& t) const {
  auto it = handle_data_type_.find(buf_var);
  if (it == handle_data_type_.end()) return false;
  return it->second == t;
}

void CodeGenTileLangPY::EscapeStringLiteral_(const std::string& s,
                                             std::ostream& os) {
  os << '"';
  for (unsigned char c : s) {
    switch (c) {
      case '\\':
        os << "\\\\";
        break;
      case '"':
        os << "\\\"";
        break;
      case '\n':
        os << "\\n";
        break;
      case '\r':
        os << "\\r";
        break;
      case '\t':
        os << "\\t";
        break;
      case '\f':
        os << "\\f";
        break;
      case '\b':
        os << "\\b";
        break;
      default:
        // Handle non-printable and non-ASCII characters
        if (c < 32 || c == 127) {
          // Output as \xHH
          os << "\\x";
          const char hex[] = "0123456789abcdef";
          os << hex[(c >> 4) & 0xF];
          os << hex[c & 0xF];
        } else {
          os << c;
        }
        break;
    }
  }
  os << '"';
}

}  // namespace codegen
}  // namespace tvm
