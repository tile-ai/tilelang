/*!
 * \file backend/common/codegen/codegen_source_base.cc
 * \brief Self-hosted implementation of CodeGenSourceBase using only public
 *        tvm-tirx headers and FFI factories.
 */
#include "backend/common/codegen/codegen_source_base.h"

#include <algorithm>

#include "support/check.h"

namespace tvm {
namespace tl {
namespace codegen {

void CodeGenSourceBase::ClearFuncState() {
  name_supply_ = UniqueNameSupply();
  ssa_assign_map_.clear();
  var_idmap_.clear();
  alloc_storage_scope_.clear();
  scope_mark_.clear();
}

std::string CodeGenSourceBase::SSAGetID(std::string src, const Type &t,
                                        bool can_reuse) {
  ICHECK(t.as<PrimTypeObj>() || t.as<PtrTypeObj>())
      << "Cannot assign an SSA value of type " << t;
  if (name_supply_->ContainsName(src))
    return src;
  if (can_reuse) {
    auto it = ssa_assign_map_.find(src);
    if (it != ssa_assign_map_.end() && scope_mark_.at(it->second.scope_id)) {
      return it->second.vid;
    }
  }
  SSAEntry e;
  e.vid = name_supply_->FreshName("v_");
  e.scope_id = static_cast<int>(scope_mark_.size() - 1);
  if (can_reuse)
    ssa_assign_map_[src] = e;
  this->PrintIndent();
  PrintSSAAssign(e.vid, src, t);
  return e.vid;
}

std::string CodeGenSourceBase::AllocVarID(const tvm::VarObj *v) {
  return AllocVarID(v, v->name);
}

std::string CodeGenSourceBase::AllocVarID(const tvm::VarObj *v,
                                          std::string name_hint) {
  ICHECK(!var_idmap_.count(v))
      << "Need input to be in SSA form dup " << v->name;
  std::string vid = name_supply_->FreshName(name_hint);
  std::replace(vid.begin(), vid.end(), ':', '_');
  std::replace(vid.begin(), vid.end(), '-', '_');
  std::replace(vid.begin(), vid.end(), '.', '_');
  var_idmap_[v] = vid;
  return vid;
}

std::string CodeGenSourceBase::GetVarID(const tvm::VarObj *v) const {
  auto it = var_idmap_.find(v);
  ICHECK(it != var_idmap_.end()) << "Find undefined Variable " << v->name;
  return it->second;
}

void CodeGenSourceBase::PrintIndent() {
  for (int i = 0; i < indent_; ++i) {
    this->stream << ' ';
  }
}

void CodeGenSourceBase::MarkConst(std::string vid) {
  auto it = ssa_assign_map_.find(vid);
  if (it == ssa_assign_map_.end()) {
    SSAEntry e;
    e.vid = vid;
    e.scope_id = 0;
    ssa_assign_map_[vid] = e;
  } else {
    ICHECK_EQ(it->second.vid, vid);
  }
}

int CodeGenSourceBase::BeginScope() {
  int sid = static_cast<int>(scope_mark_.size());
  scope_mark_.push_back(true);
  indent_ += 2;
  return sid;
}

void CodeGenSourceBase::EndScope(int scope_id) {
  scope_mark_[scope_id] = false;
  indent_ -= 2;
}

void CodeGenSourceBase::PrintType(const PrimType &type, std::ostream &os) {
  if (type.IsVoid()) {
    os << "void";
    return;
  }
  int lanes = type.lanes();
  ICHECK_EQ(lanes, 1) << "do not yet support vector types";
  if (type.MatchesCode(kDLBool)) {
    os << "int";
    return;
  }
  if (type.MatchesCode(kDLFloat)) {
    if (type.bits() == 32) {
      os << "float";
      return;
    }
    if (type.bits() == 64) {
      os << "double";
      return;
    }
  } else if (type.MatchesCode(kDLUInt)) {
    switch (type.bits()) {
    case 8:
    case 16:
    case 32:
    case 64:
      os << "uint" << type.bits() << "_t";
      return;
    case 1:
      os << "int";
      return;
    }
  } else if (type.MatchesCode(kDLInt)) {
    switch (type.bits()) {
    case 8:
    case 16:
    case 32:
    case 64:
      os << "int" << type.bits() << "_t";
      return;
    }
  }
  TVM_FFI_THROW(InternalError)
      << "Cannot convert type " << type << " to C type";
}

void CodeGenSourceBase::PrintType(const Type &type, std::ostream &os) {
  if (auto *ptr = type.as<PrimTypeObj>()) {
    return PrintType(ffi::GetRef<PrimType>(ptr), os);
  } else if (auto *ptr = type.as<PtrTypeObj>()) {
    PrintType(ptr->element_type, os);
    os << '*';
  } else if (IsVoidType(type)) {
    os << "void";
  } else {
    TVM_FFI_THROW(InternalError)
        << "Type " << type << " does not have a corresponding C Type";
  }
}

ffi::Module SourceModuleCreate(std::string code, std::string fmt) {
  static auto f =
      ffi::Function::GetGlobalRequired("runtime.SourceModuleCreate");
  return f(ffi::String(std::move(code)), ffi::String(std::move(fmt)))
      .cast<ffi::Module>();
}

ffi::Module CSourceModuleCreate(const ffi::String &code, const ffi::String &fmt,
                                const ffi::Array<ffi::String> &func_names,
                                const ffi::Array<ffi::String> &const_vars) {
  static auto f =
      ffi::Function::GetGlobalRequired("runtime.CSourceModuleCreate");
  return f(code, fmt, func_names, const_vars).cast<ffi::Module>();
}

} // namespace codegen
} // namespace tl
} // namespace tvm
