/*!
 * \file tvm_ffi_binder.cc
 * \brief Helper utility to match and bind packed function arguments.
 */
#include "tvm_ffi_binder.h"

#include <tvm/ffi/extra/structural_equal.h>
#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/runtime/device_api.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/op/abi.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/type.h>

#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;

namespace {

std::string ConstraintMessage(const std::string& arg_name) {
  std::string kernel = arg_name;
  std::string buf_and_field = arg_name;
  size_t dot_pos = arg_name.find('.');
  if (dot_pos != std::string::npos) {
    kernel = arg_name.substr(0, dot_pos);
    buf_and_field = arg_name.substr(dot_pos + 1);
  }

  std::string buffer = buf_and_field;
  std::string field;
  size_t dot2 = buf_and_field.find('.');
  if (dot2 != std::string::npos) {
    buffer = buf_and_field.substr(0, dot2);
    field = buf_and_field.substr(dot2 + 1);
  }

  std::ostringstream os;
  os << "kernel " << kernel << " input " << buffer;
  if (!field.empty()) {
    os << " " << field;
  }
  os << " violates packed ABI constraint";
  return os.str();
}

void SplitArgName(const std::string& arg_name, std::string* kernel_nm, std::string* buf_nm) {
  *kernel_nm = arg_name;
  *buf_nm = arg_name;
  size_t dot_pos = arg_name.find('.');
  if (dot_pos != std::string::npos) {
    *kernel_nm = arg_name.substr(0, dot_pos);
    *buf_nm = arg_name.substr(dot_pos + 1);
  }
}

void BinderAddAssert(sym::AnalyzerObj* ana, PrimExpr cond, const std::string& arg_name,
                     std::vector<Stmt>* asserts,
                     const ffi::Optional<PrimExpr>& nullable_guard = std::nullopt) {
  PrimExpr scond = ana->Simplify(cond);
  if (prim::IsZero(scond)) {
    LOG(FATAL) << "Bind has an unmet assertion: " << cond << " on argument " << arg_name;
  }

  if (!prim::IsOne(scond)) {
    PrimExpr assert_cond = scond;
    if (nullable_guard.has_value()) {
      assert_cond = ana->Simplify(nullable_guard.value() || scond);
    }
    if (!prim::IsOne(assert_cond)) {
      asserts->emplace_back(AssertStmt(
          assert_cond, StringImm("RuntimeError"),
          ffi::Array<StringImm>({StringImm(ConstraintMessage(arg_name))})));
    }
  }
}

PrimExpr DLTensorGetPrim(PrimType ty, const Var& handle, tirx::TVMStructFieldKind kind) {
  return Call(ty, tirx::abi_field_get_op(),
              {handle, IntImm::Int32(0), IntImm::Int32(static_cast<int>(kind))})
      .as_or_throw<PrimExpr>();
}

PrimExpr IsNullPtr(const Expr& ptr) {
  return Call(PrimType::Bool(), tirx::isnullptr_op(), {ptr}).as_or_throw<PrimExpr>();
}

Expr MakeNullPtr(const Type& ptr_ty) {
  return tirx::reinterpret(ptr_ty, IntImm(PrimType::UInt(64), 0));
}

Expr GuardedExpr(const PrimExpr& is_null, const Expr& when_nonnull, const Expr& when_null) {
  if (prim::IsZero(is_null)) return when_nonnull;
  if (prim::IsOne(is_null)) return when_null;
  return Call(when_nonnull->ty, prim::if_then_else_op(),
              {prim::Not(is_null), when_nonnull, when_null});
}

PrimExpr GuardedPrim(const PrimExpr& is_null, const PrimExpr& when_nonnull,
                     const PrimExpr& when_null) {
  if (prim::IsZero(is_null)) return when_nonnull;
  if (prim::IsOne(is_null)) return when_null;
  return tvm::if_then_else(prim::Not(is_null), when_nonnull, when_null);
}

PrimExpr PointerEqual(const Expr& lhs, const Expr& rhs) {
  auto as_u64 = [](const Expr& e) {
    return Call(PrimType::UInt(64), tirx::reinterpret_op(), {e}).as_or_throw<PrimExpr>();
  };
  return as_u64(lhs) == as_u64(rhs);
}

bool IsFloat8E4M3Family(const PrimType& ty) {
  const auto code = static_cast<DLDataTypeCode>(ty->dtype.code);
  return code == DLDataTypeCode::kDLFloat8_e4m3 || code == DLDataTypeCode::kDLFloat8_e4m3fn ||
         code == DLDataTypeCode::kDLFloat8_e4m3fnuz;
}

bool IsFloat8E5M2Family(const PrimType& ty) {
  const auto code = static_cast<DLDataTypeCode>(ty->dtype.code);
  return code == DLDataTypeCode::kDLFloat8_e5m2 || code == DLDataTypeCode::kDLFloat8_e5m2fnuz;
}

std::optional<std::pair<Var, PrimExpr>> TryBindLinearIntExpr(
    const PrimExpr& lhs, const PrimExpr& rhs, const ffi::Array<Var>& target_vars,
    sym::AnalyzerObj* analyzer) {
  if (target_vars.empty()) return std::nullopt;
  ffi::Array<PrimVar> prim_vars;
  prim_vars.reserve(target_vars.size());
  for (const Var& v : target_vars) {
    if (auto pv = v.as<PrimVar>()) {
      prim_vars.push_back(pv.value());
    }
  }
  if (prim_vars.empty()) return std::nullopt;

  PrimExpr diff = lhs - rhs;
  if (analyzer != nullptr) {
    diff = analyzer->Simplify(diff);
  }
  ffi::Array<PrimExpr> coeffs = tirx::DetectLinearEquation(diff, prim_vars);
  if (coeffs.size() != prim_vars.size() + 1) {
    return std::nullopt;
  }

  // Look for an equation involving exactly one target variable with constant non-zero coeff.
  int active_idx = -1;
  int64_t active_coeff = 0;
  for (size_t i = 0; i < prim_vars.size(); ++i) {
    PrimExpr c = analyzer != nullptr ? analyzer->Simplify(coeffs[i]) : coeffs[i];
    auto c_int = AsConstInt(c);
    if (c_int.has_value() && *c_int == 0) {
      continue;
    }
    if (active_idx != -1 || !c_int.has_value()) {
      return std::nullopt;
    }
    active_idx = static_cast<int>(i);
    active_coeff = *c_int;
  }
  if (active_idx < 0 || active_coeff == 0) {
    return std::nullopt;
  }

  PrimExpr constant = coeffs[prim_vars.size()];
  PrimExpr numer = -constant;
  if (active_coeff < 0) {
    numer = constant;
    active_coeff = -active_coeff;
  }
  PrimExpr solved =
      active_coeff == 1 ? numer : prim::FloorDiv(numer, MakeConst(numer.ty(), active_coeff));
  if (analyzer != nullptr) {
    solved = analyzer->Simplify(solved);
  }
  Var target = prim_vars[active_idx];
  if (solved.ty() != target.as_or_throw<PrimExpr>().ty()) {
    solved = prim::Cast(target.as_or_throw<PrimExpr>().ty(), solved);
  }
  return std::make_pair(target, solved);
}

}  // namespace

std::vector<Var> TVMFFIABIBuilder::GetUndefVars(const std::vector<PrimExpr>& args) {
  std::unordered_set<const VarObj*> visited;
  std::vector<Var> res;
  for (const PrimExpr& arg : args) {
    ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
        arg, [&](const VarObj* var, TVMFFIDefRegionKind kind) -> ffi::Expected<ffi::WalkResult> {
          if (kind == kTVMFFIDefRegionKindNone && visited.insert(var).second) {
            if (def_map_->find(var) == def_map_->end()) {
              res.push_back(ffi::GetRef<Var>(var));
            }
          }
          return ffi::WalkResult::Advance();
        });
  }
  return res;
}

Var TVMFFIABIBuilder::DLTensorGetFieldPtr(const Var& handle, int field_kind,
                                          const std::string& var_name, const PrimExpr& is_null) {
  Type ptr_ty = PtrType(PrimType::Int(64));
  Var ptr(var_name, ptr_ty);
  Expr raw = Call(ptr_ty, tirx::abi_field_get_op(),
                  {handle, IntImm::Int32(0), IntImm::Int32(field_kind)});
  init_nest_.emplace_back(tvm::Bind(ptr, GuardedExpr(is_null, raw, MakeNullPtr(ptr_ty))));
  return ptr;
}

PrimExpr TVMFFIABIBuilder::LoadInt64ArrayElem(const Var& ptr, int index) {
  return Call(PrimType::Int(64), tirx::abi_field_get_op(),
              {ptr, IntImm::Int32(index), IntImm::Int32(tirx::kInt64ArrayElem)})
      .as_or_throw<PrimExpr>();
}

bool TVMFFIABIBuilder::BindNullable(const Expr& arg, const Expr& value,
                                    const std::string& arg_name, bool with_lets,
                                    const PrimExpr& nullable_guard) {
  ICHECK(ffi::StructuralEqual()(arg->ty, value->ty))
      << "arg " << arg << " (type " << arg->ty << ") vs value " << value << " (type " << value->ty
      << ")";

  auto BindVar = [&](const VarObj* v, const Expr& bound_val) {
    Var v_arg = ffi::GetRef<Var>(v);
    defs_.emplace_back(v_arg);
    def_map_->insert_or_assign(v, bound_val);
    if (with_lets) {
      init_nest_.emplace_back(tvm::Bind(v_arg, bound_val));
    }
  };

  // 1. Simple binding: var = value (supports both PrimExpr and PtrType).
  if (const VarObj* v = arg.as<VarObj>()) {
    auto it = def_map_->find(v);
    if (it == def_map_->end()) {
      BindVar(v, value);
      return true;
    }
    PrimExpr cond =
        value->ty.as<PtrTypeObj>()
            ? PointerEqual(value, it->second)
            : (value.as_or_throw<PrimExpr>() == it->second.as_or_throw<PrimExpr>());
    BinderAddAssert(analyzer_.get(), cond, arg_name, &asserts_, nullable_guard);
    return false;
  }

  // 2. Complex primitive expression binding: expr = value.
  PrimExpr arg_p = arg.as_or_throw<PrimExpr>();
  PrimExpr val_p = value.as_or_throw<PrimExpr>();
  std::vector<Var> undef_vec = GetUndefVars({arg_p});
  if (!undef_vec.empty()) {
    if (!IsIntType(val_p.ty()) && !IsUIntType(val_p.ty())) {
      LOG(FATAL) << "Unable to solve non-integer variables from equation `" << arg_p << " == "
                 << val_p << "`";
    }
    ffi::Array<Var> undefs(undef_vec.begin(), undef_vec.end());
    auto sol = TryBindLinearIntExpr(arg_p, val_p, undefs, analyzer_.get());
    ICHECK(sol.has_value()) << "Unable to solve variables " << undefs << " from equation `"
                            << arg_p << " == " << val_p << "`";
    BindVar(sol->first.get(), sol->second);
  }

  // Always verify exact equality because integer division in linear solutions
  // requires divisibility (e.g. 3 * m == n => m = n // 3, assert 3 * m == n).
  PrimExpr cond = (val_p == arg_p);
  BinderAddAssert(analyzer_.get(), cond, arg_name, &asserts_, nullable_guard);
  return false;
}

bool TVMFFIABIBuilder::Bind_(const Expr& arg, const Expr& value, const std::string& arg_name,
                             bool with_lets) {
  ICHECK(ffi::StructuralEqual()(arg->ty, value->ty))
      << "arg " << arg << " (type " << arg->ty << ") vs value " << value << " (type " << value->ty
      << ")";
  if (const VarObj* v = arg.as<VarObj>()) {
    auto it = def_map_->find(v);
    if (it == def_map_->end()) {
      Var v_arg = ffi::GetRef<Var>(v);
      defs_.emplace_back(v_arg);
      if (with_lets) {
        def_map_->insert_or_assign(v, arg);
        init_nest_.emplace_back(tvm::Bind(v_arg, value));
      } else {
        def_map_->insert_or_assign(v, value);
      }
      return true;
    }
    PrimExpr cond =
        value->ty.as<PtrTypeObj>()
            ? PointerEqual(value, it->second)
            : (value.as_or_throw<PrimExpr>() == it->second.as_or_throw<PrimExpr>());
    BinderAddAssert(analyzer_.get(), cond, arg_name, &asserts_);
  } else {
    PrimExpr cond = (value.as_or_throw<PrimExpr>() == arg.as_or_throw<PrimExpr>());
    BinderAddAssert(analyzer_.get(), cond, arg_name, &asserts_);
  }
  return false;
}

void TVMFFIABIBuilder::Bind(const Expr& arg, const Expr& value, const std::string& arg_name,
                            bool with_let) {
  Bind_(arg, value, arg_name, with_let);
}

void TVMFFIABIBuilder::BindArray(const ffi::Array<PrimExpr>& arg, const ffi::Array<PrimExpr>& value,
                                 const std::string& arg_name) {
  ICHECK_EQ(arg.size(), value.size()) << "Argument " << arg_name << " array size mismatch";
  for (size_t i = 0; i < arg.size(); ++i) {
    std::ostringstream os;
    os << arg_name << "[" << i << "]";
    this->Bind(arg[i], value[i], os.str());
  }
}

void TVMFFIABIBuilder::BindTensor(const TensorVar& arg, const TensorVar& value,
                                  const std::string& arg_name, bool fuzzy_match) {
  TensorType arg_ty = arg.ty();
  TensorType val_ty = value.ty();
  ICHECK_EQ(arg_ty->scope, val_ty->scope)
      << "Argument " << arg_name << " Tensor bind scope mismatch";

  auto dtype_compatible = [](PrimType expected, PrimType provided) -> bool {
    if (expected == provided) return true;
    // Allow FP8 E4M3 variants to bind together.
    if (IsFloat8E4M3Family(expected) && expected.lanes() == provided.lanes()) {
      return IsFloat8E4M3Family(provided);
    }
    // Allow FP8 E5M2 variants to bind together.
    if (IsFloat8E5M2Family(expected) && expected.lanes() == provided.lanes()) {
      return IsFloat8E5M2Family(provided);
    }
    // Allow bool to bind from int8/uint8 with same lanes.
    if (IsBoolType(expected)) {
      bool is_i8 = IsIntType(provided) && provided.bits() == 8;
      bool is_u8 = IsUIntType(provided) && provided.bits() == 8;
      return (is_i8 || is_u8) && expected.lanes() == provided.lanes();
    }
    return false;
  };
  ICHECK(dtype_compatible(arg_ty->dtype, val_ty->dtype))
      << "Argument " << arg_name << " Tensor bind data type mismatch: expected " << arg_ty->dtype
      << ", got " << val_ty->dtype;

  if (arg_ty->data_alignment > 0 && val_ty->data_alignment % arg_ty->data_alignment != 0) {
    LOG(WARNING) << "Trying to bind tensor to another one with lower alignment requirement: "
                 << "required_alignment=" << arg_ty->data_alignment
                 << ", provided_alignment=" << val_ty->data_alignment;
  }

  auto arg_pat = MatchShapeStridePattern(arg_ty);
  auto val_pat = MatchShapeStridePattern(val_ty);
  ICHECK(arg_pat.has_value() && val_pat.has_value())
      << "Argument " << arg_name << " requires shape-aligned strided layouts";

  ffi::Array<PrimExpr> arg_shape = arg_pat.value().get<0>();
  ffi::Array<PrimExpr> arg_strides = arg_pat.value().get<1>();
  PrimExpr arg_offset = arg_pat.value().get<2>();

  ffi::Array<PrimExpr> val_shape = val_pat.value().get<0>();
  ffi::Array<PrimExpr> val_strides = val_pat.value().get<1>();
  PrimExpr val_offset = val_pat.value().get<2>();

  if (prim::IsZero(arg_offset)) {
    ICHECK(prim::IsZero(val_offset))
        << "Trying to bind a Tensor with non-zero offset into one without offset: "
        << "required elem_offset=" << arg_offset << ", provided elem_offset=" << val_offset;
  } else {
    Bind_(arg_offset, val_offset, arg_name + ".elem_offset", false);
  }

  if (arg_shape.size() < val_shape.size()) {
    ICHECK(fuzzy_match) << "Argument " << arg_name << " rank mismatch";
    size_t diff = val_shape.size() - arg_shape.size();
    for (size_t i = 0; i < diff; ++i) {
      ICHECK(prim::IsOne(analyzer_->Simplify(val_shape[i])))
          << "Argument " << arg_name << " shape mismatch " << arg_shape << " vs " << val_shape;
    }
    for (size_t i = 0; i < arg_shape.size(); ++i) {
      std::ostringstream os;
      os << arg_name << ".shape[" << i << "]";
      this->Bind(arg_shape[i], val_shape[i + diff], os.str());
    }
    if (val_ty->layout.has_value() && arg_ty->layout.has_value()) {
      for (size_t i = 0; i < arg_strides.size(); ++i) {
        std::ostringstream os;
        os << arg_name << ".strides[" << i << "]";
        this->Bind(arg_strides[i], val_strides[i + diff], os.str());
      }
    }
  } else {
    this->BindArray(arg_shape, val_shape, arg_name + ".shape");
    if (val_ty->layout.has_value() && arg_ty->layout.has_value()) {
      this->BindArray(arg_strides, val_strides, arg_name + ".strides");
    }
  }
}

void TVMFFIABIBuilder::RelaxedStrideCheck(int dim_idx, const PrimExpr& stride,
                                          const PrimExpr& logical_stride_val,
                                          const PrimExpr& dim_shape, const PrimExpr& is_null,
                                          const std::string& stride_element_name) {
  (void)dim_idx;
  PrimExpr dim_one = MakeOne(dim_shape.ty());
  if (const VarObj* v = stride.as<VarObj>()) {
    auto it = def_map_->find(v);
    if (it != def_map_->end()) {
      PrimExpr expected = it->second.as_or_throw<PrimExpr>();
      if (prim::IsZero(analyzer_->Simplify(expected))) {
        LOG(WARNING) << "TileLang: Detected zero-dimension in " << stride_element_name
                     << ". Relaxing stride check.";
      }
      // Tolerate any stride value when dim size is 1 (PyTorch DLPack quirk:
      // forces stride=1 for size-1 dims regardless of logical stride).
      PrimExpr zero = MakeZero(expected.ty());
      PrimExpr cond = (expected == logical_stride_val) || (expected == zero) ||
                      (dim_shape == dim_one);
      BinderAddAssert(analyzer_.get(), cond, stride_element_name, &asserts_, is_null);
    } else {
      BindNullable(stride, logical_stride_val, stride_element_name, true, is_null);
    }
  } else {
    const PrimExpr& expected = stride;
    if (prim::IsZero(analyzer_->Simplify(expected))) {
      LOG(WARNING) << "TileLang: Detected zero-dimension in " << stride_element_name
                   << ". Relaxing stride check.";
    }
    PrimExpr zero = MakeZero(expected.ty());
    PrimExpr cond = (expected == logical_stride_val) || (expected == zero) ||
                    (dim_shape == dim_one);
    BinderAddAssert(analyzer_.get(), cond, stride_element_name, &asserts_, is_null);
  }
}

void TVMFFIABIBuilder::BindDLTensors(
    const std::vector<std::pair<Var, TensorVar>>& tensor_def, const PrimExpr& device_type,
    const PrimExpr& device_id, const std::string& func_name,
    const std::unordered_set<const VarObj*>& used_param_tensors,
    const std::unordered_set<const VarObj*>& used_shape_vars,
    const std::unordered_set<const VarObj*>& host_mapped_tensors) {
  auto is_tensor_used = [&](const Var& handle, const TensorVar& tensor) {
    return used_param_tensors.count(handle.get()) != 0 ||
           used_param_tensors.count(tensor.get()) != 0;
  };
  auto is_host_mapped = [&](const Var& handle, const TensorVar& tensor) {
    return host_mapped_tensors.count(handle.get()) != 0 ||
           host_mapped_tensors.count(tensor.get()) != 0;
  };

  // First pass: collect bare symbolic shape var -> list of carrier sources
  // across all non-subtype tensors.
  struct ShapeVarSource {
    std::string arg_name;
    size_t dim_idx;
    bool is_used;
  };
  std::unordered_map<const VarObj*, std::vector<ShapeVarSource>> shape_var_sources;

  for (const auto& [handle, tensor] : tensor_def) {
    std::string arg_name = func_name + "." + std::string(tensor->name);
    PrimType dtype = tensor.dtype();
    if (static_cast<int>(dtype.bits()) * static_cast<int>(dtype.lanes()) < 8) {
      continue;
    }
    bool used = is_tensor_used(handle, tensor);
    ffi::Array<PrimExpr> shape = tensor.shape();
    for (size_t k = 0; k < shape.size(); ++k) {
      if (const VarObj* v = shape[k].as<VarObj>()) {
        shape_var_sources[v].push_back({arg_name, k, used});
      }
    }
  }

  // Second pass: create is_null vars and non-NULL asserts for all tensors.
  std::unordered_map<std::string, Var> is_null_map;
  std::unordered_map<std::string, PrimExpr> is_null_expr_map;
  std::unordered_map<std::string, Var> shape_ptr_map;

  const PrimType tvm_ndim_type = PrimType::Int(32);

  for (const auto& [handle, tensor] : tensor_def) {
    bool is_used = is_tensor_used(handle, tensor);
    std::string arg_name = func_name + "." + std::string(tensor->name);

    Var is_null_var(arg_name + "_is_null", PrimType::Bool());
    init_nest_.emplace_back(tvm::Bind(is_null_var, IsNullPtr(handle)));
    PrimExpr is_null = is_used ? PrimExpr(IntImm::Bool(false)) : is_null_var.as_or_throw<PrimExpr>();

    is_null_map.emplace(arg_name, is_null_var);
    is_null_expr_map.emplace(arg_name, is_null);

    if (is_used) {
      init_nest_.emplace_back(AssertStmt(
          prim::Not(is_null_var.as_or_throw<PrimExpr>()), StringImm("RuntimeError"),
          ffi::Array<StringImm>({StringImm(arg_name + " is expected to have non-NULL pointer")})));
    }
  }

  // Third pass: extract all DLTensor::shape pointers before binding any shapes
  // so multi-carrier cascaded if_then_else expressions can reference any carrier.
  for (const auto& [handle, tensor] : tensor_def) {
    std::string arg_name = func_name + "." + std::string(tensor->name);
    const PrimExpr& is_null = is_null_expr_map.at(arg_name);
    Var shape_ptr =
        DLTensorGetFieldPtr(handle, tirx::kDLTensorShape, arg_name + ".shape", is_null);
    shape_ptr_map.emplace(arg_name, shape_ptr);
  }

  // Fourth pass: validate ndim/dtype/shape/strides/byte_offset/device/data and
  // emit decl_tensor + assume_aligned for each tensor.
  for (const auto& [handle, tensor] : tensor_def) {
    TensorType tensor_ty = tensor.ty();
    auto pattern = MatchShapeStridePattern(tensor_ty);
    ICHECK(pattern.has_value())
        << "Tensor parameter " << tensor->name
        << " requires a shape-aligned strided memory layout for packed ABI binding";

    ffi::Array<PrimExpr> shape = pattern.value().get<0>();
    ffi::Array<PrimExpr> strides = pattern.value().get<1>();
    PrimExpr elem_offset = pattern.value().get<2>();
    PrimType dtype = tensor_ty->dtype;
    bool has_explicit_layout = tensor_ty->layout.has_value();

    std::string arg_name = func_name + "." + std::string(tensor->name);
    const PrimExpr& is_null = is_null_expr_map.at(arg_name);
    Var shape_ptr = shape_ptr_map.at(arg_name);

    std::string kernel_nm, buf_nm;
    SplitArgName(arg_name, &kernel_nm, &buf_nm);

    auto shape_handle_name = [&]() { return arg_name + ".shape"; };
    auto stride_handle_name = [&]() { return arg_name + ".strides"; };
    auto array_element_name = [](const std::string& arr_name, size_t k) {
      std::ostringstream ss;
      ss << arr_name << '[' << k << ']';
      return ss.str();
    };
    auto shape_element_name = [&](size_t k) { return array_element_name(shape_handle_name(), k); };
    auto stride_element_name = [&](size_t k) {
      return array_element_name(stride_handle_name(), k);
    };

    // ── Section: ndim ──────────────────────────────────────────
    PrimExpr a_ndim = IntImm(tvm_ndim_type, static_cast<int64_t>(shape.size()));
    PrimExpr v_ndim =
        GuardedPrim(is_null, DLTensorGetPrim(tvm_ndim_type, handle, tirx::kDLTensorNDim), a_ndim);
    {
      std::ostringstream ndim_msg;
      ndim_msg << "kernel " << kernel_nm << " input " << buf_nm << " ndim mismatch, expected "
               << shape.size();
      init_nest_.emplace_back(AssertStmt(
          is_null || (a_ndim == v_ndim), StringImm("RuntimeError"),
          ffi::Array<StringImm>({StringImm(ndim_msg.str())})));
    }

    // ── Section: dtype ─────────────────────────────────────────
    PrimExpr expect_code = IntImm(PrimType::UInt(8), static_cast<int64_t>(dtype.code()));
    PrimExpr expect_bits = IntImm(PrimType::UInt(8), static_cast<int64_t>(dtype.bits()));
    PrimExpr expect_lanes = IntImm(PrimType::UInt(16), static_cast<int64_t>(dtype.lanes()));

    PrimExpr v_type_code = GuardedPrim(
        is_null, DLTensorGetPrim(PrimType::UInt(8), handle, tirx::kDLTensorTypeCode), expect_code);
    PrimExpr v_type_bits = GuardedPrim(
        is_null, DLTensorGetPrim(PrimType::UInt(8), handle, tirx::kDLTensorTypeBits), expect_bits);
    PrimExpr v_type_lanes = GuardedPrim(
        is_null, DLTensorGetPrim(PrimType::UInt(16), handle, tirx::kDLTensorTypeLanes),
        expect_lanes);

    PrimExpr dtype_cond =
        (v_type_code == expect_code && v_type_bits == expect_bits && v_type_lanes == expect_lanes);

    // Allow float8_e4m3 variants to match at runtime.
    if (IsFloat8E4M3Family(dtype)) {
      PrimExpr code_e4m3 = IntImm(PrimType::UInt(8), static_cast<int64_t>(kDLFloat8_e4m3));
      PrimExpr code_e4m3fn = IntImm(PrimType::UInt(8), static_cast<int64_t>(kDLFloat8_e4m3fn));
      PrimExpr code_e4m3fnuz = IntImm(PrimType::UInt(8), static_cast<int64_t>(kDLFloat8_e4m3fnuz));
      PrimExpr code_match =
          (v_type_code == code_e4m3 || v_type_code == code_e4m3fn || v_type_code == code_e4m3fnuz);
      dtype_cond =
          dtype_cond || (code_match && v_type_bits == expect_bits && v_type_lanes == expect_lanes);
    }
    // Allow float8_e5m2 variants to match at runtime.
    if (IsFloat8E5M2Family(dtype)) {
      PrimExpr code_e5m2 = IntImm(PrimType::UInt(8), static_cast<int64_t>(kDLFloat8_e5m2));
      PrimExpr code_e5m2fnuz = IntImm(PrimType::UInt(8), static_cast<int64_t>(kDLFloat8_e5m2fnuz));
      PrimExpr code_match = (v_type_code == code_e5m2 || v_type_code == code_e5m2fnuz);
      dtype_cond =
          dtype_cond || (code_match && v_type_bits == expect_bits && v_type_lanes == expect_lanes);
    }
    // Allow bool to match int8/uint8/kDLBool(8-bit or 1-bit)/any 1-bit at runtime.
    if (IsBoolType(dtype)) {
      PrimExpr code_int = IntImm(PrimType::UInt(8), static_cast<int64_t>(kDLInt));
      PrimExpr code_uint = IntImm(PrimType::UInt(8), static_cast<int64_t>(kDLUInt));
      PrimExpr code_kdlbool = IntImm(PrimType::UInt(8), static_cast<int64_t>(kDLBool));
      PrimExpr bits8 = IntImm(PrimType::UInt(8), 8);
      PrimExpr bits1 = IntImm(PrimType::UInt(8), 1);
      PrimExpr lanes_ok = (v_type_lanes == expect_lanes);
      PrimExpr int8_ok = (v_type_code == code_int && v_type_bits == bits8 && lanes_ok);
      PrimExpr uint8_ok = (v_type_code == code_uint && v_type_bits == bits8 && lanes_ok);
      PrimExpr kdlbool8_ok = (v_type_code == code_kdlbool && v_type_bits == bits8 && lanes_ok);
      PrimExpr kdlbool1_ok = (v_type_code == code_kdlbool && v_type_bits == bits1 && lanes_ok);
      PrimExpr bit1_ok = (v_type_bits == bits1 && lanes_ok);
      dtype_cond = dtype_cond || int8_ok || uint8_ok || kdlbool8_ok || kdlbool1_ok || bit1_ok;
    }

    // Sub-byte logical elements (e.g. FP4/int4/int1 packed into int8/FP4x2):
    // validate total bit count rather than raw DLPack dtype code.
    const int logical_element_bits = static_cast<int>(dtype.bits()) * static_cast<int>(dtype.lanes());
    const bool data_is_subtype = logical_element_bits < 8;
    if (data_is_subtype) {
      PrimExpr expect_elems = IntImm(PrimType::UInt(64), 1);
      for (const PrimExpr& dim : shape) {
        expect_elems = expect_elems * prim::cast(dim, PrimType::UInt(64));
      }
      PrimExpr expect_total_bits = prim::cast(expect_bits, PrimType::UInt(64)) *
                                   prim::cast(expect_lanes, PrimType::UInt(64)) * expect_elems;

      PrimExpr actual_total_bits = prim::cast(v_type_bits, PrimType::UInt(64)) *
                                   prim::cast(v_type_lanes, PrimType::UInt(64));
      for (size_t k = 0; k < shape.size(); ++k) {
        PrimExpr raw_dim =
            prim::cast(LoadInt64ArrayElem(shape_ptr, static_cast<int>(k)), PrimType::UInt(64));
        PrimExpr dim_val = GuardedPrim(is_null, raw_dim, IntImm(PrimType::UInt(64), 0));
        actual_total_bits = actual_total_bits * dim_val;
      }
      BinderAddAssert(analyzer_.get(), actual_total_bits == expect_total_bits,
                      arg_name + " is a subtype, but total bits mismatch", &asserts_, is_null);
    } else {
      std::ostringstream dtype_msg;
      dtype_msg << "kernel " << kernel_nm << " input " << buf_nm << " dtype mismatch, expected "
                << dtype->dtype;
      asserts_.emplace_back(AssertStmt(
          is_null || dtype_cond, StringImm("RuntimeError"),
          ffi::Array<StringImm>({StringImm(dtype_msg.str())})));
    }

    // ── Section: shape ─────────────────────────────────────────
    if (data_is_subtype) {
      int pack_factor = 8 / logical_element_bits;
      for (size_t k = 0; k < shape.size(); ++k) {
        PrimType dim_ty = shape[k].ty();
        PrimExpr raw_shape_val =
            prim::cast(LoadInt64ArrayElem(shape_ptr, static_cast<int>(k)), dim_ty);
        PrimExpr runtime_shape_val = GuardedPrim(is_null, raw_shape_val, MakeZero(dim_ty));

        bool is_last_dim = (k + 1 == shape.size());
        PrimExpr logical_shape_val =
            is_last_dim ? (runtime_shape_val * MakeConst(dim_ty, pack_factor)) : runtime_shape_val;

        if (const VarObj* v = shape[k].as<VarObj>()) {
          auto it = def_map_->find(v);
          if (it == def_map_->end()) {
            BindNullable(shape[k], logical_shape_val, shape_element_name(k), true, is_null);
          } else {
            PrimExpr cond = (it->second.as_or_throw<PrimExpr>() == logical_shape_val);
            BinderAddAssert(analyzer_.get(), cond, shape_element_name(k), &asserts_, is_null);
          }
        } else {
          BindNullable(shape[k], logical_shape_val, shape_element_name(k), true, is_null);
        }
      }
    } else {
      for (size_t k = 0; k < shape.size(); ++k) {
        PrimType dim_ty = shape[k].ty();
        PrimExpr raw_shape_val =
            prim::cast(LoadInt64ArrayElem(shape_ptr, static_cast<int>(k)), dim_ty);
        PrimExpr shape_val = GuardedPrim(is_null, raw_shape_val, MakeZero(dim_ty));

        if (const VarObj* v = shape[k].as<VarObj>()) {
          auto it = def_map_->find(v);
          if (it == def_map_->end()) {
            auto sources_it = shape_var_sources.find(v);
            if (sources_it != shape_var_sources.end() && sources_it->second.size() > 1) {
              // Symbolic shape var shared across multiple nullable carriers:
              // require at least one non-NULL carrier if the var is used, and
              // cascade if_then_else across carriers.
              if (used_shape_vars.count(v)) {
                PrimExpr any_nonnull = IntImm::Bool(false);
                for (const auto& src : sources_it->second) {
                  if (src.is_used) {
                    any_nonnull = IntImm::Bool(true);
                    break;
                  }
                  Var src_is_null = is_null_map.at(src.arg_name);
                  any_nonnull = any_nonnull || prim::Not(src_is_null.as_or_throw<PrimExpr>());
                }
                std::ostringstream err_msg;
                err_msg << "Symbolic shape variable " << v->name
                        << " requires at least one non-null tensor among: ";
                for (size_t idx = 0; idx < sources_it->second.size(); ++idx) {
                  if (idx > 0) err_msg << ", ";
                  err_msg << sources_it->second[idx].arg_name;
                }
                init_nest_.emplace_back(AssertStmt(
                    any_nonnull, StringImm("RuntimeError"),
                    ffi::Array<StringImm>({StringImm(err_msg.str())})));
              }

              PrimExpr cascaded_value = MakeZero(dim_ty);
              bool is_first_source = true;
              for (auto rit = sources_it->second.rbegin(); rit != sources_it->second.rend();
                   ++rit) {
                const auto& src = *rit;
                Var src_shape_ptr = shape_ptr_map.at(src.arg_name);
                PrimExpr src_raw =
                    prim::cast(LoadInt64ArrayElem(src_shape_ptr, static_cast<int>(src.dim_idx)),
                               dim_ty);
                if (is_first_source) {
                  if (src.is_used) {
                    cascaded_value = src_raw;
                  } else {
                    Var src_is_null = is_null_map.at(src.arg_name);
                    cascaded_value =
                        tvm::if_then_else(prim::Not(src_is_null.as_or_throw<PrimExpr>()), src_raw,
                                          MakeZero(dim_ty));
                  }
                  is_first_source = false;
                } else {
                  if (src.is_used) {
                    cascaded_value = src_raw;
                  } else {
                    Var src_is_null = is_null_map.at(src.arg_name);
                    cascaded_value =
                        tvm::if_then_else(prim::Not(src_is_null.as_or_throw<PrimExpr>()), src_raw,
                                          cascaded_value);
                  }
                }
              }

              Var v_arg = ffi::GetRef<Var>(v);
              defs_.emplace_back(v_arg);
              def_map_->insert_or_assign(v, cascaded_value);
              init_nest_.emplace_back(tvm::Bind(v_arg, cascaded_value));
            } else {
              BindNullable(shape[k], shape_val, shape_element_name(k), true, is_null);
            }
          } else {
            PrimExpr cond = (it->second.as_or_throw<PrimExpr>() == shape_val);
            BinderAddAssert(analyzer_.get(), cond, shape_element_name(k), &asserts_, is_null);
          }
        } else {
          BindNullable(shape[k], shape_val, shape_element_name(k), true, is_null);
        }
      }
    }

    // ── Section: strides ───────────────────────────────────────
    if (data_is_subtype) {
      if (has_explicit_layout && !strides.empty()) {
        int pack_factor = 8 / logical_element_bits;
        Var strides_ptr =
            DLTensorGetFieldPtr(handle, tirx::kDLTensorStrides, arg_name + ".strides", is_null);
        PrimExpr v_strides_is_null = IsNullPtr(strides_ptr);

        for (int k = static_cast<int>(strides.size()) - 1; k >= 0; --k) {
          PrimType stride_ty = strides[k].ty();
          PrimExpr raw_stride = prim::cast(LoadInt64ArrayElem(strides_ptr, k), stride_ty);
          PrimExpr runtime_stride =
              tvm::if_then_else(is_null || v_strides_is_null, MakeZero(stride_ty), raw_stride);

          bool is_last_dim = (k == static_cast<int>(strides.size()) - 1);
          PrimExpr logical_stride_val =
              is_last_dim ? runtime_stride : (runtime_stride * MakeConst(stride_ty, pack_factor));
          RelaxedStrideCheck(k, strides[k], logical_stride_val, shape[k], is_null,
                             stride_element_name(static_cast<size_t>(k)));
        }
      }
    } else {
      Var strides_ptr =
          DLTensorGetFieldPtr(handle, tirx::kDLTensorStrides, arg_name + ".strides", is_null);
      PrimExpr v_strides_is_null = IsNullPtr(strides_ptr);

      if (!has_explicit_layout) {
        // Assert the tensor has compact (C-contiguous) strides when strides != NULL.
        PrimType stype = tensor_ty->DefaultIndexType();
        PrimExpr expect_stride = MakeOne(stype);
        PrimExpr zero_stride = MakeZero(stype);
        ffi::Array<PrimExpr> conds;
        for (size_t i = shape.size(); i != 0; --i) {
          size_t k = i - 1;
          PrimExpr svalue = prim::cast(LoadInt64ArrayElem(strides_ptr, static_cast<int>(k)), stype);
          if (prim::IsZero(analyzer_->Simplify(expect_stride))) {
            LOG(WARNING) << "TileLang: Detected zero-dimension in compact tensor strides "
                            "calculation. Relaxing check for "
                         << stride_handle_name();
          }
          PrimExpr dim_one = MakeOne(shape[k].ty());
          conds.push_back(shape[k] == dim_one || expect_stride == svalue ||
                          expect_stride == zero_stride);
          expect_stride = expect_stride * prim::cast(shape[k], stype);
        }
        if (!conds.empty()) {
          std::ostringstream stride_err_msg;
          stride_err_msg << stride_handle_name()
                         << ": expected to be compact array, but got non-compact strides";
          PrimExpr all_ok = prim::foldl(
              [](PrimExpr a, PrimExpr b, Location loc) { return tvm::logical_and(a, b, loc); },
              IntImm::Bool(true), conds);
          asserts_.emplace_back(AssertStmt(
              is_null || v_strides_is_null || all_ok, StringImm("RuntimeError"),
              ffi::Array<StringImm>({StringImm(stride_err_msg.str())})));
        }
      } else {
        PrimExpr stride_from_shape = MakeOne(tensor_ty->DefaultIndexType());
        for (int k = static_cast<int>(strides.size()) - 1; k >= 0; --k) {
          PrimType stride_ty = strides[k].ty();
          PrimExpr explicit_stride = prim::cast(LoadInt64ArrayElem(strides_ptr, k), stride_ty);
          PrimExpr fallback_stride = prim::cast(stride_from_shape, stride_ty);
          PrimExpr stride_val =
              tvm::if_then_else(is_null || v_strides_is_null, fallback_stride, explicit_stride);
          RelaxedStrideCheck(k, strides[k], stride_val, shape[k], is_null,
                             stride_element_name(static_cast<size_t>(k)));
          PrimExpr dim_val = GuardedPrim(
              is_null,
              prim::cast(LoadInt64ArrayElem(shape_ptr, k), tensor_ty->DefaultIndexType()),
              MakeOne(tensor_ty->DefaultIndexType()));
          stride_from_shape = stride_from_shape * dim_val;
        }
      }
    }

    // ── Section: byte_offset ───────────────────────────────────
    int64_t data_bytes = static_cast<int64_t>(dtype.StorageBytes());
    PrimExpr actual_byte_offset = GuardedPrim(
        is_null, DLTensorGetPrim(PrimType::UInt(64), handle, tirx::kDLTensorByteOffset),
        IntImm(PrimType::UInt(64), 0));
    if (const auto* const_offset = elem_offset.as<IntImmObj>()) {
      PrimExpr expect_byte_offset =
          IntImm(PrimType::UInt(64), const_offset->value * ffi::BigInt(data_bytes));
      BinderAddAssert(analyzer_.get(), expect_byte_offset == actual_byte_offset,
                      arg_name + ".byte_offset", &asserts_, is_null);
    } else {
      PrimExpr expect_elem_off = prim::cast(
          truncdiv(actual_byte_offset, IntImm(PrimType::UInt(64), data_bytes)), elem_offset.ty());
      BindNullable(elem_offset, expect_elem_off, arg_name + ".elem_offset", true, is_null);
    }

    // ── Section: device ────────────────────────────────────────
    PrimExpr actual_dev_type = GuardedPrim(
        is_null, DLTensorGetPrim(PrimType::Int(32), handle, tirx::kDLTensorDeviceType),
        IntImm::Int32(0));
    PrimExpr actual_dev_id = GuardedPrim(
        is_null, DLTensorGetPrim(PrimType::Int(32), handle, tirx::kDLTensorDeviceId),
        IntImm::Int32(0));

    bool host_mapped = is_host_mapped(handle, tensor);
    if (!host_mapped) {
      BindNullable(device_id, actual_dev_id, arg_name + ".device_id", true, is_null);
    }
    {
      PrimExpr expected_dev_type =
          host_mapped ? PrimExpr(IntImm::Int32(static_cast<int>(kDLCPU))) : device_type;
      PrimExpr ok = (expected_dev_type == actual_dev_type);
      std::ostringstream device_msg;
      device_msg << "kernel " << kernel_nm << " input " << buf_nm << " device_type mismatch";
      if (auto const_dt = AsConstInt(expected_dev_type)) {
        device_msg << ", expected " << runtime::DLDeviceType2Str(static_cast<int>(*const_dt));
      }
      asserts_.emplace_back(AssertStmt(
          is_null || ok, StringImm("RuntimeError"),
          ffi::Array<StringImm>({StringImm(device_msg.str())})));
    }

    // ── Section: data pointer & decl_tensor ────────────────────
    {
      Expr raw_data = GuardedExpr(
          is_null,
          Call(PtrType::VoidPtrType(), tirx::abi_field_get_op(),
               {handle, IntImm::Int32(0), IntImm::Int32(tirx::kDLTensorData)}),
          tirx::ConstHandle(0));
      if (host_mapped) {
        auto dev_type_opt = AsConstInt(device_type);
        ICHECK(dev_type_opt.has_value() &&
               (*dev_type_opt == kDLCUDA || *dev_type_opt == kDLExtDev))
            << "Host-mapped tensors require a CUDA or Ascend device";
        const char* host_mapped_pointer_func =
            (*dev_type_opt == kDLCUDA) ? "tl.cuda.get_host_mapped_pointer"
                                       : "tl.ascend.get_host_mapped_pointer";
        Var raw_data_var(std::string(tensor->name) + ".raw_data", PtrType::VoidPtrType());
        init_nest_.emplace_back(tvm::Bind(raw_data_var, raw_data));
        Var mapped_data_var(std::string(tensor->name) + ".host_mapped_data",
                            PtrType::VoidPtrType());
        init_nest_.emplace_back(
            tvm::Bind(mapped_data_var,
                      Call(PtrType::VoidPtrType(), tirx::call_packed_op(),
                           {StringImm(host_mapped_pointer_func), raw_data_var})));
        raw_data = mapped_data_var;
      }

      PtrType data_ptr_ty = tensor_ty->DataPtrType();
      Expr typed_data = tirx::reinterpret(data_ptr_ty, raw_data);
      Var data_var(std::string(tensor->name) + ".data", data_ptr_ty);
      BindNullable(data_var, typed_data, arg_name + ".data", true, is_null);

      // Check if data pointer is NULL (skipped for size-0 tensors or NULL handles).
      PrimType index_ty = tensor_ty->DefaultIndexType();
      PrimExpr alloc_size = MakeOne(index_ty);
      for (const PrimExpr& dim : shape) {
        alloc_size = alloc_size * prim::cast(dim, index_ty);
      }
      std::ostringstream data_msg;
      data_msg << "kernel " << kernel_nm << " input " << buf_nm << " data pointer is NULL";
      PrimExpr data_ptr_ok =
          is_null || (alloc_size == MakeZero(index_ty)) || prim::Not(IsNullPtr(data_var));
      asserts_.emplace_back(AssertStmt(
          data_ptr_ok, StringImm("RuntimeError"),
          ffi::Array<StringImm>({StringImm(data_msg.str())})));

      // Declare the TensorVar backed by the bound typed pointer and annotate alignment.
      decl_tensors_.emplace_back(tvm::Bind(
          tensor, Call(tensor_ty, tirx::decl_tensor_op(), {data_var}, {}, {tensor_ty})));
      if (tensor_ty->data_alignment > 1) {
        Stmt align_stmt =
            Evaluate(Call(PrimType::Void(), tirx::assume_aligned_op(),
                          {tensor, IntImm::Int32(tensor_ty->data_alignment)}));
        PrimExpr aligned_cond =
            analyzer_->Simplify(prim::Not(is_null) && (alloc_size != MakeZero(index_ty)));
        if (prim::IsOne(aligned_cond)) {
          decl_tensors_.emplace_back(std::move(align_stmt));
        } else if (!prim::IsZero(aligned_cond)) {
          decl_tensors_.emplace_back(If(aligned_cond, SeqStmt({std::move(align_stmt)})));
        }
      }
    }
  }
}

}  // namespace tl
}  // namespace tvm
