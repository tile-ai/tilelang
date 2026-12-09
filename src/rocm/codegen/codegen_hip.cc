/*!
 * \file rocm/codegen/codegen_hip.cc
 * \brief HIP/ROCm code generator for TileLang on external apache/tvm-tirx.
 */

#include "codegen_hip.h"

#include <tvm/ffi/cast.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/expr_functor.h>
#include <tvm/ir/function.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/prim/vector_expr.h>
#include <tvm/runtime/logging.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/sym/analyzer.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/index_map.h>
#include <tvm/tirx/op/abi.h>
#include <tvm/tirx/op/attr.h>
#include <tvm/tirx/op/gpu.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/type.h>

#include <cmath>
#include <cstdint>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "backend/common/target_utils.h"
#include "op/builtin.h"
#include "op/operator.h"
#include "op/utils.h"
#include "rocm/op/builtin.h"
#include "rocm/target_utils.h"
#include "support/check.h"
#include "support/tirx_compat.h"

namespace tvm {
namespace codegen {

using namespace ffi;

namespace {

inline bool IsFloat(const PrimType &t) {
  return t.MatchesCode(DLDataTypeCode::kDLFloat);
}
inline bool IsFloat16(const PrimType &t) {
  return t.MatchesElementType(DLDataTypeCode::kDLFloat, 16);
}
inline bool IsBFloat16(const PrimType &t) {
  return t.MatchesElementType(DLDataTypeCode::kDLBfloat, 16);
}
inline bool IsFloat8E4M3(const PrimType &t) {
  return t.MatchesCode(DLDataTypeCode::kDLFloat8_e4m3);
}
inline bool IsFloat8E4M3FN(const PrimType &t) {
  return t.MatchesCode(DLDataTypeCode::kDLFloat8_e4m3fn);
}
inline bool IsFloat8E4M3FNUZ(const PrimType &t) {
  return t.MatchesCode(DLDataTypeCode::kDLFloat8_e4m3fnuz);
}
inline bool IsFloat8E4M3B11FNUZ(const PrimType &t) {
  return t.MatchesCode(DLDataTypeCode::kDLFloat8_e4m3b11fnuz);
}
inline bool IsFloat8E5M2(const PrimType &t) {
  return t.MatchesCode(DLDataTypeCode::kDLFloat8_e5m2);
}
inline bool IsFloat8E5M2FNUZ(const PrimType &t) {
  return t.MatchesCode(DLDataTypeCode::kDLFloat8_e5m2fnuz);
}
inline bool IsFloat8E8M0FNU(const PrimType &t) {
  return t.MatchesCode(DLDataTypeCode::kDLFloat8_e8m0fnu);
}
inline bool IsFloat8(const PrimType &t) {
  return t.MatchesCode(
      DLDataTypeCode::kDLFloat8_e3m4, DLDataTypeCode::kDLFloat8_e4m3,
      DLDataTypeCode::kDLFloat8_e4m3b11fnuz, DLDataTypeCode::kDLFloat8_e4m3fn,
      DLDataTypeCode::kDLFloat8_e4m3fnuz, DLDataTypeCode::kDLFloat8_e5m2,
      DLDataTypeCode::kDLFloat8_e5m2fnuz, DLDataTypeCode::kDLFloat8_e8m0fnu);
}
inline bool IsFloat4E2M1FN(const PrimType &t) {
  return t.MatchesCode(DLDataTypeCode::kDLFloat4_e2m1fn);
}
inline bool IsInt(const PrimType &t) { return tl::IsIntType(t); }
inline bool IsUInt(const PrimType &t) { return tl::IsUIntType(t); }
inline bool IsBool(const PrimType &t) { return tl::IsBoolType(t); }
inline bool IsVectorBool(const PrimType &t) {
  return tl::IsBoolType(t) && !t.IsScalar();
}
inline bool IsHandle(const PrimType &t) {
  return t.MatchesCode(DLDataTypeCode::kDLOpaqueHandle) && !t.IsVoid();
}

inline int64_t GetIntImmArg(const Expr &e) {
  return tl::IntImmVal(e.as_or_throw<IntImm>());
}
inline std::string GetStringImmArg(const Expr &e) {
  return static_cast<std::string>(e.as_or_throw<StringImm>()->value);
}

inline std::optional<int64_t> TryExtractIntAny(const ffi::Any &val) {
  if (const auto *imm = val.as<IntImmObj>()) {
    return tl::IntImmVal(imm);
  }
  if (auto v = val.try_cast<int64_t>()) {
    return *v;
  }
  if (auto b = val.try_cast<bool>()) {
    return *b ? 1 : 0;
  }
  return std::nullopt;
}

inline std::string GetTensorScopeName(
    const VarObj *var,
    const std::unordered_map<const VarObj *, runtime::MemoryScope>
        &alloc_storage_scope) {
  if (auto it = alloc_storage_scope.find(var);
      it != alloc_storage_scope.end()) {
    return std::string(it->second.name());
  }
  if (const auto *tensor_ty = var->ty.as<tirx::TensorTypeObj>()) {
    return std::string(tensor_ty->scope.name());
  }
  if (const auto *ptr_ty = var->ty.as<PtrTypeObj>()) {
    return std::string(ptr_ty->scope.name());
  }
  return "global";
}

bool IsValidCPAsyncTransferBytes(int64_t bytes) {
  return bytes == 4 || bytes == 8 || bytes == 16;
}

std::optional<PrimType> GetAccessPtrElementType(const Expr &expr) {
  const auto *ptr_call = expr.as<CallObj>();
  if (ptr_call == nullptr) {
    return std::nullopt;
  }
  if (ptr_call->op.same_as(tirx::address_of_op())) {
    const auto *buffer_load = ptr_call->args[0].as<TensorLoadObj>();
    ICHECK(buffer_load) << "address_of arg must be TensorLoad";
    return buffer_load->source.as_or_throw<TensorVar>().dtype();
  }
  if (ptr_call->op.same_as(tl::tvm_access_ptr())) {
    ICHECK(!ptr_call->args.empty());
    return ptr_call->args[0].as_or_throw<PrimExpr>().ty();
  }
  if (ptr_call->op.same_as(tl::access_ptr())) {
    ICHECK_EQ(ptr_call->args.size(), 3U)
        << "tl.access_ptr expects 3 args: (TensorLoad, extent, rw_mask)";
    const auto *buffer_load = ptr_call->args[0].as<TensorLoadObj>();
    ICHECK(buffer_load) << "tl.access_ptr arg0 must be TensorLoad";
    return buffer_load->source.as_or_throw<TensorVar>().dtype();
  }
  return std::nullopt;
}

// Convert an element-wise vector expression into the scalar expression for a
// single lane. In particular, this keeps TensorLoad nodes inside a scalar
// Select instead of materializing both vector-valued branches before the
// ternary is emitted. Unlike CUDA's Select visitor, which materializes the
// condition and both branches as SSA temporaries before extracting lanes, HIP
// intentionally preserves lazy branch evaluation here.
class VectorLaneScalarizer : public tvm::ExprMutator {
public:
  explicit VectorLaneScalarizer(int lane) : lane_(lane) {}

  using tvm::ExprMutator::Mutate;
  using tvm::ExprMutator::Mutate_;

  PrimExpr Scalarize(const PrimExpr &expr) {
    return Mutate(expr, InplaceMode::kDisallow).ValueOrUnchanged(expr);
  }

  UnchangedOr<ffi::Any> Mutate(ffi::AnyView value,
                               InplaceMode inplace_mode) final {
    auto res = tvm::ExprMutator::Mutate(value, inplace_mode);
    if (auto opt_expr = value.as<PrimExpr>()) {
      if (res.IsUnchanged()) {
        if (opt_expr.value().ty().IsFixedLengthVector()) {
          return prim::Shuffle::ExtractElement(opt_expr.value(), lane_);
        }
        return res;
      }
      PrimExpr result = std::move(res).ValueUnchecked().cast<PrimExpr>();
      if (result.ty().IsFixedLengthVector()) {
        return prim::Shuffle::ExtractElement(result, lane_);
      }
      return result;
    }
    return res;
  }

  UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                InplaceMode inplace_mode) final {
    Array<PrimExpr> indices;
    indices.reserve(op->indices.size());
    bool changed = false;
    for (const PrimExpr &idx : op->indices) {
      auto u = Mutate(idx, inplace_mode);
      if (!u.IsUnchanged()) {
        changed = true;
      }
      indices.push_back(std::move(u).ValueOrUnchanged(idx));
    }
    if (!changed) {
      return ffi::Unchanged();
    }
    return TensorLoad(op->source, std::move(indices), op->loc);
  }

#define DEFINE_VECTOR_SCALARIZER_BINOP(NodeObj, Builder)                       \
  UnchangedOr<PrimExpr> Mutate_(const prim::NodeObj *op,                       \
                                InplaceMode inplace_mode) final {              \
    auto a_u = Mutate(op->a, inplace_mode);                                    \
    auto b_u = Mutate(op->b, inplace_mode);                                    \
    if (a_u.IsUnchanged() && b_u.IsUnchanged()) {                              \
      return ffi::Unchanged();                                                 \
    }                                                                          \
    PrimExpr a = std::move(a_u).ValueOrUnchanged(op->a);                       \
    PrimExpr b = std::move(b_u).ValueOrUnchanged(op->b);                       \
    return prim::Builder(std::move(a), std::move(b), op->loc);                 \
  }

  DEFINE_VECTOR_SCALARIZER_BINOP(AddObj, Add)
  DEFINE_VECTOR_SCALARIZER_BINOP(SubObj, Sub)
  DEFINE_VECTOR_SCALARIZER_BINOP(MulObj, Mul)
  DEFINE_VECTOR_SCALARIZER_BINOP(DivObj, Div)
  DEFINE_VECTOR_SCALARIZER_BINOP(ModObj, Mod)
  DEFINE_VECTOR_SCALARIZER_BINOP(FloorDivObj, FloorDiv)
  DEFINE_VECTOR_SCALARIZER_BINOP(FloorModObj, FloorMod)
  DEFINE_VECTOR_SCALARIZER_BINOP(MinObj, Min)
  DEFINE_VECTOR_SCALARIZER_BINOP(MaxObj, Max)
  DEFINE_VECTOR_SCALARIZER_BINOP(EQObj, EQ)
  DEFINE_VECTOR_SCALARIZER_BINOP(NEObj, NE)
  DEFINE_VECTOR_SCALARIZER_BINOP(LTObj, LT)
  DEFINE_VECTOR_SCALARIZER_BINOP(LEObj, LE)
  DEFINE_VECTOR_SCALARIZER_BINOP(GTObj, GT)
  DEFINE_VECTOR_SCALARIZER_BINOP(GEObj, GE)
  DEFINE_VECTOR_SCALARIZER_BINOP(AndObj, And)
  DEFINE_VECTOR_SCALARIZER_BINOP(OrObj, Or)
  DEFINE_VECTOR_SCALARIZER_BINOP(BitwiseAndObj, BitwiseAnd)
  DEFINE_VECTOR_SCALARIZER_BINOP(BitwiseOrObj, BitwiseOr)
  DEFINE_VECTOR_SCALARIZER_BINOP(BitwiseXorObj, BitwiseXor)
  DEFINE_VECTOR_SCALARIZER_BINOP(LShiftObj, LShift)
  DEFINE_VECTOR_SCALARIZER_BINOP(RShiftObj, RShift)
#undef DEFINE_VECTOR_SCALARIZER_BINOP

  UnchangedOr<PrimExpr> Mutate_(const prim::NotObj *op,
                                InplaceMode inplace_mode) final {
    auto a_u = Mutate(op->a, inplace_mode);
    if (a_u.IsUnchanged()) {
      return ffi::Unchanged();
    }
    return prim::Not(std::move(a_u).ValueOrUnchanged(op->a), op->loc);
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::BitwiseNotObj *op,
                                InplaceMode inplace_mode) final {
    auto a_u = Mutate(op->a, inplace_mode);
    if (a_u.IsUnchanged()) {
      return ffi::Unchanged();
    }
    return prim::BitwiseNot(std::move(a_u).ValueOrUnchanged(op->a), op->loc);
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::RampObj *op,
                                InplaceMode inplace_mode) final {
    PrimExpr base =
        Mutate(op->base, inplace_mode).ValueOrUnchanged(op->base);
    PrimExpr stride =
        Mutate(op->stride, inplace_mode).ValueOrUnchanged(op->stride);
    return base + stride * IntImm(stride.ty(), lane_);
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::BroadcastObj *op,
                                InplaceMode inplace_mode) final {
    return Mutate(op->value, inplace_mode).ValueOrUnchanged(op->value);
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::LetObj *op,
                                InplaceMode inplace_mode) final {
    // Inlining before lane extraction preserves bodies that select a
    // different lane of a bound vector through a Shuffle. It also prevents
    // scalar bindings from being emitted as statements before the enclosing
    // Select, where they would evaluate inactive branch loads eagerly.
    PrimExpr inlined = tl::SubstituteMap(op->body, {{op->var, op->value}});
    return Mutate(inlined, inplace_mode).ValueOrUnchanged(inlined);
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::SelectObj *op,
                                InplaceMode inplace_mode) final {
    PrimExpr cond =
        Mutate(op->condition, inplace_mode).ValueOrUnchanged(op->condition);
    PrimExpr t_val =
        Mutate(op->true_value, inplace_mode).ValueOrUnchanged(op->true_value);
    PrimExpr f_val =
        Mutate(op->false_value, inplace_mode).ValueOrUnchanged(op->false_value);
    return prim::Select(std::move(cond), std::move(t_val), std::move(f_val),
                        op->loc);
  }

  UnchangedOr<Expr> Mutate_(const CallObj *op, InplaceMode inplace_mode) final {
    if (auto op_prim = op->ty.as<PrimType>();
        op_prim.has_value() && op_prim->IsFixedLengthVector()) {
      PrimType op_ty = op_prim.value();
      if (op->op.same_as(tirx::reinterpret_op())) {
        ICHECK_EQ(op->args.size(), 1U);
        PrimExpr arg0 = op->args[0].as_or_throw<PrimExpr>();
        PrimType source_dtype = arg0.ty();
        if (source_dtype.lanes() == op_ty.lanes() &&
            source_dtype.bits() == op_ty.bits()) {
          PrimExpr scalar_arg =
              Mutate(arg0, inplace_mode).ValueOrUnchanged(arg0);
          return Call(tl::ElementOf(op_ty), op->op, {scalar_arg}, op->attrs,
                      op->ty_args, op->loc);
        }
        ICHECK_EQ(source_dtype.lanes() * source_dtype.bits(),
                  op_ty.lanes() * op_ty.bits())
            << "reinterpret expects source and target to have the same number "
               "of bits";
        PrimType result_element_dtype = tl::ElementOf(op_ty);
        PrimType source_bits_dtype = PrimType::UInt(source_dtype.bits());
        PrimType result_bits_dtype = PrimType::UInt(op_ty.bits());
        auto as_unsigned_bits = [](PrimExpr value,
                                   PrimType unsigned_dtype) -> PrimExpr {
          if (value.ty() == unsigned_dtype) {
            return value;
          }
          return Call(unsigned_dtype, tirx::reinterpret_op(), {value})
              .as_or_throw<PrimExpr>();
        };
        auto from_unsigned_bits = [](PrimExpr value,
                                     PrimType result_dtype) -> PrimExpr {
          if (value.ty() == result_dtype) {
            return value;
          }
          return Call(result_dtype, tirx::reinterpret_op(), {value})
              .as_or_throw<PrimExpr>();
        };

        if (source_dtype.bits() < op_ty.bits()) {
          ICHECK_EQ(op_ty.bits() % source_dtype.bits(), 0);
          int source_lanes_per_result = op_ty.bits() / source_dtype.bits();
          PrimExpr packed = tl::MakeZero(result_bits_dtype);
          for (int i = 0; i < source_lanes_per_result; ++i) {
            int source_lane = lane_ * source_lanes_per_result + i;
            auto scalarizer = ffi::make_object<VectorLaneScalarizer>(source_lane);
            PrimExpr source_value = scalarizer->Scalarize(arg0);
            PrimExpr source_bits =
                as_unsigned_bits(source_value, source_bits_dtype);
            PrimExpr widened = prim::Cast(result_bits_dtype, source_bits);
            packed = prim::BitwiseOr(
                packed, prim::LShift(widened,
                                     IntImm(result_bits_dtype,
                                            i * source_dtype.bits())));
          }
          return from_unsigned_bits(packed, result_element_dtype);
        }

        ICHECK_EQ(source_dtype.bits() % op_ty.bits(), 0);
        int result_lanes_per_source = source_dtype.bits() / op_ty.bits();
        int source_lane = lane_ / result_lanes_per_source;
        int bit_offset =
            (lane_ % result_lanes_per_source) * result_element_dtype.bits();
        auto scalarizer = ffi::make_object<VectorLaneScalarizer>(source_lane);
        PrimExpr source_value = scalarizer->Scalarize(arg0);
        PrimExpr source_bits =
            as_unsigned_bits(source_value, source_bits_dtype);
        PrimExpr shifted =
            prim::RShift(source_bits, IntImm(source_bits_dtype, bit_offset));
        PrimExpr narrowed = prim::Cast(result_bits_dtype, shifted);
        return from_unsigned_bits(narrowed, result_element_dtype);
      }
      const bool is_supported_vec_call =
          op->op.same_as(tirx::call_pure_extern_op()) ||
          op->op.same_as(tirx::call_extern_op()) ||
          op->op.same_as(tl::add2()) || op->op.same_as(tl::sub2()) ||
          op->op.same_as(tl::mul2()) || op->op.same_as(tl::fma2()) ||
          op->op.same_as(tl::max2()) || op->op.same_as(tl::min2()) ||
          op->op.same_as(tl::abs2());
      if (!is_supported_vec_call) {
        // Leave unhandled vector Calls unchanged so Mutate(AnyView) wraps them
        // in Shuffle::ExtractElement without mutating their arguments into
        // scalars under a vector return type.
        return ffi::Unchanged();
      }
      Array<Expr> call_args;
      call_args.reserve(op->args.size());
      for (const Expr &raw_arg : op->args) {
        call_args.push_back(
            Mutate(raw_arg, inplace_mode).ValueOrUnchanged(raw_arg));
      }
      if (op->op.same_as(tirx::call_pure_extern_op()) ||
          op->op.same_as(tirx::call_extern_op())) {
        return Call(tl::ElementOf(op_ty), op->op, std::move(call_args),
                    op->attrs, op->ty_args, op->loc);
      }
      auto arg_prim = [&](size_t i) -> PrimExpr {
        return call_args[i].as_or_throw<PrimExpr>();
      };
      if (op->op.same_as(tl::add2())) {
        return arg_prim(0) + arg_prim(1);
      }
      if (op->op.same_as(tl::sub2())) {
        return arg_prim(0) - arg_prim(1);
      }
      if (op->op.same_as(tl::mul2())) {
        return arg_prim(0) * arg_prim(1);
      }
      if (op->op.same_as(tl::fma2())) {
        return arg_prim(0) * arg_prim(1) + arg_prim(2);
      }
      if (op->op.same_as(tl::max2())) {
        return prim::Select(arg_prim(0) > arg_prim(1), arg_prim(0),
                            arg_prim(1));
      }
      if (op->op.same_as(tl::min2())) {
        return prim::Select(arg_prim(0) < arg_prim(1), arg_prim(0),
                            arg_prim(1));
      }
      if (op->op.same_as(tl::abs2())) {
        PrimExpr a0 = arg_prim(0);
        if (IsBFloat16(a0.ty())) {
          return Call(a0.ty(), tirx::call_pure_extern_op(),
                      {StringImm("__habs"), a0});
        }
        PrimExpr zero = tl::MakeZero(a0.ty());
        return prim::Select(a0 >= zero, a0, -a0);
      }
    }
    return tvm::ExprMutator::Mutate_(op, inplace_mode);
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::ShuffleObj *op,
                                InplaceMode inplace_mode) final {
    PrimType op_ty = op->ty.as_or_throw<PrimType>();
    int output_lane = op_ty.IsScalar() ? 0 : lane_;
    ICHECK_LT(static_cast<size_t>(output_lane), op->indices.size());
    auto index = tl::AsConstInt(op->indices[output_lane]);
    ICHECK(index.has_value())
        << "Vector select scalarization requires constant Shuffle indices: "
        << GetRef<prim::Shuffle>(op);
    int64_t source_lane = *index;
    for (const PrimExpr &vector : op->vectors) {
      PrimType vty = vector.ty();
      ICHECK(!vty.IsScalableVector());
      int lanes = vty.lanes();
      if (source_lane < lanes) {
        if (vty.IsScalar()) {
          ICHECK_EQ(source_lane, 0);
          return Mutate(vector, inplace_mode).ValueOrUnchanged(vector);
        }
        auto scalarizer =
            ffi::make_object<VectorLaneScalarizer>(static_cast<int>(source_lane));
        return scalarizer->Scalarize(vector);
      }
      source_lane -= lanes;
    }
    ICHECK(false) << "Shuffle index out of range: "
                  << GetRef<prim::Shuffle>(op);
    return PrimExpr(UnsafeInit{});
  }

  UnchangedOr<PrimExpr> Mutate_(const prim::CastObj *op,
                                InplaceMode inplace_mode) final {
    PrimExpr value =
        Mutate(op->value, inplace_mode).ValueOrUnchanged(op->value);
    PrimType op_ty = op->ty.as_or_throw<PrimType>();
    PrimType dtype = op_ty.IsFixedLengthVector() ? tl::ElementOf(op_ty) : op_ty;
    return value.ty() == dtype ? value : prim::Cast(dtype, value);
  }

private:
  int lane_;
};

int GetTileLangCPAsyncTransferBytes(const CallObj *op) {
  ICHECK(op->args.size() == 3 || op->args.size() == 4)
      << "tl::ptx_cp_async expects 3 or 4 arguments (dst_access_ptr, "
         "src_access_ptr, num_elems, [predicate])";
  const auto *num_elems_imm = op->args[2].as<IntImmObj>();
  ICHECK(num_elems_imm) << "tl::ptx_cp_async num_elems must be IntImm, but got "
                        << op->args[2];
  int64_t num_elems = tl::IntImmVal(num_elems_imm);
  ICHECK_GT(num_elems, 0);

  auto dst_elem_type = GetAccessPtrElementType(op->args[0]);
  auto src_elem_type = GetAccessPtrElementType(op->args[1]);
  ICHECK(dst_elem_type.has_value() && src_elem_type.has_value())
      << "tl::ptx_cp_async expects address_of, tl.access_ptr, or "
         "tvm_access_ptr operands";

  int64_t dst_total_bits =
      num_elems * dst_elem_type.value().bits() * dst_elem_type.value().lanes();
  int64_t src_total_bits =
      num_elems * src_elem_type.value().bits() * src_elem_type.value().lanes();
  ICHECK_EQ(dst_total_bits, src_total_bits)
      << "tl::ptx_cp_async requires src/dst transfer widths to match, but got "
      << dst_total_bits << " vs " << src_total_bits << " bits";
  ICHECK_EQ(dst_total_bits % 8, 0)
      << "tl::ptx_cp_async requires byte-aligned transfers, but got "
      << dst_total_bits << " bits";

  int64_t total_bytes = dst_total_bits / 8;
  ICHECK(IsValidCPAsyncTransferBytes(total_bytes))
      << "tl::ptx_cp_async requires a final PTX byte width in {4, 8, 16}, but "
         "got "
      << total_bytes;
  return static_cast<int>(total_bytes);
}

} // namespace

static std::string GetFP8Type(const PrimType &type) {
  std::stringstream stream;
  int32_t lanes = type.lanes();
  std::string vec;
  if (type.IsScalar()) {
    vec = "";
  } else if (lanes == 2) {
    vec = "_2";
  } else if (lanes == 4) {
    vec = "_4";
  } else if (lanes == 8) {
    vec = "_8";
  } else if (lanes == 16) {
    vec = "_16";
  } else {
    LOG(FATAL) << "Only support scalar and vector types of width (2, 4, 8, 16) "
                  "for FP8";
  }
  if (IsFloat8E4M3FN(type) || IsFloat8E4M3FNUZ(type) || IsFloat8E4M3(type) ||
      IsFloat8E4M3B11FNUZ(type)) {
    stream << "fp8_e4" << vec << "_t";
  } else if (IsFloat8E5M2(type) || IsFloat8E5M2FNUZ(type)) {
    stream << "fp8_e5" << vec << "_t";
  } else if (IsFloat8E8M0FNU(type)) {
    stream << "fp8_e8" << vec << "_t";
  } else {
    LOG(FATAL) << "Unsupported FP8 type in HIP codegen: " << type;
  }
  return stream.str();
}

// Returns the HIP C type string for a float4_e2m1fn PrimType.
// Only used on gfx950; caller sets enable_fp4_ before invoking.
static std::string GetFP4Type(const PrimType &type) {
  std::stringstream stream;
  int32_t lanes = type.lanes();
  if (type.IsScalar()) {
    stream << "fp4_e2_t";
  } else if (lanes == 2) {
    stream << "fp4_e2_2_t";
  } else if (lanes == 4) {
    stream << "fp4_e2_4_t";
  } else if (lanes == 8) {
    stream << "fp4_e2_8_t";
  } else if (lanes == 16) {
    stream << "fp4_e2_16_t";
  } else if (lanes == 32) {
    stream << "fp4_e2_32_t";
  } else {
    LOG(FATAL) << "Only support scalar and vector types of width (2,4,8,16,32) "
                  "for FP4 on HIP";
  }
  return stream.str();
}

/*!
 * \brief Replace patterns with replacement strings.
 */
class Replacer {
public:
  void register_rule(const std::string &pattern,
                     const std::string &replacement) {
    _rules.emplace_back(pattern, replacement);
  }
  std::string rewrite(std::string str) {
    for (auto &&rule : _rules) {
      auto [pattern, replacement] = rule;
      size_t len = pattern.size();
      size_t new_len = replacement.size();
      size_t pos = str.find(pattern);
      while (pos != std::string::npos) {
        str = str.replace(pos, len, replacement);
        pos = str.find(pattern, pos + new_len);
      }
    }
    return str;
  }
  void empty_rules() { _rules.clear(); }

private:
  std::vector<std::pair<std::string, std::string>> _rules;
};

CodeGenTileLangHIP::CodeGenTileLangHIP() { restrict_keyword_ = "__restrict__"; }

void CodeGenTileLangHIP::ReserveKeywordsAsUnique_() {
  CodeGenC::ReserveKeywordsAsUnique();
  name_supply_->ReserveName("max");
  name_supply_->ReserveName("min");
  name_supply_->ReserveName("isfinite");
  name_supply_->ReserveName("isinf");
  name_supply_->ReserveName("isnan");
}

void CodeGenTileLangHIP::InitFuncState(const tirx::Function &f) {
  CodeGenTileLangCBase::InitFuncState(f);
  fp4_packed_buffers_.clear();
  dtype_tags_ = {};
  local_var_init_map_ = {};
  current_target_ = f->GetAttr(tvm::attr::kTarget);
  if (!current_target_.has_value()) {
    current_target_ = default_target_;
  }
  if (auto opt = f->GetAttr<ffi::Map<Var, ffi::String>>(tl::kDtypeTagsAttr)) {
    dtype_tags_ = opt.value();
  }
  if (auto opt =
          f->GetAttr<ffi::Map<Var, PrimExpr>>(tl::attr::kLocalVarInit)) {
    local_var_init_map_ = opt.value();
  }
}

void CodeGenTileLangHIP::PrintFuncPrefix(std::ostream &os) {
  os << "extern \"C\" __global__ ";
}

class LaunchConfigExtractor : public tirx::StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  ffi::Optional<VisitInterrupt> Visit(ffi::AnyView value) final {
    if (value.as<ExprObj>())
      return std::nullopt;
    return StmtExprVisitor::Visit(value);
  }

  ffi::Optional<VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    if (op->op.same_as(tirx::launch_thread_op()) && op->args.size() >= 2U) {
      std::string tag = GetStringImmArg(op->args[0]);
      PrimExpr extent = op->args[1].as_or_throw<PrimExpr>();
      std::string var_name;
      if (!op->body_params.empty()) {
        var_name = static_cast<std::string>(op->body_params[0]->name);
      }
      if (var_name == "threadIdx.x" || tag == "threadIdx.x") {
        threadIdx_x_ext = extent;
      } else if (var_name == "threadIdx.y" || tag == "threadIdx.y") {
        threadIdx_y_ext = extent;
      } else if (var_name == "threadIdx.z" || tag == "threadIdx.z") {
        threadIdx_z_ext = extent;
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  PrimExpr threadIdx_x_ext = IntImm::Int32(1);
  PrimExpr threadIdx_y_ext = IntImm::Int32(1);
  PrimExpr threadIdx_z_ext = IntImm::Int32(1);
};

void CodeGenTileLangHIP::PrintExtraAttrs(const tirx::Function &f,
                                         std::ostream &os) {
  auto extractor = ffi::make_object<LaunchConfigExtractor>();
  extractor->Visit(f->body);
  sym::Analyzer analyzer;
  PrimExpr threadIdx_ext = analyzer->Simplify(extractor->threadIdx_x_ext *
                                              extractor->threadIdx_y_ext *
                                              extractor->threadIdx_z_ext);
  if (const IntImmObj *const threadIdx_ext_int =
          threadIdx_ext.as<IntImmObj>()) {
    int64_t ext_val = tl::IntImmVal(threadIdx_ext_int);
    if (ext_val == 1) {
      // unable to extract the number of threads per block, hence directly
      // return
      return;
    }
    // AMD wavefront size is 64. Sub-wavefront thread counts (e.g. 32)
    // with __launch_bounds__ can cause the compiler to miscompile 64-bit
    // shuffle operations when combined with #pragma unroll. Only emit
    // launch_bounds when we have at least a full wavefront.
    if (ext_val >= 64) {
      os << " __launch_bounds__(" << ext_val << ")";
    }
  }
}

void CodeGenTileLangHIP::EmitPreamble_(std::ostream &os) const {
  // hip must need a header file.
  os << "#include <hip/hip_runtime.h>\n";
  if (need_mma_h_) {
    os << "#include <mma.h>\n";
  }

  if (enable_fp8_) {
    os << "#include <tl_templates/hip/hip_fp8.h>\n";
  }

  if (enable_fp4_) {
    os << "#include <tl_templates/hip/hip_fp4.h>\n";
  }

  if (need_cooperative_groups_) {
    os << "#include <hip/hip_cooperative_groups.h>\n";
  }

  os << "#include <tl_templates/hip/gemm.h>\n";
  os << "#include <tl_templates/hip/copy.h>\n";
  os << "#include <tl_templates/hip/reduce.h>\n";
  os << "#include <tl_templates/hip/scan.h>\n";
  os << "#include <tl_templates/hip/ldsm.h>\n";
  os << "#include <tl_templates/hip/threadblock_swizzle.h>\n";
  os << "#include <tl_templates/hip/debug.h>\n";
  os << "\n";
}

void CodeGenTileLangHIP::Dispatch_(const ForObj *op) {
  if (op->kind == ForKind::kUnrolled) {
    PrintIndent();
    stream << "#pragma unroll\n";
  }
  // A lexical_alloc_scope spanning the entire loop body is redundant with
  // the loop's own braces; unwrap it to avoid emitting `{ {`.
  SeqStmt body = op->body;
  while (body->seq.size() == 1U) {
    const auto *region = body->seq[0].as<RegionStmtObj>();
    if (region == nullptr ||
        !region->op.same_as(tl::region_op::lexical_alloc_scope())) {
      break;
    }
    body = region->body;
  }
  sym::Analyzer analyzer;
  PrimExpr begin = analyzer->Simplify(op->begin);
  PrimExpr end = analyzer->Simplify(op->end);
  PrimExpr step = analyzer->Simplify(op->step);
  For loop(op->var, begin, end, step, op->kind, body, op->annotations, op->loc);
  CodeGenC::Dispatch_(loop.get());
}

void CodeGenTileLangHIP::BindThreadIndex(const PrimVar &var,
                                         const ffi::String &thread_tag) {
  ICHECK(!var_idmap_.count(var.get()));
  var_idmap_[var.get()] = CastFromTo(static_cast<std::string>(thread_tag),
                                     PrimType::UInt(32), var.ty());
}

void CodeGenTileLangHIP::PrintType(const PrimType &t,
                                   std::ostream &os) { // NOLINT(*)
  if (t.IsVoid()) {
    os << "void";
    return;
  }

  int lanes = t.lanes();
  if (IsHandle(t)) {
    ICHECK(t.IsScalar()) << "do not yet support vector types";
    os << "void*";
    return;
  }

  bool fail = false;
  if (IsFloat(t)) {
    switch (t.bits()) {
    case 16:
      if (t.IsScalar()) {
        os << "half_t";
      } else if (lanes <= 8) {
        ICHECK_EQ(lanes % 2, 0) << "only support even lane for half type";
        os << "uint" << lanes / 2;
      } else {
        fail = true;
      }
      break;
    case 32:
      if (lanes <= 4) {
        os << "float";
      } else if (lanes <= 8) {
        ICHECK_EQ(lanes % 2, 0)
            << "only support even lane for float type with lanes > 4";
        os << "ulonglong" << lanes / 2;
      } else if (lanes == 16) {
        // float32x16: GCC vector extension type used by MFMA accumulators.
        os << "float32x16";
        return;
      } else if (lanes == 32) {
        // float32x32: GCC vector extension type used by MFMA accumulators.
        os << "float32x32";
        return;
      } else {
        fail = true;
      }
      break;
    case 64:
      os << "double";
      break;
    default:
      fail = true;
      break;
    }
    if (!fail && (t.IsScalar() || t.bits() == 16))
      return;
    if (!fail && (lanes > 4 && lanes <= 8 && t.bits() == 32))
      return;
    if (!fail && (lanes >= 2 && lanes <= 4)) {
      os << lanes;
      return;
    }
  } else if (IsBFloat16(t)) {
    if (t.IsScalar()) {
      os << "bfloat16_t";
    } else if (lanes <= 8) {
      ICHECK_EQ(lanes % 2, 0) << "only support even lane for half type";
      os << "uint" << lanes / 2;
    } else if (lanes == 16) {
      // bfloat16x16: struct { bfloat16_t data[16]; } used by MFMA accumulators.
      os << "bfloat16x16";
      return;
    } else {
      fail = true;
    }
    if (!fail)
      return;
  } else if (IsFloat8(t)) {
    enable_fp8_ = true;
    os << GetFP8Type(t);
    return;
  } else if (IsFloat4E2M1FN(t)) {
    enable_fp4_ = true;
    if (t.lanes() <= 32) {
      os << GetFP4Type(t);
    } else {
      LOG(FATAL) << "Cannot convert FP4 type with " << t.lanes()
                 << " lanes to HIP type (max 32 lanes supported)";
    }
    return;
  } else if (t == PrimType::Bool()) {
    os << "bool";
    return;
  } else if (IsVectorBool(t)) {
    // HIP does not support bool vectors.
    int n = t.lanes();
    if (n <= 4) {
      os << "ushort" << n;
      return;
    } else if (n == 8) {
      os << "uint8_t";
      return;
    } else if (n == 16) {
      os << "uint16_t";
      return;
    } else if (n == 32) {
      os << "uint";
      return;
    }
  } else if (IsUInt(t) || IsInt(t)) {
    if (IsUInt(t)) {
      os << "u";
    }
    switch (t.bits()) {
    case 1: {
      if (t.IsScalar()) {
        os << "int";
        return;
      } else if (t.lanes() == 8) {
        os << "int8_t";
        return;
      } else if (t.lanes() == 16) {
        os << "int16_t";
        return;
      } else if (t.lanes() == 32) {
        os << "int";
        return;
      } else {
        LOG(FATAL) << "Cannot convert type " << t << " to HIP type!";
      }
    }
    case 4: {
      if (t.IsScalar()) {
        os << "int";
        return;
      } else if (t.lanes() == 4) {
        os << "int16_t";
        return;
      } else if (t.lanes() == 8) {
        os << "int";
        return;
      } else if (t.lanes() == 16) {
        os << "int2";
        return;
      } else if (t.lanes() == 32) {
        os << "int4";
        return;
      } else if (t.lanes() == 64) {
        os << "int8";
        return;
      } else {
        LOG(FATAL) << "Cannot convert type " << t << " to HIP type!";
      }
    }
    case 8: {
      if (t.lanes() == 4) {
        os << "int";
        return;
      } else if (t.lanes() == 8) {
        os << "int2";
        return;
      } else if (t.lanes() == 16) {
        os << "int4";
        return;
      } else if (!IsUInt(t) && t.IsScalar()) {
        os << "signed char";
        break;
      } else {
        os << "char";
        break;
      }
    }
    case 16: {
      if (t.IsScalar()) {
        os << "short";
      } else if (t.lanes() <= 4) {
        os << "short" << lanes;
      } else if (t.lanes() <= 8) {
        ICHECK_EQ(t.lanes() % 2, 0)
            << "only support even lane for short type with lanes > 4";
        os << "int" << t.lanes() / 2;
      } else {
        fail = true;
      }
      if (!fail) {
        return;
      }
      break;
    }
    case 32: {
      if (t.IsScalar()) {
        os << "int";
      } else if (t.lanes() <= 4) {
        os << "int" << t.lanes();
      } else if (t.lanes() <= 8) {
        ICHECK_EQ(lanes % 2, 0)
            << "only support even lane for int32 type with lanes > 4";
        os << "longlong" << lanes / 2;
      } else {
        fail = true;
      }
      if (!fail) {
        return;
      }
      break;
    }
    case 64: {
      if (t.IsScalar()) {
        os << "int64_t";
      } else if (t.lanes() == 2) {
        os << "longlong2";
      } else if (t.lanes() == 3) {
        os << "longlong3";
      } else if (t.lanes() == 4) {
        os << "longlong4";
      }
      return;
    }
    default:
      fail = true;
      break;
    }
    if (!fail && lanes == 1) {
      return;
    }
    if (!fail && (lanes >= 2 && lanes <= 4)) {
      os << lanes;
      return;
    }
  }
  LOG(FATAL) << "Cannot convert type " << t << " to HIP type";
}

void CodeGenTileLangHIP::PrintVecBinaryOp(const std::string &op,
                                          const PrimType &t, PrimExpr lhs,
                                          PrimExpr rhs,
                                          std::ostream &os) { // NOLINT(*)
  // Declare the result.
  std::string sret = name_supply_->FreshName("_");
  this->PrintIndent();
  this->PrintType(t, stream);
  stream << ' ' << sret << ";\n";
  int ssa_scope = BeginScope();
  {
    // Unpack into individual ops.
    std::string vlhs = SSAGetID(PrintExpr(lhs), lhs.ty());
    std::string vrhs = SSAGetID(PrintExpr(rhs), rhs.ty());

    for (int i = 0, lanes = t.lanes(); i < lanes; ++i) {
      std::ostringstream value_temp;
      if (isalpha(op[0])) {
        value_temp << op << "(";
        PrintVecElemLoad(vlhs, lhs.ty(), i, value_temp);
        value_temp << ", ";
        PrintVecElemLoad(vrhs, rhs.ty(), i, value_temp);
        value_temp << ")";
      } else {
        value_temp << "(";
        PrintVecElemLoad(vlhs, lhs.ty(), i, value_temp);
        value_temp << op;
        PrintVecElemLoad(vrhs, rhs.ty(), i, value_temp);
        value_temp << ")";
      }
      PrintVecElemStore(sret, t, i, value_temp.str());
    }
  }
  EndScope(ssa_scope);
  os << sret;
}

void CodeGenTileLangHIP::Dispatch_(const prim::SelectObj *op,
                                   std::ostream &os) {
  PrimType op_ty = op->ty.as_or_throw<PrimType>();
  PrimType cond_ty = op->condition.ty();
  if (!cond_ty.IsFixedLengthVector()) {
    CodeGenC::Dispatch_(op, os);
    return;
  }

  TVM_FFI_ICHECK(op->false_value.ty() == op_ty &&
                 op->true_value.ty() == op_ty &&
                 op_ty.lanes() == cond_ty.lanes());

  std::string result = name_supply_->FreshName("_");
  auto scalarize_lane = [&](int lane) {
    auto scalarizer = ffi::make_object<VectorLaneScalarizer>(lane);
    PrimExpr lane_select = scalarizer->Scalarize(GetRef<PrimExpr>(op));
    ICHECK(lane_select.ty().IsScalar());
    return lane_select;
  };
  this->PrintIndent();
  this->PrintType(op_ty, stream);
  stream << ' ' << result << "{};\n";
  for (int i = 0; i < op_ty.lanes(); ++i) {
    PrintVecElemStore(result, op_ty, i, PrintExpr(scalarize_lane(i)));
  }
  os << result;
}

void CodeGenTileLangHIP::Dispatch_(const prim::NotObj *op, std::ostream &os) {
  PrimType op_ty = op->ty.as_or_throw<PrimType>();
  if (!op_ty.IsFixedLengthVector()) {
    CodeGenC::Dispatch_(op, os);
    return;
  }

  PrimType a_ty = op->a.ty();
  std::string result = name_supply_->FreshName("_");
  this->PrintIndent();
  this->PrintType(op_ty, stream);
  stream << ' ' << result << ";\n";
  int ssa_scope = BeginScope();
  {
    std::string value = SSAGetID(PrintExpr(op->a), a_ty);
    for (int i = 0; i < op_ty.lanes(); ++i) {
      std::ostringstream lane;
      lane << "!bool(";
      PrintVecElemLoad(value, a_ty, i, lane);
      lane << ')';
      PrintVecElemStore(result, op_ty, i, lane.str());
    }
  }
  EndScope(ssa_scope);
  os << result;
}

void CodeGenTileLangHIP::PrintVecElemLoad(const std::string &vec,
                                          const PrimType &t, int i,
                                          std::ostream &os) { // NOLINT(*)
  if (t.IsScalar()) {
    os << vec;
    return;
  }

  static const char access[] = {'x', 'y', 'z', 'w'};
  bool is_packed_bool = IsVectorBool(t) && t.lanes() >= 8;
  bool is_packed_int4 = t.bits() == 4 && (IsInt(t) || IsUInt(t));
  ICHECK(i >= 0 && i < (is_packed_bool                       ? t.lanes()
                        : is_packed_int4                     ? t.lanes()
                        : IsFloat4E2M1FN(t)                  ? 32
                        : t.bits() == 8                      ? 16
                        : (t.lanes() == 16)                  ? 16
                        : (t.lanes() == 32)                  ? 32
                        : (t.bits() == 16 || t.bits() == 32) ? 8
                                                             : 4));
  if (is_packed_bool) {
    std::ostringstream packed_byte;
    packed_byte << "((const unsigned char*)(&(" << vec << ")))[" << i / 8
                << "]";
    os << "((static_cast<unsigned int>(" << packed_byte.str() << ") >> "
       << i % 8 << ") & 0x01u)";
  } else if (t.bits() == 8 && (IsInt(t) || IsUInt(t))) {
    std::string type_name = IsInt(t) ? "char" : "unsigned char";
    if (t.lanes() == 2 || t.lanes() == 3) {
      os << vec << "." << access[i % t.lanes()];
    } else {
      std::string ac = t.lanes() == 4 ? vec : (vec + "." + access[i / 4]);
      os << "((" << type_name << ")(" << ac << " >> " << i % 4 * 8 << "))";
    }
  } else if ((t.lanes() == 16 || t.lanes() == 32) && t.bits() == 32 &&
             IsFloat(t)) {
    os << vec << "[" << i << "]";
  } else if (t.lanes() == 16 && IsBFloat16(t)) {
    os << vec << ".data[" << i << "]";
  } else if (IsFloat16(t)) {
    os << "((half2*)(&(" << vec << "." << access[i / 2] << ")))->"
       << access[i % 2];
  } else if (IsBFloat16(t)) {
    os << "((bfloat16x2*)(&(" << vec << "." << access[i / 2] << ")))->"
       << access[i % 2];
  } else if (is_packed_int4) {
    std::ostringstream packed_byte;
    packed_byte << "((const unsigned char*)(&(" << vec << ")))[" << i / 2
                << "]";
    int shift = i % 2 * 4;
    if (IsUInt(t)) {
      os << "((static_cast<unsigned int>(" << packed_byte.str() << ") >> "
         << shift << ") & 0x0fu)";
    } else {
      os << "((static_cast<int>((static_cast<unsigned int>("
         << packed_byte.str() << ") >> " << shift << ") & 0x0fu) ^ 8) - 8)";
    }
  } else if (IsFloat8(t)) {
    if (t.lanes() == 2) {
      os << "tl_fp8x2_get_lane<" << GetFP8Type(tl::ElementOf(t)) << ">("
         << vec << ", " << i << ")";
      return;
    }
    std::string element = vec;
    int lanes = t.lanes();
    int lane = i;
    while (lanes > 4) {
      int group_size = lanes / 2;
      element += lane < group_size ? ".x" : ".y";
      lane %= group_size;
      lanes = group_size;
    }
    element += "." + std::string(1, access[lane]);
    os << element;
  } else if (IsFloat4E2M1FN(t)) {
    std::string element = vec;
    int lanes = t.lanes();
    int lane = i;
    while (lanes > 2) {
      int group_size = lanes / 2;
      element += lane < group_size ? ".x" : ".y";
      lane %= group_size;
      lanes = group_size;
    }
    os << element << (lane == 0 ? ".x()" : ".y()");
  } else if (t.lanes() > 4 && t.lanes() <= 8) {
    std::string type_name;
    if (t.bits() == 16) {
      if (IsInt(t)) {
        type_name = "short";
      } else if (IsUInt(t)) {
        type_name = "ushort";
      }
    } else if (t.bits() == 32) {
      if (IsInt(t)) {
        type_name = "int";
      } else if (IsUInt(t)) {
        type_name = "uint";
      } else if (IsFloat(t)) {
        type_name = "float";
      }
    }
    ICHECK(!type_name.empty());
    os << "((" << type_name << "2*)(&(" << vec << "." << access[i / 2]
       << ")))->" << access[i % 2];
  } else {
    os << vec << "." << access[i];
  }
}

void CodeGenTileLangHIP::PrintVecElemStore(const std::string &vec,
                                           const PrimType &t, int i,
                                           const std::string &value) {
  this->PrintIndent();
  static const char access[] = {'x', 'y', 'z', 'w'};

  bool is_packed_bool = IsVectorBool(t) && t.lanes() >= 8;
  bool is_packed_int4 = t.bits() == 4 && (IsInt(t) || IsUInt(t));
  ICHECK(i >= 0 && i < (is_packed_bool                       ? t.lanes()
                        : is_packed_int4                     ? t.lanes()
                        : IsFloat4E2M1FN(t)                  ? 32
                        : t.bits() == 8                      ? 16
                        : (t.lanes() == 16)                  ? 16
                        : (t.lanes() == 32)                  ? 32
                        : (t.bits() == 16 || t.bits() == 32) ? 8
                                                             : 4));
  if (is_packed_bool) {
    std::ostringstream packed_byte;
    packed_byte << "((unsigned char*)(&(" << vec << ")))[" << i / 8 << "]";
    stream << packed_byte.str() << " = ";
    if (i % 8 != 0) {
      stream << "(" << packed_byte.str() << " & ~(0x01u << " << i % 8
             << ")) | ";
    }
    stream << "((static_cast<unsigned int>(" << value << ") & 0x01u) << "
           << i % 8 << ");\n";
  } else if (t.bits() == 8 && (IsInt(t) || IsUInt(t))) {
    if (t.lanes() == 2 || t.lanes() == 3) {
      stream << vec << '.' << access[i % t.lanes()] << "=" << "(" << value
             << ");\n";
    } else {
      std::string ac = t.lanes() == 4 ? vec : (vec + "." + access[i / 4]);
      stream << ac << "=";
      if (i % 4 != 0) {
        stream << "static_cast<unsigned int>(" << ac << ") & ~(0x000000ffu << "
               << i % 4 * 8 << ") |";
      }
      stream << "(static_cast<unsigned int>(static_cast<unsigned char>("
             << value << ")) << " << i % 4 * 8 << ");\n";
    }
  } else if ((t.lanes() == 16 || t.lanes() == 32) && t.bits() == 32 &&
             IsFloat(t)) {
    stream << vec << "[" << i << "] = " << value << ";\n";
  } else if (t.lanes() == 16 && IsBFloat16(t)) {
    stream << vec << ".data[" << i << "] = " << value << ";\n";
  } else if (IsFloat16(t)) {
    stream << "*((half_t*)(&(((half2*)(&(" << vec << "." << access[i / 2]
           << ")))->" << access[i % 2] << "))) = " << value << ";\n";
  } else if (IsBFloat16(t)) {
    stream << "((bfloat16_t*)(&(" << vec << "." << access[i / 2] << ")))["
           << (i % 2) << "] = " << value << ";\n";
  } else if (is_packed_int4) {
    std::ostringstream packed_byte;
    packed_byte << "((unsigned char*)(&(" << vec << ")))[" << i / 2 << "]";
    stream << packed_byte.str() << " = ";
    if (i % 2 != 0) {
      stream << "(" << packed_byte.str() << " & 0x0fu) | ";
    }
    stream << "((static_cast<unsigned int>(" << value << ") & 0x0fu) << "
           << i % 2 * 4 << ");\n";
  } else if (IsFloat8(t)) {
    if (t.lanes() == 2) {
      stream << "tl_fp8x2_set_lane(" << vec << ", " << i << ", " << value
             << ");\n";
      return;
    }
    std::string element = vec;
    int lanes = t.lanes();
    int lane = i;
    while (lanes > 4) {
      int group_size = lanes / 2;
      element += lane < group_size ? ".x" : ".y";
      lane %= group_size;
      lanes = group_size;
    }
    stream << element << "." << access[lane] << " = " << value << ";\n";
  } else if (IsFloat4E2M1FN(t)) {
    std::string element = vec;
    int lanes = t.lanes();
    int lane = i;
    while (lanes > 2) {
      int group_size = lanes / 2;
      element += lane < group_size ? ".x" : ".y";
      lane %= group_size;
      lanes = group_size;
    }
    stream << element << (lane == 0 ? ".set_x(" : ".set_y(") << value
           << ");\n";
  } else if (t.lanes() > 4 && t.lanes() <= 8) {
    std::string type_name;
    if (t.bits() == 16) {
      if (IsInt(t)) {
        type_name = "short";
      } else if (IsUInt(t)) {
        type_name = "ushort";
      }
    } else if (t.bits() == 32) {
      if (IsInt(t)) {
        type_name = "int";
      } else if (IsUInt(t)) {
        type_name = "uint";
      } else if (IsFloat(t)) {
        type_name = "float";
      }
    }
    ICHECK(!type_name.empty());
    stream << "((" << type_name << "2*)(&(" << vec << "." << access[i / 2]
           << ")))->" << access[i % 2] << " = " << value << ";\n";
  } else {
    stream << vec << "." << access[i] << " = " << value << ";\n";
  }
}

void CodeGenTileLangHIP::PrintStorageSync(const CallObj *op) {
  const std::string &sync = GetStringImmArg(op->args[0]);
  if (sync == "warp") {
    // DO nothing.
  } else if (sync == "shared" || sync == "shared.dyn") {
    this->PrintIndent();
    this->stream << "__syncthreads();\n";
  }
}

void CodeGenTileLangHIP::PrintStorageScope(const runtime::MemoryScope &scope,
                                           std::ostream &os) { // NOLINT(*)
  std::string scope_name = std::string(scope.name());
  ICHECK_NE(scope_name, "global")
      << "Cannot allocate global memory when targeting HIP. You must pass "
         "all global arrays as input instead";
  if (scope_name == "shared") {
    os << "__shared__ ";
  } else if (scope_name == "shared.dyn") {
    os << "extern __shared__ __align__(1024) ";
  }
}

std::string CodeGenTileLangHIP::CastFromTo(std::string value,
                                           const PrimType &from,
                                           const PrimType &target) {
  if (from == target)
    return value;
  std::ostringstream os;
  if (target.IsScalar() && IsFloat8(target)) {
    this->PrintType(target, os);
    os << "(";
    if (IsFloat(from) && from.bits() == 32) {
      os << value;
    } else {
      os << "(float)(" << value << ")";
    }
    os << ")";
    return os.str();
  }
  os << "((";
  this->PrintType(target, os);
  os << ")";
  if (IsFloat16(from) && (IsInt(target) || IsUInt(target)) &&
      target.bits() == 8) {
    os << "(";
    if (IsUInt(target)) {
      os << "u";
    }
    os << "int)";
  }
  os << value << ")";
  return os.str();
}

void CodeGenTileLangHIP::Dispatch_(const prim::ShuffleObj *op,
                                   std::ostream &os) { // NOLINT(*)
  // For bfloat16x2 / float16x2 construction from two scalar lanes, emit the
  // HIP pack intrinsic instead of the invalid `uint1(a, b)` that CodeGenC
  // would generate (HIP's uint1 has no two-argument constructor).
  PrimType t = op->ty.as_or_throw<PrimType>();
  bool is_bf16x2 = IsBFloat16(t) && t.lanes() == 2;
  bool is_fp16x2 = IsFloat16(t) && t.lanes() == 2;
  if ((is_bf16x2 || is_fp16x2) && op->vectors.size() == 2 &&
      op->vectors[0].ty().lanes() == 1 && op->vectors[1].ty().lanes() == 1) {
    std::string e0 = PrintExpr(op->vectors[0]);
    std::string e1 = PrintExpr(op->vectors[1]);
    if (is_bf16x2) {
      os << "uint1{__pack_bfloat162(" << e0 << ", " << e1 << ")}";
    } else {
      os << "uint1{__pack_half2(" << e0 << ", " << e1 << ")}";
    }
    return;
  }
  // Default path for all other shuffle patterns.
  CodeGenC::Dispatch_(op, os);
}

void CodeGenTileLangHIP::Dispatch_(const prim::CastObj *op, std::ostream &os) {
  EmitCast_(op->value, op->ty.as_or_throw<PrimType>(), {}, os);
}

void CodeGenTileLangHIP::EmitCast_(const PrimExpr &value,
                                   const PrimType &target_ty,
                                   const ffi::Map<ffi::String, ffi::Any> &annos,
                                   std::ostream &os) {
  PrimType from_ty = value.ty();
  ICHECK_EQ(target_ty.lanes(), from_ty.lanes());

  std::string cast_dtype;
  if (auto opt = annos.Get("tl.cast_dtype")) {
    if (const auto *s = opt.value().as<StringImmObj>()) {
      cast_dtype = static_cast<std::string>(s->value);
    } else if (auto s = opt.value().try_cast<ffi::String>()) {
      cast_dtype = static_cast<std::string>(s.value());
    }
  }
  (void)cast_dtype;

  // Emit simple C-style type conversion.
  if (from_ty.IsScalar()) {
    std::stringstream val_ss;
    this->PrintExpr(value, val_ss);
    os << CastFromTo(val_ss.str(), from_ty, target_ty);
    return;
  }

  int fp4_lanes = from_ty.lanes();
  bool fp4_pair_cast = (fp4_lanes == 2 || fp4_lanes == 4 || fp4_lanes == 8 ||
                        fp4_lanes == 16 || fp4_lanes == 32);

  // FP4 -> float16
  if (IsFloat4E2M1FN(from_ty) && IsFloat16(target_ty) && fp4_pair_cast) {
    std::string sret = name_supply_->FreshName("_");
    this->PrintIndent();
    this->PrintType(target_ty, stream);
    stream << ' ' << sret << ";\n";
    std::string src = SSAGetID(PrintExpr(value), from_ty);
    for (int i = 0; i < fp4_lanes; i += 2) {
      std::string tmp = name_supply_->FreshName("_fp4h2_");
      this->PrintIndent();
      stream << "uint1 " << tmp << " = __tl_cvt_fp4x2_to_half2(((uint8_t*)&("
             << src << "))[" << i / 2 << "]);\n";
      PrintVecElemStore(sret, target_ty, i, "((half_t*)(&(" + tmp + ")))[0]");
      PrintVecElemStore(sret, target_ty, i + 1,
                        "((half_t*)(&(" + tmp + ")))[1]");
    }
    os << sret;
    return;
  }

  // FP4 -> float32
  if (IsFloat4E2M1FN(from_ty) && IsFloat(target_ty) &&
      target_ty.bits() == 32 && fp4_pair_cast) {
    std::string sret = name_supply_->FreshName("_");
    this->PrintIndent();
    this->PrintType(target_ty, stream);
    stream << ' ' << sret << ";\n";
    std::string src = SSAGetID(PrintExpr(value), from_ty);
    for (int i = 0; i < fp4_lanes; i += 2) {
      std::ostringstream val;
      val << "__tl_cvt_fp4x2_to_float2(((uint8_t*)&(" << src << "))[" << i / 2
          << "])";
      std::string tmp = name_supply_->FreshName("_fp4f2_");
      this->PrintIndent();
      stream << "float2 " << tmp << " = " << val.str() << ";\n";
      PrintVecElemStore(sret, target_ty, i, tmp + ".x");
      PrintVecElemStore(sret, target_ty, i + 1, tmp + ".y");
    }
    os << sret;
    return;
  }

  // FP4 -> double
  if (IsFloat4E2M1FN(from_ty) && IsFloat(target_ty) &&
      target_ty.bits() == 64 && fp4_pair_cast) {
    std::string sret = name_supply_->FreshName("_");
    this->PrintIndent();
    this->PrintType(target_ty, stream);
    stream << ' ' << sret << ";\n";
    std::string src = SSAGetID(PrintExpr(value), from_ty);
    for (int i = 0; i < fp4_lanes; i += 2) {
      std::ostringstream val;
      val << "__tl_cvt_fp4x2_to_double2(((uint8_t*)&(" << src << "))[" << i / 2
          << "])";
      std::string tmp = name_supply_->FreshName("_fp4d2_");
      this->PrintIndent();
      stream << "double2 " << tmp << " = " << val.str() << ";\n";
      PrintVecElemStore(sret, target_ty, i, tmp + ".x");
      PrintVecElemStore(sret, target_ty, i + 1, tmp + ".y");
    }
    os << sret;
    return;
  }

  // FP4 -> bfloat16
  if (IsFloat4E2M1FN(from_ty) && IsBFloat16(target_ty) && fp4_pair_cast) {
    std::string sret = name_supply_->FreshName("_");
    this->PrintIndent();
    this->PrintType(target_ty, stream);
    stream << ' ' << sret << ";\n";
    std::string src = SSAGetID(PrintExpr(value), from_ty);
    for (int i = 0; i < fp4_lanes; i += 2) {
      std::ostringstream val;
      val << "__tl_cvt_fp4x2_to_bfloat162(((uint8_t*)&(" << src << "))["
          << i / 2 << "])";
      std::string tmp = name_supply_->FreshName("_fp4bf2_");
      this->PrintIndent();
      stream << "uint1 " << tmp << " = " << val.str() << ";\n";
      PrintVecElemStore(sret, target_ty, i,
                        "((bfloat16_t*)(&(" + tmp + ")))[0]");
      PrintVecElemStore(sret, target_ty, i + 1,
                        "((bfloat16_t*)(&(" + tmp + ")))[1]");
    }
    os << sret;
    return;
  }

  // float16 -> FP4
  if (IsFloat16(from_ty) && IsFloat4E2M1FN(target_ty) && fp4_pair_cast) {
    std::string sret = name_supply_->FreshName("_");
    this->PrintIndent();
    this->PrintType(target_ty, stream);
    stream << ' ' << sret << ";\n";
    std::string src = SSAGetID(PrintExpr(value), from_ty);
    for (int i = 0; i < fp4_lanes; i += 2) {
      std::ostringstream h0, h1;
      PrintVecElemLoad(src, from_ty, i, h0);
      PrintVecElemLoad(src, from_ty, i + 1, h1);
      std::string tmp = name_supply_->FreshName("_h2fp4_");
      this->PrintIndent();
      stream << "uint1 " << tmp << " = uint1{__pack_half2(" << h0.str() << ", "
             << h1.str() << ")};\n";
      this->PrintIndent();
      stream << "((uint8_t*)&(" << sret << "))[" << i / 2
             << "] = __tl_cvt_half2_to_fp4x2(" << tmp << ");\n";
    }
    os << sret;
    return;
  }

  // float32 -> FP4
  if (IsFloat(from_ty) && from_ty.bits() == 32 && IsFloat4E2M1FN(target_ty) &&
      fp4_pair_cast) {
    std::string sret = name_supply_->FreshName("_");
    this->PrintIndent();
    this->PrintType(target_ty, stream);
    stream << ' ' << sret << ";\n";
    std::string src = SSAGetID(PrintExpr(value), from_ty);
    for (int i = 0; i < fp4_lanes; i += 2) {
      std::ostringstream f0, f1;
      PrintVecElemLoad(src, from_ty, i, f0);
      PrintVecElemLoad(src, from_ty, i + 1, f1);
      this->PrintIndent();
      stream << "((uint8_t*)&(" << sret << "))[" << i / 2
             << "] = __tl_cvt_float2_to_fp4x2("
             << "float2{" << f0.str() << ", " << f1.str() << "});\n";
    }
    os << sret;
    return;
  }

  // double -> FP4
  if (IsFloat(from_ty) && from_ty.bits() == 64 && IsFloat4E2M1FN(target_ty) &&
      fp4_pair_cast) {
    std::string sret = name_supply_->FreshName("_");
    this->PrintIndent();
    this->PrintType(target_ty, stream);
    stream << ' ' << sret << ";\n";
    std::string src = SSAGetID(PrintExpr(value), from_ty);
    for (int i = 0; i < fp4_lanes; i += 2) {
      std::ostringstream d0, d1;
      PrintVecElemLoad(src, from_ty, i, d0);
      PrintVecElemLoad(src, from_ty, i + 1, d1);
      this->PrintIndent();
      stream << "((uint8_t*)&(" << sret << "))[" << i / 2
             << "] = __tl_cvt_double2_to_fp4x2("
             << "double2{" << d0.str() << ", " << d1.str() << "});\n";
    }
    os << sret;
    return;
  }

  // bfloat16 -> FP4
  if (IsBFloat16(from_ty) && IsFloat4E2M1FN(target_ty) && fp4_pair_cast) {
    std::string sret = name_supply_->FreshName("_");
    this->PrintIndent();
    this->PrintType(target_ty, stream);
    stream << ' ' << sret << ";\n";
    std::string src = SSAGetID(PrintExpr(value), from_ty);
    for (int i = 0; i < fp4_lanes; i += 2) {
      std::ostringstream b0, b1;
      PrintVecElemLoad(src, from_ty, i, b0);
      PrintVecElemLoad(src, from_ty, i + 1, b1);
      std::string tmp = name_supply_->FreshName("_bf2fp4_");
      this->PrintIndent();
      stream << "uint1 " << tmp << " = uint1{__pack_bfloat162(" << b0.str()
             << ", " << b1.str() << ")};\n";
      this->PrintIndent();
      stream << "((uint8_t*)&(" << sret << "))[" << i / 2
             << "] = __tl_cvt_bfloat162_to_fp4x2(" << tmp << ");\n";
    }
    os << sret;
    return;
  }

  // Vectorized unary element-wise cast fallback
  std::string sret = name_supply_->FreshName("_");
  this->PrintIndent();
  this->PrintType(target_ty, stream);
  stream << ' ' << sret << ";\n";
  {
    PrimType from_elem = tl::ElementOf(from_ty);
    PrimType target_elem = tl::ElementOf(target_ty);
    std::string src = SSAGetID(PrintExpr(value), from_ty);
    for (int i = 0, lanes = from_ty.lanes(); i < lanes; ++i) {
      std::ostringstream elem_val;
      PrintVecElemLoad(src, from_ty, i, elem_val);
      PrintVecElemStore(sret, target_ty, i,
                        CastFromTo(elem_val.str(), from_elem, target_elem));
    }
  }
  os << sret;
}

void CodeGenTileLangHIP::PrintCallExtern(Type ret_type,
                                         ffi::String global_symbol,
                                         const ffi::Array<Expr> &args,
                                         bool skip_first_arg,
                                         std::ostream &os) { // NOLINT(*)
  if (const auto *ret_prim = ret_type.as<PrimTypeObj>()) {
    PrimType ret_dtype = GetRef<PrimType>(ret_prim);
    if (ret_dtype.IsFixedLengthVector()) {
      std::string sret = name_supply_->FreshName("_");
      this->PrintIndent();
      this->PrintType(ret_dtype, stream);
      stream << ' ' << sret << ";\n";
      {
        std::vector<std::string> sargs;
        size_t arg_begin = static_cast<size_t>(skip_first_arg);
        for (size_t i = arg_begin; i < args.size(); ++i) {
          std::string val = SSAGetID(PrintExpr(args[i]), args[i]->ty);
          sargs.push_back(std::move(val));
        }

        for (int i = 0; i < ret_dtype.lanes(); ++i) {
          std::ostringstream scall;
          scall << global_symbol << "(";
          for (size_t j = 0; j < sargs.size(); ++j) {
            if (j > 0)
              scall << ", ";
            PrintVecElemLoad(
                sargs[j], args[arg_begin + j].as_or_throw<PrimExpr>().ty(), i,
                scall);
          }
          scall << ")";
          PrintVecElemStore(sret, ret_dtype, i, scall.str());
        }
      }
      os << sret;
      return;
    }
  }
  CodeGenC::PrintCallExtern(ret_type, global_symbol, args, skip_first_arg, os);
}

// Print a reference expression to a buffer.
std::string CodeGenTileLangHIP::GetBufferRef(const PrimType &t,
                                             const VarObj *buffer,
                                             PrimExpr index) {
  TensorVar tensor_var = GetRef<Var>(buffer).as_or_throw<TensorVar>();
  const VarObj *buffer_var_node = buffer;
  std::ostringstream os;
  std::string vid = GetVarID(buffer_var_node);
  runtime::MemoryScope mem_scope =
      alloc_storage_scope_.count(buffer_var_node)
          ? alloc_storage_scope_.at(buffer_var_node)
          : tensor_var.ty()->scope;
  std::string scope = std::string(mem_scope.name());

  if (IsFloat4E2M1FN(t) && t.IsScalar()) {
    std::string idx_str = PrintExpr(index);
    auto packed_it = fp4_packed_buffers_.find(tensor_var);
    if (packed_it != fp4_packed_buffers_.end()) {
      os << "tl_fp4_packed_load(" << packed_it->second << ", " << idx_str
         << ")";
    } else {
      os << "tl_fp4_packed_load((fp4_e2_2_t*)" << vid << ", " << idx_str << ")";
    }
    return os.str();
  }

  bool is_vol = false;

  auto ptr_cast = [this, is_vol, mem_scope](const PrimType &pointed_to) {
    std::ostringstream ptr_os;
    ptr_os << "(";
    if (is_vol) {
      ptr_os << "volatile ";
    }
    if (IsScopePartOfType()) {
      PrintStorageScope(mem_scope, ptr_os);
    }
    PrintType(pointed_to, ptr_os);
    ptr_os << "*)";
    return ptr_os.str();
  };

  PrimType buffer_element_dtype = tensor_var.dtype();

  std::string buffer_str = vid;
  if (!HandleTypeMatch(buffer_var_node, buffer_element_dtype) || is_vol) {
    std::stringstream temp;
    temp << "(" << ptr_cast(buffer_element_dtype) << vid << ")";
    buffer_str = temp.str();
  }

  if (scope == "local.var") {
    os << vid;
    return os.str();
  }

  std::string index_str = PrintExpr(index);
  if (t.bits() == 4 || (t.bits() == 1 && IsInt(t))) {
    int div_factor = (t.lanes() == 1) ? (32 / t.bits()) : t.lanes();
    os << "*(" << "(" << ptr_cast(t) << vid << ")" << " + " << index_str
       << " / " << div_factor << ")";
  } else if (t == buffer_element_dtype) {
    os << buffer_str << "[" << index_str << "]";
  } else {
    os << "*" << ptr_cast(t) << "(" << buffer_str << " + " << index_str << ")";
  }

  return os.str();
}

void CodeGenTileLangHIP::Dispatch_(const TensorLoadObj *op,
                                   std::ostream &os) { // NOLINT(*)
  ICHECK_EQ(op->indices.size(), 1)
      << "Load from non-flat memory not supported.";
  PrimType value_dtype = op->ty.as_or_throw<PrimType>();
  TensorVar buffer_tvar = op->source.as_or_throw<TensorVar>();
  PrimType element_dtype = buffer_tvar.dtype();
  if (IsFloat4E2M1FN(element_dtype) && element_dtype.IsScalar() &&
      value_dtype.IsScalar()) {
    std::string ref =
        GetBufferRef(value_dtype, buffer_tvar.get(), op->indices[0]);
    HandleVolatileLoads(ref, op, os);
    return;
  }
  CodeGenC::Dispatch_(op, os);
}

void CodeGenTileLangHIP::Dispatch_(const CallObj *op, std::ostream &os) {
  auto print_extern_call_stmt = [&](std::string name, size_t start = 0,
                                    size_t end = 0) {
    this->PrintIndent();
    this->stream << name << "(";
    for (size_t i = start; i < op->args.size() - end; i++) {
      if (i > start)
        this->stream << ", ";
      this->stream << this->PrintExpr(op->args[i]);
    }
    this->stream << ");\n";
  };

  if (op->op.same_as(tl::tl_cast_op())) {
    ICHECK_GE(op->args.size(), 1U);
    EmitCast_(op->args[0].as_or_throw<PrimExpr>(),
              op->ty.as_or_throw<PrimType>(), tl::GetCallAnnotations(op), os);
    return;
  }
  if (op->op.same_as(tl::tvm_access_ptr())) {
    ICHECK_EQ(op->args.size(), 5U);
    PrimType dtype = op->args[0].as_or_throw<PrimExpr>().ty();
    const VarObj *buffer_var = op->args[1].as<VarObj>();
    if (const auto *dcall = op->args[1].as<CallObj>();
        dcall && dcall->op.same_as(tirx::tensor_data_ptr_op()) &&
        dcall->args.size() == 1U) {
      buffer_var = dcall->args[0].as<VarObj>();
    }
    PrimExpr offset = op->args[2].as_or_throw<PrimExpr>();
    std::string vid;
    bool is_fp4_packed = false;
    bool is_local_scalar = false;
    if (buffer_var != nullptr) {
      std::string scope = GetTensorScopeName(buffer_var, alloc_storage_scope_);
      if (scope == "local.var" || scope.find("local.descriptor") == 0) {
        is_local_scalar = true;
      }
      auto fp4_it = fp4_packed_buffers_.find(GetRef<Var>(buffer_var));
      if (fp4_it != fp4_packed_buffers_.end()) {
        vid = fp4_it->second;
        is_fp4_packed = true;
      } else {
        vid = GetVarID(buffer_var);
      }
    } else {
      vid = PrintExpr(op->args[1]);
    }
    if (is_local_scalar) {
      os << "(&(" << vid << "))";
      return;
    }
    if ((IsFloat4E2M1FN(dtype) || dtype == PrimType::Int(4) ||
         dtype == PrimType::UInt(4)) &&
        dtype.IsScalar()) {
      sym::Analyzer analyzer;
      offset = analyzer->Simplify(truncdiv(offset, 2));
    }
    bool type_matches = buffer_var != nullptr && !is_fp4_packed &&
                        HandleTypeMatch(buffer_var, dtype);
    std::string base_ptr;
    if (type_matches) {
      base_ptr = vid;
    } else {
      std::ostringstream ptr_os;
      ptr_os << "((";
      if (IsFloat4E2M1FN(dtype) && dtype.IsScalar()) {
        ptr_os << "fp4_e2_2_t";
      } else {
        PrintType(dtype, ptr_os);
      }
      ptr_os << "*)" << vid << ")";
      base_ptr = ptr_os.str();
    }
    if (tl::IsConstInt(offset, 0)) {
      if (!dtype.IsVoid() &&
          !dtype.MatchesCode(DLDataTypeCode::kDLOpaqueHandle)) {
        os << "(&(" << base_ptr << "[0]))";
      } else {
        os << base_ptr;
      }
    } else {
      os << "(" << base_ptr << " + " << PrintExpr(offset) << ")";
    }
    return;
  }
  if (op->op.same_as(tl::access_ptr())) {
    ICHECK_EQ(op->args.size(), 3U)
        << "tl.access_ptr expects 3 args: (TensorLoad, extent, rw_mask)";
    const auto *load = op->args[0].as<TensorLoadObj>();
    ICHECK(load != nullptr) << "tl.access_ptr arg0 must be TensorLoad";
    ICHECK_EQ(load->indices.size(), 1U);
    PrimExpr idx = load->indices[0];
    if (const auto *ramp = idx.as<prim::RampObj>()) {
      idx = ramp->base;
    }
    os << "(&("
       << GetBufferRef(load->ty.as_or_throw<PrimType>(),
                       load->source.as_or_throw<TensorVar>().get(), idx)
       << "))";
    return;
  }
  if (op->op.same_as(tirx::undef_op())) {
    if (!IsVoidType(op->ty)) {
      PrintType(op->ty, os);
      os << "{}";
    }
    return;
  }

  if (op->op.same_as(tirx::reinterpret_op()) && op->args.size() == 1U &&
      op->ty.as<PrimTypeObj>() != nullptr &&
      op->args[0]->ty.as<PrimTypeObj>() != nullptr &&
      !IsFloat4E2M1FN(op->ty.as_or_throw<PrimType>()) &&
      !IsFloat4E2M1FN(op->args[0].as_or_throw<PrimExpr>().ty())) {
    PrimType target_ty = op->ty.as_or_throw<PrimType>();
    PrimType source_ty = op->args[0].as_or_throw<PrimExpr>().ty();
    ICHECK_EQ(target_ty.lanes() * target_ty.bits(),
              source_ty.lanes() * source_ty.bits())
        << "reinterpret expects source and target to have the same number of "
           "bits";
    os << "__builtin_bit_cast(";
    this->PrintType(target_ty, os);
    os << ", ";
    this->PrintExpr(op->args[0], os);
    os << ")";
  } else if (op->op.same_as(tl::ptx_cp_async())) {
    int total_bytes = GetTileLangCPAsyncTransferBytes(op);
    std::string dst = this->PrintExpr(op->args[0]);
    std::string src = this->PrintExpr(op->args[1]);
    std::string size = std::to_string(total_bytes);
    this->PrintIndent();
    if (op->args.size() == 3) {
      this->stream << "tl::cp_async_gs<" << size << ">(" << dst << ", " << src
                   << ");\n";
    } else {
      std::string condition = this->PrintExpr(op->args[3]);
      this->stream << "tl::cp_async_gs_conditional<" << size << ">(" << dst
                   << ", " << src << ", " << condition << ");\n";
    }
  } else if (op->op.same_as(tl::ptx_commit_group())) {
    print_extern_call_stmt("tl::cp_async_commit");
  } else if (op->op.same_as(tl::ptx_wait_group())) {
    int n = 0;
    if (const auto *imm = op->args[0].as<IntImmObj>()) {
      n = static_cast<int>(tl::IntImmVal(imm));
    }
    std::string func_name = "tl::cp_async_wait<" + std::to_string(n) + ">";
    print_extern_call_stmt(func_name, 1);
  } else if (op->op.same_as(tl::create_barriers())) {
    this->PrintIndent();
    int barrier_count = static_cast<int>(GetIntImmArg(op->args[0]));
    std::string barrier_name = "_mbarrier";
    this->stream << "__shared__ uint64_t " << barrier_name << "["
                 << barrier_count << "];\n";
  } else if (op->op.same_as(tl::ptx_arrive_barrier())) {
    print_extern_call_stmt("tl::mbarrier_arrive");
  } else if (op->op.same_as(tl::ptx_init_barrier_thread_count())) {
    print_extern_call_stmt("tl::mbarrier_init");
  } else if (op->op.same_as(tl::ptx_arrive_barrier_expect_tx())) {
    print_extern_call_stmt("tl::mbarrier_arrive_expect_tx");
  } else if (op->op.same_as(tl::ptx_cp_async_barrier())) {
    print_extern_call_stmt("tl::mbarrier_cp_async_arrive");
  } else if (op->op.same_as(tl::mbarrier_expect_tx())) {
    print_extern_call_stmt("tl::mbarrier_expect_tx");
  } else if (op->op.same_as(tl::mbarrier_wait_parity())) {
    print_extern_call_stmt("tl::mbarrier_wait");
  } else if (op->op.same_as(tl::ptx_stmatrix())) {
    int trans = static_cast<int>(GetIntImmArg(op->args[0]));
    int num = static_cast<int>(GetIntImmArg(op->args[1]));
    bool has_shape =
        op->args.size() >= 4 && op->args.back().as<StringImmObj>();
    if (has_shape) {
      ICHECK_EQ(GetStringImmArg(op->args.back()), "m8n8")
          << "HIP stmatrix codegen only supports m8n8";
    }
    std::string func_name = "tl::ptx_stmatrix_x" + std::to_string(num);
    if (trans == 1)
      func_name += "_trans";
    print_extern_call_stmt(func_name, 2, has_shape ? 1 : 0);
  } else if (op->op.same_as(tl::wait_wgmma())) {
    this->PrintIndent();
    int num_mma = static_cast<int>(GetIntImmArg(op->args[0]));
    this->stream << "tl::wait_wgmma<" << std::to_string(num_mma) << ">();\n";
  } else if (op->op.same_as(tl::pack_b16())) {
    os << "__pack_half2(" << this->PrintExpr(op->args[0]) << ", "
       << this->PrintExpr(op->args[1]) << ")";
  } else if (op->op.same_as(tl::sync_grid())) {
    this->need_cooperative_groups_ = true;
    this->PrintIndent();
    this->stream << "cooperative_groups::this_grid().sync();\n";
  } else if (op->op.same_as(tl::sync_warp())) {
    this->PrintIndent();
    this->stream << "__builtin_amdgcn_wave_barrier();\n";
  } else if (op->op.same_as(tl::any_sync())) {
    ICHECK_EQ(op->args.size(), 2U) << "tl.any_sync expects <mask, predicate>.";
    os << "__any(" << PrintExpr(op->args[1]) << ")";
  } else if (op->op.same_as(tl::all_sync())) {
    ICHECK_EQ(op->args.size(), 2U) << "tl.all_sync expects <mask, predicate>.";
    os << "__all(" << PrintExpr(op->args[1]) << ")";
  } else if (op->op.same_as(tl::ballot_sync())) {
    ICHECK_EQ(op->args.size(), 2U)
        << "tl.ballot_sync expects <mask, predicate>.";
    os << "((unsigned long long)__ballot(" << PrintExpr(op->args[1]) << "))";
  } else if (op->op.same_as(tl::ballot())) {
    ICHECK_EQ(op->args.size(), 1U) << "tl.ballot expects <predicate>.";
    os << "((unsigned long long)__ballot(" << PrintExpr(op->args[0]) << "))";
  } else if (op->op.same_as(tl::activemask()) ||
             op->op.same_as(tirx::gpu_warp_activemask_op())) {
    ICHECK(op->args.empty()) << "activemask takes no arguments.";
    os << "((unsigned long long)__ballot(1))";
  } else if (op->op.same_as(tl::syncthreads_count())) {
    ICHECK_EQ(op->args.size(), 1U)
        << "tl.syncthreads_count expects <predicate>.";
    os << "__syncthreads_count(" << PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::syncthreads_and())) {
    ICHECK_EQ(op->args.size(), 1U) << "tl.syncthreads_and expects <predicate>.";
    os << "__syncthreads_and(" << PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::syncthreads_or())) {
    ICHECK_EQ(op->args.size(), 1U) << "tl.syncthreads_or expects <predicate>.";
    os << "__syncthreads_or(" << PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::shfl_sync()) ||
             op->op.same_as(tirx::gpu_warp_shuffle_op())) {
    ICHECK_GE(op->args.size(), 4U)
        << "tl.shfl_sync expects <mask, value, src_lane, width>.";
    os << "__shfl(" << PrintExpr(op->args[1]) << ", " << PrintExpr(op->args[2])
       << ", " << PrintExpr(op->args[3]) << ")";
  } else if (op->op.same_as(tl::shfl_xor_sync()) ||
             op->op.same_as(tirx::gpu_warp_shuffle_xor_op())) {
    ICHECK_GE(op->args.size(), 4U)
        << "tl.shfl_xor_sync expects <mask, value, lane_mask, width>.";
    os << "__shfl_xor(" << PrintExpr(op->args[1]) << ", "
       << PrintExpr(op->args[2]) << ", " << PrintExpr(op->args[3]) << ")";
  } else if (op->op.same_as(tl::shfl_down_sync()) ||
             op->op.same_as(tirx::gpu_warp_shuffle_down_op())) {
    ICHECK_GE(op->args.size(), 4U)
        << "tl.shfl_down_sync expects <mask, value, delta, width>.";
    os << "__shfl_down(" << PrintExpr(op->args[1]) << ", "
       << PrintExpr(op->args[2]) << ", " << PrintExpr(op->args[3]) << ")";
  } else if (op->op.same_as(tl::shfl_up_sync()) ||
             op->op.same_as(tirx::gpu_warp_shuffle_up_op())) {
    ICHECK_GE(op->args.size(), 4U)
        << "tl.shfl_up_sync expects <mask, value, delta, width>.";
    os << "__shfl_up(" << PrintExpr(op->args[1]) << ", "
       << PrintExpr(op->args[2]) << ", " << PrintExpr(op->args[3]) << ")";
  } else if (op->op.same_as(tl::match_any_sync()) ||
             op->op.same_as(tl::match_all_sync())) {
    LOG(FATAL) << "tl." << op->op << " is not supported on HIP: the "
               << "__match_{any,all}_sync primitives have no HIP equivalent.";
  } else if (op->op.same_as(tl::add2()) || op->op.same_as(tl::sub2()) ||
             op->op.same_as(tl::mul2()) || op->op.same_as(tl::fma2()) ||
             op->op.same_as(tl::max2()) || op->op.same_as(tl::min2()) ||
             op->op.same_as(tl::abs2())) {
    std::string op_name;
    if (op->op.same_as(tl::add2()))
      op_name = "add2";
    else if (op->op.same_as(tl::sub2()))
      op_name = "sub2";
    else if (op->op.same_as(tl::mul2()))
      op_name = "mul2";
    else if (op->op.same_as(tl::fma2()))
      op_name = "fma2";
    else if (op->op.same_as(tl::max2()))
      op_name = "max2";
    else if (op->op.same_as(tl::min2()))
      op_name = "min2";
    else
      op_name = "abs2";

    os << "tl::" << op_name << "(";
    os << PrintExpr(op->args[0]);
    for (size_t i = 1; i < op->args.size(); ++i) {
      os << ", " << PrintExpr(op->args[i]);
    }
    os << ")";
  } else if (op->op.same_as(tl::ds_read_tr16_b64())) {
    ICHECK_EQ(op->args.size(), 1U)
        << "tl.ds_read_tr16_b64 expects one argument (smem_access_ptr).";
    os << "tl::ds_read_tr16_b64(" << PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::ds_read_tr8_b64())) {
    ICHECK_EQ(op->args.size(), 1U)
        << "tl.ds_read_tr8_b64 expects one argument (smem_access_ptr).";
    os << "tl::ds_read_tr8_b64(" << PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::__ldg())) {
    const TensorLoadObj *bl = op->args[0].as<TensorLoadObj>();
    ICHECK(bl != nullptr)
        << "T.__ldg expects a TensorLoad as the first argument.";
    ICHECK_EQ(bl->indices.size(), 1U)
        << "T.__ldg currently supports flattened 1D buffer accesses.";
    const VarObj *buffer = bl->source.as_or_throw<TensorVar>().get();
    PrimExpr base = bl->indices[0];
    auto buffer_ref =
        this->GetBufferRef(op->ty.as_or_throw<PrimType>(), buffer, base);
    os << buffer_ref;
  } else if (const auto *op_node = op->op.as<OpObj>();
             op_node != nullptr &&
             (op_node->name == "tir.tvm_fill_fragment" ||
              op_node->name == "tirx.gpu_fill_fragment")) {
    need_mma_h_ = true;
    ICHECK_EQ(op->args.size(), 6U);
    os << "nvcuda::wmma::fill_fragment(";
    this->PrintExpr(op->args[0], os);
    os << "[";
    this->PrintExpr(op->args[4], os);
    os << "], ";
    this->PrintExpr(op->args[5], os);
    os << ")";
  } else if (const auto *op_node = op->op.as<OpObj>();
             op_node != nullptr &&
             (op_node->name == "tir.tvm_load_matrix_sync" ||
              op_node->name == "tirx.gpu_load_matrix_sync")) {
    need_mma_h_ = true;
    ICHECK_EQ(op->args.size(), 8U);
    os << "nvcuda::wmma::load_matrix_sync(";
    this->PrintExpr(op->args[0], os);
    os << "[";
    this->PrintExpr(op->args[4], os);
    os << "], ";
    this->PrintExpr(op->args[5], os);
    os << ", ";
    this->PrintExpr(op->args[6], os);
    os << ")";
  } else if (const auto *op_node = op->op.as<OpObj>();
             op_node != nullptr &&
             (op_node->name == "tir.tvm_store_matrix_sync" ||
              op_node->name == "tirx.gpu_store_matrix_sync")) {
    need_mma_h_ = true;
    ICHECK_EQ(op->args.size(), 8U);
    os << "nvcuda::wmma::store_matrix_sync(";
    this->PrintExpr(op->args[5], os);
    os << ", ";
    this->PrintExpr(op->args[0], os);
    os << "[";
    this->PrintExpr(op->args[4], os);
    os << "], ";
    this->PrintExpr(op->args[6], os);
    if (const StringImmObj *str = op->args[7].as<StringImmObj>()) {
      os << ", nvcuda::wmma::mem_" << str->value;
    } else {
      LOG(FATAL) << "Invalid parameters";
    }
    os << ")";
  } else if (const auto *op_node = op->op.as<OpObj>();
             op_node != nullptr && (op_node->name == "tir.tvm_mma_sync" ||
                                    op_node->name == "tirx.gpu_mma_sync")) {
    need_mma_h_ = true;
    ICHECK_EQ(op->args.size(), 8U);
    os << "nvcuda::wmma::mma_sync(";
    for (int i = 0; i < 4; ++i) {
      this->PrintExpr(op->args[i * 2], os);
      os << "[";
      this->PrintExpr(op->args[i * 2 + 1], os);
      os << "]" << ((i < 3) ? ", " : ")");
    }
  } else if (const auto *op_node = op->op.as<OpObj>();
             op_node != nullptr && (op_node->name == "tir.tvm_bmma_sync" ||
                                    op_node->name == "tirx.gpu_bmma_sync")) {
    need_mma_h_ = true;
    ICHECK_EQ(op->args.size(), 8U);
    os << "nvcuda::wmma::bmma_sync(";
    for (int i = 0; i < 4; ++i) {
      this->PrintExpr(op->args[i * 2], os);
      os << "[";
      this->PrintExpr(op->args[i * 2 + 1], os);
      os << "]" << ((i < 3) ? ", " : ")");
    }
  } else if (op->op.same_as(tl::tvm_mfma())) {
    ICHECK(op->args.size() == 12U)
        << "Invalid number of arguments for tvm_mfma";
    std::string prefix = GetStringImmArg(op->args[0]);
    std::string A_layout = GetStringImmArg(op->args[1]);
    std::string B_layout = GetStringImmArg(op->args[2]);
    std::string A_dtype = GetStringImmArg(op->args[3]);
    std::string B_dtype = GetStringImmArg(op->args[4]);
    std::string C_dtype = GetStringImmArg(op->args[5]);
    std::string a_ref = this->PrintExpr(op->args[6]);
    std::string a_bias = this->PrintExpr(op->args[7]);
    std::string b_ref = this->PrintExpr(op->args[8]);
    std::string b_bias = this->PrintExpr(op->args[9]);
    std::string c_ref = this->PrintExpr(op->args[10]);
    std::string c_bias = this->PrintExpr(op->args[11]);
    ICHECK(A_layout == "row" || B_layout == "row")
        << "Matrix core only support row major";
    std::unordered_map<std::string, std::string> dtype_map = {
        {"int8", "char"},
        {"int32", "int"},
        {"int8x4", "int32_t"},
        {"int8x8", "int64_t"},
        {"int8x16", "int32x4"},
        {"int32x4", "int32x4"},
        {"int32x16", "int32x16"},
        {"float16", "half"},
        {"float32", "float"},
        {"float64", "double"},
        {"float16x4", "float16x4"},
        {"float16x8", "float16x8"},
        {"bfloat16x4", "bfloat16x4_vec"},
        {"bfloat16x8", "bfloat16x8_vec"},
        {"float32x4", "float32x4"},
        {"float8_e4m3x4", "fp8_e4_4_t"},
        {"float8_e4m3fnuzx4", "fp8_e4_4_t"},
        {"float8_e4m3fnx4", "fp8_e4_4_t"},
        {"float8_e4m3x8", "long"},
        {"float8_e4m3fnuzx8", "long"},
        {"float8_e4m3fnx8", "long"},
        {"float8_e5m2fnuzx4", "fp8_e5_4_t"},
        {"float8_e5m2fnuzx8", "long"},
        {"float8_e5m2x4", "fp8_e5_4_t"},
        {"float8_e5m2x8", "long"},
        {"float32x16", "float32x16"},
        {"float32x32", "float32x32"}};
    std::string call_mfma_code = R"({
      *((({C_dtype}*){c_ref}) + {c_bias}) = {mfma_buildin}(*((({A_dtype}*){a_ref}) + {a_bias}),
                    *((({B_dtype}*){b_ref}) + {b_bias}),
                    *((({C_dtype}*){c_ref}) + {c_bias}), 0, 0, 0);
    })";
    std::string mfma_buildin = "__builtin_amdgcn_mfma_" + prefix;
    Replacer replacer;

    replacer.register_rule("{mfma_buildin}", mfma_buildin);
    replacer.register_rule("{A_dtype}", dtype_map[A_dtype]);
    replacer.register_rule("{B_dtype}", dtype_map[B_dtype]);
    replacer.register_rule("{C_dtype}", dtype_map[C_dtype]);
    replacer.register_rule("{a_ref}", a_ref);
    replacer.register_rule("{a_bias}", a_bias);
    replacer.register_rule("{b_ref}", b_ref);
    replacer.register_rule("{b_bias}", b_bias);
    replacer.register_rule("{c_ref}", c_ref);
    replacer.register_rule("{c_bias}", c_bias);
    os << replacer.rewrite(call_mfma_code);
  } else if (op->op.same_as(tl::tvm_rdna_wmma())) {
    ICHECK(op->args.size() == 12U) << "tvm_rdna_wmma expects 12 arguments";
    std::string shape = GetStringImmArg(op->args[0]);
    std::string A_layout = GetStringImmArg(op->args[1]);
    std::string B_layout = GetStringImmArg(op->args[2]);
    std::string A_dtype = GetStringImmArg(op->args[3]);
    std::string B_dtype = GetStringImmArg(op->args[4]);
    std::string C_dtype = GetStringImmArg(op->args[5]);
    std::string a_ref = this->PrintExpr(op->args[6]);
    std::string a_bias = this->PrintExpr(op->args[7]);
    std::string b_ref = this->PrintExpr(op->args[8]);
    std::string b_bias = this->PrintExpr(op->args[9]);
    std::string c_ref = this->PrintExpr(op->args[10]);
    std::string c_bias = this->PrintExpr(op->args[11]);
    (void)A_layout;
    (void)B_layout;
    (void)A_dtype;
    (void)B_dtype;
    (void)C_dtype;

    ICHECK(current_target_.has_value())
        << "CodeGenTileLangHIP target is not set";
    int rdna_gen = tvm::tl::TargetGetRDNAGeneration(current_target_.value());
    ICHECK(rdna_gen == 11 || rdna_gen == 12)
        << "Unsupported RDNA target for WMMA: " << current_target_.value()->str();

    std::string wmma_builtin = "__builtin_amdgcn_wmma_" + shape;

    int ab_half_elems = 16;
    std::string ab_vec_typedef = "tl_v16f16";
    if (rdna_gen == 12) {
      wmma_builtin += "_gfx12";
      ab_half_elems = 8;
      ab_vec_typedef = "tl_v8f16";
    }

    std::string call_wmma_code = R"({
      typedef __attribute__((__vector_size__({ab_half_elems} * sizeof(__fp16)))) __fp16 {ab_vec_typedef};
      typedef __attribute__((__vector_size__(8 * sizeof(float)))) float tl_v8f32;
      *((tl_v8f32*){c_ref} + {c_bias}) = {wmma_builtin}(
          *(({ab_vec_typedef}*){a_ref} + {a_bias}),
          *(({ab_vec_typedef}*){b_ref} + {b_bias}),
          *((tl_v8f32*){c_ref} + {c_bias}));
    })";
    Replacer wmma_replacer;
    wmma_replacer.register_rule("{wmma_builtin}", wmma_builtin);
    wmma_replacer.register_rule("{ab_half_elems}",
                                std::to_string(ab_half_elems));
    wmma_replacer.register_rule("{ab_vec_typedef}", ab_vec_typedef);
    wmma_replacer.register_rule("{a_ref}", a_ref);
    wmma_replacer.register_rule("{a_bias}", a_bias);
    wmma_replacer.register_rule("{b_ref}", b_ref);
    wmma_replacer.register_rule("{b_bias}", b_bias);
    wmma_replacer.register_rule("{c_ref}", c_ref);
    wmma_replacer.register_rule("{c_bias}", c_bias);
    os << wmma_replacer.rewrite(call_wmma_code);
  } else if (op->op.same_as(tirx::gpu_thread_return_op())) {
    os << "return";
  } else if (op->op.same_as(tl::loop_break())) {
    this->PrintIndent();
    this->stream << "break;\n";
  } else if (op->op.same_as(tl::no_set_max_nreg())) {
    return;
  } else if (op->op.same_as(tl::annotate_producer_reg_dealloc()) ||
             op->op.same_as(tl::annotate_consumer_reg_alloc())) {
    return;
  } else if (op->op.same_as(tl::warp_reduce_sum())) {
    os << "tl::warp_reduce_sum(" << PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::warp_reduce_max())) {
    os << "tl::warp_reduce_max(" << PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::warp_reduce_min())) {
    os << "tl::warp_reduce_min(" << PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::warp_reduce_bitand())) {
    os << "tl::warp_reduce_bitand(" << PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::warp_reduce_bitor())) {
    os << "tl::warp_reduce_bitor(" << PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::atomic_add_elem_op())) {
    std::string dst_ptr = PrintExpr(op->args[0]);
    std::string src_value = PrintExpr(op->args[1]);
    this->PrintIndent();
    this->stream << "AtomicAdd(" << dst_ptr << ", " << src_value;
    if (op->args.size() > 2) {
      this->stream << ", " << PrintExpr(op->args[2]);
    }
    this->stream << ");\n";
  } else if (op->op.same_as(tl::atomic_add_ret_elem_op())) {
    os << "AtomicAddRet(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]);
    if (op->args.size() > 2) {
      os << ", " << PrintExpr(op->args[2]);
    }
    os << ")";
  } else if (op->op.same_as(tl::atomic_addx2_elem_op())) {
    std::string dst_ptr = PrintExpr(op->args[0]);
    std::string src_ptr = PrintExpr(op->args[1]);
    this->PrintIndent();
    this->stream << "AtomicAddx2(" << dst_ptr << ", " << src_ptr;
    if (op->args.size() > 2) {
      this->stream << ", " << PrintExpr(op->args[2]);
    }
    this->stream << ");\n";
  } else if (op->op.same_as(tl::atomic_addx2_ret_elem_op())) {
    os << "AtomicAddx2Ret(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]);
    if (op->args.size() > 2) {
      os << ", " << PrintExpr(op->args[2]);
    }
    os << ")";
  } else if (op->op.same_as(tl::atomic_addx4_elem_op())) {
    std::string dst_ptr = PrintExpr(op->args[0]);
    std::string src_ptr = PrintExpr(op->args[1]);
    this->PrintIndent();
    this->stream << "AtomicAddx4(" << dst_ptr << ", " << src_ptr;
    if (op->args.size() > 2) {
      this->stream << ", " << PrintExpr(op->args[2]);
    }
    this->stream << ");\n";
  } else if (op->op.same_as(tl::atomic_addx4_ret_elem_op())) {
    os << "AtomicAddx4Ret(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]);
    if (op->args.size() > 2) {
      os << ", " << PrintExpr(op->args[2]);
    }
    os << ")";
  } else if (op->op.same_as(tl::atomic_load_elem_op())) {
    os << "AtomicLoad(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]) << ")";
  } else if (op->op.same_as(tl::atomic_store_elem_op())) {
    std::string dst_ptr = PrintExpr(op->args[0]);
    std::string value = PrintExpr(op->args[1]);
    std::string memory_order = PrintExpr(op->args[2]);
    this->PrintIndent();
    this->stream << "AtomicStore(" << dst_ptr << ", " << value << ", "
                 << memory_order << ");\n";
  } else if (op->op.same_as(tl::atomic_or_elem_op())) {
    std::string dst_ptr = PrintExpr(op->args[0]);
    std::string src_value = PrintExpr(op->args[1]);
    this->PrintIndent();
    this->stream << "AtomicOr(" << dst_ptr << ", " << src_value;
    if (op->args.size() > 2) {
      this->stream << ", " << PrintExpr(op->args[2]);
    }
    this->stream << ");\n";
  } else if (op->op.same_as(tl::atomic_max_elem_op())) {
    std::string dst_ptr = PrintExpr(op->args[0]);
    std::string src_value = PrintExpr(op->args[1]);
    this->PrintIndent();
    this->stream << "AtomicMax(" << dst_ptr << ", " << src_value;
    if (op->args.size() > 2) {
      this->stream << ", " << PrintExpr(op->args[2]);
    }
    this->stream << ");\n";
  } else if (op->op.same_as(tl::atomic_max_ret_elem_op())) {
    os << "AtomicMaxRet(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]);
    if (op->args.size() > 2) {
      os << ", " << PrintExpr(op->args[2]);
    }
    os << ")";
  } else if (op->op.same_as(tl::atomic_min_elem_op())) {
    std::string dst_ptr = PrintExpr(op->args[0]);
    std::string src_value = PrintExpr(op->args[1]);
    this->PrintIndent();
    this->stream << "AtomicMin(" << dst_ptr << ", " << src_value;
    if (op->args.size() > 2) {
      this->stream << ", " << PrintExpr(op->args[2]);
    }
    this->stream << ");\n";
  } else if (op->op.same_as(tl::atomic_min_ret_elem_op())) {
    os << "AtomicMinRet(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]);
    if (op->args.size() > 2) {
      os << ", " << PrintExpr(op->args[2]);
    }
    os << ")";
  } else {
    CodeGenC::Dispatch_(op, os);
  }
}

void CodeGenTileLangHIP::Dispatch_(const AssertStmtObj *op) {
  std::string cond = PrintExpr(op->condition);
  this->PrintIndent();
  if (op->message_parts.empty()) {
    stream << "device_assert(" << cond << ");\n";
    return;
  }
  std::string joined_msg;
  for (const auto &part : op->message_parts) {
    joined_msg += static_cast<std::string>(part->value);
  }
  stream << "device_assert_with_msg(" << cond << ", ";
  PrintEscapedCString(joined_msg, stream);
  stream << ");\n";
}

void CodeGenTileLangHIP::Dispatch_(const EvaluateObj *op) {
  if (auto value = op->value.as<PrimExpr>();
      value && prim::IsConstInt(value.value())) {
    return;
  }
  const CallObj *call = op->value.as<CallObj>();
  if (call && call->op.same_as(tvm::tl::device_assert())) {
    std::string cond = PrintExpr(call->args[0]);
    this->PrintIndent();
    stream << "device_assert(" << cond << ");\n";
  } else if (call && call->op.same_as(tvm::tl::device_assert_with_msg())) {
    std::string cond = PrintExpr(call->args[0]);
    std::string msg_expr = PrintExpr(call->args[1]);
    this->PrintIndent();
    stream << "device_assert_with_msg(" << cond << ", " << msg_expr << ");\n";
  } else {
    CodeGenC::Dispatch_(op);
  }
}

void CodeGenTileLangHIP::Dispatch_(const RegionStmtObj *op) {
  if (op->op.same_as(tl::region_op::lexical_alloc_scope())) {
    PrintIndent();
    stream << "{\n";
    int scope = BeginScope();
    PrintStmt(op->body);
    EndScope(scope);
    PrintIndent();
    stream << "}\n";
    return;
  }

  ffi::Map<Var, ffi::String> saved_dtype_tags;
  bool updated_dtype_tags = false;
  if (op->attrs.defined()) {
    const auto &dict = op->attrs->dict;
    if (auto tags_val = dict.Get(tl::kDtypeTagsAttr)) {
      if (auto tags = tags_val.value().try_cast<ffi::Map<Var, ffi::String>>()) {
        saved_dtype_tags = dtype_tags_;
        updated_dtype_tags = true;
        for (const auto &[k, v] : tags.value()) {
          dtype_tags_.Set(k, v);
        }
      }
    }
    if (auto swizzle_val = dict.Get("threadblock_swizzle_pattern")) {
      std::string func_name;
      int panel_size = 0;
      if (const auto *tup = swizzle_val.value().as<TupleObj>();
          tup && tup->fields.size() >= 2U) {
        const auto *name_node = tup->fields[0].as<StringImmObj>();
        const auto *size_node = tup->fields[1].as<IntImmObj>();
        ICHECK(name_node && size_node)
            << "threadblock_swizzle_pattern expects Tuple(device_func, "
               "panel_size)";
        func_name = static_cast<std::string>(name_node->value);
        panel_size = static_cast<int>(tl::IntImmVal(size_node));
      } else if (auto arr = swizzle_val.value().try_cast<ffi::Array<ffi::Any>>();
                 arr.has_value() && arr.value().size() >= 2U) {
        if (const auto *s = arr.value()[0].as<StringImmObj>()) {
          func_name = static_cast<std::string>(s->value);
        } else if (auto s = arr.value()[0].try_cast<ffi::String>()) {
          func_name = static_cast<std::string>(s.value());
        }
        if (auto sz = TryExtractIntAny(arr.value()[1])) {
          panel_size = static_cast<int>(*sz);
        }
      } else if (const auto *call = swizzle_val.value().as<CallObj>();
                 call && call->args.size() >= 2U) {
        const auto *name_node = call->args[0].as<StringImmObj>();
        const auto *size_node = call->args[1].as<IntImmObj>();
        ICHECK(name_node && size_node)
            << "threadblock_swizzle_pattern expects (device_func, panel_size)";
        func_name = static_cast<std::string>(name_node->value);
        panel_size = static_cast<int>(tl::IntImmVal(size_node));
      }
      ICHECK(!func_name.empty() && panel_size > 0)
          << "threadblock_swizzle_pattern: failed to extract func_name and "
             "panel_size";
      ICHECK(func_name == "rasterization2DRow" ||
             func_name == "rasterization2DColumn")
          << "threadblock swizzle pattern `" << func_name
          << "` is not supported by the ROCm backend";
      this->PrintIndent();
      this->stream << "const dim3 blockIdx = tl::" << func_name << "<"
                   << panel_size << ">();\n";
      this->PrintStmt(op->body);
      if (updated_dtype_tags) {
        dtype_tags_ = std::move(saved_dtype_tags);
      }
      return;
    }
  }

  CodeGenC::Dispatch_(op);
  if (updated_dtype_tags) {
    dtype_tags_ = std::move(saved_dtype_tags);
  }
}

void CodeGenTileLangHIP::Dispatch_(const BindObj *op) {
  if (const auto *call = op->value.as<CallObj>()) {
    if (call->op.same_as(tirx::alloc_tensor_op())) {
      DispatchAllocTensorHIP_(op, call);
      return;
    }
    if (call->op.same_as(tirx::decl_tensor_op())) {
      DispatchDeclTensorHIP_(op, call);
      return;
    }
  }
  CodeGenC::Dispatch_(op);
}

void CodeGenTileLangHIP::DispatchDeclTensorHIP_(const BindObj *op,
                                                const CallObj *buffer_call) {
  Expr data = buffer_call->args[0];
  const VarObj *source = data.as<VarObj>();
  if (const auto *dcall = data.as<CallObj>();
      dcall && dcall->op.same_as(tirx::tensor_data_ptr_op()) &&
      dcall->args.size() == 1U) {
    source = dcall->args[0].as<VarObj>();
  }
  if (source != nullptr) {
    Var src_var = GetRef<Var>(source);
    if (auto it = fp4_packed_buffers_.find(src_var);
        it != fp4_packed_buffers_.end()) {
      fp4_packed_buffers_[op->var] = it->second;
    }
    if (auto tag = tl::GetTensorDtypeTag(dtype_tags_, src_var)) {
      dtype_tags_.Set(op->var, tag.value());
    }
  }
  CodeGenC::DispatchDeclTensor(op, buffer_call);
}

void CodeGenTileLangHIP::DispatchAllocTensorHIP_(const BindObj *op,
                                                 const CallObj *buffer_call) {
  TensorType tensor_ty = buffer_call->ty_args[0].as_or_throw<TensorType>();
  TensorVar buffer_var = op->var.as_or_throw<TensorVar>();
  const VarObj *buffer = buffer_var.get();
  std::string vid = AllocVarID(buffer);

  this->PrintIndent();
  runtime::MemoryScope mem_scope = tensor_ty->scope;
  std::string scope = std::string(mem_scope.name());
  alloc_storage_scope_[buffer] = mem_scope;
  PrimType dtype = tensor_ty->dtype;

  // FP4 scalar local buffers use packed storage (2 elements per byte).
  bool is_fp4_scalar_local =
      IsFloat4E2M1FN(dtype) && dtype.IsScalar() && scope == "local";

  if (!is_fp4_scalar_local) {
    PrintStorageScope(mem_scope, stream);
    PrintType(dtype, stream);
  }

  if (scope == "shared.dyn") {
    stream << ' ' << vid << "[];\n";
  } else {
    auto opt_size = tensor_ty->ConstantAllocationSize();
    ICHECK(opt_size.has_value() && opt_size.value() > 0)
        << "Can only handle constant size stack allocation for now";
    size_t constant_size = static_cast<size_t>(opt_size.value());

    if (scope == "shared") {
      if (IsFloat4E2M1FN(dtype) && dtype.IsScalar()) {
        constant_size = (constant_size + 1) / 2;
      } else if (dtype == PrimType::Int(4) || dtype == PrimType::UInt(4) ||
                 dtype == PrimType::Int(1)) {
        size_t elements_per_storage_word = 32 / dtype.bits();
        constant_size = (constant_size + elements_per_storage_word - 1) /
                        elements_per_storage_word;
      }
    }

    if (is_fp4_scalar_local) {
      enable_fp4_ = true;
      auto vid_packed = vid + "_packed";
      stream << "fp4_e2_2_t " << vid_packed << '[' << (constant_size + 1) / 2
             << "];\n";
      fp4_packed_buffers_[buffer_var] = vid_packed;
    } else if (scope == "local.var") {
      PrimExpr init = tl::MakeZero(dtype);
      auto annos = tl::GetCallAnnotations(buffer_call);
      ffi::Optional<PrimExpr> user_init_opt;
      if (auto val = annos.Get(tl::attr::kLocalVarInit)) {
        user_init_opt = val.value().as_or_throw<PrimExpr>();
      } else if (auto val = local_var_init_map_.Get(buffer_var)) {
        user_init_opt = val.value();
      }
      if (user_init_opt.has_value()) {
        PrimExpr user_init = user_init_opt.value();
        if (!user_init.ty().IsVoid() && user_init.ty() != dtype) {
          user_init = prim::Cast(dtype, user_init);
        }
        init = user_init;
      }
      stream << ' ' << vid << " = " << PrintExpr(init) << ";\n";
    } else {
      stream << ' ' << vid << '[' << constant_size << "];\n";
    }
  }

  auto annos = tl::GetCallAnnotations(buffer_call);
  if (annos.count(tvm::tirx::attr::kVolatile.name)) {
    MarkVolatile(buffer);
  }
  RegisterHandleType(buffer, dtype);
}

void CodeGenTileLangHIP::Dispatch_(const TensorStoreObj *op) {
  ICHECK_EQ(op->indices.size(), 1) << "Store to non-flat memory not supported.";

  PrimType value_dtype = op->value.ty();
  TensorVar buffer_tvar = op->dest.as_or_throw<TensorVar>();
  PrimType element_dtype = buffer_tvar.dtype();

  if (IsFloat4E2M1FN(element_dtype) && element_dtype.IsScalar() &&
      value_dtype.IsScalar()) {
    std::string idx_str = PrintExpr(op->indices[0]);
    std::string value = this->PrintExpr(op->value);
    this->PrintIndent();
    auto packed_it = fp4_packed_buffers_.find(buffer_tvar);
    if (packed_it != fp4_packed_buffers_.end()) {
      stream << "tl_fp4_packed_store(" << packed_it->second << ", " << idx_str
             << ", " << value << ");\n";
    } else {
      stream << "tl_fp4_packed_store((fp4_e2_2_t*)"
             << GetVarID(buffer_tvar.get()) << ", " << idx_str << ", " << value
             << ");\n";
    }
    return;
  }

  CodeGenC::Dispatch_(op);
}

void CodeGenTileLangHIP::Dispatch_(const prim::RampObj *op, std::ostream &os) {
  PrimType op_ty = op->ty.as_or_throw<PrimType>();
  int lanes = static_cast<int>(GetIntImmArg(op->lanes));
  ICHECK_LE(lanes, 4)
      << "ValueError: Ramp of more than 4 lanes is not allowed.";
  os << "(make_";
  PrintType(op_ty, os);
  os << "(";
  for (int i = 0; i < lanes; i++) {
    os << "(" << PrintExpr(op->base) << ")"
       << "+(" << PrintExpr(op->stride) << "*" << i << ")";
    if (i != lanes - 1)
      os << ", ";
  }
  os << "))";
}

void CodeGenTileLangHIP::Dispatch_(const prim::BroadcastObj *op,
                                   std::ostream &os) { // NOLINT(*)
  PrimType op_ty = op->ty.as_or_throw<PrimType>();
  int lanes = static_cast<int>(GetIntImmArg(op->lanes));
  if ((IsInt(op_ty) || IsUInt(op_ty)) && op_ty.bits() == 8 && lanes == 4) {
    auto p = tl::AsConstInt(op->value);
    if (!p.has_value()) {
      ICHECK(tvm::SideEffect(op->value) <= CallEffectKind::kReadState)
          << "Cannot broadcast an effectful 8-bit value";
      std::string value = SSAGetID(PrintExpr(op->value), op->value->ty);
      os << "(int)((((unsigned int)(" << value << ")) & 255u) * 0x01010101u)";
      return;
    }
    int64_t v = *p & 0xFF;
    v = (v << 24) | (v << 16) | (v << 8) | v;
    if (IsUInt(op_ty)) {
      os << "(uint)" << v;
    } else {
      os << "(int)" << v;
    }
    return;
  }

  if (IsFloat16(op_ty)) {
    std::string v = PrintExpr(op->value);
    os << "make_";
    PrintType(op_ty, os);
    os << '(';
    for (int i = 0; i < lanes / 2; ++i) {
      if (i != 0)
        os << ", ";
      os << "__pack_half2(" << v << ", " << v << ")";
    }
    os << ')';
    return;
  }

  if (IsBFloat16(op_ty)) {
    std::string v = PrintExpr(op->value);
    os << "make_";
    PrintType(op_ty, os);
    os << '(';
    for (int i = 0; i < lanes / 2; ++i) {
      if (i != 0)
        os << ", ";
      os << "__pack_bfloat162(" << v << ", " << v << ")";
    }
    os << ')';
    return;
  }

  if (IsFloat(op_ty) && op_ty.bits() == 32 && op_ty.lanes() == 8) {
    std::string v = PrintExpr(op->value);
    os << "make_ulonglong4(";
    for (int i = 0; i < 4; ++i) {
      if (i != 0)
        os << ", ";
      os << "([&]{ union { float2 f; unsigned long long u; } _tmp;"
         << " _tmp.f = make_float2(" << v << ", " << v
         << "); return _tmp.u; }())";
    }
    os << ')';
    return;
  }

  if (IsFloat(op_ty) && op_ty.bits() == 32 &&
      (op_ty.lanes() == 16 || op_ty.lanes() == 32)) {
    std::string v = PrintExpr(op->value);
    os << "(float32x" << op_ty.lanes() << "){";
    for (int i = 0; i < op_ty.lanes(); ++i) {
      if (i != 0)
        os << ", ";
      os << v;
    }
    os << "}";
    return;
  }

  if (IsBFloat16(op_ty) && op_ty.lanes() == 16) {
    std::string v = PrintExpr(op->value);
    os << "bfloat16x16{";
    for (int i = 0; i < 16; ++i) {
      if (i != 0)
        os << ", ";
      os << v;
    }
    os << "}";
    return;
  }

  if ((IsInt(op_ty) || IsUInt(op_ty)) && op_ty.bits() == 4) {
    bool fail = false;
    auto p = tl::AsConstInt(op->value);
    ICHECK(p.has_value());
    int64_t v = *p & 0xF;

    if (lanes == 4) {
      v = (v << 12) | (v << 8) | (v << 4) | v;
      if (IsUInt(op_ty)) {
        os << "(uint16_t)" << v;
      } else {
        os << "(int16_t)" << v;
      }
    } else {
      v = (v << 28) | (v << 24) | (v << 20) | (v << 16) | (v << 12) | (v << 8) |
          (v << 4) | v;
      if (lanes == 8) {
        if (IsUInt(op_ty)) {
          os << "(uint)" << v;
        } else {
          os << "(int)" << v;
        }
      } else if (lanes == 16 || lanes == 32) {
        os << "make_";
        PrintType(op_ty, os);
        os << '(';
        for (int i = 0; i < lanes / 8; ++i) {
          if (i != 0)
            os << ", ";
          if (IsUInt(op_ty)) {
            os << "(uint)" << v;
          } else {
            os << "(int)" << v;
          }
        }
        os << ')';
      } else {
        fail = true;
      }
    }

    if (!fail) {
      return;
    }
  }

  std::string v = PrintExpr(op->value);
  os << "make_";
  PrintType(op_ty, os);
  os << '(';
  for (int i = 0; i < lanes; ++i) {
    if (i != 0)
      os << ", ";
    os << v;
  }
  os << ')';
}

inline void PrintConst(const FloatImmObj *op, std::ostream &os,
                       CodeGenTileLangHIP *p) { // NOLINT(*)
  PrimType op_ty = op->ty.as_or_throw<PrimType>();
  if (IsBFloat16(op_ty)) {
    os << "bfloat16_t(";
    FloatImm const_f32(PrimType::Float(32), op->value);
    PrintConst(const_f32.get(), os, p);
    os << ')';
    return;
  } else if (IsFloat8E4M3FNUZ(op_ty) || IsFloat8E4M3(op_ty) ||
             IsFloat8E4M3FN(op_ty)) {
    os << "fp8_e4_t(";
    FloatImm const_f32(PrimType::Float(32), op->value);
    PrintConst(const_f32.get(), os, p);
    os << ')';
    return;
  } else if (IsFloat8E5M2FNUZ(op_ty) || IsFloat8E5M2(op_ty)) {
    os << "fp8_e5_t(";
    FloatImm const_f32(PrimType::Float(32), op->value);
    PrintConst(const_f32.get(), os, p);
    os << ')';
    return;
  } else if (IsFloat8E8M0FNU(op_ty)) {
    os << "fp8_e8_t(";
    FloatImm const_f32(PrimType::Float(32), op->value);
    PrintConst(const_f32.get(), os, p);
    os << ')';
    return;
  } else if (IsFloat4E2M1FN(op_ty)) {
    os << "__tl_float_to_fp4(";
    FloatImm const_f32(PrimType::Float(32), op->value);
    PrintConst(const_f32.get(), os, p);
    os << ')';
    return;
  }
  // Type code is kFloat
  switch (op_ty.bits()) {
  case 64:
  case 32: {
    std::ostringstream temp;
    if (std::isinf(op->value)) {
      if (op->value < 0) {
        temp << "-";
      }
      temp << ((op_ty.bits() == 32) ? "HUGE_VALF" : "HUGE_VAL");
    } else if (std::isnan(op->value)) {
      temp << "NAN";
    } else {
      temp << std::scientific << op->value;
      if (op_ty.bits() == 32)
        temp << 'f';
    }
    p->MarkConst(temp.str());
    os << temp.str();
    break;
  }
  case 16: {
    os << "half_t(";
    FloatImm const_f32(PrimType::Float(32), op->value);
    PrintConst(const_f32.get(), os, p);
    os << ')';
    break;
  }
  default:
    LOG(FATAL) << "Bad bit-width for float: " << op_ty << "\n";
  }
}

void CodeGenTileLangHIP::Dispatch_(const FloatImmObj *op,
                                   std::ostream &os) { // NOLINT(*)
  if (IsFloat4E2M1FN(op->ty.as_or_throw<PrimType>())) {
    enable_fp4_ = true;
  }
  PrintConst(op, os, this);
}

void CodeGenTileLangHIP::HandleVolatileLoads(const std::string &value,
                                             const TensorLoadObj *op,
                                             std::ostream &os) {
  PrimType op_ty = op->ty.as_or_throw<PrimType>();
  const VarObj *buf_var = op->source.as_or_throw<TensorVar>().get();
  if ((IsFloat16(op_ty) || IsBFloat16(op_ty)) && IsVolatile(buf_var)) {
    os << "(";
    PrintType(op_ty, os);
    os << ")(" << value << ")";
  } else {
    os << value;
  }
}

void CodeGenTileLangHIP::PrintVecElemLoadExpr(const PrimType &t, int i,
                                              const std::string &value,
                                              std::ostream &os) {
  ICHECK_GT(t.lanes(), 1);
  if (t.bits() == 8 && (IsInt(t) || IsUInt(t))) {
    if (!(t.lanes() == 2 || t.lanes() == 3)) {
      if (i != 0) {
        os << "|";
      }
      os << "((0x000000ff << " << i * 8 << ") & (" << value << " << " << i * 8
         << "))";
      return;
    }
  }

  if (IsFloat16(t)) {
    if (i == 0) {
      os << "make_";
      PrintType(t, os);
      os << '(';
    }
    if (i % 2 == 0) {
      os << "__pack_half2(" << value;
    } else {
      os << "," << value << ")";
      if (i != t.lanes() - 1) {
        os << ",";
      } else {
        os << ")";
      }
    }
    return;
  }

  if (IsBFloat16(t) && t.lanes() != 16) {
    if (i == 0) {
      os << "make_";
      PrintType(t, os);
      os << '(';
    }
    if (i % 2 == 0) {
      os << "__pack_bfloat162(" << value;
    } else {
      os << "," << value << ")";
      if (i != t.lanes() - 1) {
        os << ",";
      } else {
        os << ")";
      }
    }
    return;
  }

  if ((t.lanes() == 16 || t.lanes() == 32) && t.bits() == 32 && IsFloat(t)) {
    if (i == 0)
      os << "(float32x" << t.lanes() << "){";
    os << value;
    if (i != t.lanes() - 1)
      os << ",";
    else
      os << "}";
    return;
  }

  if (t.lanes() == 16 && IsBFloat16(t)) {
    if (i == 0)
      os << "bfloat16x16{";
    os << value;
    if (i != t.lanes() - 1)
      os << ",";
    else
      os << "}";
    return;
  }

  if (i == 0) {
    os << "make_";
    PrintType(t, os);
    os << "(";
  }
  os << value;
  if (i != t.lanes() - 1) {
    os << ",";
  } else {
    os << ")";
  }
}

void CodeGenTileLangHIP::PrintFunctionSignature(
    const ffi::String &function_name, const tirx::Function &func,
    std::ostream &os) {
  PrintFuncPrefix(os);
  this->PrintType(func->ret_type, os);
  this->PrintExtraAttrs(func, os);
  bool no_alias = func->HasNonzeroAttr(tirx::attr::kNoAlias.name);
  std::unordered_set<const VarObj *> non_restrict;
  if (auto opt = func->GetAttr<ffi::Array<Var>>(tl::attr::kNonRestrictParams)) {
    for (const Var &v : opt.value())
      non_restrict.insert(v.get());
  }
  std::unordered_set<int> ro_param_indices;
  if (func->attrs.defined()) {
    if (auto raw = func->attrs->dict.Get("tl.readonly_param_indices")) {
      if (auto arr = raw.value().try_cast<ffi::Array<ffi::Any>>()) {
        for (const auto &idx : arr.value()) {
          if (auto val = TryExtractIntAny(idx)) {
            ro_param_indices.insert(static_cast<int>(*val));
          }
        }
      }
    }
  }
  const runtime::MemoryScope grid_const_scope =
      runtime::MemoryScope::Get("grid_constant");
  os << " " << function_name << "(";
  for (size_t i = 0; i < func->params.size(); ++i) {
    Var v = func->params[i];
    std::string vid = AllocVarID(v.get());
    if (i > 0)
      os << ", ";
    const auto *ptr = v->ty.as<PtrTypeObj>();
    const auto *tt = v->ty.as<TensorTypeObj>();
    if (ptr && ptr->scope == grid_const_scope) {
      os << "__grid_constant__ const ";
      this->PrintType(ptr->element_type, os);
      os << ' ' << vid;
      continue;
    }
    if (ptr != nullptr || tt != nullptr) {
      auto it = alloc_storage_scope_.find(v.get());
      if (it != alloc_storage_scope_.end()) {
        PrintStorageScope(it->second, os);
      }
      if (ro_param_indices.count(static_cast<int>(i))) {
        os << "const ";
      }
      if (ptr != nullptr) {
        this->PrintType(v->ty, os);
        if (auto *prim = ptr->element_type.as<PrimTypeObj>()) {
          RegisterHandleType(v.get(), ffi::GetRef<PrimType>(prim));
        }
      } else {
        this->PrintType(tt->DataPtrType(), os);
        RegisterHandleType(v.get(), tt->dtype);
      }
      if (no_alias && !non_restrict.count(v.get())) {
        PrintRestrict(v, os);
      }
    } else {
      this->PrintType(v->ty, os);
    }
    os << ' ' << vid;
  }
  os << ")";

  for (const auto &param : func->params) {
    if (auto *ptr = param->ty.as<PtrTypeObj>()) {
      if (auto *prim = ptr->element_type.as<PrimTypeObj>()) {
        RegisterHandleType(param.get(), ffi::GetRef<PrimType>(prim));
      }
    } else if (auto *tt = param->ty.as<TensorTypeObj>()) {
      RegisterHandleType(param.get(), tt->dtype);
    }
  }
}

void CodeGenTileLangHIP::AddFunction(const GlobalVar &gvar,
                                     const tirx::Function &f) {
  CodeGenC::DeclareFunction(gvar, f);
  this->InitFuncState(f);
  ReserveKeywordsAsUnique_();

  auto global_symbol = f->GetAttr(tvm::attr::kGlobalSymbol);
  ICHECK(global_symbol)
      << "CodeGenC: Expect Function to have the global_symbol attribute";
  bool no_alias = f->HasNonzeroAttr(tirx::attr::kNoAlias.name);
  std::unordered_set<const VarObj *> non_restrict;
  if (auto opt = f->GetAttr<ffi::Array<Var>>(tl::attr::kNonRestrictParams)) {
    for (const Var &v : opt.value())
      non_restrict.insert(v.get());
  }
  std::unordered_set<int> ro_param_indices;
  if (f->attrs.defined()) {
    if (auto raw = f->attrs->dict.Get("tl.readonly_param_indices")) {
      if (auto arr = raw.value().try_cast<ffi::Array<ffi::Any>>()) {
        for (const auto &idx : arr.value()) {
          if (auto val = TryExtractIntAny(idx)) {
            ro_param_indices.insert(static_cast<int>(*val));
          }
        }
      }
    }
  }

  this->PrintFuncPrefix(stream);
  this->PrintType(f->ret_type, stream);
  this->PrintExtraAttrs(f, stream);
  const runtime::MemoryScope grid_const_scope =
      runtime::MemoryScope::Get("grid_constant");
  this->stream << " " << static_cast<std::string>(global_symbol.value()) << "(";

  for (size_t i = 0; i < f->params.size(); ++i) {
    Var v = f->params[i];
    std::string vid = AllocVarID(v.get());
    if (i != 0)
      stream << ", ";
    const auto *ptr = v->ty.as<PtrTypeObj>();
    const auto *tt = v->ty.as<TensorTypeObj>();
    if (ptr && ptr->scope == grid_const_scope) {
      stream << "__grid_constant__ const ";
      this->PrintType(ptr->element_type, stream);
      stream << ' ' << vid;
      continue;
    }
    if (ptr != nullptr || tt != nullptr) {
      auto it = alloc_storage_scope_.find(v.get());
      if (it != alloc_storage_scope_.end()) {
        PrintStorageScope(it->second, stream);
      }
      if (ro_param_indices.count(static_cast<int>(i))) {
        stream << "const ";
      }
      if (ptr != nullptr) {
        this->PrintType(v->ty, stream);
        if (auto *prim = ptr->element_type.as<PrimTypeObj>()) {
          RegisterHandleType(v.get(), ffi::GetRef<PrimType>(prim));
        }
      } else {
        this->PrintType(tt->DataPtrType(), stream);
        RegisterHandleType(v.get(), tt->dtype);
      }
      if (no_alias && !non_restrict.count(v.get())) {
        PrintRestrict(v, stream);
      }
    } else {
      this->PrintType(v->ty, stream);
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

} // namespace codegen
} // namespace tvm
