/*!
 * \file cuda/codegen/codegen_cutedsl.cc
 */

#include "codegen_cutedsl.h"

#include <tvm/ffi/cast.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/function.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/prim/pattern_match.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/sym/analyzer.h>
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
#include <unordered_map>
#include <utility>
#include <vector>

#include "backend/common/codegen/codegen_utils.h"
#include "cuda/codegen/ptx.h"
#include "cuda/op/builtin.h"
#include "op/builtin.h"
#include "op/operator.h"
#include "op/tl_ops.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include "transform/common/access_ptr_utils.h"
#include "transform/common/attr.h"

namespace tvm {
namespace codegen {

using namespace ffi;
namespace {

inline bool GetBoolAnnotation(const CallObj *op, const char *key) {
  auto annos = tl::GetCallAnnotations(op);
  if (auto val = annos.Get(key)) {
    if (auto n = TryExtractIntAny(val.value())) {
      return *n != 0;
    }
  }
  return false;
}

inline std::string GetCuTeTensorScopeName(
    const VarObj *var,
    const std::unordered_map<const VarObj *, runtime::MemoryScope>
        &alloc_storage_scope) {
  return GetTensorScopeName(var, alloc_storage_scope, "");
}

// Helper to check if a statement subtree contains a BreakObj.
class LoopBreakDetector : public tirx::StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  bool found = false;

  ffi::Optional<VisitInterrupt> Visit_(const BreakObj *op) final {
    (void)op;
    found = true;
    return VisitInterrupt();
  }

  ffi::Optional<VisitInterrupt> Visit_(const ForObj *op) final {
    // Don't recurse into nested for loops — their breaks are their own
    (void)op;
    return std::nullopt;
  }

  ffi::Optional<VisitInterrupt> Visit_(const WhileObj *op) final {
    (void)op;
    return std::nullopt;
  }
};

static bool ContainsLoopBreak(const Stmt &stmt) {
  auto det = ffi::make_object<LoopBreakDetector>();
  det->Visit(stmt);
  return det->found;
}

static bool IsThreadReturnEvaluate(const Stmt &stmt) {
  const auto *eval = stmt.as<EvaluateObj>();
  if (eval == nullptr) {
    return false;
  }
  const auto *call = eval->value.as<CallObj>();
  return call != nullptr && call->op.same_as(tirx::gpu_thread_return_op());
}

struct ConditionalThreadReturn {
  PrimExpr condition;
  std::optional<Stmt> pre_return;
};

std::optional<ConditionalThreadReturn>
GetConditionalThreadReturn(const Stmt &stmt) {
  const auto *if_node = stmt.as<IfObj>();
  if (if_node == nullptr || if_node->else_case.has_value()) {
    return std::nullopt;
  }
  const auto &seq = if_node->then_case->seq;
  if (!seq.empty() && IsThreadReturnEvaluate(seq[seq.size() - 1])) {
    if (seq.size() == 1U) {
      return ConditionalThreadReturn{if_node->condition, std::nullopt};
    }
    ffi::Array<Stmt> pre_return;
    for (size_t i = 0; i + 1 < seq.size(); ++i) {
      pre_return.push_back(seq[i]);
    }
    Stmt pre_return_stmt =
        pre_return.size() == 1U ? pre_return[0] : SeqStmt(pre_return);
    return ConditionalThreadReturn{if_node->condition, pre_return_stmt};
  }
  return std::nullopt;
}

// The threshold of the loop extent to use cutlass.range_constexpr
// Higher values would lead to DSLOptimizationWarning:
// This static loop has 128 iterations, which may be very slow to compile,
//  consider using `cutlass.range(..., unroll_full=True)` instead.
const int64_t LOOP_UNROLL_THRESHOLD = 64;

void ReplaceAll(std::string &str, const std::string &from,
                const std::string &to) {
  ICHECK(!from.empty()) << "ReplaceAll(): `from` must be non-empty";
  auto pos = str.find(from);
  while (pos != std::string::npos) {
    str.replace(pos, from.size(), to);
    pos = str.find(from, pos + to.size());
  }
}

} // namespace

CodeGenTileLangCuTeDSL::CodeGenTileLangCuTeDSL() {
  // Read fastmath configuration from current PassContext
  auto pass_ctx = tvm::transform::PassContext::Current();

  // Read tl.enable_fast_math config, default to false
  enable_fastmath_ =
      pass_ctx->GetConfig<bool>(tl::kEnableFastMath).value_or(false);
}

void CodeGenTileLangCuTeDSL::InitFuncState_(const tirx::Function &f) {
  raw_pointer_vars_.clear();
  zero_like_vars_.clear();
  unroll_factor_.clear();
  dtype_tags_ = {};
  local_var_init_map_ = {};
  rng_state_declared_ = false;
  cluster_dims_ = ExtractClusterDims(f);
  if (auto opt = f->GetAttr<ffi::Map<Var, ffi::String>>(tl::kDtypeTagsAttr)) {
    dtype_tags_ = opt.value();
  }
  if (auto opt = f->GetAttr<ffi::Map<Var, PrimExpr>>(tl::attr::kLocalVarInit)) {
    local_var_init_map_ = opt.value();
  }
  CodeGenTileLangPY::InitFuncState_(f);
}

bool CodeGenTileLangCuTeDSL::IsFloat4E2M1UnpackedVar_(const VarObj *var) const {
  if (var == nullptr || dtype_tags_.empty())
    return false;
  auto it = dtype_tags_.find(ffi::GetRef<Var>(var));
  return it != dtype_tags_.end() && (*it).second == tl::kFloat4E2M1UnpackedTag;
}

std::string CodeGenTileLangCuTeDSL::CanonicalizeFastmathFunctionName_(
    const std::string &func_name) const {
  static const std::unordered_map<std::string, std::string> kFastMathMap = {
      {"divf", "tl.divf"},
      {"exp", "tl.exp"},
      {"expf", "tl.exp"},
      {"exp2", "tl.exp2"},
      {"exp2f", "tl.exp2"},
      {"log", "tl.log"},
      {"logf", "tl.log"},
      {"log1p", "tl.log1p"},
      {"log1pf", "tl.log1p"},
      {"log2", "tl.log2"},
      {"log2f", "tl.log2"},
      {"log10", "tl.log10"},
      {"tan", "tl.tan"},
      {"cos", "tl.cos"},
      {"sin", "tl.sin"},
      {"sqrt", "tl.sqrt"},
      {"sqrtf", "tl.sqrt"},
      {"tanh", "tl.tanh"},
      {"tanhf", "tl.tanh"},
      {"ceil", "tl.ceil"},
      {"ceilf", "tl.ceil"},
      {"floor", "tl.floor"},
      {"floorf", "tl.floor"},
      {"rsqrt", "tl.rsqrt"},
      {"rsqrtf", "tl.rsqrt"},
      {"fabs", "tl.fabsf"},
      {"fabsf", "tl.fabsf"},
      {"copysign", "tl.copysignf"},
      {"copysignf", "tl.copysignf"},
      {"isfinite", "tl.isfinite"},
  };

  auto it = kFastMathMap.find(func_name);
  if (it != kFastMathMap.end()) {
    return it->second;
  }
  return "";
}

void CodeGenTileLangCuTeDSL::PrintFuncDecorator_(
    std::ostream &os) { // NOLINT(*)
  os << "@cute.kernel\n";
}

void CodeGenTileLangCuTeDSL::PreFunctionBody_(const tirx::Function &f) {
  (void)f;
  PrintIndent();
  stream << "threadIdx = tl.ThreadIdx()" << "\n";
  PrintIndent();
  stream << "blockIdx = tl.BlockIdx()" << "\n";
}

namespace {
std::string DTypeToString(const PrimType &t, bool is_fp4_unpacked = false) {
  if (is_fp4_unpacked) {
    return "tl.Float4E2M1FN_unpack";
  }
  ICHECK(t.IsScalar()) << "unsupported type " << t;

  if (t.IsVoid()) {
    return "void";
  }
  if (t == tl::CuTensorMapType()) {
    return "CUtensorMap";
  }

  int bits = t.bits();
  std::string elem_type;
  if (IsFloat(t)) {
    if (bits == 16 || bits == 32 || bits == 64) {
      elem_type = "Float" + std::to_string(bits);
    }
  } else if (IsBFloat16(t)) {
    elem_type = "BFloat16";
  } else if (IsFloat8(t)) {
    if (IsFloat8E3M4(t)) {
      // unsupported
    } else if (IsFloat8E4M3(t)) {
      elem_type =
          "Float8E4M3FN"; // Only Float8E4M3FN is supported at the moment
    } else if (IsFloat8E4M3B11FNUZ(t)) {
      // unsupported
    } else if (IsFloat8E4M3FN(t)) {
      elem_type = "Float8E4M3FN";
    } else if (IsFloat8E4M3FNUZ(t)) {
      // unsupported
    } else if (IsFloat8E5M2(t)) {
      elem_type = "Float8E5M2";
    } else if (IsFloat8E5M2FNUZ(t)) {
      // unsupported
    } else if (IsFloat8E8M0FNU(t)) {
      elem_type = "Float8E8M0FNU";
    }
  } else if (IsFloat6(t)) {
    if (IsFloat6E3M2FN(t)) {
      elem_type = "Float6E3M2FN";
    } else if (IsFloat6E2M3FN(t)) {
      elem_type = "Float6E2M3FN";
    }
  } else if (IsFloat4E2M1FN(t)) {
    elem_type = "Float4E2M1FN";
  } else if (IsBool(t)) {
    elem_type = "Boolean";
  } else if (IsUInt(t)) {
    if (bits == 8 || bits == 16 || bits == 32 || bits == 64 || bits == 128) {
      elem_type = "Uint" + std::to_string(bits);
    }
  } else if (IsInt(t)) {
    if (bits == 4 || bits == 8 || bits == 16 || bits == 32 || bits == 64 ||
        bits == 128) {
      elem_type = "Int" + std::to_string(bits);
    }
  }

  if (elem_type.empty()) {
    LOG(FATAL) << "Cannot convert type " << t << " to CuTeDSL type!";
  }

  return "cutlass." + elem_type;
}

// MLIR integers are signless, so CuTeDSL types a tensor built on a pointer to
// unsigned elements as signed, and its loads would sign-extend. Returns the
// `dtype=` argument that keeps an unsigned view unsigned, or "" if none is
// needed.
std::string UnsignedViewDType(const PrimType &t, bool is_fp4_unpacked = false) {
  if (is_fp4_unpacked || !IsUInt(t) || t.bits() < 8) {
    return "";
  }
  return ", dtype=" + DTypeToString(tl::ElementOf(t));
}
} // namespace

void CodeGenTileLangCuTeDSL::PrintType(const PrimType &t,
                                       std::ostream &os) { // NOLINT(*)
  ICHECK(t.IsScalar()) << "Should not print a non-scalar type in CuTeDSL: "
                       << t;
  os << DTypeToString(t);
}

static bool IsZeroLike(const PrimExpr &expr) {
  PrimExpr value = expr;
  if (const auto *cast = value.as<prim::CastObj>()) {
    value = cast->value;
  } else if (const auto *call = value.as<CallObj>();
             call && call->op.same_as(tl::tl_cast_op()) &&
             !call->args.empty()) {
    if (auto arg = call->args[0].as<PrimExpr>()) {
      value = arg.value();
    }
  }
  if (const auto *imm = value.as<IntImmObj>()) {
    return tl::IntImmVal(imm) == 0;
  }
  if (const auto *imm = value.as<FloatImmObj>()) {
    return imm->value == 0.0;
  }
  return false;
}

static bool EndsWithLoad(const std::string &s) {
  return s.size() >= 7 && s.compare(s.size() - 7, 7, ".load()") == 0;
}

static bool IsZeroTensorLike(
    const PrimExpr &expr,
    const std::unordered_set<const VarObj *> *zero_like_vars = nullptr) {
  PrimExpr value = expr;
  while (true) {
    if (const auto *cast = value.as<prim::CastObj>()) {
      value = cast->value;
      continue;
    }
    if (const auto *call = value.as<CallObj>();
        call && call->op.same_as(tl::tl_cast_op()) && !call->args.empty()) {
      if (auto arg = call->args[0].as<PrimExpr>()) {
        value = arg.value();
        continue;
      }
    }
    if (const auto *broadcast = value.as<prim::BroadcastObj>()) {
      value = broadcast->value;
      continue;
    }
    break;
  }
  if (const auto *var = value.as<VarObj>()) {
    return zero_like_vars != nullptr && zero_like_vars->count(var);
  }
  return IsZeroLike(value);
}

class BufferLoadDetector : public tirx::StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  bool found = false;

  ffi::Optional<VisitInterrupt> Visit_(const TensorLoadObj *op) final {
    (void)op;
    found = true;
    return VisitInterrupt();
  }
};

static bool ContainsBufferLoad(const PrimExpr &expr) {
  auto det = ffi::make_object<BufferLoadDetector>();
  det->Visit(expr);
  return det->found;
}

static bool IsCuTeDSLFP8(const PrimType &t) {
  return IsFloat8E4M3(t) || IsFloat8E4M3FN(t) || IsFloat8E5M2(t);
}

// CuTeDSL cannot lower arith ops on FP8 MLIR types, and no PTX instruction
// computes on e4m3/e5m2 registers before sm_100a, so FP8 arithmetic and
// comparisons go through tl.fp8_binary (packed f16x2 inline PTX).
static const char *FP8BinaryOpName(const std::string &opstr) {
  static const std::unordered_map<std::string, const char *> names = {
      {"+", "add"},      {"-", "sub"},      {"*", "mul"}, {"tl.divf", "div"},
      {"tl.min", "min"}, {"tl.max", "max"}, {"<", "<"},   {"<=", "<="},
      {">", ">"},        {">=", ">="},      {"==", "=="}, {"!=", "!="}};
  auto it = names.find(opstr);
  return it == names.end() ? nullptr : it->second;
}

void CodeGenTileLangCuTeDSL::Dispatch_(const prim::BroadcastObj *op,
                                       std::ostream &os) { // NOLINT(*)
  PrimType op_ty = op->ty.as_or_throw<PrimType>();
  if (IsFloat4E2M1FN(op_ty)) {
    bool is_zero = IsZeroTensorLike(op->value, &zero_like_vars_);
    ICHECK(is_zero)
        << "CuTeDSL cannot materialize scalar Float4E2M1FN values; only zero "
           "broadcast is supported via packed storage";
    os << "tl.make_filled_tensor((" << PrintExpr_(op->lanes)
       << ",), 0, dtype=cutlass.Float4E2M1FN).load()";
    return;
  }

  // Note: We need to pass the dtype to make_filled_tensor so it can create
  // the correct CuTeDSL type (e.g., cutlass.Int32 instead of Python int)
  std::ostringstream dtype_str;
  PrintType(op->value.ty(), dtype_str);
  // A side-effecting scalar must run once per lane: `T.rng_rand()` advances the
  // generator on every call, so a filled tensor would repeat one draw. Emit one
  // call per lane instead; the lanes are indexed by literals.
  if (const auto *call = op->value.as<CallObj>();
      call && (call->op.same_as(tl::rng_rand()) ||
               call->op.same_as(tl::rng_rand_float()))) {
    int lanes = static_cast<int>(GetIntImmArg(op->lanes));
    std::string vec = name_supply_->FreshName("_rng_vec");
    std::ostringstream rng_dtype;
    PrintType(op->value.ty(), rng_dtype);
    PrintIndent();
    stream << vec << " = tl.make_rmem_tensor((" << lanes << ",), "
           << rng_dtype.str() << ")\n";
    // curand's vector helpers do not always agree with repeating the scalar
    // form: the 64-bit uniform takes a whole block for two results, and the
    // normal helpers generate a fresh pair without touching the scalar
    // Box-Muller cache. Use the matching helper wherever the CUDA codegen does.
    const PrimType value_dtype = op->value.ty();
    const bool is_float = IsFloat(value_dtype);
    const int bits = value_dtype.bits();
    std::string helper;
    if (call->op.same_as(tl::rng_rand_float())) {
      const std::string dist = GetStringImmArg(call->args[0]);
      if (dist == "uniform" && bits == 64 && lanes == 2) {
        helper = "rng_uniform2_double";
      } else if (dist == "normal" && bits == 32 && lanes == 2) {
        helper = "rng_normal2";
      } else if (dist == "normal" && bits == 32 && lanes == 4) {
        helper = "rng_normal4";
      } else if (dist == "normal" && bits == 64 && lanes == 2) {
        helper = "rng_normal2_double";
      }
    }
    ICHECK(helper.empty() || is_float)
        << "rng vector helper chosen for a non-float draw";
    if (!helper.empty()) {
      PrintIndent();
      stream << "tl." << helper << "(" << rng_state_name_ << ", " << vec
             << ")\n";
    } else {
      for (int i = 0; i < lanes; ++i) {
        PrintIndent();
        stream << vec << "[" << i << "] = " << PrintExpr_(op->value) << "\n";
      }
    }
    os << vec << ".load()";
    return;
  }

  os << "tl.make_filled_tensor((" << PrintExpr_(op->lanes) << ",), "
     << dtype_str.str() << "(" << PrintExpr_(op->value) << ")).load()";
}

void CodeGenTileLangCuTeDSL::Dispatch_(const FloatImmObj *op,
                                       std::ostream &os) { // NOLINT(*)
  PrimType op_ty = op->ty.as_or_throw<PrimType>();
  if (!op_ty.IsScalar()) {
    // Vector immediates appear when a scalar literal meets vectorized code;
    // splat through a filled tensor so the value is a TensorSSA.
    os << "tl.make_filled_tensor((" << op_ty.lanes() << ",), "
       << PrintExpr_(FloatImm(tl::ElementOf(op_ty), op->value)) << ").load()";
    return;
  }
  switch (op_ty.bits()) {
  case 64:
  case 32:
  case 16:
  case 8:
  case 4: {
    std::ostringstream temp;
    if (std::isinf(op->value)) {
      // For CuTeDSL, use Python's float('inf') instead of CUDA macros
      PrintType(op_ty, temp);
      temp << "(";
      if (op->value < 0) {
        temp << "float('-inf')";
      } else {
        temp << "float('inf')";
      }
      temp << ")";
    } else if (std::isnan(op->value)) {
      // For CuTeDSL, use Python's float('nan')
      PrintType(op_ty, temp);
      temp << "(float('nan'))";
    } else {
      // For CuTeDSL, use Python's float.fromhex() with hexfloat for full
      // precision
      PrintType(op_ty, temp);
      temp << "(float.fromhex('" << FlexibleHexFormat(op->value) << "'))";
    }
    MarkConst(temp.str());
    os << temp.str();
    break;
  }
  default:
    LOG(FATAL) << "Bad bit-width for float: " << op_ty << "\n";
  }
}

void CodeGenTileLangCuTeDSL::Dispatch_(const IntImmObj *op,
                                       std::ostream &os) { // NOLINT(*)
  PrimType op_ty = op->ty.as_or_throw<PrimType>();
  int64_t val = tl::IntImmVal(op);
  if (!op_ty.IsScalar()) {
    // Vector immediates appear when a scalar literal meets vectorized code;
    // splat through a filled tensor so the value is a TensorSSA.
    os << "tl.make_filled_tensor((" << op_ty.lanes() << ",), "
       << PrintExpr_(IntImm(tl::ElementOf(op_ty), val)) << ").load()";
    return;
  }
  // CuTeDSL's tensor __setitem__ uses as_numeric() which converts bare
  // Python ints to Int32.  For non-int32 integer literals (e.g. int16, uint8),
  // wrap with the CuTeDSL type constructor so the value has the correct width.
  if (op_ty == PrimType::Bool()) {
    os << (val != 0 ? "True" : "False");
  } else if (op_ty != PrimType::Int(32)) {
    std::ostringstream temp;
    PrintType(op_ty, temp);
    temp << "(" << val << ")";
    MarkConst(temp.str());
    os << temp.str();
  } else {
    std::ostringstream temp;
    temp << val;
    MarkConst(temp.str());
    os << temp.str();
  }
}

void CodeGenTileLangCuTeDSL::Dispatch_(const prim::CastObj *op,
                                       std::ostream &os) { // NOLINT(*)
  EmitCast_(op->value, op->ty.as_or_throw<PrimType>(), os);
}

void CodeGenTileLangCuTeDSL::EmitCast_(const PrimExpr &value,
                                       const PrimType &target_ty,
                                       std::ostream &os) {
  PrimType from_ty = value.ty();
  ICHECK_EQ(target_ty.lanes(), from_ty.lanes());

  const bool from_is_cutedsl_fp8 = IsCuTeDSLFP8(from_ty);
  const bool target_is_fp8_widening = target_ty == PrimType::Float(16) ||
                                      target_ty == PrimType::Float(32) ||
                                      IsBFloat16(target_ty);
  const bool target_is_cutedsl_fp8 = IsCuTeDSLFP8(target_ty);
  const bool from_is_fp8_narrowing_source = from_ty == PrimType::Float(16) ||
                                            from_ty == PrimType::Float(32) ||
                                            IsBFloat16(from_ty);
  if (from_ty.IsScalar() && target_ty.IsScalar() &&
      (IsInt(from_ty) || IsUInt(from_ty)) &&
      (IsInt(target_ty) || IsUInt(target_ty)) &&
      target_ty.bits() > from_ty.bits()) {
    const auto *lshift = value.as<prim::LShiftObj>();
    const auto *rshift = value.as<prim::RShiftObj>();
    if (lshift != nullptr || rshift != nullptr) {
      const PrimExpr &lhs_expr = lshift ? lshift->a : rshift->a;
      const PrimExpr &rhs_expr = lshift ? lshift->b : rshift->b;
      const PrimType lhs_ty = lhs_expr.ty();
      const bool same_signedness = (IsInt(lhs_ty) && IsInt(target_ty)) ||
                                   (IsUInt(lhs_ty) && IsUInt(target_ty));
      if (same_signedness && lhs_ty.bits() < target_ty.bits()) {
        const std::string lhs = PrintExpr_(lhs_expr);
        const std::string rhs = PrintExpr_(rhs_expr);
        PrintType(target_ty, os);
        os << "((";
        PrintType(target_ty, os);
        os << "(" << lhs << ") " << (lshift ? "<<" : ">>") << " " << rhs
           << "))";
        return;
      }
    }
  }

  if (from_ty.IsScalar() && from_is_cutedsl_fp8 && target_is_fp8_widening) {
    // CuTeDSL/NVGPU widens FP8 through nvgpu.cvt_fpext, whose operand must be
    // a 32-bit aligned vector.  Pack the scalar into a four-lane FP8 vector,
    // reuse the tensor cast path, then read back lane zero.
    std::string src = SSAGetID(PrintExpr_(value), from_ty);
    std::string src_vec = name_supply_->FreshName("_scalar_fp8_src");
    PrintIndent();
    stream << src_vec << " = tl.make_rmem_tensor((4,), ";
    PrintType(from_ty, stream);
    stream << ")\n";
    PrintIndent();
    stream << src_vec << "[0] = " << src << "\n";
    for (int i = 1; i < 4; ++i) {
      PrintIndent();
      stream << src_vec << "[" << i << "] = ";
      PrintType(from_ty, stream);
      stream << "(0)\n";
    }

    std::string f16_vec = name_supply_->FreshName("_scalar_fp8_f16");
    PrintIndent();
    stream << f16_vec << " = tl.make_rmem_tensor((4,), cutlass.Float16)\n";
    PrintIndent();
    stream << f16_vec << ".store(tl.cast_tensor(" << src_vec
           << ".load(), cutlass.Float16))\n";
    if (target_ty == PrimType::Float(16)) {
      os << f16_vec << "[0]";
    } else {
      PrintType(target_ty, os);
      os << "(" << f16_vec << "[0])";
    }
    return;
  }

  if (from_ty.IsScalar() && target_is_cutedsl_fp8 &&
      from_is_fp8_narrowing_source) {
    // CuTeDSL lowers FP8 narrowing through vector tensor casts.  Pack a scalar
    // source into an aligned four-lane tensor, cast it, then extract lane zero.
    std::string src = SSAGetID(PrintExpr_(value), from_ty);
    std::string src_vec = name_supply_->FreshName("_scalar_fp8_src");
    PrintIndent();
    stream << src_vec << " = tl.make_rmem_tensor((4,), ";
    PrintType(from_ty, stream);
    stream << ")\n";
    PrintIndent();
    stream << src_vec << "[0] = " << src << "\n";
    for (int i = 1; i < 4; ++i) {
      PrintIndent();
      stream << src_vec << "[" << i << "] = ";
      PrintType(from_ty, stream);
      stream << "(0)\n";
    }

    std::string dst_vec = name_supply_->FreshName("_scalar_fp8_dst");
    PrintIndent();
    stream << dst_vec << " = tl.make_rmem_tensor((4,), ";
    PrintType(target_ty, stream);
    stream << ")\n";
    PrintIndent();
    stream << dst_vec << ".store(tl.cast_tensor(" << src_vec << ".load(), ";
    PrintType(target_ty, stream);
    stream << "))\n";
    os << dst_vec << "[0]";
    return;
  }

  if (from_ty.IsScalar()) {
    std::stringstream val_ss;
    PrintExpr_(value, val_ss);
    os << CastFromTo_(val_ss.str(), from_ty, target_ty);
    return;
  }

  int lanes = target_ty.lanes();

  // CuTeDSL requires narrow precision (e.g. FP8) vector .to() casts to
  // operate on 32-bit aligned vectors.  For unaligned widths (e.g.
  // float8x2), pad the source to aligned width, cast, then return
  // the aligned rmem tensor.  The store path is responsible for
  // extracting only value_lanes elements when writing back.
  //
  // Booleans report 8 bits, so a `boolx2` comparison result would otherwise
  // be padded to four lanes and stored into a four-element tensor while the
  // value still carries two lanes.  Integer and boolean vectors cast directly.
  bool is_narrow_unaligned = !IsBool(target_ty) && target_ty.bits() < 32 &&
                             lanes > 1 && (target_ty.bits() * lanes) % 32 != 0;
  bool source_is_narrow_unaligned =
      !IsBool(from_ty) && from_ty.bits() < 32 && from_ty.lanes() > 1 &&
      (from_ty.bits() * from_ty.lanes()) % 32 != 0;
  int aligned_lanes = is_narrow_unaligned ? (32 / target_ty.bits()) : lanes;

  std::string src = SSAGetID(PrintExpr_(value), from_ty);

  if (source_is_narrow_unaligned && !is_narrow_unaligned) {
    int source_aligned_lanes = 32 / from_ty.bits();
    std::string aligned_dst = name_supply_->FreshName("_aligned_cast");
    PrintIndent();
    stream << aligned_dst << " = tl.make_rmem_tensor((" << source_aligned_lanes
           << ",), ";
    PrintType(tl::ElementOf(target_ty), stream);
    stream << ")\n";
    PrintIndent();
    stream << aligned_dst << ".store(tl.cast_tensor(tl.as_tensor_ssa(" << src
           << ", " << source_aligned_lanes << "), ";
    PrintType(tl::ElementOf(target_ty), stream);
    stream << "))\n";

    std::string cast_dst = name_supply_->FreshName("_cast");
    PrintIndent();
    stream << cast_dst << " = tl.make_rmem_tensor((" << lanes << ",), ";
    PrintType(tl::ElementOf(target_ty), stream);
    stream << ")\n";
    for (int i = 0; i < lanes; ++i) {
      PrintIndent();
      stream << cast_dst << "[" << i << "] = " << aligned_dst << "[" << i
             << "]\n";
    }
    os << cast_dst << ".load()";
    return;
  }

  // If unaligned, pad source to aligned width
  std::string cast_src = src;
  bool cast_src_is_tensor = false;
  if (is_narrow_unaligned) {
    cast_src = name_supply_->FreshName("_pad_src");
    cast_src_is_tensor = true;
    PrintIndent();
    stream << cast_src << " = tl.make_rmem_tensor((" << aligned_lanes << ",), ";
    PrintType(tl::ElementOf(from_ty), stream);
    stream << ")\n";
    for (int i = 0; i < aligned_lanes; ++i) {
      PrintIndent();
      if (i < lanes) {
        stream << cast_src << "[" << i << "] = " << src << "[" << i << "]\n";
      } else {
        stream << cast_src << "[" << i << "] = ";
        PrintType(tl::ElementOf(from_ty), stream);
        stream << "(0)\n";
      }
    }
  }

  // Cast (always aligned now)
  std::string cast_dst = name_supply_->FreshName("_cast");
  PrintIndent();
  stream << cast_dst << " = tl.make_rmem_tensor((" << aligned_lanes << ",), ";
  PrintType(tl::ElementOf(target_ty), stream);
  stream << ")\n";
  PrintIndent();
  stream << cast_dst << ".store(tl.cast_tensor(" << cast_src;
  if (cast_src_is_tensor) {
    stream << ".load()";
  }
  stream << ", ";
  PrintType(tl::ElementOf(target_ty), stream);
  stream << "))\n";

  if (is_narrow_unaligned) {
    // Return the aligned rmem tensor (not .load()) so downstream code
    // uses rmem element access (e.g. cast_dst[i]) instead of MLIR
    // vector extractelement, which fails for FP8 types due to
    // unrealized_conversion_cast in LLVM translation.
    os << cast_dst;
  } else {
    os << cast_dst << ".load()";
  }
}

void CodeGenTileLangCuTeDSL::Dispatch_(const prim::DivObj *op,
                                       std::ostream &os) { // NOLINT(*)
  PrimType op_ty = op->ty.as_or_throw<PrimType>();
  if (IsInt(op_ty)) {
    PrintBinaryExpr_("tl.truncdiv", op_ty, op->a, op->b, os);
  } else if (IsUInt(op_ty)) {
    PrintBinaryExpr_("//", op_ty, op->a, op->b, os);
  } else {
    if (enable_fastmath_ && !IsCuTeDSLFP8(op_ty)) {
      os << "tl.divf(" << PrintExpr_(op->a) << ", " << PrintExpr_(op->b)
         << ", fastmath=True)";
    } else {
      PrintBinaryExpr_("tl.divf", op_ty, op->a, op->b, os);
    }
  }
}

void CodeGenTileLangCuTeDSL::Dispatch_(const prim::MinObj *op,
                                       std::ostream &os) { // NOLINT(*)
  PrintBinaryExpr_("tl.min", op->ty.as_or_throw<PrimType>(), op->a, op->b, os);
}

void CodeGenTileLangCuTeDSL::Dispatch_(const prim::MaxObj *op,
                                       std::ostream &os) { // NOLINT(*)
  PrintBinaryExpr_("tl.max", op->ty.as_or_throw<PrimType>(), op->a, op->b, os);
}

void CodeGenTileLangCuTeDSL::Dispatch_(const prim::BitwiseNotObj *op,
                                       std::ostream &os) { // NOLINT(*)
  PrimType op_ty = op->ty.as_or_throw<PrimType>();
  if (IsBool(op_ty) && op_ty.IsScalar()) {
    // Python's ~ on a bool constant yields -2/-1 instead of a bool, so use
    // logical negation as the CUDA codegen does. Vector bools stay on ~,
    // which flips each i1 lane of the TensorSSA.
    PrintExpr_(prim::Not(op->a), os);
    return;
  }
  CodeGenTileLangPY::Dispatch_(op, os);
}

void CodeGenTileLangCuTeDSL::Dispatch_(const prim::LShiftObj *op,
                                       std::ostream &os) { // NOLINT(*)
  // CuTeDSL type promotion fix: Int8 << 4 returns Int32 in CuTeDSL,
  // but TIR expects result type to match operand type. Wrap in explicit
  // type conversion to match CUDA behavior.
  PrimType result_dtype = op->ty.as_or_throw<PrimType>();
  if (result_dtype.IsScalar()) {
    PrintType(result_dtype, os);
    os << "((" << PrintExpr_(op->a) << " << " << PrintExpr_(op->b) << "))";
  } else {
    // CuTeDSL tensor shifts promote differently per element, so unpack the
    // vector into per-lane shifts and store the narrowed result.
    PrintVecBinaryOp_("<<", result_dtype, op->a, op->b, os);
  }
}

void CodeGenTileLangCuTeDSL::Dispatch_(const prim::RShiftObj *op,
                                       std::ostream &os) { // NOLINT(*)
  // CuTeDSL type promotion fix: Int8 >> 4 returns Int32 in CuTeDSL,
  // but TIR expects result type to match operand type. Wrap in explicit
  // type conversion to match CUDA behavior.
  PrimType result_dtype = op->ty.as_or_throw<PrimType>();
  if (result_dtype.IsScalar()) {
    PrintType(result_dtype, os);
    os << "((" << PrintExpr_(op->a) << " >> " << PrintExpr_(op->b) << "))";
  } else {
    // CuTeDSL tensor shifts promote differently per element, so unpack the
    // vector into per-lane shifts and store the narrowed result.
    PrintVecBinaryOp_(">>", result_dtype, op->a, op->b, os);
  }
}

/**
 * @brief Emit CuTeDSL-specific code for a call expression.
 *
 * This visitor handles CallNode intrinsics and builtins that require emitting
 * CuTeDSL-specific code (inline PTX/ASM sequences, TensorLanguage runtime
 * calls, WMMA/TMA helpers, barriers, cp.async primitives, index-map based
 * stores, reinterpret/packing helpers, and various mma/ldmatrix patterns). The
 * function writes the generated code to the provided output stream and falls
 * back to the Python codegen for unrecognized calls.
 *
 * The method recognizes and emits code for (non-exhaustive): cp.async and its
 * commit/wait variants, tma_load/store and im2col variants, ptX
 * ldmatrix/stmatrix helpers, mbarrier APIs, cooperative grid sync, WMMA/legacy
 * MMA intrinsics (fill/load/store/mma/bmma/ptx_mma/ptx_mma_sp), low-level PTX
 * asm helpers (ldg32, cp_async bulk/init/arrive/wait barriers), reinterpret
 * paths for special small-float encodings (e.g., float4 e2m1fn)
 * and related external calls, and other TL runtime calls.
 *
 * Side effects:
 * - Emits to `os` and the internal codegen output stream.
 * - May set internal feature flags (e.g., need_cooperative_groups_).
 * - May open/close SSA scopes and mutate internal variable mappings.
 * - May call LOG(FATAL) / ICHECK on invalid or unsupported argument
 *   patterns.
 *
 * @param op The call node to generate code for; the function inspects op->op
 *           and op->args to determine the appropriate emission.
 * @param os  Output stream to receive expression-level output when the caller
 *            expects an expression result (some paths write directly to the
 *            member stream instead).
 */
void CodeGenTileLangCuTeDSL::Dispatch_(const CallObj *op,
                                       std::ostream &os) { // NOLINT(*)
  if (op->op.same_as(tl::tl_cast_op())) {
    ICHECK_GE(op->args.size(), 1U);
    EmitCast_(op->args[0].as_or_throw<PrimExpr>(),
              op->ty.as_or_throw<PrimType>(), os);
    return;
  }
  if (op->op.same_as(tl::tl_isfinite_op())) {
    PrintCallExtern_(op->ty, "isfinite", op->args, false, os);
    return;
  }
  auto print_extern_call_stmt = [&](std::string name, size_t start = 0,
                                    size_t end = 0) {
    // Cache context into a private ss, otherwise the let node may generate
    // within the function call arguments.
    std::ostringstream ss;
    for (size_t i = start; i < op->args.size() - end; i++) {
      if (i > start)
        ss << ", ";
      ss << PrintExpr_(op->args[i]);
    }

    PrintIndent();
    stream << name << "(";
    stream << ss.str();
    stream << ")\n";
  };

  if (op->op.same_as(prim::if_then_else_op())) {
    ICHECK_EQ(op->args.size(), 3U)
        << "if_then_else expects <condition, true_value, false_value>";
    PrimType result_dtype = op->ty.as_or_throw<PrimType>();
    auto cast_branch = [&](std::string value, const PrimType &branch_dtype) {
      if (IsUInt(result_dtype) && result_dtype.bits() == 8 &&
          result_dtype.IsScalar()) {
        std::ostringstream casted;
        PrintType(result_dtype, casted);
        casted << "(" << value << ")";
        return casted.str();
      }
      if (!branch_dtype.IsScalar() || !result_dtype.IsScalar()) {
        return value;
      }
      const bool integer_like = (IsInt(branch_dtype) || IsUInt(branch_dtype)) &&
                                (IsInt(result_dtype) || IsUInt(result_dtype));
      const bool float_like = IsFloat(branch_dtype) && IsFloat(result_dtype);
      // CuTeDSL joins the branches of a dynamic ternary by type, and it infers
      // a bare buffer subscript or literal less precisely than TIR (a `uint32`
      // load mixed with an unsigned literal joins as `Int32` vs `Uint32`).
      // Spell the result type out on every scalar branch.
      if (!integer_like && !float_like) {
        return value;
      }
      if (value.rfind("cutlass.", 0) == 0) {
        return value;
      }
      std::ostringstream casted;
      PrintType(result_dtype, casted);
      casted << "(" << value << ")";
      return casted.str();
    };
    std::string cond = PrintExpr_(op->args[0]);
    std::string true_val = cast_branch(
        PrintExpr_(op->args[1]), op->args[1].as_or_throw<PrimExpr>().ty());
    std::string false_val = cast_branch(
        PrintExpr_(op->args[2]), op->args[2].as_or_throw<PrimExpr>().ty());
    os << "(" << true_val << " if " << cond << " else " << false_val << ")";
  } else if (op->op.same_as(tirx::tensor_data_ptr_op())) {
    ICHECK_EQ(op->args.size(), 1U);
    const VarObj *buf_var = op->args[0].as<VarObj>();
    ICHECK(buf_var != nullptr)
        << "tirx.tensor_data_ptr arg0 must be a buffer Var, got "
        << op->args[0];
    std::string vid = GetVarID(buf_var);
    std::string scope = GetCuTeTensorScopeName(buf_var, alloc_storage_scope_);
    if (scope == "local.var" || scope.rfind("local.descriptor", 0) == 0) {
      os << vid;
      return;
    }
    bool is_fp4_unpacked = IsFloat4E2M1UnpackedVar_(buf_var);
    PrimType elem_dtype = PrimType::Void();
    if (auto elem_opt = tl::GetPtrElementPrimType(op->ty)) {
      elem_dtype = elem_opt.value();
    } else if (const auto *tty = buf_var->ty.as<tirx::TensorTypeObj>()) {
      elem_dtype = tty->dtype;
    }
    PrimType eff_dtype = tl::ElementOf(elem_dtype);
    if (IsBool(eff_dtype) && scope != "local" && scope != "local.var") {
      eff_dtype = PrimType::UInt(8);
    }
    if (raw_pointer_vars_.count(buf_var)) {
      if (HandleTypeMatch_(buf_var, eff_dtype)) {
        os << vid;
      } else {
        os << "tl.recast_ptr(" << vid
           << ", dtype=" << DTypeToString(eff_dtype, is_fp4_unpacked) << ")";
      }
    } else if (scope == "shared.barrier" || scope == "shared.cluster_barrier") {
      os << vid;
    } else {
      if (HandleTypeMatch_(buf_var, eff_dtype)) {
        os << vid << ".iterator";
      } else {
        os << "tl.recast_ptr(" << vid
           << ".iterator, dtype=" << DTypeToString(eff_dtype, is_fp4_unpacked)
           << ")";
      }
    }
  } else if (op->op.same_as(tirx::ptr_byte_offset_op())) {
    ICHECK_EQ(op->args.size(), 2U);
    const auto &ptr_ty = op->ty.as_or_throw<PtrType>();
    auto root_var_opt = tl::ExtractPointerRootVar(op->args[0]);
    const VarObj *root_var =
        root_var_opt.has_value() ? root_var_opt.value().get() : nullptr;
    std::string scope =
        root_var != nullptr
            ? GetCuTeTensorScopeName(root_var, alloc_storage_scope_)
            : std::string(ptr_ty->scope.name());
    if (root_var != nullptr &&
        (scope == "local.var" || scope.rfind("local.descriptor", 0) == 0)) {
      os << GetVarID(root_var);
      return;
    }
    bool is_fp4_unpacked =
        root_var != nullptr && IsFloat4E2M1UnpackedVar_(root_var);
    PrimType target_dtype =
        tl::ElementOf(ptr_ty->element_type.as_or_throw<PrimType>());
    if (IsBool(target_dtype) && scope != "local" && scope != "local.var") {
      target_dtype = PrimType::UInt(8);
    }

    std::string base_ptr;
    bool base_matches_target = false;
    bool base_is_plain_u8 = false;
    if (const auto *v = op->args[0].as<VarObj>()) {
      std::string vscope = GetCuTeTensorScopeName(v, alloc_storage_scope_);
      if (raw_pointer_vars_.count(v) || vscope == "shared.barrier" ||
          vscope == "shared.cluster_barrier") {
        base_ptr = GetVarID(v);
      } else {
        base_ptr = GetVarID(v) + ".iterator";
      }
      base_matches_target = HandleTypeMatch_(v, target_dtype);
      base_is_plain_u8 =
          !is_fp4_unpacked && HandleTypeMatch_(v, PrimType::UInt(8));
    } else {
      base_ptr = PrintExpr_(op->args[0]);
      if (auto base_elem_opt = tl::GetPtrElementPrimType(op->args[0]->ty)) {
        PrimType base_eff = tl::ElementOf(base_elem_opt.value());
        if (IsBool(base_eff) && scope != "local" && scope != "local.var") {
          base_eff = PrimType::UInt(8);
        }
        base_matches_target = (base_eff == target_dtype);
        base_is_plain_u8 = !is_fp4_unpacked && (base_eff == PrimType::UInt(8));
      }
    }

    PrimExpr byte_off = op->args[1].as_or_throw<PrimExpr>();
    if (tl::IsConstInt(byte_off, 0)) {
      if (base_matches_target) {
        os << base_ptr;
      } else {
        os << "tl.recast_ptr(" << base_ptr
           << ", dtype=" << DTypeToString(target_dtype, is_fp4_unpacked) << ")";
      }
      return;
    }

    // Prefer recasting at the aligned base pointer and adding an element offset
    // when byte_off is provably element-aligned, preserving static alignment
    // required by cute.recast_ptr.
    int bits = target_dtype.bits();
    if (bits < 8 && !is_fp4_unpacked && 8 % bits == 0) {
      int elems_per_byte = 8 / bits;
      sym::Analyzer analyzer;
      PrimExpr elem_off = analyzer->Simplify(
          byte_off * prim::MakeConst(byte_off.ty(), elems_per_byte));
      std::string typed_ptr =
          base_matches_target
              ? base_ptr
              : "tl.recast_ptr(" + base_ptr +
                    ", dtype=" + DTypeToString(target_dtype, false) + ")";
      os << "(" << typed_ptr << " + " << PrintExpr_(elem_off) << ")";
      return;
    }
    if (bits >= 8 && bits % 8 == 0) {
      int elem_bytes = bits / 8;
      sym::Analyzer analyzer;
      if (elem_bytes == 1 ||
          analyzer->CanProveEqual(
              floormod(byte_off, prim::MakeConst(byte_off.ty(), elem_bytes)),
              prim::MakeConst(byte_off.ty(), 0))) {
        PrimExpr elem_off =
            elem_bytes == 1
                ? byte_off
                : analyzer->Simplify(floordiv(
                      byte_off, prim::MakeConst(byte_off.ty(), elem_bytes)));
        std::string typed_ptr =
            base_matches_target
                ? base_ptr
                : "tl.recast_ptr(" + base_ptr + ", dtype=" +
                      DTypeToString(target_dtype, is_fp4_unpacked) + ")";
        os << "(" << typed_ptr << " + " << PrintExpr_(elem_off) << ")";
        return;
      }
    }

    std::string byte_ptr = base_is_plain_u8 ? base_ptr
                                            : "tl.recast_ptr(" + base_ptr +
                                                  ", dtype=cutlass.Uint8)";
    std::string shifted = "(" + byte_ptr + " + " + PrintExpr_(byte_off) + ")";
    if (target_dtype == PrimType::UInt(8) && !is_fp4_unpacked) {
      os << shifted;
    } else {
      os << "tl.recast_ptr(" << shifted
         << ", dtype=" << DTypeToString(target_dtype, is_fp4_unpacked) << ")";
    }
  } else if (op->op.same_as(tl::ptx_cp_async())) {
    // TileLang version: args[0] = dst_access_ptr, args[1] = src_access_ptr,
    // args[2] = num_elems, args[3] = predicate (optional)
    int total_bytes = GetTileLangCPAsyncTransferBytes(op);

    std::string dst = PrintExpr_(op->args[0]);
    std::string src = PrintExpr_(op->args[1]);
    std::string size = std::to_string(total_bytes);

    if (op->args.size() == 3) {
      this->PrintIndent();
      stream << "tl.cp_async_gs(" << size << ", " << dst << ", " << src
             << ")\n";
    } else {
      std::string condition = PrintExpr_(op->args[3]);
      this->PrintIndent();
      stream << "tl.cp_async_gs_conditional(" << size << ", " << dst << ", "
             << src << ", " << condition << ")\n";
    }
  } else if (op->op.same_as(tl::ptx_commit_group())) {
    print_extern_call_stmt("tl.cp_async_commit");
  } else if (op->op.same_as(tl::ptx_wait_group())) {
    print_extern_call_stmt("tl.cp_async_wait");
  } else if (op->op.same_as(tl::create_barriers())) {
    PrintIndent();
    int64_t barrier_count = GetIntImmArg(op->args[0]);
    stream << mbarrier_name_
           << " = tl.alloc_smem(cutlass.Uint64, size_in_elems=" << barrier_count
           << ")\n";
  } else if (op->op.same_as(tl::ptx_arrive_barrier())) {
    ICHECK_EQ(op->args.size(), 1);
    PrintIndent();
    auto mbarrier_obj = PrintExpr_(op->args[0]);
    stream << "tl.mbarrier_arrive(" << mbarrier_obj << ")\n";
  } else if (op->op.same_as(tl::ptx_arrive_cluster_barrier())) {
    ICHECK_EQ(op->args.size(), 2);
    PrintIndent();
    auto mbarrier_obj = PrintExpr_(op->args[0]);
    auto cta_id = PrintExpr_(op->args[1]);
    stream << "tl.mbarrier_arrive(" << mbarrier_obj << ", " << cta_id << ")\n";
  } else if (op->op.same_as(tl::ptx_init_barrier_thread_count())) {
    ICHECK_EQ(op->args.size(), 2);
    PrintIndent();
    auto mbarrier_obj = PrintExpr_(op->args[0]);
    auto arrive_count = PrintExpr_(op->args[1]);
    stream << "tl.mbarrier_init(" << mbarrier_obj << ", " << arrive_count
           << ")\n";
  } else if (op->op.same_as(tl::ptx_arrive_barrier_expect_tx())) {
    if (op->args.size() == 2) {
      PrintIndent();
      auto mbarrier_obj = PrintExpr_(op->args[0]);
      auto transaction_bytes = PrintExpr_(op->args[1]);
      stream << "tl.arrive_and_expect_tx(" << mbarrier_obj << ", "
             << transaction_bytes << ")\n";
    } else if (op->args.size() == 4) {
      PrintIndent();
      auto mbarrier_obj = PrintExpr_(op->args[0]);
      auto transaction_bytes = PrintExpr_(op->args[1]);
      auto cta_id = PrintExpr_(op->args[2]);
      auto pred = PrintExpr_(op->args[3]);
      stream << "tl.arrive_and_expect_tx(" << mbarrier_obj << ", "
             << transaction_bytes << ", " << cta_id << ", " << pred << ")\n";
    } else {
      LOG(FATAL) << "Invalid parameter for tl::ptx_arrive_barrier_expect_tx "
                 << op->args.size();
    }
  } else if (op->op.same_as(tl::ptx_cp_async_barrier())) {
    print_extern_call_stmt("tl.mbarrier_cp_async_arrive");
  } else if (op->op.same_as(tl::ptx_fence_barrier_init())) {
    print_extern_call_stmt("tl.fence_barrier_init");
  } else if (op->op.same_as(tl::ptx_cp_async_barrier_noinc())) {
    print_extern_call_stmt("tl.mbarrier_cp_async_arrive_noinc");
  } else if (op->op.same_as(tl::mbarrier_expect_tx())) {
    ICHECK_EQ(op->args.size(), 2);
    PrintIndent();
    auto mbarrier_obj = PrintExpr_(op->args[0]);
    auto transaction_bytes = PrintExpr_(op->args[1]);
    stream << "tl.mbarrier_expect_tx(" << mbarrier_obj << ", "
           << transaction_bytes << ")\n";
  } else if (op->op.same_as(tl::mbarrier_wait_parity())) {
    ICHECK_EQ(op->args.size(), 2);
    PrintIndent();
    auto mbarrier_obj = PrintExpr_(op->args[0]);
    auto phase = PrintExpr_(op->args[1]);
    stream << "tl.mbarrier_wait(" << mbarrier_obj << ", " << phase << ")\n";
  } else if (op->op.same_as(tl::ptx_init_tensor_memory())) {
    ICHECK_EQ(op->args.size(), 2U);
    PrintIndent();
    auto tmem_buffer = PrintExpr_(op->args[0]);
    auto num_cols = PrintExpr_(op->args[1]);
    bool use_2cta = GetBoolAnnotation(op, "use_2cta");
    stream << "tl.tmem_allocate(" << tmem_buffer << ", " << num_cols
           << ", use_2cta=" << (use_2cta ? "True" : "False") << ")\n";
  } else if (op->op.same_as(tl::ptx_deallocate_tensor_memory())) {
    ICHECK_EQ(op->args.size(), 2U);
    PrintIndent();
    auto tmem_buffer = PrintExpr_(op->args[0]);
    auto num_cols = PrintExpr_(op->args[1]);
    bool use_2cta = GetBoolAnnotation(op, "use_2cta");
    stream << "tl.tmem_deallocate(" << tmem_buffer << ", " << num_cols
           << ", use_2cta=" << (use_2cta ? "True" : "False") << ")\n";
  } else if (op->op.same_as(tl::no_set_max_nreg())) {
    // do nothing
  } else if (op->op.same_as(tl::prefetch_tma_descriptor())) {
    print_extern_call_stmt("tl.prefetch_tma_descriptor");
  } else if (op->op.same_as(tl::tma_load())) {
    std::ostringstream ss;
    ICHECK_GE(op->args.size(), 2);
    auto pol = op->args[op->args.size() - 1].as<IntImmObj>();
    ICHECK(pol) << "Eviction policy must be IntImm";
    int64_t pol_val = tl::IntImmVal(pol);
    ICHECK_GE(pol_val, 0);
    ICHECK_LT(static_cast<size_t>(pol_val), eviction_policy_names_.size());
    auto eviction_policy = eviction_policy_names_[pol_val];
    ss << "tl.tma_load(";
    auto desc = op->args[0];
    ss << PrintExpr_(desc) << ", ";
    ss << PrintExpr_(op->args[1]) << ", ";
    ss << PrintBytePointerExpr_(op->args[2]) << ", (";
    for (size_t i = 3; i < op->args.size() - 1; i++) {
      if (i > 3)
        ss << ", ";
      ss << PrintExpr_(op->args[i]);
    }
    ss << ")";
    if (GetBoolAnnotation(op, "use_2cta")) {
      ss << ", use_2cta=True";
    }
    if (eviction_policy != "EVICT_NORMAL") {
      ss << ", eviction_kind=\"" << eviction_policy << "\"";
    }
    ss << ")\n";
    PrintIndent();
    stream << ss.str();
  } else if (op->op.same_as(tl::tma_load_multicast())) {
    std::ostringstream ss;
    ICHECK_GE(op->args.size(), 5)
        << "tma_load_multicast requires desc, mbar, smem, mask, coordinates "
           "and eviction policy";
    auto pol = op->args[op->args.size() - 1].as<IntImmObj>();
    ICHECK(pol) << "Eviction policy must be IntImm";
    int64_t pol_val = tl::IntImmVal(pol);
    ICHECK_GE(pol_val, 0);
    ICHECK_LT(static_cast<size_t>(pol_val), eviction_policy_names_.size());
    auto eviction_policy = eviction_policy_names_[pol_val];
    ss << "tl.tma_load_multicast(";
    ss << PrintExpr_(op->args[0]) << ", ";
    ss << PrintExpr_(op->args[1]) << ", ";
    ss << PrintBytePointerExpr_(op->args[2]) << ", ";
    ss << PrintExpr_(op->args[3]) << ", (";
    for (size_t i = 4; i < op->args.size() - 1; i++) {
      if (i > 4)
        ss << ", ";
      ss << PrintExpr_(op->args[i]);
    }
    ss << ")";
    if (eviction_policy != "EVICT_NORMAL") {
      ss << ", eviction_kind=\"" << eviction_policy << "\"";
    }
    ss << ")\n";
    PrintIndent();
    stream << ss.str();
  } else if (op->op.same_as(tl::tma_load_gather4())) {
    std::ostringstream ss;
    ICHECK_EQ(op->args.size(), 9U)
        << "tma_load_gather4 expects desc, mbar, smem, col, r0..r3 and "
           "eviction policy";
    auto pol = op->args[op->args.size() - 1].as<IntImmObj>();
    ICHECK(pol) << "Eviction policy must be IntImm";
    int64_t pol_val = tl::IntImmVal(pol);
    ICHECK_GE(pol_val, 0);
    ICHECK_LT(static_cast<size_t>(pol_val), eviction_policy_names_.size());
    auto eviction_policy = eviction_policy_names_[pol_val];
    ss << "tl.tma_load_gather4(";
    ss << PrintExpr_(op->args[0]) << ", ";
    ss << PrintExpr_(op->args[1]) << ", ";
    ss << PrintBytePointerExpr_(op->args[2]) << ", ";
    ss << PrintExpr_(op->args[3]) << ", (";
    for (size_t i = 4; i < op->args.size() - 1; i++) {
      if (i > 4)
        ss << ", ";
      ss << PrintExpr_(op->args[i]);
    }
    ss << ")";
    if (eviction_policy != "EVICT_NORMAL") {
      ss << ", eviction_kind=\"" << eviction_policy << "\"";
    }
    ss << ")\n";
    PrintIndent();
    stream << ss.str();
  } else if (op->op.same_as(tl::tma_store_scatter4())) {
    std::ostringstream ss;
    ICHECK_EQ(op->args.size(), 8U)
        << "tma_store_scatter4 expects desc, smem, col, r0..r3 and eviction "
           "policy";
    auto pol = op->args[op->args.size() - 1].as<IntImmObj>();
    ICHECK(pol) << "Eviction policy must be IntImm";
    int64_t pol_val = tl::IntImmVal(pol);
    ICHECK_GE(pol_val, 0);
    ICHECK_LT(static_cast<size_t>(pol_val), eviction_policy_names_.size());
    auto eviction_policy = eviction_policy_names_[pol_val];
    ss << "tl.tma_store_scatter4(";
    ss << PrintExpr_(op->args[0]) << ", ";
    ss << PrintBytePointerExpr_(op->args[1]) << ", ";
    ss << PrintExpr_(op->args[2]) << ", (";
    for (size_t i = 3; i < op->args.size() - 1; i++) {
      if (i > 3)
        ss << ", ";
      ss << PrintExpr_(op->args[i]);
    }
    ss << ")";
    if (eviction_policy != "EVICT_NORMAL") {
      ss << ", eviction_kind=\"" << eviction_policy << "\"";
    }
    ss << ")\n";
    PrintIndent();
    stream << ss.str();
  } else if (op->op.same_as(tl::tma_store_cluster())) {
    ICHECK_EQ(op->args.size(), 5U) << "tma_store_cluster requires 5 args";
    std::ostringstream ss;
    ss << "tl.tma_store_cluster(";
    ss << PrintBytePointerExpr_(op->args[0]) << ", ";
    ss << PrintBytePointerExpr_(op->args[1]) << ", ";
    ss << PrintExpr_(op->args[2]) << ", ";
    ss << PrintExpr_(op->args[3]) << ", ";
    ss << PrintExpr_(op->args[4]);
    ss << ")\n";
    PrintIndent();
    stream << ss.str();
  } else if (op->op.same_as(tl::ptx_cluster_store())) {
    ICHECK_EQ(op->args.size(), 4U);
    std::ostringstream ss;
    ss << "tl.cluster_store(";
    ss << PrintExpr_(op->args[0]) << ", ";
    ss << PrintExpr_(op->args[1]) << ", ";
    ss << PrintExpr_(op->args[2]) << ", ";
    ss << PrintExpr_(op->args[3]);
    ss << ")\n";
    PrintIndent();
    stream << ss.str();
  } else if (op->op.same_as(tl::tma_load_im2col())) {
    std::ostringstream ss;
    ICHECK_GE(op->args.size(), 6)
        << "tma_load_im2col requires desc, mbar, smem, coordinates, "
           "im2col offsets, and eviction policy";
    auto pol = op->args[op->args.size() - 1].as<IntImmObj>();
    ICHECK(pol) << "Eviction policy must be IntImm";
    int64_t pol_val = tl::IntImmVal(pol);
    ICHECK_GE(pol_val, 0);
    ICHECK_LT(static_cast<size_t>(pol_val), eviction_policy_names_.size());
    auto eviction_policy = eviction_policy_names_[pol_val];

    auto desc = op->args[0];
    ss << "tl.tma_load(";
    ss << PrintExpr_(desc) << ", ";
    ss << PrintExpr_(op->args[1]) << ", ";
    ss << PrintBytePointerExpr_(op->args[2]) << ", (";
    for (size_t i = 3; i < op->args.size() - 3; i++) {
      if (i > 3)
        ss << ", ";
      ss << PrintExpr_(op->args[i]);
    }
    ss << "), im2col_offsets=(";
    for (size_t i = op->args.size() - 3; i < op->args.size() - 1; i++) {
      if (i > op->args.size() - 3)
        ss << ", ";
      ss << PrintExpr_(op->args[i]);
    }
    ss << ")";
    if (eviction_policy != "EVICT_NORMAL") {
      ss << ", eviction_kind=\"" << eviction_policy << "\"";
    }
    ss << ")\n";
    PrintIndent();
    stream << ss.str();
  } else if (op->op.same_as(tl::tma_store())) {
    std::stringstream ss;
    // Check minimum argument count (desc, data, at least one coord,
    // need_reduce, eviction)
    ICHECK_GE(op->args.size(), 4) << "tma_store requires at least 4 arguments "
                                     "(desc, data, coords..., need_reduce, "
                                     "eviction_policy), got "
                                  << op->args.size();

    // Safely extract need_reduce flag
    auto need_reduce_ptr = op->args[op->args.size() - 2].as<IntImmObj>();
    ICHECK(need_reduce_ptr)
        << "tma_store need_reduce flag (args[-2]) must be IntImm, got "
        << op->args[op->args.size() - 2]->GetTypeKey();
    int64_t need_reduce = tl::IntImmVal(need_reduce_ptr);
    if (need_reduce) {
      // Use tma_reduce for reduce mode
      ss << "tl.tma_reduce(";
      auto desc = op->args[0];
      ss << PrintExpr_(desc) << ", ";
      ss << PrintBytePointerExpr_(op->args[1]) << ", (";
      for (size_t i = 2; i < op->args.size() - 2; i++) {
        if (i > 2)
          ss << ", ";
        ss << PrintExpr_(op->args[i]);
      }
      ss << ")";
      auto reduce_eviction_idx = op->args[op->args.size() - 1].as<IntImmObj>();
      ICHECK(reduce_eviction_idx) << "Eviction policy must be IntImm";
      int64_t evict_val = tl::IntImmVal(reduce_eviction_idx);
      ICHECK_GE(evict_val, 0);
      ICHECK_LT(static_cast<size_t>(evict_val), eviction_policy_names_.size());
      auto reduce_eviction = eviction_policy_names_[evict_val];
      if (reduce_eviction != "EVICT_NORMAL") {
        ss << ", eviction_kind=\"" << reduce_eviction << "\"";
      }
      ss << ")\n";
      PrintIndent();
      stream << ss.str();
      return;
    }

    // Safely extract and validate eviction policy index
    auto eviction_idx_ptr = op->args[op->args.size() - 1].as<IntImmObj>();
    ICHECK(eviction_idx_ptr)
        << "tma_store eviction policy (args[-1]) must be IntImm, got "
        << op->args[op->args.size() - 1]->GetTypeKey();
    int64_t evict_val = tl::IntImmVal(eviction_idx_ptr);
    ICHECK_GE(evict_val, 0)
        << "tma_store eviction policy index must be >= 0, got " << evict_val;
    ICHECK_LT(static_cast<size_t>(evict_val), eviction_policy_names_.size())
        << "tma_store eviction policy index " << evict_val
        << " out of bounds (max " << eviction_policy_names_.size() - 1 << ")";
    auto eviction_policy = eviction_policy_names_[evict_val];

    ss << "tl.tma_store(";
    auto desc = op->args[0];
    ss << PrintExpr_(desc) << ", ";
    ss << PrintBytePointerExpr_(op->args[1]) << ", (";
    for (size_t i = 2; i < op->args.size() - 2; i++) {
      if (i > 2)
        ss << ", ";
      ss << PrintExpr_(op->args[i]);
    }
    ss << ")";
    if (eviction_policy != "EVICT_NORMAL") {
      ss << ", eviction_kind=\"" << eviction_policy << "\"";
    }
    ss << ")\n";
    PrintIndent();
    stream << ss.str();
  } else if (op->op.same_as(tl::ptx_ldmatrix())) {
    if (op->args.size() == 7U) {
      // Legacy 7-arg form: (trans, num, dtype, local_ptr, local_offset,
      // smem_ptr, smem_offset)
      bool trans = GetBoolImmArg(op->args[0]);
      int64_t num = GetIntImmArg(op->args[1]);
      std::string local_ptr = GetVarPtr_(op->args[3]);
      std::string local_elem_offset = PrintExpr_(op->args[4]);
      std::string smem_ptr = PrintExpr_(op->args[5]);
      std::string smem_elem_offset = PrintExpr_(op->args[6]);

      std::string func_name = "tl.ptx_ldmatrix_x" + std::to_string(num);
      if (trans)
        func_name += "_trans";
      PrintIndent();
      stream << func_name << "(" << smem_ptr << " + " << smem_elem_offset
             << ", " << local_ptr << " + " << local_elem_offset << ")\n";
    } else {
      int64_t trans = GetIntImmArg(op->args[0]);
      int64_t num = GetIntImmArg(op->args[1]);
      std::string func_name = "tl.ptx_ldmatrix_x" + std::to_string(num);
      if (trans == 1)
        func_name += "_trans";
      print_extern_call_stmt(func_name, 2);
    }
  } else if (op->op.same_as(tl::ptx_stmatrix())) {
    int64_t trans = GetIntImmArg(op->args[0]);
    int64_t num = GetIntImmArg(op->args[1]);
    bool is_shape_encoded =
        op->args.size() >= 4 && op->args.back().as<StringImmObj>();
    std::string shape = "m8n8";
    if (is_shape_encoded) {
      shape = GetStringImmArg(op->args.back());
      ICHECK(shape == "m8n8" || shape == "m16n8")
          << "CuTeDSL stmatrix codegen supports m8n8 and m16n8, got " << shape;
      // PTX only defines the transposed b8 store for m16n8.
      ICHECK(shape == "m8n8" || trans == 1)
          << "stmatrix m16n8 requires the transposed form";
    }
    std::string func_name =
        std::string(shape == "m16n8" ? "tl.ptx_stmatrix_m16n8_x"
                                     : "tl.ptx_stmatrix_x") +
        std::to_string(num);
    if (trans == 1)
      func_name += "_trans";
    print_extern_call_stmt(func_name, 2, is_shape_encoded ? 1 : 0);
  } else if (op->op.same_as(tl::fence_proxy_async())) {
    print_extern_call_stmt("tl.fence_proxy_async");
  } else if (op->op.same_as(tl::tma_store_arrive())) {
    print_extern_call_stmt("tl.tma_store_arrive");
  } else if (op->op.same_as(tl::tma_store_wait())) {
    int64_t count = GetIntImmArg(op->args[0]);
    bool read = op->args.size() == 1 || GetIntImmArg(op->args[1]) != 0;
    PrintIndent();
    stream << "tl.tma_store_wait(" << count
           << ", read=" << (read ? "True" : "False") << ")\n";
  } else if (op->op.same_as(tl::warpgroup_arrive())) {
    PrintIndent();
    stream << "tl.warpgroup_arrive()\n";
  } else if (op->op.same_as(tl::warpgroup_commit_batch())) {
    PrintIndent();
    stream << "tl.warpgroup_commit_batch()\n";
  } else if (op->op.same_as(tl::warpgroup_wait())) {
    PrintIndent();
    int64_t num_mma = GetIntImmArg(op->args[0]);
    stream << "tl.warpgroup_wait(" << num_mma << ")\n";
  } else if (op->op.same_as(tl::warpgroup_fence_operand())) {
    // no-op: warpgroup_fence_operand is not needed in CuTeDSL
  } else if (op->op.same_as(tl::set_max_nreg())) {
    PrintIndent();
    int64_t nreg = GetIntImmArg(op->args[0]);
    int64_t is_inc = GetIntImmArg(op->args[1]);
    std::string func_name =
        is_inc ? "tl.warpgroup_reg_alloc" : "tl.warpgroup_reg_dealloc";
    stream << func_name << "(" << nreg << ")\n";
  } else if (op->op.same_as(tl::annotate_producer_reg_dealloc()) ||
             op->op.same_as(tl::annotate_consumer_reg_alloc())) {
    return;
  } else if (op->op.same_as(tl::wait_wgmma())) {
    PrintIndent();
    int64_t num_mma = GetIntImmArg(op->args[0]);
    stream << "tl.wgmma_wait_group(" << num_mma << ")\n";
  } else if (op->op.same_as(tl::pack_b16())) {
    os << "tl.pack_half2(" << PrintExpr_(op->args[0]) << ", "
       << PrintExpr_(op->args[1]) << ")";
  } else if (op->op.same_as(tl::pack_b8x4())) {
    ICHECK_EQ(op->args.size(), 4U) << "tl.pack_b8x4 expects four arguments";
    os << "tl.pack_b8x4(" << PrintExpr_(op->args[0]) << ", "
       << PrintExpr_(op->args[1]) << ", " << PrintExpr_(op->args[2]) << ", "
       << PrintExpr_(op->args[3]) << ")";
  } else if (op->op.same_as(tl::sync_grid())) {
    PrintIndent();
    stream << "tl.sync_grid()\n";
  } else if (op->op.same_as(tl::pdl_trigger())) {
    PrintIndent();
    stream << "tl.griddepcontrol_launch_dependents()\n";
  } else if (op->op.same_as(tl::pdl_sync())) {
    PrintIndent();
    stream << "tl.griddepcontrol_wait()\n";
  } else if (op->op.same_as(tl::cluster_arrive_relaxed())) {
    PrintIndent();
    stream << "tl.cluster_arrive_relaxed()\n";
  } else if (op->op.same_as(tl::cluster_arrive())) {
    PrintIndent();
    stream << "tl.cluster_arrive()\n";
  } else if (op->op.same_as(tl::cluster_wait())) {
    PrintIndent();
    stream << "tl.cluster_wait()\n";
  } else if (op->op.same_as(tl::cluster_sync())) {
    PrintIndent();
    stream << "tl.cluster_sync()\n";
  } else if (op->op.same_as(tl::block_rank_in_cluster())) {
    os << "tl.block_rank_in_cluster()";
  } else if (op->op.same_as(tl::clc_try_cancel())) {
    print_extern_call_stmt("tl.clc_try_cancel");
  } else if (op->op.same_as(tl::clc_try_cancel_multicast())) {
    print_extern_call_stmt("tl.clc_try_cancel_multicast");
  } else if (op->op.same_as(tl::clc_is_canceled())) {
    os << "tl.clc_is_canceled(" << PrintExpr_(op->args[0]) << ")";
  } else if (op->op.same_as(tl::clc_get_first_ctaid_x())) {
    os << "tl.clc_get_first_ctaid_x(" << PrintExpr_(op->args[0]) << ")";
  } else if (op->op.same_as(tl::clc_get_first_ctaid_y())) {
    os << "tl.clc_get_first_ctaid_y(" << PrintExpr_(op->args[0]) << ")";
  } else if (op->op.same_as(tl::clc_get_first_ctaid_z())) {
    os << "tl.clc_get_first_ctaid_z(" << PrintExpr_(op->args[0]) << ")";
  } else if (op->op.same_as(tl::ptx_mma())) {
    ICHECK(op->args.size() == 13U || op->args.size() == 14U);
    std::string shape = GetStringImmArg(op->args[0]);
    std::string A_layout = GetStringImmArg(op->args[1]);
    std::string B_layout = GetStringImmArg(op->args[2]);
    std::string A_dtype = GetStringImmArg(op->args[3]);
    std::string B_dtype = GetStringImmArg(op->args[4]);
    std::string C_dtype = GetStringImmArg(op->args[5]);
    std::string a_ref = GetVarPtr_(op->args[6]);
    std::string a_bias = PrintExpr_(op->args[7]);
    std::string b_ref = GetVarPtr_(op->args[8]);
    std::string b_bias = PrintExpr_(op->args[9]);
    std::string c_ref = GetVarPtr_(op->args[10]);
    std::string c_bias = PrintExpr_(op->args[11]);

    // Generate call to tl.ptx_mma dispatcher
    PrintIndent();
    stream << "tl.ptx_mma(\"" << shape << "\", \"" << A_layout << "\", \""
           << B_layout << "\", \"" << A_dtype << "\", \"" << B_dtype << "\", \""
           << C_dtype << "\", " << a_ref << ", " << a_bias << ", " << b_ref
           << ", " << b_bias << ", " << c_ref << ", " << c_bias << ")\n";
  } else if (op->op.same_as(tl::ptx_mma_block_scale())) {
    // Same 21 arguments as the CUDA codegen: nine configuration strings, the
    // A/B/C pointer and element-offset pairs, the two scale pointers (read as
    // one 32-bit word each) and the four scale selectors.
    ICHECK_EQ(op->args.size(), 21U);
    std::vector<std::string> config;
    for (int i = 0; i < 9; ++i) {
      if (i == 5) {
        config.push_back(std::to_string(GetIntImmArg(op->args[i])));
      } else {
        config.push_back(GetStringImmArg(op->args[i]));
      }
    }
    ICHECK(config[0] == "float32" && config[1] == "m16n8k64" &&
           config[2] == "row" && config[3] == "col" &&
           config[4] == "mxf4nvf4" && config[5] == "4" && config[6] == "e2m1" &&
           config[7] == "e2m1" && config[8] == "ue4m3")
        << "Unsupported ptx_mma_block_scale configuration: accum_dtype="
        << config[0] << ", shape=" << config[1] << ", A_layout=" << config[2]
        << ", B_layout=" << config[3] << ", kind=" << config[4]
        << ", scale_vec_size=" << config[5] << ", A_dtype=" << config[6]
        << ", B_dtype=" << config[7] << ", scale_type=" << config[8]
        << ". Currently supported: f32 m16n8k64 row.col kind::mxf4nvf4 "
           "scale_vec::4X e2m1.e2m1 f32 ue4m3.";
    PrintIndent();
    stream << "tl.ptx_mma_block_scale(";
    for (int i = 0; i < 9; ++i) {
      stream << (i == 5 ? config[i] : "\"" + config[i] + "\"") << ", ";
    }
    for (int i = 9; i < 15; i += 2) {
      stream << GetVarPtr_(op->args[i]) << ", " << PrintExpr_(op->args[i + 1])
             << ", ";
    }
    for (int i = 15; i < 21; ++i) {
      stream << PrintExpr_(op->args[i]) << (i == 20 ? ")\n" : ", ");
    }
  } else if (op->op.same_as(tl::ptx_mma_sm70())) {
    LOG(FATAL) << "Currently unsupported op: " << op->op;
  } else if (op->op.same_as(tl::ptx_mma_sp())) {
    ICHECK_EQ(op->args.size(), 16U);
    std::string shape = GetStringImmArg(op->args[0]);
    std::string A_layout = GetStringImmArg(op->args[1]);
    std::string B_layout = GetStringImmArg(op->args[2]);
    std::string A_dtype = GetStringImmArg(op->args[3]);
    std::string B_dtype = GetStringImmArg(op->args[4]);
    std::string C_dtype = GetStringImmArg(op->args[5]);
    std::string a_ref = GetVarPtr_(op->args[6]);
    std::string a_bias = PrintExpr_(op->args[7]);
    std::string b_ref = GetVarPtr_(op->args[8]);
    std::string b_bias = PrintExpr_(op->args[9]);
    std::string c_ref = GetVarPtr_(op->args[10]);
    std::string c_bias = PrintExpr_(op->args[11]);
    std::string meta_ref = GetVarPtr_(op->args[12]);
    std::string meta_bias = PrintExpr_(op->args[13]);
    std::string sparse_selector = PrintExpr_(op->args[14]);
    std::string saturate = GetBoolImmArg(op->args[15]) ? "True" : "False";

    PrintIndent();
    stream << "tl.ptx_mma_sp(\"" << shape << "\", \"" << A_layout << "\", \""
           << B_layout << "\", \"" << A_dtype << "\", \"" << B_dtype << "\", \""
           << C_dtype << "\", " << a_ref << ", " << a_bias << ", " << b_ref
           << ", " << b_bias << ", " << c_ref << ", " << c_bias << ", "
           << meta_ref << ", " << meta_bias << ", " << sparse_selector << ", "
           << saturate << ")\n";
  } else if (op->op.same_as(tl::ptx_wgmma_ss())) {
    ICHECK_EQ(op->args.size(), 15U) << "ptx_wgmma_ss expects 15 args";
    std::string shape = GetStringImmArg(op->args[0]);
    auto [m, n, k] = tl::codegen::ptx::ParseMMAShape(shape);
    bool a_is_k_major = GetBoolImmArg(op->args[1]);
    bool b_is_k_major = GetBoolImmArg(op->args[2]);
    std::string A_dtype = GetStringImmArg(op->args[3]);
    std::string B_dtype = GetStringImmArg(op->args[4]);
    std::string C_dtype = GetStringImmArg(op->args[5]);
    std::string a_desc = PrintExpr_(op->args[6]);
    std::string A_offset = PrintExpr_(op->args[7]);
    std::string b_desc = PrintExpr_(op->args[8]);
    std::string B_offset = PrintExpr_(op->args[9]);
    std::string c_ref = GetVarPtr_(op->args[10]);
    std::string c_offset = PrintExpr_(op->args[11]);
    std::string scale_out = PrintExpr_(op->args[12]);
    bool scale_in_a = GetBoolImmArg(op->args[13]);
    bool scale_in_b = GetBoolImmArg(op->args[14]);
    // tnspA = !a_is_k_major, tnspB = !b_is_k_major
    std::string tnspA = a_is_k_major ? "False" : "True";
    std::string tnspB = b_is_k_major ? "False" : "True";
    // scaleA/scaleB: True (scale_in) -> 1, False -> -1
    int scaleA = scale_in_a ? 1 : -1;
    int scaleB = scale_in_b ? 1 : -1;
    PrintIndent();
    stream << "tl.wgmma_ss(\"" << A_dtype << "\", \"" << B_dtype << "\", \""
           << C_dtype << "\", " << m << ", " << n << ", " << k << ", " << tnspA
           << ", " << tnspB << ", " << scaleA << ", " << scaleB << ", ("
           << a_desc << " + " << A_offset << "), (" << b_desc << " + "
           << B_offset << "), " << c_ref << " + " << c_offset << ", "
           << scale_out << ")\n";
  } else if (op->op.same_as(tl::ptx_wgmma_rs())) {
    ICHECK_EQ(op->args.size(), 14U) << "ptx_wgmma_rs expects 14 args";
    std::string shape = GetStringImmArg(op->args[0]);
    auto [m, n, k] = tl::codegen::ptx::ParseMMAShape(shape);
    bool b_is_k_major = GetBoolImmArg(op->args[1]);
    std::string A_dtype = GetStringImmArg(op->args[2]);
    std::string B_dtype = GetStringImmArg(op->args[3]);
    std::string C_dtype = GetStringImmArg(op->args[4]);
    std::string a_ref = GetVarPtr_(op->args[5]);
    std::string A_offset = PrintExpr_(op->args[6]);
    std::string b_desc = PrintExpr_(op->args[7]);
    std::string B_offset = PrintExpr_(op->args[8]);
    std::string c_ref = GetVarPtr_(op->args[9]);
    std::string c_offset = PrintExpr_(op->args[10]);
    std::string scale_out = PrintExpr_(op->args[11]);
    bool scale_in_a = GetBoolImmArg(op->args[12]);
    bool scale_in_b = GetBoolImmArg(op->args[13]);
    // tnspB = !b_is_k_major (A is always K-major in RS)
    std::string tnspB = b_is_k_major ? "False" : "True";
    int scaleA = scale_in_a ? 1 : -1;
    int scaleB = scale_in_b ? 1 : -1;
    PrintIndent();
    stream << "tl.wgmma_rs(\"" << A_dtype << "\", \"" << B_dtype << "\", \""
           << C_dtype << "\", " << m << ", " << n << ", " << k << ", " << tnspB
           << ", " << scaleA << ", " << scaleB << ", " << a_ref << " + "
           << A_offset << ", (" << b_desc << " + " << B_offset << "), " << c_ref
           << " + " << c_offset << ", " << scale_out << ")\n";
  } else if (op->op.same_as(tl::ptx_wgmma_sp_ss())) {
    // Same argument layout as ptx_wgmma_ss, with the sparse metadata fragment
    // (E) inserted after the B descriptor and a sparse selector immediate.
    ICHECK_EQ(op->args.size(), 18U) << "ptx_wgmma_sp_ss expects 18 args";
    std::string shape = GetStringImmArg(op->args[0]);
    auto [m, n, k] = tl::codegen::ptx::ParseMMAShape(shape);
    bool a_is_k_major = GetBoolImmArg(op->args[1]);
    bool b_is_k_major = GetBoolImmArg(op->args[2]);
    std::string A_dtype = GetStringImmArg(op->args[3]);
    std::string B_dtype = GetStringImmArg(op->args[4]);
    std::string C_dtype = GetStringImmArg(op->args[5]);
    std::string a_desc = PrintExpr_(op->args[6]);
    std::string A_offset = PrintExpr_(op->args[7]);
    std::string e_ref = GetVarPtr_(op->args[8]);
    std::string E_offset = PrintExpr_(op->args[9]);
    std::string sparse_selector = PrintExpr_(op->args[10]);
    std::string b_desc = PrintExpr_(op->args[11]);
    std::string B_offset = PrintExpr_(op->args[12]);
    std::string c_ref = GetVarPtr_(op->args[13]);
    std::string c_offset = PrintExpr_(op->args[14]);
    std::string scale_out = PrintExpr_(op->args[15]);
    bool scale_in_a = GetBoolImmArg(op->args[16]);
    bool scale_in_b = GetBoolImmArg(op->args[17]);
    std::string tnspA = a_is_k_major ? "False" : "True";
    std::string tnspB = b_is_k_major ? "False" : "True";
    int scaleA = scale_in_a ? 1 : -1;
    int scaleB = scale_in_b ? 1 : -1;
    PrintIndent();
    stream << "tl.wgmma_sp_ss(\"" << A_dtype << "\", \"" << B_dtype << "\", \""
           << C_dtype << "\", " << m << ", " << n << ", " << k << ", " << tnspA
           << ", " << tnspB << ", " << scaleA << ", " << scaleB << ", "
           << sparse_selector << ", (" << a_desc << " + " << A_offset << "), ("
           << b_desc << " + " << B_offset << "), " << c_ref << " + " << c_offset
           << ", " << scale_out << ", " << e_ref << ", " << E_offset << ")\n";
  } else if (op->op.same_as(tl::ptx_wgmma_sp_rs())) {
    ICHECK_EQ(op->args.size(), 17U) << "ptx_wgmma_sp_rs expects 17 args";
    std::string shape = GetStringImmArg(op->args[0]);
    auto [m, n, k] = tl::codegen::ptx::ParseMMAShape(shape);
    bool b_is_k_major = GetBoolImmArg(op->args[1]);
    std::string A_dtype = GetStringImmArg(op->args[2]);
    std::string B_dtype = GetStringImmArg(op->args[3]);
    std::string C_dtype = GetStringImmArg(op->args[4]);
    std::string a_ref = GetVarPtr_(op->args[5]);
    std::string A_offset = PrintExpr_(op->args[6]);
    std::string e_ref = GetVarPtr_(op->args[7]);
    std::string E_offset = PrintExpr_(op->args[8]);
    std::string sparse_selector = PrintExpr_(op->args[9]);
    std::string b_desc = PrintExpr_(op->args[10]);
    std::string B_offset = PrintExpr_(op->args[11]);
    std::string c_ref = GetVarPtr_(op->args[12]);
    std::string c_offset = PrintExpr_(op->args[13]);
    std::string scale_out = PrintExpr_(op->args[14]);
    bool scale_in_a = GetBoolImmArg(op->args[15]);
    bool scale_in_b = GetBoolImmArg(op->args[16]);
    std::string tnspB = b_is_k_major ? "False" : "True";
    int scaleA = scale_in_a ? 1 : -1;
    int scaleB = scale_in_b ? 1 : -1;
    PrintIndent();
    stream << "tl.wgmma_sp_rs(\"" << A_dtype << "\", \"" << B_dtype << "\", \""
           << C_dtype << "\", " << m << ", " << n << ", " << k << ", " << tnspB
           << ", " << scaleA << ", " << scaleB << ", " << sparse_selector
           << ", " << a_ref << " + " << A_offset << ", (" << b_desc << " + "
           << B_offset << "), " << c_ref << " + " << c_offset << ", "
           << scale_out << ", " << e_ref << ", " << E_offset << ")\n";
  } else if (op->op.same_as(tl::ptx_tcgen05_mma_ss())) {
    ICHECK_EQ(op->args.size(), 15U)
        << "ptx_tcgen05_mma_ss expects 15 arguments";
    std::string kind_dtype = GetStringImmArg(op->args[0]);
    std::string a_desc = PrintExpr_(op->args[1]);
    std::string A_offset = PrintExpr_(op->args[2]);
    std::string b_desc = PrintExpr_(op->args[3]);
    std::string B_offset = PrintExpr_(op->args[4]);
    std::string c_ref = PrintExpr_(op->args[5]);
    std::string c_offset = PrintExpr_(op->args[6]);
    std::string desc_val = PrintExpr_(op->args[7]);
    std::string scale_out = PrintExpr_(op->args[8]);
    std::string mask0 = PrintExpr_(op->args[9]);
    std::string mask1 = PrintExpr_(op->args[10]);
    std::string mask2 = PrintExpr_(op->args[11]);
    std::string mask3 = PrintExpr_(op->args[12]);
    bool enable_ws = GetBoolImmArg(op->args[13]);
    bool enable_2cta = GetBoolImmArg(op->args[14]);
    PrintIndent();
    if (enable_ws) {
      ICHECK(!enable_2cta)
          << "enable_ws and enable_2cta cannot be true at the same time";
      stream << "tl.tcgen05mma_ws_ss(\"" << kind_dtype << "\", (" << a_desc
             << " + " << A_offset << "), (" << b_desc << " + " << B_offset
             << "), " << c_ref << "[0] + " << c_offset << ", " << desc_val
             << ", " << scale_out << ")\n";
    } else {
      stream << "tl.tcgen05mma_ss(\"" << kind_dtype << "\", (" << a_desc
             << " + " << A_offset << "), (" << b_desc << " + " << B_offset
             << "), " << c_ref << "[0] + " << c_offset << ", " << desc_val
             << ", " << scale_out << ", " << mask0 << ", " << mask1 << ", "
             << mask2 << ", " << mask3
             << ", use_2cta=" << (enable_2cta ? "True" : "False") << ")\n";
    }
  } else if (op->op.same_as(tl::ptx_tcgen05_mma_ts())) {
    ICHECK_EQ(op->args.size(), 14U)
        << "ptx_tcgen05_mma_ts expects 14 arguments";
    std::string kind_dtype = GetStringImmArg(op->args[0]);
    std::string a_ref = PrintExpr_(op->args[1]);
    std::string A_offset = PrintExpr_(op->args[2]);
    std::string b_desc = PrintExpr_(op->args[3]);
    std::string B_offset = PrintExpr_(op->args[4]);
    std::string c_ref = PrintExpr_(op->args[5]);
    std::string c_offset = PrintExpr_(op->args[6]);
    std::string desc_val = PrintExpr_(op->args[7]);
    std::string scale_out = PrintExpr_(op->args[8]);
    std::string mask0 = PrintExpr_(op->args[9]);
    std::string mask1 = PrintExpr_(op->args[10]);
    std::string mask2 = PrintExpr_(op->args[11]);
    std::string mask3 = PrintExpr_(op->args[12]);
    bool enable_2cta = GetBoolImmArg(op->args[13]);
    PrintIndent();
    stream << "tl.tcgen05mma_ts(\"" << kind_dtype << "\", " << a_ref << "[0] + "
           << A_offset << ", (" << b_desc << " + " << B_offset << "), " << c_ref
           << "[0] + " << c_offset << ", " << desc_val << ", " << scale_out
           << ", " << mask0 << ", " << mask1 << ", " << mask2 << ", " << mask3
           << ", use_2cta=" << (enable_2cta ? "True" : "False") << ")\n";
  } else if (op->op.same_as(tl::ptx_tcgen05_mma_blockscaled_ss())) {
    ICHECK_EQ(op->args.size(), 16U)
        << "ptx_tcgen05_mma_blockscaled_ss expects 16 arguments";
    std::string kind_dtype = GetStringImmArg(op->args[0]);
    std::string a_desc = PrintExpr_(op->args[1]);
    std::string A_offset = PrintExpr_(op->args[2]);
    std::string b_desc = PrintExpr_(op->args[3]);
    std::string B_offset = PrintExpr_(op->args[4]);
    std::string c_ref = PrintExpr_(op->args[5]);
    std::string c_offset = PrintExpr_(op->args[6]);
    std::string desc_val = PrintExpr_(op->args[7]);
    std::string scale_out = PrintExpr_(op->args[8]);
    std::string sfa_ref = PrintExpr_(op->args[9]);
    std::string sfa_offset = PrintExpr_(op->args[10]);
    std::string sfb_ref = PrintExpr_(op->args[11]);
    std::string sfb_offset = PrintExpr_(op->args[12]);
    bool enable_2cta = GetBoolImmArg(op->args[15]);
    PrintIndent();
    stream << "tl.tcgen05mma_blockscaled_ss(\"" << kind_dtype << "\", ("
           << a_desc << " + " << A_offset << "), (" << b_desc << " + "
           << B_offset << "), " << c_ref << "[0] + " << c_offset << ", "
           << desc_val << ", " << scale_out << ", " << sfa_ref << "[0] + "
           << sfa_offset << ", " << sfb_ref << "[0] + " << sfb_offset
           << ", use_2cta=" << (enable_2cta ? "True" : "False") << ")\n";
  } else if (op->op.same_as(tl::tcgen05_ld())) {
    ICHECK(op->args.size() == 6U || op->args.size() == 7U)
        << "tcgen05_ld expects 6 or 7 arguments";
    int64_t inst_bits = GetIntImmArg(op->args[0]);
    int64_t chunks = GetIntImmArg(op->args[1]);
    bool pack16 = GetBoolImmArg(op->args[2]);
    std::string tmem_start_col = PrintExpr_(op->args[3]);
    std::string col_offset = PrintExpr_(op->args[4]);
    // The optional datapath count selects the half-subpartition (16dp)
    // wrappers; a six-argument call from before it existed means the
    // sub-partition-filling 32dp wrappers.
    bool has_datapaths = op->args.size() == 7U;
    int64_t datapaths = has_datapaths ? GetIntImmArg(op->args[5]) : 32;
    std::string dst_ptr = PrintExpr_(op->args[has_datapaths ? 6 : 5]);
    PrintIndent();
    stream << "tl.tcgen05_ld_" << datapaths << "dp" << inst_bits << "bNx("
           << chunks << ", " << (pack16 ? "True" : "False") << ", "
           << tmem_start_col << ", " << col_offset << ", " << dst_ptr << ")\n";
  } else if (op->op.same_as(tl::tcgen05_st())) {
    ICHECK(op->args.size() == 6U || op->args.size() == 7U)
        << "tcgen05_st expects 6 or 7 arguments";
    int64_t inst_bits = GetIntImmArg(op->args[0]);
    int64_t chunks = GetIntImmArg(op->args[1]);
    bool unpack16 = GetBoolImmArg(op->args[2]);
    std::string tmem_start_col = PrintExpr_(op->args[3]);
    std::string col_offset = PrintExpr_(op->args[4]);
    // The optional datapath count selects the half-subpartition (16dp)
    // wrappers; a six-argument call from before it existed means the
    // sub-partition-filling 32dp wrappers.
    bool has_datapaths = op->args.size() == 7U;
    int64_t datapaths = has_datapaths ? GetIntImmArg(op->args[5]) : 32;
    std::string src_ptr = PrintExpr_(op->args[has_datapaths ? 6 : 5]);
    PrintIndent();
    stream << "tl.tcgen05_st_" << datapaths << "dp" << inst_bits << "bNx("
           << chunks << ", " << (unpack16 ? "True" : "False") << ", "
           << tmem_start_col << ", " << col_offset << ", " << src_ptr << ")\n";
  } else if (op->op.same_as(tl::tcgen05_mma_arrive())) {
    ICHECK_EQ(op->args.size(), 1U) << "tcgen05_mma_arrive expects 1 argument";
    PrintIndent();
    bool use_2cta = GetBoolAnnotation(op, "use_2cta");
    stream << "tl.tcgen05_mma_arrive(" << PrintExpr_(op->args[0])
           << ", use_2cta=" << (use_2cta ? "True" : "False") << ")\n";
  } else if (op->op.same_as(tl::tcgen05_before_thread_sync())) {
    ICHECK_EQ(op->args.size(), 0U)
        << "tcgen05_before_thread_sync expects no arguments";
    PrintIndent();
    stream << "tl.tcgen05_before_thread_sync()\n";
  } else if (op->op.same_as(tl::tcgen05_after_thread_sync())) {
    ICHECK_EQ(op->args.size(), 0U)
        << "tcgen05_after_thread_sync expects no arguments";
    PrintIndent();
    stream << "tl.tcgen05_after_thread_sync()\n";
  } else if (op->op.same_as(tl::ptx_tcgen05_cp_warpx4())) {
    ICHECK_EQ(op->args.size(), 3U)
        << "ptx_tcgen05_cp_warpx4 expects 3 arguments";
    std::string smem_ptr = PrintExpr_(op->args[0]);
    std::string tmem_ptr = PrintExpr_(op->args[1]);
    std::string tmem_col_offset = PrintExpr_(op->args[2]);
    bool use_2cta = GetBoolAnnotation(op, "use_2cta");
    PrintIndent();
    stream << "tl.tcgen05_cp_warpx4(" << smem_ptr << ", " << tmem_ptr << ", "
           << tmem_col_offset << ", use_2cta=" << (use_2cta ? "True" : "False")
           << ")\n";
  } else if (op->op.same_as(tl::ptx_tcgen05_sf_warp_transpose())) {
    ICHECK_EQ(op->args.size(), 1U)
        << "ptx_tcgen05_sf_warp_transpose expects 1 argument";
    PrintIndent();
    stream << "tl.tcgen05_sf_warp_transpose(" << PrintExpr_(op->args[0])
           << ")\n";
  } else if (op->op.same_as(tl::mma_store())) {
    LOG(FATAL) << "Currently unsupported op: " << op->op;
  } else if (op->op.same_as(tl::mma_fill())) {
    LOG(FATAL) << "Currently unsupported op: " << op->op;
  } else if (op->op.same_as(tl::ptx_cp_async_bulk())) {
    LOG(FATAL) << "Currently unsupported op: " << op->op;
  } else if (op->op.same_as(tl::ptx_st_bulk_shared())) {
    LOG(FATAL) << "Currently unsupported op: " << op->op;
  } else if (op->op.same_as(tl::ptx_wait_barrier())) {
    LOG(FATAL) << "Currently unsupported op: " << op->op;
  } else if (op->op.same_as(tl::ptx_ldg32())) {
    LOG(FATAL) << "Currently unsupported op: " << op->op;
  } else if (op->op.same_as(tirx::reinterpret_op())) {
    if (const auto *tgt_ptr = op->ty.as<PtrTypeObj>()) {
      if (const auto *prim = tgt_ptr->element_type.as<PrimTypeObj>()) {
        os << "tl.recast_ptr(" << PrintExpr_(op->args[0]) << ", dtype=";
        PrintType(ffi::GetRef<PrimType>(prim), os);
        os << ")";
      } else {
        os << PrintExpr_(op->args[0]);
      }
      return;
    }
    PrimType tgt_dtype = op->ty.as_or_throw<PrimType>();
    PrimType src_dtype = op->args[0].as_or_throw<PrimExpr>().ty();
    // A Float4E2M1FN scalar is 4 bits; reinterpreting it as uint8 zero-extends
    // the nibble, matching the packed-FP4 handling in the CUDA codegen.
    if (src_dtype.IsScalar() && tgt_dtype.IsScalar() &&
        IsFloat4E2M1FN(src_dtype) && IsUInt(tgt_dtype) &&
        tgt_dtype.bits() == 8) {
      os << "tl.f4e2m1_to_uint8(" << PrintExpr_(op->args[0]) << ")";
      return;
    }
    ICHECK_EQ(tgt_dtype.lanes() * tgt_dtype.bits(),
              src_dtype.lanes() * src_dtype.bits())
        << "reinterpret expects source and target to have the same number of "
           "bits";

    const auto *load = op->args[0].as<TensorLoadObj>();
    if (load) {
      TensorVar buf = load->source.as_or_throw<TensorVar>();
      std::string scope =
          GetCuTeTensorScopeName(buf.get(), alloc_storage_scope_);
      if (scope == "local.var") {
        std::string expr_str = GetBufferRef_(
            src_dtype, buf.get(), LinearizeBufferIndices_(buf, load->indices));
        os << "tl.bitcast(" << expr_str << ", ";
        PrintType(tl::ElementOf(tgt_dtype), os);
        os << ")";
        return;
      }

      // Path 1: TensorLoad - use recast_ptr for memory access
      PrimExpr index = LinearizeBufferIndices_(buf, load->indices);
      if (const auto *node = index.as<prim::RampObj>(); node) {
        auto p_stride = tl::AsConstInt(node->stride);
        ICHECK(p_stride.has_value());
        ICHECK_EQ(*p_stride, 1) << "reinterpret expects contiguous elements";
        index = node->base;
      } else {
        tvm::PVar<PrimExpr> ramp_base;
        if (tvm::ramp(ramp_base, 1, tgt_dtype.lanes()).Match(index)) {
          index = ramp_base.Eval();
        }
      }

      auto ptr_str = GetBufferPtr_(buf, index);
      os << "tl.make_tensor(tl.recast_ptr(" << ptr_str << ", dtype=";
      PrintType(tl::ElementOf(tgt_dtype), os);
      os << "), (" << tgt_dtype.lanes() << ",)"
         << UnsignedViewDType(tl::ElementOf(tgt_dtype)) << ")";
      if (tgt_dtype.IsScalar()) {
        os << "[0]";
      } else {
        os << ".load()";
      }
    } else {
      // Path 2: General expression - use arith.bitcast
      std::string expr_str = PrintExpr_(op->args[0]);
      os << "tl.bitcast(" << expr_str << ", ";
      PrintType(tl::ElementOf(tgt_dtype), os);
      os << ")";
    }
  } else if (op->op.same_as(tirx::gpu_thread_return_op())) {
    os << "return";
  } else if (op->op.same_as(tl::shfl_sync())) {
    ICHECK_EQ(op->args.size(), 4U)
        << "tl.shfl_sync expects <mask, value, src_lane, width>.";
    os << "tl.__shfl_sync(" << PrintExpr_(op->args[0]) << ", "
       << PrintExpr_(op->args[1]) << ", " << PrintExpr_(op->args[2]) << ", "
       << PrintExpr_(op->args[3]) << ")";
  } else if (op->op.same_as(tl::shfl_xor_sync())) {
    ICHECK_EQ(op->args.size(), 4U)
        << "tl.shfl_xor_sync expects <mask, value, lane_mask, width>.";
    os << "tl.__shfl_xor_sync(" << PrintExpr_(op->args[0]) << ", "
       << PrintExpr_(op->args[1]) << ", " << PrintExpr_(op->args[2]) << ", "
       << PrintExpr_(op->args[3]) << ")";
  } else if (op->op.same_as(tl::shfl_down_sync())) {
    ICHECK_EQ(op->args.size(), 4U)
        << "tl.shfl_down_sync expects <mask, value, delta, width>.";
    os << "tl.__shfl_down_sync(" << PrintExpr_(op->args[0]) << ", "
       << PrintExpr_(op->args[1]) << ", " << PrintExpr_(op->args[2]) << ", "
       << PrintExpr_(op->args[3]) << ")";
  } else if (op->op.same_as(tl::shfl_up_sync())) {
    ICHECK_EQ(op->args.size(), 4U)
        << "tl.shfl_up_sync expects <mask, value, delta, width>.";
    os << "tl.__shfl_up_sync(" << PrintExpr_(op->args[0]) << ", "
       << PrintExpr_(op->args[1]) << ", " << PrintExpr_(op->args[2]) << ", "
       << PrintExpr_(op->args[3]) << ")";
  } else if (op->op.same_as(tl::match_any_sync())) {
    ICHECK_EQ(op->args.size(), 2U)
        << "tl.match_any_sync expects <mask, value>.";
    os << "tl.__match_any_sync(" << PrintExpr_(op->args[0]) << ", "
       << PrintExpr_(op->args[1]) << ")";
  } else if (op->op.same_as(tl::match_all_sync())) {
    ICHECK_EQ(op->args.size(), 2U)
        << "tl.match_all_sync expects <mask, value>.";
    // The helper drops __match_all_sync's pred output, as the CUDA codegen
    // does; a non-zero result implies pred == 1.
    os << "tl.__match_all_sync(" << PrintExpr_(op->args[0]) << ", "
       << PrintExpr_(op->args[1]) << ")";
  } else if (op->op.same_as(tl::any_sync())) {
    ICHECK_EQ(op->args.size(), 2U) << "tl.any_sync expects <mask, predicate>.";
    os << "tl.__any_sync(" << PrintExpr_(op->args[0]) << ", "
       << PrintExpr_(op->args[1]) << ")";
  } else if (op->op.same_as(tl::all_sync())) {
    ICHECK_EQ(op->args.size(), 2U) << "tl.all_sync expects <mask, predicate>.";
    os << "tl.__all_sync(" << PrintExpr_(op->args[0]) << ", "
       << PrintExpr_(op->args[1]) << ")";
  } else if (op->op.same_as(tl::ballot_sync())) {
    ICHECK_EQ(op->args.size(), 2U)
        << "tl.ballot_sync expects <mask, predicate>.";
    // The 32-bit ballot is zero-extended to uint64 inside the helper.
    os << "tl.ballot_sync(" << PrintExpr_(op->args[0]) << ", "
       << PrintExpr_(op->args[1]) << ")";
  } else if (op->op.same_as(tl::ballot())) {
    ICHECK_EQ(op->args.size(), 1U) << "tl.ballot expects <predicate>.";
    os << "tl.ballot(" << PrintExpr_(op->args[0]) << ")";
  } else if (op->op.same_as(tl::activemask())) {
    ICHECK(op->args.empty()) << "tl.activemask takes no arguments.";
    os << "tl.activemask()";
  } else if (op->op.same_as(tl::syncthreads_count())) {
    ICHECK_EQ(op->args.size(), 1U)
        << "tl.syncthreads_count expects <predicate>.";
    os << "tl.__syncthreads_count(" << PrintExpr_(op->args[0]) << ")";
  } else if (op->op.same_as(tl::syncthreads_and())) {
    ICHECK_EQ(op->args.size(), 1U) << "tl.syncthreads_and expects <predicate>.";
    os << "tl.__syncthreads_and(" << PrintExpr_(op->args[0]) << ")";
  } else if (op->op.same_as(tl::syncthreads_or())) {
    ICHECK_EQ(op->args.size(), 1U) << "tl.syncthreads_or expects <predicate>.";
    os << "tl.__syncthreads_or(" << PrintExpr_(op->args[0]) << ")";
  } else if (op->op.same_as(tl::named_barrier_arrive())) {
    ICHECK_EQ(op->args.size(), 2U)
        << "tl.named_barrier_arrive expects <barrier_id, thread_count>.";
    std::string barrier_id = PrintExpr_(op->args[0]);
    std::string thread_count = PrintExpr_(op->args[1]);
    PrintIndent();
    stream << "tl.named_barrier_arrive(" << barrier_id << ", " << thread_count
           << ")\n";
  } else if (op->op.same_as(tl::__ffs())) {
    ICHECK_EQ(op->args.size(), 1U) << "T.__ffs expects one argument.";
    PrimType arg_dtype = op->args[0].as_or_throw<PrimExpr>().ty();
    ICHECK(IsInt(arg_dtype) || IsUInt(arg_dtype))
        << "T.__ffs expects an integer argument, but got " << arg_dtype;
    ICHECK(arg_dtype.bits() == 32 || arg_dtype.bits() == 64)
        << "T.__ffs expects a 32-bit or 64-bit integer argument, but got "
        << arg_dtype;
    os << (arg_dtype.bits() == 64 ? "tl.__ffsll(" : "tl.__ffs(")
       << PrintExpr_(op->args[0]) << ")";
  } else if (op->op.same_as(tl::__fns())) {
    ICHECK_EQ(op->args.size(), 3U)
        << "T.__fns expects three arguments: mask, base, offset.";
    PrimType mask_dtype = op->args[0].as_or_throw<PrimExpr>().ty();
    ICHECK(IsInt(mask_dtype) || IsUInt(mask_dtype))
        << "T.__fns expects an integer mask argument, but got " << mask_dtype;
    ICHECK(mask_dtype.bits() == 32)
        << "T.__fns expects a 32-bit integer mask argument, but got "
        << mask_dtype;
    os << "tl.__fns(" << PrintExpr_(op->args[0]) << ", "
       << PrintExpr_(op->args[1]) << ", " << PrintExpr_(op->args[2]) << ")";
  } else if (op->op.same_as(tl::__ldg())) {
    const auto *load =
        op->args.empty() ? nullptr : op->args[0].as<TensorLoadObj>();
    ICHECK(load) << "T.__ldg expects a TensorLoad as the first argument.";
    PrimType dtype = op->ty.as_or_throw<PrimType>();
    ICHECK(dtype.IsScalar())
        << "T.__ldg on CuTeDSL supports scalar loads only, but got " << dtype;
    bool has_overload = ((IsInt(dtype) || IsUInt(dtype)) &&
                         (dtype.bits() == 8 || dtype.bits() == 16 ||
                          dtype.bits() == 32 || dtype.bits() == 64)) ||
                        IsFloat16(dtype) || IsBFloat16(dtype) ||
                        dtype == PrimType::Float(32) ||
                        dtype == PrimType::Float(64);
    ICHECK(has_overload) << "T.__ldg has no CUDA __ldg overload for "
                         << dtype->dtype;
    TensorVar buf = load->source.as_or_throw<TensorVar>();
    ICHECK(buf.dtype() == dtype)
        << "T.__ldg expects the load dtype to match the buffer dtype "
        << buf.dtype()->dtype << ", but got " << dtype->dtype;
    os << "tl.__ldg("
       << GetBufferPtr_(buf, LinearizeBufferIndices_(buf, load->indices))
       << ", " << DTypeToString(dtype) << ")";
  } else if (op->op.same_as(tl::rng_rand())) {
    ICHECK(rng_state_declared_)
        << "T.rng_rand requires a preceding T.rng_init in the same kernel";
    os << "tl.rng_rand(" << rng_state_name_ << ")";
  } else if (op->op.same_as(tl::rng_rand_float())) {
    ICHECK(rng_state_declared_) << "T.rng_rand_float requires a preceding "
                                   "T.rng_init in the same kernel";
    ICHECK_EQ(op->args.size(), 1U)
        << "tl.rng_rand_float expects the distribution name.";
    PrimType op_ty = op->ty.as_or_throw<PrimType>();
    os << "tl.rng_rand_float(" << rng_state_name_ << ", "
       << (op_ty.bits() == 64 ? "64" : "32") << ", \""
       << GetStringImmArg(op->args[0]) << "\")";
  } else if (op->op.same_as(tl::ldg32()) || op->op.same_as(tl::ldg64()) ||
             op->op.same_as(tl::ldg128()) || op->op.same_as(tl::ldg256()) ||
             op->op.same_as(tl::lds32()) || op->op.same_as(tl::lds64()) ||
             op->op.same_as(tl::lds128())) {
    // ldgN/ldsN(ptr[, pred]) -> uint32 / uint32xN, mirroring
    // tl::load_global_N[_conditional] and tl::load_shared_N.
    const std::string name(op->op.as_or_throw<Op>()->name);
    bool is_global =
        op->op.same_as(tl::ldg32()) || op->op.same_as(tl::ldg64()) ||
        op->op.same_as(tl::ldg128()) || op->op.same_as(tl::ldg256());
    int lanes = std::stoi(name.substr(6)) / 32;
    PrimType op_ty = op->ty.as_or_throw<PrimType>();
    ICHECK(op_ty == PrimType::UInt(32, lanes))
        << "T." << name.substr(3) << " must return "
        << PrimType::UInt(32, lanes)->dtype << ", but got " << op_ty->dtype;
    if (is_global) {
      ICHECK(op->args.size() == 1U || op->args.size() == 2U)
          << "T." << name.substr(3)
          << " expects a pointer and an optional predicate.";
    } else {
      ICHECK_EQ(op->args.size(), 1U)
          << "T." << name.substr(3) << " expects a pointer argument.";
    }
    std::string call = name + "(" + PrintBytePointerExpr_(op->args[0]);
    if (op->args.size() > 1) {
      call += ", " + PrintExpr_(op->args[1]);
    }
    call += ")";
    if (lanes == 1) {
      os << call;
    } else {
      PrintVecHelperResult_(op_ty, call, os);
    }
  } else if (op->op.same_as(tl::stg32()) || op->op.same_as(tl::stg64()) ||
             op->op.same_as(tl::stg128()) || op->op.same_as(tl::stg256()) ||
             op->op.same_as(tl::sts32()) || op->op.same_as(tl::sts64()) ||
             op->op.same_as(tl::sts128())) {
    // stgN/stsN(ptr, value[, pred]), mirroring tl::store_global_N[_conditional]
    // and tl::store_shared_N. The value is passed the way the CUDA parameter
    // accepts it: 32-bit stores convert a scalar to uint32_t, 64/128-bit
    // stores take exactly uint2/uint4, and 256-bit stores take the bits of
    // any 32-byte value.
    const std::string name(op->op.as_or_throw<Op>()->name);
    bool is_global =
        op->op.same_as(tl::stg32()) || op->op.same_as(tl::stg64()) ||
        op->op.same_as(tl::stg128()) || op->op.same_as(tl::stg256());
    int bits = std::stoi(name.substr(6));
    if (is_global) {
      ICHECK(op->args.size() == 2U || op->args.size() == 3U)
          << "T." << name.substr(3)
          << " expects pointer and value arguments and an optional predicate.";
    } else {
      ICHECK_EQ(op->args.size(), 2U)
          << "T." << name.substr(3) << " expects pointer and value arguments.";
    }
    PrimExpr value = op->args[1].as_or_throw<PrimExpr>();
    PrimType value_dtype = value.ty();
    if (bits == 32) {
      ICHECK(value_dtype.IsScalar() &&
             (IsInt(value_dtype) || IsUInt(value_dtype) ||
              IsBool(value_dtype) || IsFloat16(value_dtype) ||
              IsBFloat16(value_dtype) || value_dtype == PrimType::Float(32) ||
              value_dtype == PrimType::Float(64)))
          << "T." << name.substr(3)
          << " expects a scalar value convertible to uint32, but got "
          << value_dtype->dtype;
      if (value_dtype != PrimType::UInt(32)) {
        value = prim::Cast(PrimType::UInt(32), value);
      }
    } else if (bits == 256) {
      ICHECK_EQ(value_dtype.bits() * value_dtype.lanes(), 256)
          << "T.stg256 expects a 256-bit value, but got " << value_dtype->dtype;
    } else {
      ICHECK(value_dtype == PrimType::UInt(32, bits / 32))
          << "T." << name.substr(3) << " expects a "
          << PrimType::UInt(32, bits / 32)->dtype << " value, but got "
          << value_dtype->dtype;
    }
    std::string ptr = PrintBytePointerExpr_(op->args[0]);
    std::string value_str = PrintExpr_(value);
    std::string pred =
        op->args.size() > 2 ? ", " + PrintExpr_(op->args[2]) : std::string();
    PrintIndent();
    stream << name << "(" << ptr << ", " << value_str << pred << ")\n";
  } else if (op->op.same_as(tl::get_lane_idx())) {
    // get_lane_idx(warp_size?) -> threadIdx.x % warp_size
    ICHECK_LE(op->args.size(), 1U)
        << "tl.get_lane_idx expects at most one argument <warp_size>.";
    std::string warp_size = op->args.empty() ? "32" : PrintExpr_(op->args[0]);
    os << "(tl.thread_idx() % " << warp_size << ")";
  } else if (op->op.same_as(tl::get_warp_idx_sync())) {
    // get_warp_idx_sync(warp_size?) -> threadIdx.x // warp_size
    ICHECK_LE(op->args.size(), 1U)
        << "tl.get_warp_idx_sync expects at most one argument <warp_size>.";
    std::string warp_size = op->args.empty() ? "32" : PrintExpr_(op->args[0]);
    os << "(tl.thread_idx() // " << warp_size << ")";
  } else if (op->op.same_as(tl::get_warp_idx())) {
    // get_warp_idx(warp_size?) -> threadIdx.x // warp_size
    ICHECK_LE(op->args.size(), 1U)
        << "tl.get_warp_idx expects at most one argument <warp_size>.";
    std::string warp_size = op->args.empty() ? "32" : PrintExpr_(op->args[0]);
    os << "(tl.thread_idx() // " << warp_size << ")";
  } else if (op->op.same_as(tl::get_warp_group_idx())) {
    // get_warp_group_idx(warp_size?, warps_per_group?) ->
    //   threadIdx.x // (warp_size * warps_per_group)
    ICHECK_LE(op->args.size(), 2U)
        << "tl.get_warp_group_idx expects <warp_size, warps_per_group>.";
    std::string warp_size = !op->args.empty() ? PrintExpr_(op->args[0]) : "32";
    std::string warps_per_group =
        op->args.size() >= 2 ? PrintExpr_(op->args[1]) : "4";
    os << "(tl.thread_idx() // (" << warp_size << " * " << warps_per_group
       << "))";
  } else if (op->op.same_as(tl::tl_shuffle_elect())) {
    os << "tl.shuffle_elect(" << PrintExpr_(op->args[0]) << ")";
  } else if (op->op.same_as(tl::initialize_wgmma_descriptor())) {
    // TIR args: (descriptor, start_address, layout_type, leading, stride)
    // Python args: (layout_type, leading, stride, desc, start_address)
    ICHECK_EQ(op->args.size(), 5U)
        << "initialize_wgmma_descriptor expects 5 arguments";
    std::string descriptor = PrintExpr_(op->args[0]);
    std::string start_address = PrintExpr_(op->args[1]);
    std::string layout_type = PrintExpr_(op->args[2]);
    std::string leading = PrintExpr_(op->args[3]);
    std::string stride = PrintExpr_(op->args[4]);
    os << "tl.initialize_wgmma_descriptor(" << layout_type << ", " << leading
       << ", " << stride << ", " << descriptor << ", " << start_address << ")";
  } else if (op->op.same_as(tl::initialize_tcgen05_descriptor())) {
    ICHECK_EQ(op->args.size(), 7U)
        << "initialize_tcgen05_descriptor expects 7 arguments";
    std::string descriptor = PrintExpr_(op->args[0]);
    std::string start_address = PrintBytePointerExpr_(op->args[1]);
    std::string leading = PrintExpr_(op->args[2]);
    std::string stride = PrintExpr_(op->args[3]);
    std::string base_offset = PrintExpr_(op->args[4]);
    std::string leading_abs = PrintExpr_(op->args[5]);
    std::string swizzle_mode = PrintExpr_(op->args[6]);
    os << "tl.initialize_tcgen05_descriptor(" << descriptor << ", "
       << start_address << ", " << leading << ", " << stride << ", "
       << base_offset << ", " << leading_abs << ", " << swizzle_mode << ")";
  } else if (op->op.same_as(tl::increase_descriptor_offset())) {
    ICHECK_EQ(op->args.size(), 2U)
        << "increase_descriptor_offset expects 2 arguments";
    std::string descriptor = PrintExpr_(op->args[0]);
    std::string offset = PrintExpr_(op->args[1]);
    os << "tl.increase_descriptor_offset(" << descriptor << ", " << offset
       << ")";
  } else if (op->op.same_as(tl::__exp())) {
    os << "tl.exp(" << PrintExpr_(op->args[0]) << ", fastmath=True)";
  } else if (op->op.same_as(tl::__exp10())) {
    os << "tl.exp10(" << PrintExpr_(op->args[0]) << ", fastmath=True)";
  } else if (op->op.same_as(tl::__log())) {
    os << "tl.log(" << PrintExpr_(op->args[0]) << ", fastmath=True)";
  } else if (op->op.same_as(tl::__log2())) {
    os << "tl.log2(" << PrintExpr_(op->args[0]) << ", fastmath=True)";
  } else if (op->op.same_as(tl::__log10())) {
    os << "tl.log10(" << PrintExpr_(op->args[0]) << ", fastmath=True)";
  } else if (op->op.same_as(tl::__tan())) {
    os << "tl.tan(" << PrintExpr_(op->args[0]) << ", fastmath=True)";
  } else if (op->op.same_as(tl::__cos())) {
    os << "tl.cos(" << PrintExpr_(op->args[0]) << ", fastmath=True)";
  } else if (op->op.same_as(tl::__sin())) {
    os << "tl.sin(" << PrintExpr_(op->args[0]) << ", fastmath=True)";
  } else if (op->op.same_as(tl::fast_rcp())) {
    os << "(1.0 / " << PrintExpr_(op->args[0]) << ")";
  } else if (op->op.same_as(tl::ieee_add())) {
    // ieee_add(a, b, rounding_mode)
    std::string rounding_mode = GetStringImmArg(op->args[2]);
    os << "tl.ieee_fadd(" << PrintExpr_(op->args[0]) << ", "
       << PrintExpr_(op->args[1]) << ", rounding=\"" << rounding_mode << "\")";
  } else if (op->op.same_as(tl::ieee_sub())) {
    std::string rounding_mode = GetStringImmArg(op->args[2]);
    os << "tl.ieee_fsub(" << PrintExpr_(op->args[0]) << ", "
       << PrintExpr_(op->args[1]) << ", rounding=\"" << rounding_mode << "\")";
  } else if (op->op.same_as(tl::ieee_mul())) {
    std::string rounding_mode = GetStringImmArg(op->args[2]);
    os << "tl.ieee_fmul(" << PrintExpr_(op->args[0]) << ", "
       << PrintExpr_(op->args[1]) << ", rounding=\"" << rounding_mode << "\")";
  } else if (op->op.same_as(tl::ieee_fmaf())) {
    // ieee_fmaf(a, b, c, rounding_mode)
    std::string rounding_mode = GetStringImmArg(op->args[3]);
    os << "tl.ieee_fmaf(" << PrintExpr_(op->args[0]) << ", "
       << PrintExpr_(op->args[1]) << ", " << PrintExpr_(op->args[2])
       << ", rounding=\"" << rounding_mode << "\")";
  } else if (op->op.same_as(tl::ieee_frcp())) {
    std::string rounding_mode = GetStringImmArg(op->args[1]);
    os << "tl.ieee_frcp(" << PrintExpr_(op->args[0]) << ", rounding=\""
       << rounding_mode << "\")";
  } else if (op->op.same_as(tl::ieee_fsqrt())) {
    std::string rounding_mode = GetStringImmArg(op->args[1]);
    os << "tl.ieee_fsqrt(" << PrintExpr_(op->args[0]) << ", rounding=\""
       << rounding_mode << "\")";
  } else if (op->op.same_as(tl::ieee_frsqrt())) {
    os << "tl.rsqrt(" << PrintExpr_(op->args[0]) << ")";
  } else if (op->op.same_as(tl::ieee_fdiv())) {
    std::string rounding_mode = GetStringImmArg(op->args[2]);
    os << "tl.ieee_fdiv(" << PrintExpr_(op->args[0]) << ", "
       << PrintExpr_(op->args[1]) << ", rounding=\"" << rounding_mode << "\")";
  } else if (op->op.same_as(tl::fma()) || op->op.same_as(tl::fmul())) {
    // Round-to-nearest fma/mul map onto the IEEE helpers with the fixed
    // "rn" mode. The CuTeDSL helpers are scalar-only, so vector calls are
    // expanded per lane through a register tensor.
    bool is_fma = op->op.same_as(tl::fma());
    const char *py_func = is_fma ? "tl.ieee_fmaf" : "tl.ieee_fmul";
    PrimType op_ty = op->ty.as_or_throw<PrimType>();
    if (op_ty.IsScalar()) {
      os << py_func << "(" << PrintExpr_(op->args[0]) << ", "
         << PrintExpr_(op->args[1]);
      if (is_fma) {
        os << ", " << PrintExpr_(op->args[2]);
      }
      os << ", rounding=\"rn\")";
    } else {
      int lanes = op_ty.lanes();
      std::vector<std::string> vec_ids;
      vec_ids.reserve(op->args.size());
      for (const Expr &raw_arg : op->args) {
        PrimExpr arg = raw_arg.as_or_throw<PrimExpr>();
        ICHECK_EQ(arg.ty().lanes(), lanes)
            << "tl." << (is_fma ? "fma" : "fmul")
            << " expects vectorized arguments to share the call lanes";
        vec_ids.push_back(SSAGetID(PrintExpr_(arg), arg->ty));
      }
      std::string sret = name_supply_->FreshName(is_fma ? "_fma" : "_fmul");
      PrintIndent();
      stream << sret << " = tl.make_rmem_tensor((" << lanes << ",), ";
      PrintType(tl::ElementOf(op_ty), stream);
      stream << ")\n";
      for (int i = 0; i < lanes; ++i) {
        std::ostringstream value;
        value << py_func << "(";
        for (size_t j = 0; j < vec_ids.size(); ++j) {
          if (j != 0) {
            value << ", ";
          }
          PrintVecElemLoad_(vec_ids[j],
                            op->args[j].as_or_throw<PrimExpr>().ty(), i, value);
        }
        value << ", rounding=\"rn\")";
        PrintVecElemStore_(sret, op_ty, i, value.str());
      }
      os << sret << ".load()";
    }
  } else if (op->op.same_as(tl::warp_reduce_sum())) {
    os << "tl.warp_reduce_sum(" << PrintExpr_(op->args[0]) << ")";
  } else if (op->op.same_as(tl::warp_reduce_max())) {
    os << "tl.warp_reduce_max(" << PrintExpr_(op->args[0]) << ")";
  } else if (op->op.same_as(tl::warp_reduce_min())) {
    os << "tl.warp_reduce_min(" << PrintExpr_(op->args[0]) << ")";
  } else if (op->op.same_as(tl::warp_reduce_bitand())) {
    os << "tl.warp_reduce_bitand(" << PrintExpr_(op->args[0]) << ")";
  } else if (op->op.same_as(tl::warp_reduce_bitor())) {
    os << "tl.warp_reduce_bitor(" << PrintExpr_(op->args[0]) << ")";
  } else if (op->op.same_as(tl::add2())) {
    ICHECK_EQ(op->args.size(), 2U);
    os << "(" << PrintExpr_(op->args[0]) << " + " << PrintExpr_(op->args[1])
       << ")";
  } else if (op->op.same_as(tl::sub2())) {
    ICHECK_EQ(op->args.size(), 2U);
    os << "(" << PrintExpr_(op->args[0]) << " - " << PrintExpr_(op->args[1])
       << ")";
  } else if (op->op.same_as(tl::mul2())) {
    ICHECK_EQ(op->args.size(), 2U);
    os << "(" << PrintExpr_(op->args[0]) << " * " << PrintExpr_(op->args[1])
       << ")";
  } else if (op->op.same_as(tl::fma2())) {
    ICHECK_EQ(op->args.size(), 3U);
    os << "((" << PrintExpr_(op->args[0]) << " * " << PrintExpr_(op->args[1])
       << ") + " << PrintExpr_(op->args[2]) << ")";
  } else if (op->op.same_as(tl::max2()) || op->op.same_as(tl::min2()) ||
             op->op.same_as(tl::max2_nan()) || op->op.same_as(tl::min2_nan())) {
    ICHECK_EQ(op->args.size(), 2U);
    const char *name = op->op.same_as(tl::max2())       ? "tl.max2"
                       : op->op.same_as(tl::min2())     ? "tl.min2"
                       : op->op.same_as(tl::max2_nan()) ? "tl.max2_nan"
                                                        : "tl.min2_nan";
    os << name << "(" << PrintExpr_(op->args[0]) << ", "
       << PrintExpr_(op->args[1]) << ")";
  } else if (op->op.same_as(tl::max_nan()) || op->op.same_as(tl::min_nan())) {
    ICHECK_EQ(op->args.size(), 2U);
    // Scalar fp16/bf16 lower to __hmax_nan/__hmin_nan in the CUDA codegen and
    // every other type to tl::fast_max/fast_min; the helpers do the same.
    os << (op->op.same_as(tl::max_nan()) ? "tl.max_nan(" : "tl.min_nan(")
       << PrintExpr_(op->args[0]) << ", " << PrintExpr_(op->args[1]) << ")";
  } else if (op->op.same_as(tl::abs2())) {
    ICHECK_EQ(op->args.size(), 1U);
    os << "tl.abs2(" << PrintExpr_(op->args[0]) << ")";
  } else if (op->op.same_as(tirx::address_of_op())) {
    const auto *load = op->args[0].as<TensorLoadObj>();
    ICHECK(op->args.size() == 1 && load);
    TensorVar buf = load->source.as_or_throw<TensorVar>();
    os << GetBufferPtr_(buf, LinearizeBufferIndices_(buf, load->indices));
  } else if (op->op.same_as(tirx::handle_add_byte_offset_op())) {
    ICHECK_EQ(op->args.size(), 2U);
    os << "tl.handle_add_byte_offset(" << PrintExpr_(op->args[0]) << ", "
       << PrintExpr_(op->args[1]) << ")";
  } else if (op->op.same_as(tl::atomic_add_elem_op())) {
    // atomic_add_elem_op(dst_ptr, src_value[, memory_order])
    std::string dst_ptr = PrintExpr_(op->args[0]);
    std::string src_value = PrintExpr_(op->args[1]);
    this->PrintIndent();
    this->stream << "tl.AtomicAdd(" << dst_ptr << ", " << src_value << ")\n";
  } else if (op->op.same_as(tl::atomic_add_ret_elem_op())) {
    // atomic_add_ret_elem_op(dst_ptr, src_value[, memory_order]) -> returns
    // prev value
    os << "tl.AtomicAdd(" << PrintExpr_(op->args[0]) << ", "
       << PrintExpr_(op->args[1]) << ")";
  } else if (op->op.same_as(tl::atomic_addx2_elem_op())) {
    // atomic_addx2_elem_op(dst_ptr, src_ptr[, memory_order]) -> may return prev
    // value
    os << "tl.AtomicAddx2(" << PrintExpr_(op->args[0]) << ", "
       << PrintExpr_(op->args[1]) << ")";
  } else if (op->op.same_as(tl::atomic_addx2_ret_elem_op())) {
    // atomic_addx2_ret_elem_op(dst_ptr, src_ptr[, memory_order]) -> returns the
    // previous value of the two lanes
    const std::string dst = PrintExpr_(op->args[0]);
    const std::string src = PrintExpr_(op->args[1]);
    std::string call = "tl.AtomicAddx2Ret(" + dst + ", " + src + ")";
    PrintVecHelperResult_(op->ty.as_or_throw<PrimType>(), call, os);
  } else if (op->op.same_as(tl::atomic_addx4_elem_op())) {
    // atomic_addx4_elem_op(dst_ptr, src_ptr[, memory_order]) -> may return prev
    // value
    os << "tl.AtomicAddx4(" << PrintExpr_(op->args[0]) << ", "
       << PrintExpr_(op->args[1]) << ")";
  } else if (op->op.same_as(tl::atomic_addx4_ret_elem_op())) {
    // atomic_addx4_ret_elem_op(dst_ptr, src_ptr[, memory_order]) -> returns the
    // previous value of the four lanes
    const std::string dst = PrintExpr_(op->args[0]);
    const std::string src = PrintExpr_(op->args[1]);
    std::string call = "tl.AtomicAddx4Ret(" + dst + ", " + src + ")";
    PrintVecHelperResult_(op->ty.as_or_throw<PrimType>(), call, os);
  } else if (op->op.same_as(tl::atomic_load_elem_op())) {
    // atomic_load_elem_op(src_ptr, memory_order) -> returns loaded value
    os << "tl.AtomicLoad(" << PrintExpr_(op->args[0]) << ", "
       << PrintExpr_(op->args[1]) << ")";
  } else if (op->op.same_as(tl::atomic_store_elem_op())) {
    // atomic_store_elem_op(dst_ptr, value, memory_order)
    std::string dst_ptr = PrintExpr_(op->args[0]);
    std::string value = PrintExpr_(op->args[1]);
    std::string memory_order = PrintExpr_(op->args[2]);
    this->PrintIndent();
    this->stream << "tl.AtomicStore(" << dst_ptr << ", " << value << ", "
                 << memory_order << ")\n";
  } else if (op->op.same_as(tl::atomic_or_elem_op())) {
    // atomic_or_elem_op(dst_ptr, src_value[, memory_order])
    std::string dst_ptr = PrintExpr_(op->args[0]);
    std::string src_value = PrintExpr_(op->args[1]);
    this->PrintIndent();
    this->stream << "tl.AtomicOr(" << dst_ptr << ", " << src_value;
    if (op->args.size() > 2) {
      this->stream << ", " << PrintExpr_(op->args[2]);
    }
    this->stream << ")\n";
  } else if (op->op.same_as(tl::atomic_max_elem_op())) {
    // atomic_max_elem_op(dst_ptr, src_value[, memory_order])
    std::string dst_ptr = PrintExpr_(op->args[0]);
    std::string src_value = PrintExpr_(op->args[1]);
    this->PrintIndent();
    this->stream << "tl.AtomicMax(" << dst_ptr << ", " << src_value << ")\n";
  } else if (op->op.same_as(tl::atomic_max_ret_elem_op())) {
    // atomic_max_ret_elem_op(dst_ptr, src_value[, memory_order]) -> returns
    // prev value
    os << "tl.AtomicMaxRet(" << PrintExpr_(op->args[0]) << ", "
       << PrintExpr_(op->args[1]) << ")";
  } else if (op->op.same_as(tl::atomic_min_elem_op())) {
    // atomic_min_elem_op(dst_ptr, src_value[, memory_order])
    std::string dst_ptr = PrintExpr_(op->args[0]);
    std::string src_value = PrintExpr_(op->args[1]);
    this->PrintIndent();
    this->stream << "tl.AtomicMin(" << dst_ptr << ", " << src_value << ")\n";
  } else if (op->op.same_as(tl::atomic_min_ret_elem_op())) {
    // atomic_min_ret_elem_op(dst_ptr, src_value[, memory_order]) -> returns
    // prev value
    os << "tl.AtomicMinRet(" << PrintExpr_(op->args[0]) << ", "
       << PrintExpr_(op->args[1]) << ")";
  } else if (const auto *op_obj = op->op.as<OpObj>();
             op_obj != nullptr &&
             (op_obj->name == "tirx.gpu_fill_fragment" ||
              op_obj->name == "tirx.gpu_load_matrix_sync" ||
              op_obj->name == "tirx.gpu_store_matrix_sync" ||
              op_obj->name == "tirx.gpu_mma_sync" ||
              op_obj->name == "tirx.cuda.bmma_sync")) {
    // These lower to the nvcuda::wmma API, which has no CuTeDSL equivalent.
    LOG(FATAL) << "The CuTeDSL backend does not implement the nvcuda::wmma "
                  "fragment API ("
               << op->op
               << "). Use a wgmma (sm_90) or tcgen05 (sm_100) gemm instead, "
                  "or compile this kernel for the cuda backend.";
  } else {
    CodeGenTileLangPY::Dispatch_(op, os);
  }
}

void CodeGenTileLangCuTeDSL::Dispatch_(const prim::SelectObj *op,
                                       std::ostream &os) { // NOLINT(*)
  // Emit Python ternary: (true_val if cond else false_val).
  // This yields ArithValue which is fine in expression contexts (range(),
  // etc.). When used as a TensorStore value that requires TensorSSA, the store
  // handler will wrap it with tl.where() at statement level.
  std::string cond = PrintExpr_(op->condition);
  std::string t = PrintExpr_(op->true_value);
  std::string f = PrintExpr_(op->false_value);
  PrimType result_dtype = op->ty.as_or_throw<PrimType>();
  auto cast_branch = [&](std::string value, const PrimType &branch_dtype) {
    if (IsUInt(result_dtype) && result_dtype.bits() == 8 &&
        result_dtype.IsScalar()) {
      std::ostringstream casted;
      PrintType(result_dtype, casted);
      casted << "(" << value << ")";
      return casted.str();
    }
    if (!branch_dtype.IsScalar() || !result_dtype.IsScalar()) {
      return value;
    }
    const bool integer_like = (IsInt(branch_dtype) || IsUInt(branch_dtype)) &&
                              (IsInt(result_dtype) || IsUInt(result_dtype));
    const bool float_like = IsFloat(branch_dtype) && IsFloat(result_dtype);
    // A dynamic `if`/ternary joins its branches by type, and CuTeDSL infers the
    // type of a bare buffer subscript or literal less precisely than TIR (a
    // `uint32` load mixed with an unsigned literal joins as `Int32` vs
    // `Uint32`). Spell out the result type on every scalar branch so both
    // sides are unambiguous.
    if (!integer_like && !float_like) {
      return value;
    }
    if (value.rfind("cutlass.", 0) == 0) {
      return value;
    }
    std::ostringstream casted;
    PrintType(result_dtype, casted);
    casted << "(" << value << ")";
    return casted.str();
  };
  t = cast_branch(t, op->true_value.ty());
  f = cast_branch(f, op->false_value.ty());
  os << "(" << t << " if " << cond << " else " << f << ")";
}

void CodeGenTileLangCuTeDSL::Dispatch_(const prim::LetObj *op,
                                       std::ostream &os) { // NOLINT(*)
  std::string value = PrintExpr_(op->value);
  ICHECK(!var_idmap_.count(op->var.get()));
  const bool is_zero_like = IsZeroTensorLike(op->value, &zero_like_vars_);
  PrintIndent();
  stream << AllocVarID(op->var.get()) << " = " << value << "\n";
  if (is_zero_like) {
    zero_like_vars_.insert(op->var.get());
  }
  os << PrintExpr_(op->body);
  if (is_zero_like) {
    zero_like_vars_.erase(op->var.get());
  }
  bool removed = var_idmap_.erase(op->var.get());
  ICHECK(removed);
}

void CodeGenTileLangCuTeDSL::Dispatch_(const prim::RampObj *op,
                                       std::ostream &os) { // NOLINT(*)
  // A ramp is a vector value. The Python codegen prints it as a tuple literal,
  // but CuTeDSL vector values are tensors: a tuple is rejected by tensor
  // operators (e.g. `TensorSSA >> tuple`). Materialize the lanes into a
  // register tensor instead.
  PrimType op_ty = op->ty.as_or_throw<PrimType>();
  const int lanes = op_ty.lanes();
  std::string base = PrintExpr_(op->base);
  if (ContainsBufferLoad(op->base)) {
    // The base is repeated once per lane; bind it once instead of reloading.
    base = SSAGetID(base, op->base->ty);
  }
  std::ostringstream stride;
  PrintType(tl::ElementOf(op_ty), stride);
  stride << "(" << PrintExpr_(op->stride) << ")";
  std::string sret = name_supply_->FreshName("_ramp");
  PrintIndent();
  stream << sret << " = tl.make_rmem_tensor((" << lanes << ",), ";
  PrintType(tl::ElementOf(op_ty), stream);
  stream << ")\n";
  for (int i = 0; i < lanes; ++i) {
    std::ostringstream value;
    PrintType(tl::ElementOf(op_ty), value);
    value << "((" << base << ") + " << stride.str() << " * " << i << ")";
    PrintVecElemStore_(sret, op_ty, i, value.str());
  }
  os << sret << ".load()";
}

void CodeGenTileLangCuTeDSL::Dispatch_(const prim::ShuffleObj *op,
                                       std::ostream &os) { // NOLINT(*)
  PrimType op_ty = op->ty.as_or_throw<PrimType>();
  std::vector<std::string> concat_vec;

  for (const PrimExpr &vec : op->vectors) {
    std::string vec_value = PrintExpr_(vec);
    if (vec.ty().IsScalar()) {
      concat_vec.push_back(vec_value);
    } else {
      std::string vec_id = SSAGetID(vec_value, vec->ty);
      for (int i = 0; i < vec.ty().lanes(); ++i) {
        std::ostringstream elem;
        PrintVecElemLoad_(vec_id, vec.ty(), i, elem);
        concat_vec.push_back(elem.str());
      }
    }
  }

  if (op->indices.size() == 1U) {
    const auto *idx_imm = op->indices[0].as<IntImmObj>();
    ICHECK(idx_imm != nullptr)
        << "ShuffleObj indices must be constants at codegen time, got "
        << op->indices[0];
    int64_t idx = tl::IntImmVal(idx_imm);
    ICHECK_GE(idx, 0);
    ICHECK_LT(idx, static_cast<int64_t>(concat_vec.size()));
    os << concat_vec[idx];
    return;
  }

  std::string sret = name_supply_->FreshName("_shuffle");
  PrintIndent();
  stream << sret << " = tl.make_rmem_tensor((" << op->indices.size() << ",), ";
  PrintType(tl::ElementOf(op_ty), stream);
  stream << ")\n";

  for (size_t i = 0; i < op->indices.size(); ++i) {
    const auto *idx_imm = op->indices[i].as<IntImmObj>();
    ICHECK(idx_imm != nullptr)
        << "ShuffleObj indices must be constants at codegen time, got "
        << op->indices[i];
    int64_t idx = tl::IntImmVal(idx_imm);
    ICHECK_GE(idx, 0);
    ICHECK_LT(idx, static_cast<int64_t>(concat_vec.size()));
    PrintVecElemStore_(sret, op_ty, static_cast<int>(i), concat_vec[idx]);
  }
  os << sret << ".load()";
}

void CodeGenTileLangCuTeDSL::Dispatch_(const TensorLoadObj *op,
                                       std::ostream &os) { // NOLINT(*)
  ICHECK_GE(op->indices.size(), 1U)
      << "Buffer load must have at least one index.";

  PrimType value_dtype = op->ty.as_or_throw<PrimType>();
  TensorVar buffer = op->source.as_or_throw<TensorVar>();
  PrimExpr index = LinearizeBufferIndices_(buffer, op->indices);
  const VarObj *buffer_var = buffer.get();
  PrimType element_dtype = buffer.dtype();
  const bool is_fp4_unpacked = IsFloat4E2M1UnpackedVar_(buffer_var);

  const int value_lanes = value_dtype.lanes();

  // CuTeDSL requires narrow precision vector loads to be 32-bit aligned.
  // For unaligned widths (e.g. float8x2), load an aligned-width vector
  // and extract the needed elements via scalar copy.
  bool is_narrow_unaligned = value_dtype.bits() < 32 && value_lanes > 1 &&
                             (value_dtype.bits() * value_lanes) % 32 != 0;

  if (is_narrow_unaligned) {
    int aligned_lanes = 32 / value_dtype.bits();
    std::string vid = GetVarID(buffer_var);
    std::string scope =
        GetCuTeTensorScopeName(buffer_var, alloc_storage_scope_);

    // Compute scalar base offset
    PrimExpr scalar_base = IntImm::Int32(0);
    if (value_lanes == element_dtype.lanes()) {
      scalar_base = index * value_lanes;
    } else {
      // Contiguous vectorized load: extract base from ramp index
      tvm::PVar<PrimExpr> ramp_base;
      ICHECK(tvm::ramp(ramp_base, 1, value_lanes / element_dtype.lanes())
                 .Match(index))
          << "Non-contiguous narrow-precision load not supported";
      scalar_base = ramp_base.Eval() * element_dtype.lanes();
    }

    // Load aligned vector into an rmem tensor (not a raw MLIR vector).
    // This ensures downstream element access uses rmem tensor indexing
    // (which CuTeDSL handles correctly for FP8) instead of MLIR
    // extractelement (which fails due to unrealized_conversion_cast).
    std::string aligned_rmem = name_supply_->FreshName("_aload");

    if (value_dtype.bits() < 8) {
      const int packed_bits = value_lanes * value_dtype.bits();
      ICHECK_EQ(packed_bits % 8, 0)
          << "Sub-byte vector loads must cover whole bytes";
      const int packed_bytes = packed_bits / 8;
      const int aligned_bytes = aligned_lanes * value_dtype.bits() / 8;
      const int byte_lanes = 8 / value_dtype.bits();

      std::string base_ptr =
          raw_pointer_vars_.count(buffer_var) ? vid : (vid + ".iterator");
      std::string ptr_str;
      if (scope == "local" || scope == "shared" || scope == "shared.dyn") {
        ptr_str = base_ptr;
      } else {
        bool is_handle_match = HandleTypeMatch_(buffer_var, element_dtype);
        if (is_handle_match) {
          ptr_str = base_ptr;
        } else {
          std::ostringstream ptr_os;
          ptr_os << "tl.recast_ptr(" << base_ptr << ", dtype=";
          PrintType(tl::ElementOf(value_dtype), ptr_os);
          ptr_os << ")";
          ptr_str = ptr_os.str();
        }
      }

      std::string dst_bytes = name_supply_->FreshName("_pload_dst");
      std::string src_view = name_supply_->FreshName("_pload_view");
      std::string src_bytes = name_supply_->FreshName("_pload_src");
      PrintIndent();
      stream << aligned_rmem << " = tl.make_rmem_tensor((" << aligned_lanes
             << ",), ";
      PrintType(tl::ElementOf(value_dtype), stream);
      stream << ")\n";
      PrintIndent();
      stream << dst_bytes << " = cute.recast_tensor(" << aligned_rmem
             << ", cutlass.Uint8)\n";
      for (int i = 0; i < aligned_bytes; ++i) {
        PrintIndent();
        stream << dst_bytes << "[" << i << "] = cutlass.Uint8(0)\n";
      }
      PrintIndent();
      stream << src_view << " = tl.make_tensor_at_offset(" << ptr_str << ", "
             << PrintExpr_(scalar_base) << ", (" << value_lanes
             << ",), div_by=" << byte_lanes << ")\n";
      PrintIndent();
      stream << src_bytes << " = cute.recast_tensor(" << src_view
             << ", cutlass.Uint8)\n";
      for (int i = 0; i < packed_bytes; ++i) {
        PrintIndent();
        stream << dst_bytes << "[" << i << "] = " << src_bytes << "[" << i
               << "]\n";
      }

      os << aligned_rmem;
      return;
    }

    std::string base_ptr =
        raw_pointer_vars_.count(buffer_var) ? vid : (vid + ".iterator");
    if (scope == "local" || scope == "shared" || scope == "shared.dyn") {
      // For rmem/smem: load aligned_lanes elements without cute.assume.
      // cute.assume(offset, divby=N) silently truncates offsets that
      // are not exact multiples of N; for rmem there is no hardware
      // alignment constraint, so we skip assume (use default div_by=1).
      // Shape uses aligned_lanes so .load()/.store() satisfy CuTeDSL's
      // 32-bit alignment requirement for narrow types (FP8 etc.).
      PrintIndent();
      stream << aligned_rmem << " = tl.make_rmem_tensor((" << aligned_lanes
             << ",), "
             << DTypeToString(tl::ElementOf(value_dtype), is_fp4_unpacked)
             << ")\n";
      PrintIndent();
      stream << aligned_rmem << ".store(tl.make_tensor_at_offset(" << base_ptr
             << ", " << PrintExpr_(scalar_base) << ", (" << aligned_lanes
             << ",)"
             << UnsignedViewDType(tl::ElementOf(value_dtype), is_fp4_unpacked)
             << ").load())\n";
    } else {
      // For shared/global memory: load exactly value_lanes elements with
      // no alignment assumption (div_by=1).  This avoids:
      //  - MisalignedAddress from div_by=aligned_lanes on non-aligned offsets
      //  - OOB from loading aligned_lanes elements near the buffer boundary
      bool is_handle_match = HandleTypeMatch_(buffer_var, element_dtype);
      std::string ptr_str;
      if (is_handle_match) {
        ptr_str = base_ptr;
      } else {
        ptr_str = "tl.recast_ptr(" + base_ptr + ", dtype=" +
                  DTypeToString(tl::ElementOf(value_dtype), is_fp4_unpacked) +
                  ")";
      }
      PrintIndent();
      stream << aligned_rmem << " = tl.make_rmem_tensor((" << value_lanes
             << ",), "
             << DTypeToString(tl::ElementOf(value_dtype), is_fp4_unpacked)
             << ")\n";
      PrintIndent();
      stream << aligned_rmem << ".store(tl.make_tensor_at_offset(" << ptr_str
             << ", " << PrintExpr_(scalar_base) << ", (" << value_lanes << ",)"
             << UnsignedViewDType(tl::ElementOf(value_dtype), is_fp4_unpacked)
             << ").load())\n";
    }

    // Return the rmem tensor (not .load()) so downstream code uses
    // rmem element access instead of MLIR vector extractelement.
    os << aligned_rmem;
  } else if (value_lanes == element_dtype.lanes()) {
    std::string ref = GetBufferRef_(value_dtype, buffer_var, index);
    // Check if this is a barrier buffer - barrier pointers don't need .load()
    std::string scope =
        GetCuTeTensorScopeName(buffer_var, alloc_storage_scope_);
    if (ref.back() == ')' && scope != "shared.barrier" &&
        scope != "shared.cluster_barrier") {
      ref += ".load()";
    }
    os << ref;
  } else {
    ICHECK_GE(value_lanes, element_dtype.lanes())
        << "Unsupported load/store: value lanes < buffer element lanes";
    bool is_contiguous = false;
    tvm::PVar<PrimExpr> base;
    if (tvm::ramp(base, 1, value_lanes / element_dtype.lanes()).Match(index)) {
      is_contiguous = true;
    }

    if (is_contiguous) {
      std::string ref = GetBufferRef_(value_dtype, buffer_var, base.Eval());
      if (ref.back() == ')') {
        ref += ".load()";
      }
      os << ref;
    } else {
      ICHECK(element_dtype.IsScalar())
          << "buffer element type for non-contiguous load must be scalar "
             "currently";

      std::string sret = name_supply_->FreshName("_");
      PrintIndent();
      stream << sret << " = tl.make_rmem_tensor((" << value_lanes << ",), "
             << DTypeToString(element_dtype, is_fp4_unpacked) << ")\n";

      const auto *ramp = index.as<prim::RampObj>();
      ICHECK(ramp)
          << "Expected Ramp index for vectorized non-contiguous access";
      sym::Analyzer analyzer;
      for (int i = 0; i < value_lanes; ++i) {
        PrimExpr idx_expr = analyzer->Simplify(ramp->base + ramp->stride * i);

        PrintIndent();
        stream << sret << "[" << i
               << "] = " << GetBufferRef_(element_dtype, buffer_var, idx_expr)
               << "\n";
      }
      os << sret << ".load()";
    }
  }
}

void CodeGenTileLangCuTeDSL::Dispatch_(const TensorStoreObj *op) {
  ICHECK_GE(op->indices.size(), 1U)
      << "Buffer store must have at least one index.";

  PrimType value_dtype = op->value.ty();
  TensorVar buffer = op->dest.as_or_throw<TensorVar>();
  PrimType element_dtype = buffer.dtype();
  PrimExpr index_expr = LinearizeBufferIndices_(buffer, op->indices);
  const VarObj *buffer_var = buffer.get();
  const bool is_fp4_unpacked = IsFloat4E2M1UnpackedVar_(buffer_var);

  // Pre-compute Select/if_then_else as tl.where() at statement level.
  // Python ternary (ArithValue) is rejected by CuTeDSL .store(); tl.where()
  // produces TensorSSA which works in all store paths (.store(), vec store,
  // etc.). Also handles Cast(Select/if_then_else) — the cast is applied via
  // .to() on the tl.where result.
  bool value_is_conditional = false;
  PrimExpr cond_expr = IntImm::Int32(0);
  PrimExpr true_expr = IntImm::Int32(0);
  PrimExpr false_expr = IntImm::Int32(0);
  ffi::Optional<PrimType> cast_to_dtype;
  // Helper to detect Select/if_then_else in a PrimExpr.
  auto detect_conditional = [&](const PrimExpr &expr) {
    if (auto sel = expr.as<prim::SelectObj>()) {
      value_is_conditional = true;
      cond_expr = sel->condition;
      true_expr = sel->true_value;
      false_expr = sel->false_value;
    } else if (auto call = expr.as<CallObj>();
               call && call->op.same_as(prim::if_then_else_op())) {
      value_is_conditional = true;
      cond_expr = call->args[0].as_or_throw<PrimExpr>();
      true_expr = call->args[1].as_or_throw<PrimExpr>();
      false_expr = call->args[2].as_or_throw<PrimExpr>();
    }
  };
  detect_conditional(op->value);
  if (!value_is_conditional) {
    // Check for Cast(Select/if_then_else) or tl.cast(Select/if_then_else)
    if (auto cast_node = op->value.as<prim::CastObj>()) {
      detect_conditional(cast_node->value);
      if (value_is_conditional) {
        cast_to_dtype = cast_node->ty.as_or_throw<PrimType>();
      }
    } else if (auto cast_call = op->value.as<CallObj>();
               cast_call && cast_call->op.same_as(tl::tl_cast_op()) &&
               !cast_call->args.empty()) {
      if (auto arg = cast_call->args[0].as<PrimExpr>()) {
        detect_conditional(arg.value());
        if (value_is_conditional) {
          cast_to_dtype = cast_call->ty.as_or_throw<PrimType>();
        }
      }
    }
  }

  std::string value_str;
  if (value_is_conditional) {
    int lanes = value_dtype.lanes();
    if (lanes == 0)
      lanes = 1;
    PrimType conditional_dtype =
        cast_to_dtype.has_value() ? cast_to_dtype.value() : value_dtype;
    int conditional_lanes = conditional_dtype.lanes();
    if (conditional_lanes == 0)
      conditional_lanes = 1;
    const bool true_is_zero_ast = IsZeroTensorLike(true_expr, &zero_like_vars_);
    const bool false_is_zero_ast =
        IsZeroTensorLike(false_expr, &zero_like_vars_);
    const bool true_has_buffer_load = ContainsBufferLoad(true_expr);
    const bool false_has_buffer_load = ContainsBufferLoad(false_expr);
    const bool is_subbyte_vector_conditional =
        tl::ElementOf(conditional_dtype).bits() < 8 &&
        conditional_dtype.lanes() > 1;
    if ((true_is_zero_ast && false_has_buffer_load) ||
        (false_is_zero_ast && true_has_buffer_load)) {
      const bool data_is_true_branch = false_is_zero_ast;
      PrimExpr data_expr = data_is_true_branch ? true_expr : false_expr;
      PrimType elem_dtype = tl::ElementOf(conditional_dtype);

      std::string result_tensor = name_supply_->FreshName("_if_tensor");
      PrintIndent();
      stream << result_tensor << " = tl.make_rmem_tensor((" << conditional_lanes
             << ",), " << DTypeToString(elem_dtype) << ")\n";

      if (elem_dtype.bits() < 8 && conditional_lanes > 1) {
        const int packed_bits = conditional_lanes * elem_dtype.bits();
        ICHECK_EQ(packed_bits % 8, 0)
            << "Sub-byte conditional vectors must cover whole bytes";
        const int packed_bytes = packed_bits / 8;
        std::string result_bytes = name_supply_->FreshName("_if_dst");
        PrintIndent();
        stream << result_bytes << " = cute.recast_tensor(" << result_tensor
               << ", cutlass.Uint8)\n";
        for (int i = 0; i < packed_bytes; ++i) {
          PrintIndent();
          stream << result_bytes << "[" << i << "] = cutlass.Uint8(0)\n";
        }
      } else {
        for (int i = 0; i < conditional_lanes; ++i) {
          PrintIndent();
          stream << result_tensor << "[" << i << "] = ";
          if (IsBool(elem_dtype)) {
            stream << "False\n";
          } else {
            stream << DTypeToString(elem_dtype) << "(0)\n";
          }
        }
      }

      std::string cond = PrintExpr_(cond_expr);
      PrintIndent();
      if (data_is_true_branch) {
        stream << "if " << cond << ":\n";
      } else {
        stream << "if not (" << cond << "):\n";
      }
      int scope = BeginScope();
      PrimType data_dtype = data_expr.ty();
      std::string data;
      if (cast_to_dtype.has_value() && data_dtype != conditional_dtype) {
        if (conditional_dtype.IsScalar()) {
          data = PrintExpr_(prim::Cast(conditional_dtype, data_expr));
        } else {
          data = PrintExpr_(data_expr);
          data = "tl.as_tensor_ssa(" + data + ").to(" +
                 DTypeToString(elem_dtype) + ")";
        }
      } else {
        data = PrintExpr_(data_expr);
      }

      if (elem_dtype.bits() < 8 && conditional_lanes > 1) {
        const int packed_bits = conditional_lanes * elem_dtype.bits();
        ICHECK_EQ(packed_bits % 8, 0)
            << "Sub-byte conditional vectors must cover whole bytes";
        const int packed_bytes = packed_bits / 8;
        std::string data_tensor = name_supply_->FreshName("_if_src_tensor");
        PrintIndent();
        stream << data_tensor << " = tl.as_rmem_tensor(" << data << ", ("
               << conditional_lanes << ",), " << DTypeToString(elem_dtype)
               << ")\n";

        std::string src_bytes = name_supply_->FreshName("_if_src");
        std::string dst_bytes = name_supply_->FreshName("_if_dst");
        PrintIndent();
        stream << src_bytes << " = cute.recast_tensor(" << data_tensor
               << ", cutlass.Uint8)\n";
        PrintIndent();
        stream << dst_bytes << " = cute.recast_tensor(" << result_tensor
               << ", cutlass.Uint8)\n";
        for (int i = 0; i < packed_bytes; ++i) {
          PrintIndent();
          stream << dst_bytes << "[" << i << "] = " << src_bytes << "[" << i
                 << "]\n";
        }
      } else if (conditional_lanes == 1) {
        PrintIndent();
        stream << result_tensor << "[0] = " << data << "\n";
      } else {
        PrintIndent();
        stream << result_tensor << ".store(tl.as_tensor_ssa(" << data << "))\n";
      }
      EndScope(scope);

      value_str = result_tensor;
    } else if (is_subbyte_vector_conditional) {
      std::string cond = PrintExpr_(cond_expr);
      std::string true_data = PrintExpr_(true_expr);
      std::string false_data = PrintExpr_(false_expr);
      auto is_zero_tensor_string = [](const std::string &s) {
        return s.find("tl.make_filled_tensor") != std::string::npos &&
               s.find(", 0, dtype=") != std::string::npos;
      };
      const bool true_is_zero =
          true_is_zero_ast || is_zero_tensor_string(true_data);
      const bool false_is_zero =
          false_is_zero_ast || is_zero_tensor_string(false_data);
      ICHECK(true_is_zero || false_is_zero)
          << "Sub-byte conditional vectors currently require one zero branch";
      std::string data = true_is_zero ? false_data : true_data;
      const PrimType elem_dtype = tl::ElementOf(conditional_dtype);
      const int packed_bits = conditional_dtype.lanes() * elem_dtype.bits();
      ICHECK_EQ(packed_bits % 8, 0)
          << "Sub-byte conditional vectors must cover whole bytes";
      const int packed_bytes = packed_bits / 8;

      std::string result_tensor = name_supply_->FreshName("_where_tensor");
      std::string data_tensor = name_supply_->FreshName("_where_data");
      std::string data_bytes = name_supply_->FreshName("_where_src");
      std::string result_bytes = name_supply_->FreshName("_where_dst");
      PrintIndent();
      stream << result_tensor << " = tl.make_rmem_tensor(("
             << conditional_dtype.lanes() << ",), " << DTypeToString(elem_dtype)
             << ")\n";
      PrintIndent();
      stream << data_tensor << " = tl.as_rmem_tensor(" << data << ", ("
             << conditional_dtype.lanes() << ",), " << DTypeToString(elem_dtype)
             << ")\n";
      PrintIndent();
      stream << data_bytes << " = cute.recast_tensor(" << data_tensor
             << ", cutlass.Uint8)\n";
      PrintIndent();
      stream << result_bytes << " = cute.recast_tensor(" << result_tensor
             << ", cutlass.Uint8)\n";
      for (int i = 0; i < packed_bytes; ++i) {
        PrintIndent();
        stream << result_bytes << "[" << i << "] = ";
        if (true_is_zero) {
          stream << "(cutlass.Uint8(0) if " << cond << " else " << data_bytes
                 << "[" << i << "])\n";
        } else {
          stream << "(" << data_bytes << "[" << i << "] if " << cond
                 << " else cutlass.Uint8(0))\n";
        }
      }
      value_str = result_tensor;
    } else {
      // Helper: wrap a sub-expression as TensorSSA via make_rmem_tensor.
      auto as_tsa = [this](const PrimExpr &e, int n,
                           const PrimType &elem_dt) -> std::string {
        std::string s = PrintExpr_(e);
        if (n == 0)
          n = 1;
        if (EndsWithLoad(s))
          return s;
        std::string var = name_supply_->FreshName("_tsa");
        PrintIndent();
        if (IsBool(elem_dt)) {
          stream << var << " = tl.make_rmem_tensor((" << n
                 << ",), cutlass.Boolean)\n";
        } else {
          stream << var << " = tl.make_rmem_tensor((" << n << ",), "
                 << DTypeToString(elem_dt) << ")\n";
        }
        if (elem_dt.bits() < 8 && n > 1) {
          const int packed_bits = n * elem_dt.bits();
          ICHECK_EQ(packed_bits % 8, 0)
              << "Sub-byte conditional vectors must cover whole bytes";
          const int packed_bytes = packed_bits / 8;
          std::string src_bytes = name_supply_->FreshName("_where_src");
          std::string dst_bytes = name_supply_->FreshName("_where_dst");
          PrintIndent();
          stream << src_bytes << " = cute.recast_tensor(" << s
                 << ", cutlass.Uint8)\n";
          PrintIndent();
          stream << dst_bytes << " = cute.recast_tensor(" << var
                 << ", cutlass.Uint8)\n";
          for (int i = 0; i < packed_bytes; ++i) {
            PrintIndent();
            stream << dst_bytes << "[" << i << "] = " << src_bytes << "[" << i
                   << "]\n";
          }
        } else {
          for (int i = 0; i < n; ++i) {
            PrintIndent();
            if (n == 1) {
              stream << var << "[0] = " << s << "\n";
            } else {
              stream << var << "[" << i << "] = " << s << "[" << i << "]\n";
            }
          }
        }
        return var + ".load()";
      };
      PrimType true_ty = tl::ElementOf(true_expr.ty());
      PrimType false_ty = tl::ElementOf(false_expr.ty());
      std::string cond_tsa = as_tsa(cond_expr, 1, PrimType::Bool());
      std::string then_tsa = as_tsa(true_expr, lanes, true_ty);
      std::string else_tsa = as_tsa(false_expr, lanes, false_ty);
      if (true_ty != false_ty) {
        PrimType common =
            (true_ty.bits() >= false_ty.bits()) ? true_ty : false_ty;
        if (common.bits() < 32 && IsFloat(true_ty) && IsFloat(false_ty)) {
          common = PrimType::Float(32);
        }
        std::string common_str = DTypeToString(common);
        then_tsa += ".to(" + common_str + ")";
        else_tsa += ".to(" + common_str + ")";
      }
      std::string result = name_supply_->FreshName("_where");
      PrintIndent();
      stream << result << " = tl.where(" << cond_tsa << ", " << then_tsa << ", "
             << else_tsa << ")\n";
      // If the conditional was wrapped in a Cast, apply .to() on the result.
      // tl.where() returns TensorSSA, and .to() on TensorSSA returns TensorSSA.
      if (cast_to_dtype.has_value()) {
        std::string cast_result = name_supply_->FreshName("_wcast");
        PrintIndent();
        stream << cast_result << " = " << result << ".to("
               << DTypeToString(tl::ElementOf(cast_to_dtype.value())) << ")\n";
        value_str = cast_result;
      } else {
        value_str = result;
      }
      if (tl::ElementOf(conditional_dtype).bits() < 8 &&
          conditional_dtype.lanes() > 1) {
        std::string tensor_result = name_supply_->FreshName("_where_tensor");
        PrintIndent();
        stream << tensor_result << " = tl.make_rmem_tensor(("
               << conditional_dtype.lanes() << ",), "
               << DTypeToString(tl::ElementOf(conditional_dtype)) << ")\n";
        PrintIndent();
        stream << tensor_result << ".store(" << value_str << ")\n";
        value_str = tensor_result;
      }
    }
  } else {
    value_str = PrintExpr_(op->value);
  }

  // CuTeDSL does not support implicit narrowing assignments (e.g. storing
  // Int32 to an Int16 tensor).  When the value's scalar width exceeds the
  // buffer element width, wrap with an explicit cast so that CuTeDSL's
  // Integer constructor emits arith.trunci (or the appropriate float
  // truncation).  This mirrors C/CUDA's implicit narrowing conversions.
  PrimType value_elem = tl::ElementOf(value_dtype);
  PrimType buf_elem = tl::ElementOf(element_dtype);
  if (value_elem.bits() > buf_elem.bits() && value_elem.lanes() == 1 &&
      buf_elem.lanes() == 1 &&
      (IsInt(value_elem) || IsUInt(value_elem)) ==
          (IsInt(buf_elem) || IsUInt(buf_elem))) {
    value_str = CastFromTo_(value_str, value_elem, buf_elem);
    value_dtype = buf_elem.WithLanes(value_dtype.lanes());
  }

  int value_lanes = value_dtype.lanes();

  // CuTeDSL requires narrow precision (e.g. FP8) vector stores to be 32-bit
  // aligned. For unaligned widths (e.g. float8x2), pad to aligned width via
  // scalar element copy, then store as aligned vector.
  bool is_narrow_unaligned = value_dtype.bits() < 32 && value_lanes > 1 &&
                             (value_dtype.bits() * value_lanes) % 32 != 0;

  if (is_narrow_unaligned) {
    // value_str may be an rmem tensor name (from Cast/TensorLoad narrow path)
    // or a .load() expression. SSAGetID will alias it if already a name.
    value_str = SSAGetID(value_str, value_dtype);

    // Determine store target scope
    std::string vid = GetVarID(buffer_var);
    std::string scope =
        GetCuTeTensorScopeName(buffer_var, alloc_storage_scope_);

    if (scope == "local") {
      // For local rmem: use element-by-element assignment when the scalar
      // element can be dereferenced.  Sub-byte types such as FP4 cannot be
      // scalar-dereferenced by CuTeDSL, so move their packed byte storage
      // through a Uint8 recast instead.
      PrimExpr scalar_base = IntImm::Int32(0);
      if (value_lanes == element_dtype.lanes()) {
        scalar_base = index_expr * value_lanes;
      } else {
        tvm::PVar<PrimExpr> ramp_base;
        ICHECK(tvm::ramp(ramp_base, 1, value_lanes / element_dtype.lanes())
                   .Match(index_expr))
            << "Non-contiguous narrow-precision store not supported";
        scalar_base = ramp_base.Eval() * element_dtype.lanes();
      }
      if (value_dtype.bits() < 8) {
        const int packed_bits = value_lanes * value_dtype.bits();
        ICHECK_EQ(packed_bits % 8, 0)
            << "Sub-byte local vector stores must cover whole bytes";
        const int packed_bytes = packed_bits / 8;
        const int byte_lanes = 8 / value_dtype.bits();
        std::string src_bytes = name_supply_->FreshName("_pstore_src");
        std::string dst_view = name_supply_->FreshName("_pstore_view");
        std::string dst_bytes = name_supply_->FreshName("_pstore_dst");
        PrintIndent();
        stream << src_bytes << " = cute.recast_tensor(" << value_str
               << ", cutlass.Uint8)\n";
        std::string base_ptr =
            raw_pointer_vars_.count(buffer_var) ? vid : (vid + ".iterator");
        PrintIndent();
        stream << dst_view << " = tl.make_tensor_at_offset(" << base_ptr << ", "
               << PrintExpr_(scalar_base) << ", (" << value_lanes
               << ",), div_by=" << byte_lanes << ")\n";
        PrintIndent();
        stream << dst_bytes << " = cute.recast_tensor(" << dst_view
               << ", cutlass.Uint8)\n";
        for (int i = 0; i < packed_bytes; ++i) {
          PrintIndent();
          stream << dst_bytes << "[" << i << "] = " << src_bytes << "[" << i
                 << "]\n";
        }
      } else {
        for (int i = 0; i < value_lanes; ++i) {
          PrintIndent();
          stream << vid << "[" << PrintExpr_(scalar_base) << " + " << i
                 << "] = " << value_str << "[" << i << "]\n";
        }
      }
    } else {
      // For global/shared: use scalar element stores (works at any alignment).
      // CuTeDSL supports scalar FP8 stores via rmem_tensor -> global_tensor[i].
      PrimExpr scalar_base = IntImm::Int32(0);
      if (value_lanes == element_dtype.lanes()) {
        scalar_base = index_expr * value_lanes;
      } else {
        tvm::PVar<PrimExpr> ramp_base;
        ICHECK(tvm::ramp(ramp_base, 1, value_lanes / element_dtype.lanes())
                   .Match(index_expr))
            << "Non-contiguous narrow-precision store not supported";
        scalar_base = ramp_base.Eval() * element_dtype.lanes();
      }

      std::string base_ptr =
          raw_pointer_vars_.count(buffer_var) ? vid : (vid + ".iterator");
      bool is_handle_match = HandleTypeMatch_(buffer_var, element_dtype);
      std::string ptr_str;
      if (is_handle_match) {
        ptr_str = base_ptr;
      } else {
        ptr_str = "tl.recast_ptr(" + base_ptr + ", dtype=" +
                  DTypeToString(tl::ElementOf(value_dtype), is_fp4_unpacked) +
                  ")";
      }

      // Create a tensor view and store each element individually.  For
      // sub-byte types, use a packed Uint8 view because CuTeDSL rejects scalar
      // dereference of FP4/FP6 storage.
      std::string view_var = name_supply_->FreshName("_sview");
      PrintIndent();
      if (value_dtype.bits() < 8) {
        stream << view_var << " = tl.make_tensor_at_offset(" << ptr_str << ", "
               << PrintExpr_(scalar_base) << ", (" << value_lanes
               << ",), div_by=" << (8 / value_dtype.bits()) << ")\n";
      } else {
        stream << view_var << " = tl.make_tensor(" << ptr_str << " + "
               << PrintExpr_(scalar_base) << ", (" << value_lanes << ",))\n";
      }
      if (value_dtype.bits() < 8) {
        const int packed_bits = value_lanes * value_dtype.bits();
        ICHECK_EQ(packed_bits % 8, 0)
            << "Sub-byte vector stores must cover whole bytes";
        const int packed_bytes = packed_bits / 8;
        std::string src_bytes = name_supply_->FreshName("_pstore_src");
        std::string dst_bytes = name_supply_->FreshName("_pstore_dst");
        PrintIndent();
        stream << src_bytes << " = cute.recast_tensor(" << value_str
               << ", cutlass.Uint8)\n";
        PrintIndent();
        stream << dst_bytes << " = cute.recast_tensor(" << view_var
               << ", cutlass.Uint8)\n";
        for (int i = 0; i < packed_bytes; ++i) {
          PrintIndent();
          stream << dst_bytes << "[" << i << "] = " << src_bytes << "[" << i
                 << "]\n";
        }
      } else {
        for (int i = 0; i < value_lanes; ++i) {
          PrintIndent();
          stream << view_var << "[" << i << "] = " << value_str << "[" << i
                 << "]\n";
        }
      }
    }
  } else if (value_lanes == element_dtype.lanes()) {
    std::string ref = GetBufferRef_(value_dtype, buffer_var, index_expr);

    if (ref.back() != ')') {
      PrintIndent();
      // Direct element assignment (e.g. vid[i] = value).
      // For conditionals (pre-computed as tl.where), extract scalar via [0].
      if (value_is_conditional && value_lanes == 1) {
        stream << ref << " = " << value_str << "[0]\n";
      } else {
        stream << ref << " = " << RemoveOutermostParentheses(value_str) << "\n";
      }
    } else {
      // CuTeDSL Tensor.store() expects TensorSSA; scalar expressions yield
      // ArithValue. Conditionals are already converted to tl.where()
      // (TensorSSA) at the top. For other scalar expressions, wrap in
      // make_filled_tensor.
      std::string store_rhs = value_str;
      if (!value_is_conditional && value_lanes > 1 &&
          !op->value.as<TensorLoadObj>() && !EndsWithLoad(store_rhs)) {
        std::string store_tensor = name_supply_->FreshName("_store_tensor");
        PrintIndent();
        stream << store_tensor << " = tl.make_rmem_tensor((" << value_lanes
               << ",), " << DTypeToString(tl::ElementOf(value_dtype)) << ")\n";
        for (int i = 0; i < value_lanes; ++i) {
          PrintIndent();
          stream << store_tensor << "[" << i << "] = ";
          PrintVecElemLoad_(store_rhs, value_dtype, i, stream);
          stream << "\n";
        }
        store_rhs = store_tensor + ".load()";
      } else if (!value_is_conditional && value_lanes == 1 &&
                 !op->value.as<TensorLoadObj>()) {
        if (!EndsWithLoad(store_rhs)) {
          store_rhs = "tl.make_filled_tensor((1,), " + store_rhs + ").load()";
        }
      }
      PrintIndent();
      stream << ref << ".store(" << RemoveOutermostParentheses(store_rhs)
             << ")\n";
    }
  } else {
    bool is_contiguous = false;
    tvm::PVar<PrimExpr> base;
    if (tvm::ramp(base, 1, value_lanes / element_dtype.lanes())
            .Match(index_expr)) {
      is_contiguous = true;
    }

    if (is_contiguous) {
      PrintVecStore_(buffer_var, value_dtype, base.Eval(), value_str);
    } else {
      ICHECK(element_dtype.IsScalar())
          << "buffer element type for non-contiguous store must be scalar "
             "currently";

      // store elements separately
      value_str = SSAGetID(value_str, element_dtype);
      sym::Analyzer analyzer;
      for (int i = 0; i < value_lanes; ++i) {
        const auto *ramp = index_expr.as<prim::RampObj>();
        ICHECK(ramp);
        PrimExpr idx_expr = analyzer->Simplify(ramp->base + ramp->stride * i);

        PrintIndent();
        stream << GetBufferRef_(element_dtype, buffer_var, idx_expr) << " = ";
        PrintVecElemLoad_(value_str, value_dtype, i, stream);
        stream << "\n";
      }
    }
  }
}

void CodeGenTileLangCuTeDSL::Dispatch_(const BindObj *op) {
  if (const auto *call = op->value.as<CallObj>()) {
    if (call->op.same_as(tirx::alloc_tensor_op())) {
      DispatchAllocTensor_(op, call);
      return;
    }
    if (call->op.same_as(tirx::decl_tensor_op())) {
      DispatchDeclTensor_(op, call);
      return;
    }
  }
  if (const auto *ptr_type = op->var->ty.as<PtrTypeObj>()) {
    if (const auto *prim_type = ptr_type->element_type.as<PrimTypeObj>()) {
      if (const auto *call = op->value.as<CallObj>();
          call && call->op.same_as(tirx::reinterpret_op()) &&
          call->args.size() == 1U && op->value->ty.as<PtrTypeObj>()) {
        PrimType elem_ty = ffi::GetRef<PrimType>(prim_type);
        RegisterHandleType_(op->var.get(), elem_ty);
        raw_pointer_vars_.insert(op->var.get());

        std::string address_space = "tl.cute.AddressSpace.generic";
        const std::string scope(ptr_type->scope.name());
        if (scope == "global" || scope.empty()) {
          address_space = "tl.cute.AddressSpace.gmem";
        } else if (scope == "shared" || scope.rfind("shared.", 0) == 0) {
          address_space = "tl.cute.AddressSpace.smem";
        } else if (scope == "local" || scope.rfind("local.", 0) == 0) {
          address_space = "tl.cute.AddressSpace.rmem";
        }

        PrintIndent();
        stream << AllocVarID(op->var.get()) << " = tl.cute.make_ptr(";
        PrintType(elem_ty, stream);
        stream << ", " << PrintExpr_(call->args[0]) << ", " << address_space
               << ")\n";
        return;
      }
    }
  }

  if (auto prim_val = op->value.as<PrimExpr>();
      prim_val && IsZeroTensorLike(prim_val.value(), &zero_like_vars_)) {
    zero_like_vars_.insert(op->var.get());
  }
  CodeGenTileLangPY::Dispatch_(op);
}

void CodeGenTileLangCuTeDSL::DispatchAllocTensor_(const BindObj *op,
                                                  const CallObj *buffer_call) {
  TensorType tensor_ty = buffer_call->ty_args[0].as_or_throw<TensorType>();
  TensorVar buffer = op->var.as_or_throw<TensorVar>();
  PrimType alloc_dtype = tensor_ty->dtype;
  std::string vid = AllocVarID(buffer.get());
  PrintIndent();
  runtime::MemoryScope mem_scope = tensor_ty->scope;
  std::string scope(mem_scope.name());
  alloc_storage_scope_[buffer.get()] = mem_scope;
  const bool is_fp4_unpacked = IsFloat4E2M1UnpackedVar_(buffer.get());

  if (scope == "local.descriptor.wgmma") {
    stream << vid << " = tl.GmmaDescriptor()\n";
  } else if (scope == "local.descriptor.tcgen05_smem") {
    stream << vid << " = tl.Tcgen05SmemDescriptor()\n";
  } else if (scope == "local.descriptor.tcgen05_instr") {
    stream << vid << " = 0\n";
  } else if (scope == "shared.dyn") {
    stream << vid << " = tl.make_tensor(tl.get_dyn_smem("
           << DTypeToString(tl::ElementOf(alloc_dtype), is_fp4_unpacked)
           // there is no bound check for Tensor access, so just set shape to 1
           << ", alignment=1024), (1,)"
           << UnsignedViewDType(tl::ElementOf(alloc_dtype), is_fp4_unpacked)
           << ")\n";
  } else {
    auto opt_size = tensor_ty->ConstantAllocationSize();
    ICHECK(opt_size.has_value() && opt_size.value() > 0)
        << "Can only handle constant size stack allocation for now, but get "
        << (opt_size.has_value() ? opt_size.value() : 0) << " for "
        << buffer->name;
    size_t constant_size = static_cast<size_t>(opt_size.value());
    const bool scalarized_vector_alloc =
        (scope == "shared" || scope == "local") &&
        alloc_dtype.IsFixedLengthVector();
    PrimType storage_dtype =
        scalarized_vector_alloc ? tl::ElementOf(alloc_dtype) : alloc_dtype;
    size_t storage_size = constant_size;
    if (scalarized_vector_alloc) {
      storage_size *= static_cast<size_t>(alloc_dtype.lanes());
    }
    if ((scope == "shared" || scope == "local") && storage_dtype.bits() < 8) {
      storage_size += static_cast<size_t>(32 / storage_dtype.bits() - 1);
    }

    if (scope == "shared") {
      stream << vid << " = tl.make_tensor(tl.alloc_smem("
             << DTypeToString(storage_dtype, is_fp4_unpacked) << ", "
             << storage_size << "), (" << storage_size << ",)"
             << UnsignedViewDType(storage_dtype, is_fp4_unpacked) << ")\n";
    } else if (scope == "shared.barrier" || scope == "shared.cluster_barrier") {
      stream << vid << " = tl.alloc_smem(cutlass.Uint64, size_in_elems="
             << constant_size << ")\n";
    } else if (scope == "local") {
      stream << vid << " = tl.make_rmem_tensor((" << storage_size << "),"
             << DTypeToString(storage_dtype, is_fp4_unpacked) << ")\n";
    } else if (scope == "local.var") {
      PrimExpr init = prim::MakeConst(alloc_dtype, 0);
      auto annos = tl::GetCallAnnotations(buffer_call);
      ffi::Optional<PrimExpr> user_init_opt;
      if (auto val = annos.Get(tl::attr::kLocalVarInit)) {
        if (auto expr = val.value().try_cast<PrimExpr>()) {
          user_init_opt = expr.value();
        }
      }
      if (!user_init_opt.has_value()) {
        if (auto val = local_var_init_map_.Get(buffer)) {
          user_init_opt = val.value();
        }
      }
      if (user_init_opt.has_value()) {
        PrimExpr user_init = user_init_opt.value();
        if (!user_init.ty().IsVoid() && user_init.ty() != alloc_dtype) {
          user_init = prim::Cast(alloc_dtype, user_init);
        }
        init = user_init;
      }
      stream << vid << " = " << PrintExpr_(init) << "\n";
    } else {
      ICHECK(false) << "Unsupported scope: " << scope;
    }
  }

  PrimType registered_dtype =
      ((scope == "shared" || scope == "local" || scope == "shared.dyn") &&
       alloc_dtype.IsFixedLengthVector())
          ? tl::ElementOf(alloc_dtype)
          : alloc_dtype;
  RegisterHandleType_(buffer.get(), registered_dtype);
}

void CodeGenTileLangCuTeDSL::DispatchDeclTensor_(const BindObj *op,
                                                 const CallObj *buffer_call) {
  Expr data = buffer_call->args[0];
  const VarObj *source = data.as<VarObj>();
  bool is_direct_alias = (source != nullptr);
  bool produces_raw_ptr = false;
  if (const auto *call = data.as<CallObj>()) {
    if (call->op.same_as(tirx::tensor_data_ptr_op()) &&
        call->args.size() == 1U) {
      source = call->args[0].as<VarObj>();
      is_direct_alias = (source != nullptr);
    } else if (call->op.same_as(tirx::ptr_byte_offset_op()) ||
               (call->op.same_as(tirx::reinterpret_op()) &&
                data->ty.as<PtrTypeObj>() != nullptr)) {
      produces_raw_ptr = true;
      if (auto root = tl::ExtractPointerRootVar(data)) {
        source = root.value().get();
      }
    } else if (call->op.same_as(tirx::handle_add_byte_offset_op())) {
      if (auto root = tl::ExtractPointerRootVar(data)) {
        source = root.value().get();
      }
    }
  }
  if (produces_raw_ptr || (is_direct_alias && source != nullptr &&
                           raw_pointer_vars_.count(source))) {
    raw_pointer_vars_.insert(op->var.get());
  }
  bool source_is_fp4_unpacked =
      source != nullptr && IsFloat4E2M1UnpackedVar_(source);
  if (source_is_fp4_unpacked) {
    dtype_tags_.Set(op->var, tl::kFloat4E2M1UnpackedTag);
  }
  if (produces_raw_ptr && IsFloat4E2M1UnpackedVar_(op->var.get()) &&
      !source_is_fp4_unpacked) {
    TensorType tensor_ty = buffer_call->ty_args[0].as_or_throw<TensorType>();
    TensorVar buffer = op->var.as_or_throw<TensorVar>();
    std::string value = PrintExpr_(data);
    PrintIndent();
    stream << AllocVarID(buffer.get()) << " = tl.recast_ptr(" << value
           << ", dtype=tl.Float4E2M1FN_unpack)\n";
    alloc_storage_scope_[buffer.get()] = tensor_ty->scope;
    RegisterHandleType_(buffer.get(), tensor_ty->dtype);
    return;
  }
  CodeGenTileLangPY::DispatchDeclTensor_(op, buffer_call);
}

void CodeGenTileLangCuTeDSL::Dispatch_(const RegionStmtObj *op) {
  if (op->op.same_as(tirx::launch_thread_op()) && op->args.size() >= 1U &&
      !op->body_params.empty()) {
    ffi::String thread_tag = op->args[0].as_or_throw<StringImm>()->value;
    PrimVar var = op->body_params[0].as_or_throw<PrimVar>();
    if (!thread_tag.empty() || !var->name.empty()) {
      if (!var_idmap_.count(var.get())) {
        BindThreadIndex_(var, thread_tag);
      }
    }
    PrintStmt_(op->body);
    return;
  }

  if (op->attrs.defined()) {
    const auto &dict = op->attrs->dict;
    if (auto tags_val = dict.Get(tl::kDtypeTagsAttr)) {
      if (auto tags = tags_val.value().try_cast<ffi::Map<Var, ffi::String>>()) {
        for (const auto &[var, tag] : tags.value()) {
          dtype_tags_.Set(var, tag);
        }
      }
    }
    if (auto val = dict.Get("pragma_unroll_factor"); val && !op->args.empty()) {
      if (const VarObj *loop_var = op->args[0].as<VarObj>()) {
        if (auto factor = TryExtractIntAny(val.value())) {
          unroll_factor_[loop_var] = *factor;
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
      } else if (auto arr =
                     swizzle_val.value().try_cast<ffi::Array<ffi::Any>>();
                 arr.has_value() && arr.value().size() >= 2U) {
        if (auto s = arr.value()[0].try_cast<ffi::String>()) {
          func_name = static_cast<std::string>(s.value());
        } else if (const auto *s_node = arr.value()[0].as<StringImmObj>()) {
          func_name = static_cast<std::string>(s_node->value);
        }
        if (auto n = TryExtractIntAny(arr.value()[1])) {
          panel_size = static_cast<int>(*n);
        }
      }
      ICHECK(!func_name.empty() && panel_size > 0)
          << "threadblock_swizzle_pattern: failed to extract func_name and "
             "panel_size";
      this->PrintIndent();
      if (cluster_dims_.has_value()) {
        auto [cluster_grid_x_ext, cluster_grid_y_ext, cluster_grid_z_ext] =
            cluster_dims_.value();
        ICHECK(cluster_grid_y_ext == 1 && cluster_grid_z_ext == 1)
            << "Only support annotate threadblock swizzle for cluster on X "
               "dimension for now!";
        ICHECK(panel_size % cluster_grid_x_ext == 0)
            << "panel_size must be divisible by clusterDim.x";
        this->stream << "blockIdx = tl." << func_name << "WithCluster("
                     << panel_size / cluster_grid_x_ext << ", "
                     << cluster_grid_x_ext << ")\n";
      } else {
        this->stream << "blockIdx = tl." << func_name << "(" << panel_size
                     << ")\n";
      }
    }
  }
  CodeGenTileLangPY::Dispatch_(op);
}

void CodeGenTileLangCuTeDSL::Dispatch_(const ForObj *op) {
  bool has_break = ContainsLoopBreak(op->body);
  sym::Analyzer analyzer;
  PrimExpr extent = analyzer->Simplify(op->end - op->begin);

  if (has_break) {
    // Emit guard variable before the loop
    int break_id = loop_break_counter_++;
    PrintIndent();
    stream << "_loop_break_" << break_id << " = 0\n";

    // Save and set break loop state
    bool old_in_break = in_break_loop_;
    int old_break_id = current_break_id_;
    in_break_loop_ = true;
    current_break_id_ = break_id;
    break_emitted_in_seq_ = false;

    // Emit the for header (same logic as below, but always non-unrolled path
    // since break loops use runtime conditions). Bounds are rendered before
    // the header is written: hoisting Let expressions emit statements, and
    // those must land above the loop rather than inside `range(...)`.
    std::string vid = AllocVarID(op->var.get());
    std::string bounds = PrintLoopBounds_(op->begin, op->end, op->step);
    PrintIndent();
    stream << "for " << vid << " in range(" << bounds << "):\n";

    // Emit the body wrapped in guard check
    int for_scope = BeginScope();
    PrintIndent();
    stream << "if _loop_break_" << break_id << " == 0:\n";
    int guard_scope = BeginScope();
    PrintStmt_(op->body);
    EndScope(guard_scope);
    EndScope(for_scope);

    // Restore state
    in_break_loop_ = old_in_break;
    current_break_id_ = old_break_id;
    return;
  }

  if (op->kind != ForKind::kUnrolled) {
    std::string vid = AllocVarID(op->var.get());
    std::string bounds = PrintLoopBounds_(op->begin, op->end, op->step);
    PrintIndent();
    stream << "for " << vid << " in range(" << bounds << "):\n";
    int for_scope = BeginScope();
    PrintStmt_(op->body);
    EndScope(for_scope);
    return;
  }

  PrimExpr start_expr = analyzer->Simplify(op->begin);
  PrimExpr stop_expr = analyzer->Simplify(op->end);
  PrimExpr step_expr = analyzer->Simplify(op->step);
  std::string unroll_factor;
  if (auto opt = op->annotations.Get("pragma_unroll_factor")) {
    if (auto val = TryExtractIntAny(opt.value())) {
      unroll_factor = std::to_string(*val);
    } else if (auto expr = opt.value().try_cast<PrimExpr>()) {
      unroll_factor = PrintExpr_(expr.value());
    }
  } else if (auto it = unroll_factor_.find(op->var.get());
             it != unroll_factor_.end()) {
    unroll_factor = std::to_string(it->second);
  }
  std::string bounds = PrintLoopBounds_(start_expr, stop_expr, step_expr);
  auto ext_const = tl::AsConstInt(extent);
  bool use_range_constexpr = unroll_factor.empty() && op->HasTrivialStep() &&
                             ext_const.has_value() &&
                             *ext_const <= LOOP_UNROLL_THRESHOLD;
  std::string vid = AllocVarID(op->var.get());
  PrintIndent();
  stream << "for " << vid << " in cutlass.range";
  if (use_range_constexpr) {
    stream << "_constexpr";
  }
  stream << "(" << bounds;
  if (!unroll_factor.empty()) {
    stream << ", unroll=" << unroll_factor;
  } else if (!use_range_constexpr) {
    stream << ", unroll_full=True";
  }
  stream << "):\n";
  int for_scope = BeginScope();
  PrintStmt_(op->body);
  EndScope(for_scope);
}

void CodeGenTileLangCuTeDSL::Dispatch_(const BreakObj *op) {
  (void)op;
  if (in_break_loop_) {
    PrintIndent();
    stream << "_loop_break_" << current_break_id_ << " = 1\n";
    break_emitted_in_seq_ = true;
  } else {
    PrintIndent();
    stream << "break\n";
  }
}

void CodeGenTileLangCuTeDSL::Dispatch_(const SeqStmtObj *op) {
  // CuTeDSL does not allow dynamic early returns. Convert
  // `if cond: thread_return(); rest` into `if not cond: rest`.
  std::vector<int> thread_return_guard_scopes;

  // In a break loop, after visiting a statement that contains loop_break(),
  // wrap the remaining statements in an `if _loop_break_N == 0:` guard so they
  // don't execute in the same iteration after the break.
  int guard_scope = -1;
  for (size_t i = 0; i < op->seq.size(); ++i) {
    if (auto guarded_return = GetConditionalThreadReturn(op->seq[i])) {
      if (guarded_return->pre_return) {
        PrintIndent();
        stream << "if "
               << RemoveOutermostParentheses(
                      PrintExpr_(guarded_return->condition))
               << ":\n";
        int pre_return_scope = BeginScope();
        PrintStmt_(guarded_return->pre_return.value());
        EndScope(pre_return_scope);
      }
      if (i + 1 < op->seq.size()) {
        PrintIndent();
        stream << "if not ("
               << RemoveOutermostParentheses(
                      PrintExpr_(guarded_return->condition))
               << "):\n";
        thread_return_guard_scopes.push_back(BeginScope());
      }
      continue;
    }
    if (IsThreadReturnEvaluate(op->seq[i])) {
      break;
    }

    break_emitted_in_seq_ = false;
    PrintStmt_(op->seq[i]);
    if (in_break_loop_ && break_emitted_in_seq_ && guard_scope < 0 &&
        i + 1 < op->seq.size()) {
      // Insert guard for remaining statements
      PrintIndent();
      stream << "if _loop_break_" << current_break_id_ << " == 0:\n";
      guard_scope = BeginScope();
      break_emitted_in_seq_ = false;
    }
  }
  if (guard_scope >= 0) {
    EndScope(guard_scope);
  }
  for (auto it = thread_return_guard_scopes.rbegin();
       it != thread_return_guard_scopes.rend(); ++it) {
    EndScope(*it);
  }
}

void CodeGenTileLangCuTeDSL::Dispatch_(const IfObj *op) {
  std::string cond = PrintExpr_(op->condition);
  PrintIndent();
  stream << "if " << RemoveOutermostParentheses(cond) << ":\n";
  int then_scope = BeginScope();
  if (const auto *call = op->condition.as<CallObj>();
      call && call->op.same_as(tl::tl_shuffle_elect())) {
    PrintIndent();
    stream << "with cute.arch.elect_one():\n";
    int with_scope = BeginScope();
    PrintStmt_(op->then_case);
    EndScope(with_scope);
  } else {
    PrintStmt_(op->then_case);
  }
  EndScope(then_scope);

  if (op->else_case.has_value()) {
    PrintIndent();
    stream << "else:\n";
    int else_scope = BeginScope();
    PrintStmt_(op->else_case.value());
    EndScope(else_scope);
  }
}

void CodeGenTileLangCuTeDSL::Dispatch_(const EvaluateObj *op) {
  if (auto prim = op->value.as<PrimExpr>();
      prim && prim::IsConstInt(prim.value())) {
    return;
  }
  const auto *call = op->value.as<CallObj>();
  if (call && call->op.same_as(tvm::tl::device_assert())) {
    std::string cond = RemoveOutermostParentheses(PrintExpr_(call->args[0]));
    PrintIndent();
    stream << "tl.runtime_assert(" << cond << ")\n";
  } else if (call && call->op.same_as(tvm::tl::device_assert_with_msg())) {
    std::string cond = RemoveOutermostParentheses(PrintExpr_(call->args[0]));
    std::string msg_expr = PrintExpr_(call->args[1]);
    PrintIndent();
    stream << "tl.runtime_assert(" << cond << ", " << msg_expr << ")\n";
  } else if (call && call->op.same_as(tl::rng_init())) {
    ICHECK_EQ(call->args.size(), 4U)
        << "tl.rng_init expects seed, sequence, offset and the generator name";
    rng_state_declared_ = true;
    PrintIndent();
    stream << rng_state_name_ << " = tl.rng_state()\n";
    PrintIndent();
    stream << "tl.rng_init(" << rng_state_name_ << ", "
           << PrintExpr_(call->args[0]) << ", " << PrintExpr_(call->args[1])
           << ", " << PrintExpr_(call->args[2]) << ", generator=\""
           << GetStringImmArg(call->args[3]) << "\")\n";
  } else if (call && call->op.same_as(tvm::tl::sync_warp())) {
    PrintIndent();
    stream << "tl.sync_warp(";
    if (!call->args.empty()) {
      stream << PrintExpr_(call->args[0]);
    }
    stream << ")\n";
  } else if (call && call->op.same_as(tirx::gpu_storage_sync_op())) {
    PrintStorageSync_(call);
  } else {
    CodeGenTileLangPY::Dispatch_(op);
  }
}

void CodeGenTileLangCuTeDSL::PrintVecElemLoad_(const std::string &vec,
                                               const PrimType &t, int i,
                                               std::ostream &os) { // NOLINT(*)
  if (t.IsScalar()) {
    os << vec;
    return;
  }
  os << vec << "[" << i << "]";
}

void CodeGenTileLangCuTeDSL::PrintVecElemStore_(const std::string &vec,
                                                const PrimType &t, int i,
                                                const std::string &value) {
  (void)t;
  PrintIndent();
  stream << vec << "[" << i << "] = " << value << "\n";
}

std::string CodeGenTileLangCuTeDSL::PrintLoopBounds_(PrimExpr begin,
                                                     PrimExpr end,
                                                     PrimExpr step) {
  // Rendering the bounds may hoist Let expressions, which emit statements.
  // Build the bound text first so callers can write the loop header afterwards.
  std::ostringstream os;
  bool trivial_step = tl::IsConstInt(step, 1);
  if (tl::IsConstInt(begin, 0) && trivial_step) {
    os << PrintExpr_(end);
  } else {
    os << PrintExpr_(begin) << ", " << PrintExpr_(end);
    if (!trivial_step) {
      os << ", " << PrintExpr_(step);
    }
  }
  return os.str();
}

void CodeGenTileLangCuTeDSL::PrintVecStore_(const VarObj *buffer,
                                            const PrimType &t, PrimExpr base,
                                            const std::string &value) {
  ICHECK(!t.IsScalar()) << "PrintVecStore_() should not be used for scalar";

  std::string ref = GetBufferRef_(t, buffer, base);
  std::string store_rhs = value;
  if (tl::ElementOf(t).bits() < 8) {
    if (!EndsWithLoad(store_rhs)) {
      store_rhs += ".load()";
    }
    PrintIndent();
    stream << ref << ".store(" << store_rhs << ")\n";
    return;
  }

  if (!EndsWithLoad(store_rhs)) {
    std::string store_tensor = name_supply_->FreshName("_store_tensor");
    PrintIndent();
    stream << store_tensor << " = tl.make_rmem_tensor((" << t.lanes() << ",), "
           << DTypeToString(tl::ElementOf(t)) << ")\n";
    for (int i = 0; i < t.lanes(); ++i) {
      PrintIndent();
      stream << store_tensor << "[" << i << "] = ";
      PrintVecElemLoad_(store_rhs, t, i, stream);
      stream << "\n";
    }
    store_rhs = store_tensor + ".load()";
  }
  PrintIndent();
  stream << ref << ".store(" << store_rhs << ")\n";
}

void CodeGenTileLangCuTeDSL::PrintVecBinaryOp_(const std::string &opstr,
                                               const PrimType &dtype,
                                               PrimExpr lhs, PrimExpr rhs,
                                               std::ostream &os) { // NOLINT(*)
  // Declare the result.
  std::string sret = name_supply_->FreshName("_");
  PrintIndent();
  stream << sret << " = tl.make_rmem_tensor((" << dtype.lanes() << ",), ";
  PrintType(tl::ElementOf(dtype), stream);
  stream << ")\n";

  auto print_operand = [this](const PrimExpr &expr) {
    std::string value = PrintExpr_(expr);
    return ContainsBufferLoad(expr) ? value : SSAGetID(value, expr->ty);
  };
  std::string vlhs = print_operand(lhs);
  std::string vrhs = print_operand(rhs);

  auto is_narrow_unaligned_vec = [](const PrimType &t) {
    return !IsBool(t) && t.bits() < 32 && t.lanes() > 1 &&
           (t.bits() * t.lanes()) % 32 != 0;
  };
  // Narrow unaligned loads and casts (e.g. uint8x2, int8x2) materialize a
  // padded rmem _Tensor rather than a lanes-element TensorSSA, so vector-level
  // operators on vlhs/vrhs fail; unpack elementwise instead.
  bool unpack_narrow =
      is_narrow_unaligned_vec(lhs.ty()) || is_narrow_unaligned_vec(rhs.ty());

  const std::string one_char_op{"+-*%<>^|&"};
  const std::string two_char_op{"// == != <= >="};
  if (!unpack_narrow && opstr == "tl.truncdiv") {
    PrintIndent();
    stream << sret << ".store(tl.truncdiv(" << vlhs << ", " << vrhs << "))\n";
  } else if (!unpack_narrow && ((opstr.size() == 1 && one_char_op.find(opstr) !=
                                                          std::string::npos) ||
                                (opstr.size() == 2 && two_char_op.find(opstr) !=
                                                          std::string::npos))) {
    PrintIndent();
    stream << sret << ".store(" << vlhs << " " << opstr << " " << vrhs << ")\n";
  } else {
    // Unpack into individual ops.
    for (int i = 0, lanes = dtype.lanes(); i < lanes; ++i) {
      std::ostringstream value_temp;
      if (isalpha(opstr[0])) {
        value_temp << opstr << "(";
        PrintVecElemLoad_(vlhs, lhs.ty(), i, value_temp);
        value_temp << ", ";
        PrintVecElemLoad_(vrhs, rhs.ty(), i, value_temp);
        value_temp << ")";
      } else {
        value_temp << "(";
        PrintVecElemLoad_(vlhs, lhs.ty(), i, value_temp);
        value_temp << opstr;
        PrintVecElemLoad_(vrhs, rhs.ty(), i, value_temp);
        value_temp << ")";
      }
      PrintVecElemStore_(sret, dtype, i, value_temp.str());
    }
  }
  os << sret << ".load()";
}

void CodeGenTileLangCuTeDSL::PrintVecHelperResult_(
    const PrimType &dtype, const std::string &call, std::ostream &os,
    bool keep_tensor) { // NOLINT(*)
  std::string sret = name_supply_->FreshName("_");
  PrintIndent();
  stream << sret << " = tl.make_rmem_tensor((" << dtype.lanes() << ",), ";
  PrintType(tl::ElementOf(dtype), stream);
  stream << ")\n";
  PrintIndent();
  stream << sret << ".store(" << call << ")\n";
  os << sret << (keep_tensor ? "" : ".load()");
}

void CodeGenTileLangCuTeDSL::PrintBinaryExpr_(const std::string &opstr,
                                              const PrimType &dtype,
                                              PrimExpr lhs, PrimExpr rhs,
                                              std::ostream &os) { // NOLINT(*)
  if (IsCuTeDSLFP8(lhs.ty())) {
    if (const char *name = FP8BinaryOpName(opstr)) {
      auto print_operand = [this](const PrimExpr &expr) {
        std::string value = PrintExpr_(expr);
        return expr.ty().IsScalar() || ContainsBufferLoad(expr)
                   ? value
                   : SSAGetID(value, expr->ty);
      };
      std::string vlhs = print_operand(lhs);
      std::string vrhs = print_operand(rhs);
      if (dtype.IsScalar()) {
        os << "tl.fp8_binary(\"" << name << "\", " << vlhs << ", " << vrhs
           << ")";
        return;
      }
      std::string call = "tl.fp8_binary(\"" + std::string(name) + "\", " +
                         vlhs + ", " + vrhs + ", " +
                         std::to_string(dtype.lanes()) + ")";
      // An FP8 vector that is not a whole number of 32-bit words stays in its
      // rmem tensor, like the narrow load and cast paths: element access on
      // the tensor works, MLIR extractelement on such a vector does not.
      bool keep_tensor =
          IsCuTeDSLFP8(dtype) && (dtype.bits() * dtype.lanes()) % 32 != 0;
      PrintVecHelperResult_(dtype, call, os, keep_tensor);
      return;
    }
  }
  if (dtype.IsScalar()) {
    CodeGenTileLangPY::PrintBinaryExpr_(opstr, dtype, lhs, rhs, os);
  } else {
    PrintVecBinaryOp_(opstr, dtype, lhs, rhs, os);
  }
}

void CodeGenTileLangCuTeDSL::PrintBinaryIntrinsic_(
    const CallObj *op, const char *opstr,
    std::ostream &os) { // NOLINT(*)
  PrimType op_ty = op->ty.as_or_throw<PrimType>();
  if (op_ty.IsScalar()) {
    CodeGenTileLangPY::PrintBinaryIntrinsic_(op, opstr, os);
  } else {
    PrintVecBinaryOp_(opstr, op_ty, op->args[0].as_or_throw<PrimExpr>(),
                      op->args[1].as_or_throw<PrimExpr>(), os);
  }
}

void CodeGenTileLangCuTeDSL::PrintCallExtern_(Type ret_type,
                                              ffi::String global_symbol,
                                              const ffi::Array<Expr> &args,
                                              bool skip_first_arg,
                                              std::ostream &os) { // NOLINT(*)
  PrimType ret_dtype = PrimType::Void();
  if (const auto *prim = ret_type.as<PrimTypeObj>()) {
    ret_dtype = ffi::GetRef<PrimType>(prim);
  }

  std::string global_symbol_str(global_symbol);
  ReplaceAll(global_symbol_str, "::", ".");

  std::vector<std::string> sargs;
  // when the template arguments occurs at the end, merge them with function
  // arguments
  if (!global_symbol_str.empty() && global_symbol_str.back() == '>') {
    auto pos = global_symbol_str.rfind('<');
    ICHECK(pos != std::string::npos);
    std::string template_args =
        global_symbol_str.substr(pos + 1, global_symbol_str.size() - pos - 2);
    ReplaceAll(template_args, "true", "True");
    ReplaceAll(template_args, "false", "False");
    sargs.push_back(template_args);

    global_symbol_str.resize(pos);
  }
  const size_t arg_begin = static_cast<size_t>(skip_first_arg);
  for (size_t i = arg_begin; i < args.size(); ++i) {
    std::string sarg = PrintExpr_(args[i]);
    if (ret_dtype.IsFixedLengthVector()) {
      std::string val = SSAGetID(sarg, args[i]->ty);
      sargs.push_back(std::move(val));
    } else {
      sargs.push_back(sarg);
    }
  }

  // Replace "<...>" with "(...)". Nested "<" is not supported
  {
    auto pos_left = global_symbol_str.find('<');
    while (pos_left != std::string::npos) {
      auto pos_right = global_symbol_str.find('>', pos_left + 1);
      if (pos_right != std::string::npos) {
        auto targs =
            global_symbol_str.substr(pos_left + 1, pos_right - pos_left - 1);
        ReplaceAll(targs, "true", "True");
        ReplaceAll(targs, "false", "False");
        global_symbol_str.replace(pos_left, targs.size() + 2,
                                  "(" + targs + ")");
      }
      pos_left = global_symbol_str.find('<');
    }
  }

  // Special cases:
  // Map C math functions to Python/cutedsl equivalents
  const auto canonicalized_global_symbol_str =
      CanonicalizeFastmathFunctionName_(global_symbol_str);
  const bool canonicalized = !canonicalized_global_symbol_str.empty();
  if (canonicalized) {
    global_symbol_str = canonicalized_global_symbol_str;
  }

  // Atomic Functions
  if (global_symbol_str.substr(0, 6) == "Atomic") {
    global_symbol_str = "tl." + global_symbol_str;
    // Convert first argument (TensorLoad) to pointer for atomic operations
    if (arg_begin < args.size()) {
      if (const auto *load = args[arg_begin].as<TensorLoadObj>()) {
        TensorVar buf = load->source.as_or_throw<TensorVar>();
        sargs[0] =
            GetBufferPtr_(buf, LinearizeBufferIndices_(buf, load->indices));
      }
    }
  }
  // Quantization Functions (decode_i4u_to_f16, decode_i4s_to_f16, etc.)
  if (global_symbol_str.substr(0, 7) == "decode_") {
    global_symbol_str = "tl." + global_symbol_str;
  }
  // Warp-level primitives (__activemask, __shfl_down_sync, __shfl_sync)
  if (global_symbol_str.substr(0, 2) == "__") {
    global_symbol_str = "tl." + global_symbol_str;
  }
  // some optional template arguments might be omitted, so add names explicitly
  // for remain arguments
  if (global_symbol_str == "tl.gemm_ss" || global_symbol_str == "tl.gemm_rs" ||
      global_symbol_str == "tl.gemm_sr" || global_symbol_str == "tl.gemm_rr") {
    ICHECK(sargs.size() >= 3);
    sargs[sargs.size() - 3] = "A_ptr=" + sargs[sargs.size() - 3];
    sargs[sargs.size() - 2] = "B_ptr=" + sargs[sargs.size() - 2];
    sargs[sargs.size() - 1] = "C_ptr=" + sargs[sargs.size() - 1];
  }

  if (ret_dtype.IsFixedLengthVector()) {
    // maybe simplify this if TensorSSA supports this OP
    std::string sret = name_supply_->FreshName("_");
    PrintIndent();
    stream << sret << " = tl.make_rmem_tensor((" << ret_dtype.lanes() << ",), ";
    PrintType(tl::ElementOf(ret_dtype), stream);
    stream << ")\n";

    // Emit a scalar call for each lane.
    bool has_template_arg = (sargs.size() > args.size() - arg_begin);
    for (int i = 0; i < ret_dtype.lanes(); ++i) {
      std::ostringstream scall;
      scall << global_symbol_str << "(";
      for (size_t j = 0; j < sargs.size(); ++j) {
        if (j != 0) {
          scall << ", ";
        }

        if (j == 0 && has_template_arg) {
          scall << sargs[j];
        } else {
          PrintVecElemLoad_(
              sargs[j],
              args[arg_begin + j - static_cast<size_t>(has_template_arg)]
                  .as_or_throw<PrimExpr>()
                  .ty(),
              i, scall);
        }
      }
      if (canonicalized && enable_fastmath_) {
        if (!sargs.empty()) {
          scall << ", ";
        }
        scall << "fastmath=True";
      }
      scall << ")";
      PrintVecElemStore_(sret, ret_dtype, i, scall.str());
    }
    os << sret << ".load()";
  } else {
    os << global_symbol_str << "(";
    for (size_t i = 0; i < sargs.size(); ++i) {
      if (i != 0) {
        os << ", ";
      }
      os << sargs[i];
    }
    if (canonicalized && enable_fastmath_) {
      if (!sargs.empty()) {
        os << ", ";
      }
      os << "fastmath=True";
    }
    os << ")";
  }
}

PrimExpr CodeGenTileLangCuTeDSL::LinearizeBufferIndices_(
    const TensorVar &buffer, const ffi::Array<PrimExpr> &indices) {
  ICHECK_GE(indices.size(), 1U)
      << "Buffer access must have at least one index.";
  TensorType tensor_ty = buffer.ty();
  if (indices.size() == 1U &&
      (tensor_ty->shape.size() != 1U || !tensor_ty->layout.has_value() ||
       indices[0].ty().lanes() != 1)) {
    return indices[0];
  }

  ICHECK_EQ(indices.size(), tensor_ty->shape.size())
      << "Buffer access rank " << indices.size()
      << " does not match buffer rank " << tensor_ty->shape.size() << " for "
      << buffer->name;

  PrimType index_dtype = tensor_ty->DefaultIndexType();
  auto cast_index = [index_dtype](const PrimExpr &expr) -> PrimExpr {
    return expr.ty() == index_dtype ? expr : prim::Cast(index_dtype, expr);
  };

  PrimExpr offset = prim::MakeConst(index_dtype, 0);
  if (auto matched = tirx::MatchShapeStridePattern(tensor_ty);
      matched.has_value()) {
    const ffi::Array<PrimExpr> &strides = matched.value().get<1>();
    ICHECK_EQ(strides.size(), indices.size())
        << "Buffer stride rank " << strides.size()
        << " does not match index rank " << indices.size() << " for "
        << buffer->name;
    for (size_t i = 0; i < indices.size(); ++i) {
      offset = offset + cast_index(indices[i]) * cast_index(strides[i]);
    }
  } else {
    PrimExpr stride = prim::MakeConst(index_dtype, 1);
    for (int i = static_cast<int>(indices.size()) - 1; i >= 0; --i) {
      offset = offset + cast_index(indices[i]) * stride;
      stride = stride * cast_index(tensor_ty->shape[i]);
    }
  }
  return sym::Analyzer()->Simplify(offset);
}

std::string CodeGenTileLangCuTeDSL::GetBufferPtr_(const TensorVar &buffer,
                                                  PrimExpr index) {
  const VarObj *buffer_var = buffer.get();
  const std::string vid = GetVarID(buffer_var);
  std::string scope = GetCuTeTensorScopeName(buffer_var, alloc_storage_scope_);
  if (scope == "local.var" || scope.rfind("local.descriptor", 0) == 0) {
    return vid;
  }
  const bool is_fp4_unpacked = IsFloat4E2M1UnpackedVar_(buffer_var);

  PrimType buffer_element_dtype = buffer.dtype();
  // Vector-typed shared / shared.dyn / local buffers are backed by a scalar
  // storage type (see DispatchAllocTensor_), so their indices are lane-scaled.
  const bool scalarized_local_vector_buffer =
      (scope == "local" || scope == "shared" || scope == "shared.dyn") &&
      buffer_element_dtype.IsFixedLengthVector();
  // CuTeDSL only supports i1 (Boolean) in rmem; use Uint8 for gmem pointers.
  PrimType effective_dtype = scalarized_local_vector_buffer
                                 ? tl::ElementOf(buffer_element_dtype)
                                 : buffer_element_dtype;
  if (IsBool(buffer_element_dtype)) {
    if (scope != "local" && scope != "local.var") {
      effective_dtype = PrimType::UInt(8);
    }
  }
  // shared.barrier and shared.cluster_barrier are allocated via tl.alloc_smem()
  // which returns _Pointer (not _Tensor), so it doesn't have .iterator — use
  // vid directly.

  std::string ptr_str;
  if (raw_pointer_vars_.count(buffer_var)) {
    bool is_handle_type_match = HandleTypeMatch_(buffer_var, effective_dtype);
    if (is_handle_type_match) {
      ptr_str = vid;
    } else {
      ptr_str = "tl.recast_ptr(" + vid +
                ", dtype=" + DTypeToString(effective_dtype, is_fp4_unpacked) +
                ")";
    }
  } else if (scope == "shared.barrier" || scope == "shared.cluster_barrier") {
    ptr_str = vid;
  } else {
    bool is_handle_type_match = HandleTypeMatch_(buffer_var, effective_dtype);
    if (is_handle_type_match) {
      ptr_str = vid + ".iterator";
    } else {
      ptr_str = "tl.recast_ptr(" + vid + ".iterator, dtype=" +
                DTypeToString(effective_dtype, is_fp4_unpacked) + ")";
    }
  }

  std::string index_str = PrintExpr_(index);
  if (scalarized_local_vector_buffer) {
    index_str = "(" + index_str + " * " +
                std::to_string(buffer_element_dtype.lanes()) + ")";
  }
  return "(" + ptr_str + " + " + index_str + ")";
}

std::string
CodeGenTileLangCuTeDSL::GetSubByteBufferPtrAsByte_(const TensorVar &buffer,
                                                   PrimExpr index) {
  const VarObj *buffer_var = buffer.get();
  PrimType buffer_element_dtype = buffer.dtype();
  const bool is_fp4_unpacked = IsFloat4E2M1UnpackedVar_(buffer_var);
  int elems_per_byte = 1;
  if (is_fp4_unpacked) {
    // This dtype tag is a shared-memory storage/layout tag for tcgen05
    // blockscale operands.  CUDA codegen treats its buffer index as a byte
    // offset after casting to uint8_t*, not as packed FP4 nibbles.
    elems_per_byte = 1;
  } else {
    ICHECK_LT(buffer_element_dtype.bits(), 8)
        << "GetSubByteBufferPtrAsByte_ expects a sub-byte buffer, got "
        << buffer_element_dtype;
    ICHECK_EQ(8 % buffer_element_dtype.bits(), 0)
        << "Unsupported sub-byte width: " << buffer_element_dtype;
    elems_per_byte = 8 / buffer_element_dtype.bits();
  }

  const std::string vid = GetVarID(buffer_var);
  std::string scope = GetCuTeTensorScopeName(buffer_var, alloc_storage_scope_);

  std::string ptr_str;
  PrimType byte_dtype = PrimType::UInt(8);
  // Note: for float4_e2m1_unpacked, physical PrimType is UInt(8), but the
  // allocated CuTeDSL tensor uses dtype=tl.Float4E2M1FN_unpack, so we must
  // explicitly recast_ptr to cutlass.Uint8 even though HandleTypeMatch_ sees
  // UInt(8).
  bool is_handle_type_match =
      !is_fp4_unpacked && HandleTypeMatch_(buffer_var, byte_dtype);
  if (raw_pointer_vars_.count(buffer_var)) {
    if (is_handle_type_match) {
      ptr_str = vid;
    } else {
      ptr_str =
          "tl.recast_ptr(" + vid + ", dtype=" + DTypeToString(byte_dtype) + ")";
    }
  } else if (scope == "shared.barrier" || scope == "shared.cluster_barrier") {
    ptr_str = vid;
  } else {
    if (is_handle_type_match) {
      ptr_str = vid + ".iterator";
    } else {
      ptr_str = "tl.recast_ptr(" + vid +
                ".iterator, dtype=" + DTypeToString(byte_dtype) + ")";
    }
  }

  std::string index_str = PrintExpr_(index);
  if (elems_per_byte != 1) {
    index_str = "(" + index_str + " // " + std::to_string(elems_per_byte) + ")";
  }
  return "(" + ptr_str + " + " + index_str + ")";
}

std::string CodeGenTileLangCuTeDSL::PrintBytePointerExpr_(const Expr &expr) {
  const auto *call = expr.as<CallObj>();
  if (call && call->op.same_as(tirx::address_of_op())) {
    ICHECK_EQ(call->args.size(), 1U);
    const auto *load = call->args[0].as<TensorLoadObj>();
    if (load) {
      TensorVar buf = load->source.as_or_throw<TensorVar>();
      if (IsFloat4E2M1UnpackedVar_(buf.get())) {
        ICHECK_EQ(load->indices.size(), 1U)
            << "CodeGenTileLangCuTeDSL only supports flat memory";
        return GetSubByteBufferPtrAsByte_(buf, load->indices[0]);
      }
    }
  } else if (call && (call->op.same_as(tirx::tensor_data_ptr_op()) ||
                      call->op.same_as(tirx::ptr_byte_offset_op()))) {
    tl::UnpackedPointerExpr unpacked = tl::UnpackPointerExpr(expr);
    if (unpacked.var.has_value()) {
      if (auto buf = unpacked.var.value().as<TensorVar>()) {
        if (IsFloat4E2M1UnpackedVar_(buf.value().get())) {
          return GetSubByteBufferPtrAsByte_(buf.value(), unpacked.byte_offset);
        }
      }
    }
  }
  return PrintExpr_(expr);
}

std::string CodeGenTileLangCuTeDSL::GetVarPtr_(const Expr &expr) {
  // For local buffers (rmem tensors), we need to use .iterator to get the
  // pointer since local buffers in CuTeDSL are tensors, not raw pointers
  const VarObj *var = expr.as<VarObj>();
  if (const auto *call = expr.as<CallObj>();
      call && call->op.same_as(tirx::tensor_data_ptr_op()) &&
      call->args.size() == 1U) {
    var = call->args[0].as<VarObj>();
  }
  if (var != nullptr) {
    if (raw_pointer_vars_.count(var)) {
      return GetVarID(var);
    }
    return GetVarID(var) + ".iterator";
  }
  return PrintExpr_(expr);
}

// The following forms can be returned:
// (1) vid
// (2) vid[i]
// (3) tl.make_tensor_at_offset(...)[0]
// (4) tl.make_tensor_at_offset(...)
//
// Form (4) is needed when the whole tensor is loaded or stored.
// It's the only form that ends with ")". Using this fact, TensorLoadObj will
// add ".load()" and TensorStoreObj will add ".store()".
std::string CodeGenTileLangCuTeDSL::GetBufferRef_(const PrimType &t,
                                                  const VarObj *buffer_var,
                                                  PrimExpr index) {
  TensorVar buffer = ffi::GetRef<Var>(buffer_var).as_or_throw<TensorVar>();
  std::string vid = GetVarID(buffer_var);
  std::string scope = GetCuTeTensorScopeName(buffer_var, alloc_storage_scope_);
  const bool is_fp4_unpacked = IsFloat4E2M1UnpackedVar_(buffer_var);
  if (scope == "local.var" || scope.find("local.descriptor") == 0) {
    return vid;
  }

  PrimType buffer_element_dtype = buffer.dtype();
  // Vector-typed shared / shared.dyn / local buffers are backed by a scalar
  // storage type (see DispatchAllocTensor_), so their indices are lane-scaled.
  const bool scalarized_local_vector_buffer =
      (scope == "local" || scope == "shared" || scope == "shared.dyn") &&
      buffer_element_dtype.IsFixedLengthVector();
  // CuTeDSL only supports i1 (Boolean) in rmem. For gmem/shared bool buffers,
  // use Uint8 instead (matches PyTorch's torch.bool memory layout).
  PrimType effective_dtype = scalarized_local_vector_buffer
                                 ? tl::ElementOf(buffer_element_dtype)
                                 : buffer_element_dtype;
  if (IsBool(buffer_element_dtype) && scope != "local" &&
      scope != "local.var") {
    effective_dtype = PrimType::UInt(8);
  }
  bool is_handle_type_match = HandleTypeMatch_(buffer_var, effective_dtype);
  const std::string view_dtype =
      IsBool(buffer_element_dtype)
          ? ""
          : UnsignedViewDType(effective_dtype, is_fp4_unpacked);
  std::string ptr_str;
  if (raw_pointer_vars_.count(buffer_var)) {
    if (is_handle_type_match) {
      ptr_str = vid;
    } else {
      ptr_str = "tl.recast_ptr(" + vid +
                ", dtype=" + DTypeToString(effective_dtype, is_fp4_unpacked) +
                ")";
    }
  } else if (is_handle_type_match) {
    ptr_str = vid + ".iterator";
  } else {
    ptr_str = "tl.recast_ptr(" + vid + ".iterator, dtype=" +
              DTypeToString(effective_dtype, is_fp4_unpacked) + ")";
  }

  // CuTeDSL make_tensor_at_offset(ptr, offset, shape, div_by) expects a
  // single scalar offset. For a Ramp index, pass only the base to avoid
  // emitting a tuple (base+0, base+1, ...) that the runtime rejects.
  PrimExpr offset_expr = index;
  if (const auto *ramp = index.as<prim::RampObj>()) {
    ICHECK(tl::IsConstInt(ramp->stride, 1))
        << "GetBufferRef_: non-unit Ramp stride not supported, got "
        << ramp->stride;
    offset_expr = ramp->base;
  } else {
    tvm::PVar<PrimExpr> ramp_base;
    int lanes = t.lanes() > 0 ? t.lanes() : 1;
    if (tvm::ramp(ramp_base, 1, lanes).Match(index)) {
      offset_expr = ramp_base.Eval();
    }
  }
  const std::string index_str = PrintExpr_(offset_expr);
  const std::string scalarized_index_str =
      scalarized_local_vector_buffer
          ? "(" + index_str + " * " +
                std::to_string(buffer_element_dtype.lanes()) + ")"
          : index_str;
  const int scalarized_div_by =
      scalarized_local_vector_buffer &&
              tl::ElementOf(buffer_element_dtype).bits() < 8
          ? 8 / tl::ElementOf(buffer_element_dtype).bits()
          : buffer_element_dtype.lanes();

  if (t == buffer_element_dtype) {
    if (scope == "shared.barrier" || scope == "shared.cluster_barrier") {
      // shared.barrier and shared.cluster_barrier are allocated via
      // tl.alloc_smem() which returns _Pointer. _Pointer does not support
      // subscript access [i], but supports pointer arithmetic (ptr + i). Use
      // pointer addition instead of subscript.
      return "(" + vid + " + " + index_str + ")";
    } else if (scalarized_local_vector_buffer) {
      std::ostringstream os;
      os << "tl.make_tensor_at_offset(" << ptr_str << ", "
         << scalarized_index_str << ", (" << buffer_element_dtype.lanes()
         << ",), div_by=" << scalarized_div_by << view_dtype << ")";
      return os.str();
    } else if (is_handle_type_match && buffer_element_dtype.IsScalar() &&
               !raw_pointer_vars_.count(buffer_var) &&
               (scope == "local" || scope == "shared")) {
      // Tensors in these scopes are allocated as one-dimensional, so can be
      // accessed via "[]" correctly. Other tensors may be multi-dimensional,
      // and must be accessed via ptr, otherwise CuTeDSL will interpret "[]"
      // access using its visiting order and layout.
      // Note: shared.dyn is excluded because its shape is set to (1,) and
      // direct indexing would cause out-of-bounds access.
      return vid + "[" + index_str + "]";
    } else {
      std::ostringstream os;
      os << "tl.make_tensor_at_offset(" << ptr_str << ", " << index_str
         << ", (1,), div_by=" << scalarized_div_by << view_dtype << ")";
      // for vector data types, ".load()" (added by TensorLoadObj) is needed
      // instead of "[0]"
      if (buffer_element_dtype.IsScalar()) {
        os << "[0]";
      }
      return os.str();
    }
  } else if (scalarized_local_vector_buffer &&
             t == tl::ElementOf(buffer_element_dtype)) {
    if (scope == "shared.dyn" || raw_pointer_vars_.count(buffer_var)) {
      // shared.dyn tensors are declared with shape (1,), so subscripting them
      // would read out of bounds; take the pointer path instead.
      return "tl.make_tensor_at_offset(" + ptr_str + ", " +
             scalarized_index_str + ", (1,), div_by=1" + view_dtype + ")[0]";
    }
    return vid + "[" + index_str + "]";
  } else {
    const int num = t.bits() * t.lanes();
    PrimType storage_element_dtype = scalarized_local_vector_buffer
                                         ? tl::ElementOf(buffer_element_dtype)
                                         : buffer_element_dtype;
    const int den =
        storage_element_dtype.bits() * storage_element_dtype.lanes();
    ICHECK_EQ(num % den, 0) << "Cannot form view: bitwidth not divisible";
    int buffer_size = num / den;

    std::ostringstream os;
    os << "tl.make_tensor_at_offset(" << ptr_str << ", "
       << (scalarized_local_vector_buffer ? scalarized_index_str : index_str)
       << ", (" << buffer_size << ",), div_by=" << buffer_size << view_dtype
       << ")";
    return os.str();
  }
}

void CodeGenTileLangCuTeDSL::BindThreadIndex_(const PrimVar &var,
                                              const ffi::String &thread_tag) {
  ICHECK(!var_idmap_.count(var.get()));

  const std::string tag =
      !thread_tag.empty() ? std::string(thread_tag) : std::string(var->name);
  ICHECK(tag == "threadIdx.x" || tag == "threadIdx.y" || tag == "threadIdx.z" ||
         tag == "blockIdx.x" || tag == "blockIdx.y" || tag == "blockIdx.z");

  // cute.arch.thread_idx() and block_idx() are Int32
  PrimType from_dtype = PrimType::Int(32);
  var_idmap_[var.get()] = CastFromTo_(tag, from_dtype, var.ty());
}

void CodeGenTileLangCuTeDSL::PrintStorageSync_(const CallObj *op) {
  const auto &args = op->args;
  const std::string sync = GetStringImmArg(args[0]);
  if (sync == "warp") {
    // do nothing
  } else if (sync == "shared" || sync == "shared.dyn") {
    PrintIndent();
    if (args.size() == 1U) {
      stream << "tl.sync_threads()\n";
    } else if (args.size() == 2U) {
      PrimType arg1_ty = args[1].as_or_throw<PrimExpr>().ty();
      ICHECK(IsInt(arg1_ty))
          << "storage_sync barrier_id must be integer type, got " << arg1_ty;
      stream << "tl.sync_thread_partial(" << PrintExpr_(args[1]) << ")\n";
    } else if (args.size() == 3U) {
      PrimType arg1_ty = args[1].as_or_throw<PrimExpr>().ty();
      PrimType arg2_ty = args[2].as_or_throw<PrimExpr>().ty();
      ICHECK(IsInt(arg1_ty))
          << "storage_sync barrier_id must be integer type, got " << arg1_ty;
      ICHECK(IsInt(arg2_ty))
          << "storage_sync thread_count must be integer type, got " << arg2_ty;
      stream << "tl.sync_thread_partial(" << PrintExpr_(args[1]) << ", "
             << PrintExpr_(args[2]) << ")\n";
    } else {
      LOG(FATAL) << "Invalid number of arguments for storage sync: "
                 << args.size();
    }
  } else if (sync == "cluster") {
    PrintIndent();
    stream << "tl.cluster_sync()\n";
  } else if (sync == "global") {
    LOG(FATAL) << "PrintStorageSync_ for global is not supported for now";
  } else {
    LOG(FATAL) << "Unknown storage sync scope: " << sync;
  }
}

} // namespace codegen
} // namespace tvm
