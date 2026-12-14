#include "codegen_ascend.h"
#include "ascend/codegen/sfu_precision.h"
#include "ascend/op/nd2nz.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <tvm/ffi/cast.h>
#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ir/analysis.h>
#include <tvm/ir/op.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/prim/pattern_match.h>
#include <tvm/ir/transform.h>
#include <tvm/ir/unique_name_supply.h>
#include <tvm/runtime/logging.h>
#include <tvm/runtime/memory_scope.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/op/abi.h>
#include <tvm/tirx/op/attr.h>
#include <tvm/tirx/op/gpu.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt_functor.h>

#include "ascend/op/builtin.h"
#include "ascend/op/utils.h"
#include "ascend/target_utils.h"
#include "op/builtin.h"
#include "op/operator.h"
#include "op/utils.h"
#include "support/analyzer_context.h"
#include "op/tl_ops.h"
#include "support/prim_expr_utils.h"
#include "transform/common/assume.h"
#include "transform/common/attr.h"

namespace tvm {
namespace codegen {
using namespace tirx;
using ffi::GetRef;

namespace {

constexpr const char *kModeMerging = "MODE_MERGING";
constexpr const char *kSimdOpPrefix = "tl.simd.";

bool IsPrimHandle(const PrimType &dtype) {
  return dtype.MatchesCode(DLDataTypeCode::kDLOpaqueHandle) && !dtype.IsVoid();
}

bool IsFloat8Type(const PrimType &dtype) {
  return dtype.MatchesCode(
      DLDataTypeCode::kDLFloat8_e3m4, DLDataTypeCode::kDLFloat8_e4m3,
      DLDataTypeCode::kDLFloat8_e4m3b11fnuz, DLDataTypeCode::kDLFloat8_e4m3fn,
      DLDataTypeCode::kDLFloat8_e4m3fnuz, DLDataTypeCode::kDLFloat8_e5m2,
      DLDataTypeCode::kDLFloat8_e5m2fnuz, DLDataTypeCode::kDLFloat8_e8m0fnu);
}

bool IsFloat4Type(const PrimType &dtype) {
  return dtype.MatchesCode(DLDataTypeCode::kDLFloat4_e2m1fn);
}

bool IsSimdOp(const CallObj *op, std::string *op_name = nullptr) {
  if (auto call_op = op->op.as<Op>()) {
    const std::string &name = call_op.value()->name;
    if (name.rfind(kSimdOpPrefix, 0) == 0) {
      if (op_name != nullptr) {
        *op_name = name;
      }
      return true;
    }
  }
  return false;
}

bool IsVmiOp(const CallObj *op, std::string *op_name = nullptr) {
  if (auto opt_call_op = op->op.as<Op>()) {
    const std::string &name = opt_call_op.value()->name;
    if (name.rfind("tl.vmi.", 0) == 0) {
      if (op_name != nullptr) {
        *op_name = name;
      }
      return true;
    }
  }
  return false;
}

bool IsAscendVoidType(const Type &ty) {
  if (tvm::IsVoidType(ty)) {
    return true;
  }
  if (auto prim = ty.as<PrimType>()) {
    return prim.value().IsVoid();
  }
  return false;
}

bool IsSimdMergingCall(const CallObj *op,
                       std::string *intrinsic_name = nullptr) {
  if (!IsAscendVoidType(op->ty) || op->args.empty()) {
    return false;
  }
  const auto *mode = op->args.back().as<StringImmObj>();
  if (mode == nullptr || mode->value != kModeMerging) {
    return false;
  }
  std::string op_name;
  if (!IsSimdOp(op, &op_name)) {
    return false;
  }
  if (intrinsic_name != nullptr) {
    *intrinsic_name = op_name.substr(std::string(kSimdOpPrefix).size());
  }
  return true;
}

struct LinearRamp {
  int lanes{0};
  PrimType elem_ty{PrimType::Int(32)};
  bool is_unit_stride{false};
  std::optional<PrimExpr> unit_stride_base;
  std::function<PrimExpr(int)> lane_fn;

  PrimExpr lane_index(int i) const { return lane_fn(i); }
};

std::optional<PrimExpr> ExtractBroadcastScalar(const PrimExpr &expr,
                                               int expected_lanes) {
  if (const auto *bc = expr.as<prim::BroadcastObj>()) {
    auto lanes_opt = tl::AsConstInt(bc->lanes);
    if (!lanes_opt.has_value() || *lanes_opt <= 0) {
      return std::nullopt;
    }
    if (expected_lanes > 0 && *lanes_opt != expected_lanes) {
      return std::nullopt;
    }
    return bc->value;
  }
  if (const auto *cast = expr.as<prim::CastObj>()) {
    PrimType dst_ty = cast->ty.as_or_throw<PrimType>();
    if (!dst_ty.IsFixedLengthVector()) {
      return std::nullopt;
    }
    if (expected_lanes > 0 && dst_ty.lanes() != expected_lanes) {
      return std::nullopt;
    }
    if (auto inner = ExtractBroadcastScalar(cast->value, dst_ty.lanes())) {
      PrimType dst_elem = tl::ElementOf(dst_ty);
      return inner->ty() == dst_elem ? *inner : prim::cast(*inner, dst_elem);
    }
  }
  return std::nullopt;
}

bool CanProveUnitStrideCastSafe(const PrimExpr &base, int lanes,
                                 const PrimType &dst_elem_ty,
                                 tl::AnalyzerContext &analyzer) {
  PrimType src_ty = base.ty();
  if (src_ty == dst_elem_ty) {
    return true;
  }
  if (!(tl::IsIntType(src_ty) || tl::IsUIntType(src_ty)) ||
      !(tl::IsIntType(dst_elem_ty) || tl::IsUIntType(dst_elem_ty))) {
    return false;
  }
  if (lanes <= 1) {
    return true;
  }
  int src_bits = src_ty.bits();
  int dst_bits = dst_elem_ty.bits();
  if (tl::IsIntType(src_ty)) {
    if (src_bits > 64) {
      return false;
    }
    int64_t src_max = (src_bits == 64)
                          ? std::numeric_limits<int64_t>::max()
                          : ((int64_t{1} << (src_bits - 1)) - 1);
    if (!analyzer.CanProve(
            base <= tl::MakeConst(src_ty, src_max - (lanes - 1)))) {
      return false;
    }
    if (tl::IsUIntType(dst_elem_ty) &&
        !analyzer.CanProve(base >= tl::MakeZero(src_ty))) {
      return false;
    }
  } else {
    if (src_bits >= 64) {
      return false;
    }
    int64_t src_max = static_cast<int64_t>((uint64_t{1} << src_bits) - 1);
    if (!analyzer.CanProve(
            base <= tl::MakeConst(src_ty, src_max - (lanes - 1)))) {
      return false;
    }
  }
  if (dst_bits < src_bits ||
      (dst_bits == src_bits && tl::IsUIntType(src_ty) &&
       tl::IsIntType(dst_elem_ty))) {
    if (tl::IsIntType(dst_elem_ty)) {
      int64_t dst_min = -(int64_t{1} << (dst_bits - 1));
      int64_t dst_max = (int64_t{1} << (dst_bits - 1)) - 1;
      if (tl::IsIntType(src_ty) &&
          !analyzer.CanProve(base >= tl::MakeConst(src_ty, dst_min))) {
        return false;
      }
      if (!analyzer.CanProve(
              base <= tl::MakeConst(src_ty, dst_max - (lanes - 1)))) {
        return false;
      }
    } else {
      if (dst_bits >= 64) {
        return false;
      }
      int64_t dst_max = static_cast<int64_t>((uint64_t{1} << dst_bits) - 1);
      if (!analyzer.CanProve(
              base <= tl::MakeConst(src_ty, dst_max - (lanes - 1)))) {
        return false;
      }
    }
  }
  return true;
}

std::optional<LinearRamp> ExtractLinearRamp(const PrimExpr &expr,
                                            tl::AnalyzerContext &analyzer) {
  if (const auto *ramp = expr.as<prim::RampObj>()) {
    auto lanes_opt = tl::AsConstInt(ramp->lanes);
    if (!lanes_opt.has_value() || *lanes_opt <= 0) {
      return std::nullopt;
    }
    LinearRamp res;
    res.lanes = static_cast<int>(*lanes_opt);
    res.elem_ty = ramp->base.ty();
    res.is_unit_stride = prim::IsOne(ramp->stride);
    if (res.is_unit_stride) {
      res.unit_stride_base = ramp->base;
    }
    PrimExpr base = ramp->base;
    PrimExpr stride = ramp->stride;
    res.lane_fn = [base, stride](int i) -> PrimExpr {
      if (i == 0) {
        return base;
      }
      return base + stride * tl::MakeConst(base.ty(), i);
    };
    return res;
  }

  if (const auto *cast = expr.as<prim::CastObj>()) {
    PrimType dst_vec_ty = cast->ty.as_or_throw<PrimType>();
    if (!dst_vec_ty.IsFixedLengthVector()) {
      return std::nullopt;
    }
    auto inner = ExtractLinearRamp(cast->value, analyzer);
    if (!inner.has_value() || inner->lanes != dst_vec_ty.lanes()) {
      return std::nullopt;
    }
    PrimType dst_elem_ty = tl::ElementOf(dst_vec_ty);
    LinearRamp res;
    res.lanes = inner->lanes;
    res.elem_ty = dst_elem_ty;
    res.is_unit_stride = inner->is_unit_stride;
    if (inner->unit_stride_base.has_value() &&
        CanProveUnitStrideCastSafe(*inner->unit_stride_base, res.lanes,
                                    dst_elem_ty, analyzer)) {
      PrimExpr base = *inner->unit_stride_base;
      res.unit_stride_base =
          (base.ty() == dst_elem_ty) ? base : prim::cast(base, dst_elem_ty);
    }
    auto inner_fn = std::move(inner->lane_fn);
    res.lane_fn = [inner_fn, dst_elem_ty](int i) -> PrimExpr {
      PrimExpr lane = inner_fn(i);
      return (lane.ty() == dst_elem_ty) ? lane : prim::cast(lane, dst_elem_ty);
    };
    return res;
  }

  if (const auto *add = expr.as<prim::AddObj>()) {
    auto combine_add = [&](const PrimExpr &ramp_expr,
                           const PrimExpr &bcast_expr)
        -> std::optional<LinearRamp> {
      auto inner = ExtractLinearRamp(ramp_expr, analyzer);
      if (!inner.has_value()) {
        return std::nullopt;
      }
      auto scalar_off = ExtractBroadcastScalar(bcast_expr, inner->lanes);
      if (!scalar_off.has_value()) {
        return std::nullopt;
      }
      PrimType elem_ty = tl::ElementOf(expr.ty());
      PrimExpr off = (*scalar_off).ty() == elem_ty
                         ? *scalar_off
                         : prim::cast(*scalar_off, elem_ty);
      LinearRamp res;
      res.lanes = inner->lanes;
      res.elem_ty = elem_ty;
      res.is_unit_stride = inner->is_unit_stride;
      if (inner->unit_stride_base.has_value()) {
        PrimExpr base = *inner->unit_stride_base;
        if (base.ty() == elem_ty) {
          res.unit_stride_base = base + off;
        } else if (CanProveUnitStrideCastSafe(base, res.lanes, elem_ty,
                                              analyzer)) {
          res.unit_stride_base = prim::cast(base, elem_ty) + off;
        }
      }
      auto inner_fn = std::move(inner->lane_fn);
      res.lane_fn = [inner_fn, off, elem_ty](int i) -> PrimExpr {
        PrimExpr lane = inner_fn(i);
        if (lane.ty() != elem_ty) {
          lane = prim::cast(lane, elem_ty);
        }
        return lane + off;
      };
      return res;
    };
    if (auto res = combine_add(add->a, add->b)) {
      return res;
    }
    return combine_add(add->b, add->a);
  }

  if (const auto *sub = expr.as<prim::SubObj>()) {
    auto inner = ExtractLinearRamp(sub->a, analyzer);
    if (!inner.has_value()) {
      return std::nullopt;
    }
    auto scalar_off = ExtractBroadcastScalar(sub->b, inner->lanes);
    if (!scalar_off.has_value()) {
      return std::nullopt;
    }
    PrimType elem_ty = tl::ElementOf(expr.ty());
    PrimExpr off = (*scalar_off).ty() == elem_ty
                       ? *scalar_off
                       : prim::cast(*scalar_off, elem_ty);
    LinearRamp res;
    res.lanes = inner->lanes;
    res.elem_ty = elem_ty;
    res.is_unit_stride = inner->is_unit_stride;
    if (inner->unit_stride_base.has_value()) {
      PrimExpr base = *inner->unit_stride_base;
      if (base.ty() == elem_ty) {
        res.unit_stride_base = base - off;
      } else if (CanProveUnitStrideCastSafe(base, res.lanes, elem_ty,
                                            analyzer)) {
        res.unit_stride_base = prim::cast(base, elem_ty) - off;
      }
    }
    auto inner_fn = std::move(inner->lane_fn);
    res.lane_fn = [inner_fn, off, elem_ty](int i) -> PrimExpr {
      PrimExpr lane = inner_fn(i);
      if (lane.ty() != elem_ty) {
        lane = prim::cast(lane, elem_ty);
      }
      return lane - off;
    };
    return res;
  }

  return std::nullopt;
}

class PureAnalyzerBindChecker final : public tirx::StmtExprVisitor {
public:
  static bool Check(const PrimExpr &expr) {
    PureAnalyzerBindChecker visitor;
    visitor.Visit(expr);
    return visitor.pure_;
  }

private:
  ffi::Optional<ffi::VisitInterrupt> Visit_(const TensorLoadObj *op) final {
    pure_ = false;
    return std::nullopt;
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *op) final {
    pure_ = false;
    return std::nullopt;
  }

  bool pure_{true};
};

bool IsPureAnalyzerBindExpr(const PrimExpr &expr) {
  return PureAnalyzerBindChecker::Check(expr);
}

// CCE merging overloads validated on dav-3510. Keep the existing C API path
// for other element types, including FP8 and 64-bit vector representations.
bool SupportsNativeSimdMerging(const std::string &name, const PrimType &dtype) {
  const bool is_integer =
      (tl::IsIntType(dtype) || tl::IsUIntType(dtype)) &&
      (dtype.bits() == 8 || dtype.bits() == 16 || dtype.bits() == 32);
  const bool is_float = dtype.MatchesCode(DLDataTypeCode::kDLFloat) &&
                        (dtype.bits() == 16 || dtype.bits() == 32);
  const bool is_bf16 = dtype.MatchesElementType(DLDataTypeCode::kDLBfloat, 16);
  if (!is_integer && !is_float && !is_bf16) {
    return false;
  }
  if (name == "vdup") {
    // CANN 9.2's scalar BF16 overload merges into an uninitialized temporary
    // instead of the old destination. Vector broadcast uses a different
    // overload.
    return !is_bf16;
  }
  if (name == "vabs" || name == "vneg") {
    return (is_integer && tl::IsIntType(dtype)) || is_float;
  }
  if (name == "vabsdif" || name == "vexp" || name == "vln" || name == "vsqrt" ||
      name == "vaxpy") {
    return is_float;
  }
  if (name == "vrelu") {
    return is_float || (tl::IsIntType(dtype) && dtype.bits() == 32);
  }
  if (name == "vshl" || name == "vshr" || name == "vshls" || name == "vshrs") {
    return is_integer;
  }
  if (name == "vdiv" || name == "vcadd" || name == "vcmax" || name == "vcmin") {
    return (is_integer && dtype.bits() >= 16) || is_float;
  }
  if (name == "vmul" || name == "vmuls") {
    return !is_integer || dtype.bits() >= 16;
  }
  return true;
}

bool IsAscendWarpReduceDType(const PrimType &dtype) {
  return dtype.IsScalar() &&
         ((dtype.MatchesCode(DLDataTypeCode::kDLFloat) &&
           (dtype.bits() == 16 || dtype.bits() == 32)) ||
          ((tl::IsIntType(dtype) || tl::IsUIntType(dtype)) &&
           dtype.bits() == 32));
}

std::string GetAscendScopeQualifier(const std::string &scope) {
  // Keep scalar accesses volatile for the vendor compiler. SS accesses in
  // TIR follow ordinary Buffer optimization and synchronization semantics.
  if (scope == "shared.ss" || scope == "shared.ss.dyn")
    return "volatile __ssbuf__";
  if (scope == "shared" || scope == "shared.dyn")
    return "__ubuf__";
  if (scope == "shared.l0a" || scope == "shared.l0a.dyn")
    return "__ca__";
  if (scope == "shared.l0b" || scope == "shared.l0b.dyn")
    return "__cb__";
  if (scope == "shared.l0c" || scope == "shared.l0c.dyn")
    return "__cc__";
  if (scope == "shared.l1" || scope == "shared.l1.dyn")
    return "__cbuf__";
  return "";
}

std::string FixIndent(const std::string &body) {
  size_t min_indent = std::string::npos;
  std::istringstream iss(body);
  std::string line;
  while (std::getline(iss, line)) {
    if (line.empty()) {
      continue;
    }
    size_t pos = line.find_first_not_of(' ');
    if (pos != std::string::npos && pos < min_indent) {
      min_indent = pos;
    }
  }
  if (min_indent == std::string::npos || min_indent <= 2) {
    return body;
  }
  size_t strip = min_indent - 2;
  iss.clear();
  iss.seekg(0);
  std::ostringstream oss;
  while (std::getline(iss, line)) {
    if (line.size() >= strip &&
        line.find_first_not_of(' ') != std::string::npos) {
      oss << line.substr(strip) << "\n";
    } else {
      oss << line << "\n";
    }
  }
  return oss.str();
}

// Map a TVM PrimType to the Ascend CCE vector type suffix (e.g. Float32 ->
// "f32").
std::string CCEVectorSuffix(const PrimType &dtype) {
  if (dtype.MatchesCode(DLDataTypeCode::kDLFloat8_e4m3,
                        DLDataTypeCode::kDLFloat8_e4m3fn))
    return "f8e4m3";
  if (dtype.MatchesCode(DLDataTypeCode::kDLFloat8_e5m2))
    return "f8e5m2";
  if (dtype.MatchesCode(DLDataTypeCode::kDLFloat8_e8m0fnu))
    return "f8e8m0";
  if (dtype.MatchesCode(DLDataTypeCode::kDLFloat4_e2m1fn))
    return "f4e2m1x2";
  if (dtype.MatchesCode(DLDataTypeCode::kDLFloat)) {
    if (dtype.bits() == 16)
      return "f16";
    if (dtype.bits() == 32)
      return "f32";
    LOG(FATAL) << "Unsupported Ascend SIMD floating-point element type "
               << dtype;
  }
  if (dtype.MatchesElementType(DLDataTypeCode::kDLBfloat, 16))
    return "bf16";
  if (tl::IsIntType(dtype) && (dtype.bits() == 8 || dtype.bits() == 16 ||
                               dtype.bits() == 32 || dtype.bits() == 64))
    return "s" + std::to_string(dtype.bits());
  if (tl::IsUIntType(dtype) && (dtype.bits() == 8 || dtype.bits() == 16 ||
                                dtype.bits() == 32 || dtype.bits() == 64))
    return "u" + std::to_string(dtype.bits());
  LOG(FATAL) << "Unsupported Ascend SIMD vector element type " << dtype;
  return "";
}

// Get element width in bits for choosing b8/b16/b32 predicate/load/store
// variants.
int CCEElemWidthBits(const PrimType &dtype) {
  if (dtype.MatchesCode(DLDataTypeCode::kDLFloat4_e2m1fn))
    return 8;
  return dtype.bits();
}

// Map PrimType to the C++ type name used in __ubuf__ pointer casts.
std::string CCEUBufType(const PrimType &dtype) {
  if (dtype.MatchesCode(DLDataTypeCode::kDLFloat8_e4m3,
                        DLDataTypeCode::kDLFloat8_e4m3fn))
    return "float8_e4m3_t";
  if (dtype.MatchesCode(DLDataTypeCode::kDLFloat8_e5m2))
    return "float8_e5m2_t";
  if (dtype.MatchesCode(DLDataTypeCode::kDLFloat8_e8m0fnu))
    return "float8_e8m0_t";
  if (dtype.MatchesCode(DLDataTypeCode::kDLFloat4_e2m1fn))
    return "float4_e2m1x2_t";
  if (dtype.MatchesCode(DLDataTypeCode::kDLFloat))
    return (dtype.bits() == 16) ? "half" : "float";
  if (dtype.MatchesElementType(DLDataTypeCode::kDLBfloat, 16))
    return "bfloat16_t";
  if (tl::IsIntType(dtype))
    return "int" + std::to_string(dtype.bits()) + "_t";
  if (tl::IsUIntType(dtype))
    return "uint" + std::to_string(dtype.bits()) + "_t";
  return "float";
}

struct PipePair {
  std::string source;
  std::string destination;
};

PipePair GetPipePair(const std::string &hard_event) {
  static const std::unordered_set<std::string> kValidPipes = {
      "MTE1", "MTE2", "MTE3", "M", "V", "S", "FIX"};
  auto sep = hard_event.find('_');
  ICHECK(sep != std::string::npos) << "HardEvent must use _ split.";
  std::string src = hard_event.substr(0, sep);
  std::string dst = hard_event.substr(sep + 1);
  ICHECK(kValidPipes.count(src) && kValidPipes.count(dst))
      << "HardEvent: " << hard_event << " is not supported.";
  return {"PIPE_" + src, "PIPE_" + dst};
}

const char *GetCrossCoreSyncScope(int64_t mode_id) {
  switch (mode_id) {
  case 0:
    return "inter";
  case 1:
    return "subblock";
  case 2:
    return "block";
  case 4:
    return "intra";
  default:
    LOG(FATAL) << "Ascend cross-core sync supports only modes 0, 1, 2, and 4, "
               << "but got " << mode_id;
    return nullptr;
  }
}

int64_t GetIntImmArg(const CallObj *op, size_t index, const char *intrinsic,
                     const char *argument_name) {
  ICHECK_LT(index, op->args.size()) << intrinsic << " is missing argument "
                                    << index << " (" << argument_name << ")";
  const auto *value = op->args[index].as<IntImmObj>();
  ICHECK(value) << intrinsic << " argument " << index << " (" << argument_name
                << ") must be an IntImm, but got " << op->args[index];
  return tl::IntImmVal(value);
}

std::string GetStringImmArg(const CallObj *op, size_t index,
                            const char *intrinsic, const char *argument_name) {
  ICHECK_LT(index, op->args.size()) << intrinsic << " is missing argument "
                                    << index << " (" << argument_name << ")";
  const auto *value = op->args[index].as<StringImmObj>();
  ICHECK(value) << intrinsic << " argument " << index << " (" << argument_name
                << ") must be a StringImm, but got " << op->args[index];
  return static_cast<std::string>(value->value);
}
} // namespace

CodeGenTileLangAscend::VFModeScope::VFModeScope(CodeGenTileLangAscend *codegen,
                                                VFMode mode)
    : codegen_(codegen), previous_mode_(codegen->vf_mode_) {
  if (previous_mode_ != VFMode::kNone) {
    LOG(FATAL) << "Nested Ascend VF blocks are not supported: cannot enter "
               << codegen_->VFModeName(mode) << " while emitting "
               << codegen_->VFModeName(previous_mode_);
  }
  codegen_->vf_mode_ = mode;
}

CodeGenTileLangAscend::VFModeScope::~VFModeScope() {
  codegen_->vf_mode_ = previous_mode_;
}

void CodeGenTileLangAscend::Init(bool output_ssa) {
  CodeGenC::Init(output_ssa);
  auto pass_ctx = tvm::transform::PassContext::Current();
  enable_fast_math_ =
      pass_ctx->GetConfig<bool>(tl::kEnableFastMath).value_or(false);
  preamble_stream_ << "#include <tl_templates/ascend/common.h>\n";
  preamble_stream_ << "#include <tl_templates/ascend/debug.h>\n";
}

void CodeGenTileLangAscend::PrintFuncPrefix(std::ostream &os) {
  os << "extern \"C\" ";
  if (require_batch_mode_) {
    os << "__schedmode__(1) ";
  }
  switch (kernel_mode_) {
  case AscendKernelMode::kMix:
    // dav-3510's direct AIC-to-AIV data paths require the physical 1:2 group.
    // mix_aiv_count_ controls how many of those AIVs execute the vector body.
    os << "__global__ __mix__(1, 2) ";
    break;
  case AscendKernelMode::kVector:
    os << "__global__ __vector__ ";
    break;
  case AscendKernelMode::kCube:
    os << "__global__ __cube__ ";
    break;
  }
}

void CodeGenTileLangAscend::PrintCCEVectorSuffix(const PrimType &t,
                                                 std::ostream &os) {
  os << CCEVectorSuffix(t);
}

static std::string GetAscendFP8Type(const PrimType &type) {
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
  } else {
    LOG(FATAL) << "Only support scalar and vector types of width (2, 4, 8) for "
                  "Ascend fp8";
  }
  if (type.MatchesCode(DLDataTypeCode::kDLFloat8_e4m3,
                       DLDataTypeCode::kDLFloat8_e4m3fn)) {
    stream << "fp8_e4" << vec << "_t";
  } else if (type.MatchesCode(DLDataTypeCode::kDLFloat8_e5m2)) {
    stream << "fp8_e5" << vec << "_t";
  } else if (type.MatchesCode(DLDataTypeCode::kDLFloat8_e8m0fnu)) {
    stream << "fp8_e8" << vec << "_t";
  } else {
    LOG(FATAL) << "Unsupported Ascend fp8 type " << type;
  }
  return stream.str();
}

static std::string GetAscendFP8ScalarValueType(const PrimType &type) {
  if (type.MatchesCode(DLDataTypeCode::kDLFloat8_e4m3,
                       DLDataTypeCode::kDLFloat8_e4m3fn)) {
    return "tl::float_e4m3_t";
  }
  if (type.MatchesCode(DLDataTypeCode::kDLFloat8_e5m2)) {
    return "tl::float_e5m2_t";
  }
  LOG(FATAL) << "Unsupported Ascend scalar fp8 conversion type " << type;
  return "";
}

const char *CodeGenTileLangAscend::VFModeName(VFMode mode) const {
  switch (mode) {
  case VFMode::kNone:
    return "outside VF blocks";
  case VFMode::kSimt:
    return "SimtVF";
  case VFMode::kSimd:
    return "SimdVF";
  }
  return "an unknown VF mode";
}

void CodeGenTileLangAscend::ValidateSimdVectorType(
    const PrimType &dtype, const std::string &context) const {
  if (dtype.lanes() <= 1) {
    LOG(FATAL) << context << " expects an Ascend SIMD vector register, got "
               << dtype;
  }
  if (tl::IsBoolType(dtype)) {
    if (dtype.lanes() != 256) {
      LOG(FATAL) << context << " has invalid SIMD predicate type " << dtype
                 << ": SimdVF predicates must be boolx256";
    }
    return;
  }

  PrimType element_dtype = tl::ElementOf(dtype);
  CCEVectorSuffix(element_dtype);
  int64_t register_bits =
      static_cast<int64_t>(element_dtype.bits()) * dtype.lanes();
  if (register_bits != 2048) {
    int expected_lanes = 2048 / element_dtype.bits();
    LOG(FATAL) << context << " has invalid SIMD register type " << dtype
               << ": got " << register_bits
               << " bits, but SimdVF requires one full 2048-bit register ("
               << element_dtype << "x" << expected_lanes << ")";
  }
}

void CodeGenTileLangAscend::RejectGenericVectorInSimd(
    const char *op_name, const PrimType &dtype) const {
  if (IsInsideSimdVF() && dtype.lanes() > 1) {
    LOG(FATAL) << "Generic vector " << op_name << " with dtype " << dtype
               << " cannot be emitted inside SimdVF; use an explicit "
                  "T.simd.* operation or fix the preceding SIMD lowering";
  }
}

void CodeGenTileLangAscend::ValidateGenericVectorType(const char *op_name,
                                                      const PrimType &dtype) {
  RejectGenericVectorInSimd(op_name, dtype);
  std::ostringstream type;
  PrintType(dtype, type);
}

void CodeGenTileLangAscend::PrintType(const PrimType &t, std::ostream &os) {
  if (t.IsVoid()) {
    os << "void";
    return;
  }
  int lanes = t.lanes();
  if (IsPrimHandle(t)) {
    ICHECK_EQ(lanes, 1) << "does not support vector types for handles";
    os << "void*";
    return;
  }

  // Packed fp4 pair (float4_e2m1fnx2, 8 bits = 1 byte) is the C storage and
  // pointer element type `float4_e2m1x2_t` in all modes; a SimdVF FP4 vector
  // register is `float4_e2m1fnx512` (2048 bits -> `vector_f4e2m1x2`).
  if (IsFloat4Type(t) && lanes == 2) {
    os << "float4_e2m1x2_t";
    return;
  }

  if (IsInsideSimdVF() && lanes > 1) {
    ValidateSimdVectorType(t, "SimdVF type");
    os << (tl::IsBoolType(t) ? "vector_bool"
                             : "vector_" + CCEVectorSuffix(tl::ElementOf(t)));
    return;
  }
  if (lanes > 1) {
    // SIMT vector comparisons use one ushort per predicate lane. Wider
    // predicates and 16-bit values use uint carriers.
    if (tl::IsBoolType(t) && lanes <= 8) {
      ICHECK(lanes <= 4 || lanes % 2 == 0)
          << "Ascend wide vector bool type requires an even lane count, got "
          << t;
      os << (lanes <= 4 ? "ushort" + std::to_string(lanes)
                        : "uint" + std::to_string(lanes / 2));
      return;
    }
    if ((t.MatchesElementType(DLDataTypeCode::kDLFloat, 16) ||
         t.MatchesElementType(DLDataTypeCode::kDLBfloat, 16)) &&
        lanes <= 8 && lanes % 2 == 0) {
      os << "uint" << lanes / 2;
      return;
    }
    if ((t.MatchesElementType(DLDataTypeCode::kDLFloat, 32)) ||
        ((tl::IsIntType(t) || tl::IsUIntType(t)) && t.bits() == 32)) {
      if (lanes == 2 || lanes == 4) {
        os << (t.MatchesCode(DLDataTypeCode::kDLFloat) ? "float"
               : tl::IsIntType(t)                      ? "int"
                                                       : "uint")
           << lanes;
        return;
      }
    }
    if (IsFloat8Type(t) && (lanes == 2 || lanes == 4 || lanes == 8)) {
      os << GetAscendFP8Type(t);
      return;
    }
    LOG(FATAL) << VFModeName(vf_mode_) << " cannot convert vector type " << t
               << " to an Ascend type";
  }

  if (t == PrimType::Bool()) {
    os << "bool";
    return;
  }

  if (t.MatchesCode(DLDataTypeCode::kDLFloat)) {
    if (t.bits() == 16) {
      os << "half";
    } else if (t.bits() == 32) {
      os << "float";
    } else if (t.bits() == 64) {
      os << "double";
    } else {
      LOG(FATAL) << "Cannot convert scalar type " << t << " to Ascend type";
    }
    return;
  } else if (t.MatchesElementType(DLDataTypeCode::kDLBfloat, 16)) {
    os << "bfloat16_t";
    return;
  } else if (IsFloat8Type(t)) {
    os << (IsInsideSimtVF() ? GetAscendFP8ScalarValueType(t)
                            : GetAscendFP8Type(t));
    return;
  } else if (IsFloat4Type(t)) {
    os << "float4_e2m1x2_t";
    return;
  } else if (tl::IsIntType(t) || tl::IsUIntType(t)) {
    if (t.bits() == 8 || t.bits() == 16 || t.bits() == 32 || t.bits() == 64) {
      os << (tl::IsIntType(t) ? "int" : "uint") << t.bits() << "_t";
      return;
    }
  }
  LOG(FATAL) << "Cannot convert scalar type " << t << " to Ascend type";
}

runtime::MemoryScope
CodeGenTileLangAscend::GetPtrStorageScope(const VarObj *var) const {
  if (auto it = alloc_storage_scope_.find(var);
      it != alloc_storage_scope_.end()) {
    return it->second;
  }
  if (const auto *tt = var->ty.as<TensorTypeObj>()) {
    return tt->scope;
  }
  if (const auto *pt = var->ty.as<PtrTypeObj>()) {
    return pt->scope;
  }
  return runtime::MemoryScope::Global();
}

static std::string GetCodeBlockName(const RegionStmtObj *op) {
  if (op == nullptr || !op->op.same_as(tl::region_op::code_block()) ||
      !op->attrs.defined()) {
    return "";
  }
  if (auto val = op->attrs->dict.Get(tl::kBlockNameAttr)) {
    if (const auto *s = val.value().as<StringImmObj>()) {
      return static_cast<std::string>(s->value);
    }
    if (auto s = val.value().try_cast<ffi::String>()) {
      return static_cast<std::string>(s.value());
    }
  }
  return "";
}

bool CodeGenTileLangAscend::IsHandleTaggedVar(const VarObj *var) const {
  if (var == nullptr) {
    return false;
  }
  auto tag = tl::GetTensorDtypeTag(dtype_tags_, ffi::GetRef<Var>(var));
  return tag.has_value() && tag.value() == "handle";
}

bool CodeGenTileLangAscend::IsHandleLocalVar(const VarObj *var,
                                             const PrimType &dtype) const {
  return IsPrimHandle(dtype) || IsHandleTaggedVar(var);
}

bool CodeGenTileLangAscend::IsHandleExpr(const Expr &expr) const {
  if (expr->ty.as<PtrTypeObj>() != nullptr) {
    return true;
  }
  if (const auto *prim = expr->ty.as<PrimTypeObj>()) {
    if (IsPrimHandle(ffi::GetRef<PrimType>(prim))) {
      return true;
    }
  }
  if (const auto *load = expr.as<TensorLoadObj>()) {
    if (const auto *buf_var = load->source.as<VarObj>()) {
      return IsHandleTaggedVar(buf_var);
    }
  }
  return false;
}

Expr CodeGenTileLangAscend::UnwrapHandleCarrierReinterpret_(
    const Expr &expr) const {
  if (const auto *call = expr.as<CallObj>();
      call != nullptr && call->op.same_as(tirx::reinterpret_op()) &&
      call->args.size() == 1U) {
    if (const auto *prim = call->ty.as<PrimTypeObj>();
        prim != nullptr &&
        ffi::GetRef<PrimType>(prim) == PrimType::UInt(64) &&
        IsHandleExpr(call->args[0])) {
      return call->args[0];
    }
  }
  return expr;
}

void CodeGenTileLangAscend::InitFuncState(const tirx::Function &f) {
  CodeGenTileLangCBase::InitFuncState(f);
  has_gemm_l0_ = false;
  has_gemm_l1_ = false;
  has_philox_rng_ = false;
  require_batch_mode_ = false;
  ascend_rng_state_var_.clear();
  unroll_factor_.clear();
  local_var_init_map_.clear();
  dtype_tags_.clear();
  preferred_ptr_names_.clear();
  analyzer_ = tl::AnalyzerContext();
  name_supply_->ReserveName("block_idx");

  if (auto opt = f->GetAttr<ffi::Map<Var, PrimExpr>>(tl::attr::kLocalVarInit)) {
    local_var_init_map_ = opt.value();
  }
  if (auto opt = f->GetAttr<ffi::Map<Var, ffi::String>>(tl::kDtypeTagsAttr)) {
    dtype_tags_ = opt.value();
  }
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      f->body, [&](const BindObj *bind) -> ffi::Expected<ffi::WalkResult> {
        const auto *call = bind->value.as<CallObj>();
        if (call && call->op.same_as(tirx::decl_tensor_op()) &&
            !call->args.empty()) {
          const VarObj *src = call->args[0].as<VarObj>();
          if (src == nullptr) {
            if (const auto *dcall = call->args[0].as<CallObj>();
                dcall && dcall->op.same_as(tirx::tensor_data_ptr_op()) &&
                dcall->args.size() == 1U) {
              src = dcall->args[0].as<VarObj>();
            }
          }
          if (src != nullptr && (src->name.empty() || src->name == "v") &&
              src->ty.as<PtrTypeObj>() != nullptr &&
              !bind->var->name.empty() && bind->var->name != "v") {
            preferred_ptr_names_.emplace(
                src, static_cast<std::string>(bind->var->name));
          }
        }
        return ffi::WalkResult::Advance();
      });

  // Register function parameters with their storage scope for codegen
  for (const auto &param : f->params) {
    if (const auto *tt = param->ty.as<TensorTypeObj>()) {
      alloc_storage_scope_[param.get()] = tt->scope;
    } else if (const auto *pt = param->ty.as<PtrTypeObj>()) {
      alloc_storage_scope_[param.get()] = pt->scope;
    }
  }

  // Pre-scan body to determine kernel mode (Mix / Vector / Cube)
  bool has_cube = false, has_vector = false;
  bool has_vector_subcores = false;
  bool has_nd2nz_post_copy = false;
  bool has_cooperative_groups = false;
  int vector_count = 2;
  ffi::StructuralWalk<ffi::WalkOrder::kPostOrder>(
      f->body,
      [&](const RegionStmtObj *reg) -> ffi::Expected<ffi::WalkResult> {
        std::string block_name = GetCodeBlockName(reg);
        if (block_name == "CUBE") {
          has_cube = true;
        } else if (block_name == "VECTOR") {
          has_vector = true;
          if (reg->attrs.defined()) {
            if (auto opt = reg->attrs->dict.Get("vector_count")) {
              has_vector_subcores = true;
              int64_t count_val = -1;
              if (const auto *imm = opt.value().as<IntImmObj>()) {
                count_val = tl::IntImmVal(imm);
              } else if (auto c = opt.value().try_cast<int64_t>()) {
                count_val = *c;
              }
              ICHECK(count_val == 1 || count_val == 2)
                  << "Mixed-kernel vector_count must be the constant integer 1 "
                     "or 2, got "
                  << opt.value();
              vector_count = static_cast<int>(count_val);
            }
          }
        }
        return ffi::WalkResult::Advance();
      },
      [&](const CallObj *call) -> ffi::Expected<ffi::WalkResult> {
        if (call->op.same_as(tl::ascend_cross_core_set_flag()) ||
            call->op.same_as(tl::ascend_cross_core_wait_flag())) {
          ICHECK_EQ(call->args.size(), 3)
              << call->op.as_or_throw<Op>()->name
              << " expects exactly 3 arguments (mode_id int, pipe string, "
                 "flag_id)";
          const auto *mode = call->args[0].as<IntImmObj>();
          ICHECK(mode) << "Cross-core synchronization mode must be constant";
          // Full AIC/AIV barriers and combined full-core protocols all contain
          // a mode-0 phase. Local mode-1/2/4 handshakes do not require batch
          // mode.
          if (tl::IntImmVal(mode) == 0)
            require_batch_mode_ = true;
        }
        if (call->op.same_as(tl::ascend_gemm_l1()) ||
            call->op.same_as(tl::ascend_blockscaled_gemm_l1())) {
          has_gemm_l1_ = true;
        }
        if (call->op.same_as(tl::ascend_mad()) ||
            call->op.same_as(tl::ascend_mad_mx())) {
          has_gemm_l0_ = true;
        }
        if (call->op.same_as(tl::ascend_nd2nz_scatter()) ||
            call->op.same_as(tl::ascend_nd2nz_post_copy())) {
          has_nd2nz_copy_ = true;
        }
        if (call->op.same_as(tl::ascend_nd2nz_post_copy())) {
          has_nd2nz_post_copy = true;
        }
        if (call->op.same_as(tl::ascend_read_gm_bypass_dcache()) ||
            call->op.same_as(tl::ascend_write_gm_bypass_dcache())) {
          has_gm_bypass_dcache_ = true;
        }
        if (call->op.same_as(tl::rng_init())) {
          has_philox_rng_ = true;
        }
        if (call->op.same_as(tl::sync_warp())) {
          has_cooperative_groups = true;
        }
        return ffi::WalkResult::Advance();
      });

  // Conditionally include gemm.h when ascend_gemm_l1 is used
  if (has_gemm_l1_ && !has_gemm_l1_included_) {
    preamble_stream_ << "#include <tl_templates/ascend/gemm.h>\n";
    has_gemm_l1_included_ = true;
  }

  // Conditionally include nd2nz_copy.h when ascend_nd2nz_copy is used
  if (has_nd2nz_copy_ && !has_nd2nz_copy_included_) {
    preamble_stream_ << "#include <tl_templates/ascend/nd2nz_copy.h>\n";
    has_nd2nz_copy_included_ = true;
  }

  // Conditionally include dcache_bypass.h when scalar global GM access emits
  // tl::read/write_gm_bypass_dcache
  if (has_gm_bypass_dcache_ && !has_gm_bypass_dcache_included_) {
    preamble_stream_ << "#include <tl_templates/ascend/dcache_bypass.h>\n";
    has_gm_bypass_dcache_included_ = true;
  }

  // Conditionally include philox_rng.h when tl.rng_init is used
  if (has_philox_rng_ && !has_philox_rng_included_) {
    preamble_stream_ << "#include <tl_templates/ascend/philox_rng.h>\n";
    has_philox_rng_included_ = true;
  }

  // sync_warp lowers to cooperative_groups::coalesced_threads().sync().
  if (has_cooperative_groups && !has_cooperative_groups_included_) {
    preamble_stream_ << "#include <simt_api/cooperative_groups.h>\n";
    has_cooperative_groups_included_ = true;
  }

  if (has_vector && (has_cube || has_vector_subcores)) {
    // An explicit subcore group needs the 1C2V launch geometry even when
    // its Cube stream is empty. A pure Vector launch exposes only sid 0.
    kernel_mode_ = AscendKernelMode::kMix;
    mix_aiv_count_ = vector_count;
  } else if (has_cube) {
    kernel_mode_ = AscendKernelMode::kCube;
  } else if (has_vector) {
    kernel_mode_ = AscendKernelMode::kVector;
  } else if (has_gemm_l0_ || has_gemm_l1_ || has_nd2nz_post_copy) {
    // ND2NZ scatter executes on the Vector core and must not make a
    // scatter-only kernel Cube. Preserve the existing post-copy classification.
    kernel_mode_ = AscendKernelMode::kCube;
  } else {
    kernel_mode_ = AscendKernelMode::kVector;
  }
}

void CodeGenTileLangAscend::PrintFunctionSignature(
    const ffi::String &function_name, const tirx::Function &func,
    std::ostream &os) {
  static const auto kGridConstantScope =
      runtime::MemoryScope::Get("grid_constant");
  bool no_alias = func->HasNonzeroAttr(tirx::attr::kNoAlias.name);

  this->PrintFuncPrefix(os);
  this->PrintType(func->ret_type, os);
  this->PrintExtraAttrs(func, os);
  os << " " << function_name << "(";

  for (size_t i = 0; i < func->params.size(); ++i) {
    Var v = func->params[i];
    std::string vid = AllocVarID(v.get());
    if (i != 0) {
      os << ", ";
    }
    const auto *ptr = v->ty.as<PtrTypeObj>();
    const auto *tt = v->ty.as<TensorTypeObj>();
    if (ptr && ptr->scope == kGridConstantScope) {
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

      if (ptr != nullptr) {
        this->PrintType(v->ty, os);
        if (auto *prim = ptr->element_type.as<PrimTypeObj>()) {
          RegisterHandleType(v.get(), ffi::GetRef<PrimType>(prim));
        }
      } else {
        this->PrintType(tt->DataPtrType(), os);
        RegisterHandleType(v.get(), tt->dtype);
      }

      if (no_alias) {
        PrintRestrict(v, os);
      }
    } else {
      this->PrintType(v->ty, os);
    }
    os << ' ' << vid;
  }
  os << ")";
}

void CodeGenTileLangAscend::AddFunction(const GlobalVar &gvar,
                                        const tirx::Function &f) {
  ICHECK(IsOutsideVF())
      << "Ascend VF mode leaked across tirx::Function code generation";
  auto global_symbol = f->GetAttr<ffi::String>(tvm::attr::kGlobalSymbol);
  ICHECK(global_symbol.has_value())
      << "CodeGenTileLangAscend: Expect tirx::Function to have the "
         "global_symbol attribute";
  current_function_name_ = static_cast<std::string>(global_symbol.value());
  CodeGenTileLangCBase::AddFunction(gvar, f);
  ICHECK(IsOutsideVF())
      << "Ascend VF mode leaked after tirx::Function code generation";
}

void CodeGenTileLangAscend::PreFunctionBody(const tirx::Function &f) {
  this->stream << "  asc_init();\n";
  // Emit the function-entry #line anchor after the compiler prologue, so the
  // directive's line mapping is not consumed by generated code.
  CodeGenTileLangCBase::PreFunctionBody(f);
}

ffi::Array<Var>
CodeGenTileLangAscend::CollectVFCaptures(const RegionStmtObj *op) const {
  ffi::Array<Var> predefined;
  for (const Var &param : op->body_params) {
    predefined.push_back(param);
  }

  std::string block_name = GetCodeBlockName(op);
  ffi::Array<Var> undefined = UndefinedVars(op->body, predefined);
  ffi::Array<Var> captures;
  std::unordered_set<const VarObj *> seen;
  std::unordered_map<std::string, Var> seen_names;
  auto resolve_capture_name = [this](const Var &v) -> std::string {
    auto it = var_idmap_.find(v.get());
    std::string name =
        (it != var_idmap_.end()) ? it->second : std::string(v->name);
    std::replace(name.begin(), name.end(), '.', '_');
    return name;
  };
  for (const Var &var : undefined) {
    if (seen.count(var.get())) {
      continue;
    }
    // SimtVF helpers are launched via asc_vf_call and retain kernel launch
    // context, so their block index must not be captured. A plain __simd_vf__
    // helper has no such context, so block_idx is passed as a parameter.
    auto it = var_idmap_.find(var.get());
    if (block_name == "SIMT_VF" && it != var_idmap_.end() &&
        it->second == "block_idx") {
      continue;
    }
    seen.insert(var.get());

    const bool is_ptr = (var->ty.as<TensorTypeObj>() != nullptr) ||
                        (var->ty.as<PtrTypeObj>() != nullptr);
    if (const auto *prim = var->ty.as<PrimTypeObj>()) {
      PrimType dtype = ffi::GetRef<PrimType>(prim);
      ICHECK(dtype.lanes() == 1 &&
             (tl::IsIntType(dtype) || tl::IsUIntType(dtype) ||
              dtype.MatchesCode(DLDataTypeCode::kDLFloat) ||
              IsPrimHandle(dtype) || tl::IsBoolType(dtype)))
          << block_name << " capture variable `" << var
          << "` has unsupported dtype `" << dtype
          << "`. Only scalar int/uint/float/bool/handle are supported.";
    } else {
      ICHECK(is_ptr)
          << block_name << " capture variable `" << var
          << "` has unsupported type `" << var->ty << "`";
    }

    std::string resolved_name = resolve_capture_name(var);
    if (auto prev_it = seen_names.find(resolved_name);
        prev_it != seen_names.end()) {
      const Var &prev = prev_it->second;
      const bool prev_is_ptr = (prev->ty.as<TensorTypeObj>() != nullptr) ||
                               (prev->ty.as<PtrTypeObj>() != nullptr);
      ICHECK_EQ(is_ptr, prev_is_ptr)
          << block_name << " capture variable `" << var
          << "` collides on C identifier `" << resolved_name
          << "` with incompatible kind `" << prev << "`";
      if (is_ptr) {
        ICHECK_EQ(GetPtrStorageScope(var.get()).name(),
                  GetPtrStorageScope(prev.get()).name())
            << block_name << " capture alias `" << var
            << "` has mismatched storage scope vs `" << prev
            << "` for C identifier `" << resolved_name << "`";
        auto h1 = handle_data_type_.find(var.get());
        auto h2 = handle_data_type_.find(prev.get());
        if (h1 != handle_data_type_.end() && h2 != handle_data_type_.end()) {
          ICHECK(ffi::StructuralEqual()(h1->second, h2->second))
              << block_name << " capture alias `" << var
              << "` has mismatched element dtype vs `" << prev
              << "` for C identifier `" << resolved_name << "`";
        }
      }
      continue;
    }
    seen_names.emplace(std::move(resolved_name), var);
    captures.push_back(var);
  }
  return captures;
}

void CodeGenTileLangAscend::EmitVFFunction(const RegionStmtObj *op,
                                           const ffi::Array<Var> &captures,
                                           const std::string &helper_name,
                                           const std::string &func_attrs,
                                           VFMode vf_mode) {
  for (const auto &v : captures) {
    if (v->ty.as<TensorTypeObj>() || v->ty.as<PtrTypeObj>()) {
      alloc_storage_scope_[v.get()] = GetPtrStorageScope(v.get());
    }
  }

  std::unordered_map<const VarObj *, std::string> saved_var_idmap;
  saved_var_idmap.swap(var_idmap_);
  UniqueNameSupply saved_name_supply = name_supply_;
  name_supply_ = UniqueNameSupply();
  for (const auto &kv : saved_var_idmap) {
    var_idmap_[kv.first] = kv.second;
  }
  // Captures whose printed name is not a valid C identifier (which is only
  // accessible at kernel scope and must be passed in as a parameter) get a
  // sanitized parameter name. The sanitized name is written back into the
  // body-local var_idmap_ so body references print the parameter, and recorded
  // in vf_param_name for use in the function signature.
  std::unordered_map<const VarObj *, std::string> vf_param_name;
  std::unordered_map<std::string, std::string> sanitized_name_aliases;
  for (const auto &v : captures) {
    auto it = var_idmap_.find(v.get());
    std::string raw_name =
        (it != var_idmap_.end()) ? it->second : std::string(v->name);
    std::string name = raw_name;
    if (name.find('.') != std::string::npos) {
      std::replace(name.begin(), name.end(), '.', '_');
      var_idmap_[v.get()] = name;
      sanitized_name_aliases.emplace(raw_name, name);
    }
    vf_param_name[v.get()] = name;
  }
  for (auto &kv : var_idmap_) {
    if (auto sit = sanitized_name_aliases.find(kv.second);
        sit != sanitized_name_aliases.end()) {
      kv.second = sit->second;
    }
  }
  // Reserve all capture parameter names in the fresh UniqueNameSupply so that
  // newly generated variables inside the VF body do not shadow them.
  for (const auto &v : captures) {
    auto it = var_idmap_.find(v.get());
    std::string cap_name =
        (it != var_idmap_.end()) ? it->second : std::string(v->name);
    name_supply_->ReserveName(cap_name, false);
  }
  // Render body to temporary stream
  std::ostringstream saved_main_stream;
  stream.swap(saved_main_stream);
  std::string helper_body;
  {
    // VF mode governs only helper-body expression lowering. Capture setup and
    // the helper signature use the surrounding kernel ABI, so keeping them in
    // VF mode can change scalar capture types (for example fp8_e4_t).
    VFModeScope vf_mode_scope(this, vf_mode);
    this->PrintStmt(op->body);
    helper_body = FixIndent(stream.str());
  }
  stream.str("");
  stream.clear();
  stream.swap(saved_main_stream);

  var_idmap_.swap(saved_var_idmap);
  name_supply_ = saved_name_supply;

  auto resolve_var_name = [this](const Var &v) -> std::string {
    auto it = var_idmap_.find(v.get());
    if (it != var_idmap_.end()) {
      return it->second;
    }
    return std::string(v->name);
  };

  decl_stream << func_attrs << " " << helper_name << "(";
  for (size_t i = 0; i < captures.size(); ++i) {
    if (i != 0) {
      decl_stream << ", ";
    }
    const Var &v = captures[i];
    auto pit = vf_param_name.find(v.get());
    std::string vname =
        (pit != vf_param_name.end()) ? pit->second : resolve_var_name(v);
    const bool is_ptr =
        (v->ty.as<TensorTypeObj>() != nullptr) ||
        (v->ty.as<PtrTypeObj>() != nullptr);
    if (!is_ptr) {
      PrintType(v->ty, decl_stream);
      decl_stream << " " << vname;
    } else {
      auto scope_it = alloc_storage_scope_.find(v.get());
      if (scope_it != alloc_storage_scope_.end() &&
          scope_it->second.name() == "local.var") {
        auto it = handle_data_type_.find(v.get());
        PrimType elem_dtype = PrimType::Void();
        bool has_elem_dtype = false;
        if (it != handle_data_type_.end()) {
          elem_dtype = it->second;
          has_elem_dtype = true;
        } else if (const auto *tt = v->ty.as<TensorTypeObj>()) {
          elem_dtype = tt->dtype;
          has_elem_dtype = true;
        } else if (const auto *pt = v->ty.as<PtrTypeObj>()) {
          if (const auto *prim = pt->element_type.as<PrimTypeObj>()) {
            elem_dtype = ffi::GetRef<PrimType>(prim);
            has_elem_dtype = true;
          }
        }
        if ((has_elem_dtype && IsHandleLocalVar(v.get(), elem_dtype)) ||
            (!has_elem_dtype && IsHandleTaggedVar(v.get()))) {
          decl_stream << "__ubuf__ void*";
        } else if (has_elem_dtype) {
          PrintType(elem_dtype, decl_stream);
        } else {
          PrintType(v->ty, decl_stream);
        }
        decl_stream << " " << vname;
      } else {
        auto it = handle_data_type_.find(v.get());
        if (it == handle_data_type_.end()) {
          for (const auto &kv : handle_data_type_) {
            if (kv.first->name == v->name) {
              it = handle_data_type_.find(kv.first);
              break;
            }
          }
        }
        PrintStorageScope(GetPtrStorageScope(v.get()), decl_stream);
        if (it != handle_data_type_.end()) {
          PrintType(it->second, decl_stream);
          decl_stream << "* " << vname;
        } else if (const auto *tt = v->ty.as<TensorTypeObj>()) {
          PrintType(tt->dtype, decl_stream);
          decl_stream << "* " << vname;
        } else if (const auto *pt = v->ty.as<PtrTypeObj>()) {
          if (const auto *prim = pt->element_type.as<PrimTypeObj>()) {
            PrintType(ffi::GetRef<PrimType>(prim), decl_stream);
            decl_stream << "* " << vname;
          } else {
            decl_stream << "void* " << vname;
          }
        } else {
          decl_stream << "void* " << vname;
        }
      }
    }
  }
  decl_stream << ") {\n" << helper_body << "}\n\n";
}

void CodeGenTileLangAscend::Dispatch_(const RegionStmtObj *op) {
  struct DtypeTagsGuard {
    ffi::Map<Var, ffi::String> &ref;
    ffi::Map<Var, ffi::String> saved;
    bool active{false};
    ~DtypeTagsGuard() {
      if (active) {
        ref = std::move(saved);
      }
    }
  } dtype_tags_guard{dtype_tags_};
  if (op->attrs.defined()) {
    if (auto tags_val = op->attrs->dict.Get(tl::kDtypeTagsAttr)) {
      if (auto tags = tags_val.value().try_cast<ffi::Map<Var, ffi::String>>()) {
        dtype_tags_guard.saved = dtype_tags_;
        dtype_tags_guard.active = true;
        for (const auto &[k, v] : tags.value()) {
          dtype_tags_.Set(k, v);
        }
      }
    }
  }
  if (op->op.same_as(tl::region_op::code_block())) {
    std::string block_name = GetCodeBlockName(op);
    if (block_name == "CUBE") {
      if (kernel_mode_ == AscendKernelMode::kMix) {
        PrintIndent();
        stream << "if ASC_IS_AIC {\n";
        int scope = BeginScope();
        PrintStmt(op->body);
        EndScope(scope);
        PrintIndent();
        stream << "}\n";
      } else {
        PrintStmt(op->body);
      }
      return;
    }
    if (block_name == "VECTOR") {
      if (kernel_mode_ == AscendKernelMode::kMix) {
        PrintIndent();
        stream << "if ASC_IS_AIV {\n";
        int scope = BeginScope();
        if (mix_aiv_count_ == 1) {
          PrintIndent();
          stream << "if (asc_get_sub_block_id() == 0) {\n";
          int active_aiv_scope = BeginScope();
          PrintStmt(op->body);
          EndScope(active_aiv_scope);
          PrintIndent();
          stream << "}\n";
        } else {
          PrintStmt(op->body);
        }
        EndScope(scope);
        PrintIndent();
        stream << "}\n";
      } else {
        PrintStmt(op->body);
      }
      return;
    }
    if (block_name == "SIMD_VF") {
      if (!has_simd_inst_included_) {
        preamble_stream_ << "#include <tl_templates/ascend/simd_inst.h>\n";
        has_simd_inst_included_ = true;
      }
      auto captures = CollectVFCaptures(op);
      int64_t vf_idx = simdvf_helper_counter_++;
      if (op->attrs.defined()) {
        if (auto val = op->attrs->dict.Get("tl.vf_source_index")) {
          if (const auto *imm = val.value().as<IntImmObj>()) {
            vf_idx = tl::IntImmVal(imm);
          } else if (auto v = val.value().try_cast<int64_t>()) {
            vf_idx = *v;
          }
        }
      }
      // Unrolling can clone a VF region while preserving its source index.
      std::string helper_name = name_supply_->FreshName(
          current_function_name_ + "_simd_vf_" + std::to_string(vf_idx));
      EmitVFFunction(op, captures, helper_name, "__simd_vf__ inline void",
                     VFMode::kSimd);

      PrintIndent();
      stream << helper_name << "(";
      for (size_t i = 0; i < captures.size(); ++i) {
        if (i != 0)
          stream << ", ";
        auto it = var_idmap_.find(captures[i].get());
        stream << (it != var_idmap_.end()
                       ? it->second
                       : std::string(captures[i]->name));
      }
      stream << ");\n";
      return;
    }
    if (block_name == "SIMT_VF") {
      int64_t thread_x = 1, thread_y = 1, thread_z = 1;
      // Detect the threadIdx.{x,y,z} extents with a visitor rather than
      // assuming the launch_thread regions lead the block body. Earlier passes
      // (e.g. buffer allocation planning) may emit alloc_tensor/decl_tensor
      // statements before the thread bindings; a positional scan would then
      // miss them and wrongly fall back to a single thread.
      ffi::StructuralWalk<ffi::WalkOrder::kPostOrder>(
          op->body,
          [&](const RegionStmtObj *reg) -> ffi::Expected<ffi::WalkResult> {
            if (!reg->op.same_as(tirx::launch_thread_op()) ||
                reg->args.size() < 2U) {
              return ffi::WalkResult::Advance();
            }
            const auto *tag_imm = reg->args[0].as<StringImmObj>();
            const auto *ext_imm = reg->args[1].as<IntImmObj>();
            if (tag_imm == nullptr || ext_imm == nullptr) {
              return ffi::WalkResult::Advance();
            }
            int64_t ext = tl::IntImmVal(ext_imm);
            if (tag_imm->value == "threadIdx.x") {
              thread_x = ext;
            } else if (tag_imm->value == "threadIdx.y") {
              thread_y = ext;
            } else if (tag_imm->value == "threadIdx.z") {
              thread_z = ext;
            }
            return ffi::WalkResult::Advance();
          });

      auto captures = CollectVFCaptures(op);
      int64_t vf_idx = simtvf_helper_counter_++;
      if (op->attrs.defined()) {
        if (auto val = op->attrs->dict.Get("tl.vf_source_index")) {
          if (const auto *imm = val.value().as<IntImmObj>()) {
            vf_idx = tl::IntImmVal(imm);
          } else if (auto v = val.value().try_cast<int64_t>()) {
            vf_idx = *v;
          }
        }
      }
      // Unrolling can clone a VF region while preserving its source index.
      std::string helper_name = name_supply_->FreshName(
          current_function_name_ + "_simt_vf_" + std::to_string(vf_idx));

      int64_t total_threads = thread_x * thread_y * thread_z;
      std::string func_attrs = "__simt_vf__ ";
      if (total_threads > 0) {
        func_attrs +=
            "__launch_bounds__(" + std::to_string(total_threads) + ") ";
      }
      func_attrs += "inline void";
      EmitVFFunction(op, captures, helper_name, func_attrs, VFMode::kSimt);

      PrintIndent();
      stream << "asc_vf_call<" << helper_name << ">(cce::dim3(" << thread_x;
      if (thread_y > 1 || thread_z > 1) {
        stream << ", " << thread_y;
        if (thread_z > 1)
          stream << ", " << thread_z;
      }
      stream << ")";
      for (size_t i = 0; i < captures.size(); ++i) {
        auto it = var_idmap_.find(captures[i].get());
        stream << ", "
               << (it != var_idmap_.end()
                       ? it->second
                       : std::string(captures[i]->name));
      }
      stream << ");\n";
      return;
    }
    if (op->attrs.defined()) {
      if (op->attrs->dict.Get("tl.simdvf_scope").has_value() ||
          op->attrs->dict.Get("tl.simtvf_scope").has_value()) {
        PrintStmt(op->body);
        return;
      }
      if (auto val = op->attrs->dict.Get("pragma_unroll_factor");
          val.has_value() && !op->args.empty()) {
        if (const auto *loop_var = op->args[0].as<VarObj>()) {
          if (const auto *imm = val.value().as<IntImmObj>()) {
            unroll_factor_.insert_or_assign(GetRef<Var>(loop_var),
                                            GetRef<IntImm>(imm));
          } else if (auto factor = val.value().try_cast<int64_t>()) {
            unroll_factor_.insert_or_assign(
                GetRef<Var>(loop_var), IntImm(PrimType::Int(32), *factor));
          }
        }
      }
    }
    CodeGenTileLangCBase::Dispatch_(op);
    return;
  }

  if (op->op.same_as(tirx::launch_thread_op())) {
    ICHECK_GE(op->args.size(), 2U);
    ICHECK_GE(op->body_params.size(), 1U);
    std::string thread_tag =
        static_cast<std::string>(op->args[0].as_or_throw<StringImm>()->value);
    Var var = op->body_params[0].as_or_throw<Var>();
    if ((thread_tag == "threadIdx.x" || thread_tag == "threadIdx.y" ||
         thread_tag == "threadIdx.z") &&
        IsOutsideVF()) {
      this->PrintStmt(op->body);
      return;
    }
    if (thread_tag.find("threadIdx.") == std::string::npos &&
        thread_tag.find("blockIdx.") == std::string::npos) {
      PrintIndent();
      PrintType(var->ty, stream);
      stream << " " << AllocVarID(var.get()) << " = ";
      if (thread_tag == "cthread") {
        stream << "asc_get_sub_block_id()";
      } else {
        stream << "0";
      }
      stream << ";\n";
    } else if (thread_tag == "blockIdx.x") {
      var_idmap_[var.get()] = "block_idx";
    } else {
      var_idmap_[var.get()] = thread_tag;
    }
    this->PrintStmt(op->body);
    return;
  }

  if (op->op.same_as(tl::region_op::kernel_root()) && op->attrs.defined()) {
    if (auto opt = op->attrs->dict.Get(tl::attr::kLocalVarInit)) {
      if (auto map = opt.value().try_cast<ffi::Map<Var, PrimExpr>>()) {
        for (const auto &[k, v] : map.value()) {
          local_var_init_map_.Set(k, v);
        }
      }
    }
  }

  CodeGenTileLangCBase::Dispatch_(op);
}

void CodeGenTileLangAscend::Dispatch_(const prim::BroadcastObj *op,
                                       std::ostream &os) { // NOLINT(*)
  PrimType op_ty = op->ty.as_or_throw<PrimType>();
  auto lanes_opt = tl::AsConstInt(op->lanes);
  ICHECK(lanes_opt.has_value()) << "Broadcast lanes must be constant";
  int lanes = static_cast<int>(*lanes_opt);
  RejectGenericVectorInSimd("Broadcast", op_ty);

  // Keep casts outside broadcasts so the vector value is converted as a
  // whole. Besides avoiding target-specific Broadcast(Cast(Call)) patterns,
  // this lets vector casts use packed conversion intrinsics such as
  // float2 -> bfloat16x2.
  if (const auto *cast = op->value.as<prim::CastObj>()) {
    PrimExpr source = prim::Broadcast(cast->value, op->lanes);
    PrintExpr(prim::Cast(op_ty, source), os);
    return;
  }

  // Match CUDA codegen's stateful RNG vectorization: the loop vectorizer
  // leaves an opaque scalar RNG call under Broadcast, and target codegen
  // replaces the vector with one backend runtime call. Ascend's default 64-bit
  // vector width makes the FP32 case a float2.
  const CallObj *rng_call = op->value.as<CallObj>();
  if (rng_call != nullptr) {
    const CallObj *call = rng_call;
    PrimType call_ty = call->ty.as_or_throw<PrimType>();
    if (call->op.same_as(tl::rng_rand_float()) && (lanes == 2 || lanes == 4) &&
        call_ty.MatchesCode(DLDataTypeCode::kDLFloat) && call_ty.bits() == 32) {
      ICHECK_EQ(call->args.size(), 1);
      const auto *dist = call->args[0].as<StringImmObj>();
      ICHECK(dist != nullptr) << "Ascend RNG distribution must be constant";
      std::string dist_str(dist->value);
      if (dist_str == "uniform" || dist_str == "normal") {
        EmitPhiloxVectorFloat(os, dist_str, lanes);
        return;
      }
    }
  }

  if ((tl::IsIntType(op_ty) || tl::IsUIntType(op_ty)) && op_ty.bits() == 8) {
    auto p = tl::AsConstInt(op->value);
    if (p.has_value()) {
      if (lanes == 4) {
        // make_int8x4
        int64_t v = *p & 0xFF;
        v = (v << 24) | (v << 16) | (v << 8) | v;
        if (tl::IsUIntType(op_ty)) {
          os << "(uint)" << v;
        } else {
          os << "(int)" << v;
        }
        return;
      } else if (lanes == 32 && IsInsideSimtVF()) {
        // make_int8x32
        int64_t v = *p & 0xFF;
        v = (v << 24) | (v << 16) | (v << 8) | v;
        if (tl::IsUIntType(op_ty)) {
          os << "make_ulonglong4(" << v << ", " << v << ", " << v << ", " << v
             << ")";
        } else {
          os << "make_longlong4(" << v << ", " << v << ", " << v << ", " << v
             << ")";
        }
        return;
      }
    }
  }

  if (op_ty.MatchesElementType(DLDataTypeCode::kDLFloat, 32) &&
      op_ty.lanes() == 8) {
    std::string v = PrintExpr(op->value);
    os << "make_ulonglong4(";
    for (int i = 0; i < 4; ++i) {
      if (i != 0)
        os << ", ";
      os << "*(unsigned long long*)&make_float2(" << v << ", " << v << ")";
    }
    os << ')';
    return;
  }

  if ((tl::IsIntType(op_ty) || tl::IsUIntType(op_ty)) && op_ty.bits() == 4) {
    bool fail = false;
    auto p = tl::AsConstInt(op->value);
    ICHECK(p.has_value()) << "BroadcastObj " << GetRef<PrimExpr>(op)
                          << " value: " << op->value << " is not a constant";
    int64_t v = *p & 0xF;

    if (lanes == 4) {
      v = (v << 12) | (v << 8) | (v << 4) | v;
      if (tl::IsUIntType(op_ty)) {
        os << "(uint16_t)" << v;
      } else {
        os << "(int16_t)" << v;
      }
    } else {
      v = (v << 28) | (v << 24) | (v << 20) | (v << 16) | (v << 12) | (v << 8) |
          (v << 4) | v;
      if (lanes == 8) {
        if (tl::IsUIntType(op_ty)) {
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
          if (tl::IsUIntType(op_ty)) {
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

  // Legacy packed broadcast carriers do not denote addressable SIMT vectors,
  // so materialize them lane by lane.
  const bool is_packed_16 =
      (op_ty.MatchesElementType(DLDataTypeCode::kDLFloat, 16) ||
       op_ty.MatchesElementType(DLDataTypeCode::kDLBfloat, 16)) &&
      lanes <= 8 && lanes % 2 == 0;
  const bool is_packed_predicate =
      tl::IsBoolType(op_ty) && lanes > 4 && lanes <= 8 && lanes % 2 == 0;
  if (is_packed_16 || is_packed_predicate) {
    // Small FP16/BF16 vectors and wide predicates use uint carriers in
    // generated Ascend C. Materialize the carrier lane by lane instead of
    // relying on constructors whose argument count follows the carrier rather
    // than the logical lane count. Larger vectors are CCE SIMD registers and
    // must be produced by SIMD intrinsics such as vdup.
    TVM_FFI_ICHECK_LE(lanes, 8)
        << "Ascend packed Broadcast supports at most 8 lanes outside SIMD "
           "intrinsics, got "
        << op_ty;
    std::string result = name_supply_->FreshName("_");
    PrintIndent();
    PrintType(op_ty, stream);
    stream << ' ' << result << ";\n";
    SSAOperationScope ssa_scope(this);
    std::string value = SSAGetID(PrintExpr(op->value), op->value.ty());
    for (int i = 0; i < lanes; ++i) {
      PrintVecElemStore(result, op_ty, i, value);
    }
    os << result;
    return;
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

void CodeGenTileLangAscend::Dispatch_(const prim::RampObj *op,
                                       std::ostream &os) { // NOLINT(*)
  PrimType op_ty = op->ty.as_or_throw<PrimType>();
  auto lanes_opt = tl::AsConstInt(op->lanes);
  ICHECK(lanes_opt.has_value()) << "Ramp lanes must be constant";
  int lanes = static_cast<int>(*lanes_opt);
  ValidateGenericVectorType("Ramp", op_ty);
  os << "make_";
  PrintType(op_ty, os);
  os << '(';
  for (int i = 0; i < lanes; ++i) {
    if (i != 0) {
      os << ", ";
    }
    os << '(' << PrintExpr(op->base) << ")+(" << PrintExpr(op->stride) << '*'
       << i << ')';
  }
  os << ')';
}

std::string CodeGenTileLangAscend::ResolveSimdIntrinsicName_(
    const Call &call, const PrimType &result_dtype) const {
  const std::string op_name = call->op.as_or_throw<Op>()->name;
  const std::string intrinsic_name =
      op_name.substr(std::string(kSimdOpPrefix).size());

  // Both zeroing and merging calls use the same precision wrapper. Merging
  // calls are void, so their actual result dtype is supplied by the caller.
  if (intrinsic_name == "vdiv") {
    const bool is_f32 =
        result_dtype.MatchesElementType(DLDataTypeCode::kDLFloat, 32);
    const SfuPrecision prec = ResolveSfuPrecision(call, result_dtype,
                                                  (is_f32 && !enable_fast_math_)
                                                      ? SfuPrecision::kExact
                                                      : SfuPrecision::kHw);
    if (is_f32 && prec == SfuPrecision::kExact) {
      return "vdiv_0ulp_ftz_true";
    }
  } else if (intrinsic_name == "vexp" || intrinsic_name == "vln" ||
             intrinsic_name == "vsqrt") {
    const SfuPrecision prec =
        ResolveSfuPrecision(call, result_dtype, SfuPrecision::kHw);
    if (prec == SfuPrecision::kKeepSub) {
      const char *suffix =
          intrinsic_name == "vsqrt" ? "_0ulp_ftz_false" : "_1ulp_ftz_false";
      return intrinsic_name + suffix;
    }
  }
  return intrinsic_name;
}

void CodeGenTileLangAscend::PrintSimdCall_(const Call &call,
                                           size_t num_expr_args,
                                           std::ostream &os) {
  const PrimType result_dtype =
      call->ty.as<PrimType>().value_or(PrimType::Void());
  os << "simd_inst::" << ResolveSimdIntrinsicName_(call, result_dtype) << "(";
  for (size_t i = 0; i < call->args.size(); ++i) {
    if (i != 0) {
      os << ", ";
    }
    if (i < num_expr_args) {
      PrintExpr(call->args[i], os);
    } else {
      // Trailing arguments name control enums and must stay unquoted.
      os << call->args[i].as_or_throw<StringImm>()->value;
    }
  }
  os << ")";
}

bool CodeGenTileLangAscend::EmitSimdMergingCall(const CallObj *op,
                                                std::ostream &os) {
  std::string intrinsic_name;
  if (!IsSimdMergingCall(op, &intrinsic_name)) {
    return false;
  }

  ICHECK_GE(op->args.size(), 3)
      << "Legalized MODE_MERGING call must contain a destination, operands, "
         "and mode";
  const bool arg0_is_handle =
      op->args[0]->ty.as<PtrTypeObj>() != nullptr ||
      (op->args[0]->ty.as<PrimTypeObj>() != nullptr &&
       IsPrimHandle(op->args[0]->ty.as_or_throw<PrimType>()));
  ICHECK(arg0_is_handle)
      << "Legalized MODE_MERGING destination must be a pointer";
  PrimType dtype = op->args[1]->ty.as_or_throw<PrimType>();
  std::string resolved_name =
      ResolveSimdIntrinsicName_(GetRef<Call>(op), dtype);
  const auto *destination = op->args[0].as<CallObj>();
  auto extract_tvm_access_ptr_var = [](const Expr &arg) -> const VarObj * {
    if (const auto *var = arg.as<VarObj>()) {
      return var;
    }
    if (const auto *dcall = arg.as<CallObj>();
        dcall && dcall->op.same_as(tirx::tensor_data_ptr_op()) &&
        dcall->args.size() == 1U) {
      return dcall->args[0].as<VarObj>();
    }
    return nullptr;
  };
  const VarObj *dest_var = nullptr;
  if (destination != nullptr) {
    if ((destination->op.same_as(tirx::address_of_op()) ||
         destination->op.same_as(tl::access_ptr())) &&
        !destination->args.empty()) {
      if (const auto *load = destination->args[0].as<TensorLoadObj>()) {
        if (auto tv = load->source.as<TensorVar>()) {
          dest_var = tv.value().get();
        } else {
          dest_var = load->source.as<VarObj>();
        }
      } else if (const auto *var = destination->args[0].as<VarObj>()) {
        dest_var = var;
      }
    } else if (destination->op.same_as(tl::tvm_access_ptr()) &&
               destination->args.size() >= 2U) {
      dest_var = extract_tvm_access_ptr_var(destination->args[1]);
    }
  }
  if (intrinsic_name == "vdup") {
    // Scalar broadcast overloads are selected by the destination vector type.
    ICHECK(destination &&
           (((destination->op.same_as(tirx::address_of_op()) ||
              destination->op.same_as(tl::access_ptr())) &&
             !destination->args.empty()) ||
            (destination->op.same_as(tl::tvm_access_ptr()) &&
             destination->args.size() >= 3U)))
        << "Legalized MODE_MERGING vdup destination must be address_of, "
           "tl.access_ptr, or tl.tvm_access_ptr, got "
        << op->args[0];
    if (destination->op.same_as(tl::tvm_access_ptr())) {
      if (auto prim = destination->args[0]->ty.as<PrimType>()) {
        dtype = prim.value();
      } else if (dest_var != nullptr) {
        if (const auto *tt = dest_var->ty.as<TensorTypeObj>()) {
          dtype = tt->dtype;
        } else if (const auto *pt = dest_var->ty.as<PtrTypeObj>()) {
          dtype = pt->element_type.as_or_throw<PrimType>();
        } else {
          auto it = handle_data_type_.find(dest_var);
          ICHECK(it != handle_data_type_.end())
              << "Cannot infer vdup destination dtype from " << op->args[0];
          dtype = it->second;
        }
      } else {
        LOG(FATAL) << "Cannot infer vdup destination dtype from "
                   << op->args[0];
      }
    } else {
      dtype = destination->args[0]->ty.as_or_throw<PrimType>();
    }
  }

  // Use CCE merging for the validated overloads of these C API wrappers.
  // Explicit zeroing + select can cause predicate spills in masked updates.
  // Precision-specific SFU algorithms retain their software merging wrappers.
  static const std::unordered_set<std::string> kCapiMergingOps = {
      "vadd",  "vsub",  "vmul",  "vdiv",  "vabsdif", "vmax",  "vmin",  "vand",
      "vor",   "vxor",  "vshl",  "vshr",  "vln",     "vsqrt", "vabs",  "vneg",
      "vrelu", "vnot",  "vexp",  "vdup",  "vdupv",   "vmaxs", "vmins", "vmuls",
      "vshls", "vshrs", "vaxpy", "vcadd", "vcmax",   "vcmin"};
  const bool use_wrapper = resolved_name != intrinsic_name ||
                           (kCapiMergingOps.count(intrinsic_name) &&
                            !SupportsNativeSimdMerging(intrinsic_name, dtype));
  if (!use_wrapper && intrinsic_name == "vdupv") {
    resolved_name = "vdup";
  }
  auto is_local_var_buffer = [this](const VarObj *var) -> bool {
    if (var == nullptr) {
      return false;
    }
    auto scope_it = alloc_storage_scope_.find(var);
    if (scope_it != alloc_storage_scope_.end()) {
      return scope_it->second.name() == "local.var";
    }
    if (const auto *tt = var->ty.as<TensorTypeObj>()) {
      return tt->scope.name() == "local.var";
    }
    if (const auto *pt = var->ty.as<PtrTypeObj>()) {
      return pt->scope.name() == "local.var";
    }
    return false;
  };
  os << (use_wrapper ? "simd_inst::" : "::") << resolved_name << "(";
  if (is_local_var_buffer(dest_var)) {
    if (destination != nullptr &&
        destination->op.same_as(tl::tvm_access_ptr()) &&
        destination->args.size() >= 3U) {
      PrimExpr offset = destination->args[2].as_or_throw<PrimExpr>();
      ICHECK(tl::IsConstInt(offset, 0))
          << "local.var tvm_access_ptr expects zero offset, got " << offset;
    }
    os << GetVarID(dest_var);
  } else {
    os << "*(";
    PrintExpr(op->args[0], os);
    os << ")";
  }
  for (size_t i = 1; i < op->args.size(); ++i) {
    os << ", ";
    if (const auto *string_arg = op->args[i].as<StringImmObj>()) {
      os << string_arg->value;
    } else {
      PrintExpr(op->args[i], os);
    }
  }
  os << ")";
  return true;
}

void CodeGenTileLangAscend::EmitPhiloxVectorFloat(
    std::ostream &os, const std::string &distribution, int lanes) {
  ICHECK(IsInsideSimtVF())
      << "Ascend Philox vector RNG must be used inside T.SimtVF()";
  ICHECK(!ascend_rng_state_var_.empty())
      << "Ascend Philox vector RNG requires a preceding T.rng_init call";
  ICHECK(distribution == "uniform" || distribution == "normal")
      << "Unsupported Ascend vector RNG distribution: " << distribution;
  ICHECK(lanes == 2 || lanes == 4)
      << "Unsupported Ascend vector RNG width: " << lanes;
  os << "tl::philox_rand_" << distribution << lanes;
  os << "(&" << ascend_rng_state_var_ << ")";
}

void CodeGenTileLangAscend::EmitCApiCall_(
    const std::string &function_name,
    std::initializer_list<CApiArgument> arguments) {
  std::vector<std::string> rendered_arguments;
  rendered_arguments.reserve(arguments.size());
  for (const CApiArgument &argument : arguments) {
    rendered_arguments.push_back(argument.prefix + PrintExpr(argument.value) +
                                 argument.suffix);
  }

  PrintIndent();
  stream << function_name << "(";
  for (size_t i = 0; i < rendered_arguments.size(); ++i) {
    if (i != 0) {
      stream << ", ";
    }
    stream << rendered_arguments[i];
  }
  stream << ");\n";
}

void CodeGenTileLangAscend::EmitPipeBarrier_(const CallObj *op) {
  ICHECK_EQ(op->args.size(), 1)
      << "tl.ascend_pipe_barrier expects exactly 1 argument (pipe_t string)";
  const std::string pipe =
      GetStringImmArg(op, 0, "tl.ascend_pipe_barrier", "pipe");
  static const std::unordered_set<std::string> kValidPipes = {
      "PIPE_ALL",  "PIPE_V",    "PIPE_M", "PIPE_MTE1",
      "PIPE_MTE2", "PIPE_MTE3", "PIPE_S", "PIPE_FIX"};
  ICHECK(kValidPipes.count(pipe))
      << "Unsupported Ascend pipeline barrier: " << pipe;

  if (pipe == "PIPE_V") {
    return;
  }
  PrintIndent();
  if (pipe == "PIPE_ALL" || pipe == "PIPE_S") {
    stream << "asc_sync();\n";
  } else {
    stream << "asc_sync_pipe(" << pipe << ");\n";
  }
}

void CodeGenTileLangAscend::EmitHardEventSync_(const CallObj *op,
                                               bool notify) {
  const char *intrinsic = notify ? "tl.ascend_set_flag" : "tl.ascend_wait_flag";
  ICHECK_EQ(op->args.size(), 2)
      << intrinsic
      << " expects exactly 2 arguments (hard_event string, event_id)";
  const std::string hard_event =
      GetStringImmArg(op, 0, intrinsic, "hard_event");
  const PipePair pipes = GetPipePair(hard_event);
  const std::string event_id = PrintExpr(op->args[1]);

  PrintIndent();
  stream << (notify ? "asc_sync_notify(" : "asc_sync_wait(") << pipes.source
         << ", " << pipes.destination << ", static_cast<event_t>(" << event_id
         << "));\n";
}

void CodeGenTileLangAscend::EmitCrossCoreSync_(const CallObj *op,
                                               bool arrive) {
  const char *intrinsic = arrive ? "tl.ascend_cross_core_set_flag"
                                 : "tl.ascend_cross_core_wait_flag";
  ICHECK_EQ(op->args.size(), 3)
      << intrinsic
      << " expects exactly 3 arguments (mode_id int, pipe string, flag_id)";
  const int64_t mode_id = GetIntImmArg(op, 0, intrinsic, "mode_id");
  const char *scope = GetCrossCoreSyncScope(mode_id);
  const std::string pipe = GetStringImmArg(op, 1, intrinsic, "pipe");
  const std::string flag_id = PrintExpr(op->args[2]);

  PrintIndent();
  stream << "asc_sync_" << scope << (arrive ? "_arrive(" : "_wait(") << pipe
         << ", " << flag_id << ");\n";
}

void CodeGenTileLangAscend::EmitGmToUbufCopy_(const CallObj *op) {
  ICHECK_EQ(op->args.size(), 11)
      << "tl.ascend_copy_gm_to_ubuf expects exactly 11 arguments";

  // burstLen and stride use bytes; right_pad uses elements of the buffer dtype.
  std::string pointer_type = "uint8_t";
  const auto *right_pad = op->args[6].as<IntImmObj>();
  if (right_pad && tl::IntImmVal(right_pad) != 0) {
    ffi::Optional<PrimType> element_type;
    if (auto prim = op->args[0]->ty.as<PrimType>()) {
      if (!prim.value().IsVoid()) {
        element_type = prim.value();
      }
    } else if (const auto *ptr = op->args[0]->ty.as<PtrTypeObj>()) {
      if (auto elem_prim = ptr->element_type.as<PrimType>()) {
        if (!elem_prim.value().IsVoid()) {
          element_type = elem_prim.value();
        }
      }
    }
    if (const auto *call = op->args[0].as<CallObj>()) {
      if (!call->args.empty()) {
        if (auto arg_prim = call->args[0]->ty.as<PrimType>()) {
          if (!arg_prim.value().IsVoid()) {
            element_type = arg_prim.value();
          }
        }
      }
    }
    ICHECK(element_type.has_value())
        << "Cannot infer element type for Ascend padded GM->UB copy from "
        << op->args[0];
    const int bits = element_type.value().bits();
    ICHECK(bits == 8 || bits == 16 || bits == 32)
        << "Ascend padded GM->UB copy supports 8/16/32-bit elements, got "
        << bits;
    pointer_type = "uint" + std::to_string(bits) + "_t";
  }

  // IR arg 2 is sid, which asc_copy_gm2ub_align does not take.
  EmitCApiCall_("asc_copy_gm2ub_align",
                {{op->args[0], "(__ubuf__ " + pointer_type + "*)(", ")"},
                 {op->args[1], "(__gm__ " + pointer_type + "*)(", ")"},
                 {op->args[3]},
                 {op->args[4]},
                 {op->args[5]},
                 {op->args[6]},
                 {op->args[7]},
                 {op->args[8], "static_cast<asc_load_l2_cache_mode>(", ")"},
                 {op->args[9]},
                 {op->args[10]}});
}

void CodeGenTileLangAscend::EmitUbufToGmCopy_(const CallObj *op) {
  ICHECK_EQ(op->args.size(), 8)
      << "tl.ascend_copy_ubuf_to_gm expects exactly 8 arguments";

  // IR arg 2 is sid, which asc_copy_ub2gm_align does not take.
  EmitCApiCall_("asc_copy_ub2gm_align",
                {{op->args[0], "(__gm__ uint8_t*)(", ")"},
                 {op->args[1], "(__ubuf__ uint8_t*)(", ")"},
                 {op->args[3]},
                 {op->args[4]},
                 {op->args[5], "static_cast<asc_store_l2_cache_mode>(", ")"},
                 {op->args[6]},
                 {op->args[7]}});
}

void CodeGenTileLangAscend::EmitGmToL1Copy_(const CallObj *op) {
  ICHECK(op->args.size() == 12 || op->args.size() == 14)
      << "tl.ascend_copy_gm_to_cbuf expects 12 or 14 arguments";

  const bool use_dn2nz =
      GetIntImmArg(op, 9, "tl.ascend_copy_gm_to_cbuf", "transpose") != 0;
  const std::string nz_c0_stride = PrintExpr(op->args[10]);
  const std::string num_batches =
      op->args.size() == 14 ? PrintExpr(op->args[12]) : "1";
  const std::string batch_stride =
      op->args.size() == 14 ? PrintExpr(op->args[13]) : "0";
  PrintIndent();
  stream << "asc_set_gm2l1_nz_para(" << num_batches
         << ", 1, static_cast<uint16_t>(" << nz_c0_stride << "), "
         << batch_stride << ");\n";

  std::string destination_prefix;
  std::string source_prefix;
  std::string pointer_suffix;
  const std::string physical_dtype =
      GetStringImmArg(op, 11, "tl.ascend_copy_gm_to_cbuf", "physical_dtype");
  if (!physical_dtype.empty()) {
    destination_prefix = "(__cbuf__ " + physical_dtype + "*)(";
    source_prefix = "(__gm__ " + physical_dtype + "*)(";
    pointer_suffix = ")";
  }

  // IR args 2, 9, 10, and 11 configure lowering and are not DMA arguments.
  EmitCApiCall_(use_dn2nz ? "asc_copy_gm2l1_dn2nz" : "asc_copy_gm2l1_nd2nz",
                {{op->args[0], destination_prefix, pointer_suffix},
                 {op->args[1], source_prefix, pointer_suffix},
                 {op->args[3]},
                 {op->args[4], "static_cast<asc_load_l2_cache_mode>(", ")"},
                 {op->args[5]},
                 {op->args[6]},
                 {op->args[7]},
                 {op->args[8]}});
}

void CodeGenTileLangAscend::EmitL0cToUbufCopy_(const CallObj *op) {
  ICHECK_EQ(op->args.size(), 26)
      << "tl.ascend_copy_matrix_cc_to_ub expects exactly 26 arguments";

  PrintIndent();
  stream << "asc_set_l0c_copy_nz_para(1, 0, 0);\n";
  EmitCApiCall_("asc_copy_l0c2ub",
                {{op->args[0]},
                 {op->args[1]},
                 {op->args[3]},
                 {op->args[4]},
                 {op->args[5]},
                 {op->args[6]},
                 {op->args[8]},
                 {op->args[7], "static_cast<asc_dual_dst_mode>(", ")"},
                 {op->args[10], "static_cast<asc_unit_flag_mode>(", ")"},
                 {op->args[11], "static_cast<asc_quant_mode>(", ")"},
                 {op->args[12], "static_cast<asc_relu_pre_mode>(", ")"},
                 {op->args[13]},
                 {op->args[14]},
                 {op->args[25]},
                 {op->args[9]}});
}

void CodeGenTileLangAscend::EmitL0cToGmCopy_(const CallObj *op) {
  ICHECK_EQ(op->args.size(), 25)
      << "tl.ascend_copy_matrix_cc_to_gm expects exactly 25 arguments";

  PrintIndent();
  stream << "asc_set_l0c_copy_nz_para(1, 0, 0);\n";
  EmitCApiCall_("asc_copy_l0c2gm",
                {{op->args[0]},
                 {op->args[1]},
                 {op->args[3]},
                 {op->args[4]},
                 {op->args[5]},
                 {op->args[6]},
                 {op->args[7], "static_cast<asc_store_l2_cache_mode>(", ")"},
                 {op->args[9], "static_cast<asc_unit_flag_mode>(", ")"},
                 {op->args[10], "static_cast<asc_quant_mode>(", ")"},
                 {op->args[11], "static_cast<asc_relu_pre_mode>(", ")"},
                 {op->args[12]},
                 {op->args[13]},
                 {op->args[24]},
                 {op->args[8]}});
}

void CodeGenTileLangAscend::EmitSetCopyPadValue_(const CallObj *op) {
  ICHECK_EQ(op->args.size(), 1)
      << "tl.ascend_set_copy_pad_value expects exactly 1 argument";
  PrimType arg_ty = op->args[0]->ty.as_or_throw<PrimType>();
  const int bit_width = arg_ty.bits();
  ICHECK(bit_width == 8 || bit_width == 16 || bit_width == 32)
      << "Data type: " << arg_ty << " is not supported in ascend";

  const std::string value = PrintExpr(op->args[0]);
  const std::string target_value = name_supply_->FreshName("__asc_pad_val");
  PrintIndent();
  PrintType(arg_ty, stream);
  stream << " " << target_value << " = " << value << ";\n";

  PrintIndent();
  stream << "asc_set_copy_pad_val(*reinterpret_cast<uint" << bit_width
         << "_t*>(&" << target_value << "));\n";
}

void CodeGenTileLangAscend::EmitFillL1_(const CallObj *op) {
  constexpr const char *kIntrinsic = "tl.ascend_fill_l1";
  ICHECK_EQ(op->args.size(), 7) << kIntrinsic << " expects exactly 7 arguments";
  const int64_t fill_word_bits =
      GetIntImmArg(op, 6, kIntrinsic, "fill_word_bits");
  ICHECK(fill_word_bits == 16 || fill_word_bits == 32)
      << kIntrinsic << " fill_word_bits must be 16 or 32";

  std::vector<std::string> arguments;
  arguments.reserve(6);
  for (size_t i = 0; i < 6; ++i) {
    arguments.push_back(PrintExpr(op->args[i]));
  }

  PrintIndent();
  stream << "asc_fill_l1((__cbuf__ uint" << fill_word_bits
         << "_t*)((__cbuf__ uint8_t*)" << arguments[0] << " + " << arguments[1]
         << "), (uint32_t)(" << arguments[2]
         << "), { .repeat = static_cast<uint64_t>(" << arguments[3]
         << "), .blk_num = static_cast<uint64_t>(" << arguments[4]
         << "), .dst_gap = static_cast<uint64_t>(" << arguments[5] << ")});\n";
}

void CodeGenTileLangAscend::EmitL1ToL0Copy_(const CallObj *op, bool is_l0a) {
  const char *intrinsic =
      is_l0a ? "tl.ascend_load_cbuf_to_ca" : "tl.ascend_load_cbuf_to_cb";
  ICHECK_EQ(op->args.size(), 9)
      << intrinsic << " expects exactly 9 arguments, got " << op->args.size();

  const bool is_transpose = GetIntImmArg(op, 8, intrinsic, "transpose") == 1;
  const char *function_name =
      is_transpose
          ? (is_l0a ? "asc_copy_l12l0a_transpose" : "asc_copy_l12l0b_transpose")
          : (is_l0a ? "asc_copy_l12l0a" : "asc_copy_l12l0b");
  EmitCApiCall_(function_name, {{op->args[0]},
                                {op->args[1]},
                                {op->args[2]},
                                {op->args[3]},
                                {op->args[4]},
                                {op->args[5]},
                                {op->args[6]},
                                {op->args[7]}});
}

void CodeGenTileLangAscend::EmitMxSfLoad_(const CallObj *op, bool is_l0a) {
  const char *intrinsic =
      is_l0a ? "tl.ascend_load_ca_sf" : "tl.ascend_load_cb_sf";
  ICHECK_EQ(op->args.size(), 8)
      << intrinsic << " expects exactly 8 arguments, got " << op->args.size();

  // The MX destination is the DATA tile's address in 16-byte units; the
  // scale source must be viewed in its physical E8M0 representation.
  EmitCApiCall_(is_l0a ? "asc_copy_l12l0a_mx" : "asc_copy_l12l0b_mx",
                {{op->args[0], "(uint64_t)(uintptr_t)(", ") / 16"},
                 {op->args[1], "(__cbuf__ fp8_e8m0_t*)(", ")"},
                 {op->args[2]},
                 {op->args[3]},
                 {op->args[4]},
                 {op->args[5]},
                 {op->args[6]},
                 {op->args[7]}});
}

void CodeGenTileLangAscend::EmitUbufToL1Copy_(const CallObj *op) {
  ICHECK_EQ(op->args.size(), 7)
      << "tl.ascend_copy_ubuf_to_cbuf expects exactly 7 arguments";

  // IR arg 2 is sub_blockid, which asc_copy_ub2l1 does not take.
  EmitCApiCall_("asc_copy_ub2l1", {{op->args[0], "(__cbuf__ void*)(", ")"},
                                   {op->args[1], "(__ubuf__ void*)(", ")"},
                                   {op->args[3]},
                                   {op->args[4]},
                                   {op->args[5]},
                                   {op->args[6]}});
}

void CodeGenTileLangAscend::EmitNd2NzScatter_(const CallObj *op) {
  auto geometry = tl::ParseNd2NzGeometry(op, true);
  if (geometry.Empty())
    return;
  int64_t rows = geometry.rows, cols = geometry.cols;
  const std::string src_dtype =
      GetStringImmArg(op, 5, "tl.ascend_nd2nz_scatter", "src_dtype");
  const std::string dst_dtype =
      GetStringImmArg(op, 6, "tl.ascend_nd2nz_scatter", "dst_dtype");

  std::ostringstream function_name;
  function_name << (IsInsideSimdVF() ? "ascend_nd2nz_scatter_callee"
                                     : "ascend_nd2nz_scatter")
                << "<" << rows << ", " << cols << ", " << geometry.dst_pitch
                << ", " << src_dtype << ", " << dst_dtype << ">";
  EmitCApiCall_(function_name.str(),
                {{op->args[0], "(__ubuf__ " + src_dtype + "*)(", ")"},
                 {op->args[1], "(__ubuf__ " + dst_dtype + "*)(", ")"}});
}

void CodeGenTileLangAscend::EmitNd2NzPostCopy_(const CallObj *op) {
  auto geometry = tl::ParseNd2NzGeometry(op, false);
  if (geometry.Empty())
    return;
  const int64_t burst_num = geometry.Bursts();
  const int64_t burst_len = geometry.rows;
  const int64_t source_gap = geometry.src_pitch - geometry.rows;
  const int64_t destination_gap = geometry.dst_pitch - geometry.rows;
  const std::string destination = PrintExpr(op->args[0]);
  const std::string source = PrintExpr(op->args[1]);

  PrintIndent();
  stream << "asc_copy_ub2l1((__cbuf__ void*)(" << destination
         << "), (__ubuf__ void*)(" << source << "), " << burst_num << ", "
         << burst_len << ", " << source_gap << ", " << destination_gap
         << ");\n";
}

void CodeGenTileLangAscend::EmitMad_(const CallObj *op, bool is_mx) {
  const char *intrinsic = is_mx ? "tl.ascend_mad_mx" : "tl.ascend_mad";
  ICHECK_EQ(op->args.size(), 10)
      << intrinsic << " expects exactly 10 arguments";
  EmitCApiCall_(is_mx ? "asc_mmad_mx" : "asc_mmad", {{op->args[0]},
                                                     {op->args[1]},
                                                     {op->args[2]},
                                                     {op->args[3]},
                                                     {op->args[4]},
                                                     {op->args[5]},
                                                     {op->args[6]},
                                                     {op->args[7]},
                                                     {op->args[8]},
                                                     {op->args[9]}});
}

void CodeGenTileLangAscend::EmitGemmL1_(const CallObj *op) {
  constexpr const char *kIntrinsic = "tl.ascend_gemm_l1";
  ICHECK_EQ(op->args.size(), 12)
      << kIntrinsic << " expects exactly 12 arguments";
  const int64_t m = GetIntImmArg(op, 3, kIntrinsic, "M");
  const int64_t k = GetIntImmArg(op, 4, kIntrinsic, "K");
  const int64_t n = GetIntImmArg(op, 5, kIntrinsic, "N");
  const int64_t tile_k_sub = GetIntImmArg(op, 6, kIntrinsic, "tile_k_sub");
  const bool transpose_b = GetIntImmArg(op, 7, kIntrinsic, "transpose_b") != 0;
  const std::string dtype = GetStringImmArg(op, 9, kIntrinsic, "dtype");

  std::ostringstream function_name;
  function_name << "ascend_gemm_l1<" << m << ", " << k << ", " << n << ", "
                << tile_k_sub << ", " << (transpose_b ? "true" : "false")
                << ", " << dtype << ">";
  EmitCApiCall_(function_name.str(), {{op->args[0]},
                                      {op->args[1]},
                                      {op->args[2]},
                                      {op->args[8]},
                                      {op->args[10]},
                                      {op->args[11]}});
}

void CodeGenTileLangAscend::EmitBlockscaledGemmL1_(const CallObj *op) {
  constexpr const char *kIntrinsic = "tl.ascend_blockscaled_gemm_l1";
  ICHECK_EQ(op->args.size(), 18)
      << kIntrinsic << " expects exactly 18 arguments";
  const int64_t m = GetIntImmArg(op, 5, kIntrinsic, "M");
  const int64_t k = GetIntImmArg(op, 6, kIntrinsic, "K");
  const int64_t n = GetIntImmArg(op, 7, kIntrinsic, "N");
  const int64_t tile_k_sub = GetIntImmArg(op, 8, kIntrinsic, "tile_k_sub");
  const bool transpose_b = GetIntImmArg(op, 9, kIntrinsic, "transpose_b") != 0;
  const std::string input_dtype =
      GetStringImmArg(op, 11, kIntrinsic, "input_dtype");
  const std::string scale_dtype =
      GetStringImmArg(op, 12, kIntrinsic, "scale_dtype");
  const std::string accumulator_dtype =
      GetStringImmArg(op, 13, kIntrinsic, "accumulator_dtype");
  const int64_t scale_nz_stride =
      GetIntImmArg(op, 16, kIntrinsic, "scale_nz_stride");

  std::ostringstream function_name;
  function_name << "ascend_blockscaled_gemm_l1<" << m << ", " << k << ", " << n
                << ", " << tile_k_sub << ", "
                << (transpose_b ? "true" : "false") << ", " << scale_nz_stride
                << ", " << input_dtype << ", " << scale_dtype << ", "
                << accumulator_dtype << ">";
  EmitCApiCall_(function_name.str(),
                {{op->args[0]},
                 {op->args[1]},
                 {op->args[2]},
                 {op->args[3], "(__cbuf__ " + scale_dtype + "*)(", ")"},
                 {op->args[4], "(__cbuf__ " + scale_dtype + "*)(", ")"},
                 {op->args[10]},
                 {op->args[14]},
                 {op->args[15]},
                 {op->args[17]}});
}

bool CodeGenTileLangAscend::EmitAscendMemoryCall_(const CallObj *op) {
  if (op->op.same_as(tl::ascend_copy_gm_to_ubuf())) {
    EmitGmToUbufCopy_(op);
  } else if (op->op.same_as(tl::ascend_set_copy_pad_value())) {
    EmitSetCopyPadValue_(op);
  } else if (op->op.same_as(tl::ascend_copy_ubuf_to_gm())) {
    EmitUbufToGmCopy_(op);
  } else if (op->op.same_as(tl::ascend_copy_gm_to_cbuf())) {
    EmitGmToL1Copy_(op);
  } else if (op->op.same_as(tl::ascend_fill_l1())) {
    EmitFillL1_(op);
  } else if (op->op.same_as(tl::ascend_load_cbuf_to_ca()) ||
             op->op.same_as(tl::ascend_load_cbuf_to_cb())) {
    EmitL1ToL0Copy_(op, op->op.same_as(tl::ascend_load_cbuf_to_ca()));
  } else if (op->op.same_as(tl::ascend_load_ca_sf()) ||
             op->op.same_as(tl::ascend_load_cb_sf())) {
    EmitMxSfLoad_(op, op->op.same_as(tl::ascend_load_ca_sf()));
  } else if (op->op.same_as(tl::ascend_copy_matrix_cc_to_ub())) {
    EmitL0cToUbufCopy_(op);
  } else if (op->op.same_as(tl::ascend_copy_matrix_cc_to_gm())) {
    EmitL0cToGmCopy_(op);
  } else if (op->op.same_as(tl::ascend_copy_ubuf_to_cbuf())) {
    EmitUbufToL1Copy_(op);
  } else if (op->op.same_as(tl::ascend_nd2nz_scatter())) {
    EmitNd2NzScatter_(op);
  } else if (op->op.same_as(tl::ascend_nd2nz_post_copy())) {
    EmitNd2NzPostCopy_(op);
  } else if (op->op.same_as(tl::ascend_mad()) ||
             op->op.same_as(tl::ascend_mad_mx())) {
    EmitMad_(op, op->op.same_as(tl::ascend_mad_mx()));
  } else if (op->op.same_as(tl::ascend_gemm_l1())) {
    EmitGemmL1_(op);
  } else if (op->op.same_as(tl::ascend_blockscaled_gemm_l1())) {
    EmitBlockscaledGemmL1_(op);
  } else {
    return false;
  }
  return true;
}

void CodeGenTileLangAscend::Dispatch_(const prim::BitwiseNotObj *op,
                                       std::ostream &os) {
  PrimType op_ty = op->ty.as_or_throw<PrimType>();
  if (op_ty.lanes() > 1) {
    RejectGenericVectorInSimd("bitwise Not", op_ty);
    if (tl::IsBoolType(op_ty) && op_ty.lanes() <= 8) {
      EmitSimtVectorPredicateNot(op->a, op_ty, os);
      return;
    }
  }
  CodeGenC::Dispatch_(op, os);
}

void CodeGenTileLangAscend::Dispatch_(const CallObj *op, std::ostream &os) {
  std::string simd_op_name;
  if (IsSimdOp(op, &simd_op_name)) {
    if (!IsInsideSimdVF()) {
      LOG(FATAL) << simd_op_name << " can only be emitted inside SimdVF";
    }
  }
  if (op->op.same_as(tl::tl_cast_op())) {
    ICHECK_GE(op->args.size(), 1U);
    EmitCast_(op->args[0].as_or_throw<PrimExpr>(),
              op->ty.as_or_throw<PrimType>(), os);
    return;
  }
  if (EmitSimdMergingCall(op, os)) {
    return;
  }
  if (EmitAscendMemoryCall_(op)) {
    return;
  }
  if (op->op.same_as(tirx::reinterpret_op())) {
    if (const auto *ptr_ty = op->ty.as<PtrTypeObj>()) {
      const auto *elem_prim = ptr_ty->element_type.as<PrimTypeObj>();
      if (elem_prim != nullptr &&
          ffi::GetRef<PrimType>(elem_prim).IsVoid() &&
          ptr_ty->scope.name() == "global" && op->args.size() == 1U) {
        if (const auto *load = op->args[0].as<TensorLoadObj>()) {
          if (const auto *buf_var = load->source.as<VarObj>();
              IsHandleTaggedVar(buf_var) ||
              (load->ty.as<PrimTypeObj>() != nullptr &&
               IsPrimHandle(load->ty.as_or_throw<PrimType>()))) {
            PrintExpr(op->args[0], os);
            return;
          }
        }
      }
    }
    SSAOperationScope ssa_scope(this);
    CodeGenC::Dispatch_(op, os);
    return;
  }
  if (op->op.same_as(tl::device_assert())) {
    ICHECK_EQ(op->args.size(), 1)
        << "tl.device_assert expects exactly 1 argument (condition)";
    this->PrintIndent();
    this->stream << "device_assert(" << PrintExpr(op->args[0]) << ");\n";
  } else if (op->op.same_as(tl::device_assert_with_msg())) {
    ICHECK_EQ(op->args.size(), 2)
        << "tl.device_assert_with_msg expects exactly 2 arguments "
           "(condition, msg)";
    this->PrintIndent();
    this->stream << "device_assert_with_msg(" << PrintExpr(op->args[0]) << ", "
                 << PrintExpr(op->args[1]) << ");\n";
  } else if (op->op.same_as(tl::ascend_pipe_barrier())) {
    EmitPipeBarrier_(op);
  } else if (op->op.same_as(tl::ascend_set_flag()) ||
             op->op.same_as(tl::ascend_wait_flag())) {
    EmitHardEventSync_(op, op->op.same_as(tl::ascend_set_flag()));
  } else if (op->op.same_as(tl::ascend_threadfence())) {
    ICHECK_EQ(op->args.size(), 0)
        << "tl.ascend_threadfence expects 0 arguments";
    this->PrintIndent();
    this->stream << "asc_threadfence();\n";
  } else if (op->op.same_as(tl::sync_warp())) {
    ICHECK_LE(op->args.size(), 1U)
        << "tl.sync_warp expects an optional lane mask";
    if (op->args.empty()) {
      this->PrintIndent();
      this->stream << "cooperative_groups::coalesced_threads().sync();\n";
    } else {
      // coalesced_threads() captures the active lanes at the call site. Enter
      // the branch only for named lanes so the resulting group matches mask.
      std::string mask = this->PrintExpr(op->args[0]);
      this->PrintIndent();
      this->stream << "if (((static_cast<uint32_t>(" << mask
                   << ") >> laneid()) & 1U) != 0U) { "
                      "cooperative_groups::coalesced_threads().sync(); }\n";
    }
  } else if (op->op.same_as(tl::ballot_sync())) {
    ICHECK_EQ(op->args.size(), 2U)
        << "tl.ballot_sync expects <mask, predicate>.";
    os << "((uint64_t)(asc_ballot(";
    PrintExpr(op->args[1], os);
    os << ") & static_cast<uint32_t>(";
    PrintExpr(op->args[0], os);
    os << ")))";
  } else if (op->op.same_as(tl::ballot())) {
    ICHECK_EQ(op->args.size(), 1U) << "tl.ballot expects <predicate>.";
    os << "((uint64_t)asc_ballot(";
    PrintExpr(op->args[0], os);
    os << "))";
  } else if (op->op.same_as(tl::activemask())) {
    ICHECK(op->args.empty()) << "tl.activemask takes no arguments.";
    os << "((uint64_t)asc_activemask())";
  } else if (op->op.same_as(tl::ascend_get_buf())) {
    ICHECK_EQ(op->args.size(), 3)
        << "tl.ascend_get_buf expects exactly 3 arguments "
           "(pipe string, buf_id, mode)";
    std::string pipe_str =
        static_cast<std::string>(op->args[0].as_or_throw<StringImm>()->value);
    int64_t mode = tl::IntImmVal(op->args[2].as_or_throw<IntImm>());
    this->PrintIndent();
    this->stream << "asc_lock(" << pipe_str << ", ";
    this->PrintExpr(op->args[1], this->stream);
    // ASC_LOCK_BLOCK is the C API default; emit it explicitly for readability.
    this->stream << (mode ? ", ASC_LOCK_NON_BLOCK" : ", ASC_LOCK_BLOCK");
    this->stream << ");\n";
  } else if (op->op.same_as(tl::ascend_rls_buf())) {
    ICHECK_EQ(op->args.size(), 3)
        << "tl.ascend_rls_buf expects exactly 3 arguments "
           "(pipe string, buf_id, mode)";
    std::string pipe_str =
        static_cast<std::string>(op->args[0].as_or_throw<StringImm>()->value);
    int64_t mode = tl::IntImmVal(op->args[2].as_or_throw<IntImm>());
    this->PrintIndent();
    this->stream << "asc_unlock(" << pipe_str << ", ";
    this->PrintExpr(op->args[1], this->stream);

    // ASC_LOCK_BLOCK is the C API default; emit it explicitly for readability.
    this->stream << (mode ? ", ASC_LOCK_NON_BLOCK" : ", ASC_LOCK_BLOCK");
    this->stream << ");\n";
  } else if (op->op.same_as(tl::ascend_set_hf32_mode())) {
    ICHECK_EQ(op->args.size(), 1)
        << "tl.ascend_set_hf32_mode expects exactly 1 argument (mode_int)";
    int64_t mode = tl::IntImmVal(op->args[0].as_or_throw<IntImm>());
    this->PrintIndent();
    if (mode == 0) {
      this->stream << "asc_disable_hf32();\n";
    } else {
      this->stream << "asc_enable_hf32();\n";
      this->PrintIndent();
      this->stream << "asc_set_hf32_round_mode("
                   << (mode == 1 ? "asc_hf32_round_mode::NEAREST_AWAY"
                                 : "asc_hf32_round_mode::NEAREST_EVEN")
                   << ");\n";
    }
  } else if (op->op.same_as(tl::ascend_set_mmad_direction())) {
    ICHECK_EQ(op->args.size(), 1);
    const auto *direction = op->args[0].as<StringImmObj>();
    ICHECK(direction && (direction->value == "m" || direction->value == "n"))
        << "tl.ascend_set_mmad_direction expects 'm' or 'n'";
    this->PrintIndent();
    this->stream << "asc_set_mmad_direction_" << direction->value << "();\n";
  } else if (op->op.same_as(tl::ascend_set_atomic())) {
    ICHECK_EQ(op->args.size(), 2)
        << "tl.ascend_set_atomic expects 2 arguments (op_str, typed_zero)";
    std::string atomic_op =
        static_cast<std::string>(op->args[0].as_or_throw<StringImm>()->value);
    const char *fn = atomic_op == "max"   ? "asc_set_atomic_max"
                     : atomic_op == "min" ? "asc_set_atomic_min"
                                          : "asc_set_atomic_add";
    ICHECK(atomic_op == "add" || atomic_op == "max" || atomic_op == "min")
        << "tl.ascend_set_atomic op must be add/max/min, got " << atomic_op;

    PrimType atomic_dtype = op->args[1]->ty.as_or_throw<PrimType>();
    bool supported_dtype =
        atomic_dtype.MatchesElementType(DLDataTypeCode::kDLBfloat, 16) ||
        (atomic_dtype.MatchesCode(DLDataTypeCode::kDLFloat) &&
         (atomic_dtype.bits() == 16 || atomic_dtype.bits() == 32)) ||
        (tl::IsIntType(atomic_dtype) &&
         (atomic_dtype.bits() == 8 || atomic_dtype.bits() == 16 ||
          atomic_dtype.bits() == 32));
    ICHECK(supported_dtype)
        << "Ascend atomic does not support data type: " << atomic_dtype;

    this->PrintIndent();
    this->stream << fn;
    if (atomic_dtype.MatchesElementType(DLDataTypeCode::kDLBfloat, 16)) {
      this->stream << "_bfloat";
    } else if (atomic_dtype.MatchesElementType(DLDataTypeCode::kDLFloat, 16)) {
      this->stream << "_float16";
    } else if (atomic_dtype.MatchesElementType(DLDataTypeCode::kDLFloat, 32)) {
      this->stream << "_float";
    } else if (tl::IsIntType(atomic_dtype) && atomic_dtype.bits() == 8) {
      this->stream << "_int8";
    } else if (tl::IsIntType(atomic_dtype) && atomic_dtype.bits() == 16) {
      this->stream << "_int16";
    } else if (tl::IsIntType(atomic_dtype) && atomic_dtype.bits() == 32) {
      this->stream << "_int32";
    }

    this->stream << "();\n";
  } else if (op->op.same_as(tl::ascend_set_atomic_none())) {
    ICHECK_EQ(op->args.size(), 0)
        << "tl.ascend_set_atomic_none expects no arguments";
    this->PrintIndent();
    this->stream << "asc_set_atomic_none();\n";
  } else if (op->op.same_as(tl::warp_reduce_sum()) ||
             op->op.same_as(tl::warp_reduce_max()) ||
             op->op.same_as(tl::warp_reduce_min())) {
    ICHECK_EQ(op->args.size(), 1U)
        << "Ascend hardware warp reduction expects exactly one argument";
    PrimType dtype = op->args[0]->ty.as_or_throw<PrimType>();
    ICHECK(IsAscendWarpReduceDType(dtype))
        << "Ascend hardware warp reduction supports only scalar float16, "
           "float32, int32, and uint32 values, but got "
        << dtype;
    const char *intrinsic =
        op->op.same_as(tl::warp_reduce_sum())
            ? "asc_reduce_add"
            : (op->op.same_as(tl::warp_reduce_max()) ? "asc_reduce_max"
                                                     : "asc_reduce_min");
    os << intrinsic << "(" << PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::ascend_cross_core_set_flag()) ||
             op->op.same_as(tl::ascend_cross_core_wait_flag())) {
    EmitCrossCoreSync_(op, op->op.same_as(tl::ascend_cross_core_set_flag()));
  } else if (op->op.same_as(tirx::address_of_op()) ||
             op->op.same_as(tl::access_ptr())) {
    const bool is_access_ptr = op->op.same_as(tl::access_ptr());
    ICHECK_EQ(op->args.size(), is_access_ptr ? 3U : 1U);
    if (const auto *load = op->args[0].as<TensorLoadObj>()) {
      TensorVar buf = load->source.as_or_throw<TensorVar>();
      const VarObj *buf_var = buf.get();
      PrimType load_dtype = load->ty.as_or_throw<PrimType>();
      runtime::MemoryScope mem_scope = GetPtrStorageScope(buf_var);
      std::string scope(mem_scope.name());
      bool is_local_var = (scope == "local.var");
      bool needs_ptr_arith = (scope.find("l0") != std::string::npos ||
                              scope.find("l1") != std::string::npos);
      // SimdVF: `local` vector-register array (alloc_local). access_ptr
      // lowering expands the 64-lane element access into a Ramp index; recover
      // the element index (ramp base / lanes) and take the address of that
      // register slot.
      bool is_local_vreg = IsInsideSimdVF() && scope == "local" &&
                           load->indices.size() == 1 &&
                           load->indices[0].ty().lanes() > 1;
      // Packed fp4 (float4_e2m1fnx2) held in GM/UBuf: emitted as the 1-byte
      // `float4_e2m1x2_t`. Handle only after the local-vreg / L0-L1 cases,
      // since a fp4 SIMD register slot must still use the register-index
      // addressing below.
      bool is_fp4_ptr = IsFloat4Type(load_dtype) && load->indices.size() == 1 &&
                        !is_local_var && !is_local_vreg && !needs_ptr_arith;
      if (is_local_var) {
        os << "(&(" << GetVarID(buf_var) << "))";
      } else if (is_local_vreg) {
        PrimExpr index = load->indices[0];
        ValidateSimdVectorType(load_dtype,
                               "SimdVF local register array element");
        int lanes = index.ty().lanes();
        auto ramp = ExtractLinearRamp(index, analyzer_);
        PrimExpr base =
            ramp.has_value()
                ? ramp->lane_index(0)
                : ExtractBroadcastScalar(index, lanes).value_or(index);
        PrimExpr elem_idx = analyzer_.Simplify(
            tvm::floordiv(base, tl::MakeConst(base.ty(), lanes)));
        os << "(&(" << GetVarID(buf_var) << "[";
        PrintExpr(elem_idx, os);
        os << "]))";
      } else if (needs_ptr_arith) {
        os << "((";
        PrintStorageScope(mem_scope, os);
        PrintType(load_dtype, os);
        os << "*)" << GetVarID(buf_var);
        if (load->indices.size() == 1) {
          PrimExpr idx = load->indices[0];
          // LowerIntrin represents an fp4x2 access as a 2-lane Ramp and scales
          // its packed-byte offset by the lane count.  L0/L1 pointers need the
          // same scalar-byte recovery as GM/UB pointers below; otherwise this
          // prints invalid pointer arithmetic such as `ptr + int2(...)`.
          if (IsFloat4Type(load_dtype) && idx.ty().lanes() > 1) {
            auto ramp = ExtractLinearRamp(idx, analyzer_);
            ICHECK(ramp.has_value())
                << "Expected a Ramp index for packed fp4 L0/L1 access, got "
                << idx;
            PrimExpr base = ramp->lane_index(0);
            idx = analyzer_.Simplify(
                tvm::floordiv(base, tl::MakeConst(base.ty(), ramp->lanes)));
          }
          if (!prim::IsZero(idx)) {
            os << " + ";
            PrintExpr(idx, os);
          }
        }
        os << ")";
      } else if (is_fp4_ptr) {
        // Packed fp4 (float4_e2m1fnx2): the tvm_access_ptr lowering scaled the
        // offset by lanes and wrapped a Ramp (treating the packed pair as a
        // 2-wide vector). Recover the scalar byte index (ramp base / lanes) and
        // emit a plain 1-byte pointer
        // `(&(((scope float4_e2m1x2_t*)var)[byte]))`.
        PrimExpr index = load->indices[0];
        int lanes = index.ty().lanes();
        auto ramp = ExtractLinearRamp(index, analyzer_);
        PrimExpr base =
            ramp.has_value()
                ? ramp->lane_index(0)
                : ExtractBroadcastScalar(index, lanes).value_or(index);
        PrimExpr byte_idx =
            lanes > 1 ? analyzer_.Simplify(tvm::floordiv(
                            base, tl::MakeConst(base.ty(), lanes)))
                      : base;
        os << "(&(((";
        PrintStorageScope(mem_scope, os);
        os << "float4_e2m1x2_t*)" << GetVarID(buf_var) << ")[";
        PrintExpr(byte_idx, os);
        os << "]))";
      } else if (is_access_ptr) {
        Call addr_call(op->ty, tirx::address_of_op(), {op->args[0]}, op->attrs,
                       op->ty_args, op->loc);
        CodeGenC::Dispatch_(addr_call.get(), os);
      } else {
        CodeGenC::Dispatch_(op, os);
      }
    } else {
      ICHECK(!is_access_ptr)
          << "tl.access_ptr expects TensorLoad as args[0], got " << op->args[0];
      CodeGenC::Dispatch_(op, os);
    }
  } else if (op->op.same_as(tl::tvm_access_ptr())) {
    ICHECK_EQ(op->args.size(), 5U);
    const VarObj *buffer_var = op->args[1].as<VarObj>();
    if (const auto *dcall = op->args[1].as<CallObj>();
        dcall && dcall->op.same_as(tirx::tensor_data_ptr_op()) &&
        dcall->args.size() == 1U) {
      buffer_var = dcall->args[0].as<VarObj>();
    }
    if (buffer_var != nullptr) {
      auto scope_it = alloc_storage_scope_.find(buffer_var);
      const bool is_local_var =
          (scope_it != alloc_storage_scope_.end() &&
           scope_it->second.name() == "local.var") ||
          (buffer_var->ty.as<TensorTypeObj>() != nullptr &&
           buffer_var->ty.as<TensorTypeObj>()->scope.name() == "local.var") ||
          (buffer_var->ty.as<PtrTypeObj>() != nullptr &&
           buffer_var->ty.as<PtrTypeObj>()->scope.name() == "local.var");
      if (is_local_var) {
        PrimExpr offset = op->args[2].as_or_throw<PrimExpr>();
        ICHECK(tl::IsConstInt(offset, 0))
            << "local.var tvm_access_ptr expects zero offset, got " << offset;
        os << "(&(" << GetVarID(buffer_var) << "))";
        return;
      }
    }
    CodeGenC::Dispatch_(op, os);
  }
  // --- Scalar GM dcache bypass intrinsics ---
  else if (op->op.same_as(tl::ascend_read_gm_bypass_dcache())) {
    // ascend_read_gm_bypass_dcache(address_of(TensorLoad))
    ICHECK_EQ(op->args.size(), 1);
    const auto *addr = op->args[0].as<CallObj>();
    ICHECK(addr && addr->op.same_as(tirx::address_of_op()));
    const auto *load = addr->args[0].as<TensorLoadObj>();
    ICHECK(load && load->indices.size() == 1);
    os << "tl::read_gm_bypass_dcache("
       << GetGmBypassPtr(load->ty.as_or_throw<PrimType>(),
                         load->source.as_or_throw<TensorVar>().get(),
                         load->indices[0])
       << ")";
  } else if (op->op.same_as(tl::ascend_write_gm_bypass_dcache())) {
    // ascend_write_gm_bypass_dcache(address_of(TensorLoad), value)
    ICHECK_EQ(op->args.size(), 2);
    const auto *addr = op->args[0].as<CallObj>();
    ICHECK(addr && addr->op.same_as(tirx::address_of_op()));
    const auto *load = addr->args[0].as<TensorLoadObj>();
    ICHECK(load && load->indices.size() == 1);
    // Evaluate ptr and value to strings first. The string PrintExpr overload
    // flushes any SSA statements (e.g. from if_then_else) to this->stream
    // before returning the expression text, so they land ahead of the call
    // line instead of being injected into the argument list.
    std::string ptr =
        GetGmBypassPtr(load->ty.as_or_throw<PrimType>(),
                       load->source.as_or_throw<TensorVar>().get(),
                       load->indices[0]);
    std::string value = this->PrintExpr(op->args[1]);
    this->PrintIndent();
    this->stream << "tl::write_gm_bypass_dcache(" << ptr << ", " << value
                 << ");\n";
  }
  // --- SimdVF vector/scalar FMA: (dst, src0, src1, mask, mode) ---
  else if (op->op.same_as(tl::simd_vmula()) ||
           op->op.same_as(tl::simd_vmadd()) ||
           op->op.same_as(tl::simd_vaxpy())) {
    ICHECK_EQ(op->args.size(), 5);
    PrintSimdCall_(GetRef<Call>(op), 4, os);
  }
  // --- SimdVF histogram: (dst, src, mask, bin) ---
  else if (op->op.same_as(tl::simd_dhistv2()) ||
           op->op.same_as(tl::simd_chistv2())) {
    ICHECK_EQ(op->args.size(), 4);
    const char *name =
        op->op.same_as(tl::simd_dhistv2()) ? "dhistv2" : "chistv2";
    os << "simd_inst::" << name << "(";
    PrintExpr(op->args[0], os); // dst
    os << ", ";
    PrintExpr(op->args[1], os); // src
    os << ", ";
    PrintExpr(op->args[2], os); // mask
    const auto *bin = op->args[3].as<IntImmObj>();
    ICHECK(bin) << name << " requires bin to be the integer 0 or 1";
    int64_t bin_val = tl::IntImmVal(bin);
    ICHECK(bin_val == 0 || bin_val == 1)
        << name << " only supports bin=0 or bin=1, but got " << bin_val;
    os << ", Bin_N" << bin_val;
    os << ")";
  }
  // --- SimdVF carry arithmetic: (src0, src1, mask) -> (carry, result) ---
  else if (op->op.same_as(tl::simd_vaddc()) ||
           op->op.same_as(tl::simd_vsubc())) {
    ICHECK_EQ(op->args.size(), 3);
    PrintSimdCall_(GetRef<Call>(op), 3, os);
  }
  // --- SimdVF carry family: sub/add-with-carry-in -> (carry, result) ---
  else if (op->op.same_as(tl::simd_vaddcs()) ||
           op->op.same_as(tl::simd_vsubcs())) {
    ICHECK_EQ(op->args.size(), 4);
    PrintSimdCall_(GetRef<Call>(op), 4, os);
  }
  // --- SimdVF widening multiply: (src0, src1, mask) -> (lo, hi) ---
  else if (op->op.same_as(tl::simd_vmull())) {
    ICHECK_EQ(op->args.size(), 3);
    PrintSimdCall_(GetRef<Call>(op), 3, os);
  }
  // --- SimdVF leaky/parametric relu ---
  else if (op->op.same_as(tl::simd_vlrelu()) ||
           op->op.same_as(tl::simd_vprelu())) {
    ICHECK_EQ(op->args.size(), 3);
    PrintSimdCall_(GetRef<Call>(op), 3, os);
  }
  // --- SimdVF runtime tail predicate: (value, width) ---
  else if (op->op.same_as(tl::simd_update_mask())) {
    ICHECK_EQ(op->args.size(), 2);
    int width = static_cast<int>(
        tl::IntImmVal(op->args[1].as_or_throw<IntImm>()));
    os << "simd_inst::update_mask_b" << width << "(";
    PrintExpr(op->args[0], os); // value
    os << ")";
  }
  // --- SimdVF predicate pack/unpack: (src, part) ---
  else if (op->op.same_as(tl::simd_ppack()) ||
           op->op.same_as(tl::simd_punpack())) {
    ICHECK_EQ(op->args.size(), 2);
    PrintSimdCall_(GetRef<Call>(op), 1, os);
  }
  // --- SimdVF predicate interleave/deinterleave: (src0, src1, width) -> pair
  // ---
  else if (op->op.same_as(tl::simd_pintlv()) ||
           op->op.same_as(tl::simd_pdintlv())) {
    ICHECK_EQ(op->args.size(), 3);
    const char *name = op->op.same_as(tl::simd_pintlv()) ? "pintlv" : "pdintlv";
    int width = static_cast<int>(
        tl::IntImmVal(op->args[2].as_or_throw<IntImm>()));
    os << "simd_inst::" << name << "_b" << width << "(";
    PrintExpr(op->args[0], os); // src0
    os << ", ";
    PrintExpr(op->args[1], os); // src1
    os << ")";
  }
  // --- SimdVF widen unpack: (src, part) ---
  else if (op->op.same_as(tl::simd_vunpack())) {
    ICHECK_EQ(op->args.size(), 2);
    PrintSimdCall_(GetRef<Call>(op), 1, os);
  }
  // --- SimdVF unsqueeze: (mask) -> prefix count ---
  else if (op->op.same_as(tl::simd_vusqz())) {
    ICHECK_EQ(op->args.size(), 1);
    PrimType elem = tl::ElementOf(op->ty.as_or_throw<PrimType>());
    os << "simd_inst::vusqz<";
    PrintType(elem, os);
    os << ">(";
    PrintExpr(op->args[0], os); // mask
    os << ")";
  }
  // --- SimdVF vector/scalar binary ops: (src0, src1, mask, mode) ---
  else if (op->op.same_as(tl::simd_vadd()) || op->op.same_as(tl::simd_vsub()) ||
           op->op.same_as(tl::simd_vmul()) ||
           op->op.same_as(tl::simd_vabsdif()) ||
           op->op.same_as(tl::simd_vmax()) || op->op.same_as(tl::simd_vmin()) ||
           op->op.same_as(tl::simd_vdiv()) || op->op.same_as(tl::simd_vand()) ||
           op->op.same_as(tl::simd_vor()) || op->op.same_as(tl::simd_vxor()) ||
           op->op.same_as(tl::simd_vshl()) || op->op.same_as(tl::simd_vshr()) ||
           op->op.same_as(tl::simd_vadds()) ||
           op->op.same_as(tl::simd_vmuls()) ||
           op->op.same_as(tl::simd_vmaxs()) ||
           op->op.same_as(tl::simd_vmins()) ||
           op->op.same_as(tl::simd_vshls()) ||
           op->op.same_as(tl::simd_vshrs())) {
    ICHECK_EQ(op->args.size(), 4);
    PrintSimdCall_(GetRef<Call>(op), 3, os);
  }
  // --- SimdVF predicate ops ---
  else if (op->op.same_as(tl::simd_pand()) || op->op.same_as(tl::simd_por()) ||
           op->op.same_as(tl::simd_pxor()) || op->op.same_as(tl::simd_pnot()) ||
           op->op.same_as(tl::simd_psel())) {
    ICHECK(op->args.size() == (op->op.same_as(tl::simd_pnot()) ? 2 : 3));
    PrintSimdCall_(GetRef<Call>(op), op->args.size(), os);
  }
  // --- SimdVF unary ops: (src, mask, mode) ---
  else if (op->op.same_as(tl::simd_vexp()) || op->op.same_as(tl::simd_vln()) ||
           op->op.same_as(tl::simd_vsqrt()) ||
           op->op.same_as(tl::simd_vabs()) || op->op.same_as(tl::simd_vneg()) ||
           op->op.same_as(tl::simd_vrelu()) ||
           op->op.same_as(tl::simd_vnot())) {
    ICHECK_EQ(op->args.size(), 3);
    PrintSimdCall_(GetRef<Call>(op), 2, os);
  }
  // --- SimdVF cross-lane reduce/permutation ---
  else if (op->op.same_as(tl::simd_vcpadd()) ||
           op->op.same_as(tl::simd_vcmax()) ||
           op->op.same_as(tl::simd_vcmin()) ||
           op->op.same_as(tl::simd_vcadd()) ||
           op->op.same_as(tl::simd_vcgadd()) ||
           op->op.same_as(tl::simd_vcgmax()) ||
           op->op.same_as(tl::simd_vcgmin()) ||
           op->op.same_as(tl::simd_vsqz())) {
    ICHECK_EQ(op->args.size(), 3);
    PrintSimdCall_(GetRef<Call>(op), 2, os);
  }
  // --- SimdVF index ramp: (index, order) -> vci<T>(index, order) ---
  else if (op->op.same_as(tl::simd_vci())) {
    ICHECK_EQ(op->args.size(), 2);
    PrimType elem = tl::ElementOf(op->ty.as_or_throw<PrimType>());
    os << "simd_inst::vci<";
    PrintType(elem, os);
    os << ">(";
    PrintExpr(op->args[0], os);                                           // index
    os << ", " << op->args[1].as_or_throw<StringImm>()->value << ")"; // order
  }
  // --- SimdVF compare: (src0, src1, mask, op) -> vcmp_<op>(...) ---
  else if (op->op.same_as(tl::simd_vcmp())) {
    ICHECK_EQ(op->args.size(), 4);
    os << "simd_inst::vcmp_" << op->args[3].as_or_throw<StringImm>()->value
       << "(";
    PrintExpr(op->args[0], os); // src0
    os << ", ";
    PrintExpr(op->args[1], os); // src1
    os << ", ";
    PrintExpr(op->args[2], os); // mask
    os << ")";
  }
  // --- SimdVF compare-scalar: (src, scalar, mask, op) -> vcmps_<op>(...) ---
  else if (op->op.same_as(tl::simd_vcmps())) {
    ICHECK_EQ(op->args.size(), 4);
    os << "simd_inst::vcmps_" << op->args[3].as_or_throw<StringImm>()->value
       << "(";
    PrintExpr(op->args[0], os); // src
    os << ", ";
    PrintExpr(op->args[1], os); // scalar
    os << ", ";
    PrintExpr(op->args[2], os); // mask
    os << ")";
  }
  // --- SimdVF register permutation: (src0, src1) -> pair ---
  else if (op->op.same_as(tl::simd_vintlv()) ||
           op->op.same_as(tl::simd_vdintlv())) {
    ICHECK_EQ(op->args.size(), 2);
    PrintSimdCall_(GetRef<Call>(op), 2, os);
  }
  // --- SimdVF pair element access: pair_get(pair, index) -> pair.vN ---
  else if (op->op.same_as(tl::simd_pair_get())) {
    ICHECK_EQ(op->args.size(), 2);
    PrintExpr(op->args[0], os); // pair
    int idx = static_cast<int>(
        tl::IntImmVal(op->args[1].as_or_throw<IntImm>()));
    os << (idx == 0 ? ".v0" : ".v1");
  }
  // --- SimdVF register pack: (src, part) ---
  else if (op->op.same_as(tl::simd_vpack())) {
    ICHECK_EQ(op->args.size(), 2);
    PrimType elem = tl::ElementOf(op->ty.as_or_throw<PrimType>());
    os << "simd_inst::vpack<";
    PrintType(elem, os);
    os << ">(";
    PrintExpr(op->args[0], os); // src
    os << ", " << op->args[1].as_or_throw<StringImm>()->value << ")";
  }
  // --- SimdVF vector broadcast vdupv: (src, mask, pos, mode) ---
  else if (op->op.same_as(tl::simd_vdupv())) {
    ICHECK_EQ(op->args.size(), 4);
    PrintSimdCall_(GetRef<Call>(op), 2, os);
  }
  // --- SimdVF gather 32B blocks: (base, index [, mask]) ---
  else if (op->op.same_as(tl::simd_vgatherb())) {
    ICHECK(op->args.size() == 2 || op->args.size() == 3);
    PrimType elem = tl::ElementOf(op->ty.as_or_throw<PrimType>());
    os << "simd_inst::vgatherb<";
    PrintType(elem, os);
    os << ">((" << "__ubuf__" << " ";
    PrintType(elem, os);
    os << "*)";
    PrintExpr(op->args[0], os); // base
    os << ", ";
    PrintExpr(op->args[1], os); // index
    if (op->args.size() == 3) {
      os << ", ";
      PrintExpr(op->args[2], os); // mask
    }
    os << ")";
  }
  // --- SimdVF gather elements: (base, index, mask) ---
  else if (op->op.same_as(tl::simd_vgather2())) {
    ICHECK_EQ(op->args.size(), 3);
    // No explicit template arg / pointer cast: the base already prints as a
    // typed `__ubuf__ ELEM*`, so overload resolution picks the widening
    // uint8_t/int8_t intrinsic (uint8 -> uint16) from the source pointer type.
    PrintSimdCall_(GetRef<Call>(op), 3, os);
  }
  // --- SimdVF predicate load: (addr, dist) ---
  else if (op->op.same_as(tl::simd_pld())) {
    ICHECK_EQ(op->args.size(), 2);
    std::string dist =
        static_cast<std::string>(op->args[1].as_or_throw<StringImm>()->value);
    static const std::unordered_map<std::string, std::string> kPldFn = {
        {"NORM", "plds_norm"},
        {"US", "plds_upsample"},
        {"DS", "plds_downsample"},
    };
    auto it = kPldFn.find(dist);
    ICHECK(it != kPldFn.end())
        << "Unsupported SimdVF predicate load distribution: " << dist;
    os << "simd_inst::" << it->second << "((__ubuf__ uint32_t*)";
    PrintExpr(op->args[0], os); // addr
    os << ", 0)";
  }
  // --- SimdVF predicate store: (addr, src, dist) ---
  else if (op->op.same_as(tl::simd_pst())) {
    ICHECK_EQ(op->args.size(), 3);
    std::string addr = this->PrintExpr(op->args[0]);
    std::string src = this->PrintExpr(op->args[1]);
    std::string dist =
        static_cast<std::string>(op->args[2].as_or_throw<StringImm>()->value);
    static const std::unordered_map<std::string, std::string> kPstFn = {
        {"NORM", "psts_norm"},
        {"PK", "psts_pack"},
    };
    auto it = kPstFn.find(dist);
    ICHECK(it != kPstFn.end())
        << "Unsupported SimdVF predicate store distribution: " << dist;
    this->PrintIndent();
    this->stream << "simd_inst::" << it->second << "(" << src
                 << ", (__ubuf__ uint32_t*)" << addr << ", 0);\n";
  }
  // --- SimdVF load: (addr, dist [, post-update increment]) ---
  else if (op->op.same_as(tl::simd_vld())) {
    ICHECK(op->args.size() == 2 || op->args.size() == 3);
    bool post_update = op->args.size() == 3;
    PrimType elem = tl::ElementOf(op->ty.as_or_throw<PrimType>());
    std::string dist =
        static_cast<std::string>(op->args[1].as_or_throw<StringImm>()->value);
    // Each load distribution maps to a dedicated single-purpose entry point;
    // the element width (B8/B16/B32) is carried by the type argument, so the
    // width-suffixed dist names collapse onto one function per family.
    static const std::unordered_map<std::string, std::string> kVldFn = {
        {"NORM", "vlds_norm"},
        {"NORM_B8", "vlds_norm"},
        {"NORM_B16", "vlds_norm"},
        {"NORM_B32", "vlds_norm"},
        {"BRC_B8", "vlds_brc_elem"},
        {"BRC_B16", "vlds_brc_elem"},
        {"BRC_B32", "vlds_brc_elem"},
        {"US_B8", "vlds_upsample"},
        {"US_B16", "vlds_upsample"},
        {"DS_B8", "vlds_downsample"},
        {"DS_B16", "vlds_downsample"},
        {"UNPK_B8", "vlds_unpack"},
        {"UNPK_B16", "vlds_unpack"},
        {"UNPK_B32", "vlds_unpack"},
        {"UNPK4_B8", "vlds_unpack4"},
        {"BLK", "vlds_brc_datablock"},
        {"E2B_B16", "vlds_brc_elem2datablock"},
        {"E2B_B32", "vlds_brc_elem2datablock"},
    };
    auto it = kVldFn.find(dist);
    ICHECK(it != kVldFn.end())
        << "Unsupported SimdVF load distribution: " << dist;
    os << "simd_inst::" << it->second << (post_update ? "_postupdate" : "")
       << "<" << CCEUBufType(elem) << ">((__ubuf__ " << CCEUBufType(elem)
       << "*)";
    PrintExpr(op->args[0], os);
    os << ", ";
    if (post_update) {
      PrintExpr(op->args[2], os);
    } else {
      os << "0";
    }
    os << ")";
  }
  // --- SimdVF dual-dest load: (addr, dist [, offset]) -> vec_pair ---
  else if (op->op.same_as(tl::simd_vld2())) {
    ICHECK(op->args.size() >= 2 && op->args.size() <= 3);
    PrimType elem = tl::ElementOf(op->ty.as_or_throw<PrimType>());
    std::string dist =
        static_cast<std::string>(op->args[1].as_or_throw<StringImm>()->value);
    bool has_off = (op->args.size() == 3);
    os << "simd_inst::vld_x2<" << CCEUBufType(elem) << ">((" << "__ubuf__"
       << " " << CCEUBufType(elem) << "*)";
    PrintExpr(op->args[0], os); // addr
    os << ", ";
    if (has_off) {
      os << "asc_update_addr_reg_b" << CCEElemWidthBits(elem) << "(";
      PrintExpr(op->args[2], os);
      os << "), " << dist;
    } else {
      os << dist;
    }
    os << ")";
  }
  // --- SimdVF store: (addr, src, mask, dist) ---
  else if (op->op.same_as(tl::simd_vsts())) {
    ICHECK_EQ(op->args.size(), 4);
    PrimType dtype = tl::ElementOf(op->args[1]->ty.as_or_throw<PrimType>());
    std::string dist =
        static_cast<std::string>(op->args[3].as_or_throw<StringImm>()->value);
    // Each store distribution maps to a dedicated single-purpose entry point;
    // the element width (B8/B16/B32) is carried by the type argument, so the
    // width-suffixed dist names collapse onto one function per family.
    static const std::unordered_map<std::string, std::string> kVstFn = {
        {"NORM_B8", "vsts_norm"},         {"NORM_B16", "vsts_norm"},
        {"NORM_B32", "vsts_norm"},        {"ONEPT_B8", "vsts_1st"},
        {"ONEPT_B16", "vsts_1st"},        {"ONEPT_B32", "vsts_1st"},
        {"PK_B16", "vsts_pack_b16"},      {"PK_B32", "vsts_pack_b32"},
        {"PK4_B32", "vsts_pack_quarter"}, {"INTLV_B8", "vsts_intlv"},
        {"INTLV_B16", "vsts_intlv"},      {"INTLV_B32", "vsts_intlv"},
    };
    auto it = kVstFn.find(dist);
    ICHECK(it != kVstFn.end())
        << "Unsupported SimdVF store distribution: " << dist;
    // Capture operands first so SSA temporaries (e.g. from reinterpret) are
    // emitted on their own lines before the call statement.
    std::string src = this->PrintExpr(op->args[1]);
    std::string addr = this->PrintExpr(op->args[0]);
    std::string mask = this->PrintExpr(op->args[2]);
    this->PrintIndent();
    this->stream << "simd_inst::" << it->second << "(" << src << ", (__ubuf__ "
                 << CCEUBufType(dtype) << "*)" << addr << ", 0, " << mask
                 << ");\n";
  }

  // --- SimdVF dual-source interleaved store: (addr, src0, src1) ---
  else if (op->op.same_as(tl::simd_vst2())) {
    ICHECK_EQ(op->args.size(), 3);
    PrimType dtype = tl::ElementOf(op->args[1]->ty.as_or_throw<PrimType>());
    std::string src0 = this->PrintExpr(op->args[1]);
    std::string src1 = this->PrintExpr(op->args[2]);
    std::string addr = this->PrintExpr(op->args[0]);
    this->PrintIndent();
    this->stream << "simd_inst::vst_x2(" << src0 << ", " << src1
                 << ", (__ubuf__ " << CCEUBufType(dtype) << "*)" << addr
                 << ");\n";
  }

  // --- SimdVF scatter-store blocks: (src, base, stride, mask [, post]) ---
  else if (op->op.same_as(tl::simd_vsstb())) {
    ICHECK(op->args.size() == 4 || op->args.size() == 5);
    bool post_update = op->args.size() == 5;
    const bool ret_is_handle =
        op->ty.as<PtrTypeObj>() != nullptr ||
        (op->ty.as<PrimTypeObj>() != nullptr &&
         IsPrimHandle(op->ty.as_or_throw<PrimType>()));
    ICHECK_EQ(ret_is_handle, post_update);
    PrimType dtype = tl::ElementOf(op->args[0]->ty.as_or_throw<PrimType>());
    // Capture operands first so SSA temporaries (e.g. from reinterpret) are
    // emitted on their own lines before the call statement.
    std::string src = this->PrintExpr(op->args[0]);
    std::string base = this->PrintExpr(op->args[1]);
    std::string stride = this->PrintExpr(op->args[2]);
    std::string mask = this->PrintExpr(op->args[3]);
    if (post_update) {
      // Keep POST_UPDATE as an expression so the frontend can write the
      // advanced pointer back into its mutable handle carrier.
      std::string post = static_cast<std::string>(
          op->args[4].as_or_throw<StringImm>()->value);
      ICHECK_EQ(post, "POST_UPDATE");
      os << "simd_inst::vsstb(" << src << ", (__ubuf__ " << CCEUBufType(dtype)
         << "*)" << base << ", " << stride << ", " << mask << ", " << post
         << ")";
    } else {
      this->PrintIndent();
      this->stream << "simd_inst::vsstb(" << src << ", (__ubuf__ "
                   << CCEUBufType(dtype) << "*)" << base << ", " << stride
                   << ", " << mask << ");\n";
    }
  }
  // --- SimdVF scatter-store: (src, base, index, mask) ---
  else if (op->op.same_as(tl::simd_vscatter())) {
    ICHECK_EQ(op->args.size(), 4);
    PrimType dtype = tl::ElementOf(op->args[0]->ty.as_or_throw<PrimType>());
    // Capture operands first so SSA temporaries (e.g. from reinterpret) are
    // emitted on their own lines before the call statement.
    std::string src = this->PrintExpr(op->args[0]);
    std::string base = this->PrintExpr(op->args[1]);
    std::string index = this->PrintExpr(op->args[2]);
    std::string mask = this->PrintExpr(op->args[3]);
    this->PrintIndent();
    this->stream << "simd_inst::vscatter(" << src << ", (__ubuf__ "
                 << CCEUBufType(dtype) << "*)" << base << ", " << index << ", "
                 << mask << ");\n";
  }
  // --- SimdVF dup: scalar broadcast ---
  else if (op->op.same_as(tl::simd_vdup())) {
    ICHECK_EQ(op->args.size(), 3);
    PrimType elem = tl::ElementOf(op->ty.as_or_throw<PrimType>());
    os << "simd_inst::vdup<";
    PrintType(elem, os);
    os << ">(";
    PrintExpr(op->args[0], os); // scalar
    os << ", ";
    PrintExpr(op->args[1], os); // mask
    os << ", " << op->args[2].as_or_throw<StringImm>()->value << ")"; // mode
  }
  // --- SimdVF cast: (src, mask, ...extra) ---
  else if (op->op.same_as(tl::simd_vcvt())) {
    ICHECK(op->args.size() >= 4 && op->args.size() <= 6);
    PrimType elem = tl::ElementOf(op->ty.as_or_throw<PrimType>());
    os << "simd_inst::vcvt<";
    PrintType(elem, os);
    os << ">(";
    PrintExpr(op->args[0], os); // src
    os << ", ";
    PrintExpr(op->args[1], os); // mask
    for (int i = 2; i < static_cast<int>(op->args.size()); ++i) {
      os << ", " << op->args[i].as_or_throw<StringImm>()->value;
    }
    os << ")";
  }
  // --- SimdVF vexpdif/select: (src0, src1, mask) ---
  else if (op->op.same_as(tl::simd_vexpdif()) ||
           op->op.same_as(tl::simd_vsel())) {
    ICHECK_EQ(op->args.size(), 3);
    PrintSimdCall_(GetRef<Call>(op), 3, os);
  }
  // --- SimdVF select by lane index: (src, index) ---
  else if (op->op.same_as(tl::simd_vselr())) {
    ICHECK_EQ(op->args.size(), 2);
    PrintSimdCall_(GetRef<Call>(op), 2, os);
  } else if (op->op.same_as(tl::simd_mem_bar())) {
    std::string mem_type_str =
        static_cast<std::string>(op->args[0].as_or_throw<StringImm>()->value);
    this->PrintIndent();
    this->stream << "simd_inst::mem_bar(" << mem_type_str << ");\n";
  } else if (op->op.same_as(tl::loop_break())) {
    this->PrintIndent();
    this->stream << "break;\n";
    // --- Atomic ops: emit asc_atomic_{add,max,min}(ptr, val) ---
  } else if (op->op.same_as(tl::atomic_add_elem_op()) ||
             op->op.same_as(tl::atomic_max_elem_op()) ||
             op->op.same_as(tl::atomic_min_elem_op()) ||
             op->op.same_as(tl::atomic_add_ret_elem_op()) ||
             op->op.same_as(tl::atomic_max_ret_elem_op()) ||
             op->op.same_as(tl::atomic_min_ret_elem_op())) {
    ICHECK(op->args.size() == 2 || op->args.size() == 3)
        << "Ascend scalar atomic ops expect (ptr, value[, memory_order])";
    const char *fn = nullptr;
    bool is_ret = false;
    if (op->op.same_as(tl::atomic_add_elem_op()) ||
        op->op.same_as(tl::atomic_add_ret_elem_op()))
      fn = "add";
    else if (op->op.same_as(tl::atomic_max_elem_op()) ||
             op->op.same_as(tl::atomic_max_ret_elem_op()))
      fn = "max";
    else
      fn = "min";
    is_ret = op->op.same_as(tl::atomic_add_ret_elem_op()) ||
             op->op.same_as(tl::atomic_max_ret_elem_op()) ||
             op->op.same_as(tl::atomic_min_ret_elem_op());
    auto emit_ptr_and_val = [&](std::ostream &out) {
      // args[0] is address_of(TensorLoad); its codegen already emits a
      // correctly scoped, element-typed, offset pointer.
      out << "asc_atomic_" << fn << "(" << PrintExpr(op->args[0]) << ", ";
      PrintExpr(op->args[1], out);
      // Ascend SIMT atomic APIs only accept (ptr, value). The optional
      // cross-backend memory-order argument is intentionally ignored.
      out << ")";
    };
    if (is_ret) {
      emit_ptr_and_val(os);
    } else {
      this->PrintIndent();
      emit_ptr_and_val(this->stream);
      this->stream << ";\n";
    }
  } else if (op->op.same_as(tl::rng_init())) {
    // Ascend SIMT Philox RNG. Must be used inside a T.SimtVF(...) block so it
    // compiles into a __simt_vf__ helper. args: seed, seq, off, generator.
    ICHECK(IsInsideSimtVF())
        << "tl.rng_init on Ascend must be used inside a T.SimtVF(...) block";
    ascend_rng_state_var_ = name_supply_->FreshName("__asc_rng_state");
    this->PrintIndent();
    this->stream << "tl::AscendPhiloxState " << ascend_rng_state_var_ << ";\n";
    this->PrintIndent();
    this->stream << "tl::philox_init(&" << ascend_rng_state_var_ << ", "
                 << PrintExpr(op->args[0]) << ", " << PrintExpr(op->args[1])
                 << ", " << PrintExpr(op->args[2]) << ");\n";
    // args[3] (curand generator string) is ignored on Ascend.
  } else if (op->op.same_as(tl::rng_rand())) {
    ICHECK(!ascend_rng_state_var_.empty())
        << "tl.rng_rand requires a preceding T.rng_init call in the same "
           "T.SimtVF() block";
    os << "tl::philox_rand(&" << ascend_rng_state_var_ << ")";
  } else if (op->op.same_as(tl::rng_rand_float())) {
    ICHECK(!ascend_rng_state_var_.empty())
        << "tl.rng_rand_float requires a preceding T.rng_init call in the "
           "same T.SimtVF() block";
    ICHECK_NE(op->ty.as_or_throw<PrimType>().bits(), 64)
        << "float64 RNG (tl.rng_rand_float bit=64) is not supported on Ascend";
    const std::string dist =
        static_cast<std::string>(op->args[0].as_or_throw<StringImm>()->value);
    ICHECK(dist == "uniform" || dist == "normal")
        << "Unsupported RNG distribution on Ascend: " << dist;
    os << "tl::philox_rand_" << dist << "(&" << ascend_rng_state_var_ << ")";
  } else {
    std::string op_name;
    // Evaluate statements print their value through this CallObj visitor, so
    // statement-form VMI calls such as vstore are rejected here as well.
    if (IsVmiOp(op, &op_name)) {
      LOG(FATAL) << "Ascend CCE codegen does not support " << op_name
                 << "; use target='pto' for T.vmi.*";
    }
    CodeGenC::Dispatch_(op, os);
  }
}

void CodeGenTileLangAscend::Dispatch_(const prim::NotObj *op,
                                       std::ostream &os) {
  PrimType op_ty = op->ty.as_or_throw<PrimType>();
  if (op_ty.lanes() > 1) {
    RejectGenericVectorInSimd("Not", op_ty);
    if (tl::IsBoolType(op_ty) && op_ty.lanes() <= 8) {
      EmitSimtVectorPredicateNot(op->a, op_ty, os);
      return;
    }
  }
  CodeGenC::Dispatch_(op, os);
}

bool CodeGenTileLangAscend::IsGlobalGmBuffer(const VarObj *buffer) const {
  return GetPtrStorageScope(buffer).name() == "global";
}

std::string CodeGenTileLangAscend::GetGmBypassPtr(const PrimType &dtype,
                                                  const VarObj *buffer,
                                                  PrimExpr index) {
  std::ostringstream os;
  os << "((";
  PrintStorageScope(runtime::MemoryScope::Global(), os);
  PrintType(dtype, os);
  os << "*)" << GetVarID(buffer) << " + ";
  PrintExpr(index, os);
  os << ")";
  return os.str();
}

void CodeGenTileLangAscend::Dispatch_(const TensorLoadObj *op,
                                       std::ostream &os) {
  PrimType value_dtype = op->ty.as_or_throw<PrimType>();
  TensorVar buf = op->source.as_or_throw<TensorVar>();
  const VarObj *buf_var = buf.get();

  // For Ascend: scalar FP8 loads from shared/UBUF memory need conversion
  // through raw bytes, because the scalar FP8 type (tl::float_e4m3_t) is a
  // struct whose operator= does not support __ubuf__ to local assignment.
  if (value_dtype.IsScalar() && tl::IsAscendVectorizableFP8(value_dtype)) {
    runtime::MemoryScope mem_scope = GetPtrStorageScope(buf_var);
    std::string scope(mem_scope.name());
    if (scope == "shared" || scope == "shared.dyn") {
      // __ubuf__ does not support custom struct pointer
      ICHECK_EQ(op->indices.size(), 1);
      PrimExpr index = op->indices[0];
      std::string buf_name = GetVarID(buf_var);

      // tl::float_e4m3_t::from_bits(*(__ubuf__ uint8_t*)(buf + off))
      os << GetAscendFP8ScalarValueType(value_dtype) << "::from_bits("
         << "*(";
      PrintStorageScope(mem_scope, os);
      os << "uint8_t*)(" << buf_name;
      if (!prim::IsZero(index)) {
        os << " + ";
        PrintExpr(index, os);
      }
      os << "))";
      return;
    }
  }

  // emit a real vector load when provably aligned, otherwise a brute-force
  // per-lane scalar gather.
  PrimType element_dtype = buf.dtype();
  if (value_dtype.lanes() > 1 && value_dtype.lanes() != element_dtype.lanes() &&
      op->indices.size() == 1) {
    EmitScalarizedLoad(op, os);
    return;
  }

  CodeGenC::Dispatch_(op, os);
}

bool CodeGenTileLangAscend::VectorAccessIsAligned(const PrimExpr &index,
                                                  int lanes) {
  // Only a unit-stride ramp can become a reinterpret-cast vector access.
  auto ramp = ExtractLinearRamp(index, analyzer_);
  if (!ramp.has_value() || ramp->lanes != lanes ||
      !ramp->unit_stride_base.has_value()) {
    return false;
  }
  // Prove the ramp base is divisible by the vector width.
  PrimExpr ramp_base = *ramp->unit_stride_base;
  PrimExpr lanes_const = tl::MakeConst(ramp_base.ty(), lanes);
  return analyzer_.CanProveEqual(tvm::floormod(ramp_base, lanes_const),
                                 tl::MakeZero(ramp_base.ty()));
}

void CodeGenTileLangAscend::EmitScalarizedLoad(const TensorLoadObj *op,
                                               std::ostream &os) {
  PrimType value_dtype = op->ty.as_or_throw<PrimType>();
  TensorVar buf = op->source.as_or_throw<TensorVar>();
  ValidateGenericVectorType("TensorLoad", value_dtype);
  int lanes = value_dtype.lanes();
  PrimExpr index = op->indices[0];

  // A vectorized GM access on the scalar core (outside any VF body) has no
  // valid lowering: the only scalar-pipe GM path is the per-element
  // read_gm_bypass_dcache emitted in Dispatch_. Vector GM traffic must go
  // through an MTE copy (T.copy) or a SimtVF/SimdVF region.
  if (IsOutsideVF() && IsGlobalGmBuffer(buf.get())) {
    LOG(FATAL) << "Ascend: cannot vectorize GM access of " << buf->name
               << " (lanes=" << lanes
               << ") on the scalar core. Scalar-core GM reads must be a single "
                  "scalar element (lowered to read_gm_bypass_dcache); use "
                  "T.copy or a T.SimtVF/T.SimdVF region for vector GM traffic.";
  }

  auto ramp = ExtractLinearRamp(index, analyzer_);

  // Provably aligned: a single reinterpret-cast vector load (fast path).
  if (VectorAccessIsAligned(index, lanes)) {
    ICHECK(ramp.has_value() && ramp->unit_stride_base.has_value());
    std::string ref =
        GetVecLoad(value_dtype, buf.get(), *ramp->unit_stride_base);
    HandleVolatileLoads(ref, op, os);
    return;
  }

  // Otherwise scalarize: load each lane from its scalar element offset and pack
  // with a brace-initializer (which bisheng accepts, unlike `T(a, b)`).
  PrimType elem_dtype = tl::ElementOf(value_dtype);
  std::optional<PrimExpr> broadcast_scalar =
      ramp.has_value() ? std::nullopt : ExtractBroadcastScalar(index, lanes);
  if (!ramp.has_value() && !broadcast_scalar.has_value()) {
    ICHECK(index.ty().IsScalar())
        << "scalarized load expects a ramp, broadcast, or scalar index, got "
        << index;
  }
  std::ostringstream init;
  PrintType(value_dtype, init);
  init << "{";
  for (int i = 0; i < lanes; ++i) {
    if (i != 0) {
      init << ", ";
    }
    PrimExpr lane_index =
        ramp.has_value()
            ? ramp->lane_index(i)
            : (broadcast_scalar.has_value() ? *broadcast_scalar : index);
    std::string lane_ref = GetBufferRef(elem_dtype, buf.get(),
                                        analyzer_.Simplify(lane_index));
    init << lane_ref;
  }
  init << "}";
  os << init.str();
}

void CodeGenTileLangAscend::Dispatch_(const TensorStoreObj *op) {
  PrimType value_dtype = op->value.ty();
  TensorVar buf = op->dest.as_or_throw<TensorVar>();
  PrimType element_dtype = buf.dtype();
  const VarObj *buf_var = buf.get();
  {
    auto scope_it = alloc_storage_scope_.find(buf_var);
    std::string buffer_scope(buf.scope().name());
    bool is_local_var_scope =
        buffer_scope == "local.var" ||
        (scope_it != alloc_storage_scope_.end() &&
         scope_it->second.name() == "local.var");
    if (is_local_var_scope && IsHandleLocalVar(buf_var, element_dtype)) {
      ICHECK_EQ(op->indices.size(), 1U);
      Expr unwrapped = UnwrapHandleCarrierReinterpret_(op->value);
      SSAOperationScope ssa_scope(this);
      std::string value_str = PrintExpr(unwrapped);
      PrintIndent();
      stream << GetVarID(buf_var) << " = (__ubuf__ void*)(" << value_str
             << ");\n";
      return;
    }
  }
  PrimExpr index_expr = op->indices[0];

  // A vector store that stays on the scalar core (outside any VF body) cannot
  // use the simt-only vector constructors a broadcast needs (make_float2,
  // make_int2, ...); bisheng rejects them outside a VF body. Such a store is
  // element-wise scalar work, so emit one scalar store per lane.
  if (IsOutsideVF() && value_dtype.lanes() > 1 &&
      value_dtype.lanes() != element_dtype.lanes() && op->indices.size() == 1 &&
      !IsGlobalGmBuffer(buf_var) && EmitOutOfVFBroadcastStore(op)) {
    return;
  }

  if (value_dtype.lanes() > 1 && op->indices.size() == 1) {
    const auto *broadcast_index = index_expr.as<prim::BroadcastObj>();
    auto scope_it = alloc_storage_scope_.find(buf_var);
    std::string buffer_scope(buf.scope().name());
    bool is_local_scope =
        buffer_scope == "local" || buffer_scope == "local.var" ||
        (scope_it != alloc_storage_scope_.end() &&
         (scope_it->second.name() == "local" ||
          scope_it->second.name() == "local.var"));
    if (broadcast_index && is_local_scope) {
      auto lanes_opt = tl::AsConstInt(broadcast_index->lanes);
      if (lanes_opt.has_value() && value_dtype.lanes() == *lanes_opt) {
        std::string buf_name = GetVarID(buf_var);
        std::string value = PrintExpr(op->value);

        PrintIndent();
        stream << "*(";
        PrintType(value_dtype, stream);
        stream << "*)(" << buf_name;
        if (!prim::IsZero(broadcast_index->value)) {
          stream << " + ";
          PrintExpr(broadcast_index->value, stream);
        }
        stream << ") = " << value << ";\n";
        return;
      }
    }
  }

  // For Ascend: scalar FP8 stores to shared/UBUF memory need to write the raw
  // .data byte, because tl::float_e4m3_t::operator= does not accept a local
  // struct on a __ubuf__ lvalue target.
  if (value_dtype.IsScalar() && tl::IsAscendVectorizableFP8(value_dtype)) {
    runtime::MemoryScope mem_scope = GetPtrStorageScope(buf_var);
    std::string scope(mem_scope.name());
    if (scope == "shared" || scope == "shared.dyn") {
      // __ubuf__ does not support custom struct pointer
      ICHECK_EQ(op->indices.size(), 1);
      std::string buf_name = GetVarID(buf_var);
      std::string value = PrintExpr(op->value);

      // ((__ubuf__ uint8_t*)buf)[off] = value.data;
      PrintIndent();
      stream << "((";
      PrintStorageScope(mem_scope, stream);
      stream << "uint8_t*)" << buf_name << ")[" << PrintExpr(index_expr)
             << "] = " << value << ".data;\n";
      return;
    }
  }

  if (value_dtype.lanes() > 1 && value_dtype.lanes() != element_dtype.lanes() &&
      op->indices.size() == 1) {
    if (EmitScalarizedStore(op)) {
      return;
    }
  }

  CodeGenC::Dispatch_(op);
}

bool CodeGenTileLangAscend::EmitOutOfVFBroadcastStore(
    const TensorStoreObj *op) {
  const auto *broadcast = op->value.as<prim::BroadcastObj>();
  TensorVar buf = op->dest.as_or_throw<TensorVar>();
  if (broadcast == nullptr || buf.dtype().lanes() != 1) {
    return false;
  }
  auto lanes_opt = tl::AsConstInt(broadcast->lanes);
  ICHECK(lanes_opt.has_value()) << "Broadcast lanes must be constant";
  int64_t lanes = *lanes_opt;
  auto ramp = ExtractLinearRamp(op->indices[0], analyzer_);
  if (!ramp.has_value() || !ramp->is_unit_stride || ramp->lanes != lanes) {
    return false;
  }
  PrimType elem_dtype = buf.dtype();
  SSAOperationScope ssa_scope(this);
  std::string value = SSAGetID(PrintExpr(broadcast->value), elem_dtype);
  for (int64_t i = 0; i < lanes; ++i) {
    PrimExpr lane_index =
        analyzer_.Simplify(ramp->lane_index(static_cast<int>(i)));
    PrintIndent();
    stream << GetBufferRef(elem_dtype, buf.get(), lane_index) << " = " << value
           << ";\n";
  }
  return true;
}

bool CodeGenTileLangAscend::EmitScalarizedStore(const TensorStoreObj *op) {
  PrimType value_dtype = op->value.ty();
  TensorVar buf = op->dest.as_or_throw<TensorVar>();
  ValidateGenericVectorType("TensorStore", value_dtype);
  int lanes = value_dtype.lanes();
  PrimExpr index = op->indices[0];

  // A vectorized GM access on the scalar core (outside any VF body) has no
  // valid lowering: the only scalar-pipe GM path is the per-element
  // write_gm_bypass_dcache emitted in Dispatch_. Vector GM traffic must go
  // through an MTE copy (T.copy) or a SimtVF/SimdVF region.
  if (IsOutsideVF() && IsGlobalGmBuffer(buf.get())) {
    LOG(FATAL)
        << "Ascend: cannot vectorize GM access of " << buf->name
        << " (lanes=" << lanes
        << ") on the scalar core. Scalar-core GM writes must be a single "
           "scalar element (lowered to write_gm_bypass_dcache); use "
           "T.copy or a T.SimtVF/T.SimdVF region for vector GM traffic.";
  }

  auto ramp = ExtractLinearRamp(index, analyzer_);

  // Provably aligned: let the base class emit a single reinterpret vector
  // store.
  if (value_dtype.code() != DLDataTypeCode::kDLFloat4_e2m1fn &&
      VectorAccessIsAligned(index, lanes)) {
    if (index.as<prim::RampObj>() != nullptr) {
      return false;
    }
    ICHECK(ramp.has_value() && ramp->unit_stride_base.has_value());
    PrimExpr base = *ramp->unit_stride_base;
    TensorStore normalized(
        buf,
        {prim::Ramp(base, tl::MakeOne(base.ty()), lanes, op->loc)},
        op->value, op->loc);
    CodeGenC::Dispatch_(normalized.get());
    return true;
  }

  // Otherwise scalarize: evaluate the value once, then store each lane to its
  // scalar element offset. PrintVecElemLoad reads lane i from the value temp;
  // no vector index is constructed.
  std::optional<PrimExpr> broadcast_scalar =
      ramp.has_value() ? std::nullopt : ExtractBroadcastScalar(index, lanes);
  ICHECK(ramp.has_value() || broadcast_scalar.has_value())
      << "scalarized store expects a ramp index, got " << index;
  PrimType elem_dtype = tl::ElementOf(value_dtype);
  SSAOperationScope ssa_scope(this);
  std::string value = SSAGetID(PrintExpr(op->value), value_dtype);
  for (int i = 0; i < lanes; ++i) {
    PrimExpr lane_index =
        ramp.has_value() ? ramp->lane_index(i) : *broadcast_scalar;
    std::string lane_ref =
        GetBufferRef(elem_dtype, buf.get(), analyzer_.Simplify(lane_index));
    std::ostringstream lane_val;
    PrintVecElemLoad(value, value_dtype, i, lane_val);
    PrintIndent();
    stream << lane_ref << " = " << lane_val.str() << ";\n";
  }
  return true;
}

void CodeGenTileLangAscend::Dispatch_(const prim::SelectObj *op,
                                       std::ostream &os) { // NOLINT(*)
  PrimType cond_ty = op->condition.ty();
  PrimType op_ty = op->ty.as_or_throw<PrimType>();
  if (!cond_ty.IsFixedLengthVector()) {
    CodeGenC::Dispatch_(op, os);
    return;
  }

  ValidateGenericVectorType("Select", cond_ty);
  ValidateGenericVectorType("Select", op_ty);

  TVM_FFI_ICHECK(op->false_value.ty() == op_ty &&
                 op->true_value.ty() == op_ty &&
                 op_ty.lanes() == cond_ty.lanes());

  std::string result = name_supply_->FreshName("_");
  this->PrintIndent();
  this->PrintType(op_ty, stream);
  stream << ' ' << result << ";\n";
  SSAOperationScope ssa_scope(this);
  {
    std::string condition = SSAGetID(PrintExpr(op->condition), cond_ty);
    std::string true_value = SSAGetID(PrintExpr(op->true_value), op_ty);
    std::string false_value = SSAGetID(PrintExpr(op->false_value), op_ty);

    int lanes = op_ty.lanes();
    for (int i = 0; i < lanes; ++i) {
      std::ostringstream value;
      value << "(bool(";
      PrintVecElemLoad(condition, cond_ty, i, value);
      value << ")?";
      PrintVecElemLoad(true_value, op_ty, i, value);
      value << ':';
      PrintVecElemLoad(false_value, op_ty, i, value);
      value << ')';
      PrintVecElemStore(result, op_ty, i, value.str());
    }
  }
  os << result;
}

void CodeGenTileLangAscend::Dispatch_(const prim::ShuffleObj *op,
                                       std::ostream &os) { // NOLINT(*)
  PrimType op_ty = op->ty.as_or_throw<PrimType>();
  for (const PrimExpr &vector : op->vectors) {
    if (vector.ty().lanes() > 1) {
      ValidateGenericVectorType("Shuffle", vector.ty());
    }
  }
  if (op_ty.lanes() > 1) {
    ValidateGenericVectorType("Shuffle", op_ty);
  }
  SSAOperationScope ssa_scope(this);

  // Materialize the concatenated input lanes once before applying the shuffle
  // indices. Bisheng does not accept the generic C codegen's vector
  // constructors such as float2(a, b), and packed FP16/BF16 vectors require
  // element-wise access through their uint carrier.
  std::vector<std::string> input_lanes;
  for (const PrimExpr &vector : op->vectors) {
    std::string vector_value = SSAGetID(PrintExpr(vector), vector.ty());
    if (vector.ty().IsScalar()) {
      input_lanes.push_back(std::move(vector_value));
      continue;
    }
    for (int i = 0; i < vector.ty().lanes(); ++i) {
      std::ostringstream element;
      PrintVecElemLoad(vector_value, vector.ty(), i, element);
      input_lanes.push_back(element.str());
    }
  }

  std::vector<std::string> output_lanes;
  output_lanes.reserve(op->indices.size());
  for (const PrimExpr &index : op->indices) {
    const auto *constant_index = index.as<IntImmObj>();
    TVM_FFI_ICHECK(constant_index != nullptr)
        << "ShuffleObj indices must be constants at Ascend codegen time, got "
        << index;
    int64_t idx_val = tl::IntImmVal(constant_index);
    TVM_FFI_ICHECK_GE(idx_val, 0)
        << "ShuffleObj index must be non-negative, got " << idx_val;
    TVM_FFI_ICHECK_LT(static_cast<size_t>(idx_val), input_lanes.size())
        << "ShuffleObj index " << idx_val
        << " is outside the concatenated input with " << input_lanes.size()
        << " lanes";
    output_lanes.push_back(input_lanes[static_cast<size_t>(idx_val)]);
  }

  if (op_ty.IsScalar()) {
    TVM_FFI_ICHECK_EQ(output_lanes.size(), 1);
    os << output_lanes[0];
    return;
  }

  TVM_FFI_ICHECK_EQ(static_cast<int>(output_lanes.size()), op_ty.lanes());
  std::string result = name_supply_->FreshName("_");
  PrintIndent();
  PrintType(op_ty, stream);
  stream << ' ' << result << ";\n";
  for (int i = 0; i < op_ty.lanes(); ++i) {
    PrintVecElemStore(result, op_ty, i, output_lanes[i]);
  }
  os << result;
}

void CodeGenTileLangAscend::Dispatch_(const ForObj *op) {
  auto scope_guard = analyzer_.WithScope();
  if (op->HasTrivialStep() ||
      analyzer_.CanProve(op->step > tl::MakeZero(op->step.ty()))) {
    analyzer_.Bind(op->var, Range(op->begin, op->end),
                   /*allow_override=*/true);
  }
  if (op->kind == ForKind::kUnrolled) {
    PrintIndent();
    if (auto opt = op->annotations.Get("pragma_unroll_factor")) {
      if (const auto *imm = opt.value().as<IntImmObj>()) {
        stream << "#pragma unroll " << tl::IntImmVal(imm) << "\n";
      } else if (auto val = opt.value().try_cast<int64_t>()) {
        stream << "#pragma unroll " << *val << "\n";
      } else if (auto expr = opt.value().try_cast<PrimExpr>()) {
        stream << "#pragma unroll " << PrintExpr(expr.value()) << "\n";
      } else {
        stream << "#pragma unroll\n";
      }
    } else if (auto it = unroll_factor_.find(op->var);
               it != unroll_factor_.end()) {
      stream << "#pragma unroll " << PrintExpr(it->second) << "\n";
    } else {
      stream << "#pragma unroll\n";
    }
  }
  CodeGenC::Dispatch_(op);
}

void CodeGenTileLangAscend::Dispatch_(const WhileObj *op) {
  if (prim::IsOne(op->condition)) {
    PrintIndent();
    stream << "while (1) {\n";
    int while_scope = BeginScope();
    PrintStmt(op->body);
    this->EndScope(while_scope);
    PrintIndent();
    stream << "}\n";
    return;
  }
  CodeGenC::Dispatch_(op);
}

void CodeGenTileLangAscend::Dispatch_(const SeqStmtObj *op) {
  auto scope_guard = analyzer_.WithScope();
  for (const Stmt &stmt : op->seq) {
    if (auto assume = tl::GetAssumeAlwaysExpr(stmt)) {
      analyzer_.EnterConstraint(assume.value(), /*assume_always=*/true);
      continue;
    }
    PrintStmt(stmt);
  }
}

void CodeGenTileLangAscend::DispatchAllocTensorAscend_(const BindObj *op,
                                                        const CallObj *call) {
  TensorType tensor_ty = call->ty_args[0].as_or_throw<TensorType>();
  TensorVar buffer = op->var.as_or_throw<TensorVar>();
  runtime::MemoryScope mem_scope = tensor_ty->scope;
  std::string scope(mem_scope.name());

  if (scope == "shared") {
    LOG(FATAL) << "Static shared memory (scope='shared') is not supported on "
                  "Ascend. "
               << "Use dynamic shared memory (scope='shared.dyn') with "
                  "T.alloc_shared.";
  }

  // SimdVF: emit vector_<T> for fragment buffers
  if (IsInsideSimdVF() && scope == "local.fragment") {
    std::string vid = AllocVarID(buffer.get());
    this->PrintIndent();
    stream << "vector_";
    PrintCCEVectorSuffix(tensor_ty->dtype, stream);
    stream << " " << vid << ";\n";
    alloc_storage_scope_[buffer.get()] = mem_scope;
    RegisterHandleType(buffer.get(), tensor_ty->dtype);
    return;
  }

  std::string qualifier = GetAscendScopeQualifier(scope);
  if (!qualifier.empty()) {
    std::string vid = AllocVarID(buffer.get());
    // Generate: __qualifier__ <type> *buf = (__qualifier__ <type> *)0;
    PrimType dtype = tensor_ty->dtype;
    this->PrintIndent();
    stream << qualifier << " ";
    PrintType(dtype, stream);
    stream << " *" << vid << " = (" << qualifier << " ";
    PrintType(dtype, stream);
    if (tl::IsSSBuffer(buffer)) {
      ICHECK(kernel_mode_ == AscendKernelMode::kMix && mix_aiv_count_ == 2)
          << "SS buffers require a MIX kernel with two AIVs";
      auto elements = tensor_ty->ConstantAllocationSize();
      ICHECK(elements.has_value() && elements.value() > 0 &&
             static_cast<size_t>(elements.value()) <=
                 3072 / dtype.StorageBytes())
          << "SS allocations require a static total size of at most 3072 bytes";
    }
    // SS, like L1, starts at zero in its own address space. This is the
    // dav-3510 device value returned by AscendC::GetSsbufBaseAddr().
    stream << " *)0;\n";
    alloc_storage_scope_[buffer.get()] = mem_scope;
    RegisterHandleType(buffer.get(), dtype);
    return;
  }

  // SimdVF: emit vector_<T> for local.var vector register temps.
  // CCE vector register variables should be declared uninitialized
  // since they are always written before read via SIMD operations.
  // Without this, zero-init via Broadcast expands to make_vector_f32(...)
  // with one argument per lane, which is both verbose and unnecessary.
  if (IsInsideSimdVF() && scope == "local.var" &&
      tensor_ty->dtype.lanes() > 1) {
    ValidateSimdVectorType(tensor_ty->dtype, "SimdVF local.var allocation");
    std::string vid = AllocVarID(buffer.get());
    this->PrintIndent();
    PrintType(tensor_ty->dtype, stream);
    stream << " " << vid << ";\n";
    alloc_storage_scope_[buffer.get()] = mem_scope;
    RegisterHandleType(buffer.get(), tensor_ty->dtype);
    return;
  }

  if (scope == "local.var") {
    ICHECK_EQ(tensor_ty->ConstantAllocationSize().value_or(0), 1)
        << "local.var should be scalar";
    PrimType dtype = tensor_ty->dtype;
    const bool is_handle = IsHandleLocalVar(buffer.get(), dtype);
    std::string vid = AllocVarID(buffer.get());
    ffi::Optional<Expr> init;
    if (!is_handle) {
      init = tl::MakeZero(dtype);
    }
    ffi::Optional<PrimExpr> user_init_opt;
    auto annos = tl::GetCallAnnotations(call);
    if (auto val = annos.Get(tl::attr::kLocalVarInit)) {
      user_init_opt = val.value().try_cast<PrimExpr>();
    } else if (auto val = local_var_init_map_.Get(buffer)) {
      user_init_opt = val.value();
    }
    if (user_init_opt.has_value()) {
      if (is_handle) {
        init = UnwrapHandleCarrierReinterpret_(user_init_opt.value());
      } else {
        PrimExpr user_init = user_init_opt.value();
        if (!user_init.ty().IsVoid() && user_init.ty() != dtype) {
          user_init = prim::Cast(dtype, user_init);
        }
        init = user_init;
      }
    }
    std::string init_value =
        init.has_value()
            ? (is_handle ? "(__ubuf__ void*)(" + PrintExpr(init.value()) + ")"
                         : PrintExpr(init.value()))
            : "nullptr";
    PrintIndent();
    if (is_handle) {
      // Handle local variables are exclusively mutable UB pointers in SimdVF.
      stream << "__ubuf__ void*";
    } else {
      PrintType(dtype, stream);
    }
    stream << " " << vid << " = " << init_value << ";\n";
    alloc_storage_scope_[buffer.get()] = mem_scope;
    RegisterHandleType(buffer.get(), dtype);
    return;
  }

  // For other scopes, use parent class implementation
  CodeGenC::DispatchAllocTensor(op, call);
}

void CodeGenTileLangAscend::Dispatch_(const BindObj *op) {
  if (const auto *call = op->value.as<CallObj>()) {
    if (call->op.same_as(tirx::alloc_tensor_op())) {
      DispatchAllocTensorAscend_(op, call);
      return;
    }
    if (call->op.same_as(tirx::decl_tensor_op())) {
      CodeGenC::DispatchDeclTensor(op, call);
      return;
    }
  }

  // Inside SimdVF body, bindings for vector registers and masks need concrete
  // CCE-friendly types instead of generic C handle printing.
  if (IsInsideSimdVF()) {
    if (const auto *val_prim = op->value->ty.as<PrimTypeObj>()) {
      if (val_prim->dtype.lanes > 1) {
        ValidateSimdVectorType(ffi::GetRef<PrimType>(val_prim),
                               "SimdVF binding");
      }
    }
    std::string vid = AllocVarID(op->var.get());
    if (const auto *ptr = op->var->ty.as<PtrTypeObj>()) {
      runtime::MemoryScope mem_scope = ptr->scope;
      if (mem_scope.name() == "local.fragment") {
        const auto *prim = ptr->element_type.as<PrimTypeObj>();
        ICHECK(prim)
            << "SimdVF local.fragment bind expects primitive element type";
        PrimType elem_dtype = ffi::GetRef<PrimType>(prim);
        PrintIndent();
        stream << "vector_";
        PrintCCEVectorSuffix(elem_dtype, stream);
        stream << " " << vid << ";\n";
        alloc_storage_scope_[op->var.get()] = mem_scope;
        RegisterHandleType(op->var.get(), elem_dtype);
        return;
      }
    }
    if (const auto *call = op->value.as<CallObj>()) {
      // simd_pset/pge(elem_width_bits, dist) -> vector_bool vid = p*_bXX(dist);
      if (call->op.same_as(tl::simd_pset()) ||
          call->op.same_as(tl::simd_pge())) {
        int elem_bits = static_cast<int>(
            tl::IntImmVal(call->args[0].as_or_throw<IntImm>()));
        std::string dist =
            (call->args.size() >= 2 && call->args[1].as<StringImmObj>())
                ? static_cast<std::string>(
                      call->args[1].as_or_throw<StringImm>()->value)
                : "PAT_ALL";
        PrintIndent();
        stream << "vector_bool " << vid << " = asc_create_mask_b" << elem_bits
               << "(" << dist << ");\n";
        return;
      }
      // pair_get(pair, idx) -> inline as pair.vN, no auto decl
      if (call->op.same_as(tl::simd_pair_get())) {
        int idx = static_cast<int>(
            tl::IntImmVal(call->args[1].as_or_throw<IntImm>()));
        std::ostringstream tmp;
        PrintExpr(call->args[0], tmp);
        tmp << (idx == 0 ? ".v0" : ".v1");
        var_idmap_[op->var.get()] = tmp.str();
        return;
      }
    }
    // Materialize the RHS into a string first: a reinterpret (and other exprs)
    // emit SSA helper statements via SSAGetID directly into `stream`. Printing
    // straight after "auto vid = " would inject those declarations mid-line and
    // produce illegal C++. Building the string first flushes the helper decls
    // onto their own lines before the assignment is written.
    std::string rhs = PrintExpr(op->value);
    PrintIndent();
    stream << "auto " << vid << " = " << rhs << ";\n";
    return;
  }

  // A handle var bound by a Bind (e.g. the pointer materialized by
  // T.make_tensor: `src = reinterpret(handle, src_ptrs[0])`) carries its
  // element type and storage scope in `PtrType`, but the base
  // CodeGenC::Dispatch_ only prints `type*` without Ascend memory scope
  // handling for integer-to-pointer bit-casts. Read the PtrType directly and
  // emit the qualified pointer.
  if (const auto *ptr = op->var->ty.as<PtrTypeObj>()) {
    if (const auto *prim = ptr->element_type.as<PrimTypeObj>()) {
      runtime::MemoryScope mem_scope = ptr->scope;
      PrimType elem_dtype = ffi::GetRef<PrimType>(prim);
      // Scoped pointer type, e.g. "__gm__ float *".
      std::ostringstream type_os;
      PrintStorageScope(mem_scope, type_os);
      PrintType(elem_dtype, type_os);
      type_os << " *";
      std::string ptr_type = type_os.str();

      // A reinterpret from an integer address (the make_tensor case) is
      // emitted by the base codegen as a `void*` bit-cast, which bisheng
      // refuses to convert to a scoped pointer. Emit the bit-cast directly
      // against the scoped pointer type so no `void*` intermediate appears.
      auto alloc_ptr_id = [this](const VarObj *v) -> std::string {
        auto it = preferred_ptr_names_.find(v);
        if (it != preferred_ptr_names_.end()) {
          return AllocVarID(v, it->second);
        }
        return AllocVarID(v);
      };
      const auto *call = op->value.as<CallObj>();
      if (call && call->op.same_as(tirx::reinterpret_op()) &&
          !IsHandleExpr(call->args[0])) {
        SSAOperationScope ssa_scope(this);
        std::string rhs = SSAGetID(PrintExpr(call->args[0]), call->args[0]->ty);
        std::string vid = alloc_ptr_id(op->var.get());
        PrintIndent();
        stream << ptr_type << vid << " = (*(" << ptr_type << " *)(&(" << rhs
               << ")));\n";
      } else {
        // Emit the value first: PrintExpr may spill helper temporaries into
        // the stream, which must land before the declaration rather than
        // inside its initializer.
        std::string value = PrintExpr(op->value);
        std::string vid = alloc_ptr_id(op->var.get());
        PrintIndent();
        stream << ptr_type << vid << " = (" << ptr_type << ")" << value
               << ";\n";
      }
      alloc_storage_scope_[op->var.get()] = mem_scope;
      RegisterHandleType(op->var.get(), elem_dtype);
      return;
    }
  }
  if (op->var->ty.as<PrimTypeObj>() != nullptr &&
      !IsHandleTaggedVar(op->var.get())) {
    if (auto prim_val = op->value.as<PrimExpr>()) {
      if (prim_val->ty().IsScalar() &&
          prim_val->ty() == op->var->ty.as_or_throw<PrimType>() &&
          (tl::IsIntType(prim_val->ty()) || tl::IsUIntType(prim_val->ty())) &&
          IsPureAnalyzerBindExpr(prim_val.value())) {
        analyzer_.Bind(op->var, prim_val.value(), /*allow_override=*/true);
      }
    }
  }
  CodeGenC::Dispatch_(op);
}

inline void PrintConst(const FloatImmObj *op, std::ostream &os,
                       CodeGenTileLangAscend *p) { // NOLINT(*)
  PrimType dtype = op->ty.as_or_throw<PrimType>();
  // Type code is kBFloat/kFloat16
  // which is indeed CUTLASS supported types currently
  if (dtype.MatchesElementType(DLDataTypeCode::kDLBfloat, 16) ||
      dtype.MatchesElementType(DLDataTypeCode::kDLFloat, 16) ||
      dtype.MatchesCode(DLDataTypeCode::kDLFloat)) {
    std::ostringstream temp;
    if (std::isinf(op->value)) {
      temp << "tl::limits::";
      if (dtype.MatchesCode(DLDataTypeCode::kDLFloat) && dtype.bits() != 16) {
        temp << (op->value < 0 ? "kFloatNInf" : "kFloatInf");
      } else if (dtype.MatchesElementType(DLDataTypeCode::kDLFloat, 16)) {
        temp << (op->value < 0 ? "kHalfNInf" : "kHalfInf");
      } else {
        temp << (op->value < 0 ? "kBf16NInf" : "kBf16Inf");
      }
    } else if (std::isnan(op->value)) {
      temp << "tl::limits::";
      if (dtype.MatchesCode(DLDataTypeCode::kDLFloat) && dtype.bits() != 16) {
        temp << "kFloatNaN";
      } else if (dtype.MatchesElementType(DLDataTypeCode::kDLFloat, 16)) {
        temp << "kHalfNaN";
      } else {
        temp << "kBf16NaN";
      }
    } else {
      p->PrintType(dtype, temp);
      temp << '(' << std::hexfloat << op->value << 'f';
      temp << "/*" << std::scientific << op->value << "*/";
      temp << ')';
    }
    p->MarkConst(temp.str());
    os << temp.str();
    return;
  }
  // Type code is kFloat8_e5m2 or kE4M4Float
  if (IsFloat8Type(dtype) || IsFloat4Type(dtype)) {
    p->PrintType(dtype, os);
    os << '(' << std::hexfloat << op->value << 'f';
    os << "/*" << std::scientific << op->value << "*/";
    os << ')';
    return;
  }
  // Type code is kFloat64/kFloat32 (kFloat16 is handled above)
  switch (dtype.bits()) {
  default:
    LOG(FATAL) << "Bad bit-width for float: " << dtype << "\n";
  }
}

void CodeGenTileLangAscend::Dispatch_(const FloatImmObj *op,
                                       std::ostream &os) { // NOLINT(*)
  PrintConst(op, os, this);
}

void CodeGenTileLangAscend::EmitCast_(const PrimExpr &value,
                                      const PrimType &target_ty,
                                      std::ostream &os) {
  PrimType from_ty = value.ty();
  ICHECK_EQ(target_ty.lanes(), from_ty.lanes());

  const bool from_is_f32 =
      from_ty.MatchesElementType(DLDataTypeCode::kDLFloat, 32);
  const bool from_is_f16 =
      from_ty.MatchesElementType(DLDataTypeCode::kDLFloat, 16);
  const bool from_is_bf16 =
      from_ty.MatchesElementType(DLDataTypeCode::kDLBfloat, 16);
  const bool target_is_f32 =
      target_ty.MatchesElementType(DLDataTypeCode::kDLFloat, 32);
  const bool target_is_f16 =
      target_ty.MatchesElementType(DLDataTypeCode::kDLFloat, 16);
  const bool target_is_bf16 =
      target_ty.MatchesElementType(DLDataTypeCode::kDLBfloat, 16);

  if (from_ty.IsScalar()) {
    if (from_is_f32 && tl::IsAscendVectorizableFP8(target_ty)) {
      os << GetAscendFP8ScalarValueType(target_ty) << "(";
      PrintExpr(value, os);
      os << ")";
      return;
    }

    if (from_is_f16 && tl::IsAscendVectorizableFP8(target_ty)) {
      os << GetAscendFP8ScalarValueType(target_ty) << "(static_cast<float>(";
      PrintExpr(value, os);
      os << "))";
      return;
    }

    if (from_is_bf16 && tl::IsAscendVectorizableFP8(target_ty)) {
      os << GetAscendFP8ScalarValueType(target_ty) << "(__bfloat162float(";
      PrintExpr(value, os);
      os << "))";
      return;
    }

    if (tl::IsAscendVectorizableFP8(from_ty) && target_is_f32) {
      os << "static_cast<float>(";
      PrintExpr(value, os);
      os << ")";
      return;
    }

    if (tl::IsAscendVectorizableFP8(from_ty) && target_is_f16) {
      os << "static_cast<half>(static_cast<float>(";
      PrintExpr(value, os);
      os << "))";
      return;
    }

    if (tl::IsAscendVectorizableFP8(from_ty) && target_is_bf16) {
      os << "__float2bfloat16_rn(static_cast<float>(";
      PrintExpr(value, os);
      os << "))";
      return;
    }

    os << CastFromTo(PrintExpr(value), from_ty, target_ty);
    return;
  }

  ValidateGenericVectorType("Cast", from_ty);
  ValidateGenericVectorType("Cast", target_ty);

  // We could emit make_float4 like calls, but the emitted code looks
  // too compact to read. Emit this as vectorized unary ops.
  std::string sret = name_supply_->FreshName("_");
  this->PrintIndent();
  this->PrintType(target_ty, stream);
  stream << ' ' << sret << ";\n";
  SSAOperationScope ssa_scope(this);
  std::string src = SSAGetID(PrintExpr(value), from_ty);

  int lanes = from_ty.lanes();

  auto PrintVectorizedCast =
      [&](const std::string &cast_func, const std::string &src_type,
          const std::string &dst_type, const std::string &extra_args = "",
          bool src_needs_reinterpret = false,
          bool dst_needs_reinterpret = false) {
        int num_chunks = lanes / 2;
        std::string src_cast = src_needs_reinterpret
                                   ? "reinterpret_cast<" + src_type + "*>"
                                   : "(" + src_type + "*)";
        std::string dst_cast = dst_needs_reinterpret
                                   ? "reinterpret_cast<" + dst_type + "*>"
                                   : "(" + dst_type + "*)";

        for (int i = 0; i < num_chunks; i++) {
          PrintIndent();
          stream << "(" << dst_cast << "(&" << sret << "))[" << i
                 << "] = " << cast_func << "((" << src_cast << "(&" << src
                 << "))[" << i << "]" << extra_args << ");\n";
        }
        os << sret;
      };

  // Handle conversion from float16 to float32.
  if (from_is_f16 && target_is_f32) {
    if (lanes == 2 || lanes == 4 || lanes == 8) {
      PrintVectorizedCast("__half22float2", "half2", "float2");
      return;
    }
  }

  // Handle conversion from float32 to float16.
  if (from_is_f32 && target_is_f16) {
    if (lanes == 2 || lanes == 4 || lanes == 8) {
      PrintVectorizedCast("__float22half2_rn", "float2", "half2");
      return;
    }
  }

  // Handle conversion from bfloat16 to float32
  if (from_is_bf16 && target_is_f32) {
    if (lanes == 2 || lanes == 4 || lanes == 8) {
      PrintVectorizedCast("__bfloat1622float2", "bfloat16x2_t", "float2", "",
                          /*src_needs_reinterpret=*/true);
      return;
    }
  }

  // Handle conversion from float32 to bfloat16
  if (from_is_f32 && target_is_bf16) {
    if (lanes == 2 || lanes == 4 || lanes == 8) {
      PrintVectorizedCast("__float22bfloat162_rn", "float2", "bfloat16x2_t", "",
                          /*src_needs_reinterpret=*/false,
                          /*dst_needs_reinterpret=*/true);
      return;
    }
  }

  // Handle conversion from float32 to float8 (E4M3/E5M2)
  if (from_is_f32 && tl::IsAscendVectorizableFP8(target_ty)) {
    bool target_type_is_e4m3 = target_ty.MatchesCode(
        DLDataTypeCode::kDLFloat8_e4m3, DLDataTypeCode::kDLFloat8_e4m3fn);
    std::string type_suffix = target_type_is_e4m3 ? "__ASC_E4M3" : "__ASC_E5M2";

    // Use __asc_cvt_float2_to_fp8x2 for vectorized conversion (float2 -> fp8x2)
    if (lanes == 2 || lanes == 4 || lanes == 8) {
      std::string extra_args = std::string(", __ASC_SATFINITE, ") + type_suffix;
      PrintVectorizedCast("__asc_cvt_float2_to_fp8x2", "float2", "uint16_t",
                          extra_args, false, true);
      return;
    }
  }

  // Handle conversion from float16 to float8 (E4M3/E5M2)
  if (from_is_f16 && tl::IsAscendVectorizableFP8(target_ty)) {
    bool target_type_is_e4m3 = target_ty.MatchesCode(
        DLDataTypeCode::kDLFloat8_e4m3, DLDataTypeCode::kDLFloat8_e4m3fn);
    std::string cvt_func = target_type_is_e4m3
                               ? "tl::detail::cast_half2_to_fp8_e4m3x2"
                               : "tl::detail::cast_half2_to_fp8_e5m2x2";

    if (lanes == 2 || lanes == 4 || lanes == 8) {
      PrintVectorizedCast(cvt_func, "half2", "uint16_t", "", false, true);
      return;
    }
  }

  // Handle conversion from bfloat16 to float8 (E4M3/E5M2)
  if (from_is_bf16 && tl::IsAscendVectorizableFP8(target_ty)) {
    bool target_type_is_e4m3 = target_ty.MatchesCode(
        DLDataTypeCode::kDLFloat8_e4m3, DLDataTypeCode::kDLFloat8_e4m3fn);
    std::string cvt_func = target_type_is_e4m3
                               ? "tl::detail::cast_bfloat162_to_fp8_e4m3x2"
                               : "tl::detail::cast_bfloat162_to_fp8_e5m2x2";

    if (lanes == 2 || lanes == 4 || lanes == 8) {
      PrintVectorizedCast(cvt_func, "bfloat16x2_t", "uint16_t", "", true, true);
      return;
    }
  }

  // Handle conversion from float8 (E4M3/E5M2) to float32
  if (tl::IsAscendVectorizableFP8(from_ty) && target_is_f32) {
    bool from_type_is_e4m3 = from_ty.MatchesCode(
        DLDataTypeCode::kDLFloat8_e4m3, DLDataTypeCode::kDLFloat8_e4m3fn);
    std::string src_x2_type =
        from_type_is_e4m3 ? "float8_e4m3x2_t" : "float8_e5m2x2_t";
    std::string cvt_func =
        from_type_is_e4m3 ? "__e4m3x22float2" : "__e5m2x22float2";

    // Use Ascend x2 intrinsics for vectorized conversion (fp8x2 -> float2)
    if (lanes == 2 || lanes == 4 || lanes == 8) {
      PrintVectorizedCast(cvt_func, src_x2_type, "float2", "", true, false);
      return;
    }
  }

  // Handle conversion from float8 (E4M3/E5M2) to float16
  if (tl::IsAscendVectorizableFP8(from_ty) && target_is_f16) {
    bool from_type_is_e4m3 = from_ty.MatchesCode(
        DLDataTypeCode::kDLFloat8_e4m3, DLDataTypeCode::kDLFloat8_e4m3fn);
    std::string src_x2_type =
        from_type_is_e4m3 ? "float8_e4m3x2_t" : "float8_e5m2x2_t";
    std::string cvt_func = from_type_is_e4m3
                               ? "tl::detail::cast_fp8_e4m3x2_to_half2"
                               : "tl::detail::cast_fp8_e5m2x2_to_half2";

    if (lanes == 2 || lanes == 4 || lanes == 8) {
      PrintVectorizedCast(cvt_func, src_x2_type, "half2", "", true, false);
      return;
    }
  }

  // Handle conversion from float8 (E4M3/E5M2) to bfloat16
  if (tl::IsAscendVectorizableFP8(from_ty) && target_is_bf16) {
    bool from_type_is_e4m3 = from_ty.MatchesCode(
        DLDataTypeCode::kDLFloat8_e4m3, DLDataTypeCode::kDLFloat8_e4m3fn);
    std::string src_x2_type =
        from_type_is_e4m3 ? "float8_e4m3x2_t" : "float8_e5m2x2_t";
    std::string cvt_func = from_type_is_e4m3
                               ? "tl::detail::cast_fp8_e4m3x2_to_bfloat162"
                               : "tl::detail::cast_fp8_e5m2x2_to_bfloat162";

    if (lanes == 2 || lanes == 4 || lanes == 8) {
      PrintVectorizedCast(cvt_func, src_x2_type, "bfloat16x2_t", "", true,
                          true);
      return;
    }
  }

  os << CastFromTo(src, from_ty, target_ty);
}

void CodeGenTileLangAscend::Dispatch_(const prim::CastObj *op,
                                       std::ostream &os) { // NOLINT(*)
  EmitCast_(op->value, op->ty.as_or_throw<PrimType>(), os);
}

void CodeGenTileLangAscend::Dispatch_(const VarObj *op,
                                       std::ostream &os) { // NOLINT(*)
  // block_idx / blockIdx.* / threadIdx.* map to ASC thread builtins,
  // which are unsigned (uint32). The IR binds them to a signed-int loop var
  // (IterVar forbids a uint var, see materialize_kernel_launch.cc). Without a
  // cast the generated C++ uses uint32 at the reference site, diverging from
  // the IR's int32 dtype and breaking e.g. template argument deduction in
  // tl::write_gm_bypass_dcache. Cast back to the var's IR dtype to keep types
  // consistent. The sanitized VF-parameter form ("blockIdx_x", no dot) is a
  // real int32 parameter and must not be touched.
  auto it = var_idmap_.find(op);
  if (it != var_idmap_.end()) {
    if (const auto *prim = op->ty.as<PrimTypeObj>()) {
      PrimType dtype = ffi::GetRef<PrimType>(prim);
      if (tl::IsIntType(dtype) &&
          (it->second == "block_idx" ||
           it->second.rfind("blockIdx.", 0) == 0 ||
           it->second.rfind("threadIdx.", 0) == 0)) {
        os << "((";
        PrintType(dtype, os);
        os << ")" << it->second << ")";
        return;
      }
    }
  }
  CodeGenC::Dispatch_(op, os);
}

void CodeGenTileLangAscend::PrintStorageSync(const CallObj *op) {
  ICHECK_GE(op->args.size(), 1U);
  PrintIndent();
  stream << "asc_syncthreads();\n";
}

void CodeGenTileLangAscend::PrintStorageScope(
    const runtime::MemoryScope &mem_scope, std::ostream &os) {
  std::string scope(mem_scope.name());
  if (scope == "global") {
    os << "__gm__ ";
  } else {
    std::string qualifier = GetAscendScopeQualifier(scope);
    if (!qualifier.empty()) {
      os << qualifier << " ";
    }
  }
}

bool CodeGenTileLangAscend::IsScopePartOfType() const {
  // Ascend requires memory scope qualifiers as part of the pointer type
  return true;
}

void CodeGenTileLangAscend::PrintVecElemLoad(const std::string &vec,
                                             const PrimType &t, int i,
                                             std::ostream &os) {
  if (t.IsScalar()) {
    os << vec;
    return;
  }
  ICHECK(!IsInsideSimdVF())
      << "Ascend SIMD register " << t
      << " is not addressable through SIMT per-lane codegen";
  ValidateGenericVectorType("per-lane load", t);
  static const char access[] = {'x', 'y', 'z', 'w'};
  ICHECK(i >= 0 && i < t.lanes() && i < 8)
      << "Ascend " << t << " small-vector lanes max 8" << ": i=" << i
      << " t.bits()=" << t.bits() << " t.lanes()=" << t.lanes();
  if (t.MatchesElementType(DLDataTypeCode::kDLFloat, 16)) {
    os << "((half2*)(&(" << vec << ")))[" << (i / 2) << "]." << access[i % 2];
  } else if (t.MatchesElementType(DLDataTypeCode::kDLBfloat, 16)) {
    os << "((bfloat16x2_t*)(&(" << vec << ")))[" << (i / 2) << "]."
       << access[i % 2];
  } else if (tl::IsAscendVectorizableFP8(t)) {
    // Lanes are packed one byte each, so byte i is lane i.
    os << GetAscendFP8ScalarValueType(t) << "::from_bits(((uint8_t*)(&(" << vec
       << ")))[" << i << "])";
  } else if (tl::IsBoolType(t) && t.lanes() > 4) {
    os << "((ushort2*)(&(" << vec << ")))[" << (i / 2) << "]." << access[i % 2];
  } else if (t.lanes() <= 4) {
    os << vec << "." << access[i];
  } else {
    os << "((" << vec << ")." << access[i / 2] << ")";
  }
}

void CodeGenTileLangAscend::PrintVecElemStore(const std::string &vec,
                                              const PrimType &t, int i,
                                              const std::string &value) {
  if (t.IsScalar()) {
    PrintIndent();
    stream << vec << " = " << value << ";\n";
    return;
  }
  ICHECK(!IsInsideSimdVF())
      << "Ascend SIMD register " << t
      << " is not addressable through SIMT per-lane codegen";
  ValidateGenericVectorType("per-lane store", t);
  this->PrintIndent();
  static const char access[] = {'x', 'y', 'z', 'w'};
  ICHECK(i >= 0 && i < t.lanes() && i < 8)
      << "Ascend " << t << " small-vector lanes max 8" << ": i=" << i
      << " t.bits()=" << t.bits() << " t.lanes()=" << t.lanes();
  if (t.MatchesElementType(DLDataTypeCode::kDLFloat, 16)) {
    stream << "((half2*)(&(" << vec << ")))[" << (i / 2) << "]."
           << access[i % 2] << " = " << value << ";\n";
  } else if (t.MatchesElementType(DLDataTypeCode::kDLBfloat, 16)) {
    stream << "((bfloat16x2_t*)(&(" << vec << ")))[" << (i / 2) << "]."
           << access[i % 2] << " = " << value << ";\n";
  } else if (tl::IsAscendVectorizableFP8(t)) {
    // Round arithmetic results to fp8; copying an fp8 value preserves its bits.
    stream << "((uint8_t*)(&(" << vec << ")))[" << i
           << "] = " << GetAscendFP8ScalarValueType(t) << "(" << value
           << ").data;\n";
  } else if (tl::IsBoolType(t) && t.lanes() > 4) {
    stream << "((ushort2*)(&(" << vec << ")))[" << (i / 2) << "]."
           << access[i % 2] << " = " << value << ";\n";
  } else if (t.lanes() <= 4) {
    stream << vec << "." << access[i] << " = " << value << ";\n";
  } else {
    stream << "((" << vec << ")." << access[i / 2] << ") = " << value << ";\n";
  }
}

std::string CodeGenTileLangAscend::GetBufferRef(const PrimType &t,
                                                const VarObj *buffer,
                                                PrimExpr index) {
  if (buffer->ty.as<TensorTypeObj>()) {
    if (tl::IsSSBuffer(TensorVar(ffi::GetRef<Var>(buffer)))) {
      ICHECK(vf_mode_ == VFMode::kNone && tl::IsUIntType(t) &&
             (t.bits() == 32 || t.bits() == 64) && t.lanes() == 1)
          << "SS supports scalar uint32/uint64 accesses outside VF blocks only";
    }
  }
  auto scope_it = alloc_storage_scope_.find(buffer);
  if (scope_it != alloc_storage_scope_.end() &&
      scope_it->second.name() == "local.var") {
    return GetVarID(buffer);
  }
  return CodeGenC::GetBufferRef(t, buffer, index);
}

void CodeGenTileLangAscend::PrintVecBinaryOp(const std::string &op,
                                             const PrimType &t, PrimExpr lhs,
                                             PrimExpr rhs, std::ostream &os) {
  ValidateGenericVectorType("binary operation", t);
  // Comparisons need per-lane predicates for Select. Scalarize operations
  // without a native vector form and FP16/BF16/FP8 values carried in integers.
  const bool lacks_vector_operation = op == "/" || op == "%" || op == "fmodf" ||
                                      op == "fmod" || op == "min" ||
                                      op == "max";
  bool needs_scalarization =
      (tl::IsBoolType(t) && t.lanes() > 1) ||
      (lacks_vector_operation && t.lanes() > 1) ||
      t.MatchesElementType(DLDataTypeCode::kDLFloat, 16) ||
      t.MatchesElementType(DLDataTypeCode::kDLBfloat, 16) ||
      tl::IsAscendVectorizableFP8(t);
  if (!needs_scalarization) {
    CodeGenC::PrintVecBinaryOp(op, t, lhs, rhs, os);
    return;
  }

  std::string sret = name_supply_->FreshName("_");
  this->PrintIndent();
  this->PrintType(t, stream);
  stream << ' ' << sret << ";\n";
  SSAOperationScope ssa_scope(this);
  {
    std::string vlhs = SSAGetID(PrintExpr(lhs), lhs.ty());
    std::string vrhs = SSAGetID(PrintExpr(rhs), rhs.ty());
    for (int i = 0; i < t.lanes(); ++i) {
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
  os << sret;
}

void CodeGenTileLangAscend::EmitSimtVectorPredicateNot(const PrimExpr &value,
                                                       const PrimType &dtype,
                                                       std::ostream &os) {
  ICHECK(tl::IsBoolType(dtype) && dtype.lanes() > 1 && dtype.lanes() <= 8)
      << "Ascend SIMT predicate not expects a small predicate vector, got "
      << dtype;
  ICHECK_EQ(value.ty(), dtype)
      << "Ascend small-vector predicate not dtype mismatch";

  std::string result = name_supply_->FreshName("_");
  PrintIndent();
  PrintType(dtype, stream);
  stream << ' ' << result << ";\n";
  SSAOperationScope ssa_scope(this);
  std::string operand = SSAGetID(PrintExpr(value), value.ty());
  for (int i = 0; i < dtype.lanes(); ++i) {
    std::ostringstream lane_value;
    lane_value << "(!";
    PrintVecElemLoad(operand, value.ty(), i, lane_value);
    lane_value << ')';
    PrintVecElemStore(result, dtype, i, lane_value.str());
  }
  os << result;
}

void CodeGenTileLangAscend::PrintCallExtern(Type ret_type,
                                            ffi::String global_symbol,
                                            const ffi::Array<Expr> &args,
                                            bool skip_first_arg,
                                            std::ostream &os) {
  if (const auto *ret_prim = ret_type.as<PrimTypeObj>()) {
    PrimType ret_dtype = ffi::GetRef<PrimType>(ret_prim);
    // LowerIntrin names float32 sqrt "sqrtf" in every execution domain.
    // Select the scalar-core implementation using the existing VF context.
    if (IsOutsideVF() && ret_dtype == PrimType::Float(32) &&
        global_symbol == "sqrtf") {
      global_symbol = "AscendC::Std::sqrt";
      if (!has_ascend_std_math_included_) {
        // The Std headers use AscendC annotations from kernel_operator.h.
        decl_stream << "#include <kernel_operator.h>\n";
        decl_stream << "#include <utils/std/cmath.h>\n";
        has_ascend_std_math_included_ = true;
      }
    }
    if (ret_dtype.IsFixedLengthVector()) {
      ValidateGenericVectorType("external call", ret_dtype);
      // Scalarize: for each lane, extract scalar args, call the scalar
      // function, store result into the result vector lane.
      std::string sret = name_supply_->FreshName("_");
      this->PrintIndent();
      this->PrintType(ret_dtype, stream);
      stream << ' ' << sret << ";\n";
      SSAOperationScope ssa_scope(this);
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
            PrintVecElemLoad(sargs[j],
                             args[arg_begin + j]->ty.as_or_throw<PrimType>(), i,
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

} // namespace codegen
} // namespace tvm
