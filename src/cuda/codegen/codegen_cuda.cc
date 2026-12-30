/*!
 * \file target/codegen.cc
 */

#include "codegen_cuda.h"
#include "backend/common/codegen/codegen_utils.h"
#include "support/check.h"
#include <tvm/arith/analyzer.h>
#include <tvm/ir/cast.h>
#include <tvm/runtime/logging.h>
#include <tvm/s_tir/stmt.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/index_map.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "arith/pattern_match.h"
#include "backend/common/target_utils.h"
#include "cuda/codegen/ptx.h"
#include "cuda/op/builtin.h"
#include "cuda/target_utils.h"
#include "transform/common/attr.h"

namespace tvm {
namespace codegen {
using namespace tvm::tl::codegen;
using namespace ffi;

namespace {

bool IsValidCPAsyncTransferBytes(int64_t bytes) {
  return bytes == 4 || bytes == 8 || bytes == 16;
}

bool IsProvablyDivisible(const PrimExpr &expr, int64_t divisor) {
  ICHECK_GT(divisor, 0);
  arith::Analyzer analyzer;
  arith::ModularSet modular_set = analyzer.modular_set(expr);
  return modular_set->coeff % divisor == 0 && modular_set->base % divisor == 0;
}

std::optional<DataType> GetAccessPtrElementType(const PrimExpr &expr) {
  const auto *ptr_call = expr.as<CallNode>();
  if (ptr_call == nullptr) {
    return std::nullopt;
  }
  if (ptr_call->op.same_as(builtin::address_of())) {
    const auto *buffer_load = ptr_call->args[0].as<BufferLoadNode>();
    ICHECK(buffer_load) << "address_of arg must be BufferLoad";
    return buffer_load->buffer->dtype;
  }
  if (ptr_call->op.same_as(builtin::tvm_access_ptr())) {
    ICHECK(!ptr_call->args.empty());
    return ptr_call->args[0].dtype();
  }
  if (ptr_call->op.same_as(tl::access_ptr())) {
    ICHECK_EQ(ptr_call->args.size(), 3U)
        << "tl.access_ptr expects 3 args: (BufferLoad, extent, rw_mask)";
    const auto *buffer_load = ptr_call->args[0].as<BufferLoadNode>();
    ICHECK(buffer_load) << "tl.access_ptr arg0 must be BufferLoad";
    return buffer_load->buffer->dtype;
  }
  return std::nullopt;
}

int GetTileLangCPAsyncTransferBytes(const CallNode *op) {
  auto call = Downcast<Call>(GetRef<PrimExpr>(op));
  ICHECK(call->args.size() == 3 || call->args.size() == 4)
      << call
      << " expects 3 or 4 arguments (dst_access_ptr, "
         "src_access_ptr, num_elems, [predicate])";
  const auto *num_elems_imm = call->args[2].as<IntImmNode>();
  ICHECK(num_elems_imm) << call << " num_elems must be IntImm, but got "
                        << call->args[2];
  int64_t num_elems = num_elems_imm->value;
  ICHECK_GT(num_elems, 0) << call << " num_elems must be positive";

  auto dst_elem_type = GetAccessPtrElementType(call->args[0]);
  auto src_elem_type = GetAccessPtrElementType(call->args[1]);
  ICHECK(dst_elem_type.has_value() && src_elem_type.has_value())
      << call
      << " expects address_of, tl.access_ptr, or "
         "tvm_access_ptr operands";

  int64_t dst_total_bits =
      num_elems * dst_elem_type.value().bits() * dst_elem_type.value().lanes();
  int64_t src_total_bits =
      num_elems * src_elem_type.value().bits() * src_elem_type.value().lanes();
  ICHECK_EQ(dst_total_bits, src_total_bits)
      << call << " requires src/dst transfer widths to match, but got "
      << dst_total_bits << " vs " << src_total_bits << " bits";
  ICHECK_EQ(dst_total_bits % 8, 0)
      << call << " requires byte-aligned transfers, but got " << dst_total_bits
      << " bits";

  int64_t total_bytes = dst_total_bits / 8;
  ICHECK(IsValidCPAsyncTransferBytes(total_bytes))
      << call << " requires a final PTX byte width in {4, 8, 16}, but got "
      << total_bytes;
  return static_cast<int>(total_bytes);
}

bool CanEmitPackedX2Math(DataType t) {
  int lanes = t.lanes();
  if (lanes < 2 || lanes % 2 != 0) {
    return false;
  }

  if (t.is_bfloat16() || t.is_float16()) {
    return true;
  }

  if (t.is_float() && t.bits() == 32) {
    Target cur_target = Target::Current(/*allow_not_defined=*/true);
    return cur_target.defined() && tl::TargetHasSMVersionGE(cur_target, 100);
  }

  return false;
}

const char *GetPackedBinaryOpName(const std::string &op) {
  static constexpr std::pair<const char *, const char *> kNames[] = {
      {"+", "add2"},          {"-", "sub2"},   {"*", "mul2"},
      {"min", "min2"},        {"max", "max2"}, {"min_nan", "min2_nan"},
      {"max_nan", "max2_nan"}};
  for (const auto &[symbol, name] : kNames) {
    if (op == symbol) {
      return name;
    }
  }
  return nullptr;
}

const char *GetPackedComparisonSuffix(const std::string &op) {
  // C++/TIR != is true for unordered (NaN) operands.
  static constexpr std::pair<const char *, const char *> kSuffixes[] = {
      {"==", "eq"}, {"!=", "neu"}, {"<", "lt"},
      {"<=", "le"}, {">", "gt"},   {">=", "ge"}};
  for (const auto &[symbol, suffix] : kSuffixes) {
    if (op == symbol) {
      return suffix;
    }
  }
  return nullptr;
}

const char *GetPackedMathIntrinsicName(const Call &call) {
  static const std::pair<Op, const char *> kNames[] = {
      {tl::add2(), "add2"},         {tl::sub2(), "sub2"},
      {tl::mul2(), "mul2"},         {tl::fma2(), "fma2"},
      {tl::max2(), "max2"},         {tl::min2(), "min2"},
      {tl::max2_nan(), "max2_nan"}, {tl::min2_nan(), "min2_nan"},
      {tl::abs2(), "abs2"}};
  for (const auto &[intrinsic, name] : kNames) {
    if (call->op.same_as(intrinsic)) {
      return name;
    }
  }
  return nullptr;
}

bool IsLowPrecisionFloat(DataType t) {
  return t.is_float16() || t.is_bfloat16() || t.is_float8() || t.is_float6() ||
         t.is_float4_e2m1fn() || t.is_tfloat32();
}

} // namespace

struct CUDAMath {
  std::string operator()(DataType t, std::string name) const {
    if (t.is_float()) {
      switch (t.bits()) {
      case 64:
        return name;
      case 32:
        return name + 'f';
      case 16: {
        if (name == "fabs") {
          return "__habs";
        } else if (name == "round") {
          return "hrint";
        } else {
          return "h" + name;
        }
      }
      default:
        return "";
      }
    } else if (t.is_bfloat16()) {
      if (name == "fabs") {
        return "__habs";
      } else if (name == "round") {
        return "hrint";
      } else {
        return "h" + name;
      }
    } else if (t.is_int() || t.is_uint()) {
      switch (t.bits()) {
      case 32:
        return "__" + name;
      case 64:
        return "__" + name + "ll";
      default:
        return "";
      }
    }
    return "";
  }
};

struct CUDAFastMath : public CUDAMath {
  std::string operator()(DataType t, std::string name) const {
    if (t.is_float() && t.bits() == 32) {
      return "__" + name + 'f';
    } else {
      return CUDAMath::operator()(t, name);
    }
    return "";
  }
};

struct CUDAFastMathTan : public CUDAMath {
  std::string operator()(DataType t, std::string name) const {
    if (t.is_float()) {
      switch (t.bits()) {
      case 64:
        return name;
      // `__tanf` seems to produce some values too deviant from numpy tan
      // version. So, let's use just `tanf` instead.
      case 32:
        return name + 'f';
      case 16:
        return 'h' + name;
      default:
        return "";
      }
    }
    return "";
  }
};

struct CUDAIEEEMath {
  std::string operator()(DataType t, std::string name,
                         std::string rounding_mode) const {
    // float32: all ops with all rounding modes are supported.
    //   Pattern: __<name>_<rm>   (e.g., __fadd_rn, __fmul_rz)
    if (t.is_float() && t.bits() == 32) {
      return "__" + name + "_" + rounding_mode;
    }

    // float64: strip the leading 'f' from <name> and prefix with 'd'.
    //   Pattern: __d<stem>_<rm>  (e.g., fadd -> __dadd_rn)
    if (t.is_float() && t.bits() == 64) {
      // Special case: fp64 FMA is __fma_rn, not __dmaf_rn or __dfmaf_rn.
      if (name == "fmaf") {
        return "__fma_" + rounding_mode;
      }
      // fp64 has no reciprocal-square-root intrinsic — must be composed.
      if (name == "frsqrt") {
        LOG(FATAL) << "IEEE frsqrt is not supported for float64 in CUDA. "
                   << "Use ieee_fsqrt followed by ieee_frcp as a workaround.";
        return "";
      }
      // fadd -> dadd, fsub -> dsub, fmul -> dmul, frcp -> drcp,
      // fsqrt -> dsqrt, fdiv -> ddiv
      std::string base = name;
      if (!base.empty() && base[0] == 'f') {
        base = base.substr(1);
      }
      return "__d" + base + "_" + rounding_mode;
    }

    // float16/bfloat16: half-precision intrinsics only exist for
    // round-to-nearest-even.
    if (t.is_float16() || t.is_bfloat16()) {
      if (rounding_mode != "rn") {
        LOG(FATAL)
            << "IEEE " << name << " with rounding mode '" << rounding_mode
            << "' is not supported for float16/bfloat16 in CUDA. "
            << "Only rounding mode 'rn' is available for half precision.";
        return "";
      }
      // fmaf -> __hfma (not __hmaf)
      if (name == "fmaf") {
        return "__hfma";
      }
      // Unary ops: hsqrt, hrcp, hrsqrt
      if (name == "fsqrt") {
        return "hsqrt";
      }
      if (name == "frcp") {
        return "hrcp";
      }
      if (name == "frsqrt") {
        return "hrsqrt";
      }
      // Binary ops: __hadd_rn, __hsub_rn, __hmul_rn, __hdiv
      if (name == "fdiv") {
        return "__hdiv";
      }
      std::string base = name;
      if (!base.empty() && base[0] == 'f') {
        base = base.substr(1);
      }
      return "__h" + base + "_rn";
    }

    LOG(FATAL) << "IEEE " << name << " is not supported for dtype " << t;
    return "";
  }
};

static std::string GetTileLangFP8Type(DataType type) {
  std::stringstream stream;
  int32_t lanes = type.lanes();
  std::string vec;
  if (type.is_scalar()) {
    vec = "";
  } else if (lanes == 2) {
    vec = "_2";
  } else if (lanes == 4) {
    vec = "_4";
  } else if (lanes == 8) {
    vec = "_8";
  } else if (lanes == 16) {
    vec = "_16";
  } else if (lanes == 32) {
    vec = "_32";
  } else {
    LOG(FATAL)
        << "Only support scalar and vector types of width (2, 4, 8, 16, 32) "
           "for FP8";
  }
  if (type.is_float8_e4m3() || type.is_float8_e4m3fn()) {
    stream << "fp8_e4" << vec << "_t";
  } else if (type.is_float8_e5m2()) {
    stream << "fp8_e5" << vec << "_t";
  } else if (type.is_float8_e8m0fnu()) {
    stream << "fp8_e8" << vec << "_t";
  } else {
    LOG(FATAL) << "Unsupported FP8 type in CUDA codegen but got " << type;
  }
  return stream.str();
}

std::string GetTileLangFP6Type(DataType type) {
  std::stringstream stream;
  int32_t lanes = type.lanes();
  std::string vec;
  if (type.is_scalar()) {
    vec = "";
  } else if (lanes == 2) {
    vec = "x2";
  } else if (lanes == 4) {
    vec = "x4";
  } else if (lanes == 8) {
    vec = "x8";
  } else if (lanes == 16) {
    vec = "x16";
  } else {
    LOG(FATAL)
        << "Only support scalar and vector types of width (2, 4) for FP6";
  }
  stream << "__nv_fp6";
  std::string suffix;
  if (type.code() == DataType::kFloat6_e2m3fn) {
    suffix = "_e2m3";
  } else if (type.code() == DataType::kFloat6_e3m2fn) {
    suffix = "_e3m2";
  } else {
    LOG(FATAL) << "Unsupported FP6 type in CUDA codegen";
  }
  stream << vec << suffix;
  return stream.str();
}

std::string GetTileLangFP4Type(DataType type) {
  if (type.is_float4_e2m1_unpacked()) {
    LOG(FATAL) << "float4_e2m1_unpacked is a SMEM/TMA storage tag and has no "
                  "CUDA register type";
  }

  std::stringstream stream;
  int32_t lanes = type.lanes();
  std::string vec;
  if (type.is_scalar()) {
    vec = "";
  } else if (lanes == 2) {
    vec = "_2";
  } else if (lanes == 4) {
    vec = "_4";
  } else if (lanes == 8) {
    vec = "_8";
  } else if (lanes == 16) {
    vec = "_16";
  } else if (lanes == 32) {
    vec = "_32";
  } else if (lanes == 64) {
    vec = "_64";
  } else {
    LOG(FATAL) << "Only support scalar and vector types of width (2, 4, 8, 16, "
                  "32, 64) for FP4";
  }

  std::string suffix;
  if (type.is_float4_e2m1fn()) {
    suffix = "_e2";
  } else {
    LOG(FATAL) << "Unsupported FP4 type in CUDA codegen";
  }

  stream << "fp4" << suffix << vec << "_t";
  return stream.str();
}

CodeGenTileLangCUDA::CodeGenTileLangCUDA() {
  restrict_keyword_ = "__restrict__";
}

void CodeGenTileLangCUDA::ReserveKeywordsAsUnique_() {
  CodeGenC::ReserveKeywordsAsUnique();
  name_supply_->ReserveName("max");
  name_supply_->ReserveName("min");
  name_supply_->ReserveName("isfinite");
  name_supply_->ReserveName("isinf");
  name_supply_->ReserveName("isnan");

  // skip single precision mathematical functions
  name_supply_->ReserveName("acosf");
  name_supply_->ReserveName("acoshf");
  name_supply_->ReserveName("asinf");
  name_supply_->ReserveName("asinhf");
  name_supply_->ReserveName("atan2f");
  name_supply_->ReserveName("atanf");
  name_supply_->ReserveName("atanhf");
  name_supply_->ReserveName("cbrtf");
  name_supply_->ReserveName("ceilf");
  name_supply_->ReserveName("copysignf");
  name_supply_->ReserveName("cosf");
  name_supply_->ReserveName("coshf");
  name_supply_->ReserveName("cospif");
  name_supply_->ReserveName("cyl_bessel_i0f");
  name_supply_->ReserveName("cyl_bessel_i1f");
  name_supply_->ReserveName("erfcf");
  name_supply_->ReserveName("erfcinvf");
  name_supply_->ReserveName("erfcxf");
  name_supply_->ReserveName("erff");
  name_supply_->ReserveName("erfinvf");
  name_supply_->ReserveName("exp10f");
  name_supply_->ReserveName("exp2f");
  name_supply_->ReserveName("expf");
  name_supply_->ReserveName("expm1f");
  name_supply_->ReserveName("fabsf");
  name_supply_->ReserveName("fdimf");
  name_supply_->ReserveName("fdividef");
  name_supply_->ReserveName("floorf");
  name_supply_->ReserveName("fmaf");
  name_supply_->ReserveName("fmaxf");
  name_supply_->ReserveName("fminf");
  name_supply_->ReserveName("fmodf");
  name_supply_->ReserveName("frexpf");
  name_supply_->ReserveName("hypotf");
  name_supply_->ReserveName("ilogbf");
  name_supply_->ReserveName("j0f");
  name_supply_->ReserveName("j1f");
  name_supply_->ReserveName("jnf");
  name_supply_->ReserveName("ldexpf");
  name_supply_->ReserveName("lgammaf");
  name_supply_->ReserveName("llrintf");
  name_supply_->ReserveName("llroundf");
  name_supply_->ReserveName("log10f");
  name_supply_->ReserveName("log1pf");
  name_supply_->ReserveName("log2f");
  name_supply_->ReserveName("logbf");
  name_supply_->ReserveName("logf");
  name_supply_->ReserveName("lrintf");
  name_supply_->ReserveName("lroundf");
  name_supply_->ReserveName("modff");
  name_supply_->ReserveName("nanf");
  name_supply_->ReserveName("nearbyintf");
  name_supply_->ReserveName("nextafterf");
  name_supply_->ReserveName("norm3df");
  name_supply_->ReserveName("norm4df");
  name_supply_->ReserveName("normcdff");
  name_supply_->ReserveName("normcdfinvf");
  name_supply_->ReserveName("normf");
  name_supply_->ReserveName("powf");
  name_supply_->ReserveName("rcbrtf");
  name_supply_->ReserveName("remainderf");
  name_supply_->ReserveName("remquof");
  name_supply_->ReserveName("rhypotf");
  name_supply_->ReserveName("rintf");
  name_supply_->ReserveName("rnorm3df");
  name_supply_->ReserveName("rnorm4df");
  name_supply_->ReserveName("rnormf");
  name_supply_->ReserveName("roundf");
  name_supply_->ReserveName("rsqrtf");
  name_supply_->ReserveName("scalblnf");
  name_supply_->ReserveName("scalbnf");
  name_supply_->ReserveName("signbit");
  name_supply_->ReserveName("sincosf");
  name_supply_->ReserveName("sincospif");
  name_supply_->ReserveName("sinf");
  name_supply_->ReserveName("sinhf");
  name_supply_->ReserveName("sinpif");
  name_supply_->ReserveName("sqrtf");
  name_supply_->ReserveName("tanf");
  name_supply_->ReserveName("tanhf");
  name_supply_->ReserveName("tgammaf");
  name_supply_->ReserveName("truncf");
  name_supply_->ReserveName("y0f");
  name_supply_->ReserveName("y1f");
  name_supply_->ReserveName("ynf");

  // skip double precision mathematical functions
  name_supply_->ReserveName("acos");
  name_supply_->ReserveName("acosh");
  name_supply_->ReserveName("asin");
  name_supply_->ReserveName("asinh");
  name_supply_->ReserveName("atan");
  name_supply_->ReserveName("atan2");
  name_supply_->ReserveName("atanh");
  name_supply_->ReserveName("cbrt");
  name_supply_->ReserveName("ceil");
  name_supply_->ReserveName("copysign");
  name_supply_->ReserveName("cos");
  name_supply_->ReserveName("cosh");
  name_supply_->ReserveName("cospi");
  name_supply_->ReserveName("cyl_bessel_i0");
  name_supply_->ReserveName("cyl_bessel_i1");
  name_supply_->ReserveName("erf");
  name_supply_->ReserveName("erfc");
  name_supply_->ReserveName("erfcinv");
  name_supply_->ReserveName("erfcx");
  name_supply_->ReserveName("erfinv");
  name_supply_->ReserveName("exp");
  name_supply_->ReserveName("exp10");
  name_supply_->ReserveName("exp2");
  name_supply_->ReserveName("expm1");
  name_supply_->ReserveName("fabs");
  name_supply_->ReserveName("fdim");
  name_supply_->ReserveName("floor");
  name_supply_->ReserveName("fma");
  name_supply_->ReserveName("fmax");
  name_supply_->ReserveName("fmin");
  name_supply_->ReserveName("fmod");
  name_supply_->ReserveName("frexp");
  name_supply_->ReserveName("hypot");
  name_supply_->ReserveName("ilogb");
  name_supply_->ReserveName("j0");
  name_supply_->ReserveName("j1");
  name_supply_->ReserveName("jn");
  name_supply_->ReserveName("ldexp");
  name_supply_->ReserveName("lgamma");
  name_supply_->ReserveName("llrint");
  name_supply_->ReserveName("llround");
  name_supply_->ReserveName("log");
  name_supply_->ReserveName("log10");
  name_supply_->ReserveName("log1p");
  name_supply_->ReserveName("log2");
  name_supply_->ReserveName("logb");
  name_supply_->ReserveName("lrint");
  name_supply_->ReserveName("lround");
  name_supply_->ReserveName("modf");
  name_supply_->ReserveName("nan");
  name_supply_->ReserveName("nearbyint");
  name_supply_->ReserveName("nextafter");
  name_supply_->ReserveName("norm");
  name_supply_->ReserveName("norm3d");
  name_supply_->ReserveName("norm4d");
  name_supply_->ReserveName("normcdf");
  name_supply_->ReserveName("normcdfinv");
  name_supply_->ReserveName("pow");
  name_supply_->ReserveName("rcbrt");
  name_supply_->ReserveName("remainder");
  name_supply_->ReserveName("remquo");
  name_supply_->ReserveName("rhypot");
  name_supply_->ReserveName("rint");
  name_supply_->ReserveName("rnorm");
  name_supply_->ReserveName("rnorm3d");
  name_supply_->ReserveName("rnorm4d");
  name_supply_->ReserveName("round");
  name_supply_->ReserveName("rsqrt");
  name_supply_->ReserveName("scalbln");
  name_supply_->ReserveName("scalbn");
  name_supply_->ReserveName("signbit");
  name_supply_->ReserveName("sin");
  name_supply_->ReserveName("sincos");
  name_supply_->ReserveName("sincospi");
  name_supply_->ReserveName("sinh");
  name_supply_->ReserveName("sinpi");
  name_supply_->ReserveName("sqrt");
  name_supply_->ReserveName("tan");
  name_supply_->ReserveName("tanh");
  name_supply_->ReserveName("tgamma");
  name_supply_->ReserveName("trunc");
  name_supply_->ReserveName("y0");
  name_supply_->ReserveName("y1");
  name_supply_->ReserveName("yn");
}

void CodeGenTileLangCUDA::PrintFuncPrefix(std::ostream &os) {
  os << "extern \"C\" __global__ ";
}

class LaunchConfigExtractor : public tirx::StmtVisitor {
private:
  void VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == tirx::attr::thread_extent) {
      IterVar iv = Downcast<IterVar>(op->node);
      if (iv->var->name_hint == "threadIdx.x" ||
          iv->thread_tag == "threadIdx.x") {
        threadIdx_x_ext = op->value;
      } else if (iv->var->name_hint == "threadIdx.y" ||
                 iv->thread_tag == "threadIdx.y") {
        threadIdx_y_ext = op->value;
      } else if (iv->var->name_hint == "threadIdx.z" ||
                 iv->thread_tag == "threadIdx.z") {
        threadIdx_z_ext = op->value;
      }
    } else if (op->attr_key == tl::attr::kMinBlocksPerSM) {
      if (const IntImmNode *v = op->value.as<IntImmNode>()) {
        min_blocks_per_sm = v->value;
      }
    }
    StmtVisitor::VisitStmt_(op);
  }

public:
  PrimExpr threadIdx_x_ext = Integer(1);
  PrimExpr threadIdx_y_ext = Integer(1);
  PrimExpr threadIdx_z_ext = Integer(1);
  int64_t min_blocks_per_sm = 1; // default to 1
};

class ClusterInfoExtractor : public tirx::StmtVisitor {
private:
  void VisitStmt(const PrimFunc &f) {
    if (f->GetAttr<Array<PrimExpr>>("cluster_dims").has_value()) {
      launch_with_cluster = true;
      auto cluster_dims = f->GetAttr<Array<PrimExpr>>("cluster_dims").value();
      cluster_grid_x_ext = cluster_dims[0].as<IntImmNode>()->value;
      cluster_grid_y_ext = cluster_dims[1].as<IntImmNode>()->value;
      cluster_grid_z_ext = cluster_dims[2].as<IntImmNode>()->value;
      ICHECK(cluster_grid_x_ext > 0 && cluster_grid_y_ext > 0 &&
             cluster_grid_z_ext > 0);
    }
    StmtVisitor::VisitStmt(f->body);
  }

  bool launch_with_cluster = false;
  int64_t cluster_grid_x_ext = 1;
  int64_t cluster_grid_y_ext = 1;
  int64_t cluster_grid_z_ext = 1;

public:
  std::optional<std::tuple<int64_t, int64_t, int64_t>>
  extract(const PrimFunc &f) {
    this->VisitStmt(f);
    if (launch_with_cluster) {
      return std::make_tuple(cluster_grid_x_ext, cluster_grid_y_ext,
                             cluster_grid_z_ext);
    }
    return std::nullopt;
  }
};

void CodeGenTileLangCUDA::PrintExtraAttrs(const PrimFunc &f) {
  LaunchConfigExtractor extractor;
  extractor(f->body);
  arith::Analyzer analyzer;
  PrimExpr threadIdx_ext =
      analyzer.Simplify(extractor.threadIdx_x_ext * extractor.threadIdx_y_ext *
                        extractor.threadIdx_z_ext);
  if (const IntImmNode *const threadIdx_ext_int =
          threadIdx_ext.as<IntImmNode>()) {
    if (threadIdx_ext_int->value == 1) {
      // unable to extract the number of threads per block, hence directly
      // return
      return;
    }
    stream << " __launch_bounds__(" << threadIdx_ext_int->value << ", "
           << extractor.min_blocks_per_sm << ")";
  }
}

void CodeGenTileLangCUDA::EmitPreamble_(std::ostream &os) const {
  // CUDA 13's cuda.h declares CUtensorMap with `alignas(128)`, which MSVC
  // rejects as a function parameter alignment (C2719: "formal parameter
  // requires <N>-byte alignment"). MSVC's hard limit for parameter alignment
  // is 64. NVCC still feeds the kernel signature through MSVC's host
  // frontend on Windows, so any kernel taking `__grid_constant__ const
  // CUtensorMap` by value fails to compile.
  //
  // Older MSVC frontends reject such a parameter, so cap alignas(N) at 64 just
  // for the duration of <cuda.h>'s parsing there. Newer MSVC versions accept
  // the 128-byte aligned parameter, and keeping that alignment avoids
  // CUDA_ERROR_MISALIGNED_ADDRESS at launch time.
  os << "#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940\n";
  os << "#define _tl_orig_alignas alignas\n";
  os << "#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)\n";
  os << "#include <cuda.h>\n";
  os << "#undef alignas\n";
  os << "#define alignas _tl_orig_alignas\n";
  os << "#endif\n";

  if (need_mma_h_) {
    os << "#include <mma.h>\n";
  }
  if (need_mma_instruction_h_) {
    os << "#include <tl_templates/cuda/instruction/mma.h>\n";
  }
  if (need_mma_block_scale_instruction_h_) {
    os << "#include <tl_templates/cuda/instruction/mma_block_scale.h>\n";
  }
  if (need_wgmma_instruction_h_) {
    os << "#include <tl_templates/cuda/instruction/wgmma.h>\n";
  }
  if (need_wgmma_sp_instruction_h_) {
    os << "#include <tl_templates/cuda/instruction/wgmma_sp.h>\n";
  }
  if (need_tcgen05mma_instruction_h_) {
    os << "#include <tl_templates/cuda/instruction/tcgen05mma.h>\n";
  }
  if (need_mma_sm70_instruction_h_) {
    os << "#include <tl_templates/cuda/instruction/mma_sm70.h>\n";
  }
  if (need_mma_sp_instruction_h_) {
    os << "#include <tl_templates/cuda/instruction/mma_sp.h>\n";
  }
  if (need_tcgen05_common_h_) {
    os << "#include <tl_templates/cuda/tcgen_05.h>\n";
  }
  if (need_intrin_h_) {
    os << "#include <tl_templates/cuda/intrin.h>\n";
  }
  if (need_atomic_h_) {
    os << "#include <tl_templates/cuda/atomic.h>\n";
  }
  if (need_math_h_) {
    os << "#include <tl_templates/cuda/math.h>\n";
  }
  if (need_barrier_h_) {
    os << "#include <tl_templates/cuda/barrier.h>\n";
  }
  if (need_copy_h_) {
    os << "#include <tl_templates/cuda/copy.h>\n";
  }
  if (need_copy_sm90_h_ || need_copy_sm100_h_) {
    os << "#include <tl_templates/cuda/copy_sm90.h>\n";
  }
  if (need_copy_sm100_h_) {
    os << "#include <tl_templates/cuda/copy_sm100.h>\n";
  }
  if (enable_fp8_) {
    os << "#include <tl_templates/cuda/cuda_fp8.h>\n";
  }
  if (enable_fp6_) {
    os << "#include <cuda_fp6.h>\n";
  }
  if (enable_fp4_) {
    os << "#include <tl_templates/cuda/cuda_fp4.h>\n";
  }

  if (need_math_constants_h_) {
    os << "#include <math_constants.h>\n";
  }

  if (need_cooperative_groups_) {
    os << "#include <cooperative_groups.h>\n";
  }

  if (need_cluster_h_) {
    os << "#include <tl_templates/cuda/cluster.h>\n";
  }

  if (need_curand_kernel_h_) {
    os << "#include <curand_kernel.h>\n";
  }

  os << "#include <tl_templates/cuda/reduce.h>\n";
  os << "#include <tl_templates/cuda/scan.h>\n";
  os << "#include <tl_templates/cuda/ldsm.h>\n";
  os << "#include <tl_templates/cuda/threadblock_swizzle.h>\n";
  os << "#include <tl_templates/cuda/debug.h>\n";
  os << "#ifdef ENABLE_BF16\n";
  os << "#include <tl_templates/cuda/cuda_bf16_fallbacks.cuh>\n";
  os << "#endif\n";
  os << "\n";
}

void CodeGenTileLangCUDA::VisitStmt_(const tirx::ForNode *op) {
  if (op->kind == tirx::ForKind::kUnrolled) {
    PrintIndent();
    if (unroll_factor.count(op->loop_var.get())) {
      stream << "#pragma unroll "
             << PrintExpr(unroll_factor[op->loop_var.get()]) << "\n";
    } else {
      stream << "#pragma unroll\n";
    }
  }
  // A lexical_alloc_scope spanning the entire loop body is redundant with
  // the loop's own braces; unwrap it to avoid emitting `{ {`.
  Stmt body = op->body;
  while (const auto *attr = body.as<AttrStmtNode>()) {
    if (attr->attr_key != tl::attr::kLexicalAllocScope)
      break;
    body = attr->body;
  }
  For loop = GetRef<For>(op);
  auto *loop_node = loop.CopyOnWrite();
  arith::Analyzer analyzer;
  loop_node->min = analyzer.Simplify(loop_node->min);
  loop_node->extent = analyzer.Simplify(loop_node->extent);
  if (loop_node->step.defined()) {
    loop_node->step = analyzer.Simplify(loop_node->step.value());
  }
  loop_node->body = body;
  CodeGenC::VisitStmt_(loop.get());
}

void CodeGenTileLangCUDA::BindThreadIndex(const IterVar &iv) {
  ICHECK(!var_idmap_.count(iv->var.get()));
  var_idmap_[iv->var.get()] =
      CastFromTo(iv->thread_tag, DataType::UInt(32), iv->var.dtype());
}

void CodeGenTileLangCUDA::PrintType(DataType t, std::ostream &os) { // NOLINT(*)
  int lanes = t.lanes();
  if (t.is_handle()) {
    ICHECK(t.is_scalar()) << "do not yet support vector types";
    os << "void*";
    return;
  }

  if (t.is_void()) {
    os << "void";
    return;
  }

  if (t == tl::CuTensorMapType()) {
    os << "CUtensorMap";
    return;
  }

  bool fail = false;
  if (t.is_float()) {
    switch (t.bits()) {
    case 16:
      enable_fp16_ = true;
      if (t.is_scalar()) {
        os << "half_t";
      } else if (lanes <= 8) {
        // Emit CUDA code to access fp16 vector elements.
        //
        // half4 is stored as uint2
        //
        // h4.x is emitted as *(half2*)(&(u2.x)).x
        // h4.y is emitted as *(half2*)(&(u2.x)).y
        // h4.z is emitted as *(half2*)(&(u2.y)).x
        // h4.w is emitted as *(half2*)(&(u2.y)).y
        //
        ICHECK_EQ(lanes % 2, 0) << "only support even lane for half type";
        os << "uint" << lanes / 2;
      } else if (lanes <= 16) {
        ICHECK_EQ(lanes % 4, 0) << "only support (mod 4 = 0) lanes for half "
                                   "type of more than 8 lanes";
        os << "ulonglong" << lanes / 4;
      } else {
        fail = true;
      }
      break;
    case 32:
      if (lanes <= 4) {
        os << "float";
      } else if (lanes <= 8) {
        // Emit CUDA code to access fp32 vector elements for 4 < lanes <= 8.
        //
        // float8 is stored as ulonglong4
        //
        // f8.v1 is emitted as *(float2*)(&(ul4.x)).x
        // f8.v2 is emitted as *(float2*)(&(ul4.x)).y
        //
        ICHECK_EQ(lanes % 2, 0)
            << "only support even lane for float type with lanes > 4";
        os << "ulonglong" << lanes / 2;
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
    if (!fail && (t.is_scalar() || t.bits() == 16))
      return;
    if (!fail && (lanes > 4 && lanes <= 8 && t.bits() == 32))
      return;
    if (!fail && (lanes >= 2 && lanes <= 4)) {
      os << lanes;
      return;
    }
  } else if (t.is_bfloat16()) {
    enable_bf16_ = true;
    if (t.is_scalar()) {
      os << "bfloat16_t";
    } else if (lanes <= 8) {
      ICHECK_EQ(lanes % 2, 0) << "only support even lane for half type";
      os << "uint" << lanes / 2;
    } else if (lanes <= 16) {
      ICHECK_EQ(lanes % 4, 0) << "only support (mod 4 = 0) lanes for half type "
                                 "of more than 8 lanes";
      os << "ulonglong" << lanes / 4;
    } else {
      fail = true;
    }
    if (!fail)
      return;
  } else if (t.is_float8()) {
    enable_fp8_ = true;
    os << GetTileLangFP8Type(t);
    return;
  } else if (t.is_float6()) {
    enable_fp6_ = true;
    if (t.lanes() <= 4) {
      os << GetTileLangFP6Type(t);
      return;
    }
    fail = true;
  } else if (t.is_float4_e2m1_unpacked()) {
    LOG(FATAL) << "float4_e2m1_unpacked is a SMEM/TMA storage tag and must be "
                  "lowered through shared-memory allocation";
    return;
  } else if (t.is_float4_e2m1fn()) {
    enable_fp4_ = true;
    if (t.lanes() <= 64) {
      os << GetTileLangFP4Type(t);
    } else {
      fail = true;
    }
    return;
  } else if (t.is_tfloat32()) {
    if (t.is_scalar()) {
      os << "tfloat32_t";
    } else if (lanes <= 4) {
      os << "float" << lanes;
    } else if (lanes <= 8) {
      ICHECK_EQ(lanes % 2, 0)
          << "only support even lane for tfloat32 type with lanes > 4";
      os << "ulonglong" << lanes / 2;
    } else {
      fail = true;
    }
    if (!fail)
      return;
  } else if (t == DataType::Bool()) {
    os << "bool";
    return;
  } else if (t.is_vector_bool()) {
    // CUDA does not support bool vectors.
    // Use ushort vectors to represent instead.
    int n = t.lanes();
    if (n <= 4) {
      os << "ushort" << n;
      return;
    }
  } else if (t.is_uint() || t.is_int()) {
    if (t.is_uint()) {
      os << "u";
    }
    switch (t.bits()) {
    case 1: {
      if (t.is_scalar()) {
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
        LOG(FATAL) << "Cannot convert type " << t << " to CUDA type!";
      }
    }
    case 4: {
      if (t.is_scalar()) {
        enable_int8_ = true;
        if (!t.is_uint()) {
          os << "signed char";
        } else {
          os << "char";
        }
        return;
      } else if (t.lanes() == 2) {
        // Two packed 4-bit lanes occupy exactly one byte.
        enable_int8_ = true;
        os << "int8_t";
        return;
      } else if (t.lanes() == 4) {
        os << "int16_t";
        return;
      } else if (t.lanes() == 8) {
        // directly 8 4-bit int in integer.
        os << "int";
        return;
      } else if (t.lanes() == 16) {
        os << "int2";
        return;
      } else if (t.lanes() == 32) {
        os << "int4";
        return;
      } else if (t.lanes() == 64) {
        // 256 bits; CUDA has no (u)int8 vector type, use (u)longlong4 like
        // int8x32.
        os << "longlong4";
        return;
      } else {
        LOG(FATAL) << "Cannot convert type " << t << " to CUDA type!";
      }
    }
    case 8: {
      if (t.lanes() == 4) {
        // directly 4 8 bit int in integer.
        enable_int8_ = true;

        // We use int for int8x4 instead of char4 because using char4 is
        // likely to produce extra instructions to pack four int8 elements
        // into 32-bit data.
        os << "int";
        return;
      } else if (t.lanes() == 8) {
        enable_int8_ = true;
        os << "int2";
        return;
      } else if (t.lanes() == 16) {
        enable_int8_ = true;
        os << "int4";
        return;
      } else if (t.lanes() == 32) {
        enable_int8_ = true;
        os << "longlong4";
        return;
      } else if (!t.is_uint() && t.is_scalar()) {
        os << "signed char";
        break;
      } else {
        os << "char";
        break;
      }
    }
    case 16: {
      if (t.is_scalar()) {
        os << "short";
      } else if (t.lanes() <= 4) {
        os << "short" << lanes;
      } else if (t.lanes() <= 8) {
        // Emit CUDA code to access int16 vector elements.
        //
        // short4 is stored as int2
        //
        // s4.x is emitted as *(short2*)(&(i2.x)).x
        // s4.y is emitted as *(short2*)(&(i2.x)).y
        // s4.z is emitted as *(short2*)(&(i2.y)).x
        // s4.w is emitted as *(short2*)(&(i2.y)).y
        //
        ICHECK_EQ(t.lanes() % 2, 0)
            << "only support even lane for shorT type with lanes > 4";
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
      if (t.is_scalar()) {
        os << "int";
      } else if (t.lanes() <= 4) {
        os << "int" << t.lanes();
      } else if (t.lanes() <= 8) {
        // Emit CUDA code to access int32 vector elements for 4 < lanes <= 8.
        //
        // int8 is stored as longlong4
        //
        // i8.v1 is emitted as *(int2*)(&(l4.x)).x
        // i8.v2 is emitted as *(int2*)(&(l4.x)).y
        //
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
      if (t.is_scalar()) {
        os << "int64_t";
      } else if (t.lanes() == 2) {
        os << "longlong2";
      } else if (t.lanes() == 3) {
        os << "longlong3";
      } else if (t.lanes() == 4) {
        os << "longlong4";
      } else {
        fail = true;
      }
      if (!fail) {
        return;
      }
      break;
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
  LOG(FATAL) << "Cannot convert type " << t << " to CUDA type";
}

void CodeGenTileLangCUDA::PrintVecConstructor(DataType t,
                                              std::ostream &os) { // NOLINT(*)
  if ((t.is_int() || t.is_uint()) && t.bits() == 4 && t.lanes() == 2) {
    os << (t.is_uint() ? "tl_pack_uint4x2" : "tl_pack_int4x2");
    return;
  }
  // fp4/fp8 vector structs have no per-lane-count constructor; a variadic
  // packer builds them from one scalar element per lane.
  if (t.is_float4_e2m1fn() && t.lanes() >= 2) {
    os << "tl::make_fp4_vec<";
    PrintType(t, os);
    os << ">";
    return;
  }
  if (t.is_float8() && t.lanes() >= 2) {
    os << "tl::make_vec<";
    PrintType(t, os);
    os << ">";
    return;
  }
  CodeGenC::PrintVecConstructor(t, os);
}

void CodeGenTileLangCUDA::EmitPackedX2Call(const std::string &tl_func,
                                           DataType t,
                                           const std::vector<PrimExpr> &args,
                                           std::ostream &os) {
  // Decompose into lanes/2 independent x2 packed operations.
  //
  // Vector type → CUDA struct mapping:
  //   bf16/fp16 x2..x8  -> uint1..uint4  (one packed x2 pair per field)
  //   bf16/fp16 x12/x16 -> ulonglong3/4 (two packed x2 pairs per field)
  //   f32x2  -> float2 {.x, .y}
  //   f32x4  -> float4 {.x,.y,.z,.w}
  //   f32x6/x8 -> ulonglong3/4 (one float2 pair per field)
  //
  // For bf16/fp16: each 32-bit field already packs a pair of elements,
  //   so we apply tl::*2 on each field directly for <= 8 lanes. For
  //   12/16 lanes, each 64-bit field stores two x2 pairs.
  // For f32: float4 stores pairs at {x,z}; ulonglong3/4 stores one
  //   float2 pair per field at {x,y,z,w}.
  int lanes = t.lanes();
  bool is_bf16x2 = t.is_bfloat16();
  bool is_fp16x2 = t.is_float16();
  int num_pairs = lanes / 2;
  static const char access[] = {'x', 'y', 'z', 'w'};

  std::string sret = name_supply_->FreshName("_");
  this->PrintIndent();
  this->PrintType(t, stream);
  stream << ' ' << sret << ";\n";
  int ssa_scope = BeginScope();
  {
    std::vector<std::string> packed_vecs;
    packed_vecs.reserve(args.size());
    for (const PrimExpr &arg : args) {
      packed_vecs.push_back(SSAGetID(PrintExpr(arg), arg.dtype()));
    }

    if (is_bf16x2 || is_fp16x2) {
      std::string native_type = is_bf16x2 ? "__nv_bfloat162" : "__half2";
      auto make_half_pair = [&](const std::string &vec_name,
                                const std::string &field, int pair_offset) {
        std::string pair = "tl::from_uint1<";
        pair += native_type;
        pair += ">(";
        if (lanes <= 8) {
          pair += "*(uint1*)(&(";
          pair += vec_name;
          pair += ".";
          pair += field;
          pair += "))";
        } else {
          pair += "*(((uint1*)(&(";
          pair += vec_name;
          pair += ".";
          pair += field;
          pair += "))) + ";
          pair += std::to_string(pair_offset);
          pair += ")";
        }
        pair += ")";
        return pair;
      };
      for (int p = 0; p < num_pairs; ++p) {
        int field_idx = lanes <= 8 ? p : (p / 2);
        ICHECK_LT(field_idx, 4);
        int pair_offset = lanes <= 8 ? 0 : (p % 2);
        std::string field(1, access[field_idx]);
        std::vector<std::string> pair_args;
        pair_args.reserve(packed_vecs.size());
        for (const auto &vec_name : packed_vecs) {
          pair_args.push_back(make_half_pair(vec_name, field, pair_offset));
        }
        this->PrintIndent();
        if (lanes <= 8) {
          stream << "*(uint1*)(&(" << sret << "." << field
                 << ")) = tl::to_uint1(tl::" << tl_func << "(";
        } else {
          stream << "*(((uint1*)(&(" << sret << "." << field << "))) + "
                 << pair_offset << ") = tl::to_uint1(tl::" << tl_func << "(";
        }
        stream << pair_args[0];
        for (size_t i = 1; i < pair_args.size(); ++i) {
          stream << ", " << pair_args[i];
        }
        stream << "));\n";
      }
    } else {
      // f32: apply tl::*2 on each consecutive pair of float fields,
      // reinterpreted as float2.
      auto make_float_pair = [&](const std::string &vec_name,
                                 const std::string &field) {
        return "*(float2*)(&(" + vec_name + "." + field + "))";
      };
      for (int p = 0; p < num_pairs; ++p) {
        int field_idx = lanes <= 4 ? (p * 2) : p;
        ICHECK_LT(field_idx, 4);
        std::string field(1, access[field_idx]);
        std::vector<std::string> pair_args;
        pair_args.reserve(packed_vecs.size());
        for (const auto &vec_name : packed_vecs) {
          pair_args.push_back(make_float_pair(vec_name, field));
        }
        this->PrintIndent();
        stream << "*(float2*)(&(" << sret << "." << field
               << ")) = tl::" << tl_func << "(" << pair_args[0];
        for (size_t i = 1; i < pair_args.size(); ++i) {
          stream << ", " << pair_args[i];
        }
        stream << ");\n";
      }
    }
  }
  EndScope(ssa_scope);
  os << sret;
}

void CodeGenTileLangCUDA::EmitPerLaneScalarCall(
    const std::string &func_name, DataType t, const std::vector<PrimExpr> &args,
    std::ostream &os) {
  std::string sret = name_supply_->FreshName("_");
  this->PrintIndent();
  this->PrintType(t, stream);
  stream << ' ' << sret << ";\n";
  int ssa_scope = BeginScope();
  {
    std::vector<std::string> vec_ids;
    vec_ids.reserve(args.size());
    for (const PrimExpr &arg : args) {
      vec_ids.push_back(SSAGetID(PrintExpr(arg), arg.dtype()));
    }
    for (int i = 0; i < t.lanes(); ++i) {
      std::ostringstream value_temp;
      value_temp << func_name << "(";
      for (size_t j = 0; j < vec_ids.size(); ++j) {
        if (j != 0) {
          value_temp << ", ";
        }
        PrintVecElemLoad(vec_ids[j], args[j].dtype(), i, value_temp);
      }
      value_temp << ")";
      PrintVecElemStore(sret, t, i, value_temp.str());
    }
  }
  EndScope(ssa_scope);
  os << sret;
}

void CodeGenTileLangCUDA::PrintVecBinaryOp(const std::string &op, DataType t,
                                           PrimExpr lhs, PrimExpr rhs,
                                           std::ostream &os) { // NOLINT(*)
  if (TryEmitPackedBinaryOp_(op, t, lhs, rhs, os)) {
    return;
  }

  // Declare the result.
  std::string sret = name_supply_->FreshName("_");
  this->PrintIndent();
  this->PrintType(t, stream);
  stream << ' ' << sret << ";\n";
  int ssa_scope = BeginScope();
  {
    std::string vlhs = SSAGetID(PrintExpr(lhs), lhs.dtype());
    std::string vrhs = SSAGetID(PrintExpr(rhs), rhs.dtype());
    if (!TryEmitPackedComparison_(op, t, lhs.dtype(), rhs.dtype(), vlhs, vrhs,
                                  sret)) {
      EmitScalarizedBinaryOp_(op, t, lhs.dtype(), rhs.dtype(), vlhs, vrhs,
                              sret);
    }
  }
  EndScope(ssa_scope);
  os << sret;
}

bool CodeGenTileLangCUDA::TryEmitPackedBinaryOp_(const std::string &op,
                                                 DataType result_type,
                                                 const PrimExpr &lhs,
                                                 const PrimExpr &rhs,
                                                 std::ostream &os) {
  // Fast-path for packed x2 arithmetic (float32x2, bfloat16x2, float16x2).
  //
  // For float32x2: PTX `.f32x2` instructions are available on SM100+.
  // For bfloat16x2 / float16x2: native packed half-precision instructions
  // (__hadd2, __hsub2, etc.) are available on SM80+ (bf16) / SM53+ (fp16).
  // The tl::*2 C++ helpers have compile-time arch guards with scalar
  // fallbacks, so we can emit them unconditionally for 16-bit types.
  //
  // When lanes > 2 and is even, we decompose the vector operation into
  // lanes/2 independent x2 packed operations on consecutive pairs.
  if (!CanEmitPackedX2Math(result_type)) {
    return false;
  }
  const char *packed_name = GetPackedBinaryOpName(op);
  if (packed_name == nullptr) {
    return false;
  }
  std::string tl_func = packed_name;
  std::vector<PrimExpr> packed_args{lhs, rhs};
  if (op == "+") {
    // Fuse packed mul+add here instead of relying on NVCC to recover
    // packed FMA from tl::mul2/tl::add2 (or the underlying __fmul2 /
    // __fadd2-style helpers). Once the pairwise ops are emitted as
    // separate calls, NVCC does not reliably contract them back to fma2.
    auto try_fuse_mul_add = [&](const PrimExpr &maybe_mul,
                                const PrimExpr &addend) -> bool {
      const MulNode *mul = maybe_mul.as<MulNode>();
      if (mul == nullptr || mul->dtype != result_type ||
          mul->a.dtype() != result_type || mul->b.dtype() != result_type ||
          addend.dtype() != result_type) {
        return false;
      }
      tl_func = "fma2";
      packed_args = {mul->a, mul->b, addend};
      return true;
    };
    if (!try_fuse_mul_add(lhs, rhs)) {
      try_fuse_mul_add(rhs, lhs);
    }
  }
  EmitPackedX2Call(tl_func, result_type, packed_args, os);
  return true;
}

bool CodeGenTileLangCUDA::TryEmitPackedComparison_(
    const std::string &op, DataType result_type, DataType lhs_type,
    DataType rhs_type, const std::string &lhs, const std::string &rhs,
    const std::string &result) {
  // Comparisons return bool vectors, not the input floating-point dtype.
  // Keep their packed path separate from CanEmitPackedX2Math(result_type).
  // CUDA bool carriers currently support at most four lanes.
  const char *comparison = GetPackedComparisonSuffix(op);
  int lanes = result_type.lanes();
  if (comparison == nullptr || !result_type.is_vector_bool() ||
      (lanes != 2 && lanes != 4) || lhs_type != rhs_type ||
      lhs_type.lanes() != lanes ||
      !(lhs_type.is_float16() || lhs_type.is_bfloat16())) {
    return false;
  }

  // The mask intrinsics arrived in CUDA 12. BF16 packed set requires SM90;
  // retain the scalar path for older toolkits/architectures without PTX.
  stream << "#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= "
         << (lhs_type.is_bfloat16() ? 900 : 530)
         << ") && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000)\n";
  std::string native_type =
      lhs_type.is_bfloat16() ? "__nv_bfloat162" : "__half2";
  for (int pair = 0; pair < lanes / 2; ++pair) {
    std::string field = pair == 0 ? ".x" : ".y";
    std::string mask = name_supply_->FreshName("cmp_mask");
    PrintIndent();
    stream << "uint " << mask << " = __h" << comparison << "2_mask("
           << "tl::from_uint1<" << native_type << ">(make_uint1(" << lhs
           << field << ")), tl::from_uint1<" << native_type << ">(make_uint1("
           << rhs << field << ")));\n";
    // Each true mask lane is 0xffff. Normalize to 0/1 so casts and boolean
    // arithmetic retain the same semantics as the scalar comparison path.
    PrintVecElemStore(result, result_type, pair * 2, "(" + mask + " & 1u)");
    PrintVecElemStore(result, result_type, pair * 2 + 1,
                      "((" + mask + " >> 16) & 1u)");
  }
  stream << "#else\n";
  EmitScalarizedBinaryOp_(op, result_type, lhs_type, rhs_type, lhs, rhs,
                          result);
  stream << "#endif\n";
  return true;
}

void CodeGenTileLangCUDA::EmitScalarizedBinaryOp_(
    const std::string &op, DataType result_type, DataType lhs_type,
    DataType rhs_type, const std::string &lhs, const std::string &rhs,
    const std::string &result) {
  for (int lane = 0; lane < result_type.lanes(); ++lane) {
    std::ostringstream value;
    if (isalpha(op[0])) {
      value << op << "(";
      PrintVecElemLoad(lhs, lhs_type, lane, value);
      value << ", ";
      PrintVecElemLoad(rhs, rhs_type, lane, value);
      value << ")";
    } else {
      value << "(";
      PrintVecElemLoad(lhs, lhs_type, lane, value);
      value << op;
      PrintVecElemLoad(rhs, rhs_type, lane, value);
      value << ")";
    }
    PrintVecElemStore(result, result_type, lane, value.str());
  }
}

void CodeGenTileLangCUDA::PrintVecElemLoad(const std::string &vec, DataType t,
                                           int i,
                                           std::ostream &os) { // NOLINT(*)
  if (t.is_scalar()) {
    os << vec;
    return;
  }

  static const char access[] = {'x', 'y', 'z', 'w'};
  ICHECK(i >= 0 && i < 256 / t.bits())
      << "i: " << i << " t: " << t << " t.bits(): " << t.bits()
      << " t.lanes(): " << t.lanes();
  bool is_packed_int4 = t.bits() == 4 && (t.is_int() || t.is_uint());
  if (is_packed_int4) {
    std::ostringstream packed_byte;
    packed_byte << "((const unsigned char*)(&(" << vec << ")))[" << i / 2
                << "]";
    int shift = i % 2 * 4;
    if (t.is_uint()) {
      os << "((static_cast<unsigned int>(" << packed_byte.str() << ") >> "
         << shift << ") & 0x0fu)";
    } else {
      os << "((static_cast<int>((static_cast<unsigned int>("
         << packed_byte.str() << ") >> " << shift << ") & 0x0fu) ^ 8) - 8)";
    }
  } else if (t.bits() == 8 && (t.is_int() || t.is_uint())) {
    std::string type_name = t.is_int() ? "char" : "unsigned char";
    if (t.lanes() == 2 || t.lanes() == 3) {
      os << vec << "." << access[i % t.lanes()];
    } else if (t.lanes() <= 16) {
      std::string ac = t.lanes() == 4 ? vec : (vec + "." + access[i / 4]);
      os << "((" << type_name << ")(" << ac << " >> " << i % 4 * 8 << "))";
    } else {
      ICHECK(t.lanes() == 32);
      std::string ac = vec + "." + access[i / 8];
      os << "((" << type_name << ")(" << ac << " >> " << i % 8 * 8 << "))";
    }
  } else if (t.is_float16()) {
    if (t.lanes() <= 8) {
      os << "((half2*)(&(" << vec << "." << access[i / 2] << ")))->"
         << access[i % 2];
    } else {
      os << "(((half2*)(&(" << vec << "." << access[i / 4] << "))) + "
         << (i / 2 % 2) << ")->" << access[i % 2];
    }
  } else if (t.is_bfloat16()) {
    if (t.lanes() <= 8) {
      os << "((nv_bfloat162*)(&(" << vec << "." << access[i / 2] << ")))->"
         << access[i % 2];
    } else {
      os << "(((nv_bfloat162*)(&(" << vec << "." << access[i / 4] << "))) + "
         << (i / 2 % 2) << ")->" << access[i % 2];
    }
  } else if (t.is_float8()) {
    os << vec;
    // fp8_e5_32_t
    if (t.lanes() >= 32)
      os << "." << access[i / 16];
    // fp8_e5_16_t
    if (t.lanes() >= 16)
      os << "." << access[(i % 16) / 8];
    // fp8_e5_8_t
    if (t.lanes() >= 8)
      os << "." << access[(i % 8) / 4];
    // fp8_e5_4_t or fp8_e5_2_t
    os << "." << access[i % 4];
  } else if (t.is_float4_e2m1fn()) {
    os << vec;
    // fp4_e2_64_t
    if (t.lanes() >= 64)
      os << "." << access[i / 32];
    // fp4_e2_32_t
    if (t.lanes() >= 32)
      os << "." << access[(i % 32) / 16];
    // fp4_e2_16_t
    if (t.lanes() >= 16)
      os << "." << access[(i % 16) / 8];
    // fp4_e2_8_t
    if (t.lanes() >= 8)
      os << "." << access[(i % 8) / 4];
    // fp4_e2_4_t -> fp4_e2_2_t member
    if (t.lanes() >= 4)
      os << "." << access[(i % 4) / 2];
    // fp4_e2_2_t -> method call x() or y()
    os << "." << access[i % 2] << "()";
  } else if (t.lanes() > 4 && t.lanes() <= 8) {
    std::string type_name;
    if (t.bits() == 16) {
      if (t.is_int()) {
        type_name = "short";
      } else if (t.is_uint()) {
        type_name = "ushort";
      }
    } else if (t.bits() == 32) {
      if (t.is_int()) {
        type_name = "int";
      } else if (t.is_uint()) {
        type_name = "uint";
      } else if (t.is_float() || t.is_tfloat32()) {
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

void CodeGenTileLangCUDA::PrintVecElemStore(const std::string &vec, DataType t,
                                            int i, const std::string &value) {
  this->PrintIndent();
  static const char access[] = {'x', 'y', 'z', 'w'};
  ICHECK(i >= 0 && i < 256 / t.bits());
  bool is_packed_int4 = t.bits() == 4 && (t.is_int() || t.is_uint());
  if (is_packed_int4) {
    std::ostringstream packed_byte;
    packed_byte << "((unsigned char*)(&(" << vec << ")))[" << i / 2 << "]";
    stream << packed_byte.str() << " = ";
    // Packed vector temporaries are initialized in ascending lane order.
    // Each even lane starts a new byte; each odd lane preserves the low
    // nibble written immediately before it.
    if (i % 2 != 0) {
      stream << "(" << packed_byte.str() << " & 0x0fu) | ";
    }
    stream << "((static_cast<unsigned int>(" << value << ") & 0x0fu) << "
           << i % 2 * 4 << ");\n";
  } else if (t.bits() == 8 && (t.is_int() || t.is_uint())) {
    if (t.lanes() == 2 || t.lanes() == 3) {
      stream << vec << '.' << access[i % t.lanes()] << "="
             << "(" << value << ");\n";
    } else if (t.lanes() <= 16) {
      std::string ac = t.lanes() == 4 ? vec : (vec + "." + access[i / 4]);
      stream << ac << "=";
      // Do not read the first undef lane.
      if (i % 4 != 0) {
        stream << ac << " & ~(0x000000ff << " << i % 4 * 8 << ") |";
      }
      stream << "(" << value << " << " << i % 4 * 8 << ");\n";
    } else {
      ICHECK(t.lanes() == 32);
      std::string ac = vec + "." + access[i / 8];
      stream << ac << "=";
      // Do not read the first undef lane.
      if (i % 8 != 0) {
        stream << ac << " & ~(static_cast<unsigned long long>(0x000000ffu) << "
               << i % 8 * 8 << ") |";
      }
      stream << "((static_cast<unsigned long long>(" << value
             << ") & 0xffULL) << " << i % 8 * 8 << ");\n";
    }
  } else if (t.is_float16()) {
    if (t.lanes() <= 8) {
      stream << "((half2*)(&(" << vec << "." << access[i / 2] << ")))->"
             << access[i % 2] << " = " << value << ";\n";
    } else {
      stream << "(((half2*)(&(" << vec << "." << access[i / 4] << "))) + "
             << (i / 2 % 2) << ")->" << access[i % 2] << " = " << value
             << ";\n";
    }
  } else if (t.is_bfloat16()) {
    if (t.lanes() <= 8) {
      stream << "((nv_bfloat162*)(&(" << vec << "." << access[i / 2] << ")))->"
             << access[i % 2] << " = " << value << ";\n";
    } else {
      stream << "(((nv_bfloat162*)(&(" << vec << "." << access[i / 4]
             << "))) + " << (i / 2 % 2) << ")->" << access[i % 2] << " = "
             << value << ";\n";
    }
  } else if (t.is_float8()) {
    stream << vec;
    // fp8_e5_32_t
    if (t.lanes() >= 32)
      stream << "." << access[i / 16];
    // fp8_e5_16_t
    if (t.lanes() >= 16)
      stream << "." << access[(i % 16) / 8];
    // fp8_e5_8_t
    if (t.lanes() >= 8)
      stream << "." << access[(i % 8) / 4];
    // fp8_e5_4_t or fp8_e5_2_t
    stream << "." << access[i % 4] << " = " << value << ";\n";
  } else if (t.lanes() > 4 && t.lanes() <= 8) {
    std::string type_name;
    if (t.bits() == 16) {
      if (t.is_int()) {
        type_name = "short";
      } else if (t.is_uint()) {
        type_name = "ushort";
      }
    } else if (t.bits() == 32) {
      if (t.is_int()) {
        type_name = "int";
      } else if (t.is_uint()) {
        type_name = "uint";
      } else if (t.is_float() || t.is_tfloat32()) {
        type_name = "float";
      }
    }
    ICHECK(!type_name.empty());
    stream << "((" << type_name << "2*)(&(" << vec << "." << access[i / 2]
           << ")))->" << access[i % 2] << " = " << value << ";\n";
  } else if (t.is_float4_e2m1fn()) {
    stream << vec;
    // fp4_e2_64_t
    if (t.lanes() >= 64)
      stream << "." << access[i / 32];
    // fp4_e2_32_t
    if (t.lanes() >= 32)
      stream << "." << access[(i % 32) / 16];
    // fp4_e2_16_t
    if (t.lanes() >= 16)
      stream << "." << access[(i % 16) / 8];
    // fp4_e2_8_t
    if (t.lanes() >= 8)
      stream << "." << access[(i % 8) / 4];
    // fp4_e2_4_t -> fp4_e2_2_t member
    if (t.lanes() >= 4)
      stream << "." << access[(i % 4) / 2];
    // fp4_e2_2_t -> set_x() or set_y()
    stream << ".set_" << access[i % 2] << "(" << value << ");\n";
  } else {
    stream << vec << "." << access[i] << " = " << value << ";\n";
  }
}

void CodeGenTileLangCUDA::PrintStorageSync(const CallNode *op) {
  auto args = op->args;
  const std::string &sync = args[0].as<StringImmNode>()->value;
  if (sync == "warp") {
    // DO nothing.
  } else if (sync == "shared" || sync == "shared.dyn") {
    this->PrintIndent();
    if (args.size() == 1) {
      this->stream << "__syncthreads();\n";
    } else if (args.size() == 2) {
      ICHECK(args[1].dtype().is_int())
          << "storage_sync barrier_id must be integer type, got "
          << args[1].dtype();
      this->stream << "tl::__sync_thread_partial(" << PrintExpr(args[1])
                   << ");\n";
    } else if (args.size() == 3) {
      ICHECK(args[1].dtype().is_int())
          << "storage_sync barrier_id must be integer type, got "
          << args[1].dtype();
      ICHECK(args[2].dtype().is_int())
          << "storage_sync thread_count must be integer type, got "
          << args[2].dtype();
      this->stream << "tl::__sync_thread_partial(" << PrintExpr(args[1]) << ", "
                   << PrintExpr(args[2]) << ");\n";
    } else {
      LOG(FATAL) << "Invalid number of arguments for storage sync: "
                 << args.size();
    }
  } else if (sync == "cluster") {
    need_cluster_h_ = true;
    this->PrintIndent();
    this->stream << "tl::cluster_sync();\n";
  } else if (sync == "global") {
    LOG(FATAL) << "Global storage sync is no longer supported";
  }
}

void CodeGenTileLangCUDA::PrintStorageScope(const std::string &scope,
                                            std::ostream &os) { // NOLINT(*)
  ICHECK_NE(scope, "global")
      << "Cannot allocate global memory when targeting CUDA. You must pass "
         "all global arrays as input instead";
  if (scope == "shared" || scope == "shared.barrier" ||
      scope == "shared.cluster_barrier") {
    os << "__shared__ __align__(" << barrier_alignment_bytes_ << ") ";
  } else if (scope == "shared.dyn") {
    os << "extern __shared__ __align__(1024) ";
  }
}

std::string CodeGenTileLangCUDA::CastFromTo(std::string value, DataType from,
                                            DataType target) {
  if (from == target)
    return value;
  std::ostringstream os;
  if (from.is_scalar() && target.is_scalar() &&
      (IsLowPrecisionFloat(from) || IsLowPrecisionFloat(target))) {
    os << "tl::cast<";
    this->PrintType(target, os);
    os << ">(" << value << ")";
    return os.str();
  }
  os << "((";
  this->PrintType(target, os);
  os << ")" << value << ")";
  return os.str();
}

void CodeGenTileLangCUDA::VisitExpr_(const CastNode *op, std::ostream &os) {
  DataType from_ty = op->value.dtype();
  DataType target_ty = op->dtype;
  ICHECK_EQ(target_ty.lanes(), from_ty.lanes());

  // Cast(e4m3, Cast(f32, e2m1)) with default rounding equals Cast(e4m3, e2m1):
  // every E2M1 value, including -0, is representable in E4M3, so the f32
  // detour cannot change the result. Fold it so the direct transcode applies.
  if (const auto *inner = op->value.as<CastNode>();
      inner && op->annotations.empty() && inner->annotations.empty() &&
      from_ty.is_float() && from_ty.bits() == 32 &&
      inner->value.dtype().is_float4_e2m1fn() &&
      (target_ty.is_float8_e4m3() || target_ty.is_float8_e4m3fn())) {
    os << PrintExpr(tirx::Cast(target_ty, inner->value));
    return;
  }

  // Decode the optional rounding/saturation/rbits hints stashed in
  // `op->annotations` (see CastNode docstring for the convention).
  auto get_str_anno = [&](const char *key) -> std::string {
    auto it = op->annotations.find(key);
    if (it == op->annotations.end())
      return "";
    return Downcast<StringImm>((*it).second)->value;
  };
  auto get_bool_anno = [&](const char *key, bool dflt) -> bool {
    auto it = op->annotations.find(key);
    if (it == op->annotations.end())
      return dflt;
    return Downcast<IntImm>((*it).second)->value != 0;
  };
  auto get_expr_anno = [&](const char *key) -> Optional<PrimExpr> {
    auto it = op->annotations.find(key);
    if (it == op->annotations.end())
      return std::nullopt;
    return Downcast<PrimExpr>((*it).second);
  };
  std::string cast_round = get_str_anno("round");
  bool cast_sat = get_bool_anno("sat", true);
  Optional<PrimExpr> cast_rbits = get_expr_anno("rbits");

  if (cast_round == "rn" && from_ty.is_float() && from_ty.bits() == 32 &&
      target_ty.is_tfloat32()) {
    ICHECK(!cast_rbits.defined())
        << "rbits is only supported with stochastic rounding, not round='rn'";
    std::string cast_func = std::string("tl::__tl_cvt_f32_to_tf32_rn<") +
                            (cast_sat ? "true>" : "false>");
    if (from_ty.is_scalar()) {
      os << cast_func << "(" << PrintExpr(op->value) << ")";
      return;
    }
    std::string src = SSAGetID(PrintExpr(op->value), from_ty);
    std::string sret = name_supply_->FreshName("_");
    PrintIndent();
    PrintType(target_ty, stream);
    stream << ' ' << sret << ";\n";
    for (int i = 0; i < from_ty.lanes(); ++i) {
      std::ostringstream val;
      val << cast_func << "(";
      PrintVecElemLoad(src, from_ty, i, val);
      val << ")";
      PrintVecElemStore(sret, target_ty, i, val.str());
    }
    os << sret;
    return;
  }

  // Scalar fp8 <-> half via the __tl_cvt helpers; the default cast detours
  // through fp32.
  if (from_ty.is_scalar() && cast_round.empty() && target_ty.is_float16() &&
      tl::IsCudaVectorizableFP8(from_ty)) {
    bool is_e4m3 = from_ty.is_float8_e4m3() || from_ty.is_float8_e4m3fn();
    std::string interp = is_e4m3 ? "__NV_E4M3" : "__NV_E5M2";
    os << "half_t(__tl_cvt_fp8_to_half((" << PrintExpr(op->value) << ").raw(), "
       << interp << "))";
    return;
  }

  if (from_ty.is_scalar() && cast_round.empty() && from_ty.is_float16() &&
      tl::IsCudaVectorizableFP8(target_ty)) {
    bool is_e4m3 = target_ty.is_float8_e4m3() || target_ty.is_float8_e4m3fn();
    std::string interp = is_e4m3 ? "__NV_E4M3" : "__NV_E5M2";
    this->PrintType(target_ty, os);
    os << "::bitcast(__tl_cvt_half_to_fp8((" << PrintExpr(op->value)
       << ").to_half(), " << interp << "))";
    return;
  }

  // Scalar fp8 <-> bfloat16: same idea, via the native/PTX helpers.
  if (from_ty.is_scalar() && cast_round.empty() && target_ty.is_bfloat16() &&
      tl::IsCudaVectorizableFP8(from_ty)) {
    bool is_e4m3 = from_ty.is_float8_e4m3() || from_ty.is_float8_e4m3fn();
    std::string interp = is_e4m3 ? "__NV_E4M3" : "__NV_E5M2";
    os << "bfloat16_t(__tl_cvt_fp8_to_bfloat16((" << PrintExpr(op->value)
       << ").raw(), " << interp << "))";
    return;
  }

  if (from_ty.is_scalar() && cast_round.empty() && from_ty.is_bfloat16() &&
      tl::IsCudaVectorizableFP8(target_ty)) {
    bool is_e4m3 = target_ty.is_float8_e4m3() || target_ty.is_float8_e4m3fn();
    std::string interp = is_e4m3 ? "__NV_E4M3" : "__NV_E5M2";
    this->PrintType(target_ty, os);
    os << "::bitcast(__tl_cvt_bfloat16_to_fp8((" << PrintExpr(op->value)
       << ").to_nv_bfloat16(), " << interp << "))";
    return;
  }

  // Scalar fp4 (E2M1) -> fp8 (E4M3): exact bit transcode.
  if (from_ty.is_scalar() && cast_round.empty() && from_ty.is_float4_e2m1fn() &&
      (target_ty.is_float8_e4m3() || target_ty.is_float8_e4m3fn())) {
    this->PrintType(target_ty, os);
    os << "::bitcast(__tl_cvt_e2m1_to_e4m3((" << PrintExpr(op->value)
       << ").__x))";
    return;
  }

  // Emit simple C-style type conversion for scalar casts without custom
  // rounding.
  if (from_ty.is_scalar() && cast_round.empty())
    return CodeGenC::VisitExpr_(op, os);

  // We could emit make_float4 like calls, but the emitted code looks
  // too compact to read. Emit this as vectorized unary ops.
  std::string sret = name_supply_->FreshName("_");
  this->PrintIndent();
  this->PrintType(target_ty, stream);
  stream << ' ' << sret << ";\n";
  std::string src = SSAGetID(PrintExpr(op->value), from_ty);

  int lanes = from_ty.lanes();

  auto PrintVectorizedCast =
      [&](const std::string &cast_func, const std::string &src_type,
          const std::string &dst_type, const std::string &extra_args = "",
          bool src_needs_reinterpret = false,
          bool dst_needs_reinterpret = false, int chunk_lanes = 2) {
        int num_chunks = lanes / chunk_lanes;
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

  // A list of casting functions that are supported by TileLang templates.
  // To add a new type conversion, you should do the following things:
  // 1. Add the new conversion function in tl_templates. (__tl_cvt_xx)
  // 2. Add a new if statement like the one below.
  // 3. In src/cuda/target_utils.cc, allow this vectorizable cast.

  // Validate supported dtype/rounding combinations before conversion branches
  // can silently ignore the requested mode.
  auto round_is_supported = [&]() {
    if (cast_round.empty()) {
      return true;
    }
    if (cast_round != "rs" || !cast_rbits.defined()) {
      return false;
    }
    if (!(from_ty.is_float() && from_ty.bits() == 32)) {
      return false;
    }
    // E8M0 is deliberately absent: its helpers round towards +infinity
    // unconditionally, so they cannot honour a requested mode.
    return target_ty.is_float16() || target_ty.is_bfloat16() ||
           tl::IsCudaVectorizableFP8(target_ty) || target_ty.is_float4_e2m1fn();
  };
  if (!round_is_supported()) {
    LOG(FATAL)
        << "round '" << cast_round << "' is not supported for a cast from "
        << from_ty << " to " << target_ty
        << ". Supported combinations: round='rn' from float32 to tfloat32; "
           "round='rs' with an rbits operand, "
           "from float32 to float16, bfloat16, float8_e4m3*, "
           "float8_e5m2 or float4_e2m1fn; or any dtype pair without a "
           "round annotation.";
  }

  // Handle conversion from float16 to float32
  if (from_ty.is_float16() && target_ty.is_float() && target_ty.bits() == 32) {
    // Use __half22float2 for vectorized conversion (half2 -> float2)
    if (lanes == 2 || lanes == 4 || lanes == 8) {
      PrintVectorizedCast("__half22float2", "half2", "float2");
      return;
    }
  }

  // Handle conversion from float32 to float16
  if (from_ty.is_float() && from_ty.bits() == 32 && target_ty.is_float16()) {
    if (cast_round == "rs" && cast_rbits.defined()) {
      ICHECK(cast_sat)
          << "sat=false is not supported for stochastic rounding f32 -> fp16";
      std::string extra_args = ", " + PrintExpr(cast_rbits.value());
      if (lanes == 1) {
        PrintIndent();
        stream << "*reinterpret_cast<unsigned short*>(&" << sret
               << ") = tl::__tl_cvt_f32x1_to_f16x1_rs_sat(" << src << extra_args
               << ");\n";
        os << sret;
        return;
      }
      if (lanes == 2 || lanes == 4 || lanes == 8) {
        PrintVectorizedCast("tl::__tl_cvt_f32x2_to_f16x2_rs_sat", "float2",
                            "half2", extra_args);
        return;
      }
    }
    if (!cast_round.empty()) {
      LOG(FATAL) << "Unsupported rounding mode '" << cast_round
                 << "' for f32 -> FP16 cast. Only packed 'rs' stochastic "
                    "rounding is supported.";
    }
    // Use __float22half2_rn for vectorized conversion (float2 -> half2)
    if (lanes == 2 || lanes == 4 || lanes == 8) {
      PrintVectorizedCast("__float22half2_rn", "float2", "half2");
      return;
    }
  }

  // Handle conversion from bfloat16 to float32
  if (from_ty.is_bfloat16() && target_ty.is_float() && target_ty.bits() == 32) {
    // Expand each bf16 lane directly into the high 16 bits of an fp32 lane.
    if (lanes == 2 || lanes == 4 || lanes == 8) {
      PrintVectorizedCast("tl::__tl_cvt_bf16x2_to_f32x2", "__nv_bfloat162",
                          "float2", "", true, false);
      return;
    }
  }

  // Handle conversion from float32 to bfloat16
  if (from_ty.is_float() && from_ty.bits() == 32 && target_ty.is_bfloat16()) {
    if (cast_round == "rs" && cast_rbits.defined()) {
      ICHECK(cast_sat)
          << "sat=false is not supported for stochastic rounding f32 -> bf16";
      std::string extra_args = ", " + PrintExpr(cast_rbits.value());
      if (lanes == 1) {
        PrintIndent();
        stream << "*reinterpret_cast<unsigned short*>(&" << sret
               << ") = tl::__tl_cvt_f32x1_to_bf16x1_rs_sat(" << src
               << extra_args << ");\n";
        os << sret;
        return;
      }
      if (lanes == 2 || lanes == 4 || lanes == 8) {
        PrintVectorizedCast("tl::__tl_cvt_f32x2_to_bf16x2_rs_sat", "float2",
                            "__nv_bfloat162", extra_args, false, true);
        return;
      }
    }
    if (!cast_round.empty()) {
      LOG(FATAL) << "Unsupported rounding mode '" << cast_round
                 << "' for f32 -> BF16 cast. Only packed 'rs' stochastic "
                    "rounding is supported.";
    }
    // Use __float22bfloat162_rn for vectorized conversion (float2 -> bfloat162)
    if (lanes == 2 || lanes == 4 || lanes == 8) {
      PrintVectorizedCast("__float22bfloat162_rn", "float2", "__nv_bfloat162",
                          "", false, true);
      return;
    }
  }

  // Handle conversion from float32 to float8 (E4M3/E5M2)
  if (from_ty.is_float() && from_ty.bits() == 32 &&
      tl::IsCudaVectorizableFP8(target_ty)) {
    bool target_type_is_e4m3 =
        target_ty.is_float8_e4m3() || target_ty.is_float8_e4m3fn();
    std::string type_suffix = target_type_is_e4m3 ? "__NV_E4M3" : "__NV_E5M2";

    bool has_rbits = cast_rbits.defined();

    if (cast_round == "rs" && has_rbits) {
      // PTX: cvt.rs.satfinite.{e4m3x4,e5m2x4}.f32 d, {a,b,e,f}, rbits
      // x4 is the native PTX width; x1/x2 zero-pad the unused lanes.
      ICHECK(cast_sat)
          << "sat=false is not supported for stochastic rounding f32 -> fp8";
      std::string fp8_type_x4 = target_type_is_e4m3 ? "e4m3x4" : "e5m2x4";
      std::string fp8_type_x2 = target_type_is_e4m3 ? "e4m3x2" : "e5m2x2";
      std::string fp8_type_x1 = target_type_is_e4m3 ? "e4m3x1" : "e5m2x1";
      std::string rbits_str = PrintExpr(cast_rbits.value());

      if (lanes == 1) {
        // x1: pad 3 zeros, take byte 0
        std::string func_name = "__tl_cvt_f32x1_to_" + fp8_type_x1 + "_rs_sat";
        PrintIndent();
        stream << "*reinterpret_cast<__nv_fp8_storage_t*>(&" << sret
               << ") = " << func_name << "(" << src << ", " << rbits_str
               << ");\n";
        os << sret;
        return;
      }

      if (lanes == 2) {
        // x2: pad 2 zeros, take low 2 bytes
        std::string func_name = "__tl_cvt_f32x2_to_" + fp8_type_x2 + "_rs_sat";
        std::string src_cast = "(float2*)";
        std::string dst_cast = "reinterpret_cast<__nv_fp8x2_storage_t*>";
        PrintIndent();
        stream << "(" << dst_cast << "(&" << sret << "))[0] = " << func_name
               << "((" << src_cast << "(&" << src << "))[0], " << rbits_str
               << ");\n";
        os << sret;
        return;
      }

      if (lanes == 4 || lanes == 8) {
        // x4: native; chunk lanes==8 into two float4s
        std::string func_name = "__tl_cvt_f32x4_to_" + fp8_type_x4 + "_rs_sat";
        int num_chunks = lanes / 4;
        std::string src_cast = "(float4*)";
        std::string dst_cast = "reinterpret_cast<__nv_fp8x4_storage_t*>";
        for (int i = 0; i < num_chunks; i++) {
          PrintIndent();
          stream << "(" << dst_cast << "(&" << sret << "))[" << i
                 << "] = " << func_name << "("
                 << "(" << src_cast << "(&" << src << "))[" << i << "], "
                 << rbits_str << ");\n";
        }
        os << sret;
        return;
      }
    }

    if (!cast_round.empty()) {
      LOG(FATAL) << "Unsupported rounding mode '" << cast_round
                 << "' for f32 -> FP8 cast. "
                 << "Only 'rs' (stochastic with rbits) is supported.";
    }

    // Use __nv_cvt_float2_to_fp8x2 for vectorized conversion (float2 -> fp8x2)
    if (lanes == 2 || lanes == 4 || lanes == 8) {
      std::string extra_args = ", __NV_SATFINITE, " + type_suffix;
      PrintVectorizedCast("__nv_cvt_float2_to_fp8x2", "float2",
                          "__nv_fp8x2_storage_t", extra_args, false, true);
      return;
    }
  }

  // Handle conversion from float16 to float8 (E4M3/E5M2)
  if (from_ty.is_float16() && tl::IsCudaVectorizableFP8(target_ty)) {
    bool target_type_is_e4m3 =
        target_ty.is_float8_e4m3() || target_ty.is_float8_e4m3fn();
    std::string type_suffix = target_type_is_e4m3 ? "__NV_E4M3" : "__NV_E5M2";
    // Use __tl_cvt_half2_to_fp8x2 for vectorized conversion (half2 -> fp8x2)
    if (lanes == 2 || lanes == 4 || lanes == 8) {
      PrintVectorizedCast("__tl_cvt_half2_to_fp8x2", "half2",
                          "__nv_fp8x2_storage_t", ", " + type_suffix, false,
                          true);
      return;
    }
  }

  // Handle conversion from bfloat16 to float8 (E4M3/E5M2)
  if (from_ty.is_bfloat16() && tl::IsCudaVectorizableFP8(target_ty)) {
    bool target_type_is_e4m3 =
        target_ty.is_float8_e4m3() || target_ty.is_float8_e4m3fn();
    std::string type_suffix = target_type_is_e4m3 ? "__NV_E4M3" : "__NV_E5M2";
    // Use __tl_cvt_bfloat162_to_fp8x2 for vectorized conversion (bfloat162 ->
    // fp8x2)
    if (lanes == 2 || lanes == 4 || lanes == 8) {
      PrintVectorizedCast("__tl_cvt_bfloat162_to_fp8x2", "__nv_bfloat162",
                          "__nv_fp8x2_storage_t", ", " + type_suffix, true,
                          true);
      return;
    }
  }

  // Handle conversion from float8 (E4M3/E5M2) to float32
  if (tl::IsCudaVectorizableFP8(from_ty) && target_ty.is_float() &&
      target_ty.bits() == 32) {
    bool from_type_is_e4m3 =
        from_ty.is_float8_e4m3() || from_ty.is_float8_e4m3fn();
    std::string type_suffix = from_type_is_e4m3 ? "__NV_E4M3" : "__NV_E5M2";

    // Use __tl_cvt_fp8x2_to_float2 for vectorized conversion (fp8x2 -> float2)
    if (lanes == 2 || lanes == 4 || lanes == 8) {
      PrintVectorizedCast("__tl_cvt_fp8x2_to_float2", "__nv_fp8x2_storage_t",
                          "float2", ", " + type_suffix, true, false);
      return;
    }
  }

  // Handle conversion from float8 (E4M3/E5M2) to float16
  if (tl::IsCudaVectorizableFP8(from_ty) && target_ty.is_float16()) {
    bool from_type_is_e4m3 =
        from_ty.is_float8_e4m3() || from_ty.is_float8_e4m3fn();
    std::string type_suffix = from_type_is_e4m3 ? "__NV_E4M3" : "__NV_E5M2";
    // Use __tl_cvt_fp8x2_to_half2 for vectorized conversion (fp8x2 -> half2)
    if (lanes == 2 || lanes == 4 || lanes == 8) {
      PrintVectorizedCast("__tl_cvt_fp8x2_to_half2", "__nv_fp8x2_storage_t",
                          "half2", ", " + type_suffix, true, false);
      return;
    }
  }

  // Handle conversion from float8 (E4M3/E5M2) to bfloat16
  if (tl::IsCudaVectorizableFP8(from_ty) && target_ty.is_bfloat16()) {
    bool from_type_is_e4m3 =
        from_ty.is_float8_e4m3() || from_ty.is_float8_e4m3fn();
    // PTX cvt encodes the fp8 type in the mnemonic, so pick the helper by name.
    std::string cast_func = from_type_is_e4m3 ? "__tl_cvt_e4m3x2_to_bfloat162"
                                              : "__tl_cvt_e5m2x2_to_bfloat162";
    if (lanes == 2 || lanes == 4 || lanes == 8) {
      PrintVectorizedCast(cast_func, "__nv_fp8x2_storage_t", "__nv_bfloat162",
                          "", true, false);
      return;
    }
  }

  // Handle conversion from float8 (E8M0) to bfloat16
  if (from_ty.is_float8_e8m0fnu() && target_ty.is_bfloat16()) {
    // Use __tl_cvt_e8m0x2_to_bfloat162 for vectorized conversion (fp8_e8m0x2 ->
    // bfloat162)
    if (lanes == 2 || lanes == 4 || lanes == 8) {
      PrintVectorizedCast("__tl_cvt_e8m0x2_to_bfloat162",
                          "__nv_fp8x2_storage_t", "__nv_bfloat162", "", true,
                          false);
      return;
    }
  }

  // Handle conversion from bfloat16 to float8 (E8M0)
  if (from_ty.is_bfloat16() && target_ty.is_float8_e8m0fnu()) {
    // Use __tl_cvt_bfloat162_to_e8m0x2 for vectorized conversion (bfloat162 ->
    // fp8_e8m0x2)
    if (lanes == 2 || lanes == 4 || lanes == 8) {
      PrintVectorizedCast("__tl_cvt_bfloat162_to_e8m0x2", "__nv_bfloat162",
                          "__nv_fp8x2_storage_t", "", false, true);
      return;
    }
  }

  // Handle conversion from float32 to float8 (E8M0)
  if (from_ty.is_float() && from_ty.bits() == 32 &&
      target_ty.is_float8_e8m0fnu()) {
    // Use __tl_cvt_float2_to_e8m0x2 for vectorized conversion (float2 ->
    // fp8_e8m0x2)
    if (lanes == 2 || lanes == 4 || lanes == 8) {
      PrintVectorizedCast("__tl_cvt_float2_to_e8m0x2", "float2",
                          "__nv_fp8x2_storage_t", "", false, true);
      return;
    }
  }

  // Handle conversion from double to float8 (E8M0)
  if (from_ty.is_float() && from_ty.bits() == 64 &&
      target_ty.is_float8_e8m0fnu()) {
    // Use __tl_cvt_double2_to_e8m0x2 for vectorized conversion (double2 ->
    // fp8_e8m0x2)
    if (lanes == 2 || lanes == 4 || lanes == 8) {
      PrintVectorizedCast("__tl_cvt_double2_to_e8m0x2", "double2",
                          "__nv_fp8x2_storage_t", "", false, true);
      return;
    }
  }

  // Handle conversion from float16 to float4 (E2M1)
  if (from_ty.is_float16() && target_ty.is_float4_e2m1fn()) {
    // Use __tl_cvt_half2_to_fp4x2 for vectorized conversion (half2 -> fp4x2)
    if (lanes == 2 || lanes == 4 || lanes == 8) {
      PrintVectorizedCast("__tl_cvt_half2_to_fp4x2", "half2", "uint8_t", "",
                          false, true);
      return;
    }
  }

  // Handle conversion from float32 to float4 (E2M1)
  if (from_ty.is_float() && from_ty.bits() == 32 &&
      target_ty.is_float4_e2m1fn()) {
    bool has_rbits = cast_rbits.defined();

    if (cast_round == "rs" && has_rbits) {
      // PTX: cvt.rs.satfinite.e2m1x4.f32 d, {a, b, e, f}, rbits
      // x4 is the native PTX width; x1/x2 zero-pad the unused lanes.
      ICHECK(cast_sat)
          << "sat=false is not supported for stochastic rounding f32 -> fp4";
      std::string rbits_str = PrintExpr(cast_rbits.value());

      if (lanes == 1) {
        // x1: pad 3 zeros, take low nibble
        PrintIndent();
        stream << "*reinterpret_cast<__nv_fp4_storage_t*>(&" << sret << ") = "
               << "__tl_cvt_f32x1_to_e2m1x1_rs_sat(" << src << ", " << rbits_str
               << ");\n";
        os << sret;
        return;
      }

      if (lanes == 2) {
        // x2: pad 2 zeros, take low byte
        PrintIndent();
        stream << "*reinterpret_cast<__nv_fp4x2_storage_t*>(&" << sret << ") = "
               << "__tl_cvt_f32x2_to_e2m1x2_rs_sat(((float2*)(&" << src
               << "))[0], " << rbits_str << ");\n";
        os << sret;
        return;
      }

      if (lanes == 4 || lanes == 8) {
        // x4: native; chunk lanes==8 into two float4s
        int num_chunks = lanes / 4;
        for (int i = 0; i < num_chunks; i++) {
          PrintIndent();
          stream << "reinterpret_cast<__nv_fp4x4_storage_t*>(&" << sret << ")["
                 << i << "] = __tl_cvt_f32x4_to_e2m1x4_rs_sat("
                 << "((float4*)(&" << src << "))[" << i << "], " << rbits_str
                 << ");\n";
        }
        os << sret;
        return;
      }
    }

    if (!cast_round.empty()) {
      LOG(FATAL) << "Unsupported rounding mode '" << cast_round
                 << "' for f32 -> FP4 cast. "
                 << "PTX ISA only supports 'rs' (e2m1x4 stochastic).";
    }

    // Use __tl_cvt_float2_to_fp4x2 for vectorized conversion (float2 -> fp4x2)
    if (lanes == 2 || lanes == 4 || lanes == 8) {
      PrintVectorizedCast("__tl_cvt_float2_to_fp4x2", "float2", "uint8_t", "",
                          false, true);
      return;
    }
  }

  // Handle conversion from float4 (E2M1) to float16
  if (from_ty.is_float4_e2m1fn() && target_ty.is_float16()) {
    // Use __tl_cvt_fp4x2_to_half2 for vectorized conversion (fp4x2 -> half2)
    if (lanes == 2 || lanes == 4 || lanes == 8) {
      PrintVectorizedCast("__tl_cvt_fp4x2_to_half2", "uint8_t", "half2", "",
                          true, false);
      return;
    }
  }

  // Handle conversion from float4 (E2M1) to float32
  if (from_ty.is_float4_e2m1fn() && target_ty.is_float() &&
      target_ty.bits() == 32) {
    // Use __tl_cvt_fp4x2_to_float2 for vectorized conversion (fp4x2 -> float2)
    if (lanes == 2 || lanes == 4 || lanes == 8) {
      PrintVectorizedCast("__tl_cvt_fp4x2_to_float2", "uint8_t", "float2", "",
                          true, false);
      return;
    }
  }

  // Handle conversion from double to float4 (E2M1)
  if (from_ty.is_float() && from_ty.bits() == 64 &&
      target_ty.is_float4_e2m1fn()) {
    // Use __tl_cvt_double2_to_fp4x2 for vectorized conversion (double2 ->
    // fp4x2)
    if (lanes == 2 || lanes == 4 || lanes == 8) {
      PrintVectorizedCast("__tl_cvt_double2_to_fp4x2", "double2", "uint8_t", "",
                          false, true);
      return;
    }
  }

  // Handle conversion from float4 (E2M1) to double
  if (from_ty.is_float4_e2m1fn() && target_ty.is_float() &&
      target_ty.bits() == 64) {
    // Use __tl_cvt_fp4x2_to_double2 for vectorized conversion (fp4x2 ->
    // double2)
    if (lanes == 2 || lanes == 4 || lanes == 8) {
      PrintVectorizedCast("__tl_cvt_fp4x2_to_double2", "uint8_t", "double2", "",
                          true, false);
      return;
    }
  }

  // Handle conversion from bfloat16 to float4 (E2M1)
  if (from_ty.is_bfloat16() && target_ty.is_float4_e2m1fn()) {
    // Use __tl_cvt_bfloat162_to_fp4x2 for vectorized conversion (bfloat162 ->
    // fp4x2)
    if (lanes == 2 || lanes == 4 || lanes == 8) {
      PrintVectorizedCast("__tl_cvt_bfloat162_to_fp4x2", "__nv_bfloat162",
                          "uint8_t", "", false, true);
      return;
    }
  }

  // Handle conversion from float4 (E2M1) to bfloat16
  if (from_ty.is_float4_e2m1fn() && target_ty.is_bfloat16()) {
    // Use __tl_cvt_fp4x2_to_bfloat162 for vectorized conversion (fp4x2 ->
    // bfloat162)
    if (lanes == 2 || lanes == 4 || lanes == 8) {
      PrintVectorizedCast("__tl_cvt_fp4x2_to_bfloat162", "uint8_t",
                          "__nv_bfloat162", "", true, false);
      return;
    }
  }

  // Handle conversion from float4 (E2M1) to float8 (E4M3)
  if (from_ty.is_float4_e2m1fn() &&
      (target_ty.is_float8_e4m3() || target_ty.is_float8_e4m3fn())) {
    // Exact bit transcode; __tl_cvt_e2m1x4_to_e4m3x4 handles four lanes per
    // __byte_perm pair, so chunk by four wherever the width allows.
    if (lanes == 2) {
      PrintVectorizedCast("__tl_cvt_e2m1x2_to_e4m3x2", "__nv_fp4x2_storage_t",
                          "__nv_fp8x2_storage_t", "", true, true);
      return;
    }
    if (lanes == 4 || lanes == 8 || lanes == 16 || lanes == 32) {
      PrintVectorizedCast("__tl_cvt_e2m1x4_to_e4m3x4", "__nv_fp4x4_storage_t",
                          "__nv_fp8x4_storage_t", "", true, true,
                          /*chunk_lanes=*/4);
      return;
    }
  }

  // Reaching here with a non-empty `round` means this dtype pair has no
  // PTX `cvt.<round>` lowering; fail loudly instead of silently dropping it.
  if (!cast_round.empty()) {
    LOG(FATAL) << "round '" << cast_round << "' is not supported for cast from "
               << from_ty << " to " << target_ty
               << " (only supported f32 packed stochastic conversions are "
                  "available)";
  }

  // Fallback: elementwise cast.
  // Vector lanes for fp16/bf16 load and store as native __half/__nv_bfloat16,
  // so pass the native lane type to tl::cast to avoid constructor ambiguity
  // and redundant CUTLASS wrapper -> float -> native round-trips.
  DataType from_elem = from_ty.element_of();
  DataType target_elem = target_ty.element_of();
  bool use_tl_cast =
      IsLowPrecisionFloat(from_elem) || IsLowPrecisionFloat(target_elem);
  std::string tl_cast_dst;
  if (use_tl_cast) {
    std::ostringstream dst_ty;
    if (target_elem.is_float16()) {
      dst_ty << "__half";
    } else if (target_elem.is_bfloat16()) {
      dst_ty << "__nv_bfloat16";
    } else {
      PrintType(target_elem, dst_ty);
    }
    tl_cast_dst = dst_ty.str();
  }
  for (int i = 0, lanes = from_ty.lanes(); i < lanes; ++i) {
    std::ostringstream elem;
    PrintVecElemLoad(src, from_ty, i, elem);
    std::string converted =
        use_tl_cast ? ("tl::cast<" + tl_cast_dst + ">(" + elem.str() + ")")
                    : CastFromTo(elem.str(), from_elem, target_elem);
    PrintVecElemStore(sret, target_ty, i, converted);
  }

  os << sret;
}

void CodeGenTileLangCUDA::VisitExpr_(const MinNode *op, std::ostream &os) {
  // TODO(wt): Consider vectorized reduction and impl for other dtypes
  DataType t = op->dtype;

  // Standard min/max functions don't support bfloat16 or float16
  if (t.is_bfloat16() && t.is_scalar()) {
    os << "cutlass::bfloat16_t(__hmin("
       << "(" << PrintExpr(op->a) << ").to_nv_bfloat16(), "
       << "(" << PrintExpr(op->b) << ").to_nv_bfloat16()))";
    return;
  }

  if (t.is_float16() && t.is_scalar()) {
    os << "cutlass::half_t(__hmin("
       << "(" << PrintExpr(op->a) << ").to_half(), "
       << "(" << PrintExpr(op->b) << ").to_half()))";
    return;
  }

  // For float32 and float64 scalar, use standard min functions
  if (t.is_float() && t.is_scalar()) {
    if (t.bits() == 32 || t.bits() == 64) {
      os << "min(" << PrintExpr(op->a) << ", " << PrintExpr(op->b) << ")";
      return;
    }
  }

  // For all other scalar types (int, uint), use default implementation
  CodeGenC::VisitExpr_(op, os);
}

void CodeGenTileLangCUDA::VisitExpr_(const MaxNode *op, std::ostream &os) {
  // TODO(wt): Consider vectorized reduction and impl for other dtypes
  DataType t = op->dtype;

  // Standard min/max functions don't support bfloat16 or float16
  if (t.is_bfloat16() && t.is_scalar()) {
    os << "cutlass::bfloat16_t(__hmax("
       << "(" << PrintExpr(op->a) << ").to_nv_bfloat16(), "
       << "(" << PrintExpr(op->b) << ").to_nv_bfloat16()))";
    return;
  }

  if (t.is_float16() && t.is_scalar()) {
    os << "cutlass::half_t(__hmax("
       << "(" << PrintExpr(op->a) << ").to_half(), "
       << "(" << PrintExpr(op->b) << ").to_half()))";
    return;
  }

  // For float32 and float64 scalar, use standard max functions
  if (t.is_float() && t.is_scalar()) {
    if (t.bits() == 32 || t.bits() == 64) {
      os << "max(" << PrintExpr(op->a) << ", " << PrintExpr(op->b) << ")";
      return;
    }
  }

  // For all other scalar types (int, uint), use default implementation
  CodeGenC::VisitExpr_(op, os);
}

void CodeGenTileLangCUDA::PrintCallExtern(Type ret_type, String global_symbol,
                                          const Array<PrimExpr> &args,
                                          bool skip_first_arg,
                                          std::ostream &os) { // NOLINT(*)
  DataType ret_dtype = GetRuntimeDataType(ret_type);
  if (ret_dtype.is_fixed_length_vector()) {
    //
    // Emit an unsupported vector call
    //
    // v = intrin_f((float4*)A[0], (float4*)B[0])
    //
    // as
    //
    // float4 __ret;
    // {
    //   float4 __arg0 = ((float4*)A)[0];
    //   float4 __arg1 = ((float4*)B)[0];
    //   __ret.x = intrin_f(__arg0.x, __arg1.x);
    //   __ret.y = intrin_f(__arg0.y, __arg1.y);
    //   __ret.z = intrin_f(__arg0.z, __arg1.z);
    //   __ret.w = intrin_f(__arg0.w, __arg1.w);
    // }
    // v = __ret;
    //
    // Declare the result vector.
    std::string sret = name_supply_->FreshName("_");
    this->PrintIndent();
    this->PrintType(ret_dtype, stream);
    stream << ' ' << sret << ";\n";
    {
      // Load arguments.
      std::vector<std::string> sargs;
      size_t arg_begin = static_cast<size_t>(skip_first_arg);
      for (size_t i = arg_begin; i < args.size(); ++i) {
        std::string val = SSAGetID(PrintExpr(args[i]), args[i].dtype());
        sargs.push_back(std::move(val));
      }

      // Emit a scalar call for each lane.
      for (int i = 0; i < ret_dtype.lanes(); ++i) {
        std::ostringstream scall;
        scall << global_symbol << "(";
        for (size_t j = 0; j < sargs.size(); ++j) {
          if (j > 0)
            scall << ", ";
          PrintVecElemLoad(sargs[j], args[arg_begin + j].dtype(), i, scall);
        }
        scall << ")";
        PrintVecElemStore(sret, ret_dtype, i, scall.str());
      }
    }
    os << sret;
  } else {
    CodeGenC::PrintCallExtern(ret_type, global_symbol, args, skip_first_arg,
                              os);
  }
}

// Print a reference expression to a buffer.
std::string CodeGenTileLangCUDA::GetBufferRef(DataType t,
                                              const BufferNode *buffer,
                                              PrimExpr index) {
  const VarNode *buffer_var = buffer->data.get();
  std::ostringstream os;
  std::string vid = GetVarID(buffer_var);
  // Local scalar FP4 allocations use a distinct fp4x2 backing array. Every
  // reference, including address_of, must name that physical allocation.
  auto it = fp4_packed_buffers_.find(buffer->data);
  if (it != fp4_packed_buffers_.end()) {
    vid = it->second;
  }
  std::string scope;
  if (alloc_storage_scope_.count(buffer_var)) {
    scope = alloc_storage_scope_.at(buffer_var);
  }
  if (scope.empty()) {
    scope = GetPtrStorageScope(buffer->data);
  }
  // bool is_vol = IsVolatile(buffer_var);
  // always false for tl cutlass backend.
  bool is_vol = false;

  auto ptr_cast = [this, is_vol, scope](DataType pointed_to) {
    std::ostringstream ptr_os;
    ptr_os << "(";
    if (is_vol) {
      ptr_os << "volatile ";
    }
    if (!scope.empty() && IsScopePartOfType()) {
      PrintStorageScope(scope, ptr_os);
    }
    if (pointed_to.is_float4_e2m1_unpacked() &&
        (scope == "shared" || scope == "shared.dyn")) {
      ptr_os << "uint8_t";
    } else {
      PrintType(pointed_to, ptr_os);
    }
    ptr_os << "*)";
    return ptr_os.str();
  };

  DataType buffer_element_dtype = buffer->dtype;

  std::string buffer_str = vid;
  if (!HandleTypeMatch(buffer_var, buffer_element_dtype) || is_vol) {
    std::stringstream temp;
    temp << "(" << ptr_cast(buffer_element_dtype) << vid << ")";
    buffer_str = temp.str();
  }
  if (scope == "local.var" || scope.find("local.descriptor") == 0) {
    os << vid;
    return os.str();
  }
  std::string index_str = PrintExpr(index);
  bool is_compact_scalar_fp4 = buffer_element_dtype.lanes() == 1 &&
                               buffer_element_dtype.is_float4_e2m1fn();
  if ((t.bits() == 4 && !t.is_float4()) || (t.bits() == 1 && t.is_int())) {
    // Scalar int4/uint4 storage is byte-packed (2 logical elements per byte).
    // Vector int4 loads/stores reinterpret the underlying packed bytes as the
    // requested vector type, so their index still advances by the vector lane
    // count. Scalar int1 keeps the existing int32 backing.
    int div_factor = t.lanes();
    if (t.lanes() == 1) {
      div_factor = (t.bits() == 4) ? 2 : (32 / t.bits());
    }
    index_str =
        PrintExpr(arith::Analyzer().Simplify(truncdiv(index, div_factor)));
    os << "*((" << ptr_cast(t) << vid << ")"
       << " + " << index_str << ")";
  } else if (t == buffer_element_dtype) {
    int div_factor = 1;
    if (is_compact_scalar_fp4) {
      div_factor = 2;
    }
    index_str =
        PrintExpr(arith::Analyzer().Simplify(truncdiv(index, div_factor)));
    os << buffer_str << "[" << index_str << "]";
  } else {
    // Fix fp4 pointer arithmetic: fp4 elements are 4-bit packed 2 per byte.
    // fp4* + n incorrectly advances n bytes (skipping 2n elements).
    int div_factor = 1;
    if (is_compact_scalar_fp4) {
      div_factor = 2;
    }
    index_str =
        PrintExpr(arith::Analyzer().Simplify(truncdiv(index, div_factor)));
    os << "*" << ptr_cast(t) << "(" << buffer_str << " + " << index_str << ")";
  }

  return os.str();
}

std::string CodeGenTileLangCUDA::GetVecLoad(DataType t,
                                            const BufferNode *buffer,
                                            PrimExpr base) {
  const VarNode *buffer_var = buffer->data.get();
  std::string scope;
  if (alloc_storage_scope_.count(buffer_var)) {
    scope = alloc_storage_scope_.at(buffer_var);
  }
  if (scope.empty()) {
    scope = GetPtrStorageScope(buffer->data);
  }

  if (scope != "global" || t.bits() * t.lanes() <= 128) {
    return this->CodeGenC::GetVecLoad(t, buffer, base);
  }
  ICHECK_EQ(t.bits() * t.lanes(), 256)
      << "Unsupported vector load size: " << t.bits() * t.lanes();
  need_copy_sm100_h_ = true;
  auto buffer_ref = this->GetBufferRef(t, buffer, base);
  std::ostringstream os;
  os << "tl::load_global_256(&(" << buffer_ref << "))";
  return os.str();
}

void CodeGenTileLangCUDA::PrintVecStore(const BufferNode *buffer, DataType t,
                                        PrimExpr base,
                                        const std::string &value) {
  const VarNode *buffer_var = buffer->data.get();
  std::string scope;
  if (alloc_storage_scope_.count(buffer_var)) {
    scope = alloc_storage_scope_.at(buffer_var);
  }
  if (scope.empty()) {
    scope = GetPtrStorageScope(buffer->data);
  }

  if (scope != "global" || t.bits() * t.lanes() <= 128) {
    this->CodeGenC::PrintVecStore(buffer, t, base, value);
    return;
  }
  ICHECK_EQ(t.bits() * t.lanes(), 256)
      << "Unsupported vector load size: " << t.bits() * t.lanes();
  need_copy_sm100_h_ = true;
  auto buffer_ref = this->GetBufferRef(t, buffer, base);
  this->PrintIndent();
  this->stream << "tl::store_global_256(&(" << buffer_ref << "), " << value
               << ");\n";
}

/**
 * @brief Emit CUDA/TensorLib-specific code for a call expression.
 *
 * This visitor handles CallNode intrinsics and builtins that require emitting
 * CUDA/TL-specific code (inline PTX/ASM sequences, TensorLanguage runtime
 * calls, WMMA/TMA helpers, barriers, cp.async primitives, index-map based
 * stores, reinterpret/packing helpers, and various mma/ldmatrix patterns). The
 * function writes the generated code to the provided output stream and falls
 * back to the C codegen for unrecognized calls.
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
 * - May set internal feature flags (e.g., need_cooperative_groups_,
 * need_mma_h_, need_cast_smem_ptr_to_int_, enable_sparse_gemm_).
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
void CodeGenTileLangCUDA::VisitExpr_(const CallNode *op, std::ostream &os) {
  if (op->op.same_as(builtin::bitwise_not()) && op->dtype.is_bool()) {
    ICHECK_EQ(op->args.size(), 1U);
    // C++ promotes bool to int for ~, producing -1/-2 instead of a bool.
    // Reuse logical negation, including its elementwise vector handling.
    PrintExpr(Not(op->args[0]), os);
    return;
  }
  if (op->op.same_as(builtin::bitwise_not()) &&
      op->dtype.is_fixed_length_vector() &&
      (op->dtype.is_int() || op->dtype.is_uint())) {
    ICHECK_EQ(op->args.size(), 1U);
    // CUDA vector carriers have no operator~. Reuse lane-wise XOR with
    // an all-ones mask, including the existing packed integer handling.
    DataType scalar_type = op->dtype.element_of();
    PrimExpr mask = scalar_type.is_uint() ? max_value(scalar_type)
                                          : make_const(scalar_type, -1);
    PrintVecBinaryOp("^", op->dtype, op->args[0],
                     Broadcast(mask, op->dtype.lanes()), os);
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
      ss << this->PrintExpr(op->args[i]);
    }

    this->PrintIndent();
    this->stream << name << "(";
    this->stream << ss.str();
    this->stream << ");\n";
  };
  auto print_extern_call_expr = [&](std::ostream &os, std::string name,
                                    size_t start = 0, size_t end = 0) {
    os << name << "(";
    for (size_t i = start; i < op->args.size() - end; i++) {
      if (i > start)
        os << ", ";
      os << this->PrintExpr(op->args[i]);
    }
    os << ")";
  };
  if (op->op.same_as(tl::max_nan()) || op->op.same_as(tl::min_nan())) {
    ICHECK_EQ(op->args.size(), 2);
    const bool is_max = op->op.same_as(tl::max_nan());
    const DataType t = op->dtype;
    const char *f16_intrin = is_max ? "__hmax_nan" : "__hmin_nan";
    const char *fallback = is_max ? "tl::fast_max" : "tl::fast_min";

    if (t.is_bfloat16() && t.is_scalar()) {
      os << "cutlass::bfloat16_t(" << f16_intrin << "("
         << "(" << PrintExpr(op->args[0]) << ").to_nv_bfloat16(), "
         << "(" << PrintExpr(op->args[1]) << ").to_nv_bfloat16()))";
      return;
    }
    if (t.is_float16() && t.is_scalar()) {
      os << "cutlass::half_t(" << f16_intrin << "("
         << "(" << PrintExpr(op->args[0]) << ").to_half(), "
         << "(" << PrintExpr(op->args[1]) << ").to_half()))";
      return;
    }
    os << fallback << "(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]) << ")";
    return;
  }
  if (op->op.same_as(builtin::ptx_cp_async())) {
    need_copy_h_ = true;
    // args[0] = dst_access_ptr, args[1] = src_access_ptr, args[2] = bytes,
    // args[3] = predicate (optional)
    ICHECK(op->args.size() == 3 || op->args.size() == 4)
        << "ptx_cp_async expects 3 or 4 arguments (dst_access_ptr, "
           "src_access_ptr, bytes, [predicate])";

    std::string dst = this->PrintExpr(op->args[0]);
    std::string src = this->PrintExpr(op->args[1]);
    std::string size = this->PrintExpr(op->args[2]);

    this->PrintIndent();
    if (op->args.size() == 3) {
      // Non-predicated version
      this->stream << "tl::cp_async_gs<" << size << ">(" << dst << ", " << src
                   << ");\n";
    } else {
      // Predicated version
      std::string condition = this->PrintExpr(op->args[3]);
      this->stream << "tl::cp_async_gs_conditional<" << size << ">(" << dst
                   << ", " << src << ", " << condition << ");\n";
    }
  } else if (op->op.same_as(tl::ptx_cp_async())) {
    need_copy_h_ = true;
    // TileLang version: args[0] = dst_access_ptr, args[1] = src_access_ptr,
    // args[2] = num_elems, args[3] = predicate (optional)
    int total_bytes = GetTileLangCPAsyncTransferBytes(op);

    std::string dst = this->PrintExpr(op->args[0]);
    std::string src = this->PrintExpr(op->args[1]);
    std::string size = std::to_string(total_bytes);

    this->PrintIndent();
    if (op->args.size() == 3) {
      // Non-predicated version
      this->stream << "tl::cp_async_gs<" << size << ">(" << dst << ", " << src
                   << ");\n";
    } else {
      // Predicated version
      std::string condition = this->PrintExpr(op->args[3]);
      this->stream << "tl::cp_async_gs_conditional<" << size << ">(" << dst
                   << ", " << src << ", " << condition << ");\n";
    }
  } else if (op->op.same_as(builtin::ptx_commit_group())) {
    need_copy_h_ = true;
    print_extern_call_stmt("tl::cp_async_commit");
  } else if (op->op.same_as(builtin::ptx_wait_group())) {
    need_copy_h_ = true;
    // The wait depth lowers to a `cp.async.wait_group N`, whose operand must be
    // a compile-time immediate. A software pipeline over a dynamic trip count
    // can emit a non-constant depth (e.g. `1 - ko`) in its drain phase. Since
    // there is no runtime form of the wait, fall back to a full wait (N=0: wait
    // for all outstanding async copies), which is always a safe
    // over-synchronization.
    int n = 0;
    if (const auto *imm = op->args[0].as<IntImmNode>()) {
      n = static_cast<int>(imm->value);
    }
    std::string func_name = "tl::cp_async_wait<" + std::to_string(n) + ">";
    print_extern_call_stmt(func_name, 1);
  } else if (op->op.same_as(builtin::create_barriers())) {
    need_barrier_h_ = true;
    this->PrintIndent();
    int barrier_count = Downcast<IntImm>(op->args[0])->value;
    auto mbarrier_storage_name = mbarrier_name_ + "_mem";
    this->stream << "__shared__ __align__(" << barrier_alignment_bytes_
                 << ") uint64_t " << mbarrier_storage_name << "["
                 << barrier_count << "];\n";
    this->PrintIndent();
    this->stream << "auto " << mbarrier_name_ << " = reinterpret_cast<"
                 << mbarrier_dtype_ << "*>(" << mbarrier_storage_name << ");\n";
  } else if (op->op.same_as(builtin::ptx_arrive_barrier())) {
    need_barrier_h_ = true;
    ICHECK_EQ(op->args.size(), 1);
    this->PrintIndent();
    auto mbarrier_obj = this->PrintExpr(op->args[0]);
    this->stream << mbarrier_obj << ".arrive();\n";
  } else if (op->op.same_as(tl::ptx_arrive_cluster_barrier())) {
    need_barrier_h_ = true;
    ICHECK_EQ(op->args.size(), 2);
    this->PrintIndent();
    auto mbarrier_obj = this->PrintExpr(op->args[0]);
    auto cta_id = this->PrintExpr(op->args[1]);
    if (op->args[1].as<IntImmNode>()) {
      cta_id += "u"; // Ensure cta_id as u32
    }
    this->stream << mbarrier_obj << ".arrive(" << cta_id << ");\n";
  } else if (op->op.same_as(builtin::ptx_init_barrier_thread_count())) {
    need_barrier_h_ = true;
    ICHECK_EQ(op->args.size(), 2);
    this->PrintIndent();
    auto mbarrier_obj = this->PrintExpr(op->args[0]);
    auto arrive_count = this->PrintExpr(op->args[1]);
    this->stream << mbarrier_obj << ".init(" << arrive_count << ");\n";
  } else if (op->op.same_as(builtin::ptx_arrive_barrier_expect_tx())) {
    need_barrier_h_ = true;
    if (op->args.size() == 2) {
      this->PrintIndent();
      auto mbarrier_obj = this->PrintExpr(op->args[0]);
      auto transaction_bytes = this->PrintExpr(op->args[1]);
      this->stream << mbarrier_obj << ".arrive_and_expect_tx("
                   << transaction_bytes << ");\n";
    } else if (op->args.size() == 4) {
      this->PrintIndent();
      auto mbarrier_obj = this->PrintExpr(op->args[0]);
      auto transaction_bytes = this->PrintExpr(op->args[1]);
      auto cta_id = this->PrintExpr(op->args[2]);
      auto pred = this->PrintExpr(op->args[3]);
      this->stream << mbarrier_obj << ".arrive_and_expect_tx("
                   << transaction_bytes << ", " << cta_id << ", " << pred
                   << ");\n";
    } else {
      LOG(FATAL) << "Invalid parameter  for tl::arrive_barrier_expect_tx "
                 << op->args.size();
    }
  } else if (op->op.same_as(builtin::ptx_cp_async_barrier())) {
    need_barrier_h_ = true;
    print_extern_call_stmt("tl::mbarrier_cp_async_arrive");
  } else if (op->op.same_as(tl::ptx_fence_barrier_init())) {
    need_barrier_h_ = true;
    print_extern_call_stmt("tl::fence_barrier_init");
  } else if (op->op.same_as(tl::ptx_cp_async_barrier_noinc())) {
    need_barrier_h_ = true;
    print_extern_call_stmt("tl::mbarrier_cp_async_arrive_noinc");
  } else if (op->op.same_as(tl::mbarrier_expect_tx())) {
    need_barrier_h_ = true;
    ICHECK_EQ(op->args.size(), 2);
    this->PrintIndent();
    auto mbarrier_obj = this->PrintExpr(op->args[0]);
    auto transaction_bytes = this->PrintExpr(op->args[1]);
    this->stream << mbarrier_obj << ".expect_transaction(" << transaction_bytes
                 << ");\n";
  } else if (op->op.same_as(tl::mbarrier_wait_parity())) {
    need_barrier_h_ = true;
    ICHECK_EQ(op->args.size(), 2);
    this->PrintIndent();
    auto mbarrier_obj = this->PrintExpr(op->args[0]);
    auto phase = this->PrintExpr(op->args[1]);
    this->stream << mbarrier_obj << ".wait(" << phase << ");\n";
  } else if (op->op.same_as(tl::ptx_init_tensor_memory())) {
    need_tcgen05_common_h_ = true;
    std::ostringstream ss;
    ss << "tl::tmem_allocate";
    if (op->annotations.find("use_2cta") != op->annotations.end() &&
        Downcast<Bool>(op->annotations["use_2cta"])->value) {
      ss << "<true>";
    }
    print_extern_call_stmt(ss.str());
  } else if (op->op.same_as(tl::ptx_deallocate_tensor_memory())) {
    need_tcgen05_common_h_ = true;
    std::ostringstream ss;
    ss << "tl::tmem_deallocate";
    if (op->annotations.find("use_2cta") != op->annotations.end() &&
        Downcast<Bool>(op->annotations["use_2cta"])->value) {
      ss << "<true>";
    }
    print_extern_call_stmt(ss.str());
  } else if (op->op.same_as(tl::no_set_max_nreg())) {
    return;
  } else if (op->op.same_as(tl::prefetch_l1())) {
    need_copy_h_ = true;
    std::ostringstream ss;
    bool is_global = Downcast<IntImm>(op->args[1])->value != 0;
    ss << "tl::prefetch_l1<" << (is_global ? "true" : "false") << ">";
    print_extern_call_stmt(ss.str(), 0, 1);
  } else if (op->op.same_as(tl::prefetchu_l1())) {
    need_copy_h_ = true;
    print_extern_call_stmt("tl::prefetchu_l1");
  } else if (op->op.same_as(tl::prefetch_l2())) {
    need_copy_h_ = true;
    std::ostringstream ss;
    auto priority = Downcast<IntImm>(op->args[1])->value;
    bool is_global = Downcast<IntImm>(op->args[2])->value != 0;
    ss << "tl::prefetch_l2<" << priority << ", "
       << (is_global ? "true" : "false") << ">";
    print_extern_call_stmt(ss.str(), 0, 2);
  } else if (op->op.same_as(tl::prefetch_tma_descriptor())) {
    need_copy_sm90_h_ = true;
    print_extern_call_stmt("tl::prefetch_tma_descriptor");
  } else if (op->op.same_as(tl::tma_load())) {
    std::ostringstream ss;
    ICHECK_GE(op->args.size(), 2);
    auto eviction_policy =
        this->eviction_policy_names_
            [op->args[op->args.size() - 1].as<IntImmNode>()->value];
    // Simplify the code by using the default eviction policy
    if (op->annotations.find("use_2cta") != op->annotations.end() &&
        Downcast<Bool>(op->annotations["use_2cta"])->value) {
      need_copy_sm100_h_ = true;
      if (eviction_policy != "EVICT_NORMAL") {
        ss << "tl::tma_load_2sm<tl::CacheHintSm100::" << eviction_policy
           << ">(";
      } else {
        ss << "tl::tma_load_2sm(";
      }
    } else {
      need_copy_sm90_h_ = true;
      if (eviction_policy != "EVICT_NORMAL") {
        ss << "tl::tma_load<tl::CacheHintSm90::" << eviction_policy << ">(";
      } else {
        ss << "tl::tma_load(";
      }
    }
    auto desc = op->args[0];
    ss << this->PrintExpr(desc) << ", ";
    ss << this->PrintExpr(op->args[1]) << ", ";
    for (size_t i = 2; i < op->args.size() - 1; i++) {
      if (i > 2)
        ss << ", ";
      ss << this->PrintExpr(op->args[i]);
    }
    ss << ");\n";
    this->PrintIndent();
    this->stream << ss.str();
  } else if (op->op.same_as(tl::tma_load_multicast())) {
    need_copy_sm90_h_ = true;
    std::ostringstream ss;
    ICHECK_GE(op->args.size(), 5)
        << "tma_load_multicast requires at least 5 args";
    auto eviction_policy =
        this->eviction_policy_names_
            [op->args[op->args.size() - 1].as<IntImmNode>()->value];
    if (eviction_policy != "EVICT_NORMAL") {
      ss << "tl::tma_load_multicast<tl::CacheHintSm90::" << eviction_policy
         << ">(";
    } else {
      ss << "tl::tma_load_multicast(";
    }
    ss << this->PrintExpr(op->args[0]) << ", ";
    ss << this->PrintExpr(op->args[1]) << ", ";
    ss << this->PrintExpr(op->args[2]) << ", ";
    ss << "(uint16_t)(" << this->PrintExpr(op->args[3]) << ")";
    for (size_t i = 4; i < op->args.size() - 1; i++) {
      ss << ", " << this->PrintExpr(op->args[i]);
    }
    ss << ");\n";
    this->PrintIndent();
    this->stream << ss.str();
  } else if (op->op.same_as(tl::tma_load_im2col())) {
    need_copy_sm90_h_ = true;
    std::stringstream ss;
    auto eviction_policy =
        this->eviction_policy_names_
            [op->args[op->args.size() - 1].as<IntImmNode>()->value];
    if (eviction_policy != "EVICT_NORMAL") {
      ss << "tl::tma_load_im2col<tl::CacheHintSm90::" << eviction_policy << ">";
    } else {
      ss << "tl::tma_load_im2col";
    }
    print_extern_call_stmt(ss.str(), 0, 1);
  } else if (op->op.same_as(tl::tma_store())) {
    need_copy_sm90_h_ = true;
    std::stringstream ss;
    auto need_reduce = op->args[op->args.size() - 2].as<IntImmNode>()->value;
    if (need_reduce) {
      print_extern_call_stmt("tl::tma_store_add", 0, 2);
      return;
    }
    auto eviction_policy =
        this->eviction_policy_names_
            [op->args[op->args.size() - 1].as<IntImmNode>()->value];
    if (eviction_policy != "EVICT_NORMAL") {
      ss << "tl::tma_store<tl::CacheHintSm90::" << eviction_policy << ">";
    } else {
      ss << "tl::tma_store";
    }
    print_extern_call_stmt(ss.str(), 0, 2);
  } else if (op->op.same_as(tl::tma_load_gather4())) {
    need_copy_sm100_h_ = true;
    std::ostringstream ss;
    ICHECK_EQ(op->args.size(), 9u)
        << "tma_load_gather4 expects 9 args (desc, mbar, smem, col, "
           "r0..r3, eviction_policy), got "
        << op->args.size();
    auto eviction_policy =
        this->eviction_policy_names_
            [op->args[op->args.size() - 1].as<IntImmNode>()->value];
    if (eviction_policy != "EVICT_NORMAL") {
      ss << "tl::tma_load_gather4<tl::CacheHintSm90::" << eviction_policy
         << ">";
    } else {
      ss << "tl::tma_load_gather4";
    }
    print_extern_call_stmt(ss.str(), 0, 1);
  } else if (op->op.same_as(tl::tma_store_scatter4())) {
    need_copy_sm100_h_ = true;
    std::ostringstream ss;
    ICHECK_EQ(op->args.size(), 8u)
        << "tma_store_scatter4 expects 8 args (desc, smem, col, r0..r3, "
           "eviction_policy), got "
        << op->args.size();
    auto eviction_policy =
        this->eviction_policy_names_
            [op->args[op->args.size() - 1].as<IntImmNode>()->value];
    if (eviction_policy != "EVICT_NORMAL") {
      ss << "tl::tma_store_scatter4<tl::CacheHintSm90::" << eviction_policy
         << ">";
    } else {
      ss << "tl::tma_store_scatter4";
    }
    print_extern_call_stmt(ss.str(), 0, 1);
  } else if (op->op.same_as(tl::ptx_ldmatrix())) {
    ICHECK_EQ(op->args.size(), 4U);
    int trans = Downcast<IntImm>(op->args[0])->value;
    int num = Downcast<IntImm>(op->args[1])->value;
    std::string func_name = "tl::ptx_ldmatrix_x" + std::to_string(num);
    if (trans == 1)
      func_name += "_trans";
    print_extern_call_stmt(func_name, 2);
  } else if (op->op.same_as(tl::ptx_stmatrix())) {
    int trans = Downcast<IntImm>(op->args[0])->value;
    int num = Downcast<IntImm>(op->args[1])->value;
    std::string shape = "m8n8";
    bool is_shape_encoded =
        op->args.size() >= 4 && op->args.back().as<StringImmNode>();
    if (is_shape_encoded) {
      shape = Downcast<StringImm>(op->args.back())->value;
    }
    std::string func_name =
        "tl::ptx_stmatrix_" + shape + "_x" + std::to_string(num);
    if (trans == 1)
      func_name += "_trans";
    print_extern_call_stmt(func_name, 2, is_shape_encoded ? 1 : 0);
  } else if (op->op.same_as(tl::fence_proxy_async())) {
    need_barrier_h_ = true;
    print_extern_call_stmt("tl::fence_proxy_async");
  } else if (op->op.same_as(tl::tma_store_arrive())) {
    need_barrier_h_ = true;
    print_extern_call_stmt("tl::tma_store_arrive");
  } else if (op->op.same_as(tl::tma_store_wait())) {
    need_barrier_h_ = true;
    int count = Downcast<IntImm>(op->args[0])->value;
    bool read =
        op->args.size() == 1 || Downcast<IntImm>(op->args[1])->value != 0;
    this->PrintIndent();
    this->stream << "tl::tma_store_wait<" << count << ", "
                 << (read ? "true" : "false") << ">();\n";
  } else if (op->op.same_as(tl::warpgroup_arrive())) {
    need_intrin_h_ = true;
    print_extern_call_stmt("tl::warpgroup_arrive");
  } else if (op->op.same_as(tl::warpgroup_commit_batch())) {
    need_intrin_h_ = true;
    print_extern_call_stmt("tl::warpgroup_commit_batch");
  } else if (op->op.same_as(tl::warpgroup_wait())) {
    need_intrin_h_ = true;
    this->PrintIndent();
    int num_mma = Downcast<IntImm>(op->args[0])->value;
    this->stream << "tl::warpgroup_wait<" << std::to_string(num_mma)
                 << ">();\n";
  } else if (op->op.same_as(tl::warpgroup_fence_operand())) {
    need_intrin_h_ = true;
    ICHECK_EQ(op->args.size(), 4U);
    std::string dtype = Downcast<StringImm>(op->args[0])->value;
    std::string data_ptr = this->PrintExpr(op->args[1]);
    std::string offset = this->PrintExpr(op->args[2]);
    std::string num_regs = this->PrintExpr(op->args[3]);
    auto dtype_enum = tl::codegen::ptx::DTypeFromString(dtype);
    std::string cast_type = "uint32_t";
    if (dtype_enum == tl::codegen::ptx::DataType::kFloat32 ||
        dtype_enum == tl::codegen::ptx::DataType::kTensorFloat32) {
      cast_type = "float";
    }
    this->PrintIndent();
    this->stream << "tl::warpgroup_fence_operand(reinterpret_cast<" << cast_type
                 << "*>(" << data_ptr << " + " << offset << "), " << num_regs
                 << ");\n";
  } else if (op->op.same_as(tl::set_max_nreg())) {
    need_intrin_h_ = true;
    this->PrintIndent();
    int nreg = Downcast<IntImm>(op->args[0])->value;
    int is_inc = Downcast<IntImm>(op->args[1])->value;
    std::string func_name =
        is_inc ? "tl::warpgroup_reg_alloc" : "tl::warpgroup_reg_dealloc";
    this->stream << func_name << "<" << std::to_string(nreg) << ">();\n";
  } else if (op->op.same_as(tl::annotate_producer_reg_dealloc()) ||
             op->op.same_as(tl::annotate_consumer_reg_alloc())) {
    return;
  } else if (op->op.same_as(tl::wait_wgmma())) {
    need_intrin_h_ = true;
    this->PrintIndent();
    int num_mma = Downcast<IntImm>(op->args[0])->value;
    this->stream << "tl::wait_wgmma<" << std::to_string(num_mma) << ">();\n";
  } else if (op->op.same_as(tl::pack_b16())) {
    os << "__pack_half2(" << this->PrintExpr(op->args[0]) << ", "
       << this->PrintExpr(op->args[1]) << ")";
  } else if (op->op.same_as(tl::pack_b8x4())) {
    print_extern_call_expr(os, "pack_b8x4");
  } else if (op->op.same_as(tl::sync_grid())) {
    this->need_cooperative_groups_ = true;
    this->PrintIndent();
    this->stream << "cooperative_groups::this_grid().sync();\n";
  } else if (op->op.same_as(tl::sync_warp())) {
    this->PrintIndent();
    this->stream << "__syncwarp(";
    if (!op->args.empty()) {
      this->stream << this->PrintExpr(op->args[0]);
    }
    this->stream << ");\n";
  } else if (op->op.same_as(tl::named_barrier_arrive())) {
    ICHECK_EQ(op->args.size(), 2U)
        << "tl.named_barrier_arrive expects <barrier_id, thread_count>.";
    this->PrintIndent();
    this->stream << "tl::__named_barrier_arrive("
                 << this->PrintExpr(op->args[0]) << ", "
                 << this->PrintExpr(op->args[1]) << ");\n";
  } else if (op->op.same_as(tl::pdl_trigger())) {
    this->PrintIndent();
    this->stream << "cudaTriggerProgrammaticLaunchCompletion();\n";
  } else if (op->op.same_as(tl::pdl_sync())) {
    this->PrintIndent();
    this->stream << "cudaGridDependencySynchronize();\n";
  } else if (op->op.same_as(tl::cluster_arrive_relaxed())) {
    need_cluster_h_ = true;
    this->PrintIndent();
    this->stream << "tl::cluster_arrive_relaxed();\n";
  } else if (op->op.same_as(tl::cluster_arrive())) {
    need_cluster_h_ = true;
    this->PrintIndent();
    this->stream << "tl::cluster_arrive();\n";
  } else if (op->op.same_as(tl::cluster_wait())) {
    need_cluster_h_ = true;
    this->PrintIndent();
    this->stream << "tl::cluster_wait();\n";
  } else if (op->op.same_as(tl::cluster_sync())) {
    need_cluster_h_ = true;
    this->PrintIndent();
    this->stream << "tl::cluster_sync();\n";
  } else if (op->op.same_as(tl::block_rank_in_cluster())) {
    need_cluster_h_ = true;
    os << "tl::block_rank_in_cluster()";
  } else if (op->op.same_as(tl::clc_try_cancel())) {
    need_cluster_h_ = true;
    print_extern_call_stmt("tl::clc_try_cancel");
  } else if (op->op.same_as(tl::clc_try_cancel_multicast())) {
    need_cluster_h_ = true;
    print_extern_call_stmt("tl::clc_try_cancel_multicast");
  } else if (op->op.same_as(tl::clc_is_canceled())) {
    need_cluster_h_ = true;
    os << "tl::clc_is_canceled(" << this->PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::clc_get_first_ctaid_x())) {
    need_cluster_h_ = true;
    os << "tl::clc_get_first_ctaid_x(" << this->PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::clc_get_first_ctaid_y())) {
    need_cluster_h_ = true;
    os << "tl::clc_get_first_ctaid_y(" << this->PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::clc_get_first_ctaid_z())) {
    need_cluster_h_ = true;
    os << "tl::clc_get_first_ctaid_z(" << this->PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::loop_break())) {
    this->PrintIndent();
    this->stream << "break;\n";
  } else if (op->op.same_as(builtin::tvm_fill_fragment())) {
    need_mma_h_ = true;
    ICHECK_EQ(op->args.size(), 6U);
    os << "nvcuda::wmma::fill_fragment(";
    this->PrintExpr(op->args[0], os);
    os << "[";
    this->PrintExpr(op->args[4], os);
    os << "], ";
    this->PrintExpr(op->args[5], os);
    os << ")";
  } else if (op->op.same_as(builtin::tvm_load_matrix_sync())) {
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
  } else if (op->op.same_as(builtin::tvm_store_matrix_sync())) {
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
    if (const StringImmNode *str = op->args[7].as<StringImmNode>()) {
      os << ", nvcuda::wmma::mem_" << str->value;
    } else {
      LOG(FATAL) << "Invalid parameters";
    }
    os << ")";
  } else if (op->op.same_as(builtin::tvm_mma_sync())) {
    need_mma_h_ = true;
    ICHECK_EQ(op->args.size(), 8U);
    os << "nvcuda::wmma::mma_sync(";
    for (int i = 0; i < 4; ++i) {
      this->PrintExpr(op->args[i * 2], os);
      os << "[";
      this->PrintExpr(op->args[i * 2 + 1], os);
      os << "]" << ((i < 3) ? ", " : ")");
    }
  } else if (op->op.same_as(builtin::tvm_bmma_sync())) {
    need_mma_h_ = true;
    ICHECK_EQ(op->args.size(), 8U);
    os << "nvcuda::wmma::bmma_sync(";
    for (int i = 0; i < 4; ++i) {
      this->PrintExpr(op->args[i * 2], os);
      os << "[";
      this->PrintExpr(op->args[i * 2 + 1], os);
      os << "]" << ((i < 3) ? ", " : ")");
    }
  } else if (op->op.same_as(builtin::ptx_mma())) {
    // arg 0: shape: mXnXkX
    // arg 1: A layout: row/col
    // arg 2: B layout: row/col
    // arg 3: A precision: fp16, fp64, ...
    // arg 4: B precision: fp16, fp64, ...
    // arg 5: C precision: fp32, fp64, ...
    // arg 6: A multiplicand
    // arg 7: A multiplicand index
    // arg 8: B multiplicand
    // arg 9: B multiplicand index
    // arg 10: C accumulator
    // arg 11: C accumulator index
    // arg 12: saturate
    // arg 13: (optional) 1-bit operator (xor or and)
    ICHECK(op->args.size() == 13U || op->args.size() == 14U);
    std::string shape = Downcast<StringImm>(op->args[0])->value;
    std::string A_layout = Downcast<StringImm>(op->args[1])->value;
    std::string B_layout = Downcast<StringImm>(op->args[2])->value;
    std::string A_dtype = Downcast<StringImm>(op->args[3])->value;
    std::string B_dtype = Downcast<StringImm>(op->args[4])->value;
    std::string C_dtype = Downcast<StringImm>(op->args[5])->value;
    std::string a_ref = this->PrintExpr(op->args[6]);
    std::string b_ref = this->PrintExpr(op->args[8]);
    std::string c_ref = this->PrintExpr(op->args[10]);
    std::string c_bias = this->PrintExpr(op->args[11]);
    auto dtype_a_enum = tl::codegen::ptx::DTypeFromString(A_dtype);
    auto dtype_b_enum = tl::codegen::ptx::DTypeFromString(B_dtype);
    auto dtype_c_enum = tl::codegen::ptx::DTypeFromString(C_dtype);
    PrimExpr a_bias_expr = op->args[7];
    PrimExpr b_bias_expr = op->args[9];
    if (dtype_a_enum == tl::codegen::ptx::DataType::kInt4 ||
        dtype_a_enum == tl::codegen::ptx::DataType::kUInt4) {
      a_bias_expr = arith::Analyzer().Simplify(truncdiv(a_bias_expr, 2));
    }
    if (dtype_b_enum == tl::codegen::ptx::DataType::kInt4 ||
        dtype_b_enum == tl::codegen::ptx::DataType::kUInt4) {
      b_bias_expr = arith::Analyzer().Simplify(truncdiv(b_bias_expr, 2));
    }
    std::string a_bias = this->PrintExpr(a_bias_expr);
    std::string b_bias = this->PrintExpr(b_bias_expr);
    auto [m, n, k] = tl::codegen::ptx::ParseMMAShape(shape);

    need_mma_instruction_h_ = true;
    this->PrintIndent();
    std::string mma_call =
        "tl::mma_sync<(AType), (BType), (CType), (M), (N), (K), (TransA), "
        "(TransB)>(reinterpret_cast<(CRegType)*>((C_ptr) + (C_offset)), "
        "reinterpret_cast<const (ARegType)*>((A_ptr) + (A_offset)), "
        "reinterpret_cast<const (BRegType)*>((B_ptr) + (B_offset)));\n";
    tl::codegen::Replacer replacer;

    std::string AType = tl::codegen::ptx::DTypeEnumToString(dtype_a_enum);
    std::string BType = tl::codegen::ptx::DTypeEnumToString(dtype_b_enum);
    std::string ARegType = tl::codegen::GetMMARegisterType(dtype_a_enum);
    if (ARegType == "float") {
      ARegType = "uint32_t";
    }
    std::string BRegType = tl::codegen::GetMMARegisterType(dtype_b_enum);
    if (BRegType == "float") {
      BRegType = "uint32_t";
    }
    replacer.register_rule("(AType)", AType);
    replacer.register_rule("(BType)", BType);
    replacer.register_rule("(CType)",
                           tl::codegen::ptx::DTypeEnumToString(dtype_c_enum));
    replacer.register_rule("(M)", std::to_string(m));
    replacer.register_rule("(N)", std::to_string(n));
    replacer.register_rule("(K)", std::to_string(k));
    replacer.register_rule("(TransA)", A_layout == "row" ? "false" : "true");
    replacer.register_rule("(TransB)", B_layout == "row" ? "false" : "true");
    replacer.register_rule("(ARegType)", ARegType);
    replacer.register_rule("(BRegType)", BRegType);
    replacer.register_rule("(CRegType)",
                           tl::codegen::GetMMARegisterType(dtype_c_enum));
    replacer.register_rule("(A_ptr)", a_ref);
    replacer.register_rule("(A_offset)", a_bias);
    replacer.register_rule("(B_ptr)", b_ref);
    replacer.register_rule("(B_offset)", b_bias);
    replacer.register_rule("(C_ptr)", c_ref);
    replacer.register_rule("(C_offset)", c_bias);
    this->stream << replacer.rewrite(mma_call);
  } else if (op->op.same_as(tl::tma_store_cluster())) {
    need_copy_sm90_h_ = true;
    ICHECK_EQ(op->args.size(), 5U) << "tma_store_cluster requires 5 args";
    PrimExpr size_arg = op->args[3];
    while (const auto *cast_node = size_arg.as<CastNode>()) {
      size_arg = cast_node->value;
    }
    if (const auto *size_imm = size_arg.as<IntImmNode>()) {
      ICHECK_EQ(size_imm->value % 16, 0)
          << "tma_store_cluster transfer size (" << size_imm->value
          << " bytes) must be a multiple of 16 bytes as required by "
             "cp.async.bulk";
    }
    this->PrintIndent();
    this->stream << "tl::tma_store_cluster(";
    this->stream << this->PrintExpr(op->args[0]) << ", ";
    this->stream << this->PrintExpr(op->args[1]) << ", ";
    this->stream << "(int)(" << this->PrintExpr(op->args[2]) << "), ";
    this->stream << "(uint32_t)(" << this->PrintExpr(op->args[3]) << "), ";
    this->stream << this->PrintExpr(op->args[4]) << ");\n";

  } else if (op->op.same_as(tl::ptx_cluster_store())) {
    ICHECK_EQ(op->args.size(), 4U);
    std::string buffer_var = this->PrintExpr(op->args[0]);
    std::string value = this->PrintExpr(op->args[1]);
    std::string dst_block = this->PrintExpr(op->args[2]);
    std::string index = this->PrintExpr(op->args[3]);

    this->need_cooperative_groups_ = true;
    this->PrintIndent();
    this->stream << "{\n";
    int cluster_scope = this->BeginScope();
    this->PrintIndent();
    this->stream << "namespace cg = cooperative_groups;\n";
    this->PrintIndent();
    this->stream << "cg::cluster_group cluster = cg::this_cluster();\n";
    this->PrintIndent();
    this->stream << "auto* dst_ptr = cluster.map_shared_rank(&" << buffer_var
                 << "[" << index << "], " << dst_block << ");\n";
    this->PrintIndent();
    this->stream << "*dst_ptr = " << value << ";\n";
    this->EndScope(cluster_scope);
    this->PrintIndent();
    this->stream << "}\n";

  } else if (op->op.same_as(tl::ptx_mma_sm70())) {
    // arg 0: shape: mXnXkX
    // arg 1: A layout: row/col
    // arg 2: B layout: row/col
    // arg 3: A precision: fp16
    // arg 4: B precision: fp16
    // arg 5: C precision: fp16, fp32
    // arg 6: A multiplicand
    // arg 7: A multiplicand index
    // arg 8: B multiplicand
    // arg 9: B multiplicand index
    // arg 10: C accumulator
    // arg 11: C accumulator index
    // arg 12: saturate
    ICHECK_EQ(op->args.size(), 12U);
    std::string shape = Downcast<StringImm>(op->args[0])->value;
    std::string A_layout = Downcast<StringImm>(op->args[1])->value;
    std::string B_layout = Downcast<StringImm>(op->args[2])->value;
    std::string A_dtype = Downcast<StringImm>(op->args[3])->value;
    std::string B_dtype = Downcast<StringImm>(op->args[4])->value;
    std::string C_dtype = Downcast<StringImm>(op->args[5])->value;
    std::string a_ref = this->PrintExpr(op->args[6]);
    std::string a_bias = this->PrintExpr(op->args[7]);
    std::string b_ref = this->PrintExpr(op->args[8]);
    std::string b_bias = this->PrintExpr(op->args[9]);
    std::string c_ref = this->PrintExpr(op->args[10]);
    std::string c_bias = this->PrintExpr(op->args[11]);
    auto dtype_a_enum = tl::codegen::ptx::DTypeFromString(A_dtype);
    auto dtype_b_enum = tl::codegen::ptx::DTypeFromString(B_dtype);
    auto dtype_c_enum = tl::codegen::ptx::DTypeFromString(C_dtype);
    auto [m, n, k] = tl::codegen::ptx::ParseMMAShape(shape);

    need_mma_sm70_instruction_h_ = true;
    this->PrintIndent();
    std::string mma_call =
        "tl::mma_sync_sm70<(AType), (BType), (CType), (M), (N), (K), (TransA), "
        "(TransB)>(reinterpret_cast<(CRegType)*>((C_ptr) + (C_offset)), "
        "reinterpret_cast<const (ARegType)*>((A_ptr) + (A_offset)), "
        "reinterpret_cast<const (BRegType)*>((B_ptr) + (B_offset)));\n";
    tl::codegen::Replacer replacer;

    replacer.register_rule("(AType)",
                           tl::codegen::ptx::DTypeEnumToString(dtype_a_enum));
    replacer.register_rule("(BType)",
                           tl::codegen::ptx::DTypeEnumToString(dtype_b_enum));
    replacer.register_rule("(CType)",
                           tl::codegen::ptx::DTypeEnumToString(dtype_c_enum));
    replacer.register_rule("(M)", std::to_string(m));
    replacer.register_rule("(N)", std::to_string(n));
    replacer.register_rule("(K)", std::to_string(k));
    replacer.register_rule("(TransA)", A_layout == "row" ? "false" : "true");
    replacer.register_rule("(TransB)", B_layout == "row" ? "false" : "true");
    replacer.register_rule("(ARegType)",
                           tl::codegen::GetMMARegisterType(dtype_a_enum));
    replacer.register_rule("(BRegType)",
                           tl::codegen::GetMMARegisterType(dtype_b_enum));
    replacer.register_rule("(CRegType)",
                           tl::codegen::GetMMARegisterType(dtype_c_enum));
    replacer.register_rule("(A_ptr)", a_ref);
    replacer.register_rule("(A_offset)", a_bias);
    replacer.register_rule("(B_ptr)", b_ref);
    replacer.register_rule("(B_offset)", b_bias);
    replacer.register_rule("(C_ptr)", c_ref);
    replacer.register_rule("(C_offset)", c_bias);
    this->stream << replacer.rewrite(mma_call);
  } else if (op->op.same_as(tl::ptx_mma_block_scale())) {
    need_mma_block_scale_instruction_h_ = true;
    // arg 0: accum_dtype
    // arg 1: shape: mXnXkX
    // arg 2: A layout: row/col
    // arg 3: B layout: row/col
    // arg 4: kind: mxf4nvf4
    // arg 5: scale_vec_size: 4
    // arg 6: A dtype: e2m1
    // arg 7: B dtype: e2m1
    // arg 8: scale_type: ue4m3
    // arg 9: A_data pointer
    // arg 10: A_offset
    // arg 11: B_data pointer
    // arg 12: B_offset
    // arg 13: C_data pointer
    // arg 14: C_offset
    // arg 15: scale_a_data
    // arg 16: scale_b_data
    // arg 17: scale_a_byte_id
    // arg 18: scale_a_thread_id
    // arg 19: scale_b_byte_id
    // arg 20: scale_b_thread_id
    ICHECK_EQ(op->args.size(), 21U);
    std::string accum_dtype = Downcast<StringImm>(op->args[0])->value;
    std::string shape = Downcast<StringImm>(op->args[1])->value;
    std::string A_layout = Downcast<StringImm>(op->args[2])->value;
    std::string B_layout = Downcast<StringImm>(op->args[3])->value;
    std::string kind = Downcast<StringImm>(op->args[4])->value;
    int scale_vec_size = static_cast<int>(Downcast<IntImm>(op->args[5])->value);
    std::string A_dtype = Downcast<StringImm>(op->args[6])->value;
    std::string B_dtype = Downcast<StringImm>(op->args[7])->value;
    std::string scale_type = Downcast<StringImm>(op->args[8])->value;
    std::string a_ref = this->PrintExpr(op->args[9]);
    std::string a_offset = this->PrintExpr(op->args[10]);
    std::string b_ref = this->PrintExpr(op->args[11]);
    std::string b_offset = this->PrintExpr(op->args[12]);
    std::string c_ref = this->PrintExpr(op->args[13]);
    std::string c_offset = this->PrintExpr(op->args[14]);
    std::string scale_a = this->PrintExpr(op->args[15]);
    std::string scale_b = this->PrintExpr(op->args[16]);
    std::string scale_a_byte_id = this->PrintExpr(op->args[17]);
    std::string scale_a_thread_id = this->PrintExpr(op->args[18]);
    std::string scale_b_byte_id = this->PrintExpr(op->args[19]);
    std::string scale_b_thread_id = this->PrintExpr(op->args[20]);

    bool supported_mxf4nvf4_4x_ue4m3 =
        accum_dtype == "float32" && shape == "m16n8k64" && A_layout == "row" &&
        B_layout == "col" && kind == "mxf4nvf4" && scale_vec_size == 4 &&
        A_dtype == "e2m1" && B_dtype == "e2m1" && scale_type == "ue4m3";
    ICHECK(supported_mxf4nvf4_4x_ue4m3)
        << "Unsupported ptx_mma_block_scale configuration: accum_dtype="
        << accum_dtype << ", shape=" << shape << ", A_layout=" << A_layout
        << ", B_layout=" << B_layout << ", kind=" << kind
        << ", scale_vec_size=" << scale_vec_size << ", A_dtype=" << A_dtype
        << ", B_dtype=" << B_dtype << ", scale_type=" << scale_type
        << ". Currently supported: f32 m16n8k64 row.col kind::mxf4nvf4 "
           "scale_vec::4X e2m1.e2m1 f32 ue4m3.";

    auto resolve_fp4_packed_buffer =
        [&](const PrimExpr &var_expr, std::string &ref, std::string &offset) {
          if (const VarNode *var = var_expr.as<VarNode>()) {
            auto it = fp4_packed_buffers_.find(GetRef<Var>(var));
            if (it != fp4_packed_buffers_.end()) {
              ref = it->second;
              offset = "(" + offset + ") / 2";
            }
          }
        };
    resolve_fp4_packed_buffer(op->args[9], a_ref, a_offset);
    resolve_fp4_packed_buffer(op->args[11], b_ref, b_offset);

    this->PrintIndent();

    std::string mma_kind_enum = "tl::SM120MmaBlockScaledKind::kMxf4nvf4";
    std::string scale_type_enum = "tl::SM120MmaScaleType::kUE4M3";
    std::string mma_call =
        "tl::sm120_mma_sync_blockscaled<(MMA_KIND), (SCALE_VEC_SIZE), "
        "(SCALE_TYPE)>("
        "reinterpret_cast<float*>((C_ptr) + (C_offset)), "
        "reinterpret_cast<const uint32_t*>((A_ptr) + (A_offset)), "
        "reinterpret_cast<const uint32_t*>((B_ptr) + (B_offset)), "
        "reinterpret_cast<const float*>((C_ptr) + (C_offset)), "
        "(*reinterpret_cast<const uint32_t*>((scale_a))), "
        "(*reinterpret_cast<const uint32_t*>((scale_b))), "
        "static_cast<uint16_t>((scale_a_byte_id)), "
        "static_cast<uint16_t>((scale_a_thread_id)), "
        "static_cast<uint16_t>((scale_b_byte_id)), "
        "static_cast<uint16_t>((scale_b_thread_id)));\n";

    tl::codegen::Replacer replacer;
    replacer.register_rule("(MMA_KIND)", mma_kind_enum);
    replacer.register_rule("(SCALE_VEC_SIZE)", std::to_string(scale_vec_size));
    replacer.register_rule("(SCALE_TYPE)", scale_type_enum);
    replacer.register_rule("(A_ptr)", a_ref);
    replacer.register_rule("(A_offset)", a_offset);
    replacer.register_rule("(B_ptr)", b_ref);
    replacer.register_rule("(B_offset)", b_offset);
    replacer.register_rule("(C_ptr)", c_ref);
    replacer.register_rule("(C_offset)", c_offset);
    replacer.register_rule("(scale_a)", scale_a);
    replacer.register_rule("(scale_b)", scale_b);
    replacer.register_rule("(scale_a_byte_id)", scale_a_byte_id);
    replacer.register_rule("(scale_a_thread_id)", scale_a_thread_id);
    replacer.register_rule("(scale_b_byte_id)", scale_b_byte_id);
    replacer.register_rule("(scale_b_thread_id)", scale_b_thread_id);
    this->stream << replacer.rewrite(mma_call);
  } else if (op->op.same_as(builtin::ptx_mma_sp())) {
    // arg 0: shape: mXnXkX
    // arg 1: A layout: row/col
    // arg 2: B layout: row/col
    // arg 3: A precision: fp16, fp32, ...
    // arg 4: B precision: fp16, fp32, ...
    // arg 5: C precision: fp16, fp32, ...
    // arg 6: A multiplicand pointer
    // arg 7: A multiplicand index
    // arg 8: B multiplicand pointer
    // arg 9: B multiplicand index
    // arg 10: C accumulator pointer
    // arg 11: C accumulator index
    // arg 12: metadata
    // arg 13: metadata index
    // arg 14: sparse_selector
    // arg 15: saturate
    ICHECK_EQ(op->args.size(), 16U);
    std::string shape = Downcast<StringImm>(op->args[0])->value;
    std::string A_layout = Downcast<StringImm>(op->args[1])->value;
    std::string B_layout = Downcast<StringImm>(op->args[2])->value;
    std::string A_dtype = Downcast<StringImm>(op->args[3])->value;
    std::string B_dtype = Downcast<StringImm>(op->args[4])->value;
    std::string C_dtype = Downcast<StringImm>(op->args[5])->value;
    std::string a_ref = this->PrintExpr(op->args[6]);
    std::string a_offset = this->PrintExpr(op->args[7]);
    std::string b_ref = this->PrintExpr(op->args[8]);
    std::string b_offset = this->PrintExpr(op->args[9]);
    std::string c_ref = this->PrintExpr(op->args[10]);
    std::string c_offset = this->PrintExpr(op->args[11]);
    std::string e_ref = this->PrintExpr(op->args[12]);
    std::string e_offset = this->PrintExpr(op->args[13]);
    int64_t sparse_selector = Downcast<IntImm>(op->args[14])->value;

    auto dtype_a_enum = tl::codegen::ptx::DTypeFromString(A_dtype);
    auto dtype_b_enum = tl::codegen::ptx::DTypeFromString(B_dtype);
    auto dtype_c_enum = tl::codegen::ptx::DTypeFromString(C_dtype);
    auto [m, n, k] = tl::codegen::ptx::ParseMMAShape(shape);

    need_mma_sp_instruction_h_ = true;
    this->PrintIndent();

    std::string mma_call =
        "tl::mma_sp_sync<(AType), (BType), (CType), (M), (N), (K), (TransA), "
        "(TransB), (SparseSel)>("
        "reinterpret_cast<(CRegType)*>((C_ptr) + (C_offset)), "
        "reinterpret_cast<const (ARegType)*>((A_ptr) + (A_offset)), "
        "reinterpret_cast<const (BRegType)*>((B_ptr) + (B_offset)), "
        "reinterpret_cast<const uint32_t*>((E_ptr) + (E_offset)));\n";
    tl::codegen::Replacer replacer;

    // TF32 workaround: float32 A/B in TF32 context maps to kTensorFloat32.
    std::string AType = tl::codegen::ptx::DTypeEnumToString(dtype_a_enum);
    if (AType == "tl::DataType::kFloat32") {
      AType = "tl::DataType::kTensorFloat32";
    }
    std::string BType = tl::codegen::ptx::DTypeEnumToString(dtype_b_enum);
    if (BType == "tl::DataType::kFloat32") {
      BType = "tl::DataType::kTensorFloat32";
    }
    std::string ARegType = tl::codegen::GetMMARegisterType(dtype_a_enum);
    if (ARegType == "float") {
      ARegType = "uint32_t";
    }
    std::string BRegType = tl::codegen::GetMMARegisterType(dtype_b_enum);
    if (BRegType == "float") {
      BRegType = "uint32_t";
    }

    replacer.register_rule("(AType)", AType);
    replacer.register_rule("(BType)", BType);
    replacer.register_rule("(CType)",
                           tl::codegen::ptx::DTypeEnumToString(dtype_c_enum));
    replacer.register_rule("(M)", std::to_string(m));
    replacer.register_rule("(N)", std::to_string(n));
    replacer.register_rule("(K)", std::to_string(k));
    replacer.register_rule("(TransA)", A_layout == "row" ? "false" : "true");
    replacer.register_rule("(TransB)", B_layout == "row" ? "false" : "true");
    replacer.register_rule("(SparseSel)", sparse_selector == 0
                                              ? "SM80::MMA::SparseSel::Zero"
                                              : "SM80::MMA::SparseSel::One");
    replacer.register_rule("(ARegType)", ARegType);
    replacer.register_rule("(BRegType)", BRegType);
    replacer.register_rule("(CRegType)",
                           tl::codegen::GetMMARegisterType(dtype_c_enum));
    replacer.register_rule("(A_ptr)", a_ref);
    replacer.register_rule("(A_offset)", a_offset);
    replacer.register_rule("(B_ptr)", b_ref);
    replacer.register_rule("(B_offset)", b_offset);
    replacer.register_rule("(C_ptr)", c_ref);
    replacer.register_rule("(C_offset)", c_offset);
    replacer.register_rule("(E_ptr)", e_ref);
    replacer.register_rule("(E_offset)", e_offset);
    this->stream << replacer.rewrite(mma_call);
  } else if (op->op.same_as(tl::ptx_wgmma_ss())) {
    // arg 0: dtype
    // arg 1: shape
    // arg 2: A_layout
    // arg 3: B_layout
    // arg 4: A_dtype
    // arg 5: B_dtype
    // arg 6: C_dtype
    // arg 7: multiplicand_a
    // arg 8: multiplicand_b
    // arg 9: accumulator
    // arg 10: saturate
    ICHECK_EQ(op->args.size(), 15U) << "ptx_wgmma_ss args is " << op->args;
    std::string shape = Downcast<StringImm>(op->args[0])->value;
    bool a_is_k_major = Downcast<Bool>(op->args[1])->value;
    bool b_is_k_major = Downcast<Bool>(op->args[2])->value;
    std::string A_dtype = Downcast<StringImm>(op->args[3])->value;
    std::string B_dtype = Downcast<StringImm>(op->args[4])->value;
    std::string C_dtype = Downcast<StringImm>(op->args[5])->value;
    std::string a_desc = this->PrintExpr(op->args[6]);
    std::string A_offset = this->PrintExpr(op->args[7]);
    std::string b_desc = this->PrintExpr(op->args[8]);
    std::string B_offset = this->PrintExpr(op->args[9]);
    std::string c_ref = this->PrintExpr(op->args[10]);
    std::string c_offset = this->PrintExpr(op->args[11]);
    std::string scale_out = this->PrintExpr(op->args[12]);
    bool scale_in_a = Downcast<Bool>(op->args[13])->value;
    bool scale_in_b = Downcast<Bool>(op->args[14])->value;

    const bool a_is_shared = true;
    this->PrintIndent();
    auto [m, n, k] = tl::codegen::ptx::ParseMMAShape(shape);
    need_wgmma_instruction_h_ = true;
    std::string wgmma_asm_code =
        "tl::wgmma_ss<(AType), (BType), (CType), (M), (N), (K), (tnspA), "
        "(tnspB), (scaleA), (scaleB)>(uint64_t((desc_a) + (A_offset)), "
        "uint64_t((desc_b) + (B_offset)), ((uint32_t*)((C))), (scale_out));\n";
    // replace patterns
    tl::codegen::Replacer replacer;

    std::string AType = tl::codegen::ptx::DTypeEnumToString(A_dtype);
    std::string BType = tl::codegen::ptx::DTypeEnumToString(B_dtype);

    replacer.register_rule("(AType)", AType);
    replacer.register_rule("(BType)", BType);
    replacer.register_rule("(CType)",
                           tl::codegen::ptx::DTypeEnumToString(C_dtype));
    replacer.register_rule("(M)", std::to_string(m));
    replacer.register_rule("(N)", std::to_string(n));
    replacer.register_rule("(K)", std::to_string(k));
    replacer.register_rule("(tnspA)", a_is_k_major ? "false" : "true");
    replacer.register_rule("(tnspB)", b_is_k_major ? "false" : "true");
    replacer.register_rule("(scaleA)", scale_in_a ? "1" : "-1");
    replacer.register_rule("(scaleB)", scale_in_b ? "1" : "-1");
    replacer.register_rule("(desc_a)", a_desc);
    replacer.register_rule("(A_offset)", A_offset);
    replacer.register_rule("(desc_b)", b_desc);
    replacer.register_rule("(B_offset)", B_offset);
    replacer.register_rule("(C)", c_ref + " + " + c_offset);
    replacer.register_rule("(scale_out)", scale_out);
    wgmma_asm_code = replacer.rewrite(wgmma_asm_code);
    this->stream << wgmma_asm_code;
  } else if (op->op.same_as(tl::ptx_wgmma_rs())) {
    // arg 0: shape
    // arg 1: B_layout
    // arg 2: A_dtype
    // arg 3: B_dtype
    // arg 4: C_dtype
    // arg 5: multiplicand_a
    // arg 6: multiplicand_a offset
    // arg 7: multiplicand_b descriptor
    // arg 8: multiplicand_b offset
    // arg 9: accumulator
    // arg 10: accumulator offset
    // arg 11: scale_out
    // arg 12: scale_in_a
    // arg 13: scale_in_b
    ICHECK_EQ(op->args.size(), 14U) << "ptx_wgmma_rs args is " << op->args;
    std::string shape = Downcast<StringImm>(op->args[0])->value;
    bool b_is_k_major = Downcast<Bool>(op->args[1])->value;
    std::string A_dtype = Downcast<StringImm>(op->args[2])->value;
    std::string B_dtype = Downcast<StringImm>(op->args[3])->value;
    std::string C_dtype = Downcast<StringImm>(op->args[4])->value;
    std::string a_ref = this->PrintExpr(op->args[5]);
    std::string A_offset = this->PrintExpr(op->args[6]);
    std::string b_desc = this->PrintExpr(op->args[7]);
    std::string B_offset = this->PrintExpr(op->args[8]);
    std::string c_ref = this->PrintExpr(op->args[9]);
    std::string c_offset = this->PrintExpr(op->args[10]);
    std::string scale_out = this->PrintExpr(op->args[11]);
    bool scale_in_a = Downcast<Bool>(op->args[12])->value;
    bool scale_in_b = Downcast<Bool>(op->args[13])->value;

    auto dtype_a_enum = tl::codegen::ptx::DTypeFromString(A_dtype);
    auto dtype_b_enum = tl::codegen::ptx::DTypeFromString(B_dtype);
    auto dtype_c_enum = tl::codegen::ptx::DTypeFromString(C_dtype);
    auto [m, n, k] = tl::codegen::ptx::ParseMMAShape(shape);

    need_wgmma_instruction_h_ = true;
    this->PrintIndent();
    std::string wgmma_call =
        "tl::wgmma_rs<(AType), (BType), (CType), (M), (N), (K), (tnspA), "
        "(tnspB), (scaleA), (scaleB)>(reinterpret_cast<const "
        "uint32_t*>((A_ptr) + (A_offset)), "
        "uint64_t((desc_b) + (B_offset)), "
        "reinterpret_cast<uint32_t*>((C_ptr) + (C_offset)), "
        "(scale_out));\n";

    tl::codegen::Replacer replacer;
    std::string AType = tl::codegen::ptx::DTypeEnumToString(A_dtype);
    std::string BType = tl::codegen::ptx::DTypeEnumToString(B_dtype);

    replacer.register_rule("(AType)", AType);
    replacer.register_rule("(BType)", BType);
    replacer.register_rule("(CType)",
                           tl::codegen::ptx::DTypeEnumToString(dtype_c_enum));
    replacer.register_rule("(M)", std::to_string(m));
    replacer.register_rule("(N)", std::to_string(n));
    replacer.register_rule("(K)", std::to_string(k));
    replacer.register_rule("(tnspA)", "false");
    replacer.register_rule("(tnspB)", b_is_k_major ? "false" : "true");
    replacer.register_rule("(scaleA)", scale_in_a ? "1" : "-1");
    replacer.register_rule("(scaleB)", scale_in_b ? "1" : "-1");
    replacer.register_rule("(A_ptr)", a_ref);
    replacer.register_rule("(A_offset)", A_offset);
    replacer.register_rule("(desc_b)", b_desc);
    replacer.register_rule("(B_offset)", B_offset);
    replacer.register_rule("(C_ptr)", c_ref);
    replacer.register_rule("(C_offset)", c_offset);
    replacer.register_rule("(scale_out)", scale_out);
    wgmma_call = replacer.rewrite(wgmma_call);
    this->stream << wgmma_call;
  } else if (op->op.same_as(tl::ptx_wgmma_sp_ss())) {
    ICHECK_EQ(op->args.size(), 18U) << "ptx_wgmma_sp_ss args is " << op->args;
    std::string wgmma_prefix = Downcast<StringImm>(op->args[0])->value;
    bool a_is_k_major = Downcast<Bool>(op->args[1])->value;
    bool b_is_k_major = Downcast<Bool>(op->args[2])->value;
    std::string A_dtype = Downcast<StringImm>(op->args[3])->value;
    std::string B_dtype = Downcast<StringImm>(op->args[4])->value;
    std::string C_dtype = Downcast<StringImm>(op->args[5])->value;
    std::string a_desc = this->PrintExpr(op->args[6]);
    std::string A_offset = this->PrintExpr(op->args[7]);
    std::string e_data = this->PrintExpr(op->args[8]);
    std::string E_offset = this->PrintExpr(op->args[9]);
    std::string sparse_selector = this->PrintExpr(op->args[10]);
    std::string b_desc = this->PrintExpr(op->args[11]);
    std::string B_offset = this->PrintExpr(op->args[12]);
    std::string c_data = this->PrintExpr(op->args[13]);
    std::string C_offset = this->PrintExpr(op->args[14]);
    std::string scale_out = this->PrintExpr(op->args[15]);
    bool scale_in_a = Downcast<Bool>(op->args[16])->value;
    bool scale_in_b = Downcast<Bool>(op->args[17])->value;

    this->PrintIndent();
    auto [m, n, k] = tl::codegen::ptx::ParseMMAShape(wgmma_prefix);
    need_wgmma_sp_instruction_h_ = true;
    int sparse_sel_val_ss = Downcast<IntImm>(op->args[10])->value;
    std::string spsel_ss = (sparse_sel_val_ss == 0)
                               ? "cute::SM90::GMMA::SparseSel::Zero"
                               : "cute::SM90::GMMA::SparseSel::One";
    std::string wgmma_sp_asm_code =
        "tl::wgmma_sp_ss<(AType), (BType), (CType), (M), (N), (K), (tnspA), "
        "(tnspB), (scaleA), (scaleB), (spsel)>(uint64_t((desc_a) + "
        "(A_offset)), "
        "uint64_t((desc_b) + (B_offset)), "
        "reinterpret_cast<uint32_t*>((C_data)) "
        "+ (C_offset), (scale_out), *reinterpret_cast<uint32_t*>((e_data) + "
        "(E_offset)));\n";

    tl::codegen::Replacer replacer;
    std::string AType = tl::codegen::ptx::DTypeEnumToString(A_dtype);
    if (AType == "tl::DataType::kFloat32") {
      AType = "tl::DataType::kTensorFloat32";
    }
    std::string BType = tl::codegen::ptx::DTypeEnumToString(B_dtype);
    if (BType == "tl::DataType::kFloat32") {
      BType = "tl::DataType::kTensorFloat32";
    }

    replacer.register_rule("(AType)", AType);
    replacer.register_rule("(BType)", BType);
    replacer.register_rule("(CType)",
                           tl::codegen::ptx::DTypeEnumToString(C_dtype));
    replacer.register_rule("(M)", std::to_string(m));
    replacer.register_rule("(N)", std::to_string(n));
    replacer.register_rule("(K)", std::to_string(k));
    replacer.register_rule("(tnspA)", a_is_k_major ? "false" : "true");
    replacer.register_rule("(tnspB)", b_is_k_major ? "false" : "true");
    replacer.register_rule("(scaleA)", scale_in_a ? "1" : "-1");
    replacer.register_rule("(scaleB)", scale_in_b ? "1" : "-1");
    replacer.register_rule("(spsel)", spsel_ss);
    replacer.register_rule("(desc_a)", a_desc);
    replacer.register_rule("(A_offset)", A_offset);
    replacer.register_rule("(e_data)", e_data);
    replacer.register_rule("(E_offset)", E_offset);
    replacer.register_rule("(desc_b)", b_desc);
    replacer.register_rule("(B_offset)", B_offset);
    replacer.register_rule("(C_data)", c_data);
    replacer.register_rule("(C_offset)", C_offset);
    replacer.register_rule("(scale_out)", scale_out);
    wgmma_sp_asm_code = replacer.rewrite(wgmma_sp_asm_code);
    this->stream << wgmma_sp_asm_code;
  } else if (op->op.same_as(tl::ptx_wgmma_sp_rs())) {
    ICHECK_EQ(op->args.size(), 17U) << "ptx_wgmma_sp_rs args is " << op->args;
    std::string wgmma_prefix = Downcast<StringImm>(op->args[0])->value;
    bool b_is_k_major = Downcast<Bool>(op->args[1])->value;
    std::string A_dtype = Downcast<StringImm>(op->args[2])->value;
    std::string B_dtype = Downcast<StringImm>(op->args[3])->value;
    std::string C_dtype = Downcast<StringImm>(op->args[4])->value;
    std::string a_ref = this->PrintExpr(op->args[5]);
    std::string A_offset = this->PrintExpr(op->args[6]);
    std::string e_data = this->PrintExpr(op->args[7]);
    std::string E_offset = this->PrintExpr(op->args[8]);
    std::string sparse_selector = this->PrintExpr(op->args[9]);
    std::string b_desc = this->PrintExpr(op->args[10]);
    std::string B_offset = this->PrintExpr(op->args[11]);
    std::string c_data = this->PrintExpr(op->args[12]);
    std::string C_offset = this->PrintExpr(op->args[13]);
    std::string scale_out = this->PrintExpr(op->args[14]);
    bool scale_in_a = Downcast<Bool>(op->args[15])->value;
    bool scale_in_b = Downcast<Bool>(op->args[16])->value;

    auto [m, n, k] = tl::codegen::ptx::ParseMMAShape(wgmma_prefix);
    need_wgmma_sp_instruction_h_ = true;
    this->PrintIndent();
    int sparse_sel_val_rs = Downcast<IntImm>(op->args[9])->value;
    std::string spsel_rs = (sparse_sel_val_rs == 0)
                               ? "cute::SM90::GMMA::SparseSel::Zero"
                               : "cute::SM90::GMMA::SparseSel::One";
    std::string wgmma_sp_rs_asm_code =
        "tl::wgmma_sp_rs<(AType), (BType), (CType), (M), (N), (K), false, "
        "(tnspB), (scaleA), (scaleB), (spsel)>(reinterpret_cast<const "
        "uint32_t*>((A_ptr) + "
        "(A_offset)), uint64_t((desc_b) + (B_offset)), "
        "reinterpret_cast<uint32_t*>((C_data)) + (C_offset), (scale_out), "
        "*reinterpret_cast<uint32_t*>((e_data) + (E_offset)));\n";

    tl::codegen::Replacer replacer;
    std::string AType = tl::codegen::ptx::DTypeEnumToString(A_dtype);
    if (AType == "tl::DataType::kFloat32") {
      AType = "tl::DataType::kTensorFloat32";
    }
    std::string BType = tl::codegen::ptx::DTypeEnumToString(B_dtype);
    if (BType == "tl::DataType::kFloat32") {
      BType = "tl::DataType::kTensorFloat32";
    }

    replacer.register_rule("(AType)", AType);
    replacer.register_rule("(BType)", BType);
    replacer.register_rule("(CType)",
                           tl::codegen::ptx::DTypeEnumToString(C_dtype));
    replacer.register_rule("(M)", std::to_string(m));
    replacer.register_rule("(N)", std::to_string(n));
    replacer.register_rule("(K)", std::to_string(k));
    replacer.register_rule("(tnspB)", b_is_k_major ? "false" : "true");
    replacer.register_rule("(scaleA)", scale_in_a ? "1" : "-1");
    replacer.register_rule("(scaleB)", scale_in_b ? "1" : "-1");
    replacer.register_rule("(spsel)", spsel_rs);
    replacer.register_rule("(A_ptr)", a_ref);
    replacer.register_rule("(A_offset)", A_offset);
    replacer.register_rule("(e_data)", e_data);
    replacer.register_rule("(E_offset)", E_offset);
    replacer.register_rule("(desc_b)", b_desc);
    replacer.register_rule("(B_offset)", B_offset);
    replacer.register_rule("(C_data)", c_data);
    replacer.register_rule("(C_offset)", C_offset);
    replacer.register_rule("(scale_out)", scale_out);
    wgmma_sp_rs_asm_code = replacer.rewrite(wgmma_sp_rs_asm_code);
    this->stream << wgmma_sp_rs_asm_code;
  } else if (op->op.same_as(tl::ptx_tcgen05_mma_ss())) {
    ICHECK_EQ(op->args.size(), 15U)
        << "ptx_tcgen05_mma_ss args is " << op->args;
    std::string kind_dtype = Downcast<StringImm>(op->args[0])->value;
    std::string a_desc = this->PrintExpr(op->args[1]);
    std::string A_offset = this->PrintExpr(op->args[2]);
    std::string b_desc = this->PrintExpr(op->args[3]);
    std::string B_offset = this->PrintExpr(op->args[4]);
    std::string c_ref = this->PrintExpr(op->args[5]);
    std::string c_offset = this->PrintExpr(op->args[6]);
    PrimExpr desc_expr = op->args[7];
    std::string scale_out = this->PrintExpr(op->args[8]);
    std::string mask0 = this->PrintExpr(op->args[9]);
    std::string mask1 = this->PrintExpr(op->args[10]);
    std::string mask2 = this->PrintExpr(op->args[11]);
    std::string mask3 = this->PrintExpr(op->args[12]);
    bool enable_ws = Downcast<Bool>(op->args[13])->value;
    bool enable_2cta = Downcast<Bool>(op->args[14])->value;

    std::string use_2cta_suffix;
    if (enable_ws) {
      ICHECK(!enable_2cta)
          << "enable_ws and enable_2cta cannot be true at the same time";
    } else {
      use_2cta_suffix = std::string(", ") + (enable_2cta ? "true" : "false");
    }
    auto dtype_enum = tl::codegen::ptx::DTypeFromString(kind_dtype);
    std::string ab_type_str = tl::codegen::ptx::DTypeEnumToString(dtype_enum);

    need_tcgen05mma_instruction_h_ = true;
    this->PrintIndent();
    std::string tcgen05_call =
        "tl::(tcgen05_name)<(ABType)(USE_2CTA_SUFFIX)>(uint64_t((desc_a) + "
        "(A_offset)), "
        "uint64_t((desc_b) + (B_offset)), (*reinterpret_cast<uint32_t*>((C))) "
        "+ (C_offset), "
        "(scale_out), static_cast<uint32_t>((desc_val)), (mask0), (mask1), "
        "(mask2), (mask3));\n";
    tl::codegen::Replacer replacer;
    replacer.register_rule("(ABType)", ab_type_str);
    replacer.register_rule("(USE_2CTA_SUFFIX)", use_2cta_suffix);
    replacer.register_rule("(desc_a)", a_desc);
    replacer.register_rule("(A_offset)", A_offset);
    replacer.register_rule("(desc_b)", b_desc);
    replacer.register_rule("(B_offset)", B_offset);
    replacer.register_rule("(C)", c_ref);
    replacer.register_rule("(C_offset)", c_offset);
    replacer.register_rule("(tcgen05_name)",
                           enable_ws ? "tcgen05mma_ws_ss" : "tcgen05mma_ss");
    replacer.register_rule("(scale_out)", scale_out);
    replacer.register_rule("(desc_val)", this->PrintExpr(desc_expr));
    replacer.register_rule("(mask0)", mask0);
    replacer.register_rule("(mask1)", mask1);
    replacer.register_rule("(mask2)", mask2);
    replacer.register_rule("(mask3)", mask3);
    tcgen05_call = replacer.rewrite(tcgen05_call);
    this->stream << tcgen05_call;
  } else if (op->op.same_as(tl::ptx_tcgen05_mma_ts())) {
    // TS: A from TMEM, B from SMEM (desc)
    ICHECK_EQ(op->args.size(), 14U)
        << "ptx_tcgen05_mma_ts args is " << op->args;
    std::string kind_dtype = Downcast<StringImm>(op->args[0])->value;
    std::string a_ref = this->PrintExpr(op->args[1]);
    std::string A_offset = this->PrintExpr(op->args[2]);
    std::string b_desc = this->PrintExpr(op->args[3]);
    std::string B_offset = this->PrintExpr(op->args[4]);
    std::string c_ref = this->PrintExpr(op->args[5]);
    std::string c_offset = this->PrintExpr(op->args[6]);
    PrimExpr desc_expr = op->args[7];
    std::string scale_out = this->PrintExpr(op->args[8]);
    std::string mask0 = this->PrintExpr(op->args[9]);
    std::string mask1 = this->PrintExpr(op->args[10]);
    std::string mask2 = this->PrintExpr(op->args[11]);
    std::string mask3 = this->PrintExpr(op->args[12]);
    bool enable_2cta = Downcast<Bool>(op->args[13])->value;

    auto dtype_enum = tl::codegen::ptx::DTypeFromString(kind_dtype);
    std::string use_2cta_suffix =
        std::string(", ") + (enable_2cta ? "true" : "false");

    need_tcgen05mma_instruction_h_ = true;
    this->PrintIndent();
    std::string tcgen05_call =
        "tl::tcgen05mma_ts<(ABType)(USE_2CTA_SUFFIX)>( "
        "(*reinterpret_cast<uint32_t*>((A))) + "
        "(A_offset), "
        "uint64_t((desc_b) + (B_offset)), (*reinterpret_cast<uint32_t*>((C))) "
        "+ (C_offset), "
        "(scale_out), static_cast<uint32_t>((desc_val)), (mask0), (mask1), "
        "(mask2), (mask3));\n";
    tl::codegen::Replacer replacer;
    replacer.register_rule("(ABType)",
                           tl::codegen::ptx::DTypeEnumToString(dtype_enum));
    replacer.register_rule("(USE_2CTA_SUFFIX)", use_2cta_suffix);
    replacer.register_rule("(A)", a_ref);
    replacer.register_rule("(A_offset)", A_offset);
    replacer.register_rule("(desc_b)", b_desc);
    replacer.register_rule("(B_offset)", B_offset);
    replacer.register_rule("(C)", c_ref);
    replacer.register_rule("(C_offset)", c_offset);
    replacer.register_rule("(scale_out)", scale_out);
    replacer.register_rule("(desc_val)", this->PrintExpr(desc_expr));
    replacer.register_rule("(mask0)", mask0);
    replacer.register_rule("(mask1)", mask1);
    replacer.register_rule("(mask2)", mask2);
    replacer.register_rule("(mask3)", mask3);
    tcgen05_call = replacer.rewrite(tcgen05_call);
    this->stream << tcgen05_call;
  } else if (op->op.same_as(tl::ptx_tcgen05_mma_blockscaled_ss())) {
    ICHECK_EQ(op->args.size(), 16U)
        << "ptx_tcgen05_mma_blockscaled_ss expects 16 arguments";
    std::string kind_dtype = Downcast<StringImm>(op->args[0])->value;
    std::string a_desc = this->PrintExpr(op->args[1]);
    std::string A_offset = this->PrintExpr(op->args[2]);
    std::string b_desc = this->PrintExpr(op->args[3]);
    std::string B_offset = this->PrintExpr(op->args[4]);
    std::string c_ref = this->PrintExpr(op->args[5]);
    std::string c_offset = this->PrintExpr(op->args[6]);
    PrimExpr desc_expr = op->args[7];
    std::string scale_out = this->PrintExpr(op->args[8]);
    std::string sfa_ref = this->PrintExpr(op->args[9]);
    std::string sfa_offset = this->PrintExpr(op->args[10]);
    std::string sfb_ref = this->PrintExpr(op->args[11]);
    std::string sfb_offset = this->PrintExpr(op->args[12]);
    // args[13], [14] reserved for future mask/flags
    bool enable_2cta = Downcast<Bool>(op->args[15])->value;

    auto dtype_enum = tl::codegen::ptx::DTypeFromString(kind_dtype);

    need_tcgen05mma_instruction_h_ = true;
    this->PrintIndent();
    std::string tcgen05_call =
        "tl::(tcgen05_name)<(ABType), (USE_2CTA)>(uint64_t((desc_a) + "
        "(A_offset)), "
        "uint64_t((desc_b) + (B_offset)), (*reinterpret_cast<uint32_t*>((C))) "
        "+ (C_offset), "
        "(scale_out), static_cast<uint32_t>((desc_val)), "
        "(*reinterpret_cast<uint32_t*>((SFA))) + (SFA_offset), "
        "(*reinterpret_cast<uint32_t*>((SFB))) + (SFB_offset));\n";
    tl::codegen::Replacer replacer;
    replacer.register_rule("(ABType)",
                           tl::codegen::ptx::DTypeEnumToString(dtype_enum));
    replacer.register_rule("(USE_2CTA)", enable_2cta ? "true" : "false");
    replacer.register_rule("(desc_a)", a_desc);
    replacer.register_rule("(A_offset)", A_offset);
    replacer.register_rule("(desc_b)", b_desc);
    replacer.register_rule("(B_offset)", B_offset);
    replacer.register_rule("(C)", c_ref);
    replacer.register_rule("(C_offset)", c_offset);
    replacer.register_rule("(tcgen05_name)", "tcgen05mma_blockscaled_ss");
    replacer.register_rule("(scale_out)", scale_out);
    replacer.register_rule("(desc_val)", this->PrintExpr(desc_expr));
    replacer.register_rule("(SFA)", sfa_ref);
    replacer.register_rule("(SFA_offset)", sfa_offset);
    replacer.register_rule("(SFB)", sfb_ref);
    replacer.register_rule("(SFB_offset)", sfb_offset);
    tcgen05_call = replacer.rewrite(tcgen05_call);
    this->stream << tcgen05_call;
  } else if (op->op.same_as(tl::ptx_tcgen05_cp_warpx4())) {
    ICHECK_EQ(op->args.size(), 3U)
        << "ptx_tcgen05_cp_warpx4 expects 3 arguments";
    need_tcgen05_common_h_ = true;
    // arg[0] = smem pointer, arg[1] = tmem data pointer, arg[2] = tmem column
    // offset
    std::string smem_ptr = this->PrintExpr(op->args[0]);
    std::string tmem_ptr = this->PrintExpr(op->args[1]);
    std::string tmem_col_offset = this->PrintExpr(op->args[2]);
    bool use_2cta = false;
    if (op->annotations.find("use_2cta") != op->annotations.end()) {
      use_2cta = Downcast<Bool>(op->annotations["use_2cta"])->value;
    }
    this->PrintIndent();
    this->stream << "tl::tcgen05_cp<" << (use_2cta ? "true" : "false") << ">("
                 << "tl::make_sf_smem_desc(reinterpret_cast<void*>(" << smem_ptr
                 << ")), "
                 << "(*reinterpret_cast<uint32_t*>(" << tmem_ptr << ")) + "
                 << tmem_col_offset << ");\n";
  } else if (op->op.same_as(tl::ptx_tcgen05_sf_warp_transpose())) {
    ICHECK_EQ(op->args.size(), 1U)
        << "ptx_tcgen05_sf_warp_transpose expects 1 argument";
    need_tcgen05_common_h_ = true;
    std::string smem_ptr = this->PrintExpr(op->args[0]);
    this->PrintIndent();
    this->stream << "tl::tcgen05_sf_warp_transpose(reinterpret_cast<uint32_t*>("
                 << smem_ptr << "));\n";
  } else if (op->op.same_as(tl::tcgen05_ld())) {
    ICHECK(op->args.size() == 6U || op->args.size() == 7U)
        << "tcgen05_ld expects 6 or 7 arguments";
    need_copy_sm100_h_ = true;
    int inst_bits = Downcast<IntImm>(op->args[0])->value;
    int chunks = Downcast<IntImm>(op->args[1])->value;
    bool pack16 = Downcast<Bool>(op->args[2])->value;
    std::string tmem_start_col = this->PrintExpr(op->args[3]);
    std::string col_offset = this->PrintExpr(op->args[4]);
    // The datapath count is optional: a hand-written call from before it
    // existed means the sub-partition-filling (32dp) wrappers.
    bool has_datapaths = op->args.size() == 7U;
    int datapaths = has_datapaths ? Downcast<IntImm>(op->args[5])->value : 32;
    std::string dst_ptr = this->PrintExpr(op->args[has_datapaths ? 6 : 5]);
    this->PrintIndent();
    this->stream << "tl::tcgen05_ld_" << datapaths << "dp" << inst_bits
                 << "bNx<" << chunks << ", " << (pack16 ? "true" : "false")
                 << ">(" << tmem_start_col << ", " << col_offset << ", "
                 << dst_ptr << ");\n";
  } else if (op->op.same_as(tl::tcgen05_st())) {
    ICHECK(op->args.size() == 6U || op->args.size() == 7U)
        << "tcgen05_st expects 6 or 7 arguments";
    need_copy_sm100_h_ = true;
    int inst_bits = Downcast<IntImm>(op->args[0])->value;
    int chunks = Downcast<IntImm>(op->args[1])->value;
    bool unpack16 = Downcast<Bool>(op->args[2])->value;
    std::string tmem_start_col = this->PrintExpr(op->args[3]);
    std::string col_offset = this->PrintExpr(op->args[4]);
    // The datapath count is optional: a hand-written call from before it
    // existed means the sub-partition-filling (32dp) wrappers.
    bool has_datapaths = op->args.size() == 7U;
    int datapaths = has_datapaths ? Downcast<IntImm>(op->args[5])->value : 32;
    std::string src_ptr = this->PrintExpr(op->args[has_datapaths ? 6 : 5]);
    this->PrintIndent();
    this->stream << "tl::tcgen05_st_" << datapaths << "dp" << inst_bits
                 << "bNx<" << chunks << ", " << (unpack16 ? "true" : "false")
                 << ">(" << tmem_start_col << ", " << col_offset << ", "
                 << src_ptr << ");\n";
  } else if (op->op.same_as(tl::tcgen05_mma_arrive())) {
    ICHECK_EQ(op->args.size(), 1U) << "tcgen05_mma_arrive expects 1 argument";
    need_tcgen05_common_h_ = true;
    std::ostringstream ss;
    ss << "tl::tcgen05_mma_arrive";
    if (op->annotations.find("use_2cta") != op->annotations.end() &&
        Downcast<Bool>(op->annotations["use_2cta"])->value) {
      ss << "<true>";
    }
    print_extern_call_stmt(ss.str());
  } else if (op->op.same_as(tl::tcgen05_before_thread_sync())) {
    ICHECK_EQ(op->args.size(), 0U)
        << "tcgen05_before_thread_sync expects no arguments";
    need_tcgen05_common_h_ = true;
    print_extern_call_stmt("tl::tcgen05_before_thread_sync");
  } else if (op->op.same_as(tl::tcgen05_after_thread_sync())) {
    ICHECK_EQ(op->args.size(), 0U)
        << "tcgen05_after_thread_sync expects no arguments";
    need_tcgen05_common_h_ = true;
    print_extern_call_stmt("tl::tcgen05_after_thread_sync");
  } else if (op->op.same_as(builtin::ptx_ldmatrix())) {
    // arg 0: whether the matrix is loaded in column major format or not.
    // arg 1: number of matrices to load.
    // arg 2: The data type in the matrix, .b16 is the only accepted data type.
    // arg 3: pointer to local buffer.
    // arg 4: The offset of the element to store in the local buffer.
    // arg 5: pointer to the shared memory buffer to load.
    // arg 6: The offset of the start element of the row to load in shared
    // memory.
    ICHECK_EQ(op->args.size(), 7U);
    bool trans = Downcast<Bool>(op->args[0])->value;
    int num = Downcast<Integer>(op->args[1])->value;
    std::string type = Downcast<StringImm>(op->args[2])->value;
    std::string local_ptr = this->PrintExpr(op->args[3]);
    bool is_packed_int4 =
        op->dtype.bits() == 4 && (op->dtype.is_int() || op->dtype.is_uint());
    PrimExpr local_elem_offset_expr = op->args[4];
    if (is_packed_int4) {
      local_elem_offset_expr =
          arith::Analyzer().Simplify(truncdiv(local_elem_offset_expr, 2));
    }
    std::string local_elem_offset = this->PrintExpr(local_elem_offset_expr);
    std::string smem_ptr = this->PrintExpr(op->args[5]);

    if (trans && op->dtype.bits() == 8) {
      // Since ldmatrix assumes that a matrix element is 16 bit, it cannot
      // properly transpose an int8 matrix.
      std::string smem_stride = this->PrintExpr(op->args[6]);
      ICHECK(num == 4);
      os << "for (int i = 0; i < 16; ++i) {\n";
      os << local_ptr << "[" + local_elem_offset + " + i] = " << smem_ptr
         << "[(i % 8) / 4 * " + smem_stride +
                " * 16 + (threadIdx.x % 4) * 4 * " + smem_stride +
                "+ (i % 4) * " + smem_stride +
                " + threadIdx.x / 4 + (i / 8) * 8];\n";
      os << "}\n";
    } else {
      PrimExpr smem_elem_offset_expr = op->args[6];
      if (is_packed_int4) {
        smem_elem_offset_expr =
            arith::Analyzer().Simplify(truncdiv(smem_elem_offset_expr, 2));
      }
      std::string smem_elem_offset = this->PrintExpr(smem_elem_offset_expr);
      std::string func_name = "tl::ptx_ldmatrix_x" + std::to_string(num);
      if (trans == 1)
        func_name += "_trans";
      this->PrintIndent();
      this->stream << func_name << "(" << smem_ptr << " + " << smem_elem_offset
                   << ", " << local_ptr << " + " << local_elem_offset << ");\n";
    }
  } else if (op->op.same_as(builtin::mma_store())) {
    int m = Downcast<Integer>(op->args[0])->value;
    int n = Downcast<Integer>(op->args[1])->value;
    std::string dst = this->PrintExpr(op->args[2]);
    std::string src = this->PrintExpr(op->args[3]);
    std::string src_offset = this->PrintExpr(op->args[4]);
    PrimExpr stride = op->args[5];

    ICHECK(m == 16 && n == 16)
        << "Only m == 16 && n == 16 case supported for now";

    // Each thread in a warp holds a certain number of elements of an MMA
    // output. For example, if we compute a 16x16 tile using MMA, each thread
    // holds 8 elements in its registers. So conceptually, a warp memory is
    // organized as a 32x8 block. A map from a 16x16 tile to a 32x8 block of
    // memory is specified by the index map below.

    // To store the 32x8 output back to a 16x16 tile in shared or global memory,
    // we invert this map to determine the output location for each 8 element.

    const auto index_map_func =
        Function::GetGlobal("tir.index_map.shared_16x16_to_mma_32x8_layout");

    IndexMap index_map;
    if (!index_map_func) {
      Var i, j;

      // The index map is defined as follows:
      index_map = IndexMap(
          {i, j}, {4 * FloorMod(i, 8) + FloorDiv(FloorMod(j, 8), 2),
                   4 * FloorDiv(j, 8) + FloorDiv(i, 8) * 2 + FloorMod(j, 2)});
    } else {
      index_map = IndexMap::FromFunc(2, *index_map_func);
    }

    arith::Analyzer analyzer;
    auto inverse_index_map =
        index_map.Inverse({Range(0, m), Range(0, n)}, &analyzer);
    auto indices_16x16 = inverse_index_map->final_indices;

    // "//" and "%" in the index map are translated to FloorDiv/Mod, but the
    // plain Div/Mod are fine. FloorDiv/Mod are supposed to be lowered before
    // they reach codegen, so manually replace them to the plain ones here.
    class LowerFloorDivMod : public ExprMutator {
    public:
      PrimExpr VisitExpr_(const FloorDivNode *op) {
        return tirx::Div(this->VisitExpr(op->a), this->VisitExpr(op->b));
      }
      PrimExpr VisitExpr_(const FloorModNode *op) {
        return tirx::Mod(this->VisitExpr(op->a), this->VisitExpr(op->b));
      }
    };

    auto dst_ind =
        LowerFloorDivMod()(indices_16x16[0] * stride + indices_16x16[1]);

    var_idmap_[inverse_index_map->initial_indices[0].get()] = "threadIdx.x";
    var_idmap_[inverse_index_map->initial_indices[1].get()] = "local_id";
    if (op->dtype.bits() == 16) {
      os << "for (int local_id = 0; local_id < 8; local_id+=2) {\n";
      os << "*((uint *)&" << dst << "[" + this->PrintExpr(dst_ind) + "])"
         << " = "
         << "*((uint *)&" << src << "[" << src_offset << " + local_id]);\n";
      os << "}\n";
    } else {
      os << "for (int local_id = 0; local_id < 8; ++local_id) {\n";
      os << dst << "[" + this->PrintExpr(dst_ind) + "]" << " = " << src << "["
         << src_offset << " + local_id];\n";
      os << "}\n";
    }

  } else if (op->op.same_as(builtin::mma_fill())) {
    std::string num_elem = this->PrintExpr(op->args[0]);
    std::string dst = this->PrintExpr(op->args[1]);
    std::string dst_offset = this->PrintExpr(op->args[2]);

    os << "for (int i = 0; i < " << num_elem << "; ++i) {\n";
    os << dst << "[" << dst_offset << " + i] = 0.0;";
    os << "}\n";
  } else if (op->op.same_as(builtin::ptx_cp_async_bulk())) {
    need_cast_smem_ptr_to_int_ = true;
    std::string dst = this->PrintExpr(op->args[0]);
    std::string dst_offset = this->PrintExpr(op->args[1]);
    std::string src = this->PrintExpr(op->args[2]);
    std::string src_offset = this->PrintExpr(op->args[3]);
    std::string size = this->PrintExpr(op->args[4]);
    int barrier_id = Downcast<IntImm>(op->args[5])->value;
    ICHECK(barrier_id < barrier_count_);
    std::string barrier =
        barrier_name_ + "[" + std::to_string(barrier_id) + "]";
    this->stream << PrintCpAsyncBulkAsm(dst, dst_offset, src, src_offset, size,
                                        barrier);
  } else if (op->op.same_as(tl::ptx_st_bulk_shared())) {
    need_cast_smem_ptr_to_int_ = true;
    std::string smem = this->PrintExpr(op->args[0]);
    int64_t bytes = Downcast<IntImm>(op->args[1])->value;
    int64_t init_val = Downcast<IntImm>(op->args[2])->value;
    this->stream << "tl::st_bulk_shared<" << bytes << ", " << init_val
                 << ">((void*)(" << smem << "));\n";
  } else if (op->op.same_as(builtin::ptx_commit_group())) {
    this->stream << "__asm__ __volatile__(\"cp.async.commit_group;\");\n\n";
  } else if (op->op.same_as(builtin::ptx_wait_group())) {
    int n = Downcast<IntImm>(op->args[0])->value;
    this->stream << "__asm__ __volatile__(\"cp.async.wait_group " << n
                 << ";\");\n\n";
  } else if (op->op.same_as(builtin::ptx_init_barrier_thread_count())) {
    need_cast_smem_ptr_to_int_ = true;
    int barrier_id = Downcast<IntImm>(op->args[0])->value;
    ICHECK(barrier_id < barrier_count_);
    std::string barrier =
        barrier_name_ + "[" + std::to_string(barrier_id) + "]";
    std::string thread_count = this->PrintExpr(op->args[1]);
    this->stream << PrintInitBarrierThreadCountAsm(barrier, thread_count);
  } else if (op->op.same_as(builtin::ptx_arrive_barrier())) {
    need_cast_smem_ptr_to_int_ = true;
    int barrier_id = Downcast<IntImm>(op->args[0])->value;
    ICHECK(barrier_id < barrier_count_);
    std::string barrier =
        barrier_name_ + "[" + std::to_string(barrier_id) + "]";
    this->stream << PrintArriveBarrierAsm(barrier);
  } else if (op->op.same_as(builtin::ptx_arrive_barrier_expect_tx())) {
    need_cast_smem_ptr_to_int_ = true;
    int barrier_id = Downcast<IntImm>(op->args[0])->value;
    ICHECK(barrier_id < barrier_count_);
    std::string barrier =
        barrier_name_ + "[" + std::to_string(barrier_id) + "]";
    std::string byte_count = this->PrintExpr(op->args[1]);
    this->stream << PrintArriveBarrierExpectTxAsm(barrier, byte_count);
  } else if (op->op.same_as(builtin::ptx_wait_barrier())) {
    need_cast_smem_ptr_to_int_ = true;
    int barrier_id = Downcast<IntImm>(op->args[0])->value;
    ICHECK(barrier_id < barrier_count_);
    std::string barrier =
        barrier_name_ + "[" + std::to_string(barrier_id) + "]";
    this->stream << PrintWaitBarrierAsm(barrier);
  } else if (op->op.same_as(builtin::ptx_ldg32())) {
    /*
    asm volatile (
        "{.reg .pred p;\n"
        " setp.ne.b32 p, %2, 0;\n"
        // " @p ld.global.nc.f32 %0, [%1];}\n"t
        " @p ld.global.nc.L2::128B.f32 %0, [%1];}\n"
        : "=f"(reg)
        : "l"(addr), "r"((int)guard)
    );
    */

    // get local
    std::string reg = this->PrintExpr(op->args[0]);
    // get guard
    std::string guard = this->PrintExpr(op->args[1]);
    const BufferLoadNode *addr_buffer = op->args[2].as<BufferLoadNode>();
    std::string global_addr = this->PrintExpr(addr_buffer->indices[0]);
    std::string global_buffer = this->PrintExpr(addr_buffer->buffer->data);
    std::string local_addr = this->PrintExpr(op->args[3]);
    this->stream << "asm volatile (\n";
    this->stream << "\"{.reg .pred p;\\n\"\n";
    this->stream << "\" setp.ne.b32 p, %2, 0;\\n\"\n";
    this->stream << "\" @!p mov.b32 %0, 0;\\n\"\n";
    this->stream << "\" @p ld.global.nc.f32 %0, [%1];}\\n\"\n";
    // stream << "\" @p ld.global.nc.L2::128B.f32 %0, [%1];}\\n\"\n" ;
    stream << ": \"=f\"(" << reg << "[" << local_addr << "]"
           << ")\n";
    stream << ": \"l\"((void*)(" << global_buffer << "+" << global_addr
           << ")), \"r\"((int)" << guard << ")\n";
    stream << ");\n";
  } else if (op->op.same_as(tl::__ldg())) {
    // Explicit read-only cached load. Preferred form: __ldg(BufferLoad(...)).
    // Fallback form: __ldg(buffer, index)
    const BufferLoadNode *bl = nullptr;
    if (!op->args.empty()) {
      bl = op->args[0].as<BufferLoadNode>();
    }
    if (bl == nullptr) {
      LOG(FATAL) << "T.__ldg expects a BufferLoad as the first argument.";
    }
    const BufferNode *buffer = bl->buffer.get();
    ICHECK_EQ(bl->indices.size(), 1)
        << "T.__ldg currently supports flattened 1D buffer accesses.";
    PrimExpr base = bl->indices[0];
    // Emit __ldg(&buffer_ref)
    auto buffer_ref = this->GetBufferRef(op->dtype, buffer, base);
    os << "__ldg(&(" << buffer_ref << "))";
  } else if (op->op.same_as(tl::__ffs())) {
    ICHECK_EQ(op->args.size(), 1U) << "T.__ffs expects one argument.";
    DataType arg_dtype = op->args[0].dtype();
    ICHECK(arg_dtype.is_int() || arg_dtype.is_uint())
        << "T.__ffs expects an integer argument, but got " << arg_dtype;
    ICHECK(arg_dtype.bits() == 32 || arg_dtype.bits() == 64)
        << "T.__ffs expects a 32-bit or 64-bit integer argument, but got "
        << arg_dtype;
    os << (arg_dtype.bits() == 64 ? "__ffsll(" : "__ffs(")
       << PrintExpr(op->args[0]) << ")";
  } else if (op->op.same_as(tl::__fns())) {
    ICHECK_EQ(op->args.size(), 3U)
        << "T.__fns expects three arguments: mask, base, offset.";
    DataType mask_dtype = op->args[0].dtype();
    ICHECK(mask_dtype.is_int() || mask_dtype.is_uint())
        << "T.__fns expects an integer mask argument, but got " << mask_dtype;
    ICHECK(mask_dtype.bits() == 32)
        << "T.__fns expects a 32-bit integer mask argument, but got "
        << mask_dtype;
    os << "__fns(" << PrintExpr(op->args[0]) << ", " << PrintExpr(op->args[1])
       << ", " << PrintExpr(op->args[2]) << ")";
  } else if (op->op.same_as(tl::ldg32())) {
    need_copy_h_ = true;
    // Explicit 32-bit global memory load: load_global_32(ptr) or
    // load_global_32_conditional(ptr, pred)
    ICHECK(!op->args.empty()) << "T.ldg32 expects a pointer argument.";
    if (op->args.size() > 1) {
      os << "tl::load_global_32_conditional(";
      this->PrintExpr(op->args[0], os);
      os << ", ";
      this->PrintExpr(op->args[1], os);
    } else {
      os << "tl::load_global_32(";
      this->PrintExpr(op->args[0], os);
    }
    os << ")";
  } else if (op->op.same_as(tl::ldg64())) {
    need_copy_h_ = true;
    // Explicit 64-bit global memory load: load_global_64(ptr) or
    // load_global_64_conditional(ptr, pred)
    ICHECK(!op->args.empty()) << "T.ldg64 expects a pointer argument.";
    if (op->args.size() > 1) {
      os << "tl::load_global_64_conditional(";
      this->PrintExpr(op->args[0], os);
      os << ", ";
      this->PrintExpr(op->args[1], os);
    } else {
      os << "tl::load_global_64(";
      this->PrintExpr(op->args[0], os);
    }
    os << ")";
  } else if (op->op.same_as(tl::ldg128())) {
    need_copy_h_ = true;
    // Explicit 128-bit global memory load: load_global_128(ptr) or
    // load_global_128_conditional(ptr, pred)
    ICHECK(!op->args.empty()) << "T.ldg128 expects a pointer argument.";
    if (op->args.size() > 1) {
      os << "tl::load_global_128_conditional(";
      this->PrintExpr(op->args[0], os);
      os << ", ";
      this->PrintExpr(op->args[1], os);
    } else {
      os << "tl::load_global_128(";
      this->PrintExpr(op->args[0], os);
    }
    os << ")";
  } else if (op->op.same_as(tl::lds32())) {
    need_copy_h_ = true;
    ICHECK_EQ(op->args.size(), 1U) << "T.lds32 expects a pointer argument.";
    os << "tl::load_shared_32(";
    this->PrintExpr(op->args[0], os);
    os << ")";
  } else if (op->op.same_as(tl::lds64())) {
    need_copy_h_ = true;
    ICHECK_EQ(op->args.size(), 1U) << "T.lds64 expects a pointer argument.";
    os << "tl::load_shared_64(";
    this->PrintExpr(op->args[0], os);
    os << ")";
  } else if (op->op.same_as(tl::lds128())) {
    need_copy_h_ = true;
    ICHECK_EQ(op->args.size(), 1U) << "T.lds128 expects a pointer argument.";
    os << "tl::load_shared_128(";
    this->PrintExpr(op->args[0], os);
    os << ")";
  } else if (op->op.same_as(tl::ldg256())) {
    need_copy_sm100_h_ = true;
    // Explicit 256-bit global memory load: load_global_256(ptr) or
    // load_global_256_conditional(ptr, pred). The builtin's result dtype is
    // uint32x8 (ulonglong4), while the pointer argument carries the buffer's
    // element type, so route through the exact ulonglong4 overload instead of
    // letting the generic template deduce (and return) the element type.
    ICHECK(!op->args.empty()) << "T.ldg256 expects a pointer argument.";
    if (op->args.size() > 1) {
      os << "tl::load_global_256_conditional((const ulonglong4*)(";
      this->PrintExpr(op->args[0], os);
      os << "), ";
      this->PrintExpr(op->args[1], os);
    } else {
      os << "tl::load_global_256((const ulonglong4*)(";
      this->PrintExpr(op->args[0], os);
      os << ")";
    }
    os << ")";
  } else if (op->op.same_as(tl::stg32())) {
    need_copy_h_ = true;
    // Explicit 32-bit global memory store: store_global_32(ptr, value) or
    // store_global_32_conditional(ptr, value, pred)
    ICHECK(op->args.size() >= 2)
        << "T.stg32 expects pointer and value arguments.";
    if (op->args.size() > 2) {
      os << "tl::store_global_32_conditional(";
      this->PrintExpr(op->args[0], os);
      os << ", ";
      this->PrintExpr(op->args[1], os);
      os << ", ";
      this->PrintExpr(op->args[2], os);
    } else {
      os << "tl::store_global_32(";
      this->PrintExpr(op->args[0], os);
      os << ", ";
      this->PrintExpr(op->args[1], os);
    }
    os << ")";
  } else if (op->op.same_as(tl::stg64())) {
    need_copy_h_ = true;
    // Explicit 64-bit global memory store: store_global_64(ptr, value) or
    // store_global_64_conditional(ptr, value, pred)
    ICHECK(op->args.size() >= 2)
        << "T.stg64 expects pointer and value arguments.";
    if (op->args.size() > 2) {
      os << "tl::store_global_64_conditional(";
      this->PrintExpr(op->args[0], os);
      os << ", ";
      this->PrintExpr(op->args[1], os);
      os << ", ";
      this->PrintExpr(op->args[2], os);
    } else {
      os << "tl::store_global_64(";
      this->PrintExpr(op->args[0], os);
      os << ", ";
      this->PrintExpr(op->args[1], os);
    }
    os << ")";
  } else if (op->op.same_as(tl::stg128())) {
    need_copy_h_ = true;
    // Explicit 128-bit global memory store: store_global_128(ptr, value) or
    // store_global_128_conditional(ptr, value, pred)
    ICHECK(op->args.size() >= 2)
        << "T.stg128 expects pointer and value arguments.";
    if (op->args.size() > 2) {
      os << "tl::store_global_128_conditional(";
      this->PrintExpr(op->args[0], os);
      os << ", ";
      this->PrintExpr(op->args[1], os);
      os << ", ";
      this->PrintExpr(op->args[2], os);
    } else {
      os << "tl::store_global_128(";
      this->PrintExpr(op->args[0], os);
      os << ", ";
      this->PrintExpr(op->args[1], os);
    }
    os << ")";
  } else if (op->op.same_as(tl::sts32())) {
    need_copy_h_ = true;
    ICHECK_EQ(op->args.size(), 2U)
        << "T.sts32 expects pointer and value arguments.";
    os << "tl::store_shared_32(";
    this->PrintExpr(op->args[0], os);
    os << ", ";
    this->PrintExpr(op->args[1], os);
    os << ")";
  } else if (op->op.same_as(tl::sts64())) {
    need_copy_h_ = true;
    ICHECK_EQ(op->args.size(), 2U)
        << "T.sts64 expects pointer and value arguments.";
    os << "tl::store_shared_64(";
    this->PrintExpr(op->args[0], os);
    os << ", ";
    this->PrintExpr(op->args[1], os);
    os << ")";
  } else if (op->op.same_as(tl::sts128())) {
    need_copy_h_ = true;
    ICHECK_EQ(op->args.size(), 2U)
        << "T.sts128 expects pointer and value arguments.";
    os << "tl::store_shared_128(";
    this->PrintExpr(op->args[0], os);
    os << ", ";
    this->PrintExpr(op->args[1], os);
    os << ")";
  } else if (op->op.same_as(tl::stg256())) {
    need_copy_sm100_h_ = true;
    // Explicit 256-bit global memory store: store_global_256(ptr, value) or
    // store_global_256_conditional(ptr, value, pred)
    ICHECK(op->args.size() >= 2)
        << "T.stg256 expects pointer and value arguments.";
    if (op->args.size() > 2) {
      os << "tl::store_global_256_conditional(";
      this->PrintExpr(op->args[0], os);
      os << ", ";
      this->PrintExpr(op->args[1], os);
      os << ", ";
      this->PrintExpr(op->args[2], os);
    } else {
      os << "tl::store_global_256(";
      this->PrintExpr(op->args[0], os);
      os << ", ";
      this->PrintExpr(op->args[1], os);
    }
    os << ")";
  } else if (op->op.same_as(builtin::reinterpret())) {
    DataType tgt_dtype = op->dtype;
    DataType src_dtype = op->args[0]->dtype;
    PrimExpr value = op->args[0];

    // Handle packed float4_e2m1fn reinterpret. The unpacked SMEM dtype is not a
    // general register conversion dtype.
    if (!src_dtype.is_float4_e2m1fn() && !tgt_dtype.is_float4_e2m1fn()) {
      ICHECK_EQ(tgt_dtype.lanes() * tgt_dtype.bits(),
                src_dtype.lanes() * src_dtype.bits())
          << "reinterpret expects source and target to have the same number of "
             "bits";

      std::string src_val = PrintExpr(value);
      std::string rhs = SSAGetID(src_val, src_dtype);

      // If SSAGetID returns the expression itself (happens when MarkConst was
      // called for constants like -CUDART_INF_F), we need to create a temp
      // variable because we cannot take the address of an rvalue.
      if (rhs == src_val) {
        rhs = name_supply_->FreshName("_reinterpret_tmp");
        PrintIndent();
        PrintType(src_dtype, stream);
        stream << " " << rhs << " = " << src_val << ";\n";
      }

      os << "(*(";
      this->PrintType(tgt_dtype, os);
      os << " *)(&(" << rhs << ")))";
      return;
    }
    if (src_dtype == tgt_dtype || tgt_dtype.lanes() * tgt_dtype.bits() ==
                                      src_dtype.lanes() * src_dtype.bits()) {
      return CodeGenC::VisitExpr_(op, os);
    }
    ICHECK_EQ(tgt_dtype.lanes(), src_dtype.lanes())
        << "E2M1 float4 reinterpret expects source and target to have the same "
           "number of lanes. "
        << "Source dtype: " << src_dtype << ", Target dtype: " << tgt_dtype;
    ICHECK_EQ(tgt_dtype.bytes(), src_dtype.bytes())
        << "E2M1 float4 reinterpret expects source and target to have the same "
           "number of bytes. "
        << "Source dtype: " << src_dtype << ", Target dtype: " << tgt_dtype;

    int lanes = tgt_dtype.lanes();

    int ssa_scope = BeginScope();
    if (lanes == 1) {
      // The case of lane=1 is same as the normal reinterpret,
      // except that we allow the src and dst dtype to have different number of
      // bits.
      std::string src_val = PrintExpr(value);
      std::string rhs = SSAGetID(src_val, src_dtype);
      // If SSAGetID returns the expression itself (constant), create temp var
      if (rhs == src_val) {
        rhs = name_supply_->FreshName("_reinterpret_tmp");
        PrintIndent();
        PrintType(src_dtype, stream);
        stream << " " << rhs << " = " << src_val << ";\n";
      }
      os << "(*(";
      this->PrintType(tgt_dtype, os);
      os << " *)(&(" << rhs << ")))";
    } else if (lanes == 2) {
      if (tgt_dtype.is_float4_e2m1fn()) {
        // We view the source as an uint16, and then extract bits of two fp4
        // numbers, and finally reinterpret the result as fp4x2.
        value = tirx::Call(DataType::UInt(16), tirx::builtin::reinterpret(),
                           {value});
        tirx::Var temp_var("temp_var", DataType::UInt(16));
        value =
            tirx::Let(temp_var, value,
                      tirx::Cast(DataType::UInt(8),
                                 (temp_var & IntImm(DataType::UInt(16), 0xF)) |
                                     ((temp_var >> 4) &
                                      IntImm(DataType::UInt(16), 0xF0))));
      } else {
        value = tirx::Cast(DataType::UInt(16),
                           tirx::Call(DataType::UInt(8),
                                      tirx::builtin::reinterpret(), {value}));
        tirx::Var temp_var("temp_var", DataType::UInt(16));
        value =
            tirx::Let(temp_var, value,
                      (temp_var & IntImm(DataType::UInt(16), 0xF)) |
                          ((temp_var & IntImm(DataType::UInt(16), 0xF0)) << 4));
      }
      os << PrintExpr(
          tirx::Call(tgt_dtype, tirx::builtin::reinterpret(), {value}));
    } else if (lanes == 4) {
      if (tgt_dtype.is_float4_e2m1fn()) {
        // We view the source as an uint32, and then extract bits of four fp4
        // numbers, and finally reinterpret the result as fp4x4.
        value = tirx::Call(DataType::UInt(32), tirx::builtin::reinterpret(),
                           {value});
        tirx::Var temp_var("temp_var", DataType::UInt(32));
        value = tirx::Let(
            temp_var, value,
            tirx::Cast(
                DataType::UInt(16),
                (temp_var & IntImm(DataType::UInt(32), 0xF)) |
                    ((temp_var >> 4) & IntImm(DataType::UInt(32), 0xF0)) |
                    ((temp_var >> 8) & IntImm(DataType::UInt(32), 0xF00)) |
                    ((temp_var >> 12) & IntImm(DataType::UInt(32), 0xF000))));
      } else {
        value = tirx::Cast(DataType::UInt(32),
                           tirx::Call(DataType::UInt(16),
                                      tirx::builtin::reinterpret(), {value}));
        tirx::Var temp_var("temp_var", DataType::UInt(32));
        value = tirx::Let(
            temp_var, value,
            (temp_var & IntImm(DataType::UInt(32), 0xF)) |
                ((temp_var & IntImm(DataType::UInt(32), 0xF0)) << 4) |
                ((temp_var & IntImm(DataType::UInt(32), 0xF00)) << 8) |
                ((temp_var & IntImm(DataType::UInt(32), 0xF000)) << 12));
      }
      os << PrintExpr(
          tirx::Call(tgt_dtype, tirx::builtin::reinterpret(), {value}));
    } else {
      LOG(FATAL) << "Invalid number of lanes for float4_e2m1fn reinterpret: "
                 << lanes;
    }
    EndScope(ssa_scope);
  } else if (op->op.same_as(builtin::thread_return())) {
    os << "return";
  } else if (op->op.same_as(tl::any_sync())) {
    ICHECK_EQ(op->args.size(), 2U) << "tl.any_sync expects <mask, predicate>.";
    os << "__any_sync(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]) << ")";
  } else if (op->op.same_as(tl::all_sync())) {
    ICHECK_EQ(op->args.size(), 2U) << "tl.all_sync expects <mask, predicate>.";
    os << "__all_sync(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]) << ")";
  } else if (op->op.same_as(tl::ballot_sync())) {
    ICHECK_EQ(op->args.size(), 2U)
        << "tl.ballot_sync expects <mask, predicate>.";
    // __ballot_sync returns unsigned int (32 bits); zero-extend to uint64.
    os << "((unsigned long long)__ballot_sync(" << PrintExpr(op->args[0])
       << ", " << PrintExpr(op->args[1]) << "))";
  } else if (op->op.same_as(tl::ballot())) {
    ICHECK_EQ(op->args.size(), 1U) << "tl.ballot expects <predicate>.";
    os << "((unsigned long long)__ballot_sync(0xFFFFFFFFu, "
       << PrintExpr(op->args[0]) << "))";
  } else if (op->op.same_as(tl::activemask())) {
    ICHECK(op->args.empty()) << "tl.activemask takes no arguments.";
    os << "((unsigned long long)__activemask())";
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
  } else if (op->op.same_as(tl::shfl_sync())) {
    ICHECK_EQ(op->args.size(), 4U)
        << "tl.shfl_sync expects <mask, value, src_lane, width>.";
    os << "__shfl_sync(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]) << ", " << PrintExpr(op->args[2]) << ", "
       << PrintExpr(op->args[3]) << ")";
  } else if (op->op.same_as(tl::shfl_xor_sync())) {
    ICHECK_EQ(op->args.size(), 4U)
        << "tl.shfl_xor_sync expects <mask, value, lane_mask, width>.";
    os << "__shfl_xor_sync(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]) << ", " << PrintExpr(op->args[2]) << ", "
       << PrintExpr(op->args[3]) << ")";
  } else if (op->op.same_as(tl::shfl_down_sync())) {
    ICHECK_EQ(op->args.size(), 4U)
        << "tl.shfl_down_sync expects <mask, value, delta, width>.";
    os << "__shfl_down_sync(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]) << ", " << PrintExpr(op->args[2]) << ", "
       << PrintExpr(op->args[3]) << ")";
  } else if (op->op.same_as(tl::shfl_up_sync())) {
    ICHECK_EQ(op->args.size(), 4U)
        << "tl.shfl_up_sync expects <mask, value, delta, width>.";
    os << "__shfl_up_sync(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]) << ", " << PrintExpr(op->args[2]) << ", "
       << PrintExpr(op->args[3]) << ")";
  } else if (op->op.same_as(tl::match_any_sync())) {
    ICHECK_EQ(op->args.size(), 2U)
        << "tl.match_any_sync expects <mask, value>.";
    os << "__match_any_sync(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]) << ")";
  } else if (op->op.same_as(tl::match_all_sync())) {
    ICHECK_EQ(op->args.size(), 2U)
        << "tl.match_all_sync expects <mask, value>.";
    // __match_all_sync writes a `pred` flag through its third argument. We
    // hide the out-parameter behind an immediately-invoked lambda and
    // discard pred (the returned mask already encodes whether all lanes
    // agreed: a non-zero result implies pred == 1).
    os << "([&]() -> unsigned { int _tl_pred = 0; return __match_all_sync("
       << PrintExpr(op->args[0]) << ", " << PrintExpr(op->args[1])
       << ", &_tl_pred); }())";
  } else if (op->op.same_as(tl::get_lane_idx())) {
    need_intrin_h_ = true;
    ICHECK_LE(op->args.size(), 1)
        << "tl.get_lane_idx expects at most one argument <warp_size>.";
    os << "tl::get_lane_idx(";
    if (!op->args.empty()) {
      os << PrintExpr(op->args[0]);
    }
    os << ")";
  } else if (op->op.same_as(tl::get_warp_idx_sync())) {
    need_intrin_h_ = true;
    ICHECK_LE(op->args.size(), 1)
        << "tl.get_warp_idx_sync expects at most one argument <warp_size>.";
    os << "tl::get_warp_idx_sync(";
    if (!op->args.empty()) {
      os << PrintExpr(op->args[0]);
    }
    os << ")";
  } else if (op->op.same_as(tl::get_warp_idx())) {
    need_intrin_h_ = true;
    ICHECK_LE(op->args.size(), 1)
        << "tl.get_warp_idx expects at most one argument <warp_size>.";
    os << "tl::get_warp_idx(";
    if (!op->args.empty()) {
      os << PrintExpr(op->args[0]);
    }
    os << ")";
  } else if (op->op.same_as(tl::get_warp_group_idx())) {
    need_intrin_h_ = true;
    ICHECK_LE(op->args.size(), 2)
        << "tl.get_warp_group_idx expects <warp_size, warps_per_group>.";
    os << "tl::get_warp_group_idx(";
    for (size_t i = 0; i < op->args.size(); ++i) {
      if (i != 0) {
        os << ", ";
      }
      os << PrintExpr(op->args[i]);
    }
    os << ")";
  } else if (op->op.same_as(tl::tl_shuffle_elect())) {
    need_intrin_h_ = true;
    os << "tl::tl_shuffle_elect<" << PrintExpr(op->args[0]) << ">()";
  } else if (op->op.same_as(tl::initialize_wgmma_descriptor())) {
    ICHECK(op->args.size() == 5)
        << "tl_initialize_wgmma_descriptor expects 5 arguments but got "
        << op->args.size();
    auto descriptor = op->args[0];
    auto start_address = op->args[1];
    auto layout_type = op->args[2];
    auto leading_byte_offset = op->args[3];
    auto stride_byte_offset = op->args[4];
    os << "tl::initialize_wgmma_descriptor<" << PrintExpr(layout_type) << ", "
       << PrintExpr(leading_byte_offset) << ", "
       << PrintExpr(stride_byte_offset) << ">(" << PrintExpr(descriptor) << ", "
       << PrintExpr(start_address) << ")";
  } else if (op->op.same_as(tl::initialize_tcgen05_descriptor())) {
    ICHECK(op->args.size() == 7)
        << "tl_initialize_tcgen05_descriptor expects 7 arguments but got "
        << op->args.size();
    auto descriptor = op->args[0];
    auto start_address = op->args[1];
    auto leading_byte_offset = op->args[2];
    auto stride_byte_offset = op->args[3];
    auto base_offset = op->args[4];
    auto leading_abs = op->args[5];
    auto swizzle_mode = op->args[6];
    os << "tl::initialize_tcgen05_descriptor(" << PrintExpr(descriptor) << ", "
       << PrintExpr(start_address) << ", " << PrintExpr(leading_byte_offset)
       << ", " << PrintExpr(stride_byte_offset) << ", "
       << PrintExpr(base_offset) << ", " << PrintExpr(leading_abs) << ", "
       << PrintExpr(swizzle_mode) << ")";
  } else if (op->op.same_as(tl::increase_descriptor_offset())) {
    ICHECK(op->args.size() == 2)
        << "tl_increase_descriptor_offset expects 2 arguments but got "
        << op->args.size();
    auto descriptor = op->args[0];
    auto offset = op->args[1];
    os << "tl::increase_descriptor_offset<int>(" << PrintExpr(descriptor)
       << ", " << PrintExpr(offset) << ")";
  } else if (HandleLateIntrinsicCall(op, os)) {
    // Handled by a helper to keep MSVC's parser away from the giant tail chain.
  } else {
    CodeGenC::VisitExpr_(op, os);
  }
}

bool CodeGenTileLangCUDA::TryEmitFastMathCall_(const Call &call,
                                               std::ostream &os) {
  struct FastMathIntrinsic {
    Op op;
    const char *name;
    bool needs_math_header;
  };
  static const FastMathIntrinsic kIntrinsics[] = {
      {tl::__exp(), "exp", true},      {tl::__exp10(), "exp10", false},
      {tl::__log(), "log", true},      {tl::__log2(), "log2", false},
      {tl::__log10(), "log10", false}, {tl::__tan(), "tan", false},
      {tl::__cos(), "cos", true},      {tl::__sin(), "sin", true}};
  for (const auto &intrinsic : kIntrinsics) {
    if (call->op.same_as(intrinsic.op)) {
      CUDAFastMath math_func;
      std::string func_name = math_func(call->dtype, intrinsic.name);
      need_math_h_ = need_math_h_ || intrinsic.needs_math_header;
      os << func_name << "(" << PrintExpr(call->args[0]) << ")";
      return true;
    }
  }
  return false;
}

bool CodeGenTileLangCUDA::TryEmitIEEEMathCall_(const Call &call,
                                               std::ostream &os) {
  if (call->op.same_as(tl::ieee_frsqrt())) {
    CUDAIEEEMath math_func;
    std::string func_name = math_func(call->dtype, "frsqrt", "rn");
    os << func_name << "(" << PrintExpr(call->args[0]) << ")";
    return true;
  }

  struct IEEEMathIntrinsic {
    Op op;
    const char *name;
    int operand_count;
  };
  static const IEEEMathIntrinsic kIntrinsics[] = {
      {tl::ieee_add(), "fadd", 2},  {tl::ieee_sub(), "fsub", 2},
      {tl::ieee_mul(), "fmul", 2},  {tl::ieee_fmaf(), "fmaf", 3},
      {tl::ieee_frcp(), "frcp", 1}, {tl::ieee_fsqrt(), "fsqrt", 1},
      {tl::ieee_fdiv(), "fdiv", 2}};
  for (const auto &intrinsic : kIntrinsics) {
    if (call->op.same_as(intrinsic.op)) {
      CUDAIEEEMath math_func;
      std::string rounding_mode =
          Downcast<StringImm>(call->args[intrinsic.operand_count])->value;
      std::string func_name =
          math_func(call->dtype, intrinsic.name, rounding_mode);
      os << func_name << "(";
      for (int index = 0; index < intrinsic.operand_count; ++index) {
        if (index != 0) {
          os << ", ";
        }
        os << PrintExpr(call->args[index]);
      }
      os << ")";
      return true;
    }
  }
  return false;
}

bool CodeGenTileLangCUDA::TryEmitPackedMathCall_(const Call &call,
                                                 std::ostream &os) {
  const char *packed_name = GetPackedMathIntrinsicName(call);
  if (packed_name == nullptr) {
    return false;
  }

  // Packed x2 element-wise math intrinsics.
  //
  // For float32x2 the CUDA type is float2 and C++ overload resolution
  // works directly.  For bfloat16x2 / float16x2 the CUDA type is uint1
  // (both map to the same 32-bit struct), so we must cast arguments to
  // the correct native type (__nv_bfloat162 or __half2) and cast the
  // result back to uint1 to avoid the ambiguous uint1 bridge overload.
  std::string op_name = packed_name;
  std::vector<PrimExpr> packed_args(call->args.begin(), call->args.end());
  if (call->op.same_as(tl::add2()) && call->args.size() == 2) {
    // Keep explicit packed helper trees on the same fused path for the
    // same reason as PrintVecBinaryOp: NVCC will not reliably rewrite
    // tl::mul2(...) + tl::add2(...) back into packed fma2 on its own.
    auto try_fuse_mul_add = [&](const PrimExpr &mul_expr,
                                const PrimExpr &addend) -> bool {
      const CallNode *mul_call = mul_expr.as<CallNode>();
      if (mul_call == nullptr || !mul_call->op.same_as(tl::mul2()) ||
          mul_call->args.size() != 2 || mul_call->dtype != call->dtype ||
          addend.dtype() != call->dtype) {
        return false;
      }
      op_name = "fma2";
      packed_args = {mul_call->args[0], mul_call->args[1], addend};
      return true;
    };
    if (!try_fuse_mul_add(call->args[0], call->args[1])) {
      try_fuse_mul_add(call->args[1], call->args[0]);
    }
  }

  DataType dtype = call->dtype;
  bool need_cast = dtype.is_bfloat16() || dtype.is_float16();
  std::string native_type;
  if (dtype.is_bfloat16()) {
    native_type = "__nv_bfloat162";
  } else if (dtype.is_float16()) {
    native_type = "__half2";
  }

  // Helper lambda to print a casted argument expression.
  auto print_arg = [&](const PrimExpr &arg) -> std::string {
    std::string arg_str = PrintExpr(arg);
    if (need_cast) {
      return "tl::from_uint1<" + native_type + ">(" + arg_str + ")";
    }
    return arg_str;
  };

  if (need_cast) {
    os << "tl::to_uint1(tl::" << op_name << "(";
  } else {
    os << "tl::" << op_name << "(";
  }

  os << print_arg(packed_args[0]);
  for (size_t index = 1; index < packed_args.size(); ++index) {
    os << ", " << print_arg(packed_args[index]);
  }
  os << ")";

  if (need_cast) {
    os << ")";
  }
  return true;
}

bool CodeGenTileLangCUDA::HandleLateIntrinsicCall(const CallNode *op,
                                                  std::ostream &os) {
  Call call = GetRef<Call>(op);
  if (TryEmitFastMathCall_(call, os) || TryEmitIEEEMathCall_(call, os) ||
      TryEmitPackedMathCall_(call, os)) {
    return true;
  }
  if (op->op.same_as(tl::clamp_symmetric())) {
    ICHECK_EQ(op->args.size(), 2);
    DataType dtype = op->dtype;
    ICHECK(dtype.element_of() == DataType::Float(32) || dtype.is_float16() ||
           dtype.is_bfloat16())
        << "tl.clamp_symmetric requires float16, bfloat16, or float32 operands";
    Target target = Target::Current(/*allow_not_defined=*/true);
    ICHECK(target.defined() && tl::TargetHasSMVersionGE(target, 86))
        << "tl.clamp_symmetric requires CUDA SM86 or newer";
    need_math_h_ = true;
    std::vector<PrimExpr> args(op->args.begin(), op->args.end());
    for (PrimExpr &arg : args) {
      ICHECK_EQ(arg.dtype(), dtype);
      if (!dtype.is_scalar() && SideEffect(arg) > CallEffectKind::kPure) {
        Var value("clamp_symmetric_arg", dtype);
        arg = Let(value, arg, value);
      }
    }
    if (dtype.is_scalar()) {
      os << "tl::clamp_symmetric(" << PrintExpr(args[0]) << ", "
         << PrintExpr(args[1]) << ")";
    } else if ((dtype.is_float16() || dtype.is_bfloat16()) &&
               CanEmitPackedX2Math(dtype)) {
      EmitPackedX2Call("clamp_symmetric2", dtype, args, os);
    } else {
      EmitPerLaneScalarCall("tl::clamp_symmetric", dtype, args, os);
    }
    return true;
  }
  if (op->op.same_as(tl::fma()) || op->op.same_as(tl::fmul())) {
    // Round-to-nearest multiply / fused multiply-add with a guaranteed
    // instruction boundary (never re-contracted or split by NVCC). Scalar
    // forms reuse the IEEE intrinsic names with the fixed "rn" mode; even
    // vector widths lower to packed x2 helpers where the target supports
    // them (see CanEmitPackedX2Math) and fall back to per-lane scalar
    // calls elsewhere.
    bool is_fma = op->op.same_as(tl::fma());
    std::vector<PrimExpr> args(op->args.begin(), op->args.end());
    DataType t = op->dtype;
    if (!t.is_scalar() && CanEmitPackedX2Math(t)) {
      EmitPackedX2Call(is_fma ? "fma2" : "mul2", t, args, os);
      return true;
    }
    CUDAIEEEMath math_func;
    std::string func_name =
        math_func(t.element_of(), is_fma ? "fmaf" : "fmul", "rn");
    if (t.is_scalar()) {
      os << func_name << "(" << PrintExpr(op->args[0]) << ", "
         << PrintExpr(op->args[1]);
      if (is_fma) {
        os << ", " << PrintExpr(op->args[2]);
      }
      os << ")";
    } else {
      EmitPerLaneScalarCall(func_name, t, args, os);
    }
    return true;
  } else if (op->op.same_as(tl::fast_rcp())) {
    need_math_h_ = true;
    ICHECK(op->dtype.is_float() && op->dtype.bits() == 32 &&
           op->dtype.lanes() == 1)
        << "tl.fast_rcp currently supports scalar float32 only";
    os << "tl::fast_rcp(" << PrintExpr(op->args[0]) << ")";
    return true;
  } else if (op->op.same_as(tl::rng_init())) {
    this->need_curand_kernel_h_ = true;
    auto it = rng_state_name_map_.find(op);
    ICHECK(it != rng_state_name_map_.end())
        << "tl.rng_init call was not registered by the AddFunction pre-scan";
    this->curand_random_generator_state = it->second;
    this->curand_random_generator_state_type =
        op->args[3].as<StringImmNode>()->value;
    this->PrintIndent();
    this->stream << "curand_init(" << PrintExpr(op->args[0]) << ", "
                 << PrintExpr(op->args[1]) << ", " << PrintExpr(op->args[2])
                 << ", &" << this->curand_random_generator_state << ");\n";
    // The state var is declared at function scope (see AddFunction) so it
    // stays visible to rng_rand / rng_rand_float even when passes split the
    // enclosing block across __syncthreads() barriers.
    return true;
  } else if (op->op.same_as(tl::rng_rand())) {
    this->need_curand_kernel_h_ = true;
    os << "curand(&" << this->curand_random_generator_state << ")";
    return true;
  } else if (op->op.same_as(tl::rng_rand_float())) {
    this->need_curand_kernel_h_ = true;
    os << "curand_" << op->args[0].as<StringImmNode>()->value;
    if (op->dtype.bits() == 64) {
      os << "_double";
    }
    os << "(&" << this->curand_random_generator_state << ")";
    return true;
  } else if (op->op.same_as(tl::warp_reduce_sum())) {
    os << "tl::warp_reduce_sum(" << PrintExpr(op->args[0]) << ")";
    return true;
  } else if (op->op.same_as(tl::warp_reduce_max())) {
    os << "tl::warp_reduce_max(" << PrintExpr(op->args[0]) << ")";
    return true;
  } else if (op->op.same_as(tl::warp_reduce_min())) {
    os << "tl::warp_reduce_min(" << PrintExpr(op->args[0]) << ")";
    return true;
  } else if (op->op.same_as(tl::warp_reduce_bitand())) {
    os << "tl::warp_reduce_bitand(" << PrintExpr(op->args[0]) << ")";
    return true;
  } else if (op->op.same_as(tl::warp_reduce_bitor())) {
    os << "tl::warp_reduce_bitor(" << PrintExpr(op->args[0]) << ")";
    return true;
  } else if (op->op.same_as(tl::atomic_add_elem_op())) {
    need_atomic_h_ = true;
    // atomic_add_elem_op(dst_ptr, src_value[, memory_order])
    std::string dst_ptr = PrintExpr(op->args[0]);
    std::string src_value = PrintExpr(op->args[1]);
    this->PrintIndent();
    this->stream << "AtomicAdd(" << dst_ptr << ", " << src_value;
    if (op->args.size() > 2) {
      this->stream << ", " << PrintExpr(op->args[2]);
    }
    this->stream << ");\n";
    return true;
  } else if (op->op.same_as(tl::atomic_add_ret_elem_op())) {
    need_atomic_h_ = true;
    // atomic_add_ret_elem_op(dst_ptr, src_value[, memory_order]) -> returns
    // prev value
    os << "AtomicAddRet(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]);
    if (op->args.size() > 2) {
      os << ", " << PrintExpr(op->args[2]);
    }
    os << ")";
    return true;
  } else if (op->op.same_as(tl::atomic_addx2_elem_op())) {
    need_atomic_h_ = true;
    // atomic_addx2_elem_op(dst_ptr, src_ptr[, memory_order])
    std::string dst_ptr = PrintExpr(op->args[0]);
    std::string src_ptr = PrintExpr(op->args[1]);
    this->PrintIndent();
    this->stream << "AtomicAddx2(" << dst_ptr << ", " << src_ptr;
    if (op->args.size() > 2) {
      this->stream << ", " << PrintExpr(op->args[2]);
    }
    this->stream << ");\n";
    return true;
  } else if (op->op.same_as(tl::atomic_addx2_ret_elem_op())) {
    need_atomic_h_ = true;
    // fp16/bf16 x2 is stored as uint1 but AtomicAddx2Ret returns half2/bf162;
    // bridge with to_uint1. float32 is native float2, emitted bare.
    bool need_cast = op->dtype.is_float16() || op->dtype.is_bfloat16();
    if (need_cast) {
      os << "tl::to_uint1(";
    }
    os << "AtomicAddx2Ret(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]);
    if (op->args.size() > 2) {
      os << ", " << PrintExpr(op->args[2]);
    }
    os << ")";
    if (need_cast) {
      os << ")";
    }
    return true;
  } else if (op->op.same_as(tl::atomic_addx4_elem_op())) {
    need_atomic_h_ = true;
    // atomic_addx4_elem_op(dst_ptr, src_ptr[, memory_order])
    std::string dst_ptr = PrintExpr(op->args[0]);
    std::string src_ptr = PrintExpr(op->args[1]);
    this->PrintIndent();
    this->stream << "AtomicAddx4(" << dst_ptr << ", " << src_ptr;
    if (op->args.size() > 2) {
      this->stream << ", " << PrintExpr(op->args[2]);
    }
    this->stream << ");\n";
    return true;
  } else if (op->op.same_as(tl::atomic_addx4_ret_elem_op())) {
    need_atomic_h_ = true;
    // AtomicAddx4Ret already returns the store type (float4 / uint2), so bare.
    os << "AtomicAddx4Ret(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]);
    if (op->args.size() > 2) {
      os << ", " << PrintExpr(op->args[2]);
    }
    os << ")";
    return true;
  } else if (op->op.same_as(tl::atomic_load_elem_op())) {
    need_atomic_h_ = true;
    // atomic_load_elem_op(src_ptr, memory_order) -> returns loaded value
    os << "AtomicLoad(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]) << ")";
    return true;
  } else if (op->op.same_as(tl::atomic_store_elem_op())) {
    need_atomic_h_ = true;
    // atomic_store_elem_op(dst_ptr, value, memory_order)
    std::string dst_ptr = PrintExpr(op->args[0]);
    std::string value = PrintExpr(op->args[1]);
    std::string memory_order = PrintExpr(op->args[2]);
    this->PrintIndent();
    this->stream << "AtomicStore(" << dst_ptr << ", " << value << ", "
                 << memory_order << ");\n";
    return true;
  } else if (op->op.same_as(tl::atomic_or_elem_op())) {
    need_atomic_h_ = true;
    // atomic_or_elem_op(dst_ptr, src_value[, memory_order])
    std::string dst_ptr = PrintExpr(op->args[0]);
    std::string src_value = PrintExpr(op->args[1]);
    this->PrintIndent();
    this->stream << "AtomicOr(" << dst_ptr << ", " << src_value;
    if (op->args.size() > 2) {
      this->stream << ", " << PrintExpr(op->args[2]);
    }
    this->stream << ");\n";
    return true;
  } else if (op->op.same_as(tl::atomic_max_elem_op())) {
    need_atomic_h_ = true;
    // atomic_max_elem_op(dst_ptr, src_value[, memory_order])
    std::string dst_ptr = PrintExpr(op->args[0]);
    std::string src_value = PrintExpr(op->args[1]);
    this->PrintIndent();
    this->stream << "AtomicMax(" << dst_ptr << ", " << src_value;
    if (op->args.size() > 2) {
      this->stream << ", " << PrintExpr(op->args[2]);
    }
    this->stream << ");\n";
    return true;
  } else if (op->op.same_as(tl::atomic_max_ret_elem_op())) {
    need_atomic_h_ = true;
    // atomic_max_ret_elem_op(dst_ptr, src_value[, memory_order]) -> returns
    // prev value
    os << "AtomicMaxRet(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]);
    if (op->args.size() > 2) {
      os << ", " << PrintExpr(op->args[2]);
    }
    os << ")";
    return true;
  } else if (op->op.same_as(tl::atomic_min_elem_op())) {
    need_atomic_h_ = true;
    // atomic_min_elem_op(dst_ptr, src_value[, memory_order])
    std::string dst_ptr = PrintExpr(op->args[0]);
    std::string src_value = PrintExpr(op->args[1]);
    this->PrintIndent();
    this->stream << "AtomicMin(" << dst_ptr << ", " << src_value;
    if (op->args.size() > 2) {
      this->stream << ", " << PrintExpr(op->args[2]);
    }
    this->stream << ");\n";
    return true;
  } else if (op->op.same_as(tl::atomic_min_ret_elem_op())) {
    need_atomic_h_ = true;
    // atomic_min_ret_elem_op(dst_ptr, src_value[, memory_order]) -> returns
    // prev value
    os << "AtomicMinRet(" << PrintExpr(op->args[0]) << ", "
       << PrintExpr(op->args[1]);
    if (op->args.size() > 2) {
      os << ", " << PrintExpr(op->args[2]);
    }
    os << ")";
    return true;
  }
  return false;
}

void CodeGenTileLangCUDA::VisitStmt_(const AttrStmtNode *op) {
  if (op->attr_key == tl::attr::kLexicalAllocScope) {
    PrintIndent();
    stream << "{\n";
    int scope = BeginScope();
    PrintStmt(op->body);
    EndScope(scope);
    PrintIndent();
    stream << "}\n";
    return;
  } else if (op->attr_key == s_tir::attr::fragment_shape) {
    const VarNode *buffer = op->node.as<VarNode>();
    const StringImmNode *shape_str = op->value.as<StringImmNode>();
    fragment_shapes[buffer] = shape_str->value;
  } else if (op->attr_key == s_tir::attr::fragment_layout) {
    const VarNode *buffer = op->node.as<VarNode>();
    const StringImmNode *layout_str = op->value.as<StringImmNode>();
    fragment_layouts[buffer] = layout_str->value;
  } else if (op->attr_key == "threadblock_swizzle_pattern") {
    this->PrintIndent();
    std::string func_name;
    int panel_size = 0;
    if (const auto *call = op->value.as<CallNode>()) {
      if (call->op.same_as(tirx::builtin::tvm_tuple()) &&
          call->args.size() >= 2) {
        const auto *name_node = call->args[0].as<StringImmNode>();
        const auto *size_node = call->args[1].as<IntImmNode>();
        ICHECK(name_node && size_node) << "threadblock_swizzle_pattern expects "
                                          "tvm_tuple(device_func, panel_size)";
        func_name = name_node->value;
        panel_size = static_cast<int>(size_node->value);
      }
    }
    ICHECK(!func_name.empty() && panel_size > 0);
    // Only the row/column rasterizations exist in the CUDA device templates;
    // e.g. T.use_swizzle(order="mlx") is Metal-only and must fail here
    // instead of surfacing as a missing-symbol error from the device
    // compiler.
    ICHECK(func_name == "rasterization2DRow" ||
           func_name == "rasterization2DColumn")
        << "threadblock swizzle pattern `" << func_name
        << "` is not supported by the CUDA backend";
    if (this->cluster_dims.has_value()) {
      auto [cluster_grid_x_ext, cluster_grid_y_ext, cluster_grid_z_ext] =
          this->cluster_dims.value();
      ICHECK(cluster_grid_y_ext == 1 && cluster_grid_z_ext == 1)
          << "Only support annotate threadblock swizzle for cluster on X "
             "dimension for now!";
      ICHECK(panel_size % cluster_grid_x_ext == 0)
          << "panel_size must be divisible by clusterDim.x";
      this->stream << "const dim3 blockIdx = tl::" << func_name
                   << "WithCluster<" << panel_size / cluster_grid_x_ext << ", "
                   << cluster_grid_x_ext << ">();\n";
    } else {
      this->stream << "const dim3 blockIdx = tl::" << func_name << "<"
                   << panel_size << ">();\n";
    }
    this->VisitStmt(op->body);
    return;
  } else if (op->attr_key == "pragma_unroll_factor") {
    const IntImmNode *factor = op->value.as<IntImmNode>();
    ICHECK(factor);
    unroll_factor[op->node.as<VarNode>()] = Downcast<IntImm>(factor);
  }

  CodeGenC::VisitStmt_(op);
}

void CodeGenTileLangCUDA::VisitStmt_(const AllocBufferNode *op) {
  std::string vid = AllocVarID(op->buffer->data.get());
  this->PrintIndent();
  std::string scope = GetPtrStorageScope(op->buffer->data);
  const VarNode *buffer = op->buffer->data.as<VarNode>();
  DataType alloc_dtype = op->buffer->dtype;
  bool is_float4_unpacked_shared = alloc_dtype.is_float4_e2m1_unpacked() &&
                                   (scope == "shared" || scope == "shared.dyn");
  if (scope.find("wmma.") == 0) {
    if (scope == "wmma.matrix_a" || scope == "wmma.matrix_b") {
      ICHECK(
          alloc_dtype == DataType::Float(16) ||
          alloc_dtype == DataType::Int(8) || alloc_dtype == DataType::UInt(8) ||
          alloc_dtype == DataType::Int(4) || alloc_dtype == DataType::UInt(4) ||
          alloc_dtype == DataType::Int(1) ||
          alloc_dtype == DataType::BFloat(16))
          << "Matrix_a and matrix_b only support half or char or unsigned char "
          << "or uint4 or int4 or int1 type for now";
    } else {
      ICHECK(alloc_dtype == DataType::Float(16) ||
             alloc_dtype == DataType::Float(32) ||
             alloc_dtype == DataType::Int(32))
          << "Accumulator only support half, float and int type for now";
    }
    PrintWmmaScope(scope, alloc_dtype, buffer, stream);
  } else if (scope == "local.descriptor.wgmma") {
    stream << "tl::GmmaDescriptor " << vid << ";\n";
  } else if (scope == "local.descriptor.tcgen05_smem") {
    stream << "tl::Tcgen05SMemDescriptor " << vid << ";\n";
  } else if (scope == "local.descriptor.tcgen05_instr") {
    stream << "tl::Tcgen05InstrDescriptor " << vid << ";\n";
  } else {
    bool is_fp4_scalar_local = alloc_dtype.is_float4_e2m1fn() &&
                               alloc_dtype.is_scalar() && scope == "local";
    bool is_int4_scalar_local =
        (alloc_dtype == DataType::Int(4) || alloc_dtype == DataType::UInt(4)) &&
        alloc_dtype.is_scalar() && scope == "local";
    if (!is_fp4_scalar_local && !is_int4_scalar_local) {
      PrintStorageScope(scope, stream);
      if (is_float4_unpacked_shared) {
        stream << "uint8_t";
      } else {
        PrintType(alloc_dtype, stream);
      }
    }
  }

  if (scope == "shared.dyn") {
    stream << ' ' << vid << "[];\n";
  } else {
    auto alloc_ref = GetRef<AllocBuffer>(op);
    auto opt_size = alloc_ref.ConstantAllocationSize();
    ICHECK(opt_size.has_value())
        << "Can only handle constant size stack allocation for now, but get "
        << "non-constant for " << op->buffer->data->name_hint;
    size_t constant_size = static_cast<size_t>(opt_size.value());
    if (scope.find("wmma.") == 0) {
      constant_size = GetWmmaFragmentSize(scope, buffer, constant_size);
    }
    bool is_byte_packed_4bit =
        alloc_dtype == DataType::Int(4) || alloc_dtype == DataType::UInt(4) ||
        (alloc_dtype.is_float4_e2m1fn() && alloc_dtype.is_scalar());
    if (is_byte_packed_4bit && scope == "shared") {
      constant_size = (constant_size + 1) / 2;
    } else if (alloc_dtype == DataType::Int(1) && scope == "shared") {
      constant_size = constant_size / 32;
    }
    if (scope == "shared") {
      stream << ' ' << vid << '[' << constant_size << "];\n";
    } else if (scope == "shared.barrier" || scope == "shared.cluster_barrier") {
      auto v_id_mem = vid + "_mem";
      stream << ' ' << v_id_mem << "[" << constant_size << "];\n";
      PrintIndent();
      stream << "auto " << vid << " = reinterpret_cast<" << mbarrier_dtype_
             << "*>(" << v_id_mem << ");\n";
    } else if (scope == "local") {
      if (alloc_dtype == DataType::Int(4) || alloc_dtype == DataType::UInt(4)) {
        stream << "alignas(16) ";
        PrintType(alloc_dtype, stream);
        stream << ' ' << vid << '[' << (constant_size + 1) / 2 << "];\n";
      } else {
        if (alloc_dtype.is_float4_e2m1fn() && alloc_dtype.is_scalar()) {
          auto vid_packed = vid + "_packed";
          stream << "fp4_e2_2_t " << vid_packed << '['
                 << (constant_size + 1) / 2 << "];\n";
          fp4_packed_buffers_[op->buffer->data] = vid_packed;
        } else {
          stream << ' ' << vid << '[' << constant_size << "];\n";
        }
      }
    } else if (scope == "local.var") {
      PrimExpr init = tirx::make_const(alloc_dtype, 0);
      auto init_it = op->annotations.find(tl::attr::kLocalVarInit);
      if (init_it != op->annotations.end()) {
        PrimExpr user_init = Downcast<PrimExpr>((*init_it).second);
        if (!user_init.dtype().is_void() && user_init.dtype() != alloc_dtype) {
          user_init = tirx::Cast(alloc_dtype, user_init);
        }
        init = user_init;
      }
      stream << ' ' << vid << " = " << PrintExpr(init) << ";\n";
    } else if (scope.find("local.descriptor") != 0) {
      ICHECK(false) << "Unsupported scope: " << scope << " for buffer "
                    << op->buffer->data->name_hint;
    }
  }

  RegisterHandleType(op->buffer->data.get(), alloc_dtype);
}

void CodeGenTileLangCUDA::VisitStmt_(const AssertStmtNode *op) {
  // Every function this codegen emits is a __global__ kernel, so a tirx
  // AssertStmt has to lower to the device-legal helper. The inherited CodeGenC
  // visitor streams a host-only TVMFFI error call plus `return -1`, neither of
  // which is valid inside a kernel.
  std::string cond = PrintExpr(op->condition);
  this->PrintIndent();
  if (op->message_parts.empty()) {
    stream << "device_assert(" << cond << ");\n";
    return;
  }
  std::string joined_msg;
  for (const auto &part : op->message_parts) {
    joined_msg += part->value;
  }
  stream << "device_assert_with_msg(" << cond << ", ";
  PrintEscapedCString(joined_msg, stream);
  stream << ");\n";
}

void CodeGenTileLangCUDA::VisitStmt_(const EvaluateNode *op) {
  if (is_const_int(op->value))
    return;
  const CallNode *call = op->value.as<CallNode>();
  if (call && (call->op.same_as(tvm::tl::device_assert()))) {
    std::string cond = PrintExpr(call->args[0]);
    this->PrintIndent();
    stream << "device_assert(" << cond << ");\n";
  } else if (call && call->op.same_as(tvm::tl::device_assert_with_msg())) {
    std::string cond = PrintExpr(call->args[0]);
    std::string msg_expr = PrintExpr(call->args[1]);
    this->PrintIndent();
    stream << "device_assert_with_msg(" << cond << ", " << msg_expr << ");\n";
  } else {
    CodeGenC::VisitStmt_(op);
  }
}

void CodeGenTileLangCUDA::VisitExpr_(const RampNode *op, std::ostream &os) {
  int lanes = static_cast<int>(Downcast<IntImm>(op->lanes)->value);
  // TODO(chaofan): Comment the ramp lanes limit for now since we have
  // LegalizeVectorizedLoop to automatically legalize vectorized loop whose
  // width exceeds the limit. But we should add check here for safety in the
  // future. The check should be aligned to certain bit width like 128bits or
  // 256bits.

  // ICHECK_LE(lanes, 8) << "Translate Ramp Node " << GetRef<Ramp>(op)
  //                    << "error: " << lanes << " exceeds max ramp lanes 8.";
  bool is_packed_int4x2 = (op->dtype.is_int() || op->dtype.is_uint()) &&
                          op->dtype.bits() == 4 && op->dtype.lanes() == 2;
  os << "(";
  if (is_packed_int4x2) {
    PrintVecConstructor(op->dtype, os);
  } else {
    os << "make_";
    PrintType(op->dtype, os);
  }
  os << "(";
  for (int i = 0; i < lanes; i++) {
    os << "(" << PrintExpr(op->base) << ")"
       << "+(" << PrintExpr(op->stride) << "*" << i << ")";
    if (i != lanes - 1)
      os << ", ";
  }
  os << "))";
}

void CodeGenTileLangCUDA::VisitExpr_(const BufferLoadNode *op,
                                     std::ostream &os) { // NOLINT(*)
  ICHECK_EQ(op->indices.size(), 1)
      << "Load from non-flat memory not supported.";
  ICHECK(!op->predicate.defined())
      << "Predicated buffer load is not supported.";

  DataType value_dtype = op->dtype;
  PrimExpr index = op->indices[0];
  Var buffer_var = op->buffer->data;
  DataType element_dtype = op->buffer->dtype;

  const bool is_packed_int4_buffer = (element_dtype == DataType::Int(4) ||
                                      element_dtype == DataType::UInt(4)) &&
                                     element_dtype.is_scalar();
  const bool is_packed_int4_vector = is_packed_int4_buffer &&
                                     value_dtype.lanes() > 1 &&
                                     value_dtype.element_of() == element_dtype;
  const bool is_packed_int4x2 =
      is_packed_int4_vector && value_dtype.lanes() == 2;

  std::string vid = GetVarID(buffer_var.get());
  auto print_packed_int4_load = [&](const std::string &idx_str,
                                    std::ostream &stream) {
    if (element_dtype.is_uint()) {
      stream << "tl_uint4_packed_load((const unsigned char*)" << vid << ", "
             << idx_str << ")";
    } else {
      stream << "tl_int4_packed_load((const signed char*)" << vid << ", "
             << idx_str << ")";
    }
  };

  if (is_packed_int4_buffer && value_dtype.is_scalar()) {
    print_packed_int4_load(PrintExpr(index), os);
    return;
  }

  // Check if this is a fp4 packed buffer access
  auto packed_it = fp4_packed_buffers_.find(buffer_var);
  if (packed_it != fp4_packed_buffers_.end() && value_dtype.is_scalar()) {
    std::string idx_str = PrintExpr(index);
    os << "tl_fp4_packed_load(" << packed_it->second << ", " << idx_str << ")";
    return;
  }
  int lanes = op->dtype.lanes();
  // declare type.
  if (value_dtype.lanes() == element_dtype.lanes()) {
    // For scalar fp4 loads from non-packed buffers, use tl_fp4_packed_load
    // to correctly extract the nibble at the given index (the /2 in
    // GetBufferRef maps two consecutive fp4 elements to the same byte, but
    // reading that byte only returns the low nibble — the odd-indexed element
    // is lost).
    if (element_dtype.is_float4_e2m1fn() && element_dtype.lanes() == 1) {
      std::string idx_str = PrintExpr(index);
      std::string vid = GetVarID(buffer_var.get());
      os << "tl_fp4_packed_load((fp4_e2_2_t*)" << vid << ", " << idx_str << ")";
    } else {
      std::string ref = GetBufferRef(op->dtype, op->buffer.get(), index);
      HandleVolatileLoads(ref, op, os);
    }
  } else {
    bool can_vector_load = false;
    arith::PVar<PrimExpr> base;
    int ramp_lanes = value_dtype.lanes() / element_dtype.lanes();
    if (arith::ramp(base, 1, ramp_lanes).Match(index)) {
      can_vector_load = true;

      // A direct packed int4/uint4 vector load reinterprets the underlying
      // bytes as one vector carrier, so its logical base must be aligned to
      // the full vector lane count.
      if (is_packed_int4_vector) {
        can_vector_load = IsProvablyDivisible(base.Eval(), value_dtype.lanes());
      }
    }

    if (can_vector_load) {
      std::string ref = GetVecLoad(op->dtype, op->buffer.get(), base.Eval());
      HandleVolatileLoads(ref, op, os);
    } else {
      if (is_packed_int4_vector && !is_packed_int4x2) {
        // A packed vector load that cannot use a directly aligned carrier is
        // still safe to scalarize: loads do not introduce byte-level
        // read-modify-write races. Load each logical nibble and assemble the
        // carrier in a temporary.
        std::string result = name_supply_->FreshName("_");
        this->PrintIndent();
        this->PrintType(value_dtype, stream);
        stream << ' ' << result << ";\n";
        int ssa_scope = BeginScope();
        const RampNode *ramp = index.as<RampNode>();
        std::string sindex;
        if (ramp == nullptr) {
          sindex = SSAGetID(PrintExpr(index), index.dtype());
        }
        for (int i = 0; i < lanes; ++i) {
          std::ostringstream lane_index;
          if (ramp != nullptr) {
            PrimExpr lane =
                arith::Analyzer().Simplify(ramp->base + ramp->stride * i);
            lane_index << PrintExpr(lane);
          } else {
            PrintVecElemLoad(sindex, index.dtype(), i, lane_index);
          }
          std::ostringstream lane_value;
          print_packed_int4_load(lane_index.str(), lane_value);
          PrintVecElemStore(result, value_dtype, i, lane_value.str());
        }
        EndScope(ssa_scope);
        os << result;
        return;
      }
      std::ostringstream svalue_expr;
      std::string sindex = SSAGetID(PrintExpr(index), index.dtype());
      DataType elem_type = op->dtype.element_of();
      for (int i = 0; i < lanes; ++i) {
        std::ostringstream value_temp;

        if (is_packed_int4x2) {
          std::ostringstream lane_index;
          PrintVecElemLoad(sindex, index.dtype(), i, lane_index);
          print_packed_int4_load(lane_index.str(), value_temp);
        } else {
          if (!HandleTypeMatch(buffer_var.get(), elem_type)) {
            value_temp << "((";
            if (buffer_var.get()->dtype.is_handle()) {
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
          PrintVecElemLoad(sindex, index.dtype(), i, value_temp);
          value_temp << ']';
        }

        PrintVecElemLoadExpr(op->dtype, i, value_temp.str(), svalue_expr);
      }
      os << svalue_expr.str();
    }
  }
}

void CodeGenTileLangCUDA::VisitStmt_(const BufferStoreNode *op) {
  ICHECK_EQ(op->indices.size(), 1) << "Store to non-flat memory not supported.";
  ICHECK(!op->predicate.defined())
      << "Predicated buffer store is not supported.";

  DataType value_dtype = op->value.dtype();
  DataType element_dtype = op->buffer->dtype;
  PrimExpr index_expr = op->indices[0];
  Var buffer_var = op->buffer->data;

  const bool is_packed_int4_buffer = (element_dtype == DataType::Int(4) ||
                                      element_dtype == DataType::UInt(4)) &&
                                     element_dtype.is_scalar();
  const bool is_packed_int4_vector = is_packed_int4_buffer &&
                                     value_dtype.lanes() > 1 &&
                                     value_dtype.element_of() == element_dtype;

  if (is_packed_int4_buffer && value_dtype.is_scalar()) {
    std::string idx_str = PrintExpr(index_expr);
    std::string value = this->PrintExpr(op->value);
    std::string vid = GetVarID(buffer_var.get());
    this->PrintIndent();
    if (element_dtype.is_uint()) {
      stream << "tl_uint4_packed_store((unsigned char*)" << vid << ", "
             << idx_str << ", " << value << ");\n";
    } else {
      stream << "tl_int4_packed_store((signed char*)" << vid << ", " << idx_str
             << ", " << value << ");\n";
    }
    return;
  }

  // Check if this is a fp4 packed buffer access
  auto packed_it = fp4_packed_buffers_.find(buffer_var);
  if (packed_it != fp4_packed_buffers_.end() && value_dtype.is_scalar()) {
    std::string idx_str = PrintExpr(index_expr);
    std::string value = this->PrintExpr(op->value);
    this->PrintIndent();
    stream << "tl_fp4_packed_store(" << packed_it->second << ", " << idx_str
           << ", " << value << ");\n";
    return;
  }
  if (value_dtype.lanes() == element_dtype.lanes()) {
    // For scalar fp4 stores to non-packed buffers, use tl_fp4_packed_store
    // to correctly handle nibble-level writes. The /2 in GetBufferRef maps two
    // consecutive fp4 elements to the same byte, and a plain assignment
    // overwrites the entire byte — destroying the neighboring nibble.
    if (element_dtype.is_float4_e2m1fn() && element_dtype.lanes() == 1) {
      std::string idx_str = PrintExpr(index_expr);
      std::string value = this->PrintExpr(op->value);
      std::string vid = GetVarID(buffer_var.get());
      this->PrintIndent();
      stream << "tl_fp4_packed_store((fp4_e2_2_t*)" << vid << ", " << idx_str
             << ", " << value << ");\n";
    } else {
      std::string value = this->PrintExpr(op->value);
      std::string ref =
          this->GetBufferRef(value_dtype, op->buffer.get(), index_expr);
      this->PrintIndent();
      stream << ref << " = " << value << ";\n";
    }
  } else {
    arith::PVar<PrimExpr> base;
    int ramp_lanes = value_dtype.lanes() / element_dtype.lanes();
    bool is_unit_stride_ramp =
        arith::ramp(base, 1, ramp_lanes).Match(index_expr);
    if (is_packed_int4_vector &&
        (!is_unit_stride_ramp ||
         !IsProvablyDivisible(base.Eval(), value_dtype.lanes()))) {
      LOG(FATAL)
          << "Packed int4/uint4 vector stores require a unit-stride ramp "
             "with a logical base provably divisible by the vector lane "
             "count, but got "
          << index_expr;
    }
    if (is_unit_stride_ramp) {
      std::string value = this->PrintExpr(op->value);
      this->PrintVecStore(op->buffer.get(), value_dtype, base.Eval(), value);
    } else {
      // The assignment below introduces side-effect, and the resulting value
      // cannot be reused across multiple expression, thus a new scope is needed
      int vec_scope = BeginScope();

      // store elements separately
      std::string index = SSAGetID(PrintExpr(index_expr), index_expr.dtype());
      std::string value = SSAGetID(PrintExpr(op->value), op->value.dtype());
      std::string vid = GetVarID(buffer_var.get());
      for (int i = 0; i < value_dtype.lanes(); ++i) {
        this->PrintIndent();
        DataType elem_type = value_dtype.element_of();
        if (!HandleTypeMatch(buffer_var.get(), elem_type)) {
          stream << "((";
          if (buffer_var.get()->dtype.is_handle()) {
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
        PrintVecElemLoad(index, index_expr.dtype(), i, stream);
        stream << "] = ";
        PrintVecElemLoad(value, op->value.dtype(), i, stream);
        stream << ";\n";
      }
      EndScope(vec_scope);
    }
  }
}

void CodeGenTileLangCUDA::VisitExpr_(const SelectNode *op, std::ostream &os) {
  // Non-vector cases.
  if (!op->condition.dtype().is_fixed_length_vector()) {
    CodeGenC::VisitExpr_(op, os);
    return;
  }

  // Codegen vector condition case by serializing the select op.
  TVM_FFI_ICHECK(op->false_value->dtype == op->dtype &&
                 op->true_value->dtype == op->dtype &&
                 op->dtype.lanes() == op->condition.dtype().lanes());

  std::string r_var = name_supply_->FreshName("_");
  this->PrintIndent();
  this->PrintType(op->dtype, stream);
  stream << ' ' << r_var << ";\n";
  {
    std::string c_var =
        SSAGetID(PrintExpr(op->condition), op->condition.dtype());
    std::string t_var = SSAGetID(PrintExpr(op->true_value), op->dtype);
    std::string f_var = SSAGetID(PrintExpr(op->false_value), op->dtype);

    // The condition is stored as an ushort vector.
    int lanes = op->dtype.lanes();
    DataType memory_ty(DataType::TypeCode::kUInt, 16, lanes);

    for (int i = 0; i < lanes; ++i) {
      std::ostringstream item;
      item << "(bool(";
      PrintVecElemLoad(c_var, memory_ty, i, item);
      item << ")?";
      PrintVecElemLoad(t_var, op->dtype, i, item);
      item << ':';
      PrintVecElemLoad(f_var, op->dtype, i, item);
      item << ')';
      PrintVecElemStore(r_var, op->dtype, i, item.str());
    }
  }
  os << r_var;
}

void CodeGenTileLangCUDA::VisitExpr_(const NotNode *op, std::ostream &os) {
  if (!op->dtype.is_fixed_length_vector()) {
    CodeGenC::VisitExpr_(op, os);
    return;
  }

  std::string result = name_supply_->FreshName("_");
  this->PrintIndent();
  this->PrintType(op->dtype, stream);
  stream << ' ' << result << ";\n";
  int ssa_scope = BeginScope();
  {
    std::string value = SSAGetID(PrintExpr(op->a), op->a.dtype());
    for (int i = 0; i < op->dtype.lanes(); ++i) {
      std::ostringstream lane;
      lane << "!bool(";
      PrintVecElemLoad(value, op->a.dtype(), i, lane);
      lane << ')';
      PrintVecElemStore(result, op->dtype, i, lane.str());
    }
  }
  EndScope(ssa_scope);
  os << result;
}

void CodeGenTileLangCUDA::VisitExpr_(const ShuffleNode *op,
                                     std::ostream &os) { // NOLINT(*)
  // For bfloat16x2 / float16x2 construction from two scalar lanes, emit a
  // proper pack intrinsic instead of the generic `uint1(a, b)` produced by
  // the base CodeGenC which is not valid CUDA.
  DataType t = op->dtype;
  bool is_bf16x2 = t.is_bfloat16() && t.lanes() == 2;
  bool is_fp16x2 = t.is_float16() && t.lanes() == 2;
  if ((is_bf16x2 || is_fp16x2) && op->vectors.size() == 2 &&
      op->vectors[0].dtype().lanes() == 1 &&
      op->vectors[1].dtype().lanes() == 1) {
    // Collect the two scalar element expressions.
    std::string e0 = PrintExpr(op->vectors[0]);
    std::string e1 = PrintExpr(op->vectors[1]);
    if (is_bf16x2) {
      enable_bf16_ = true;
      // __pack_nv_bfloat162(bfloat16_t, bfloat16_t) -> unsigned (32-bit).
      // Use aggregate initialisation of uint1 (struct { unsigned x; })
      // to avoid taking the address of a temporary.
      os << "uint1{__pack_nv_bfloat162(" << e0 << ", " << e1 << ")}";
    } else {
      enable_fp16_ = true;
      os << "uint1{tl::pack_half2(" << e0 << ", " << e1 << ")}";
    }
    return;
  }
  // Handle ExtractElement: extract a scalar lane from a bfloat16x2 / float16x2
  // vector (produced by packed reduction, etc.). The vector is stored as an
  // opaque uint1 in the lowered code, but semantically it is a packed pair.
  DataType vec_t =
      op->vectors.size() == 1 ? op->vectors[0].dtype() : DataType();
  bool vec_is_bf16x2 = vec_t.is_bfloat16() && vec_t.lanes() == 2;
  bool vec_is_fp16x2 = vec_t.is_float16() && vec_t.lanes() == 2;
  if ((vec_is_bf16x2 || vec_is_fp16x2) && op->vectors.size() == 1 &&
      op->indices.size() == 1) {
    int lane = Downcast<IntImm>(op->indices[0])->value;
    std::string vec = PrintExpr(op->vectors[0]);
    if (vec_is_bf16x2) {
      enable_bf16_ = true;
      os << "bfloat16_t(((nv_bfloat162*)(&(" << vec << ")))->"
         << (lane == 0 ? "x" : "y") << ")";
    } else {
      enable_fp16_ = true;
      os << "half_t(((half2*)(&(" << vec << ")))->" << (lane == 0 ? "x" : "y")
         << ")";
    }
    return;
  }

  // 32-bit int/uint vectors with lanes > 4 are typed as (u)longlong{lanes/2}
  // by PrintType. The base CodeGenC emits `make_<type>(v0, v1, ..., v_{N-1})`
  // N args for N lanes, which produces e.g. `make_ulonglong4(8 args)` and
  // nvcc rejects with "too many arguments in function call". Pack consecutive
  // pairs of 32-bit values into a single 64-bit lane to match the type's real
  // arity. Triggered e.g. by storing eight T.rng_rand() (uint32) results via
  // a 256-bit vectorized store.
  if ((t.is_int() || t.is_uint()) && t.bits() == 32 && t.lanes() > 4 &&
      t.lanes() % 2 == 0) {
    int lanes = t.lanes();
    // Reuse CodeGenC's concat logic by reading individual scalars from the
    // shuffle's source vectors at the indices the shuffle requested.
    std::vector<std::string> scalars;
    scalars.reserve(lanes);
    if (op->vectors.size() == static_cast<size_t>(lanes) &&
        op->indices.size() == static_cast<size_t>(lanes)) {
      // Common case: each lane is a scalar expression in vectors[i] and
      // indices[i] == 0. Print each scalar directly to avoid extra SSA copies.
      for (int i = 0; i < lanes; ++i) {
        scalars.push_back(PrintExpr(op->vectors[i]));
      }
    } else {
      // Fall back to the generic concat-then-shuffle path used by CodeGenC.
      std::vector<std::string> concat_vec;
      for (const PrimExpr &vec : op->vectors) {
        std::string vec_value = PrintExpr(vec);
        if (vec.dtype().lanes() == 1) {
          concat_vec.push_back(vec_value);
        } else {
          for (int j = 0; j < vec.dtype().lanes(); ++j) {
            std::ostringstream s;
            PrintVecElemLoad(vec_value, vec.dtype(), j, s);
            concat_vec.push_back(s.str());
          }
        }
      }
      ICHECK_EQ(static_cast<int>(op->indices.size()), lanes);
      for (const PrimExpr &idx : op->indices) {
        ICHECK(idx->IsInstance<IntImmNode>())
            << "ShuffleNode indices must be constants at codegen time, got "
            << idx;
        int64_t k = Downcast<IntImm>(idx)->value;
        ICHECK_LT(k, static_cast<int64_t>(concat_vec.size()));
        scalars.push_back(concat_vec[k]);
      }
    }

    const char *u64 = t.is_uint() ? "unsigned long long" : "long long";
    PrintVecConstructor(t, os);
    os << '(';
    for (int i = 0; i + 1 < lanes; i += 2) {
      if (i != 0)
        os << ", ";
      // Pack lane i (lo) and lane i+1 (hi) into one 64-bit value. Widen through
      // `unsigned int` so both lanes are zero-extended.
      os << "(" << u64 << ")(((unsigned long long)(unsigned int)(" << scalars[i]
         << ")) | ((unsigned long long)(unsigned int)(" << scalars[i + 1]
         << ") << 32))";
    }
    os << ')';
    return;
  }

  // Default path for all other types.
  CodeGenC::VisitExpr_(op, os);
}

void CodeGenTileLangCUDA::VisitExpr_(const BroadcastNode *op,
                                     std::ostream &os) { // NOLINT(*)
  int lanes = static_cast<int>(Downcast<IntImm>(op->lanes)->value);
  if ((op->dtype.is_int() || op->dtype.is_uint()) && op->dtype.bits() == 4 &&
      lanes == 2) {
    std::string value = PrintExpr(op->value);
    PrintVecConstructor(op->dtype, os);
    os << '(' << value << ", " << value << ')';
    return;
  }
  if ((op->dtype.is_int() || op->dtype.is_uint()) && op->dtype.bits() == 8) {
    const int64_t *p = as_const_int(op->value);
    if (p && lanes == 4) {
      // make_int8x4
      int64_t v = *p & 0xFF;
      v = (v << 24) | (v << 16) | (v << 8) | v;
      if (op->dtype.is_uint()) {
        os << "(uint)" << v;
      } else {
        os << "(int)" << v;
      }
      return;
    }
    // Replicate the byte across the carrier type (int/int2/int4/longlong4).
    // Restricted to side-effect-free values: an impure value (e.g. a cast of
    // an rng call) must be re-evaluated per lane, which the generic fallback
    // below preserves via the per-lane packing overloads in common.h.
    if ((lanes == 4 || lanes == 8 || lanes == 16 || lanes == 32) &&
        tirx::SideEffect(op->value) <= tirx::CallEffectKind::kReadState) {
      std::string sval = SSAGetID(PrintExpr(op->value), op->value.dtype());
      os << "tl::broadcast<";
      PrintType(op->dtype, os);
      os << ">(" << sval << ")";
      return;
    }
  }

  if (op->dtype.is_float16()) {
    std::string v = PrintExpr(op->value);
    os << "make_";
    PrintType(op->dtype, os);
    os << '(';
    if (lanes <= 8) {
      for (int i = 0; i < lanes / 2; ++i) {
        if (i != 0)
          os << ", ";
        os << "__pack_half2(" << v << ", " << v << ")";
      }
    } else {
      for (int i = 0; i < lanes / 4; ++i) {
        if (i != 0)
          os << ", ";
        os << "tl::pack_float16x4(" << v << ", " << v << ", " << v << ", " << v
           << ")";
      }
    }
    os << ')';
    return;
  }

  if (op->dtype.is_bfloat16()) {
    std::string v = PrintExpr(op->value);
    os << "make_";
    PrintType(op->dtype, os);
    os << '(';
    if (lanes <= 8) {
      for (int i = 0; i < lanes / 2; ++i) {
        if (i != 0)
          os << ", ";
        os << "__pack_nv_bfloat162(" << v << ", " << v << ")";
      }
    } else {
      for (int i = 0; i < lanes / 4; ++i) {
        if (i != 0)
          os << ", ";
        os << "tl::pack_bfloat16x4(" << v << ", " << v << ", " << v << ", " << v
           << ")";
      }
    }
    os << ')';
    return;
  }

  // Each ulonglong4 component holds two float32 lanes. Bit-cast the float2
  // temporary without taking its address, which NVRTC rejects.
  if (op->dtype.is_float() && op->dtype.bits() == 32 &&
      op->dtype.lanes() == 8) {
    std::string v = PrintExpr(op->value);
    os << "make_ulonglong4(";
    for (int i = 0; i < 4; ++i) {
      if (i != 0)
        os << ", ";
      os << "__builtin_bit_cast(uint64_t, make_float2(" << v << ", " << v
         << "))";
    }
    os << ')';
    return;
  }

  // 32-bit int/uint broadcast with lanes > 4 lowers to (u)longlong{lanes/2}
  // (each ulonglong holds two consecutive 32-bit lanes). Without packing,
  // the generic loop below would emit one arg per lane, producing e.g.
  // `make_ulonglong4(v, v, v, v, v, v, v, v)` which nvcc rejects with
  // "too many arguments". This path is hit when a vectorized store of
  // `T.rng_rand()` (uint32) is broadcast across the 8 lanes of a 256-bit
  // store. PrintExpr is invoked twice per packed slot so the underlying
  // side-effecting call (curand) executes once per uint32 lane, matching
  // the lane count.
  if ((op->dtype.is_int() || op->dtype.is_uint()) && op->dtype.bits() == 32 &&
      op->dtype.lanes() > 4 && op->dtype.lanes() % 2 == 0) {
    int lanes = op->dtype.lanes();
    std::string v = PrintExpr(op->value);
    const char *u64 = op->dtype.is_uint() ? "unsigned long long" : "long long";
    os << "make_";
    PrintType(op->dtype, os);
    os << '(';
    for (int i = 0; i < lanes / 2; ++i) {
      if (i != 0)
        os << ", ";
      // Widen through `unsigned int` so both lanes are zero-extended.
      os << "(" << u64 << ")(((unsigned long long)(unsigned int)(" << v
         << ")) | ((unsigned long long)(unsigned int)(" << v << ") << 32))";
    }
    os << ')';
    return;
  }

  // fp4 vectors are nibble-packed structs: pack one fp4x2 byte and replicate
  // it, which covers every lane count uniformly (including 64 lanes for
  // 256-bit vectorization on sm_100+). Side-effecting values fall through to
  // the generic path, which re-evaluates the expression once per lane.
  if (op->dtype.is_float4_e2m1fn() && lanes % 2 == 0 &&
      tirx::SideEffect(op->value) <= tirx::CallEffectKind::kReadState) {
    std::string sval = SSAGetID(PrintExpr(op->value), op->value.dtype());
    if (lanes == 2) {
      os << "tl::make_fp4_vec<fp4_e2_2_t>(" << sval << ", " << sval << ")";
    } else {
      os << "tl::broadcast<";
      PrintType(op->dtype, os);
      os << ">(tl::make_fp4_vec<fp4_e2_2_t>(" << sval << ", " << sval << "))";
    }
    return;
  }

  // fp8 scalars are single bytes: replicate the byte across the vector.
  // Restricted to side-effect-free values -- an impure value (e.g. an rng
  // call) must be re-evaluated per lane, which the generic fallback below
  // preserves by passing one argument per lane to tl::make_vec.
  if (op->dtype.is_float8() && lanes >= 2 &&
      tirx::SideEffect(op->value) <= tirx::CallEffectKind::kReadState) {
    std::string sval = SSAGetID(PrintExpr(op->value), op->value.dtype());
    os << "tl::broadcast<";
    PrintType(op->dtype, os);
    os << ">(" << sval << ")";
    return;
  }

  // Note that packed 4-bit broadcast cannot trivially fallback to the
  // generic make_<Type>(v, ...) path, as it can emit malformed make_int16_t()
  // calls that cause nvcc compilation errors when lanes==4.
  if ((op->dtype.is_int() || op->dtype.is_uint()) && op->dtype.bits() == 4) {
    const int64_t *p = as_const_int(op->value);

    // Materialize for reuse to avoid side-effects.
    std::string sval;
    if (!p) {
      sval = SSAGetID(PrintExpr(op->value), op->value.dtype());
    }

    auto emit_packed_field = [&](int nibbles_per_field) {
      if (p) {
        int64_t v = *p & 0xF;
        int64_t packed = 0;
        for (int i = 0; i < nibbles_per_field; ++i) {
          packed |= v << (i * 4);
        }
        os << packed;
      } else {
        os << '(';
        for (int i = 0; i < nibbles_per_field; ++i) {
          if (i != 0)
            os << " | ";
          os << "((static_cast<unsigned int>(" << sval << ") & 0x0fu) << "
             << (i * 4) << ")";
        }
        os << ')';
      }
    };

    if (lanes == 4) {
      os << (op->dtype.is_uint() ? "(uint16_t)" : "(int16_t)");
      emit_packed_field(4);
      return;
    } else if (lanes == 8) {
      os << (op->dtype.is_uint() ? "(uint)" : "(int)");
      emit_packed_field(8);
      return;
    } else if (lanes == 16 || lanes == 32 || lanes == 64) {
      // Carrier types are (u)int2/(u)int4/(u)longlong4: replicate one packed
      // 32-bit field (8 nibbles) across the vector.
      os << "tl::broadcast<";
      PrintType(op->dtype, os);
      os << ">(" << (op->dtype.is_uint() ? "(uint)" : "(int)");
      emit_packed_field(8);
      os << ")";
      return;
    }
  }

  if (auto call = op->value.as<CallNode>()) {
    if (this->curand_random_generator_state_type ==
        "curandStatePhilox4_32_10_t") {
      if (call->op.same_as(tl::rng_rand()) && lanes == 4) {
        os << "curand4(&" << this->curand_random_generator_state << ")";
        return;
      }
      if (call->op.same_as(tl::rng_rand_float())) {
        int bits = call->dtype.bits();
        std::string dist = call->args[0].as<StringImmNode>()->value;
        if (bits == 32) {
          if (lanes == 4) {
            os << "curand_" << dist << "4(&"
               << this->curand_random_generator_state << ")";
            return;
          } else if (lanes == 2 && dist == "normal") {
            os << "curand_normal2(&" << this->curand_random_generator_state
               << ")";
            return;
          }

        } else {
          if (lanes == 2) {
            os << "curand_" << dist << "2_double(&"
               << this->curand_random_generator_state << ")";
            return;
          }
        }
      }
    } else if (this->curand_random_generator_state_type ==
                   "curandStateMRG32k3a_t" ||
               this->curand_random_generator_state_type ==
                   "curandStateXORWOW_t") {
      if (call->op.same_as(tl::rng_rand_float())) {
        int bits = call->dtype.bits();
        std::string dist = call->args[0].as<StringImmNode>()->value;
        if (bits == 32) {
          if (lanes == 2 && dist == "normal") {
            os << "curand_normal2(&" << this->curand_random_generator_state
               << ")";
            return;
          }
        } else {
          if (lanes == 2 && dist == "normal") {
            os << "curand_normal2_double(&"
               << this->curand_random_generator_state << ")";
            return;
          }
        }
      }
    }
  }

  std::string v = PrintExpr(op->value);
  if (op->dtype.is_float4_e2m1fn() || op->dtype.is_float8()) {
    // Only side-effecting fp4/fp8 values reach here (pure ones take the
    // tl::broadcast branches above); the variadic packer takes one argument
    // per lane, so the expression is re-evaluated per lane as required.
    PrintVecConstructor(op->dtype, os);
  } else {
    os << "make_";
    PrintType(op->dtype, os);
  }
  os << '(';
  for (int i = 0; i < lanes; ++i) {
    if (i != 0)
      os << ", ";
    os << v;
  }
  os << ')';
}

inline void PrintConst(const FloatImmNode *op, std::ostream &os,
                       CodeGenTileLangCUDA *p) { // NOLINT(*)
  // Type code is kBFloat/kFloat16
  // which is indeed CUTLASS supported types currently
  if (op->dtype.is_bfloat16() || op->dtype.is_float16()) {
    std::ostringstream temp;
    if (std::isinf(op->value)) {
      if (op->value < 0) {
        temp << "-";
      }
      temp << "std::numeric_limits<";
      p->PrintType(op->dtype, temp);
      temp << ">::infinity()";
    } else if (std::isnan(op->value)) {
      temp << "std::numeric_limits<";
      p->PrintType(op->dtype, temp);
      temp << ">::quiet_NaN()";
    } else {
      p->PrintType(op->dtype, temp);
      temp << '(' << FlexibleHexFormat(op->value) << 'f';
      temp << "/*" << std::scientific << op->value << "*/";
      temp << ')';
    }
    p->MarkConst(temp.str());
    os << temp.str();
    return;
  }
  // Type code is kTensorFloat32
  // infinity() and quiet_NaN() for tfloat32_t are not inlined in CUTLASS
  // currently
  if (op->dtype.is_tfloat32()) {
    std::ostringstream temp;
    if (std::isinf(op->value)) {
      if (op->value < 0) {
        temp << "-";
      }
      temp << "tfloat32_t::bitcast(0x7f800000)";
    } else if (std::isnan(op->value)) {
      temp << "tfloat32_t::bitcast(0x7fffffff)";
    } else {
      p->PrintType(op->dtype, temp);
      temp << '(' << std::hexfloat << op->value << 'f';
      temp << "/*" << std::scientific << op->value << "*/";
      temp << ')';
    }
    p->MarkConst(temp.str());
    os << temp.str();
    return;
  }
  // Type code is kFloat8_e5m2 or kE4M4Float
  if (op->dtype.is_float8() || op->dtype.is_float4()) {
    // e5m2 inf/NaN have no float-literal spelling; emit the bit pattern.
    if (op->dtype.is_float8_e5m2() && std::isinf(op->value)) {
      p->PrintType(op->dtype, os);
      os << "::bitcast(" << (op->value < 0 ? "0xfc" : "0x7c") << ")";
      return;
    }
    if (op->dtype.is_float8_e5m2() && std::isnan(op->value)) {
      p->PrintType(op->dtype, os);
      os << "::bitcast(0x7e)";
      return;
    }
    p->PrintType(op->dtype, os);
    os << '(';
    // Use valid FP32 constants and let the conversion constructor handle
    // saturation and NaNs according to the destination format.
    if (std::isinf(op->value)) {
      if (op->value < 0) {
        os << '-';
      }
      os << "CUDART_INF_F";
      p->need_math_constants_h_ = true;
    } else if (std::isnan(op->value)) {
      os << "CUDART_NAN_F";
      p->need_math_constants_h_ = true;
    } else {
      os << FlexibleHexFormat(op->value) << 'f';
      os << "/*" << std::scientific << op->value << "*/";
    }
    os << ')';
    return;
  }
  // Type code is kFloat64/kFloat32 (kFloat16 is handled above)
  switch (op->dtype.bits()) {
  case 64:
  case 32: {
    std::ostringstream temp;
    if (std::isinf(op->value)) {
      if (op->value < 0) {
        temp << "-";
      }
      temp << ((op->dtype.bits() == 32) ? "CUDART_INF_F" : "CUDART_INF");
      p->need_math_constants_h_ = true;
    } else if (std::isnan(op->value)) {
      temp << ((op->dtype.bits() == 32) ? "CUDART_NAN_F" : "CUDART_NAN");
      p->need_math_constants_h_ = true;
    } else {
      temp << FlexibleHexFormat(op->value);
      if (op->dtype.bits() == 32)
        temp << 'f';
      temp << "/*" << std::scientific << op->value << "*/";
    }
    p->MarkConst(temp.str());
    os << temp.str();
    break;
  }
  default:
    LOG(FATAL) << "Bad bit-width for float: " << op->dtype << "\n";
  }
}

void CodeGenTileLangCUDA::VisitExpr_(const FloatImmNode *op,
                                     std::ostream &os) { // NOLINT(*)
  PrintConst(op, os, this);
}

void CodeGenTileLangCUDA::PrintWmmaScope(const std::string &scope, DataType t,
                                         const VarNode *variable,
                                         std::ostream &os) {
  std::stringstream type;
  PrintType(t, type);
  ICHECK(fragment_shapes.count(variable))
      << "Cannot find shape of the wmma fragment " << variable->name_hint;
  std::string shape_str = fragment_shapes.at(variable);
  if ((t.is_int() || t.is_uint()) && t.bits() < 8 && t.lanes() == 1) {
    type.str(std::string());
    if (t.is_int()) {
      if (t.bits() == 4) {
        type << "nvcuda::wmma::experimental::precision::s4";
      } else if (t.bits() == 1) {
        type << "nvcuda::wmma::experimental::precision::b1";
      } else {
        LOG(FATAL) << "Unhandled integer type for wmma fragment!";
      }
    } else if (t.is_uint()) {
      if (t.bits() == 4) {
        type << "nvcuda::wmma::experimental::precision::u4";
      } else {
        LOG(FATAL) << "Unhandled integer type for wmma fragment!";
      }
    }
  }
  if (scope == "wmma.matrix_a") {
    std::string layout_str = fragment_layouts[variable];
    ICHECK_NE(layout_str, "") << "Layout must be defined for matrix_a";
    os << "nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, " << shape_str << ", "
       << type.str() << ", nvcuda::wmma::" << layout_str << ">";
  } else if (scope == "wmma.matrix_b") {
    std::string layout_str = fragment_layouts[variable];
    ICHECK_NE(layout_str, "") << "Layout must be defined for matrix_b";
    os << "nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, " << shape_str << ", "
       << type.str() << ", nvcuda::wmma::" << layout_str << ">";
  } else if (scope == "wmma.accumulator") {
    os << "nvcuda::wmma::fragment<nvcuda::wmma::accumulator, " << shape_str
       << ", " << type.str() << ">";
  }
}

int32_t CodeGenTileLangCUDA::GetWmmaFragmentSize(const std::string &scope,
                                                 const VarNode *variable,
                                                 int32_t size) {
  ICHECK(fragment_shapes.count(variable))
      << "Cannot find shape of the wmma fragment " << variable->name_hint;
  std::string shape_str = fragment_shapes.at(variable);
  std::pair<int32_t, int32_t> dim = GetWmmaFragmentDimSize(shape_str, scope);
  if (dim.first * dim.second != 0)
    return size / dim.first / dim.second;
  else
    return 0;
}

void CodeGenTileLangCUDA::HandleVolatileLoads(const std::string &value,
                                              const BufferLoadNode *op,
                                              std::ostream &os) {
  // Cast away volatile qualifier for fp16 types. That is, only loads and
  // stores are volatile. The loaded objects are not marked as volatile.
  //
  if ((op->dtype.is_float16() || op->dtype.is_bfloat16()) &&
      IsVolatile(op->buffer->data.get())) {
    os << "(";
    PrintType(op->dtype, os);
    os << ")(" << value << ")";
  } else {
    os << value;
  }
}

void CodeGenTileLangCUDA::PrintVecElemLoadExpr(DataType t, int i,
                                               const std::string &value,
                                               std::ostream &os) {
  ICHECK_GT(t.lanes(), 1);
  if ((t.is_int() || t.is_uint()) && t.bits() == 4 && t.lanes() == 2) {
    if (i == 0) {
      PrintVecConstructor(t, os);
      os << '(';
    }
    os << value;
    os << (i == t.lanes() - 1 ? ")" : ",");
    return;
  }
  if (t.bits() == 8 && (t.is_int() || t.is_uint())) {
    if (!(t.lanes() == 2 || t.lanes() == 3)) {
      if (i != 0) {
        os << "|";
      }
      os << "((0x000000ff << " << i * 8 << ") & (" << value << " << " << i * 8
         << "))";
      return;
    }
  }

  if (t.is_float16()) {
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

  if (t.is_bfloat16()) {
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

  if (i == 0) {
    if (t.is_float4_e2m1fn() || t.is_float8()) {
      // Emits the variadic tl::make_(fp4_)vec packer; the make_<type>
      // constructors do not exist for these struct types.
      PrintVecConstructor(t, os);
    } else {
      os << "make_";
      PrintType(t, os);
    }
    os << "(";
  }
  os << value;
  if (i != t.lanes() - 1) {
    os << ",";
  } else {
    os << ")";
  }
  return;
}

namespace {

class ReadWriteParamCollector final : public StmtExprVisitor {
public:
  explicit ReadWriteParamCollector(const PrimFunc &func) {
    if (auto opt = func->GetAttr<Array<Integer>>("tl.readonly_param_indices")) {
      for (const auto &idx : opt.value()) {
        int64_t i = Downcast<Integer>(idx)->value;
        if (i >= 0 && static_cast<size_t>(i) < func->params.size()) {
          ro_params_.insert(func->params[static_cast<size_t>(i)].get());
        }
      }
    }
    for (const tirx::Var &p : func->params) {
      if (!p.dtype().is_handle()) {
        continue;
      }
      AddAlias(p.get(), p.get());
      if (auto opt = func->buffer_map.Get(p)) {
        AddAlias(opt.value()->data.get(), p.get());
      }
    }
  }

  std::unordered_set<const VarNode *> GetReadWriteParams() const {
    std::unordered_set<const VarNode *> result;
    for (const VarNode *p : read_params_) {
      if (written_params_.count(p)) {
        result.insert(p);
      }
    }
    return result;
  }

private:
  void AddAlias(const VarNode *alias, const VarNode *param) {
    if (!alias || !param) {
      return;
    }
    auto &vec = alias_to_params_[alias];
    for (const VarNode *existing : vec) {
      if (existing == param) {
        return;
      }
    }
    vec.push_back(param);
  }

  void CollectPointerProvenance(const PrimExpr &expr,
                                std::vector<const VarNode *> *out) const {
    if (const auto *v = expr.as<VarNode>()) {
      auto it = alias_to_params_.find(v);
      if (it != alias_to_params_.end()) {
        out->insert(out->end(), it->second.begin(), it->second.end());
      }
    } else if (const auto *cast = expr.as<CastNode>()) {
      CollectPointerProvenance(cast->value, out);
    } else if (const auto *call = expr.as<CallNode>()) {
      if (call->op.same_as(builtin::address_of()) && call->args.size() >= 1U) {
        if (const auto *bl = call->args[0].as<BufferLoadNode>()) {
          auto it = alias_to_params_.find(bl->buffer->data.get());
          if (it != alias_to_params_.end()) {
            out->insert(out->end(), it->second.begin(), it->second.end());
          }
        }
      } else if (call->op.same_as(tl::access_ptr()) &&
                 call->args.size() >= 1U) {
        if (const auto *bl = call->args[0].as<BufferLoadNode>()) {
          auto it = alias_to_params_.find(bl->buffer->data.get());
          if (it != alias_to_params_.end()) {
            out->insert(out->end(), it->second.begin(), it->second.end());
          }
        }
      } else if (call->op.same_as(builtin::tvm_access_ptr()) &&
                 call->args.size() >= 2U) {
        CollectPointerProvenance(call->args[1], out);
      } else if (call->op.same_as(builtin::reinterpret()) &&
                 call->args.size() >= 1U) {
        CollectPointerProvenance(call->args[0], out);
      } else if (call->op.same_as(builtin::if_then_else()) &&
                 call->args.size() >= 3U) {
        CollectPointerProvenance(call->args[1], out);
        CollectPointerProvenance(call->args[2], out);
      }
    } else if (const auto *sel = expr.as<SelectNode>()) {
      CollectPointerProvenance(sel->true_value, out);
      CollectPointerProvenance(sel->false_value, out);
    } else if (const auto *add = expr.as<AddNode>()) {
      CollectPointerProvenance(add->a, out);
      CollectPointerProvenance(add->b, out);
    } else if (const auto *sub = expr.as<SubNode>()) {
      CollectPointerProvenance(sub->a, out);
      CollectPointerProvenance(sub->b, out);
    } else if (const auto *let = expr.as<LetNode>()) {
      CollectPointerProvenance(let->body, out);
    }
    // Intentionally ignore BufferLoadNode: loading a pointer from a pointer
    // table (e.g. T.make_tensor(c_ptrs[idx], ...)) does not alias the table.
  }

  void RecordHandleAlias(const tirx::Var &var, const PrimExpr &value) {
    if (!var.defined() || !var.dtype().is_handle()) {
      return;
    }
    std::vector<const VarNode *> params;
    CollectPointerProvenance(value, &params);
    for (const VarNode *p : params) {
      AddAlias(var.get(), p);
    }
  }

  void MarkDataVar(const VarNode *var, bool mark_read, bool mark_write) {
    auto it = alias_to_params_.find(var);
    if (it == alias_to_params_.end()) {
      return;
    }
    for (const VarNode *p : it->second) {
      if (mark_read) {
        read_params_.insert(p);
      }
      if (mark_write) {
        written_params_.insert(p);
      }
    }
  }

  void MarkPtrArg(const PrimExpr &arg, bool mark_read, bool mark_write) {
    if (const auto *call = arg.as<CallNode>()) {
      if (call->op.same_as(builtin::address_of()) && call->args.size() >= 1U) {
        if (const auto *bl = call->args[0].as<BufferLoadNode>()) {
          MarkDataVar(bl->buffer->data.get(), mark_read, mark_write);
          for (const PrimExpr &idx : bl->indices) {
            this->VisitExpr(idx);
          }
          return;
        }
      } else if (call->op.same_as(tl::access_ptr()) &&
                 call->args.size() == 3U) {
        if (const auto *bl = call->args[0].as<BufferLoadNode>()) {
          const IntImmNode *flag = call->args[2].as<IntImmNode>();
          bool r = mark_read && (!flag || (flag->value & 1) != 0);
          bool w = mark_write && (!flag || (flag->value & 2) != 0);
          MarkDataVar(bl->buffer->data.get(), r, w);
          for (const PrimExpr &idx : bl->indices) {
            this->VisitExpr(idx);
          }
          this->VisitExpr(call->args[1]);
          return;
        }
      } else if (call->op.same_as(builtin::tvm_access_ptr()) &&
                 call->args.size() == 5U) {
        if (const auto *v = call->args[1].as<VarNode>()) {
          const IntImmNode *flag = call->args[4].as<IntImmNode>();
          bool r = mark_read && (!flag || (flag->value & 1) != 0);
          bool w = mark_write && (!flag || (flag->value & 2) != 0);
          MarkDataVar(v, r, w);
          this->VisitExpr(call->args[2]);
          this->VisitExpr(call->args[3]);
          return;
        }
      }
    } else if (const auto *bl = arg.as<BufferLoadNode>()) {
      MarkDataVar(bl->buffer->data.get(), mark_read, mark_write);
      for (const PrimExpr &idx : bl->indices) {
        this->VisitExpr(idx);
      }
      return;
    } else if (const auto *v = arg.as<VarNode>()) {
      MarkDataVar(v, mark_read, mark_write);
      return;
    }
    std::vector<const VarNode *> params;
    CollectPointerProvenance(arg, &params);
    for (const VarNode *p : params) {
      if (mark_read) {
        read_params_.insert(p);
      }
      if (mark_write) {
        written_params_.insert(p);
      }
    }
    VisitHandleAliasValue(arg);
  }

  void VisitHandleAliasValue(const PrimExpr &expr) {
    if (const auto *call = expr.as<CallNode>()) {
      if (call->op.same_as(builtin::address_of()) && call->args.size() >= 1U) {
        if (const auto *bl = call->args[0].as<BufferLoadNode>()) {
          for (const PrimExpr &idx : bl->indices) {
            this->VisitExpr(idx);
          }
          return;
        }
      } else if (call->op.same_as(builtin::reinterpret()) &&
                 call->args.size() >= 1U) {
        VisitHandleAliasValue(call->args[0]);
        return;
      } else if (call->op.same_as(builtin::if_then_else()) &&
                 call->args.size() >= 3U) {
        this->VisitExpr(call->args[0]);
        VisitHandleAliasValue(call->args[1]);
        VisitHandleAliasValue(call->args[2]);
        return;
      }
    } else if (const auto *cast = expr.as<CastNode>()) {
      VisitHandleAliasValue(cast->value);
      return;
    } else if (const auto *sel = expr.as<SelectNode>()) {
      this->VisitExpr(sel->condition);
      VisitHandleAliasValue(sel->true_value);
      VisitHandleAliasValue(sel->false_value);
      return;
    } else if (const auto *add = expr.as<AddNode>()) {
      VisitHandleAliasValue(add->a);
      VisitHandleAliasValue(add->b);
      return;
    } else if (const auto *sub = expr.as<SubNode>()) {
      VisitHandleAliasValue(sub->a);
      VisitHandleAliasValue(sub->b);
      return;
    } else if (const auto *let = expr.as<LetNode>()) {
      if (let->var.defined() && let->var.dtype().is_handle()) {
        VisitHandleAliasValue(let->value);
        RecordHandleAlias(let->var, let->value);
      } else {
        this->VisitExpr(let->value);
      }
      VisitHandleAliasValue(let->body);
      return;
    }
    this->VisitExpr(expr);
  }

  void VisitStmt_(const BindNode *op) final {
    if (op->var.defined() && op->var.dtype().is_handle()) {
      VisitHandleAliasValue(op->value);
      RecordHandleAlias(op->var, op->value);
    } else {
      StmtExprVisitor::VisitStmt_(op);
    }
  }

  void VisitExpr_(const LetNode *op) final {
    if (op->var.defined() && op->var.dtype().is_handle()) {
      VisitHandleAliasValue(op->value);
      RecordHandleAlias(op->var, op->value);
    } else {
      this->VisitExpr(op->value);
    }
    this->VisitExpr(op->body);
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    MarkDataVar(op->buffer->data.get(), /*mark_read=*/false,
                /*mark_write=*/true);
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitExpr_(const BufferLoadNode *op) final {
    MarkDataVar(op->buffer->data.get(), /*mark_read=*/true,
                /*mark_write=*/false);
    StmtExprVisitor::VisitExpr_(op);
  }

  void VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(tl::access_ptr()) && op->args.size() == 3U) {
      MarkPtrArg(ffi::GetRef<PrimExpr>(op), true, true);
      return;
    }
    if (op->op.same_as(builtin::tvm_access_ptr()) && op->args.size() == 5U) {
      MarkPtrArg(ffi::GetRef<PrimExpr>(op), true, true);
      return;
    }
    if (op->op.same_as(builtin::ptx_cp_async()) ||
        op->op.same_as(tl::ptx_cp_async())) {
      if (op->args.size() >= 2U) {
        MarkPtrArg(op->args[0], /*mark_read=*/false, /*mark_write=*/true);
        MarkPtrArg(op->args[1], /*mark_read=*/true, /*mark_write=*/false);
        for (size_t i = 2; i < op->args.size(); ++i) {
          this->VisitExpr(op->args[i]);
        }
        return;
      }
    }
    if (op->op.same_as(tl::__ldg())) {
      if (!op->args.empty()) {
        MarkPtrArg(op->args[0], /*mark_read=*/true, /*mark_write=*/false);
      }
      for (size_t i = 1; i < op->args.size(); ++i) {
        this->VisitExpr(op->args[i]);
      }
      return;
    }
    if (op->op.same_as(builtin::ptx_ldg32()) && op->args.size() >= 3U) {
      this->VisitExpr(op->args[0]);
      this->VisitExpr(op->args[1]);
      MarkPtrArg(op->args[2], /*mark_read=*/true, /*mark_write=*/false);
      for (size_t i = 3; i < op->args.size(); ++i) {
        this->VisitExpr(op->args[i]);
      }
      return;
    }
    if (op->op.same_as(tl::ldg32()) || op->op.same_as(tl::ldg64()) ||
        op->op.same_as(tl::ldg128()) || op->op.same_as(tl::ldg256()) ||
        op->op.same_as(tl::atomic_load_elem_op())) {
      if (!op->args.empty()) {
        MarkPtrArg(op->args[0], /*mark_read=*/true, /*mark_write=*/false);
      }
      for (size_t i = 1; i < op->args.size(); ++i) {
        this->VisitExpr(op->args[i]);
      }
      return;
    }
    if (op->op.same_as(tl::stg32()) || op->op.same_as(tl::stg64()) ||
        op->op.same_as(tl::stg128()) || op->op.same_as(tl::stg256()) ||
        op->op.same_as(tl::atomic_store_elem_op())) {
      if (!op->args.empty()) {
        MarkPtrArg(op->args[0], /*mark_read=*/false, /*mark_write=*/true);
      }
      for (size_t i = 1; i < op->args.size(); ++i) {
        this->VisitExpr(op->args[i]);
      }
      return;
    }
    if (op->op.same_as(tl::atomic_add_elem_op()) ||
        op->op.same_as(tl::atomic_add_ret_elem_op()) ||
        op->op.same_as(tl::atomic_addx2_elem_op()) ||
        op->op.same_as(tl::atomic_addx2_ret_elem_op()) ||
        op->op.same_as(tl::atomic_addx4_elem_op()) ||
        op->op.same_as(tl::atomic_addx4_ret_elem_op()) ||
        op->op.same_as(tl::atomic_or_elem_op()) ||
        op->op.same_as(tl::atomic_max_elem_op()) ||
        op->op.same_as(tl::atomic_max_ret_elem_op()) ||
        op->op.same_as(tl::atomic_min_elem_op()) ||
        op->op.same_as(tl::atomic_min_ret_elem_op())) {
      if (!op->args.empty()) {
        MarkPtrArg(op->args[0], /*mark_read=*/true, /*mark_write=*/true);
      }
      for (size_t i = 1; i < op->args.size(); ++i) {
        this->VisitExpr(op->args[i]);
      }
      return;
    }
    if (op->op.same_as(builtin::call_extern())) {
      for (const PrimExpr &arg : op->args) {
        if (const auto *c = arg.as<CallNode>()) {
          if ((c->op.same_as(tl::access_ptr()) && c->args.size() == 3U) ||
              (c->op.same_as(builtin::tvm_access_ptr()) &&
               c->args.size() == 5U)) {
            MarkPtrArg(arg, /*mark_read=*/true, /*mark_write=*/true);
            continue;
          }
          if (c->op.same_as(builtin::address_of()) && c->args.size() >= 1U) {
            // LowerIntrin rewrites tvm_access_ptr(..., rw_mask) into
            // address_of(...) before CUDA codegen, dropping rw_mask.
            // AnnotateReadOnlyParams runs earlier while rw_mask is intact, so
            // a direct param in tl.readonly_param_indices is provably
            // read-only.
            bool mark_write = true;
            if (const auto *bl = c->args[0].as<BufferLoadNode>()) {
              if (ro_params_.count(bl->buffer->data.get())) {
                mark_write = false;
              }
            }
            MarkPtrArg(arg, /*mark_read=*/true, mark_write);
            continue;
          }
        }
        std::vector<const VarNode *> params;
        CollectPointerProvenance(arg, &params);
        for (const VarNode *p : params) {
          read_params_.insert(p);
          written_params_.insert(p);
        }
        this->VisitExpr(arg);
      }
      return;
    }
    if (op->op.same_as(builtin::address_of())) {
      MarkPtrArg(ffi::GetRef<PrimExpr>(op), /*mark_read=*/true,
                 /*mark_write=*/true);
      return;
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  std::unordered_map<const VarNode *, std::vector<const VarNode *>>
      alias_to_params_;
  std::unordered_set<const VarNode *> ro_params_;
  std::unordered_set<const VarNode *> read_params_;
  std::unordered_set<const VarNode *> written_params_;
};

std::unordered_set<const VarNode *>
CollectNonRestrictParams(const PrimFunc &func) {
  std::unordered_set<const VarNode *> non_restrict;
  if (auto opt =
          func->GetAttr<Array<tirx::Var>>(tl::attr::kNonRestrictParams)) {
    for (const tirx::Var &v : opt.value()) {
      non_restrict.insert(v.get());
    }
  }
  ReadWriteParamCollector collector(func);
  collector(func->body);
  for (const VarNode *v : collector.GetReadWriteParams()) {
    non_restrict.insert(v);
  }
  return non_restrict;
}

} // namespace

void CodeGenTileLangCUDA::PrintFunctionSignature(const String &function_name,
                                                 const PrimFunc &func,
                                                 std::ostream &os) {
  PrintFuncPrefix(os);
  CodeGenC::PrintType(func->ret_type, os);
  CodeGenC::PrintExtraAttrs(func, os);
  bool no_alias = func->HasNonzeroAttr(tirx::attr::kNoAlias);
  // NVCC has issues with __restrict__ on kernel parameters when using PDL
  // (Programmatic Dependent Launch) synchronization. Suppress the annotation
  // when kHasGridSync is set.
  bool has_cuda_pdl_sync = func->HasNonzeroAttr(tl::attr::kHasGridSync);
  std::unordered_set<const VarNode *> non_restrict =
      CollectNonRestrictParams(func);
  // Read-only param indices attribute, if present.
  std::unordered_set<int> ro_param_indices;
  if (auto opt = func->GetAttr<Array<Integer>>("tl.readonly_param_indices")) {
    for (const auto &idx : opt.value()) {
      ro_param_indices.insert(static_cast<int>(Downcast<Integer>(idx)->value));
    }
  }
  os << " " << function_name << "(";
  for (size_t i = 0; i < func->params.size(); ++i) {
    tirx::Var v = func->params[i];
    std::string vid = AllocVarID(v.get());

    if (i > 0) {
      os << ", ";
    }

    if (v.dtype().is_handle()) {
      // work around for grid constant parameters.
      if (auto *ptr = v->type_annotation.as<PointerTypeNode>()) {
        if (ptr->storage_scope == "grid_constant") {
          os << "__grid_constant__ const ";
          CodeGenC::PrintType(ptr->element_type, os);
          os << ' ' << vid;
          continue;
        }
      }

      auto it = alloc_storage_scope_.find(v.get());
      if (it != alloc_storage_scope_.end()) {
        PrintStorageScope(it->second, os);
      }
      // If marked read-only, emit const qualifier before type.
      if (ro_param_indices.count(static_cast<int>(i))) {
        os << "const ";
      }
      CodeGenC::PrintType(GetType(v), os);
      if (auto *ptr = v->type_annotation.as<PointerTypeNode>()) {
        if (auto *prim = ptr->element_type.as<PrimTypeNode>()) {
          RegisterHandleType(v.get(), prim->dtype);
        }
      }

      if (!has_cuda_pdl_sync && no_alias && !non_restrict.count(v.get())) {
        PrintRestrict(v, os);
      }
    } else {
      CodeGenC::PrintType(GetType(v), os);
    }
    os << ' ' << vid;
  }
  os << ")";

  // Register handle data type
  // TODO(tvm-team): consider simply keep type info in the
  // type annotation(via a normalizing rewriting).
  for (const auto &param : func->params) {
    if (auto *ptr = param->type_annotation.as<PointerTypeNode>()) {
      if (auto *prim = ptr->element_type.as<PrimTypeNode>()) {
        RegisterHandleType(param.get(), prim->dtype);
      }
    }
  }
}

void CodeGenTileLangCUDA::AddFunction(const GlobalVar &gvar,
                                      const PrimFunc &f) {
  auto code_block_source = f->GetAttr<String>(tl::attr::kCodeBlockSource);
  if (code_block_source) {
    auto global_symbol = f->GetAttr<String>(tvm::attr::kGlobalSymbol);
    ICHECK(global_symbol) << "CodeGenTileLangCUDA: Expect PrimFunc to have the "
                             "global_symbol attribute";
    if (auto code_block_entry_name =
            f->GetAttr<String>(tl::attr::kCodeBlockEntryName)) {
      ICHECK_EQ(static_cast<std::string>(global_symbol.value()),
                static_cast<std::string>(code_block_entry_name.value()))
          << "T.CUDASourceCodeKernel expects the lowered device global_symbol "
             "to match entry_name";
    }
    // Raw user source: reset this function's anchors, emit one directive for
    // the block, then pass its lines through untouched (a directive inside a
    // macro continuation or string literal would corrupt it).
    this->InitFuncState(f);
    this->BeginRawSource();
    stream << static_cast<std::string>(code_block_source.value()) << "\n\n";
    this->EndRawSource();
    return;
  }

  // If the function has already been forward-declared, this is a
  // no-op.
  CodeGenC::DeclareFunction(gvar, f);
  // clear previous generated state.
  this->InitFuncState(f);
  // reserve keywords
  ReserveKeywordsAsUnique_();

  auto global_symbol = f->GetAttr<String>(tvm::attr::kGlobalSymbol);
  ICHECK(global_symbol)
      << "CodeGenC: Expect PrimFunc to have the global_symbol attribute";
  bool no_alias = f->HasNonzeroAttr(tirx::attr::kNoAlias);
  // NVCC has issues with __restrict__ on kernel parameters when using PDL
  // (Programmatic Dependent Launch) synchronization. Suppress the annotation
  // when kHasGridSync is set.
  bool has_cuda_pdl_sync = f->HasNonzeroAttr(tl::attr::kHasGridSync);
  std::unordered_set<const VarNode *> non_restrict =
      CollectNonRestrictParams(f);
  // Read-only param indices attribute, if present.
  std::unordered_set<int> ro_param_indices;
  if (auto opt = f->GetAttr<Array<Integer>>("tl.readonly_param_indices")) {
    for (const auto &idx : opt.value()) {
      ro_param_indices.insert(static_cast<int>(Downcast<Integer>(idx)->value));
    }
  }

  this->PrintFuncPrefix(stream);
  CodeGenC::PrintType(f->ret_type, stream);
  this->PrintExtraAttrs(f);

  // Record cluster dimensions for usage in threadblock swizzle codegen
  this->cluster_dims = ClusterInfoExtractor().extract(f);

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
      // If marked read-only, emit const qualifier before type.
      if (ro_param_indices.count(static_cast<int>(i))) {
        stream << "const ";
      }
      CodeGenC::PrintType(GetType(v), stream);
      if (auto *ptr = v->type_annotation.as<PointerTypeNode>()) {
        if (auto *prim = ptr->element_type.as<PrimTypeNode>()) {
          RegisterHandleType(v.get(), prim->dtype);
        }
      }

      if (!has_cuda_pdl_sync && no_alias && !non_restrict.count(v.get())) {
        PrintRestrict(v, stream);
      }
    } else {
      CodeGenC::PrintType(GetType(v), stream);
    }
    stream << ' ' << vid;
  }
  stream << ") {\n";
  // Declare curand states for all tl.rng_init calls at function scope.
  // Sync-insertion passes may split the block containing rng_init across
  // __syncthreads(), so a declaration emitted at the call site can go out
  // of scope before later rng_rand / rng_rand_float uses.
  // Emit the function-entry #line before the pre-scan output below.
  this->PreFunctionBody(f);
  rng_state_name_map_.clear();
  tirx::PostOrderVisit(f->body, [this](const ObjectRef &n) {
    const auto *call = n.as<CallNode>();
    if (call == nullptr || !call->op.same_as(tl::rng_init())) {
      return;
    }
    this->need_curand_kernel_h_ = true;
    std::string name = name_supply_->FreshName("__random_generator_state");
    this->stream << "  " << call->args[3].as<StringImmNode>()->value << " "
                 << name << ";\n";
    rng_state_name_map_.emplace(call, std::move(name));
  });
  int func_scope = this->BeginScope();
  this->PrintStmt(f->body);
  this->EndScope(func_scope);
  this->PrintIndent();
  this->stream << "}\n\n";
}

} // namespace codegen
} // namespace tvm
