/*!
 * \file parallel_to_pto_utils.h
 * \brief Shared read-only analysis helpers for PTO Parallel vectorization.
 *
 * VerifyParallelToPTO consumes these helpers to check the input contract;
 * VectorizeParallelToPTO re-runs the same analysis to build its VMI code.
 * Keeping one implementation guarantees the two passes classify the same
 * access identically.
 */

#ifndef TVM_TL_ASCEND_TRANSFORM_PARALLEL_TO_PTO_UTILS_H_
#define TVM_TL_ASCEND_TRANSFORM_PARALLEL_TO_PTO_UTILS_H_

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/map.h>
#include <tvm/ffi/optional.h>
#include <tvm/ffi/string.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/type.h>
#include <tvm/sym/analyzer.h>
#include <tvm/sym/iter_affine_map.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/type.h>

#include <optional>
#include <set>
#include <string>
#include <variant>
#include <vector>

#include "../../layout/layout.h"
#include "../../op/builtin.h"
#include "../target_utils.h"
#include "ascend/layout/pto_index_analysis.h"
#include "ascend/layout/pto_parallel_layout.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/tirx_compat.h"

namespace tvm {
namespace tl {

using namespace tirx;
using ffi::Array;
using ffi::GetRef;
using ffi::Map;
using ffi::ObjectRef;
using ffi::Optional;

namespace pto {

/*! Explicit legacy SIMD instructions already operate on vector blocks.
 * Their containing Parallel nest retains its pre-VMI treatment. */
bool UsesExplicitSIMD(const Stmt &stmt);

/*!
 * \brief Classification of one buffer access against the lane mapping.
 *
 * The classification describes how the
 * *address* varies over lanes/chunk, not the loaded data.
 */
enum class AccessPattern {
  kUnknown = 0,
  /*! Address = start + lane for lane in [0, L): continuous vector. */
  kContinuous,
  /*! Address independent of lane at the current program point. */
  kLaneUniform,
};

std::string AccessPatternToString(AccessPattern pattern);

/*!
 * \brief Result of the shared single-access analysis.
 *
 * Verify consumes pattern legality; Vectorize additionally consumes the
 * start indices/offset to build tl.access_ptr.
 */
struct MemoryAccess {
  TensorVar buffer{ffi::UnsafeInit{}};
  PrimType elem_dtype{ffi::UnsafeInit{}};
  bool is_write = false;

  /*! Full element offset relative to buffer.data(), incl. elem_offset,
   * version dims, outer coordinates and chunk offset (lane term included).
   */
  PrimExpr data_offset{ffi::UnsafeInit{}};
  /*! indices_after_inverse: buffer indices with the inverse-mapped logical
   * coordinates (lane appears via the lane Var in one index). */
  Array<PrimExpr> indices_after_inverse;
  /*! indices with lane bound to 0: the start element of this vector access.
   */
  Array<PrimExpr> start_indices;
  /*! data_offset with lane bound to 0. */
  PrimExpr start_offset{ffi::UnsafeInit{}};
  AccessPattern pattern = AccessPattern::kUnknown;
};

// PtoAnalysisError, SubstituteVar, ResolveIndexAliases and
// IsSupportedAddressExpr live in pto_index_analysis.h (included above) so
// PTO lane-layout planning and the consumers here share one implementation.

/*!
 * \brief The inverse lane mapping of a 1D PTO parallel loop.
 *
 * For a 1D loop of extent E with lanes L (E % L == 0): the fragment is
 * forward_thread = i % L, forward_index = [i // L]. Its inverse recovers
 *   i = p * L + lane
 * where p is the per-lane chunk position.
 */
struct PtoInverseMapping {
  /*! Lane variable of the enclosing SIMD_VF (analysis placeholder). */
  PrimVar lane_var{ffi::UnsafeInit{}};
  /*! Chunk position variable (per-lane column index). */
  PrimVar chunk_var{ffi::UnsafeInit{}};
  int64_t lanes = 0;
  /*! Logical extent E of the vectorized dimension (the original loop
   * extent, without padding). */
  int64_t logical_extent = 0;
  /*! Padded extent P = ceil(E / L) * L of the fragment input space on the
   * vectorized dimension. E == P for divisible extents. */
  int64_t padded_extent = 0;
  /*! Chunk count Q = P / L — the per-row chunk range of the vectorized
   * dimension (never the global position K*Q). */
  int64_t chunk_count = 0;
  /*! Tail lanes E % L (0 when E is divisible by L). */
  int64_t tail_lanes = 0;
  /*! Inverse expression of the vectorized coordinate:
   * logical index = chunk * L + lane. */
  PrimExpr index_expr{ffi::UnsafeInit{}};

  // ------------------------------------------------------------------
  // 2D units. A 2D unit is a two-layer adjacent
  // Parallel nest; the layout annotation sits on the outermost For and
  // the Fragment input coordinates stay (i, j) regardless of which
  // dimension is vectorized.
  // ------------------------------------------------------------------
  /*! True when the unit is a 2D nest. */
  bool is_2d = false;
  /*! Original loop vars of the nest (i = outer, j = inner). */
  PrimVar outer_var{ffi::UnsafeInit{}};
  PrimVar inner_var{ffi::UnsafeInit{}};
  /*! Extents of the two iterations (i and j). */
  int64_t outer_extent = 0;
  int64_t inner_extent = 0;
  /*! Vectorized dimension: true selects the inner (j) dim. */
  bool select_inner = true;

  /*! The loop variable substituted into addresses (the vectorized one). */
  const VarObj *vector_var() const {
    if (!is_2d) {
      return nullptr; // 1D: the caller passes the single loop var
    }
    return select_inner ? inner_var.get() : outer_var.get();
  }
  /*! The loop variable kept as a serial loop (2D only). */
  const VarObj *serial_var() const {
    if (!is_2d) {
      return nullptr;
    }
    return select_inner ? outer_var.get() : inner_var.get();
  }
};

/*! Invert the pto_parallel_loop_layout fragment of a Parallel unit.
 * Accepts a 1D Parallel For, or the outermost For of a two-layer adjacent
 * Parallel nest (2D). Throws PtoAnalysisError when the fragment is
 * missing, has an unsupported shape, or cannot be inverted. */
PtoInverseMapping InvertPtoLaneLayout(const For &loop);

/*! Classify one buffer access (load or store indices) against the inverse
 * mapping. \p indices are the buffer indices in the original loop body
 * expressed over the loop variable; \p loop_var is the original parallel
 * loop variable. \p bind_env maps Bind vars in scope to their defining
 * expressions so index aliases are resolved before classification
 * pass an empty map when no binds are in scope. */
MemoryAccess AnalyzeBufferAccess(const TensorVar &buffer,
                                 const Array<PrimExpr> &indices, bool is_write,
                                 const PrimVar &loop_var,
                                 const PtoInverseMapping &mapping,
                                 AnalyzerContext *analyzer,
                                 const Map<Var, PrimExpr> &bind_env = {});

/*! Check whether a dtype is supported by the unified element
 * addressing convention: the buffer element dtype itself must not carry
 * vector lanes and must not be a packed sub-byte type (FP4 etc.). */
bool IsSupportedElementDType(PrimType dtype);

/*! The two FP8 element types the conversion matrix supports: float8_e4m3fn and
 * float8_e5m2. */
bool IsSupportedFloat8(PrimType dtype);

/*! Value category of one value-Cast position. */
enum class CastValueKind {
  kScalar,
  kVectorVmi,
};

/*! Per-Cast planning context. */
struct CastContext {
  CastValueKind value_kind = CastValueKind::kScalar;
  int64_t logical_lanes = 1;
};

/*! Scalar value-Cast plan: either keep the input (identity) or rebuild an
 * ordinary scalar Cast with the validated annotations and the original loc. */
enum class ScalarCastAction {
  kKeepInput,
  kRebuildCast,
};

struct ScalarCastPlan {
  ScalarCastAction action = ScalarCastAction::kKeepInput;
  /*! Validated annotations to carry onto the rebuilt tl.cast call.
   * Attributes that are proven to match the existing scalar lowering are
   * normalized away, so this map is empty for the currently admitted
   * directions. */
  ffi::Map<ffi::String, ffi::Any> annotations;
};

/*! One ordered vector conversion action. */
enum class VectorCastOp {
  kIntegerExtend,
  kIntegerReinterpret,
  kIntegerTruncate,
  kNonIntegerConvert,
};

struct VectorCastStep {
  VectorCastOp op = VectorCastOp::kIntegerExtend;
  PrimType from{ffi::UnsafeInit{}};
  PrimType to{ffi::UnsafeInit{}};
  std::string rounding;
  std::string saturate;
};

struct VectorCastPlan {
  std::vector<VectorCastStep> steps;
};

using CastPlan = std::variant<ScalarCastPlan, VectorCastPlan>;

bool IsSupportedVectorUnaryOp(const std::string &tirx_op, PrimType dtype);
bool IsSupportedVectorBinaryOp(const std::string &vmi_op, PrimType dtype);
bool ContainsRuntimeValue(const PrimExpr &expr);
bool IsFloatFamily(PrimType dtype);

/*! Read-only lane-use classification of a value expression. */
enum class LaneUse {
  kUniform, ///< stays scalar under the current conversion rules
  kVarying, ///< needs a vector value (incl. the loop index as a value)
  kUnknown, ///< cannot analyze; caller must reject with the reason
};

std::string LaneUseToString(LaneUse use);

struct LaneUseContext {
  PrimVar loop_var{ffi::UnsafeInit{}};
  /*! In a 2D unit the coordinate of the non-vectorized dimension
   * is a uniform scalar at the program point. Unset for 1D. */
  Optional<PrimVar> serial_var;
  PtoInverseMapping mapping;
  AnalyzerContext *analyzer = nullptr;
  Map<Var, PrimExpr> bind_env;
  Map<Var, IntImm> classified; // bind var -> 0 uniform / 1 varying
  std::set<const VarObj *> external_defs;
  std::set<const VarObj *> visiting;
  int budget = 256;
};

LaneUse AnalyzeLaneUse(const PrimExpr &expr, LaneUseContext *ctx,
                       std::string *reason);

LaneUse AnalyzeLaneUseMeta(const PrimExpr &expr, LaneUseContext *ctx,
                           std::string *reason);

/*! Decide the conversion plan for a value Cast (`prim::CastObj` or
 *  `CallObj(tl::tl_cast_op())`). */
Optional<CastPlan> PlanValueCast(const prim::CastObj *cast,
                                 const CastContext &context,
                                 std::string *reason = nullptr);
Optional<CastPlan> PlanValueCast(const CallObj *call,
                                 const CastContext &context,
                                 std::string *reason = nullptr);
Optional<CastPlan> PlanValueCast(const PrimExpr &expr,
                                 const CastContext &context,
                                 std::string *reason = nullptr);

/*! Check whether an expression only uses nodes from the supported whitelist. */
std::optional<std::string> FindUnsupportedExprNode(const PrimExpr &expr);

/*! Result of scanning a SIMD_VF region for parallel units. */
struct PtoRegionScan {
  std::vector<For> units;
  bool has_unsupported_wrapper = false;
  std::string issue;
  bool has_any_parallel = false;
};

/*! Scan a SIMD_VF region body (including any tl.simdvf_scope wrapper) for
 *  parallel units. */
PtoRegionScan ScanPtoRegion(const Stmt &region);

} // namespace pto
} // namespace tl
} // namespace tvm

#endif // TVM_TL_ASCEND_TRANSFORM_PARALLEL_TO_PTO_UTILS_H_
