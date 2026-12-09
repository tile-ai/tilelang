/*!
 * \file tl/op/reducer.h
 * \brief Reducer v2 first-class ops: reducer_init / reducer_update /
 *        finalize_reducer_v2.
 */

#ifndef TVM_TL_OP_REDUCER_H_
#define TVM_TL_OP_REDUCER_H_

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <tvm/sym/iter_affine_map.h>

#include "operator.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/tl_export.h"

namespace tvm {
namespace tl {

using namespace tirx;

namespace attr {
/*! \brief Block annotation: Map<Var, Map<String, Any>> with the key
 *  "op" (String: sum/max/min/bitand/bitor/bitxor). */
constexpr const char *kReducerInfoV2 = "reducer_info_v2";
/*! \brief Legacy (v1) Block annotation emitted by
 *  `alloc_reducer(replication=...)`: Map<Var, Map<String, String>> with keys
 *  "op" and "rep". */
constexpr const char *kReducerInfo = "reducer_info";
/*! \brief Statement marker on a combine store inside a T.Parallel loop:
 *  the side effect must execute once per logical iteration. */
constexpr const char *kParallelMultiplicity = "tl.parallel_multiplicity";
} // namespace attr

/*! \brief Combine op kinds supported by reducer v2. The bitwise ops require
 *  an integer dtype (checked when their identity is materialized). */
enum class ReducerV2OpType : int {
  kSum = 0,
  kMax = 1,
  kMin = 2,
  kBitAnd = 3,
  kBitOr = 4,
  kBitXor = 5,
};

/*! \brief Parse a reducer combine-op string
 *  ("sum"/"max"/"min"/"bitand"/"bitor"/"bitxor"). */
TL_DLL ReducerV2OpType ParseReducerV2OpType(const ffi::String &op_str);

/*! \brief Identity element of a combine op for the given dtype. */
TL_DLL PrimExpr ReducerV2Identity(ReducerV2OpType op, PrimType dtype);

/*! \brief combine(lhs, rhs) expression for a combine op. */
TL_DLL PrimExpr ReducerV2Combine(ReducerV2OpType op, const PrimExpr &lhs,
                                 const PrimExpr &rhs);

/*! \brief True if `buffer` lives in the virtual `local.reducer` scope. */
inline bool IsReducerV2Buffer(const tirx::TensorVar &buffer) {
  return buffer.scope().name() == "local.reducer";
}

/*! \brief A contribution is replica-safe when every physical execution of
 *  the same logical iteration computes the same value. */
TL_DLL bool ValueIsReplicaSafe(const PrimExpr &value);

/*! \brief Result of analyzing one reducer_update site against the reducer's
 *  logical shape and participant thread space. */
struct ReducerSiteAnalysis {
  bool narrow_eligible = false;
  std::string reason;
  Fragment induced;
  int64_t combine_size{1};
  std::vector<std::pair<int, int>> steps;
  std::vector<bool> is_output_dim;
  ffi::Optional<sym::IterSumExpr> iter_sum;
};

/*! \brief Analyze one reducer_update site: derive the induced partial
 *  layout and run every per-site narrow-plan proof. */
TL_DLL ReducerSiteAnalysis
AnalyzeReducerUpdateSite(const ReducerUpdateSiteHint &site,
                         const ffi::Array<PrimExpr> &reducer_shape,
                         int64_t thread_extent, int64_t thread_min,
                         AnalyzerContext *analyzer);

/// T.reducer_init(acc, init=None): open the epoch.
class ReducerInitOpNode : public TileOperatorNode {
public:
  tirx::TensorVar reducer{ffi::UnsafeInit{}};
  ffi::Optional<PrimExpr> seed; ///< logical starting value (args[1])
  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("tl.ReducerInitOp", ReducerInitOpNode,
                                    TileOperatorNode);

  Stmt Lower(const LowerArgs &lower_args,
             AnalyzerContext *analyzer) const override;
  LayoutMap InferLayout(const LayoutInferArgs &layout_args,
                        InferLevel level) const override;
  TileOperator Clone() const override;
  static const Op &Get();

  static void RegisterReflection() {
    namespace refl = tvm::ffi::reflection;
    refl::ObjectDef<ReducerInitOpNode>()
        .def_ro("reducer", &ReducerInitOpNode::reducer)
        .def_ro("seed", &ReducerInitOpNode::seed);
  }
};

class ReducerInitOp : public TileOperator {
public:
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NULLABLE(ReducerInitOp, TileOperator,
                                             ReducerInitOpNode);
  TL_DLL ReducerInitOp(ffi::Array<Expr> args,
                       OpAnnotations annotations = OpAnnotations());
  static const Op &Get();
};

/// tl.reducer_update(acc[indices], value): contribute `value` to the logical
/// output selected by `indices`, exactly once per dynamic logical iteration.
TL_DLL const Op &reducer_update();

/*! \brief Parsed form of a tl.reducer_update call. */
struct ReducerUpdateArgs {
  tirx::TensorVar reducer{ffi::UnsafeInit{}};
  ffi::Array<PrimExpr> indices; ///< logical output indices
  PrimExpr value{ffi::UnsafeInit{}}; ///< contribution expression
};

/*! \brief Parse and validate a tl.reducer_update call. */
TL_DLL ReducerUpdateArgs ParseReducerUpdate(const CallObj *call);

/// T.finalize_reducer(acc, dst): complete the epoch's cross-participant
/// communication and write the logical result into the independent
/// destination fragment.
class FinalizeReducerV2OpNode : public TileOperatorNode {
public:
  tirx::TensorVar reducer{ffi::UnsafeInit{}};
  tirx::TensorVar dst{ffi::UnsafeInit{}};
  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("tl.FinalizeReducerV2Op",
                                    FinalizeReducerV2OpNode, TileOperatorNode);

  Stmt Lower(const LowerArgs &lower_args,
             AnalyzerContext *analyzer) const override;
  LayoutMap InferLayout(const LayoutInferArgs &layout_args,
                        InferLevel level) const override;
  TileOperator Clone() const override;
  static const Op &Get();

  static Fragment FallbackDstLayout(const tirx::TensorVar &dst,
                                    const Range &thread_bounds);

  static bool CanSteerDst(const tirx::TensorVar &reducer,
                          const tirx::TensorVar &dst,
                          const Range &thread_bounds,
                          AnalyzerContext *analyzer);

  static void RegisterReflection() {
    namespace refl = tvm::ffi::reflection;
    refl::ObjectDef<FinalizeReducerV2OpNode>()
        .def_ro("reducer", &FinalizeReducerV2OpNode::reducer)
        .def_ro("dst", &FinalizeReducerV2OpNode::dst);
  }
};

class FinalizeReducerV2Op : public TileOperator {
public:
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NULLABLE(FinalizeReducerV2Op, TileOperator,
                                             FinalizeReducerV2OpNode);
  TL_DLL
  FinalizeReducerV2Op(ffi::Array<Expr> args,
                      OpAnnotations annotations = OpAnnotations());
  static const Op &Get();
};

/// tl.finalize_reducer: the MATERIALIZED collective emitted by
/// ReducerPlanAndMaterialize (not user-facing).
class FinalizeReducerOpNode : public TileOperatorNode {
public:
  tirx::TensorVar reducer{ffi::UnsafeInit{}};
  ReducerV2OpType op{ReducerV2OpType::kSum};
  int batch{1};
  bool explicit_plan{false};
  ffi::Array<int64_t> plan_steps;
  ffi::Optional<PrimExpr> seed;

  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("tl.FinalizeReducerOp",
                                    FinalizeReducerOpNode, TileOperatorNode);

  static void RegisterReflection() {
    namespace refl = tvm::ffi::reflection;
    refl::ObjectDef<FinalizeReducerOpNode>()
        .def_ro("reducer", &FinalizeReducerOpNode::reducer)
        .def_ro("op", &FinalizeReducerOpNode::op)
        .def_ro("batch", &FinalizeReducerOpNode::batch)
        .def_ro("explicit_plan", &FinalizeReducerOpNode::explicit_plan)
        .def_ro("plan_steps", &FinalizeReducerOpNode::plan_steps)
        .def_ro("seed", &FinalizeReducerOpNode::seed);
  }

  Stmt Lower(const LowerArgs &lower_args,
             AnalyzerContext *analyzer) const override;
  LayoutMap InferLayout(const LayoutInferArgs &layout_args,
                        InferLevel level) const override;
  static const Op &Get();
  TileOperator Clone() const override;
};

using FinalizeReducerTargetPredicate = bool (*)(Target target);

struct FinalizeReducerImpl {
  const char *name;
  FinalizeReducerTargetPredicate match_target;

  Stmt (*lower)(const FinalizeReducerOpNode &op, const LowerArgs &lower_args,
                AnalyzerContext *analyzer);
};

TL_DLL void RegisterFinalizeReducerImpl(FinalizeReducerImpl impl);

class FinalizeReducerOp : public TileOperator {
public:
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NULLABLE(FinalizeReducerOp, TileOperator,
                                             FinalizeReducerOpNode);
  TL_DLL FinalizeReducerOp(ffi::Array<Expr> args,
                           OpAnnotations annotations = OpAnnotations());
  static const Op &Get();
};

} // namespace tl
} // namespace tvm

#endif // TVM_TL_OP_REDUCER_H_
