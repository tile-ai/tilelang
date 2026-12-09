/*!
 * \file tl/op/copy.h
 * \brief Copy operations
 */

#ifndef TVM_TL_OP_COPY_H_
#define TVM_TL_OP_COPY_H_

#include <utility>

#include "builtin.h"
#include "operator.h"
#include "parallel.h"
#include "support/check.h"

namespace tvm {
namespace tl {
using namespace tirx;
using namespace ffi;

class CopyNode : public TileOperatorNode {
public:
  tirx::TensorVar src{ffi::UnsafeInit{}},
      dst{ffi::UnsafeInit{}};        // Source and destination tensors
  Array<Range> src_range, dst_range; // Ranges for each dimension in src and dst
  Optional<PrimExpr> dst_block;      // Destination block index for cluster copy
  // Annotated source OOB fallback value resolved from the enclosing block.
  Optional<PrimExpr> src_oob_safe_value;
  // Scheme A dtype tags for src and dst (populated from kDtypeTagsAttr on the
  // enclosing block).
  Optional<String> src_dtype_tag;
  Optional<String> dst_dtype_tag;
  OpAnnotations annotations; // Backend/pass-specific annotations.
  // Common SIMT annotation keys:
  //   - "coalesced_width": IntImm, width for coalesced memory access.
  //   - "dst_block": PrimExpr, destination CTA rank for cluster copy.
  //   - attr::kParallelLoopLayout ("parallel_loop_layout"): Fragment, loop
  //     layout hint applied to the outermost generated parallel loop of this
  //     copy's SIMT loop nest.

  mutable ParallelOp par_op_; // Optional associated parallelization operator

  // Non-final so dialects can extend the copy with typed backend state
  // (e.g. AscendCopyNode in src/ascend/op/copy.h).
  TVM_FFI_DECLARE_OBJECT_INFO("tl.Copy", CopyNode, TileOperatorNode);

  static void RegisterReflection() {
    namespace refl = reflection;
    refl::ObjectDef<CopyNode>()
        .def_ro("src", &CopyNode::src)
        .def_ro("dst", &CopyNode::dst)
        .def_ro("src_range", &CopyNode::src_range)
        .def_ro("dst_range", &CopyNode::dst_range)
        .def_ro("dst_block", &CopyNode::dst_block)
        .def_ro("src_oob_safe_value", &CopyNode::src_oob_safe_value)
        .def_ro("src_dtype_tag", &CopyNode::src_dtype_tag)
        .def_ro("dst_dtype_tag", &CopyNode::dst_dtype_tag)
        .def_ro("annotations", &CopyNode::annotations);
  }

  /*!
   * \brief Lower the copy operator to a TIR statement.
   */
  Stmt Lower(const LowerArgs &lower_args,
             AnalyzerContext *analyzer) const override;

  /*!
   * \brief Infer buffer layouts after applying this operator.
   */
  LayoutMap InferLayout(const LayoutInferArgs &layout_args,
                        InferLevel level) const override;

  /*!
   * \brief Infer layout through the generated SIMT copy loop.
   */
  LayoutMap InferSIMTLayout(const LayoutInferArgs &layout_args,
                            InferLevel level) const;

  /*!
   * \brief Generate SIMT (thread-level) loop for copying.
   */
  For MakeSIMTLoop(AnalyzerContext *analyzer,
                   const Map<Var, String> &dtype_tags = {}) const;

  /*!
   * \brief Create iterator variables for multi-dimensional copy loops.
   */
  LoopVarRanges MakeIterVars() const;

  /*!
   * \brief Calculate source or destination indices from iteration vars.
   * \param ivs      Iterator variables from MakeIterVars().
   * \param src_dst  0 = make source indices, 1 = make destination indices.
   */
  Array<PrimExpr> MakeIndices(const LoopVarRanges &ivs, int src_dst) const;

  /*!
   * \brief Construct the boundary predicate for valid copy (to avoid OOB).
   */
  Optional<PrimExpr> MakePredicate(AnalyzerContext *analyzer,
                                   const LoopVarRanges &ivs,
                                   Array<PrimExpr> extents, int src_dst) const;

  TileOperator Clone() const override;
};

using CopyTargetPredicate = bool (*)(Target target);

struct CopyImpl {
  const char *name;
  CopyTargetPredicate match_target;
  int priority;

  LayoutMap (*infer_layout)(const CopyNode &op,
                            const LayoutInferArgs &layout_args,
                            InferLevel level);

  Stmt (*lower)(const CopyNode &op, const LowerArgs &lower_args,
                AnalyzerContext *analyzer);
};

TL_DLL void RegisterCopyImpl(CopyImpl impl);

TL_DLL Stmt LowerNormalCopy(const CopyNode &op, const LowerArgs &lower_args,
                            AnalyzerContext *analyzer);

class Copy : public TileOperator {
public:
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NULLABLE(Copy, TileOperator, CopyNode);

  /*!
   * \brief Constructor.
   * \param args  Expression arguments for the copy.
   * \param annotations  Annotations map from the Call node.
   */
  TL_DLL Copy(Array<Expr> args, OpAnnotations annotations = OpAnnotations());

  /*!
   * \brief Get the TVM Op handle corresponding to this Copy op.
   */
  static const Op &Get();
};

/*!
 * \brief Special operator for Im2Col transformation.
 */
class Im2ColOpNode : public TileOperatorNode {
public:
  TensorRegion srcRegion_{ffi::UnsafeInit{}}, dstRegion_{ffi::UnsafeInit{}};
  tirx::TensorVar src_{ffi::UnsafeInit{}},
      dst_{ffi::UnsafeInit{}}; // Source (input feature map) and destination
  int stride_{0};              // Stride for convolution
  int padding_{0};             // Padding amount
  int dilation_{0};            // Dilation factor
  int kernel_{0};              // Kernel size
  int eviction_policy_ = 0;    // Cache eviction policy (annotation)
  PrimExpr nhw_step_{ffi::UnsafeInit{}}; // Step size in NHW dimensions
  PrimExpr c_step_{ffi::UnsafeInit{}};   // Step size in channel dimension
  OpAnnotations annotations_;            // Annotations from Call node

  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("tl.Im2Col", Im2ColOpNode,
                                    TileOperatorNode);

  static void RegisterReflection() {
    namespace refl = reflection;
    refl::ObjectDef<Im2ColOpNode>()
        .def_ro("srcRegion", &Im2ColOpNode::srcRegion_)
        .def_ro("dstRegion", &Im2ColOpNode::dstRegion_)
        .def_ro("src", &Im2ColOpNode::src_)
        .def_ro("dst", &Im2ColOpNode::dst_)
        .def_ro("stride", &Im2ColOpNode::stride_)
        .def_ro("padding", &Im2ColOpNode::padding_)
        .def_ro("dilation", &Im2ColOpNode::dilation_)
        .def_ro("kernel", &Im2ColOpNode::kernel_)
        .def_ro("eviction_policy", &Im2ColOpNode::eviction_policy_);
  }

  Stmt Lower(const LowerArgs &lower_args,
             AnalyzerContext *analyzer) const override;

  LayoutMap InferLayout(const LayoutInferArgs &layout_args,
                        InferLevel level) const override;

  static const Op &Get();
  TileOperator Clone() const override;
};

struct Im2ColImpl {
  const char *name;
  CopyTargetPredicate match_target;
  int priority;

  Stmt (*lower)(const Im2ColOpNode &op, const LowerArgs &lower_args,
                AnalyzerContext *analyzer);
};

TL_DLL void RegisterIm2ColImpl(Im2ColImpl impl);

class Im2ColOp : public TileOperator {
public:
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NULLABLE(Im2ColOp, TileOperator,
                                             Im2ColOpNode);
  TL_DLL
  Im2ColOp(Array<Expr> args, OpAnnotations annotations = OpAnnotations());
  static const Op &Get();
};

} // namespace tl
} // namespace tvm

#endif // TVM_TL_OP_COPY_H_
