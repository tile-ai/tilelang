/*!
 * \file tl/op/fill.h
 * \brief Fill operations for tensor initialization
 */

#ifndef TVM_TL_OP_FILL_H_
#define TVM_TL_OP_FILL_H_

#include "operator.h"
#include "parallel.h"
#include "support/check.h"

namespace tvm {
namespace tl {

using namespace tirx;

/// Node class for fill operations
class FillNode : public TileOperatorNode {
public:
  tirx::TensorVar dst{ffi::UnsafeInit{}}; ///< Destination tensor to fill
  PrimExpr value{ffi::UnsafeInit{}};      ///< Value to fill with
  ffi::Array<Range> region;               ///< Region to fill within the tensor
  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("tl.Fill", FillNode, TileOperatorNode);

  Stmt Lower(const LowerArgs &lower_args,
             AnalyzerContext *analyzer) const override;
  LayoutMap InferLayout(const LayoutInferArgs &layout_args,
                        InferLevel level) const override;
  static const Op &Get();

  static void RegisterReflection() {
    namespace refl = tvm::ffi::reflection;
    refl::ObjectDef<FillNode>()
        .def_ro("dst", &FillNode::dst)
        .def_ro("value", &FillNode::value)
        .def_ro("region", &FillNode::region);
  }

  TileOperator Clone() const override;

  /// Create SIMT-style parallel loop for filling
  For MakeSIMTLoop(AnalyzerContext *analyzer) const;
};

using FillTargetPredicate = bool (*)(Target target);

struct FillImpl {
  const char *name;
  FillTargetPredicate match_target;

  Stmt (*lower)(const FillNode &op, const LowerArgs &lower_args,
                AnalyzerContext *analyzer);
};

TL_DLL void RegisterFillImpl(FillImpl impl);

/// Wrapper class for fill operations
class Fill : public TileOperator {
public:
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NULLABLE(Fill, TileOperator, FillNode);
  TL_DLL Fill(ffi::Array<Expr> args,
              OpAnnotations annotations = OpAnnotations());
  static const Op &Get();
};

} // namespace tl
} // namespace tvm

#endif // TVM_TL_OP_FILL_H_
