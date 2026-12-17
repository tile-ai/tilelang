/*!
 * \file tl/op/gemm.h
 * \brief Define gemm operator.
 *
 */

#ifndef TVM_TL_OP_GEMM_H_
#define TVM_TL_OP_GEMM_H_

#include <utility>

#include "op/tl_ops.h"
#include "operator.h"
#include "support/check.h"

namespace tvm {

namespace tl {

using namespace tirx;
using namespace ffi;

enum class GemmWarpPolicyType : uint8_t {
  kSquare = 0,
  kFullRow = 1,
  kFullCol = 2,
  kFree = 3,
};

/// Convert GemmWarpPolicyType enum to string for debugging
inline const char *GemmWarpPolicyTypeToString(GemmWarpPolicyType type) {
  switch (type) {
  case GemmWarpPolicyType::kSquare:
    return "Square";
  case GemmWarpPolicyType::kFullRow:
    return "FullRow";
  case GemmWarpPolicyType::kFullCol:
    return "FullCol";
  case GemmWarpPolicyType::kFree:
    return "Free";
  default:
    return "Unknown";
  }
}

class GemmWarpPolicyNode : public Object {
public:
  mutable int m_warp{0};
  mutable int n_warp{0};
  int policy_type{0};

  TVM_FFI_DECLARE_OBJECT_INFO("tl.GemmWarpPolicy", GemmWarpPolicyNode, Object);

  static void RegisterReflection() {
    namespace refl = reflection;
    refl::ObjectDef<GemmWarpPolicyNode>()
        .def_ro("policy_type", &GemmWarpPolicyNode::policy_type)
        .def_ro("m_warp", &GemmWarpPolicyNode::m_warp)
        .def_ro("n_warp", &GemmWarpPolicyNode::n_warp);
  }

  std::pair<int, int> ComputeWarpPartition(int M, int N, int block_size,
                                           Target target,
                                           String gemm_inst) const;

  bool IsSquare() const {
    return policy_type == int(GemmWarpPolicyType::kSquare);
  }
  bool IsFullRow() const {
    return policy_type == int(GemmWarpPolicyType::kFullRow);
  }
  bool IsFullCol() const {
    return policy_type == int(GemmWarpPolicyType::kFullCol);
  }
  bool IsFree() const { return policy_type == int(GemmWarpPolicyType::kFree); }
};

class GemmWarpPolicy : public ObjectRef {
public:
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NULLABLE(GemmWarpPolicy, ObjectRef,
                                             GemmWarpPolicyNode);

  explicit GemmWarpPolicy(GemmWarpPolicyType policy_type) {
    auto node = make_object<GemmWarpPolicyNode>();
    node->policy_type = (int)policy_type;
    data_ = std::move(node);
  }

  explicit GemmWarpPolicy(int policy_type) {
    auto node = make_object<GemmWarpPolicyNode>();
    node->policy_type = policy_type;
    data_ = std::move(node);
  }

  explicit GemmWarpPolicy(int m_warp, int n_warp) {
    auto node = make_object<GemmWarpPolicyNode>();
    node->m_warp = m_warp;
    node->n_warp = n_warp;
    node->policy_type = (int)GemmWarpPolicyType::kFree;
    data_ = std::move(node);
  }
};

class GemmNode : public TileOperatorNode {
public:
  tirx::TensorVar a_{ffi::UnsafeInit{}}, b_{ffi::UnsafeInit{}},
      c_{ffi::UnsafeInit{}};
  // TensorRegion for A, B and C
  TensorRegion aRegion_{ffi::UnsafeInit{}}, bRegion_{ffi::UnsafeInit{}},
      cRegion_{ffi::UnsafeInit{}};
  bool transA_{false}, transB_{false};
  int m_{0}, n_{0}, k_{0};
  PrimExpr clearAccum_ = IntImm::Bool(false);
  Optional<TensorLoad> mbar_; // mbar is optional, only used for TCGEN5MMA
  Optional<PrimExpr> mbarPhase_;
  Optional<PrimExpr> unitFlagCtrl_;
  Array<PrimExpr> cCoords_;
  // k_pack please ref to bitblas/tl/mfma_macro_generator.py::k_pack
  // only will be enabled under cdna mfma instructions
  int kPack_ = 1;
  int wgWait_ = 0;
  bool isWgmma_ = false;
  bool isTcgen05_ = false;
  mutable GemmWarpPolicy policy_;
  OpAnnotations annotations_;
  // Logical dtype tags (e.g. "tfloat32", "float4_e2m1_unpacked") keyed by
  // TensorVar, propagated from block annotations or LowerArgs/LayoutInferArgs.
  Map<Var, String> dtype_tags_;

  TVM_FFI_DECLARE_OBJECT_INFO("tl.Gemm", GemmNode, TileOperatorNode);

  static void RegisterReflection() {
    namespace refl = reflection;
    refl::ObjectDef<GemmNode>()
        .def_ro("a", &GemmNode::a_)
        .def_ro("b", &GemmNode::b_)
        .def_ro("c", &GemmNode::c_)
        .def_ro("aRegion", &GemmNode::aRegion_)
        .def_ro("bRegion", &GemmNode::bRegion_)
        .def_ro("cRegion", &GemmNode::cRegion_)
        .def_ro("transA", &GemmNode::transA_)
        .def_ro("transB", &GemmNode::transB_)
        .def_ro("m", &GemmNode::m_)
        .def_ro("n", &GemmNode::n_)
        .def_ro("k", &GemmNode::k_)
        .def_ro("clearAccum", &GemmNode::clearAccum_)
        .def_ro("mbar", &GemmNode::mbar_)
        .def_ro("unitFlagCtrl", &GemmNode::unitFlagCtrl_)
        .def_ro("cCoords", &GemmNode::cCoords_)
        .def_ro("kPack", &GemmNode::kPack_)
        .def_ro("wgWait", &GemmNode::wgWait_)
        .def_ro("isWgmma", &GemmNode::isWgmma_)
        .def_ro("isTcgen05", &GemmNode::isTcgen05_)
        .def_ro("policy", &GemmNode::policy_)
        .def_ro("annotations", &GemmNode::annotations_)
        .def_ro("dtype_tags", &GemmNode::dtype_tags_);
  }

  Stmt Lower(const LowerArgs &lower_args,
             AnalyzerContext *analyzer) const override;
  LayoutMap InferLayout(const LayoutInferArgs &layout_args,
                        InferLevel level) const override;
  AccessRegions GetAccessRegions() const override;
  ffi::Array<TensorRegion> GetReadBeforeWriteRegions() const override;

  TileOperator Clone() const override;

  // Query logical dtype tag for an operand tensor.
  Optional<String> GetDtypeTag(const tirx::TensorVar &buf) const {
    return GetTensorDtypeTag(dtype_tags_, buf);
  }

  // Target-specific GEMM instruction key.
  virtual String GetGemmInstructionKey(int block_size, Target target) const;

  // Parse the 13 positional slots shared by every GEMM flavour
  // (see the protocol documented at Gemm::Gemm) into `node`. Shared by the
  // constructors of every GEMM flavour.
  static void InitFromDenseArgs(GemmNode *node, const Array<Expr> &args,
                                const OpAnnotations &annotations);

private:
  mutable bool completed_ = false;
};

using GemmTargetPredicate = bool (*)(Target target);

class Gemm;

struct GemmImpl {
  const char *name;
  GemmTargetPredicate match_target;

  String (*select_inst)(const GemmNode &op, int block_size, Target target);

  std::pair<int, int> (*compute_warp_partition)(
      const GemmWarpPolicyNode &policy, int M, int N, int block_size,
      Target target, String gemm_inst);

  // Validate the actual operand layout before suppressing an inferred layout.
  bool (*reuse_existing_shared_layout)(String gemm_inst, const Gemm &op,
                                       const tirx::TensorVar &buffer,
                                       const Layout &layout,
                                       const Target &target);
};

TL_DLL void RegisterGemmImpl(GemmImpl impl);

/*! \brief Resolve the shared backend implementation for the GEMM family. */
TL_DLL const GemmImpl &ResolveGemmImpl(const Target &target);

class Gemm : public TileOperator {
public:
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NULLABLE(Gemm, TileOperator, GemmNode);
  TL_DLL Gemm(Array<Expr> args, OpAnnotations annotations = OpAnnotations());
  static const Op &Get();
};

} // namespace tl
} // namespace tvm

#endif //  TVM_TL_OP_GEMM_H_
