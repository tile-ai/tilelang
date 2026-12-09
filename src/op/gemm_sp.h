/*!
 * \file tl/op/gemm_sp.h
 * \brief Define gemm_sp operator.
 *
 */

#ifndef TVM_TL_OP_GEMM_SP_H_
#define TVM_TL_OP_GEMM_SP_H_

#include <utility>

#include "gemm.h"
#include "operator.h"
#include "support/check.h"
#include "support/tirx_compat.h"

namespace tvm {

namespace tl {

using namespace tirx;
using namespace ffi;

class GemmSPWarpPolicyNode : public Object {
public:
  mutable int m_warp{0};
  mutable int n_warp{0};
  int policy_type{0};

  TVM_FFI_DECLARE_OBJECT_INFO("tl.GemmSPWarpPolicy", GemmSPWarpPolicyNode,
                              Object);

  static void RegisterReflection() {
    namespace refl = reflection;
    refl::ObjectDef<GemmSPWarpPolicyNode>()
        .def_ro("policy_type", &GemmSPWarpPolicyNode::policy_type)
        .def_ro("m_warp", &GemmSPWarpPolicyNode::m_warp)
        .def_ro("n_warp", &GemmSPWarpPolicyNode::n_warp);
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

class GemmSPWarpPolicy : public ObjectRef {
public:
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NULLABLE(GemmSPWarpPolicy, ObjectRef,
                                             GemmSPWarpPolicyNode);

  explicit GemmSPWarpPolicy(GemmWarpPolicyType policy_type) {
    auto node = make_object<GemmSPWarpPolicyNode>();
    node->policy_type = (int)policy_type;
    data_ = std::move(node);
  }

  explicit GemmSPWarpPolicy(int policy_type) {
    auto node = make_object<GemmSPWarpPolicyNode>();
    node->policy_type = policy_type;
    data_ = std::move(node);
  }

  explicit GemmSPWarpPolicy(int m_warp, int n_warp) {
    auto node = make_object<GemmSPWarpPolicyNode>();
    node->m_warp = m_warp;
    node->n_warp = n_warp;
    node->policy_type = (int)GemmWarpPolicyType::kFree;
    data_ = std::move(node);
  }
};

class GemmSPNode : public TileOperatorNode {
public:
  tirx::TensorVar A{ffi::UnsafeInit{}}, E{ffi::UnsafeInit{}},
      B{ffi::UnsafeInit{}}, C{ffi::UnsafeInit{}};
  // regions for A, E, B, C
  TensorRegion aRegion_{ffi::UnsafeInit{}}, eRegion_{ffi::UnsafeInit{}},
      bRegion_{ffi::UnsafeInit{}}, cRegion_{ffi::UnsafeInit{}};
  bool trans_A{false}, trans_B{false}, trans_E{false};
  int M{0}, N{0}, K{0};
  PrimExpr clear_accum = IntImm::Bool(false);
  int wg_wait = 0;
  bool isWgmma_ = false;
  bool isTcgen05_ = false;
  mutable GemmSPWarpPolicy policy;
  Map<Var, String> dtype_tags_;

  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("tl.GemmSP", GemmSPNode, TileOperatorNode);

  static void RegisterReflection() {
    namespace refl = reflection;
    refl::ObjectDef<GemmSPNode>()
        .def_ro("A", &GemmSPNode::A)
        .def_ro("E", &GemmSPNode::E)
        .def_ro("B", &GemmSPNode::B)
        .def_ro("C", &GemmSPNode::C)
        .def_ro("aRegion", &GemmSPNode::aRegion_)
        .def_ro("eRegion", &GemmSPNode::eRegion_)
        .def_ro("bRegion", &GemmSPNode::bRegion_)
        .def_ro("cRegion", &GemmSPNode::cRegion_)
        .def_ro("trans_A", &GemmSPNode::trans_A)
        .def_ro("trans_B", &GemmSPNode::trans_B)
        .def_ro("trans_E", &GemmSPNode::trans_E)
        .def_ro("M", &GemmSPNode::M)
        .def_ro("N", &GemmSPNode::N)
        .def_ro("K", &GemmSPNode::K)
        .def_ro("clear_accum", &GemmSPNode::clear_accum)
        .def_ro("wg_wait", &GemmSPNode::wg_wait)
        .def_ro("isWgmma", &GemmSPNode::isWgmma_)
        .def_ro("isTcgen05", &GemmSPNode::isTcgen05_)
        .def_ro("policy", &GemmSPNode::policy)
        .def_ro("dtype_tags", &GemmSPNode::dtype_tags_);
  }

  Stmt Lower(const LowerArgs &lower_args,
             AnalyzerContext *analyzer) const override;
  LayoutMap InferLayout(const LayoutInferArgs &layout_args,
                        InferLevel level) const override;
  AccessRegions GetAccessRegions() const override;
  ffi::Array<TensorRegion> GetReadBeforeWriteRegions() const override;

  TileOperator Clone() const override;

  Optional<String> GetDtypeTag(const tirx::TensorVar &buf) const {
    return GetTensorDtypeTag(dtype_tags_, buf);
  }

  // Target-specific GEMM SP instruction key.
  String GetGemmSPInstructionKey(int block_size, Target target) const;

private:
  mutable bool completed_ = false;
};

using GemmSPTargetPredicate = bool (*)(Target target);

struct GemmSPImpl {
  const char *name;
  GemmSPTargetPredicate match_target;

  String (*select_inst)(const GemmSPNode &op, int block_size, Target target);

  std::pair<int, int> (*compute_warp_partition)(
      const GemmSPWarpPolicyNode &policy, int M, int N, int block_size,
      Target target, String gemm_inst);

  bool (*reuse_existing_shared_layout)(String gemm_inst);
};

TL_DLL void RegisterGemmSPImpl(GemmSPImpl impl);

class GemmSP : public TileOperator {
public:
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NULLABLE(GemmSP, TileOperator, GemmSPNode);
  TL_DLL GemmSP(Array<Expr> args, OpAnnotations annotations = OpAnnotations());
  static const Op &Get();
};

} // namespace tl
} // namespace tvm

#endif //  TVM_TL_OP_GEMM_SP_H_
