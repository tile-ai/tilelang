/*!
 * \file tl/ascend/op/copy.h
 * \brief Ascend dialect copy operator.
 *
 * The Ascend frontend emits `tl.tileop.ascend_copy`, whose TLOpBuilder
 * constructs the typed AscendCopyNode below. The Call's annotations map stays
 * the durable IR encoding of every Ascend copy hint; this node is a transient
 * typed view decoded once per parse.
 */

#ifndef TVM_TL_ASCEND_OP_COPY_H_
#define TVM_TL_ASCEND_OP_COPY_H_

#include "../../op/copy.h"

#include <tvm/ir/cow.h>

#include <optional>

namespace tvm {
namespace tl {

/*!
 * \brief Typed Ascend view of a tile copy.
 *
 * Extends the shared CopyNode with typed decodes of the Ascend lowering
 * hints that ride in the Call annotations.
 */
class AscendCopyNode : public CopyNode {
public:
  // Typed views of the Ascend copy hint annotations, decoded once at
  // construction. Deliberately not reflected: the reflected `annotations`
  // map on the base node remains the single durable encoding.
  int nd2nz{0};        // "nd2nz"
  int dual_dst_ctl{0}; // "dual_dst_ctl": L0C->UB dual-destination mode
  int transpose{0};    // "transpose": GM->L1 dn2nz / L1->L0 transpose request
  int data_select{0};  // "data_select": GM->UB hardware right-padding
  // Canonical allocation buffer selected from alloc_l0*_sf's IR binding.
  // Leading indices already include any materialized physical versions.
  ffi::Optional<tirx::TensorVar> mx_sf_data;
  // Backing storage element dtype for decl_tensor T.view aliases (e.g. FP4 view
  // over int8 storage), set by AscendLowerTileOp when known.
  ffi::Optional<PrimType> src_storage_dtype;
  PrimExpr unit_flag_ctl{ffi::UnsafeInit{}}; // "unit_flag_ctrl", defaults to 0
  PrimExpr sub_blockid{ffi::UnsafeInit{}};   // "sub_blockid", defaults to 0
  std::optional<int64_t> l2_cache_ctrl;      // "l2_cache_ctrl"
  ffi::Optional<PrimExpr> l0_pitch;  // "l0_pitch": L0 matrix pitch in fractals
  ffi::Optional<PrimExpr> pad_value; // "pad_value": GM->UB pad fill value

  /*!
   * \brief l2_cache_ctrl with a path-specific default (GM loads default to 0,
   *        UB->GM stores to NOTALLOC_KEEP).
   */
  int L2CacheCtrlOr(int default_value) const {
    return static_cast<int>(l2_cache_ctrl.value_or(default_value));
  }

  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("tl.AscendCopy", AscendCopyNode, CopyNode);

  static void RegisterReflection() {
    ffi::reflection::ObjectDef<AscendCopyNode>();
  }

  AscendCopyNode() = default;
  /*! \brief Copy the base state verbatim; annotation decoding happens in
   *  AscendCopy(const CopyNode &). */
  explicit AscendCopyNode(const CopyNode &base) : CopyNode(base) {}

  Stmt Lower(const LowerArgs &lower_args,
             AnalyzerContext *analyzer) const override;

  LayoutMap InferLayout(const LayoutInferArgs &layout_args,
                        InferLevel level) const override;

protected:
  TileOperator Clone() const override;
};

class AscendCopy : public Copy {
public:
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NULLABLE(AscendCopy, Copy, AscendCopyNode);
  TVM_DEFINE_OBJECT_REF_COW_METHOD(AscendCopyNode);

  /*!
   * \brief Constructor from tl.tileop.ascend_copy call arguments.
   * \param args args[0]/args[1] are the source/destination regions.
   * \param annotations Annotations map from the Call node.
   */
  TL_DLL AscendCopy(Array<Expr> args,
                    OpAnnotations annotations = OpAnnotations());

  /*!
   * \brief Upgrade a base copy into the typed Ascend node.
   *
   * Plain tl.tileop.copy calls synthesized by shared passes (e.g.
   * ReducerPlanAndMaterialize) parse into the base CopyNode; this re-decodes
   * their annotations so both spellings converge on one implementation.
   */
  TL_DLL explicit AscendCopy(const CopyNode &base);

  /*!
   * \brief Get the TVM Op handle for tl.tileop.ascend_copy.
   */
  static const Op &Get();
};

/*!
 * \brief True for calls the Ascend pipeline must treat as tile copies: the
 *        dialect's tl.tileop.ascend_copy plus plain tl.tileop.copy calls
 *        synthesized by shared passes.
 */
TL_DLL bool IsAscendCopyCall(const CallObj *call);

/*!
 * \brief Extract explicit positional `sub_blockid` from an ascend_copy call,
 *        or std::nullopt when the call has no explicit `sub_blockid`.
 */
TL_DLL ffi::Optional<PrimExpr> GetAscendCopySubBlockId(const CallObj *call);

/*!
 * \brief Return a copy of an ascend_copy call with its positional `sub_blockid`
 *        set to \p sub_blockid (preserving any trailing `l0_pitch`).
 */
TL_DLL Call WithAscendCopySubBlockId(const Call &call, PrimExpr sub_blockid);

/*!
 * \brief Return a copy of an ascend_copy call with its positional `l0_pitch`
 *        set to \p l0_pitch (preserving any `sub_blockid`).
 */
TL_DLL Call WithAscendCopyL0Pitch(const Call &call, PrimExpr l0_pitch);

namespace ascend {

// The concrete regions transferred by a local data copy. Pitch is retained
// separately because a destination region can be larger than the transfer.
struct L0CopyRegions {
  TensorRegion source{ffi::UnsafeInit{}};
  TensorRegion destination{ffi::UnsafeInit{}};
  PrimExpr pitch{ffi::UnsafeInit{}};
};

TL_DLL L0CopyRegions GetL1ToL0CopyRegions(const AscendCopyNode &op,
                                          const LayoutMap &layouts,
                                          AnalyzerContext *analyzer);
TL_DLL TensorRegion GetL1ToL0SFSourceRegion(const AscendCopyNode &op,
                                            const LayoutMap &layouts,
                                            AnalyzerContext *analyzer);

} // namespace ascend

} // namespace tl
} // namespace tvm

#endif // TVM_TL_ASCEND_OP_COPY_H_
