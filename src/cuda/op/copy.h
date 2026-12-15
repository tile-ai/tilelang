/*!
 * \file tl/cuda/op/copy.h
 * \brief CUDA copy instruction classification helpers.
 */

#ifndef TVM_TL_BACKEND_CUDA_OP_COPY_H_
#define TVM_TL_BACKEND_CUDA_OP_COPY_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "../../op/copy.h"
#include "cuda/op/tma_layout.h"
#include "layout/cute_layout.h"
#include "op/operator.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "support/tl_export.h"

namespace tvm {
namespace tl {
namespace cuda {

using namespace tirx;
using namespace ffi;

enum class CopyInst : uint8_t {
  kNormal = 0,
  kLDSM = 1,
  kSTSM = 2,
  kBulkLoad = 3,
  kBulkStore = 4,
  kCPAsync = 5,
  kBulkLoad1D = 6,
  kBulkStore1D = 7,
  kTMemLoad = 8,
  kTMemStore = 9,
  kBulkLoadGather4 = 10,    // tma cp.async.bulk.tensor.tile::gather4 (sm_100a)
  kBulkStoreScatter4 = 11,  // tma cp.async.bulk.tensor.tile::scatter4 (sm_100a)
  kInvalid = 255,
};

TL_DLL const char* CopyInstToString(CopyInst inst);
TL_DLL bool CopyInstIsTMALoad(CopyInst inst);
TL_DLL bool CopyInstIsTMAStore(CopyInst inst);
TL_DLL bool CopyInstIsCPAsync(CopyInst inst);

struct TMADesc {
  size_t rank{0};
  int data_type{0};
  Array<PrimExpr> global_shape;
  Array<PrimExpr> global_stride;
  Array<PrimExpr> smem_box;
  Array<PrimExpr> smem_stride;
  Expr global_addr{UnsafeInit{}};
  int swizzle{0};
  int interleave{0};
  int oob_fill{0};
  int l2_promotion{0};

  Array<Expr> EncodeCallArgs() const {
    Array<Expr> args;
    args.reserve(rank * 4 + 7);

    args.push_back(IntImm::Int32(data_type));
    args.push_back(IntImm::Int32(static_cast<int>(rank)));
    args.push_back(global_addr);
    for (const auto& e : global_shape) args.push_back(e);
    for (const auto& e : global_stride) args.push_back(e);
    for (const auto& e : smem_box) args.push_back(e);
    for (const auto& e : smem_stride) args.push_back(e);
    args.push_back(IntImm::Int32(interleave));
    args.push_back(IntImm::Int32(swizzle));
    args.push_back(IntImm::Int32(l2_promotion));
    args.push_back(IntImm::Int32(oob_fill));

    return args;
  }
};

struct TMABulkCopyPlan {
  TMADesc desc;
  TensorVar shared_tensor{UnsafeInit{}};  // physical (remapped) shared buffer
  int64_t box_size{0};                    // elements per TMA instruction
  int64_t rest_size{0};                   // TMA instructions per copy
  cute::IntTuple shared_offset;           // physical offset of the tile base
  cute::IntTuple tma_coords;              // global coords of the tile base per TMA mode
  cute::Layout rest_to_smem;              // instruction index -> smem offset step
  cute::Layout rest_to_tma_mode;          // instruction index -> TMA coord steps

  TL_DLL PrimExpr SharedOffset(std::optional<PrimExpr> rest_idx) const;
  TL_DLL Array<PrimExpr> TmaCoords(std::optional<PrimExpr> rest_idx) const;

  TL_DLL Stmt EmitInstructions(
      const std::function<Stmt(std::optional<PrimExpr>)>& make_copy) const;
};

struct TMABulkCopyAnalysis {
  std::optional<TMABulkCopyPlan> plan;
  std::string reason;
};

TL_DLL TMABulkCopyAnalysis AnalyzeTMABulkCopy(const LowerArgs& lower_args,
                                              const TensorVar& global_tensor,
                                              TensorVar shared_tensor,
                                              const Array<Range>& global_range,
                                              const Array<Range>& shared_range,
                                              const std::vector<int64_t>& box_dim_caps = {});

struct CopyAnalysisContext {
  Target target{UnsafeInit{}};
  const LayoutMap* layout_map = nullptr;
  AnalyzerContext* analyzer = nullptr;
  bool emit_diagnostics = false;
  ffi::Map<Var, ffi::String> dtype_tags;
};

struct CopyInstSelection {
  CopyInst inst = CopyInst::kNormal;
  bool supported = true;
  std::string reason;
};

TL_DLL CopyInstSelection SelectCopyInstForLowering(const CopyNode& op,
                                                   const CopyAnalysisContext& ctx);

TL_DLL CopyInstSelection ClassifyWarpSpecializedCopy(const CopyNode& op, Target target);

TL_DLL bool IsPipelineManagedCPAsyncCopy(const CopyNode& op, Target target);

}  // namespace cuda
}  // namespace tl
}  // namespace tvm

#endif  // TVM_TL_BACKEND_CUDA_OP_COPY_H_
