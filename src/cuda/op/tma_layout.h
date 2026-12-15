/*!
 * \file tl/cuda/op/tma_layout.h
 * \brief Shared CUDA TMA layout analysis helpers.
 */

#ifndef TVM_TL_CUDA_OP_TMA_LAYOUT_H_
#define TVM_TL_CUDA_OP_TMA_LAYOUT_H_

#include <optional>
#include <string>

#include "layout/cute_layout.h"
#include "op/operator.h"
#include "support/tl_export.h"

namespace tvm {
namespace tl {
namespace cuda {

struct TMASharedLayoutEncoding {
  cute::ComposedLayout composed;
  cute::ComposedLayout composed_bytes;
  SwizzleMode swizzle_mode;
};

struct TMASharedLayoutAnalysis {
  std::optional<TMASharedLayoutEncoding> encoding;
  std::string reason;
};

TL_DLL TMASharedLayoutAnalysis AnalyzeTMASharedLayout(const Layout &layout,
                                                      const PrimType &dtype);

TL_DLL void RequireTMASmemAlignment(const LowerArgs &lower_args,
                                    const tirx::TensorVar &shared_tensor,
                                    const SwizzleMode &swizzle_mode);

inline constexpr int64_t kTmaMaxBoxDim = 256;
inline constexpr int64_t kTmaSmemAddrAlign = 128;
inline constexpr int64_t kTmaMaxIm2ColPixelsPerColumn = 1024;

TL_DLL Layout MakeTmaLinearLayout(const ffi::Array<PrimExpr> &shape,
                                  const ffi::Array<Range> &region = {});

} // namespace cuda
} // namespace tl
} // namespace tvm

#endif // TVM_TL_CUDA_OP_TMA_LAYOUT_H_
