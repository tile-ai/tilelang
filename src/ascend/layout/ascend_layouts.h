/*!
 * \file ascend/layout/ascend_layouts.h
 * \brief Ascend fractal/NZ layouts for Cube operands and their analysis.
 */
#ifndef TVM_TL_ASCEND_LAYOUT_ASCEND_LAYOUTS_H_
#define TVM_TL_ASCEND_LAYOUT_ASCEND_LAYOUTS_H_

#include "layout/layout.h"
#include "support/tl_export.h"

namespace tvm {
namespace tl {

TL_DLL Layout MakeAscendMajorKLayout(const tirx::TensorVar &buffer,
                                     int k_align = 1);
TL_DLL Layout MakeAscendMajorMNLayout(const tirx::TensorVar &buffer,
                                      int k_align = 1);
TL_DLL Layout MakeAscendL0CLayout(const tirx::TensorVar &buffer);
TL_DLL Layout MakeAscendSFLayout(const tirx::TensorVar &buffer);
TL_DLL Layout MakeAscendNZLayout(const tirx::TensorVar &buffer);

TL_DLL Layout MakeAscendCompactNZLayout(const tirx::TensorVar &buffer);
TL_DLL bool IsAscendCompactNZLayout(const Layout &layout,
                                    const tirx::TensorVar &buffer);

TL_DLL int AscendC0(int element_bits);

TL_DLL Layout makeAscendNDLayout(const tirx::TensorVar &buffer);

TL_DLL tirx::TensorVar
MakeStridedSlice(const tirx::TensorVar &phys_buf, const Layout &layout,
                 const ffi::Array<Range> &logical_region);

enum class AscendFractalKind {
  kMajorK = 0,  // [col/C0, row/16, row%16, col%C0]
  kL0C = 1,     // [col/16, row/16, row%16, col%16] (fixed accumulator)
  kSF = 2,      // [row/16, col/pack, row%16, col%pack] for MX scale factors
  kMajorMN = 3, // [row/C0, col/16, col%16, row%C0]
};

inline bool IsAscendMajorKind(AscendFractalKind kind) {
  return kind == AscendFractalKind::kMajorK ||
         kind == AscendFractalKind::kMajorMN;
}

enum class LogicalAxis {
  kRow, // logical dim -2
  kCol, // logical dim -1
};

struct AscendFractalLayoutInfo {
  AscendFractalKind kind{AscendFractalKind::kMajorK};
  PrimExpr c0{ffi::UnsafeInit{}};
  PrimExpr row_frac{ffi::UnsafeInit{}};
  PrimExpr rows{ffi::UnsafeInit{}};
  PrimExpr cols{ffi::UnsafeInit{}};
  PrimExpr outer0{ffi::UnsafeInit{}};
  PrimExpr outer1{ffi::UnsafeInit{}};
  LogicalAxis c0_axis{LogicalAxis::kCol};
  LogicalAxis row16_axis{LogicalAxis::kRow};
};

struct AscendFractalRegionInfo {
  Range outer0{ffi::UnsafeInit{}};
  Range outer1{ffi::UnsafeInit{}};
  Range row_inner{ffi::UnsafeInit{}};
  Range col_inner{ffi::UnsafeInit{}};
};

TL_DLL bool IsAscendFractalLayout(const Layout &layout);

TL_DLL bool TryExtractAscendFractalLayout(const Layout &layout,
                                          const tirx::TensorVar &buf,
                                          AscendFractalLayoutInfo *out);

TL_DLL bool
TryExtractAscendFractalRegion(const Layout &layout,
                              const ffi::Array<Range> &logical_region,
                              AscendFractalRegionInfo *out);

} // namespace tl
} // namespace tvm

#endif // TVM_TL_ASCEND_LAYOUT_ASCEND_LAYOUTS_H_
