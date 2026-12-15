/*!
 * \file tl/metal/op/fill.cc
 * \brief Metal implementation for tl.fill lowering.
 */

#include "op/fill.h"
#include <tvm/ir/prim/op.h>
#include <tvm/runtime/logging.h>

#include "backend/common/op/fill.h"
#include "backend/common/target_utils.h"
#include "metal/op/builtin.h"
#include "metal/op/utils.h"
#include "op/utils.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;

namespace metal {

struct Fill {
  static Stmt Lower(const FillNode &op, const LowerArgs &lower_args,
                    AnalyzerContext *analyzer) {
    if (IsCooperativeTensorBuffer(op.dst)) {
      int region_elements = 1;
      for (const Range &r : op.region) {
        auto imm = r->extent.as<IntImmObj>();
        TVM_FFI_ICHECK(imm)
            << "cooperative_tensor fill region must have constant extents";
        region_elements *= static_cast<int>(IntImmVal(imm));
      }
      constexpr int kTileM = 16;
      constexpr int kTileN = 32;
      constexpr int kTileElems = kTileM * kTileN;
      TVM_FFI_ICHECK(region_elements % kTileElems == 0)
          << "cooperative_tensor buffer size must be multiple of " << kTileElems
          << ", got " << region_elements;
      int num_tiles = region_elements / kTileElems;
      PrimExpr fill_value = prim::cast(op.value, op.dst.dtype());
      ffi::Array<Stmt> stmts;
      for (int i = 0; i < num_tiles; i++) {
        stmts.push_back(
            Evaluate(Call(PrimType::Void(), cooperative_tensor_fill(),
                          {op.dst.data(), IntImm::Int32(i), fill_value,
                           IntImm::Int32(kTileM), IntImm::Int32(kTileN)})));
      }
      if (stmts.size() == 1) {
        return stmts[0];
      }
      return SeqStmt(stmts);
    }

    if (IsSIMDGroupBuffer(op.dst)) {
      int region_elements = 1;
      for (const Range &r : op.region) {
        auto imm = r->extent.as<IntImmObj>();
        TVM_FFI_ICHECK(imm)
            << "simdgroup fill region must have constant extents";
        region_elements *= static_cast<int>(IntImmVal(imm));
      }
      TVM_FFI_ICHECK(region_elements % 64 == 0)
          << "simdgroup buffer size must be multiple of 64 (8x8), got "
          << region_elements;

      int num_matrices = region_elements / 64;
      PrimExpr fill_value = prim::cast(op.value, op.dst.dtype());
      ffi::Array<Stmt> stmts;
      for (int i = 0; i < num_matrices; i++) {
        stmts.push_back(
            Evaluate(Call(PrimType::Void(), tl::make_filled_simdgroup_matrix(),
                          {op.dst.data(), IntImm::Int32(i), fill_value,
                           IntImm::Int32(8), IntImm::Int32(8)})));
      }
      if (stmts.size() == 1) {
        return stmts[0];
      }
      return SeqStmt(stmts);
    }

    return backend::Fill::Lower(op, lower_args, analyzer);
  }
};

} // namespace metal

namespace {

bool MatchMetalFillTarget(Target target) { return TargetIsMetal(target); }

bool RegisterMetalFill() {
  RegisterFillImpl(FillImpl{
      "metal.Fill",
      MatchMetalFillTarget,
      metal::Fill::Lower,
  });
  return true;
}

const bool metal_fill_registered = RegisterMetalFill();

} // namespace

} // namespace tl
} // namespace tvm
