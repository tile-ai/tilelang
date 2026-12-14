/*!
 * \file tl/cuda/op/fill.cc
 * \brief CUDA implementation for tl.fill lowering.
 */

#include "backend/common/op/fill.h"

#include "backend/common/target_utils.h"
#include "cuda/op/builtin.h"
#include "op/utils.h"
#include "support/analyzer_context.h"
#include "support/prim_expr_utils.h"

#include <tvm/ir/prim/op.h>
#include <tvm/ir/prim/vector_expr.h>

#include <optional>

namespace tvm {
namespace tl {

namespace {

using namespace tirx;

bool CanUseStBulkShared(Target target) {
  return TargetIsCuda(target) && !TargetIsCuTeDSL(target) &&
         TargetHasSMVersionGE(target, 100);
}

bool MatchCudaFillTarget(Target target) {
  return TargetIsCuda(target) || TargetIsCuTeDSL(target);
}

bool IsZeroFillValue(const PrimExpr &value, AnalyzerContext *analyzer) {
  if (const auto *broadcast = value.as<prim::BroadcastObj>()) {
    return IsZeroFillValue(broadcast->value, analyzer);
  }
  return analyzer->CanProveEqual(value, MakeZero(value.ty()));
}

std::optional<PrimExpr> FullRegionElements(const TensorVar &buffer,
                                           const ffi::Array<Range> &region,
                                           AnalyzerContext *analyzer) {
  const ffi::Array<PrimExpr> &shape = buffer.shape();
  ICHECK_EQ(shape.size(), region.size());
  PrimExpr elements = IntImm::Int64(1);
  for (size_t i = 0; i < region.size(); ++i) {
    if (!analyzer->CanProveEqual(region[i]->begin,
                                 MakeZero(region[i]->begin.ty())) ||
        !analyzer->CanProveEqual(region[i]->extent, shape[i])) {
      return std::nullopt;
    }
    elements = elements * prim::cast(region[i]->extent, PrimType::Int(64));
  }
  return elements;
}

std::optional<Stmt> TryLowerSharedBulkZeroFill(const FillNode &op,
                                               const LowerArgs &lower_args,
                                               AnalyzerContext *analyzer) {
  if (!CanUseStBulkShared(lower_args.target)) {
    return std::nullopt;
  }
  if (!IsSharedBuffer(op.dst) || !IsZeroFillValue(op.value, analyzer)) {
    return std::nullopt;
  }
  if (!op.dst.ty()->HasDefaultLayout(analyzer->RawAnalyzer())) {
    return std::nullopt;
  }

  auto elements = FullRegionElements(op.dst, op.region, analyzer);
  if (!elements.has_value()) {
    return std::nullopt;
  }

  int bits = op.dst.dtype().bits() * op.dst.dtype().lanes();
  if (bits % 8 != 0) {
    return std::nullopt;
  }
  PrimExpr bytes = analyzer->Simplify(elements.value() * IntImm::Int64(bits / 8));
  auto bytes_val = AsConstInt(bytes);
  if (!bytes_val.has_value() || (*bytes_val % 8) != 0) {
    return std::nullopt;
  }

  // Emit the destination as a write access_ptr so ThreadSync records the
  // st.bulk as a shared write and inserts the required barrier.
  Expr dst_access_ptr =
      Call(op.dst.ty()->DataPtrType(), tl::tvm_access_ptr(),
           {TypeAnnotation(op.dst.dtype()), op.dst.data(), IntImm::Int32(0),
            prim::cast(elements.value(), PrimType::Int(32)),
            IntImm::Int32(/*rw_mask=write*/ 2)});
  Expr bulk_store =
      Call(PrimType::Void(), ptx_st_bulk_shared(),
           {dst_access_ptr, bytes, MakeConst(PrimType::UInt(64), 0)});
  Stmt body = Evaluate(bulk_store);
  if (lower_args.thread_index.defined() && lower_args.thread_bounds.defined()) {
    body = If(prim::EQ(lower_args.thread_index, lower_args.thread_bounds->begin),
              SeqStmt({body}));
  }
  return body;
}

Stmt LowerCudaFill(const FillNode &op, const LowerArgs &lower_args,
                   AnalyzerContext *analyzer) {
  if (auto bulk_fill = TryLowerSharedBulkZeroFill(op, lower_args, analyzer)) {
    return bulk_fill.value();
  }
  return backend::Fill::Lower(op, lower_args, analyzer);
}

bool RegisterCudaFill() {
  RegisterFillImpl(FillImpl{
      "cuda.Fill",
      MatchCudaFillTarget,
      LowerCudaFill,
  });
  return true;
}

const bool cuda_fill_registered = RegisterCudaFill();

} // namespace

} // namespace tl
} // namespace tvm
