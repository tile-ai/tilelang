/*!
 * \file tl/cpu/op/reduce.cc
 * \brief CPU implementation for tl.reduce lowering (serial, local buffers).
 *
 * First version is purely serial: the reduce dimension is accumulated in a
 * kSerial loop with no SIMD horizontal reduction and no thread-level
 * parallelism. Correctness and test coverage first; performance work
 * (SIMD / multi-thread reduce) is tracked in cpu_ops.md enhancement track.
 *
 * Scope is limited to local -> local/local.var buffers, which is the only
 * path the frontend emits on CPU (reduce_op.py:69-81 emits ReduceOp directly
 * only for local src with local/local.var dst; shared/fragment paths go
 * through alloc_fragment, which CPU does not have).
 */

#include "op/reduce.h"

#include <tvm/runtime/logging.h>

#include "backend/common/op/reduce.h"
#include "backend/common/target_utils.h"
#include "op/utils.h"
#include "support/check.h"
#include "transform/loop_partition.h"

namespace tvm {
namespace tl {

using namespace tirx;

namespace cpu {

struct Reduce {
  static Stmt Lower(const ReduceOpNode &op, const LowerArgs &lower_args,
                    AnalyzerContext *analyzer) {
    (void)analyzer;

    // 1. nan_propagate guard: CPU codegen has no __hmax_nan/__hmin_nan
    //    equivalent for fp16/bf16 max/min/absmax.
    PrimType dst_dt = op.dst.dtype();
    if (op.nan_propagate &&
        (dst_dt.MatchesElementType(DLDataTypeCode::kDLFloat, 16) ||
         dst_dt.MatchesElementType(DLDataTypeCode::kDLBfloat, 16))) {
      LOG(FATAL) << "CPU reduce does not support nan_propagate=True for "
                    "float16/bfloat16 max/min/absmax: the CPU codegen has no "
                    "__hmax_nan/__hmin_nan equivalent intrinsics (CUDA-only). "
                    "Target was: "
                 << lower_args.target->str();
    }

    // 2. buffer_remap resolution (mirror backend/common/op/reduce.h:753-756).
    auto get_buffer = [&](const tirx::TensorVar &buffer) {
      auto it = lower_args.buffer_remap.find(buffer);
      return it == lower_args.buffer_remap.end() ? buffer : (*it).second;
    };
    tirx::TensorVar src_buffer = get_buffer(op.src);
    tirx::TensorVar dst_buffer = get_buffer(op.dst);

    // 3. Scope guard: only local src and local/local.var dst are accepted.
    //    The frontend only emits this combination on CPU; give a readable
    //    error for anything else instead of silently producing wrong code.
    if (!IsLocalBuffer(op.src) || !IsLocalBuffer(op.dst, /*allow_var=*/true)) {
      LOG(FATAL) << "CPU reduce only supports local src and "
                    "local/local.var dst buffers, got src scope `"
                 << op.src.scope().name() << "` and dst scope `"
                 << op.dst.scope().name() << "`.";
    }

    // 4. Constraint checks.
    //    batch is a GPU AllReduce barrier batching concept; CPU has no
    //    thread-level reduction so batch > 1 is rejected.
    ICHECK_EQ(op.batch, 1)
        << "CPU reduce: batch > 1 is a GPU AllReduce barrier concept and "
           "is not supported on CPU (no thread-level reduction).";
    int src_dim = static_cast<int>(op.src.shape().size());
    int dst_dim = static_cast<int>(op.dst.shape().size());
    // dim should already be legalized to >= 0 by the frontend
    // (_legalize_dim in reduce_op.py:12-15), but defend in depth.
    ICHECK_GE(op.dim, 0) << "CPU reduce: dim must be non-negative";
    ICHECK_LT(op.dim, src_dim) << "CPU reduce: dim " << op.dim
                               << " out of range for src ndim " << src_dim;
    ICHECK(dst_dim == src_dim - 1 || dst_dim == src_dim)
        << "CPU reduce: dst ndim must be src_ndim-1 (no keepdim) or "
           "src_ndim (keepdim), got src_ndim="
        << src_dim << ", dst_ndim=" << dst_dim;
    ICHECK(src_buffer.dtype() == dst_buffer.dtype())
        << "CPU reduce: src and dst dtypes must match, got "
        << src_buffer.dtype() << " vs " << dst_buffer.dtype();

    // 5. Index construction (mirror backend LowerLocal reduce.h:651-671).
    ffi::Array<PrimVar> dst_vars;
    ffi::Array<PrimExpr> dst_indices;
    for (int i = 0; i < dst_dim; ++i) {
      PrimVar var("i" + std::to_string(i), op.dst.shape()[i].ty());
      dst_vars.push_back(var);
      dst_indices.push_back(var);
    }

    auto make_src_indices = [&](PrimExpr reduce_index) {
      ffi::Array<PrimExpr> indices;
      for (int i = 0; i < src_dim; ++i) {
        if (i == op.dim) {
          indices.push_back(reduce_index);
        } else if (dst_dim == src_dim) {
          // keepdim: dst has a size-1 axis at op.dim
          indices.push_back(dst_vars[i]);
        } else {
          indices.push_back(dst_vars[i < op.dim ? i : i - 1]);
        }
      }
      return indices;
    };

    ffi::Array<Stmt> stmts;

    // 6. Optional init using the type/dtype-correct identity value
    //    (backend::reduce::MakeInitValue covers all 8 types x dtype split).
    if (op.clear) {
      stmts.push_back(TensorStore(dst_buffer, dst_indices,
                                  backend::reduce::MakeInitValue(op)));
    }

    // 7. Inner reduce loop along op.dim. kDefault (NOT kUnrolled) to avoid
    //    code-size blowup for large reduce extents compounded by JIT -O0.
    //    clear=False accumulation falls out naturally: init is skipped and
    //    MakeReduce reads the existing dst value as the accumulator.
    PrimExpr red_extent = op.src.shape()[op.dim];
    PrimVar rv("rv", red_extent.ty());
    Stmt reduce_body =
        TensorStore(dst_buffer, dst_indices,
                    backend::reduce::MakeReduce(
                        op, /*vsize=*/1, TensorLoad(dst_buffer, dst_indices),
                        TensorLoad(src_buffer, make_src_indices(rv))));
    stmts.push_back(For(rv, MakeZero(rv.ty()), red_extent, MakeOne(rv.ty()),
                        ForKind::kDefault, SeqStmt({reduce_body})));

    // 8. Outer dst-dim loops. Built as kDefault then wrapped with
    //    PragmaUnrollLoop to match the fill.cc CPU op convention.
    //    PragmaUnrollLoop (LoopPramaUnroller, loop_partition.cc)
    //    only retags the outermost kDefault For it meets and returns without
    //    recursing into the body, so the inner kDefault reduce loop above is
    //    left untouched. Under the default UnrollLoopConfig
    //    (explicit_unroll=false) this is a no-op (no loop body replication);
    //    the tag is an intent marker consistent with other CPU ops.
    Stmt body = SeqStmt(stmts);
    for (int i = dst_dim - 1; i >= 0; --i) {
      PrimExpr dst_extent = op.dst.shape()[i];
      SeqStmt body_seq = body.as<SeqStmt>().value_or(SeqStmt({body}));
      body = For(dst_vars[i], MakeZero(dst_vars[i].ty()), dst_extent,
                 MakeOne(dst_vars[i].ty()), ForKind::kDefault, body_seq);
    }
    if (dst_dim >= 1) {
      body = PragmaUnrollLoop(body.as_or_throw<For>());
    }
    return body;
  }
};

} // namespace cpu

namespace {

bool MatchCPUReduceTarget(Target target) { return TargetIsCPU(target); }

bool RegisterCPUReduce() {
  RegisterReduceImpl(ReduceImpl{
      "cpu.Reduce",
      MatchCPUReduceTarget,
      cpu::Reduce::Lower,
  });
  return true;
}

const bool cpu_reduce_registered = RegisterCPUReduce();

} // namespace

} // namespace tl
} // namespace tvm
