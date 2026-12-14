// Copyright (c) Tile-AI Corporation.
// Licensed under the MIT License.

/*!
 * \file ascend_simdvf_lower_parallel.cc
 * \brief Lower T.Parallel loops inside SIMD_VF blocks to Ascend SIMD
 *        return-value vector instructions.
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/expr.h>
#include <tvm/ir/function.h>
#include <tvm/ir/prim/expr.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/transform.h>
#include <tvm/sym/analyzer.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include "ascend/op/builtin.h"
#include "ascend/op/copy.h"
#include "ascend/transform/vf_regions.h"
#include "op/utils.h"
#include "support/analyzer_context.h"
#include "op/tl_ops.h"
#include "support/prim_expr_utils.h"

#include <functional>
#include <tuple>
#include <vector>

namespace tvm {
namespace tl {

using namespace tirx;
using ffi::Array;
using ffi::GetRef;
using ffi::Optional;

class AscendSimdVFLowerParallel : public StmtExprMutator {
 public:
  using StmtExprMutator::Mutate;
  using StmtExprMutator::Mutate_;

  static tirx::Function Substitute(tirx::Function f) {
    auto substituter = ffi::make_object<AscendSimdVFLowerParallel>();
    auto *fptr = f.CopyOnWrite();
    Stmt body = fptr->body;
    fptr->body =
        substituter->Mutate(body, InplaceMode::kDisallow).ValueOrUnchanged(body);
    return f;
  }

 private:
  bool inside_simdvf_{false};

  const VarObj *parallel_var_{nullptr};
  int64_t parallel_extent_{0};

  const VarObj *outer_parallel_var_{nullptr};
  PrimVar outer_serial_var_{ffi::UnsafeInit{}};

  int64_t vreg_size_{0};
  PrimVar chunk_var_{ffi::UnsafeInit{}};
  PrimVar mask_var_{ffi::UnsafeInit{}};

  int frag_counter_{0};
  int64_t elem_bits_{0};
  std::vector<Stmt> scalar_loads_;

  static int64_t ComputeVRegSize(PrimType dtype) {
    return 8 * 32 / (dtype.bits() / 8);
  }

  static PrimExpr MatchIndexDType(const PrimExpr &value, PrimType dtype) {
    return value.ty() == dtype ? value : prim::cast(value, dtype);
  }

  static SeqStmt AsSeqStmt(const Stmt &s) {
    if (const auto *seq = s.as<SeqStmtObj>()) {
      return GetRef<SeqStmt>(seq);
    }
    return SeqStmt({s});
  }

  // True when a row-major walk of the region is a contiguous element sequence,
  // so a VReg-sized vsts from each linearized chunk address is legal. Leading
  // unit-extent dims (the in-loop multi-buffer version slot) are skipped.
  static bool IsContiguousRegion(const TensorVar &buf,
                                 const std::vector<int64_t> &extents) {
    int ndim = static_cast<int>(extents.size());
    Array<PrimExpr> shape = buf.shape();
    ICHECK_EQ(static_cast<int>(shape.size()), ndim);
    auto pattern = tirx::MatchShapeStridePattern(buf.ty());
    if (!pattern.has_value()) {
      return false;
    }
    auto [pat_shape, strides, pat_offset] = pattern.value();
    (void)pat_shape;
    (void)pat_offset;
    ICHECK_EQ(static_cast<int>(strides.size()), ndim);
    int64_t expected = 1;
    for (int i = ndim - 1; i >= 0; --i) {
      if (extents[i] == 1) {
        continue;
      }
      auto stride = AsConstInt(strides[i]);
      if (!stride || *stride != expected) {
        return false;
      }
      expected *= extents[i];
    }
    return true;
  }

  static bool TryGetConstExtents(const Array<Range> &ranges,
                                 std::vector<int64_t> *extents,
                                 int64_t *total) {
    extents->clear();
    *total = 1;
    for (const Range &range : ranges) {
      auto ext = AsConstInt(range->extent);
      if (!ext) {
        return false;
      }
      extents->push_back(*ext);
      *total *= *ext;
    }
    return true;
  }

  // Delinearize a flattened region offset. Begins may be symbolic (the physical
  // version index after MaterializeMultiBuffer).
  static Array<PrimExpr> MakeRegionIndices(const Array<Range> &ranges,
                                           const std::vector<int64_t> &extents,
                                           PrimExpr flat_idx) {
    int ndim = static_cast<int>(ranges.size());
    ICHECK_EQ(static_cast<int>(extents.size()), ndim);
    PrimType dtype = flat_idx.ty();
    if (ndim == 1) {
      return {ranges[0]->begin +
              MatchIndexDType(flat_idx, ranges[0]->begin.ty())};
    }
    Array<PrimExpr> idxs;
    PrimExpr remaining = flat_idx;
    for (int i = ndim - 1; i >= 1; --i) {
      PrimExpr ext = IntImm(dtype, extents[i]);
      PrimExpr coord = tvm::floormod(remaining, ext);
      idxs.insert(idxs.begin(),
                  ranges[i]->begin +
                      MatchIndexDType(coord, ranges[i]->begin.ty()));
      remaining = tvm::floordiv(remaining, ext);
    }
    idxs.insert(idxs.begin(),
                ranges[0]->begin +
                    MatchIndexDType(remaining, ranges[0]->begin.ty()));
    return idxs;
  }

  // vsts_norm lowers to asc_storealign and requires a 32-byte-aligned base.
  // Prove the linearized region byte offset is a multiple of 32 (mirrors
  // insert_nd2nz.cc:HasAlignedScatterBase); symbolic version indices remain
  // provable when the per-version stride is 32-byte aligned.
  static void ValidateFillBaseAlignment(const TensorVar &buf,
                                        const Array<Range> &ranges) {
    AnalyzerContext analyzer;
    PrimType index_dtype = PrimType::Int(64);
    Array<PrimExpr> shape = buf.shape();
    auto pattern = tirx::MatchShapeStridePattern(buf.ty());
    ICHECK(pattern.has_value())
        << "T.fill inside SimdVF requires a shape-stride TensorType for buffer "
        << buf->name;
    auto [pat_shape, strides, elem_offset] = pattern.value();
    (void)pat_shape;
    PrimExpr offset = prim::cast(elem_offset, index_dtype);
    for (size_t axis = shape.size(); axis-- > 0;) {
      PrimExpr stride = prim::cast(strides[axis], index_dtype);
      offset = offset + prim::cast(ranges[axis]->begin, index_dtype) * stride;
    }
    int elem_bytes = (buf.dtype().bits() + 7) / 8;
    PrimExpr element_bytes = MakeConst(index_dtype, elem_bytes);
    PrimExpr alignment = MakeConst(index_dtype, 32);
    if (!analyzer.CanProveEqual(
            tvm::floormod(offset * element_bytes, alignment),
            MakeConst(index_dtype, 0))) {
      TVM_FFI_THROW(ValueError)
          << "T.fill inside SimdVF requires a 32-byte-aligned region base "
             "address, got region ["
          << ranges << "] of buffer " << buf->name
          << " with linearized byte offset " << offset * element_bytes
          << " (element size " << elem_bytes
          << " bytes). Use a region whose base is 32-byte aligned.";
    }
  }

  static bool CanLowerFillRegion(const TensorVar &buf, const Array<Range> &ranges,
                                 int64_t vreg_size, int64_t *total,
                                 std::vector<int64_t> *extents) {
    if (ranges.empty() || static_cast<int>(ranges.size()) !=
                              static_cast<int>(buf.shape().size())) {
      return false;
    }
    if (!TryGetConstExtents(ranges, extents, total)) {
      return false;
    }
    if (*total <= 0 || *total % vreg_size != 0) {
      return false;
    }
    if (!IsContiguousRegion(buf, *extents)) {
      return false;
    }
    // Structural checks passed; report a misaligned base with a clear error.
    ValidateFillBaseAlignment(buf, ranges);
    return true;
  }

  PrimVar MakeReg(PrimType dtype) {
    std::string name = "vreg_" + std::to_string(frag_counter_++);
    int vl = ComputeVRegSize(dtype);
    return PrimVar(name, dtype.WithLanes(vl));
  }

  static Stmt MakeSeq(Array<Stmt> seq) {
    if (seq.empty()) {
      return Evaluate(IntImm::Int32(0));
    }
    if (seq.size() == 1) {
      return seq[0];
    }
    return SeqStmt(seq);
  }

  static Stmt AppendStmt(Array<Stmt> seq, const Stmt &tail) {
    seq.push_back(tail);
    return MakeSeq(seq);
  }

  static Stmt BindStmt(const PrimVar &var, const PrimExpr &value, Stmt body) {
    return SeqStmt({Bind(var, value), std::move(body)});
  }

  static int64_t GetVarStride(const PrimExpr &expr, const VarObj *var) {
    if (const auto *v = expr.as<VarObj>()) {
      return (v == var) ? 1 : 0;
    }
    if (expr.as<IntImmObj>() || expr.as<FloatImmObj>()) {
      return 0;
    }
    if (const auto *add = expr.as<prim::AddObj>()) {
      int64_t sa = GetVarStride(add->a, var);
      int64_t sb = GetVarStride(add->b, var);
      return (sa < 0 || sb < 0) ? -1 : sa + sb;
    }
    if (const auto *sub = expr.as<prim::SubObj>()) {
      int64_t sa = GetVarStride(sub->a, var);
      int64_t sb = GetVarStride(sub->b, var);
      return (sa < 0 || sb < 0) ? -1 : sa - sb;
    }
    if (const auto *mul = expr.as<prim::MulObj>()) {
      if (auto imm = AsConstInt(mul->b)) {
        int64_t sa = GetVarStride(mul->a, var);
        return sa < 0 ? -1 : sa * (*imm);
      }
      if (auto imm = AsConstInt(mul->a)) {
        int64_t sb = GetVarStride(mul->b, var);
        return sb < 0 ? -1 : sb * (*imm);
      }
      int64_t sa = GetVarStride(mul->a, var);
      int64_t sb = GetVarStride(mul->b, var);
      return (sa != 0 && sb != 0) ? -1 : ((sa == 0) ? sb : sa);
    }
    if (const auto *fd = expr.as<prim::FloorDivObj>()) {
      int64_t sa = GetVarStride(fd->a, var);
      if (sa == 0) {
        return 0;
      }
      if (auto imm = AsConstInt(fd->b)) {
        return (sa > 0 && (*imm) != 0 && sa % (*imm) == 0) ? sa / (*imm) : -1;
      }
      return -1;
    }
    if (const auto *fm = expr.as<prim::FloorModObj>()) {
      return GetVarStride(fm->a, var) == 0 ? 0 : -1;
    }
    if (const auto *cast = expr.as<prim::CastObj>()) {
      return GetVarStride(cast->value, var);
    }
    if (const auto *call = expr.as<CallObj>()) {
      if (call->op.same_as(tl::tl_cast_op()) && !call->args.empty()) {
        return GetVarStride(call->args[0].as_or_throw<PrimExpr>(), var);
      }
    }
    return -1;
  }

  static Stmt StripAttr(const Stmt &body) {
    Stmt cur = body;
    while (true) {
      if (const auto *seq = cur.as<SeqStmtObj>()) {
        if (seq->seq.size() == 1) {
          cur = seq->seq[0];
          continue;
        }
      }
      if (const auto *reg = cur.as<RegionStmtObj>()) {
        if (reg->op.same_as(tl::region_op::code_block()) &&
            reg->body_params.empty()) {
          cur = reg->body;
          continue;
        }
      }
      break;
    }
    return cur;
  }

  int64_t GetStrideInStore(const Stmt &body, const VarObj *var) {
    auto get = [&](const TensorStoreObj *store) -> int64_t {
      TensorVar dest = store->dest.as_or_throw<TensorVar>();
      Array<PrimExpr> shape = dest.shape();
      PrimExpr flat = store->indices[0];
      for (size_t d = 1; d < store->indices.size(); ++d) {
        flat = flat * MatchIndexDType(shape[d], flat.ty()) +
               MatchIndexDType(store->indices[d], flat.ty());
      }
      return GetVarStride(flat, var);
    };
    Stmt b = StripAttr(body);
    if (const auto *store = b.as<TensorStoreObj>()) {
      return get(store);
    }
    if (const auto *seq = b.as<SeqStmtObj>()) {
      for (const Stmt &s : seq->seq) {
        if (const auto *store = s.as<TensorStoreObj>()) {
          return get(store);
        }
      }
    }
    return -1;
  }

  PrimExpr SubstituteIndex(const PrimExpr &index) {
    class Replacer : public StmtExprMutator {
      const VarObj *pv_;
      PrimExpr pr_;
      const VarObj *ov_;
      PrimExpr or_;

     public:
      using StmtExprMutator::Mutate;
      using StmtExprMutator::Mutate_;

      Replacer(const VarObj *pv, PrimExpr pr, const VarObj *ov, PrimExpr or_)
          : pv_(pv), pr_(std::move(pr)), ov_(ov), or_(std::move(or_)) {}

      UnchangedOr<Expr> Mutate_(const VarObj *op, InplaceMode) final {
        if (pv_ && op == pv_) {
          if (const auto *pt = op->ty.as<PrimTypeObj>()) {
            return Expr(MatchIndexDType(pr_, GetRef<PrimType>(pt)));
          }
          return Expr(pr_);
        }
        if (ov_ && op == ov_) {
          if (const auto *pt = op->ty.as<PrimTypeObj>()) {
            return Expr(MatchIndexDType(or_, GetRef<PrimType>(pt)));
          }
          return Expr(or_);
        }
        return ffi::Unchanged();
      }
    };

    PrimExpr par_repl = chunk_var_ * IntImm::Int32(vreg_size_);
    PrimExpr outer_repl = outer_parallel_var_
                              ? PrimExpr(outer_serial_var_)
                              : PrimExpr(IntImm::Int32(0));
    auto replacer = ffi::make_object<Replacer>(parallel_var_, par_repl,
                                               outer_parallel_var_, outer_repl);
    return replacer->Mutate(Expr(index), InplaceMode::kDisallow)
        .ValueOrUnchanged(Expr(index))
        .as_or_throw<PrimExpr>();
  }

  static Expr MakeAccessPtr(const TensorVar &buffer,
                            const Array<PrimExpr> &idx, int rw_mask) {
    return Call(buffer.ty()->DataPtrType(), tl::access_ptr(),
                {TensorLoad(buffer, idx), IntImm::Int32(1),
                 IntImm::Int32(rw_mask)});
  }

  Expr MakeAddressOf(const TensorVar &buffer,
                     const Array<PrimExpr> &orig_indices, int rw_mask) {
    Array<PrimExpr> idx;
    for (const auto &i : orig_indices) {
      idx.push_back(SubstituteIndex(i));
    }
    return MakeAccessPtr(buffer, idx, rw_mask);
  }

  PrimVar EmitUnary(const PrimExpr &value, PrimType dtype, const Op &op,
                    Array<Stmt> *stmts) {
    PrimVar src = DecomposeExpr(value, dtype, stmts);
    PrimVar dst = MakeReg(dtype);
    stmts->push_back(Bind(
        dst, Call(dst.ty(), op, {src, mask_var_, StringImm("MODE_ZEROING")})
                 .as_or_throw<PrimExpr>()));
    return dst;
  }

  PrimVar EmitBinary(const PrimExpr &lhs_expr, const PrimExpr &rhs_expr,
                     PrimType dtype, const Op &op, Array<Stmt> *stmts) {
    PrimVar lhs = DecomposeExpr(lhs_expr, dtype, stmts);
    PrimVar rhs = DecomposeExpr(rhs_expr, dtype, stmts);
    PrimVar dst = MakeReg(dtype);
    stmts->push_back(
        Bind(dst, Call(dst.ty(), op,
                       {lhs, rhs, mask_var_, StringImm("MODE_ZEROING")})
                      .as_or_throw<PrimExpr>()));
    return dst;
  }

  PrimVar DecomposeExpr(const PrimExpr &expr, PrimType dtype,
                        Array<Stmt> *stmts) {
    if (const auto *load = expr.as<TensorLoadObj>()) {
      PrimVar reg = MakeReg(dtype);
      bool depends_on_vreg = false;
      if (parallel_var_) {
        for (const auto &idx : load->indices) {
          if (GetVarStride(idx, parallel_var_) != 0) {
            depends_on_vreg = true;
            break;
          }
        }
      }

      TensorVar buf = load->source.as_or_throw<TensorVar>();
      Expr addr = MakeAddressOf(buf, load->indices, /*rw_mask=*/1);
      PrimExpr vld_call =
          Call(reg.ty(), simd_vld(),
               {addr, StringImm(depends_on_vreg ? "NORM" : "BRC_B32")})
              .as_or_throw<PrimExpr>();
      if (!depends_on_vreg && outer_parallel_var_) {
        scalar_loads_.push_back(Bind(reg, vld_call));
      } else {
        stmts->push_back(Bind(reg, vld_call));
      }
      return reg;
    }

    if (const auto *n = expr.as<prim::AddObj>()) {
      return EmitBinary(n->a, n->b, dtype, simd_vadd(), stmts);
    }
    if (const auto *n = expr.as<prim::SubObj>()) {
      if (IsConstInt(n->a, 0)) {
        return EmitUnary(n->b, dtype, simd_vneg(), stmts);
      }
      return EmitBinary(n->a, n->b, dtype, simd_vsub(), stmts);
    }
    if (const auto *n = expr.as<prim::MulObj>()) {
      return EmitBinary(n->a, n->b, dtype, simd_vmul(), stmts);
    }
    if (const auto *n = expr.as<prim::DivObj>()) {
      return EmitBinary(n->a, n->b, dtype, simd_vdiv(), stmts);
    }

    if (const auto *call = expr.as<CallObj>()) {
      if (const auto *opn = call->op.as<OpObj>()) {
        std::string n = opn->name;
        if ((n == "prim.exp" || n == "tir.exp") && call->args.size() == 1) {
          return EmitUnary(call->args[0].as_or_throw<PrimExpr>(), dtype,
                           simd_vexp(), stmts);
        }
        if ((n == "prim.log" || n == "tir.log" || n == "tir.ln") &&
            call->args.size() == 1) {
          return EmitUnary(call->args[0].as_or_throw<PrimExpr>(), dtype,
                           simd_vln(), stmts);
        }
        if ((n == "prim.sqrt" || n == "tir.sqrt") && call->args.size() == 1) {
          return EmitUnary(call->args[0].as_or_throw<PrimExpr>(), dtype,
                           simd_vsqrt(), stmts);
        }
        if ((n == "prim.fabs" || n == "tir.fabs") && call->args.size() == 1) {
          return EmitUnary(call->args[0].as_or_throw<PrimExpr>(), dtype,
                           simd_vabs(), stmts);
        }
      }
    }

    if (expr.as<FloatImmObj>() || expr.as<IntImmObj>()) {
      PrimVar reg = MakeReg(dtype);
      stmts->push_back(
          Bind(reg, Call(reg.ty(), simd_vdup(),
                         {expr, mask_var_, StringImm("MODE_ZEROING")})
                        .as_or_throw<PrimExpr>()));
      return reg;
    }

    LOG(FATAL) << "AscendSimdVFLowerParallel: unsupported expr: " << expr;
    return PrimVar{ffi::UnsafeInit{}};
  }

  Stmt LowerBufferStore(const TensorStoreObj *store, PrimType dtype) {
    Array<Stmt> stmts;
    PrimVar result = DecomposeExpr(store->value, dtype, &stmts);
    TensorVar dest = store->dest.as_or_throw<TensorVar>();
    Stmt vsts_stmt = Evaluate(
        Call(PrimType::Void(), simd_vsts(),
             {MakeAddressOf(dest, store->indices, /*rw_mask=*/2), result,
              mask_var_, StringImm("NORM_B32")}));
    return AppendStmt(stmts, vsts_stmt);
  }

  bool CanLowerBody(const Stmt &body) {
    Stmt b = StripAttr(body);
    if (b.as<TensorStoreObj>()) {
      return true;
    }
    if (const auto *s = b.as<SeqStmtObj>()) {
      for (const Stmt &st : s->seq) {
        if (!st.as<TensorStoreObj>()) {
          return false;
        }
      }
      return true;
    }
    return false;
  }

  Stmt LowerParallelBody(const Stmt &body, PrimType dtype) {
    Stmt b = StripAttr(body);
    if (const auto *s = b.as<TensorStoreObj>()) {
      return LowerBufferStore(s, dtype);
    }
    if (const auto *s = b.as<SeqStmtObj>()) {
      Array<Stmt> lowered;
      for (const Stmt &st : s->seq) {
        lowered.push_back(LowerBufferStore(st.as<TensorStoreObj>(), dtype));
      }
      return MakeSeq(lowered);
    }
    LOG(FATAL) << "AscendSimdVFLowerParallel: bad parallel body: "
               << b->GetTypeKey();
    return Evaluate(IntImm::Int32(0));
  }

  PrimType InferDType(const Stmt &body) {
    Stmt b = StripAttr(body);
    if (const auto *s = b.as<TensorStoreObj>()) {
      return s->dest.as_or_throw<TensorVar>().dtype();
    }
    if (const auto *s = b.as<SeqStmtObj>()) {
      for (const Stmt &st : s->seq) {
        if (const auto *bs = st.as<TensorStoreObj>()) {
          return bs->dest.as_or_throw<TensorVar>().dtype();
        }
      }
    }
    return PrimType::Float(32);
  }

  UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op, InplaceMode mode) final {
    if (!ascend::IsSimdVFRegion(op)) {
      return StmtExprMutator::Mutate_(op, mode);
    }

    bool saved = inside_simdvf_;
    int saved_cnt = frag_counter_;
    inside_simdvf_ = true;
    frag_counter_ = 0;

    UnchangedOr<Stmt> new_body_res = this->Mutate(op->body, mode);

    inside_simdvf_ = saved;
    frag_counter_ = saved_cnt;

    if (new_body_res.IsUnchanged()) {
      return ffi::Unchanged();
    }

    return RegionStmt(
        op->op, op->args, op->body_params, op->attrs,
        AsSeqStmt(std::move(new_body_res).ValueOrUnchanged(Stmt(op->body))),
        op->result_vars, op->loc);
  }

  UnchangedOr<Stmt> Mutate_(const ForObj *op, InplaceMode mode) final {
    if (!inside_simdvf_ || op->kind != ForKind::kParallel) {
      return StmtExprMutator::Mutate_(op, mode);
    }

    Stmt stripped = StripAttr(op->body);
    const auto *inner = stripped.as<ForObj>();
    if (inner && inner->kind == ForKind::kParallel) {
      Stmt inner_stripped = StripAttr(inner->body);
      if (const auto *t = inner_stripped.as<ForObj>()) {
        if (t->kind == ForKind::kParallel) {
          LOG(FATAL) << "3D+ parallel not supported";
        }
      }
      if (!CanLowerBody(inner->body)) {
        return StmtExprMutator::Mutate_(op, mode);
      }

      int64_t outer_stride = GetStrideInStore(inner->body, op->var.get());
      int64_t inner_stride =
          GetStrideInStore(inner->body, inner->var.get());

      if (inner_stride == 1) {
        return LowerParallel(inner, op);
      }
      if (outer_stride == 1) {
        return LowerParallel(op, inner);
      }

      LOG(FATAL) << "2D parallel requires one dimension with stride=1, got "
                 << "outer stride=" << outer_stride
                 << " inner stride=" << inner_stride;
    }

    if (!CanLowerBody(op->body)) {
      return StmtExprMutator::Mutate_(op, mode);
    }
    return LowerParallel(op, nullptr);
  }

  UnchangedOr<Stmt> Mutate_(const EvaluateObj *op, InplaceMode mode) final {
    if (!inside_simdvf_) {
      return StmtExprMutator::Mutate_(op, mode);
    }

    const auto *call = op->value.as<CallObj>();
    if (!call) {
      return StmtExprMutator::Mutate_(op, mode);
    }

    if (const auto *opnode = call->op.as<OpObj>()) {
      if (opnode->name == "tl.tileop.fill") {
        return LowerFill(call);
      }
      if (IsAscendCopyCall(call)) {
        return LowerCopy(call);
      }
      if (opnode->name == "tl.tileop.reduce") {
        return LowerReduce(call);
      }
    }
    return StmtExprMutator::Mutate_(op, mode);
  }

  Stmt LowerFill(const CallObj *call) {
    int saved_frag_counter = frag_counter_;
    frag_counter_ = 0;

    TensorRegion buf_region = NormalizeToBufferRegion(call->args[0]);
    TensorVar buf = buf_region->source.as_or_throw<TensorVar>();
    Array<Range> ranges = buf_region->region;
    PrimExpr value = call->args[1].as_or_throw<PrimExpr>();
    PrimType dtype = buf.dtype();

    if (value.ty() != dtype) {
      value = prim::cast(value, dtype);
    }

    vreg_size_ = ComputeVRegSize(dtype);
    elem_bits_ = dtype.bits();

    // Fill the *region*, not the physical allocation. After
    // MaterializeMultiBuffer, an in-loop T.fill of a logical UB becomes a
    // leading unit-extent version slice (e.g. [v:v+1, 0:64] on shape [2, 64]).
    // That is a contiguous fill whose element count is divisible by the VReg
    // size and whose base address is 32-byte aligned (the per-version stride
    // is a multiple of the VReg byte width).
    int64_t total = 0;
    std::vector<int64_t> extents;
    ICHECK(CanLowerFillRegion(buf, ranges, vreg_size_, &total, &extents))
        << "T.fill inside SimdVF requires a contiguous region whose element "
           "count is divisible by VReg size ("
        << vreg_size_ << "), got region " << buf_region << " of buffer " << buf;

    int64_t nchunks = total / vreg_size_;
    PrimVar frag = MakeReg(dtype);
    PrimVar mask("mask", PrimType::Bool(256));
    PrimVar chunk("vchunk", PrimType::Int(32));

    PrimExpr mask_value =
        Call(PrimType::Bool(256), simd_pset(),
             {IntImm::Int32(elem_bits_), StringImm("PAT_ALL")})
            .as_or_throw<PrimExpr>();
    PrimExpr flat_idx = chunk * IntImm::Int32(vreg_size_);
    Array<PrimExpr> idxs = MakeRegionIndices(ranges, extents, flat_idx);

    Expr addr = MakeAccessPtr(buf, idxs, /*rw_mask=*/2);
    Stmt store = Evaluate(Call(PrimType::Void(), simd_vsts(),
                               {addr, frag, mask, StringImm("NORM_B32")}));
    Stmt loop = For(chunk, IntImm::Int32(0), IntImm::Int32(nchunks),
                    IntImm::Int32(1), ForKind::kDefault, AsSeqStmt(store));
    PrimExpr vdup_call = Call(frag.ty(), simd_vdup(),
                              {value, mask, StringImm("MODE_ZEROING")})
                             .as_or_throw<PrimExpr>();

    Stmt result =
        MakeSeq({Bind(mask, mask_value), Bind(frag, vdup_call), loop});
    frag_counter_ = saved_frag_counter;
    return result;
  }

  Stmt LowerCopy(const CallObj *call) {
    int saved_frag_counter = frag_counter_;
    frag_counter_ = 0;

    TensorRegion src_region = NormalizeToBufferRegion(call->args[0]);
    TensorRegion dst_region = NormalizeToBufferRegion(call->args[1]);
    TensorVar src_buf = src_region->source.as_or_throw<TensorVar>();
    TensorVar dst_buf = dst_region->source.as_or_throw<TensorVar>();
    Array<Range> src_ranges = src_region->region;
    Array<Range> dst_ranges = dst_region->region;
    PrimType src_dtype = src_buf.dtype();
    PrimType dst_dtype = dst_buf.dtype();
    bool is_cast = (dst_dtype != src_dtype);

    ICHECK(!is_cast || (src_dtype.MatchesCode(DLDataTypeCode::kDLFloat) &&
                        (dst_dtype == PrimType::Float(16) ||
                         dst_dtype == PrimType::BFloat(16))))
        << "T.copy inside SimdVF: cast copy only supports f32->bf16 or "
           "f32->half";

    vreg_size_ = ComputeVRegSize(src_dtype);
    int src_elem_bits = src_dtype.bits();
    int dst_elem_bits = dst_dtype.bits();

    auto is_full = [](const Array<Range> &ranges, const Array<PrimExpr> &shape,
                      int64_t *total) -> bool {
      *total = 1;
      for (size_t i = 0; i < ranges.size(); i++) {
        auto bi = AsConstInt(ranges[i]->begin);
        auto ei = AsConstInt(ranges[i]->extent);
        auto si = AsConstInt(shape[i]);
        if (!bi || !ei || !si || *bi != 0 || *ei != *si) {
          return false;
        }
        *total *= *ei;
      }
      return true;
    };

    int64_t src_total = 0, dst_total = 0;
    Array<PrimExpr> src_shape = src_buf.shape();
    Array<PrimExpr> dst_shape = dst_buf.shape();
    ICHECK(is_full(src_ranges, src_shape, &src_total) &&
           is_full(dst_ranges, dst_shape, &dst_total))
        << "T.copy inside SimdVF requires full-buffer regions";
    ICHECK_EQ(src_total, dst_total) << "T.copy inside SimdVF requires src and "
                                       "dst to have same element count";
    ICHECK_EQ(src_total % vreg_size_, 0)
        << "T.copy inside SimdVF requires total elements divisible by VReg "
           "size ("
        << vreg_size_ << "), got " << src_total;

    int64_t nchunks = src_total / vreg_size_;
    PrimVar load_frag = MakeReg(src_dtype);
    PrimVar cast_frag{ffi::UnsafeInit{}};
    if (is_cast) {
      cast_frag = MakeReg(dst_dtype);
    }

    PrimVar chunk("vchunk", PrimType::Int(32));
    mask_var_ = PrimVar("mask", PrimType::Bool(256));
    int mask_elem_bits = is_cast ? dst_elem_bits : src_elem_bits;
    PrimExpr mask_value =
        Call(PrimType::Bool(256), simd_pset(),
             {IntImm::Int32(mask_elem_bits), StringImm("PAT_ALL")})
            .as_or_throw<PrimExpr>();

    auto flat_addr = [&](const TensorVar &buf, int ndim, int rw_mask) -> Expr {
      PrimExpr flat_idx = chunk * IntImm::Int32(vreg_size_);
      Array<PrimExpr> shape = buf.shape();
      Array<PrimExpr> idxs;
      if (ndim == 1) {
        idxs.push_back(flat_idx);
      } else {
        PrimExpr r = flat_idx;
        for (int i = ndim - 1; i >= 1; i--) {
          PrimExpr dim = MatchIndexDType(shape[i], r.ty());
          idxs.insert(idxs.begin(), tvm::floormod(r, dim));
          r = tvm::floordiv(r, dim);
        }
        idxs.insert(idxs.begin(), r);
      }
      return MakeAccessPtr(buf, idxs, rw_mask);
    };

    Expr src_addr = flat_addr(src_buf, src_ranges.size(), /*rw_mask=*/1);
    Expr dst_addr = flat_addr(dst_buf, dst_ranges.size(), /*rw_mask=*/2);
    PrimExpr vld_call =
        Call(load_frag.ty(), simd_vld(), {src_addr, StringImm("NORM")})
            .as_or_throw<PrimExpr>();

    Array<Stmt> body;
    body.push_back(Bind(load_frag, vld_call));
    if (is_cast) {
      PrimExpr vcvt_call = Call(cast_frag.ty(), simd_vcvt(),
                                {load_frag, mask_var_, StringImm("ROUND_R"),
                                 StringImm("RS_ENABLE"), StringImm("PART_EVEN"),
                                 StringImm("MODE_ZEROING")})
                               .as_or_throw<PrimExpr>();
      body.push_back(Bind(cast_frag, vcvt_call));
      body.push_back(Evaluate(
          Call(PrimType::Void(), simd_vsts(),
               {dst_addr, cast_frag, mask_var_, StringImm("NORM_B32")})));
    } else {
      body.push_back(Evaluate(
          Call(PrimType::Void(), simd_vsts(),
               {dst_addr, load_frag, mask_var_, StringImm("NORM_B32")})));
    }

    Stmt loop = For(chunk, IntImm::Int32(0), IntImm::Int32(nchunks),
                    IntImm::Int32(1), ForKind::kDefault, AsSeqStmt(MakeSeq(body)));
    Stmt result = MakeSeq({Bind(mask_var_, mask_value), loop});
    frag_counter_ = saved_frag_counter;
    return result;
  }

  Stmt LowerReduce(const CallObj *call) {
    int saved_frag_counter = frag_counter_;
    frag_counter_ = 0;

    TensorRegion src_region = NormalizeToBufferRegion(call->args[0]);
    TensorRegion dst_region = NormalizeToBufferRegion(call->args[1]);
    TensorVar src = src_region->source.as_or_throw<TensorVar>();
    TensorVar dst = dst_region->source.as_or_throw<TensorVar>();
    Array<Range> sr = src_region->region;
    Array<Range> dr = dst_region->region;

    std::string rtype = call->args[2].as_or_throw<StringImm>()->value;
    auto dim_opt = AsConstInt(call->args[3].as_or_throw<PrimExpr>());
    ICHECK(dim_opt.has_value())
        << "AscendSimdVFLowerParallel: invalid dim arg in reduce: "
        << call->args[3];
    int dim = static_cast<int>(*dim_opt);
    bool clear = false;
    if (auto b = ffi::AnyView(call->args[4]).try_cast<bool>()) {
      clear = *b;
    } else if (auto ci = AsConstInt(call->args[4].as_or_throw<PrimExpr>())) {
      clear = (*ci != 0);
    } else {
      LOG(FATAL) << "AscendSimdVFLowerParallel: invalid clear arg in reduce: "
                 << call->args[4];
    }

    PrimType dtype = src.dtype();
    vreg_size_ = ComputeVRegSize(dtype);
    elem_bits_ = dtype.bits();

    ICHECK(sr.size() == 2 && dr.size() == 1 && (dim == 0 || dim == 1))
        << "T.reduce inside SimdVF requires 2D src -> 1D dst, dim=0 or 1";

    auto is_full = [](const Array<Range> &ranges, const Array<PrimExpr> &shape,
                      int64_t *total) -> bool {
      *total = 1;
      for (size_t i = 0; i < ranges.size(); i++) {
        auto bi = AsConstInt(ranges[i]->begin);
        auto ei = AsConstInt(ranges[i]->extent);
        auto si = AsConstInt(shape[i]);
        if (!bi || !ei || !si || *bi != 0 || *ei != *si) {
          return false;
        }
        *total *= *ei;
      }
      return true;
    };

    int64_t st = 0, dt = 0;
    ICHECK(is_full(sr, src.shape(), &st) && is_full(dr, dst.shape(), &dt))
        << "T.reduce inside SimdVF requires full-buffer regions";

    AnalyzerContext analyzer;
    auto reduce_ext_opt = AsConstInt(analyzer.Simplify(sr[dim]->extent));
    auto outer_ext_opt = AsConstInt(analyzer.Simplify(sr[1 - dim]->extent));
    ICHECK(reduce_ext_opt.has_value() && outer_ext_opt.has_value())
        << "T.reduce inside SimdVF requires constant extents";
    int64_t reduce_extent = *reduce_ext_opt;
    int64_t outer_extent = *outer_ext_opt;
    ICHECK_EQ(reduce_extent % vreg_size_, 0)
        << "T.reduce requires dim extent multiple of VReg (" << vreg_size_
        << "), got " << reduce_extent;
    int64_t nchunks = reduce_extent / vreg_size_;

    const Op &element_op = (rtype == "sum") ? simd_vadd() : simd_vmax();
    const Op &reduce_op = (rtype == "sum") ? simd_vcadd() : simd_vcmax();
    PrimExpr init_value = (rtype == "sum")
                              ? PrimExpr(FloatImm(dtype, 0.0))
                              : PrimExpr(FloatImm(dtype, -3.402823e+38));

    auto i32 = [](int64_t v) { return IntImm::Int32(v); };
    auto addr1d = [&](const TensorVar &buf, const PrimExpr &i0, int rw_mask) {
      return MakeAccessPtr(buf, {i0}, rw_mask);
    };
    auto addr2d = [&](const TensorVar &buf, const PrimExpr &i0,
                      const PrimExpr &i1, int rw_mask) {
      return MakeAccessPtr(buf, {i0, i1}, rw_mask);
    };

    mask_var_ = PrimVar("mask", PrimType::Bool(256));
    PrimExpr mask_value =
        Call(PrimType::Bool(256), simd_pset(),
             {IntImm::Int32(elem_bits_), StringImm("PAT_ALL")})
            .as_or_throw<PrimExpr>();
    PrimVar rep("vrepeat", PrimType::Int(32));

    if (dim == 1) {
      Array<Stmt> row;
      PrimVar acc = MakeReg(dtype);
      row.push_back(Bind(
          acc, Call(acc.ty(), simd_vdup(),
                    {init_value, mask_var_, StringImm("MODE_ZEROING")})
                   .as_or_throw<PrimExpr>()));

      for (int64_t ck = 0; ck < nchunks; ++ck) {
        PrimExpr col = i32(ck * vreg_size_);
        PrimVar loaded = MakeReg(dtype);
        PrimVar reduced = MakeReg(dtype);
        PrimVar next_acc = MakeReg(dtype);
        row.push_back(Bind(
            loaded,
            Call(loaded.ty(), simd_vld(),
                 {addr2d(src, rep, col, /*rw_mask=*/1), StringImm("NORM")})
                .as_or_throw<PrimExpr>()));
        row.push_back(
            Bind(reduced, Call(reduced.ty(), reduce_op,
                               {loaded, mask_var_, StringImm("MODE_ZEROING")})
                              .as_or_throw<PrimExpr>()));
        row.push_back(
            Bind(next_acc, Call(next_acc.ty(), element_op,
                                {acc, reduced, mask_var_,
                                 StringImm("MODE_ZEROING")})
                               .as_or_throw<PrimExpr>()));
        acc = next_acc;
      }

      PrimExpr dst_off = rep;
      if (!clear) {
        PrimVar old = MakeReg(dtype);
        PrimVar merged = MakeReg(dtype);
        row.push_back(Bind(old, Call(old.ty(), simd_vld(),
                                     {addr1d(dst, dst_off, /*rw_mask=*/1),
                                      StringImm("BRC_B32")})
                                    .as_or_throw<PrimExpr>()));
        row.push_back(
            Bind(merged, Call(merged.ty(), element_op,
                              {acc, old, mask_var_, StringImm("MODE_ZEROING")})
                             .as_or_throw<PrimExpr>()));
        acc = merged;
      }
      row.push_back(Evaluate(Call(PrimType::Void(), simd_vsts(),
                                  {addr1d(dst, dst_off, /*rw_mask=*/2), acc,
                                   mask_var_, StringImm("ONEPT_B32")})));

      Stmt row_body = MakeSeq({Bind(mask_var_, mask_value), MakeSeq(row)});
      Stmt result = For(rep, i32(0), i32(outer_extent), i32(1), ForKind::kDefault,
                        AsSeqStmt(row_body));
      frag_counter_ = saved_frag_counter;
      return result;
    }

    PrimVar chunk("vchunk", PrimType::Int(32));
    PrimExpr col = chunk * i32(vreg_size_);
    Array<Stmt> chunk_body;
    PrimVar acc = MakeReg(dtype);
    chunk_body.push_back(Bind(
        acc,
        Call(acc.ty(), simd_vld(),
             {addr2d(src, i32(0), col, /*rw_mask=*/1), StringImm("NORM")})
            .as_or_throw<PrimExpr>()));

    for (int64_t row_idx = 1; row_idx < outer_extent; ++row_idx) {
      PrimVar loaded = MakeReg(dtype);
      PrimVar next_acc = MakeReg(dtype);
      chunk_body.push_back(Bind(
          loaded, Call(loaded.ty(), simd_vld(),
                       {addr2d(src, i32(row_idx), col, /*rw_mask=*/1),
                        StringImm("NORM")})
                      .as_or_throw<PrimExpr>()));
      chunk_body.push_back(Bind(
          next_acc, Call(next_acc.ty(), element_op,
                         {acc, loaded, mask_var_, StringImm("MODE_ZEROING")})
                        .as_or_throw<PrimExpr>()));
      acc = next_acc;
    }

    if (!clear) {
      PrimVar old = MakeReg(dtype);
      PrimVar merged = MakeReg(dtype);
      chunk_body.push_back(
          Bind(old, Call(old.ty(), simd_vld(),
                         {addr1d(dst, col, /*rw_mask=*/1), StringImm("BRC_B32")})
                        .as_or_throw<PrimExpr>()));
      chunk_body.push_back(Bind(
          merged, Call(merged.ty(), element_op,
                       {acc, old, mask_var_, StringImm("MODE_ZEROING")})
                      .as_or_throw<PrimExpr>()));
      acc = merged;
    }
    chunk_body.push_back(Evaluate(Call(PrimType::Void(), simd_vsts(),
                                       {addr1d(dst, col, /*rw_mask=*/2), acc,
                                        mask_var_, StringImm("NORM_B32")})));

    Stmt loop = For(chunk, i32(0), i32(nchunks), i32(1), ForKind::kDefault,
                    AsSeqStmt(MakeSeq(chunk_body)));
    Stmt result = MakeSeq({Bind(mask_var_, mask_value), loop});
    frag_counter_ = saved_frag_counter;
    return result;
  }

  Stmt LowerParallel(const ForObj *vreg_for, const ForObj *serial_for) {
    int saved_frag_counter = frag_counter_;
    frag_counter_ = 0;

    AnalyzerContext analyzer;
    auto vreg_ext_opt = AsConstInt(analyzer.Simplify(
        Range::GetExtentFromBeginEnd(vreg_for->begin, vreg_for->end)));
    ICHECK(vreg_ext_opt.has_value())
        << "T.Parallel inside SimdVF requires constant VReg extent";
    int64_t vreg_ext = *vreg_ext_opt;
    int64_t serial_ext = 1;
    if (serial_for) {
      auto serial_ext_opt = AsConstInt(analyzer.Simplify(
          Range::GetExtentFromBeginEnd(serial_for->begin, serial_for->end)));
      ICHECK(serial_ext_opt.has_value())
          << "T.Parallel inside SimdVF requires constant serial extent";
      serial_ext = *serial_ext_opt;
    }

    PrimType dtype = InferDType(vreg_for->body);
    vreg_size_ = ComputeVRegSize(dtype);
    elem_bits_ = dtype.bits();
    ICHECK_EQ(vreg_ext % vreg_size_, 0)
        << "T.Parallel inside SimdVF requires VReg extent divisible by VReg "
           "size ("
        << vreg_size_ << "), got " << vreg_ext;
    int64_t nchunks = vreg_ext / vreg_size_;

    const VarObj *saved_pv = parallel_var_;
    const VarObj *saved_ov = outer_parallel_var_;
    int64_t saved_extent = parallel_extent_;

    parallel_var_ = vreg_for->var.get();
    parallel_extent_ = vreg_ext;
    if (serial_for) {
      outer_parallel_var_ = serial_for->var.get();
      outer_serial_var_ = PrimVar("vserial", PrimType::Int(32));
    } else {
      outer_parallel_var_ = nullptr;
    }

    chunk_var_ = PrimVar("vchunk", PrimType::Int(32));
    mask_var_ = PrimVar("mask", PrimType::Bool(256));
    scalar_loads_.clear();

    PrimExpr mask_value =
        Call(PrimType::Bool(256), simd_pset(),
             {IntImm::Int32(elem_bits_), StringImm("PAT_ALL")})
            .as_or_throw<PrimExpr>();

    Stmt body = LowerParallelBody(vreg_for->body, dtype);
    Stmt masked_body = BindStmt(mask_var_, mask_value, body);
    Stmt inner_loop = For(chunk_var_, IntImm::Int32(0), IntImm::Int32(nchunks),
                          IntImm::Int32(1), ForKind::kDefault,
                          AsSeqStmt(masked_body));

    Stmt per_iter_body = inner_loop;
    if (!scalar_loads_.empty()) {
      Array<Stmt> seq;
      for (const Stmt &s : scalar_loads_) {
        seq.push_back(s);
      }
      seq.push_back(per_iter_body);
      per_iter_body = MakeSeq(seq);
      scalar_loads_.clear();
    }

    Stmt result{ffi::UnsafeInit{}};
    if (serial_for) {
      result = For(outer_serial_var_, IntImm::Int32(0),
                   IntImm::Int32(serial_ext), IntImm::Int32(1),
                   ForKind::kDefault, AsSeqStmt(per_iter_body));
    } else {
      result = per_iter_body;
    }

    parallel_var_ = saved_pv;
    parallel_extent_ = saved_extent;
    outer_parallel_var_ = saved_ov;
    frag_counter_ = saved_frag_counter;
    return result;
  }
};

using namespace tirx::transform;

tvm::transform::Pass AscendSimdVFLowerParallel() {
  auto pass_func = [=](tirx::Function f, IRModule, PassContext) {
    return AscendSimdVFLowerParallel::Substitute(std::move(f));
  };
  return CreateFunctionPass(pass_func, 0, "tl.AscendSimdVFLowerParallel");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.AscendSimdVFLowerParallel",
                        AscendSimdVFLowerParallel);
}

} // namespace tl
} // namespace tvm
