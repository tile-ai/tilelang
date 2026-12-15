/*!
 * \file rewrite_fp4_to_fp4x2.cc
 * \brief Rewrite packed 4-bit float buffers (float4_e2m1fn, lanes=1) into the
 * 1-byte packed-pair form (float4_e2m1fnx2, lanes=2) before Ascend codegen.
 *
 * On Ascend a `float4_e2m1fn` element is 4 bits (sub-byte), so it has no valid
 * C element type and pointer arithmetic in fp4-element units over-addresses by
 * 2x (each fp4 index is emitted as a 1-byte step). We uniformly retype genuine
 * fp4 storage (UB allocations and fp4 kernel params) to `float4_e2m1fnx2`
 * (bits=4 x lanes=2 = 8 bits = one byte holding two codes) and halve every fp4
 * element count / offset / index, so `buf[i]` addresses byte i as intended.
 *
 * Only data vars that are *genuinely* allocated / typed as fp4 are rewritten;
 * fp4 `T.view`s layered over non-fp4 (e.g. int8) storage keep their existing
 * byte-based addressing and are left untouched.
 */

#include "op/tl_ops.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/type.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/layout.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>
#include <tvm/tirx/type.h>

#include <unordered_map>
#include <unordered_set>

#include "ascend/transform/buffer_addresses.h"
#include "ascend/transform/buffer_alias.h"
#include "op/builtin.h"
#include "transform/common/access_ptr_utils.h"
#include "transform/common/attr.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

// A genuine (unpacked) fp4 scalar: type_code float4_e2m1fn, bits=4, lanes=1.
inline bool IsFp4Scalar(const PrimType &dt) {
  return dt.MatchesElementType(DLDataTypeCode::kDLFloat4_e2m1fn, 4) &&
         dt.IsScalar();
}

// The 1-byte packed-pair form: same type_code, bits=4, lanes=2.
inline PrimType Fp4x2() {
  return PrimType(DLDataTypeCode::kDLFloat4_e2m1fn, 4, 2);
}

bool HasTrackedAttr(const DictAttrs &attrs) {
  if (!attrs.defined()) {
    return false;
  }
  const auto &d = attrs->dict;
  return d.count(kDtypeTagsAttr) > 0 || d.count(kBufferAddresses) > 0 ||
         d.count(kAivStorageMap) > 0 || d.count(kBufferAliasMap) > 0 ||
         d.count(tl::attr::kLocalVarInit) > 0 ||
         d.count(tl::attr::kBufferVersion) > 0;
}

bool RemapAttrDict(ffi::Map<ffi::String, ffi::Any> *dict,
                   const ffi::Map<Var, Var> &vmap,
                   const std::unordered_set<const VarObj *> &param_vars) {
  if (vmap.empty()) {
    return false;
  }
  bool changed = false;

  if (auto val = dict->Get(kDtypeTagsAttr)) {
    if (auto tags = val.value().try_cast<ffi::Map<Var, ffi::String>>()) {
      ffi::Map<Var, ffi::String> new_tags;
      bool map_changed = false;
      for (const auto &[k, v] : tags.value()) {
        if (param_vars.count(k.get()) > 0) {
          new_tags.Set(k, v);
          if (auto repl = vmap.Get(k)) {
            new_tags.Set(repl.value(), v);
            if (!tags.value().Get(repl.value()).has_value()) {
              map_changed = true;
            }
          }
        } else {
          Var nk = vmap.Get(k).value_or(k);
          if (!nk.same_as(k)) {
            map_changed = true;
          }
          new_tags.Set(nk, v);
        }
      }
      if (map_changed) {
        dict->Set(kDtypeTagsAttr, std::move(new_tags));
        changed = true;
      }
    }
  }

  if (auto val = dict->Get(kBufferAddresses)) {
    if (auto addrs = val.value().try_cast<BufferAddresses>()) {
      bool any_remapped = false;
      for (const auto &[k, _] : addrs.value()) {
        if (vmap.Get(k).has_value()) {
          any_remapped = true;
          break;
        }
      }
      if (any_remapped) {
        dict->Set(kBufferAddresses, RemapBufferAddresses(addrs.value(), vmap));
        changed = true;
      }
    }
  }

  if (auto val = dict->Get(kAivStorageMap)) {
    if (auto aiv_map = val.value().try_cast<AivStorageMap>()) {
      AivStorageMap new_aiv;
      bool map_changed = false;
      for (const auto &[k, v] : aiv_map.value()) {
        Var nk = vmap.Get(k).value_or(k);
        if (!nk.same_as(k)) {
          map_changed = true;
        }
        auto existing = new_aiv.Get(nk);
        ICHECK(!existing.has_value() ||
               tl::IntImmVal(existing.value()) == tl::IntImmVal(v))
            << "Conflicting " << kAivStorageMap << " after remapping " << nk;
        new_aiv.Set(nk, v);
      }
      if (map_changed) {
        dict->Set(kAivStorageMap, std::move(new_aiv));
        changed = true;
      }
    }
  }

  if (auto val = dict->Get(kBufferAliasMap)) {
    if (auto aliases = val.value().try_cast<BufferAliasMap>()) {
      BufferAliasMap new_aliases;
      bool map_changed = false;
      for (const auto &[k, arr] : aliases.value()) {
        Var nk = vmap.Get(k).value_or(k);
        if (!nk.same_as(k)) {
          map_changed = true;
        }
        ffi::Array<Var> new_arr;
        std::unordered_set<const VarObj *> seen;
        for (const Var &e : arr) {
          Var ne = vmap.Get(e).value_or(e);
          if (!ne.same_as(e)) {
            map_changed = true;
          }
          if (ne.same_as(nk)) {
            map_changed = true;
            continue;
          }
          if (seen.insert(ne.get()).second) {
            new_arr.push_back(ne);
          } else {
            map_changed = true;
          }
        }
        if (auto existing = new_aliases.Get(nk)) {
          ffi::Array<Var> merged = existing.value();
          std::unordered_set<const VarObj *> merged_seen;
          for (const Var &v : merged) {
            merged_seen.insert(v.get());
          }
          for (const Var &v : new_arr) {
            if (!v.same_as(nk) && merged_seen.insert(v.get()).second) {
              merged.push_back(v);
            }
          }
          new_aliases.Set(nk, std::move(merged));
          map_changed = true;
        } else {
          new_aliases.Set(nk, std::move(new_arr));
        }
      }
      if (map_changed) {
        ValidateBufferAliasMap(new_aliases);
        dict->Set(kBufferAliasMap, std::move(new_aliases));
        changed = true;
      }
    }
  }

  if (auto val = dict->Get(tl::attr::kLocalVarInit)) {
    if (auto init_map = val.value().try_cast<ffi::Map<Var, PrimExpr>>()) {
      ffi::Map<Var, PrimExpr> new_init;
      bool map_changed = false;
      for (const auto &[k, v] : init_map.value()) {
        Var nk = vmap.Get(k).value_or(k);
        if (!nk.same_as(k)) {
          map_changed = true;
        }
        new_init.Set(nk, v);
      }
      if (map_changed) {
        dict->Set(tl::attr::kLocalVarInit, std::move(new_init));
        changed = true;
      }
    }
  }

  if (auto val = dict->Get(tl::attr::kBufferVersion)) {
    if (auto versions = val.value().try_cast<ffi::Map<Var, int>>()) {
      ffi::Map<Var, int> new_versions;
      bool map_changed = false;
      for (const auto &[k, v] : versions.value()) {
        Var nk = vmap.Get(k).value_or(k);
        if (!nk.same_as(k)) {
          map_changed = true;
        }
        auto existing = new_versions.Get(nk);
        ICHECK(!existing.has_value() || existing.value() == v)
            << "Conflicting " << tl::attr::kBufferVersion << " after remapping "
            << nk;
        new_versions.Set(nk, v);
      }
      if (map_changed) {
        dict->Set(tl::attr::kBufferVersion, std::move(new_versions));
        changed = true;
      }
    }
  }

  return changed;
}

const VarObj *ResolvePointerRoot(const Expr &expr) {
  if (const auto *var = expr.as<VarObj>()) {
    return var;
  }
  if (const auto *load = expr.as<TensorLoadObj>()) {
    return ResolvePointerRoot(load->source);
  }
  if (const auto *call = expr.as<CallObj>()) {
    if (call->op.same_as(tirx::tensor_data_ptr_op()) ||
        call->op.same_as(tirx::reinterpret_op()) ||
        call->op.same_as(tirx::ptr_byte_offset_op()) ||
        call->op.same_as(tirx::handle_add_byte_offset_op()) ||
        call->op.same_as(tl::access_ptr()) ||
        call->op.same_as(tirx::address_of_op())) {
      if (!call->args.empty()) {
        return ResolvePointerRoot(call->args[0]);
      }
    }
  }
  return nullptr;
}

// Collect the Vars of tensors/pointers that are genuinely allocated / typed as
// fp4 scalar: Function params whose TensorType/PtrType element is fp4,
// alloc_tensor bindings with fp4 dtype, and decl_tensor views whose backing
// pointer root is itself a genuine fp4 var. T.view aliases over int8/uint8
// backing storage are deliberately excluded so their byte offsets stay intact.
class Fp4StorageCollector : public StmtExprVisitor {
public:
  std::unordered_set<const VarObj *> fp4_vars;

  static std::unordered_set<const VarObj *> Collect(const tirx::Function &f) {
    auto collector = ffi::make_object<Fp4StorageCollector>();
    for (const Var &p : f->params) {
      if (const auto *tt = p->ty.as<TensorTypeObj>()) {
        if (IsFp4Scalar(tt->dtype)) {
          collector->fp4_vars.insert(p.get());
        }
      } else if (const auto *pt = p->ty.as<PtrTypeObj>()) {
        if (const auto *prim = pt->element_type.as<PrimTypeObj>()) {
          if (IsFp4Scalar(GetRef<PrimType>(prim))) {
            collector->fp4_vars.insert(p.get());
          }
        }
      }
    }
    collector->Visit(f->body);
    return std::move(collector->fp4_vars);
  }

private:
  using StmtExprVisitor::Visit_;

  ffi::Optional<ffi::VisitInterrupt> Visit_(const BindObj *op) final {
    if (const auto *call = op->value.as<CallObj>()) {
      if (call->op.same_as(tirx::alloc_tensor_op())) {
        if (auto tv = op->var.as<TensorVar>()) {
          if (IsFp4Scalar(tv.value().dtype())) {
            fp4_vars.insert(tv.value().get());
          }
        }
      } else if (call->op.same_as(tirx::decl_tensor_op())) {
        if (auto tv = op->var.as<TensorVar>()) {
          if (IsFp4Scalar(tv.value().dtype()) && !call->args.empty()) {
            const VarObj *root = ResolvePointerRoot(call->args[0]);
            if (root != nullptr && fp4_vars.count(root) > 0) {
              fp4_vars.insert(tv.value().get());
            }
          }
        }
      } else if (const auto *pt = op->var->ty.as<PtrTypeObj>()) {
        if (const auto *prim = pt->element_type.as<PrimTypeObj>()) {
          if (IsFp4Scalar(GetRef<PrimType>(prim))) {
            const VarObj *root = ResolvePointerRoot(op->value);
            if (root != nullptr && fp4_vars.count(root) > 0) {
              fp4_vars.insert(op->var.get());
            }
          }
        }
      }
    }
    return StmtExprVisitor::Visit_(op);
  }
};

class Fp4ToFp4x2Mutator : public StmtExprMutator {
public:
  explicit Fp4ToFp4x2Mutator(std::unordered_set<const VarObj *> fp4_vars,
                             std::unordered_set<const VarObj *> param_vars)
      : fp4_vars_(std::move(fp4_vars)), param_vars_(std::move(param_vars)) {}

  std::unordered_map<const VarObj *, TensorVar> remapped_tensors;
  ffi::Array<Stmt> pending_param_binds;

  const std::unordered_set<const VarObj *> &param_vars() const {
    return param_vars_;
  }

  ffi::Map<Var, Var> BuildVarRemap() const {
    ffi::Map<Var, Var> vmap;
    for (const auto &[old_ptr, new_tv] : remapped_tensors) {
      vmap.Set(ffi::GetRef<Var>(old_ptr), new_tv);
    }
    return vmap;
  }

private:
  using StmtExprMutator::Mutate_;

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 ffi::InplaceMode mode) final {
    auto base = StmtExprMutator::Mutate_(op, mode);
    const bool base_unchanged = base.IsUnchanged();
    RegionStmt region = std::move(base)
                            .ValueOrUnchanged(ffi::GetRef<Stmt>(op))
                            .as_or_throw<RegionStmt>();
    if (!remapped_tensors.empty() && HasTrackedAttr(region->attrs)) {
      ffi::Map<Var, Var> vmap = BuildVarRemap();
      ffi::Map<ffi::String, ffi::Any> dict = region->attrs->dict;
      if (RemapAttrDict(&dict, vmap, param_vars_)) {
        region.CopyOnWrite()->attrs = DictAttrs(std::move(dict));
        return Stmt(std::move(region));
      }
    }
    return base_unchanged ? ffi::UnchangedOr<Stmt>(ffi::Unchanged())
                          : ffi::UnchangedOr<Stmt>(std::move(region));
  }

  std::unordered_set<const VarObj *> fp4_vars_;
  std::unordered_set<const VarObj *> param_vars_;

  bool IsFp4Var(const VarObj *v) const { return fp4_vars_.count(v) > 0; }

  // Halve an fp4 element count / offset, requiring it to be even (fp4 storage
  // on Ascend is always accessed in whole bytes = pairs of codes).
  static PrimExpr HalveEven(const PrimExpr &e, const char *what) {
    if (const auto *imm = e.as<IntImmObj>()) {
      int64_t val = IntImmVal(imm);
      ICHECK_EQ(val % 2, 0)
          << "RewriteFp4ToFp4x2: " << what << " must be even (fp4 is packed 2 "
          << "codes/byte), got " << val;
    }
    return tvm::floordiv(e, MakeConst(e.ty(), 2));
  }

  // Retype an fp4-scalar TensorType to fp4x2, halving the innermost dim,
  // strides, and offset so the tensor now counts in packed-pair (byte) units.
  TensorType RemapTensorType(const TensorType &ty) {
    if (!IsFp4Scalar(ty->dtype)) {
      return ty;
    }
    ffi::Array<PrimExpr> new_shape = ty->shape;
    if (!new_shape.empty()) {
      int last = static_cast<int>(new_shape.size()) - 1;
      new_shape.Set(last,
                    HalveEven(new_shape[last], "fp4 buffer last-dim shape"));
    }
    ffi::Optional<tirx::Layout> new_layout = ty->layout;
    if (new_layout.has_value()) {
      auto matched = tirx::MatchShapeStridePattern(ty);
      ICHECK(matched.has_value())
          << "RewriteFp4ToFp4x2 expects flat or strided-tile fp4 tensors";
      auto [_, strides, offset] = matched.value();
      ffi::Array<tirx::Iter> new_shard;
      new_shard.reserve(new_shape.size());
      const tirx::Axis mem_axis = tirx::Axis::Get("m");
      for (size_t i = 0; i < new_shape.size(); ++i) {
        PrimExpr stride = strides[i];
        if (!IsConstInt(stride, 1)) {
          stride = HalveEven(stride, "fp4 buffer stride");
        }
        new_shard.push_back(tirx::Iter(new_shape[i], stride, mem_axis));
      }
      ffi::Map<tirx::Axis, PrimExpr> new_offset;
      if (!IsConstInt(offset, 0)) {
        new_offset.Set(mem_axis, HalveEven(offset, "fp4 buffer elem_offset"));
      }
      new_layout =
          tirx::TileLayout(std::move(new_shard), {}, std::move(new_offset));
    }
    return TensorType(std::move(new_shape), Fp4x2(), ty->scope,
                      ty->data_alignment, std::move(new_layout), ty->loc);
  }

  TensorVar GetOrCreateRemappedTensor(const TensorVar &tv) {
    auto it = remapped_tensors.find(tv.get());
    if (it != remapped_tensors.end()) {
      return it->second;
    }
    TensorType new_ty = RemapTensorType(tv.ty());
    TensorVar new_tv(tv->name, std::move(new_ty), tv->loc);
    remapped_tensors.emplace(tv.get(), new_tv);
    if (param_vars_.count(tv.get()) > 0) {
      // Param tensor accessed directly without FlattenBuffer's decl_tensor
      // view.
      Expr data_ptr = tv.data();
      pending_param_binds.push_back(
          Bind(new_tv,
               Call(new_tv.ty(), tirx::decl_tensor_op(), {std::move(data_ptr)},
                    std::nullopt, {new_tv.ty()}, tv->loc),
               tv->loc));
    }
    return new_tv;
  }

  ffi::UnchangedOr<Stmt> Mutate_(const BindObj *op,
                                 ffi::InplaceMode mode) final {
    const auto *call = op->value.as<CallObj>();
    if (call != nullptr && (call->op.same_as(tirx::alloc_tensor_op()) ||
                            call->op.same_as(tirx::decl_tensor_op()))) {
      if (auto tv = op->var.as<TensorVar>()) {
        if (IsFp4Var(tv.value().get()) && IsFp4Scalar(tv.value().dtype())) {
          TensorVar new_tv = GetOrCreateRemappedTensor(tv.value());
          ffi::Array<Expr> new_args;
          new_args.reserve(call->args.size());
          bool args_changed = false;
          for (const Expr &arg : call->args) {
            // Keep backing param.data() unremapped for param-backed decl_tensor
            // views; remap if backed by an internal remapped tensor.
            if (call->op.same_as(tirx::decl_tensor_op())) {
              const VarObj *root = ResolvePointerRoot(arg);
              if (root != nullptr && param_vars_.count(root) > 0 &&
                  remapped_tensors.count(root) == 0) {
                new_args.push_back(arg);
                continue;
              }
            }
            Expr m = Mutate(arg, mode).ValueOrUnchanged(arg);
            args_changed = args_changed || !m.same_as(arg);
            new_args.push_back(std::move(m));
          }
          (void)args_changed;
          return Stmt(Bind(new_tv,
                           Call(new_tv.ty(), call->op, std::move(new_args),
                                call->attrs, {new_tv.ty()}, call->loc),
                           op->loc));
        }
      }
    }
    return StmtExprMutator::Mutate_(op, mode);
  }

  ffi::UnchangedOr<PrimExpr> Mutate_(const TensorLoadObj *op,
                                     ffi::InplaceMode mode) final {
    if (auto tv = op->source.as<TensorVar>()) {
      if (IsFp4Var(tv.value().get()) && IsFp4Scalar(tv.value().dtype())) {
        ICHECK_EQ(op->indices.size(), 1U)
            << "RewriteFp4ToFp4x2 expects flat (1-D) fp4 buffers; run after "
               "FlattenBuffer";
        TensorVar new_tv = GetOrCreateRemappedTensor(tv.value());
        PrimExpr idx =
            Mutate(op->indices[0], mode).ValueOrUnchanged(op->indices[0]);
        return TensorLoad(new_tv, {HalveEven(idx, "fp4 index")}, op->loc);
      }
    }
    return StmtExprMutator::Mutate_(op, mode);
  }

  ffi::UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op,
                                 ffi::InplaceMode mode) final {
    if (auto tv = op->dest.as<TensorVar>()) {
      if (IsFp4Var(tv.value().get()) && IsFp4Scalar(tv.value().dtype())) {
        ICHECK_EQ(op->indices.size(), 1U)
            << "RewriteFp4ToFp4x2 expects flat (1-D) fp4 buffers; run after "
               "FlattenBuffer";
        TensorVar new_tv = GetOrCreateRemappedTensor(tv.value());
        PrimExpr idx =
            Mutate(op->indices[0], mode).ValueOrUnchanged(op->indices[0]);
        PrimExpr val = Mutate(op->value, mode).ValueOrUnchanged(op->value);
        return Stmt(
            TensorStore(new_tv, {HalveEven(idx, "fp4 index")}, val, op->loc));
      }
    }
    return StmtExprMutator::Mutate_(op, mode);
  }

  ffi::UnchangedOr<Expr> Mutate_(const VarObj *op,
                                 ffi::InplaceMode mode) final {
    (void)mode;
    auto it = remapped_tensors.find(op);
    if (it != remapped_tensors.end()) {
      return Expr(it->second);
    }
    return ffi::Unchanged();
  }

  ffi::UnchangedOr<Expr> Mutate_(const CallObj *op,
                                 ffi::InplaceMode mode) final {
    if (op->op.same_as(tl::access_ptr()) && op->args.size() == 3U) {
      // Form 1: tl.access_ptr(TensorLoad(tv, {idx}), extent, rw_mask)
      if (const auto *load = op->args[0].as<TensorLoadObj>()) {
        if (auto tv = load->source.as<TensorVar>()) {
          if (IsFp4Var(tv.value().get()) && IsFp4Scalar(tv.value().dtype())) {
            // Mutate_(TensorLoadObj) remaps tv -> new_tv (fp4x2) and halves
            // index.
            Expr new_load =
                Mutate(op->args[0], mode).ValueOrUnchanged(op->args[0]);
            PrimExpr extent =
                Mutate(op->args[1].as_or_throw<PrimExpr>(), mode)
                    .ValueOrUnchanged(op->args[1].as_or_throw<PrimExpr>());
            Expr rw_mask =
                Mutate(op->args[2], mode).ValueOrUnchanged(op->args[2]);
            Type ret_ty = op->ty;
            if (const auto *new_load_obj = new_load.as<TensorLoadObj>()) {
              if (auto new_tv = new_load_obj->source.as<TensorVar>()) {
                ret_ty = new_tv.value().ty()->DataPtrType();
              }
            } else if (const auto *pt = ret_ty.as<PtrTypeObj>()) {
              ret_ty = PtrType(Fp4x2(), pt->scope);
            }
            return Expr(Call(ret_ty, op->op,
                             {std::move(new_load),
                              HalveEven(extent, "fp4 access_ptr extent"),
                              std::move(rw_mask)},
                             op->attrs, op->ty_args, op->loc));
          }
        }
      } else {
        // Form 2: tl.access_ptr(ptr_byte_offset / tensor_data_ptr, extent,
        // rw_mask)
        UnpackedPointerExpr unpacked = UnpackPointerExpr(op->args[0]);
        const VarObj *root = unpacked.var.has_value()
                                 ? unpacked.var.value().get()
                                 : ResolvePointerRoot(op->args[0]);
        if (root != nullptr && IsFp4Var(root)) {
          auto elem_ty = GetPtrElementPrimType(op->ty);
          if (elem_ty.has_value() && IsFp4Scalar(elem_ty.value())) {
            Type ret_ty = op->ty;
            if (const auto *pt = ret_ty.as<PtrTypeObj>()) {
              ret_ty = PtrType(Fp4x2(), pt->scope);
            }
            Expr base_ptr = op->args[0];
            if (unpacked.var.has_value()) {
              if (auto tv = unpacked.var.value().as<TensorVar>()) {
                TensorVar new_tv = GetOrCreateRemappedTensor(tv.value());
                base_ptr = new_tv.data();
              } else {
                Expr orig_var = unpacked.var.value();
                base_ptr = Mutate(orig_var, mode).ValueOrUnchanged(orig_var);
              }
              PrimExpr byte_off =
                  unpacked.has_byte_offset
                      ? Mutate(unpacked.byte_offset, mode)
                            .ValueOrUnchanged(unpacked.byte_offset)
                      : MakeConst(PrimType::Int(64), 0);
              // Do NOT halve byte_off: Form 2 offsets are already in bytes.
              base_ptr =
                  MakePtrByteOffset(ret_ty, std::move(base_ptr),
                                    std::move(byte_off), op->args[0]->loc);
            } else {
              base_ptr =
                  Mutate(op->args[0], mode).ValueOrUnchanged(op->args[0]);
            }
            PrimExpr extent =
                Mutate(op->args[1].as_or_throw<PrimExpr>(), mode)
                    .ValueOrUnchanged(op->args[1].as_or_throw<PrimExpr>());
            Expr rw_mask =
                Mutate(op->args[2], mode).ValueOrUnchanged(op->args[2]);
            return Expr(Call(ret_ty, op->op,
                             {std::move(base_ptr),
                              HalveEven(extent, "fp4 access_ptr extent"),
                              std::move(rw_mask)},
                             op->attrs, op->ty_args, op->loc));
          }
        }
      }
    } else if (op->op.same_as(tirx::address_of_op()) && op->args.size() == 1U) {
      if (const auto *load = op->args[0].as<TensorLoadObj>()) {
        if (auto tv = load->source.as<TensorVar>()) {
          if (IsFp4Var(tv.value().get()) && IsFp4Scalar(tv.value().dtype())) {
            Expr new_load =
                Mutate(op->args[0], mode).ValueOrUnchanged(op->args[0]);
            Type ret_ty = op->ty;
            if (const auto *new_load_obj = new_load.as<TensorLoadObj>()) {
              if (auto new_tv = new_load_obj->source.as<TensorVar>()) {
                ret_ty = new_tv.value().ty()->DataPtrType();
              }
            } else if (const auto *pt = ret_ty.as<PtrTypeObj>()) {
              ret_ty = PtrType(Fp4x2(), pt->scope);
            }
            return Expr(Call(ret_ty, op->op, {std::move(new_load)}, op->attrs,
                             op->ty_args, op->loc));
          }
        }
      }
    } else if (op->op.same_as(tirx::ptr_byte_offset_op()) &&
               op->args.size() == 2U) {
      const VarObj *root = ResolvePointerRoot(op->args[0]);
      if (root != nullptr && IsFp4Var(root)) {
        auto elem_ty = GetPtrElementPrimType(op->ty);
        if (elem_ty.has_value() && IsFp4Scalar(elem_ty.value())) {
          Type ret_ty = op->ty;
          if (const auto *pt = ret_ty.as<PtrTypeObj>()) {
            ret_ty = PtrType(Fp4x2(), pt->scope);
          }
          Expr new_base =
              Mutate(op->args[0], mode).ValueOrUnchanged(op->args[0]);
          PrimExpr byte_off =
              Mutate(op->args[1].as_or_throw<PrimExpr>(), mode)
                  .ValueOrUnchanged(op->args[1].as_or_throw<PrimExpr>());
          return MakePtrByteOffset(ret_ty, std::move(new_base),
                                   std::move(byte_off), op->loc);
        }
      }
    } else if (op->op.same_as(tirx::tensor_data_ptr_op()) &&
               op->args.size() == 1U) {
      if (auto tv = op->args[0].as<TensorVar>()) {
        auto it = remapped_tensors.find(tv.value().get());
        if (it != remapped_tensors.end()) {
          return it->second.data();
        }
      }
    } else if (op->op.same_as(tirx::masked_load_op()) &&
               op->args.size() >= 3U) {
      if (auto tv = op->args[0].as<TensorVar>()) {
        if (IsFp4Var(tv.value().get()) && IsFp4Scalar(tv.value().dtype())) {
          ICHECK_EQ(op->args.size(), 3U)
              << "RewriteFp4ToFp4x2 expects flat (1-D) fp4 buffers";
          TensorVar new_tv = GetOrCreateRemappedTensor(tv.value());
          PrimExpr idx =
              Mutate(op->args[1].as_or_throw<PrimExpr>(), mode)
                  .ValueOrUnchanged(op->args[1].as_or_throw<PrimExpr>());
          Expr mask = Mutate(op->args[2], mode).ValueOrUnchanged(op->args[2]);
          return Expr(Call(Fp4x2(), op->op,
                           {new_tv, HalveEven(idx, "fp4 index"), mask},
                           op->attrs, op->ty_args, op->loc));
        }
      }
    } else if (op->op.same_as(tirx::masked_store_op()) &&
               op->args.size() >= 4U) {
      if (auto tv = op->args[0].as<TensorVar>()) {
        if (IsFp4Var(tv.value().get()) && IsFp4Scalar(tv.value().dtype())) {
          ICHECK_EQ(op->args.size(), 4U)
              << "RewriteFp4ToFp4x2 expects flat (1-D) fp4 buffers";
          TensorVar new_tv = GetOrCreateRemappedTensor(tv.value());
          Expr val = Mutate(op->args[1], mode).ValueOrUnchanged(op->args[1]);
          PrimExpr idx =
              Mutate(op->args[2].as_or_throw<PrimExpr>(), mode)
                  .ValueOrUnchanged(op->args[2].as_or_throw<PrimExpr>());
          Expr mask = Mutate(op->args[3], mode).ValueOrUnchanged(op->args[3]);
          return Expr(Call(op->ty, op->op,
                           {new_tv, val, HalveEven(idx, "fp4 index"), mask},
                           op->attrs, op->ty_args, op->loc));
        }
      }
    }
    return StmtExprMutator::Mutate_(op, mode);
  }
};

tirx::Function RewriteFp4ToFp4x2PrimFunc(tirx::Function f) {
  if (!f.defined() || !f->body.defined())
    return f;

  auto fp4_vars = Fp4StorageCollector::Collect(f);
  if (fp4_vars.empty())
    return f;

  std::unordered_set<const VarObj *> param_vars;
  for (const Var &p : f->params) {
    param_vars.insert(p.get());
  }

  auto mutator = ffi::make_object<Fp4ToFp4x2Mutator>(std::move(fp4_vars),
                                                     std::move(param_vars));
  auto res = mutator->Mutate(f->body, ffi::InplaceMode::kDisallow);
  if (!res.UnchangedOrSameAs(f->body) ||
      !mutator->pending_param_binds.empty()) {
    SeqStmt new_body = std::move(res).ValueOrUnchanged(f->body);
    if (!mutator->pending_param_binds.empty()) {
      ffi::Array<Stmt> stmts = mutator->pending_param_binds;
      for (const Stmt &s : new_body->seq) {
        stmts.push_back(s);
      }
      new_body = SeqStmt(std::move(stmts), new_body->loc);
    }
    f.CopyOnWrite()->body = std::move(new_body);
  }
  if (!mutator->remapped_tensors.empty() && f->attrs.defined() &&
      HasTrackedAttr(f->attrs)) {
    ffi::Map<Var, Var> vmap = mutator->BuildVarRemap();
    ffi::Map<ffi::String, ffi::Any> dict = f->attrs->dict;
    if (RemapAttrDict(&dict, vmap, mutator->param_vars())) {
      f.CopyOnWrite()->attrs = DictAttrs(std::move(dict));
    }
  }
  return f;
}

} // namespace

using namespace tirx::transform;

namespace transform {

tvm::transform::Pass RewriteFp4ToFp4x2() {
  auto pass_func = [](tirx::Function f, const IRModule &m, PassContext ctx) {
    (void)m;
    (void)ctx;
    return RewriteFp4ToFp4x2PrimFunc(std::move(f));
  };
  return CreateFunctionPass(pass_func, 0, "tl.RewriteFp4ToFp4x2");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.RewriteFp4ToFp4x2", RewriteFp4ToFp4x2);
}

} // namespace transform

} // namespace tl
} // namespace tvm
