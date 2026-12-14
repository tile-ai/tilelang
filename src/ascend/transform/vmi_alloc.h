/*!
 * \file vmi_alloc.h
 * \brief Ascend PTO decoding and validation of VMI allocation markers.
 *
 * The marker contract is defined in ascend/transform/attr.h.  A frontend block
 * map, a scoped RegionStmt carrier, and the final alloc_tensor Bind annotation
 * are the three representations of the same TensorVar -> kind metadata.  This
 * header owns the representation-independent parser/contract checks used by
 * early unroll, NormalizePTOAllocMarkers, ImportPTOAllocMarkers and Ascend PTO
 * code generation, plus the whole-function collector used by the normalization,
 * import and code-generation stages.  It must not depend on code generation.
 */

#ifndef TVM_TL_ASCEND_TRANSFORM_VMI_ALLOC_H_
#define TVM_TL_ASCEND_TRANSFORM_VMI_ALLOC_H_

#include "ascend/transform/attr.h"
#include "op/builtin.h"
#include "op/operator.h"
#include "support/check.h"
#include "op/tl_ops.h"
#include "support/prim_expr_utils.h"

#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <tvm/ffi/any.h>
#include <tvm/ffi/container/map.h>
#include <tvm/ffi/extra/structural_visit.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/op.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/type.h>

namespace tvm {
namespace tl {
namespace vmi {

// Owning maps: cloned/intermediate Vars stay alive for the whole pass even
// after the IR node that first produced them is replaced.
using AllocKindMap =
    std::unordered_map<Var, ffi::String, ffi::ObjectPtrHash,
                       ffi::ObjectPtrEqual>;
using AllocationList =
    std::unordered_map<Var, std::vector<tirx::TensorVar>, ffi::ObjectPtrHash,
                       ffi::ObjectPtrEqual>;

/*!
 * \brief Marked allocations grouped by their backing TensorVar.
 *
 * `kinds` contains only root TensorVars with an active allocation.
 * `allocations` contains every actual allocation/view that shares a marked
 * root TensorVar. `carrier_datas` and `annotation_datas` record which root
 * TensorVars already have a temporary RegionStmt carrier or a final allocation
 * annotation, so a second normalization emits no duplicate marker authority.
 */
struct AllocMarkers {
  AllocKindMap kinds;
  AllocationList allocations;
  std::unordered_set<Var, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>
      carrier_datas;
  std::unordered_set<Var, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>
      annotation_datas;
};

/*!
 * \brief Validate one allocation kind value.
 * \param kind The encoded kind.
 * \param context Caller description used in diagnostics.
 * \return The validated kind.
 */
inline ffi::String CheckAllocKind(const ffi::String &kind,
                                  const char *context) {
  ICHECK(kind == tl::attr::kVmiAllocKindData ||
         kind == tl::attr::kVmiAllocKindDataArray)
      << context << " supports only `" << tl::attr::kVmiAllocKindData
      << "` and `" << tl::attr::kVmiAllocKindDataArray << "` for `"
      << tl::attr::kVmiAllocKind << "`, got `" << kind << "`";
  return kind;
}

/*!
 * \brief Return true if \p op is a temporary RegionStmt carrier for a single
 *        VMI allocation kind.
 */
inline bool IsAllocKindCarrier(const RegionStmtObj *op) {
  if (op == nullptr || !op->op.same_as(tl::region_op::code_block())) {
    return false;
  }
  auto val = op->attrs->dict.Get(tl::attr::kVmiAllocKind);
  return val.has_value() &&
         (val.value().try_cast<ffi::String>().has_value() ||
          val.value().as<StringImmObj>() != nullptr);
}

/*!
 * \brief Construct a temporary RegionStmt carrier for a VMI allocation kind.
 */
inline RegionStmt MakeAllocKindCarrier(const Var &data,
                                       const ffi::String &kind,
                                       Stmt body,
                                       Location loc = UnknownLoc()) {
  ffi::Map<ffi::String, ffi::Any> attrs;
  attrs.Set(tl::attr::kVmiAllocKind,
            CheckAllocKind(kind, "MakeAllocKindCarrier"));
  return RegionStmt(tl::region_op::code_block(), {data}, {},
                    DictAttrs(std::move(attrs)),
                    SeqStmt(std::move(body)), {}, std::move(loc));
}

/*!
 * \brief Decode one temporary allocation-kind RegionStmt carrier.
 * \param op The RegionStmt node.
 * \param kind Receives the validated allocation kind.
 * \param context Caller description used in diagnostics.
 * \return The allocation TensorVar named by the carrier.
 */
inline Var DecodeAllocKindCarrier(const RegionStmtObj *op,
                                  ffi::String *kind, const char *context) {
  ICHECK(op != nullptr && kind != nullptr &&
         op->op.same_as(tl::region_op::code_block()))
      << context << " received an invalid `" << tl::attr::kVmiAllocKind
      << "` carrier";
  auto val = op->attrs->dict.Get(tl::attr::kVmiAllocKind);
  ICHECK(val.has_value()) << context << " expected an `"
                          << tl::attr::kVmiAllocKind << "` carrier";
  ffi::String parsed_kind;
  if (auto s = val.value().try_cast<ffi::String>()) {
    parsed_kind = s.value();
  } else if (const auto *imm = val.value().as<StringImmObj>()) {
    parsed_kind = imm->value;
  } else {
    LOG(FATAL) << context << " `" << tl::attr::kVmiAllocKind
               << "` carrier value must be a string allocation kind, got "
               << val.value().GetTypeKey();
  }
  ICHECK_EQ(op->args.size(), 1U)
      << context << " `" << tl::attr::kVmiAllocKind
      << "` carrier must carry exactly 1 TensorVar argument, got "
      << op->args.size();
  const auto *data = op->args[0].as<VarObj>();
  ICHECK(data != nullptr) << context << " `" << tl::attr::kVmiAllocKind
                          << "` carrier arg must be a Var/TensorVar, got "
                          << op->args[0].GetTypeKey();
  *kind = CheckAllocKind(parsed_kind, context);
  return ffi::GetRef<Var>(data);
}

/*!
 * \brief Check whether a dtype can back a mutable VMI data slot.
 * \param dtype The allocation (possibly vector) dtype.
 * \param dtype_tag Optional Scheme A dtype tag (e.g., "tfloat32").
 * \return true for numeric, non-bool element types supported by local.var.
 */
inline bool IsDataElementType(
    PrimType dtype,
    const ffi::Optional<ffi::String> &dtype_tag = std::nullopt) {
  if (dtype.IsVoid()) {
    return false;
  }
  PrimType element =
      dtype.IsScalar() ? dtype : PrimType(dtype.code(), dtype.bits(), 1);
  if (tl::IsBoolType(element) ||
      element.MatchesCode(DLDataTypeCode::kDLOpaqueHandle) ||
      element.IsVoid()) {
    return false;
  }
  if (tl::IsTFloat32Tag(dtype_tag)) {
    return element.MatchesElementType(DLDataTypeCode::kDLFloat, 32);
  }
  if (element.MatchesCode(DLDataTypeCode::kDLFloat4_e2m1fn,
                          DLDataTypeCode::kDLFloat8_e4m3,
                          DLDataTypeCode::kDLFloat8_e4m3fn,
                          DLDataTypeCode::kDLFloat8_e5m2,
                          DLDataTypeCode::kDLBfloat)) {
    if (element.MatchesCode(DLDataTypeCode::kDLBfloat)) {
      return element.bits() == 16;
    }
    return true;
  }
  if (element.MatchesCode(DLDataTypeCode::kDLFloat)) {
    return element.bits() == 16 || element.bits() == 32;
  }
  if (tl::IsIntType(element) || tl::IsUIntType(element)) {
    return element.bits() == 8 || element.bits() == 16 ||
           element.bits() == 32 || element.bits() == 64;
  }
  return false;
}

/*!
 * \brief Validate the storage contract of one marked allocation/view.
 * \param tensor The actual allocation or view.
 * \param context Caller description used in diagnostics.
 */
inline void ValidateDataSlot(const tirx::TensorVar &tensor,
                             const char *context) {
  ICHECK(tensor.get() != nullptr)
      << context << " received an undefined allocation";
  ffi::String scope = tensor.scope().name();
  ICHECK(scope == "local.var")
      << context << " `" << tl::attr::kVmiAllocKind
      << "` may only mark a local.var allocation, got scope `" << scope
      << "` for buffer `" << tensor->name << "`";
  ICHECK_EQ(tensor.shape().size(), 1U)
      << context << " `" << tl::attr::kVmiAllocKind
      << "` requires a single-element slot, got rank " << tensor.shape().size()
      << " for buffer `" << tensor->name << "`";
  auto extent = tl::AsConstInt(tensor.shape()[0]);
  ICHECK(extent.has_value() && *extent == 1)
      << context << " `" << tl::attr::kVmiAllocKind
      << "` requires shape (1,), got " << tensor.shape()[0] << " for buffer `"
      << tensor->name << "`";
  ICHECK(IsDataElementType(tensor.dtype()))
      << context << " `" << tl::attr::kVmiAllocKind
      << "` requires a numeric non-bool element type, got " << tensor.dtype()
      << " for buffer `" << tensor->name << "`";
}

/*!
 * \brief Check whether a dtype can back a VMI register array.
 * \param dtype The allocation (vector) dtype.
 * \param dtype_tag Optional Scheme A dtype tag ("tfloat32", "float4_e2m1_unpacked").
 * \return true for numeric, non-bool, non-handle element types.
 *
 * Unlike IsDataElementType this keeps every numeric width and lane count the
 * frontend can construct; instruction-level limits stay with each operation.
 */
inline bool IsDataArrayElementType(
    PrimType dtype,
    const ffi::Optional<ffi::String> &dtype_tag = std::nullopt) {
  if (dtype.IsVoid()) {
    return false;
  }
  PrimType element =
      dtype.IsScalar() ? dtype : PrimType(dtype.code(), dtype.bits(), 1);
  if (tl::IsBoolType(element) ||
      element.MatchesCode(DLDataTypeCode::kDLOpaqueHandle) ||
      element.IsVoid()) {
    return false;
  }
  if (tl::IsTFloat32Tag(dtype_tag)) {
    return element.MatchesElementType(DLDataTypeCode::kDLFloat, 32);
  }
  if (tl::IsFloat4E2M1UnpackedTag(dtype_tag)) {
    return element.MatchesElementType(DLDataTypeCode::kDLUInt, 8);
  }
  return tl::IsIntType(element) || tl::IsUIntType(element) ||
         tl::IsFloatType(element);
}

/*!
 * \brief Validate the storage contract of one marked register array allocation.
 * \param tensor The actual allocation.
 * \param context Caller description used in diagnostics.
 *
 * Access views are checked separately by the consumers: flattening may change
 * their rank and shape, so only the actual allocation must keep a positive,
 * static, multidimensional shape.
 */
inline void ValidateDataArray(const tirx::TensorVar &tensor,
                              const char *context) {
  ICHECK(tensor.get() != nullptr)
      << context << " received an undefined allocation";
  ffi::String scope = tensor.scope().name();
  ICHECK(scope == "local") << context << " `" << tl::attr::kVmiAllocKind
                           << "` `" << tl::attr::kVmiAllocKindDataArray
                           << "` may only mark a local allocation, got scope `"
                           << scope << "` for buffer `" << tensor->name
                           << "`";
  ICHECK(!tensor.dtype().IsScalableVector() && tensor.dtype().lanes() > 1)
      << context << " `" << tl::attr::kVmiAllocKind << "` `"
      << tl::attr::kVmiAllocKindDataArray
      << "` requires a multi-lane vector element dtype, got " << tensor.dtype()
      << " for buffer `" << tensor->name << "`";
  ICHECK(!tensor.shape().empty())
      << context << " `" << tl::attr::kVmiAllocKind << "` `"
      << tl::attr::kVmiAllocKindDataArray
      << "` requires at least one array dimension, got a rank-0 allocation "
         "for buffer `"
      << tensor->name << "`";
  for (const PrimExpr &dim : tensor.shape()) {
    auto extent = tl::AsConstInt(dim);
    ICHECK(extent.has_value() && *extent > 0)
        << context << " `" << tl::attr::kVmiAllocKind << "` `"
        << tl::attr::kVmiAllocKindDataArray
        << "` requires every array dimension to be a positive compile-time "
           "integer, got "
        << dim << " for buffer `" << tensor->name << "`";
  }
  ICHECK(IsDataArrayElementType(tensor.dtype()))
      << context << " `" << tl::attr::kVmiAllocKind << "` `"
      << tl::attr::kVmiAllocKindDataArray
      << "` requires a numeric non-bool element type, got " << tensor.dtype()
      << " for buffer `" << tensor->name << "`";
}

/*!
 * \brief Validate one marked allocation against the contract of its kind.
 * \param tensor The actual allocation.
 * \param kind The allocation kind.
 * \param context Caller description used in diagnostics.
 */
inline void ValidateAllocation(const tirx::TensorVar &tensor,
                               const ffi::String &kind, const char *context) {
  ffi::String checked = CheckAllocKind(kind, context);
  if (checked == tl::attr::kVmiAllocKindDataArray) {
    ValidateDataArray(tensor, context);
    return;
  }
  ValidateDataSlot(tensor, context);
}

/*!
 * \brief Merge one allocation kind into a TensorVar -> kind table.
 * \param kinds The accumulated owning table.
 * \param data The allocation TensorVar (kept alive by the table).
 * \param kind The validated kind.
 * \param context Caller description used in diagnostics.
 */
inline void MergeAllocKind(AllocKindMap *kinds, const Var &data,
                           ffi::String kind, const char *context) {
  ICHECK(kinds != nullptr && data.defined())
      << context << " received an invalid `" << tl::attr::kVmiAllocKind
      << "` entry";
  auto it = kinds->find(data);
  if (it == kinds->end()) {
    kinds->emplace(data, std::move(kind));
    return;
  }
  ICHECK(it->second == kind)
      << context << " has conflicting `" << tl::attr::kVmiAllocKind
      << "` entries for one allocation: `" << it->second << "` vs `" << kind
      << "`";
}

/*!
 * \brief Decode a block-level `Var -> String` allocation kind map.
 * \param value The annotation value.
 * \param kinds The accumulated owning table.
 * \param context Caller description used in diagnostics.
 */
inline void CollectAllocKindMap(const ffi::Any &value, AllocKindMap *kinds,
                                const char *context) {
  auto map = value.try_cast<ffi::Map<ffi::Any, ffi::Any>>();
  ICHECK(map.has_value())
      << context << " expects `" << tl::attr::kVmiAllocKind
      << "` to be a map from allocation Vars to strings, got "
      << value.GetTypeKey();
  for (const auto &kv : map.value()) {
    const auto *data = kv.first.as<VarObj>();
    ICHECK(data != nullptr) << context << " `" << tl::attr::kVmiAllocKind
                            << "` map keys must be allocation Vars, got "
                            << kv.first.GetTypeKey();
    auto kind = kv.second.try_cast<ffi::String>();
    ICHECK(kind.has_value())
        << context << " `" << tl::attr::kVmiAllocKind
        << "` map values must be strings, got " << kv.second.GetTypeKey();
    CheckAllocKind(kind.value(), context);
    MergeAllocKind(kinds, ffi::GetRef<Var>(data), kind.value(), context);
  }
}

/*!
 * \brief Read and validate an allocation-level kind annotation.
 * \param annotations The allocation annotations.
 * \param context Caller description used in diagnostics.
 * \return The kind when present.
 */
inline std::optional<ffi::String>
FindAllocKind(const ffi::Map<ffi::String, ffi::Any> &annotations,
              const char *context) {
  auto it = annotations.find(tl::attr::kVmiAllocKind);
  if (it == annotations.end()) {
    return std::nullopt;
  }
  if (auto kind = (*it).second.try_cast<ffi::String>()) {
    return CheckAllocKind(kind.value(), context);
  }
  if (const auto *imm = (*it).second.as<StringImmObj>()) {
    return CheckAllocKind(imm->value, context);
  }
  LOG(FATAL) << context << " allocation `" << tl::attr::kVmiAllocKind
             << "` must be a string, got " << (*it).second.GetTypeKey();
  return std::nullopt;
}

/*!
 * \brief Resolve a decl_tensor pointer expression to a tracked alloc_tensor
 *        root Var if present.
 */
inline ffi::Optional<Var> ResolveVmiAllocRoot(
    const Expr &ptr,
    const std::unordered_map<Var, Var, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>
        &alloc_data_map) {
  Expr cur = ptr;
  while (true) {
    if (auto tv = cur.as<tirx::TensorVar>()) {
      auto it = alloc_data_map.find(tv.value());
      return it != alloc_data_map.end() ? ffi::Optional<Var>(it->second)
                                        : std::nullopt;
    }
    if (auto v = cur.as<Var>()) {
      auto it = alloc_data_map.find(v.value());
      return it != alloc_data_map.end() ? ffi::Optional<Var>(it->second)
                                        : std::nullopt;
    }
    if (const auto *load = cur.as<TensorLoadObj>()) {
      cur = load->source;
      continue;
    }
    if (const auto *call = cur.as<CallObj>()) {
      if (!call->args.empty() &&
          (call->op.same_as(tirx::tensor_data_ptr_op()) ||
           call->op.same_as(tirx::reinterpret_op()) ||
           call->op.same_as(tirx::ptr_byte_offset_op()) ||
           call->op.same_as(tirx::handle_add_byte_offset_op()) ||
           call->op.same_as(tl::tvm_access_ptr()) ||
           call->op.same_as(tl::access_ptr()))) {
        cur = call->args[0];
        continue;
      }
    }
    return std::nullopt;
  }
}

/*!
 * \brief Collect marked allocations from a statement.
 *
 * Block maps, scoped RegionStmt carriers, and final alloc_tensor Bind
 * annotations are all accepted.  A map entry without an active allocation is a
 * residual entry and is ignored; a carrier without an active allocation is an
 * error because a consumer emitted it for a real allocation.  Only TensorVars
 * that are actually marked get contract checks; unmarked allocations keep their
 * previous, unconstrained behavior.  Every allocation/view that shares a marked
 * root TensorVar is validated, and differing dtypes/lanes are diagnosed.
 */
inline void CollectAllocMarkers(const Stmt &stmt, AllocMarkers *markers,
                                const char *context) {
  ICHECK(markers != nullptr) << context << " received no marker storage";
  markers->kinds.clear();
  markers->allocations.clear();
  markers->carrier_datas.clear();
  markers->annotation_datas.clear();

  AllocationList all_allocations;
  std::unordered_map<Var, Var, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>
      alloc_data_map;
  ffi::StructuralWalk<ffi::WalkOrder::kPreOrder>(
      stmt,
      [&](const BindObj *bind) -> ffi::Expected<ffi::WalkResult> {
        const auto *call = bind->value.as<CallObj>();
        auto tv = bind->var.as<tirx::TensorVar>();
        if (call != nullptr && tv.has_value()) {
          if (call->op.same_as(tirx::alloc_tensor_op())) {
            all_allocations[tv.value()].push_back(tv.value());
            alloc_data_map.insert_or_assign(tv.value(), tv.value());
          } else if (call->op.same_as(tirx::decl_tensor_op()) &&
                     !call->args.empty()) {
            if (auto base = ResolveVmiAllocRoot(call->args[0], alloc_data_map)) {
              all_allocations[base.value()].push_back(tv.value());
              alloc_data_map.insert_or_assign(tv.value(), base.value());
            }
          }
        }
        return ffi::WalkResult::Advance();
      });

  ffi::StructuralWalk<ffi::WalkOrder::kPostOrder>(
      stmt,
      [&](const StmtObj *obj) -> ffi::Expected<ffi::WalkResult> {
        if (obj->IsInstance<RegionStmtObj>()) {
          const auto *region = static_cast<const RegionStmtObj *>(obj);
          if (IsAllocKindCarrier(region)) {
            ffi::String kind;
            Var data = DecodeAllocKindCarrier(region, &kind, context);
            markers->carrier_datas.insert(data);
            MergeAllocKind(&markers->kinds, data, kind, context);
            return ffi::WalkResult::Advance();
          }
          if (auto annotation = region->attrs->dict.Get(tl::attr::kVmiAllocKind)) {
            AllocKindMap parsed;
            CollectAllocKindMap(annotation.value(), &parsed, context);
            for (const auto &[data, kind] : parsed) {
              if (all_allocations.find(data) == all_allocations.end()) {
                // Residual entry whose allocation no longer exists.  It is never
                // matched by name and is removed with the consumed block map.
                continue;
              }
              MergeAllocKind(&markers->kinds, data, kind, context);
            }
          }
          return ffi::WalkResult::Advance();
        }
        if (obj->IsInstance<BindObj>()) {
          const auto *bind = static_cast<const BindObj *>(obj);
          const auto *call = bind->value.as<CallObj>();
          auto tv = bind->var.as<tirx::TensorVar>();
          if (call != nullptr && tv.has_value() &&
              call->op.same_as(tirx::alloc_tensor_op())) {
            auto kind = FindAllocKind(GetCallAnnotations(call), context);
            if (kind.has_value()) {
              markers->annotation_datas.insert(tv.value());
              MergeAllocKind(&markers->kinds, tv.value(), kind.value(),
                             context);
            }
          }
        }
        return ffi::WalkResult::Advance();
      });

  for (const Var &data : markers->carrier_datas) {
    ICHECK(all_allocations.find(data) != all_allocations.end())
        << context << " found an `" << tl::attr::kVmiAllocKind
        << "` carrier for TensorVar `" << data->name
        << "` without an active allocation";
  }

  for (const auto &[data, kind] : markers->kinds) {
    auto allocation = all_allocations.find(data);
    ICHECK(allocation != all_allocations.end())
        << context << " `" << tl::attr::kVmiAllocKind
        << "` marks a TensorVar without an active allocation";
    const std::vector<tirx::TensorVar> &tensors = allocation->second;
    ICHECK(!tensors.empty())
        << context << " `" << tl::attr::kVmiAllocKind
        << "` marks a TensorVar without an allocation view";
    for (const tirx::TensorVar &tv : tensors) {
      ValidateAllocation(tv, kind, context);
    }
    for (size_t i = 1; i < tensors.size(); ++i) {
      ICHECK(tensors[i].dtype() == tensors.front().dtype())
          << context << " marked VMI allocation has conflicting dtype views: "
          << tensors.front().dtype() << " vs " << tensors[i].dtype();
    }
    markers->allocations[data] = tensors;
  }
}

} // namespace vmi
} // namespace tl
} // namespace tvm

#endif // TVM_TL_ASCEND_TRANSFORM_VMI_ALLOC_H_
