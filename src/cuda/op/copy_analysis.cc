/*!
 * \file tl/cuda/op/copy_analysis.cc
 * \brief CUDA copy instruction classification helpers.
 */

#include "cuda/op/copy.h"
#include "support/analyzer_context.h"
#include "support/check.h"
#include "op/tl_ops.h"
#include "support/prim_expr_utils.h"
#include <tvm/ir/prim/op.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>

#include "cuda/op/builtin.h"
#include "cuda/target_utils.h"
#include "op/utils.h"

#include <optional>
#include <sstream>
#include <utility>

namespace tvm {
namespace tl {
namespace cuda {

using namespace tirx;
using namespace ffi;

namespace {

Optional<String> GetSrcDtypeTag(const CopyNode &op,
                                const CopyAnalysisContext &ctx) {
  if (op.src_dtype_tag.has_value()) {
    return op.src_dtype_tag;
  }
  return GetTensorDtypeTag(ctx.dtype_tags, op.src);
}

Optional<String> GetDstDtypeTag(const CopyNode &op,
                                const CopyAnalysisContext &ctx) {
  if (op.dst_dtype_tag.has_value()) {
    return op.dst_dtype_tag;
  }
  return GetTensorDtypeTag(ctx.dtype_tags, op.dst);
}

int TMAPayloadElementBits(PrimType dtype,
                          const Optional<String> &dtype_tag = std::nullopt) {
  if (IsFloat4E2M1UnpackedTag(dtype_tag)) {
    return 4;
  }
  return dtype.bits();
}

PrimExpr TMABytesFromElements(PrimExpr elements, int bits) {
  PrimExpr elements_i64 = prim::cast(elements, PrimType::Int(64));
  if (bits % 8 == 0) {
    return elements_i64 * IntImm::Int64(bits / 8);
  }
  return prim::FloorDiv(elements_i64 * IntImm::Int64(bits) + IntImm::Int64(7),
                        IntImm::Int64(8));
}

PrimExpr
TMAGlobalBytesFromElements(PrimExpr elements, PrimType dtype,
                           const Optional<String> &dtype_tag = std::nullopt) {
  return TMABytesFromElements(elements,
                              TMAPayloadElementBits(dtype, dtype_tag));
}

PrimExpr
TMAGlobalBitsFromElements(PrimExpr elements, PrimType dtype,
                          const Optional<String> &dtype_tag = std::nullopt) {
  return prim::cast(elements, PrimType::Int(64)) *
         IntImm::Int64(TMAPayloadElementBits(dtype, dtype_tag));
}

bool GetBoolAnnotation(const CopyNode &op, const char *key) {
  return TryGetBoolAnnotation(op.annotations, key).value_or(false);
}

bool GetDisableTMA(const CopyNode &op) {
  return GetBoolAnnotation(op, "disable_tma");
}

bool GetIsTmaCopy(const CopyNode &op) {
  return GetBoolAnnotation(op, "is_tma_copy");
}

int64_t GetClusterMask(const CopyNode &op) {
  return TryGetIntAnnotation(op.annotations, "cluster_mask").value_or(0);
}

bool GetIsAsyncCopy(const CopyNode &op) {
  if (GetBoolAnnotation(op, "is_async_copy")) {
    return true;
  }
  return GetBoolAnnotation(op, "force_cp_async");
}

bool GetNoImplicitAsyncCommitWait(const CopyNode &op) {
  return GetBoolAnnotation(op, attr::kAsyncCopyNoImplicitCommitWait);
}

bool GetTmaDescriptorBaseIsDeviceBound(const CopyNode &op) {
  return GetBoolAnnotation(op, attr::kTmaDescriptorBaseIsDeviceBound);
}

enum class PreferredCopyInstruction {
  kAuto,
  kTMA,
  kCPAsync,
  kSync,
};

constexpr const char *kPreferInstruction = "prefer_instruction";

constexpr std::pair<const char *, PreferredCopyInstruction>
    kPreferredCopyInstructions[] = {
        {"tma", PreferredCopyInstruction::kTMA},
        {"cp_async", PreferredCopyInstruction::kCPAsync},
        {"sync", PreferredCopyInstruction::kSync},
};

std::optional<std::string> GetStringAnnotation(const CopyNode &op,
                                               const char *key) {
  auto val = op.annotations.Get(key);
  if (!val.has_value()) {
    return std::nullopt;
  }
  if (auto s = val.value().try_cast<String>()) {
    return std::string(s.value());
  }
  if (const auto *str = val.value().as<StringImmObj>()) {
    return std::string(str->value);
  }
  LOG(FATAL) << "T.copy " << key << " annotation must be a string, but got "
             << val.value().GetTypeKey();
  return std::nullopt;
}

PreferredCopyInstruction
ParsePreferredCopyInstruction(const std::string &prefer) {
  for (const auto &[name, inst] : kPreferredCopyInstructions) {
    if (prefer == name) {
      return inst;
    }
  }
  LOG(FATAL) << "Unsupported T.copy prefer_instruction=\"" << prefer
             << "\". Expected one of: \"tma\", \"cp_async\", \"sync\".";
  return PreferredCopyInstruction::kAuto;
}

PreferredCopyInstruction GetPreferredInstruction(const CopyNode &op) {
  if (auto prefer = GetStringAnnotation(op, kPreferInstruction)) {
    return ParsePreferredCopyInstruction(prefer.value());
  }
  return PreferredCopyInstruction::kAuto;
}

bool CheckGlobalStrides(const TensorVar &buffer,
                        const Optional<String> &dtype_tag,
                        AnalyzerContext *analyzer, bool emit_diagnostics) {
  auto pattern = tirx::MatchShapeStridePattern(buffer.ty());
  if (!pattern.has_value()) {
    if (emit_diagnostics) {
      DLOG(WARNING) << "TMA bulk copy requires a strided layout for buffer "
                    << buffer->name << ", fallback to normal copy.";
    }
    return false;
  }
  const Array<PrimExpr> &strides = pattern.value().get<1>();

  if (!strides.empty() &&
      analyzer->CanProve(strides[strides.size() - 1] !=
                             MakeOne(strides[strides.size() - 1].ty()),
                         sym::ProofStrength::kSymbolicBound)) {
    if (emit_diagnostics) {
      DLOG(WARNING)
          << "TMA bulk copy requires contiguous innermost global stride"
          << ", but got " << strides[strides.size() - 1] << " for buffer "
          << buffer->name << ", fallback to normal copy.";
    }
    return false;
  }

  for (size_t i = 0; i + 1 < strides.size(); ++i) {
    PrimExpr stride_bytes =
        TMAGlobalBytesFromElements(strides[i], buffer.dtype(), dtype_tag);
    if (analyzer->CanProve(prim::FloorMod(stride_bytes, IntImm::Int64(16)) !=
                               IntImm::Int64(0),
                           sym::ProofStrength::kSymbolicBound)) {
      if (emit_diagnostics) {
        DLOG(WARNING) << "TMA bulk copy cannot support a global stride of "
                      << stride_bytes << " for buffer " << buffer->name
                      << ", fallback to normal copy.";
      }
      return false;
    }
    if (auto stride = AsConstInt(analyzer->Simplify(stride_bytes))) {
      if (*stride >= (int64_t{1} << 40)) {
        if (emit_diagnostics) {
          DLOG(WARNING) << "TMA bulk copy cannot support a global stride of "
                        << stride_bytes << " for buffer " << buffer->name
                        << ", fallback to normal copy.";
        }
        return false;
      }
    }
  }
  return true;
}

bool CheckBulkLoad(const CopyNode &op, const CopyAnalysisContext &ctx,
                   AnalyzerContext *analyzer, bool check_last_dim,
                   bool emit_diagnostics) {
  if (!TargetHasBulkCopy(ctx.target)) {
    return false;
  }
  if (!IsGlobalBuffer(op.src) || !IsSharedBuffer(op.dst)) {
    return false;
  }
  Optional<String> src_tag = GetSrcDtypeTag(op, ctx);
  Optional<String> dst_tag = GetDstDtypeTag(op, ctx);
  if (check_last_dim &&
      analyzer->CanProve(
          prim::FloorMod(
              TMAGlobalBitsFromElements(
                  op.src_range[op.src_range.size() - 1]->extent, op.src.dtype(),
                  src_tag),
              IntImm::Int64(128)) != IntImm::Int64(0),
          sym::ProofStrength::kSymbolicBound)) {
    if (emit_diagnostics) {
      DLOG(WARNING)
          << "src range must have last dim multiple of 16 for tma bulk load "
          << op.src->name << " range "
          << op.src_range[op.src_range.size() - 1]->extent << " * "
          << TMAPayloadElementBits(op.src.dtype(), src_tag)
          << " bits % 128 != 0";
    }
    return false;
  }

  if (!IsValidTMALoadDtypePair(op.src.dtype(), op.dst.dtype(), src_tag,
                               dst_tag)) {
    if (emit_diagnostics) {
      DLOG(WARNING) << "src and dst must have compatible dtypes for tma load "
                    << op.src->name << " vs. " << op.dst->name << " dtype "
                    << op.src.dtype() << " vs. " << op.dst.dtype()
                    << " will be fallback to normal copy";
    }
    return false;
  }
  return CheckGlobalStrides(op.src, src_tag, analyzer, emit_diagnostics);
}

bool CheckBulkStore(const CopyNode &op, const CopyAnalysisContext &ctx,
                    AnalyzerContext *analyzer, bool check_last_dim,
                    bool emit_diagnostics) {
  if (!TargetHasBulkCopy(ctx.target)) {
    return false;
  }
  if (!IsSharedBuffer(op.src) || !IsGlobalBuffer(op.dst)) {
    return false;
  }
  Optional<String> src_tag = GetSrcDtypeTag(op, ctx);
  Optional<String> dst_tag = GetDstDtypeTag(op, ctx);
  if (check_last_dim &&
      analyzer->CanProve(
          prim::FloorMod(
              TMAGlobalBitsFromElements(
                  op.dst_range[op.dst_range.size() - 1]->extent, op.dst.dtype(),
                  dst_tag),
              IntImm::Int64(128)) != IntImm::Int64(0),
          sym::ProofStrength::kSymbolicBound)) {
    if (emit_diagnostics) {
      DLOG(WARNING)
          << "dst range must have last dim multiple of 16 for tma bulk store "
          << op.dst->name << " range "
          << op.dst_range[op.dst_range.size() - 1]->extent << " * "
          << TMAPayloadElementBits(op.dst.dtype(), dst_tag)
          << " bits % 128 != 0";
    }
    return false;
  }
  if (!IsValidTMAStoreDtypePair(op.dst.dtype(), op.src.dtype(), dst_tag,
                                src_tag)) {
    if (emit_diagnostics) {
      DLOG(WARNING) << "src and dst must have compatible dtypes for tma store "
                    << op.src->name << " vs. " << op.dst->name << " dtype "
                    << op.src.dtype() << " vs. " << op.dst.dtype()
                    << " will be fallback to normal copy";
    }
    return false;
  }
  return CheckGlobalStrides(op.dst, dst_tag, analyzer, emit_diagnostics);
}

bool IsSemanticallyLinearLayout(const Layout &layout,
                                const Array<PrimExpr> &shape,
                                AnalyzerContext *analyzer) {
  Array<PrimExpr> input_shape = layout->InputShape();
  if (input_shape.size() != shape.size()) {
    return false;
  }
  for (size_t i = 0; i < shape.size(); ++i) {
    if (!analyzer->CanProveEqual(input_shape[i], shape[i])) {
      return false;
    }
  }

  Layout linear_layout = MakeLinearLayout(shape);
  Array<PrimExpr> input_vars;
  input_vars.reserve(layout->InputDim());
  for (const PrimVar &v : layout->InputVars()) {
    input_vars.push_back(v);
  }
  return analyzer->CanProveEqual(layout->GetLinearizedForwardIndex(),
                                 linear_layout->ForwardLinearized(input_vars));
}

bool IsContiguousGlobalRegion(const TensorVar &global_tensor,
                              const Array<Range> &global_range,
                              AnalyzerContext *analyzer) {
  const Array<PrimExpr> &shape = global_tensor.shape();
  ICHECK_EQ(global_range.size(), shape.size());
  auto pattern = tirx::MatchShapeStridePattern(global_tensor.ty());
  if (!pattern.has_value()) {
    return false;
  }
  const Array<PrimExpr> &strides = pattern.value().get<1>();
  ICHECK_EQ(strides.size(), shape.size());

  // Pointer-based 1D TMA can coalesce multiple logical dimensions only when
  // every varying dimension is packed directly after its contiguous suffix.
  bool non_full_dim_encountered = false;
  PrimExpr expected_stride = MakeOne(global_tensor.ty()->DefaultIndexType());
  for (int i = static_cast<int>(global_range.size()) - 1; i >= 0; --i) {
    bool is_singleton = analyzer->CanProve(
        global_range[i]->extent == MakeOne(global_range[i]->extent.ty()),
        sym::ProofStrength::kSymbolicBound);
    if (!non_full_dim_encountered) {
      if (!is_singleton &&
          !analyzer->CanProveEqual(strides[i], expected_stride)) {
        return false;
      }

      bool is_full_dim = analyzer->CanProve(
          (global_range[i]->extent == shape[i]) &&
              (global_range[i]->begin == MakeZero(global_range[i]->begin.ty())),
          sym::ProofStrength::kSymbolicBound);
      if (is_full_dim) {
        PrimExpr dim_ext = shape[i];
        if (expected_stride.ty() != dim_ext.ty()) {
          dim_ext = prim::cast(dim_ext, expected_stride.ty());
        }
        expected_stride = expected_stride * dim_ext;
      } else {
        non_full_dim_encountered = true;
      }
    } else if (!is_singleton) {
      return false;
    }
  }
  return true;
}

bool CheckBulkCopy1D(const TensorVar &global_tensor,
                     const TensorVar &shared_tensor,
                     const Optional<String> &shared_tag,
                     const Array<Range> &global_range,
                     const Array<Range> &shared_range,
                     const LayoutMap &layout_map, AnalyzerContext *analyzer) {
  // FP4 packed->unpacked conversion requires a TensorMap descriptor
  // (16U4_ALIGN16B), so it cannot use descriptorless 1D bulk copy.
  if (IsFloat4E2M1UnpackedTag(shared_tag)) {
    return false;
  }
  bool shared_is_contiguous = true;
  if (layout_map.count(shared_tensor)) {
    Layout existing = layout_map.Get(shared_tensor).value();
    shared_is_contiguous =
        IsSemanticallyLinearLayout(existing, shared_tensor.shape(), analyzer);
  }

  bool global_is_contiguous =
      IsContiguousGlobalRegion(global_tensor, global_range, analyzer);

  PrimExpr shared_elements = IntImm::Int64(1);
  for (size_t i = 0; i < shared_range.size(); i++) {
    shared_elements =
        shared_elements * prim::cast(shared_range[i]->extent, PrimType::Int(64));
  }

  PrimExpr global_elements = IntImm::Int64(1);
  for (size_t i = 0; i < global_range.size(); i++) {
    global_elements =
        global_elements * prim::cast(global_range[i]->extent, PrimType::Int(64));
  }

  bool element_match =
      analyzer->CanProveEqual(shared_elements, global_elements);

  PrimExpr total_bits =
      shared_elements * IntImm::Int64(shared_tensor.dtype().bits());

  // Reject only when the total transfer size is provably not 16-byte
  // aligned (e.g. constant shapes like 63 x fp32). Symbolic shapes stay on
  // the 1D TMA path, consistent with the last-dim check in CheckBulkLoad.
  bool total_16b_aligned = !analyzer->CanProve(
      prim::FloorMod(total_bits, IntImm::Int64(128)) != IntImm::Int64(0),
      sym::ProofStrength::kSymbolicBound);

  return shared_is_contiguous && global_is_contiguous && element_match &&
         total_16b_aligned;
}

bool CanProveRegionInBounds(const TensorVar &buffer, const Array<Range> &region,
                            AnalyzerContext *analyzer) {
  const Array<PrimExpr> &shape = buffer.shape();
  if (shape.size() != region.size()) {
    return false;
  }
  for (size_t i = 0; i < region.size(); ++i) {
    PrimExpr min = region[i]->begin;
    PrimExpr extent = region[i]->extent;
    if (!analyzer->CanProve(
            (min >= MakeZero(min.ty())) && (min + extent <= shape[i]),
            sym::ProofStrength::kSymbolicBound)) {
      return false;
    }
  }
  return true;
}

bool CanProveCopyInBounds(const CopyNode &op, AnalyzerContext *analyzer) {
  return CanProveRegionInBounds(op.src, op.src_range, analyzer) &&
         CanProveRegionInBounds(op.dst, op.dst_range, analyzer);
}

bool CheckBulkLoad1D(const CopyNode &op, const CopyAnalysisContext &ctx,
                     const LayoutMap &layout_map, AnalyzerContext *analyzer,
                     bool emit_diagnostics) {
  if (!CheckBulkLoad(op, ctx, analyzer, false, emit_diagnostics)) {
    return false;
  }
  return CheckBulkCopy1D(op.src, op.dst, GetDstDtypeTag(op, ctx), op.src_range,
                         op.dst_range, layout_map, analyzer);
}

bool CheckBulkStore1D(const CopyNode &op, const CopyAnalysisContext &ctx,
                      const LayoutMap &layout_map, AnalyzerContext *analyzer,
                      bool emit_diagnostics) {
  if (!CheckBulkStore(op, ctx, analyzer, false, emit_diagnostics)) {
    return false;
  }
  return CheckBulkCopy1D(op.dst, op.src, GetSrcDtypeTag(op, ctx), op.dst_range,
                         op.src_range, layout_map, analyzer);
}

bool CheckLDSMCopy(const CopyNode &op, Target target) {
  return TargetHasLdmatrix(target) && IsSharedBuffer(op.src) &&
         IsFragmentBuffer(op.dst);
}

bool CheckSTSMCopy(const CopyNode &op, Target target) {
  return TargetHasStmatrix(target) && IsFragmentBuffer(op.src) &&
         IsSharedBuffer(op.dst);
}

bool CheckTMemLoad(const CopyNode &op, Target target) {
  return TargetHasTmem(target) && IsTmemBuffer(op.src) &&
         IsFragmentBuffer(op.dst);
}

bool CheckTMemStore(const CopyNode &op, Target target) {
  return TargetHasTmem(target) && IsFragmentBuffer(op.src) &&
         IsTmemBuffer(op.dst);
}

bool CheckCPAsyncCopyPreconditions(const CopyNode &op,
                                   const CopyAnalysisContext &ctx) {
  return IsGlobalBuffer(op.src) && IsSharedBuffer(op.dst) &&
         op.src.dtype() == op.dst.dtype() &&
         GetSrcDtypeTag(op, ctx) == GetDstDtypeTag(op, ctx);
}

bool CheckCPAsyncCopy(const CopyNode &op, const CopyAnalysisContext &ctx,
                      const LayoutMap &layout_map, AnalyzerContext *analyzer) {
  (void)layout_map;
  (void)analyzer;
  if (!TargetCudaHasAsyncCopy(ctx.target)) {
    return false;
  }
  if (!CheckCPAsyncCopyPreconditions(op, ctx)) {
    return false;
  }
  // Skip vectorize size checks here because the layout is not stable during
  // layout inference and transform classification.
  return true;
}

} // namespace

const char *CopyInstToString(CopyInst inst) {
  switch (inst) {
  case CopyInst::kNormal:
    return "Normal";
  case CopyInst::kLDSM:
    return "LDSM";
  case CopyInst::kSTSM:
    return "STSM";
  case CopyInst::kBulkLoad:
    return "BulkLoad";
  case CopyInst::kBulkStore:
    return "BulkStore";
  case CopyInst::kCPAsync:
    return "CPAsync";
  case CopyInst::kBulkLoad1D:
    return "BulkLoad1D";
  case CopyInst::kBulkStore1D:
    return "BulkStore1D";
  case CopyInst::kTMemLoad:
    return "TMemLoad";
  case CopyInst::kTMemStore:
    return "TMemStore";
  case CopyInst::kBulkLoadGather4:
    return "BulkLoadGather4";
  case CopyInst::kBulkStoreScatter4:
    return "BulkStoreScatter4";
  case CopyInst::kInvalid:
    return "Invalid";
  default:
    return "Unknown";
  }
}

bool CopyInstIsTMALoad(CopyInst inst) {
  return inst == CopyInst::kBulkLoad || inst == CopyInst::kBulkLoad1D;
}

bool CopyInstIsTMAStore(CopyInst inst) {
  return inst == CopyInst::kBulkStore || inst == CopyInst::kBulkStore1D;
}

bool CopyInstIsCPAsync(CopyInst inst) { return inst == CopyInst::kCPAsync; }

namespace {

struct CopyFacts {
  bool cuda_like_target = false;
  bool has_layout_map = false;
  bool layout_dependent_tma_available = false;
  bool pass_context_disables_tma = false;
  bool explicit_tma = false;
  bool explicit_cp_async = false;
  bool no_implicit_async_commit_wait = false;
  bool tma_descriptor_base_is_device_bound = false;
  PreferredCopyInstruction prefer_instruction = PreferredCopyInstruction::kAuto;
  bool disable_tma = false;
  int64_t cluster_mask = 0;
  bool can_bulk_load_1d = false;
  bool can_bulk_store_1d = false;
  bool can_bulk_load = false;
  bool can_bulk_store = false;
  bool can_bulk_load_ignore_last_dim = false;
  bool can_bulk_store_ignore_last_dim = false;
  bool can_cp_async = false;
  bool can_ldsm = false;
  bool can_stsm = false;
  bool can_tmem_load = false;
  bool can_tmem_store = false;
  std::string tma_unavailable_reason;
  std::string async_unavailable_reason;
};

bool IsCudaLikeTarget(Target target) {
  return target.defined() && (TargetIsCuda(target) || TargetIsCuTeDSL(target));
}

CopyInstSelection Supported(CopyInst inst) {
  return CopyInstSelection{inst, true, ""};
}

CopyInstSelection Unsupported(std::string reason) {
  return CopyInstSelection{CopyInst::kInvalid, false, std::move(reason)};
}

std::string MakeTmaUnavailableReason(const CopyNode &op,
                                     const CopyAnalysisContext &ctx) {
  std::ostringstream oss;
  if (GetTmaDescriptorBaseIsDeviceBound(op)) {
    const TensorVar &global_buffer = IsGlobalBuffer(op.src) ? op.src : op.dst;
    oss << "Descriptor-based TMA cannot use global base pointer `"
        << global_buffer->name
        << "` because it is bound inside the device function body. "
           "TensorMap descriptors are encoded on the host; use plain T.copy "
           "to allow a descriptorless or synchronous fallback.";
    return oss.str();
  }
  Optional<String> src_tag = GetSrcDtypeTag(op, ctx);
  Optional<String> dst_tag = GetDstDtypeTag(op, ctx);
  if (IsFloat4E2M1UnpackedTag(src_tag) || IsFloat4E2M1UnpackedTag(dst_tag)) {
    oss << "T.tma_copy() only supports float4_e2m1_unpacked as an FP4 unpack "
           "load from packed global float4_e2m1fn to unpacked shared memory. "
           "The reverse unpacked shared -> packed global TMA store is not "
           "supported. Got src="
        << op.src->name << " (scope=" << op.src.scope()
        << ", dtype=" << op.src.dtype() << "), dst=" << op.dst->name
        << " (scope=" << op.dst.scope() << ", dtype=" << op.dst.dtype() << ").";
    return oss.str();
  }
  oss << "T.tma_copy() requires TMA-capable target and global<->shared copy "
         "pattern, but TMA is not available for src="
      << op.src->name << ", dst=" << op.dst->name;
  return oss.str();
}

std::string MakeAsyncUnavailableReason(const CopyNode &op,
                                       const CopyAnalysisContext &ctx) {
  std::ostringstream oss;
  if (!ctx.target.defined()) {
    oss << "T.async_copy requires a defined target.";
  } else if (!TargetCudaHasAsyncCopy(ctx.target)) {
    oss << "T.async_copy is only supported on targets with cp.async support "
           "(SM80+). Got target="
        << ctx.target->str();
  } else if (!IsGlobalBuffer(op.src) || !IsSharedBuffer(op.dst)) {
    oss << "T.async_copy only supports global->shared/shared.dyn copies. "
           "Got src="
        << op.src->name << " (scope=" << op.src.scope()
        << "), dst=" << op.dst->name << " (scope=" << op.dst.scope() << ").";
  } else if (op.src.dtype() != op.dst.dtype() ||
             GetSrcDtypeTag(op, ctx) != GetDstDtypeTag(op, ctx)) {
    oss << "T.async_copy requires equal byte-addressable dtypes. Got src "
           "dtype="
        << op.src.dtype() << ", dst dtype=" << op.dst.dtype() << ".";
  } else {
    oss << "Explicit async copy semantics require cp.async lowering, but "
           "constraints were not satisfied. Got src="
        << op.src->name << " (scope=" << op.src.scope()
        << ", dtype=" << op.src.dtype() << "), dst=" << op.dst->name
        << " (scope=" << op.dst.scope() << ", dtype=" << op.dst.dtype() << ").";
  }
  return oss.str();
}

bool IsAutoAsyncCopyEnabled(bool default_enabled) {
  using namespace tvm::transform;
  PassContext pass_ctx = PassContext::Current();
  return pass_ctx->GetConfig<bool>(kEnableAsyncCopy).value_or(default_enabled);
}

CopyInst SelectTmaInst(const CopyFacts &facts, bool allow_load,
                       bool allow_store, bool check_last_dim) {
  if (allow_load && facts.can_bulk_load_1d) {
    return CopyInst::kBulkLoad1D;
  }
  if (allow_store && facts.can_bulk_store_1d) {
    return CopyInst::kBulkStore1D;
  }
  if (allow_load && (check_last_dim ? facts.can_bulk_load
                                    : facts.can_bulk_load_ignore_last_dim)) {
    return CopyInst::kBulkLoad;
  }
  if (allow_store && (check_last_dim ? facts.can_bulk_store
                                     : facts.can_bulk_store_ignore_last_dim)) {
    return CopyInst::kBulkStore;
  }
  return CopyInst::kInvalid;
}

CopyInst SelectSyncLikeInst(const CopyFacts &facts) {
  if (facts.can_ldsm) {
    return CopyInst::kLDSM;
  }
  if (facts.can_stsm) {
    return CopyInst::kSTSM;
  }
  if (facts.can_tmem_load) {
    return CopyInst::kTMemLoad;
  }
  if (facts.can_tmem_store) {
    return CopyInst::kTMemStore;
  }
  return CopyInst::kNormal;
}

CopyFacts AnalyzeCopyFacts(const CopyNode &op, const CopyAnalysisContext &ctx) {
  CopyFacts facts;
  facts.cuda_like_target = IsCudaLikeTarget(ctx.target);
  facts.has_layout_map = ctx.layout_map != nullptr;
  facts.explicit_tma = GetIsTmaCopy(op);
  facts.explicit_cp_async = GetIsAsyncCopy(op);
  facts.no_implicit_async_commit_wait = GetNoImplicitAsyncCommitWait(op);
  facts.tma_descriptor_base_is_device_bound =
      GetTmaDescriptorBaseIsDeviceBound(op);
  facts.prefer_instruction = GetPreferredInstruction(op);
  facts.disable_tma = GetDisableTMA(op);
  facts.cluster_mask = GetClusterMask(op);
  facts.tma_unavailable_reason = MakeTmaUnavailableReason(op, ctx);
  facts.async_unavailable_reason = MakeAsyncUnavailableReason(op, ctx);
  facts.pass_context_disables_tma = tvm::transform::PassContext::Current()
                                        ->GetConfig<bool>(kDisableTMALower)
                                        .value_or(false);

  if (!facts.cuda_like_target) {
    return facts;
  }

  AnalyzerContext local_analyzer;
  AnalyzerContext *analyzer =
      ctx.analyzer != nullptr ? ctx.analyzer : &local_analyzer;
  static const LayoutMap empty_layout_map;
  const LayoutMap &layout_map =
      ctx.layout_map != nullptr ? *ctx.layout_map : empty_layout_map;
  bool is_cutedsl = TargetIsCuTeDSL(ctx.target);
  facts.layout_dependent_tma_available =
      facts.has_layout_map && !is_cutedsl && CanProveCopyInBounds(op, analyzer);

  if (facts.layout_dependent_tma_available) {
    facts.can_bulk_load_1d = CheckBulkLoad1D(op, ctx, layout_map, analyzer,
                                             /*emit_diagnostics=*/false);
    facts.can_bulk_store_1d = CheckBulkStore1D(op, ctx, layout_map, analyzer,
                                               /*emit_diagnostics=*/false);
  }

  if (facts.can_bulk_load_1d) {
    facts.can_bulk_load_ignore_last_dim = true;
    facts.can_bulk_load = CheckBulkLoad(op, ctx, analyzer,
                                        /*check_last_dim=*/true,
                                        ctx.emit_diagnostics);
  } else {
    facts.can_bulk_load_ignore_last_dim = CheckBulkLoad(
        op, ctx, analyzer, /*check_last_dim=*/false, ctx.emit_diagnostics);
    facts.can_bulk_load = CheckBulkLoad(op, ctx, analyzer,
                                        /*check_last_dim=*/true,
                                        ctx.emit_diagnostics);
  }

  if (facts.can_bulk_store_1d) {
    facts.can_bulk_store_ignore_last_dim = true;
    facts.can_bulk_store = CheckBulkStore(op, ctx, analyzer,
                                          /*check_last_dim=*/true,
                                          ctx.emit_diagnostics);
  } else {
    facts.can_bulk_store_ignore_last_dim = CheckBulkStore(
        op, ctx, analyzer, /*check_last_dim=*/false, ctx.emit_diagnostics);
    facts.can_bulk_store = CheckBulkStore(op, ctx, analyzer,
                                          /*check_last_dim=*/true,
                                          ctx.emit_diagnostics);
  }

  facts.can_cp_async = CheckCPAsyncCopy(op, ctx, layout_map, analyzer);
  facts.can_ldsm = CheckLDSMCopy(op, ctx.target);
  facts.can_stsm = CheckSTSMCopy(op, ctx.target);
  facts.can_tmem_load = CheckTMemLoad(op, ctx.target);
  facts.can_tmem_store = CheckTMemStore(op, ctx.target);
  if (facts.tma_descriptor_base_is_device_bound) {
    // BulkLoad1D/BulkStore1D pass the device-computed address directly and do
    // not create a host-side TensorMap descriptor, so keep those facts intact.
    facts.can_bulk_load = false;
    facts.can_bulk_store = false;
    facts.can_bulk_load_ignore_last_dim = false;
    facts.can_bulk_store_ignore_last_dim = false;
  }
  return facts;
}

} // namespace

CopyInstSelection SelectCopyInstForLowering(const CopyNode &op,
                                            const CopyAnalysisContext &ctx) {
  // tile::gather4 / scatter4 markers take precedence over generic TMA paths.
  // The IR carries explicit row indices via annotations and must always be
  // lowered through LowerBulkCopyGather4 (no fallback path makes sense).
  if (GetBoolAnnotation(op, "is_gather4")) {
    if (GetTmaDescriptorBaseIsDeviceBound(op)) {
      return Unsupported(MakeTmaUnavailableReason(op, ctx));
    }
    return Supported(CopyInst::kBulkLoadGather4);
  }
  if (GetBoolAnnotation(op, "is_scatter4")) {
    if (GetTmaDescriptorBaseIsDeviceBound(op)) {
      return Unsupported(MakeTmaUnavailableReason(op, ctx));
    }
    return Supported(CopyInst::kBulkStoreScatter4);
  }

  CopyFacts facts = AnalyzeCopyFacts(op, ctx);
  if (facts.cluster_mask != 0) {
    if (facts.can_bulk_load) {
      return Supported(CopyInst::kBulkLoad);
    }
    std::ostringstream oss;
    oss << "cluster_mask=0x" << std::hex << facts.cluster_mask
        << " requires descriptor-based TMA (kBulkLoad), but the copy does not "
           "meet TMA bulk-load constraints. src="
        << op.src->name << " (scope=" << op.src.scope()
        << "), dst=" << op.dst->name << " (scope=" << op.dst.scope() << ").";
    return Unsupported(oss.str());
  }

  if (facts.explicit_tma) {
    CopyInst inst =
        SelectTmaInst(facts, /*allow_load=*/true, /*allow_store=*/true,
                      /*check_last_dim=*/true);
    return inst == CopyInst::kInvalid
               ? Unsupported(facts.tma_unavailable_reason)
               : Supported(inst);
  }

  if (facts.explicit_cp_async || facts.no_implicit_async_commit_wait) {
    return facts.can_cp_async ? Supported(CopyInst::kCPAsync)
                              : Unsupported(facts.async_unavailable_reason);
  }

  if (facts.prefer_instruction == PreferredCopyInstruction::kTMA) {
    if (facts.disable_tma) {
      return Unsupported("T.copy prefer_instruction=\"tma\" conflicts with "
                         "disable_tma=true.");
    }
    if (facts.pass_context_disables_tma) {
      return Unsupported("T.copy prefer_instruction=\"tma\" conflicts with "
                         "pass config tl.disable_tma_lower=true.");
    }
    CopyInst inst =
        SelectTmaInst(facts, /*allow_load=*/true, /*allow_store=*/true,
                      /*check_last_dim=*/true);
    return inst == CopyInst::kInvalid
               ? Unsupported("T.copy prefer_instruction=\"tma\" could not be "
                             "honored: " +
                             facts.tma_unavailable_reason)
               : Supported(inst);
  }

  if (facts.prefer_instruction == PreferredCopyInstruction::kCPAsync) {
    if (!IsAutoAsyncCopyEnabled(/*default_enabled=*/true)) {
      return Unsupported(
          "T.copy prefer_instruction=\"cp_async\" conflicts with "
          "pass config tl.enable_async_copy=false.");
    }
    return facts.can_cp_async
               ? Supported(CopyInst::kCPAsync)
               : Unsupported("T.copy prefer_instruction="
                             "\"cp_async\" could not be honored: " +
                             facts.async_unavailable_reason);
  }

  if (facts.prefer_instruction == PreferredCopyInstruction::kSync) {
    return Supported(SelectSyncLikeInst(facts));
  }

  if (!facts.disable_tma && !facts.pass_context_disables_tma) {
    CopyInst inst =
        SelectTmaInst(facts, /*allow_load=*/false, /*allow_store=*/true,
                      /*check_last_dim=*/true);
    if (inst != CopyInst::kInvalid) {
      return Supported(inst);
    }
  }

  return Supported(SelectSyncLikeInst(facts));
}

CopyInstSelection ClassifyWarpSpecializedCopy(const CopyNode &op,
                                              Target target) {
  CopyAnalysisContext ctx;
  ctx.target = target;

  if (IsSharedBuffer(op.src) && IsGlobalBuffer(op.dst)) {
    return SelectCopyInstForLowering(op, ctx);
  }

  CopyFacts facts = AnalyzeCopyFacts(op, ctx);
  if (!facts.cuda_like_target) {
    return Supported(CopyInst::kNormal);
  }

  if (facts.cluster_mask != 0) {
    return facts.can_bulk_load ? Supported(CopyInst::kBulkLoad)
                               : Unsupported(facts.tma_unavailable_reason);
  }

  if (facts.explicit_tma) {
    CopyInst inst =
        SelectTmaInst(facts, /*allow_load=*/true, /*allow_store=*/false,
                      /*check_last_dim=*/false);
    return inst == CopyInst::kInvalid
               ? Unsupported(facts.tma_unavailable_reason)
               : Supported(inst);
  }

  if (facts.explicit_cp_async || facts.no_implicit_async_commit_wait) {
    return facts.can_cp_async ? Supported(CopyInst::kCPAsync)
                              : Unsupported(facts.async_unavailable_reason);
  }

  // Honor prefer_instruction like SelectCopyInstForLowering, restricted to
  // producer-side loads.
  if (facts.prefer_instruction == PreferredCopyInstruction::kTMA) {
    if (facts.disable_tma) {
      return Unsupported("T.copy prefer_instruction=\"tma\" conflicts with "
                         "disable_tma=true.");
    }
    if (facts.pass_context_disables_tma) {
      return Unsupported("T.copy prefer_instruction=\"tma\" conflicts with "
                         "pass config tl.disable_tma_lower=true.");
    }
    CopyInst inst =
        SelectTmaInst(facts, /*allow_load=*/true, /*allow_store=*/false,
                      /*check_last_dim=*/true);
    return inst == CopyInst::kInvalid
               ? Unsupported("T.copy prefer_instruction=\"tma\" could not be "
                             "honored: " +
                             facts.tma_unavailable_reason)
               : Supported(inst);
  }

  if (facts.prefer_instruction == PreferredCopyInstruction::kCPAsync) {
    if (!IsAutoAsyncCopyEnabled(/*default_enabled=*/true)) {
      return Unsupported(
          "T.copy prefer_instruction=\"cp_async\" conflicts with "
          "pass config tl.enable_async_copy=false.");
    }
    return facts.can_cp_async
               ? Supported(CopyInst::kCPAsync)
               : Unsupported("T.copy prefer_instruction="
                             "\"cp_async\" could not be honored: " +
                             facts.async_unavailable_reason);
  }

  if (facts.prefer_instruction == PreferredCopyInstruction::kSync) {
    return Supported(SelectSyncLikeInst(facts));
  }

  if (!facts.disable_tma) {
    CopyInst inst =
        SelectTmaInst(facts, /*allow_load=*/true, /*allow_store=*/false,
                      /*check_last_dim=*/true);
    if (inst != CopyInst::kInvalid) {
      return Supported(inst);
    }
  }

  return Supported(SelectSyncLikeInst(facts));
}

bool IsPipelineManagedCPAsyncCopy(const CopyNode &op, Target target) {
  CopyAnalysisContext ctx;
  ctx.target = target;
  CopyFacts facts = AnalyzeCopyFacts(op, ctx);
  if (!facts.cuda_like_target || facts.explicit_tma ||
      facts.explicit_cp_async) {
    return false;
  }
  return facts.can_cp_async;
}

} // namespace cuda
} // namespace tl
} // namespace tvm
