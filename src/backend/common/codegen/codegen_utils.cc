/*!
 * \file backend/common/codegen/codegen_utils.cc
 * \brief Shared utility functions for TileLang code generators and runtime
 * module builders.
 */

#include "codegen_utils.h"

#include <tvm/ir/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/type.h>

#include <sstream>
#include <unordered_set>

#include "op/builtin.h"
#include "support/check.h"

namespace tvm {
namespace codegen {

namespace {

bool IsValidCPAsyncTransferBytes(int64_t bytes) {
  return bytes == 4 || bytes == 8 || bytes == 16;
}

class LaunchConfigVisitor : public tirx::StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  ffi::Optional<ffi::VisitInterrupt> Visit(ffi::AnyView value) final {
    if (value.as<ExprObj>())
      return std::nullopt;
    return StmtExprVisitor::Visit(value);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    if (op->op.same_as(tirx::launch_thread_op()) && op->args.size() >= 2U) {
      std::string tag = GetStringImmArg(op->args[0]);
      PrimExpr extent = op->args[1].as_or_throw<PrimExpr>();
      std::string var_name;
      if (!op->body_params.empty()) {
        var_name = static_cast<std::string>(op->body_params[0]->name);
      }
      if (var_name == "threadIdx.x" || tag == "threadIdx.x") {
        info.threadIdx_x_ext = extent;
      } else if (var_name == "threadIdx.y" || tag == "threadIdx.y") {
        info.threadIdx_y_ext = extent;
      } else if (var_name == "threadIdx.z" || tag == "threadIdx.z") {
        info.threadIdx_z_ext = extent;
      }
    }
    if (op->attrs.defined()) {
      if (auto val = op->attrs->dict.Get(tl::attr::kMinBlocksPerSM)) {
        if (auto n = TryExtractIntAny(val.value())) {
          info.min_blocks_per_sm = *n;
        }
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  LaunchConfigInfo info;
};

class LaunchTagFallbackVisitor : public tirx::StmtExprVisitor {
public:
  using StmtExprVisitor::Visit;
  using StmtExprVisitor::Visit_;

  ffi::Optional<ffi::VisitInterrupt> Visit(ffi::AnyView value) final {
    if (value.as<ExprObj>())
      return std::nullopt;
    return StmtExprVisitor::Visit(value);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const RegionStmtObj *op) final {
    if (op->op.same_as(tirx::launch_thread_op()) && op->args.size() >= 1U) {
      if (const auto *str = op->args[0].as<StringImmObj>()) {
        std::string tag(str->value);
        if (!tag.empty() && tag.rfind("vthread", 0) != 0 &&
            seen_tags_.insert(tag).second) {
          thread_tags.push_back(str->value);
        }
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  ffi::Optional<ffi::VisitInterrupt> Visit_(const BindObj *op) final {
    if (const auto *call = op->value.as<CallObj>();
        call != nullptr && call->op.same_as(tirx::alloc_tensor_op()) &&
        !call->ty_args.empty()) {
      if (const auto *tensor_ty = call->ty_args[0].as<tirx::TensorTypeObj>()) {
        static const auto kSharedDyn = runtime::MemoryScope::Get("shared.dyn");
        if (tensor_ty->scope == kSharedDyn) {
          has_dyn_smem = true;
        }
      }
    }
    return StmtExprVisitor::Visit_(op);
  }

  std::vector<ffi::String> thread_tags;
  bool has_dyn_smem{false};

private:
  std::unordered_set<std::string> seen_tags_;
};

bool CheckOutermostParenthesesMatch(const std::string &s) {
  if (!s.empty() && s.front() == '(' && s.back() == ')') {
    size_t len = s.size();
    int n_unmatched = 0;
    for (size_t i = 0; i < len; ++i) {
      if (s[i] == '(') {
        n_unmatched++;
      } else if (s[i] == ')') {
        n_unmatched--;
      }
      if (n_unmatched < 0) {
        return false;
      }
      if (n_unmatched == 0) {
        return i == len - 1;
      }
    }
  }
  return false;
}

std::optional<PrimType> GetAccessPtrElementType(const Expr &expr) {
  const auto *ptr_call = expr.as<CallObj>();
  if (ptr_call == nullptr) {
    if (const auto *ptr_ty = expr->ty.as<PtrTypeObj>()) {
      if (auto elem = ptr_ty->element_type.as<PrimType>()) {
        return elem.value();
      }
    }
    return std::nullopt;
  }
  if (ptr_call->op.same_as(tirx::address_of_op())) {
    const auto *buffer_load = ptr_call->args[0].as<TensorLoadObj>();
    ICHECK(buffer_load) << "address_of arg must be TensorLoad";
    return buffer_load->source.as_or_throw<tirx::TensorVar>().dtype();
  }
  if (ptr_call->op.same_as(tl::access_ptr())) {
    ICHECK_EQ(ptr_call->args.size(), 3U)
        << "tl.access_ptr expects 3 args: (base, extent, rw_mask)";
    if (const auto *ptr_ty = ptr_call->ty.as<PtrTypeObj>()) {
      if (auto elem = ptr_ty->element_type.as<PrimType>()) {
        return elem.value();
      }
    }
    if (const auto *buffer_load = ptr_call->args[0].as<TensorLoadObj>()) {
      return buffer_load->source.as_or_throw<tirx::TensorVar>().dtype();
    }
    return GetAccessPtrElementType(ptr_call->args[0]);
  }
  if (ptr_call->op.same_as(tirx::ptr_byte_offset_op()) ||
      ptr_call->op.same_as(tirx::tensor_data_ptr_op()) ||
      ptr_call->op.same_as(tirx::reinterpret_op())) {
    if (const auto *ptr_ty = ptr_call->ty.as<PtrTypeObj>()) {
      if (auto elem = ptr_ty->element_type.as<PrimType>()) {
        return elem.value();
      }
    }
    if (ptr_call->op.same_as(tirx::tensor_data_ptr_op()) &&
        !ptr_call->args.empty()) {
      if (auto tv = ptr_call->args[0].as<tirx::TensorVar>()) {
        return tv.value().dtype();
      }
    }
    if (!ptr_call->args.empty()) {
      return GetAccessPtrElementType(ptr_call->args[0]);
    }
  }
  return std::nullopt;
}

} // namespace

std::string RemoveOutermostParentheses(const std::string &s) {
  if (CheckOutermostParenthesesMatch(s)) {
    return s.substr(1, s.size() - 2);
  }
  return s;
}

std::string FlexibleHexFormat(double value) {
  std::ostringstream os;
  os << std::hexfloat << value;
  std::string repr = os.str();

  const size_t exponent_pos = repr.find_first_of("pP");
  if (exponent_pos == std::string::npos) {
    return repr;
  }

  const size_t dot_pos = repr.find('.');
  if (dot_pos == std::string::npos || dot_pos > exponent_pos) {
    return repr;
  }

  size_t frac_end = exponent_pos;
  while (frac_end > dot_pos + 1 && repr[frac_end - 1] == '0') {
    --frac_end;
  }

  if (frac_end == dot_pos + 1) {
    repr.erase(dot_pos, exponent_pos - dot_pos);
  } else if (frac_end < exponent_pos) {
    repr.erase(frac_end, exponent_pos - frac_end);
  }

  return repr;
}

std::string StrEscape(const std::string &val) {
  std::ostringstream os;
  for (unsigned char c : val) {
    switch (c) {
    case '\\':
      os << "\\\\";
      break;
    case '\"':
      os << "\\\"";
      break;
    case '\n':
      os << "\\n";
      break;
    case '\r':
      os << "\\r";
      break;
    case '\t':
      os << "\\t";
      break;
    default:
      if (c >= 0x20 && c < 0x7f) {
        os << static_cast<char>(c);
      } else {
        static const char kHex[] = "0123456789abcdef";
        os << "\\x" << kHex[(c >> 4) & 0xf] << kHex[c & 0xf];
      }
      break;
    }
  }
  return os.str();
}

ThreadblockSwizzlePattern
ExtractThreadblockSwizzlePattern(const ffi::Any &val) {
  ThreadblockSwizzlePattern result;
  if (const auto *tup = val.as<TupleObj>(); tup && tup->fields.size() >= 2U) {
    const auto *name_node = tup->fields[0].as<StringImmObj>();
    const auto *size_node = tup->fields[1].as<IntImmObj>();
    ICHECK(name_node && size_node)
        << "threadblock_swizzle_pattern expects Tuple(device_func, panel_size)";
    result.func_name = static_cast<std::string>(name_node->value);
    result.panel_size = static_cast<int>(tl::IntImmVal(size_node));
  } else if (auto arr = val.try_cast<ffi::Array<ffi::Any>>();
             arr.has_value() && arr.value().size() >= 2U) {
    if (const auto *s = arr.value()[0].as<StringImmObj>()) {
      result.func_name = static_cast<std::string>(s->value);
    } else if (auto s = arr.value()[0].try_cast<ffi::String>()) {
      result.func_name = static_cast<std::string>(s.value());
    }
    if (auto sz = TryExtractIntAny(arr.value()[1])) {
      result.panel_size = static_cast<int>(*sz);
    }
  }
  ICHECK(!result.func_name.empty() && result.panel_size > 0)
      << "threadblock_swizzle_pattern: failed to extract func_name and "
         "panel_size";
  return result;
}

int GetTileLangCPAsyncTransferBytes(const CallObj *op) {
  ICHECK(op->args.size() == 3 || op->args.size() == 4)
      << "tl::ptx_cp_async expects 3 or 4 arguments (dst_access_ptr, "
         "src_access_ptr, num_elems, [predicate])";
  const auto *num_elems_imm = op->args[2].as<IntImmObj>();
  ICHECK(num_elems_imm) << "tl::ptx_cp_async num_elems must be IntImm, but got "
                        << op->args[2];
  auto opt_num_elems = num_elems_imm->value.as<int64_t>();
  ICHECK(opt_num_elems.has_value());
  int64_t num_elems = *opt_num_elems;
  ICHECK_GT(num_elems, 0) << "tl::ptx_cp_async num_elems must be positive";

  auto dst_elem_type = GetAccessPtrElementType(op->args[0]);
  auto src_elem_type = GetAccessPtrElementType(op->args[1]);
  ICHECK(dst_elem_type.has_value() && src_elem_type.has_value())
      << "tl::ptx_cp_async expects pointer operands (address_of, "
         "tl.access_ptr, "
         "ptr_byte_offset, or tensor_data_ptr)";

  int64_t dst_total_bits =
      num_elems * dst_elem_type.value().bits() * dst_elem_type.value().lanes();
  int64_t src_total_bits =
      num_elems * src_elem_type.value().bits() * src_elem_type.value().lanes();
  ICHECK_EQ(dst_total_bits, src_total_bits)
      << "tl::ptx_cp_async requires src/dst transfer widths to match, but got "
      << dst_total_bits << " vs " << src_total_bits << " bits";
  ICHECK_EQ(dst_total_bits % 8, 0)
      << "tl::ptx_cp_async requires byte-aligned transfers, but got "
      << dst_total_bits << " bits";

  int64_t total_bytes = dst_total_bits / 8;
  ICHECK(IsValidCPAsyncTransferBytes(total_bytes))
      << "tl::ptx_cp_async requires a final PTX byte width in {4, 8, 16}, but "
         "got "
      << total_bytes;
  return static_cast<int>(total_bytes);
}

LaunchConfigInfo ExtractLaunchConfig(const tirx::Function &f) {
  auto visitor = ffi::make_object<LaunchConfigVisitor>();
  if (f->attrs.defined()) {
    if (auto val = f->attrs->dict.Get(tl::attr::kMinBlocksPerSM)) {
      if (auto n = TryExtractIntAny(val.value())) {
        visitor->info.min_blocks_per_sm = *n;
      }
    }
  }
  visitor->Visit(f->body);
  return std::move(visitor->info);
}

std::optional<std::tuple<int64_t, int64_t, int64_t>>
ExtractClusterDims(const tirx::Function &f) {
  if (f->attrs.defined()) {
    if (auto raw = f->attrs->dict.Get("cluster_dims")) {
      if (auto dims = raw.value().try_cast<ffi::Array<ffi::Any>>()) {
        ICHECK_GE(dims.value().size(), 3U);
        auto x = TryExtractIntAny(dims.value()[0]);
        auto y = TryExtractIntAny(dims.value()[1]);
        auto z = TryExtractIntAny(dims.value()[2]);
        ICHECK(x.has_value() && y.has_value() && z.has_value());
        ICHECK(*x > 0 && *y > 0 && *z > 0);
        return std::make_tuple(*x, *y, *z);
      }
    }
  }
  return std::nullopt;
}

std::string GetDeviceGlobalSymbol(const GlobalVar &gvar,
                                  const tirx::Function &f) {
  if (auto global_symbol = f->GetAttr(tvm::attr::kGlobalSymbol)) {
    return static_cast<std::string>(global_symbol.value());
  }
  return static_cast<std::string>(gvar->name_hint);
}

void CollectFallbackLaunchTags(const Stmt &body,
                               ffi::Array<ffi::String> *launch_param_tags,
                               const char *dyn_smem_tag) {
  auto collector = ffi::make_object<LaunchTagFallbackVisitor>();
  collector->Visit(body);
  for (const ffi::String &tag : collector->thread_tags) {
    launch_param_tags->push_back(tag);
  }
  if (collector->has_dyn_smem) {
    launch_param_tags->push_back(ffi::String(dyn_smem_tag));
  }
}

} // namespace codegen
} // namespace tvm
