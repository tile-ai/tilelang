/*!
 * \file assume.cc
 * \brief Utils on assume statements.
 */

#include "assume.h"

#include <tvm/ir/attrs.h>
#include <tvm/ir/prim/op.h>
#include <tvm/tirx/op/annotation.h>

#include "attr.h"

namespace tvm {
namespace tl {

std::optional<PrimExpr> GetAssumeExprInEvaluateForm(const Stmt &stmt) {
  const auto *eval = stmt.as<EvaluateObj>();
  if (eval == nullptr)
    return std::nullopt;
  const auto *call = eval->value.as<CallObj>();
  if (call == nullptr)
    return std::nullopt;
  if (!call->op.same_as(prim::assume_op()) || call->args.empty()) {
    return std::nullopt;
  }
  if (auto expr = call->args[0].as<PrimExpr>()) {
    return expr.value();
  }
  return std::nullopt;
}

bool IsAssumeInEvaluateForm(const Stmt &stmt) {
  return GetAssumeExprInEvaluateForm(stmt).has_value();
}

std::optional<PrimExpr> GetAssumeAlwaysExpr(const Stmt &stmt) {
  const auto *eval = stmt.as<EvaluateObj>();
  if (eval == nullptr)
    return std::nullopt;
  const auto *call = eval->value.as<CallObj>();
  if (call == nullptr)
    return std::nullopt;
  if (!call->op.same_as(tirx::assume_always_op()) || call->args.empty()) {
    return std::nullopt;
  }
  if (auto expr = call->args[0].as<PrimExpr>()) {
    return expr.value();
  }
  return std::nullopt;
}

bool IsAssumeAlwaysStmt(const Stmt &stmt) {
  return GetAssumeAlwaysExpr(stmt).has_value();
}

Stmt MakeAssumeAlwaysStmt(PrimExpr cond, bool requires_runtime_check,
                          ffi::Optional<ffi::String> message, Location loc) {
  ffi::Optional<Attrs> call_attrs = std::nullopt;
  if (requires_runtime_check || message.has_value()) {
    ffi::Map<ffi::String, ffi::Any> dict;
    if (requires_runtime_check) {
      dict.Set(tl::attr::kAssumeRequiresRuntimeCheck, true);
    }
    if (message.has_value()) {
      dict.Set("message", message.value());
    }
    call_attrs = DictAttrs(std::move(dict));
  }
  return Evaluate(Call(PrimType::Void(), tirx::assume_always_op(),
                       {std::move(cond)}, call_attrs, {}, loc),
                  loc);
}

bool AssumeRequiresRuntimeCheck(const CallObj *call) {
  if (call == nullptr || !call->attrs.has_value())
    return false;
  if (const auto *dict = call->attrs.as<DictAttrsObj>()) {
    if (auto val = dict->dict.Get(tl::attr::kAssumeRequiresRuntimeCheck)) {
      if (auto b = val.value().try_cast<bool>()) {
        return *b;
      }
      if (auto i = val.value().try_cast<int64_t>()) {
        return *i != 0;
      }
    }
  }
  return false;
}

ffi::Optional<ffi::String> GetAssumeMessage(const CallObj *call) {
  if (call == nullptr || !call->attrs.has_value())
    return std::nullopt;
  if (const auto *dict = call->attrs.as<DictAttrsObj>()) {
    if (auto val = dict->dict.Get("message")) {
      if (auto s = val.value().try_cast<ffi::String>()) {
        return *s;
      }
      if (const auto *simm = val.value().as<StringImmObj>()) {
        return simm->value;
      }
    }
  }
  return std::nullopt;
}

} // namespace tl
} // namespace tvm
