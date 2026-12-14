/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*!
 * \file legalize_simd_merging.cc
 * \brief Legalize MODE_MERGING SIMD expressions into explicit read-modify-write
 *        statements.
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/op.h>
#include <tvm/ir/prim/op.h>
#include <tvm/ir/stmt.h>
#include <tvm/ir/type.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/memory.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <string>
#include <utility>

#include "op/builtin.h"
#include "support/check.h"
#include "support/prim_expr_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace tirx::transform;

namespace {

constexpr const char *kModeMerging = "MODE_MERGING";
constexpr const char *kSimdOpPrefix = "tl.simd.";
constexpr int kReadWriteAccessMask = 3;

bool IsSimdVoidType(const Type &ty) {
  if (tvm::IsVoidType(ty)) {
    return true;
  }
  if (auto prim = ty.as<PrimType>()) {
    return prim.value().IsVoid();
  }
  return false;
}

bool IsSimdMergingCall(const CallObj *call) {
  if (call->args.empty()) {
    return false;
  }
  const auto *mode = call->args.back().as<StringImmObj>();
  if (mode == nullptr || mode->value != kModeMerging) {
    return false;
  }
  if (auto call_op = call->op.as<Op>()) {
    const std::string &op_name = call_op.value()->name;
    return op_name.rfind(kSimdOpPrefix, 0) == 0;
  }
  return false;
}

class SimdMergingLegalizer : public StmtExprMutator {
public:
  static tirx::Function Rewrite(tirx::Function func) {
    auto legalizer = ffi::make_object<SimdMergingLegalizer>();
    auto res = legalizer->Mutate(func->body, ffi::InplaceMode::kDisallow);
    if (!res.UnchangedOrSameAs(func->body)) {
      func.CopyOnWrite()->body = std::move(res).ValueUnchecked();
    }
    SimdMergingVerifier::Verify(func->body);
    return func;
  }

private:
  using StmtExprMutator::Mutate_;

  class SimdMergingVerifier : public StmtExprVisitor {
  public:
    static void Verify(const Stmt &stmt) {
      auto verifier = ffi::make_object<SimdMergingVerifier>();
      verifier->Visit(stmt);
    }

  private:
    using StmtExprVisitor::Visit_;

    ffi::Optional<ffi::VisitInterrupt> Visit_(const CallObj *call) final {
      if (IsSimdMergingCall(call)) {
        ICHECK(IsSimdVoidType(call->ty))
            << "MODE_MERGING is a read-modify-write operation and requires "
               "assignment to a mutable SIMD register, for example "
               "`dst[i] = T.simd.vadds(...)`.";
        ICHECK(!call->args.empty());
        const auto *access_ptr = call->args[0].as<CallObj>();
        ICHECK(access_ptr && access_ptr->op.same_as(tl::access_ptr()) &&
               access_ptr->args.size() == 3U)
            << "Legalized MODE_MERGING calls must carry an explicit "
               "tl.access_ptr destination.";
        const auto *rw_mask = access_ptr->args[2].as<IntImmObj>();
        ICHECK(rw_mask && IntImmVal(rw_mask) == kReadWriteAccessMask)
            << "MODE_MERGING destination must be marked read-write.";
      }
      return StmtExprVisitor::Visit_(call);
    }
  };

  ffi::UnchangedOr<Stmt> Mutate_(const TensorStoreObj *op,
                                 ffi::InplaceMode mode) final {
    auto base = StmtExprMutator::Mutate_(op, mode);
    TensorStore store = std::move(base)
                            .ValueOrUnchanged(ffi::GetRef<Stmt>(op))
                            .as_or_throw<TensorStore>();
    const auto *call = store->value.as<CallObj>();
    if (call == nullptr || !IsSimdMergingCall(call)) {
      return base.IsUnchanged() ? ffi::UnchangedOr<Stmt>(ffi::Unchanged())
                                : ffi::UnchangedOr<Stmt>(std::move(store));
    }

    TensorVar dst_tv = store->dest.as_or_throw<TensorVar>();
    // Inactive lanes read the old value from the assignment destination.
    const TensorLoad destination(dst_tv, store->indices, store->loc);
    const PrimType index_dtype = store->indices.empty()
                                     ? PrimType::Int(32)
                                     : store->indices[0].ty();
    const Expr destination_ptr =
        Call(dst_tv.ty()->DataPtrType(), tl::access_ptr(),
             {destination, IntImm(index_dtype, 1),
              IntImm(PrimType::Int(32), kReadWriteAccessMask)},
             std::nullopt, {}, store->loc);

    ffi::Array<Expr> args;
    args.reserve(call->args.size() + 1);
    args.push_back(destination_ptr);
    for (const Expr &arg : call->args) {
      args.push_back(arg);
    }

    return Stmt(Evaluate(
        Call(VoidType(), call->op, std::move(args), call->attrs, call->ty_args,
             call->loc),
        store->loc));
  }
};

} // namespace

tvm::transform::Pass LegalizeSimdMerging() {
  auto pass_func = [](tirx::Function func, const IRModule &,
                      const PassContext &) {
    return SimdMergingLegalizer::Rewrite(std::move(func));
  };
  return CreateFunctionPass(pass_func, 0, "tl.LegalizeSimdMerging");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.LegalizeSimdMerging",
                        LegalizeSimdMerging);
}

} // namespace tl
} // namespace tvm
