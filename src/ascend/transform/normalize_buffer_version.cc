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
 * \file tl/ascend/transform/normalize_buffer_version.cc
 * \brief Lower staged buffer-version metadata to a scoped internal AttrStmt.
 */

#include "buffer_version.h"

#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/stmt.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/op/region.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include "op/tl_ops.h"
#include "support/check.h"
#include "transform/common/attr.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace tirx::transform;

namespace {

class BufferVersionNormalizer : public StmtExprMutator {
public:
  static tirx::Function Rewrite(tirx::Function func) {
    ICHECK(!func->attrs.defined() ||
           !func->attrs->dict.count(tl::attr::kBufferVersion))
        << "'" << tl::attr::kBufferVersion
        << "' is compiler-internal and must not be provided by the frontend";

    auto normalizer = ffi::make_object<BufferVersionNormalizer>();
    auto res = normalizer->Mutate(func->body, ffi::InplaceMode::kDisallow);
    if (!res.UnchangedOrSameAs(func->body)) {
      func.CopyOnWrite()->body = std::move(res).ValueUnchecked();
    }
    if (!normalizer->func_versions_.empty()) {
      func = WithAttr(std::move(func), tl::attr::kBufferVersion,
                      std::move(normalizer->func_versions_));
    }
    return func;
  }

private:
  using StmtExprMutator::Mutate_;

  BufferVersionMap func_versions_;

  ffi::UnchangedOr<Stmt> Mutate_(const RegionStmtObj *op,
                                 ffi::InplaceMode mode) final {
    auto base = StmtExprMutator::Mutate_(op, mode);
    if (!op->op.same_as(region_op::kernel_root()) &&
        !op->op.same_as(region_op::code_block())) {
      return base;
    }

    const bool base_unchanged = base.IsUnchanged();
    RegionStmt region = std::move(base)
                            .ValueOrUnchanged(ffi::GetRef<Stmt>(op))
                            .as_or_throw<RegionStmt>();
    if (!region->attrs.defined()) {
      return base_unchanged ? ffi::UnchangedOr<Stmt>(ffi::Unchanged())
                            : ffi::UnchangedOr<Stmt>(std::move(region));
    }

    ICHECK(!region->attrs->dict.count(tl::attr::kBufferVersion))
        << "'" << tl::attr::kBufferVersion
        << "' is compiler-internal and must not be provided by the frontend";

    auto staged = region->attrs->dict.Get(kManualMultiBuffer);
    if (!staged.has_value()) {
      return base_unchanged ? ffi::UnchangedOr<Stmt>(ffi::Unchanged())
                            : ffi::UnchangedOr<Stmt>(std::move(region));
    }

    ffi::Map<ffi::String, ffi::Any> attrs = region->attrs->dict;
    attrs.erase(kManualMultiBuffer);

    BufferVersionMap staged_versions = staged.value().cast<BufferVersionMap>();
    for (const auto &[storage, version] : staged_versions) {
      ICHECK_GT(version, 0) << "'" << kManualMultiBuffer
                            << "' values must be positive version counts";
      auto existing = func_versions_.find(storage);
      ICHECK(existing == func_versions_.end() || (*existing).second == version)
          << "Conflicting '" << kManualMultiBuffer << "' counts for storage "
          << storage;
      func_versions_.Set(storage, version);
    }

    if (!staged_versions.empty()) {
      attrs.Set(tl::attr::kBufferVersion, std::move(staged_versions));
    }
    RegionStmtObj *writer = region.CopyOnWrite();
    writer->attrs = DictAttrs(std::move(attrs));
    return Stmt(std::move(region));
  }
};

} // namespace

tvm::transform::Pass NormalizeBufferVersion() {
  auto pass_func = [](tirx::Function func, const IRModule &mod,
                      const tvm::transform::PassContext &ctx) {
    (void)mod;
    (void)ctx;
    return BufferVersionNormalizer::Rewrite(std::move(func));
  };
  return CreateFunctionPass(pass_func, 0, "tl.NormalizeBufferVersion");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.NormalizeBufferVersion",
                        NormalizeBufferVersion);
}

} // namespace tl
} // namespace tvm
