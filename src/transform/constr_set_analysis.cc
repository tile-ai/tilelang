/*!
 * \file constr_set_analysis.cc
 * \brief Python-visible probe for ConstrSet merge/populate semantics.
 *
 * `tl.analysis.ConstrSetsProve` builds two constraint sets from structured
 * entry specs, merges them, and reports whether the merged set proves the
 * goal. It exists so the bind-before-use normalization in
 * `ConstrSet::Merge` and the predicate expansion in `Constr::Populate`
 * (src/transform/common/constr_visitor.h) stay testable from Python
 * without staging a full pass pipeline around them.
 *
 * Entry specs, one array per entry (kind as StringImm or String):
 *   ["pred",   PrimExpr]                     -- branch/assert predicate
 *   ["assume", PrimExpr]                     -- trusted assume predicate
 *   ["bind",   Var, PrimExpr]                -- flat `v = expr` bind
 *   ["range",  Var, PrimExpr, PrimExpr]      -- `v in [min, min+extent)`
 */
#include <tvm/ffi/reflection/registry.h>

#include "common/constr_visitor.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

Constr ParseConstr(const Array<Any> &spec) {
  ICHECK(!spec.empty()) << "ConstrSetsProve: empty entry spec";
  std::string kind;
  if (const auto *kind_imm = spec[0].as<StringImmObj>()) {
    kind = kind_imm->value;
  } else if (auto kind_str = spec[0].try_cast<String>()) {
    kind = kind_str.value();
  } else {
    TVM_FFI_THROW(TypeError)
        << "ConstrSetsProve: entry kind must be a StringImm or String";
  }
  if (kind == "pred" || kind == "assume") {
    ICHECK_EQ(spec.size(), 2U)
        << "ConstrSetsProve: [\"" << kind << "\", PrimExpr] expects 2 fields";
    return Constr(spec[1].cast<PrimExpr>(), /*is_assume=*/kind == "assume");
  }
  if (kind == "bind") {
    ICHECK_EQ(spec.size(), 3U)
        << "ConstrSetsProve: [\"bind\", Var, PrimExpr] expects 3 fields";
    return Constr(spec[1].cast<Var>(), spec[2].cast<PrimExpr>());
  }
  if (kind == "range") {
    ICHECK_EQ(spec.size(), 4U)
        << "ConstrSetsProve: [\"range\", Var, min, extent] expects 4 fields";
    return Constr(spec[1].cast<Var>(),
                  Range::FromMinExtent(spec[2].cast<PrimExpr>(),
                                       spec[3].cast<PrimExpr>()));
  }
  TVM_FFI_THROW(ValueError) << "ConstrSetsProve: unknown entry kind '" << kind
                            << "' (expected pred/assume/bind/range)";
}

ConstrSet ParseSet(const Array<Array<Any>> &specs) {
  ConstrSet set;
  set.constrs_.reserve(specs.size());
  for (const Array<Any> &spec : specs) {
    set.constrs_.push_back(ParseConstr(spec));
  }
  return set;
}

bool ConstrSetsProve(Array<Array<Any>> first, Array<Array<Any>> second,
                     PrimExpr goal) {
  return ParseSet(first).Merge(ParseSet(second)).CanProve(goal);
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = reflection;
  refl::GlobalDef().def("tl.analysis.ConstrSetsProve", ConstrSetsProve);
}

} // namespace
} // namespace tl
} // namespace tvm
