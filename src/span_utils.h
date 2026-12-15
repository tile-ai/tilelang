/*!
 * \file tl/span_utils.h
 * \brief Helpers to read/write source Locations on tvm-tirx IR nodes and to
 *        format locations into compiler error messages.
 */
#ifndef TVM_TL_SPAN_UTILS_H_
#define TVM_TL_SPAN_UTILS_H_

#include <tvm/ir/location.h>
#include <tvm/tirx/expr.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/stmt.h>

#include <initializer_list>
#include <sstream>
#include <string>

#include "support/tl_export.h"

namespace tvm {
namespace tl {

inline const SourceLocObj *ExtractSourceLoc(const Location &loc) {
  if (const auto *sl = loc.as<SourceLocObj>())
    return sl;
  if (const auto *cs = loc.as<CallSiteLocObj>())
    return ExtractSourceLoc(cs->callee);
  return nullptr;
}

/*!
 * \brief Format a Location as "file:line:col" for error messages.
 * \return Empty string when the location is UnknownLoc.
 */
inline std::string FormatLocation(const Location &loc) {
  const SourceLocObj *sl = ExtractSourceLoc(loc);
  if (sl == nullptr || sl->start_line <= 0) {
    return "";
  }
  std::ostringstream os;
  os << sl->source_name->name << ":" << sl->start_line << ":"
     << sl->start_column;
  return os.str();
}

// Compatibility alias for existing call sites.
inline std::string FormatSpan(const Location &loc) {
  return FormatLocation(loc);
}

/*!
 * \brief Fill in \p loc on every Stmt node in the subtree whose loc is
 * UnknownLoc.
 */
TL_DLL void StampSubtreeSpans(const Stmt &stmt, const Location &loc);

inline std::string SpanHintSuffix(const Location &loc) {
  std::string text = FormatLocation(loc);
  return text.empty() ? "" : "\n  --> " + text;
}

inline std::string SpanHintSuffix(std::initializer_list<Location> locs) {
  for (const auto &loc : locs) {
    std::string hint = SpanHintSuffix(loc);
    if (!hint.empty()) {
      return hint;
    }
  }
  return "";
}

} // namespace tl
} // namespace tvm

#endif // TVM_TL_SPAN_UTILS_H_
