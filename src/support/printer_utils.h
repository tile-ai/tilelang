/*!
 * \file support/printer_utils.h
 * \brief TVMScript DocTranslator metadata registration helper for TileLang IR
 * nodes.
 */
#ifndef TILELANG_SUPPORT_PRINTER_UTILS_H_
#define TILELANG_SUPPORT_PRINTER_UTILS_H_

#include <tvm/ffi/reflection/registry.h>
#include <tvm/script/printer/doc_translator.h>
#include <tvm/script/printer/support.h>

namespace tvm {
namespace tl {

/*! \brief Register kDocTranslate metadata printing for a TileLang Object type.
 */
template <typename ObjType> void RegisterMetadataDocTranslate() {
  namespace printer = tvm::script::printer;
  ffi::reflection::TypeAttrDef<ObjType>().attr(
      printer::type_attr::kDocTranslate.name,
      printer::FDocTranslate::FromNative<
          +[](printer::DocTranslatorObj *d, ffi::AnyView value,
              const ffi::Object *) -> ffi::Optional<printer::ExprDoc> {
            return printer::AddMetadata(d, ffi::Any(value));
          }>());
}

} // namespace tl
} // namespace tvm

#endif // TILELANG_SUPPORT_PRINTER_UTILS_H_
