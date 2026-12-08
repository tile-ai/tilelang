/*!
 * \file support/tl_export.h
 * \brief Symbol visibility macro for libtilelang.
 */
#ifndef TILELANG_SUPPORT_TL_EXPORT_H_
#define TILELANG_SUPPORT_TL_EXPORT_H_

#ifndef TL_DLL
#if defined(_WIN32) || defined(__CYGWIN__)
#ifdef TILELANG_EXPORTS
#define TL_DLL __declspec(dllexport)
#else
#define TL_DLL __declspec(dllimport)
#endif
#else
#define TL_DLL __attribute__((visibility("default")))
#endif
#endif

#endif  // TILELANG_SUPPORT_TL_EXPORT_H_
