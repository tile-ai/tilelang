/*!
 * \brief Device metadata for the shared Ascend ACL Host argument ABI.
 */
#pragma once
#include <stddef.h>
#include <stdint.h>
#ifndef TL_AICPU_ARG_BYTES
#error TL_AICPU_ARG_BYTES must be generated from the lowered parameter layout
#endif

struct alignas(8) TlAicpuAbi {
  char name[16];
  uint64_t arg_bytes;
};
static_assert(sizeof(void *) == 8, "ACL Host arguments need 64-bit pointers");
static_assert(sizeof(TlAicpuAbi) == 24 && offsetof(TlAicpuAbi, arg_bytes) == 16,
              "AI CPU ABI metadata layout mismatch");
static_assert(TL_AICPU_ARG_BYTES % 8 == 0,
              "ACL Host argument buffer must be eight-byte aligned");
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__,
              "ACL Host arguments need little endian");

// The loader inspects this data before registering the device entry.
extern "C" __attribute__((used, section(".tl_aicpu_abi")))
const TlAicpuAbi tl_aicpu_abi = {"acl_host_args", TL_AICPU_ARG_BYTES};
