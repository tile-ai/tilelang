/*!
 * \file ascend_exception_dump.h
 * \brief Ascend exception callback registration and host-argument decoding.
 */
#ifndef TILELANG_ASCEND_RUNTIME_ASCEND_EXCEPTION_DUMP_H_
#define TILELANG_ASCEND_RUNTIME_ASCEND_EXCEPTION_DUMP_H_

#include <tvm/ffi/c_api.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace tl {
namespace ascend {

constexpr uint64_t kExceptionDumpMagic = 0x474e414c454c4954ULL;
constexpr uint32_t kExceptionDumpVersion = 1;
constexpr uint32_t kMaxExceptionDumpTensors = 16;

// ACL scalar storage sizes admitted by the frontend. Keep this explicit so
// malformed serialized metadata or a false MAGIC match cannot invent a dtype.
constexpr uint32_t ExceptionDumpElementBytes(int32_t dtype) {
  switch (dtype) {
  case 2:  // int8
  case 4:  // uint8
  case 12: // bool
    return 1;
  case 1:  // float16
  case 6:  // int16
  case 7:  // uint16
  case 27: // bfloat16
    return 2;
  case 0: // float32
  case 3: // int32
  case 8: // uint32
    return 4;
  case 9:  // int64
  case 10: // uint64
  case 11: // float64
    return 8;
  default:
    return 0;
  }
}

// Fixed-width fields define the runtime's trailing argument-buffer record.
// The kernel has no corresponding parameter and never reads this record. `size`
// is bytes; `elements` is the flattened element count used for the dump's ND
// shape. The frontend currently admits only supported scalar element types, so
// no lane expansion is needed.
struct alignas(8) ExceptionDumpTensor {
  uint64_t address;
  uint64_t size;
  uint64_t elements;
  int32_t dtype;
  int32_t reserved;
};

struct alignas(8) ExceptionDumpInfo {
  // Copy the complete record into the CANN argument buffer. A host pointer
  // would not remain valid when an asynchronous exception is reported.
  uint64_t magic;
  uint32_t version;
  // Only the first `count` slots are active; unused slots/reserved fields are
  // zero-initialized by the TVM-FFI packer. kernel_name must be NUL-terminated.
  uint32_t count;
  char kernel_name[128];
  ExceptionDumpTensor tensors[kMaxExceptionDumpTensors];
};

// Keep packing, decoding and serialized launch metadata on the same version.
// Version 1 also supports cached kernels that declared this record as a formal
// parameter: they receive the same bytes at the same offset.
static_assert(sizeof(ExceptionDumpTensor) == 32, "Exception dump tensor ABI");
static_assert(offsetof(ExceptionDumpInfo, tensors) == 144,
              "Exception dump metadata ABI");
static_assert(sizeof(ExceptionDumpInfo) == 656, "Exception dump metadata ABI");

} // namespace ascend
} // namespace tl

namespace tvm {
namespace ascend {

// Host-only launch state. Record layout and packing live together; CANN's
// private dump API definitions stay in the .cc.
struct ExceptionDumpPlan {
  struct Tensor {
    size_t pointer_index;
    size_t elements_index;
    int32_t dtype;
    uint32_t element_bits;
  };
  std::vector<Tensor> tensors;
  std::string kernel_name;
  size_t offset{0};
  bool enabled{false};
};

// Validate serialized metadata once, then append the existing inline record to
// the ordinary argument layout. Launch-grid arguments are excluded.
ExceptionDumpPlan MakeExceptionDumpPlan(
    const std::vector<DLDataType> &arg_types, const std::string &function_name,
    const std::vector<std::string> &extra_tags, size_t *buffer_size);
void PackExceptionDumpInfo(const ExceptionDumpPlan &plan,
                           const TVMFFIAny *raw_args, uint8_t *destination);

// Called only for kernels compiled with tl.ascend_exception_dump. Registration
// is thread-safe; failure is reported to the caller and can be retried.
void EnsureExceptionDumpCallback();

// These helpers also accept unaligned host memory. A malformed/foreign argument
// buffer is ignored, and no exception escapes into CANN's callback thread.
bool FindExceptionDumpInfo(const void *args, size_t size,
                           ::tl::ascend::ExceptionDumpInfo *info) noexcept;
// Returns the CANN save result (0 on success), or -1 for an unrecognized
// record, -2 for no dumpable tensors, and -3 for an unavailable API/internal
// failure.
int32_t DumpExceptionHostArgs(const void *args, size_t size) noexcept;

} // namespace ascend
} // namespace tvm

#endif // TILELANG_ASCEND_RUNTIME_ASCEND_EXCEPTION_DUMP_H_
