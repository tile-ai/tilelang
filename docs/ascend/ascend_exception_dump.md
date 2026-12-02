# Ascend AI Core exception dump

The Ascend and PTO backends can save kernel buffer data when an AI Core hardware
exception occurs. Dumps capture readable buffer memory after illegal memory
accesses and other device execution failures. Inputs and outputs, including
in-place inputs, may already be partially updated when the fault occurs.
The feature is disabled by default.

For implementation details, see the [design document in Chinese](ascend_exception_dump_design_zh.md).

Enable it with `pass_configs={"tl.ascend_exception_dump": True}` when compiling for
`target="ascend"` (AscendC) or `target="pto"`. Both use
`execution_backend="tvm_ffi"`:

```python
import os

# Set these before importing torch / torch_npu or initializing ACL.
os.environ["ASCEND_DUMP_PATH"] = "/tmp/tilelang_exception_dump"
os.environ["ASCEND_DUMP_SCENE"] = "aic_err_brief_dump"

import tilelang

kernel = tilelang.compile(
    prim_func,
    target="ascend",
    execution_backend="tvm_ffi",
    pass_configs={"tl.ascend_exception_dump": True},
)
```

The runtime must provide `aclrtExceptionInfoCallbackRegister`,
`aclrtGetArgsFromExceptionInfo`, `aclrtMemcpy`, and `acldumpSaveExceptionInfo`.
Enabling the feature for AscendC or PTO adds
buffer metadata to the device launch arguments and registers an exception
callback. The runtime appends a 656-byte record after the ordinary kernel
arguments in CANN's HostArgs buffer; the kernel signature has no corresponding
record parameter or dump-specific header. Hidden per-buffer `uint64` element
counts remain ordinary kernel parameters. Disabled kernels keep their existing
launch interface.

The complete undeclared tail was verified with CANN **9.3.0**, including normal
execution and real Vector, Cube and Mix exceptions for both AscendC and PTO. Other CANN versions have
not been verified for this trailing-buffer behavior.

Only `execution_backend="tvm_ffi"` is supported for this feature.
The Cython launchers (`execution_backend="cython"` or `"pto"`) are rejected
before cache lookup or lowering. For PTO, select `target="pto"` with
`execution_backend="tvm_ffi"`; the legacy `"pto"` execution backend remains
unsupported. With dumping disabled, execution backends keep their existing behavior.

The feature accepts contiguous tensor buffers, including dynamic shapes, with at
most **16 tensor arguments per generated device kernel**. Generated kernel names
must contain **fewer than 128 UTF-8 bytes**. Non-contiguous strides, nonzero or
symbolic element offsets, indeterminate storage sizes and external source-code kernels
are rejected when dumping is enabled. Host-allocated workspaces passed to device
kernels (for example, `T.alloc_global`) are also rejected by name; the current
Ascend TVM-FFI runtime does not allocate device memory for them.
The selected backend and operation must also support the tensor dtype.

Host control flow and disk-cache restore use the existing TVM-FFI framework.
No Cython wrapper, shared expression-printer changes or extra cache-version
mechanism are required. The native Ascend runtime constructs a record for each
actual device launch and registers the process-local exception callback.
The record layout and serialized metadata remain at version 1, so existing
cached modules whose kernels declared the record receive the same bytes at the
same offset. PTO uses the same annotation, native packer, callback and record
format. The 656-byte record adds no PTODSL parameters; each recorded buffer still
adds one ordinary `uint64` count parameter (at most 16).

The callback saves valid, nonempty buffer arguments, including output buffers,
under:

```text
<ASCEND_DUMP_PATH>/extra-info/data-dump/<device>/<kernel_name>.custom.<timestamp>
```

The dump name uses the generated device kernel name. Use the name in the
generated source or dump directory when parsing; it may differ from the Python
function name. NULL pointers and zero-sized buffers are skipped. Dump entries
are labelled `input` and numbered after skipping these buffers, so their
indices need not match the original function parameter indices. Scalar
arguments are not returned as tensors.

Each tensor is described as a one-dimensional ND tensor using its flattened
element count, rather than its byte size. Original multidimensional shapes are
not preserved in the dump metadata; reshape recovered arrays using the known
input shapes.

Scalar types without an ACL dtype mapping, such as FP8, are saved as `uint8`
when their storage width is a whole number of bytes. Their recorded element
count is the byte count; keep the original dtype and shape separately to
interpret those bits. Packed sub-byte and vector element types are rejected
because this path cannot establish their physical storage size.

After catching a kernel execution or stream synchronization exception, wait
for the asynchronous callback to finish writing. Select the dump for the
correct device, generated kernel name and execution timestamp. Parse that
file using the matching CANN installation's official tool:

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
mkdir -p /tmp/tilelang_parsed
cd /tmp/tilelang_parsed
python "$ASCEND_HOME_PATH/tools/msaicerr/msaicerr.py" \
  -d /tmp/tilelang_exception_dump/extra-info/data-dump/0/main_kernel.custom.TIMESTAMP \
  -out /tmp/tilelang_parsed
```

Replace the example path with the actual dump file. TileLang supplies no
separate file-discovery or parsing wrapper. The original `.custom.<timestamp>`
file is a CANN container, not a raw tensor: do not read it with `np.fromfile`.
The tool generates one `.bin` or `.npy` file per tensor, depending on its version.
Use a separate output directory to keep results from different faults distinct.

For a parsed float32 tensor, for example:

```python
import numpy as np

# Use the actual per-tensor filename produced by msaicerr.py.
data = np.load("tensor.npy", allow_pickle=False)
# Alternatively, for a raw float32 .bin (no dtype or shape header):
data = np.fromfile("tensor.bin", dtype="<f4")
```

Use `.npy` for convenient numerical analysis with its stored dtype and shape;
use `.bin` for byte comparisons, replay tools or readers that require raw data.
Read `.bin` using the dtype and byte order of that tensor, not an assumed
float32 type. For a raw fallback tensor, read `uint8` and reinterpret its bits
using the original dtype; numerical conversion would change the data.
The dump describes flat storage, so restore original dimensions using known
input shapes. Opaque bfloat16 NumPy arrays may require an explicit
`ml_dtypes.bfloat16` view to recover their numerical interpretation.

Hardware exceptions can leave the device context unusable. Run intentional
fault-injection tests in a separate process.

A real fault regression is available as an explicit opt-in:

```bash
TILELANG_TEST_ASCEND_HW_EXCEPTION=1 python -m pytest \
  testing/ascend/runtime/test_exception_dump_hardware.py -q -s
```

The test covers both AscendC and PTO Vector, Cube and Mix kernels, each with
two dynamic fault lengths. Each TVM-FFI child reuses one compiled kernel for
normal lengths 1 and 3,
then intentionally passes a NULL output pointer at length 2 or 5. The parent
parses the custom dump written by the production callback and compares both input tensors against
copies saved before the fault, including exact bytes and SHA-256. Kernel source,
exception logs, original dump, parsed arrays and `report.json` remain under the
test's temporary directory. No Cython fault path is included.

Independent PTO validation also restored the complete JIT disk cache in fresh
processes with compilation forbidden, changed dynamic lengths, and checked real
fault recovery for all three kernel types. The submitted and returned argument
buffers matched exactly, including the complete 656-byte tail, and cache files
remained unchanged. These validation kernels had seven ordinary parameters and
a 712-byte HostArgs buffer; other signatures have their own computed offsets.
