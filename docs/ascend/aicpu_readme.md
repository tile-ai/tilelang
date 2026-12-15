# Ascend AI CPU metadata kernels

The `ascend_aicpu` target (alias `aicpu`) compiles finite metadata computations for the device AI CPU. It shares Ascend GM tensors and the TVM-FFI execution backend with AI Core, and owns a separate dialect, lowering pipeline and native runtime module. Automatic target detection continues to select AI Core.

## Validated CANN baseline

The validated configuration is Linux x86_64, Ascend950DT_9574/`dav-3510`, and the native ASC/AICPU SDK installation at `/usr/local/Ascend/cann-9.3.0`. Its `compiler/version.info` reports `Version=9.2.0` with timestamp `20260930_000324083`; Bisheng reports build time `2026-09-29T23:53:43+08:00`. The directory name does not identify every component version. Qualification applies to that installation.

The validation baseline is maintained in documentation. Toolchain identity remains part of binary and outer JIT cache keys; it is not duplicated in serialized module metadata. After upgrading CANN or changing SDK or backend source files, start a fresh process to refresh the process-cached toolchain identity. Rerun compilation, launch ABI, device execution and AOT loading checks before adding an SDK build to the validated configurations.

Device compile flags contribute their option text to cache keys; the contents of files referenced by those flags are not fingerprinted. After changing such a file, for example an `-include` header, set `TILELANG_CACHE_DIR` to a new directory before starting a fresh process. Both the device binary cache and the outer JIT cache use this directory.

## Build and use

Build TileLang with `-DUSE_ASCEND=ON`, source CANN's `set_env.sh`, and install matching Torch-NPU. Bisheng, the HCC AArch64 linker/sysroot and AI CPU device libraries are required for JIT compilation.

```python
import tilelang
import tilelang.ascend.aicpu.language as T

N = T.dynamic("n", "int64")


@T.prim_func
def prefix(lengths: T.Tensor((N,), T.int64), starts: T.Tensor((N,), T.int64)):
    with T.Kernel(1):
        offset = T.alloc_var(T.int64, init=0)
        for i in T.serial(N):
            starts[i] = offset
            offset += lengths[i]


kernel = tilelang.compile(prefix, target="ascend_aicpu", out_idx=1)
starts = kernel(lengths)  # lengths is an NPU tensor
```

The executable example is [sequence_metadata.py](../../examples/ascend/aicpu/sequence_metadata.py). It also demonstrates a status tensor and an AI Core consumer. These kernels are new validation examples, with no ops-transformer migration.

## FlashAttention forward metadata example

[flash_attn_metadata.py](../../examples/ascend/aicpu/flash_attn_metadata.py) follows the forward metadata layout in `ops-transformer/attention/flash_attn_metadata/op_kernel_aicpu/flash_attn_metadata.h` and the header, FA-record and output-initialization logic in `flash_attn_metadata_aicpu.cpp`. It demonstrates scheduling metadata on AI CPU and direct consumption on AI Core, rather than implementing attention arithmetic.

```bash
python examples/ascend/aicpu/flash_attn_metadata.py
# Also display both generated device sources:
python examples/ascend/aicpu/flash_attn_metadata.py --print-source
python -m pytest -q examples/ascend/aicpu/test_flash_attn_metadata.py
```

Inputs are equally shaped, one-dimensional `int32` cumulative Q/KV lengths on the NPU. They include the initial zero, for example `cu_q=[0,3,3,8]` and `cu_kv=[0,5,12,13]`. Static attributes specify Q/KV head counts, AI Core count and M/S2 tile sizes. The AI CPU producer and AI Core consumer are built independently with `make_flash_attn_metadata(**config)` and `make_consume_flash_attn_metadata(**config)` using the same configuration. Q heads must be divisible by KV heads. The example supports dense, unmasked TND forward inputs with GQA: `BN=batch*num_heads_kv+kv_head`, `G=num_heads_q/num_heads_kv`, and the fused M row is `query_position*G+group_head`.

The output is a flat `uint32` tensor containing a 16-word header, one 16-word FA record per AI Core, and one 16-word FD record per AIV; `aiv_num=2*aic_num`. Total capacity is `16*(1+aic_num+aiv_num)` words. The header stores one section, no FlashDecode, fixed M/S2 tiles, AIC/AIV counts and layout `BN2_S1G_S2=0`. FA records hold half-open start/end cursors `(BN,M,S2)`; S2 cursors and FD workspace indices are zero. The terminal cursor is `(batch_count*num_heads_kv,0,0)`. Reserved words, unused FA records and all FD records are zero. Empty workloads retain a terminal cursor in the first FA record.

The scheduler partitions complete M tiles in BN/M order. It uses at most `min(total_tiles,aic_num)` workers and gives the first remainder workers one extra tile. Empty Q or KV sequences produce no tiles. A positive Q length with zero KV length clears `skipInitOutput`, recording the need to initialize that sequence's attention output; the example does not allocate that attention output. This deterministic partitioner does not reproduce the original SectionStreamK cost model or hardware tile tuning. FlashDecode, multiple sections, masks, padded layouts and backward metadata are outside this example.

The AI Core consumer reads the device-generated boundaries and returns three `int64` counts per core: M tiles, M-by-S2 tile pairs, and valid fused query/head rows. It is a coverage check, not a FlashAttention kernel. The producer and consumer run on the same caller stream without an intermediate Host readback or synchronization.

The producer also returns a one-element `int32` status tensor:

| Status | Meaning |
| --- | --- |
| 0 | Valid metadata |
| 1 | Batch count outside 1–65535 |
| 2 | A cumulative-length array does not start at zero |
| 3 | A cumulative-length array decreases |
| 4 | BN indices or task counts exceed uint32 |

Invalid inputs leave metadata zero and the consumer returns zero counts. GQA multiplication and task counting use 64-bit arithmetic before checking the uint32 metadata limits. Regression tests cover a literal wire-layout example, variable/empty sequences, output-initialization flags, invalid prefixes, arithmetic wider than int32, overflow rejection, and device input updates on default/nondefault streams. A separate NumPy reference enumerates tiles and compares the entire metadata tensor and consumer results.

## Supported surface

Use `tilelang.ascend.aicpu.language` explicitly. `T.Kernel(1)` describes one logical task, not ownership of a physical CPU. Serial/unrolled loops, finite `while` loops, branches, scalar GM reads/writes, and `int32/uint32/int64/uint64/float32/bool` are supported. Indices retain their declared width. Rank-zero tensors and sliced regions are supported by fill. Local arrays must be static and total at most 32768 bytes per kernel. `T.copy` and `T.fill` become scalar loops. Scalar min/max follow the CPU C codegen pattern: materialize operands and select with a ternary expression. Every operand receives an independent temporary at each occurrence, including pure expressions, GM reads and impure calls. This preserves single evaluation without expression-text reuse; subsequent C++ compilation handles pure-expression optimization.

Scalar kernel arguments use the same six supported types; Tensor and Workspace addresses are opaque handles. The scalar argument ABI rejects int8, uint8, int16, uint16 and float64. Byte-addressed Workspace storage is passed by pointer and does not require uint8 scalar arguments.

Float32-to-integer casts truncate finite, in-range values toward zero. Integer-to-float32 casts use the default toolchain's binary floating-point rounding, including integers that cannot be represented exactly. Casting NaN, infinity or an out-of-range float to an integer is outside this contract. Positive and negative zero compare equal. With a NaN operand, ordered comparisons and equality are false, while inequality is true. Min/max retain ternary comparison-and-selection semantics rather than `fmin/fmax` NaN handling.

Use GM workspace for large/dynamic temporaries. `T.alloc_global` allocations use Torch's environment tensor allocator and retain a tensor lease through asynchronous retirement. Workspace dimensions must come from host-visible input shapes/scalars. Caller-preallocated outputs and `out_idx` output allocation are supported, including dynamic shapes determined from host-visible input shapes. Device-dependent output sizes use a preallocated capacity plus a valid-length/status tensor. Strides are in elements; DLTensor byte offsets are applied by the shared packed host ABI.

Parallel/vector loops, atomics, shared/UB/L1/L0 memory, DMA, barriers/flags for AI Core, SIMD/SIMT VF and matrix operations are rejected. Kernels must finish; persistent schedulers and inter-task spin waits are outside this backend. Handle optional GM data with an explicit presence flag and capacity according to the kernel contract. Unsupported dtypes and operations report the kernel, rejected capability and a serial/GM alternative. Set `TILELANG_ENABLE_IR_SPAN=1` before constructing kernels to include source locations. Validation checks enclosing Cube/Vector/VF scopes and hardware operations before their internal nodes, so DMA errors identify the DMA intrinsic instead of its access pointer.

## Launch and lifetime

The device entry is `extern "C" __global__ __aicpu__ uint32_t tl_aicpu_kernel_entry(void*)`. AI CPU independently implements the existing Ascend argument-layout rules; `ascend_module.cc` is unchanged. The layout identifier is `acl_host_args`.

Each argument uses its type width: GM pointers and int64/uint64 use eight bytes, int32/uint32/float32 use four, and bool uses one normalized zero/one byte. Argument alignment is at least four bytes; total buffer alignment is eight bytes. For example, `int32, uint32, float32, bool, int64, uint64` occupy offsets `0, 4, 8, 12, 16, 24` in a 32-byte buffer. AI CPU ACL launch rejects a zero-byte buffer, so a zero-argument kernel uses an eight-byte placeholder.

The AI CPU layout planner supplies offsets to both device codegen and Host packing. Device loads use `memcpy` to preserve pointer/scalar representations without aliasing or alignment assumptions. `.tl_aicpu_abi` stores a 16-byte `acl_host_args` identifier and an eight-byte buffer size, checked against FunctionInfo before loading. The device format is `aibin`, matching the existing Ascend backend. Previous `raw_args_v1` artifacts require recompilation, including when their total size happens to match.

Small Host parameter buffers use stack storage and large buffers use dynamic storage, following the existing Ascend submit-call lifetime. They are released after `aclrtLaunchKernelWithHostArgs` returns; there is no per-task Host argument snapshot. Queued-call regression coverage exercises buffer reuse and mixed scalar widths on the qualified SDK.

The runtime loads through `aclrtBinaryLoadFromData` with `cpuKernelMode=2`, registers through `aclrtRegisterCpuFunc`, and caches binary/function handles by Device ID. Multiple contexts on the same device reuse the handle. The loading context is recorded for unloading, and each completion event records its submission context for polling/destruction. Saving the caller context must succeed before switching; a failed restore stops submission before another launch. Destructors remain nonthrowing. The dedicated retirement thread first selects the loading context because a new ACL thread has no initial current context. Keep those contexts alive while cached modules or outstanding work refer to them.

The current caller Stream orders production, AI CPU metadata, completion event and AI Core consumption. No internal CPU Stream or cross-Stream bridge is created. Default and nondefault caller Streams are covered on the qualified SDK/device. The `<<<>>>` native launch path described in the Ascend C guide is a different integration path.

`AscendC::DataStoreBarrier()` publishes GM writes. Success means asynchronous enqueue completion. Each task records one completion event; it retains the device binary and automatic Workspace, not the Host parameter buffer. A background retainer remains necessary for early Python callable/Module destruction and Host cleanup of automatic Workspace. Safe retirement permits `aclrtBinaryUnLoad` in the loading context; normal calls add no Host synchronization.

Each ticket independently retains its workspace tensors until its event completes and is destroyed, even while unrelated tasks remain pending. Tickets sharing a workspace retain separate references. A private `ascend_aicpu_workspace` runtime module wraps the complete standard Host invocation when automatic workspace is used. It releases Host ownership on both normal and exceptional returns, preserves nested invocation scopes, and survives standard JIT/AOT serialization; device leases remain independent. The 256-ticket limit applies separately to each AI CPU runtime module on each device. Streams using the same module on the same device share its queue; different modules have independent limits. When the queue is full, synchronize Streams with outstanding work for that module/device before retrying. Synchronizing an idle caller Stream does not necessarily free a slot. The lazy stub checks all AI CPU completion/context APIs before event creation without extending AI Core requirements. Event-creation failure rolls back that attempt's ticket and leases and permits retry. Failures after launch starts, or uncertain completion, quarantine resources. Process exit stops polling and skips late unloads.

As with other Torch kernels, callers establish dependencies for tensors produced on another Stream and follow allocator lifetime rules. Avoid device/context reset with outstanding or cached work. Asynchronous device failures surface at explicit synchronization; invalid device data uses a status tensor checked by consumers.

Completed submissions are retired automatically during subsequent submissions and by the existing background worker. Callers use Stream synchronization or Event dependencies; no explicit collection call is required. Stream synchronization completes device work, while event destruction and resource retirement may finish later.

`--cce-aicpu-launch-with-interface` and its `=value` forms remain incompatible and are rejected during compilation, including separate `-Xclang` arguments. Pass-config flags are also validated by the toolchain-stamp hook before outer cache lookup. Unrelated tokens containing the option name, such as macro definitions, are accepted by this check.

## Caches and AOT

The `aicpu-binaries` cache stores AArch64 device ELF shared libraries. Validation checks ELF class, endianness, device architecture and the `.tl_aicpu_abi` contract. Source, parameter-buffer size, architecture, compile flags, ABI, module format, ACL loading-path identity, Bisheng/HCC identity, sysroot headers/device libraries and backend compilation inputs identify binaries. The backend-owned `BackendModule.toolchain_stamp` also contributes toolchain/ABI identity before outer JIT cache lookup. `AicpuBinaryCache` resides with the Ascend/PTO caches in `tilelang/cache/ascend_binary_cache.py`; its `make_key()` owns version, source, target, format, parameter-size, options and toolchain key fields.

Export with `kernel.export_library("metadata.so")`. This outer file remains a standard Host AOT library embedding the serialized device module; it is distinct from the internal AArch64 device `kernel.aibin`. Load it through `tilelang.tvm.runtime.load_module` after importing TileLang, and install `install_torch_npu_stream_exchange()` before directly calling its packed entry with Torch tensors. No compiler or build directory is needed at load time. The outer AOT library must match the Host architecture, and execution requires the qualified CANN runtime and device.

Module loading rejects nonempty extra argument tags and launch metadata beyond unique `blockIdx.x/y/z` grid tags. The argument packer checks for missing ordinary arguments before reading values. The launch path then requires exactly the ordinary arguments plus one unit extent per declared grid tag, rejecting missing or extra launch arguments before ACL use. Thread, dynamic-shared-memory, cooperative and cluster launch metadata fail before ACL use.

The compile-time and runtime ELF checks agree on bounded, NUL-terminated section names and a 24-byte `SHT_PROGBITS` ABI section. Compiler validation precedes immutable cache publication; runtime validation covers AOT loading.

The device module serializes three fields with the standard TVM serializers: `fmt="aibin"`, the `FunctionInfo` map, and device ELF bytes. Module kind `ascend_aicpu` selects its loader. The format identifies a device binary; the physical AI CPU file remains an AArch64 ELF shared library built with `-shared`. The ELF ABI data independently checks the launch contract. Loading rejects unsupported formats, truncated metadata, unsupported argument types, incompatible device ELF and ABI/parameter-size mismatches before calling ACL.

Native `InspectSource("aibin")` returns the complete device byte string, including after deserialization. Empty format and `aicpu` retain source-query behavior. Python `inspect_source` decodes UTF-8 text; binary consumers use a byte-preserving native path, covered by a test-only Bytes bridge.

Previous `so` format artifacts require recompilation, including device binaries with a valid `acl_host_args` ABI. Format and ABI are checked independently. Legacy ABI/manifest/custom development formats also require recompilation. The binary cache stores `kernel.aibin`; format identity participates in both binary and outer JIT keys, so old entries are bypassed without modifying existing cache directories. Re-export old AOT libraries from source. AOT loading does not probe the compiler or installed build toolchain.

Previously exported workspace AOT libraries retain their tail-cleanup callback compatibility. Re-export them to receive invocation-wide Host exception cleanup.

The native TileLang build and source-only lowering do not require an installed CANN SDK. SDK discovery is lazy at compilation; device execution requires CANN.

## Validation

When validating a rebuilt native codegen, set `TILELANG_KERNEL_CACHE_USE_LIB_STAMP=1` so cache keys include the native library contents.

```bash
python -m pytest -q testing/ascend/aicpu/test_compiler.py testing/ascend/aicpu/test_module.py
python -m pytest -q testing/ascend/runtime/test_tilelang_ascend_arg_pack.py testing/ascend/runtime/test_tilelang_ascend_aicpu_lifetime.py
python -m pytest -q testing/ascend/aicpu/test_runtime.py
python examples/ascend/aicpu/sequence_metadata.py
```

Argument ABI regressions cover rejection of all five unsupported scalar types, the supported mixed-width layout, and missing ordinary arguments, missing/extra grid arguments, extra ordinary arguments and non-unit grid extents.

Compiler and module compatibility tests run without NPU hardware. Module tests use synthetic device ELF metadata without invoking a compiler, and cover legacy/unsupported formats, truncated data, argument types, device ELF compatibility, missing ABI metadata and ABI/argument-size mismatches. Runtime tests compare against NumPy references and cover empty/irregular inputs, invalid-data status, dynamic allocation, mixed scalar ABI, signed division/remainder, strides, storage offsets, local arrays/copy/fill, GM workspace, nondefault/concurrent streams, AI Core consumption, module lifetime and relocated AOT loading in a separate process with compilation disabled. Queued scalar calls check mixed-width buffer reuse and zero-argument entry execution. The multi-device case requires two NPUs. The fake-CANN regression in `testing/ascend/runtime/test_tilelang_ascend_arg_pack.py` checks matching AI Core/AI CPU byte layouts, Device-ID cache reuse across contexts, and event/binary retirement without hardware.

DSL regression coverage includes float32 casts, all six comparisons with NaN/infinity/signed zero, explicit AI CPU `if/else`, and both boolean scalar values. Fill tests check local and GM results independently for all six supported dtypes, preinitialize outputs with different values, and verify that a partial copy preserves the filled tail. Compiler tests cover the exact 32768-byte local limit, one-element overflow, cumulative allocations, dynamic-local rejection, and 64-bit dynamic indices/strides and large index constants without allocating large tensors. Negative tests exercise Cube, Vector(1/2), SimdVF, SimtVF(1/128), GEMM, every UB/L1/L0 scope, DMA and SetFlag/WaitFlag; operation diagnostics also assert the user source line when spans are enabled.

Fault-injection regressions cover missing completion APIs before launch, event-creation rollback and retry, context save/restore errors, uncertain-submission quarantine, per-ticket and shared workspace retirement, allocation failures, nested Host calls, and Host errors after launch through JIT and relocated AOT entry points.

CANN references:

- [AI CPU loading modes and cpuKernelMode](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910/API/runtimeapi/aclcppdevg_03_1810.html)
- [aclrtBinaryLoadFromData](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910/API/runtimeapi/aclcppdevg_03_1896.html)
- [aclrtRegisterCpuFunc](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910/API/runtimeapi/aclcppdevg_03_1897.html)
- [AI CPU dispatch example](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/910beta3/programug/commopdev/docs/zh/comm_op_dev_guide/aicpu_comm_op_dev/create_res.md)
- [Ascend C AI CPU programming and stream constraints](https://asc.gitcode.com/guide/programming_guide/programming_model/ai_cpu_programming.html)

The loading-mode, BinaryLoadFromData and RegisterCpuFunc references define this implementation's direct ACL path. The native Ascend C guide supplies device programming context and describes a different Host launch mechanism.
