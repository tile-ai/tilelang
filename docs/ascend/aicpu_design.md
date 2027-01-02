# TileLang Ascend AI CPU 支持设计方案

本方案采用 **“独立 AI CPU Target、独立编译流水线、复用 Ascend 设备与 Stream 管理”** 的架构。本次仅实现 Metadata 类 AI CPU 算子的原生编译、异步执行及与 AI Core 的数据衔接能力。

方案最初基于 TileLang 提交 `4ed9b9ed`，本轮移植目标基线为 `348e8072`。工具链资格验证环境在[使用文档](aicpu_readme.md)中统一维护，按实际安装的 SDK 组件身份识别。下文定义接口及其编译、运行时与验收契约。

## 1. 背景介绍

AI CPU 是 Ascend Device 侧的处理器，能够直接访问设备内存。与面向矩阵和向量计算的 AIC/AIV 相比，AI CPU 适合以标量控制流、整数索引、非规则访问和复杂分支为主的计算。为 TileLang 增加 AI CPU 后端，可在同一套前端和编译框架中表达不同类型的设备计算。

部分辅助计算需要读取设备上的序列长度、索引或任务描述，再生成供后续设备计算使用的参数。如果这些计算必须在 Host 上完成，就可能引入设备数据回传及同步。将适合的逻辑部署在 AI CPU 上，可以使输入、计算和输出留在 Device 侧，并通过明确的跨 Stream 依赖与 AI Core 协同。实际收益通过测试和性能数据确认。

## 2. 设计目标

**本次只交付 Metadata 类 AI CPU 算子支持。** “支持”需要同时覆盖 DSL、代码生成、编译、运行时和实际设备执行，不能只以新增 Target 或生成 C++ 源码作为完成标准。

| 目标 | 设计要求 | 验证方式 |
|---|---|---|
| Metadata 表达 | 支持整数与必要的标量浮点计算、条件分支、有限时长循环、GM 读写 | 新增独立的序列区间、任务分核和偏移 Metadata 验证内核 |
| 原生编译 | 从 TileLang PrimFunc 生成 AI CPU 设备代码，并通过 CANN 工具链构建 | 检查生成代码、产物格式和真实设备任务类型 |
| 参数与资源管理 | 定义统一参数 ABI，正确处理 Tensor、形状、步长、Workspace 和异步生命周期 | ABI、边界条件、多设备和资源回收测试 |
| 异步数据衔接 | AI CPU 生成的 Metadata 可按 Stream 依赖供 AI Core 消费 | 使用最小 AI Core 测试夹具验证顺序和数据可见性 |
| 工程可用性 | 提供缓存、AOT、错误诊断和清晰的能力边界 | 缓存失效、重定位、独立进程加载及失败路径测试 |

本次范围包括有限时长、单逻辑任务的 Metadata 内核，及其所需的动态形状、预分配输出、输出分配和 GM Workspace 能力。标量算术和数据访问是 Metadata 的表达基础，不扩展为通用 AI CPU 算子库。

本次不开展 `/home/j00885987/ops-transformer` 的算子迁移，不包含既有算子的逐项移植或 C++ 实现复用；不包含传统 `CpuKernelContext` 算子注册、ACLNN/图模式包装、Worker Scheduler 或其他持续驻留调度器支持。

验证采用本仓库新增的 Metadata 内核和独立 CPU/NumPy 参考实现。AI Core 消费端仅作为测试夹具，用于验证 Metadata 的可消费性，不涉及外部算子迁移。

本次已验证的设备为 **Ascend 950 / `dav-3510`**，具体 SDK 安装及组件版本见使用文档。其他芯片和 SDK 发行包通过独立资格验证后再开放。

## 3. 总体架构

当前 `ascend` 后端包含 AI Core 专用的布局推导、Cube/Vector 分配、流水调度和同步 Pass。AI CPU 使用独立后端入口和专用转换流水线。

```mermaid
flowchart TD
    A[TileLang Python DSL] --> B[共享 PrimFunc / TIR]
    B --> C{显式 Target}
    C -->|ascend| D[现有 AI Core Pipeline]
    C -->|ascend_aicpu| E[AI CPU Pipeline]
    E --> F[标量 C++ / .aicpu 代码生成]
    F --> G[CANN AI CPU 工具链]
    G --> H[格式标识、FunctionInfo 与二进制产物]
    H --> I[AI CPU Runtime Module]
    I --> J[Ascend Stream / GM / 设备上下文]
    D --> J
```

具体约定如下：

- 新增 `ascend_aicpu` Target，并提供 `aicpu` 字符串别名。
- 保持 `ascend` 的默认行为，自动检测设备时继续选择 AI Core 后端。
- AI CPU 和 AI Core 使用相同的 Ascend 设备与 GM Tensor，设备类型保持 `kDLExtDev`。
- 为 AI CPU 注册独立的 `BackendModule`、`PassPipeline`、`DeviceCodegen`。
- 本次执行后端仅支持 `tvm_ffi`，减少启动链路数量。
- 主机代码继续使用现有 C/LLVM Host Codegen。

Target 判断与设备共享按以下规则接入：

1. **保持现有判断语义。** `TargetIsAscend` / `target_is_ascend` 仅对 `kind=ascend` 返回真，覆盖 AscendC 和 PTO 两种 AI Core 代码生成路径；对 `kind=ascend_aicpu` 返回假。AI Core 专用 Pass、布局、调度及算子匹配继续使用原有判断。
2. **按 Target 选择编译后端。** 后端注册、编译流水线和代码生成依据规范化后的 Target kind 分派。`aicpu` 别名规范化为 `ascend_aicpu`，进入独立 AI CPU 后端，避免进入 AI Core 专用转换。
3. **复用现有设备机制。** AI CPU 与 AI Core 均注册为 `kDLExtDev`，通过现有 DLPack、设备 API、GM Tensor 和 TVM-FFI Stream 交换机制共享设备资源。设备类型用于共享运行时机制，计算后端由 Target kind 区分，无需新增设备家族判断接口。

| Target | `TargetIsAscend` / `target_is_ascend` | 编译后端 |
|---|---|---|
| `ascend` | 真 | AscendC AI Core |
| `ascend`，keys 包含 `pto` | 真 | PTO AI Core |
| `ascend_aicpu`（别名 `aicpu`） | 假 | AI CPU |
| 其他 Target | 假 | 对应的其他后端 |

## 4. 对外编程接口

对外编程接口沿用 TileLang 的前端与调用约定，同时提供明确的 AI CPU 方言。

新增以下导入入口：

```python
import tilelang.ascend.aicpu.language as T
```

它复用 `Tensor`、`Buffer`、`prim_func`、标量表达式和循环等通用能力，提供适合 AI CPU 的 `Kernel`。

以下接口示例生成每个序列的起点和长度：

```python
import tilelang
import tilelang.ascend.aicpu.language as T


@tilelang.jit(
    target="ascend_aicpu",
    execution_backend="tvm_ffi",
)
def sequence_metadata(batch: int):

    @T.prim_func
    def kernel(
        offsets: T.Tensor((batch + 1,), "int64"),
        metadata: T.Tensor((batch, 2), "int64"),
    ):
        with T.Kernel(1):
            for b in T.serial(batch):
                metadata[b, 0] = offsets[b]
                metadata[b, 1] = offsets[b + 1] - offsets[b]

    return kernel
```

本例由调用方预分配输出，并先取得指定 batch 的内核：

```python
metadata_kernel = sequence_metadata(batch)
metadata_kernel(offsets, metadata)
attention_kernel(q, k, v, metadata, output)
```

这里的 `T.Kernel(1)` 表示一次逻辑 AI CPU 任务，不承诺独占某个物理 CPU 核。标量 min/max 沿用 CPU C codegen 的“操作数物化后进行三元比较”方式：左右操作数均在每处生成独立临时变量，纯表达式、GM 读取和有副作用的调用使用同一条输出路径，防止重复求值或复用过期状态。纯表达式优化交由后续 C++ 编译器处理。AI CPU Metadata 内核与后续 AI Core 内核使用同一调用方 Stream 时，依赖 Stream 内顺序；使用不同 Stream 时，由调用方通过 Event 或框架 Stream 依赖建立执行顺序。Runtime 的完成 Event 用于资源回收，不自动建立跨 Stream 数据依赖，正常调用不插入 Host 同步。

Metadata 调用支持显式输出参数及 `out_idx` 自动分配输出。自动输出分配同时处理 `MakePackedAPI`、输出形状计算和 Adapter 的能力声明。

## 5. DSL 能力清单

| 能力 | 本次设计 | 回归用例 |
|---|---|---|
| 整数类型 | `int32/uint32/int64/uint64` | `test_supported_gm_types`、`test_mixed_width_and_float_bool_abi` |
| 浮点类型 | 支持 `float32`，按下文定义转换与比较语义 | `test_float32_casts_comparisons_and_if_else` |
| 布尔参数 | ABI 中规范化为一字节零/一，并按参数最小四字节对齐 | `test_mixed_width_and_float_bool_abi`，覆盖 False/True 及设备分支 |
| 控制流 | `if/else`、串行 `for`、用于有限时长 Metadata 计算的条件 `while` | `test_dynamic_outputs_and_status`、`test_float32_casts_comparisons_and_if_else`、`test_signed_division_remainder_and_while` |
| 数据访问 | GM 标量读写、形状和步长参数 | `test_supported_gm_types`、`test_strides_and_nonzero_tensor_offset` |
| 局部存储 | 有界、静态大小的局部数组，累计不超过 32768 字节 | `test_copy_fill_and_explicit_output`、`test_local_storage_byte_limit`、`test_reject_dynamic_local_array` |
| 工作区 | 调用方或 Runtime 分配的 GM Workspace | `test_task_partition_and_gm_workspace`、`test_runtime_allocated_gm_workspace` |
| `T.copy`、`T.fill` | 在支持范围内降低为普通循环 | `test_copy_fill_and_explicit_output` 验证部分 copy 保留填充尾部；`test_fill_local_and_gm_storage` 验证六种类型的局部数组和 GM 填充；`test_scalar_and_sliced_fill` 验证六种类型的零维 Tensor 及切片起点 |
| `T.Parallel`、原子操作 | 本次编译时报不支持 | `test_reject_parallel`、`test_reject_atomic` |
| Cube、Vector、SIMD/SIMT VF | 在合法性检查时明确拒绝硬件专用作用域及操作 | `test_reject_ai_core_frames`、`test_reject_ai_core_operations` |
| UB/L1/L0、DMA、AI Core Flag | 编译时报不支持 | `test_reject_shared_memory` 覆盖全部存储域；`test_reject_ai_core_operations` 覆盖 DMA 和 SetFlag/WaitFlag |

用例分别位于[编译检查](../../testing/ascend/aicpu/test_compiler.py)和[设备验证](../../testing/ascend/aicpu/test_runtime.py)。资源边界检查包含恰好 32768 字节、超出一个 int64 元素及多个局部数组的累计大小。

`float32` 转换沿用标量 C++ 转换语义：有限值转换到可表示的整数范围时向零截断；整数转换到 float32 使用默认工具链的二进制浮点舍入，回归包含不能精确表示的整数。NaN、无穷大及越界浮点值到整数的转换不属于本次定义域。浮点比较中，正负零相等；任一操作数为 NaN 时，`<`、`<=`、`==`、`>`、`>=` 为假，`!=` 为真。min/max 保持前述三元比较选择语义，不额外采用 `fmin/fmax` 的 NaN 规则。

本次局部数组需要设置资源上限，较大或动态大小的临时数组使用 GM Workspace。索引默认保留 64 位语义，只有证明安全时才收窄。`test_dynamic_index_and_stride_keep_64_bits` 和 `test_large_index_constant_keeps_64_bits` 通过生成代码检查动态索引/步长及超过 32 位范围的索引常量；这些检查不分配超大设备张量。

编译诊断应包含算子名、源码位置、不支持的节点和可用替代方式。例如，AI CPU 内核中出现 `T.gemm` 时，应在合法性检查阶段失败。源码位置复用仓库统一的 IR Span 机制：在构造内核前设置 `TILELANG_ENABLE_IR_SPAN=1`。诊断优先使用当前语句位置，缺失时使用函数位置；没有 Span 的 IR 仍报告内核名、能力和替代方式。前序合法性遍历先检查硬件作用域和外层操作，避免 VF 作用域退化为内部 SBlock 错误，或 DMA 被内部 access_ptr 错误掩盖。

## 6. 编译流水线与代码生成

编译流水线需要单独实现，并按能力复用通用 Pass。

新增 `AicpuPassPipelineBody`，逻辑顺序为：

```text
检查 AI CPU 支持的语法、存储域、类型和局部资源
→ 绑定 Target，降低单任务 Kernel Launch
→ 合法化负索引、简化表达式与控制流
→ 布局推导并将受支持的 copy / fill 降为串行循环
→ 合法化安全内存访问及访问指针
→ 规划局部数组、提升 GM Workspace 分配
→ 降低不透明 Block、展平 Buffer、重写存储并展开循环
→ 验证内存，标注设备函数并拆分 Host / Device
→ 将 Host Workspace 分配接入环境分配器
→ 构造 Packed API，降低设备内核调用
→ 生成 AI CPU 源码及 Host 调用代码
```

流水线复用通用的简化、Buffer 展平、访问指针处理、Host/Device 拆分等转换，并逐个检查这些 Pass 对线程、设备类型和存储域的假设，确保满足 AI CPU 语义。

现有 CPU Pipeline 中涉及主机并行、原子降级和主机运行时调用的转换不进入 AI CPU Pipeline。通用转换按设备 AI CPU 语义进行适配和验证。

`T.copy` 和 `T.fill` 为 `ascend_aicpu` 注册独立 lowering，复用公共 `MakeSIMTLoop()` 的元素操作和索引构造，再将循环转为 `kSerial`。该路径保持标量串行语义；Host CPU 的向量化路径及 AI Core 的线程划分、布局和 DMA 路径分别由其目标实现处理。

代码生成器继承共享的 `CodeGenTileLangCBase`，复用其源码导入和最终组装规则，新增 AI CPU 入口、GM 参数转换和目标专用辅助函数。设备入口按 SDK 原生形式生成：

```cpp
extern "C" __global__ __aicpu__ uint32_t tl_aicpu_kernel_entry(void *args);
```

入口只接收一个参数区指针。代码生成器使用 AI CPU 参数规划器计算各参数字节偏移，按现有 Ascend 的宽度与对齐规则读取值，并定义 `TL_AICPU_ARG_BYTES`。`extern "C"` 固定设备符号名，供 `aclrtRegisterCpuFunc` 注册。

入口定义直接编译到设备共享库。Host Runtime 按 `FunctionInfo` 打包参数，调用 `aclrtLaunchKernelWithHostArgs` 传入参数区及字节数，任务数固定为 1；参数区总字节数按类型布局计算并向八字节对齐，零参数保留八字节占位区。设备入口仍只有一个 `void *` 形参，不采用参数按结构体值传递，也不启用接口模式选项。

设备源码另生成只读 `.tl_aicpu_abi` 节，其中 `tl_aicpu_abi` 数据包含 16 字节 ABI 标识和 8 字节参数区大小。它用于加载前的兼容性检查，不是 Host 可调用接口，也不是 JSON manifest。

内部计算体与入口包装分开，便于独立测试 Metadata 计算逻辑与参数封装。每个设备模块包含一个 Metadata 内核；源码生成入口支持不调用 SDK 的源码检查，编译入口负责调用后端编译回调并装配 Runtime Module。

代码生成必须满足以下语义：

- 负数除法和取模与 TIR 定义一致。
- 整数类型提升、位移和截断行为明确。
- 不依赖未经证明的指针不别名假设。
- 普通局部变量和 GM 访问使用不同的资源与生命周期规则。

## 7. 工具链与设备产物

工具链直接生成 AI CPU 设备共享库，由 ACL 加载和注册；不生成 Host 启动动态库。

编译回调按以下顺序执行：

```text
生成 kernel.aicpu
→ Bisheng -x aicpu --cce-aicpu-only -c -fPIC 生成 AArch64 设备对象
→ CANN HCC AArch64 交叉链接器生成 kernel.aibin，并链接所需设备库
→ 校验设备 ELF、节名称终止符及 SHT_PROGBITS 类型的 .tl_aicpu_abi
→ 将 aibin 格式标识、FunctionInfo 和设备二进制装配为 Runtime Module
```

Bisheng 编译使用 CANN 的 AI CPU API 头文件、HCC sysroot 和 C++ 头文件；链接使用设备库并检查未解析符号。工具链调用使用参数数组，编译失败时报告完整命令、日志和设备源码。JIT 内核编译不再依赖 ASC/AICPU CMake Language 或临时 .asc 启动代码；TileLang 自身的原生构建仍遵循仓库 CMake 流程。

设备库是 little-endian ELF64、ET_DYN、EM_AARCH64。`fmt="aibin"` 与现有 Ascend 后端统一表示设备二进制产物；AI CPU 的实际文件仍为 AArch64 ELF 共享库，采用 `-shared` 链接。`.tl_aicpu_abi` 独立表示参数调用约定。模块类型 `ascend_aicpu` 选择 AI CPU 加载器，加载时继续设置 `cpuKernelMode=2` 并注册 CPU 函数。Runtime 不对设备库执行 `dlopen`，也不调用设备符号作为 Host 函数。

最小资格验证先使用既有产物中的设备 ELF 验证 ACL 路径，再验证直接编译链接的设备库；均通过 `cpuKernelMode=2` 加载、`aclrtRegisterCpuFunc` 注册及实际设备执行。生产路径采用后一种直接构建方式。

`--cce-aicpu-launch-with-interface` 不属于本次参数 ABI，编译和缓存查询前拒绝。Target 架构及编译输出、语言选项由后端管理，不允许通过编译参数切换另一套入口或产物路径。已验证的 SDK、设备及测试结果在使用文档中维护。

## 8. 参数 ABI

AI CPU 按现有 Ascend 后端的参数布局约定独立实现打包，代码保留在 AI CPU 文件中，`ascend_module.cc` 不作修改。设备入口仍为单指针函数；其内部按编译器生成的字节偏移读取参数并调用类型化计算体。

布局标识为 `acl_host_args`。该名称表示本实现采用的布局规则，不是 CANN 定义的枚举或产物格式；`fmt="aibin"` 只表示设备二进制产物类型。原 `raw_args_v1` 固定槽位布局已经变更，不能继续沿用原标识解释新参数区。旧产物从源码重新编译，加载器明确拒绝旧 ABI，即使参数区总大小恰好相同。

| 参数类别 | 数据宽度与规则 |
|---|---|
| Tensor / Workspace 地址 | 八字节设备 GM 地址；Tensor 正确应用 `byte_offset` |
| int32 / uint32 / float32 | 四字节值表示，浮点按位复制 |
| int64 / uint64 | 八字节值表示 |
| bool | 一字节零/一，Host 规范化后写入 |
| Shape / Stride | 按声明的整数宽度处理；Stride 单位为元素 |
| 可选数据及状态 | 内核显式定义存在标记、容量和状态 Tensor 协议 |

标量启动参数仅接受 `bool、int32、uint32、int64、uint64、float32`，地址参数使用 opaque handle。`int8、uint8、int16、uint16、float64` 在编译和模块加载时拒绝，内部参数种类及打包分支与该范围保持一致。GM Workspace 的字节存储以地址传递，不依赖 uint8 标量参数支持。

各参数从上一个参数结束处开始，按 `max(4, 类型自然对齐)` 对齐；参数区总大小按八字节向上对齐。AI CPU 的 ACL 下发接口拒绝零字节参数区，因此零参数内核仍保留八字节占位区。这是经真机确认必须保留的边界差异。

例如 `int32, uint32, float32, bool, int64, uint64` 的偏移依次为 `0, 4, 8, 12, 16, 24`，总大小为 `32` 字节。参数不再固定各占八字节。

`FunctionInfo.arg_types` 提供参数顺序与类型。AI CPU 的布局规划器同时供代码生成、编译回调参数区大小计算和 Runtime 使用；Host 按规划器写入，Device 按相同偏移通过 `memcpy` 恢复类型值。设备头文件检查指针宽度、端序、ABI 数据结构及参数区对齐。ABI 数据结构为 16 字节标识与 8 字节参数区大小，存放在 `.tl_aicpu_abi` 节。

Runtime 加载时校验 `acl_host_args` 和按 FunctionInfo 推导的参数区大小；不生成 JSON manifest，不保存重复的字段偏移表。接口模式编译选项在编译和缓存查询前拒绝。

编译端与加载端对 ELF 的判定保持一致：节名称必须在名称表边界内以空字符结束，ABI 节必须为 `SHT_PROGBITS`、长度为 24 字节，标识和参数区大小必须匹配。编译端在不可变缓存发布前检查，加载端覆盖 AOT 及缓存恢复，二者共用同一组畸形产物回归输入。

Host 参数缓冲与现有 Ascend 后端采用相同的提交调用生命周期：小参数区使用栈缓冲，较大参数区使用动态缓冲，调用 `aclrtLaunchKernelWithHostArgs` 后释放，不再额外保存至设备事件完成。当前 SDK 的覆盖测试包含连续排队、复用 Host 参数存储及混合宽度参数；该资格结论不扩展到未验证的 SDK。

不能将 Host 的 `DLTensor*`、Python 对象或 C++ 容器传给设备。Host 可见形状/标量可用于输出自动分配，设备数据决定的长度使用预分配容量及有效长度/状态 Tensor。

## 9. Runtime 与异步生命周期

本次对三处运行时差异分别处理：

| 差异 | 评估与实现 |
|---|---|
| 参数布局与打包 | 按现有 Ascend 的宽度/对齐规则独立实现；保留 AI CPU 的布尔规范化及零参数占位区，不修改 `ascend_module.cc` |
| 句柄缓存 | 统一按 Device ID 缓存，每个设备加载一次并取得函数句柄；同一设备的不同 Context 复用该句柄 |
| 异步资源保活 | 保留完成事件和后台保活器，用于在途设备代码与自动 Workspace；移除 Host 参数快照 |

`AicpuModuleNode` 保存 `aibin`、FunctionInfo、设备二进制和可选源码。构造与反序列化检查格式、设备 ELF、参数类型、启动元数据和 ABI，不探测 SDK 编译器；第一次执行才加载设备产物。

启动元数据要求 `arg_extra_tags` 为空；`launch_grid_only` 路径仅接受不重复的 `blockIdx.x/y/z` 标签。线程轴、动态共享内存、协作启动和 Cluster 等标签直接拒绝。参数打包器先检查普通参数数量，避免读取缺失参数；启动路径再检查总数量必须等于普通参数数加启动标签数，并要求每个启动参数为整数 `1`。两层检查均发生在 ACL 设备查询和下发之前。

Runtime 按 Device ID 管理 `AicpuDeviceModule`，显式设置 `cpuKernelMode=2` 调用 `aclrtBinaryLoadFromData`，通过 `aclrtRegisterCpuFunc` 注册 `tl_aicpu_kernel_entry`。该缓存维度与现有 Ascend 后端一致。真机验证已覆盖在两个 Context 中交替使用同一 Device 的函数句柄；不同 Device 使用独立句柄。

缓存维度与资源所属 Context 分开处理：设备模块记录首次加载 Context，卸载时切回该 Context；每个完成事件记录自己的提交 Context，轮询和销毁在对应 Context 中进行，并恢复调用前的有效 Context。保存 Context 失败时不切换 Context；恢复失败时报告错误，禁止继续下发新任务。析构清理保持不抛异常。后台回收线程先绑定模块加载 Context，再轮询各 Ticket，避免将尚未初始化线程 Context 当作调用方保存失败。调用方保持相关 Context 有效，不能在缓存模块或在途任务仍使用它时重置设备或销毁 Context。

调用使用现有 Torch-NPU Stream 交换，经 `aclrtLaunchKernelWithHostArgs` 在当前 Stream 下发一个逻辑任务。不生成专用 Host 启动动态库，不创建内部 CPU Stream 或跨 Stream 桥接。ACL 符号继续使用现有惰性 stub；AI CPU 专用完成事件及 Context 接口在事件创建前统一检查，不增加 AI Core 的符号要求。

每次提交只记录一个完成事件。Host 参数缓冲在提交调用期间有效；完成事件保留至内核结束，用于安全回收事件及确认设备代码和自动 Workspace 可以释放。自动 GM Workspace 由环境 Tensor 分配器创建。每个 Ticket 独立持有本次提交引用的 Tensor，确认对应事件完成并销毁后释放；共享 Workspace 的多个 Ticket 分别持有引用，不等待其他任务全部完成。

`AicpuRetainer` 保留在途设备模块并轮询完成事件。它仍然必要：可调用对象持有 Module 只能覆盖可调用对象本身的生命周期，无法单独覆盖“下发后立即删除可调用对象/Module”及 Host 提前释放自动 Workspace 的情况。CANN 要求相关任务全部完成后卸载二进制，因此本方案不依赖析构触发的隐式 Host 同步，也不照搬现有 AI Core 的析构行为。

包含自动 Workspace 的标准 Host 模块由私有 `ascend_aicpu_workspace` Runtime Module 包装整个 Packed 调用。Host Tensor 所有权在成功和异常退出时均释放，设备 Ticket 的引用独立保留到对应任务完成。嵌套调用继承外层 Workspace 引用，并在退出时恢复外层 Host 所有权，使内层提交也能安全引用外层工作区。包装模块随标准导入图序列化，JIT 与 AOT 直接加载共用清理逻辑；没有自动 Workspace 的内核不增加该包装。旧 AOT 产物使用的尾部释放回调继续保留；要获得整次 Host 调用的异常清理能力，需要重新导出旧 Workspace AOT 产物。

每个 AI CPU Runtime Module 在每个 Device 上的待回收队列最多保留 256 条任务记录，同一模块在同一 Device 上使用的不同 Stream 共享该队列；不同模块的上限相互独立。达到上限时报告背压，调用方同步该模块在该 Device 上仍有在途任务的相关 Stream 后重试。仅同步没有在途任务的调用方 Stream 不保证释放队列槽位；正常提交不插入 Host 同步。事件创建失败发生在启动调用之前，回滚当前 Ticket 及引用并允许重试；启动调用开始后发生失败或完成状态不明时标记 `poisoned`，隔离保留资源。进程退出先停止后台轮询，后续析构跳过迟到卸载，避免重入已开始清理的 CANN。

已完成任务由提交路径和 `AicpuRetainer` 后台轮询自动回收。调用方通过 Stream 同步或 Event 依赖管理设备执行，无需调用显式回收接口。Stream 同步保证设备任务完成，事件销毁和资源退役由既有异步机制完成，不要求在同步返回前完成。设备库不导出 Host submit/collect/close 接口。

## 10. AI CPU / AI Core 衔接与错误处理

AI CPU 与 AI Core 的衔接同时保证执行顺序和 GM 数据可见性。同一调用方 Stream 上的数据流为：

```text
输入准备 → ACL AI CPU Metadata 内核 → 完成 Event → AI Core 消费 Metadata
```

当前 ACL 直接加载路径已在资格验证环境通过默认及非默认 Stream 上的 AI Core 生产者、AI CPU 内核和 AI Core 消费者测试。Runtime 直接使用当前 Stream，依赖 Stream 内顺序，不创建内部 CPU Stream，不插入 Host 同步。

[Ascend C AI CPU 编程与 Stream 限制](https://asc.gitcode.com/guide/programming_guide/programming_model/ai_cpu_programming.html)描述的内核调用符原生启动路径不等同于这里的 ACL 直接加载模式；本方案采用经真机验证的 ACL 路径。资格结论限于使用文档列出的 SDK 和设备，其他组合需要独立验证。

输入或消费者位于不同 Stream 时，由调用方使用 Event 或框架 Stream 依赖建立顺序，并遵守 Torch 分配器的跨 Stream 使用规则。Runtime 不推断任意 Stream 之间的数据依赖。

设备入口在返回前执行 `AscendC::DataStoreBarrier()` 发布 GM 写入。Stream 顺序与 GM 可见性分别验证，最小 AI Core 消费夹具必须读到最新 Metadata。回收用的完成 Event 不代表随后提交的消费者已经执行完成。

错误处理区分以下情况：

| 错误 | 处理方式 |
|---|---|
| Host 可验证的参数数量、类型、设备和形状错误 | 由 Packed API、Adapter 或 Runtime 在提交前检查 |
| 编译失败 | 报告构建命令、编译日志及设备源码 |
| 加载失败 | 区分格式、设备 ELF、ABI 校验和 ACL 加载/注册失败 |
| 提交失败 | 报告 ACL 操作、错误码及可取得的 CANN 诊断 |
| Device 数据决定的容量/有效性错误 | 内核通过显式状态 Tensor 报告，消费方检查有效性 |
| 异步设备执行失败 | 在调用方显式同步等 SDK 异步错误检查点报告 |
| 回收或 Context 失效 | 保持设备模块及资源引用，不在完成状态不明时卸载 |

AI CPU 入口正常结束返回 `0`；其返回值不作为 Python 同步返回值或 Metadata 业务输出。Metadata 通过输出 Tensor 交付，显式状态 Tensor 的有效性协议由生产者和消费者共同遵守。

## 11. 缓存与 AOT

独立使用 `aicpu-binaries` 缓存空间。`AicpuBinaryCache` 与现有 Ascend/PTO 缓存类一同位于缓存层，通过 `make_key()` 统一组织 TileLang 版本、源码哈希、Target kind/架构、产物格式、参数区大小、编译选项和工具链身份。工具链身份包含 `acl_host_args`、ACL 加载路径、Bisheng/HCC、SDK、sysroot、设备库及后端编译输入。编译回调只调用缓存的查询、编译和保存接口。编译产物是设备 ELF，不绑定 Host 指令集。

外层 JIT 缓存通过后端 `toolchain_stamp` 在查询前纳入工具链、ABI、产物和加载路径身份。已纳入指纹的 SDK 文件或后端源码变化后，使用新进程刷新进程内工具链指纹。

设备编译选项以文本参与缓存键，`-include` 等选项引用的外部文件内容不在指纹中。此类文件变更后，先将 `TILELANG_CACHE_DIR` 设为新目录，再启动新进程；设备二进制缓存与外层 JIT 缓存共同使用该目录。原生库开发重编译时使用 `TILELANG_KERNEL_CACHE_USE_LIB_STAMP=1`，将原生库内容加入缓存键。

AOT 沿用现有 Runtime Module 的标准序列化方式，依次保存：

| 字段 | 内容与用途 |
|---|---|
| `fmt` | `aibin`，与现有 Ascend 后端统一的设备二进制格式标识 |
| `FunctionInfo` 映射 | 内核名称、参数类型及标准启动元数据 |
| 设备二进制 | AArch64 设备 ELF，包含 `.tl_aicpu_abi` 参数契约 |

模块类型 `ascend_aicpu` 选择 AI CPU Runtime Loader。读取时有界校验格式，拒绝截断数据、非法参数类型、设备 ELF 类别/端序/架构错误、缺失 ABI 及参数区大小不匹配。加载时读取 `.tl_aicpu_abi`，无需执行 Host 动态库函数来验证 ABI；首次调用才通过 ACL 加载和注册设备函数。

`kernel.export_library("metadata.so")` 导出的外层文件仍是仓库标准 Host AOT 库，其内嵌序列化后的 AI CPU 设备模块；它与内部设备 `kernel.aibin` 的职责不同。外层 AOT 库需要匹配 Host 架构，执行需要匹配的 CANN 运行时及设备。重定位和禁止编译器调用的独立进程加载均纳入验收。

原生 `InspectSource("aibin")` 与现有 Ascend 一样返回设备二进制内容；空格式和 `aicpu` 返回可用源码。反序列化后仍可检查设备二进制，源码可以为空。Python 的 `inspect_source` 是 UTF-8 文本接口，任意 ELF 内容的无损读取使用原生字节通路；回归通过测试专用 Bytes 桥接核对完整内容。

旧 `so` 格式产物不再加载，即使其设备 ELF 和 `acl_host_args` ABI 合法；格式检查与 ABI 检查保持独立。旧 `raw_args_v1`、JSON manifest 及自定义开发格式也不加载。内层缓存保存 `kernel.aibin`，格式身份参与内层二进制和外层 JIT 缓存键，使旧条目失效；不修改或删除既有缓存目录。旧 AOT 从源码重新编译导出。

TileLang 导入和源码生成不要求 SDK。SDK 编译资源仅在编译和缓存指纹建立时探测；AOT 加载不探测编译器或调用构建工具。

## 12. 测试与验收标准

验收以 Metadata 的设备执行行为为准，不以外部算子迁移数量为标准。测试分为四层：

| 层级 | 必须覆盖的内容 |
|---|---|
| 编译单测 | Metadata 所需类型、有限控制流、ABI 偏移、`acl_host_args` 入口与设备 ABI 数据、冲突编译选项拒绝、负数除法、索引、非法存储域和不支持的操作 |
| 工具链测试 | 目标架构、依赖资源、常规参数区调用的编译链接、启动契约一致性、冷编译、缓存失效、重定位、无 SDK 导入 |
| 真机测试 | 真实 AI CPU 任务类型、空/尾部输入、非法设备数据、多 Stream、多设备、对象提前释放 |
| 集成测试 | Metadata 与独立参考实现一致、最小 AI Core 夹具消费、重复调用、并发隔离 |

代表性 Metadata 验证用例包括：

- 序列区间：从有效的前缀偏移生成各序列起点和长度，覆盖空序列、非等长序列和边界长度。
- 分核边界：按明确的任务划分规则生成起止范围，检查覆盖完整、区间合法、无重复和无遗漏。
- 分段与工作区偏移：生成有效任务数量和 Workspace 偏移，检查容量、对齐和边界。
- 动态输入：覆盖输入规模变化、可选输入、非连续输入的支持或明确拒绝，以及非法设备数据的错误路径。
- 消费验证：最小 AI Core 夹具读取生成的 Metadata，校验 Stream 依赖及数据可见性，不依赖迁移外部业务算子。

独立 CPU/NumPy 参考实现仅用于测试结果对照，不参与 AI CPU 设备执行路径。测试覆盖范围和执行方法见[使用文档](aicpu_readme.md)；单卡环境中的双卡用例跳过。

本次验收必须同时满足：

- Profiling 确认 Metadata 任务运行在 AI CPU。
- Metadata 内容与独立参考实现一致。
- 最小 AI Core 测试夹具能在独立 Stream 上正确消费输出，且跨 Stream 事件依赖和 GM 数据可见性得到验证。
- 正常调用路径没有隐式 Host 数据回传或同步。
- 编译、加载、提交和设备执行失败能够被区分。
- 缓存、AOT、动态形状、输出分配、Workspace 与异步生命周期满足设计约定。
- 现有 AI Core Ascend 后端回归测试通过。

性能分别记录冷编译、缓存加载、主机提交、设备执行和 Metadata 生成至 AI Core 消费的端到端耗时。对照采用同一 Metadata 规则、相同输入与相同调用边界的参考内核，性能门限依据 SDK 资格验证取得的基线确定并冻结，不依赖 `ops-transformer` 算子迁移。

本次交付必须满足：**“本仓新增的代表性 Metadata 内核经 TileLang 原生生成，在 AI CPU 上异步执行，并由最小 AI Core 测试夹具直接消费”**。它覆盖编译、ABI、运行时和数据衔接问题，且交付范围始终限定为 Metadata 类算子支持。

## 13. CANN 官方参考资料

本方案使用以下五项参考资料。R1—R3 为 CANN 9.1.X Runtime 接口文档，R4 为 CANN 9.1.0-beta.3 AI CPU 算子下发示例，R5 为 Ascend C 持续开发的 master 预览文档。接口语义和编程约束据此核对，编译参数、ABI 和运行行为在使用文档所列实际 SDK 安装上完成验证，不以参考文档版本直接推导 SDK 兼容性。

| 编号 | 参考资料 | 本方案中的用途 |
|---|---|---|
| R1 | [AI CPU 加载模式与 cpuKernelMode](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910/API/runtimeapi/aclcppdevg_03_1810.html) | 核对 `cpuKernelMode` 的加载和注册模式，区分内置算子、自定义算子和内存加载方式。 |
| R2 | [aclrtBinaryLoadFromData](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910/API/runtimeapi/aclcppdevg_03_1896.html) | 核对内存二进制加载、加载选项及 Device/Context 约束。 |
| R3 | [aclrtRegisterCpuFunc](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910/API/runtimeapi/aclcppdevg_03_1897.html) | 核对 AI CPU 函数注册以及入口名、算子类型和函数句柄之间的关系。 |
| R4 | [AI CPU 算子下发示例](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/910beta3/programug/commopdev/docs/zh/comm_op_dev_guide/aicpu_comm_op_dev/create_res.md) | 对照 Host 侧 AI CPU 算子下发流程和参数组织方式。 |
| R5 | [Ascend C AI CPU 编程与 Stream 限制](https://asc.gitcode.com/guide/programming_guide/programming_model/ai_cpu_programming.html) | 核对 `.aicpu` 入口、单指针参数、Host 异构调用、运行状态返回值及 AI CPU / AI Core 分 Stream 限制。 |

R1—R3 定义本次 ACL 直接加载、注册及 Context 契约；R4 用于核对下发概念；R5 用于核对设备编程模型及区分原生内核调用符路径。实现只交付 Metadata 类算子支持，不扩展通信算子或传统算子兼容路径。

参考资料更新日期为 2026-11-25；设计与实现同步日期为 2026-11-28。
