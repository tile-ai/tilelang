# Ascend AI CPU Metadata 实现与验收记录

初始验证日期：2026-11-25；ACL 直接加载调整：2026-12-09。前期变更记录保留各自验证时的实现状态，当前契约及最新结果以本节和文末记录为准。

本次实现独立 `ascend_aicpu` Target（别名 `aicpu`）、串行 Metadata 方言与编译流水线、AI CPU 设备代码生成、AArch64 设备库与 ACL 直接加载、异步运行时、工作区管理、缓存及 AOT。不包含 ops-transformer 算子迁移和常驻 Worker Scheduler。设计文档见 [aicpu_design.md](aicpu_design.md)，并随实现契约同步更新。

## 环境

- 仓库基线：`4ed9b9ed`；开发分支：`codex/ascend-aicpu-metadata`。
- 主机：Linux x86_64；设备：Ascend950DT_9574，当前只有 1 张 NPU。
- 设备编译架构：`dav-3510`；TileLang 原生库：Release、USE_ASCEND=ON、USE_LLVM=OFF。
- SDK 实际目录：`/usr/local/Ascend/cann-9.3.0`。该安装的 `compiler/version.info` 自报 `Version=9.2.0`，时间戳 `20260930_000324083`；Bisheng 输出构建时间 `2026-09-29T23:53:43+08:00`。本次结论对应这套实际安装的 SDK，目录名不能替代组件身份。二进制及外层 JIT 缓存键包含工具链及相关输入文件的内容摘要。

## 实现契约

- 单任务 `T.Kernel(1)`，支持有限串行控制流、标量 GM 访问、int32/uint32/int64/uint64/float32/bool、静态局部数组、串行 copy/fill。
- 局部数组总量限制为 32768 字节。GM 工作区使用显式容量，或通过 `T.alloc_global` 从 Torch 环境分配器分配；尺寸只能来自 Host 可见的输入形状/标量。
- 设备入口为 C 符号 `tl_aicpu_kernel_entry(void*)`，启动 ABI 为 `acl_host_args`。按类型宽度、参数最小四字节对齐和缓冲八字节对齐打包，零参数占位八字节；设备 `.tl_aicpu_abi` 校验 ABI 和参数区大小，禁止接口模式编译选项。
- 通过 `cpuKernelMode=2` 和 `aclrtRegisterCpuFunc` 加载注册设备库，按 Device ID 缓存句柄，保留加载及事件的所属 Context，经 ACL 在调用方 Stream 直接下发。每次提交一个完成 Event，无内部 Stream 或桥接，正常提交不添加 Host 同步。Host 参数只在提交调用期间持有，事件、设备模块和自动工作区持有至安全完成。
- 二进制缓存及外层 JIT 缓存包含 ABI、工具链、ACL 加载路径和后端编译输入身份。AOT 使用 `aibin` 作为产物类型标识，序列化格式、FunctionInfo 与设备 ELF，校验设备架构及 ABI。旧 `so` 格式、Host 启动包装及 manifest 产物必须重新编译。
- AI Core 的 Target 判断和专用编译流水线保持原语义。

## 构建与测试结果

原生库构建成功；Ruff、clang-format 检查及 `git diff --check` 通过。

初始实现合并执行以下测试，结果为 **108 passed、4 skipped**（后续变更验收记录见文末）：

```bash
python3 -m pytest -q \
  testing/ascend/aicpu \
  testing/ascend/target/test_tilelang_ascend_target.py \
  testing/python/backend/test_tilelang_backend_module.py \
  testing/python/cache/test_tilelang_kernel_cache_atomic_save.py \
  testing/python/cache/test_tilelang_kernel_cache_integrity.py
```

覆盖内容：

- 无 CANN/Torch-NPU 的导入模拟及无 SDK 探测的源码生成。
- Target/执行后端隔离、不支持类型与操作诊断、冲突编译选项拒绝。
- 六种 GM 类型的真实设备读写，包含 uint64 最高位；混合宽度标量、float32、bool、负数除法与取模。
- 动态输出分配、空输入、非规则输入、非法数据状态、步长及非零存储偏移。
- 局部数组、copy/fill、任务分核、调用方及 Runtime 分配的 GM 工作区。
- 非默认/并发 Stream、重复调用、AI Core 消费和状态保护。
- 独立反序列化模块在提交后提前释放，退役后资源回收。
- AOT 重定位，以及禁止编译器调用的独立进程加载；包含自动工作区的 AOT 执行。
- 缓存工具链身份变化、内存缓存命中前的身份检查、原子保存与完整性回归。

跳过项为一个双 NPU 测试和三个现有缓存用例的条件跳过。缓存与后端注册中的纯逻辑 CUDA 用例显式指定 `sm_90`，无需 CUDA 硬件。测试日志：`/tmp/tilelang_aicpu_acceptance_tests.log`。

## 真实任务类型

对独立示例执行：

```bash
msprof --aicpu=on --output=/tmp/tilelang_aicpu_profile \
  python3 examples/ascend/aicpu/sequence_metadata.py
```

示例验证通过。CANN 导出的 `op_summary` 中：

| 入口 | Task Type | Stream ID | 追踪中的 Task Duration |
|---|---|---|---|
| `_Z21tl_aicpu_kernel_entryPv` | AI_CPU | 44 | 154.102 μs |
| `consume_metadata_kernel` | AI_VECTOR_CORE | 87 | 4.487 μs |

追踪同时包含两侧 Event Record/Wait，确认实际下发 AI CPU，且与 AI Core 使用不同 Stream。原始结果目录为 `/tmp/tilelang_aicpu_profile/PROF_000001_20261125034004214_00212353IEIGQOKD`。

## 性能观察与验证边界

四个序列、预分配输出、预热后每轮连续提交 50 次，共观察三轮：

| 路径 | 每次 Host 提交时间范围 | 每次调用方 Stream 时间范围 |
|---|---|---|
| Metadata | 69.4–110.0 μs | 70.6–111.2 μs |
| Metadata → AI Core | 74.4–117.9 μs | 75.3–119.4 μs |

原始记录为 `/tmp/tilelang_aicpu_warm_benchmark.json`。这组开发环境观察用于记录开销；采样期间存在其他测试活动，不能据此证明业务加速，也不能直接比较两条路径的性能。Profiler 单次追踪含冷启动影响，不能替代预热后的性能评估。

本次未验证双设备、AArch64 Host、LLVM Host Codegen、其他芯片/SDK 发行包，也未对共享设备注入致命设备故障。正常提交、状态保护、模块/工作区异步生命周期和资源回收已通过上述真实设备测试。

使用入口见 [AI CPU Metadata 指南](aicpu.md)。

## 目录整理复核

文档统一归档至 `docs/ascend/`，代码生成、运行时和 copy/fill 实现分别归入既有的 `src/ascend/codegen/`、`src/ascend/runtime/` 和 `src/ascend/op/`。构建配置、文档导航和相对链接同步更新；该次目录整理未改动设计文档内容；本次 ABI 精简已同步更新设计。

重新构建通过。首次完整回归为 107 passed、4 skipped，AOT 独立子进程出现一次超时；该用例单独重跑通过，使用同一产物的逐步加载检查也通过。随后完整复测为 **108 passed、4 skipped**，耗时 35.37 秒；首次超时原因尚未确定。

复测日志：`/tmp/tilelang_aicpu_relayout_tests_retry.log`；首次超时日志：`/tmp/tilelang_aicpu_relayout_tests.log`。

## 文件拆分与命名复核

- 代码生成器声明与实现分别位于 `src/ascend/codegen/codegen_ascend_aicpu.h` 和 `src/ascend/codegen/codegen_ascend_aicpu.cc`。
- copy/fill 分别位于 `src/ascend/op/copy_aicpu.cc` 和 `src/ascend/op/fill_aicpu.cc`；目标判断与串行循环转换复用 `src/ascend/op/aicpu_utils.h`。
- 运行时文件统一命名为 `src/ascend/runtime/ascend_aicpu_module.cc`，相关引用已更新。

重新配置并构建原生库通过；clang-format 和 `git diff --check` 通过。完整回归为 **108 passed、4 skipped**，耗时 73.57 秒。日志：`/tmp/tilelang_aicpu_split_tests.log`。

## 模块构建职责拆分复核

按现有 Ascend/CUDA 后端惯例，`codegen_ascend_aicpu.h/.cc` 保留代码生成类、标量节点输出及 AI CPU 入口包装输出；新增 `src/ascend/codegen/rt_mod_ascend_aicpu.cc` 负责模块级源码生成组织、FunctionInfo 提取（当时还含 ABI manifest，后续已移除）、编译回调、Module 创建和构建入口注册。执行和异步资源管理仍由 runtime 模块承担。

重新配置和构建通过；示例在 `tl.emit_line_directives=0` 下的生成源码与重构前逐字节一致，共 1255 字节。完整回归为 **108 passed、4 skipped**，耗时 47.06 秒。clang-format 与 `git diff --check` 通过。测试日志：`/tmp/tilelang_aicpu_rtmod_tests.log`。

## CANN 验证基线说明调整

2026-11-26：移除 ABI manifest 中硬编码的 CANN 验证基线字段，改由使用指南的 Validated CANN baseline 章节说明。这次基线字段调整后，工具链身份当时仍记录在 `build_identity` 中；该字段随后随 JSON manifest 一并移除，见文末紧凑格式变更记录。运行时不存在对被移除字段的依赖，原生库重新构建通过；源码生成和 AOT 重定位/无编译器加载相关检查共 **37 passed**，耗时 32.23 秒。日志：`/tmp/tilelang_aicpu_baseline_tests.log`。


## 紧凑 Runtime Module 格式验收

2026-11-26：删除 `CreateAscendAicpuAbiManifest`、JSON manifest 的生成与存储，以及仅供 manifest 使用的编译回调工具链身份返回值。工具链身份继续参与二进制与外层 JIT 缓存键。

模块使用标准 TVM 序列化器，依次保存 `fmt`、`FunctionInfo` 映射和启动库二进制。该次变更采用 `native_wrapper.raw_args_v1.v2`，区分序列化格式与设备启动 ABI；后续已移除额外后缀，见文末格式标识简化记录。参数总字节数由 `max(1, parameter_count) * 8` 推导，不再维护重复布局描述。

保留格式版本、支持的参数类型、主机 ELF64 类别/端序/架构，以及原生启动库导出的 ABI 与参数区大小校验。旧 `TLAICPU1` manifest 产物明确拒绝加载并要求重新编译。设计文档、使用指南和后端说明已同步更新。

原生库重新构建成功。新增 24 项无 NPU 的模块兼容性测试，覆盖精简格式正常加载、旧格式/版本不匹配、截断数据、参数类型与函数数量、主机 ELF 不匹配、空/错误 ABI 标识和参数区大小不匹配。编译与模块兼容性测试共 **60 passed**。

完整回归执行本记录前述测试集合，结果为 **132 passed、4 skipped**，耗时 264.58 秒。覆盖真实设备执行、Stream 协同、模块异步生命周期、AOT 重定位、禁止编译器调用的独立进程加载，以及公共后端和缓存回归。跳过项仍为一个双 NPU 用例和三个现有缓存用例。Ruff、clang-format 与 `git diff --check` 通过。

日志：

- 构建：`/tmp/tilelang_aicpu_compact_build.log`。
- 编译与模块兼容性：`/tmp/tilelang_aicpu_compact_module_tests.log`。
- 完整回归：`/tmp/tilelang_aicpu_compact_acceptance_tests.log`。


## 格式标识简化验收

2026-11-27：按现有 Ascend 的 `[fmt][FunctionInfo][binary]` 序列化惯例，该次变更将 AI CPU 格式标识改为 `native_wrapper.raw_args_v1`，移除额外的序列化版本后缀；后续按产物类型进一步改为 `so`，见文末。读取格式标识时的长度上限由格式常量自动推导，不再重复维护字符串长度。序列化字段与设备启动 ABI 保持不变。

保留格式精确匹配、参数类型、主机 ELF 类别/端序/架构，以及 `tl_aicpu_abi()` 和 `tl_aicpu_arg_bytes()` 校验。模块兼容性测试覆盖新的正常格式，并拒绝旧后缀格式和错误启动 ABI。

格式身份纳入 AI CPU 后端已有的缓存指纹，防止 JIT 复用旧格式产物；无需修改公共缓存接口。此前带后缀的 AOT 开发产物需要重新编译并导出。

原生库重新构建成功；Ruff、clang-format 和 `git diff --check` 通过。针对本次格式调整执行编译、模块兼容性与 AOT 回归，结果为 **62 passed**，耗时 67.91 秒：

```bash
python3 -m pytest -q   testing/ascend/aicpu/test_compiler.py   testing/ascend/aicpu/test_module.py   testing/ascend/aicpu/test_runtime.py::test_aot_relocation_lifetime_and_compiler_free_process
```

AOT 用例覆盖真实设备执行、重定位、异步生命周期、自动工作区，以及禁止编译器调用的独立进程加载。缓存回归新增格式身份变化对外层 JIT 缓存键的检查。本次执行上述针对性回归；文档前节的 132 项完整回归属于前一轮变更记录。

构建日志：`/tmp/tilelang_aicpu_format_build.log`；测试日志：`/tmp/tilelang_aicpu_format_tests.log`。


## 产物类型与启动 ABI 独立校验验收

2026-11-27：按现有 Ascend 使用 `fmt="aibin"` 表示产物类型的惯例，AI CPU 统一采用 `fmt="so"` 表示包含设备资源的主机共享库。模块类型 `ascend_aicpu` 继续选择 AI CPU Runtime Loader；序列化字段仍为 `[fmt][FunctionInfo][binary]`。

启动 ABI 不再编码进产物格式名称。首次使用启动库时独立校验 `tl_aicpu_abi() == "raw_args_v1"`，并校验 `tl_aicpu_arg_bytes()` 与 FunctionInfo 推导的参数区大小一致。主机 ELF 架构和参数类型检查继续保留。

构建入口、运行时格式常量、后端缓存身份及测试夹具统一为 `so`。设计文档和使用指南已同步更新。旧自定义格式的 JIT 缓存因格式身份变化而失效，旧 AOT 开发产物需要重新编译导出。

原生库构建、Ruff、clang-format 与 `git diff --check` 通过。编译、模块兼容性和 AOT 针对性回归结果为 **63 passed**，耗时 58.78 秒。覆盖 `so` 正常加载、同长度非法标识、错误产物类型、旧开发格式拒绝，以及原生 ABI/参数区大小不匹配；AOT 用例覆盖真实设备执行、重定位、异步生命周期、自动工作区和禁止编译器调用的独立进程加载。

```bash
python3 -m pytest -q \
  testing/ascend/aicpu/test_compiler.py \
  testing/ascend/aicpu/test_module.py \
  testing/ascend/aicpu/test_runtime.py::test_aot_relocation_lifetime_and_compiler_free_process
```

构建日志：`/tmp/tilelang_aicpu_so_build.log`；测试日志：`/tmp/tilelang_aicpu_so_tests.log`。


## CPU 方式 min/max 代码生成验收

2026-11-27：AI CPU 的 MinNode/MaxNode 按 CPU C codegen 的方式统一调用三元表达式输出逻辑，先物化左右操作数，再使用结果 ID 进行比较和选择。

该轮实现对纯表达式使用 `SSAGetID`，对 GM 读取和有副作用的调用使用独立临时变量；后续已统一为所有操作数独立物化，见文末简化验收记录。断言条件先完成表达式生成，再输出 `assert`，保证条件中的 min/max 临时声明位于合法位置。

本轮仅调整 AI CPU min/max 和关联的断言输出，并补充测试、设计及使用说明。此前回退的工作区租约、工具链缓存、缓存类迁移和命名 Pass 等修改保持回退状态。设备入口、`raw_args_v1` 及 `fmt="so"` 保持原有契约。

新增回归覆盖：

- 相同文本的有副作用调用在两个 min/max 表达式中分别执行。
- int32、uint32、int64、uint64、float32 标量生成体的 Host C++ 语法检查。
- 真实设备连续副作用调用、GM 更新后再次取值、嵌套 min/max 和断言条件。计数结果为 5，输出为 `[1, 2, 2, 3, 4, 5]`。

原生库构建、Ruff、clang-format 和 `git diff --check` 通过。编译、模块兼容性、新增设备用例及 AOT 回归为 **70 passed**，耗时 47.38 秒：

```bash
python3 -m pytest -q \
  testing/ascend/aicpu/test_compiler.py \
  testing/ascend/aicpu/test_module.py \
  testing/ascend/aicpu/test_runtime.py::test_min_max_materialize_each_occurrence_and_refresh_gm_reads \
  testing/ascend/aicpu/test_runtime.py::test_aot_relocation_lifetime_and_compiler_free_process
```

构建日志：`/tmp/tilelang_aicpu_minmax_build.log`；测试日志：`/tmp/tilelang_aicpu_minmax_tests.log`。


## min/max 统一物化精简验收

2026-11-27：将左右操作数的物化直接放入 `PrintTernaryCondExpr_`，删除 `PrintMinMaxOperand_`、副作用分类分支及其分析头文件依赖。

所有操作数均通过独立临时变量取值，然后生成三元表达式；不在此处按表达式文本复用结果。纯表达式、GM 读取和有副作用的调用采用同一条路径，纯表达式优化交给后续 C++ 编译器。断言条件仍在输出 `assert` 之前完成生成。

复用上一节的回归用例，不增加检查实现细节的重复测试。原生库构建、clang-format、Ruff 与 `git diff --check` 通过。启用仓库已有原生库缓存指纹选项，确保本轮设备编译使用新构建库；结果为 **70 passed**，耗时 124.92 秒：

```bash
TILELANG_KERNEL_CACHE_USE_LIB_STAMP=1 python3 -m pytest -q \
  testing/ascend/aicpu/test_compiler.py \
  testing/ascend/aicpu/test_module.py \
  testing/ascend/aicpu/test_runtime.py::test_min_max_materialize_each_occurrence_and_refresh_gm_reads \
  testing/ascend/aicpu/test_runtime.py::test_aot_relocation_lifetime_and_compiler_free_process
```

构建日志：`/tmp/tilelang_aicpu_uniform_minmax_build.log`；测试日志：`/tmp/tilelang_aicpu_uniform_minmax_tests.log`。

## DSL 能力清单回归与诊断验收

2026-11-27：逐项补齐第 5 章 DSL 能力清单的有效回归覆盖。实现修改集中在 AI CPU Python 合法性检查，复用现有编译流水线、代码生成和 Runtime；本轮没有原生 C++ 修改。

合法性检查改用前序遍历，先拒绝 Cube/Vector/SIMD VF/SIMT VF 作用域，再检查其内部实现节点。外层 DMA 操作优先于内部 access_ptr 报错。诊断通过仓库已有的 Span 读取接口获得语句位置，并回退到函数位置；构造内核前设置 `TILELANG_ENABLE_IR_SPAN=1` 即可采集源码位置。GEMM、DMA 和 SetFlag/WaitFlag 回归同时断言内核名、具体操作、替代方式及用户源码行。

设备回归覆盖：

- float32 到 int32 的有限范围转换、int32 到 float32 的舍入，以及包含 NaN、无穷大和正负零的六种比较。
- AI CPU 显式 if/else；布尔标量 False/True 的 ABI 值及条件分支。
- 部分 copy 保留非零填充尾部，消除原填充随后被完整覆盖导致的无效看护。
- int32、uint32、int64、uint64、float32、bool 的局部数组及 GM 填充。输出预置为不同值，包含需要实际写入 False 的 GM 用例。

无需设备的编译回归覆盖：

- 单个或多个局部数组累计恰好 32768 字节、超出一个 int64 元素，以及动态局部数组拒绝。
- 动态 int64 索引和步长、超过 32 位范围的索引常量。检查生成代码，不分配超大设备张量。
- Cube、Vector(1/2)、SimdVF、SimtVF(1/128)、GEMM、UB/L1/L0A/L0B/L0C、DMA、SetFlag/WaitFlag 的明确拒绝。

新增的 10 个硬件作用域/操作诊断用例在修改前为 **10 failed**，修改后为 **10 passed**。全量用例由 94 项增加到 123 项。本轮最终结果为 **122 passed, 1 skipped**，耗时 **279.49 秒**；跳过项为单卡环境中的双卡用例。全量包含设备执行、Stream 协作、自动工作区、AOT 重定位和禁止编译器调用的独立进程加载。

```bash
TILELANG_KERNEL_CACHE_USE_LIB_STAMP=1 python3 -m pytest -q testing/ascend/aicpu
```

Ruff 格式与检查、`git diff --check`、本轮新增行的空白检查，以及设计文档中用例名称和相对链接检查通过。设计文档已补充 DSL 到用例的映射，使用文档已明确 float32 转换/比较定义域及源码位置采集方式。

测试日志：`/tmp/tilelang_aicpu_dsl_regression_tests.log`。修复前诊断回归日志：`/tmp/tilelang_aicpu_dsl_before_tests.log`；修复后诊断回归日志：`/tmp/tilelang_aicpu_dsl_diagnostic_tests.log`。

## 设计与 Runtime 契约同步

2026-11-28：对照当前源码、Runtime 接口注释和既有验收记录更新设计及使用文档：

- 编译流水线顺序与实际 Pass 顺序对齐，说明 copy/fill 的目标注册及串行 lowering、`CodeGenTileLangCBase` 基类，以及源码生成/SDK 构建/Module 装配职责。
- 参数区名称统一为 `TlAicpuArgs` 和 `TL_AICPU_WORDS`；说明 Host 可见形状的自动输出分配与 Device 数据决定输出长度时的容量/有效性协议。
- 工具链章节采用实际原生启动包装流程，移除未实现的 Provider 抽象描述，明确共享库内嵌 `.aicpu_binary` 设备资源。
- 第 9 章补齐六个 C 接口的用途及返回约定，说明 Module 加载库、Context/Stream 桥接、Ticket、按启动库保活的 Workspace、后台回收、256 项背压及异常隔离。
- 事件顺序明确为等待 Metadata 完成、记录退役事件、后续提交消费内核；修正使用文档中消费与退役的顺序。
- SDK 基线及组件身份由使用文档和环境记录统一维护；说明进程内工具链身份缓存、原生库缓存指纹选项，以及 AOT 加载不探测编译器的边界。

本轮为文档同步，完成相对链接与章节锚点、Python 示例语法、Markdown 围栏、六个导出接口名称、DSL 用例名称及新增行空白检查，并通过 `git diff --check`。未重新执行设备测试；设计文档引用的 **122 passed、1 skipped** 为上一节记录的 2026-11-27 全量回归。

## ACL 设备产物直接加载验收

2026-12-09：验证并切换为“AI CPU 设备共享库 + ACL 直接加载”路径。本文此前各轮的 Host 包装、三事件桥接和导出接口记录是历史实现，当前契约已在文首、设计和使用指南同步。

先完成两个独立实验：

1. 从既有 Host 包装中提取 AArch64 设备 ELF，使用 `cpuKernelMode=2` 调用 `aclrtBinaryLoadFromData`，随后 `aclrtRegisterCpuFunc`、`aclrtLaunchKernelWithHostArgs`，设备输出得到预期的 `123456789`。
2. 使用 Bisheng `--cce-aicpu-only -c` 与 HCC 直接构建设备共享库。默认 Stream 及两个非默认 Stream 各连续执行 32 次“AI Core 生产者 → ACL AI CPU → AI Core 消费者”，结果全部正确。实验还在下发返回后立即覆盖 Host 参数区，输出仍正确；正式实现继续保留参数快照至完成事件，未以此实验代替参数生命周期管理。

初始探针只用于验证，生产编译链直接输出 AArch64 `ET_DYN` 设备 ELF，不从 Host 包装提取资源。原生 `.asc` 启动包装、针对算子包装库的 `dlopen/dlsym`、临时动态库落盘、内部 AI CPU Stream 和三事件桥接已移除。Runtime 按 ACL Context 缓存设备二进制/函数句柄，在调用方 Stream 下发，一个完成事件负责异步资源回收。`so` 格式标识保持不变，`raw_args_v1` 和参数字节数改由设备 `.tl_aicpu_abi` 数据独立校验。旧 Host 包装产物必须重新编译。

回归中发现并修复：

- AOT 子进程退出时，迟到的设备模块析构可能重入已开始清理的 CANN，导致 `aclrtBinaryUnLoad` 崩溃。增加退出处理，协调停止后台轮询并跳过迟到卸载；原 AOT 重定位/独立进程用例在修复前失败，修复后两轮设备回归均通过。
- 直接链接暴露 AI CPU 断言辅助代码对 `libc_sec.so` 的依赖。设备链接显式加入该库并纳入工具链指纹，保留未解析符号检查；既有 min/max/断言设备回归通过。

最终验证：

| 检查 | 结果 |
|---|---|
| 原生库增量构建 | 通过 |
| AI CPU 编译与设备模块兼容性 | 94 passed |
| 公共 Ascend stub、Ascend 二进制缓存、源码后缀及相关后端注册 | 14 passed |
| AI CPU 真实设备完整回归 | 35 passed、1 skipped，86.30 秒；跳过双 NPU 用例 |
| 序列 Metadata 与 AI Core 消费者示例 | 通过 |
| Ruff、clang-format、`git diff --check` | 通过 |

去重后的选定回归合计 **143 passed、1 skipped**。覆盖默认/非默认 Stream 直接协同、并发调用、GM/局部六类数据、标量 ABI、min/max 与断言、动态索引、自动 Workspace、提前释放 Module、AOT 重定位及禁止编译器的独立进程执行。新增的 fake-CANN stub 回归证明：缺少 AI CPU 专用接口时，既有 AI Core 接口仍可使用；AI CPU 接口仅在调用时报告缺失符号。

一次扩大通用后端测试范围的检查额外执行了原有裸 `cuda` 用例；由于本机没有 CUDA GPU，架构自动检测失败。该用例及 CUDA 相关实现未修改，最终相关回归仅选择本次涉及的后端条目。

日志和探针位于 `/tmp/tilelang-aicpu-acl-probe/`：`probe.log`、`linked_probe.log`、`mixed_probe.py` / `mixed_probe.log`、`build_final.log`、`unit_final.log`、`runtime3.log`、`example_final.log`。资格结论限于本文记录的单张 Ascend950DT_9574 和实际安装 SDK，不推导为其他芯片/SDK 组合已验证，也不据此声明性能提升。

## 运行时三项差异评估与统一验收

2026-12-09：评估参数布局、句柄缓存和异步生命周期后实施以下调整。按用户要求，`src/ascend/runtime/ascend_module.cc` 与本轮修改前逐字节一致；没有将 AI CPU 实现抽入现有 Ascend 后端。

| 项目 | 结论及实现 |
|---|---|
| 参数 ABI | 按现有 Ascend 的宽度/对齐规则，在 `ascend_aicpu_module.cc` 独立实现；AI CPU 布局声明由 `ascend_aicpu_arg_pack.h` 提供给 Runtime 和 CodeGen |
| 句柄缓存 | 改为按 Device ID 缓存；记录加载 Context 供卸载使用，逐事件记录提交 Context 供查询/销毁使用 |
| 异步资源 | 保留事件、设备代码和自动 Workspace 保活；移除参数快照，Host 参数使用提交调用期间的栈/动态缓冲 |

布局标识改为 `acl_host_args`，`so` 产物格式和标准三字段序列化不变。旧 `raw_args_v1` 在总参数字节数相同时也明确拒绝加载；缓存指纹随 ABI 和后端输入变化失效，旧 AOT 必须重新编译。混合 `int32/uint32/float32/bool/int64/uint64` 的独立参考偏移为 `0/4/8/12/16/24`，总长 32 字节。

必要保留项通过独立证据核对：

- 原生 ACL 探针在同一 Device 创建两个 Context，在 Context A 加载注册后，按 A→B→A 使用同一个 AI CPU 函数句柄，输出分别为 321、322、321，全部正确；卸载在加载 Context 执行。因此 Context 不再作为函数缓存键。
- 零参数真实设备用例首先使用零字节缓冲，得到 ACL `107000`，诊断明确指出 `argsSize` 不可为零；保留八字节占位区后同一用例通过。该边界与现有 Ascend 的零参数布局不能完全统一。
- CANN 的 `aclrtBinaryUnLoad` 契约要求在加载 Context 卸载并确保相关任务已经执行完毕。可调用对象引用不能覆盖提前删除后仍在途的任务，自动 Workspace 也不能在 Host 清理时提前释放，因此继续保留异步保活，正常调用不增加 Host 同步。参考 [CANN Runtime Kernel 加载与执行](https://github.com/hicann/runtime/blob/master/docs/zh/api_ref/14_Kernel_loading_and_execution.md#aclrtBinaryUnLoad)。

新增/扩充回归覆盖：

- 原混合标量内核调整参数次序，使相邻 32 位值、bool 和后续 64 位值同时检查紧凑布局与填充。
- 24 次排队调用保存全部输出，在同步后逐项核对，检查 Host 参数缓冲复用不会污染早先提交。
- 零参数设备入口完成实际下发与同步。
- 旧 `raw_args_v1` 即使参数区大小相同仍拒绝；ABI 身份变化影响外层缓存键。
- 独立 fake-CANN 子进程同时调用现有 AI Core 和 AI CPU 模块，比较独立构造的参数字节；AI Core 使用现有支持的 uint8 值与 AI CPU bool 的零/一字节对照，并额外核对 int8/uint16/float64/int64 布局。没有扩展 AI Core 的 bool 支持。
- fake-CANN 模拟两个 Device 和同一 Device 的多个 Context：AI CPU 仅加载两次；事件在各自 Context 查询/销毁，二进制在原加载 Context 卸载；任务未完成时删除可调用对象/Module 不会提前卸载，完成后事件及二进制全部回收。

原生库构建通过。AI CPU 全量与新增运行时回归结果 **134 passed、1 skipped**，耗时 **106.78 秒**；另 14 项相关 Ascend stub、二进制缓存、源码后缀及后端注册测试通过。去重后的选定回归合计 **148 passed、1 skipped**。跳过项仍为单 NPU 环境中的双卡用例；fake-CANN 的双设备覆盖不替代真实双 NPU 资格验证。

Ruff、clang-format 和 `git diff --check` 通过。日志位于 `/tmp/tilelang-aicpu-runtime-unify/`，包括 `context_probe.cc` / `context_probe.log`、`build4.log`、`all3.log`、`related.log` 和 `example.log`。早期零参数失败记录保留于 `aicpu.log`。资格范围仍为本文所列设备和实际 SDK。

## 设备产物格式统一为 aibin 验收

2026-12-09：AI CPU 的编译模块、内层二进制缓存、序列化和加载格式标识统一为 `aibin`。内部编译输出与缓存文件命名为 `kernel.aibin`；实际文件仍是 `-shared` 链接的 AArch64 `ET_DYN` 设备 ELF。模块类型仍为 `ascend_aicpu`，通过 `cpuKernelMode=2` 和 `aclrtRegisterCpuFunc` 使用 AI CPU 路径。

`acl_host_args` 独立 ABI 校验保留，参数规划与设备 ABI 头文件未改动。序列化仍为标准三字段 `[fmt][FunctionInfo][device bytes]`；格式长度检查从常量自动推导。旧 `so` 格式即使包含合法设备 ELF 和 `acl_host_args` 也拒绝加载，要求重新编译导出。格式身份参与工具链指纹及内、外层缓存键，新代码绕过旧缓存条目，不修改既有缓存目录。

外层 `kernel.export_library("metadata.so")` 继续导出标准 Host AOT 动态库，其文件后缀与内嵌设备模块的 `aibin` 标识分开处理。

本轮回归覆盖：

- `aibin` 正常加载，旧 `so` 及同长度非法 `aibix` 拒绝。
- 格式合法时，ABI 为 `aibin`、旧 `raw_args_v1`、空标识或参数区大小不匹配仍拒绝，证明格式与 ABI 独立。
- `so → aibin` 格式身份变化使外层 JIT 键变化。
- 模拟编译回调实际发布 `kernel.aibin` 缓存文件，第二次请求跳过编译和链接。
- 同为 `aibin` 的 AI Core/AI CPU 模块仍选择各自加载路径。
- 真实设备计算、Stream 协作、提前释放模块、AOT 重定位及禁止编译器的独立进程加载。

原生构建通过。AI CPU 全量及双后端运行时回归 **137 passed、1 skipped**，耗时 **92.36 秒**；14 项相关 Ascend stub、二进制缓存、源码后缀及后端注册测试通过，去重合计 **151 passed、1 skipped**。跳过项为当前单 NPU 环境中的双卡用例。

Ruff、clang-format 与 `git diff --check` 通过。`ascend_module.cc` 与本轮修改前逐字节一致且 Git diff 为空；`aicpu_abi.h` 也与本轮修改前一致。日志位于 `/tmp/tilelang-aicpu-aibin-format/`：`build.log`、`tests.log`、`related.log`、`example.log`。资格范围仍限于本文记录的实际设备和 SDK。

## 四项缓存、序列化与加载检视意见修复

2026-12-09：按“先 P2、后 P3”的顺序完成四项修改。`ascend_module.cc` 与本轮修改前逐字节一致；现有 Ascend/PTO 缓存类的 AST 也保持一致。

### P2：启动元数据与 ELF 校验

先增加负向回归，再运行修改前的实现：**10 failed、4 passed**，分别复现非空额外参数标签、未知/不支持或重复启动标签，以及两处 ELF 校验差异。

加载器现在在构造/反序列化期间要求 `arg_extra_tags` 为空，`launch_param_tags` 只能是不重复的 `blockIdx.x/y/z`。调用时严格核对普通参数加启动标签的总数量，并要求每个启动参数为整数 `1`；错误在 ACL 调用之前报告。覆盖空启动元数据、合法网格标签、不支持模式、重复标签、缺少/多余启动参数和非单位网格值。

Python 编译校验与 C++ 加载校验都要求节名称在字符串表边界内以空字符结束，ABI 节为 `SHT_PROGBITS`、长度为 24 字节。相同畸形输入分别通过两个入口检查，避免编译端接受后发布不可变缓存、运行时再拒绝。P2 修复并重建后，模块回归 **49 passed**。

### P3：缓存职责与二进制检查接口

`AicpuBinaryCache` 移至 `tilelang/cache/ascend_binary_cache.py`，与 Ascend/PTO 并列。新增 `make_key()` 组织版本、源码、Target kind/架构、格式、参数区大小、选项和工具链字段。工具链不再直接调用 `_finalize_key()`；`MODULE_FORMAT` 从缓存类读取，缓存根目录、协议标识及底层不可变发布机制保持不变。覆盖编译缓存命中，以及源码、参数区大小、格式、选项、工具链变化引起的键变化。

原生 `InspectSource("aibin")` 增加与 Ascend 一致的设备内容返回分支；空格式和 `aicpu` 继续查询源码，反序列化后可从二进制分支取得完整设备数据。新增检查用例在修复前失败，返回空字节串；修复后逐字节匹配原始 ELF。

接口边界：现有 Python `inspect_source` 会将原生 String 解码为 UTF-8，AArch64 ELF 的机器类型字段包含非 UTF-8 字节，现有 Ascend 也有相同限制。本轮仅对齐原生接口，不修改公共 Python 接口或 `ascend_module.cc`。回归使用测试专用原生 String→Bytes 桥接，无损验证两个后端的内容，没有新增生产环境设备导出接口。

### 验证结果

- 原生库构建通过。
- AI CPU 全量与双后端运行时回归：**160 passed、1 skipped**，耗时 **103.87 秒**。
- 相关 Ascend stub、二进制缓存、源码后缀及后端注册：**14 passed**。
- 去重后选定回归合计：**174 passed、1 skipped**。跳过项为单 NPU 环境中的双卡用例。
- Ruff、clang-format、`git diff --check` 通过。
- 真实设备覆盖正常编译、Stream 协同、提前销毁模块、自动 Workspace、AOT 重定位及禁止编译器的独立进程加载。

日志位于 `/tmp/tilelang-aicpu-review4/`：`p2_before.log`、`p2_build.log`、`p2_after.log`、`p3_inspect_before.log`、`final_build.log`、`all.log`、`related.log`、`example.log`。设计和使用指南已同步启动约定、两端 ELF 校验、缓存层职责和原生二进制检查的接口边界。

## 合入 tilelang-jcy-aicpu 验收

2026-12-10：将开发目录 `/home/j00885987/tilelang` 中的 AI CPU 修改合入 `/home/j00885987/tilelang-jcy-aicpu`，保留目标分支已有更新。合入完成时未创建提交，未暂存文件。

- 原开发基线为 `4ed9b9ed`；目标为 `aicpu` 分支、`47eb8a9ca448c7ac9743e3c4af5e927357b5e6b7`，TVM 子模块为 `de131ae4dc0186e9046ff3619289212ee1556937`。
- 目标分支已提供 `BackendModule.toolchain_stamp`，AI CPU 后端接入其 `(execution_backend, pass_configs)` 接口并返回字符串映射，替代原开发目录新增的 `cache_fingerprint` 接口。相关缓存回归同步适配目标分支的 `toolchain` 参数。
- `tilelang/backend/module.py`、`tilelang/cache/kernel_cache.py` 保持目标分支原样；Ascend/PTO 缓存类的 AST 保持不变。AI CPU 缓存类与目标分支已有实现合并。
- `src/ascend/runtime/ascend_module.cc` 的 SHA-256 与合入前一致。源目录已有修改保持不变。
- 最终文件清单为 37 项修改/新增，无额外文件、无冲突标记；目标 HEAD 和分支未变，暂存区为空。

### 验证结果

目标目录独立配置并完成全量原生构建，使用 `USE_ASCEND=ON`、`TILELANG_USE_ASCEND_STUBS=ON`、`USE_CUDA=OFF` 和 `USE_LLVM=OFF`。本轮未复用开发目录的原生库。

- AI CPU 全量与参数打包运行时回归：**160 passed、1 skipped**，耗时 **122.20 秒**。
- 相关 Ascend stub、二进制缓存、源码后缀、后端注册及既有工具链接口回归：**17 passed**，耗时 **2.31 秒**。
- 合计 **177 passed、1 skipped**；跳过项为单 NPU 环境中的双卡用例。
- `examples/ascend/aicpu/sequence_metadata.py` 通过，AI CPU Metadata 与 AI Core 消费结果均正确。
- 16 个 Python 文件的 Ruff 检查/格式检查、14 个 C++/头文件的 clang-format 检查及 `git diff --check` 通过。

环境原有 Python 可编辑安装指向开发目录，因此验证通过 `/tmp/tilelang-aicpu-target-python/sitecustomize.py` 在测试进程中隔离该重定向，未更改全局安装。导入断言及 `/proc/self/maps` 确认 Python 包、`libtilelang.so`、`libtvm_compiler.so` 和 `libtvm_runtime.so` 均来自目标目录；该隔离也由测试子进程继承。

构建日志为 `/tmp/tilelang-aicpu-target-configure.log` 和 `/tmp/tilelang-aicpu-target-build.log`；验证日志位于 `/tmp/tilelang-aicpu-target-validation/`，包括 `import.log`、`aicpu.log`、`related.log`、`example.log`、格式检查日志和 `final-audit.json`。合并前文件备份与清单位于 `/tmp/tilelang-aicpu-integration-sphrfkod/`。资格范围仍限于本文已有记录中的实际设备和 SDK。
