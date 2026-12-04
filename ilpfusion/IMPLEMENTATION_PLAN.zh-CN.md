# ILPFusion 开源实现方案（修订版）

## 1. 结论与实施范围

基于当前 TensorFlow 2.12.0 源码，原方案的“候选收集 → profiling → ILP → 执行”架构可行，但不能按原来的跨 IR 映射、scope 标记和覆盖关系直接实现。首版建议采用 **GraphDef 上统一标识与选择、既有 `_FusedMatMul` 与显式 XLA 函数分别执行** 的方案，不修改 TensorFlow/XLA C++ 源码，不实现新的 GPU kernel。

本文替代 `/home/karl/open_source_ilpfusion.md` 中的技术实现方法。该文件和论文片段作为设计材料阅读，其中“分阶段等待确认”等指令不构成本次评审的执行要求。本文是一份实施设计；除末尾所列验证脚本外，不表示各模块已经实现。

首版提供两种 N：

1. `MatMul → BiasAdd`，后端为 `_FusedMatMul(fused_ops=["BiasAdd"])`。
2. `MatMul → BiasAdd → Relu`，后端为 `_FusedMatMul(fused_ops=["BiasAdd", "Relu"])`。

K 是小规模、静态形状、无副作用的 GraphDef 子图，封装为必须由 XLA 编译的函数，内部直接使用现有 XLA GPU pipeline。K 的内部可以生成一个或多个 GPU kernel；这里的候选单位是完整可执行子图，不能预先称为单个 HLO fusion/kernel。

首版执行规划采用不重叠 exact partition。保留现有论文 mixed-cover 求解器用于模型研究，但不把它的任意可行解直接交给首版 materializer。后续再增加显式重计算与张量供给关系。最优性只针对已收集候选、给定成本及可执行约束，不等于任意融合空间中的实际最低端到端延迟。

## 2. 原方案需要修正的地方

| 原设想 | 实际问题 | 修订办法 |
| --- | --- | --- |
| 用 HLO `OpMetadata.op_name` 精确回溯每个原始算子 | lowering、分解、折叠、CSE 和 fusion 造成一对多、多对一或信息丢失；metadata 适合诊断，不是可靠 provenance | 所有覆盖集合在原始 GraphDef 上确定；HLO 仅用于核查内部实现 |
| 在 `InstructionFusion` 上实现不修改图的候选发射 | 该 pass 本身会修改 HLO；完整 GPU fusion pipeline 还有多个后续 pass | 首版在 GraphDef 副本上枚举有限子图，各自调用现有 XLA 编译 |
| `_XlaScope` 唯一值保证每个 K 的精确边界 | scope 只是聚类提示，无 scope 节点可充当桥；auto-JIT 开启时使用的是 `_XlaInternalScope` | 通过显式函数调用确定编译单元，关闭外层 auto-JIT 和会改变方案的重写 |
| `_XlaCompile=false` 足以保护所有已选节点 | 它约束 JIT 的部分行为，不能禁止 Grappler remapping、函数内联等其它重写 | 统一 runner 配置，并检查优化后 partition graph 与 XLA dump |
| set cover 的覆盖集合足以指导删除原节点 | K 重叠需要真实复制、输出归属和消费者选择；还可能形成单元依赖环 | 首版 exact partition + 输入输出端口映射 + 商图无环检查 |
| 正成本会自动排除冗余覆盖 | 正成本只能抑制无收益的候选，无法排除两个各自有必要输出的 K 共享生产者 | 首版显式限制每个算子只能属于一个执行单元 |
| 支持 FP32 MatMul+BiasAdd+Sigmoid | 本地 GPU 实现对该路径要求 `DT_HALF` | 首版仅支持已核实的 BiasAdd 与 BiasAdd+Relu |
| 把所有运行时间写成 GPU kernel 时长总和 | kernel 总和、GPU 时间跨度和端到端延迟是不同指标，并发时更不等价 | 分别记录、分别报告，固定候选权重的计量口径 |
| 强制清 L2 即得到真实模型成本 | 孤立执行与 cache flush 会改变模型的缓存行为，清缓存不等于消除所有噪声 | 缓存策略作为实验配置，比较 hot/flush 的排名与完整图结果 |

## 3. 当前仓库状态与源码依据

已有 `ilpfusion/planner.py`、`interfaces.py`、toy JSON 和测试。planner 实现论文的覆盖与 pattern 互斥约束，允许 instruction 重叠；接口仍是协议定义，测试使用 mock 后端。现有文件格式为 `operators/candidates/covers/selected_ids`，不应另外引入原方案中不兼容的 `right_nodes/left_nodes/selected_left_ids` 而不版本化。

本次核对的本地源码：

- `tensorflow/core/public/version.h`：版本 2.12.0。
- `tensorflow/core/ops/math_ops.cc` 的 `_FusedMatMul` 注册：输入和属性定义。
- `tensorflow/core/kernels/matmul_op_fused.cc`：GPU Bias、Bias+Relu 的 cuBLASLt epilogue；Sigmoid/Tanh/GeluExact 的 FP16 限制。
- `tensorflow/compiler/jit/mark_for_compilation_pass.cc` 的 `GetXlaScope`：scope 的提示语义以及 auto-JIT 对 scope 选择的影响。
- `tensorflow/compiler/jit/compilability_check_util.cc` 的 `CanCreateXlaKernel` 与 `xla_kernel_creator.cc`：显式函数调用上的 `_XlaMustCompile` 执行路径。
- `tensorflow/compiler/xla/service/gpu/gpu_compiler.cc`：`GpuInstructionFusion`、`FusionMerger`、`GpuMultiOutputFusion`、horizontal fusion 等完整 pipeline。

这些是对当前 checkout 的判断。不能仅凭函数名或较新 OpenXLA 的文档假定 TF 2.12 行为。

## 4. 模型输入与算子集合

输入为 Frozen GraphDef、明确的 feed tensor 名和 shape/dtype、fetch tensor 名、代表性 NPZ 数据；所有 tensor 名必须保留输出端口，例如 `split:1`。先按 fetch 和保留的控制依赖裁剪不可达节点。

首版仅支持单 GPU、静态 shape、FP32、无变量状态的推理图。Placeholder、Const 是外部输入/常量供给节点，保留于图中，不作为需要独立计费的计算右节点。Identity、Reshape 等运行时开销很小或可能被消除的节点须有明确的保留/规范化规则；不能为方便覆盖把 kernel 时间随意设成一个正数。首版可把 R 限制在支持的计算节点，遇到其它计算节点则明确拒绝模型；不能静默漏掉其执行成本。

首版拒绝 resource/ref、状态更新、随机有状态算子、控制流以及候选跨越控制边。控制边没有完全支持前，只接受无控制边的计算图；不要简单删除 `^node`。拓展到通用模型时需单独实现这些语义。

记录原图 SHA256、feeds digest、shape specialization、TF/build/CUDA/cuDNN/驱动/GPU 信息。一个输入 shape 配置产生一个问题与方案；实际输入不满足配置时拒绝运行或重新规划。

## 5. 候选生成

### 5.1 M：原始执行单元

每个 `r_i` 对应唯一 `m_i`，保持原始算子属性、tensor 端口和常量绑定方式。候选 profiling 和最终运行使用相同的 Grappler/XLA 配置，避免把自动融合的成本当成 unfused M 成本。

### 5.2 N：两个可复用 pattern

匹配时检查：

- `MatMul`，不含 BatchMatMul/sparse/量化变体；输入为 rank 2、dtype 一致的 FP32 tensor。
- 首版限定 `transpose_a=false, transpose_b=false`；其余情况明确跳过，不推断扩展支持。
- Bias 为一维，长度与输出末维一致；BiasAdd 使用兼容的 NHWC/末维语义。
- 被消除的内部输出没有候选外消费者，也不是用户 fetch；末端输出可有多个外部消费者。
- 无控制依赖、跨设备边或状态副作用；保留原始 attrs 与 device 约束。
- 两算子和三算子候选都保留，即便互相重叠；是否采用由 ILP 决定。

替换节点属性至少包括 `T`、`transpose_a/b`、`num_args=1`、`fused_ops`；按 op 定义处理其它默认属性。使用已注册的 GraphDef op，不假设存在公开 `tf.raw_ops.FusedMatMul` Python API。

发现不保证后端可执行。必须在目标 GPU 上编译、运行并做数值验证，通过后才进入可选择候选池；失败候选记录错误并禁用。

### 5.3 K：有限 GraphDef 子图 + 现有 XLA

首版白名单可取 `BiasAdd/Add/AddV2/Sub/Mul/Relu/Sigmoid/Tanh`。从每个白名单算子作为输出 seed 反向沿数据边扩展，只吸收白名单生产者，MatMul 等重算昂贵的节点作为边界输入。

建议最大包含 8 个计算节点，保留扩展到 2、4、8 个节点时的快照及终止快照；跨越任一已知 pattern 的覆盖边界前也保留快照。每个 seed 最多保留固定数量候选（如 8 个），邻居按稳定的拓扑/名称顺序选择。白名单、节点上限、候选上限属于配置，不承诺穷举。

生成时不把 pattern 覆盖节点永久屏蔽：例如 N 为 `{MatMul,BiasAdd}`，仍需生成 `{BiasAdd,Sigmoid,Mul}` 这个冲突 K。为保留 pattern 后的剩余融合机会，可以再进行一次把所有 pattern 覆盖节点视为屏障的扩展，得到 `{Sigmoid,Mul}` 等候选。保留这两种视图即可演示冲突，无须实现原文中的完整 HLO 边界发射器。

每个候选记录全部 live-in、live-out：live-out 包括所有被外部使用或作为 fetch 的内部 tensor，而非仅“最后一个节点”。多输出通过函数返回 tuple 实现；不能为了追求一个 kernel 而丢弃中间用户输出。去重键包含节点集合、输入输出 ABI、shape、属性、常量绑定和后端配置。

从候选的 GraphDef 子图构造函数并独立编译，失败则禁用该 K。保存可复用 FunctionDef、编译配置和可选 HLO dump。内部 XLA fusion 的选择完全交给原有 pipeline；不从 HLO metadata 反推覆盖集合。

## 6. 显式 XLA 编译与 GraphDef 落地

推荐后端步骤：

1. 按确定的 live-in 顺序构造带静态 `TensorSpec` 的纯函数，可以使用 `tf.function(jit_compile=True)` 跟踪已抽取的子图。
2. 取得 ConcreteFunction 对应的 FunctionDef 及全部传递依赖的 FunctionDef；为其创建稳定且不冲突的名称。首版也可以只允许函数体由 primitive ops 构成。
3. 把 FunctionDef 放入最终 `GraphDef.library.function`，设置函数属性 `_XlaMustCompile=true`、`_noinline=true`。
4. 创建直接函数调用 NodeDef，`op` 为 FunctionDef 的 `signature.name`，调用节点也设 `_XlaMustCompile=true`。不依赖 `_XlaScope`，不笼统把任意 `PartitionedCall` 当作已经验证的同一路径。
5. 根据函数返回次序建立 `original_tensor → call_node:port` 映射，重接每个外部消费者和模型 fetch。必须先收集依赖和映射，再删除被替换节点。

最终 `.pb` 包含 FunctionDef 和显式编译意图，并不包含跨设备可移植的预编译 GPU binary；首次执行仍会编译。需要同时导出 manifest，记录 feeds、fetch 映射、shape 配置、运行配置、候选 ID、原图/成本/方案摘要。

执行配置是交付的一部分：

- 外层 global JIT 设 OFF，并清除环境中启用 auto-JIT 的配置；不要继承 `--tf_xla_auto_jit=2`。
- 关闭 Grappler remapping、自动混合精度和会破坏单元边界的函数内联；首版 runner 可直接关闭 meta optimizer，并设 `OptimizerOptions.L0`。
- 禁止 GPU 节点静默回落 CPU；编译失败属于候选失败，不允许将 fallback 时间登记为 XLA 成本。
- 实际运行需检查优化后 partition graph、函数调用和 XLA dump，确认显式边界未被破坏。函数内的 CSE、DCE、fusion 则是后端正常优化。

不能仅靠“pb 能被 import”判定完成。集成验收须保存 `.pb` 后在独立进程重新加载，按照 manifest 运行并验证；单进程内 FunctionDef 注册可能掩盖导出缺失。

## 7. ILP 与可执行性

### 7.1 首版：exact partition

设候选变量为 `v_c`，首版约束为：

\[
\min \sum_c t_c v_c,\qquad
\sum_{c:r_i\in covers(c)}v_c=1\quad\forall r_i\in R.
\]

因此 pattern 和 K 都不能重叠，每个计算有唯一所属执行单元。N/K 之间仍然存在真实冲突；这已足以研究 pattern 优先与全局选择的差异。

覆盖分区仍不自动保证可执行。抽取后的单元构成“商图”：原图每条跨单元数据边成为商图边。即使原图是 DAG，分区收缩也可能产生环。例如原图有 `a1→a2`、`b1→b2`、`a1→b2`、`b1→a2`，若把 `{a1,a2}` 和 `{b1,b2}` 分为两个单元，就产生单元间双向依赖。

所以还要：

1. 生成阶段剔除单独收缩就会成环的候选，优先支持连续链和简单闭合子图。
2. 每次求解后根据原始 tensor 边构造完整商图并拓扑排序。
3. 若环上候选集合为 S，加入 `sum(v_c for c in S) <= |S|-1`，重新求解，直到无环。这是工程上的可执行性约束；仅做一次验证然后失败可能丢失其它合法方案。
4. 全 M 分区应始终可执行，作为保底和调试基准。

### 7.2 后续：论文 mixed cover

保留现有模型，但只有实现以下机制后，才让 mixed-cover 解进入真实执行：

- 每个选中候选都是独立的子图实例，共享原算子时在不同实例内显式重算。
- 定义每个外部消费者输入、每个模型输出由哪个实例的哪个返回 tensor 供给。
- 供给关系必须来源于所选候选、类型/shape 正确、无依赖环；必要时增加 provider 变量和可执行性约束。
- 固定 candidate ABI 和成本定义，使输出归属变化不会暗中改变已测候选。

“覆盖了算子”只是必要条件。论文的覆盖方程本身不能证明完整执行图可构造；需要在论文或实现中说明额外的后端合法性条件。

### 7.3 复用现有 JSON 和 planner

当前 schema v1、`solve()` 和 `check_selection()` 仍表示 mixed cover，不修改其含义。实施首版后端时增加显式版本/模式，例如 schema v2 的 `coverage_mode="partition"`；solver、validator、materializer 三处都按同一模式处理，拒绝未知版本/模式。不能只在 solver 中加等式而让 validator 继续接受重叠。

继续使用 `operators/candidates/covers/artifact` 字段。未 profile 的 CandidateSpec 单独保存，不能直接塞给要求正且有限 `cost_us` 的现有 Problem。通过 profiling 后才生成加权 problem；在 v2 中加入图摘要、上下文摘要、live-in/out 与可执行后端标识，或通过受摘要校验的 artifact 引用这些信息。

方案记录 `status`、incumbent、objective bound、gap、求解限时和 predicted cost；未证明最优时不得写 optimal。materializer 必须确认问题摘要一致、selected IDs 无重复、候选可用、成本来自相同配置，并重新验证约束与商图。

## 8. Profiling 与数值检查

### 8.1 候选成本

抽取候选边界真实 tensor 样本。shape tracing 和代表值采集分开：一次 fetch 所有中间量会延长生命周期、增加显存并扰动融合；可按候选边界分批采样。 tracing 运行不用于性能计时。

每个候选都执行与落地相同的 artifact：M 是原始节点，N 是 `_FusedMatMul`，K 是同一 FunctionDef 和编译配置。常量是嵌入函数还是作为参数传入，必须在采样、profiling、materialization 中一致。shared Const 不可既算进多个独立成本又重复计为原始执行单元。

首次编译、autotune、预热不计入 steady-state 成本。权重采用目标设备 trace 中归属于该候选的 GPU 工作时间，明确多 kernel 的聚合规则；同时保存运行时间样本、kernel 数、wall time 与 trace 路径。若没有有效设备 trace，标记不可用，不用 Python wall time冒充 GPU 权重。多个小 K 的函数调用/调度开销可能影响最终结果，必须在完整图中单独评估，必要时校准模型。

cache policy 支持 `hot` 和 `flush_l2`。清缓存访问应在同一有序执行路径上完成并同步，独立标记且排除于候选计时区间；“数组大于 L2”不能保证所有缓存状态一致。记录实际 flush buffer 大小与策略，做重复测量，保存 median、离散程度和样本数。

缓存键包括图/候选实现摘要、节点属性、边界 ABI、shape/dtype、常量或相关输入值摘要、设备/软件/build 信息、精度与 TF32 设置、编译选项和 cache policy。不同后端或不同缓存策略不能共用成本。

### 8.2 数值等价

逐个比较全部模型输出的 shape、dtype、有限性和数值。默认 FP32 使用 `atol=1e-4, rtol=1e-4`，同时报告 max absolute / relative error；若论文要求严格 `max_abs < 1e-4`，将其作为额外验收条件。预期 NaN/Inf 的模型需要单独策略，不能让它们自动通过。

baseline 与优化图必须使用相同 TF32/精度设置。覆盖多个随机样本和代表数据，包括激活边界、大/小量级；单个 toy 图通过不代表任意模型等价。

### 8.3 端到端

分别报告 warm steady-state 的 wall latency、GPU 活动时间及 GPU 执行跨度；不要把 kernel 时间简单相加后命名为实际端到端延迟。候选成本之和是加性估计，最终必须比较预测与完整图实测、检查计划排名。首版可在预测方案实测变差时返回已验证 baseline，并如实记录退回原因。

## 9. 公平 baseline 与最小演示

主对比必须使用完全相同的 N/K 后端、候选池、shape/精度配置与运行方式：

- `unfused`：全 M。
- `pattern_first`：固定排序优先选择 N，再从剩余 K/M 中确定可执行分区；任何未覆盖节点由 M 补齐，验证商图。
- `ilp_partition`：相同候选上联合选择 N/K/M，差别只有选择算法。
- `stock_tf`、`stock_xla`：作为独立参考，记录各自实际配置。stock XLA 不等同于 `TF_XLA_FLAGS=--tf_xla_auto_jit=2`，后者也不保证所有节点都被编译。

不要把 stock Grappler+auto-JIT 与显式 K 函数的性能差全部归因于 ILP。

最小模型 `MatMul → BiasAdd → Sigmoid → Mul`：

- N1=`{MatMul,BiasAdd}`；
- K1=`{BiasAdd,Sigmoid,Mul}`，与 N1 冲突；
- K2=`{Sigmoid,Mul}`，可与 N1 共存；
- 为每个计算节点生成 M。

比较 `N1+K2`、`M_MatMul+K1`、全 M 以及其它合法分区。真实成本决定赢家，不预设 ILP 一定选择 K1 或一定加速。另用 `MatMul→BiasAdd→Relu` 验证三节点 N；多消费者和中间 fetch 用于测试非法 N 被拒绝、K 的多输出语义。

## 10. 建议目录与实施顺序

保留现有 planner 和 interfaces，新增模块以 Python protobuf 实现，无需先建立 C++/Bazel 工程：

```text
ilpfusion/
  planner.py                     # 已有 mixed-cover；后续扩展显式 partition 模式
  interfaces.py                  # 已有协议；后续增加版本化 ABI/context
  graph/                         # GraphDef 解析、边界、商图与映射
  candidates/                    # M、两个 N、有限 K 的枚举
  backends/                      # 原始节点、_FusedMatMul、XLA FunctionDef
  profiler/                      # 边界采样、设备测量、缓存
  materializer/                  # 完整图重写与 manifest
  benchmark/                     # 相同后端的 baseline、数值与完整图性能
  experiments/validate_mvp_backends.py # 本次新增的独立后端可行性检查
  tests/                         # 已有求解器测试；后续增加真实图集成检查
```

实施顺序：

1. **执行路径先行**：手工构造 toy 的 N1+K2 与 M+K1，导出 `.pb+manifest`，独立进程加载，验证边界与数值；先证明选出的方案确实能执行。
2. **图与候选**：支持端口、fetch、形状与 live-in/out；加入两种 N 和有限 K，明确拒绝不支持语义，候选生成不修改原图。
3. **可执行规划**：增加版本化 partition 模式、商图检测和环约束；先用 mock 成本跑通从候选到方案到导出的闭环。现有 mixed-cover 测试继续通过。
4. **真实成本**：接入设备 trace、编译/预热隔离、缓存上下文、可用性过滤。对同一 artifact 计时和落地。
5. **完整评估**：比较相同后端的 pattern-first 与 ILP，报告实际收益、预测误差、候选数量、编译/profiling/求解耗时与失败率。
6. **按证据扩展**：只有需要论文完整重计算语义或直接 HLO 候选时，再加入 provider 关系、provenance 和 C++ hooks；不作为 MVP 前置依赖。

## 11. 对论文表述的建议

开源版可以定位为“使用两个现有 pattern backend 与 XLA 子图编译复现 ILP-Graph 的候选选择架构”。明确开源 MVP 使用 partition 子问题、工业版本使用 mixed cover，并解释差异。当前开源路径没有实现跨 IR 候选枚举，不能声称通过两个不同 backend 就完整复现了跨 IR 候选发现。

论文中“exact weights”“globally minimum end-to-end cost”宜改为“hardware-measured candidate costs”“optimal under the enumerated candidates and additive cost model”。硬件测量仍有噪声，实际端到端成本还受调度与缓存影响。

解释 mixed cover 的合法供给与落地条件；若工业版本已实现，要写清楚，若没有，应作为模型适用前提。原文 Candidate Profiling 末尾重复一段，可删除。已有 1.09×/1.33× 和成本模型误差属于论文给出的工业实验结果，本次源码核查与小图验证没有独立复现，不能作为开源版已验证结果。

## 12. 本次验证与限制

本次检查日期：2026-12-04。宿主机已有 planner 测试运行 8 项：7 项通过，1 项因缺少可选 PySCIPOpt 跳过。未重新验证 SCIP 最优性后端。

新增 `experiments/validate_mvp_backends.py`，在现有 `tf212-build` 容器中用安装的 TensorFlow 2.12.0 与 GPU 执行。关闭外层 auto-JIT、meta optimizer 和软放置；FP32 下对小图比较原始算子、两种 `_FusedMatMul`、显式编译的 BiasAdd+Sigmoid+Mul FunctionDef。GraphDef 连同 FunctionDef 经 protobuf 序列化/反序列化后执行，最大绝对误差为：

- MatMul+BiasAdd pattern：0。
- MatMul+BiasAdd+Relu pattern：0。
- 显式 XLA epilogue：约 `7.45e-9`。

复现命令（从仓库根目录运行；容器须已有可用 GPU TensorFlow）：

```bash
docker exec -i -w /tmp tf212-build python3 - \
  < ilpfusion/experiments/validate_mvp_backends.py
python3 -m unittest discover -s ilpfusion/tests -v
```

这验证了三条后端路径的小规模运行可行性，没有实现通用图抽取、partition solver、独立进程文件交付、设备 profiling 或端到端性能评估。当前容器把 `/home/karl/tensorflow` 挂到 `/src`，与本工作目录 `/home/karl/ILPFusion` 不同；验证脚本通过 stdin 传入，使用容器内已安装 TF。没有重编译本 checkout，也不能据此声称容器二进制与本 checkout 完全一致。
