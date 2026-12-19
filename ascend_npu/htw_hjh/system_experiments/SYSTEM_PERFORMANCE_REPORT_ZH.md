# F210 当前系统总耗时、关键路径与优化总报告

更新：2026-11-17。工程：`/home/HwHiAiUser/work/htw_hjh/asr/asr_system`。

## 1. 先看结论

**当前最明确的两条耗时主线是：Command DAE 的剩余窗口，以及 Nano 与 Presence 共享 NPU 时的竞争。**

caibinghao 的四项 Nano 优化已经迁入并完成板端对照：Encoder预排布、QKV/Gate-Up合并、联合RoPE、分组Attention。同一3.50秒B、每条件5次，Nano独立 **3.003→2.677秒，降时10.87%**；与Presence并发时 **5.015→4.801秒，降时4.28%**。

本轮已补测最新 Nano Full 的完整实时 PCM，并接入短 Temporal Bucket、2秒首窗/短句完整DAE、阶段调度和B完整后的预取冻结。统一新配置如下；基线每长度1次，新配置每长度2次，均由真实CTC与VAD自动endpoint，700ms等待不变。这是控制样例，不是生产延迟分布。

| Target 长度 | 本轮 Nano Full 基线 | 新配置两次均值 | 降时 |
| --- | --- | --- | --- |
| 1.54s | 7.220s | 5.210s | 27.8% |
| 3.28s | 7.529s | 7.188s | 4.5% |
| 6.76s | 13.423s | 11.479s | 14.5% |

**最新完整证据：[系统提升实测报告](SYSTEM_UPGRADE_REPORT_ZH.md)**；可运行 `./run_system_optimized.sh`，原 `./run_caibinghao_nano.sh` 保留回退。下文7.233/7.607/13.632等表为历史基线，新的分阶段数据、消融和未验证范围以新报告为准。

| 要回答的问题 | 当前可用结论 |
|---|---|
| 说完之后主要在等什么？ | 先等DAE剩余工作得到完整B，再等Presence/Nano中最后完成的一支；已测接受样本由Nano最后完成 |
| Enrollment是不是结束后还要重算？ | Session内提前算并缓存；中长样例已隐藏，短样例reference可晚于Endpoint，但仍早于B Final |
| Nano迁移有实际收益吗？ | 有，板端5次对照验证；独立约10.9%，并发约4.3% |
| 是否已经3倍加速？ | 没有；caibinghao的3倍是基础Nano、beam1等另一组基线，不适用于当前F210/beam4整体系统 |
| 下一步先优化什么？ | DAE短尾/桶与重复窗口成本，其次减少Nano/Presence资源竞争，再改善有效前缀缓存 |

## 2. 当前结构与真实依赖

输入为16kHz、mono、PCM16，20ms一帧。音频接收、VAD、后台模型任务分开推进。**20ms是收音/VAD粒度，不是每20ms重新执行一次双向DAE。**

```mermaid
flowchart TD
    PCM[PCM接收 / Ring Buffer / VAD] --> W[Wake分段Ready]
    W --> CTC[Nano CTC唤醒确认]
    W --> E[原始Enrollment归一化 E_norm]
    E --> KCE[KCE / cue]
    CTC --> V[Wake Verified]
    KCE --> A[Enrollment DAE → A_wake]
    V --> A
    A --> RC[CAM Reference]
    A --> RR[ReDim Reference]
    A --> RP[Persona Reference]
    PCM --> T[Target前缀持续输入]
    PCM --> END[自动Command Endpoint]
    E --> D[Command DAE窗口]
    KCE --> D
    V --> D
    T --> D
    D --> PREFIX[稳定B前缀 → CAM/ReDim预计算]
    D --> TAIL[剩余尾窗 / 拼接]
    END --> TAIL
    E --> TAIL
    KCE --> TAIL
    TAIL --> B[完整 B Final]
    B --> P[完整Presence]
    T --> P
    RC --> P
    RR --> P
    RP --> P
    PREFIX --> P
    B --> N[Nano ASR推测执行]
    P --> G[Result Gate]
    N --> G
    G --> O[接受后文字 / 拒绝NULL]
```

关键依赖：

- **Command DAE需要E_norm＋cue＋Target，不需要等A的三个Reference。**
- CTC和KCE可推测并行，A只在有效唤醒后进入合法处理。
- Presence需要References、原始Target和完整B；Nano需要完整B，两者可同时Ready。
- Nano先完成时文字保留在Session内部；Presence拒绝则返回NULL，运行中的Nano在安全Token边界停止。
- 图中已满窗口可以为空；短于首窗的命令在结束后使用现有完整DAE回退。

当前热态配置：首窗1秒、后续窗3秒、overlap150ms、后续stride2.85秒，原384 LSTM OM；五特征Presence阈值0.59、F210 merged LoRA、beam4。新Nano优化入口是 `run_caibinghao_nano.sh`。

## 3. 全链路按Target长度的耗时

以下是已有真实PCM、真实CTC、energy VAD自动Endpoint记录，均在Nano新迁移之前。每长度一次，文本完整正确。

| Target源音频长度 | 分离后B长度 | 自动结束静音 | Endpoint→客户端结果 | 最后有效语音→结果 |
|---|---:|---:|---:|---:|
| **1.54秒** | 1.76秒 | 0.700秒 | **7.233秒** | **7.933秒** |
| **3.28秒** | 3.50秒 | 0.700秒 | **7.607秒** | **8.307秒** |
| **6.76秒** | 6.98秒 | 0.700秒 | **13.632秒** | **14.332秒** |

源Target、含前滚的VAD跨度、保留末尾100ms后的B长度不是同一口径。客户端收到JSON已测，屏幕UI绘制未测。

| Target长度 | Endpoint后DAE收尾等待 | Presence执行 | Nano执行 | DAE窗数 | 前缀缓存命中/未命中 |
|---|---:|---:|---:|---:|---:|
| 1.54秒 | **3.851秒** | 2.176秒 | 2.940秒 | 2 | 2 / 5 |
| 3.28秒 | **2.293秒** | 3.143秒 | 5.080秒 | 2 | 3 / 13 |
| 6.76秒 | **5.244秒** | 3.959秒 | 8.054秒 | 4 | 18 / 16 |

Presence与Nano重叠，后两列不能相加。DAE收尾包含在途窗口、尾窗、排队、同步和拼接，不能当作一次网络Forward。

长度关系呈现窗口效应：短句来不及隐藏首窗，中等句隐藏更多工作，长句可能刚好跨入一个额外尾窗。当前不能用固定延迟或三点线性拟合预测所有命令。

## 4. 一条完整Trace：7.844秒的关键路径

下面使用另一条同等中等长度热态请求，具有完整任务Trace。它与上表3.28秒重放的7.607秒是不同请求，不能把两次各段拼成一条记录。

### 4.1 可以相加的总分解

| 区段 | 耗时 | 对总延迟的作用 |
|---|---:|---|
| Endpoint后DAE收尾/拼接等待 | **2.371秒** | 约30.2%，完整B之前的必要路径 |
| 收尾后的推理阶段 | **5.470秒** | 约69.7%，包含并发分支、排队与发布边界 |
| 客户端/服务计时边界差 | 约0.003秒 | 未独立拆成IPC/UI耗时 |
| **合计** | **7.844秒** | Endpoint→客户端 |

B Ready后：

| 分支 | 排队 | 执行wall | B Ready→完成约 |
|---|---:|---:|---:|
| Presence | 0.090秒 | **3.492秒** | 3.583秒 |
| Nano | 0.290秒 | **5.151秒** | 5.442秒 |

```text
Endpoint T=0
   │
   └─ DAE收尾 2.371s
          └─ B发布/调用边界约0.026s
                 │
                 ├─ Presence：排队0.090 + 执行3.492
                 │              └─ T≈5.98s 接受
                 │
                 └─ Nano：排队0.290 + 执行5.151
                                └─ T≈7.84s 文字完成
                                             ↓
                                        Gate → 客户端
```

即：

```text
T(endpoint→result)
≈ T(DAE剩余工作)
  + T(B发布)
  + max(T(Presence排队+执行), T(Nano排队+执行))
  + T(门控与返回边界)
```

**本条接受样本关键路径是：尾部DAE → 完整B → Nano → Gate。** Presence/Nano的Host-wall重叠约3.293秒，Presence早约1.86秒结束。负样本则由Presence拒识决定返回，不等待Nano完成。

[这条请求的Gantt时间线](output/early_first_window/timeline.svg)。图中的Nano是迁移前的5.151秒，不代表当前新算子的独立耗时。

## 5. Enrollment：每部分花了多久，有多少被录音隐藏

以下仍对应上述7.844秒Trace：

| 组件 | 任务wall | 约在输入音频时间轴完成 |
|---|---:|---:|
| Enrollment加载/归一化 | 0.003秒 | 1.54秒 |
| Nano CTC | **0.649秒** | 2.17秒 |
| KCE / cue | **0.573秒** | 2.12秒 |
| Enrollment DAE → A | **2.053秒** | 4.22秒 |
| CAM Reference | 0.373秒 | 4.60秒 |
| ReDim Reference | 0.825秒 | 5.42秒 |
| Persona Reference | 0.207秒 | 5.63秒 |

CTC与KCE并行，不能将上表顺序求和。Target从2.82秒开始，最后有效语音6.22秒、Endpoint6.92秒。全部Enrollment在Endpoint前约 **1.29秒**完成，因此本条结束后没有继续等它。

三个长度点的情况：

| Target源长度 | A Ready相对Endpoint | 全部Reference Ready相对Endpoint |
|---|---:|---:|
| 1.54秒 | 提前0.939秒 | **晚0.593秒** |
| 3.28秒 | 提前2.674秒 | 提前1.360秒 |
| 6.76秒 | 提前6.198秒 | 提前4.883秒 |

短样例References虽在Endpoint后完成，仍早于其完整B，不构成额外尾部等待。**“Enrollment都已隐藏”只适用于对应时序，不能推广到任意短命令。**

## 6. Command DAE：当前最值得继续处理的尾部

### 6.1 短句：两个窗口的固定成本

1.54秒Target对应1.76秒B：

| 窗口 | 输入长度 | 窗口任务wall |
|---|---:|---:|
| 首窗 | 1.00秒 | 3.041秒 |
| 尾窗，含150ms overlap | 0.91秒 | 2.145秒 |

首窗直到Endpoint后1.683秒才稳定，尾窗随后处理，合计收尾3.851秒。下一项有价值的比较是短句Full DAE与当前两次Streaming DAE的整体成本，而非继续缩小启动阈值。

### 6.2 中等句：首窗提前，但输出仍晚

7.844秒Trace的两个窗口：1秒首窗wall2.999秒，2.65秒尾窗wall2.340秒。首窗在音频3.82秒Ready，此时A的DAE尚未完成，至少有约0.40秒模型不可用等待；它最后只比Endpoint提前约0.10秒产生稳定B。

这0.40秒不能靠修改任务优先级直接抹掉：A已经运行，正在执行的ACL/NPU工作不能被安全地强行抢占。若延后A，需要同时验证References仍能在Presence需要前完成。

### 6.3 长句：小尾段触发一次昂贵完整任务

6.76秒Target对应6.98秒B：

| 窗口 | 输入长度 | 任务wall | 相对Endpoint的作用 |
|---|---:|---:|---|
| 1 | 1.00秒 | 2.880秒 | 录音期间完成 |
| 2 | 3.00秒 | 2.389秒 | 录音期间完成 |
| 3 | 3.00秒 | 2.773秒 | Endpoint后约1.895秒才完成 |
| 4 | **0.43秒** | **3.316秒** | 先排在第三窗之后，再完整处理 |

末窗只新增 **0.28秒**未覆盖采样，却经历：

```text
约1.903s 流式worker积压
  → 约0.163s 统一调度等待
  → 约3.152s 任务函数内执行/准备/同步
  → 拼接与发布
```

最终DAE收尾 **5.244秒**，B Final在Endpoint后约5.273秒发布。最明确的优化点是减少这个短尾的完整模型成本和等待，不能跳过0.28秒新音频。

### 6.4 Bucket、ACL与频谱部分

目前使用384桶；128/192/256小桶资产可作为候选，但尚未在当前完整链路通过等价验收。liuzhengxiang旧实验中1秒输入/128桶约1.524秒，不能与当前含锁等待的2.999秒直接相减。

已有中等热请求三次DAE的36次LSTM OM累计：

| ACL边界 | 跨该请求累计 |
|---|---:|
| PyTorch queue同步等待 | 0.549秒 |
| ACL execute＋stream同步 | 5.675秒 |
| Descriptor准备＋清理 | 约0.010秒 |

这些分布在录音前后，并已包含于DAE任务wall，不能再次加到7.844秒上。每次OM前的全设备同步可能等待其他模型，这是竞争边界；必要同步不能直接删除。

STFT、Bottleneck、Separator、Mask、ISTFT、模型锁与实际桶选择已加可开关细分观测，但尚未执行新的真实DAE分项请求。因此本报告给分窗真实wall，不编造其内部纯计算数字。

## 7. Presence：本身成本与共享资源成本

7.844秒Trace中，Presence内部串行，整个Presence与Nano并行：

| 子组件 | wall |
|---|---:|
| Persona | **0.284秒** |
| CAM多尺度窗口 | **1.532秒** |
| ReDim 2秒窗口 | **1.675秒** |
| 调用/融合边界 | 约0.002秒 |
| **总计** | **3.492秒** |

CAM/ReDim是主要成本，Calibrator和Persona不是首要目标。该中等请求缓存3 hits/13 misses，ReDim前缀没有提前完成；长请求18/16，录音更长时确实能隐藏更多特征工作。

缓存审查已确认：运行中的prefetch无法cancel时，最终Presence可能再次编码同一窗口。已有逐窗生命周期与miss分类观测；不能仅凭旧miss总数断定实际重复了多少次。

现有B Final冻结候选默认关闭。若目标是减少Tail DAE竞争，B Final才冻结已经较晚，需要评估endpoint/tail-ready边界停止新prefetch，同时保留完成缓存与完整采样。

最新同B Nano迁移对照中，Presence并发wall均值由 **3.233→2.951秒**。Presence模型未改，这是同一试验里资源竞争变化的观测，不是新增独立Presence算子加速。

## 8. Nano：内部归因与当前迁移结果

### 8.1 迁移前的细分Profile

同一3.50秒B，Nano独立带Host观测的三个重复均值：

| 阶段 | Host wall | 是否嵌套 |
|---|---:|---|
| Audio Prepare | 0.041秒 | inference_prepare子项 |
| Encoder forward | 0.230秒 | inference_prepare子项 |
| Adaptor forward | 0.321秒 | 包含前级异步等待 |
| **inference_prepare合计** | **0.597秒** | 父阶段 |
| Qwen Prefill | **0.188秒** | generate子项 |
| 后续10次Qwen Forward | **1.620秒** | generate子项 |
| Beam D2H copy＋wait | 0.433秒 | 嵌套于Beam helper，含设备等待 |
| Beam H2D dispatch | 0.012秒 | 嵌套于Beam helper |
| **generate合计** | **2.448秒** | 父阶段 |
| Finalize | 约0.00045秒 | 非瓶颈 |

独立设备事件诊断：Encoder0.545秒、Adaptor0.0146秒、Prefill0.189秒、后续10次Qwen Forward合计2.119秒。**因此不能把Adaptor的Host约0.3秒当成独立设备计算瓶颈。**

这些是迁移前Profile，不能当作迁移后各子阶段的耗时。Stream Event也不是纯Kernel总时间。当前没有迁移后新的分阶段设备Profile。

### 8.2 迁移后的最新同B五次对照

| Nano模式 | 独立Mean | 独立P50 | 并发Mean | 并发P50 |
|---|---:|---:|---:|---:|
| Base：原路径 | **3.003秒** | 2.996秒 | **5.015秒** | 4.978秒 |
| Combined：Encoder预排布＋投影合并 | **2.832秒** | 2.839秒 | **4.846秒** | 4.759秒 |
| Full：再加联合RoPE＋分组Attention | **2.677秒** | 2.675秒 | **4.801秒** | 4.780秒 |

Full独立降时10.87%，并发降时4.28%。Full与Combined的并发差距较小，P50排序不同，不宣称每次Full都更快。

**优化后Nano并发4.801秒仍明显长于独立2.677秒，增加约2.124秒。** 此差值说明竞争仍重要，但不能将它全部当作可直接消除的“同步浪费”，因为Presence本身也需要执行。

新版Prompt、首步Logits、三个长度Raw Tokens和唤醒CTC均与原路径一致，最终基线恢复通过。正常计时关闭Profiler；只在benchmark中固定/恢复CPU RNG以控制默认Fbank dither，生产声学配置未改。

新对照使用已完成的固定speaker缓存，没有模拟真实Endpoint后所有prefetch积压与Session调度排队。因此其4.801秒不能直接替代第4节完整Trace的“B Ready→客户端”。

## 9. 接下来怎么优化：按预期影响和证据排序

| 优先级 | 当前问题/证据 | 最小有价值的下一步 | 主要验收指标 |
|---|---|---|---|
| **P0：补齐最新总耗时** | 新Nano已快，但新完整Endpoint延迟未知 | 下次只选一条中等PCM，在新入口上跑完整CTC/VAD/Endpoint，保留原输入与Trace | 新Endpoint→结果、DAE剩余、排队、B Ready→Gate |
| **P1：DAE短尾与桶** | 长例0.28秒新增采样触发0.43秒窗，处理3.316秒 | 先用现有DAE观测拆一次长例，再验证最小覆盖小桶与保留采样的尾窗合并方案 | Endpoint→B Final、波形长度/对齐、Presence决策和文字 |
| **P1：短句完整/分窗选择** | 1.54秒句子的DAE收尾3.851秒 | 小规模比较Full与现有两窗；按实际处理成本决策，而非只按秒数 | 最后语音/Endpoint→B Final、识别一致性 |
| **P2：Nano/Presence资源竞争** | 新Nano独立2.677、并发4.801秒 | 在新Nano上比较Presence-first/eager/resource-aware的真正返回时刻，并带负例 | 接受文本延迟、拒识延迟、Nano浪费工作 |
| **P2：有效前缀与重复编码** | 中例3/16命中，ReDim未提前完成；running fallback可能重复 | 用window ID/offset统计真实重复；评估tail-ready后冻结排队prefetch、B Final批量补算 | 有效命中、重复任务数、尾窗与Nano排队 |
| **P3：设备执行边界** | LSTM全设备同步，Nano多小算子，Host指标含等待 | 对关键一条诊断请求导出Kernel/ACL时间线，定位重复等待再改 | Kernel区间、提交空隙、同步等待；不用wall减CPU推断 |
| **P3：首次请求** | 旧首用12.793秒、热态7.844秒 | 核对实际形状warmup与首用阶段差，保留加载/热身独立计时 | 首用与热态差，不能混入业务均值 |
| **P4：Endpoint** | 固定700ms可见等待 | 等主计算优化后，再单独做较短静音阈值的截断/质量对照 | 最后语音→结果、尾音/句中停顿、CER |

第一项是补齐测量，不是声称现有系统没有运行；本次整理报告未执行任何新推理。后续每轮应只围绕一个明确瓶颈测少量样例。

暂不优先：已隐藏的Enrollment、约10ms的Descriptor、近乎零的文本Finalize，以及未经310B接口验证的整套Runtime迁移。

## 10. 已知不值得重复投入的方向

| 方向 | 现有结论 |
|---|---|
| 单纯增加NPU Stream | 旧同B对照没有改善；不能用线程重叠代替设备收益 |
| 无条件推测Nano | 早期annotated 3负例均值3.995→4.928秒；拒识可能变慢 |
| 640 OM直接默认 | 数值验收失败，局部快不能当整体收益 |
| 同时流式DAE和全量endpoint探测 | 已观察重复分离竞争，完整并行profile已关闭 |
| Presence只看前2秒 | 旧30负例出现新增误接受，不是质量等价优化 |
| 原始wake替代A | 旧对照负例接受增加，不能直接省略A |
| 跳过小尾段、默认beam1、降低精度 | 不符合当前采样完整性和质量配置要求 |

重复两遍文字的那条样例源音频本来就是两遍，采样级与事件审计通过，不需要字符串去重。

## 11. 自动结束、资源与当前运行状态

- 自动结束：当前按原始混合音频的语音活动判断，连续700ms静音触发Endpoint。目标A停、干扰Y继续说时，不能保证立即判定A结束；这需要目标说话人级活动检测，尚未验证。
- 旧实时PCM长度实验中，最大采集迟到约2.5ms、transport积压1帧，没有显示输入队列是主要延迟来源。
- 旧热态记录NPU allocated约2323MiB、reserved3222MiB；进程RSS高水位约10027MiB，含加载/前次请求，且是统一内存，不能相加。
- 新Nano A/B保留多套可逆候选同时驻留，其并发allocator峰值约4564MiB（4.46GiB），不代表单个优化组合正式部署峰值。
- 迁移前本例KV逻辑数据约17.94MiB；没有证据说明KV容量是第一瓶颈。
- 当前所有板端对照已结束；没有本工程常驻服务在跑。入口可用不等于已经后台运行。

使用新Nano的完整流式入口：

```bash
cd /home/HwHiAiUser/work/htw_hjh/asr/asr_system
./run_caibinghao_nano.sh
```

原路径明确回退：

```bash
./run_parallel.sh --no-nano-encoder-prepack --no-nano-pack-projections \
  --no-nano-joint-rope --no-nano-grouped-attention
```

## 12. 原始证据索引

- [分长度真实PCM结果](output/length_sweep/results.json) / [摘要](output/length_sweep/summary.json)
- [7.844秒完整请求](output/early_first_window/result_hot.json) / [任务Trace](output/early_first_window/result_hot.trace.json)
- [Nano迁移最终五次统计](runtime_study/benchmark/caibinghao_nano_verified/summary.json) / [原始结果](runtime_study/benchmark/caibinghao_nano_verified/results.json)
- [Nano迁移详细报告与代码入口](CAIBINGHAO_NANO_INTEGRATION_ZH.md)
- [迁移前Nano深度Profile](output/performance_review/nano_profile/nano_profile_report.md)
- [DAE代码与观测审查](DAE_PROFILE_NOTES_ZH.md)
- [Presence缓存与重复文本审计](PRESENCE_CACHE_AUDIT_ZH.md)
- [历史成功/失败尝试总表](CURRENT_BEST_AND_FAILURES_ZH.md)

未独立测到的阶段没有补估计值。新Nano迁移的质量对照覆盖三条受控长度，未声称完成多自然语音、混合说话人正负样本的生产p95/CER/FAR/FRR验收。
