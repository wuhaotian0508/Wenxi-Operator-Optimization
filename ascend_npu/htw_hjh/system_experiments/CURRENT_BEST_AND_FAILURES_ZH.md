> **2026-11-17 本轮系统更新：** 完整PCM新配置三档两次均值5.210/7.188/11.479秒；详见 [最新系统实测](SYSTEM_UPGRADE_REPORT_ZH.md)。本文件其余历史数值保留，不作为新配置结果。

# F210 当前最好结果、失败尝试与团队进度总报告

> 全部组件耗时与关键路径已汇总到 [系统性能总报告](SYSTEM_PERFORMANCE_REPORT_ZH.md)，包含最新Nano迁移结果和下一步优化排序。

> **最新进展：caibinghao Nano迁移已完成板端验证。** 同B五次均值，原路径独立3.003s→完整优化2.677s（降时10.87%），与Presence并发5.015s→4.801s（4.28%）；三长度Prompt/首步Logits/Raw Tokens、CTC与基线恢复全部通过。新入口 `run_caibinghao_nano.sh`，详见 [Nano迁移报告](CAIBINGHAO_NANO_INTEGRATION_ZH.md)。以下保留此前阶段快照；其中“投影合并未上板”已由本次验证更新，其他Runtime迁移、DAE与Presence候选仍未因此完成验收。

日期：2026-11-17。此文是本轮讨论的统一入口，保留不同试验的口径；不把单条请求、独立模型、标注回放和完整实时 PCM 的数字混为同一性能指标。

## 1. 可直接交给 GPT 的摘要

目前完整实时链路采用真实 CTC + energy VAD、1 秒 DAE 首窗、后续 3 秒窗口、150ms overlap、Enrollment 预计算和 Presence/Nano eager speculative。Nano保持原F210 LoRA、beam=4、已有prepack/shared beam，Presence五特征融合阈值0.59。没有启用失败的640 OM或改变模型精度。

真实PCM分长度小样本：Target输入1.54/3.28/6.76秒，VAD endpoint到客户端结果分别为7.233/7.607/13.632秒；最后有效语音到结果分别为7.933/8.307/14.332秒。每长度一次，文本均正确。这三个长度通过完整短句重复构造，不是自然长句多说话人测试。

最新Nano深度Profile：对同一份实际Pipeline输出的3.5秒B，Nano单独正常模式三次均值2.935秒，带Host Profile均值3.048秒；与Presence并发后Nano均值5.277秒，较同等观测模式慢约73%。独立NPU Streams没有改善。串行与并发组合P50约5.255/5.319秒；串行第三次有抖动，n=3不能决定全局默认策略。

设备事件诊断区间：Encoder0.545秒、Adaptor0.0146秒、Prefill0.189秒、后续10次Qwen Forward合计2.119秒。Stream事件不等于纯Kernel时间。Adaptor较长Host时间主要承接Encoder异步等待，因此不优先优化Adaptor。

实际生成11个Token（10非EOS），Prompt31，其中8个声学placeholder。单独Host Profile的TTFT候选均值0.252秒、后续TPOT均值0.219秒；并发分别0.594秒和0.378秒。KV最终逻辑容量约17.94MiB；当前没有证据证明KV容量是主要瓶颈。

“打开客厅的空调”重复两遍不是本条识别缺陷：原始Target就有两遍；采样级重建完全一致，Raw/B均56000 samples，旧Session只有一个Result事件，Nano原始文本和reference一致。没有做字符串去重。

已并行分配三个子agent：Nano、DAE、Presence。当前已完成Profile、同步/尾窗定位和缓存审计，并实现两个默认关闭候选：Nano projection packing、B Final冻结未开始prefetch。候选已通过CPU测试，但尚未运行板端A/B，未计任何收益。收到“先更新文档”后没有再启动NPU测试。

## 2. 当前最好结果：必须分测量范围看

### 2.1 新版完整实时 PCM，按长度列结果

“Endpoint”是VAD连续静音700ms后自动判定结束；不是人工按stop。结果为客户端收到JSON，未测UI绘制。

| Target源音频长度 | VAD分段跨度，含前滚 | Endpoint→客户端 | 最后有效语音→客户端 | 该条输出 |
|---|---:|---:|---:|---|
| **1.54秒** | 1.66秒 | **7.233秒** | **7.933秒** | 完整一句，正确 |
| **3.28秒** | 3.40秒 | **7.607秒** | **8.307秒** | 完整两句，正确 |
| **6.76秒** | 6.88秒 | **13.632秒** | **14.332秒** | 完整四句，正确 |

这不是全工程历史所有样本的绝对最低排名，只是新版相同配置、统一驱动下已核对的长度点。不能用短句的7.233秒替代所有长度的平均值。

| 同一批样例 | Endpoint后DAE收尾等待 | Presence执行，与Nano重叠 | Nano转写执行 |
|---|---:|---:|---:|
| 1.54秒 | **3.851秒** | 2.176秒 | 2.940秒 |
| 3.28秒 | **2.293秒** | 3.143秒 | 5.080秒 |
| 6.76秒 | **5.244秒** | 3.959秒 | 8.054秒 |

第一列DAE含在途窗口、尾窗、排队和拼接，不能称作一次纯forward。Presence与Nano不能相加。

证据：[长度报告](LENGTH_LATENCY_REPORT_ZH.md)、[结果JSON](output/length_sweep/results.json)、[曲线](output/length_sweep/latency_vs_length.png)。

### 2.2 同一中等长度样例，已有不同版本记录

| 路径记录 | Endpoint→结果 | Endpoint后DAE收尾 | 范围 |
|---|---:|---:|---|
| 3秒首窗，关闭重复全量探测 | 9.267秒 | 3.637秒 | 单条真实PCM |
| 1秒首窗，最早完整热态记录 | 7.844秒 | 2.371秒 | 单条真实PCM |
| 1秒首窗，后续长度实验重放 | 7.607秒 | 2.293秒 | 单条真实PCM |
| 新1秒首窗配置的首次请求 | **12.793秒** | 3.873秒 | 首用记录，保留，不计入热态均值 |

这些是实际已有记录，不是严格交错重复的统计A/B。单条改善方向可信，但不能推导“整体均值从11.86降到7.6秒”。首用比最早热态多4.949秒，尚未逐项归因，不能笼统说全部是编译。

证据：[原1秒首窗结果](output/early_first_window/result_hot.json)、[3秒首窗结果](output/parallel_final/result.json)。

### 2.3 Nano独立与并发：最新真实深度Profile

固定同一份B、同一权重、beam4；每主条件3次。组合时间从两个任务调度附近开始，**不含DAE和VAD**。

| 条件 | Nano Mean | Nano P50 | Presence+Nano组合 Mean | 组合 P50 |
|---|---:|---:|---:|---:|
| Nano单独，正常模式 | **2.935秒** | 2.931秒 | 不适用 | 不适用 |
| Nano单独，Host Profile | **3.048秒** | 3.057秒 | 不适用 | 不适用 |
| Presence先执行，再Nano | 3.489秒 | 3.135秒 | 5.698秒 | **5.255秒** |
| 默认Stream并发 | **5.277秒** | 5.312秒 | **5.281秒** | 5.319秒 |
| 独立NPU Streams并发 | 5.369秒 | 5.242秒 | 5.372秒 | 5.245秒 |

串行第三次Nano4.305秒造成Mean偏高，前两次3.028/3.135秒，原始异常没有删除。Mean与P50对策略的排序不同，说明现在不能宣布其中一个策略全面胜出。

**确定结论：Presence并发确实明显拖慢Nano本身；独立Stream没有证明收益。** 正样本是否该串行，还要连同总关键路径、负样本和资源占用一起决定。

证据：[完整Nano Profile报告](output/performance_review/nano_profile/nano_profile_report.md)、[分组统计](output/performance_review/nano_profile/nano_group_statistics.json)。

## 3. Nano 5.151秒内部，现已查清到什么程度

### 3.1 Host观测的三个重复均值

| 子阶段 | Nano单独 | 与Presence并发 | 解释 |
|---|---:|---:|---|
| 音频加载/Fbank/CPU构造 | 0.041秒 | 0.069秒 | inference_prepare的子项 |
| Encoder forward | 0.230秒 | 0.293秒 | Host异步区间 |
| Adaptor forward | 0.321秒 | 0.321秒 | 含前级等待，不等于设备计算 |
| inference_prepare合计 | **0.597秒** | **0.899秒** | 父阶段，不能再加其子项 |
| Qwen Prefill | **0.188秒** | **0.383秒** | 首步B=1，共享后扩Beam |
| 后续10次Qwen Forward合计 | **1.620秒** | **1.686秒** | 最大前向方向 |
| Beam D2H copy+wait | 0.433秒 | 0.816秒 | 嵌套项，多数在首次同步点 |
| Beam H2D dispatch | 0.012秒 | 0.711秒 | 并发时等待落点明显变化 |
| generate合计 | **2.448秒** | **4.373秒** | 包含Forward/Beam/循环，不能全部相加 |
| Finalize | 约0.00045秒 | 约0.00073秒 | 不是瓶颈 |

Profiler为每个span保存inclusive/exclusive wall、主线程CPU和process CPU，完整嵌套记账已核对。没有把所有generate残差都冒充Beam算法运算。

### 3.2 独立设备事件诊断

| 区段 | Stream Event elapsed |
|---|---:|
| Encoder | **0.545秒** |
| Adaptor | **0.0146秒** |
| Qwen Prefill | **0.189秒** |
| 10次Decode Forward | **2.119秒** |

没有逐Token全局同步。Event区间可能包含供给空隙与排队；纯Kernel总时间和精确物理并行区间仍未导出，相关字段留空，不伪造设备利用率。

**当前最优先候选是减少Qwen Decode小算子/矩阵调用，以及减少Presence/OM对Nano的资源竞争；不是先改beam1，也不是按Host表去优化Adaptor。**

## 4. 已尝试失败、变慢或不能采纳的方案

| 尝试 | 已观察证据 | 当前处置 |
|---|---|---|
| **独立NPU Streams** | 同B带Profile，Nano均值5.369秒，默认Stream并发5.277秒；组合也未改善 | 不提高默认并行度；不宣称物理并行收益 |
| **无条件eager speculative** | 早期匹配3正/3负的annotated实验：正样本8.617→8.380秒；负样本3.995→4.928秒，约慢23% | 保留可切换，不能作为所有场景的最优策略 |
| **流式DAE同时启动全量endpoint探测** | 冲突记录Endpoint后DAE收尾约6.955秒，最终Endpoint延迟12.301秒 | 完整并行profile已关闭这条重复分离分支 |
| **640 LSTM OM bucket** | 单项temporal550约0.640→0.258秒；但band误差0.00344超过门槛0.003；压力中出现非有限值 | 数值验证失败，拒绝默认部署；不计局部加速为总收益 |
| **fused RMSNorm完整F210组合** | 历史启动warmup：prepack/shared约46.9秒，叠加fused RMS约128.8秒 | 默认关闭；这是warmup退化记录，不是热态平均比较 |
| **旧PCM驱动未关联Session** | 消费旧事件得到负延迟等异常 | 全部无效数据隔离，修复request/session关联，不计收益 |
| **旧长样例保留外部长静音** | VAD第一句后就结束，造成虚假的长命令快速结果 | 判为无效长命令测试；重建连续音频并核对完整文字 |

640的非有限值也曾出现在部分原384压力测试，根因未定，不能全归咎于640；失败是“未通过完整验收”，不代表证明其所有输入都会失败。

证据：[优化历史第5/8/9节](OPTIMIZATION_REPORT.md)、[冲突请求](output/parallel_conflicted_run/result.json)、[640验证](output/optimization_20261117/buckets_validation.json)、[RMS完整组合记录](CAIBINGHAO_NANO_REVIEW.md)。

## 5. 有方向性收益，但尚未作为当前默认的项目

| 项目 | 已有证据 | 为什么还不能算当前最好已部署结果 |
|---|---|---|
| 历史FP16 LSTM | 历史20正样本多轮均值约12.073→11.123秒，约7.86%；最近一次20条文本一致 | 不是当前1秒首窗同协议实验；曾有跨进程文本变化，负样本覆盖不足，旧OM临时路径已失效 |
| 1秒首窗 | 中等样例端点收尾较3秒首窗减少 | 短句和长句仍有额外尾窗成本，不能认定所有长度最优 |
| Prefix speaker cache | 长样例18 hits / 16 misses，确有提前复用 | 某些running任务取消失败后可能又fallback编码，真实净收益需逐窗分析 |

FP16证据：[历史证据摘要](output/performance_review_20261117/evidence_summary.json)。Beam1、INT8、CTC cascade和未校准partial Presence均未替换默认质量路径。

## 6. 仍然明确存在的瓶颈与正确性边界

1. **Nano并发竞争**：同B比独立带Profile慢约2.228秒。多Stream未改善，下一步应优化实际调用和竞争边界。
2. **短命令首窗来不及完成**：1.54秒样例结束后还要等首窗，再做尾窗，DAE收尾3.851秒。Full与Streaming的短句成本需同条件比较，尚未证明Full一定更快。
3. **长命令昂贵短尾**：0.43秒尾窗只新增0.28秒音频，却先等第三窗约1.903秒，再处理约3.316秒；不能跳过这些采样。
4. **LSTM全设备同步**：每个OM执行前有全设备同步；并发speaker前缀可能通过此处干扰DAE。机制已确认，逐段毫秒归因待真实DAE Profile；没有删同步。
5. **Cache重复风险**：running prefetch无法cancel，最终Presence可能再次编码同窗口。新观测可区分未提交、排队、运行、取消、输入变化、失败和已完成，不能反推旧3/13的全部原因。
6. **Enrollment不是所有短句都能提前完成**：1.54秒样例references晚于endpoint约0.593秒；但早于B Final，没有额外卡住本条Presence。不能将中等样例“全部提前完成”推广到所有命令。
7. **自动endpoint仍基于混合音频静音**：目标人停、干扰人继续时可能不结束；没有验证目标说话人级endpoint。默认700ms未降低。
8. **安装版58→8声学placeholder行为**：真实库按配置把58帧估算成8个占位，Adaptor仍有全句Attention。已作为独立质量审查项记录，保持基线，不能简单裁前8帧提速。

## 7. 现在是否真的在调度子agent

是。本轮由一个总协调agent加三个子agent分工，共用代码，文件边界明确，所有NPU试验统一由总协调顺序执行。

| 角色 | 实际任务与产物 | 当前状态 |
|---|---|---|
| 总协调/root | 固定原始B与基线；编写真实路径Profiler和统一runner；19次板端Profile；组合统计/Trace/资源/报告；集成开关与把关 | P0 Profile完成；收到本次要求后先汇总文档，未启动候选NPU A/B |
| Nano agent | 调用链审查；Profiler异常/线程隔离修复；Shared Prefill单独计时；projection packing候选与数值/KV/回滚测试 | 候选6项CPU测试通过，默认关闭，未上板 |
| DAE agent | 尾窗积压与全设备同步定位；默认关闭的谱处理、锁、bucket、ACL逐窗观测及采样覆盖测试 | 3项CPU测试通过，真实DAE新观测尚未上板 |
| Presence agent | 逐窗miss分类/生命周期；采样级重复文本审计；B Final冻结排队prefetch候选 | 新增7项CPU测试通过，候选默认关闭，未上板 |

**子agent没有同时跑NPU，没有用多agent制造资源竞争污染计时。**

## 8. 已修改但尚未计入收益的候选代码

### 8.1 Nano projection packing

- `TSASR_NANO_PACK_PROJECTIONS=1`独立启用，默认关闭。
- Q/K/V合并为一次投影，gate/up合并为一次投影；不改变beam、权重数学语义或dtype。
- 全模型先验证merged LoRA、eager/full attention、形状与eval条件，构造完成后安装；失败回滚。
- 本模型28层，投影数量197→113，新增56个PackedLinear纳入format29预排布。
- CPU测试包括真实Qwen Prefill→四Beam扩KV→多步Decode与重排的logits/K/V对照、非法配置拒绝与回滚。
- **真实310B数值误差、raw token一致性、预排布效果、峰值内存与速度均未验证，不能称作已提速。**

### 8.2 B Final冻结prefetch

- `TSASR_PRESENCE_FREEZE_AT_B_FINAL=1`独立启用，默认关闭；runtime B Final入口已接`finalize()`。
- 原子停止新增任务，撤销未开始Future，保留已完成与正在运行结果；不等待或硬中断NPU。
- 继续保存完整PCM与overlap，不丢尾部。
- **B Final才冻结不能消除此前Tail DAE遭遇的竞争；running fallback重复风险仍可能存在。** 若要优化Tail，需在endpoint/tail-ready更早接入，尚未宣称完成。

### 8.3 新观测

- Nano：`TSASR_NANO_PROFILE_DIR`；设备事件独立开关，正常模式不逐Token全局同步。
- DAE：`TSASR_DAE_PROFILE_DIR`，包括worker backlog、scheduler wait、模型锁、谱处理、真实bucket和每次已有ACL边界。
- Presence：`TSASR_PRESENCE_CACHE_TRACE=1`或runtime trace逐窗记录，`snapshot()`导出窗口生命周期与重复风险。

## 9. 已做与未做的验证

已经做：

- P0真实Nano同B对照19次，其中5主组各3次、设备事件1次、压力3次。
- 16次带Profile raw tokens逐项相同，正常组文本相同。
- Host span exclusive嵌套记账校验，避免重复累加。
- 真实PCM三个长度点，每点一次；真实CTC与自动endpoint。
- 重复样例原始PCM逐采样重建一致，结果事件唯一。
- 最新整合测试 **44/44通过**（实际测试执行2.058秒，不含导入）：原runtime22、Nano观测6、DAE观测3、projection packing6、Presence观测/冻结7。全部是CPU回归，不冒充板端验证；日志见下方。

尚未做，不能算验收通过：

- Packing候选真实NPU A/B；真实DAE分层观测和新prefetch冻结A/B。
- 逐Kernel trace与物理并行区间；精确纯同步时间。
- 同配置多自然语音、混合说话人正负样本的CER/FAR/FRR和可靠p95。
- 新配置完整Warmup覆盖、首用4.949秒差值归因。
- 首窗1/1.5/2/3秒与Full短句的系统性联合比较。
- 目标说话人级自动endpoint与400/500/600/700ms质量A/B。

## 10. 当前运行状态与回退

旧常驻服务PID73357已在保存音频/Trace后停止；统一Nano Profile进程也已完成退出。**更新本文时没有本工程常驻推理或板端benchmark在跑。** 文档中的历史PID不表示当前在线。

未验证候选默认关闭。恢复原并行质量配置可从工程目录运行：

```bash
./run_parallel.sh --stream-first-chunk-seconds 1.0
```

保守完整DAE/Presence-first路径仍保留：

```bash
./stream_server.sh --mode full --scheduler-policy presence_first \
  --max-npu-concurrency 1 --nano-prepack --nano-beam-backend shared
```

上面是可复现入口，本次“先更新报告”没有重新启动它们，也没有启用新的packing/freeze开关。

## 11. 后续顺序

1. 基于本报告讨论Nano前向与资源竞争的优先级，避免继续盲加并行度。
2. 小规模同B projection packing raw-token/耗时A/B，默认保持关闭直到通过。
3. 只复跑一条长PCM开启DAE观测，分清短尾固定成本、padding和前缀竞争，再设计最小尾窗改动。
4. 精确分析cache miss与重复工作，验证更早冻结/缺失窗口批处理，保留五特征Presence Gate。
5. 最后再决定调度默认、Warmup与少量有代表性的自然正负样本质量验证。

## 12. 文档与证据索引

- [最新Nano详细报告](output/performance_review/nano_profile/nano_profile_report.md)
- [Nano原始总结果](output/performance_review/nano_profile/nano_profile_summary.json)
- [Nano逐Token计时](output/performance_review/nano_profile/nano_token_timings.json)
- [Nano资源记录](output/performance_review/nano_profile/nano_resource_usage.json)
- [Nano Host Trace](output/performance_review/nano_profile/nano_trace.json)
- [最新整合CPU测试日志](output/performance_review/nano_profile/integrated_cpu_tests.log)
- [Projection packing CPU测试日志](output/performance_review/nano_profile/projection_packing_cpu_tests.log)
- [Nano agent审查记录](NANO_CALL_CHAIN_REVIEW_ZH.md)
- [DAE agent审查记录](DAE_PROFILE_NOTES_ZH.md)
- [Presence agent审查记录](PRESENCE_CACHE_AUDIT_ZH.md)
- [重复文本采样审计JSON](output/performance_review/nano_profile/duplicate_text_audit.json)
- [不同长度实时PCM报告](LENGTH_LATENCY_REPORT_ZH.md)
- [原7.844秒请求的详细关键路径](HOT_PATH_ANALYSIS_ZH.md)
- [历史优化及失败记录](OPTIMIZATION_REPORT.md)
