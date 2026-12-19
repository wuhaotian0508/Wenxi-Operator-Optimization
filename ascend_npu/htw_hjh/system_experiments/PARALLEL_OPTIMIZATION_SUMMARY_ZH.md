# F210 并行优化现状与下一步总结

更新：2026-11-17。本文整理已经保存的代码与310B1结果，不新增实验、不改变运行配置。

## 1. 先明确目标与上一轮的问题

**目标是让有效并行缩短“录音结束→最终结果”，不是把系统切回串行。这个目标尚未完成。**

上一轮做出了一个比原配置更快的可回退候选，但 `stage_aware` 在构造 Runtime 时强制全局 `max_npu_concurrency=1`，B完整后只有Nano的CPU准备与Presence重叠，Nano Encoder/Decode等待Presence接受。这是保守的单NPU队列策略，不能称为完整的阶段级资源感知并行。

这里有两个需要纠正的决策：

1. 固定B测试里串行候选与全并发只差几十毫秒，不足以证明应当全局限制一个NPU worker。
2. 端到端提升是窗口、Bucket、缓存冻结和调度的组合结果，不能全部算作“串行优于并行”。

原来的 `eager_speculative` 仍保留，支持B完整后Presence和Nano分别进入Ready队列，最终仍由Presence决定是否发布文字。**后续应在这条并行能力上减少竞争，同时保留串行作为对照。**

## 2. 当前真正测到了什么

三档输入来自同一句话重复1/2/4次，句间200ms停顿，使用真实PCM、Nano CTC和energy VAD自动endpoint；静音等待700ms不变。基线每档1次，最终串行候选每档2次，均不是生产统计。

| Target长度 | 本轮Nano Full并发基线 | 最终串行候选均值 | 降时 |
| --- | --- | --- | --- |
| 1.54s | 7.220s | 5.210s | 27.8% |
| 3.28s | 7.529s | 7.188s | 4.5% |
| 6.76s | 13.423s | 11.479s | 14.5% |

最终串行候选在endpoint后的关键路径：

| 长度档 | DAE完整短句/剩余流式工作 | Presence | Nano剩余 | 队列及边界 | 服务结果返回 |
| --- | --- | --- | --- | --- | --- |
| 短 | 2.083s | 1.205s | 1.894s | 0.022s | 5.204s |
| 中 | 2.168s | 2.215s | 2.639s | 0.155s | 7.178s |
| 长 | 2.760s | 3.574s | 4.976s | 0.162s | 11.471s |

服务返回与客户端收到结果相差数毫秒。Nano CPU准备约0.05–0.11s，已与Presence重叠，不能再加一次。短句采用Full DAE，controller返回None所耗的约0.0005s不是DAE推理耗时。

**当前长句主要剩下：DAE收尾2.76s，以及串行的Presence+Nano约8.55s。只优化调度中的几十毫秒无法解决这个量级。**

Enrollment在这三档测试中已隐藏：最后一套Reference分别在endpoint前约0.665/2.534/5.973s完成。Command DAE真实条件仍是 `E_norm + cue + Target`，不等待分离后的A或Reference；这部分没有重新加回数据屏障。

## 3. 为什么“现在应当串行”证据不成立

同一份3.50s B、相同Reference与3个已完成CAM窗口，每条件正常热态3次：

| 条件 | 联合/调用耗时均值 |
| --- | --- |
| Nano单独 | 2.969s |
| Presence单独 | 2.092s |
| Presence→Nano | 5.082s |
| Nano→Presence | 5.048s |
| Eager并发 | 5.042s |
| 当前Stage-Aware | 4.976s |

两个solo均值相加为5.061s，Eager为5.042s：**目前的并发几乎没有隐藏掉Presence的计算成本。** 但Stage-Aware只比Eager少约66ms，样本少，不能据此断言串行是最优。

已确认ReDim每个B=1 OM调用前存在全设备同步。不过同一条诊断中，Presence三次全设备同步本身合计只有约2ms；三次ACL流等待合计约1.470s，包含模型执行和可能的流内排队。不能把1.470s都说成可删除同步，也不能靠直接删同步实现加速。

设备原始Trace已保存，但离线SDK解析没有产出可验证Kernel明细。**实际Stream数量、Kernel重叠、计算/带宽争抢比例仍未知。** 不能根据Python Future重叠推断物理并行。

## 4. 怎样继续实现“并行更快”

### 4.1 先解除全局串行的过度约束

候选应保留上游CTC/KCE、Enrollment、Command DAE与稳定前缀任务的独立Ready事件，不因选择Presence/Nano的某个策略，就把整个会话的NPU执行器固定成一个worker。

在B完整后的阶段单独决定：哪些任务重叠、哪些重型任务错峰、哪些低优先级任务暂停。只设置两个执行名额也不够，需要限制具体资源竞争。

### 4.2 真正拆开CPU准备和NPU执行

目前只拆出了Nano CPU准备；Presence的窗口生成、频谱准备、模型forward、相似度聚合仍封装在大任务中。下一步应拆出可复用的CPU准备包，避免NPU执行名额在CPU工作期间被占住。

建议的调度单元：

- Nano：CPU音频/Prompt准备、Encoder/Adaptor、Prefill、Decode。
- Presence：音频窗口与频谱准备、Persona、CAM各尺度批次、ReDim批次、融合。
- DAE：窗口准备、网络执行、输出与Stitch。各步骤实际在哪个设备执行，要按原实现核实后拆分。

CPU准备可以与另一条分支的NPU计算重叠。两个重型NPU分支则只在证实有收益的边界重叠；不要在每个Token之间机械插入Speaker任务，这也可能直接拉长Decode。

### 4.3 按真实联合完成时间选策略

正样本测两条必要分支都完成的时间；负样本测Presence拒识即可返回NULL的时间，后台drain单独记录。任务成本来自实测CPU准备、队列和阶段wall，拿不到Kernel时间时保持未知。

最小对照只需：原Eager、原串行、一个拆分后的并行候选。固定B、Reference和缓存状态；先少量交错热态测试，只有明确胜出的候选再做完整PCM确认。

Result Gate、beam=4、完整五特征与0.59阈值保持。拒识后取消排队Nano，在安全边界停止在途解码，不中断ACL/NPU操作。

## 5. DAE还有哪些具体优化点

### 5.1 优先补Band Bucket，减少仍然存在的Padding

当前已接入并验证的是 **Temporal 128/192/256 + 384回退**，Band仍固定384。

2秒窗口约251个STFT帧：Temporal已能进入256桶，但Band的实际batch约251仍补到384，约35%的batch容量是Padding。这里有比继续微调线程数更具体的优化机会。

**建议先只做一个Band 256候选**，用现有原始权重、相同精度路径验证输出/h/c及完整B，再测同一2秒窗口是否真的更快。没有收益就停，不一次编译和扫测一大堆桶。之后才考虑覆盖较长尾窗的320桶。

现有Temporal小桶已通过6层×3长度×重复验证；同一1秒窗口配置下，三档Enrollment A和最终B的PCM逐字节一致。这证明已有小桶改动的正确性，不等于新Band桶无需验证。

### 5.2 窗口规划围绕“endpoint后剩多少”

短句采用Full DAE避免先算一轮首窗再算尾窗，已带来明显收益。长句将首窗从1秒调到2秒后，从4个DAE窗口减少到3个，收尾等待从基线约5.29s降到候选约2.76s。

下一步检查：

- 队列中尚未执行的相邻窗口能否合理重规划，减少一次重复forward。
- 首窗、后续窗口与真实Bucket是否匹配，不能只按音频秒数判断计算成本。
- 保留完整采样覆盖与稳定前缀，已经发布的B不能被后续重算悄悄修改。

BSRNN有双向上下文，不能把前一窗口中间状态简单缓存成单向流式模型，也不能直接丢掉20/40ms尾部。

### 5.3 在endpoint静音确认期间推测尾窗

700ms静音等待中，若在约100ms静音后准备尾窗，理论上最多有约600ms可隐藏。当前这不是已实现收益。

必须独立保存推测尾窗，不提前结束主Stream；说话恢复就使候选失效，真正endpoint到来时只有PCM范围和内容完全匹配才复用。它属于“不删等待、不截音频，提前做确定后可能需要的工作”。先验证可复用率和浪费成本再接受。

### 5.4 继续拆实际窗口内部成本

保留现有模型锁、STFT/网络/ISTFT、ACL与输出同步分层数据。核查Enrollment条件中真正可复用的前处理是否重复发生。跨窗口STFT/归一化的复用必须满足边界与数值等价，不能假定所有频谱都能直接拼起来。

## 6. Presence与Nano还有哪些具体优化点

### Presence：先修已确认的重复工作

`model.py::_campplus_scores()` 无论是否命中target cache，都会先构造完整窗口batch并H2D；进入cache分支后，`encode_missing()`又为缺失窗口构造batch并H2D。**cache分支前的完整batch/lengths没有用于该分支的编码，是一个明确可删除的准备与搬运。** 应把这两个张量的构造移入无cache分支，保留缺失窗口的原编码路径。

此外：

1. ReDim目前对多窗口仍逐个调用B=1 OM，不是真Batch OM。优先验证小批量B=2/4是否降低总wall，同时检查它会不会增加Nano等待。
2. CAM当前已经按尺度批处理缺失窗口，不应把“CAM批量处理”重复当成全新收益；重点是未使用batch、缓存复用与重复编码。
3. Prefix预取应按可赶上的完成时间调度。endpoint一刀切冻结曾让长句13.423→13.451s，原因包含命中减少后的最终补算。不能只看DAE变快就认为全链路变快。
4. Persona保持完整WavLM上下文与池化语义，只前移已证明等价的准备；不能随意换成分块概率。

### Nano：继续保留caibinghao优化，针对Decode交互

Encoder预排布、Projection packing、联合RoPE、Grouped Attention已经迁入；不能再次累计其收益。

下一步重点检查Decode每步的Top-k、Beam候选传输、KV重排以及Host/Device等待。目标是在保留beam=4搜索语义的前提下减少小张量来回搬运和同步次数。Encoder OM/算子融合继续作为有开关的独立候选，先确认支持与数值，不同时更换Runtime和调度器。

**优化尺度要看整条关键路径：长句Presence约3.57s、Nano剩余约4.98s，二者本身的实际工作量也需要减少；不应承诺靠调度就把8.55s全部变成4.98s。**

## 7. 下一轮最小落地顺序

| 顺序 | 具体改动 | 要回答的问题 |
| --- | --- | --- |
| 1 | 删除CAM cache分支未使用的完整batch/H2D；核清重复编码 | 相同Embedding和决策下，准备/搬运是否减少？ |
| 2 | 将Presence CPU准备拆出；给并行候选保留上游执行能力 | 是否减少设备空等和Nano边界等待？ |
| 3 | 在相同B上比较Eager、串行、新阶段并行 | 正负样本联合返回时间是否实际改善？ |
| 4 | 仅验证Band 256，以及一条真实DAE窗口/完整命令 | 相同B质量下是否能降低DAE剩余成本？ |
| 5 | 对胜出的组合跑短/中/长与一个负样本 | 是否真正降低endpoint→结果，而非局部耗时？ |

代码研究可以由不同agent并行做；所有NPU实测由Root串行排队。每项改动保留开关；先完成理论依赖和等价检查，再用少量明确对照确认，不进行无目标的大规模扫测。

设备Trace解析是重要的观测补充，但不应再次阻塞上述明确代码问题的处理。若需要物理并行结论，必须拿到可靠设备事件，否则只报告实际联合wall。

## 8. 相关文件与证据

- [完整实测报告](SYSTEM_UPGRADE_REPORT_ZH.md)
- [最终关键路径JSON](output/system_upgrade_20261117/critical_path_summary.json)
- [同B三种以上调度策略对照](output/system_upgrade_20261117/strategies_final/summary.json)
- [同步与设备解析证据](runtime_study/current_torch_npu/system_contention_evidence.md)
- [Runtime调度代码](src/tsasr_f210/runtime.py)
- [Presence/Nano业务代码](src/tsasr_f210/model.py)
- [流式DAE窗口与Stitch](src/voice_assistant/streaming_dae.py)
- [ReDim静态OM逐B=1执行](src/tsasr_f210/om_redim.py)

**本总结只明确下一步方向；没有把这些计划写成已完成优化或已经获得的提速。**
