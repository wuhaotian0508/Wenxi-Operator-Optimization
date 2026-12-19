# F210 DAG 与真实 PCM 流式优化记录

> **最新状态以 [当前最好结果、失败尝试与团队进度](CURRENT_BEST_AND_FAILURES_ZH.md) 为入口。** 后续已完成 [Nano 深度 Profile](output/performance_review/nano_profile/nano_profile_report.md)：同B独立正常均值2.935秒，与Presence并发带观测均值5.277秒；投影合并与B Final冻结候选默认关闭、CPU已测、未上板。本文保留历史逐阶段记录；其中常驻PID目前均不能作为在线状态依据。

本文件记录 2026-11-17 依据 `youhua.md` 实施的改动。所有结果均来自 `output/optimization_20261117/`；未完成的项目明确标注，不把历史数据算作本次收益。

## 1. 实现状态

| 分组 | 已实现 | 验证范围 |
|---|---|---|
| P0 正确性与输入 | 不足 200 ms 的新增尾部不再丢弃；按覆盖区间拼接并检测零洞；保留句中静音；跨请求 PCM 尾帧重组；连续样本时钟；异步 CTC/最终推理；输入队列与时长限制；session 独立路径 | 自动测试及真实板端测试见后续结果 |
| P1 enrollment DAG | waveform、cue、A、三种 reference 独立 Future；DAE-ready 不再等待所有 reference；完整 command DAE 也可提前提交；可选提前编码与复用 cue | 自动测试及 annotated 板端 A/B |
| P2 稳定前缀 | 输出稳定 DAE piece；可选 CAM++/ReDimNet 前缀窗口 embedding 缓存；末尾补窗仍按原规则；波形精确匹配后才复用；未完成任务不在 presence 内等待 | CPU 自动测试通过；板端质量/收益需看对应 profile，默认关闭 |
| P3 推测 ASR | `presence_first`、`eager_speculative`、`resource_aware`；B 完成后可同时提交 Presence/Nano；只在接受后发布文本；拒识时取消排队任务、运行中在 token 边界停止；设备预算与模型锁 | 自动门控测试与板端正负样本 A/B |
| P4 OM | 按最小覆盖形状选择 OM bucket；384/640 可组合；保留长序列双向 recurrence；缓存静态输出元信息；记录 ACL 准备、队列同步、执行+流同步、清理耗时 | 新图编译、数值验证和端到端结果单独记录 |
| P5 测量与回退 | 真实 READY 双向驱动；独立 20 ms 采集时钟、transport 队列；持久服务；配置切换；JSON/Chrome trace；保留旧版源码快照 | 见实际运行产物；大规模压力测试未完成 |

默认保持 beam=4、原 LoRA、原 calibrator、阈值 0.59、DAE downsample=1。cue 复用、前缀 embedding 缓存、推测 ASR、额外 bucket 均可独立关闭。没有默认启用 beam=1、CTC cascade、early presence、FP16/INT8 或 fused RMSNorm。

## 2. 调度依赖变化

优化前：

```mermaid
flowchart LR
    W[唤醒分段] --> C[同步 CTC]
    C --> A[Enrollment DAE]
    A --> CR[CAM reference]
    CR --> RR[ReDim reference]
    RR --> PR[Persona reference]
    PR --> D[允许 command DAE]
    D --> P[Presence]
    P -->|接受| N[Nano ASR]
    P -->|拒绝| X[NULL]
    N --> O[文本]
```

优化后：

```mermaid
flowchart LR
    IN[PCM 接收 / 重组 / VAD] --> W[唤醒候选稳定]
    W --> C[后台 CTC]
    IN --> BUF[CTC 期间后续音频缓存]
    C -->|验证通过| E[Enrollment waveform]
    E --> K[Cue]
    K --> A[Enrollment A]
    K --> D[Command DAE Ready]
    A --> CR[CAM reference]
    A --> RR[ReDim reference]
    A --> PR[Persona reference]
    BUF --> D
    D --> B[稳定 B 前缀 / 最终 B]
    B --> TC[可选 target embedding 缓存]
    B --> P[Presence Ready]
    B --> N[推测 Nano Ready]
    CR --> P
    RR --> P
    PR --> P
    TC --> P
    P --> G[最终结果门控]
    N --> G
    G -->|拒绝| X[NULL / 空 transcript]
    G -->|接受且 Nano 完成| O[文本]
```

说明：

- 提前 `cue_ready` 仅在显式启用 cue 复用时使用；保守路径仍在 A 计算中生成 cue，但 command DAE 已不必等待 reference 全部完成。
- `presence_first` 不提前启动 Nano；图中的 Nano 推测边只对应可选策略。
- Ready 表示依赖满足，不表示 NPU 可以无限并发。默认单设备执行预算，`--max-npu-concurrency 2` 才允许实验性重叠。
- Persona 保留整句路径；没有将局部 Persona 分数替代整句分数。
- 唤醒未通过时，缓存音频重新进入唤醒分段，不发布有效命令结果。

## 3. 关键代码接口

### `src/tsasr_f210/scheduler.py`

`Task` 包含 session、stage、依赖 Future、资源类型、优先级、deadline hint 和取消等元信息。`ResourceScheduler` 通过依赖回调入队，工作线程不会占住执行器等待尚未满足的依赖。CPU、IO 与 NPU 队列分开；NPU worker 数与设备执行预算限制并发。

Chrome trace 记录依赖等待、资源排队和执行区间。当前记录主要是 host wall time，ACL 的 execute+stream sync 也包含等待；没有将它冒充纯 kernel device time。

### `src/tsasr_f210/runtime.py`

`EnrollmentPlan` 提供独立 Ready Future。`InferenceRuntime.finish()` 处理完整 presence、可选 Nano 推测及最终发布。reference 使用线程本地上下文，Nano 有独立锁，DAE 有独立锁；不再通过临时覆写 `model._extract` 注入流式结果。

`resource_aware` 只在已积累足够正样本收益、且已有负样本保护条件通过时考虑推测；证据不足或出现竞争则退回 presence-first。该启发式仍需更大样本验证，默认保持显式 presence-first。

### `stream_protocol.py`

`push()` 负责字节重组、时间戳检查、VAD 与快速状态推进；大模型调用由后台 Future 执行。`poll()` 即使没有新音频也能发布唤醒或最终事件，服务定时轮询它。

CTC 未完成时，后续帧带原始时间戳缓存在有上限的队列中。命令内部静音暂存，后续恢复说话则补回；endpoint 时只提交分段器实际保留的尾部。

### `src/voice_assistant/streaming_dae.py`

以 PCM bytearray 缓冲，避免每 20 ms 对整个浮点数组做 `np.concatenate`。按 `covered_until` 判断尾部是否仍有新样本，拼接时检查每个 offset 的覆盖；小于模型最小长度的真实尾段 padding 后处理再裁回。

窗口直接进行等价的 PCM→float/RMS 归一化，去掉每窗 WAV 落地再读取。外层分块仍是双向 DAE 的近似上下文策略，不能视作 full DAE 数值等价。

### `src/tsasr_f210/presence_cache.py`

使用 libsndfile 的 PCM_16 量化方式构造稳定前缀，缓存完整固定窗口 embedding。最终按原窗口规则产生所有窗口；只有样本完全匹配且缓存任务已完成时才复用，否则回退编码缺失窗口。CAM++ 的不同 batch 形状可能带来数值差异，因此本功能仍为独立实验开关。

### `model.configure_runtime()` 与服务 `configure`

仅在活动会话安全关闭后切换策略、设备预算、cue 复用或 LSTM manifest。切换 pool 时从原始 host packed 权重恢复目标 dtype，避免 FP16→FP32 往返使基线权重永久舍入。新 pool 装载失败时不会先销毁旧 pool。

## 4. 已执行自动测试

```bash
cd /home/HwHiAiUser/work/htw_hjh/asr
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=asr_system/src \
  .venv/bin/python -m unittest discover -s tests -q

TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  .venv/bin/python -m unittest discover -s asr_system/tests -v
```

原工程 31 项回归测试通过。新增测试覆盖逐样本 tail/stride、短尾部、配置和缓冲上限、依赖失败与取消、真实任务重叠、接受/拒绝时两种完成顺序、PCM 碎片与时钟、CTC 不阻塞收音、句中停顿、唤醒拒绝、会话路径隔离、reference barrier 拆分、bucket 选择、稳定前缀与末尾补窗、变化波形禁止误命中缓存。

测试日志为 `output/optimization_20261117/legacy_tests.log` 与 `unit_tests.log`，以日志中的实际数量和结果为准。

## 5. 第一轮板端调度 A/B

环境为 Ascend 310B1、常驻热模型、原 LoRA + beam=4、Qwen prepack + shared beam。先跑旧版源码快照的 10 条正样本和 3 条负样本，再在同进程、同模型对象上切换实现。策略比较取正样本 0/2/8 和同一组 3 条负样本，按音频长度区分重复的负样本 ID。

| 实现 | 正样本数 | 正样本平均 post-command | 负样本数 | 负样本平均 post-command | 匹配样本文本/决策 |
|---|---:|---:|---:|---:|---|
| 旧版匹配子集 | 3 | 8.617 s | 3 | 3.995 s | 参考 |
| 新 presence-first，NPU budget=2 | 3 | 9.052 s | 3 | 3.994 s | 全部一致 |
| 新 presence-first + cue | 3 | 8.489 s | 3 | 3.905 s | 全部一致 |
| eager speculative，NPU budget=2 | 3 | 8.380 s | 3 | 4.928 s | 全部一致 |
| resource-aware，NPU budget=2 | 3 | 8.516 s | 3 | 4.107 s | 全部一致，保护条件选择串行 |

解释：

- 强制推测正样本相对匹配旧基线约快 2.76%，负样本约慢 23.35%；不能作为无条件默认。
- 新调度器本身没有证明普遍提速。第一条执行器/shape 冷开销、顺序与板端波动仍可能影响这些小样本结果。
- cue profile 中有约 0.015 的最大 presence probability 变化；当前未越过 0.59、文本也一致，但不能据此声称全面数值等价。
- 旧版 10 条中第 9 条识别多出“到”，因此本次基线并非历史 CER=0 的那一轮，不能混用质量结果。
- 这些是 annotated full 计算路径，不是完整 VAD/CTC 的召回率测量。
- 所有 p95 仅对应实际样本数量；3 条样本不足以代表生产高分位。

原始数据：`baseline_complete.json`、`presence_first.json`、`presence_first+cue.json`、`eager_speculative.json`、`resource_aware.json`。完整统计由 `scripts/analyze_optimization.py` 生成 `results_summary.json`。

## 6. 真正 PCM 部署和复测方式

```bash
cd /home/HwHiAiUser/work/htw_hjh/asr
.venv/bin/python asr_system/benchmark_pcm_service.py \
  --start-service \
  --directory asr_system/output/live_stream \
  --mode full --vad webrtc --long-demo \
  --demo-repeats 2 --dataset-ids 0,2,8
```

驱动等待 `READY` 后，独立采集线程按绝对时钟每 20 ms 生成一帧；transport 线程通过 FIFO 发送 JSONL，服务定时输出异步事件。采集延迟、transport 积压、实际 VAD 类型、真实 CTC 唤醒成功与失败均保存，不注入标注唤醒文本。

测量字段分别包括：

- `source_command_end_to_result_seconds`：源音频标注命令结束至客户端收到结果；
- `detected_last_voice_to_result_seconds`：VAD 检出的最后语音样本对应源时钟至结果；
- `detected_endpoint_to_result_seconds`：音频 endpoint 对应源时钟至结果；
- 服务 `post_command_seconds`：服务实际处理 endpoint 后的内部耗时；
- `capture_max_lateness_seconds`、`max_transport_backlog_frames`：源端时钟和发送积压。

本次实际常驻服务状态保存在 `output/optimization_20261117/live/service.json`，运行结果以对应目录下实际生成的 JSON 为准。实时测试与 OM bucket 结果完成后追加到本文件。

停止指定服务：

```bash
.venv/bin/python asr_system/stop_pcm_service.py \
  --directory asr_system/output/optimization_20261117/live
```

停止脚本验证 PID 对应本工程的 PCM 服务，优先通过 `shutdown` 做安全关闭，不会泛杀机器上其他 Python 进程。

## 7. 回退与限制

- 旧源码快照：`output/optimization_20261117/baseline_source/`。模型权重没有修改。
- 保守运行：`--mode full --scheduler-policy presence_first --max-npu-concurrency 1`，不加 `--reuse-dae-cue` 或 `--presence-precompute`，使用父工程原 384 manifest。
- 未编译或未通过验证的额外 OM 不会自动成为默认 manifest。
- 队列溢出、异常时间戳和模型失败返回显式 error，不伪造文本或悄悄丢音频。
- 运行中 NPU 任务不能被硬中断；取消发生在未开始任务或安全 token 边界。新会话切换仍可能等待旧任务安全结束。
- 保留单活动会话，不宣称支持任意并发用户。
- 尚未完成大规模正负样本、跨设备、长时间内存泄漏和完整故障注入验证。
- FP16 LSTM 历史 manifest 指向重启后消失的 `/dev/shm/*.om`，本次尚未把历史约 7.86% 收益算入新增结果。

## 8. OM bucket 实测：未通过，未部署

已顺序编译 temporal 640 和 band 640，新增最小覆盖 bucket 选择，并完成两轮独立验证。第一轮使用随机权重做压力测试，第二轮使用项目原始 F210 第一组 temporal/band 权重。结果均未通过完整门槛：

- 原始权重 temporal 550 steps：旧 384 分块约 0.64 s，新 640 约 0.258 s；新图这项输出有限、最大绝对误差约 0.00095。
- 原始权重 band 550 batch：新 640 约 0.256 s，但最大绝对误差约 0.00344，超出此次绝对误差门槛 0.003。
- 两轮压力验证中还出现非有限值，包括部分原 384 图测试；根因未定位，不能只归因于新 bucket，也没有证据归因于硬件报警。
- 因此不能把单项约 60% 的 temporal 加速当成完整 pipeline 收益；未将 640 部署为默认。
- manifest 已标记 `validation_status=failed`，正常加载器拒绝未通过验证的额外 bucket。验证工具需显式 `allow_unvalidated=True` 才可检查候选图。

原始记录：`buckets_random_stress_failed.json`、`buckets_validation.json`、`buckets_validation_actual.log`。现有 384 路径在本轮实际完整请求中仍正常输出；需进一步定位压力输入下的非有限值。

## 9. 测试驱动修正与无效数据隔离

最初的多轮 PCM 驱动复用了历史事件文件，却没有严格关联配置/会话，后续轮次出现了负延迟。这些轮次全部无效，已停止相关驱动与服务，并归档为 `live_uncorrelated_invalid/`，不纳入优化收益。

修正后：配置和 start 使用唯一 `request_id`；started、音频与最终事件携带/核对 `session_id`；每轮只接受匹配事件。增加了历史配置、部分 JSON 行、native stdout progress、旧会话结果过滤的回归测试。新增测试目前 16 项全部通过。

另外，最初长命令拼接保留了原文件自带长静音，VAD 提前在第一句结束。这条结果不代表完整长命令性能。新版 `demo_long_continuous` 裁掉样例前后静音后拼接，并检查两句文本，不能把截断当作提速。

调度前后 host-wall 时间线：

- [串行任务时间线](output/optimization_20261117/serial_timeline.svg)
- [推测任务时间线](output/optimization_20261117/eager_timeline.svg)

这些图反映实际任务墙钟重叠，不能证明两个 NPU kernel 物理同时执行。

## 10. 完整并行 Profile：统一入口

按照后续要求，停止扩大样本与组合测试，把架构收敛成 `--parallel-profile`，最后只跑一次完整实时 PCM 长命令。

该 profile 同时打开：

- CTC 与 KCE 独立 Ready；KCE 可提前推测，但 A 与 references 必须等 `wake_verified`，唤醒失败不进入有效结果流程。
- Command DAE 只等规范化 enrollment/cue，不等三套 references。
- 3 秒窗口分离、稳定 B 前缀和可选 target speaker embedding 缓存。
- 最终 B Ready 后 Nano 与 Presence 分别入队。Presence 的 reference 依赖只挂在 Presence 任务，不再阻挡 Nano。
- 单 NPU 的最大执行预算 2，独立 DAE/Nano/CAM/ReDim 模型锁；保留所有 PyTorch/ACL 必需同步。
- 完整五特征 Presence Gate、阈值 0.59、原 DAE/KCE/LoRA、beam=4、已有 prepack/shared beam；没有启用失败的 640 图。
- 完整 DAE 模式可单独启用 endpoint 等待期间的预计算，且仅在最终 PCM 逐字节相同时复用。完整并行 profile 使用流式 DAE，强制关闭这条全量探测分支，避免重复分离争抢。

运行服务：

```bash
cd /home/HwHiAiUser/work/htw_hjh/asr/asr_system
./run_parallel.sh
# 等价：./stream_server.sh --parallel-profile
```

一次真实流测试：

```bash
cd /home/HwHiAiUser/work/htw_hjh/asr
.venv/bin/python asr_system/benchmark_pcm_service.py \
  --directory asr_system/output/parallel_final \
  --start-service --parallel-profile --vad energy \
  --demo-repeats 0 --long-demo --dataset-ids '' --output-name result.json
```

本条测试用真实 CTC、energy VAD 和独立 20 ms 时钟，输入包含完整两句命令；没有把标注唤醒词替换为 CTC 输出。energy VAD 为显式测试配置，不代表 WebRTC VAD 已在该 profile 验证。可切回 `--vad webrtc`，但本轮不再追加测试。

一键回退使用原服务入口：

```bash
./stream_server.sh --mode full --scheduler-policy presence_first \
  --max-npu-concurrency 1 --nano-prepack --nano-beam-backend shared
```

原工程 31 项与新增 19 项 CPU 自动测试均通过。它们涵盖 reference 未完成时 Nano 可以先执行但不发布结果、推测 cue 不越过唤醒门控、字节一致候选复用、句中停顿失效和拒识不泄露 ASR 等关键不变量。尚不能据此证明大规模准确率与稳定性。

### 端点等待预计算的独立小样本结果

这是完整 profile 之前的隔离实验，只改变 endpoint DAE prefetch，使用同一条真实 PCM 短命令，每侧两次：

| 配置 | 最后语音到结果，第 1 次 | 第 2 次 | 平均 |
|---|---:|---:|---:|
| prefetch 关闭 | 6.282 s | 6.076 s | 6.179 s |
| prefetch 打开 | 6.076 s | 5.770 s | 5.923 s |

平均下降约 4.1%，两侧文本均为“打开客厅的空调”。各次 LSTM 调用数增量相同，没有因已取消的早期候选增加实际 DAE 调用。停顿反例完整输出两句，未错误复用中间候选。

明确的下一改进点：取消前尚未开始的候选不应消耗计算预算；当前源码已区分 `cancelled_before_start` 与 `discarded_after_start`，将预算用于真正启动的候选。此预算调整仅完成 CPU 测试，未单独做新的 NPU 消融，不计入上述速度收益。

## 11. 全局调度收口及最后一次测量

第一版“全部开关一起打开”的真实流运行文本正确，但最后语音到结果为 13.001 s。Trace 表明两次后来废弃的全量 endpoint DAE 与流式 DAE 同时争抢同一模型；DAE 收尾用了 6.955 s，而 Presence/Nano 虽重叠约 2.972 s，无法抵消前面的重复工作。该运行完整保留在 `output/parallel_conflicted_run/`，不作为提速证据。

据此进行的是全局资源/依赖收口，而非再增加线程：

1. `--parallel-profile` 中流式 DAE 与全量 endpoint 探测互斥；全量探测仍可在 full 模式单独使用。
2. 每个主 DAE window 都通过统一 NPU scheduler 入队，优先级高于 reference 和 target-prefix embedding；独立 worker 只负责组织窗口和等待结果。
3. `enrollment_complete` 只聚合已完成 reference，不再取得 DAE 模型锁去恢复全局 RNG。完整 command DAE 在自己的安全执行范围恢复所需 RNG，reference 发布不应等待另一个 DAE 窗口。
4. 会话取消必须等待已经运行的 producer 安全完成，不能把“聚合 Future 已取消”误当成“旧 DAE 已停止写文件”。该逻辑已有专门 CPU 回归测试。

本轮最后仅重放同一条长命令一次。源码静态检查通过，原工程 31 项、新增 20 项自动测试通过。完整结构已收敛，最终单条结果与 trace 以 `output/parallel_final/` 为准，不继续扩大样本或组合测试。

## 12. 最终收口版本：单条真实 PCM 结果

本次按要求不再扩展测试矩阵，只重放同一条长命令。使用原 384 OM、beam=4、prepack/shared beam、真实 Nano CTC、energy VAD、自动 endpoint 和独立 20 ms 采集时钟。

| 指标 | 实测 |
|---|---:|
| 相同音频 full / presence-first 参考：最后语音到结果 | 12.524 s |
| 完整并行 DAG：最后语音到结果 | 9.967 s |
| 单例下降 | 20.42% |
| 音频 endpoint 到客户端结果 | 9.267 s |
| 服务内部 post-endpoint | 9.257 s |
| DAE 收尾等待 | 3.637 s |
| Presence wall | 3.415 s |
| Nano wall | 5.174 s |
| Presence / Nano host-wall 重叠 | 3.232 s |
| speaker window cache | 7 hits / 9 misses |
| source 最大采集迟到 | 1.93 ms |
| transport 最大积压 | 1 frame |

最终文本：`打开客厅的空调打开客厅的空调`，与参考完全一致。真实 CTC 输出“你好科目”，经原唤醒匹配规则通过；presence=0.999826，阈值仍为 0.59。`streamed_dae=true`，无流式 fallback；全量 endpoint 探测次数为 0，避免重复 DAE。

主 DAE 两个窗口分别为 3.0 s 和 0.65 s 输入，处理 wall time 约 2.284 s、2.421 s。它们已通过统一 scheduler 入队。未使用未通过验证的 640 候选图。

当前常驻服务 PID **64028**，状态和 FIFO 路径见 `output/parallel_final/service.json`。原始结果、配置、逐任务时间线和摘要：

- [原始结果](output/parallel_final/result.json)
- [摘要](output/parallel_final/summary.json)
- [Chrome trace](output/parallel_final/result.trace.json)
- [Gantt 时间线](output/parallel_final/timeline.svg)

**结论范围**：这是单条样例的端到端结果，不是大规模 CER/FAR/FRR 或 p95 结论，也没有证明混合说话人场景全面质量等价。所有速度比较仅限这条相同音频，不使用历史 11.86 s 平均值作分母。

**下一明确改进点**：B 最终完成后的阶段仍约 5.62 s。Presence/Nano 虽有 3.23 s host-wall 重叠，但受到单 NPU 资源竞争，不能将重叠量直接算成收益。下一步应拆分 Nano 的 CPU/声学准备与 Qwen 执行，和 Presence 的 CPU/NPU 阶段交错调度，而非继续增加整模型并发；本轮不再追加运行。

## 13. 当前决定响应速度的关键路径

本节只分析 `output/parallel_final/result.trace.json` 中最终那一条请求。将最后一个有效语音样本记为 T=0；下表相对时间按 endpoint 事件减去 700 ms 推导并取两位小数，客户端接收还包含约 10 ms 的轮询/传输差异。

### 13.1 真正的关键路径

```text
最后有效语音 T=0
    │
    ├─ endpoint 连续静音等待 0.70s
    │   此时首个 DAE 窗口已经在计算，不是空等
    ▼
endpoint T≈0.70
    │
    ├─ 等首个 DAE 窗口完成，剩余约 1.19s
    ▼
首段 B 稳定 T≈1.89
    │
    ├─ 尾窗口 DAE 约 2.42s
    │   speaker prefix embedding 在旁路计算
    ▼
尾窗完成 T≈4.31 → 拼接/输入准备 → B final T≈4.36
    │
    ├─ Presence：排队约 0.24s + 计算约 3.41s → T≈8.01 接受
    │
    └─ Nano：排队约 0.42s + 转写约 5.17s → T≈9.96 文本完成
                                                       │
                                           Presence Gate 已经通过
                                                       ▼
                                               客户端 T≈9.97
```

**该接受样本最终由 Nano 分支决定返回时刻。** Presence 比 Nano 早约 1.94 秒完成；它不是必须再串行加到 Nano 后面的阶段。

可以用下面的近似式理解本次总延迟：

```text
最后语音 → 客户端结果
≈ endpoint 等待
  + endpoint 后剩余 DAE/拼接
  + max(Presence 就绪后排队和计算, Nano 就绪后排队和计算)
  + 调用/结果发送边界

≈ 0.70 + 3.64 + max(3.66, 5.60) + 0.03
≈ 9.97 秒
```

这里的 `max` 仅用于本次任务排队与执行区间已被测量的结果；不能把两个模型独立运行的时间直接代入，假定单 NPU 上必然达到理想并行速度。

### 13.2 各节点是否位于本条命令结束后的关键路径

| 节点 | 本次结果 | 是否决定最终返回 |
|---|---|---|
| Wake CTC / KCE | 分别约 0.660 / 0.585s，实际重叠执行 | 本条中已在录音期间完成 |
| Enrollment A | 约 2.071s | 本条中已提前完成 |
| 三套 Reference | 唤醒候选稳定后约 3.26s 全部就绪，即原音频约 4.78s | 比最后语音约早 1.44s，不再阻挡收尾 |
| 首个 Command DAE | 3.0s 输入，约 2.283s 执行；仅提前最后语音约 0.40s 启动 | 是，endpoint 后仍需等待它 |
| Tail Command DAE | 0.65s 输入，约 2.419s 执行 | 是，完整 B 不能早于它 |
| Target speaker prefix cache | 7 个命中、9 个缺失 | 旁路工作，影响最终 Presence/资源排队，但不是完整串行一段 |
| Presence | 约 3.415s，排队另约 0.240s | 是最终接受门控；本条比 Nano 早完成 |
| Nano | 约 5.174s，排队另约 0.423s | 是，本条最后完成的必要计算 |
| Result Gate / 输出 | 毫秒级边界 | 不是主要瓶颈 |

**对于拒识请求，关键路径不同**：只需要 B 与完整 Presence 判定，判拒后立即返回 `NULL`，不等待 Nano。但已经运行的推测 Nano 仍可能争抢 NPU，间接拖慢 Presence；必须区分逻辑不等待和物理资源不竞争。

### 13.3 为什么流式后仍有 3.64s DAE 收尾

本条命令分段保留的音频约 3.5 秒，而首窗口必须积累 3 秒才提交。首个窗口只在最后有效语音前约 0.40 秒启动，随后自身仍需约 2.28 秒，不能在用户说完前产生稳定 B。

所以本条中 speaker prefix cache 的主要重叠机会是“首窗完成后，与尾窗 DAE 重叠”，不是“用户说话期间就已经完成全部 speaker target features”。后者需要更长录音或更早、更快的首窗口。

尾窗虽然只含约 0.65 秒音频，仍使用 384-frame OM bucket，耗时约 2.42 秒。这表明短尾窗的成本并不按音频时长同比缩小。当前不应以盲目减小窗口作为优化结论；需要同时解决 bucket/padding/调用成本，并保留双向上下文质量验证。

### 13.4 优化优先级与证据边界

1. **Nano 路径约 5.60s**：首先分析声学准备、prefill、逐 token decode 与 beam bookkeeping 的内部耗时，当前 `decode_seconds` 包含整个转写调用，不能直接断言全部时间都花在 Qwen decode。
2. **DAE 收尾约 3.64s**：首窗口产生稳定 B 太晚，短尾窗又支付接近完整 bucket 的成本，这是另一条主要关键路径。
3. **资源排队和竞争**：B final 后 Presence 等约 0.24s、Nano 等约 0.42s。两条任务有约 3.23s host-wall 重叠，但这不是纯 kernel 重叠，也不等于节省 3.23s。
4. **本条暂不优先优化 enrollment**：它已经比最后语音早约 1.44s 全部完成，单独再加速它未必能降低本条 post-speech latency。更短命令或不同唤醒间隔可能改变这一结论。

当前 trace 能证明任务开始/完成、依赖、排队与 host-wall 重叠；不能定量证明所有慢点都由 NPU kernel 争用造成。进一步归因需要更细的内部阶段和设备时间分析，但本轮不新增推理测试。

## 14. 落实较早首窗：不再等待 3 秒启动

此前只优化了 DAG 和资源调度，仍保留 3 秒首窗启动门槛，没有落实较早首窗要求。现已修改：

- `StreamingDAE` 独立支持 `first_chunk`，首窗提交后才切换为常规窗口长度。
- controller 的最低启动音频量与首窗长度绑定，不再由常规 3 秒窗口决定。
- 并行 profile 默认 `first_chunk=1.0s`，后续 `chunk=3.0s`，overlap 仍为 0.15s。
- 首窗覆盖 `[0,1.0s)`；下一个窗口从 `0.85s` 开始；endpoint 时处理真正尚未覆盖的尾部，按 sample offset 拼接。
- PCM、detected、annotated 各入口以及常驻服务 `configure` 均贯通 `stream_first_chunk_seconds`。
- 原质量基线仍可用 `--stream-first-chunk-seconds 3.0` 回退；完整 DAE 基线不变。

```bash
./run_parallel.sh --stream-first-chunk-seconds 1.0
```

这代表“收到 1 秒后即可成为 DAE Ready”，不是承诺 NPU 必然在这一刻开始执行：如果 enrollment A 正占用同一 DAE 实例，仍需按模型锁/资源队列安全等待。20 ms PCM 持续接收，不会因为等待模型而停止。

新增测试确认 1 秒 controller 即提交任务，以及 0.5/1/1.5/2 秒首窗下不同边界的逐样本长度、覆盖与拼接；本轮新增测试共 22 项通过，原工程 31 项通过。

较短首窗会改变双向 DAE 的上下文边界，不可宣称与 3 秒窗口波形等价。因此只复用同一条真实 PCM 长命令检查实际入队/启动时刻、完整文本及总延迟，结果存放于 `output/early_first_window/`。本节之后的测量才代表 1 秒首窗，前文 9.967 秒对应旧 3 秒首窗。

### 14.1 1 秒首窗实际验证

同一条音频，在当前常驻服务中完成首轮与一次热态重放，完整文本均正确。

| 指标 | 3 秒首窗此前记录 | 1 秒首窗热态本次记录 |
|---|---:|---:|
| Target 分段开始 | 2.82 s | 2.82 s |
| 首窗任务提交/开始 | 约 5.82 s | 约 3.82 s |
| endpoint 到客户端结果 | 9.267 s | 7.844 s |
| 最后语音到客户端结果 | 9.967 s | 8.544 s |
| DAE 收尾等待 | 3.637 s | 2.371 s |

这证明早首窗已实际生效，而不只是修改参数：首窗在 Target 分段开始约 1 秒后进入调度，提前约 2 秒；共享 DAE 模型锁等资源等待仍包含在任务 wall time 中，不能把任务开始当作首个 NPU kernel 开始。

本次第一窗 `[0,16000)`，后续尾窗 `[13600,56000)`，没有遗漏或重叠重复的输出样本。最终文本仍为 `打开客厅的空调打开客厅的空调`。这只是相同样例的记录对比，不能据此证明不同长度与噪声场景普遍提速、或缩短双向上下文全面无损。

**首轮也必须保留**：新增配置第一次请求的 endpoint 到结果为 12.793 s，随后热态重放为 7.844 s。首轮明显较慢，原因未做独立归因，不能把它全部归于编译。当前启动 warmup 尚未证明覆盖新增首窗/尾窗的所有执行条件，这是下一项明确待核查的问题，不能只呈现热态数字。

当前常驻服务 PID **73357**，使用 1 秒首窗。原始记录与时间线：

- [首轮记录](output/early_first_window/result.json)
- [热态记录](output/early_first_window/result_hot.json)
- [汇总](output/early_first_window/summary.json)
- [热态时间线](output/early_first_window/timeline.svg)

此前 PID 64028 的 3 秒首窗服务已停止。需要回退时使用 `--stream-first-chunk-seconds 3.0`；普通 baseline 的默认窗口仍保持原配置，并行 profile 的默认首窗改为 1 秒。
