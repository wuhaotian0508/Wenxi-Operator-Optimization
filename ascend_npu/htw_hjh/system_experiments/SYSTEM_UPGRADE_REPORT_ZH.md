# F210 系统性能提升：实际证据报告

生成时间（UTC）：2026-11-17T08:07:07+00:00

本报告只读取已经保存的 JSON/Trace，不启动模型或推理。基线是**本轮已经接入 caibinghao Nano Full 的系统**，不是更早的未优化 Nano；所有缺失测量明确保留，随结果补齐可重新生成。

## 测量边界与质量约束

- 真实 PCM：16kHz / mono / PCM16 / 20ms；真实 Nano CTC；本轮长度样例使用 energy VAD，连续700ms静音自动endpoint，无 stop/flush 标注截断。
- 源 Target 为完整同一句重复1/2/4次、间隔200ms，长度1.54/3.28/6.76秒；这是控制长度实验，不是自然多说话人完整质量集。
- Nano Full保留F210 merged LoRA、beam=4、原精度、shared beam/prepack与max_new_tokens=64；Presence五特征和阈值0.59保持。
- Gate是业务结果可返回的时刻；完全收尾包含必要边界同步与后台任务drain，二者分开。UI实际绘制尚未测。
- 正常策略对照固定CPU前端RNG并在全部后台任务结束后恢复，生产dither仍为1；没有改变生产前端质量设置。

## 最终筛选结果与可回退入口

已选择一个独立、可回退的系统preset：**Nano Full + 2秒首窗 + FP32 temporal 128/192/256（384回退）+ B Final冻结预取 + stage_aware单NPU worker**。endpoint冻结关闭，默认质量配置保留。

| Target秒 | 本轮基线n=1 | 候选两次原始秒 | 候选mean n=2 | 减少秒 | 减少比例 |
| --- | --- | --- | --- | --- | --- |
| 1.54 | 7.220 | 5.089 / 5.330 | 5.210 | 2.011 | 27.8% |
| 3.28 | 7.529 | 7.154 / 7.222 | 7.188 | 0.341 | 4.5% |
| 6.76 | 13.423 | 11.430 / 11.527 | 11.479 | 1.944 | 14.5% |

上述结果是Endpoint到客户端，最后有效语音到客户端还需加700ms静音确认。每长度baseline只有1次、优化只有2次，均为同句控制输入，不能当生产mean/p95或泛化质量保证。

| 样例 | n | DAE路径 | DAE mean | Presence mean | Nano剩余 mean | 其他边界mean | 服务Endpoint mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| phrase_x1 | 2 | Full DAE | 2.083 | 1.205 | 1.894 | 0.022 | 5.204 |
| phrase_x2 | 2 | 流式收尾等待 | 2.168 | 2.215 | 2.639 | 0.155 | 7.178 |
| phrase_x4 | 2 | 流式收尾等待 | 2.760 | 3.574 | 4.976 | 0.162 | 11.471 |

短句真实Command DAE约2.083s，而不是controller的0.0005s；中、长句的DAE列包含未完窗口与尾窗等待。CPU音频准备与Presence重叠，不再单独累加。服务与客户端计时边界不同，毫秒级差额不冒充UI耗时。

CPU回归：**84项，passed=True**。测试常驻服务已停止：`True`。

启动新preset：

```bash
bash asr_system/run_system_optimized.sh
```

回退到原caibinghao Nano并行入口（旧脚本保持不变）：

```bash
env -u TSASR_LSTM_MANIFEST -u TSASR_PRESENCE_FREEZE_AT_ENDPOINT \
    -u TSASR_PRESENCE_FREEZE_AT_B_FINAL bash asr_system/run_caibinghao_nano.sh
```

Enrollment就绪相对endpoint，负数代表已经提前完成：

| 样例 | Cue ready | A ready | 最晚Reference ready |
| --- | --- | --- | --- |
| phrase_x1 | -2.996 | -1.219 | -0.665 |
| phrase_x2 | -4.828 | -3.070 | -2.534 |
| phrase_x4 | -8.298 | -6.540 | -5.973 |

三档参考信息在endpoint前均已完成；Command DAE的数据依赖仍是原始E_norm+cue+Target，未等待A/reference。

[长样例优化前Gantt（按Session过滤）](output/system_upgrade_20261117/before.svg)

[长样例优化后Gantt（按Session过滤）](output/system_upgrade_20261117/after.svg)

两轮证据：[stage_lengths](output/system_upgrade_20261117/stage_lengths/results.json)、[stage_confirmation](output/system_upgrade_20261117/stage_confirmation/results.json)；[最终汇总](output/system_upgrade_20261117/final_summary.json)。

配置来源：[experiment_manifest.json](output/system_upgrade_20261117/experiment_manifest.json)


## 完整真实Session依赖DAG

```mermaid
flowchart TD
W[wake_segment_ready] --> C[Nano CTC]
W --> E[原始Enrollment归一化 E_norm]
K[预设唤醒词文本] --> Q[KCE cue_ready]
E --> Q
C --> V{wake_verified}
V -->|通过| A[Enrollment DAE: A_ready]
V -->|不通过| X[取消本Session推测任务]
E --> A
Q --> A
A --> RC[CAM reference ready]
A --> RR[ReDim reference ready]
A --> RP[Persona reference ready]
T[Target PCM: RingBuffer与VAD持续输入] --> D[Command DAE合法窗口]
E --> D
Q --> D
D --> S[稳定B前缀]
S --> CC[CAM target cache]
S --> CR[ReDim target cache]
T --> EP[command_endpoint_ready]
EP --> TAIL[不可提前的尾窗DAE]
E --> TAIL
Q --> TAIL
TAIL --> ST[Stitch完整B]
D --> ST
ST --> BF[command_B_final_ready]
BF --> CPU[Nano CPU准备 stage_aware]
BF --> P[完整Presence五特征]
T --> P
RC --> P
RR --> P
RP --> P
CC --> P
CR --> P
P --> PD{0.59最终决策}
BF --> N1[eager: Nano完整转写独立启动]
CPU --> N2[stage_aware: Nano Encoder与Adaptor与原HF beam4]
PD -->|接受| N2
N1 --> G[Result Gate: 接受加文本ready才返回;拒绝立即NULL]
N2 --> G
PD --> G
G --> OUT[已验证文本或字符串NULL]
```

eager与stage_aware是互斥配置分支，不会同时跑两次Nano。Command DAE没有A或Reference输入边；A/reference的资源排队不是模型数据屏障。CTC与KCE逻辑独立可推测就绪，但最终preset单NPU队列并不声称两者Kernel物理并行。
Presence拒识无需等待Nano文本或CPU后台任务结束；所有缓存、Prepared包和结果按Session隔离。语音接收/VAD不等待模型推理；当前仍对原始混合音频做静音endpoint，目标人停而干扰人继续说的目标级endpoint尚未验证。


## 本轮真实三长度基线

本表使用独立采集时钟的客户端结果时间；单位为秒。各长度是单次控制样例，不是多样本平均。

| 样例 | 源 Target 长度 | B 长度 | 静音确认 | Endpoint→Client | 最后语音→Client | 文本匹配 |
| --- | --- | --- | --- | --- | --- | --- |
| phrase_x1 | 1.540 | 1.760 | 0.700 | 7.220 | 7.920 | 是 |
| phrase_x2 | 3.280 | 3.500 | 0.700 | 7.529 | 8.229 | 是 |
| phrase_x4 | 6.760 | 6.980 | 0.700 | 13.423 | 14.123 | 是 |

源 Target 长度包含句内停顿，B 还可能包含 VAD 前滚和保留的末尾静音；二者不能混用。UI 绘制耗时尚未测。

| 样例 | DAE路径 | DAE剩余/完整成本 | Endpoint→B Ready | Presence wall | Nano CPU前移 | Nano wall | B Ready→Gate | 服务Endpoint→结果 | P/N Host 重叠 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| phrase_x1 | 流式未完窗口/尾窗等待 | 3.909 | 3.933 | 1.962 | 尚未测 | 2.888 | 3.278 | 7.211 | 1.699 |
| phrase_x2 | 流式未完窗口/尾窗等待 | 2.287 | 2.310 | 3.383 | 尚未测 | 4.964 | 5.210 | 7.520 | 3.204 |
| phrase_x4 | 流式未完窗口/尾窗等待 | 5.288 | 5.324 | 4.570 | 尚未测 | 7.603 | 8.095 | 13.419 | 4.163 |

短句不足首窗时采用Full DAE fallback，其真实成本取extract.command_dae_seconds；stream_finish约0.0005s只表示controller返回None，绝不是DAE近零。流式列是尚未完成窗口/尾窗的等待。Presence/Nano并发时不能相加，stage_aware的CPU准备已隐藏于Presence。Host重叠不是纯Kernel重叠。

| 样例 | Persona | CAM++ | ReDimNet | cache hits | cache misses |
| --- | --- | --- | --- | --- | --- |
| phrase_x1 | 0.210 | 1.158 | 0.593 | 3 | 4 |
| phrase_x2 | 0.267 | 1.385 | 1.730 | 3 | 13 |
| phrase_x4 | 0.639 | 1.736 | 2.194 | 19 | 15 |

实际 DAE 窗口：

| 样例 | 窗 | Target samples | 输入秒 | 新增秒 | 窗口 wall | 类型 |
| --- | --- | --- | --- | --- | --- | --- |
| phrase_x1 | 1 | [0,16000) | 1.000 | 1.000 | 3.084 | 完整/首窗 |
| phrase_x1 | 2 | [13600,28160) | 0.910 | 0.760 | 2.158 | tail |
| phrase_x2 | 1 | [0,16000) | 1.000 | 1.000 | 2.904 | 完整/首窗 |
| phrase_x2 | 2 | [13600,56000) | 2.650 | 2.500 | 2.249 | tail |
| phrase_x4 | 1 | [0,16000) | 1.000 | 1.000 | 2.856 | 完整/首窗 |
| phrase_x4 | 2 | [13600,61600) | 3.000 | 2.850 | 2.352 | 完整/首窗 |
| phrase_x4 | 3 | [59200,107200) | 3.000 | 2.850 | 2.815 | 完整/首窗 |
| phrase_x4 | 4 | [104800,111680) | 0.430 | 0.280 | 3.296 | tail |

| 样例 | 采集最大迟到ms | 积压帧数 | 传输最大lag ms | NPU allocated MiB | NPU高水位MiB | 进程RSS高水位MiB |
| --- | --- | --- | --- | --- | --- | --- |
| phrase_x1 | 2.431 | 4 | 89.637 | 2331.8 | 2866.4 | 10025.0 |
| phrase_x2 | 0.446 | 1 | 2.653 | 2332.0 | 2866.4 | 10025.0 |
| phrase_x4 | 8.517 | 1 | 7.063 | 2331.8 | 2866.4 | 10025.0 |

PCM内存高水位可能包含启动/warmup及前面请求，不是单条独占峰值；CPU/NPU统一内存不能简单相加。采集时钟与传输积压分别统计，没有把变慢的音频发送当成推理加速。

本次配置：

```json
{
  "mode": "streaming",
  "scheduler_policy": "eager_speculative",
  "max_npu_concurrency": 2,
  "reuse_dae_cue": true,
  "presence_precompute": true,
  "speculative_enrollment": true,
  "endpoint_dae_prefetch": false,
  "stream_first_chunk_seconds": 1.0
}
```

当前有效结果 3/3；有参考文字的样例 CER=0.00%（0/49 个参考字符）。正样例拒识 0/3。这些是该小样本的观测，不能代表生产 CER/FRR，FAR 需另看真实负样本。

证据：[results.json](output/system_upgrade_20261117/baseline_lengths/results.json)


## 同 B 的六策略热态筛选

固定同一 B、References 和受控的三个 CAM++ completed Future；模型为本轮 Nano Full、beam=4、阈值0.59。仅统计 normal rows，排除 warmup 和独立 DeviceProfile 诊断。

| 策略 | n | Gate mean | p50 | 样本p95 | 完全收尾 mean | Gate后收尾 mean | 实际NPU workers |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nano_solo | 3 | 2.969 | 2.822 | 3.342 | 2.969 | 0.000 | 2 |
| presence_solo | 3 | 2.092 | 2.105 | 2.111 | 2.093 | 0.000 | 2 |
| presence_first | 3 | 5.082 | 5.104 | 5.186 | 5.082 | 0.000 | 2 |
| nano_first | 3 | 5.048 | 5.070 | 5.094 | 5.049 | 0.000 | 2 |
| eager_speculative | 3 | 5.042 | 5.060 | 5.088 | 5.042 | 0.000 | 2 |
| stage_aware | 3 | 4.976 | 4.984 | 5.004 | 4.976 | 0.000 | 1 |

上述 n=3（或当前实际数量）仅作策略筛选，样本 p95 是线性插值结果，不是生产尾延迟。solo 两行是组件单独计时，不是完整业务结果；其余策略从 B Ready 附近开始，不含前置 DAE、endpoint 静音和客户端传输。

| 策略 | Presence mean | Nano CPU预备 mean | Nano剩余/转写 mean | runtime总计 mean | Gate进程CPU秒 | NPU peak MiB | 接受数 | 拒识数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nano_solo | 尚未测 | 尚未测 | 尚未测 | 尚未测 | 3.053 | 2362.1 | 0 | 0 |
| presence_solo | 尚未测 | 尚未测 | 尚未测 | 尚未测 | 0.728 | 2574.6 | 3 | 0 |
| presence_first | 2.286 | 尚未测 | 2.792 | 5.082 | 4.088 | 2574.6 | 3 | 0 |
| nano_first | 2.199 | 尚未测 | 2.845 | 5.048 | 4.107 | 2574.6 | 3 | 0 |
| eager_speculative | 3.302 | 尚未测 | 5.038 | 5.042 | 4.253 | 2574.6 | 3 | 0 |
| stage_aware | 2.218 | 0.071 | 2.755 | 4.976 | 4.024 | 2574.6 | 3 | 0 |

stage_aware 的 Nano 列已经不含前移的 CPU 准备；其他策略通常是完整 `_transcribe`。不能把这些列当成完全相同的算子范围。Gate 返回后同步/后台 drain 单独统计；负样本不为后台 Nano 或 CPU 收尾延迟 NULL。

CPU 前移质量对照：

| 检查 | 结果 |
| --- | --- |
| prompt_embeds | exact通过 |
| attention_mask | exact通过 |
| source_ids | exact通过 |
| prefill_last_logits | exact通过 |
| raw_token_ids | exact通过 |
| text | exact通过 |

原始文本：`打开客厅的空调打开客厅的空调`；CPU 预备文本：`打开客厅的空调打开客厅的空调`。

证据：[results.json](output/system_upgrade_20261117/strategies_final/results.json)

## Stage-aware 的实际依赖与能力边界

```mermaid
flowchart LR
B[完整 B Ready] --> C[Nano CPU: prompt / load / Fbank / CPU batch]
B --> P[Presence: 五特征与0.59门控]
C --> N[Nano 原Encoder / Adaptor / HF beam4生成]
P -->|接受| N
P -->|拒绝| R[立即 NULL; CPU后台安全结束]
N --> G[已通过Presence的文本]
```

CPU准备复用真实 data_template/data_load_speech，随后仍调用安装版 inference_prepare，未复制 Encoder/Adaptor/HF search。Prepared包按Session/模型/文件/前端配置校验，单次消费。该模式实际强制单NPU worker，重阶段互斥。相对presence_first，纯CPU前移的收益上限仅为被隐藏的CPU准备；不能预先承诺秒级收益。

## 真实设备任务与同步来源

### strategies_final 的独立诊断

采集success=`False`，正时长设备任务证据=`False`。诊断请求wall=6.165s，未混入 normal mean/p50/p95。

已有raw文件的最新离线解析：success=`False`，native exit=`0`，解析wall=27.008s；没有重采或加载模型。进程exit0不代表SDK导出了有效设备任务，Stream/物理重叠未知保持未知，不写成0。

最新解析证据：[offline_analysis_manifest.json](output/system_upgrade_20261117/strategies_final/device/eager_speculative_47b1273d313a4998b152fccbc1524a52/offline_analysis_manifest.json)、[device_task_analysis.json](output/system_upgrade_20261117/strategies_final/device/eager_speculative_47b1273d313a4998b152fccbc1524a52/device_task_analysis.json)

可靠 Stream ID / 物理重叠区间尚未取得。

对已有同步 API 的观测（没有删除或额外逐 token 同步）：

| 同步API | 直接来源 | 次数 | Host API累计wall秒 |
| --- | --- | --- | --- |
| raw_acl_stream_sync | presence | 3 | 1.470 |
| torch_device_sync | pair边界/未归属 | 1 | 0.000 |
| torch_device_sync | presence | 3 | 0.002 |

设备证据限制：`No positive-duration device kernel/task evidence; CPU/ACL API ranges alone do not prove collection.`。

设备任务求和可重叠，不能与区间 union 相加；CSV/Trace 是同一任务的不同视图，也不能相加。类别未知保持 Unknown，不根据 MatMul 名称猜引擎。跨 Stream 活动重叠不能自动归因于 Nano/Presence 的有效并行。Host 同步调用包含等待之前的计算与复制，并非可直接删除的纯冗余。

证据：[device_profile_result.json](output/system_upgrade_20261117/strategies_final/device_profile_result.json)


## 短 LSTM bucket：数值与部署边界

诊断状态：`passed`；baseline恢复：`True`；pool未替换：`True`。

| 模块 | 实际帧 | 候选容量 | 原384同步wall | 候选同步wall | 最大绝对误差 | 判定 |
| --- | --- | --- | --- | --- | --- | --- |
| separator.separation.0.band_rnn.rnn | 126 | 128 | 0.151 | 0.057 | 0.000000 | 通过 |
| separator.separation.0.band_rnn.rnn | 188 | 192 | 0.150 | 0.089 | 0.000000 | 通过 |
| separator.separation.0.band_rnn.rnn | 251 | 256 | 0.153 | 0.128 | 0.000000 | 通过 |
| separator.separation.1.band_rnn.rnn | 126 | 128 | 0.152 | 0.054 | 0.000000 | 通过 |
| separator.separation.1.band_rnn.rnn | 188 | 192 | 0.151 | 0.082 | 0.000000 | 通过 |
| separator.separation.1.band_rnn.rnn | 251 | 256 | 0.152 | 0.110 | 0.000000 | 通过 |
| separator.separation.2.band_rnn.rnn | 126 | 128 | 0.151 | 0.055 | 0.000000 | 通过 |
| separator.separation.2.band_rnn.rnn | 188 | 192 | 0.151 | 0.082 | 0.000000 | 通过 |
| separator.separation.2.band_rnn.rnn | 251 | 256 | 0.153 | 0.114 | 0.000000 | 通过 |
| separator.separation.3.band_rnn.rnn | 126 | 128 | 0.152 | 0.056 | 0.000000 | 通过 |
| separator.separation.3.band_rnn.rnn | 188 | 192 | 0.151 | 0.083 | 0.000000 | 通过 |
| separator.separation.3.band_rnn.rnn | 251 | 256 | 0.149 | 0.111 | 0.000000 | 通过 |
| separator.separation.4.band_rnn.rnn | 126 | 128 | 0.151 | 0.054 | 0.000000 | 通过 |
| separator.separation.4.band_rnn.rnn | 188 | 192 | 0.151 | 0.082 | 0.000000 | 通过 |
| separator.separation.4.band_rnn.rnn | 251 | 256 | 0.151 | 0.112 | 0.000000 | 通过 |
| separator.separation.5.band_rnn.rnn | 126 | 128 | 0.149 | 0.054 | 0.000000 | 通过 |
| separator.separation.5.band_rnn.rnn | 188 | 192 | 0.151 | 0.082 | 0.000000 | 通过 |
| separator.separation.5.band_rnn.rnn | 251 | 256 | 0.150 | 0.111 | 0.000000 | 通过 |

这是带请求边界同步的单层/原始权重数值诊断，不是完整 DAE 或实时请求热态性能。数值通过也仍需完整 DAE/Presence/ASR 验证；helper中的full_pipeline_validation_status只描述该单层诊断范围。是否已有小桶完整PCM实测，以本报告消融目录为准；实验通过不等于已自动推广为默认或完成广泛质量验证。

证据：[short_bucket_result.json](output/system_upgrade_20261117/short_bucket_result.json)

## 首窗、短bucket和freeze的系统消融

下表使用每种配置真实 PCM 的单次长度点。缺失点不作插值；不同首窗改变双向 DAE 上下文，不强制声称 B bitwise 一致。

| 配置 | 首窗s | temporal容量 | 预取冻结边界 | 策略 | 短Endpoint→Client | 中Endpoint→Client | 长Endpoint→Client | 文本匹配/有效点 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 基线 | 1.0 | 384 | endpoint freeze关 | eager_speculative | 7.220 | 7.529 | 13.423 | 3/3 |
| 仅提前freeze | 1.0 | 384 | endpoint freeze开 | eager_speculative | 6.799 | 7.388 | 13.451 | 3/3 |
| 3s首窗筛选 | 3.0 | 384 | endpoint freeze开 | eager_speculative | 5.173 | 8.218 | 12.472 | 3/3 |
| 1s+小bucket | 1.0 | 128/192/256 | endpoint freeze开 | eager_speculative | 5.524 | 7.315 | 12.684 | 3/3 |
| 2s+小bucket | 2.0 | 128/192/256 | endpoint freeze开 | eager_speculative | 5.040 | 7.682 | 11.178 | 3/3 |
| 2s+小bucket+Bfinal freeze | 2.0 | 128/192/256 | endpoint freeze关，Bfinal开 | eager_speculative | 5.049 | 7.619 | 11.850 | 3/3 |
| 前项+stage_aware | 2.0 | 128/192/256 | endpoint freeze关，Bfinal开 | stage_aware | 5.089 | 7.154 | 11.430 | 3/3 |

| 配置 | 样例 | DAE路径 | DAE剩余/完整成本 | Presence wall | Nano wall | cache hits/misses | 接受 | 输出 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 基线 | phrase_x1 | 流式未完窗口/尾窗等待 | 3.909 | 1.962 | 2.888 | 3/4 | True | 打开客厅的空调 |
| 基线 | phrase_x2 | 流式未完窗口/尾窗等待 | 2.287 | 3.383 | 4.964 | 3/13 | True | 打开客厅的空调打开客厅的空调 |
| 基线 | phrase_x4 | 流式未完窗口/尾窗等待 | 5.288 | 4.570 | 7.603 | 19/15 | True | 打开客厅的空调打开客厅的空调打开客厅的空调打开客厅的空调 |
| 仅提前freeze | phrase_x1 | 流式未完窗口/尾窗等待 | 3.697 | 1.841 | 3.070 | 0/7 | True | 打开客厅的空调 |
| 仅提前freeze | phrase_x2 | 流式未完窗口/尾窗等待 | 2.304 | 3.194 | 5.051 | 1/15 | True | 打开客厅的空调打开客厅的空调 |
| 仅提前freeze | phrase_x4 | 流式未完窗口/尾窗等待 | 3.883 | 5.687 | 9.244 | 5/29 | True | 打开客厅的空调打开客厅的空调打开客厅的空调打开客厅的空调 |
| 3s首窗筛选 | phrase_x1 | Full DAE fallback | 2.136 | 2.028 | 3.000 | 尚未测/尚未测 | True | 打开客厅的空调 |
| 3s首窗筛选 | phrase_x2 | 流式未完窗口/尾窗等待 | 3.292 | 3.041 | 4.899 | 0/16 | True | 打开客厅的空调打开客厅的空调 |
| 3s首窗筛选 | phrase_x4 | 流式未完窗口/尾窗等待 | 3.085 | 5.487 | 9.340 | 8/26 | True | 打开客厅的空调打开客厅的空调打开客厅的空调打开客厅的空调 |
| 1s+小bucket | phrase_x1 | 流式未完窗口/尾窗等待 | 2.489 | 1.985 | 3.010 | 0/7 | True | 打开客厅的空调 |
| 1s+小bucket | phrase_x2 | 流式未完窗口/尾窗等待 | 2.490 | 3.078 | 4.795 | 1/15 | True | 打开客厅的空调打开客厅的空调 |
| 1s+小bucket | phrase_x4 | 流式未完窗口/尾窗等待 | 3.416 | 5.673 | 9.232 | 5/29 | True | 打开客厅的空调打开客厅的空调打开客厅的空调打开客厅的空调 |
| 2s+小bucket | phrase_x1 | Full DAE fallback | 2.042 | 1.957 | 2.967 | 尚未测/尚未测 | True | 打开客厅的空调 |
| 2s+小bucket | phrase_x2 | 流式未完窗口/尾窗等待 | 2.250 | 3.045 | 5.396 | 2/14 | True | 打开客厅的空调打开客厅的空调 |
| 2s+小bucket | phrase_x4 | 流式未完窗口/尾窗等待 | 2.509 | 4.921 | 8.623 | 6/28 | True | 打开客厅的空调打开客厅的空调打开客厅的空调打开客厅的空调 |
| 2s+小bucket+Bfinal freeze | phrase_x1 | Full DAE fallback | 2.050 | 1.783 | 2.968 | 尚未测/尚未测 | True | 打开客厅的空调 |
| 2s+小bucket+Bfinal freeze | phrase_x2 | 流式未完窗口/尾窗等待 | 2.950 | 2.697 | 4.252 | 7/9 | True | 打开客厅的空调打开客厅的空调 |
| 2s+小bucket+Bfinal freeze | phrase_x4 | 流式未完窗口/尾窗等待 | 3.257 | 4.826 | 7.983 | 14/20 | True | 打开客厅的空调打开客厅的空调打开客厅的空调打开客厅的空调 |
| 前项+stage_aware | phrase_x1 | Full DAE fallback | 2.075 | 1.121 | 1.864 | 尚未测/尚未测 | True | 打开客厅的空调 |
| 前项+stage_aware | phrase_x2 | 流式未完窗口/尾窗等待 | 2.155 | 2.191 | 2.632 | 2/14 | True | 打开客厅的空调打开客厅的空调 |
| 前项+stage_aware | phrase_x4 | 流式未完窗口/尾窗等待 | 2.756 | 3.563 | 4.943 | 8/26 | True | 打开客厅的空调打开客厅的空调打开客厅的空调打开客厅的空调 |

freeze会减少DAE与speaker预取竞争，但也可能降低最终Presence命中率，不能只看DAE缩短就接受。单点差异同时受模型首次shape、队列和系统抖动影响；长、中、短应分别判断。上述多个配置共享Nano Full质量路径，不是再次累计Nano迁移收益。

### 同1秒首窗、同endpoint freeze，仅替换bucket的采样证据

以下为已有采样字节比较，SHA与samples摘要均一致才列为通过。它只支持这一对同窗配置，不扩展成不同首窗的波形等价承诺。

| 样例 | A samples | A结果 | B samples | B结果 |
| --- | --- | --- | --- | --- |
| phrase_x1 | 17280 | PCM byte-identical | 28160 | PCM byte-identical |
| phrase_x2 | 17280 | PCM byte-identical | 56000 | PCM byte-identical |
| phrase_x4 | 17280 | PCM byte-identical | 111680 | PCM byte-identical |

证据：[short_bucket_waveform_quality.json](output/system_upgrade_20261117/short_bucket_waveform_quality.json)

各消融原始结果：[baseline_lengths](output/system_upgrade_20261117/baseline_lengths/results.json)、[candidate_lengths](output/system_upgrade_20261117/candidate_lengths/results.json)、[window3_lengths](output/system_upgrade_20261117/window3_lengths/results.json)、[smallbucket_lengths](output/system_upgrade_20261117/smallbucket_lengths/results.json)、[smallbucket_window2_lengths](output/system_upgrade_20261117/smallbucket_window2_lengths/results.json)、[balanced_lengths](output/system_upgrade_20261117/balanced_lengths/results.json)、[stage_lengths](output/system_upgrade_20261117/stage_lengths/results.json)

## 冻结预取早筛：与本轮基线逐长度对照

| 样例 | Target秒 | 基线Endpoint→Client | 候选Endpoint→Client | 减少秒 | 减少比例 | 候选文本匹配 |
| --- | --- | --- | --- | --- | --- | --- |
| phrase_x1 | 1.540 | 7.220 | 6.799 | 0.421 | 5.8% | 是 |
| phrase_x2 | 3.280 | 7.529 | 7.388 | 0.141 | 1.9% | 是 |
| phrase_x4 | 6.760 | 13.423 | 13.451 | -0.028 | -0.2% | 是 |

每个长度各一次，按同一控制构造配对；未形成稳健的 mean/p50/p95。配置可能同时改变首窗、尾窗处理、预取边界和策略，因此这是系统组合对照，不能拆成各项独立收益相加。

## 筛选preset第一轮：逐长度对照

| 样例 | Target秒 | 基线Endpoint→Client | 候选Endpoint→Client | 减少秒 | 减少比例 | 候选文本匹配 |
| --- | --- | --- | --- | --- | --- | --- |
| phrase_x1 | 1.540 | 7.220 | 5.089 | 2.131 | 29.5% | 是 |
| phrase_x2 | 3.280 | 7.529 | 7.154 | 0.375 | 5.0% | 是 |
| phrase_x4 | 6.760 | 13.423 | 11.430 | 1.993 | 14.8% | 是 |

每个长度各一次，按同一控制构造配对；未形成稳健的 mean/p50/p95。配置可能同时改变首窗、尾窗处理、预取边界和策略，因此这是系统组合对照，不能拆成各项独立收益相加。

## 筛选preset第一轮：完整阶段详情

本表使用独立采集时钟的客户端结果时间；单位为秒。各长度是单次控制样例，不是多样本平均。

| 样例 | 源 Target 长度 | B 长度 | 静音确认 | Endpoint→Client | 最后语音→Client | 文本匹配 |
| --- | --- | --- | --- | --- | --- | --- |
| phrase_x1 | 1.540 | 尚未测 | 0.700 | 5.089 | 5.789 | 是 |
| phrase_x2 | 3.280 | 3.500 | 0.700 | 7.154 | 7.854 | 是 |
| phrase_x4 | 6.760 | 6.980 | 0.700 | 11.430 | 12.130 | 是 |

源 Target 长度包含句内停顿，B 还可能包含 VAD 前滚和保留的末尾静音；二者不能混用。UI 绘制耗时尚未测。

| 样例 | DAE路径 | DAE剩余/完整成本 | Endpoint→B Ready | Presence wall | Nano CPU前移 | Nano wall | B Ready→Gate | 服务Endpoint→结果 | P/N Host 重叠 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| phrase_x1 | Full DAE fallback | 2.075 | 2.092 | 1.121 | 0.051 | 1.864 | 2.989 | 5.081 | 0.000 |
| phrase_x2 | 流式未完窗口/尾窗等待 | 2.155 | 2.182 | 2.191 | 0.061 | 2.632 | 4.959 | 7.141 | 0.000 |
| phrase_x4 | 流式未完窗口/尾窗等待 | 2.756 | 2.785 | 3.563 | 0.116 | 4.943 | 8.637 | 11.423 | 0.000 |

短句不足首窗时采用Full DAE fallback，其真实成本取extract.command_dae_seconds；stream_finish约0.0005s只表示controller返回None，绝不是DAE近零。流式列是尚未完成窗口/尾窗的等待。Presence/Nano并发时不能相加，stage_aware的CPU准备已隐藏于Presence。Host重叠不是纯Kernel重叠。

| 样例 | Persona | CAM++ | ReDimNet | cache hits | cache misses |
| --- | --- | --- | --- | --- | --- |
| phrase_x1 | 0.138 | 0.469 | 0.513 | 尚未测 | 尚未测 |
| phrase_x2 | 0.193 | 0.491 | 1.506 | 2 | 14 |
| phrase_x4 | 0.336 | 0.707 | 2.520 | 8 | 26 |

实际 DAE 窗口：

| 样例 | 窗 | Target samples | 输入秒 | 新增秒 | 窗口 wall | 类型 |
| --- | --- | --- | --- | --- | --- | --- |
| phrase_x2 | 1 | [0,32000) | 2.000 | 2.000 | 2.050 | 完整/首窗 |
| phrase_x2 | 2 | [29600,56000) | 1.650 | 1.500 | 2.126 | tail |
| phrase_x4 | 1 | [0,32000) | 2.000 | 2.000 | 2.068 | 完整/首窗 |
| phrase_x4 | 2 | [29600,77600) | 3.000 | 2.850 | 2.826 | 完整/首窗 |
| phrase_x4 | 3 | [75200,111680) | 2.280 | 2.130 | 2.514 | tail |

| 样例 | 采集最大迟到ms | 积压帧数 | 传输最大lag ms | NPU allocated MiB | NPU高水位MiB | 进程RSS高水位MiB |
| --- | --- | --- | --- | --- | --- | --- |
| phrase_x1 | 1.284 | 1 | 1.354 | 2332.3 | 2818.2 | 10028.7 |
| phrase_x2 | 2.906 | 1 | 2.019 | 2331.9 | 2818.2 | 10028.7 |
| phrase_x4 | 1.120 | 1 | 1.680 | 2332.0 | 2818.2 | 10028.7 |

PCM内存高水位可能包含启动/warmup及前面请求，不是单条独占峰值；CPU/NPU统一内存不能简单相加。采集时钟与传输积压分别统计，没有把变慢的音频发送当成推理加速。

本次配置：

```json
{
  "mode": "streaming",
  "scheduler_policy": "stage_aware",
  "max_npu_concurrency": 1,
  "freeze_prefix_at_endpoint": false,
  "reuse_dae_cue": true,
  "presence_precompute": true,
  "speculative_enrollment": true,
  "endpoint_dae_prefetch": false,
  "stream_first_chunk_seconds": 2.0
}
```

当前有效结果 3/3；有参考文字的样例 CER=0.00%（0/49 个参考字符）。正样例拒识 0/3。这些是该小样本的观测，不能代表生产 CER/FRR，FAR 需另看真实负样本。

证据：[results.json](output/system_upgrade_20261117/stage_lengths/results.json)


## 筛选preset确认轮：完整阶段详情

本表使用独立采集时钟的客户端结果时间；单位为秒。各长度是单次控制样例，不是多样本平均。

| 样例 | 源 Target 长度 | B 长度 | 静音确认 | Endpoint→Client | 最后语音→Client | 文本匹配 |
| --- | --- | --- | --- | --- | --- | --- |
| phrase_x1 | 1.540 | 尚未测 | 0.700 | 5.330 | 6.030 | 是 |
| phrase_x2 | 3.280 | 3.500 | 0.700 | 7.222 | 7.922 | 是 |
| phrase_x4 | 6.760 | 6.980 | 0.700 | 11.527 | 12.227 | 是 |

源 Target 长度包含句内停顿，B 还可能包含 VAD 前滚和保留的末尾静音；二者不能混用。UI 绘制耗时尚未测。

| 样例 | DAE路径 | DAE剩余/完整成本 | Endpoint→B Ready | Presence wall | Nano CPU前移 | Nano wall | B Ready→Gate | 服务Endpoint→结果 | P/N Host 重叠 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| phrase_x1 | Full DAE fallback | 2.091 | 2.110 | 1.290 | 0.046 | 1.923 | 3.217 | 5.327 | 0.000 |
| phrase_x2 | 流式未完窗口/尾窗等待 | 2.182 | 2.210 | 2.239 | 0.062 | 2.646 | 5.004 | 7.214 | 0.000 |
| phrase_x4 | 流式未完窗口/尾窗等待 | 2.764 | 2.803 | 3.584 | 0.105 | 5.010 | 8.717 | 11.520 | 0.000 |

短句不足首窗时采用Full DAE fallback，其真实成本取extract.command_dae_seconds；stream_finish约0.0005s只表示controller返回None，绝不是DAE近零。流式列是尚未完成窗口/尾窗的等待。Presence/Nano并发时不能相加，stage_aware的CPU准备已隐藏于Presence。Host重叠不是纯Kernel重叠。

| 样例 | Persona | CAM++ | ReDimNet | cache hits | cache misses |
| --- | --- | --- | --- | --- | --- |
| phrase_x1 | 0.190 | 0.599 | 0.501 | 尚未测 | 尚未测 |
| phrase_x2 | 0.183 | 0.523 | 1.532 | 2 | 14 |
| phrase_x4 | 0.336 | 0.735 | 2.512 | 8 | 26 |

实际 DAE 窗口：

| 样例 | 窗 | Target samples | 输入秒 | 新增秒 | 窗口 wall | 类型 |
| --- | --- | --- | --- | --- | --- | --- |
| phrase_x2 | 1 | [0,32000) | 2.000 | 2.000 | 2.070 | 完整/首窗 |
| phrase_x2 | 2 | [29600,56000) | 1.650 | 1.500 | 2.133 | tail |
| phrase_x4 | 1 | [0,32000) | 2.000 | 2.000 | 2.056 | 完整/首窗 |
| phrase_x4 | 2 | [29600,77600) | 3.000 | 2.850 | 2.811 | 完整/首窗 |
| phrase_x4 | 3 | [75200,111680) | 2.280 | 2.130 | 2.532 | tail |

| 样例 | 采集最大迟到ms | 积压帧数 | 传输最大lag ms | NPU allocated MiB | NPU高水位MiB | 进程RSS高水位MiB |
| --- | --- | --- | --- | --- | --- | --- |
| phrase_x1 | 7.223 | 1 | 3.982 | 2332.2 | 2818.2 | 10028.7 |
| phrase_x2 | 1.122 | 1 | 2.507 | 2332.3 | 2818.2 | 10028.7 |
| phrase_x4 | 0.679 | 1 | 2.997 | 2332.0 | 2818.2 | 10028.7 |

PCM内存高水位可能包含启动/warmup及前面请求，不是单条独占峰值；CPU/NPU统一内存不能简单相加。采集时钟与传输积压分别统计，没有把变慢的音频发送当成推理加速。

本次配置：

```json
{
  "mode": "streaming",
  "scheduler_policy": "stage_aware",
  "max_npu_concurrency": 1,
  "freeze_prefix_at_endpoint": false,
  "reuse_dae_cue": true,
  "presence_precompute": true,
  "speculative_enrollment": true,
  "endpoint_dae_prefetch": false,
  "stream_first_chunk_seconds": 2.0
}
```

当前有效结果 3/3；有参考文字的样例 CER=0.00%（0/49 个参考字符）。正样例拒识 0/3。这些是该小样本的观测，不能代表生产 CER/FRR，FAR 需另看真实负样本。

证据：[results.json](output/system_upgrade_20261117/stage_confirmation/results.json)


## 早筛负样本PCM：endpoint freeze条件

| 样例 | 策略 | 真实CTC通过 | Endpoint→Client | 最后语音→Client | 接受 | 输出 | NULL无泄露 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| negative_kws_1054 | eager_speculative | True | 4.989 | 5.689 | False | NULL | 是 |
| negative_kws_1054 | stage_aware | True | 4.231 | 4.931 | False | NULL | 是 |

本组有决策的负样例误接受 0/2，调用级观察FAR=0.00%。独立负样本标识数为1，同一负样本在不同策略下的重复不冒充多个独立样本；不代表生产FAR。

证据：[results.json](output/system_upgrade_20261117/negative_pcm/results.json)

## 最终preset真实负样本：Bfinal freeze，endpoint freeze关闭

| 样例 | 策略 | 真实CTC通过 | Endpoint→Client | 最后语音→Client | 接受 | 输出 | NULL无泄露 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| negative_kws_1054 | stage_aware | True | 4.526 | 5.226 | False | NULL | 是 |

本组有决策的负样例误接受 0/1，调用级观察FAR=0.00%。独立负样本标识数为1，同一负样本在不同策略下的重复不冒充多个独立样本；不代表生产FAR。

证据：[results.json](output/system_upgrade_20261117/negative_final/results.json)

## 固定负样本 B 的调度对照

尚未测：没有该组完整结果。

## 辅助排错记录与未验证项目

前两次 strategies / strategies_verified 只有 warmup 和辅助脚本断言 `accepted transcript differs from quality baseline`，没有 normal 性能序列。该断言涉及 presence_solo 没有业务 output 的校验口径；原始CPU adapter exact检查已通过。它们保留用于排错，不列为模型性能失败，不混入本轮统计。

尚未覆盖或不能据当前小样本断言的项目：生产级p95、多自然短/中/长正负样本CER/FAR/FRR、持续干扰人讲话时目标说话人级endpoint、候选长期压力稳定性。若候选/负样本/设备/短bucket文件缺失，本报告对应节保持尚未测，不用理论估算填表。

## 原始证据索引

- [final_summary.json](output/system_upgrade_20261117/final_summary.json)
- [experiment_manifest.json](output/system_upgrade_20261117/experiment_manifest.json)
- [stage_lengths/results.json](output/system_upgrade_20261117/stage_lengths/results.json)
- [stage_confirmation/results.json](output/system_upgrade_20261117/stage_confirmation/results.json)
- [enrollment_slack.json](output/system_upgrade_20261117/enrollment_slack.json)
- [baseline_lengths/results.json](output/system_upgrade_20261117/baseline_lengths/results.json)
- [baseline_lengths/phrase_x1.trace.json](output/system_upgrade_20261117/baseline_lengths/phrase_x1.trace.json)
- [baseline_lengths/phrase_x2.trace.json](output/system_upgrade_20261117/baseline_lengths/phrase_x2.trace.json)
- [baseline_lengths/phrase_x4.trace.json](output/system_upgrade_20261117/baseline_lengths/phrase_x4.trace.json)
- [strategies_final/results.json](output/system_upgrade_20261117/strategies_final/results.json)
- [strategies_final/device_profile_result.json](output/system_upgrade_20261117/strategies_final/device_profile_result.json)
- [strategies_final/device/eager_speculative_47b1273d313a4998b152fccbc1524a52/offline_analysis_manifest.json](output/system_upgrade_20261117/strategies_final/device/eager_speculative_47b1273d313a4998b152fccbc1524a52/offline_analysis_manifest.json)
- [strategies_final/device/eager_speculative_47b1273d313a4998b152fccbc1524a52/device_task_analysis.json](output/system_upgrade_20261117/strategies_final/device/eager_speculative_47b1273d313a4998b152fccbc1524a52/device_task_analysis.json)
- [strategies_final/device/eager_speculative_47b1273d313a4998b152fccbc1524a52/host_marks.json](output/system_upgrade_20261117/strategies_final/device/eager_speculative_47b1273d313a4998b152fccbc1524a52/host_marks.json)
- [short_bucket_result.json](output/system_upgrade_20261117/short_bucket_result.json)
- [candidate_lengths/results.json](output/system_upgrade_20261117/candidate_lengths/results.json)
- [window3_lengths/results.json](output/system_upgrade_20261117/window3_lengths/results.json)
- [smallbucket_lengths/results.json](output/system_upgrade_20261117/smallbucket_lengths/results.json)
- [smallbucket_window2_lengths/results.json](output/system_upgrade_20261117/smallbucket_window2_lengths/results.json)
- [balanced_lengths/results.json](output/system_upgrade_20261117/balanced_lengths/results.json)
- [short_bucket_waveform_quality.json](output/system_upgrade_20261117/short_bucket_waveform_quality.json)
- [stage_lengths/phrase_x1.trace.json](output/system_upgrade_20261117/stage_lengths/phrase_x1.trace.json)
- [stage_lengths/phrase_x2.trace.json](output/system_upgrade_20261117/stage_lengths/phrase_x2.trace.json)
- [stage_lengths/phrase_x4.trace.json](output/system_upgrade_20261117/stage_lengths/phrase_x4.trace.json)
- [stage_confirmation/phrase_x1.trace.json](output/system_upgrade_20261117/stage_confirmation/phrase_x1.trace.json)
- [stage_confirmation/phrase_x2.trace.json](output/system_upgrade_20261117/stage_confirmation/phrase_x2.trace.json)
- [stage_confirmation/phrase_x4.trace.json](output/system_upgrade_20261117/stage_confirmation/phrase_x4.trace.json)
- [negative_pcm/results.json](output/system_upgrade_20261117/negative_pcm/results.json)
- [negative_final/results.json](output/system_upgrade_20261117/negative_final/results.json)
