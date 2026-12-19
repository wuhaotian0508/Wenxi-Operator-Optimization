# DAE 分析整理

这个文件夹整理了刘正翔 DAE 报告和 `asr_system_v1` 当前板端时间线。

## 文件

- `LIUZHENGXIANG_DAE_REPORT.md`：刘正翔原始任务完成报告；
- `timing_summary.json`：按短/中/长/负样本整理的音频长度、DAE 窗口和端到端耗时；
- `sources.md`：所有原始结果和 trace 路径。
- `audio/`：实际用于 v1 DAE 验收的 WAV，按 `short/middle/long/negative` 分类；每类包含 `a.wav`（enrollment）、`b.wav`（目标 B 参考）、`raw.wav`（混合命令）和 `wake_mix.wav`。

音频清单在 `audio/manifest.json`。这些文件总大小约 1.3 MB，采样率均为 16 kHz、单声道。

## 当前 v1 的 DAE 输入长度

| case | 命令目标长度 | B 实际长度 | DAE 窗口 |
|---|---:|---:|---|
| short | 1.54s | 1.76s | 1.76s 单窗 |
| middle | 3.28s | 3.50s | 2.00s + 1.65s，重叠 0.15s |
| long | 6.76s | 6.98s | 2.00s + 3.00s + 2.28s，重叠 0.15s |
| negative | 2.412s | 2.70s | 2.00s + 0.85s，重叠 0.15s |

## 当前 v1 实测端点到结果

正式串行时间线：

- short：4.33s；
- middle：7.28s；
- long：11.21s；
- negative：3.45s。

最快 preset 时间线：

- short：3.71s；
- middle：4.53s；
- long：6.10s；
- negative：1.96s。

注意：端点到结果时间包含 DAE 尾部、presence 和 Nano；它不等于单个 DAE kernel 时间。具体窗口执行时间要看 `service.trace.json`。

## 刘正翔优化的速度口径

- enrollment A 输入约 1.10s；热态 v1 enrollment DAE 约 0.84～1.30s；
- command DAE 短命令约 2.22s；
- 3.1～4.1s 命令约 6.2s；
- 多 bucket 后约 3.75s；
- DAE 时间轴 ×2 后约 2.3s，但存在 CER 风险；
- ×2 + mix + 192 bucket 约 1.42～1.43s；
- 流式 DAE 尾部约 2.2s。

这些历史数字来自有限板端样本，不能直接当作当前 v1 全量 DatasetA 指标。`asr_system_v1` 当前正式默认使用自己的 fast_pipeline DAE manifest；刘正翔的 `om_small` mix/192 bucket 资产尚未全部纳入默认 profile。
