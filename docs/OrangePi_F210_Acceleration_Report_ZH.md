# 香橙派 AI Pro 完整 F210 推理加速报告

日期：2026-11-08  
项目：`hejunhao/asr`  目标：Orange Pi AI Pro 20T / Ascend 310B1

## 1. 结论

本次优化针对完整 F210 路径：DAE 条件分离、目标说话人判断、Persona/CAM++/ReDimNet 存在性融合、阈值 `0.59`、Nano LoRA 和 beam=4。

在同一块板上对单条合成样例进行的历史对比结果如下。该表不是 DatasetA 泛化评测：

| 指标 | 历史基线 | 本次结果 | 变化 |
|---|---:|---:|---:|
| 完整 F210 稳态单次耗时 | 18.264 秒 | 10.376 秒 | **下降 43.2%，约 1.76 倍速** |
| 常驻助手说完到结果显示 | 8.550 秒 | 8.120 秒 | **下降 5.0%** |
| 完整 F210 首轮耗时 | 231.860 秒 | 74.851 秒 | 下降 67.7% |

稳态结果是本次最有参考价值的数据。首轮结果受 NPU 图编译、缓存和首次初始化影响，不能直接作为长期稳定提速结论。

**评测边界：** 当前 Orange Pi 工作区只有 `examples/test.jsonl` 的 1 条合成同说话人样例。下面的耗时和加速比只能用于链路冒烟、候选优化筛选和回归检查，不能代表真实数据集上的平均加速比、CER、召回率或拒识率。

目前唯一使用 DatasetA 音频得到的增量 A/B 结果，是 5 条正样本上启用 Linear cast 缓存后的 **1.65%** 耗时下降，CER 保持 `0.174312`。因此不能把单样例的 1.84 倍速写成 DatasetA 的整体加速结论。

电脑扬声器通过 USB 声卡播放、板端 USB 麦克风采集的完整实测也已通过：

- 唤醒词识别：`你好科目`，命中配置的唤醒别名；
- 指令识别：`打开客厅的空调`；
- F210 推理耗时：7.081 秒；
- 说完到结果显示：7.838 秒。

## 2. 实验环境

- 硬件：Orange Pi AI Pro 20T，Ascend 310B1，4 核 ARM64 CPU，约 23 GiB 内存；
- 系统：Ubuntu 22.04.3；
- CANN：8.5.0；
- PyTorch：2.6.0+cpu；
- torch-npu：2.6.0；
- F210：DAE + Persona/CAM++/ReDimNet + Nano LoRA + beam=4；
- 测试输入：`examples/wake.wav`、`examples/command.wav`；
- NPU 后端：已验证 LSTM OM 和 ReDimNet OM；
- 常用线程：`OMP_NUM_THREADS=2`、`OPENBLAS_NUM_THREADS=1`、interop threads=1。

## 3. 已实施的优化

### 3.1 运行 profile 和资源预检

新增 [orangepi_f210.json](</home/HwHiAiUser/work/hejunhao/asr/config/orangepi_f210.json:1>)，集中固定：

- LSTM 和 ReDimNet OM manifest；
- presence enrollment 预取；
- DAE 加载模式；
- CPU 线程和 interop 线程；
- 可用内存和磁盘门限；
- NPU 健康检查要求。

[run_test.py](</home/HwHiAiUser/work/hejunhao/asr/run_test.py:173>) 新增：

- 模型资产和 OM manifest 预检；
- `npu-smi` 健康状态读取；
- 可用内存、磁盘、RSS、swap 和缺页统计；
- 原子写入结果文件，避免失败后残留旧结果；
- `--preflight-only` 和运行 profile 参数。

助手启动脚本默认执行严格预检，避免在资源不满足时误采集性能结果。

### 3.2 WavLM enrollment 特征缓存

在 enrollment 预取阶段提前计算并缓存 WavLM enrollment features，命令阶段复用缓存，减少重复的 WavLM 前端计算。

异步 NPU 场景增加了同步边界，只有相关 NPU kernel 完成后才发布缓存，避免出现缓存特征与参考结果不一致的问题。

新增等价性测试验证了：

- 缓存和非缓存输出一致；
- enrollment 预取不会改变随机状态；
- 预取结果只消费一次；
- 音频哈希变化时不会错误复用旧缓存。

### 3.3 DAE mmap 加载开关

DAE 权重现在支持：

```text
TSASR_DAE_LOAD_MODE=standard
TSASR_DAE_LOAD_MODE=mmap
```

权重加载冒烟测试结果：

| 模式 | 权重张量数量 | 加载时间 |
|---|---:|---:|
| standard | 1063 | 0.709 秒 |
| mmap | 1063 | 0.311 秒 |

mmap 目前保留为实验开关，尚未直接改成默认值，因为还需要完整数据集上的数值、峰值内存和端到端耗时对照。

### 3.4 临时文件和运行时缓存

中间 PCM 文件默认写入 `/dev/shm/tsasr-f210`，CANN op cache 可写入 `/dev/shm/tsasr-op-cache`，减少系统盘写入和临时文件 I/O。

## 4. 完整 F210 基准对比

历史基线记录在原有 [npu_full_chain.json](</home/HwHiAiUser/work/hejunhao/asr/output/f210/npu_full_chain.json:1>)，本次记录在 [npu_full_chain_current.json](</home/HwHiAiUser/work/hejunhao/asr/output/f210/npu_full_chain_current.json:1>)。

### 4.1 端到端耗时

| 轮次 | 历史基线 | 本次结果 |
|---|---:|---:|
| 首轮 | 231.860 秒 | 74.851 秒 |
| 第二轮 | 18.264 秒 | 10.376 秒 |

稳态提速计算：

```text
(18.264 - 10.376) / 18.264 = 43.2%
18.264 / 10.376 = 1.76
```

本次短样例输出仍为：`打开客厅的空调`，`accepted=true`。

### 4.2 阶段耗时

本次第二轮阶段耗时约为：

| 阶段 | 本次耗时 |
|---|---:|
| DAE `_extract` | 4.901 秒 |
| Persona | 0.194 秒 |
| CAM++ | 0.534 秒 |
| ReDimNet | 1.350 秒 |
| Nano beam=4 | 3.395 秒 |
| 其他融合和调度 | 约 0.002 秒 |

后续优化应优先关注 DAE、Nano beam=4 和 ReDimNet，而不是继续优化微秒级融合逻辑。

## 5. 常驻助手测试

常驻预取结果保存在 [resident_latency_current_v2.json](</home/HwHiAiUser/work/hejunhao/asr/output/f210/resident_latency_current_v2.json:1>)。

| 指标 | 历史结果 | 本次结果 |
|---|---:|---:|
| 第一次说完后耗时 | 8.491 秒 | 8.199 秒 |
| 第二次说完后耗时 | 8.608 秒 | 8.042 秒 |
| 平均 | 8.550 秒 | 8.120 秒 |

当前预取结果与对应 PCM 参考的识别文本和 presence 特征通过了严格比较。

## 6. 电脑扬声器实测

测试脚本为 [test_assistant_audio.py](</home/HwHiAiUser/work/hejunhao/asr/scripts/test_assistant_audio.py:1>)，使用：

- 播放设备：`plughw:CARD=Device,DEV=0`；
- 采集设备：板端 USB PnP Sound Device；
- 播放音量：20%；
- `wait-before-command=0`，唤醒后立即播放指令，避免扬声器尾音触发误录。

通过结果保存在 [audio_case_result_pc_speaker_20pct.json](</home/HwHiAiUser/work/hejunhao/asr/output/assistant/audio_case_result_pc_speaker_20pct.json:1>)。

本次还观察到：

- 播放音量 70% 时，麦克风能收到声音，但 CTC 唤醒候选明显失真；
- 29% 音量配合 10 秒静音窗口时，扬声器尾音触发了一次 `NULL`；
- 20% 音量、唤醒后立即播放指令时，完整链路通过。

## 7. 测试与验证

当前单元测试共 24 项，全部通过：

- beam search 适配；
- enrollment 预取和随机状态；
- WavLM enrollment 特征缓存等价性；
- Linear flatten；
- LSTM 分块和 OM 相关逻辑；
- NPU 频谱边界、GroupNorm、BatchNorm、统计池化；
- 语音助手状态机和 USB 麦克风选择。

同时完成了 Python 编译检查和 shell 语法检查。

## 8. 当前限制

正式生产门禁目前仍未全部通过：

- `npu-smi` 健康状态显示 `Alarm`，错误码为 `80E3A203`、`80F18003`；
- 根分区剩余空间约 386 MB，低于 profile 要求的 2 GB；
- 当前完整 F210 对比主要使用短合成样例，尚未完成真实数据集 CER/RR 对比；
- 首轮耗时受 CANN 编译和缓存影响，不能作为稳定 RTF；
- 当前结果证明了板端链路可运行和短样例提速，不能直接推断所有音频长度和真实噪声环境都获得相同收益。

因此，当前报告中的 43.2% 应表述为：**在本板、当前 OM 配置、短样例和稳态条件下测得的完整 F210 单次耗时下降比例**。

## 9. 复现命令

### 严格预检

```bash
cd /home/HwHiAiUser/work/hejunhao/asr
PYTHONPATH="$PWD/src" TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  .venv/bin/python run_test.py \
  --data-root examples \
  --test-json examples/test.jsonl \
  --model-path model \
  --device npu:0 \
  --runtime-profile config/orangepi_f210.json \
  --output output/orangepi-preflight.json \
  --preflight-only
```

### 完整 F210 基准

```bash
cd /home/HwHiAiUser/work/hejunhao/asr
source /usr/local/Ascend/cann/set_env.sh
export PYTHONPATH="$PWD/src:$PYTHONPATH"
export NLTK_DATA="$PWD/model/nltk_data"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export TSASR_OP_CACHE=/dev/shm/tsasr-op-cache
export TSASR_SCRATCH_DIR=/dev/shm/tsasr-f210
export TSASR_PREFETCH_PRESENCE=1
export TSASR_REDIM_MANIFEST="$PWD/output/f210/redim/manifest.json"
export TSASR_LSTM_MANIFEST="$PWD/output/f210/lstm_manifest_tensor.json"
mkdir -p "$TSASR_OP_CACHE" "$TSASR_SCRATCH_DIR"

.venv/bin/python scripts/benchmark_f210_full.py \
  --device npu:0 \
  --lstm-backend om \
  --lstm-manifest output/f210/lstm_manifest_tensor.json \
  --runs 2 \
  --output output/f210/npu_full_chain_current.json
```

### 电脑扬声器到板端麦克风

启动助手时使用 `--display oled`，然后另开终端播放：

```bash
cd /home/HwHiAiUser/work/hejunhao/asr
amixer -c 1 set PCM 20%
.venv/bin/python scripts/test_assistant_audio.py \
  --play-device plughw:CARD=Device,DEV=0 \
  --wait-before-command 0 \
  --timeout 90 \
  --output output/assistant/audio_case_result_pc_speaker.json
```

## 10. 候选优化 A/B 实验

为避免只根据历史结果判断，使用同一块板、同一输入、同一 OM manifest 和 2 个 CPU 线程重新比较了当前候选。完整实验汇总保存在 [candidate_summary_current.json](</home/HwHiAiUser/work/hejunhao/asr/output/f210/experiments/candidate_summary_current.json:1>)。

| 候选 | 对照结果 | 实验结论 |
|---|---|---|
| presence enrollment 预取 | 7.662 秒 → 7.410 秒 | 稳态下降 3.3%，文本一致，当前严格等价候选中效果最好 |
| DAE mmap | 稳态 10.376 秒 → 10.626 秒 | 稳态慢 2.4%；冷启动较短，但不建议作为默认稳态配置 |
| Nano 投影打包 | 历史 `command_speedup=0.986` | 约慢 1.4%，保持原始投影路径 |

因此当前默认应保持：presence 预取开启、DAE standard、Nano 原始投影。mmap 只适合作为启动时间或内存峰值实验开关。

### 10.1 DAE NPU profile 与 Linear cast 缓存实验

NPU profile 发现 DAE `_extract` 中存在大量重复的 FP32→FP16 cast：

| 指标 | 原始路径 | cast 缓存开关 |
|---|---:|---:|
| `aclnnCast` 次数 | 1868 | 1252 |
| cast kernel 累计时间 | 187.2 ms | 139.2 ms |
| DAE profile 轮次总耗时 | 42.99 秒 | 39.39 秒 |
| 完整 F210 稳态平均 | 10.000 秒 | 9.938 秒 |

新增实验开关为 `TSASR_CACHE_LINEAR_CASTS=1`。完整 F210 稳态只下降约 0.6%，且目前只使用短样例验证，因此该开关默认关闭。profile 结果说明后续更值得优化的是 LSTM OM 的输入格式、TransData 和 cast 的整体融合，而不是单独缓存 Linear 权重。

详细记录见 [linear_cast_cache_experiment.json](</home/HwHiAiUser/work/hejunhao/asr/output/f210/experiments/linear_cast_cache_experiment.json:1>)。

### 10.2 DatasetA 五条真实样本方向性 A/B

从 `/home/HwHiAiUser/work/datasetA.zip` 的 `pos.jsonl` 中抽取了 id `0、1、20、32、110` 五条正样本，覆盖中文/英文唤醒词、短指令、长指令和中英文混合指令。

| 指标 | baseline | candidate（Linear cast 缓存） |
|---|---:|---:|
| 总推理耗时 | 152.289 秒 | 149.773 秒 |
| 平均每条 | 30.458 秒 | 29.955 秒 |
| final CER | 0.174312 | 0.174312 |

五条样本的逐条输出和 CER 完全一致，candidate 总耗时下降约 1.65%。其中 id 20 和 id 110 是长指令，CER 分别为 `0.600000` 和 `0.111111`；该结果属于五条样本的方向性验证，不能替代完整 DatasetA 评测。

详细结果见 [DatasetA 五条样本摘要](</home/HwHiAiUser/work/hejunhao/asr/output/f210/experiments/datasetA_5/summary.json:1>)。

### 10.3 DatasetA 二十条真实样本方向性 A/B

进一步从 `pos.jsonl` 抽取 20 条正样本，包含短指令、长指令、中文/英文唤醒词和不同内容类型。结果如下：

| 指标 | baseline | candidate（Linear cast 缓存） |
|---|---:|---:|
| 总推理耗时 | 347.514 秒 | 320.922 秒 |
| 平均每条 | 17.376 秒 | 16.046 秒 |
| final CER | 0.195349 | 0.181395 |
| 文本完全一致 | - | 18/20（90%） |

candidate 总耗时下降 **7.65%**，但有 2 条文本发生变化（id 9、110）。candidate 的总 CER 恰好更低，不能据此证明 cast 缓存严格等价；当前仍不应把 `TSASR_CACHE_LINEAR_CASTS=1` 作为默认配置。这个结果比五条样本更有参考价值，但仍属于小样本方向性验证，不能替代完整 DatasetA。

详细结果见 [DatasetA 二十条样本摘要](</home/HwHiAiUser/work/hejunhao/asr/output/f210/experiments/datasetA_20/summary.json:1>)。

### 10.4 组合配置对比

在同一批 20 条正样本上比较了主要组合。之前的总耗时包含每个进程的第一个请求；该请求仍可能包含首次 shape/图缓存建立，因此部署性能应看后续热请求。

说明：`run_test.py` 的离线逐条推理不会调用 resident assistant 的 `prepare_enrollment`，所以这组 20 条数据主要比较 `standard/mmap` 和 cast 缓存；presence 预取的收益应以常驻助手 A/B 结果为准。

| 配置 | 总耗时 | 平均每条 | final CER | 文本一致率 |
|---|---:|---:|---:|---:|
| standard + presence 预取 + cast 关闭 | 347.514 秒 | 17.376 秒 | 0.195349 | 100% |
| **standard + presence 预取 + cast 开启** | **320.922 秒** | **16.046 秒** | 0.181395 | 90% |
| mmap + presence 预取 + cast 关闭 | 323.438 秒 | 16.172 秒 | 0.106977 | 85% |
| mmap + presence 预取 + cast 开启 | 324.512 秒 | 16.226 秒 | 0.176744 | 90% |

另外在 10 条 `neg` 样本上，standard + presence 预取 + cast 开启与关闭的误接受样本完全相同，都是 2 条。组合摘要见 [datasetA_combination_summary.json](</home/HwHiAiUser/work/hejunhao/asr/output/f210/experiments/datasetA_combination_summary.json:1>)。

当前选择：

- 严格等价默认：`standard + presence 预取 + cast 关闭`；
- 速度候选：`standard + presence 预取 + cast 开启`；
- mmap 不选为默认，因为文本一致率更低，且稳态没有超过 standard。

cast 缓存虽然在 20 条正样本上最快，但改变了 2 条文本，因此仍需更大样本确认后才能合入默认。

把第一个请求单独列出后，20 条样本的热请求结果如下：

| 指标 | standard + cast 关闭 | standard + cast 开启 |
|---|---:|---:|
| 第一个请求 | 80.525 秒 | 57.814 秒 |
| 后续 19 条平均 | 14.052 秒 | 13.848 秒 |
| 后续 19 条中位数 | 11.227 秒 | 11.103 秒 |
| 热请求平均下降 | - | **1.45%** |

因此 20 条总耗时下降 7.65% 主要包含首请求差异；对服务已经启动、模型已经加载并完成预热的部署场景，当前 cast 缓存的可靠增量应按约 1.45% 估计。详细统计见 [hot_metrics_summary.json](</home/HwHiAiUser/work/hejunhao/asr/output/f210/experiments/datasetA_20/hot_metrics_summary.json:1>)。

### 10.5 Resident 热请求组合测试

这组测试启动 resident F210 backend，完成固定 warmup，再对 20 条 DatasetA 音频执行 enrollment 预取和模拟录音重叠，只统计用户说完后的请求时间。

| 配置 | 热请求平均 | 中位数 | p95 |
|---|---:|---:|---:|
| standard + presence 预取 + cast 关闭 | 11.899 秒、12.247 秒（两次） | 8.848、9.094 秒 | 25.489、26.302 秒 |
| standard + presence 预取关闭 + cast 关闭 | 12.182 秒 | 9.133 秒 | 25.160 秒 |
| standard + presence 预取 + cast 开启 | 12.347 秒 | 9.238 秒 | 25.628 秒 |
| mmap + presence 预取 + cast 关闭 | **11.807 秒** | 8.931 秒 | 24.540 秒 |

本轮观测最快的是 `mmap + presence 预取 + cast 关闭`，但它只比 standard 组合的两次平均约 12.073 秒快约 2.2%，小于当前重复运行波动。稳定推荐仍为 `standard + presence 预取 + cast 关闭`；mmap 保留为启动和内存实验开关。完整组合记录见 [hot_combination_summary.json](</home/HwHiAiUser/work/hejunhao/asr/output/f210/experiments/hot/hot_combination_summary.json:1>)。

### 10.6 FP16 LSTM OM 实验

重新导出并编译了 FP16 输入/输出的 temporal 和 band LSTM OM 图，使用原始 F210 LSTM 权重在运行时转换为 FP16。单独 temporal 图校验结果：

- 形状：`batch=32, steps=384, features=128`；
- FP16 OM 平均约 0.145 秒；
- 现有 FP32 OM 平均约 0.168 秒；
- 单独图延迟下降约 13.7%；
- 最大绝对误差约 0.00072，输出有限。

接入完整 F210 后，先用一条 `examples` 短合成样例做阶段拆分；这张表是单条样例的模块耗时，不是 20 条 DatasetA 平均值：

| 配置 | 热请求平均 |
|---|---:|
| FP32 LSTM + standard + presence 预取 | 12.073 秒 |
| **FP16 LSTM + standard + presence 预取** | **11.123 秒** |

这条短样例中 FP32 LSTM 总耗时为 10.376 秒，FP16 LSTM 为 9.419 秒，下降约 **9.2%**。在 20 条 DatasetA resident 热请求上，两次 FP16 运行平均约 11.123 秒，FP32 对照平均约 12.073 秒，下降约 **7.86%**。当前对照运行的 20 条文本和平均 CER一致，但此前不同进程的长句曾出现过轻微文本差异，因此 FP16 图仍属于实验候选，需要更多正负样本和重复进程验证后再改默认 manifest。

详细记录见 [hot_fp16_lstm_summary.json](</home/HwHiAiUser/work/hejunhao/asr/output/f210/experiments/hot_fp16_lstm_summary.json:1>)。

### 10.7 KCE cue 复用实验

当前 DAE 的 enrollment 分离和 command 分离使用同一 enrollment 音频与唤醒文本，新增了实验开关 `TSASR_REUSE_DAE_CUE=1`，复用第一次分离得到的 KCE cue。

单条完整 F210 样例结果：

| 配置 | 热请求耗时 |
|---|---:|
| cue 复用关闭 | 9.895 秒 |
| cue 复用开启 | 9.755 秒 |

该样例下降约 1.41%，识别文本一致。presence 的 ReDimNet 特征出现约 `4.4e-05` 的小差异，因此还需要 DatasetA 正负样本验证后才能作为默认配置。

记录见 [cue_reuse_summary.json](</home/HwHiAiUser/work/hejunhao/asr/output/f210/experiments/cue_reuse_summary.json:1>)。

### 10.8 AscendRC Kit 算子试运行

将本地已经编译的 AscendRC Kit 临时安装到 `/dev/shm`，实际运行了 `MatmulCustom` / `asckit_matmul_f16_f32`：

- 4×8×4 示例输出与预期一致；
- 310B1 上 4 组接近 Linear 的形状均能稳定执行；
- 目前 API 使用 host pointer，会包含主机和 NPU 之间的数据搬运；
- 尚未接入 PyTorch NPU Tensor，也没有把它作为 F210 Linear 的性能结论。

因此这次证明了开源 AscendRC 算子在本板可以运行，但还不能证明替换 F210 的 `NpuLinear` 会更快。真正接入需要 C++/ACL Tensor wrapper，或注册成 torch custom op，再做端到端 A/B。

记录见 [ascendrc_kit_matmul_trial.json](</home/HwHiAiUser/work/hejunhao/asr/output/f210/experiments/ascendrc_kit_matmul_trial.json:1>)。

## 11. 后续建议

1. 先恢复至少 2 GB 系统盘空间，并处理 NPU Alarm，再采集正式成绩。
2. 使用真实目标存在/不存在音频集，对比 CER、目标说话人拒识率、p50/p95 和 RTF。
3. 对 DAE 的 `standard/mmap` 做完整端到端 A/B 测试，确认 mmap 是否成为默认配置。
4. 继续分析 DAE separator/mask、ReDimNet 和 Nano beam=4 的固定 shape OM 或 Ascend C 优化。
5. 保持 CTC、INT8、DAE 裁剪和降低 beam 为独立实验，不改变严格等价 F210 默认路径。
