# Former-Version-4 / TSASR 早间实验结果汇总（2026-09-04）

本文件作为 **Former-Version-4** 的质量与效率报告。F4 对应本轮 F210 DAE-TSASR、F211
MossFormer-TSASR 对照和 F212 阈值分析，并在实际 KCE 工程副本中启用统一算子优化配置。

## 1. 本轮覆盖范围

本报告整合 2026-09-04 早间完成的三部分工作：

1. **F210 DAE decoder 实验**：在固定 DAE command B 上比较 DAE 专用 Nano LoRA 的
   beam-1/beam-4，并与 F204B Nano adapter 对照。
2. **F211 MossFormer + Persona 实验**：在 F208 MossFormer + CLAP-IPA best + CHS +
   F204B beam-4 主链上，接入 Persona/CAM++/ReDimNet presence 分数，测试直接门控及
   legacy AND/OR 融合。
3. **F212 完整 DatasetA 阈值 oracle**：经用户明确授权，使用完整 DatasetA 穷举 F210
   单阈值及 F211 单/双阈值，计算该数据集上的理论最高综合分。

完整 DatasetA 共 1,838 条，其中 Present 1,364 条、NULL 474 条。F210/F211 的正式冻结评测
没有用 DatasetA 训练权重、选择 checkpoint、拟合融合器或调整阈值；F212 则明确使用了完整
DatasetA 搜索阈值，因此只能视为 test-set oracle，不能与冻结泛化结果混为一谈。

质量综合分统一使用：

```text
(1 - CER + RR) / 2
```

## 2. 模型结构

### 2.1 当前最佳主线：F210 DAE-TSASR

F210 不使用 MossFormer 两路分离和后续选流。唤醒文本先转为中英文音素序列，KCE 将音素和
带噪声混响的唤醒音频编码成共享的 128 维目标条件；同一个条件分别作用于唤醒音频和识别混音，
由 DAE-TSE/BSRNN 直接生成提纯唤醒 A 与目标识别音频 B。

```text
唤醒文本
   │
   ├─ 中文/英文 G2P ──► 音素ID（<sos>=71，<eos>=72）
   │                              │
唤醒音频 ──────────────────────────┼─► KCE ─► 128维目标条件 cue
   │                              │                 │
   │                              │                 ├─► DAE-TSE/BSRNN(唤醒音频)
   │                              │                 │        └─► 提纯唤醒 A
识别混音 ──────────────────────────┘                 │
                                                    └─► DAE-TSE/BSRNN(识别混音)
                                                             └─► 目标识别音频 B

提纯唤醒 A ─┬─► ReDimNet2：A 与 B 的2秒滑窗说话人相似度均值 ─────┐
            ├─► CAM++：A 与 B 的1/1.5/2秒滑窗相似度均值 ────────┤
            │                                                    ├─► 标准化+线性融合
原始识别混音 ┼────────────────────────────────────────────────────┤       └─► presence probability
目标音频 B ──┴─► WavLM Persona：raw/B逐帧分别与A匹配后池化分类 ───┘                  │
                                                                                  ├─ 低于阈值 ─► NULL
                                                                                  └─ 高于阈值
                                                                                         │
目标识别音频 B ─► FunASR-Nano-2512 + DAE LoRA + beam-4 ─► 目标文本 ◄─────────────────┘
```

当前冻结最佳 presence profile 的精确五维输入为：

```text
[redimnet_2s_mean,
 campplus_1s_mean, campplus_1.5s_mean, campplus_2s_mean,
 persona_probability]
→ 外部开发集均值/方差标准化 → Linear → sigmoid
```

F212 理论最高分使用的全多尺度 profile 则为七维：ReDimNet2 的 1/1.5/2 秒均值、CAM++ 的
1/1.5/2 秒均值和 Persona probability。

Persona 分支不是简单的整段 speaker cosine。冻结 WavLM Base+ 分别提取提纯唤醒 A、原始识别
混音和目标音频 B 的逐帧特征；对每个 command 帧计算其与 A 所有有效帧的最大余弦匹配，拼接
raw-command 与 B 两条时序分数，再经过投影、attentive statistics pooling 和 MLP，输出目标
说话人存在概率。

#### F210 权重与训练状态

“本轮状态”指 F210/F212 期间是否更新；这些 checkpoint 本身可能由提供者或项目早期训练得到。

| 模块 | checkpoint/模型 | 历史来源 | 本轮状态 |
|---|---|---|---|
| 中英文 KCE | `TSE_EXP_SIR_SNR/DAE-TSE-ASR-RR/checkpoints/kce/kce_en30_resume_best.pt` | 提供者训练 | 冻结 |
| DAE-TSE/BSRNN | `TSE_EXP_SIR_SNR/DAE-TSE-ASR-RR/checkpoints/dae/v6b_multisegment_s800_epoch1.pt` | 提供者训练 | 冻结 |
| Nano基座 | `TSE_EXP_SIR_SNR/DAE-TSE-ASR-RR/models/Fun-ASR-Nano-2512/` | 预训练模型 | 冻结 |
| DAE Nano LoRA | `TSE_EXP_SIR_SNR/DAE-TSE-ASR-RR/checkpoints/asr/funasr_lora_dae_step1600.pt` | 在DAE输出域训练 | 冻结；F210只改beam |
| WavLM Base+ | `TSE_EXP_SIR_SNR/Persona/checkpoints/frozen/wavlm_base_plus.pth` | 预训练模型 | 冻结 |
| Persona分类头 | `TSE_EXP_SIR_SNR/Persona/checkpoints/persona/best.pt` | AISHELL上用DAE提纯音频训练 | 冻结 |
| 中文CAM++ | `TSE_EXP_SIR_SNR/Persona/checkpoints/frozen/campplus_cn_common.bin` | 预训练speaker模型 | 冻结 |
| ReDimNet2-B6 | `TSE_EXP_SIR_SNR/Persona/checkpoints/frozen/redimnet2_b6_cnc2_lm.pt` | VoxBlink2/VoxCeleb2/CN-Celeb2预训练 | 冻结 |
| presence线性融合器与阈值 | `TSE_EXP_SIR_SNR/Persona/outputs/calibrator_redimnet_2s_campplus_persona_far0.05.json` | paired-A AISHELL dev拟合/校准 | F210冻结；F212只离线扫阈值 |

因此 F210 早间实验没有训练任何参数。真正相对 F209 发生的模型推理变化只有 Nano 从 greedy/
beam-1 改为 beam-4；F212 连模型前向都没有运行。

### 2.2 对照路线：F211 MossFormer-TSASR

F211 保留显式的两候选流结构。MossFormer 分别把唤醒音频和识别混音分成两路；CLAP-IPA 用
唤醒文本选择 enrollment，CHS 用 enrollment 的音色从两条识别候选中选择目标流。presence
完成后，接受样本才交给 F204B Nano beam-4。

```text
唤醒文本 ─► 中文TONE3/英文ARPAbet→IPA ─► CLAP Phone Encoder ───────┐
                                                                     │ cosine
唤醒音频 ─► MossFormer ─┬─ wake候选0 ─► CLAP Speech Encoder ─────────┤
                        └─ wake候选1 ─► CLAP Speech Encoder ─────────┘
                                            │
                                            └─ argmax ─► 选中enrollment E

识别混音 ─► MossFormer ─┬─ command候选0 ─► WeSpeaker CHS ─┐
                        └─ command候选1 ─► WeSpeaker CHS ─┤ 与CHS(E)经F45E度量
                                                         └─ argmax ─► 选中目标候选 C

E + C ─► legacy presence ─────────────────────────────────────────────┐
          ├─ F45E CHS相似度                                            │
          ├─ SenseVoice CTC质量、RMS/能量差                            │
          ├─ 选中流CAM++相似度                                         ├─► 单独/AND/OR决策
          └─ 边界样本再算另一流CAM++，进入F93A full gate               │
                                                                       │
E + 原始识别混音 + C ─► ReDimNet2/CAM++/WavLM Persona ─────────────────┘
                                                                       │
                                                                       ├─ 拒绝 ─► NULL
                                                                       └─ 接受
                                                                            │
C ─► FunASR-Nano-2512 + F204B Decoder-CE adapter + beam-4 ─► 文本 ◄─────────┘
```

F211 中 CLAP-IPA 与 CHS 承担不同任务：CLAP只根据唤醒文本判断两条 wake 候选哪条包含完整唤醒
词；CHS再利用该候选的说话人音色选择 command 候选。enrollment不会拼入Nano的音频数据流，
只参与选流和presence判断。

#### F211 权重与训练状态

| 模块 | checkpoint/模型 | 历史来源 | 本轮状态 |
|---|---|---|---|
| MossFormer2 | `TSE_EXP_SIR_SNR/tsasr_submission_model_assets_F94D/MossFormer2_SS_16K/last_best_checkpoint.pt` | 预训练分离模型 | 冻结 |
| CLAP Speech Encoder | `TSE_EXP_SIR_SNR/checkpoints/mossformer_clap_ipa_joint_v2_b8/best.pt` | 分享者更多step微调 | 冻结 |
| CLAP Phone Encoder | `TSE_EXP_SIR_SNR/provider_clap_ipa/clap-ipa-main/clap-ipa-base-phone/` | 分享者指定预训练模型 | 冻结 |
| WeSpeaker CHS | `TSE_EXP_SIR_SNR/tsasr_submission_model_assets_F94D/wespeaker_chs/model.onnx` | 中文speaker预训练 | 冻结 |
| F45E CHS rank-8度量 | `TSE_EXP_SIR_SNR/tsasr_submission_model_assets_F94D/checkpoints/f45e_chs_rank8_metric.pt` | 项目历史训练 | 冻结 |
| SenseVoice CTC | `TSE_EXP_SIR_SNR/tsasr_submission_model_assets_F94D/SenseVoiceSmall/model.pt` | 中文ASR预训练 | 冻结，只提供质量特征 |
| CAM++与F93A legacy gate | `TSE_EXP_SIR_SNR/tsasr_submission_model_assets_F94D/campplus_zh_200k/`、`TSE_EXP_SIR_SNR/tsasr_submission_model_assets_F94D/checkpoints/f93a_adaptive_presence.pt` | 预训练+项目历史训练 | 冻结 |
| Persona/ReDimNet2/CAM++融合 | 与F210相同的Persona资产 | AISHELL/外部开发集训练校准 | 冻结；F212只扫阈值 |
| Nano基座+F204B | `TSE_EXP_SIR_SNR/tsasr_submission_model_assets_F94D/Fun-ASR-Nano-2512/`、`TSE_EXP_SIR_SNR/checkpoints/f204b_nano_decoder_adapter.pt` | F204纯Decoder CE训练 | 冻结；beam-4 |

F211 配对评测代码仍计算 F21 作为历史控制臂，但最终 CLAP 候选路线不依赖 F21；正式部署时可
删除这次实验专用的 F21 重复计算。

### 2.3 结构差异与最终选择

| 对比项 | F210 DAE主线 | F211 MossFormer对照线 |
|---|---|---|
| 分离输出 | KCE条件下直接输出目标A/B，各一条 | wake/command各输出两候选，再显式选流 |
| 唤醒文本作用 | 经G2P进入KCE并形成128维目标条件 | 经G2P进入CLAP Phone Encoder选择wake候选 |
| enrollment作用 | 参与KCE条件构造、presence身份判断 | 参与CHS command选流和presence，不输入Nano |
| command选人 | DAE已由cue条件化，无独立二选一 | CHS + F45E在两路中argmax |
| presence主证据 | ReDimNet2 + CAM++ + WavLM Persona | legacy gate与Persona分数单独或布尔融合 |
| ASR | DAE专用Nano LoRA，beam-4 | F204B Decoder-CE adapter，beam-4 |
| 冻结综合分 | **85.7620%** | 84.4367% |
| DatasetA阈值oracle | **86.3610%** | 85.9335% |

当前最终质量候选采用 F210。F211 保留为高 RR 和互补门控研究路线，不把两套前端同时常驻，
否则会引入额外模型、推理时间和显存，而现有质量结果仍低于 F210。

### 2.4 关键代码映射

| 环节 | 主要代码 |
|---|---|
| F210 KCE/DAE构造与中英文G2P | `TSE_EXP_SIR_SNR/DAE-TSE-ASR-RR/scripts/infer.py` |
| F210从原始DatasetA生成A/B | `tools/export_dae_persona_dataseta_all.py` |
| F210 DAE LoRA beam-1/beam-4 | `tools/eval_cached_dae_nano_beams.py` |
| Persona逐帧匹配分类器 | `TSE_EXP_SIR_SNR/Persona/src/persona/model.py` |
| Persona/CAM++/ReDimNet推理 | `TSE_EXP_SIR_SNR/Persona/cli/infer_persona.py`、`infer_campplus.py`、`infer_redimnet.py` |
| presence特征定义、融合和评测 | `TSE_EXP_SIR_SNR/Persona/cli/calibrate.py`、`evaluate.py` |
| F211 MossFormer/CLAP/CHS/legacy gate | `tools/run_tsasr_f208a_clap_best_paired.py` |
| F211导出选中E/C并运行F204B | `tools/export_mossformer_clap_persona_dataseta.py` |
| F211 legacy/Persona AND/OR | `tools/fuse_frozen_presence.py` |
| F210/F211最终CER/RR计分 | `tools/score_dae_asr_with_frozen_presence.py` |
| F212 F210单阈值穷举 | `tools/analyze_f210_full_dataseta_threshold_oracle.py` |
| F212 F211双阈值穷举 | `tools/analyze_f211_full_dataseta_dual_threshold_oracle.py` |

## 3. 作业与产物状态

| 实验 | Job/执行方式 | 状态 | 设备 | 耗时 | CPU MaxRSS |
|---|---|---|---|---:|---:|
| F210 DAE decoder/frozen presence | 64719 | COMPLETED | A10 × 1 | 00:37:41 | 4,174,160 KiB |
| F211 MossFormer + Persona | 64720 | COMPLETED | A10 × 1 | 00:57:38 | 3,897,852 KiB |
| F212 F210/F211阈值oracle | 本地CPU离线穷举 | COMPLETED | CPU | 秒级 | 未运行模型 |

F210/F211 结果目录中的 `SHA256SUMS` 均校验通过。F212 没有运行音频或模型，也没有训练或
生成 checkpoint，只复用了已经保存的逐样本 ASR 错误和 presence 连续分数。

## 4. F210：DAE decoder 优化

### 4.1 严格同批次 beam 对照

beam-1 和 beam-4 共享同一 prepared audio embedding，解码固定为
`do_sample=false`、`max_new_tokens=64`。因此下表差异可以归因于解码方式：

| Nano adapter | 解码 | 门控前 corpus CER | CER≥0.3样本 | CER≥0.5样本 |
|---|---|---:|---:|---:|
| DAE LoRA | beam-1 | 16.9891% | 283 | 202 |
| **DAE LoRA** | **beam-4** | **16.4739%** | **271** | **199** |
| F204B | beam-1 | 18.4083% | 309 | 234 |
| F204B | beam-4 | 17.8827% | 297 | 228 |

DAE LoRA 上，beam-4 将门控前 CER 降低 **0.5151 个百分点**。在相同 DAE command B 和
beam-4 下，DAE 专用 LoRA 比 F204B 的门控前 CER 低 **1.4087 个百分点**，说明 DAE 前端
应继续配套提供者的 DAE Nano LoRA，不能换回 MossFormer 域训练的 F204B。

### 4.2 冻结阈值的全 DatasetA 结果

| F210 presence配置 | CER | RR | Present recall | 错拒Present | 误接NULL | 综合分 |
|---|---:|---:|---:|---:|---:|---:|
| 全多尺度 ReDimNet/CAM++ + Persona | 20.2586% | 91.3502% | **92.7419%** | **99** | 41 | 85.5458% |
| **ReDimNet 2s + CAM++三尺度 + Persona** | **20.2481%** | 91.7722% | 92.4487% | 103 | 39 | **85.7620%** |
| ReDimNet 2s + CAM++ 2s + Persona | 20.6371% | **91.9831%** | 92.0088% | 109 | **38** | 85.6730% |

冻结评测下，F210 最佳配置为 **ReDimNet 2s + CAM++三尺度 + Persona + DAE LoRA
beam-4**：CER 20.2481%、RR 91.7722%、Present recall 92.4487%、综合分 85.7620%。这是
当前项目不使用 DatasetA 调阈值时的最高完整 DatasetA 综合分。

与 F209 同一 presence 配置的历史 greedy 结果相比，F210 的 CER 降低 0.6518 pp、综合分提高
0.3259 pp。由于 DAE beam-1 与旧缓存仍有 56/1,364 条运行漂移，严格可归因给 beam-4 的门控后
收益采用同批次对照：CER 降低 **0.5362 pp**、综合分提高 **0.2681 pp**。

与 F208 MossFormer 冻结主链相比，F210 最佳配置的 CER 降低 5.2565 pp、Present recall 提高
2.1261 pp、RR 降低 1.8987 pp，综合分最终提高 **1.6789 pp**。

### 4.3 解码阶段资源观察

| adapter双beam实验 | 总耗时 | peak CUDA allocated |
|---|---:|---:|
| DAE LoRA | 783.99 s | 2,355,219,456 B |
| F204B | 1,058.89 s | 2,954,347,008 B |

这些数字只覆盖缓存 DAE 音频之后的双 beam decoder 实验，不包含 KCE/DAE 前端，也不是官方
batch=1、10秒音频暖态端到端测试，不能直接作为比赛速度或内存成绩。

## 5. F211：MossFormer + Persona presence

### 5.1 冻结阈值结果

| 门控配置 | CER | RR | Present recall | 错拒Present | 误接NULL | 综合分 |
|---|---:|---:|---:|---:|---:|---:|
| legacy | 25.5046% | 93.6709% | 90.3226% | 132 | 30 | 84.0831% |
| Persona全多尺度直接 | 21.1207% | 79.3249% | 97.2874% | 37 | 98 | 79.1021% |
| legacy AND Persona全多尺度 | 25.5362% | 94.0928% | 89.8827% | 138 | 28 | 84.2783% |
| legacy OR Persona全多尺度 | **21.0892%** | 78.9030% | **97.7273%** | **31** | 100 | 78.9069% |
| Persona ReDim2s/CAM多尺度直接 | 21.2363% | 80.1688% | 96.9208% | 42 | 94 | 79.4662% |
| **legacy AND Persona ReDim2s/CAM多尺度** | 25.6413% | **94.5148%** | 89.8094% | 139 | **26** | **84.4367%** |
| legacy OR Persona ReDim2s/CAM多尺度 | 21.0997% | 79.3249% | 97.4340% | 35 | 98 | 79.1126% |

F211 冻结配置中的最佳综合分为 84.4367%，来自 ReDim2s/CAM多尺度 Persona 与 legacy 做
AND。相对 legacy，它把 RR 提高 0.8439 pp、误接 NULL 减少 4 条，但多错拒 7 条 Present，
Present recall 降低 0.5132 pp，CER也略微恶化。因此它是更保守的拒识方案，并不是提升
Present recall 的方案。

直接 Persona 或 OR 能把 Present recall 提高到 96.9%--97.7%，却使 RR 降至约79%--80%，
不能作为冻结阈值下的最终提交路线。

### 5.2 域错配判断

| Persona profile | DatasetA AUROC | 冻结阈值recall | 冻结阈值RR |
|---|---:|---:|---:|
| 全多尺度 | 97.3907% | 97.2874% | 79.3249% |
| ReDim2s/CAM多尺度 | **97.4121%** | 96.9208% | **80.1688%** |

AUROC 约 97.4% 表明 Persona/CAM++/ReDimNet 连续分数本身具有很强排序能力。冻结阈值来自
DAE/AISHELL 开发域，迁移到 MossFormer 波形后分数标度失配，才造成大量 NULL 误接。F212
进一步用阈值 oracle 验证了这一点。

F211 重新运行时，F208 先前 1,232 条已接受 Present 中有 1,179 条文本逐字复现；53 条存在
运行间漂移，但 legacy 的总体 CER、RR、recall 和综合分与 F208 完全一致，因此门控比较结论
稳定。

## 6. F212：完整 DatasetA 阈值理论上限

### 6.1 F210 单阈值

| 搜索范围 | 最优配置/阈值 | CER | RR | Present recall | 综合分 |
|---|---|---:|---:|---:|---:|
| 严格保持当前F210最佳profile | ReDim2s/CAM多尺度，`0.7955173254` | 23.1077% | 95.3586% | 88.2698% | 86.1255% |
| **F210三个既有profile全局选择** | **全多尺度，`0.7637439966`** | **22.0038%** | **94.7257%** | **89.8827%** | **86.3610%** |

全多尺度存在两个综合分、CER、RR完全相同的边界。`0.7637439966` 比另一个边界多接受一条
Present，因此按项目对 Present recall 的偏好选择该值。

F210 oracle 相对当前冻结最佳分数提高 0.5990 pp，但改善来自提高 RR，而不是提高 Present
recall：CER变差1.7557 pp，recall降低2.5660 pp，RR提高2.9536 pp。因此该oracle只说明当前
DatasetA评分公式偏好更保守的门控点，不能解释为presence能力增强。

### 6.2 F211 单阈值与双阈值

| F211搜索范围 | 最优阈值 | CER | RR | Present recall | 综合分 |
|---|---|---:|---:|---:|---:|
| 最佳单连续分数 | Persona全多尺度 `0.9380661845` | 24.7477% | 95.1477% | 89.9560% | 85.2000% |
| **legacy + Persona双阈值** | **legacy `1.2468228340`，Persona `0.9656214118`，OR** | **24.9685%** | **96.8354%** | **90.3959%** | **85.9335%** |

F211 双阈值 OR 是两个高置信门控的并集：legacy 或 Persona 任意一个高度确信时接受。它利用
两套分数的互补性，把 NULL 误接压到 15 条，同时保留 1,233 条 Present。legacy 分数并非概率，
所以阈值大于1属于正常现象。

### 6.3 理论上限总比较

| 系统 | DatasetA使用方式 | CER | RR | Present recall | 综合分 |
|---|---|---:|---:|---:|---:|
| F210当前冻结最佳 | 只评测 | **20.2481%** | 91.7722% | **92.4487%** | 85.7620% |
| **F210理论上限** | 调单阈值并选既有profile | 22.0038% | 94.7257% | 89.8827% | **86.3610%** |
| F211当前冻结最佳 | 只评测 | 25.6413% | 94.5148% | 89.8094% | 84.4367% |
| F211理论上限 | 调legacy/Persona双阈值 | 24.9685% | **96.8354%** | 90.3959% | 85.9335% |

即使允许完整 DatasetA 调阈值，F210 仍比 F211 oracle 高 **0.4275 个综合百分点**。因此
F210仍是最终质量主线；F211的价值主要是证明legacy与Persona具有互补性，以及MossFormer路线
此前存在明显阈值域错配。

## 7. 当前模型决策

1. **冻结泛化口径的当前最佳模型**：DAE/KCE + ReDimNet2s/CAM++三尺度/Persona + DAE
   Nano LoRA beam-4，CER 20.2481%、RR 91.7722%、Present recall 92.4487%、综合85.7620%。
2. **完整 DatasetA 理论上限**：F210全多尺度、阈值`0.7637439966`，综合86.3610%。
3. F210 oracle牺牲了Present recall，不能替代后续针对Present/NULL表征区分度的模型优化。
4. 不建议同时常驻DAE和MossFormer两套前端：F211即使使用DatasetA双阈值oracle仍未超过F210，
   而双前端会增加推理时间、显存和磁盘占用。
5. 截至本报告生成时，`workspace/`默认发布仍是旧F203A/F202，尚未切换到F210。

## 8. 后续优先事项

考虑比赛提交，建议按以下顺序推进：

1. 将 F210 最佳冻结路线接入官方 `load_model()` / `infer_model()` workspace。
2. 生成完整 DatasetA 官方格式提交 JSON。
3. 测量 batch=1、10秒音频、排除冷启动后的端到端分阶段耗时、峰值显存和CPU RSS。
4. 在正式目标GPU上进行整集回归，检查浮点漂移和NULL输出合同。
5. 若继续优化F211，只能在非DatasetA、经过相同MossFormer前端的外部开发集上重新校准两套
   分数，再冻结后评测DatasetA；F212精确阈值不具备DatasetB泛化保证。

## 9. 可复核文件

### 详细报告

- `F210_F211_FINAL_ROUTE_EXPERIMENT_REPORT.md`
- `F212_FULL_DATASETA_THRESHOLD_ORACLE_REPORT.md`

### F210/F211正式结果

- `TSE_EXP_SIR_SNR/f210_dae_decoder_final_64719/`
- `TSE_EXP_SIR_SNR/f211_mossformer_persona_final_64720/`
- F210最佳冻结结果：
  `TSE_EXP_SIR_SNR/f210_dae_decoder_final_64719/FINAL_dae_lora_beam4_redim2s_cam_multiscale.json`
- F211最佳冻结结果：
  `TSE_EXP_SIR_SNR/f211_mossformer_persona_final_64720/FINAL_presence_redim2s_cam_multiscale_and.json`

### F212阈值oracle

- F210完整阈值曲线：
  `TSE_EXP_SIR_SNR/f212_f210_full_dataseta_threshold_oracle_20260904/`
- F211单阈值曲线：
  `TSE_EXP_SIR_SNR/f212_f211_full_dataseta_scalar_threshold_oracle_corrected_20260904/`
- F211二维AND/OR结果：
  `TSE_EXP_SIR_SNR/f212_f211_full_dataseta_dual_threshold_oracle_corrected_20260904/`

### 实现

- `tools/analyze_f210_full_dataseta_threshold_oracle.py`
- `tools/analyze_f211_full_dataseta_dual_threshold_oracle.py`

## 10. Former-Version-4 统一算子优化复测（2026-09-04）

F4 采用本报告中的 F210/F211/F212 路线，并将优化版 KCE 源码、配置和复现实验放在：

```text
Former-Version-4/
```

### 10.1 F4 质量、拒识和综合分

下表复用本报告已经完成的 1,838 条 DatasetA 冻结评测；算子优化只改变推理实现，不改变
checkpoint、门限或样本决定。综合分按 `40*(1-CER)+40*RR` 计算，F212 行是 TestA oracle，
不能作为泛化成绩。

| F4 路线 | CER | RR | Present recall | 综合分 | 精度分/80 |
|---|---:|---:|---:|---:|---:|
| F210 DAE + DAE-LoRA beam-4（冻结最佳） | 20.2481% | 91.7722% | 92.4487% | 85.7620% | 68.6096 |
| F211 MossFormer + Persona/legacy AND（冻结最佳） | 25.6413% | 94.5148% | 89.8094% | 84.4367% | 67.5494 |
| F212 F210 全 DatasetA 阈值 oracle | 22.0038% | 94.7257% | 89.8827% | 86.3610% | 69.0888 |

### 10.2 F4 KCE 实际算子 ablation

测试环境为 RTX 4090 D、PyTorch `2.9.1+cu126`，batch=1、1 秒随机音频、3 个 keyword
token，模型常驻并预热。结果来自 `Former-Version-4/outputs/kce_pipeline_benchmark_latest.json`。

| 配置 | P50 延迟 | 峰值显存 | 相对关闭优化 |
|---|---:|---:|---:|
| eager：关闭 QKV fusion、SDPA、keyword cache | 18.129 ms | 172.95 MiB | 1.000x |
| QKV fusion + SDPA，无 cache | 16.859 ms | 172.95 MiB | 1.075x |
| QKV fusion + SDPA + keyword/cross-KV cache 命中 | 13.729 ms | 172.95 MiB | **1.321x** |

F4 实际 checkpoint 统计：13 个 self-attention QKV fusion 已启用，22 个 attention 模块走
SDPA，keyword cache 容量为 128；9 个 cross-attention 的 K/V LayerNorm 参数不相同，
因此条件式 cross-KV 单-GEMM fusion 自动回退（不会改变数值）。cache 命中相对无 cache 再
加速约 `1.225x`，最大绝对误差为 `0`（模块级 FP32/FP16 回归误差不超过 `1.2e-7`）。

### 10.3 FlashAttention / SDPA 核验

F4 运行时没有安装独立 `flash_attn` Python 包，但 PyTorch SDPA 已实际选择硬件 fused
kernel：无 padding mask 命中 `aten::_scaled_dot_product_flash_attention`；带 padding
mask 命中 `aten::_scaled_dot_product_efficient_attention` 和 CUTLASS memory-efficient
kernel。需要 attention-map 诊断时会额外计算 score 矩阵，这是分析接口的必要开销；正常
embedding/DAE 推理使用 `return_attention=False`，不会走该额外路径。可用
`FORMER_USE_SDPA=0` 做回退对照。

### 10.4 F4 全链路资源口径

F210 DAE decoder beam-1/beam-4 缓存实验耗时 `783.99 s`、峰值 CUDA allocated
约 `2,355,219,456 B`；F211 MossFormer + Persona 作业峰值 CPU RSS `3,897,852 KiB`；
F210 作业峰值 CPU RSS `4,174,160 KiB`。这些是当前可复核的全链路/作业级资源数据，
与上面的 KCE 模块级 P50/显存不能直接相加。Persona 原始 WavLM checkpoint 仍无读取权限，
因此未伪造四方案完整常驻端到端速度或显存；质量结果不受该权限问题影响。

F4 的配置校验、四方案一致性校验和 Python 编译验证均已通过；F4 代码副本中的优化实现
位于 `Former-Version-4/src/dae_tse/kce` 与 `Former-Version-4/src/dae_tse/wesep`。

无 vLLM 的 F4 基线也已用 FunASR `AutoModel` + `funasr_lora_dae_step1600.pt` 实测：
RTX 4090 D 上 `pos/cmd_0.wav` 预热 3 次后，5 次稳态 P50 为 `558.171 ms`，
峰值 allocated `3399.1 MiB`、reserved `3506.0 MiB`，文本与参考完全一致。前 10 条
DatasetA LoRA smoke 的 raw CER 为 `0%`，分离音频 CER 为 `1.1111%`；结果见
`Former-Version-4/outputs/f4_no_vllm_asr_lora_smoke10.json`。这组数据是无 vLLM 基线，
不等同于 vLLM worker 的端到端显存。

F4 ASR 部署后端已固定为 FunASR `AutoModelVLLM`（BF16），并固定对 vLLM
`audio_encoder` 使用 `torch.compile(dynamic=True, mode="reduce-overhead")`；`audio_adaptor`
保持 eager。入口为 `Former-Version-4/scripts/run_f4_funasr_vllm.sh`。当前隔离 venv 已有
vLLM wheel，但因使用 `--no-deps` 保留现有 CUDA/PyTorch，导入仍被未补齐的 Python 依赖
（当前为 `httpx2`）阻断，尚未进入模型初始化；入口不会静默回退到 PyTorch，完整
vLLM+compile 端到端复测需先完成该 venv 的依赖安装。

### 10.5 其他已采取算子清单

| 优化 | F4 状态 | 备注 |
|---|---|---|
| cuDNN fused RNN/LSTM、LSTM gate/input projection fusion | 已启用 | DAE/BSRNN 使用 `nn.LSTM`，无手写 timestep 循环 |
| CLAP/ReDimNet 合批、keyword/phone cache | 已启用 | 候选合批和 LRU cache 已纳入统一 profile |
| DAE grouped computation、共享 cue、STFT window cache | 已启用 | 不对 A/B 强行补零合 batch，保持 BiLSTM 上下文一致 |
| 模型常驻、内存传音频、拒识早退 | 已启用 | 拒识后不进入 DAE/ASR |
| FunASR vLLM、PagedAttention、内部 CUDA Graph | 已固定设计 | 由 `AutoModelVLLM` 负责；需在安装 vLLM 的部署环境运行 |
| vLLM audio encoder `torch.compile` | 已固定设计 | `dynamic=True`、`reduce-overhead`，必须预热；adaptor 保持 eager |
| FP16/BF16 DAE、DAE separator compile | 不启用 | 历史测试分别约 `0.896x/0.870x`、`0.905x`，低于 eager |
| streaming hidden state、PackedSequence、INT8、GQA/MQA、KV 量化/稀疏 | 未实现 | 不为 F4 伪造收益 |
| FunASR 去掉 CTC | 已启用 | F4 不需要字符级时间戳；构造 `AutoModelVLLM` 前剥离 timestamp-only CTC 配置，`ctc_decoder`、`ctc`、`ctc_tokenizer` 不创建且不加载权重，文本生成仍走 audio encoder/adaptor/vLLM |
