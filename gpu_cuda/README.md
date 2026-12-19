# Former-Version-4：TSASR F210/F211/F212 与四组候选方案

本目录以 `formerversion报告/TSASR_MORNING_EXPERIMENT_SUMMARY_20260904.md` 为 F4 主报告，
并保留四组 gate 的可比较配置。评测集为 DatasetA TestA（1,364 条正样本、474 条负样本、
9,512 个参考字符）。

## 当前推荐：方案2与方案4

四组的完整指标、优劣和统一算子优化矩阵见横向总结。简要结论：方案2（新版 CLAP-v2 v7）是默认部署候选；方案4（新版 CLAP-v2 v7 AND Persona）是拒识/精度项候选；方案1为旧基线，方案3为无 Moss 的独立备选。

## 方案 A：效率优先（对应方案2）

链路：

```text
新版 CLAP-v2 Moss-v7 gate
```

它保留新版 Speech Encoder、Phone Encoder 和 Former-Version-2 的 v7 融合头，不额外运行 Persona/WavLM 分支。

| 指标 | 结果 |
| --- | ---: |
| CER | **20.6371%** |
| RR | **91.1392%** |
| 正样本接受率 | **93.4018%** |
| 精度得分 | **68.2009 / 80** |
| AUC | 0.9732188 |

该方案适合时间和显存受限的部署。已有同机完整链路参考：Version-0 为 726.342 ms/条、整卡峰值增量 12,565 MiB；Version-1 resident 正样本 P50 为 703.696 ms、PyTorch 峰值 4,539.9 MiB。新版 CLAP-v2 方案的全量常驻稳态耗时和显存仍需单独压测。

## 方案 B：精度/拒识优先（对应方案4）

链路：

```text
新版 CLAP-v2 Moss-v7 gate
             AND
ReDimNet2 三尺度 + Persona gate
```

| 指标 | 结果 |
| --- | ---: |
| CER | **22.7187%** |
| RR | **95.7806%** |
| 正样本接受率 | **88.4897%** |
| 字符错误数 | 2,161 |
| 精度得分 | **69.2248 / 80** |

AND 会增加正样本误拒，所以 CER 高于方案 A，但 RR 增益使 40/40 精度项得分更高。Persona 的分数来自 README_RR(1) 已冻结的 DatasetA 输出；其 WavLM checkpoint 软链接目标当前无读取权限，因此 Persona 组件级速度和显存尚未完成实测。

## 共同模型

```text
Speech Encoder: /root/sj-tmp/binghao.cai/DAE-TSE-main/ckpt/mossformer_clap_ipa_joint_v2_b8/best.pt
Phone Encoder:  /root/sj-tmp/binghao.cai/DAE-TSE-main/clap-ipa-main/clap-ipa-base-phone/pytorch_model.bin
DAE:            Former-Version-2/checkpoints/dae/v6b_multisegment_s800_epoch1.pt
ASR LoRA:       Former-Version-2/checkpoints/asr/funasr_lora_dae_step1600.pt
```

## 预拒识

新版 CLAP-v2 路由的原始 ReDimNet presence 使用阈值 `0.25`，TestA 上提前拒绝 72/474 个负样本（15.1899%），提前拒绝 3/1,364 个正样本（0.2199%），与方案 B 最终 AND 决策完全一致。该等价性只在 TestA 验证，TestB 前应使用独立 dev 数据复核。

## F4 算子优化与实测

F4 的 ASR 部署固定使用 FunASR `AutoModelVLLM`（BF16），并对 vLLM audio encoder 固定
启用 `torch.compile(dynamic=True, mode="reduce-overhead")`；adaptor 保持 eager。KCE 源码已启用
self-attention QKV fusion、条件式 cross-attention K/V fusion、keyword/cross-layer K/V cache、PyTorch SDPA、`inference_mode` 和 FP16 autocast。实际
checkpoint 上 QKV fusion 13/13、SDPA 22/22；cross K/V fusion 因 LayerNorm 不同自动回退，
cache 命中将 KCE P50 从 18.129 ms 降至 13.729 ms（1.321x），峰值约 172.95 MiB。完整
结果见 `outputs/kce_pipeline_benchmark_20260904.json`。

F4 不输出字符级时间戳，因此 runner 会在 `AutoModelVLLM` 构造期间临时剥离
`config.yaml` 中的 timestamp-only CTC 配置，使 FunASR 不创建 `ctc_decoder`、`ctc`
和 `ctc_tokenizer`，也不加载对应权重。该分支只用于 LLM 文本完成后的 forced
alignment，不参与文本生成。

## 速度、显存和评分说明

PDF 给出 CER 40 分、RR 40 分、推理时间 10 分、内存 10 分，但没有给出时间/内存折算公式。因此本地只能严格计算 80 分精度项，不能虚构完整 100 分总分。Version-2 新组合已完成 1 条原始音频 smoke：约 40 s（含冷启动）、GPU 峰值约 3,908 MiB、该样本 CER 0%；这不是全量稳态性能结果。

## 复现与文件

```bash
cd /root/sj-tmp/haotian.wu/Former-Version-4
bash scripts/reproduce.sh
```

`config/方案1_旧CLAP_v7.json`、`方案2_新CLAP_v2_v7.json`、`方案3_ReDimNet三尺度Persona.json`、`方案4_新CLAP与Persona_AND.json` 冻结四组配置；`config/operator_optimization_profile.json` 冻结共同算子优化基线。`duration` 和 `memory` 在冻结特征重放 JSON 中保留为 `null`，避免把重放耗时冒充原始音频端到端耗时。
