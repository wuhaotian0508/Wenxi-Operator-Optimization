# DAE-TSE 中英双语模型交接说明

## 项目与环境

项目目录：

```text
/root/sj-tmp/binghao.cai/DAE-TSE-main
```

```bash
conda activate dae-tse
cd /root/sj-tmp/binghao.cai/DAE-TSE-main
export PYTHONPATH=.
```

## 推荐模型

当前推荐使用的双语模型组合：

```text
Backbone:
/root/sj-tmp/binghao.cai/DAE-TSE-main/ckpt/fullft_bi_snr_m5_p3_gpu56_v2/checkpoint_step_40000.pt

KCE:
/root/sj-tmp/binghao.cai/DAE-TSE-main/ckpt/kce_multi_zh_en_strong_e3_gpu4/best.pt
```

KCE 的 `best.pt` 对应：

```text
ckpt/kce_multi_zh_en_strong_e3_gpu4/epoch_2.pt
```

Backbone 在 step 40000 处停止，全参微调尚未完成全部计划 epoch。

## 配套配置和词表

```text
Backbone config:
examples/librimix/dae-tse/exp/backbone/config.yaml

KCE model config:
examples/librimix/dae-tse/exp/kce_bilingual_smoke/model.yaml

KCE frontend config:
examples/librimix/dae-tse/exp/kce_bilingual_smoke/data.yaml

双语音素表：
/root/sj-tmp/data/Chinese_multi_manifest/phoneme2int.txt
```

关键词输入需要加入边界 token：`PSOK + phoneme_ids + PEOK`，对应 ID 通常为 71、72。

## 主要代码

```text
wesep/bin/train_kce.py
wesep/bin/train_joint_bilingual.py
wesep/bin/infer.py
wesep/bin/generate_joint_demos.py

scripts/eval_testa_direct_enroll.py
scripts/asr_testa_sensevoice.py
scripts/score_testa_no_ref.py
scripts/eval_emilia_dual_interference.py
```

功能概览：

- `train_kce.py`：KCE 训练，记录 CTC loss、speaker CE、speaker accuracy，并支持中英文独立 valid。
- `train_joint_bilingual.py`：Backbone/KCE 联合训练，支持 DDP、双干扰、SNR/SIR、step checkpoint 和稳定 SI-SDR。
- `infer.py`：项目原始推理入口。
- `generate_joint_demos.py`：生成 target、干扰、噪声、mix 和 estimate demo。
- `eval_emilia_dual_interference.py`：带 clean target 的双干扰有参考评测。
- `eval_testa_direct_enroll.py`：直接使用 testA 原始 enrollment 测试。

## 训练和测试数据

Emilia 中文：

```text
/root/sj-tmp/data/Emilia_complete_spk2_repacked_temp/Emilia_complete_16k_ZH
```

Emilia 英文原始 tar：

```text
/root/sj-tmp/data/Emilia_complete_spk2_repacked_temp/Emilia_complete/EN
```

双语训练清单：

```text
examples/librimix/dae-tse/data/emilia_bilingual_phoneme_smoke/zh_train.jsonl
examples/librimix/dae-tse/data/emilia_bilingual_phoneme_smoke/en_train.jsonl
examples/librimix/dae-tse/data/emilia_bilingual_phoneme_smoke/zh_valid.jsonl
examples/librimix/dae-tse/data/emilia_bilingual_phoneme_smoke/en_valid.jsonl
```

中文多数据集统一 manifest：

```text
/root/sj-tmp/data/Chinese_multi_manifest/train.jsonl
/root/sj-tmp/data/Chinese_multi_manifest/valid.jsonl
/root/sj-tmp/data/Chinese_multi_manifest/test.jsonl
/root/sj-tmp/data/Chinese_multi_manifest/phoneme2int.txt
```

new data：

```text
/root/sj-tmp/data/new_train_data/RAMC
/root/sj-tmp/data/new_train_data/MDSC
/root/sj-tmp/data/new_train_data/AISHELL-2019A-EVAL
/root/sj-tmp/data/new_train_data/aishell2-ios
```

噪声清单：

```text
/root/sj-tmp/data/urgent2025_challenge/data/noise_train.scp
```

常用强干扰范围：`SNR=-5～3 dB`，两个干扰人的 `SIR=-5～2 dB`。

## 已有评测结果

Emilia 四组合测试结果位于：

```text
demo/emilia_pair_eval_step40000_indexed/metrics.json
demo/emilia_pair_eval_step40000_indexed/metadata.jsonl
```

推荐模型的 SI-SDRi：

| 组合 | SI-SDRi |
|---|---:|
| 中文 target + 中文干扰 | +3.03 dB |
| 中文 target + 英文干扰 | +3.06 dB |
| 英文 target + 英文干扰 | +2.31 dB |
| 英文 target + 中文干扰 | -1.02 dB |

new data 四数据集评测结果：

```text
demo/new_data_eval_step40000/RAMC/metrics.json
demo/new_data_eval_step40000/MDSC/metrics.json
demo/new_data_eval_step40000/AISHELL-2019A-EVAL/metrics.json
demo/new_data_eval_step40000/AISHELL-2-iOS/metrics.json
```

评测音频已清理，仅保留结果 JSON 和日志。

## 其他说明文档

```text
examples/librimix/dae-tse/TRAINING.md
examples/librimix/dae-tse/demo/README.md
examples/librimix/dae-tse/infer.sh
examples/librimix/dae-tse/path.sh
```

## 注意事项

1. 推理必须同时加载 Backbone、KCE、对应配置和双语音素表。
2. 不能用英文单语音素表处理中文关键词。
3. Emilia 英文部分音频保存在 tar 中，manifest 路径不存在时需要按 tar 索引提取。
4. `SI-SDRi > 0` 表示相对混合语音有改善，负值表示分离后退化。
5. 当前主要薄弱场景是英文 target + 中文干扰，后续训练应重点增加该类数据和验证。

## GTCRN 前置增强模块

已新增可选模块：

```text
wesep/modules/gtcrn_frontend.py
```

处理流程：

```text
mix waveform → STFT → GTCRN → iSTFT → KCE/DAE-TSE
```

GTCRN checkpoint：

```text
gtcrn/checkpoints/model_trained_on_dns3.tar
```

GTCRN 默认冻结，只用于测试固定去噪前端是否提升分离效果。联合训练命令增加：

```bash
--gtcrn_checkpoint gtcrn/checkpoints/model_trained_on_dns3.tar
```

如果需要联合微调 GTCRN，再增加：

```bash
--gtcrn_trainable
```

示例：

```bash
python wesep/bin/train_joint_bilingual.py \
  --config examples/librimix/dae-tse/exp/backbone/config.yaml \
  --kce_checkpoint ckpt/kce_multi_zh_en_strong_e3_gpu4/best.pt \
  --kce_model_config examples/librimix/dae-tse/exp/kce_bilingual_smoke/model.yaml \
  --kce_frontend_config examples/librimix/dae-tse/exp/kce_bilingual_smoke/data.yaml \
  --backbone_checkpoint ckpt/fullft_bi_snr_m5_p3_gpu56_v2/checkpoint_step_40000.pt \
  --gtcrn_checkpoint gtcrn/checkpoints/model_trained_on_dns3.tar \
  --train_manifest /root/sj-tmp/data/Chinese_multi_manifest/train.jsonl \
  --valid_manifest /root/sj-tmp/data/Chinese_multi_manifest/valid.jsonl \
  --exp_dir ckpt/gtcrn_frontend_frozen_test
```

GTCRN 依赖已安装到 `dae-tse` 环境：`einops==0.7.0`。单条 16 kHz 真实中文音频的 GTCRN→KCE→DAE-TSE 端到端 smoke test 已通过。
