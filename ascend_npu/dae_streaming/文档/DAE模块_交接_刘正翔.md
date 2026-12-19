# DAE 模块交接文档（刘正翔）

> 2026-11-18。任务：`enrollment/command DAE_extract；两次 DAE 之间串行，唤醒后的 enrollment DAE 会提前后台执行。`
> 参考口径：改进前唤醒预取后说完响应约 8.04 s。

---

## 1. 结论

- **A（enrollment DAE）在唤醒后后台执行**，与用户说指令重叠，2.17 s 完全隐藏。
- **B（command DAE）成为关键路径**：短指令 2.2 s → 叠加上优化后 **1.4–1.9 s**。
- DAE 部分说完后延迟：**4.90 s（串行）→ 2.2 s（同口径）→ 1.4–2.0 s（×2+mix+分桶）**。

## 2. 关键数据（香橙派 NPU 实测）

| 项 | 数值 |
|---|---:|
| A（1.5 s 唤醒） | 2.17 s（隐藏） |
| B（1.94 s 指令） | 2.22 s（原样）/ 1.86 s（×2+mix）/ **1.42 s（×2+mix+192 桶）** |
| B（2.60 s 指令） | 2.33 / 1.98 / **1.43 s** |
| B（4.36 s 指令） | 6.40 / **1.94 s** |
| 端到端（4.36 s 指令） | 14.08 s → **3.73 s** |
| 端到端（1.94 s 指令） | 9.60 s → **5.28 s** |

## 3. 做法（都可单独开关）

1. **A 后台预取**：唤醒确认后启动，命令结束只跑 B。
2. **LSTM 分桶 128/192/256/512/640**：按音频长度选桶，消掉 3.072 s 台阶。
3. **separator 时间 ×2 池化**：池化 → 原 separator → nearest 上采样；4.36 s 指令 B 6.4→2.3 s。
4. **ATC mix precision OM**（temporal+band）：再 −15~18%；×2 下与 fp32 结果一致。
5. **分块流式 DAE**：3 s 窗 / 2.85 s 步进 / 0.15 s 重叠，与说话重叠。
6. **presence 2 s 早接受（0.90）+ CTC/LLM 级联（0.85）**：demo 端到端提速。

## 4. 精度边界（重要）

- ×2 是近似：12 正+12 负上 CER 0.3717→**0.4259**，但负样本误接受 **2→0**。
- ×2+mix 在同样 24 条上 CER **与 ×2 完全一致**，负 0/12 → mix 只提速、不改结果。
- 已排除：裁 BSNet 块（CER 0.31/0.38）、×3+128（1.47 s 但 CER 0.67）、×1+mix（0.708）、
  FP16 OM（更慢）、STFT hop 256（无 MirrorPad kernel）、presence 用原始唤醒（1/12 误接受）。
- 全量 DatasetA 未跑（算佳云关机），结论基于 12+12 / 30 条样本。

## 5. 文件位置（板端，liuzhengxiang 目录）

```text
/home/HwHiAiUser/work/liuzhengxiang/
├── DAE模块_交接_刘正翔.md          ← 本文档
├── 文档/
│   ├── 任务完成_DAE模块.md
│   ├── 展示材料_DAE优化.md
│   ├── 向队友解释_DAE优化.md
│   ├── DAE模块优化_后台预取.md      （完整技术报告）
│   ├── 流式DAE接入助手.md
│   └── 香橙派_多块OM稳定性问题.md
├── asr_stream/                      ← 助手副本（未改共享仓库）
│   ├── run_demo.sh                  （一键启动）
│   ├── warmup_demo.py
│   ├── apply_patches.py             （幂等补丁）
│   ├── simulate_assistant.py        （文件模拟麦克风彩排）
│   └── src/...
├── om_small/                        ← 持久化 OM + manifest
│   ├── liu_lstm_temporal_{128,192,256,512,640}.om
│   ├── liu_lstm_temporal_mix.om / liu_lstm_band_mix.om / liu_lstm_temporal_192mix.om
│   └── manifest_{mixboth,mix192,fp32}.json
├── datasetA/                        ← DatasetA 解压（持久）
└── reports/                         ← 原始实验 JSON（板端实测）
```

## 6. 复现 / 演示

```bash
source /usr/local/Ascend/cann/set_env.sh
cd /home/HwHiAiUser/work/liuzhengxiang/asr_stream
./run_demo.sh --self-test     # 已通过（2026-11-17 18:09）
./run_demo.sh                 # 真麦克风（HwHiAiUser 账号）
```

精度优先：`TSASR_DAE_DOWNSAMPLE=1 TSASR_ASR_MODE=llm`
极速短句：`TSASR_LSTM_MANIFEST=$PWD/om_small/manifest_mix192.json`
关流式：`TSASR_DAE_STREAM=0`

## 7. 风险与待办

1. **板端多块 OM 路径不可复现**（>3.07 s 长指令，同一输入重复运行 B 波形不同）——与预取无关，
   建议优先排查；修复前长指令评测至少重复 3 次取中位。
2. 全量 DatasetA（1,838 条）CER/RR 未跑，需要 GPU 服务器。
3. ×2 近似；demo 固定短语需预验证。
4. 真机麦克风/OLED/NPU 在 **HwHiAiUser** 账号下；其他账号需 `LD_PRELOAD` 且无音频权限。
5. 重启后 op 编译缓存为空，演示前跑一次 `--self-test` 或 `warmup_demo.py`。
6. 共享仓库未改动；合入需要 `apply_patches.py` + `streaming_dae.py` + `dae_downsample.py` + `demo_switches.py`。
