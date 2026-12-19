# 向队友解释：DAE 模块这轮做了什么

> 任务：`enrollment/command DAE_extract；两次 DAE 之间串行，唤醒后的 enrollment DAE 会提前后台执行。`
> 参考口径：改进前唤醒预取后说完响应约 8.04 s。

---

## 一句话

**把 A（enrollment DAE）放后台、与用户说话重叠；把 B（command DAE）从 2.2–6.4 s 压到 1.4–2.0 s。
DAE 部分的说完后延迟从 4.90 s（串行）降到 1.4–2.0 s，A 完全隐藏。**

---

## 三个关键发现

1. **B 的 90–96% 在 separator**（6 块 BSNet + 双向 LSTM）；KCE 96 ms、mask 70 ms、BN 30 ms、
   STFT/ISTFT 10 ms——所以只能从 LSTM 下手。
2. **3.072 s 分块台阶**：LSTM OM 桶 384 步（128 hop × 384 = 3.072 s）。超过就拆 2 块，
   每块仍按 384 步算——3.1 s 的指令比 3.0 s 贵近 3 倍。
3. **A 只依赖唤醒音频**，所以唤醒确认后就能后台跑；B 才依赖指令音频。

---

## 四个动作（都可单独开关）

| 动作 | 做法 | 效果（板端） |
|---|---|---|
| **A 预取** | 唤醒后后台跑 A + presence 参考；命令结束只跑 B | A 2.17 s 完全隐藏；短指令 4.90→2.2 s |
| **LSTM 分桶** | 编译 128/192/256/512/640 步 OM，按长度选桶 | 3.1–4.1 s 指令 B 6.2→3.75 s；4.36 s→4.19 s |
| **separator ×2** | 时间轴 avg-pool ×2，输出 nearest 上采样 | 4.36 s 指令 B 6.4→2.3 s；台阶消失 |
| **mix precision OM** | ATC `allow_mix_precision` 重编 temporal+band | 再 −15–18%；×2 下 CER 与 fp32 完全一致 |

**组合**：×2 + mix + 192 桶 → 1.94 s 指令 **1.42 s**、2.6 s 指令 **1.43 s**。

---

## 我们试过但不可用的（避免队友重复踩坑）

| 尝试 | 结果 |
|---|---|
| 裁 BSNet 块 6→4/3 | B −30~48%，但 CER 0.31/0.38（原样 0.37 的难子集上更差）→ 否决 |
| ×3 池化 + 128 桶 | 1.47 s，但 CER 0.67、1/12 负样本误接受 → 只能固定短语且需逐条验证 |
| ×1 + mix（不池化） | CER 0.708，长句退化 → mix 必须配 ×2 |
| FP16 I/O OM | 反而慢 6.6% |
| STFT hop 256 | 310B 无 `MirrorPad` kernel，进程卡死 |
| presence 用原始唤醒（跳过 A） | 1/12 负样本误接受（p 0.013→0.704）→ A 的分离对拒识必要 |

---

## 精度证据（小样本，够做方向判断）

- ×2（12 正+12 负）：CER 0.3717→0.4259；正接受 12→11；**负样本误接受 2→0**。
- ×2+mix（同 24 条）：CER **0.4259 与 ×2 完全一致**，负 0/12 → mix 只提速。
- 长句（7.9/8.8 s）：×2+mix 文本一致/仅一词之差，B −11%。
- 流式分块：5/5 文本一致；拼接 B 上 presence **0/7 翻转**。
- 解码级联（30 条）：CTC conf≥0.85 走 CTC，CER 0.1517（LLM 0.1469），解码 2.0 s（LLM 3.8 s）。

---

## 接入助手的方式（私有副本，未改共享仓库）

- 新增 `voice_assistant/streaming_dae.py`：3 s 窗 / 2.85 s 步进 / 0.15 s 重叠，后台 worker 逐窗跑 DAE。
- `backend`：`push_stream(pcm)`、`take_streamed_b()`、`transcribe(..., b_path=)`；
  `core.py` 命令分支传 `b_path`；`run_assistant.py` 在录音时喂帧。
- `tsasr_f210/dae_downsample.py`：`TSASR_DAE_DOWNSAMPLE=2` 安装 ×2 池化。
- `demo_switches.py`：presence 2 s 早接受（0.90）、CTC/LLM 级联（0.85）。
- 失败回退：`take_streamed_b()` 返回 None → 走原 `infer`。
- 补丁幂等：`apply_patches.py`。

---

## 怎么复现（板上）

```bash
source /usr/local/Ascend/cann/set_env.sh
cd ~/work/liuzhengxiang/asr_stream
./run_demo.sh --self-test     # 已通过
./run_demo.sh                 # HwHiAiUser 账号，真麦克风
```

- 精度优先：`TSASR_DAE_DOWNSAMPLE=1`、`TSASR_ASR_MODE=llm`
- 关流式：`TSASR_DAE_STREAM=0`
- 极速短句：`TSASR_LSTM_MANIFEST=~om_small/manifest_mix192.json`（B ~1.42 s）

---

## 需要队友知道的风险/待办

1. **全量 DatasetA 未跑**（算佳云关机）；结论基于 12+12 / 30 条样本。
2. **板端多块 OM 路径不可复现**（影响 >3.07 s 的长指令）：同一输入重复运行 B 波形不同。
   这是板端路径问题，与预取无关，建议优先排查。
3. **×2 是近似**：难子集 CER +5.4 pp；demo 固定短语需预验证。
4. **mix 必须与 ×2 配对**；×1+mix 不可用。
5. 真机麦克风/OLED/NPU 都在 **HwHiAiUser** 账号下；其他账号需 `LD_PRELOAD` 且无音频权限。
6. 重启后 op 编译缓存为空：演示前先 `--self-test` 或 `warmup_demo.py`。
