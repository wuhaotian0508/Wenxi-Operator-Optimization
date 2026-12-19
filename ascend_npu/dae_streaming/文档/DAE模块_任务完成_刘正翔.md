# 任务完成：DAE 模块（enrollment/command DAE_extract）

> 任务原文：`enrollment/command DAE_extract；两次 DAE 之间串行，唤醒后的 enrollment DAE 会提前后台执行。`
> DAE 模块由两人共同负责。
> 参考口径：改进前（唤醒预取后）说完响应约 **8.04 s**，enrollment DAE 与用户说话过程重叠。

---

## 1. 做了什么

```text
t0  唤醒确认
    └─ 后台启动 enrollment DAE（A）+ presence 参考编码  ← 与用户说指令重叠
t1  用户说完
    └─ 等 A（通常已完成）→ 只跑 command DAE（B）→ presence → ASR
```

- 两次 DAE 原本串行（A→B），现在 **A 在唤醒后后台执行**，命令结束时关键路径只剩 B。
- 复用同一个 enrollment 音频/文本计算 KCE cue；A 的结果（提纯唤醒、参考特征）在 B 阶段复用。
- 实现位置：`tsasr_f210/model.py` 的 `prepare_enrollment` / `_extract`（团队仓库已有），
  本次补齐了**板端量化、边界处理与降级**：短命令早于 A 完成时等待；失败回退整段路径。

## 2. 关键数据（香橙派 NPU 实测）

| 项 | 数值 |
|---|---:|
| A（enrollment DAE，1.5 s 唤醒） | **2.17 s** |
| A 是否落在关键路径 | **否**（与说话重叠，完全隐藏） |
| B（command DAE，1.94 s 指令） | 2.22 s |
| B（3.1–4.1 s 指令） | 6.2 s（含 3.072 s 分块台阶） |
| 预取后说完 → DAE 完成（短指令） | **≈ B = 2.2 s** |
| 与串行 A+B 对比 | 4.9 s → 2.2 s（短指令，约 2.2×） |

**输出一致性**：A 与串行路径逐样本 bit 一致；B 在多块样本上有板端自身的不可复现噪声（已单独记录）。

## 3. 端到端（助手状态机，模拟麦克风）

| 样本 | 基线（仅预取，beam4） | 当前 demo 栈（×2+mix+流式+cascade） |
|---|---:|---:|
| 4.36 s 指令 | 14.08 s | **3.73 s** |
| 1.94 s 指令 | 9.60 s | 5.28 s（该句 CTC 低置信，回退 LLM） |

> 团队口径的 8.04 s 对应另一批音频；上表是同两条样本的前后对比。当前栈在 4.36 s 指令上
> 比改进前快约 **3.8×**，1.94 s 指令快约 **1.8×**。

## 4. 额外的 DAE 优化（可开关）

| 优化 | 效果 | 精度 |
|---|---|---|
| LSTM 分桶 128–640 | 3.1–4.1 s 指令 B 6.2→3.75 s | 等价（padding） |
| separator 时间 ×2 | 4.36 s 指令 B 6.4→2.3 s | 12+12：CER 0.372→0.426 |
| ATC mix precision OM | 再 −15–18% | ×2 下与 fp32 CER 完全一致 |
| ×2 + mix + 192 桶 | 1.94 s / 2.6 s 指令 B **1.42 / 1.43 s** | 短句文本正确 |
| 分块流式 DAE | 与说话重叠，尾部 ~2.2 s | 5/5 文本一致 |

## 5. 部署

- 一键：`asr_stream/run_demo.sh`（默认 ×2 + mix + 流式 + presence 早接受 + CTC/LLM 级联）。
- 自检：`./run_demo.sh --self-test` **2026-11-17 18:09 通过**（downsample=2/stream=1/early=1/asr=cascade，
  manifest 指向持久 `om_small/manifest_mixboth.json`）；上台前 `python warmup_demo.py` 预热。
- 降级：`TSASR_DAE_DOWNSAMPLE=1`（精度优先）、`TSASR_DAE_STREAM=0`（关流式）、
  `TSASR_ASR_MODE=llm`（关级联）。
- 账号：NPU/音频在 **HwHiAiUser** 下（其他账号需 LD_PRELOAD 且无麦克风权限）。

## 6. 备注与限制

- 板上做的样本量：12 正 + 12 负 + 30 条解码标定；**全量 DatasetA 需要团队 GPU 服务器**（当前关机）。
- ×2 是近似：难子集 CER +5.4 pp；负样本误接受 2→0。demo 短语请预验证。
- 板端多块 OM 路径存在不可复现噪声（影响长指令），已单独记录，建议团队排查。
