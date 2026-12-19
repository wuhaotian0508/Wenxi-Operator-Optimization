# 香橙派 F210：多块 OM LSTM 的稳定性问题（2026-11-12）

> 排查 DAE 预取时发现，**与预取无关**：只要指令音频超过 3.072 s，板端 command DAE 的输出
> 在重复运行时不可复现。短指令（单块）完全 bit 一致。本文记录现象、隔离复现与建议。

## 1. 现象（真实 F210 权重、DatasetA 音频）

同一进程内对同一条样本连续调用 3 次 `model._extract(wake, command, text)`，比较 `command_B_listen.wav`：

| 样本 | 指令时长 | 分块数 | 第 2 次 vs 第 1 次 | 第 3 次 vs 第 1 次 | 预取路径 vs 第 1 次 |
|---|---:|---:|---|---|---|
| pos_0 | 4.36 s | 2 | maxerr 0.306，corr 0.914 | 0.266，0.918 | 0.294，0.919 |
| pos_20 | 7.93 s | 3 | 0.607，0.821 | 0.563，0.843 | 0.650，0.821 |

- 波形峰值也在变（pos_20：0.57–0.63），不是简单的符号/缩放差异。
- 而 ≤3.072 s 的 6 条样本，串行与预取路径的 B **md5 完全相同**（`dae_split_npu_p2.json`）。
- 端到端识别文本在两次运行中一致，但波形与 presence 特征不可复现。

脚本：`pi/dae_determinism.py`。

## 2. 隔离复现（不加载 F210，只用 OM 路径）

`pi/om_determinism.py`：随机初始化一个 `nn.LSTM(128,256,bidirectional=True)`，用板端
`lstm_manifest_tensor.json` 的 `temporal` OM 包装，输入 `[1, 513, 128]`（384+129，两块的边界形状），
连续调用 3 次：

```text
call 0: finite=262656/262656  peak=0.117
call 1: finite=233476/262656  peak=512.0
call 2: finite=227392/262656  peak=512.0
```

`pi/om_determinism2.py` 进一步区分：

| 变体 | 结果 |
|---|---|
| A. 同一 OmLSTM 连续 3 次 | 第 1 次有限，第 2/3 次出现非有限值，峰值 512 |
| B. 每次新建 OmLSTM、共用同一个 kernel pool | 3 次都有非有限元素；峰值 0.104/0.102/… 或 512 |
| C. 每次新建 pool（重新加载 OM） | 仍有非有限元素，峰值 ~0.11 |

> 随机权重会让隐状态更容易溢出，所以"出现 NaN"不能直接推断 F210 实际输出非法；
> 但**相同输入、相同权重、重复调用结果不同**这一点与随机权重无关，是路径本身的问题。

### 2.2 追加：不是"分块"本身，而是"时间步 > 384"

又用 512 步 temporal 桶做了交叉验证（`pi/_pi_results/bucket384|bucket512`）：

| 指令 | 帧数 | 384 桶路径 | 512 桶路径 |
|---:|---:|---|---|
| 3.58 s | 448 | 2 块（6.18 s） | **1 块（3.74 s）** |
| 3.63 s | 454 | 2 块（6.23 s） | **1 块（3.75 s）** |
| 4.36 s | 545 | 2 块（6.56 s） | 2 块（8.22 s，更慢） |
| 7.93 s | 991 | 3 块（9.68 s） | 2 块（9.53 s） |

- 448/454 帧在 512 桶下是**单次调用**，但同一样本跑两次，B 的 md5 仍不同
  （`63a2…` vs `b1ea…`、`fac7…` vs `dbbe…`）。
- 反观 ≤3.072 s（≤384 帧）的样本，384 桶下重复运行 bit 一致。
- 因此问题更像"**时间步超过 384 的 command DAE 路径本身**"，而不是 `chunked_bidirectional`
  的跨块状态传递；排查时建议同时对 512 桶单次调用做重复性检查。
- 这也说明：**多桶提速的数值对比会被该问题污染**，在修好之前不应把 3.1–4.1 s 样本的
  B/文本差异归因于桶大小。速度收益（6.2→3.7 s）是实测的，稳定性收益要等修复。

## 3. 与代码的对应

- 只有 `steps > capacity_steps(384)` 时才走 `chunked_bidirectional`（`src/tsasr_f210/om_lstm.py:14`）。
- 该路径把 `hidden[:1, :batch]` 作为下一块的初始状态，并在 `_run_direction` 内
  pad 到 `capacity_batch`、缓存 `pool.lengths[(role, steps)]`、懒加载 `reverse_*` 权重。
- `OmModel.run_tensors` 每次新建输出张量，并在返回前 `synchronize_stream`（`acl_model.py:106-113`），
  单次调用看起来是同步的；问题更可能出在**多次调用之间的 device 侧缓冲区/状态生命周期**，
  或 OM 图对 384 步 padding 的处理。
- 团队的 `output/f210/lstm_chunks_validation.json` 只验证了**单次** `[1,513,128]`（maxerr 6e-4），
  没有覆盖重复调用与 finite 检查。

## 4. 影响

- DatasetA 正样本 78.5% 为 1 块（≤3.072 s），21% 为 2 块，8 条 3–4 块。
- 这批长指令的 DAE 输出每次运行都不同，**CER/RR 与 presence 概率存在不可复现噪声**，
  也解释了为什么板端 20 条 A/B 结果里文本偶有变化。
- 与 DAE 预取无关：串行路径自身就不复现；预取只是把同一条路径换个线程/时序执行。

## 5. 建议

1. **先加回归**：对 `[1,384]`、`[1,513]`、`[1,900]` 三种长度，各重复 5 次，断言
   `isfinite` 且逐对最大误差 < 1e-3；把结果并入 `tests/`。
2. 检查 `chunked_bidirectional` 的状态传递与缓存对象在多次调用间的复用
   （`pool.lengths`、`reverse_*` 懒加载、`zeros`、以及每块输出张量的生命周期）。
3. 修复前，长指令（>384 步）的板端评测至少重复 3 次取中位，并在报告里标注"不可复现"。
4. 如果短期无法定位，可考虑按 384 步**独立分段**跑 DAE（每段重置隐状态）作为对照，
   量化"跨块状态"对输出与 CER 的实际影响；但这是改变语义的实验，不能默认开启。

## 6. 复现

```bash
source /usr/local/Ascend/cann/set_env.sh
cd /home/HwHiAiUser/work/htw_hjh/asr
export PYTHONPATH=$PWD/src:$PYTHONPATH TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
       TSASR_OP_CACHE=/dev/shm/tsasr-op-cache
LD_PRELOAD=/dev/shm/davinci_redirect.so .venv/bin/python \
  /home/HwHiAiUser/work/liuzhengxiang/{dae_determinism.py,om_determinism.py,om_determinism2.py}
```
