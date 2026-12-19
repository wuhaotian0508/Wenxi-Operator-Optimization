# 把流式 DAE 接进助手主程序（私有副本验证）

> 2026-11-13。目标：在**不改共享仓库**的前提下，把分块流式 DAE 接进助手的真实状态机和后端，
> 用模拟麦克风（真实 DatasetA 音频按 20 ms 帧喂入）验证端到端。

## 1. 做法

- 建立私有副本 `~/work/liuzhengxiang/asr_stream/`：复制 `src`、`config`、`examples`、
  `run_assistant.py`，`model` 用符号链接指向共享 model。
- 新增 `src/voice_assistant/streaming_dae.py`：3.0 s 窗口 / 2.85 s 步进 / 0.15 s 重叠，
  后台 worker 逐窗跑 DAE，结束时拼接。
- 最小补丁（`apply_patches.py`，均在副本内）：
  - `backend.prepare_enrollment`：记录唤醒 PCM/文本，初始化流式状态。
  - `backend.push_stream(pcm)`：录音期间把 20 ms 帧喂给流式 worker（A 预取未完成时先缓存）。
  - `backend.take_streamed_b()`：命令结束时取出拼接 B（A 未完成则等待，失败回退）。
  - `backend.transcribe(..., b_path=)`：临时替换 `full._extract`，让 `infer` 用拼接 B，
    presence/ASR 路径完全复用。
  - `core.Assistant.accept`：命令分支传入 `b_path`。
  - `run_assistant.py`：`segmenter.feed()` 后，`state=='command'` 时调用 `push_stream`。
- 测试：`run_stream_test.py` 按 20 ms 帧实时喂入，测 `finish_ms`（收尾+最后一块）、
  `transcribe_ms`（presence+ASR）、`post_ms`（最后一帧到出文本）。

## 2. 遇到的两个部署坑

1. **PYTHONPATH 覆盖**：`set_env.sh` 把 CANN 的 `tbe` 路径写进 PYTHONPATH；如果直接
   `export PYTHONPATH=...`，运行时 op 编译器报 `No module named 'tbe'` → `GEInitialize failed`。
   必须在 `source set_env.sh` 之后**追加**：`PYTHONPATH=$MY_SRC:$THEIR_SRC:$PYTHONPATH`。
2. **静音/短命令先于 A 预取结束**：A 要 2.2 s；1.9–2.6 s 的指令在 A 完成前就结束，
   流式没有启动 → 回退整段路径。已修：`take_streamed_b` 先有界等待 A，再把缓存音频送进流式 worker。

## 3. 实测（第一次运行，beam4）

| id | 指令 | 流式 B | finish | transcribe（presence+ASR） | post | 文本 |
|---|---:|---|---:|---:|---:|---|
| 0 | 4.36 s | ✅ | 3237 ms | 12953 ms | 16.2 s | ✅ 与参考一致 |
| 2 | 2.60 s | ❌ 回退 | 0 | 9190 ms | 9.2 s | ✅ |
| 5 | 1.94 s | ❌ 回退 | 0 | 7524 ms | 7.5 s | ✅ |

- 长指令已经走通：流式 B 生成、presence/ASR 复用、文本正确。
- 回退是短命令早于 A 完成，已打补丁；第二次运行见下。
- 注意：post 的大头是 presence+ASR（beam4 下 7–13 s），DAE 只占 3 s 左右。

## 4. 第二次运行（beam1，等待 A 的补丁）

| id | 指令 | 流式 B | finish | transcribe | post | 文本 |
|---|---:|---|---:|---:|---:|---|
| 0 | 4.36 s | ✅ | 3249 ms | 10951 ms | 14.2 s | ✅ CER 0 |
| 2 | 2.60 s | ✅ | 3612 ms | 5381 ms | 9.0 s | ✅ CER 0 |
| 5 | 1.94 s | ✅ | 3012 ms | 4805 ms | 7.8 s | ✅ CER 0 |

三条都走了流式 B，文本全部与参考一致。

## 5. 加 0.8 s 停顿（更接近真机）

| id | 指令 | 流式 B | finish | transcribe | post | 文本 |
|---|---:|---|---:|---:|---:|---|
| 0 | 4.36 s | ✅ | 3610 ms | 10967 ms | 14.6 s | ✅ CER 0 |
| 2 | 2.60 s | ✅ | 3089 ms | 5445 ms | 8.5 s | ✅ CER 0 |
| 5 | 1.94 s | ✅ | 2601 ms | 4395 ms | 7.0 s | ✅ CER 0 |

- `finish`（收尾 + 最后一块）稳定在 **2.6–3.6 s**，与之前“6 块约 2.2 s/块、流式落后一点”的估计一致。
- 端到端的大头仍是 presence + ASR；DAE 已不是瓶颈。

## 6. 真实 Assistant 状态机

用 `simulate_assistant.py` 把“唤醒 + 0.8 s 停顿 + 指令 + 1 s 静音”按 20 ms 帧喂进
真实的 `Segmenter` + `Assistant`，验证 `core.py` / `run_assistant.py` 的挂钩。

| 尝试 | 唤醒 | 结果 | 说明 |
|---|---|---|---|
| DatasetA `kws_*.wav` | 未进入 command | — | 这些“唤醒音频”不是唤醒词（CTC 解出的是指令开头），离线数据特性 |
| `examples/wake.wav`（合成） | ✅ ‘你好科目’ | NULL，p=0.007/0.015 | 唤醒与指令不同说话人 → presence 正确拒识 |
| 同一样本自己的唤醒 + CTC 文本入别名 | ✅ | ✅ 文本正确，p=0.994/0.997 | 完整链路：唤醒→command→流式 DAE→presence→ASR |

同说话人那次：

| id | 指令 | 结果文本 | presence | inference | 端到端 |
|---|---:|---|---:|---:|---:|
| 0 | 4.36 s | 空调开到制热调到二十五度风量调到百分之三十 | 0.9968 | 14.08 s | 14.78 s |
| 5 | 1.94 s | 打开回家模式吧 | 0.9938 | 9.60 s | 10.30 s |

- `enrollment_prefetch` 正常（A 在说话期间完成），命令走流式 B 后 presence/ASR 全部复用。
- inference 仍由 presence + ASR（beam1 下 ~4–11 s）主导；DAE 已不是瓶颈。
- 注意：DatasetA 的 kws 文件不是真正的唤醒词，离线回归时要用真实唤醒音频或接受别名注入；
  真机 demo 用麦克风不受影响。


## 7. 复现命令（板端）

```bash
source /usr/local/Ascend/cann/set_env.sh
B=/home/HwHiAiUser/work/liuzhengxiang/asr_stream
cd $B
export PATH=/home/HwHiAiUser/work/htw_hjh/asr/.venv/bin:$PATH
export PYTHONPATH=$B/src:/home/HwHiAiUser/work/htw_hjh/asr/src:$PYTHONPATH   # 必须追加，不能覆盖
export NLTK_DATA=$B/model/nltk_data TORCH_DEVICE_BACKEND_AUTOLOAD=0
export TSASR_OP_CACHE=/dev/shm/tsasr-op-cache TSASR_SCRATCH_DIR=/dev/shm/tsasr-f210
export TSASR_PREFETCH_PRESENCE=1 TSASR_NANO_NUM_BEAMS=1
export TSASR_REDIM_MANIFEST=/home/HwHiAiUser/work/htw_hjh/asr/output/f210/redim/manifest.json
export TSASR_LSTM_MANIFEST=/home/HwHiAiUser/work/htw_hjh/asr/output/f210/lstm_manifest_tensor.json

# 后端级：模拟麦克风喂 DatasetA 指令
LD_PRELOAD=/dev/shm/davinci_redirect.so /home/HwHiAiUser/work/htw_hjh/asr/.venv/bin/python \
  run_stream_test.py --ids 0,2,5 --gap 0.8

# 完整状态机：唤醒 + 停顿 + 指令
LD_PRELOAD=/dev/shm/davinci_redirect.so /home/HwHiAiUser/work/htw_hjh/asr/.venv/bin/python \
  simulate_assistant.py --ids 0,5
```

补丁是幂等的：`python3 apply_patches.py`。

## 8. 合并回共享仓库需要的东西

1. `src/voice_assistant/streaming_dae.py`（原样）。
2. `backend.py`：`prepare_enrollment` 记录唤醒、`push_stream` / `take_streamed_b`、
   `transcribe(..., b_path=)`（`apply_patches.py` 里的两段）。
3. `core.py`：command 分支传 `b_path`。
4. `run_assistant.py`：`segmenter.feed` 后按 20 ms 帧调用 `push_stream`。
5. 部署前预热：用 demo 短语集各跑一遍，把相关 shape 的 op 编译缓存暖起来
   （否则首次会触发 GE 编译，几十秒级）。
6. 失败回退：`take_streamed_b` 返回 None 时走原 `infer`（已实现）。

## 9. 可部署的 demo 包（2026-11-14）

副本 `asr_stream/` 里已打包成“一条命令 + 环境变量开关”：

| 文件 | 作用 |
|---|---|
| `run_demo.sh` | 设置 CANN/venv/环境变量，启动 `run_assistant.py`（console 显示） |
| `warmup_demo.py` | 用固定短语集预热（编译形状、暖 op cache），避免上台首次卡顿 |
| `src/tsasr_f210/dae_downsample.py` | `TSASR_DAE_DOWNSAMPLE=2` 时安装 separator ×2 池化 |
| `src/voice_assistant/streaming_dae.py` | 分块流式 DAE（`TSASR_DAE_STREAM=0` 可关） |
| `apply_patches.py` | 幂等补丁（已应用） |

```bash
./run_demo.sh --self-test          # 加载 + 预热自检（已验证通过）
python warmup_demo.py              # 用 demo 短语暖机
./run_demo.sh                      # 真麦克风演示
TSASR_DAE_DOWNSAMPLE=1 ./run_demo.sh   # 精度优先（原样 DAE）
TSASR_DAE_STREAM=0 ./run_demo.sh       # 关闭流式
```

**已验证**：

- `run_demo.sh --self-test` 在 `downsample=2 stream=1 beams=1` 下通过，模型加载与预热正常。
- 完整状态机（唤醒→command→流式 DAE→presence→ASR）在模拟麦克风下出字正确。
- 目录已 `chgrp HwHiAiUser + g+rX`，HwHiAiUser 账号可读可执行。

**环境限制**：

- 麦克风/扬声器设备节点的 ACL 只给 `HwHiAiUser` 用户（不是 audio 组），
  `liuzhengxiang` 账号打不开 ALSA；**真机演示请用 HwHiAiUser 登录**。
- NPU 同理（`HwBaseUser`/`HwDmUser`）；HwHiAiUser 上可直接跑，无需 LD_PRELOAD。
- 若在无 root 的账号上排练，用 `simulate_assistant.py`（文件模拟麦克风）即可。

## 10. demo 配置下的状态机复测（×2 + 流式）

| id | 指令 | 结果 | presence | inference | 端到端 |
|---|---:|---|---:|---:|---:|
| 0 | 4.36 s | 空调开到制热调到二十五度风量调到百分之三十 | 0.9959 | 13.83 s | — |
| 5 | 1.94 s | 打开回家模式吧 | 0.9938 | 9.38 s | — |

文本正确、presence 接受；相对原样（14.08/9.60 s）只快 0.2 s，因为**端到端被 presence+ASR 主导**，
DAE 的 ×2 收益被流式尾部掩盖。要看 DAE 本身的收益，用非流式路径（4.36 s：6.4→2.3 s）。

## 11. 上台前的清单

1. 用 **HwHiAiUser** 账号登录（NPU/音频都通），或给演示账号加 NPU/audio 权限。
2. 先跑 `./run_demo.sh --self-test` 确认模型加载；再跑 `warmup_demo.py` 暖形状。
3. 选择配置：`TSASR_DAE_DOWNSAMPLE=2`（快）/ `1`（准），`TSASR_DAE_STREAM=1/0`。
4. 彩排：没有麦克风时用 `simulate_assistant.py --ids ...`（文件模拟）。
5. 现场若麦克风/模型异常：`--display console` 可看到事件流；回退到原样 DAE 重启即可。
6. 模型加载约 60–90 s，建议演示前先启动并保持进程常驻。

## 12. demo 开关实测（presence 早接受 / CTC 解码）

同一条命令链路（×2 关闭、beam1），4 条样本：

| 变体 | 4.36 s | 2.60 s | 1.94 s | 3.24 s | 文本 |
|---|---:|---:|---:|---:|---|
| 基线（presence 全长 + LLM） | 17.3 s | 7.7 s | 6.6 s | 14.5 s | 4/4 |
| **presence 2 s 早接受** | **15.4 s** | 7.2 s | 6.4 s | 15.4 s（未命中罚 0.9 s） | 4/4 |
| **CTC 解码** | **9.8 s** | 4.5 s | 3.7 s | 8.9 s | 3/4（“郭顶→郭鼎”） |
| **早接受 + CTC** | **8.0 s** | 3.9 s | 3.7 s | 9.8 s | 3/4 |

- 早接受：长指令命中时省 1.8 s；3.24 s 样本 2 s 概率 0.95 边缘未命中，反而多付 0.9 s。
- CTC：解码 8.1 s→0.64 s；文本 3/4，错在专有名词。
- 两个开关都已做成 env（`TSASR_PRESENCE_EARLY`、`TSASR_ASR_MODE`），启动脚本默认 `early=1`、
  `asr=llm`；CTC 仅建议在固定短语 demo 上临时打开。

## 13. CTC→LLM 置信度级联（30 条标定）

| 解码 | CER | 平均解码 |
|---|---:|---:|
| LLM beam1 | 0.1469 | 3772 ms |
| 纯 CTC | 0.2559 | 638 ms |
| 级联 0.80 | 0.1564 | 1910 ms |
| **级联 0.85** | **0.1517** | **2000 ms** |
| 级联 0.88 | 0.1469（与 LLM 持平） | 2250 ms |
| 级联 0.98 | 0.1469 | 3135 ms |

- 置信度取“非空白帧的平均最大概率”（概率，不是 log）；0.85 时约 47% 的样本走 LLM。
- 开关：`TSASR_ASR_MODE=cascade`、`TSASR_CTC_CONF=0.85`（或 0.88 求 CER 持平）。

**集成实测**（×2 + 流式 + presence 早接受 + 级联）：

| id | 指令 | 文本 | presence | 端到端 |
|---|---:|---|---:|---:|
| 0 | 4.36 s | ✅ | 0.9972 | **3.92 s** |
| 5 | 1.94 s | ✅ | 0.9940 | 5.84 s（该句 CTC 置信度低，回退 LLM） |

- 相比基线（14.08 s / 9.60 s）大幅下降；短句偶尔回退 LLM 是级联的正常行为。
