# Wenxi Operator & Parallel Inference Optimization (GPU CUDA + Ascend 310B1 NPU)

面向多模型“认人抗噪”目标说话人实时语音助手（**闻析 / Wenxi**）的**跨平台算子定制、算子融合与流式并行推理加速工程**，完整收录了**服务器 NVIDIA GPU（`gpu_cuda/` · RTX 4090 D）**与**端侧香橙派 Orange Pi AI Pro（`ascend_npu/` · Ascend 310B1 · CANN 8.5 / Ascend C）**两套平台的优化实现、自定义算子与评测基准。

---

## 一、核心要解决的问题与优化成果总览

为了让语音助手在嘈杂多人环境中**只听唤醒它的目标说话人指令**，系统需要串联 **唤醒词检测（CTC）→ 目标人声分离（KCE + DAE-TSE）→ 三模型联合声纹核验（ReDimNet2 + CAM++ + WavLM Persona）→ 语音大模型转写（FunASR-Nano + Qwen3-0.6B LoRA）**。本工程分别针对高吞吐服务器 GPU 与 20 TOPS 单芯片端侧开发板解决了算子数据搬运、静态图补零浪费与跨阶段流水调度三大瓶颈。

### 1. 服务器 GPU 端（RTX 4090 D · `gpu_cuda/`）

| 优化模块 | 解决的痛点与并行/算子方法 | 实测延迟变化 | 收益指标 | 代码位置 |
|---|---|---:|---:|---|
| **CLAP-IPA 候选合批** | 两路分离声源合并为 `batch=2` 单次前向 + Phone LRU 缓存，提高权重复用 | `24.891 → 8.794 ms` | **2.831×** | `gpu_cuda/benchmarks/benchmark_rejection_batching.py` |
| **ReDimNet 候选合批** | 两路候选声源同批并行推理，摊薄核函数启动与 Python 调度开销 | `69.890 → 45.505 ms` | **1.536×** | `gpu_cuda/benchmarks/benchmark_rejection_batching.py` |
| **KCE Attention 融合 + 缓存** | 13 层 Q/K/V 小矩阵合并为单次 `F.linear` + PyTorch SDPA + 固定关键词 K/V LRU-128 缓存 | `18.122 → 13.781 ms` | **1.315×**（零误差） | `gpu_cuda/src/dae_tse/kce/model/NetModules.py` |
| **DAE 共享条件特征** | 唤醒段与指令段复用同一 128 维目标条件向量 + cuDNN fused `nn.LSTM` | `121.985 → 107.088 ms` | **1.139×** | `gpu_cuda/src/dae_tse/wesep/modules/common/text.py` |
| **Fun-ASR vLLM 后端** | 接入 `AutoModelVLLM`（PagedAttention + KV Cache + 内部 CUDA Graph + BF16） | `227.519 → 83.885 ms` | **2.712×** | `gpu_cuda/scripts/run_f4_funasr_vllm.py` |
| **局部编译 + 分支裁剪** | 仅编译 `audio_encoder`（`reduce-overhead`）+ 裁掉不用的时间戳 CTC 分支 | `74.409 → 51.438 ms` | **1.447×** · 峰值显存 **-26.7%** | `gpu_cuda/scripts/run_f4_funasr_vllm.py` |

---

### 2. 端侧香橙派 AI Pro（Ascend 310B1 · `ascend_npu/`）

| 优化模块 | 解决的痛点与算子定制/流式调度机制 | 实测收益与指标 | 代码位置 |
|---|---|---|---|
| **FSMN C0 自定义内核（Ascend C）** | 消除 Encoder 70 层卷积反复转换 `NC1HWC0` 格式的搬运开销：`__aicore__` 核函数做 16 通道对齐 `Gather` + FP32 保序累加 + 片上 UB `16×16 TransDataTo5HD` 直出硬件格式 | 单算子 **`4.02 → 0.293 ms`（~13.7×）**；Nano 独立 p50 降 `4.8%–5.1%`；整链 p50 降 `1.58%–7.44%` | `ascend_npu/htw_hjh/custom_ops/ascendc_fsmn_c0/op_kernel/fsmn_c_zero_exact.cpp` |
| **融合 RMSNorm & SiLU-Mul 内核** | Ascend C 自定义算子替换 Qwen3-0.6B 全部 **113 处 RMSNorm**（附 W8A8 量化内核探索），消除零散归一化中间张量读写 | Nano 独立降 `2.37%`，联合 Gate 降 `4.39%`，输出文本完全一致 | `ascend_npu/nano_llm_ops/fused_ops/op_kernel/rms_norm_nd_custom.cpp` |
| **Qwen3 预排布 + 投影融合 + GQA** | 加载期冻结权重转 NPU 物理格式；QKV 与 Gate/Up 合并（28 层投影 `197 → 113`，保留 LoRA）；联合 RoPE + 16Q/8KV 免复制 | 四项组合使 Nano 降时 **10.87%**（`3.003 → 2.677 s`）；配合 `Beam=4→1` 再降 **12.5%–17.3%** | `ascend_npu/nano_llm_ops/projection_workspace.py`、`ascend_npu/htw_hjh/asr_system_v1/src/tsasr_f210/nano_optim.py` |
| **DAE 七档静态桶 OM + FP16 LSTM** | 按语音实际长短划分 Band 7 档（`112~384`）+ Temporal 4 档最小桶，消除短语音补零白算；FP16 静态 LSTM OM | 单窗最高省时 **29.37%**；FP16 LSTM 热请求快 **7.86%**（CER 无损）；连续 F210 从 `18.264 → 9.419 s`（**1.94×**） | `ascend_npu/htw_hjh/custom_ops/ascendc_fsmn_c0/host_and_benchmarks/build_band_buckets.py`、`ascend_npu/dae_streaming/` |
| **边说边算流水 + 单 NPU 防竞争仲裁** | 唤醒后台异步提声纹 + `2s/3s` 流式分窗 + `300 ms` 静音早启候选；实测单颗 NPU 多流并发抢带宽反致解码变慢（`4.22 → 7.13 s`），确立 `cpu_npu` 准备重叠 + 端点后 `Presence → Nano` 严格串行 | 短指令（`1.54 s`）说完后仅等 **3.662 s** 出字；GPIO 直驱 OLED 刷新 `2.53 → 0.04 s` | `ascend_npu/htw_hjh/asr_system_v1/pipeline.py`、`ascend_npu/dae_streaming/asr_stream/` |

---

## 二、仓库目录结构

```text
Wenxi-Operator-Optimization/
├── gpu_cuda/                                    # 服务器 GPU (CUDA / PyTorch / vLLM) 算子与推理优化工程
│   ├── config/ & patches/                       # 算子优化配置与注意力 SDPA 补丁
│   ├── src/dae_tse/                             # KCE QKV 融合、Cross-KV LRU 缓存与共享条件特征源码
│   ├── scripts/ & benchmarks/                   # vLLM + 局部编译入口、候选合批与分阶段显存基准
│   └── results/                                 # RTX 4090 D 实测 JSON 结果
├── ascend_npu/                                  # 香橙派 AI Pro (Ascend 310B1) 端侧算子与流式系统工程
│   ├── htw_hjh/                                 # 主系统集成、70 层 FSMN C0 内核、七桶静态 OM 与单 NPU 竞争仲裁
│   │   ├── custom_ops/ascendc_fsmn_c0/          # 70 层 FSMN C0 Ascend C (__aicore__) 内核与七桶构建脚本
│   │   ├── asr_system_v1/                       # 端侧正式版实时流式识别系统（麦克风 + OLED + PCM 验收）
│   │   ├── system_experiments/                  # 单 NPU 多流并发竞争基准与关键路径剖析
│   │   └── om_and_f210/                         # F210 静态 OM 编译脚本、推理包装与硬件单元测试
│   ├── nano_llm_ops/                            # FunASR-Nano / Qwen3 融合算子与解码引擎优化
│   │   ├── fused_ops/ & quant_ops/              # 113 处融合 RMSNorm、SiLU-Mul 与 W8A8 量化 Ascend C 内核
│   │   ├── pocketllm/                           # 端侧轻量 LLM 推理运行时与 C++/Python 绑定
│   │   └── *.py / *.sh                          # 权重预排布、投影融合、GQA 与 Beam 解码基准套件
│   └── dae_streaming/                           # DAE 语音分离流式化、分块预取与多 OM 稳定性研究
│       ├── asr_stream/                          # 流式分窗模拟、后台预取与开关对照实验
│       ├── reports/ & 文档/                      # DAE 分块边界、降采样与端到端重叠评测记录
│       └── *_check_pi.py                        # 香橙派板端分桶与流式前缀校验脚本
└── docs/                                        # 跨平台技术报告与树莓派→香橙派迁移总结
```

---

## 三、快速复现指南

> 大体积模型权重（`.pt` / `.onnx` / `.om`）与音频数据集未随源码上传；运行前请按各子目录 `config/` 挂载本地模型路径。

### 1. 服务器 GPU 端（`gpu_cuda/`）
```bash
cd gpu_cuda
python scripts/benchmark_kce_attention_optimizations.py
bash scripts/run_f4_funasr_vllm.sh
```

### 2. 香橙派 Ascend 310B1 端侧（`ascend_npu/`）
```bash
# 1) 编译校验 70 层 FSMN C0 Ascend C 内核
cd ascend_npu/htw_hjh/custom_ops/ascendc_fsmn_c0/host_and_benchmarks
python build_fsmn_c0.py && python probe_fsmn_c0.py

# 2) 编译 113 处融合 RMSNorm & SiLU-Mul Ascend C 内核
cd ../../../../nano_llm_ops
bash build_fused.sh && python probe_fused.py

# 3) 启动端侧完整优化版实时语音助手（支持 PCM 验收或 USB 麦克风 + OLED 离线交互）
cd ../htw_hjh/asr_system_v1
./run_system_optimized.sh --device npu:0
./run_live_assistant.sh
```

---

## 四、致谢（Acknowledgments）

本仓库整理自上海交通大学“闻析”多说话人抗干扰实时语音识别项目与《并行计算与算子编程》课程实践。衷心感谢项目团队队友 **何俊豪、蔡秉浩、刘正翔、刘可唯** 等同学在端侧模块协作开发、融合算子探索与流式分离实验中的共同付出，感谢 **张王优老师** 的悉心指导，并感谢《并行计算与算子编程》课程教师与助教的指导。
