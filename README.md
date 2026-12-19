# Wenxi Operator & Parallel Inference Optimization (GPU CUDA + Ascend 310B1 NPU)

面向多模型抗干扰目标说话人语音指令识别系统（**闻析 / Wenxi**）的**跨平台算子定制、算子融合与流式并行推理加速工程**，完整整合了**云端 NVIDIA GPU（RTX 4090 D · PyTorch / SDPA / vLLM）**与**端侧香橙派 Orange Pi AI Pro（Ascend 310B1 · CANN 8.5 / Ascend C / `torch_npu`）**两套平台的优化实现与复现基准。

---

## 一、全链路架构与核心性能收益总览

系统串联了 **唤醒词检测（CTC）→ 关键词引导目标语音分离（KCE + DAE-TSE/BSRNN）→ 多模型说话人存在性验证（Presence：ReDimNet2 + CAM++ + WavLM Persona）→ 大模型语音识别（FunASR-Nano Encoder + Qwen3-0.6B LoRA）**。通过三层 Profiling（端到端真实 PCM 时钟层、Host 调度同步层、CUDA / NPU Event 算子层），分别针对高吞吐服务器 GPU 与单 NPU 资源受限端侧制定了差异化并行与算子方案。

### 1. 服务器 GPU 端（RTX 4090 D · `gpu_cuda/`）

| 模块 / 优化项 | 核心并行与算子机制 | 实测延迟变化 | 独立加速比 / 收益 | 代码位置 |
|---|---|---:|---:|---|
| **CLAP-IPA 候选合批** | `candidate 1/2` 合并为 `batch=2` 单次前向 + Phone LRU 缓存 | `24.891 → 8.794 ms` | **2.831×** (`-16.1 ms`) | `gpu_cuda/benchmarks/benchmark_rejection_batching.py` |
| **ReDimNet 候选合批** | 两路分离声源同批并行推理，摊薄核启动与 Python 调度 | `69.890 → 45.505 ms` | **1.536×** (`-24.4 ms`) | `gpu_cuda/benchmarks/benchmark_rejection_batching.py` |
| **KCE Attention 融合 + 缓存** | 13/13 Self-Attn QKV 单 `F.linear` 融合 + PyTorch SDPA（Flash/CUTLASS）+ Cross-KV LRU-128 缓存 | `18.122 → 13.781 ms` | **1.315×**（最大误差 `0`） | `gpu_cuda/src/dae_tse/kce/model/NetModules.py` |
| **DAE 共享 KCE Cue** | Wake 与 Command 分支复用同一 128 维目标条件特征 + cuDNN fused `nn.LSTM` | `121.985 → 107.088 ms` | **1.139×** (`-14.9 ms`) | `gpu_cuda/src/dae_tse/wesep/modules/common/text.py` |
| **Fun-ASR vLLM 后端** | `AutoModelVLLM`（PagedAttention + KV Cache + 内部 CUDA Graph + BF16） | `227.519 → 83.885 ms` | **2.712×** (`-143.6 ms`) | `gpu_cuda/scripts/run_f4_funasr_vllm.py` |
| **局部 `torch.compile` + 裁剪** | 仅编译 `audio_encoder`（`dynamic=True, reduce-overhead`）+ 剥离 timestamp-only CTC 分支 | `74.409 → 51.438 ms` | **1.447×** + 减显存占用 | `gpu_cuda/scripts/run_f4_funasr_vllm.py` |

> **统计口径说明**：上述加速比来自各模块受控独立基准（不可直接跨模块相乘）；KCE Cross-KV 单 GEMM 融合在检测到真实权重的 K/V `LayerNorm` 参数不同时会自动安全回退，保证数值严格一致。

---

### 2. 端侧香橙派 AI Pro（Ascend 310B1 · `ascend_npu/`）

| 模块 / 优化项 | 核心算子定制、静态图与流式调度机制 | 实测收益与指标 | 代码位置 |
|---|---|---|---|
| **FSMN C0 自定义内核（Ascend C）** | `__aicore__` 核函数保持原顺序 FP32 乘加累加，经 `TransDataTo5HD` 16×16 UB 转置直出 `NC1HWC0` 布局，消除 Encoder 70 层中间布局搬运 | 单算子均摊 **`4.02 → 0.293 ms`（~13.7×）**；Nano 独立 p50 降 `4.8%–5.1%`；整链 p50 降 `1.58%–7.44%` | `ascend_npu/custom_ops/ascendc_fsmn_c0/op_kernel/fsmn_c_zero_exact.cpp` |
| **融合 RMSNorm & SiLU-Mul 内核** | Ascend C 自定义算子替换 Qwen3-0.6B 全部 **113 处 RMSNorm**，合并归约与缩放，消除中间张量读写 | Nano 独立降 `2.37%`，Presence/Nano 联合降 `4.39%`，输出文本零偏差 | `ascend_npu/custom_ops/ascendc_fused_rmsnorm_silu/op_kernel/rms_norm_nd_custom.cpp` |
| **Qwen3 预排布 + 投影融合 + GQA** | 加载期冻结权重转 NPU 物理格式；QKV 与 Gate/Up 融合（28 层投影模块 `197 → 113`，保留 LoRA）；联合 RoPE + 16Q/8KV 分组直算免复制 | 四项组合使 Nano 独立降时 **10.87%**（`3.003 → 2.677 s`）；配合 `Beam=4→1` 再降 **12.5%–17.3%** | `ascend_npu/asr_system_v1/src/tsasr_f210/nano_optim.py` |
| **DAE 七档静态桶 OM + FP16 LSTM** | Band 方向 7 档（`112/128/208/224/256/288/384`）+ Temporal 4 档按实际长度选最小桶降填充；FP16 静态 LSTM OM + `mmap` 加载 | 单窗降时 **3.73%–29.37%**；FP16 LSTM 热请求快 **7.86%**（20 条 DatasetA CER 无损）；连续 F210 提速 **1.94×**（`18.264 → 9.419 s`） | `ascend_npu/asr_system_v1/src/tsasr_f210/om_lstm.py` |
| **跨阶段流式与单 NPU 竞争仲裁** | 唤醒后台异步预取 Cue/A/三路参考 + `2s/3s` 流式分窗（重叠 `150 ms`）+ `300 ms` 静音早启候选 DAE + 实证确立端点后 `Presence → Nano` 串行避让单 NPU 争用 | 短指令（`1.54 s`）端点后延迟 **3.662 s**，长指令（`6.76 s`）端点后延迟 **10.858 s**；OLED GPIO 刷新 `2.53 → 0.04 s` | `ascend_npu/asr_system_v1/pipeline.py`、`src/voice_assistant/streaming_dae.py` |

---

## 二、仓库目录结构

```text
Wenxi-Operator-Optimization/
├── gpu_cuda/                                  # 服务器 GPU (CUDA / PyTorch / vLLM) 优化工程
│   ├── config/operator_optimization_profile.json
│   ├── src/dae_tse/                           # KCE QKV 融合、SDPA、Cross-KV LRU 缓存与 DAE 源码
│   ├── patches/                               # ReDimNet / Persona SDPA 注意力补丁
│   ├── scripts/                               # KCE 消融基准、FunASR AutoModelVLLM + 局部编译入口
│   ├── benchmarks/                            # CLAP/ReDimNet 候选合批、MossFormer 编译与显存基准脚本
│   └── results/                               # RTX 4090 D 实测 JSON 结果记录
├── ascend_npu/                                # 香橙派 AI Pro (Ascend 310B1) 端侧算子与实时系统
│   ├── custom_ops/
│   │   ├── ascendc_fsmn_c0/                   # 70 层 FSMN C0 直出 NC1HWC0 Ascend C 内核与 PyTorch 绑定
│   │   └── ascendc_fused_rmsnorm_silu/        # 113 处融合 RMSNorm 与 SiLU-Mul Ascend C 内核工程
│   ├── asr_system_v1/                         # 端侧完整实时流式目标说话人识别系统（含麦克风/OLED/回放验收）
│   └── om_and_ablation/                       # DAE/ReDim/CTC 静态 OM 构建脚本、单元测试与组件消融工具
└── docs/                                      # 详细技术报告与性能剖析文档
    ├── GPU_Infra_Optimization_Summary_ZH.md
    ├── GPU_F4_Experiment_Report_ZH.md
    ├── OrangePi_Ascend310B1_System_Optimization_ZH.md
    └── OrangePi_F210_Acceleration_Report_ZH.md
```

---

## 三、快速运行与复现说明

> 模型权重（FunASR-Nano、DAE-TSE、ReDimNet2、CAM++、WavLM、CLAP-IPA）与测试音频体积较大，未随源码仓库上传；运行时请按对应目录下的 `config/` 或环境变量挂载本地模型路径。

### 1. GPU 端算子消融与推理基准（`gpu_cuda/`）
环境要求：Linux / Windows + NVIDIA GPU，Python ≥ 3.10，PyTorch ≥ 2.4（推荐 `2.9+cu126`），可选 `vllm` + `funasr`。

```bash
cd gpu_cuda

# 1) 运行 KCE QKV 融合 + SDPA + Cross-Attention K/V Cache 消融与数值误差核验
python scripts/benchmark_kce_attention_optimizations.py

# 2) 运行 FunASR AutoModelVLLM + Audio Encoder 局部 torch.compile + CTC 裁剪推理
bash scripts/run_f4_funasr_vllm.sh

# 3) 复现四组门控方案在冻结特征上的 CER / RR 评测校验
bash scripts/reproduce.sh
```

### 2. 端侧 Ascend 310B1 自定义算子与实时流式服务（`ascend_npu/`）
环境要求：Orange Pi AI Pro 20T（Ascend 310B1），CANN 8.5，Python 3.10 + PyTorch 2.6 + `torch_npu` 2.6。

```bash
# 1) 编译 Ascend C FSMN C0 自定义内核
cd ascend_npu/custom_ops/ascendc_fsmn_c0/host_and_benchmarks
python build_fsmn_c0.py && python probe_fsmn_c0.py

# 2) 启动端侧完整优化版常驻流式语音服务（七桶 DAE + FSMN C0 + 融合 RMSNorm + 预排布 + Beam=1）
cd ../../../asr_system_v1
./run_system_optimized.sh --device npu:0

# 3) 运行固定 PCM 音频流端到端波形/Token 一致性与延迟验收
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  python -u scripts/smoke_pcm.py --cases short negative

# 4) 现场接入 USB 麦克风与 OLED 离线实时交互
./run_live_assistant.sh
```

---

## 四、团队协作与课程说明

本仓库整理自上海交通大学“闻析”多说话人抗干扰语音识别项目（挑战杯“揭榜挂帅”擂台赛 & 《并行计算与算子编程》课程实践），涵盖团队在算子级优化、静态图分桶、推理引擎适配以及单 NPU 跨阶段流水线调度上的工程沉淀。详细实验边界、负优化排查及模块归属说明参见 [`docs/`](docs/) 目录下的技术报告。
