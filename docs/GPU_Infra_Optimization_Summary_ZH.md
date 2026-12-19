# Infra优化总结

[image](https://udtkdfu8mk.feishu.cn/space/api/box/stream/download/asynccode/?code=ZDU3Y2I5ZGU2Zjc4NTI0YjAzYjczYjAzMDQ4YTM0MTNfYlNQblREd0xFVVB0VUFxRnI0aG9VNkZHQTRaV1ZDMXNfVG9rZW46VHYwdmJ2SjJMb2lCUjF4VkNPdGN2QUVsbnRnXzE3OTUwMTg4MDE6MTc5NTAyMjQwMV9WNA&add_watermark=true&scene_type=CCM)

> 本文只总结 Former-Version-4。所有“优化前”优先指对应模块关闭该优化时的原始实现，不使用 Former-Version-1 作为零优化基准。不同模块的 benchmark 条件不同，不能把各个加速倍数相乘。

## F4 中真正的专用算子和实现方式

这里的“专用算子”主要是对 PyTorch 模块执行路径做改写，F4 没有自定义 CUDA `.cu` kernel。KCE 使用 PyTorch 的 `F.linear` 和 `F.scaled_dot_product_attention`；ASR 的 PagedAttention、KV cache 和 CUDA Graph 由 FunASR/vLLM 内部实现。

### 1. Self-attention 的 QKV fusion

原始写法要分别执行三次线性层：

```text
Q = Linear(x)
K = Linear(x)
V = Linear(x)
```

F4 在模型加载后把三个权重沿输出维拼成一个大权重，把三个 bias 拼成一个大 bias，然后执行一次 `F.linear(x, fused_weight, fused_bias)`，最后沿最后一维切成 Q、K、V。实现位于 `kce/model/NetModules.py` 的 `MultiHeadAtt.fuse_for_inference()` 和 `forward_qkv()`。实际 checkpoint 中 13/13 个 self-attention 模块启用。

### 2. Cross-attention 的 K/V fusion

cross-attention 的 K、V 也可以合成一次线性投影：先把 K/V 的 projection 权重和 bias 拼接，再一次 `F.linear` 后切成 K、V。不过 K 和 V 前面各有一个 LayerNorm，只有两个 LayerNorm 类型和参数完全相同时才能安全合并。F4 用 `_kv_shared_norm` 检查这一条件；当前真实 checkpoint 的 LayerNorm 不同，因此该 fusion 自动回退到两条原始路径，保证数值一致。

### 3. Cross-attention 的 K/V cache

keyword 不变时，每一层 cross-attention 的 K/V 投影结果不变。F4 首次处理 keyword 时逐层计算并保存 `(K,V)`，后续请求直接把缓存传入 attention，跳过 LayerNorm 和 K/V projection。缓存键包含 keyword token 和长度，使用 `OrderedDict` 做 LRU 淘汰，默认容量 128；模型切换 device、加载权重或进入训练模式时清空。实现位于 `wesep/modules/common/text.py` 的 `_prepare_keyword_states()`，以及 `kce/model/AEDKWSASRPhone.py` 的 `prepare_cross_kv_cache()`。

### 4. SDPA 统一注意力算子

F4 把手写的 `QKᵀ → scale → mask → softmax → AV` 路径替换为 `F.scaled_dot_product_attention(q, k, v, attn_mask=...)`。PyTorch 根据 dtype、shape 和 mask 自动选择 FlashAttention、memory-efficient/CUTLASS 或 math backend。需要返回 attention map 的诊断模式仍会额外计算 score；正常推理不返回 map。

### 5. cuDNN fused LSTM

DAE 的时间建模使用标准 `nn.LSTM`，输入整理为 batch-first 的连续张量后交给 PyTorch/cuDNN。F4 没有手写逐时间步循环，因此可以使用 cuDNN 的 fused RNN/LSTM kernel；这属于框架后端算子，不是 F4 自己实现的 CUDA kernel。

### 6. vLLM 后端算子

F4 通过 `AutoModelVLLM(..., dtype="bf16", enforce_eager=False)` 接入 vLLM。PagedAttention、LLM KV cache 和 CUDA Graph 由 vLLM 内部负责，F4 代码只负责选择后端并预热；这些算子的内部实现不在 F4 checkout 中。F4 另外对 `engine.audio_encoder` 调用 `torch.compile(dynamic=True, mode="reduce-overhead")`，只编译 audio encoder，audio adaptor 保持 eager。

### 7. CTC 分支裁剪

F4 在构造 AutoModelVLLM 前临时修改 FunASR 的 OmegaConf 配置，删除 timestamp-only 的 `ctc_decoder`、`ctc_conf`、`ctc_vocab_size` 和 tokenizer 配置，使 CTC decoder、CTC 模块和 CTC tokenizer 不被构造或加载。模型创建后还会再次检查这些字段，若仍存在就报错。这是模型裁剪，不是 GPU 算子。

### 8. grouped 子带和 Hann 窗缓存的代码状态

F4 的 `config/operator_optimization_profile.json` 将 `grouped_computation`、`dae_grouped_subbands` 和 `dae_cached_stft_hann_window` 标为开启，报告也记录了历史 grouped benchmark。但当前 F4 源码快照中的 `wesep/models/dae_bsrnn.py` 仍在 `forward_subband_feature()` 和 `forward_mask()` 中逐子带循环，并在 `forward_stft()`、`forward_istft()` 内直接调用 `torch.hann_window()`；F4 目录中没有对应的 `inference_optimization.py` grouped 实现。因此这两项应表述为“profile/历史优化记录”，不能仅凭当前 F4 checkout 断言已在这份源码中生效。

## 1. MossFormer2（音频分离，产生 candidate 1 和 candidate 2）

1. 输入有一条 wake 唤醒音频和一条 command 混合语音。MossFormer 分别处理这两个输入，每次前向输出两个候选声源：candidate 1 和 candidate 2。
2. 现有代码是先处理 wake、再处理 command，记录为两个连续阶段；没有“wake 与 command 同时跑”的独立并行 benchmark，因此不把它写成已验证的并行加速。
3. 固定长度 `torch.compile` 实验：**163.924 ms → 115.447 ms**，减少 **48.477 ms（0.0485 秒）**，约 **1.420 倍**。
4. 该编译路径会造成波形 bit 级差异，F4 正式 profile 中 `mossformer_compile=false`，因此这条是实验结果，不计入 F4 默认收益。

## 2. CLAP-IPA（目标说话人选择）

1. 对 wake candidate 1 和 candidate 2 做一次合批 forward：**24.891 ms → 8.794 ms**，减少 **16.097 ms（0.0161 秒）**，约 **2.831 倍**。这里的 24.891 ms 是两次独立 forward 的总耗时；每次独立调用都有 kernel 启动、Python 调度和小矩阵 GPU 利用率不足的固定开销。合批后这些开销被摊薄，GPU kernel 也更容易达到高占用，因此可以超过理想化的 2 倍；这表示端到端模块耗时提升，不表示 CLAP 的计算量减少了 2.831 倍。
2. phone embedding 使用 LRU cache，重复关键词直接复用 embedding。现有记录没有单独关闭/开启 cache 的耗时，因此不虚构秒数。
3. 新 CLAP-v2 v7、Persona 等联合 gate 属于质量策略，不作为本报告的基础 Infra 加速项；用户标注未采用的联合拒识策略不计入收益。

## 3. ReDimNet（说话人一致性判断）

1. 对 command candidate 1 和 candidate 2 做一次合批计算：**69.890 ms → 45.505 ms**，减少 **24.385 ms（0.0244 秒）**，约 **1.536 倍**。
2. ReDimNet 的 window batching、候选 batch 和前置判断已经接入 profile，但没有单独的全关闭/全开启耗时记录。
3. 拒识后跳过 DAE/ASR 属于调度收益，取决于正负样本比例和音频长度，现有数据没有给出可复现的固定节省秒数。

## 4. DAE-TSE / KCE

1. **共享 KCE cue**：wake 和 command 共用同一个 cue，避免重复计算。**121.985 ms → 107.088 ms**，减少 **14.897 ms（0.0149 秒）**，约 **1.139 倍**。
2. **grouped 子带计算**：只合并相同宽度的子带，用 grouped GroupNorm/Conv1d 执行。**119.716 ms → 92.238 ms**，减少 **27.478 ms（0.0275 秒）**，约 **1.298 倍**。这组历史 benchmark 存在 bit 级波形差异，正式质量回归需要按实际 checkpoint 复核。
3. **Hann 窗缓存**：缓存 STFT 使用的固定 Hann 窗等张量，避免重复创建和搬运。没有独立的关闭/开启耗时。
4. **QKV fusion + SDPA**：将 Q、K、V 投影合并，并调用 PyTorch SDPA。**18.122 ms → 16.947 ms**，减少 **1.175 ms（0.0012 秒）**，约 **1.069 倍**。
5. **cross-attention K/V cache**：在已经启用 QKV fusion + SDPA 的基础上缓存 keyword 对应的 K/V。**16.947 ms → 13.781 ms**，再减少 **3.166 ms（0.0032 秒）**，约 **1.230 倍**；相对全部关闭的 eager 基线，总体为 **1.315 倍**。
6. **FlashAttention**：F4 通过 SDPA 自动选择 backend。无 mask 时命中 Flash kernel，有 padding mask 时选择 memory-efficient/CUTLASS kernel。Flash 和 memory-efficient 没有分别单独计时，不能再各写一个加速倍数。
7. 真实 checkpoint 的 cross-KV 单 GEMM fusion 因 K/V LayerNorm 参数不同自动回退，因此这项没有额外节省时间。

## 5. Fun-ASR

1. **PyTorch → vLLM**：**227.519 ms → 83.885 ms**，减少 **143.634 ms（0.1436 秒）**，约 **2.712 倍**。这个数字是 ASR 模块从 PyTorch 后端切换到 vLLM 后的模块 benchmark，不能单独代表整条链路。
2. **audio encoder `torch.compile`**：**74.409 ms → 51.438 ms**，减少 **22.971 ms（0.0230 秒）**，约 **1.447 倍**；首次运行需要预热。
3. vLLM 同时提供 PagedAttention、KV Cache 和内部 CUDA Graph，但现有记录只测到了 vLLM 整体相对 PyTorch 的结果，没有把这三项分别拆开计时。
4. **删除 CTC 分支**：F4 不需要字符级时间戳，因此不创建 `ctc_decoder`、`ctc` 和 `ctc_tokenizer`。现有记录没有单独的 CTC 开关 A/B 耗时，只能确认减少了构造和权重占用，不能写具体节省秒数。
5. **BF16 推理**：F4 vLLM 部署使用 BF16。没有独立 FP32/BF16 同模型、同输入的耗时对照，因此不写单独倍数。
6. audio adaptor 保持 eager；没有把 adaptor compile 当作优化收益。

## 6. 其他 Infra 优化

1. **模型常驻**：DAE、ASR、CLAP、ReDimNet 启动时加载一次，避免每条请求重复加载。没有同口径“每条重新加载”基准，因此没有单独节省秒数。
2. **内存 Tensor 直传**：DAE 输出直接传给 ASR，不落盘、不重新读取 WAV。没有独立 I/O A/B 耗时。
3. **`inference_mode`、autocast、CUDA/cuDNN autotune、TF32**：作为 F4 默认运行环境开关启用，但没有逐项关闭/开启的独立 benchmark。
4. **拒识早退**：这是调度策略，不是一个固定模块算子。若前端拒识，后续 DAE/ASR 不执行；节省时间取决于样本。联合 gate 方案如果影响准确率，则不纳入默认收益。
5. **SDPA backend 自动选择**：它和 FlashAttention 是同一套注意力调用链，不应重复计算两次收益。
6. **Persona/CAM++ batch、ReDimNet window batch、phone cache**：已接入 F4 profile，但 Persona 原始 WavLM checkpoint 权限问题导致完整端到端速度未完成，暂无可靠秒数。

## 7. 已有严格时间对照汇总

| 模块/优化 | 优化前 | 优化后 | 减少时间 | 加速比 | 状态 |
|---|---:|---:|---:|---:|---|
| MossFormer `torch.compile` | 163.924 ms | 115.447 ms | 48.477 ms / 0.0485 s | 1.420× | 实验开关，F4 默认关闭 |
| CLAP candidate 合批 | 24.891 ms | 8.794 ms | 16.097 ms / 0.0161 s | 2.831× | 已采用 |
| ReDimNet candidate 合批 | 69.890 ms | 45.505 ms | 24.385 ms / 0.0244 s | 1.536× | 已采用 |
| DAE 共享 KCE cue | 121.985 ms | 107.088 ms | 14.897 ms / 0.0149 s | 1.139× | 已采用 |
| DAE grouped 子带 | 119.716 ms | 92.238 ms | 27.478 ms / 0.0275 s | 1.298× | 已接入，需质量复核 |
| KCE QKV fusion + SDPA | 18.122 ms | 16.947 ms | 1.175 ms / 0.0012 s | 1.069× | 已采用 |
| KCE K/V cache增量 | 16.947 ms | 13.781 ms | 3.166 ms / 0.0032 s | 1.230× | 已采用 |
| KCE 全部局部优化 | 18.122 ms | 13.781 ms | 4.341 ms / 0.0043 s | 1.315× | 已采用 |
| Fun-ASR PyTorch → vLLM | 227.519 ms | 83.885 ms | 143.634 ms / 0.1436 s | 2.712× | vLLM 环境需完整依赖 |
| Fun-ASR audio encoder compile | 74.409 ms | 51.438 ms | 22.971 ms / 0.0230 s | 1.447× | 需预热 |

## 8. 总体结论

目前没有完成“所有 F4 优化关闭”与“所有 F4 优化开启”在同一批音频、同一模型、同一预热协议下的完整端到端 A/B，因此不能严谨写一个“F4 总共加速 X 倍”。

可以直接汇报的数字是：**CLAP 合批节省 0.0161 秒，ReDimNet 合批节省 0.0244 秒，DAE 共享 cue 节省 0.0149 秒，DAE grouped 子带节省 0.0275 秒，KCE 全部局部优化节省 0.0043 秒，Fun-ASR vLLM 节省 0.1436 秒。** 这些数字来自不同模块 benchmark，不能直接相加或相乘。
