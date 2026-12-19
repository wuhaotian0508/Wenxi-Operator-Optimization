# 树莓派迁移到香橙派：可复用优化总结

整理日期：2026-11-08。依据树莓派当前源码、现存实验报告及原始结果 JSON 进行只读检查；本次没有修改板端配置、迁移文件或重新运行推理基准。

## 1. 先看结论

最值得迁移的是 **ASR 项目中已经实现的精简加载、内存管理和测量工具**。建议依次迁移 WavLM 精简前端、DAE mmap 加载、内存预检和结果记录，再测试 F210 Q8 llama.cpp 后端及 Nano INT8 缓存。

已有证据支持“组件加载更省时、更省内存”；尚不足以证明完整 ASR 流程稳定提速，更不能承诺换板后达到实时。线程数、缓存和本地编译产物需要在香橙派上重新验证。

| 优先级 | 优化 | 迁移方式 | 当前判断 |
|---|---|---|---|
| 第一批 | WavLM 精简前端 | 迁移 Python 改动，显式启用 `--wavlm-loader frontend` | 收益证据最明确，优先复用 |
| 第一批 | DAE/KCE mmap 加载 | 迁移运行时代码；当前 CPU 入口默认启用 | 主要降低加载峰值，值得保留 |
| 第一批 | 内存预检、阶段计时、原子结果写入 | 迁移运行及测量工具 | 防止 OOM、误读旧结果和错误性能结论 |
| 第一批 | 分阶段加载、及时释放、线程控制 | 保留当前实现，目标机重新测参数 | 通用 CPU 优化，可复用机制 |
| 第二批 | F210 Q8 llama.cpp 解码 | 复制专用 GGUF，在目标机重编译后端 | 功能已在单个合成样例验证；完整速度待测 |
| 第二批 | Nano INT8 缓存 | 迁移缓存机制，优先在目标机重新生成缓存 | 恢复成功，但现有记录未证明稳定提速 |
| 较后 | DAE cue 复用 | 保留显式实验开关 | 输出一致，但样例整体收益不明显 |
| 较后 | Hann window 缓存 | 按需保留 | 毫秒级收益，优先级低 |
| 单独实验 | CTC、DAE INT8、裁减 DAE blocks | 建立独立准确率与性能实验 | 会改变数值或识别路径，不宜直接作为默认 |
| 单独工程 | 香橙派 NPU 加速 | 检查实际硬件和软件栈后，逐模块适配 | 当前项目不能自动使用 NPU |

## 2. 本次实际检查范围

**树莓派已在线核实：** 通过 `raspberrypi-local` → `raspberrypi.local` 本地直连，设备为 Raspberry Pi 4 Model B Rev 1.5，4 核 Cortex-A72、最高 1.8 GHz、约 4GB 内存，系统为 Debian 12 ARM64。项目在 `/mnt/asr`，使用 F210 目标说话人识别模型，包含 DAE、说话人检测和 Nano ASR。

**香橙派未能在线核实：** SSH 配置中的 `orangepi-local` 指向 `192.168.10.2:22`，经本机 `192.168.10.1` 直连，备注为 Orange Pi AI Pro。本次连接超时，因此具体型号、内存、操作系统、当前 ASR 部署及 NPU 环境均待确认。桌面 `orangepi-dsh` 目录只能证明存在部署脚本，不能证明脚本已经成功运行或服务仍在运行。

以下耗时均来自树莓派现存实验记录，本次重新读取了报告及部分原始 JSON；它们是历史测量值，不是香橙派实测值。

## 3. 最值得复用的 ASR 优化

### 3.1 WavLM 精简前端：优先迁移

实现只构造需要的特征提取器和特征投影，避免加载当前路径没有使用的完整 WavLM 网络。

| 同一前端组件，分别运行 3 次 | 原完整加载 | 精简前端 |
|---|---:|---:|
| 加载时间中位数 | 12.162 秒 | 1.495 秒 |
| 各轮最大进程峰值 RSS | 988.6 MiB | 465.5 MiB |

原始验证记录状态为 `passed`，报告记录特征及长度一致、最大绝对差为 0。原加载器有一轮出现少量系统换页，精简前端三轮没有活动换页；这仍只是组件证据，不能推出整条 ASR 快了约 8 倍。

涉及文件：

- `hf_release/src/persona/wavlm.py`
- `hf_release/src/persona/model.py`
- `cpu/runtime.py`、`cpu/run.py`

当前默认仍是 `--wavlm-loader full`，复制源码后需要显式选择 `frontend`。在香橙派上先运行 `cpu/validate_wavlm.py`，再用实际音频验证完整识别结果。

### 3.2 DAE/KCE mmap：以降低加载内存为主要收益

当前 CPU 入口默认 `--dae-load-mode mmap`。原报告记录：标准加载约 6.12 秒，mmap 约 3.82 秒；DAE 峰值 RSS 从约 976.6 MiB 降到约 847–890 MiB。

但原始 `bench-dae-standard-v2/summary.json` 和 `bench-dae-mmap/summary.json` 都标记 `performance_comparable=false`，两组均有活动系统换页。它们的进程总耗时中位数分别约 68.32 秒、69.33 秒。**因此可以把 mmap 作为降低加载峰值的候选，不能宣称已证明 DAE 或完整流程稳定提速。**

迁移时保留 mmap 实现和 `standard` 对照开关；目标机需结合实际存储重新测量。mmap 按需访问权重的机制见 [PyTorch 官方加载说明](https://docs.pytorch.org/tutorials/recipes/recipes/module_load_state_dict_tips.html)。

### 3.3 内存管理和测量：应随项目一起迁移

保留以下已经实现的机制：

- 分阶段加载 DAE、说话人模型和 Nano，及时释放不再需要的对象。
- 逐层量化后释放旧层引用，降低浮点与量化副本同时存在的内存峰值。
- 运行前检查 RAM 预算；预检不足返回退出码 2。
- 使用原子写入和运行状态，避免推理失败后把旧 JSON 当成本次结果。
- 记录总耗时、各阶段加载/执行、RSS、进程 swap、整机换页计数及缺页情况。
- 统一控制 OpenMP/PyTorch 线程，interop 固定为 1，避免线程过量竞争。

启动脚本中已有 `OPENBLAS_NUM_THREADS=1`、`MALLOC_ARENA_MAX=2`、离线模型加载和固定随机种子，可保留为目标机初始配置；这些设置没有各自独立的提速证明。

重点迁移 `cpu/telemetry.py`、`cpu/run.py`、`cpu/runtime.py`、`cpu/benchmark.py`、`cpu/benchmark_dae.py` 和 `run_inference_cpu.sh`。

### 3.4 F210 Q8 llama.cpp 后端：可复用，但要重编译

已有 `output/f210-qwen-q8.gguf`，约 768MiB；它是适配本项目 F210 LoRA 和音频 embedding 的模型资产，不能随意替换成普通聊天模型的 GGUF。

现有后端保留原 DAE、说话人检测、FunASR 音频编码器/adaptor、F210 LoRA 和 beam=4。数值对齐、KV/beam 及完整合成样例均有验证记录；Q8 不代表数值与浮点模型完全一致，仍需真实音频准确率评估。

迁移要求：

1. 保留 `cpu/llama/`、`cpu/llama_backend.py`、`cpu/nano_audio.py`、`cpu/nano_weights.py` 及配套验证脚本。
2. 保留专用 GGUF、导出元数据和固定的第三方源码版本。
3. 在香橙派重新编译 C++ 后端。原构建使用 `GGML_NATIVE=ON`，不应直接沿用树莓派的 `output/llama-build` 二进制。
4. 当前适配器要求 `transformers==4.57.6`，不能未经验证就升级。
5. 重做数值、KV/beam 和完整目标说话人识别验证。

当前固定版本已与实际 Git HEAD 核对：

```text
FunASR:   04e6fb63a45f284769f29031e1a25bbd9ec287ea
llama.cpp: 803b7fcae893e9caaee3921779628fef83ac0965
```

一条完整 Q8 CLI 历史测试约 405 秒，存在活动系统换页；另一条约 217.85 秒的记录不包含初始 Python/库导入，且同样有系统换页。两者不能直接比较，也不能与旧基线计算可靠提速倍数。

### 3.5 Nano INT8 缓存：迁移机制，目标端重新准备

缓存避免每次重新执行完整量化准备，并校验模型、LoRA、配置、文件哈希、PyTorch 版本、架构和 QNNPACK 等信息。现存缓存包含 491 个量化 Linear，跨进程恢复三次成功；三次总耗时约 227、170、237 秒，均有活动换页，尚无稳定提速结论。

建议迁移 `cpu/nano_cache.py` 及验证机制，在香橙派匹配运行环境后重新生成缓存。已有树莓派缓存只在兼容性检查通过后才可试用，不能视为通用二进制资产。

还需注意：当前 `cpu/run.py` 会检查 QNNPACK 是否可用，即使选择 llama 后端也会经过这一检查。目标机 PyTorch 构建需要验证，不能只看 `import torch` 成功。

## 4. 哪些参数与实验不能直接照搬

| 项目 | 树莓派现状与证据 | 香橙派处理方式 |
|---|---|---|
| 线程数 3 | 默认值；组件线程诊断中优于 4，但 12 次诊断都有少量系统换页 | 先测 1/2/3/4 线程；当前 llama 入口限制最多 4 线程 |
| DAE cue 复用 | KCE 从两次变一次，输出文件 SHA256 一致；该样例整体收益不明显 | 保留 `--reuse-dae-cue`，先不默认开启 |
| Hann window 缓存 | STFT/ISTFT 只见毫秒级收益 | 低优先级实验 |
| DAE INT8 | 已有 `--quantize-dae` 开关，默认关闭 | 单独测准确率和性能 |
| DAE blocks 裁剪 | 默认完整 6 blocks，可裁为更少 | 会改变分离结果，先保留 6 |
| CTC 解码 | 改变原 LLM beam=4 识别路径 | 作为替代方案评估，不能当作等价加速 |
| `--mode nano` | 跳过完整目标说话人判断 | 只用于 ASR 模块诊断 |
| 临时 swap | 帮助完成内存不足时的功能测试 | 按目标内存决定；有活动换页的成绩单独标记 |

`--functional-test` 只是允许把空闲 swap 计入预检预算，不会让推理自动变快。少量缺页本身不代表方案失败；应结合真实耗时、RSS 和持续换页判断。

## 5. 香橙派 NPU：当前仍需单独适配

SSH 备注指向 AI Pro，但具体版本待在线确认。[昇腾官方开发板页面](https://www.hiascend.com/developer/devboard)区分了 AIpro 8T、20T 版本，不能据此推定这台机器的实际配置。

当前源码 `cpu/run.py` 的 `--device` 只有 `cpu`，量化路径使用 QNNPACK，现有 llama 构建也不是一套已经验证的本项目 NPU 后端。**把项目复制到有 NPU 的板子上，当前流程仍然运行在 CPU。**

建议先跑通 CPU 基线，再根据香橙派实测阶段占比选择 NPU 适配对象。现有历史完整测试中 DAE 占时很大，是值得优先分析的候选；但其中有换页，不能直接断言它在目标板上仍是最大计算瓶颈。后续需要分别检查算子、数据类型、动态音频长度、转换及 CPU/NPU 数据传输开销，再验证完整识别结果。

## 6. 推荐的迁移文件和步骤

### 文件清单

| 类别 | 建议迁移内容 | 注意点 |
|---|---|---|
| 主程序 | `cpu/`、`run_inference.sh`、`run_inference_cpu.sh` | 保留参数与测量工具 |
| 模型实现与资产 | `hf_release/src/`、完整 `hf_release/model/`、依赖及资产检查脚本 | 包括 DAE、Nano、presence、NLTK 资源 |
| 验证输入 | `hf_release/examples/`、选定的真实音频测试集 | 两台机器使用相同输入和模型 |
| Q8 可选后端 | 专用 GGUF、元数据、`cpu/llama/`、固定第三方源码 | 目标机重编译，保留版本 |
| 基线证据 | `output/baseline-source/`、选定结果 JSON、报告与验证记录 | 作为对照，目标机结果写新目录 |
| 环境清单 | `cpu/requirements.txt`、`hf_release/requirements.txt`、依赖锁定记录 | 新建目标端环境；先核查可用 ARM64 包 |

不建议整目录照搬树莓派的 Miniconda 环境、编译缓存或 `llama-build`。启动脚本当前默认 Python 路径为 `/home/pi/miniconda3/envs/tsasr-cpu/bin/python`，目标机需要用 `PYTHON` 覆盖。

### 执行顺序

1. 确认香橙派型号、系统、RAM、可用存储，以及需要时的 NPU 驱动和运行时版本。
2. 在新目录部署源码与模型，创建 Python 环境，核查 QNNPACK 和依赖版本。树莓派当前为 torch/torchaudio 2.7.1、transformers 4.57.6、NumPy 1.26.4。
3. 检查模型资产并做内存预检，先运行原 PyTorch 完整路径，保存新基线。
4. 单独启用 WavLM 精简前端；对比输出、加载时间和内存。
5. 对比 DAE `standard`/`mmap`，再独立测试 Q8 后端或 Nano 缓存，每次只改变一个主要条件。
6. 通过真实音频验证后，再考虑改变默认配置或做 NPU 适配。

以下命令是迁移完成后的参考入口，本次未执行。示例假设目标端仍将项目放在 `/mnt/asr`，并设置 `PYTHON` 为新环境的解释器：

```bash
cd /mnt/asr
export PYTHON=/目标环境/bin/python
"$PYTHON" hf_release/scripts/verify_assets.py

bash run_inference_cpu.sh --preflight-only \
  --output output/orangepi-preflight.json

# 先保留当前默认模型路径，建立目标机基线。
bash run_inference_cpu.sh --mode full --threads 3 --profile \
  --output output/orangepi-baseline.json

# 仅切换精简前端；DAE mmap 已是当前 CPU 默认值。
bash run_inference_cpu.sh --mode full --threads 3 \
  --wavlm-loader frontend --profile \
  --output output/orangepi-frontend.json
```

每种配置至少运行 3 个独立进程，记录冷/热缓存条件、温度、线程数、完整墙钟耗时、RSS、swap 和结果状态；完整识别应保留 DAE 6 blocks、阈值 0.59、F210 LoRA 和 beam=4。既比较识别文本，也比较 `accepted`、说话人概率及无目标说话人时的 `NULL`。现有完整验证只有一个合成样例，不能替代真实数据集准确率评估。

## 7. 顺带可以迁移的系统和开发环境经验

这些项目有运维价值，与 ASR 模型提速分开看。

| 项目 | 本次核实的树莓派状态 | 对香橙派的建议 |
|---|---|---|
| 本地网线连接稳定性 | NetworkManager 配置为 IPv4 auto/may-fail=yes，IPv6 link-local/may-fail=no；有线连接当前 active | 复用“不让 DHCP 失败切断备用本地连接”的思路；目标若已用静态 IPv4，不应覆盖它 |
| DSH 常驻服务 | `dsh-web.service` enabled/active，自动重启，监听 `127.0.0.1:3080` | 复用 systemd 管理、明确用户/目录/环境的方式；本地香橙派脚本使用端口 3082，需按实际配置核对 |
| DSH 模型配置 | web/headless 配置均含 `deepseek-v4.1-flash` | 保留准确模型标识，迁移后做实际页面会话和请求验证 |
| Codex API 与订阅入口分离 | API wrapper 清除代理，使用 `.codex`；订阅 wrapper 使用独立 `.codex-sub` 和代理服务 | 保留各自入口和状态目录，避免互相污染 |
| VS Code 扩展启动环境 | 已有 `repair-codex-extension` 辅助脚本 | 复用入口检查经验，按目标安装路径/版本适配；以实际 UI 请求验证结果 |

网络配置含义见 [NetworkManager IPv6 官方说明](https://networkmanager.dev/docs/api/latest/settings-ipv6.html)。`CODEX_HOME` 对状态目录的作用见 [OpenAI 官方环境变量说明](https://learn.chatgpt.com/docs/config-file/environment-variables)。systemd 的服务启动状态与应用可用性仍需分别验证，见 [systemd.service 官方说明](https://www.freedesktop.org/software/systemd/man/latest/systemd.service.html)。

本次 DSH 根路径的无令牌 HTTP 请求返回错误，未进行带会话鉴权的真实模型请求，因此这里只确认进程和监听状态，不宣称交互功能通过。

还有两点不适合直接照搬：树莓派的 `config.txt`、`arm_boost`、设备树和 `vcgencmd` 属于平台相关配置；当前 `journald` 明确使用 `Storage=volatile`，也不宜作为香橙派的故障追踪配置复制。若需要分析重启前故障，可另行配置有容量上限的持久日志，见 [journald 官方说明](https://www.freedesktop.org/software/systemd/man/latest/journald.conf.html)。

## 8. 证据位置与核查边界

树莓派上的主要证据：

- 项目说明：`/mnt/asr/README.md`、`/mnt/asr/改进.md`、`/mnt/asr/output/optimization-report.md`。
- 原始记录：`output/wavlm-validation/summary.json`、`output/bench-dae-standard-v2/summary.json`、`output/bench-dae-mmap/summary.json`。
- 源码入口：`cpu/run.py`、`cpu/runtime.py`、`cpu/nano_cache.py`、`cpu/llama_backend.py`、`run_inference_cpu.sh`。
- 后端版本：`cpu/llama/versions.json`，并核对第三方目录实际 Git HEAD。
- 系统状态：NetworkManager 活动连接、systemd 服务状态、监听端口及 journald 配置。

早期 `/mnt/asr/优化.md` 是计划和故障处置记录。它包含一些后来已改变或加上限制的建议，本总结以当前源码、后续改进说明及原始结果为准。网络与扩展故障的背景另参考了 2026-11-06 的历史记录；本次没有复现原故障，也没有验证过去那条 UI 会话是否最终完成。

当前尚缺香橙派在线环境、无活动换页的完整对照基准，以及真实音频数据集的准确率结果。本文给出的是有依据的迁移优先级和验证路径，未将目标端兼容性或性能提升视为已经完成。
