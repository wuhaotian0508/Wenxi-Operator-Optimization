---
language:
- zh
- en
pipeline_tag: automatic-speech-recognition
tags:
- target-speaker-asr
- pytorch
---
# TSASR F210 本地推理分享包

输入「唤醒音频、唤醒文本、识别音频」，输出目标说话人的识别文本；模型判定目标说话人不存在时输出 `NULL`。本仓库提供原始 F210 权重、推理代码和合成音频示例，约 3.26 GB（3.04 GiB），无需 Docker、拆包或合并。

## 1. 下载整个仓库

管理员需要先将你的 HF 账号加入该仓库所属组织，并授予 read 或更高权限。私有仓库链接本身不会授予访问权限。

以下命令假设已安装 Conda，并激活一个可用的 Python 环境（运行 `python --version` 和 `python -m pip --version` 确认）。尚未安装 Conda 可先安装 Miniconda：https://www.anaconda.com/docs/getting-started/miniconda/install 。新 WSL 中只有 `python3` 时，可在下载步骤将 `python` 换成 `python3`；若系统限制 pip 安装，先使用 Conda 环境。

在 Linux 或 Windows 的 WSL 终端中，使用自己的 HF 账号登录并下载。将下面 `asrrr/asr` 替换成浏览器地址中的实际仓库 ID。

```bash
python -m pip install 'huggingface_hub==0.36.2'
hf auth login
hf download asrrr/asr --local-dir ./tsasr-f210
cd tsasr-f210
```

在 https://huggingface.co/settings/tokens 创建对目标私有仓库有读取权限的令牌。`hf auth login` 提示时输入自己的读取令牌，不要使用或向他人索取账号密码。下载中断后重新运行同一下载命令。必须下载完整仓库，不能只下载 README 或单个 model.pt。

仓库下载后包含 `model/`、`src/`、`config/`、`examples/`、`requirements.txt`、`setup_env.sh` 和 `run_inference.sh`。不需要合并分卷。

## 2. 配置环境

已验证的平台是 WSL/Linux、Python 3.10、NVIDIA GPU。本包未验证原生 Windows、macOS 或 CPU 推理；原入口要求 CUDA。RTX 3050 Laptop 4 GB 已跑通下方短音频，但不保证长音频也能放入显存。首次加载在 8 GB WSL 内存下发生交换，建议留出更多内存；安装依赖还需额外磁盘空间。

如果已经有可用的 Python 3.10 + PyTorch CUDA 环境，激活它，直接执行：

```bash
bash setup_env.sh
```

脚本在仓库内创建 `.venv`，复用当前环境的 PyTorch，在 `.venv` 中安装固定版本的语音依赖。不会把本仓库的依赖覆盖到原环境。继承环境中的其他包可能有版本冲突，建议基础环境仅安装 PyTorch。

如果还没有基础环境，可使用已安装的 Conda 创建：

```bash
conda create -n tsasr-base python=3.10 -y
conda activate tsasr-base
python -m pip install torch==2.7.1 torchaudio==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
bash setup_env.sh
```

需要 NVIDIA 驱动支持该 CUDA 版本，先用 `nvidia-smi` 检查显卡。WSL 使用 Windows 主机驱动。安装阶段需要网络，模型推理使用仓库中的权重并设置模型库离线模式。

校验 13 个主要权重和配置文件：

```bash
.venv/bin/python scripts/verify_assets.py
```

如果提示缺失、大小不符或 SHA256 不符，先重新下载文件，不要继续运行。

## 3. 运行自带示例

```bash
bash run_inference.sh
cat output/result.json
```

示例由 Windows `Microsoft Huihui Desktop` 合成，唤醒词为「你好科慕」，命令为「打开客厅的空调」。本机已得到相同识别文本，记录在 `validation/result.json`。`examples/provenance.json` 记录音频来源。

本机实测环境：PyTorch/Torchaudio 2.7.1+cu126，Transformers 4.57.6，FunASR 1.3.29，RTX 3050 Laptop 4 GB。加载后 PyTorch 统计的显存约 2536 MB；首次样本计时约 152 秒，不包含模型加载时间，但包含首次调用初始化开销，不能作为稳定速度指标。此合成样本只验证运行流程，不代表真实数据准确率。原作者配置中的完整 DatasetA 指标并非本次复测结果。

当前分享包复用了已验证环境进行入口检查；尚未在同学的新机器上进行干净安装验证。`validation/requirements-local.txt` 是本机隔离环境中新增依赖的记录，不是完整基础环境锁文件。

## 4. 换成自己的音频

创建 `test.jsonl`，每行一个 JSON 对象，例如：

```json
{"id":0,"唤醒音频":"wake.wav","唤醒文本":"你好科慕","识别音频":"command.wav"}
```

把真实 WAV 文件放在同一个数据目录中，例如 `/home/yourname/my_audio/`；唤醒文本填写唤醒音频实际说出的内容。使用命令：

```bash
bash run_inference.sh \
  --data-root /home/yourname/my_audio \
  --test-json /home/yourname/my_audio/test.jsonl \
  --output "$PWD/output/my_result.json"
```

相对音频路径以 `--data-root` 为基准，音频会由模型转为单声道 16 kHz。输出位于 `result.results`，字段 `content` 是识别文本或 `NULL`。正式推理保持原阈值 0.59 和 beam=4。

## 5. 常见问题

- **HF 404/401/403**：检查登录账号、组织成员资格、令牌读取权限和实际仓库 ID。私有仓库无权限时也可能显示 404。
- **找不到 Python**：先运行 `setup_env.sh`。如使用其他已配置环境，可执行 `PYTHON=/完整路径/bin/python bash run_inference.sh`。
- **CUDA 不可用**：在基础环境检查 `python -c 'import torch; print(torch.cuda.is_available())'`，确认驱动和 CUDA 版 PyTorch 正常。
- **加载慢**：优先把仓库存于 WSL 的 `~/` 文件系统，避免 `/mnt/c`、`/mnt/d` 上的大量跨文件系统读取；检查可用内存。
- **显存不足**：先测试自带短音频并关闭其他 GPU 作业。更长音频可能需要更大显存。
- **输出 NULL**：这是模型的拒识输出，不表示程序报错。

权重及源代码来自提供的 F210 提交镜像；本分享包保留原代码内的第三方许可文件，不额外授予权重许可。

## 香橙派 AI Pro / Ascend NPU（基础 ASR 已验证）

本机检测为 OPi Ai Pro 20T / Ascend 310B1，CANN 安装于
`/usr/local/Ascend/cann`。该硬件使用 `torch-npu`，不是 RKNN。
新增 NPU 分支和基础 Nano ASR 测速入口；基础 Nano 已跑通，完整 F210 在 NPU 上仍需端到端验证，
尤其是分离模型的复数频谱算子。原 CUDA 使用方法继续可用。

使用 Python 3.10 的独立环境，安装与板上 CANN 兼容的 PyTorch/TorchNPU 组合。
`setup_npu.sh` 使用本机已验证的 2.6.0 组合及 CANN Python 依赖，执行后会先验证 NPU 矩阵乘法。
板载 Python 缺少 ensurepip 时，脚本通过已有 Python 的 pip 引导独立环境。
不要使用原 CUDA 的 `setup_env.sh` 安装 NPU 环境。

```bash
bash setup_npu.sh
bash run_npu.sh --audio examples/command.wav --warmup 1 --runs 3
```

`run_npu.sh` 加载 CANN 环境并启用模型离线模式。可通过 `PYTHON` 指定已有环境，
通过 `CANN_ENV` 指定其他 CANN 的 `set_env.sh`。基础测试直接识别音频，
不经过唤醒、目标说话人分离和存在性判断，也不加载 F210 的 Nano LoRA。
语言模型权重使用 FP16，声学编码器权重保留 FP32，推理启用 FP16 自动混合精度和单路贪心解码。
NPU 分支关闭 JIT，并将线性层的融合 Addmm 拆为矩阵乘法与 bias 相加，
以避开本机 310B 二进制算子包缺失的组合。Qwen3 的旋转位置编码和注意力掩码
在 CPU 上计算后传回 NPU，声学编码器、适配器及语言模型主体运行在 NPU。

输出 `output/nano_benchmark.json`，包括模型加载时间、预热时间、逐次推理时间、
识别结果和 RTF（推理秒数 / 音频秒数，小于 1 表示快于实时）。
计时包含音频读取、特征处理和解码，并在边界同步 NPU；加载和预热不进入平均值。
自带音频为合成语音，命令文本为「打开客厅的空调」，不能用于衡量真实语音准确率。

完整 F210 的实验入口：

```bash
source /usr/local/Ascend/cann/set_env.sh
DEVICE=npu:0 bash run_inference.sh
```

若 `npu-smi info` 有告警，使用 `npu-smi info -t health -i 0 -c 0` 查看详情。
`torch.npu.is_available()` 为真只说明能发现设备，仍需实际运算通过才可报告速度。

### 2026-11-08 本板实测

环境：OPi Ai Pro 20T / Ascend 310B1，CANN 8.5.0，驱动 25.2.0，
Python 3.10，PyTorch 2.6.0+cpu + torch-npu 2.6.0。PyTorch 版本中的 `+cpu`
表示基础 PyTorch 构建，NPU 由 torch-npu 提供；模型参数实际放在 `npu:0`。

| 项目 | 结果 |
| --- | --- |
| 输入 | `examples/command.wav`，2.3887 秒 |
| 三次输出 | 均为「打开客厅的空调。」 |
| 三次耗时 | 3.7006 / 3.7002 / 3.7035 秒 |
| 平均耗时 / RTF | 3.7014 秒 / 1.5496（比实时慢） |
| 首次预热 | 44.2834 秒 |
| 模型加载与迁移 | 21.8008 秒，不含框架导入和 NPU 初始化 |
| NPU 已分配内存 | 2540.96 MiB（约 2.48 GiB） |

测量包含 CPU 辅助计算和音频处理，不能当成纯 NPU kernel 时间。
加载使用完整本地检查点，日志确认所有参数匹配，跳过无用的随机权重初始化。
结果见 `output/nano_benchmark.json`，完整运行日志见 `output/nano_benchmark.log`。
只有一个短合成样本，尚未比较 CPU 基线，不能据此声称 NPU 相对 CPU 的加速倍数。
上述速度也不是完整 F210 的速度。

### Orange Pi 严格 F210 运行 profile

`config/orangepi_f210.json` 固定完整 F210 的 NPU manifest、presence 预取、线程数、DAE
加载模式和资源门限。`run_inference.sh` 与 `run_f210_assistant.sh` 在 NPU 模式下会自动使用
相应 manifest，并把中间 PCM 文件写到 `/dev/shm/tsasr-f210`，避免临时音频占用系统盘。
需要先做严格预检：

```bash
PYTHONPATH="$PWD/src" TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  .venv/bin/python run_test.py --data-root examples \
  --test-json examples/test.jsonl --model-path model --device npu:0 \
  --runtime-profile config/orangepi_f210.json \
  --output output/orangepi-preflight.json --preflight-only
```

预检会检查模型资产、OM manifest、可用内存、磁盘空间和 `npu-smi` 健康状态；退出码为 2
时不要把后续推理结果作为性能成绩。推理报告会原子写入，并在 `--profile` 下记录 RSS、
swap、缺页、NPU 内存和每条样本耗时。

`run_f210_assistant.sh` 默认启动前执行同一预检；只有明确设置 `TSASR_SKIP_PREFLIGHT=1`
才会跳过门禁。

## 麦克风 + OLED 常驻语音助手

入口 `run_assistant.sh` 会加载模型并预热，成功后在 SSD1305 显示 `AST READY`。
默认等待并采集实际 USB 麦克风的音频，经流式重采样转为 16 kHz 单声道，基于 WebRTC 语音活动检测与能量门限截句，使用常驻
NPU CTC 识别唤醒短句。匹配唤醒词后，保存该段到内存，屏幕黑白反显两次，
显示 `LISTENING`；说完指令并停顿 700 ms 后，显示 `RECOGNIZING`，调用常驻
Nano ASR，再将中文文字分页显示。默认唤醒后无限等待说话，安静时不调用模型；开始说话显示 `RECORDING`，
持续说话不会被固定 15 秒截断，语音结束并持续安静 700 ms 后才提交整段。
结果显示期间也接受下一次唤醒。麦克风独立线程录音，识别期间的音频保留在
有界队列；溢出会明确报错，避免静默漏掉指令。

已确认本板 OLED 为单色 SSD1305、128×32：SPI 0.0，DC=25，RESET=2，
接线沿用 `oled_text.py`。它不能改变物理颜色，唤醒反馈采用黑白反显闪烁。
使用已安装的文泉驿中文字体；可用 `--font` 指定其他 CJK 字体。

安装额外依赖（当前环境已安装）：

```bash
.venv/bin/python -m pip install -r requirements-assistant.txt
```

照片中的麦克风是 USB-C 扬声器/麦克风模块。换数据线后枚举为
`08bb:2902 Texas Instruments PCM2902`、`USB PnP Sound Device`；
声卡稳定名称为 `plughw:CARD=Device,DEV=0`。不要把板载声卡的噪声当成此模块输入。
默认 `--audio-device usb` 只选择实际 USB 录音设备，找不到时显示 `USB MIC MISSING`，
并保留已加载模型等待接入。若有多块 USB 录音设备，需显式指定 ALSA 名称。
USB 拔插后会重新连接，模型不重载。

以下仅供另接板载 3.5mm 输入时参考：本板音频路由 `Deviceid=3` 时录音报错，切换为 2 后实测成功。
板载输入实际工作在 48 kHz：请求 16 kHz 时 3 秒 PCM 仅约 1 秒录完，会造成时序失真。
服务现已改为 48 kHz 采集，经流式 soxr 转成 16 kHz；实测 3 秒重采样 PCM 对应约 3.05 秒墙钟时间。
若确需板载 3.5mm 输入，可用 `BOARD_AUDIO_SETUP=1` 自动恢复本板音频路由与 Capture=10，
并传 `--audio-device plughw:0,1`；USB 模式默认不改板载混音器。手动录音检查命令：

```bash
amixer -c 0 set Deviceid 2
amixer -c 0 set Capture 10
arecord -D plughw:0,1 -f S16_LE -r 48000 -c 1 -d 3 /tmp/mic-test.wav
```

由于当前 SPI 节点与 `gpio_operate` 仅 root 可访问，完整硬件启动使用 sudo：

```bash
sudo bash run_assistant.sh --audio-device usb --wake-word '嗨Colmo' --wake-alias '嗨科慕'
```

不指定 `--wake-word` 时会在启动时提示输入，直接回车使用「嗨Colmo」。
中英混合品牌名可能被 ASR 写成中文，`--wake-alias` 可重复指定同音写法。
默认只接受明确配置的唤醒词或别名，不做模糊拼音匹配。
运行中每两秒更新 `output/assistant/status.json` 的 RMS、峰值和触发帧数；
可编辑 `output/assistant/runtime.json` 的 `threshold` 与 `wake_aliases`，两秒内热更新，
无需重载模型。重新启动后默认门限为 0.002。
本板 `Capture` 原始值 50 实测近乎静音，值 10 才有有效采样，
不要把 ALSA 的显示百分比直接当作实际增益；重启后需恢复 `Deviceid=2`、`Capture=10`。
先说唤醒词，停顿约半秒，看到闪烁及 `LISTENING` 后再说指令。
这是持续录音配合短句识别的原型，不是独立训练的低功耗流式 KWS，
唤醒反馈还包含截句和 CTC 推理延迟。

常用参数：

- `--command-decoder ctc`：指令也走快速 CTC，速度更快，但不能保证与 Qwen 解码相同的准确率。
- `--threshold 0.002`：本板当前语音能量门限；可按实时音量调整。
- `--command-silence-ms 1000`：说话经常停顿时延长结束等待。
- `--command-timeout 0`：默认无限等待指令；设为正数才启用等待说话的超时，开始说话后解除超时。
- `--vad energy`：仅用于排查，改用旧的纯能量截句；默认 WebRTC VAD。
- `--display console`：不操作 OLED，便于无 root 的调试。
- `--self-test --display console`：加载、预热并识别自带音频后退出，不打开麦克风。
- `--save-audio`：将唤醒段、指令段另存为 WAV；默认不持久保存录音。

事件日志位于 `output/assistant/events.jsonl`。错误会显示 `ERROR / CHECK LOG`，
Ctrl+C 正常关闭录音、释放模型与 SPI。默认的 Nano 路线使用唤醒段激活会话，
**不进行目标说话人分离**；`--full-f210` 才会把唤醒音频和唤醒文本传入完整
F210 接口，此完整 NPU 路线仍未验证，不能把 Nano 演示当成 F210 部署成功。
状态机与 VAD 测试：`python3.10 -m unittest discover -s tests -v`。

### 降低说完到屏显的延迟

本板旧 OLED 驱动每拉一次 GPIO 都启动 `gpio_operate`，一屏 8 次，实测一屏
中文约 2.531 秒。现优先通过 ctypes 直接调用同一厂商库
`/usr/lib64/libdrvgpiocfg.so` 的 `gpio_set/gpio_direction_set`，一屏约 0.037 秒。
找不到该库时才回退到旧命令；实际 GPIO 调用失败仍报错，不静默忽略。
因此 `RECOGNIZING` 与结果两次刷新合计从约 5.06 秒降为约 0.08 秒。

一次现场短指令「打开客厅的空调。」的记录：结束停顿判定约 0.754 秒，
NPU 推理约 3.390 秒，状态刷新约 0.038 秒，结果刷新约 0.041 秒，
VAD 最后判为语音的帧到屏幕写完共约 4.223 秒。
这些不是任意长度语音的固定耗时；VAD 时间戳也不是人工标注的语音结束点。
详见 `output/assistant/latency_verified.json` 以及事件日志的 `response_displayed`。

同轮还比较了 Qwen 的 Q/K/V 和 gate/up 投影打包：三段本地音频输出文本一致，
但短指令均值从 3.392 秒变为 3.440 秒，未获得加速，故默认保留原投影方式。
`--packed-qwen` / `--no-packed-qwen` 可显式指定；默认只采纳对比报告中经验证更快的选择。
这一轮仍保持 Qwen 解码；之后的 CTC 实时方案见下节。未缩短用户说话过程或 700 ms 的结束等待。

可复跑 GPIO 刷新对比（会操作屏幕，应先停止助手）：

```bash
sudo bash stop_assistant.sh
sudo .venv/bin/python scripts/benchmark_assistant_display.py
```

`optimize_assistant_latency.sh` 用预备 WAV 比较原解码与投影打包，随后复用胜出的
常驻模型恢复助手；运行前需停止已有助手，避免重复占用 NPU 和 OLED。

### CTC 实时指令模式（历史实验，完整 F210 优化不采用）

针对原先约 3.39 秒的 Qwen 推理，本次明确比较并切换到同一检查点的 CTC 解码分支，
跳过 Qwen 的逐 token 解码。神经网络前向仍在 NPU 上；音频处理与文字解码仍在 CPU。
这与 Qwen 解码不是完全等价的实现，不能把这组结果当成任意真实语音的准确率保证。

| 本地音频 | 音频时长 | Qwen 平均 | CTC 平均 | CTC RTF |
| --- | --- | --- | --- | --- |
| `examples/command.wav` | 2.389 秒 | 3.389 秒 | 0.580 秒 | 0.243 |
| `examples/wake.wav` | 1.729 秒 | 2.917 秒 | 0.560 秒 | 0.324 |
| `output/assistant/validation_zh_6s.wav` | 5.616 秒 | 6.329 秒 | 0.690 秒 | 0.123 |

三段文字忽略标点后均一致，短指令 5 次均为「打开客厅的空调」。
测量不包含模型加载与预热；它包含该段语音的特征处理、NPU 前向与 CTC 文字解码。
完整记录为 `output/assistant/realtime_benchmark.json`，其中保留逐次耗时与输出。
这里统计的是推理时间；说完后还有约 700 ms 的结束等待和少量屏幕刷新时间。

当前 `output/assistant/runtime.json` 已恢复 `command_decoder: llm`。完整 F210 必须保留 Nano LoRA 与 beam 4；此处的 CTC 数据不代表完整 F210 性能。
CTC 往往不自动加标点，对复杂长句、歧义及专有词的表现可能与 Qwen 不同；
完整目标说话人 F210 模式不适用这项切换。

`benchmark_assistant_realtime.sh` 会加载一次模型，比较两种解码方式，验证短指令
正确且 RTF<1 才选用 CTC，随后复用模型恢复助手。复跑前应停止现有助手。

### 原始完整 F210 昇腾适配进度

优化对象固定为 KCE 条件分离、Persona/CAM++/ReDimNet 存在性融合、0.59 阈值、Nano LoRA 和 beam 4。
`benchmark_f210_full.sh --device cpu --output output/f210/cpu_reference.json` 提供显式 CPU 参考，
默认 NPU 运行通过 `output/f210/native_probe.json` 保留逐阶段计时和错误，失败时返回非零。
每次推理重新设置官方入口使用的随机种子。模型加载时间单独统计。

最初原生 NPU 探测在 DAE 的 STFT 补边处失败（310B MirrorPad 内核不可用）。
后续适配明确在 CPU 做 STFT、复数频谱乘法和 ISTFT，神经网络在 NPU；
完整链路已验证，结果见下节，不能沿用 Nano 演示的 3.39 秒作为完整模型耗时。

### 完整 F210：310B 静态图与常驻助手

当前优化对象固定为原始完整 F210：KCE 条件 DAE 分离、Persona / CAM++ / ReDimNet
存在性融合、0.59 阈值、Nano LoRA 和 beam 4。指令识别不切换为 CTC。
前文 Nano 演示的 3.39 秒、CTC 的 0.58 秒不代表完整 F210。

310B 当前运行环境的原生 DynamicRNN 编译失败，因此将原有 12 个 LSTM 的相同权重
送入两个可复用 OM 图。权重只在部署时上传，PyTorch 与 ACL 共享 NPU 张量，
跨接口前同步 PyTorch 主机任务队列。缺少该同步会读到未完成的输入，不能省略。
长语音在时间方向传递状态、分别处理两个完整方向；频带方向仅拆分独立批次，
不截断双向上下文。384 帧是内部计算块，不是录音时长上限。

神经网络在 NPU 运行；STFT / ISTFT、Kaldi FBank、音频读写和少量 beam 索引处理
仍在 CPU。没有自动换模型或自动退回 CPU 神经网络。

适配同时修复了 CAM++ 尾段平均池化的设备语义差异；冻结 BatchNorm 和权重标准化
在加载时预计算，GroupNorm、统计池化和部分 beam 算子使用等价运算。
LoRA 在加载时合并，保留完整解码。唤醒后异步预计算该次唤醒的分离结果，
在用户说指令时执行；按音频内容和文本校验缓存，并恢复随机数状态，避免改变后续 dither。

可复现实验：

```bash
# 已生成的 OM 在 output/f210；需要重建时先停止助手，释放内存。
bash build_f210_lstm_om.sh
bash benchmark_f210_full.sh --lstm-backend om --runs 3 --output output/f210/npu_full_chain.json
bash optimize_f210_latency.sh
# 比较完成后直接复用已预热的模型，进入 USB 麦克风与 OLED 助手。
sudo bash optimize_f210_latency.sh --serve --wake-word '你好科慕' --audio-device usb --threshold 0.003
# 原始 run_test 接口也可使用此完整链路：
TSASR_LSTM_MANIFEST="$PWD/output/f210/lstm_manifest.json" DEVICE=npu:0 bash run_inference.sh
```

`output/f210/resident_latency.json` 分别记录完整模型基准与“说指令时重叠预计算”的
说完后推理耗时；重叠测试模拟录音时间，不包含 VAD 截句和屏幕刷新。
`output/assistant/full_f210_audio_case.json` 记录真实扬声器 → 麦克风 → OLED 的完整 F210 测试：
推理 8.18 秒，加上句尾等待和屏幕刷新，总响应 9.12 秒。
不要把首次编译、预热或并行编译期间的数据当成稳态延时。

已完成的组件校验：分离音频对 CPU 参考约 69 dB SNR；实际 F210 LSTM 跨块状态
校验最大误差约 0.0006。CAM++ 池化修复后，当前样本的融合输入分数与 CPU 接近。
这些是本地基础样本的适配验证，不是完整数据集的 CER 评测。
当前完整链路仍未达到接近实时，实际速度以报告为准。

#### Beam 与存在性并行实验

完整链路默认仍使用 beam=4。可以在同一进程内运行 beam A/B：

```bash
source /usr/local/Ascend/cann/set_env.sh
export PYTHONPATH="$PWD/src:${PYTHONPATH}"
TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  .venv/bin/python scripts/benchmark_beams.py \
  --data-root /path/to/datasetA \
  --test-json /path/to/test20.jsonl \
  --model-path model --device npu:0 \
  --output output/f210/beam_ab.json
```

`benchmark_beams.py` 同时记录 CER、负样本误接收、输出一致率和热请求 p50/p95。
只有 beam=1 的 CER 绝对增幅不超过 1 个百分点、误接收不增加且延迟下降，才适合切换默认值。
单次命令也可通过 `run_inference.sh --nano-num-beams 1` 选择 beam=1。

完整的冷启动、热启动、模块耗时和拒识率报告使用：

```bash
source /usr/local/Ascend/cann/set_env.sh
export PYTHONPATH="$PWD/src:${PYTHONPATH}"
TORCH_DEVICE_BACKEND_AUTOLOAD=0 .venv/bin/python scripts/benchmark_f210_suite.py \
  --data-root /path/to/datasetA \
  --test-json /path/to/test30.jsonl \
  --device npu:0 --warmups 2 --hot-repeats 1 \
  --beams 4 --presence-modes serial,cpu_npu \
  --output output/f210/benchmark_suite.json
```

报告中的 `cold` 是模型加载后的第一条请求，`hot_summary` 排除了 warmup，
并分别给出总耗时、DAE enrollment、DAE command、presence 和 Nano 解码耗时；
`quality` 同时报告正样本误拒率、负样本拒识率、误接收率和 CER。

三路存在性模型的真实调度对比使用：

```bash
source /usr/local/Ascend/cann/set_env.sh
export PYTHONPATH="$PWD/src:${PYTHONPATH}"
TORCH_DEVICE_BACKEND_AUTOLOAD=0 .venv/bin/python scripts/benchmark_presence_modes.py \
  --runs 5 --full-runs 3 --output output/f210/presence_hot.json
```

需先设置验证过的 `TSASR_LSTM_MANIFEST` 与 `TSASR_REDIM_MANIFEST`（可使用完整 F210 启动脚本中的路径），并停止助手。
每种模式先预热两次，再轮换顺序测试。`--serve` 会在测量后直接复用已加载模型恢复助手。
报告同时记录分支耗时、CPU 时间、内存、输出和分数差异。
旧 `presence_modes.json` 的冷/热混比已作废；有效热态结果见 `output/f210/presence_hot.json`。

存在性模型可通过运行 profile 选择 `serial`、`cpu_npu`、`npu_streams` 或 `auto`：

```json
{"presence_parallel": "serial", "nano_num_beams": 4}
```

310B 默认保持串行；`npu_streams` 只用于板端实验，因为静态 OM ReDimNet 调用会同步 ACL stream，
并发不一定降低总延迟。唤醒确认后 enrollment DAE 仍会立刻进入后台 worker，
`enrollment_prefetch` 字段会记录排队、运行和命令端等待时间。

最新热态对比未发现足够的并行收益：串行完整链路中位数约 10.026 秒，线程并发约 10.056 秒，
多 stream 约 9.863 秒，且后两者 p95 更高。默认保留串行，实验开关仍可显式选择。
在同一短样例、模拟用户说话的测试中，唤醒确认后预取将说完后等待从约 9.985 秒降至 7.339 秒；
提前到唤醒 CTC 之前预取约为 8.159 秒，并增加非唤醒语音计算量，因此默认关闭确认前预取。
`TSASR_SPECULATIVE_ENROLLMENT=1` 仅用于显式实验。所有测试识别文本一致，但分数有轮次波动；
这些小样本实验不能作为数据集准确率结论。详见 `output/f210/optimization_validation.md`。

框架调查保留了官方资料快照和固定版本链接：`output/f210/framework_audit/README.md`。
vLLM Ascend 和 SGLang 都有官方 NPU 后端，但检查的支持矩阵未列出 310B1；vLLM 的 310P 示例不代表支持 310B。
PocketLLM 有明确的 310B 后端和 embedding 接口，本机构建探测因缺少配套 custom OPP 包而失败；
尚未集成 F210，未宣称加速。

当前 WavLM 路径只加载卷积特征提取器和特征投影，不包含 Transformer encoder，
因此没有可替换为 FlashAttention 的 WavLM attention。Nano 的 310B 适配也显式使用 eager attention；
在 CANN 算子包确认支持等价 kernel 前不启用 FlashAttention。
