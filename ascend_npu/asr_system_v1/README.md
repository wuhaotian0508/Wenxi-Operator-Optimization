# ASR System v1

[系统架构与性能优化方法](SYSTEM_OPTIMIZATION_METHODS_ZH.md)

这是 Orange Pi AI Pro / Ascend 310B1 上当前在线语音系统的独立运行目录。配置为七档 Band DAE、Nano FSMN C0 和融合 RMS，采用 `stage_v2` 的 Presence → Nano 串行尾段、Beam=1、Presence 五特征及 0.59 阈值。当前已恢复对完整 Target 做 Presence，首窗仅判定模式默认关闭；正式入口默认让三路 Presence 进行 `cpu_npu` 并行调度。Presence 和 Nano 的模型前向均在 NPU 上，Presence 判定接受后才启动 Nano；拒识直接返回 `NULL`。

```bash
cd /home/HwHiAiUser/work/hejunhao/asr/asr_system_v1
./run_system_optimized.sh --device npu:0
```

启动脚本加载 CANN 和本机 Python 环境，准备当前用户的 HDC socket 目录，并加载本目录的 DAE、ReDim OM、C0 和 RMS 资产。等输出 `READY` 后再送音频。首次启动会编译部分算子。

客户端使用 JSONL。先发送 `{"event":"start","wake_word":"你好科慕"}` 并读回 `session_id`。再以真实 20 ms 时钟发送 16 kHz 单声道 PCM16 little-endian，每帧 640 字节。每行传入 `event=audio`、`session_id`、相对音频起点的 `timestamp`（秒）及 `pcm16_base64`。音频中保留唤醒词、命令和尾部静音。服务自动发出 `wake_detected` 和结果，`result.output` 是文本或 `NULL`。发送 `{"event":"shutdown"}` 停止服务。

## 短命令 DAE 提前启动

正式入口对低于首窗门槛（2 秒）的短命令启用 DAE 提前启动。连续 300 ms 无语音后，按正式 VAD 保留规则取相同 PCM，先算候选 B。正式端点仍等待 700 ms。如果用户继续说话，丢弃候选并尝试取消还在队列的任务。到正式端点只复用 PCM 逐字节相同的候选。流式长命令继续走原来的窗口处理。

板端固定短样本两轮均在说完后约 0.32 秒启动 DAE，串行基线约为 0.72 秒。四次回放的波形、原始 Token 和接受结果通过验收。 [原始记录](output/timeline_early_dae_20261118_150821/results.json)

启动时可加 `--no-endpoint-dae-prefetch` 关闭提前启动。使用验收脚本比较旧路径时加 `--no-early-dae`。

[此前首窗组合验收](output/fastest_preset_20261119_111019/REPORT.md) · [配置摘要](validation/current_system.json)

## 当前总方案

| 阶段 | 正式默认 |
|---|---|
| 唤醒 | Nano CTC 验证「你好科慕」 |
| Enroll | 后台分离 A、复用 KCE Cue，提前计算三路注册特征 |
| Target DAE | 首窗 2 秒，后续窗 3 秒，重叠 150 ms；拼接时裁掉后窗重复前缀 |
| 短命令 | 静音满 300 ms 先算整段候选 DAE，700 ms 确认端点并核对 PCM 后复用 |
| Presence | 验证完整 Target，复用已缓存的注册／前缀特征，阈值 0.59 |
| Nano | 完整 B 就绪且 Presence 接受后运行，Beam=1 |
| 结果 | 接受返回文字，拒识返回 NULL；现场入口显示到 OLED |

模型前向使用 NPU。保留已验证的 DAE 小桶、Nano C0、投影预排布／融合、联合 RoPE、Grouped Attention、融合 RMS。Presence 恢复完整 Target 判定，Beam=1 保留贪心解码。

## 固定音频验收

以下命令会自行启动和停止一个常驻服务，用本目录的四条固定音频验证波形、文本及拒识，并保存原始 Token。Beam=4 时额外要求原始 Token 与原参考一致。先热身首条，再测四条，结束后保存结果和服务时间线。板上只安排一个性能测试，以免 NPU 争用。

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  .venv/bin/python -u scripts/smoke_pcm.py --output "output/smoke_$(date +%Y%m%d_%H%M%S)"
```

快速验证可在上述命令末尾加 `--cases short negative`。复跑整套可加 `--repeat 2`，通常只需一次热身。默认验收正式 `cpu_npu` Presence 配置。需要与串行对照时可设置 `TSASR_PRESENCE_PARALLEL=serial TSASR_FIRST_WINDOW_PRESENCE_PARALLEL=0`。

## 目录与依赖

| 路径 | 内容 |
|---|---|
| [run_system_optimized.sh](run_system_optimized.sh) | 唯一推荐的正式启动入口 |
| [stream_server.py](stream_server.py)、[stream_protocol.py](stream_protocol.py) | JSONL、唤醒、VAD、请求结果 |
| [pipeline.py](pipeline.py)、[streaming_dae.py](src/voice_assistant/streaming_dae.py) | 在线编排、尾窗和 B 拼接 |
| [runtime.py](src/tsasr_f210/runtime.py)、[model.py](src/tsasr_f210/model.py) | Presence / Nano 调度和推理 |
| [runtime_assets/](runtime_assets/) | 当前 DAE、ReDim、C0、RMS 的运行时资产 |
| [benchmarks/component_baseline_v1/](benchmarks/component_baseline_v1/) | 本地固定 PCM 和验收预期 |
| [validation/](validation/) | 当前选型的板端证据 |

基础模型和虚拟环境较大，`model/` 与 `.venv/` 通过相对链接复用同级工作区已有依赖。CANN 由板机提供。服务和验证脚本均从 v1 加载代码、OM 和测试音频，无需原 `asr_system/` 目录。旧入口、实验源码和历史输出仍在原工作区，需要时从那里查阅。

[选型同场 A/B](validation/source_system_paired_summary.json)

## 板端验收结果

早先的 v1 并发验收每类一次，Endpoint→Result 为短 4.336、中 7.140、长 11.260、负 4.310 秒。四条 waveform 哈希与正式版参考一致，正样本原始 Token 一致，负样本返回 NULL。每条调用 C0 70 次、零回退。首次热身 127.347 秒，单独记录。

[并发验收摘要](validation/board_smoke.json) · [并发原始记录](output/smoke_20261118_134024/results.json)

正式串行入口的长样本与负样本复测均通过。验收逐字核对正样本原始 Token，逐条核对分离波形，负样本返回 NULL 并跳过 Nano。 [正式串行原始记录](output/timeline_final_serial_20261118_144712/results.json)

## 多样本离线时间线

完整 Target + Beam=1 截图页：[短命令](tools/pcm_timeline/short.html) · [长命令](tools/pcm_timeline/long.html)。原始记录在 `output/full_target_screenshot_20261119/`。

打开 [历史多配置时间线](tools/pcm_timeline/index.html?case=long&schedule=serial)，切换短、中、长和负样本及对应轮次，播放音频或点击阶段线段。Enroll 轨道包含 A 分离和注册特征，Target 轨道包含 B 分离、前缀和 Nano，Presence 用两路特征做匹配。音频按验收脚本的 PCM 拼接方式生成，服务事件按端点对齐，尾部静音覆盖客户端返回和已标注的收尾阶段。线段表示 Host 阶段，包含其中的等待和同步。

用已有的板端记录重新生成页面数据，无需启动推理服务。传入多个 `--run` 可以合并各轮记录，页面按样本显示中位数和范围。加入串行记录后，可把两种调度的时间线对齐到 B 就绪比较。

```bash
.venv/bin/python scripts/build_pcm_timeline.py --run output/fastest_preset_20261119_111019
```

## USB 麦克风与 OLED 现场运行

在 v1 目录执行以下命令。服务加载并预热后，OLED 显示「请说 你好科慕」，唤醒后说出指令，结果会在屏幕显示 6 秒，随后等待下一次唤醒。拒识显示 NULL。

```bash
./run_live_assistant.sh
```

首次部署验证使用 `./run_live_assistant.sh --check-fixed`，会先经过真实 PCM 协议回放短样本与负样本，对比文字、接受结果和串行配置并记录原始 Token，再打开麦克风。默认选择唯一 USB 麦克风，按 48 kHz 采集并重采样到 16 kHz，复用已有 OLED 驱动。推理进程调用 `run_system_optimized.sh`，与 Bench 使用相同的模型及参数。

日志和最新结果在 `output/live/`，包括 `assistant.log`、`model.log`、`events.jsonl`、`last_result.json`、`status.json` 与服务时间线。停止时执行 `kill -TERM "$(cat output/live/service.pid)"`，会关闭麦克风和推理子进程。

OLED 接口在当前板端需要访问 SPI、GPIO 库和管理设备。重启后设备 ACL 可能重置，可由 root 重新授予当前运行账号以下权限。

```bash
setfacl -m u:HwHiAiUser:rw /dev/spidev0.0 /dev/ascend_manager
setfacl -m u:HwHiAiUser:r /usr/lib64/libdrvgpiocfg.so
```

## 首个 DAE 窗口做一次 Presence

首窗判定仅保留为实验选项，正式默认 `TSASR_FIRST_WINDOW_PRESENCE=0`，使用完整 Target。启用首窗实验时，第一段分离出的 B 就绪后，使用对应的原始命令片段、B 及完整 A 注册参考，并按 `TSASR_FIRST_WINDOW_PRESENCE_PARALLEL` 默认并行运行 Persona / CAM++ / ReDimNet，再使用原融合器判定。后续 DAE 窗口继续分离，完整 B 就绪后复用该判定，再决定是否运行 Nano。短于首窗门槛的命令仍对整段做 Presence。

```bash
TSASR_FIRST_WINDOW_PRESENCE=1 ./run_system_optimized.sh --device npu:0
```

板端验收可用 `scripts/smoke_pcm.py --first-window-presence --repeat 2 --output output/first_window_new`。该模式不再计算后续目标声纹窗口。输出增加 `presence_scope` 和 `presence_input_samples`，流式路径应分别为 `first_window` 和 `32000`。首窗任务失败时记录 `first_window_presence_fallback` 并回退完整 Presence。正式入口默认关闭首窗判定。

这是判定语义的改变。首窗通过后，后续音频不会再次核对说话人。仍使用原 0.59 阈值，本轮固定样本验证不能替代真实场景的拒识校准。

## 完整判定和 Beam=4 回退

正式启动可用环境变量和参数切回完整 Presence 与 Beam=4。该回退保留短命令 DAE 早启。

```bash
TSASR_FIRST_WINDOW_PRESENCE=0 ./run_system_optimized.sh --device npu:0 --beams 4
```

首窗内部并行由 `TSASR_FIRST_WINDOW_PRESENCE_PARALLEL=1` 控制，正式入口默认开启；完整 Target 的三路 Presence 由 `TSASR_PRESENCE_PARALLEL=cpu_npu` 控制，正式入口也默认开启。两者都可显式设为 `0`/`serial` 回退到串行。这里的 `cpu_npu` 表示 CPU 频谱/窗口准备与 NPU 下发重叠，三个神经网络仍运行在同一个 NPU 上。Enroll 的后台注册特征调度继续沿用现有实现。
