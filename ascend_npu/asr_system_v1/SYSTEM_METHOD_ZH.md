# ASR System v1 完整方法说明

## 1. 总体链路

```text
USB 麦克风 48kHz → 重采样为 16kHz PCM → 20ms VAD 分段
→ Nano CTC 唤醒确认 → 后台 enrollment A 与注册特征
→ Target DAE 提取 B → Persona/CAM++/ReDimNet Presence
→ probability >= 0.59 ? Nano ASR : NULL
→ OLED 显示结果
```

系统运行在 Orange Pi AI Pro / Ascend 310B1 上，模型和主要前向计算在 NPU，频谱边界、VAD、文件和状态机在 CPU。

## 2. 模型组成

| 模块 | 作用 |
|---|---|
| Nano CTC | 在线确认唤醒词 |
| KCE | 将“你好科慕”转成音素条件 |
| DAE/BSRNN | 提取唤醒者 A 和命令目标语音 B |
| Persona/WavLM | 目标说话人存在性证据 |
| CAM++ | speaker embedding 相似度 |
| ReDimNet | 第二条 speaker embedding 相似度 |
| calibrator | 五特征融合，阈值 0.59 |
| Nano Qwen3 + F210 LoRA | 最终文本识别，正式配置 Beam=1 |

## 3. 在线时序

唤醒段由 VAD 结束后，Nano CTC 进行确认。当前唤醒匹配使用文字、拼音、声母和韵母相似度，噪声下的“你好科目”“你好坑目”“年好部户”可以通过唤醒门控；“空”“你要”等过短片段拒绝。

唤醒通过后，后台开始 enrollment DAE、KCE cue、CAM++ reference、ReDimNet reference 和 Persona reference。用户继续说命令时，Target DAE 在后台分块计算。

命令连续静音 700ms 后确认 endpoint。命令中间停顿保留以维持时间轴，唤醒后命令开始前的空白不进入 command DAE，endpoint 等待静音只保留必要尾部上下文。

## 4. DAE 窗口

正式 profile：首窗 2 秒，后续窗口 3 秒，重叠 150ms。短命令可以整段处理或使用 endpoint 提前候选；长命令在说话过程中分块处理。

当前固定样本：

| case | B 长度 | DAE 窗口 |
|---|---:|---|
| short | 1.76s | 1.76s 单窗 |
| middle | 3.50s | 2.00s + 1.65s |
| long | 6.98s | 2.00s + 3.00s + 2.28s |
| negative | 2.70s | 2.00s + 0.85s |

## 5. Presence 和拒识

Presence 五个特征为：ReDimNet 2s mean、CAM++ 1s mean、CAM++ 1.5s mean、CAM++ 2s mean、Persona probability。校准后：

```text
p >= 0.59 → 接受并运行 Nano
p <  0.59 → NULL，不运行 Nano
```

## 6. NPU 优化

当前正式 profile 使用：

- DAE LSTM 静态 OM bucket；
- ReDimNet 静态 OM；
- 频谱 CPU/NPU 边界；
- Qwen 权重预排布；
- shared beam prefill；
- Nano C0/FSMN 和融合 RMS 资产；
- enrollment 后台预取；
- DAE 流式尾窗；
- serial Presence，避免 NPU 竞争；
- 完整 Target Presence，保持拒识语义。

## 7. 延迟基线

正式 v1 固定样本热态端点到结果约为：

```text
short：3.6s
middle：4.4s
long：6.2s
negative：1.9s
```

启动首次加载和 warmup 约 1～3 分钟，只支付一次。运行时的详细日志：

```text
output/live/systemd.console.log
output/live/model.log
output/live/assistant.log
output/live/events.jsonl
output/live/status.json
output/live/last_result.json
output/live/service.trace.json
```

## 8. 系统约束

- systemd 只运行一个 v1 现场服务实例；
- 不要手动再启动第二个 `run_live_assistant.sh` 或 `stream_server.py`；
- USB 设备是 `plughw:CARD=Device,DEV=0`；
- 服务不依赖网线或 Tailscale；
- NPU 当前可能显示 Alarm，但可正常运行；
- 流式服务当前按单会话使用，不支持任意多会话并行。
