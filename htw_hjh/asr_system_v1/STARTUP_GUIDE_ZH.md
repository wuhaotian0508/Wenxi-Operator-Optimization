# ASR System v1 启动说明

## 自动启动

当前已经安装并启用：

```text
asr-system-v1.service
```

它由 systemd 在开机时自动启动，唤醒词固定为 `你好科慕`，使用 USB 麦克风和 OLED。服务不依赖网络或 Tailscale。

检查：

```bash
systemctl is-enabled asr-system-v1.service
systemctl is-active asr-system-v1.service
systemctl status asr-system-v1.service
```

正常结果：

```text
enabled
active
```

## 手动启动/重启

通常不需要手动启动。需要立即重启时：

```bash
systemctl restart asr-system-v1.service
```

启动过程需要等待模型加载、NPU 初始化、算子编译和 warmup，首次或重启通常需要 1～3 分钟。看到以下日志才表示可以使用：

```text
MODEL READY
microphone_connected
请说 你好科慕
```

## 停止服务

```bash
systemctl stop asr-system-v1.service
```

## 现场使用

服务 ready 后，对 USB 麦克风说：

```text
你好科慕
```

然后继续说命令。接受时 OLED 显示文本，目标说话人不匹配时显示 `NULL`。

## 实时查看状态

```bash
tail -F output/live/systemd.console.log
tail -F output/live/events.jsonl
jq '{output,accepted,wake_ctc_text,dae_input,stage_timings,online_timing}' output/live/last_result.json
```

查看硬件：

```bash
npu-smi info
arecord -l
```

## 网线和 Tailscale

正常运行不需要网线。Tailscale 只用于远程 SSH 管理；拔网线后服务、NPU、USB 麦克风和 OLED 仍会运行。拔网线前确认 systemd 状态为 `active` 即可。

## 故障处理

```bash
systemctl status asr-system-v1.service
journalctl -u asr-system-v1.service -n 100 --no-pager
tail -100 output/live/model.log
cat output/live/status.json
```

确认 USB 设备是 `plughw:CARD=Device,DEV=0`，不要同时手动运行第二个 `stream_server.py` 或 `run_live_assistant.sh`。
