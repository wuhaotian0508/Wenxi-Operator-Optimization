# Command DAE：已确认问题与新增观测

本轮先补足观测，不改变窗口、精度、模型参数、同步语义或音频拼接。所有新增观测默认关闭；本轮没有启动 NPU、没有加载模型，没有重新运行板端 DAE。

## 1. 已有长样例的真实等待路径

证据为 `output/length_sweep/phrase_x4.trace.json`，会话 `15ea8622d98944d38eddb87ac88ac4f8`。以下以自动 command endpoint 为 T=0。

| 工作 | Ready / 开始 | 完成 | 耗时与含义 |
|---|---:|---:|---|
| 第三窗 `[59200,107200)`，3.00秒 | 窗口 worker 在 T−0.879s 处理 | 稳定输出 T+1.895s | 窗口 wall 2.773s |
| 第四窗 `[104800,111680)`，0.43秒 | endpoint 时 Ready | worker 在 T+1.904s 才处理 | **worker backlog 约 1.903s** |
| 第四窗统一调度执行 | T+2.066s | T+5.219s | 调度队列约 0.163s，任务函数约 3.152s |
| 第四窗整体 worker wall | T+1.904s | T+5.219s | 3.316s，包含统一队列等待 |
| 完整 B Ready | — | T+5.273s | 还包括输出校验、回调、拼接和调用边界 |

0.43 秒尾窗包含 0.15 秒 overlap，真正新增尚未覆盖区域为 **0.28 秒**。这些采样不能跳过。当前最后 0.28 秒触发了额外完整 DAE 调用，这一点已由现有 Trace 和样本范围确认。

`StreamingDAE` 的一个专用 worker 顺序取窗口，每次提交统一调度后立即 `future.result()`。因此，下一个已 Ready 的窗口仍会等待前一个窗口结束。此处的 1.903 秒主要是 **流式窗口队列等待**，不能称作 NPU 调度队列等待；第四窗真正的统一调度队列只有约 0.163 秒。

## 2. 已确认的全设备同步与竞争机制

当前静态 LSTM tensor-I/O 路径在 `src/tsasr_f210/acl_model.py::OmModel.run_tensors()` 内，每次执行顺序为：

```text
PyTorch 输入张量/descriptor 准备
→ torch.npu.synchronize(device)
→ ACL execute_async(..., 当前 stream)
→ ACL synchronize_stream(当前 stream)
→ descriptor 清理
```

第一处是设备级同步，并非仅等待这一条 LSTM 所在 stream。长样例第三/第四 DAE 窗口执行期间，已有 CAM++ 和 ReDimNet target-prefix 任务在另一条执行路径上运行，因此这些任务有可能通过全设备同步边界延长 DAE 的等待。

**已确认的是代码中的全设备屏障和 Trace 中的 host-wall 重叠；尚未确认的是各个 prefix kernel 对 DAE 造成了多少毫秒干扰。** 不能将所有 3.316 秒都归因于 padding、锁或前缀竞争，也不能通过直接删除同步解决。现有同步同时保护 PyTorch host task queue 输入就绪以及 ACL descriptor/buffer 生命周期。

## 3. 384 bucket 对短尾的含义

现有配置 `win=512, stride=128`，STFT 使用默认 center padding。长度 6880 samples 的 0.43 秒窗口对应 **54 个 STFT 时间帧**。当前 manifest 为：

- Temporal：batch 32、steps 384。
- Band：batch 384、steps 32。

在本模型 32 bands、batch=1 的通常形状下，短尾会提出 temporal `(32,54)` 和 band `(54,32)`，都装入相应 384 bucket。按 tensor 槽位计算未使用容量为约 **85.94%**。1 秒窗口通常为126帧，约67.19%槽位未使用；3秒通常为376帧，约2.08%槽位未使用。

这是对已知配置和代码的形状推导，**不是本轮新增设备观测**。新的 profiler 将记录每一层实际 `pool.select(role,batch,steps)` 的参数来验证。OM 同时接收真实 sequence lengths，不能仅用 padding 百分比宣称同等比例计算都浪费了。

## 4. 新增可开关观测

新增文件：`src/tsasr_f210/dae_profile.py`。

集成文件：`src/voice_assistant/streaming_dae.py`。

启用方法，在启动服务前设置：

```bash
export TSASR_DAE_PROFILE_DIR=/绝对路径/dae_profile
export TSASR_TRACE_ACL=1
```

不设置 `TSASR_DAE_PROFILE_DIR` 就保持观测关闭。`TSASR_TRACE_ACL=1` 仅启用已有 ACL 边界计时；新增 profiler 没有插入任何设备同步。每个窗口和最终 stitch 写独立 JSON，文件名包含 session_id、窗口起始 sample 和唯一 profile_id。

### 每个窗口的 schema

- `metadata.start_sample / end_sample / samples`：输入采样范围。
- `metadata.worker_backlog_wait_seconds`：窗口提交到专用 worker 取出的时间。
- `metadata.scheduler_wait_seconds`：worker 提交统一调度到函数实际开始的时间。
- `metadata.model_input_samples / input_padding_samples`：最小 FFT 支持长度补齐量。
- `metadata.reused_cue`：是否实际传入 cached cue。
- `metadata.output_samples`：裁剪后的输出长度。
- `stages / spans`：每段 inclusive wall、exclusive wall、主线程 CPU、进程 CPU。
- `bucket_selections`：每次真实 bucket 选择、输入 batch/steps、容量、是否超桶分块、未使用 tensor 容量比例。
- `acl_calls`：每次 LSTM ACL 调用 wall 和已有 descriptor / queue-sync / execute+stream-sync / cleanup 边界；未启用已有 ACL trace 时明确为 null。

### 具体阶段

```text
window_task
├─ normalize_and_input_h2d
├─ condition_prepare
├─ execution_slot_wait
├─ model_lock_wait
├─ dae_forward
│  ├─ stft_with_input_d2h
│  ├─ band_split_and_h2d
│  ├─ bottleneck
│  ├─ cue_lookup_or_kce
│  ├─ separator
│  │  └─ lstm_acl_boundary × 实际调用数
│  ├─ mask_and_output_d2h
│  └─ istft_and_output_h2d
└─ output_to_host

stitch（单独记录）
```

方法 wrapper 在原有 DAE 模型锁内安装和恢复，只记录当前 profiling thread，退出或异常时恢复原始方法。不读取设备 tensor 数值，不保持输入输出 tensor 引用，不额外复制音频。

`wall` 含已有同步及异步 dispatch，不是纯设备时间；`process_cpu_seconds` 含同时运行的其他线程，也不能相加。嵌套部分同时记录 exclusive，避免 separator 与其中 LSTM 再次累加。`device_execution_seconds` 和尚无法分离的纯同步字段明确为 null。

## 5. 本轮验证

只运行 CPU 测试：

```bash
.venv/bin/python -m unittest discover -s asr_system/tests -p 'test_dae_profile.py' -v
```

三个测试全部通过：

1. 实际模拟 kernel 和 bucket 选择，验证形状、padding、原有 ACL 边界以及嵌套独占时间。
2. 异常后恢复方法；其他线程不会写入该 profile。
3. 开启观测后，Identity Worker 对 **3.02s、3.04s** 输入逐 sample 一致，无短尾采样丢失，分别生成两个窗口与一个 stitch profile。

两个修改文件的 Python 语法检查通过。真实 DAE waveform 等价性和 profile 开销尚待统一板端测试，不在 CPU 测试结果中冒充已验证。

## 6. P0 完成后的最小定向实验

先仅对同一条 6.76 秒 Target 开启上述观测，保留当前全部质量配置，回答：

1. 第四窗任务中，模型锁、全设备 queue-sync、ACL execute+sync、频谱处理分别占多少。
2. 该尾窗实际选择的 12 个 OM 形状是什么。
3. 同时执行的 prefix 任务是否明显扩大全设备同步边界。

随后只做一个有明确假设的 A/B：**尾窗 Ready 后停止新增低优先级 speaker-prefix，取消尚未运行的 prefix，允许已运行任务安全完成。** 对比 endpoint→B final、总 endpoint 延迟与最终 feature/cache/CER 一致性。这个候选未在本轮实施或开启；应由总 agent 在 Nano P0 报告后统一安排。

若测量证实主要开销来自短尾独立调用，再比较保持全部采样的尾窗合并/重算与更小的已验证 bucket。不要先改首窗长度或新增 DAE 模型副本，也不要将执行中 Enrollment DAE 暴力抢占。

## 7. Phase 1 后的只读实现复核

### 关闭观测时

`StreamingDAE.__init__()` 只读取一次 `TSASR_DAE_PROFILE_DIR`。未设置时，不创建 `DaeProfile`，不安装 model/kernel wrapper，不访问 bucket/ACL profile 列表，不写 JSON，不调用 shape 描述函数。

原有的 execution guard、DAE RLock、inference mode、autocast、归一化、条件构造、forward、唯一的输出 `.cpu().numpy()` 都保留相同的调用顺序。**没有新增模型锁、设备同步或 tensor/audio copy。** PCM `push()` 接收路径没有增加环境变量读取或 profiling 分支。

关闭观测仍有少量 Python 调用开销：一个 window closure、若干 `profile_span()` 的 ContextVar 查询与空上下文、`ExitStack` 管理原有上下文，以及初始化的空容器。因此只能说没有新增设备工作，不能声称关闭开销严格为零；真实 wall 开销应由主 agent 的固定 B/固定输入 A/B 验证。

### Hook 并发与生命周期

- `profile.activate()` 在实际 NPU scheduler 执行函数内部进入；没有假设 `ThreadPoolExecutor` 会自动传播 ContextVar。
- `model_hooks()` 在原有 `runtime.dae_lock` 已取得后安装，`ExitStack` 按反序先恢复 hooks，再释放模型锁。成功、异常均恢复实例原有 override，原本继承的方法通过删除临时实例属性恢复。
- 每个 wrapper 检查 `current_profile() is self`，其他线程即使碰到临时 wrapper 也只执行原方法，不写这个 profile。
- **ContextVar 只保证观测归属隔离，不是实例 patch 的互斥锁。** 安全性仍依赖同一个 DAE/OM 实例的调用持有已有模型锁。当前 DAG 的 KCE、Enrollment A、Command DAE、完整 `infer()` 路径使用同一 `runtime.dae_lock`。
- legacy `prepare_enrollment()` 可直接调用 `_separate_enrollment()`，该内部函数没有自行取得锁；外部不得绕过正常 DAG/调用锁让它与 profile 并发。该限制也是原有可重入/buffer 安全约束，不能用 ContextVar 掩盖。
- 单个 profile 的 `stack` 只由实际执行函数所在一个线程写；不应将同一个 profile 对象主动共享给多个并行 forward。

启用观测时，窗口 JSON 写入发生在 `self.timings` 取值之后、stable-prefix 事件发布之前。因此 trace 中完整窗口区间可能比 `worker_window_wall_seconds` 多出文件写入与记录开销；下一窗 backlog 也可能包含前一窗的 JSON 写入、callback。必须与关闭 profile 的正常延迟分开报告。

## 8. 字段如何相加

对单个正常完成窗口：

```text
window_task.wall
  = window_task.exclusive_wall
    + 所有直接子阶段 inclusive wall

separator.wall
  = separator.exclusive_wall
    + 其中各 lstm_acl_boundary.wall
```

也可对这个窗口树内**全部 span 的 exclusive wall 求和**，得到 `window_task.wall`。不能把 `window_task.wall + dae_forward.wall + separator.wall + LSTM wall` 相加。

`metadata.scheduler_wait_seconds` 的起点在专用 worker 取窗后，包含创建 profile、提交调度和进入执行函数的小段 host 开销；严格的 ready→start 统一调度等待以 Chrome Trace 的 Task 时间戳为准。`execution_slot_wait` 还包含 guard 进入时的原有设备上下文/trace 准备，不能把它全部解释为 Semaphore 等待。

`worker_backlog_wait_seconds` 是另一个、发生在函数调度之前的区间。它与该窗执行可以相加研究“这个窗口 Ready 到完成”，但多个窗口的 Ready 时刻重叠，不能把所有窗口的 backlog 与 wall 累加当成 endpoint 延迟。最终关键路径仍应使用事件时间轴。

### ACL 计数的归属限制

跨请求累计的 `resource_metrics.lstm_acl_cumulative_seconds`、pool calls 或 kernel profile 数量不能在两个任意 host 时间点相减后，就声称差值只属于某个 Session/线程。只要同一个实例有其他调用穿插，差值就包含那些调用；异步工作还会跨越边界。

本观测在已有 DAE 锁内，紧邻每一次具体 kernel 调用读取其新增 ACL row，并立即复制数值，避免将全局累计差分冒充单窗归因。即便如此，`pytorch_queue_sync` 中的全设备等待仍可能等待其他模型，`execute_and_stream_sync` 也是执行与等待的合计，**不代表只属于当前模型的纯 kernel 时间**。

## 9. 最小一条长样例的复现命令（尚未执行）

下面从工程工作区根目录 `/home/HwHiAiUser/work/htw_hjh/asr` 运行。先用一个新服务目录启动常驻实例并完成原 warmup，bootstrap 本身不新增业务样本；随后只发一个 `phrase_x4`（Target 6.76 秒）的实时 PCM 请求。

```bash
TSASR_DAE_PROFILE_DIR="$PWD/asr_system/output/performance_review/dae_profile/windows" \
TSASR_TRACE_ACL=1 \
  .venv/bin/python -u asr_system/benchmark_pcm_service.py \
  --directory asr_system/output/performance_review/dae_profile/service \
  --start-service --parallel-profile --stream-first-chunk-seconds 1.0 \
  --demo-repeats 0 --dataset-ids '' --vad energy

.venv/bin/python -u asr_system/benchmark_length_sweep.py \
  --service-directory asr_system/output/performance_review/dae_profile/service \
  --output-directory asr_system/output/performance_review/dae_profile/long_case \
  --repeats 4 --vad energy
```

`--parallel-profile` 保持 1 秒首窗、3 秒后续窗、beam=4、原 LoRA、阈值0.59、cue 复用与当前 Presence/Nano 配置。所有真实请求仍由 VAD 的700ms连续静音自动结束，不发 stop/flush。

环境变量必须在**启动服务进程前**传入；重新运行客户端不能改变已运行服务的环境。复现目录若已有常驻服务，应先由总 agent 核对其 profile 环境或安排安全关闭，不能仅依据目录名字假设开关已生效。此命令由总 agent 独占安排 NPU，不由子 agent 执行。

## 10. `tail_ready` 后暂停 Prefix 的准确接入点（设计，未修改）

当前 `command_endpoint_ready` 是 Trace 事件，没有通用事件监听器，不能只注册一个 trace listener 就认为暂停已生效。建议由控制逻辑显式调用一个 session 级别的 `freeze_prefetch()`：

1. 在 `stream_protocol.PcmStreamSession._feed_one()` 得到非空 `utterance` 的 endpoint 分支，**向 stream push 最后保留的音频之前**暂停新 prefix 提交。这样不会遗漏 endpoint 时补入音频恰好触发新整窗的情况。
2. 在 `pipeline.StreamingDAEController.finish()` 中，在 `_start_if_ready()` 后、调用实际 `StreamingDAE.finish()` 前再次幂等设置，覆盖 stream 在 endpoint 后才启动的情况。控制器应保存 endpoint/freeze 状态，使后来创建的 `PrefixSpeakerCache` 从一开始就禁止新增预取。
3. `PrefixSpeakerCache.on_piece()` 继续接收、量化并保存完整稳定 PCM；只停止新增编码任务。保留已完成 embeddings，最终 `embeddings()` 对缺失窗口走现有完整编码 fallback。
4. 仅对该 cache 拥有的 Futures 执行 `cancel()`，撤销未开始的 prefix；已运行任务允许安全完成。不调用 session-wide cancel，不取消 DAE、References、Presence 或 Nano，不中断 ACL/NPU forward。
5. 记录 freeze 时间、撤销结果、运行中未能取消的窗口、最终 hits/misses/重复编码。这个候选应有独立默认关闭开关。

如果只在 `command_B_final_ready` 才暂停，对 endpoint 后第三/第四 DAE 窗口遭遇的 prefix 竞争已经太晚。如果只在 `StreamingDAE.finish()` 内处理 callback 对象，又会把 speaker-cache 的业务策略耦合进音频拼接底层，因此优先放在 session/controller 生命周期边界。
