# 当前常驻热态 Pipeline 耗时与瓶颈分析

> 后续已完成 [Nano 内部 Profile](output/performance_review/nano_profile/nano_profile_report.md)：同 B 独立正常运行均值2.935s，与Presence并发的带观测均值5.277s。本文的5.151s是旧并发请求整体转写时间，不能全部归为Nano自身独立计算。

> 后续新增三个 Target 长度点的真实 PCM 测试，输入 1.54/3.28/6.76 秒对应 endpoint 延迟 7.233/7.607/13.632 秒。见 [音频长度与延迟报告](LENGTH_LATENCY_REPORT_ZH.md)。本页继续保留原单条请求的组件分析。

本报告分析 **1 秒首窗并行 profile** 的已有热态请求，不重新运行推理。数据来自 `output/early_first_window/result_hot.json` 和对应 Chrome Trace，早于本版本的 3 秒首窗数据不作为当前阶段耗时。

## 1. 结论与测量口径

**当前这条样例，录音结束到客户端结果为 7.844 秒。主要关键路径是：尾窗口 DAE → 完整 B → Nano 转写完成。**

| 指标 | 已记录结果 |
|---|---:|
| 命令 endpoint → 客户端收到结果 | **7.844 s** |
| 服务内部 endpoint → 推理结束 | 7.841 s |
| 最后有效语音样本 → 客户端结果 | 8.544 s |
| endpoint 静音等待 | 0.700 s |
| 完整会话墙钟时间 | 14.767 s，包含音频输入过程 |
| 文本 | 打开客厅的空调打开客厅的空调 |
| Presence | 0.999839，阈值 0.59，接受 |

“录音结束”在本报告中是 VAD 产生 `command_endpoint_ready`，不是 WAV 文件最后一个样本，也不是上层按钮的 stop 时间。服务接收和客户端收到结果已测，**实际 UI 绘制/屏幕显示耗时没有测量**。

这是同一条音频的热态重放，不是多样本平均、p95 或所有命令的耗时保证。新增首窗配置的首次请求 endpoint 延迟为 12.793 s，该首用差异仍需单独归因；本报告不将它混入热态阶段分解，也不隐藏这条记录。

## 2. 当前配置

| 配置 | 值 |
|---|---|
| 输入 | 16 kHz、mono、PCM16、20 ms/块 |
| 采集时钟 | 独立 producer，按绝对时间发送 |
| 唤醒确认 | 真实 Nano CTC，没有标注文本替代 |
| VAD | 本次显式选择 energy VAD |
| Endpoint | 原 700 ms 静音规则 |
| DAE 首窗 | 1.0 s |
| 后续 DAE 窗口 | 3.0 s |
| Overlap | 0.15 s |
| LSTM OM | 原 384 bucket；没有启用验证失败的 640 图 |
| Enrollment | 推测 KCE；A/reference 受 wake verification 门控 |
| Speaker target 特征预取 | 启用 |
| Presence / Nano | eager speculative，最大设备执行预算 2 |
| Nano | 原 F210 LoRA、beam=4、已有 prepack/shared beam |
| 全量 endpoint DAE 探测 | 关闭，避免与流式 DAE 重复执行 |

## 3. 录音结束之后，7.844 秒由什么组成

### 3.1 可以按关键路径相加的分解

| 关键路径区段 | 耗时 | 占客户端总延迟约 |
|---|---:|---:|
| DAE 收尾和拼接等待 | **2.371 s** | **30.2%** |
| 收尾之后的推理段 | **5.470 s** | **69.7%** |
| 客户端与服务计时边界差额 | 约 0.003 s | 小于 0.1% |
| 合计 | **7.844 s** | 100% |

这里的约 3 ms 是两种计时口径的差额，可能包含 endpoint 处理迟到、IPC 和客户端轮询，不能单独当作精确的传输时间，更不能当作 UI 显示时间。

### 3.2 5.470 秒推理段内部

完整 B 发布前后约有 26 ms 的调用/准备边界。B Ready 后两条路径并行：

| 分支 | 调度排队 | 分支执行 wall | 从 B Ready 到分支结束约 |
|---|---:|---:|---:|
| Presence | 0.090 s | 3.492 s | **3.583 s** |
| Nano ASR | 0.290 s | 5.151 s | **5.442 s** |

Presence 与 Nano 的实际 **host-wall 重叠约 3.293 s**。这是任务墙钟重叠，不是已经证明的纯 NPU kernel 并发时间。

本条为接受样本，最终必须等 Nano：

```text
7.844 s
≈ 2.371 s DAE 收尾
  + 0.026 s B 发布/调用边界
  + max(0.090 + 3.492, 0.290 + 5.151)
  + 少量门控/结果发送边界
```

**不能把 Presence 3.492 s 和 Nano 5.151 s 直接相加。** Presence 已在 endpoint 后约 5.98 s 完成；直到 endpoint 后约 7.84 s 才等到 Nano，最后约 1.86 s 主要是在等 Nano。

## 4. 实际关键路径时间线

以下以命令 endpoint 为 T=0。时间从 Trace 推导并四舍五入，客户端结果为独立采集时钟口径，边界有数毫秒差别。

```text
T=-0.70  最后有效语音样本
T=-0.10  第一个 1 秒 DAE 窗口已完成，首段 B 稳定

T= 0.00  命令 endpoint
    │
    ├── Tail DAE：约 2.340 s
    │        └── speaker prefix 工作在旁路运行
    ▼
T≈ 2.34  Tail DAE 完成
T≈ 2.37  stream.finish 返回
T≈ 2.40  完整 B Ready
    │
    ├── Presence 排队约 0.09 s
    │   T≈2.49 → T≈5.98：执行约 3.49 s，最终接受
    │
    └── Nano 排队约 0.29 s
        T≈2.69 → T≈7.84：执行约 5.15 s，得到文本
                                  │
                                  ▼
                           Result Gate → 客户端结果
```

**本条 critical path：Tail DAE → B final → Nano 排队与转写 → Gate。**

Presence 是最终决策必须依赖的分支，但本条它先完成，不是最后限制返回时刻的分支。对负样本，结果应在 Presence 判拒后返回 `NULL`，不等待 Nano；该 profile 的真实负样本耗时本轮没有测量，不能用本条接受样本反推。

## 5. Enrollment 每一部分用时及完成位置

下表“执行 wall”是任务函数范围内的墙钟耗时，可能包含内部 CPU/NPU 同步和模型锁等待，不是纯 NPU 计算时间。音频时间轴按唤醒候选事件映射，约数用于判断是否被后续录音隐藏。

| 阶段 | 执行 wall | 主要任务线程 CPU 时间 | 约在音频时间轴完成 |
|---|---:|---:|---:|
| Enrollment 音频加载/归一化 | 0.0028 s | 0.0027 s | 1.54 s |
| Wake CTC | 0.649 s | 0.325 s | 2.17 s |
| KCE / cue | 0.573 s | 0.153 s | 2.12 s |
| Enrollment DAE，提取 A | 2.053 s | 0.166 s | 4.22 s |
| CAM++ reference | 0.373 s | 0.152 s | 4.60 s |
| ReDimNet reference | 0.825 s | 0.019 s | 5.42 s |
| Persona reference | 0.207 s | 0.015 s | 5.63 s |
| reference 聚合/发布 | 约 0.0001 s | 约 0.0001 s | 5.63 s |

业务事件：

- 唤醒候选分段完成：1.52 s。
- Target 分段开始：2.82 s，包含分段器前滚音频。
- Target 最后有效语音：6.22 s。
- Target endpoint：6.92 s。

因此：

- Target 开始时 cue 已完成，A/reference 尚在后台计算。
- 最后语音前约 **0.59 s**，A 和三套 reference 已全部完成。
- endpoint 前约 **1.29 s**，全部 enrollment 计算已经完成。
- **本条结束录音后没有再等待 enrollment。**

CTC 与 KCE 有重叠，不能把 0.649+0.573 当作两个串行阶段。三套 reference 同时可 Ready，但本次实际任务执行区间基本串行；调度预算、运行中 DAE 和 NPU 执行共同决定它们何时开跑。

表中的 CPU 时间仅统计该任务主线程的 `thread_time`，不包含所有框架辅助线程，不能据此直接计算整机 CPU 利用率或把 wall−CPU 当作纯 NPU 时间。

## 6. Command DAE 为什么仍然占 2.371 秒收尾

### 6.1 两个实际窗口

| 窗口 | 对应 Target sample 区间 | 输入长度 | 任务 wall | 任务线程 CPU |
|---|---|---:|---:|---:|
| 首窗 | `[0, 16000)` | 1.00 s | **2.999 s** | 0.187 s |
| 尾窗 | `[13600, 56000)` | 2.65 s | **2.340 s** | 0.197 s |

两个窗口有 2400 samples，即 150 ms overlap。拼接输出总长为 56000 samples，即 3.50 秒；后续窗口的重叠部分不重复写入。

### 6.2 首窗已提前提交，但不能把任务 wall 全当成神经网络时间

首窗在音频约 3.82 s 成为 Ready，Target 分段开始后约 1 秒，已不再等到原来的 5.82 s。

但 A 的 DAE 此时尚未完成：A 在约 4.22 s 才 Ready。两者共享 DAE 实例及模型锁，首窗任务至少有约 **0.40 s** 无法与该 A forward 同时进入模型。因此 2.999 s 首窗 wall 包含内部等待、CPU 准备和同步，不能说“1 秒音频纯网络就要 3 秒”。

首段 B 最终约在音频 6.82 s 稳定：

- 比最后语音 6.22 s 晚约 0.60 s；
- 比 endpoint 6.92 s 早约 0.10 s。

所以本条虽然 DAE 在录音期间已经启动，**首段 B 并没有在用户还在说话时提前完成**。它主要覆盖了录音过程和 endpoint 静音等待中的计算。

### 6.3 Tail 才是 endpoint 后的 DAE 关键路径

尾窗约在 endpoint 后立即入队并开始，调度排队小于 1 ms；执行约 2.340 s。尾窗 DAE 本身不是卡在 Python 任务队列上。

当前尾窗覆盖 2.65 秒音频，还要等最后一部分输入稳定，不能在录音一开始就完成。首窗更短虽使其早 Ready，但也让剩余尾窗从原 3 秒首窗方案的 0.65 秒变成 2.65 秒；两种布局的成本必须整体看，不能只比较首窗提交时刻。

原 3 秒首窗那一条记录的 DAE 收尾为 3.637 s，本次为 2.371 s，差约 1.266 s。这个差值只对应同一样例的已测记录，不是所有长度都能保证节省的数值。

## 7. Presence 内部每一部分

本次 `presence_parallel=serial`，即三个 Presence 子分支在同一个任务中串行执行；该任务与 Nano 并行。

| 子分支 | wall 时间 | 占 Presence 约 |
|---|---:|---:|
| Persona：原始 Target/B 与 A 的条件比较 | **0.284 s** | 8.1% |
| CAM++：1/1.5/2s 窗口编码、匹配与聚合 | **1.532 s** | 43.9% |
| ReDimNet：2s 窗口编码、匹配与聚合 | **1.675 s** | 48.0% |
| 调用/融合等边界 | 约 0.002 s | 小于 0.1% |
| Presence 总体 | **3.492 s** | 100% |

这些分支计时包含各自的音频处理、编码、同步与相似度计算，当前没有进一步分离出每种网络的纯 forward 时间。

结论：**Presence 内部最值得关注的是 ReDimNet 和 CAM++，不是 Persona，也不是 CPU calibrator。**

但本条 Presence 比 Nano 早约 1.86 秒完成。如果只孤立缩短 Presence、完全不影响 Nano 的资源占用，最终结果时间不会按相同幅度下降。它的优化价值还包括降低与 Nano 的竞争、改善负样本返回。

## 8. 前缀 embedding 缓存：实际提前了多少

本条共有 **3 hits / 13 misses**。不能将启用了缓存理解成“大部分 target features 已在录音时算完”。

实际完成的前缀任务有 3 个，均为 CAM++：

| 预取任务 | 运行 wall | 时机 |
|---|---:|---|
| 首段 1s B 的 CAM++ 窗口 | 0.246 s | 首段 B 稳定后，跨过 endpoint，与尾窗有部分重叠 |
| 最终 B 产生后的 CAM++ 窗口之一 | 0.142 s | 尾窗完成后 |
| 最终 B 产生后的 CAM++ 窗口之一 | 0.342 s | 尾窗完成后 |

其余未开始的前缀任务被取消，最终 Presence 编码缺失窗口，没有等待同一个执行器中尚未开始的任务。

本条 **ReDimNet target-prefix 任务没有提前完成**：首段稳定 B 只有 1 秒，不够构造其 2 秒窗口；等尾窗补全后，最终 Presence 已可开始，相关低优先级任务未及时运行便被取消。

这说明第二个调度问题：尾窗结束时继续创建大量单窗预取任务，可能与最终 Presence/Nano 排队竞争。B final 后应评估直接批量编码剩余窗口，而不是继续走“前缀预取”路径。这里只指出可改进点，没有重新运行新的方案。

## 9. Nano：当前最大返回限制

本条 Nano 任务：

- B Ready 后排队约 **0.290 s**；
- 完整转写 wall 约 **5.151 s**；
- 任务主线程 CPU 时间约 **2.180 s**；
- 最终文字正确，仍使用 beam=4。

`decode_seconds` 覆盖的是完整 `_transcribe()`，包括：

```text
B 读取 / 声学输入准备
    → acoustic encoder / adaptor 等 inference_prepare
    → Qwen prefill
    → 自回归生成
    → beam bookkeeping、CPU/NPU 交互
    → token 解码与文本规范化
```

**目前没有这些子阶段的独立时间戳，因此不能给出 encoder、prefill、逐 token decode 各用了几秒。** 当前只能确定整个 Nano 路径是最后完成的必要分支，并且该任务主线程确实消耗了约 2.18 秒 CPU 时间。

下一步最有价值的 profile 是在现有转写调用内部划分上述边界，而不是把 5.15 秒笼统称为“全是大模型推理”，也不是未经质量验证改 beam=1。

## 10. LSTM / ACL：已有计数能说明什么

以下通过同一进程内“首轮请求结束后的累计计数”和“本次热请求结束后的累计计数”相减得到，覆盖本次 enrollment A、首窗和尾窗的 LSTM 调用；不是将包含 warmup 的累计数字直接当成热请求耗时。

| 项目 | 本次热请求增量 |
|---|---:|
| temporal LSTM OM 调用 | 18 次 |
| band LSTM OM 调用 | 18 次 |
| 总调用 | **36 次** |
| 输出分配/descriptor 准备等 host 边界 | 0.0076 s |
| PyTorch queue 同步等待 | **0.5489 s** |
| ACL execute + stream 同步 | **5.6750 s** |
| descriptor 清理 | 0.0025 s |

说明：

1. 36 次与 3 次 DAE、每次 12 个 LSTM 相符。该计数不包含 ReDimNet OM。
2. execute+stream sync 包含设备执行和等待，不是纯 kernel 时间。
3. 这些调用分布在录音前后，不能把 6 秒多全部再加到 7.844 秒上。
4. descriptor 准备和清理合计仅约 10 ms，不是当前优先级最高的优化对象。
5. queue sync 的 0.549 秒值得继续归因，但部分发生在录音过程中，不能直接承诺去掉同步就省 0.549 秒；现有同步承担输入就绪与 buffer 生命周期的正确性保证。
6. 新 640 bucket 先前验证失败，当前未启用，不能把其局部速度当作已部署收益。

## 11. 音频输入和内存

| 指标 | 记录 |
|---|---:|
| 最大采集迟到 | 2.41 ms |
| p95 采集迟到 | 0.114 ms |
| 最大 transport 积压 | 1 个 20 ms 帧 |
| 最大 transport lag | 2.54 ms |
| NPU 当前 allocated | 2322.81 MiB |
| NPU reserved | 3222 MiB |
| NPU allocated 高水位 | 2857.51 MiB |
| 进程 RSS 高水位 | 10026.52 MiB |

当前没有看到输入队列大量积压，这条样例的主要延迟是推理与执行依赖，不是 PCM 发送变慢。内存高水位包含启动/warmup 和前一次请求，不能当作本条请求独占峰值；CPU/NPU 使用统一内存，也不能简单把这些内存数字相加。

## 12. 优化优先级

### 第一优先级：最终 B → Nano 完成

该路径从 B Ready 起约 5.44 秒，占最终决定返回时刻的主要部分。先补 Nano 内部 encoder/prefill/生成/beam 管理的计时，再根据真正占比优化。Presence/Nano 的 host-wall 重叠已发生，继续增加整模型线程数没有依据。

### 第二优先级：稳定 B 的产生与尾窗执行

首窗 Ready 已提前，但 A 与首窗共用 DAE 实例，首窗仍有资源等待。首段输出在说完后才稳定，前缀预取空间受限。应联合分析 A/command 的模型锁、实际 forward、padding/bucket 和 CPU 频谱边界，而不是继续只调启动秒数。

### 第三优先级：speaker 剩余窗口与最终任务的资源竞争

本条 ReDimNet 没有提前完成 target embedding，CAM++ 也只命中 3 个窗口。B final 后应评估停止新增低优先级单窗预取，并将剩余窗口批量处理，让 Presence/Nano 尽快获得资源。

### 暂不优先：已隐藏的 enrollment、微小文件/descriptor 开销

Enrollment 本条在 endpoint 前约 1.29 秒完成，继续孤立加速未必直接减少本条 endpoint 延迟；descriptor 操作合计约 10 ms。它们不是当前 7.84 秒的主要来源。

## 13. 证据与局限

- [当前热态原始结果](output/early_first_window/result_hot.json)
- [当前热态 Chrome Trace](output/early_first_window/result_hot.trace.json)
- [当前 Gantt 时间线](output/early_first_window/timeline.svg)
- [当前首轮记录](output/early_first_window/result.json)
- [历次实现和优化报告](OPTIMIZATION_REPORT.md)

本报告没有新增 NPU 测试。没有完整 UI 显示计时，没有当前 profile 的大样本 CER/FAR/FRR/p95，也没有新增专门的混合说话人/负样本对照。Trace 主要记录 host wall、主线程 CPU、资源排队与部分 ACL 边界，没有声称提供纯设备 kernel 分解。尚未独立测量的子阶段明确标为未拆分，不能编造其耗时。
