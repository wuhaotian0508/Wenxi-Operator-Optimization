# Orange Pi AI Pro 语音推理优化复盘

这轮实验在 Orange Pi AI Pro 的单颗 Ascend 310B1 上完成，环境为 CANN 8.5、PyTorch / torch_npu 2.6。目标是缩短检测到语音端点后，到服务返回文字或 NULL 的时间，同时保住分离波形和识别质量。最终选用七桶 DAE 和有序 FSMN C0 内核，继续使用已有的 Nano / Presence 调度和 B1 ReDim OM。代码通过独立实验入口运行。

| 固定样本 | 原版 p50 | 优化版 p50 | 延迟降低 | 原版 / 优化版均值 |
|---|---:|---:|---:|---:|
| 短 | 4.215 s | 3.988 s | 5.37% | 4.241 / 4.100 s |
| 中 | 6.430 s | 6.204 s | 3.52% | 6.730 / 6.107 s |
| 长 | 10.596 s | 10.105 s | 4.63% | 10.599 / 10.171 s |
| 负 | 4.285 s | 3.725 s | 13.07% | 4.289 / 3.771 s |

每类有 7 对有效完整链路试次。28 对的 enrollment/B PCM 全部一致，正样本原始 Token 一致且 CER=0，负样本全部返回 NULL。固定集是三种长度的受控正样本加一条负样本，结论适用于这组热态对照。完整报告保留均值、范围、逐对差值和超限试次。[组合汇总](../../output/nano_presence_fast/pipeline_combined_summary_v3.json) · [逐次结果](../../output/nano_presence_fast/pipeline_combined_v3/results.json)

## 1. 先固定输入、对照和计时边界

两组独立 Bench 共用同一个素材 manifest，运行前核对素材 SHA256。短、中、长、负样本的分离后 B 长度分别是 1.76、3.50、6.98、2.70 秒。Beam=4、Nano FP16、Presence 五项特征和 0.59 阈值沿用原设置。已有的 Encoder 预排布、QKV/Gate-Up 融合、联合 RoPE 和 Grouped Attention 都属于对照的一部分。[固定测试集](../../benchmarks/component_baseline_v1/manifest.json)

| 测量层 | 做法 | 查什么 |
|---|---|---|
| DAE 独立 Bench | 用固定原始音频和窗口偏移重跑 7 个首窗或尾窗，分开记录加载和 cue | 单窗耗时、样本数、PCM 哈希和逐样本最大误差 |
| Nano + Presence 独立 Bench | 从固定 B 和相同参考信息启动，测独跑、并发、串行、错峰。并发候选和直接并发对照使用同一类 Stream 设置 | 各分支时间、结果就绪时间、全部工作排空、CER、原始 Token 和拒识 |
| 完整 Pipeline | 按真实 20 ms 时钟回放原始 PCM，经过原唤醒、VAD、DAE 和最终结果返回 | 实际 Endpoint→Result、enrollment/B PCM、Token、拒识和候选执行次数 |

热态 A/B 在模型常驻后进行，每类先热身，再交替运行两臂。编译、性能计时和设备 Profiling 分开执行。组件的 `gate_seconds` 记录结果就绪时间，`wall_seconds` 记录全部分支排空，负样本尤其需要区分这两个时间。完整链路以收到服务结果为结束点，后台排空和计数查询放在定时完成后。[DAE 入口](dae_sweep.py) · [组件入口](run.py) · [完整链路入口](pipeline_ab.py)

早期使用 PyTorch NPU Profiling、设备事件和 Host 分阶段记录来挑选候选。Skill 的通用分析脚本因运行环境没有 `pandas` 退出，实际分析依靠已有设备导出和本地汇总。部分采集只有原始记录或 Host API 事件，所以没有把这些试次解释为 NPU 物理重叠证据。明确的切入点来自 Encoder，70 个 FSMN 深度卷积伴随 70 次 TransData，设备记录里这些布局转换合计约 270 ms。后续普通计时与 Profiling 分开。[分析脚本日志](../../output/nano_presence_fast/profiling_skill_analysis.log) · [分析及候选索引](../../output/nano_presence_fast/scoreboard.json)

## 2. DAE：减少 Band LSTM 的无效填充

原实现已能在 Batch 256/384 中自适应选桶。先用强制 384 对照复验原自适应行为和 PCM 一致性，之后始终用原自适应池衡量本轮收益。代码按能容纳实际 batch 和步数的最小合适桶执行。缩小桶主要影响贴近桶边界的尾窗，同桶的首窗接近原速度。

1. 先试 128，确认负样本尾窗有明显余量。再加入 224、288，形成 128/224/256/288/384 五桶池。沿用原权重运行时输入、精度和前后处理，用 ATC 生成静态 OM。
2. 五桶池通过全部 7 窗口的 5 对 PCM 检查。在 Nano 维持原版的完整链路上，每类 7 对，短、中、长、负样本 p50 分别降低 1.89%、−0.27%、1.99%、9.95%。中样本在这轮没有端到端收益。
3. 再加 112、208，形成最终七桶池。按 6 层 × 8 个 batch 检查 LSTM 输出及 hidden/cell，48 组对照的设备结果与参照精确一致。相对五桶池，中样本尾窗约再省 34 ms，负样本尾窗约再省 15 ms。最后重跑原自适应池对七桶池，各窗口 3 对，全部 PCM 与此前三轮的对应哈希一致。
4. 另试过缓存冻结 Linear 的类型转换。已测配置没有稳定收益，继续使用原路径。

| 最终独立对照 | 原自适应 256/384 p50 | 七桶 p50 | 延迟变化 |
|---|---:|---:|---:|
| 短全窗 | 1.554 s | 1.496 s | 降低 3.73% |
| 中尾窗 | 1.540 s | 1.432 s | 降低 7.04% |
| 长尾窗 | 2.219 s | 2.009 s | 降低 9.45% |
| 负尾窗 | 1.091 s | 0.770 s | 降低 29.37% |

独立 DAE 数字是窗口延迟。流式路径中哪些窗口落在 Endpoint 后，要看完整链路。七桶与五桶只做了组件级直接比较，最终组合收益包含 Nano C0，无法进一步拆成两个新桶的独立端到端贡献。[编桶](build_band_buckets.py) · [数值验证](../../output/nano_presence_fast/band112_208_numeric_v1/results.json) · [五桶端到端](../../output/nano_presence_fast/pipeline_summary_v5.json) · [七桶独立对照](../../output/nano_presence_fast/selected_dae_component_v1/summary.json) · [PCM 哈希链](../../output/nano_presence_fast/dae_band112_208_fixed_v1/pcm_chain_validation.json)

## 3. Nano Encoder：从重写卷积到直接输出 C0

FSMN 目标是 Encoder 里 512 通道、11 点、逐通道卷积。原 Conv1d 的输出为 FP16 Format3（NC1HWC0）。先看保持数值的办法能否缩短真实请求，再决定是否写自定义算子。

| 尝试 | 怎么做 | 实测与决定 |
|---|---|---|
| 预先转换 Conv 权重 | 把冻结权重的 FP16 转换提前 | 已测两个长度精确通过，延迟没有稳定收益。[记录](../../output/nano_presence_fast/conv_cast_screen/results.json) |
| 改成 Conv2d | 比较两种摆放方向和预排布权重 | 普通排布没有更快，部分预排布出现严重误差。[记录](../../output/nano_presence_fast/conv_layout_v1/results.json) |
| 向量归约 / BMM | 把 11 点组织成向量归约或批矩阵乘 | 向量版本在固定负样本触发数值门槛，额外语音也有失败。FP16 BMM 在一个算子输入上精确，约 14.75 ms，原 Conv 约 4.04 ms，FP32 BMM 调用失败。[向量](../../output/nano_presence_fast/fsmn_relative_fixed_v1/results.json) · [BMM](../../output/nano_presence_fast/fsmn_bmm_v1/results.json) |
| CPU 卷积 | 做同样的 11 点运算，D2H、H2D 和同步都计入时间 | 固定四类精确，无稳定联合延迟收益。[记录](../../output/nano_presence_fast/fsmn_cpu_joint_v1/results.json) |
| 顺序 `addcmul` | 按原顺序做 FP32 累积，比较 ND 输出与恢复 Format3 | ND 在固定四类和额外 20 条上精确，Nano Solo 更快，但完整链路中、长样本 p50 分别慢 2.19%、4.21%。单独恢复 Format3 也没有稳定联合收益。[链路](../../output/nano_presence_fast/pipeline_sequential_summary_v1.json) · [Format3](../../output/nano_presence_fast/fsmn_sequential_format3_fixed_v1/results.json) |
| 通用静态 FSMN OM | 让权重仍为运行时输入，对照原 Conv、ND 和 Format3 | 一个真实形状上精确，改变权重和输入的单算子验证也通过。验证范围止于算子探针。[记录](../../output/nano_presence_fast/fsmn_om_layout_v1/results.json) |
| Ascend C 有序融合 | 在一个内核内完成 11 点计算，并直接写成原布局 | 通过算子、完整 Encoder、额外语音和完整链路，选用。[记录](../../output/nano_presence_fast/fsmn_c0_probe_v4/results.json) |

最终内核按 16 通道分组，读入半精度输入和使用原 FP16 量化过的权重值。每个 tap 先做 FP32 乘法，再按原顺序逐项相加。结果转换回 FP16 后，使用片上 16×16 转置写出 NC1HWC0。Python 包装在请求内绑定 70 层，准备冻结权重和按帧形状生成的索引，核验 B=1、C=512 和帧长范围 1–448，超出适配条件沿用原卷积。运行过程中照常计算输入激活。构建出的 OPP 和 PyTorch 扩展都放在实验产物目录。[内核](ascendc_fsmn/op_kernel/fsmn_c_zero_exact.cpp) · [包装](fsmn_c0.py) · [构建](build_fsmn_c0.py)

构建调试经历了私有算子打包顺序、扩展可用的 Format3 分配接口，以及动态形状和 tiling key 的修正，最终使用第 7 版产物。算子先过 16 组精确检查，覆盖真实输入、变化的输入和权重、帧长边界、非对称脉冲及重复输出。约 4.02→0.293 ms 来自连续 30 次调用再同步的均摊测量。随后通过固定四类完整 Encoder 的输出、Prompt、Prefill logits、mask、输入 ID 和原始 Token 精确检查，以及独立的额外 20 条原始混合音频回归。[算子结果](../../output/nano_presence_fast/fsmn_c0_probe_v4/results.json) · [额外语音](../../output/nano_presence_fast/pipeline_combined_v3/additional_asr_quality/results.json)

80 条组件计时中，短、中、长 Nano Solo p50 降低约 4.8%、5.1%、5.1%，联合排空降低约 0.8%、3.2%、3.1%。组件负样本的拒识就绪由 1.827 秒变为 2.048 秒。随后固定同一五桶 DAE，只切换原 Nano 和 C0，每类跑 5 对完整链路。四类中位数分别降低 3.86%、1.58%、2.91%、7.44%，短样本均值基本持平，一次约 5.005 秒的有效慢试次照常计入。这解释了为何最后还要把两项优化合起来重新实测。[组件结果](../../output/nano_presence_fast/fsmn_c0_fixed_v1/results.json) · [只换 Nano 的链路](../../output/nano_presence_fast/pipeline_c0_summary_v1.json)

## 4. Presence：逐层隔离 ReDim 的准确性和传输问题

| 尝试 | 怎么做 | 实测与决定 |
|---|---|---|
| 去掉重复前端交接 | 重用同一特征让两路对照，检查输入特征和各条评分 | 前端特征可以一致，但原 B1 OM 在诊断里对同一输入本身出现重复运行偏差，无法通过严格的完整 Presence 等价检查。[记录](../../output/nano_presence_fast/redim_individual_diagnostic/results.json) |
| CPU 或原生 Torch 推理 | 换执行后端，保持原特征和窗口 | CPU 路径在质量和延迟上未达要求。原生 Torch 热态 6 窗口 B1/B2 约 4.377/4.313 秒，原 OM B1 约 2.945 秒。[CPU](../../output/nano_presence_fast/cpu_middle_screen/results.json) · [Torch](../../output/nano_presence_fast/redim_native_warm_v1/results.json) |
| ReDim B2 静态 OM | 从相同模型导出 B2 ONNX，ATC 编译，按 CPU 参考比输出 | ONNX CPU 最大误差约 4.02×10⁻⁷，B2 OM 上板出现明显误差。原编译和关闭 buffer 优化的版本均失败，后者最大误差约 0.342，重复输出也变化。[CPU 参考](../../output/nano_presence_fast/redim_b2_onnx_cpu_check.json) · [原 B2](../../output/nano_presence_fast/redim_b2_owned_async_v1/results.json) · [关闭 buffer 优化](../../output/nano_presence_fast/redim_b2_buffer_off_pure_acl_v1/results.json) |
| 排查 ACL 缓冲和顺序 | 对比 Torch 张量与 ACL 自有缓冲、输出清零/预填、H2D 后同步、独立 Stream、逻辑输入回读 | B2 在上述路径仍失败。纯 ACL 环境也可复现，排除了必须经 Torch 才出现的解释。故障具体发生在哪个设备算子仍未定位。[输出初始化](../../output/nano_presence_fast/redim_output_init_v1/results.json) · [输入顺序](../../output/nano_presence_fast/redim_input_ordering_v1/results.json) · [独立 ACL](../../output/nano_presence_fast/redim_pure_acl_v1/results.json) |
| B1 同 Stream pinned 传输 | 用页锁定内存，将 H2D、模型执行和 D2H 排在同一条 ACL Stream | 两个单算子输入窗口可精确重复，完整 Presence 的短、中样本特征和概率精确一致但没有变快。长样本 ReDim 分数误差 0.003427，高于预定 10⁻⁶ 门槛，筛选在此停止。[记录](../../output/nano_presence_fast/pinned_presence_fixed_v1/results.json) |

保留原 B1 ReDim OM、原五项特征和原判决阈值。NPUGraph capture/replay 在本次环境的兼容性预检被排除，未上板测试；本次静态 ATC/OM 实验有独立设备验证记录。[兼容性记录](../../output/nano_presence_fast/npugraph_compatibility.json)

## 5. Beam Search、CPU 线程和调度

Beam Search 先试了复用小整数传输和 Hugging Face 的 CPU 辅助状态，减少同一轮内的小数据来回复制。验证比较序列、分数、KV、EOS 和原始 Token。已跑的联合对照没有稳定正样本收益，这些候选没有进入最终配置。Host 分阶段记录仍显示中样本生成约 2 秒，首个 Beam 候选之后约 1.79 秒，包含每 Token 前向和同步。[Beam 对照](../../output/nano_presence_fast/beam_handoff_validation/results.json) · [中样本分阶段记录](../../output/nano_presence_fast/fsmn_c0_fixed_v1/nano_host/middle_quality_b2414e5558614fecaccad91fa9d0ba45.json)

CPU 线程开始时被误判为环境变量配置的 2。审计确认 FunASR 加载会把 PyTorch 改为 4，已经初始化的工作线程也不会跟着主线程自动改。修正后在加载之后设置，在 Nano 和 Presence 各工作线程内复核，按原设置→2→1→3→原设置跑四类共 180 条。所有质量检查通过，但没有稳定整体收益。两轮原设置的负样本就绪从约 1.97 到 2.24 秒，说明跨进程时间漂移足以影响比较。[线程审计](../../output/nano_presence_fast/cpu_thread_audit.json) · [线程试验](../../output/nano_presence_fast/c0_cpu_threads_v2/summary.json)

延时实验在原 CPU 前端结束后对 Nano Encoder 分别加 0、25、50、100、200 ms，等待计入总耗时。中样本以 0 ms 最快，负样本就绪对延后有时有利，但没有一种延后同时改善两类。再从所选配置运行四类 × 九模式 × 三次，共 108 条。三类正样本的直接并发 p50 为 2.458/4.331/8.073 秒，在本轮候选中最低。Presence-first 将负样本就绪由 1.978 降至 1.497 秒，代价是三类正样本均更慢。维持当前调度，避免根据测试集已知标签选择路径。[延时筛选](../../output/nano_presence_fast/c0_delay_middle_negative_v1/summary.json) · [九模式对照](../../output/nano_presence_fast/selected_schedule_matrix_v1/scheduling_comparison.json)

## 6. 完整链路如何确认实际执行了优化

组合测量时，两臂共用同一常驻 DAE 桶池。基线只允许选原 256/384 桶并走原 Nano，优化臂开放七桶并走 C0。回放使用原唤醒/VAD 和完整帧序列，短样本走服务原有全窗回退，中、长、负样本检查实际使用流式 DAE。每类先分别热身，之后 7 对按执行顺序交替运行，收到文字或 NULL 即停止计时。

前两次组合尝试没有纳入正式计时。第一次服务的诊断模块重载覆盖了补丁，热身阶段没有拿到可信的内核计数。第二次修复漏掉了服务对模块搜索路径的修改，测量前停止。最终把实验诊断入口接到真实服务入口，启动前先跑 CPU 回归，检查三次实际 reload 后原版/候选切换与计数都能读取。正式记录中，基线请求的新内核次数为 0，优化请求为 70，回退为 0，负样本也有后台分支计数。[首次失败](../../output/nano_presence_fast/pipeline_combined_v1/results.json) · [第二次停止](../../output/nano_presence_fast/pipeline_combined_v2/results.json) · [入口回归](check_diagnostic_dispatch.py) · [实际运行记录](../../output/nano_presence_fast/pipeline_combined_v3/results.json)

时序规则在运行前固定。采集误差超过 100 ms 或积压超过 10 帧的试次保留并重测。最终有 8 条超限，分布为中样本基线 1、长样本优化 4、负样本基线 2、负样本优化 1。即使把这些尝试也纳入辅助中位数观察，四类方向仍一致，例如长样本约 10.596→10.139 秒。正式表格使用满足时序门槛的成对数据。增量模型常驻、编译、冷启动及更大样本集上的尾延迟未由本次热态测试覆盖。[汇总与超限明细](../../output/nano_presence_fast/pipeline_combined_summary_v3.json) · [交付核查](../../output/nano_presence_fast/completion_audit.json)

## 7. 复现和下一轮的切入点

在 `asr_system` 下运行，给每次测试选择新的输出目录。可先加 `--dry-run` 查看命令和选中的 manifest。

```bash
bash experiments/nano_presence_fast/best.sh dae \
  --output output/nano_presence_fast/repro_dae --repeats 5

bash experiments/nano_presence_fast/best.sh nano \
  --output output/nano_presence_fast/repro_nano --repeats 5

bash experiments/nano_presence_fast/best.sh pipeline \
  --output output/nano_presence_fast/repro_pipeline --repeats 7
```

有两条结论适合指导下一轮。DAE 的稳定收益主要出现在能换入更小桶的尾窗，继续扫相近桶的潜在收益有限。Nano 的每 Token 前向和 Beam Search 同步仍在主要路径上，值得用独立设备时间线与 Host 记录进一步分清前向计算、CPU 等待和拷贝，再用当前七桶+C0 做新对照。已有阶段数据足以排优先级，尚不足以承诺 Decode 还能缩短多少。

[运行说明](README.md) · [所选配置](../../output/nano_presence_fast/selected_config.json) · [全部候选索引](../../output/nano_presence_fast/scoreboard.json)
