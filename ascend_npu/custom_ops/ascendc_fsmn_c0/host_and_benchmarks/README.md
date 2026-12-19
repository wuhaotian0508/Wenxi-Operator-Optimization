# 固定组件性能实验

[详细优化复盘](OPTIMIZATION_REPORT.md)记录每类尝试的做法、实测结果、取舍与复现路径。

新增优化代码集中在本目录，原 `experiments/dae`、`experiments/nano_presence` 和生产推理实现继续作为对照。
两个 Bench 统一使用 `benchmarks/component_baseline_v1/manifest.json`；每次校验素材 SHA。
同一进程加载一次模型，多个样本/候选复用常驻模型；加载和 enrollment/cue 与热态延迟分开记录。

当前所选组合是细桶 DAE（112/128/208/224/256/288/384）加私有 FSMN C0 内核。相对原自适应 256/384 DAE 与原 Nano，真实完整 Pipeline 各 7 对的 Endpoint→Result 中位数：

| 样本 | 原版（秒） | 所选组合（秒） | 延迟降低 |
|---|---:|---:|---:|
| 短 | 4.215 | 3.988 | 5.37% |
| 中 | 6.430 | 6.204 | 3.52% |
| 长 | 10.596 | 10.105 | 4.63% |
| 负 | 4.285 | 3.725 | 13.07% |

28 对 enrollment/B PCM 完全一致；正样本原始 Token 一致、固定集 CER=0，负样本全部 NULL。另有 20 条原始混合音频通过 Encoder/prompt/logits/Token 精确检查。28 对完整 Pipeline 中，每次优化分支实际调用新内核 70 次，无回退。四类均值也下降，慢试次没有删去。另 8 条传输积压超限试次原样保留并按预定规则排除、重测，明细见 `output/nano_presence_fast/pipeline_combined_summary_v3.json`。这是固定小样本集的热态实验，不代表总体尾延迟；两个模型共用常驻桶池，加载、编译和额外常驻成本不计入热态时间。

复现当前所选配置，以下输出目录需尚不存在：

```bash
bash experiments/nano_presence_fast/best.sh dae \
  --output output/nano_presence_fast/dae_best_repro --repeats 5
bash experiments/nano_presence_fast/best.sh nano \
  --output output/nano_presence_fast/nano_best_repro --repeats 5
bash experiments/nano_presence_fast/best.sh pipeline \
  --output output/nano_presence_fast/pipeline_best_repro --repeats 7
```

`best.sh` 读取 `output/nano_presence_fast/selected_config.json`；`--dry-run` 只展示命令。两个独立 Bench 和完整 Pipeline 仍分别记录结果。CPU 线程保留原设置，Beam=4、FP16、Presence 五项特征和 0.59 阈值不变。`select_combined.py` 从完成的设备证据重新检查全部质量与时间门槛，并生成所选 manifest；所有 manifest 仍限独立实验，未接入原生产入口。

最终两个入口已实际执行：`selected_dae_component_v1` 对原自适应 256/384 池完成全部 7 窗口、各 3 对 PCM 精确检查，且跨进程波形哈希与此前三轮链式验证一致；`selected_schedule_matrix_v1` 完成四类、九种方式、各 3 次。DAE 中/长/负尾窗中位秒分别为 1.540→1.432、2.219→2.009、1.091→0.770；相同桶的首窗基本持平，不作为加速收益。最终证据索引与 30 项核查结果见 `output/nano_presence_fast/completion_audit.json`。

DAE 固定 7 个首窗/尾窗，原 Band384 是波形参照，已有 Band256 是当前性能参照：

```bash
bash experiments/nano_presence_fast/dae_run.sh \
  --output output/nano_presence_fast/dae_new_run --cache-ab --repeats 3
```

Nano/Presence 可同时测 Solo 和联合调度；所有优化开关默认关闭：

```bash
bash experiments/nano_presence_fast/run.sh \
  --output output/nano_presence_fast/nano_new_run --repeats 5 \
  --schedules baseline_nano_solo nano_solo presence_solo baseline_joint concurrent presence_first
```

`--encoder-conv-half` 是只准备原 Encoder FSMN 卷积权重 FP16 转换的候选；先检查 prompt、prefill logits、输入和 raw tokens 完全一致，再计时。
`--encoder-fsmn-cpu` 是 CPU 执行原 11 点深度卷积的实验，输入保持原 FP16 量化；每层 D2H/H2D 和同步全部进入计时，要求 Encoder、prompt、logits 和 raw tokens 完全一致。四类固定集精度通过，但无整体延迟收益，保持关闭。
`--encoder-fsmn-sequential` 保留原 11 点顺序，使用 FP32 `addcmul` 累积并恢复原 FP16 输出。四类固定样本 Encoder/prompt/logits/raw tokens 全部完全一致；5 轮 Nano Solo 的正样本中位耗时降低 2.67%/3.34%/4.25%。额外 20 条原始音频的中间量和 Token 也完全一致，但完整 Pipeline 3 对测试中、中/长样本中位延迟变慢 2.19%/4.21%，因此保持关闭。结果见 `output/nano_presence_fast/fsmn_sequential_fixed_v1/summary.json` 和 `pipeline_sequential_summary_v1.json`。
`--encoder-fsmn-sequential-format3` 恢复原 Conv1d 的 Format3 输出，四类完整 Encoder 精度均通过，但联合延迟仍未稳定改善，保持关闭。
`--encoder-conv-layout` 是卷积方向/排布诊断；首个真实输入上普通方向调整没有更快，预排布权重有严重误差，均未选用。
`--beam-candidate` 复用原小整数传输候选，`--beam-handoff` 复用 HF 小规模 CPU bookkeeping；后者在已完成联合测试中没有稳定正样本收益，保持关闭。
`--linear-mm --screen-operators` 可单独筛选已有 Linear/mm 候选。
`--direct-frontend`、`--redim cpu`、`--redim torch_batch` 是诊断路径，未选为胜出方案；CPU ReDim 已因误差和耗时淘汰。

`results.json` 包含逐次耗时、CER、拒识判断、raw tokens、环境和源码 SHA；`source/` 保存运行时源码。
`wall_seconds` 是分支完全排空，`gate_seconds` 是判断/文本就绪的时间；负样本二者不能混用。
`--profile-schedule concurrent` 单独采集设备诊断，其耗时不进入正常 rows。

新 Band 桶保持原权重运行时输入与原精度参数，编译不代表验证通过：

```bash
source /usr/local/Ascend/cann/set_env.sh
../.venv/bin/python experiments/nano_presence_fast/build_band_buckets.py \
  --output output/nano_presence_fast/new_buckets --batches 128 224 288
../.venv/bin/python experiments/nano_presence_fast/validate_band_buckets.py \
  --candidate output/nano_presence_fast/new_buckets/manifest.UNVALIDATED.json \
  --output output/nano_presence_fast/new_buckets_numeric
```

然后向 `dae_run.sh --manifest` 传数值通过的新 manifest，重复固定集 PCM 与延迟配对。
复现新细桶与当前已有自适应 256/384 池的对照：

```bash
bash experiments/nano_presence_fast/dae_run.sh \
  --manifest output/nano_presence_fast/band_fine_numeric/manifest.numeric_validated.json \
  --compare-base-pool output/parallel_v2/band256_validation_final/manifest.band256.validated.e8b0268145be4cc0a15ba196a4ee6882.json \
  --output output/nano_presence_fast/dae_fine_new_run --repeats 5
```

新增桶池中 DaeLab 的 `band256` 臂名表示原自适应选桶策略，实际桶列表保存在每条 selection；不要把该标签误解为始终运行 Batch256。
数值通过的 manifest 仍标记 `study_only=true`、`deployment_eligible=false`，完整 DAE 与 Pipeline 验证前不发布。

当前结果索引：`output/nano_presence_fast/scoreboard.json`。
项目性能规范：`.agents/skills/edge-ai-inference-performance/SKILL.md`。

完整 Pipeline 使用真实 20ms PCM 时钟、原唤醒/VAD 和相同四类原始音频，不发送 stop/flush。同一常驻模型切换现有 256/384 自适应策略与新 128/224/256/288/384 策略；Nano 保持原版。

```bash
source /usr/local/Ascend/cann/set_env.sh
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  ../.venv/bin/python experiments/nano_presence_fast/pipeline_ab.py \
  --manifest output/nano_presence_fast/band_fine_numeric/manifest.numeric_validated.json \
  --output output/nano_presence_fast/pipeline_new_run --repeats 7
python3 experiments/nano_presence_fast/pipeline_summary.py \
  --runs output/nano_presence_fast/pipeline_new_run \
  --output output/nano_presence_fast/pipeline_new_summary.json
```

每类先分别热身，两臂交替执行。时钟误差 >100ms 或积压 >10 帧的试次原样保存到 `invalid_rows`，排除并重试，最多 3 次；不降低时序标准。短样本使用原服务正常的 full fallback，其余确认走 streaming。完整 A/B 比较 enrollment 与 B 的 PCM 哈希，以及正样本原始 Token。
首轮各 3 对的历史结果见 `output/nano_presence_fast/pipeline_summary_v1.json`，以以下 7 对结果为准。不要把单窗口负样本尾窗 30.8% 的收益当成完整 Pipeline 的收益。

扩大至每类 7 对后的完整结果见 `output/nano_presence_fast/pipeline_summary_v5.json`。Endpoint→Result 中位数（秒）：

| 样本 | 现有自适应 256/384 | 新细桶 | 延迟降低 |
|---|---:|---:|---:|
| 短 | 4.311 | 4.230 | 1.89% |
| 中 | 6.584 | 6.602 | -0.27%，无可复现收益 |
| 长 | 10.898 | 10.682 | 1.99% |
| 负 | 4.411 | 3.972 | 9.95% |

28 对 enrollment/B 的 PCM 完全一致，正样本 raw tokens 一致且 CER=0，负样本全部 NULL。无效时钟试次保留并排除；所有热身排除。这里是小型固定集热态验证，不能据此推断总体尾延迟。该次 Pipeline 的 Nano 仍为原版。

顺序乘加的后续 Pipeline 使用 `--nano-candidate sequential --dae-policy fine --quality-manifest output/nano_presence_fast/additional_raw_quality_inputs/manifest.json`，先检查 20 条额外原始混合音频的精确中间量与 Token，再开始计时。两臂均使用相同细桶 DAE；正样本结果中的 `benchmark_nano_quality.experimental_encoder` 必须证明实际执行了所选分支，防止只切换标签而未应用候选。

已补测原生 ReDim 的冷/热态：同 6 窗口，OM B1 中位 2.945 秒、原生 Torch B1 4.377 秒、B2 4.313 秒；原生路径未胜出，保持 OM。独立静态 B2 OM 已编译，但设备数值验证失败；ONNX 的 CPU ORT 验证通过，Torch Tensor IO 与 ACL 自有缓冲区异步执行均不能消除设备误差，因此 B2 OM 隔离停用。证据见 `redim_b2_onnx_cpu_check.json`、`redim_b2_owned_async_v1/results.json`。NPUGraph 捕获路径由 [CANN8.5 产品支持表](https://www.hiascend.com/doc_center/source/zh/canncommercial/850/API/appdevgapi/aclcppdevg_03_1782.html) 排除：Atlas200I/500A2 不支持该捕获接口；这不影响已支持的 ATC/OM 路径。

进一步的 Band112/208 在 `dae_band112_208_fixed_v1` 完成全部 7 个窗口、各 5 对波形精确检查，相对上述五桶池，中样本尾窗再省约 34ms，负样本尾窗约 15ms。随后已与 C0 组合通过 `pipeline_combined_v3` 的 28 对完整 Pipeline 验证，结果见本文开头；该组合结果不能单独归因于这两个新桶。

`ascendc_fsmn/` 和 `build_fsmn_c0.py` 是隔离的有序 FSMN 融合算子，保留原半精度输入及权重、全部 11 点与 FP32 累积顺序，直接输出 Format3。仅生成私有 OPP 包，不安装到系统。`probe_fsmn_c0.py` 必须先通过真实卷积、改变输入/权重、长度边界和非对称脉冲的精确检查，之后才可计时或接入完整 Encoder。

该融合实现已完成 16 组单算子精度检查，以及四类固定样本的完整 Encoder/prompt/logits/raw tokens 精确检查，每次确认执行全部 70 层。`fsmn_c0_fixed_v1/summary.json` 记录 80 条交替计时：Nano Solo 短/中/长约快 4.8%/5.1%/5.1%，联合路径约快 0.8%/3.2%/3.1%；组件负样本拒识就绪由 1.827s 变为 2.048s。额外 20 条原始混合音频也通过全部中间量及 raw tokens 精确检查。

随后 `pipeline_c0_summary_v1.json` 完成每类 5 对真实链路测试，两臂 DAE 都固定为同一五桶池，只切换原 Nano 与 C0。所有 enrollment/B PCM、正样本 raw tokens 和拒识结果一致，正样本 CER=0：

| 样本 | 原 Nano 中位秒 | C0 中位秒 | 中位延迟降低 | 原/C0 平均秒 |
|---|---:|---:|---:|---:|
| 短 | 4.233 | 4.070 | 3.86% | 4.236 / 4.248 |
| 中 | 6.269 | 6.170 | 1.58% | 6.305 / 6.159 |
| 长 | 10.451 | 10.147 | 2.91% | 10.472 / 10.157 |
| 负 | 4.014 | 3.715 | 7.44% | 3.989 / 3.741 |

短样本一次约 5.005s 的有效慢试次保留，平均耗时基本持平；另外的时序不合格试次按原标准保留并排除。负样本返回 NULL 会按原 Result Gate 隐去 Nano 调试信息；运行时间线确认推测式 Encoder 实际执行，随后取消 Decoder。后续组合实验通过分支完成后的直接计数覆盖取消路径。此处历史结果不能与 DAE 单独收益相加或相乘；后续已完成本文开头的直接组合对照。当前所选 C0 manifest 为 `fsmn_c0_build_v7/manifest.combined_pipeline_validated.json`，生产入口不变。
单算子初筛的约 4.02ms→0.293ms 是连续 30 次调用后同步的均摊耗时，不代表整条请求的加速比；新增探针也单独记录逐次完成同步的延迟。

```bash
source /usr/local/Ascend/cann/set_env.sh
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ../.venv/bin/python experiments/nano_presence_fast/build_fsmn_c0.py \
  --output output/nano_presence_fast/fsmn_c0_new_build --workers 3
bash experiments/nano_presence_fast/run.sh \
  --encoder-fsmn-c0-manifest output/nano_presence_fast/fsmn_c0_build_v7/manifest.operator_validated.json \
  --output output/nano_presence_fast/fsmn_c0_new_component_run --repeats 5 \
  --schedules baseline_nano_solo nano_solo baseline_concurrent concurrent
```

线程审计发现 FunASR 加载模型会把 PyTorch 线程改为 4，不能把先前设置的 `OMP_NUM_THREADS=2` 当成实际线程数。初始化后的工作线程也不会随主线程 `set_num_threads` 自动切换；`cpu_thread_audit.json` 保存实测依据。历史同进程 A/B 的相对比较仍保留，但当时只记录了加载前线程数。

`thread_sweep.py --output <新目录>` 默认依次运行原设置→2→1→3→原设置，`--threads` 中 0 表示完全保留原模型的设置；重复对照用于观察时间漂移。`--encoder-fsmn-c0-manifest <manifest>` 在已验证 C0 上筛选，原 Nano 继续作为精度参照。正数设置会在加载后应用，并核验 Nano/Presence 实际工作线程的前后数值；四类数据、raw tokens 和拒识结果必须保持一致。`run.sh --cpu-threads 1` 可单独复现一个配置。线程筛选仍需完整 Pipeline 复验，不能直接作为已确认收益。

错峰筛选使用 `--nano-delay-sweep-ms 0 25 50 100 200 --nano-delay-stage encoder`，在原 CPU 前端完成后等待，再进入 Encoder；每个等待都计入 wall/gate 延迟。`completion.nano_delay` 记录实际等待及执行次数，模型参数和输入保持原样。生成的 `concurrent_delay_*` 模式也可传给 `--profile-schedule`，诊断耗时单独记录。

从当前所选 manifest 和 `best.sh` 实际运行的最终调度矩阵见 `selected_schedule_matrix_v1/results.json`：固定四类 × 9 种方式 × 3 轮，共 108 条，全部精度检查通过。以同一 C0 的 `concurrent` 为调度对照（不是把原 Nano 的收益算作调度收益）：

| 样本 | 直接并发 | Presence-first | Encoder 后启动 Presence | Prefill 后启动 Presence |
|---|---:|---:|---:|---:|
| 短，总排空秒 | 2.458 | 2.519 | 2.493 | 2.460 |
| 中，总排空秒 | 4.331 | 4.402 | 4.331 | 4.333 |
| 长，总排空秒 | 8.073 | 8.425 | 8.199 | 8.229 |
| 负，NULL 就绪秒 | 1.978 | 1.497 | 2.539 | 2.630 |

Presence-first 改善负样本但拖慢三类正样本，没有统一优于直接并发的替代策略，因此完整 Pipeline 维持原调度。组件 `gate_seconds` 是结果就绪时间，脚本可能继续等待后台排空；实际对外返回时间以开头的真实 Pipeline 测量为准。配对控制、CPU 工作线程数、Token、CER/拒识和调度对照详见原始结果与 `scheduling_comparison.json`。

```bash
bash experiments/nano_presence_fast/best.sh nano \
  --output output/nano_presence_fast/schedule_matrix_repro --repeats 3 \
  --schedules baseline_nano_solo nano_solo presence_solo baseline_concurrent concurrent \
              presence_first nano_first after_encoder after_prefill
```

统一入口读取 `output/nano_presence_fast/selected_config.json`，可用 `--dry-run` 预览；当前选择是七桶 DAE 与 C0，已完成 28 对组合链路验收：

```bash
bash experiments/nano_presence_fast/best.sh dae --output output/nano_presence_fast/best_dae_new --repeats 5
bash experiments/nano_presence_fast/best.sh nano --output output/nano_presence_fast/best_nano_new --repeats 5
bash experiments/nano_presence_fast/best.sh pipeline --output output/nano_presence_fast/best_pipeline_new --repeats 7
```

`--redim-pinned-io` 保留原 B1 OM 和全部前后处理，改为同一 ACL Stream 上的 pinned H2D→模型→D2H。单算子两个窗口的纯 ACL 与 Torch Context 重复检查通过，完整 Presence 的短、中样本五项特征和概率也完全一致；但长样本 ReDim 特征偏差 0.003427，超过预定 1e-6 门槛。已完成的短、中各 5 轮单独/并发计时也无收益，因此失败退出并保持关闭，不能把前两类通过当作完整集通过。原始结果见 `pinned_presence_fixed_v1/results.json`，未运行负样本计时。

ReDim B2 进一步仅改 `--buffer_optimize=off_optimize`，保持原 ONNX、权重、FP32 保留规则、精度模式和 Shape；`redim_b2_buffer_off_v1` 已实际编译成功。但无 Torch 的独立 ACL Context 中，普通复制和同 Stream pinned 复制均未通过 CPU 参考检查：B2 最大误差约 0.342，重复结果也不一致；同场 B1 pinned 对照通过。候选以 `candidate_manifest.device_rejected.json` 记录失败，未进入性能计时或完整 Presence，继续禁用。证据见 `redim_b2_buffer_off_pure_acl_v1/results.json`，不得把编译成功当作验证通过。

Beam helper 的 CPU 语义检查（序列、scores、KV、EOS、恢复与版本拒绝）：

```bash
cd experiments/nano_presence_fast
TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  ../../../.venv/bin/python -m unittest -v test_beam_handoff.py
```
