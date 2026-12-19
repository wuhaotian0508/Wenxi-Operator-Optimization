# Presence 三路调度对照

本轮在 v1 的独立固定 A / Raw / B 音频上测试完整 Presence。使用现有模型函数、NPU 适配和 ReDimNet OM，A 的注册特征预先算好并同步。Bench 没有 DAE、Nano 和 Target 前缀缓存，因此测到的是完整三路计算的调度收益。

输入准备先读音频和生成窗口。Persona 处理 Raw 和 B，复用 A 的帧特征；CAM++ 对 B 的 1、1.5、2 秒窗口提取向量，和 A 参考向量比对后平均；ReDimNet 对 B 的 2 秒窗口提向量，和 A 比对后平均。三路无相互数据依赖，五项分数汇合后做校准线性层和 Sigmoid。

```mermaid
flowchart LR
 A[A 参考特征] --> P[Persona]
 A --> C[CAM++]
 A --> R[ReDimNet]
 B[Raw / B] --> P
 B --> C
 B --> R
 P --> F[五分数融合]
 C --> F
 R --> F
 F --> D[0.59 阈值判定]
```

Persona 内部按帧提特征、投影、相似度归约、池化、分类。CAM++ 内部按窗长顺序做 CPU 频谱、NPU 编码和相似度平均。ReDimNet 内部做 CPU 频谱，再逐窗调用 B=1 ACL OM。各分支内部沿用原计算顺序。

对照模式为 serial、threads、npu_streams。serial 在主线程顺序执行三路；threads 用三个常驻线程重叠 CPU 准备和 NPU 调用；npu_streams 每路使用独立的 torch.npu.Stream。每次计时前完成同步，保证注册特征和模型权重就绪，独立流在结果交接前显式同步。每线程显式传入同一份注册引用，采用 inference_mode 和同设备。返回标量前原函数已有取数同步。

ReDimNet OM 使用自有 ACL 流和桥接同步，所以单给 PyTorch 换流不保证其与其他模型实际重叠。线程模式的名称不代表神经网络迁到 CPU，三路模型都在 NPU 上。

每条样本每种模式热身一次，之后按正序和反序各测一次。记录五个特征、融合概率、接受结果、各分支 Host 时间和完整 Presence 时间。特征差异超过预设 0.001 时完整记录并标注，拒识判定也单独核对。未启用控核、图模式或修改正式服务默认路径。

入口为 scripts/run_presence_parallel_probe.sh，原始结果在 output/presence_parallel_probe_*/results.json。最终数字在完成记录的 REPORT.md 中。

本次完成记录为 `output/presence_parallel_probe_20261119_094157/REPORT.md`。独立流收益 0.05–0.14 秒，判定一致，特征有漂移。正式调度尚未接入，完整 Pipeline 验收待后续开展。
