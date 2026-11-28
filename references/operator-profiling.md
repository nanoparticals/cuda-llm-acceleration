# 从设备耗时定位算子

华为昇腾 CANN 7.0.0《算子计算性能分析与优化》先从整网统计选出耗时最高的算子，再回到具体形状和设备流水分析原因。这个顺序同样适合 CUDA 模型。下面分别给出原文的昇腾数据入口和 PyTorch/CUDA 的采集与归属方法。[华为章节原文](https://www.hiascend.com/doc_center/source/zh/canncommercial/700/foundmodeldev/foundmodeltrain/PT_LMTMOG_000094.html)

## 阅读昇腾结果

| 要回答的问题 | 数据和读法 |
|---|---|
| 哪类算子占用设备时间最多？ | 在对应设备的 `PROF_*/device_*/summary/` 中，读 `op_statistic_*.csv`，按 Total Time 降序，同时看调用数。再到 `op_summary_*.csv` 查输入 shape、dtype、单次设备耗时与流水占比。按 Core Type 单列 HCCL 通信。原文用 MatMul 和 BatchMatMul 示范 Cube 汇总，实际分类以该模型和芯片的执行记录为准。[分析算子耗时](https://www.hiascend.com/doc_center/source/zh/canncommercial/700/foundmodeldev/foundmodeltrain/PT_LMTMOG_000096.html) |
| 哪些时间花在布局变换或特殊执行单元上？ | 在非连续视图的下游找实际发生的连续化，回看生产者和消费者要求的 stride。按 Core Type 筛选 AI CPU，与 AI Core 分组计时；AI CPU 指昇腾设备上的执行单元。[非连续转连续](https://www.hiascend.com/doc_center/source/zh/canncommercial/700/foundmodeldev/foundmodeltrain/PT_LMTMOG_000101.html) · [AI CPU 算子识别](https://www.hiascend.com/doc_center/source/zh/canncommercial/700/foundmodeldev/foundmodeltrain/PT_LMTMOG_000102.html) |
| 两个平台上的调用次数或耗时为何不同？ | 以同一层、同一输入与精度对齐两个 trace。将融合 kernel 与对端实现相同计算的整组算子匹配，检查 mask、缩放、cast 和反向路径。原文给出 masked softmax、优化器多张量操作等实例。[识别融合算子](https://www.hiascend.com/doc_center/source/zh/canncommercial/700/foundmodeldev/foundmodeltrain/PT_LMTMOG_000098.html) · [跨平台耗时比对](https://www.hiascend.com/doc_center/source/zh/canncommercial/700/foundmodeldev/foundmodeltrain/PT_LMTMOG_000099.html) |
| 同一类 MatMul 的热点 shape 有何特征？ | 按 M、N、K、dtype 和布局拆分，结合该设备的搬运与计算流水指标判断。原文的 MTE2、MAC 比例、AOE 和对齐条件对应指定昇腾硬件与工具版本。[MatMul 分析实例](https://www.hiascend.com/doc_center/source/zh/canncommercial/700/foundmodeldev/foundmodeltrain/PT_LMTMOG_000103.html) · [亲和算子特征](https://www.hiascend.com/doc_center/source/zh/canncommercial/700/foundmodeldev/foundmodeltrain/PT_LMTMOG_000113.html) |

## 在 PyTorch / CUDA 上采集

沿项目的正常入口调用模型。推理用 `model.eval()` 和 `torch.inference_mode()`。保持权重、输入、dtype、布局和后端设置，按用户指定的次数与缓存状态采集。冷启动和缓存命中各自成组。单次首次前向从指定初始状态直接采集。训练任务按实际问题圈定前向、反向或完整 step。

用 `torch.profiler.profile` 同时开启 `ProfilerActivity.CPU`、`ProfilerActivity.CUDA` 和 `record_shapes=True`。用 `record_function` 圈出目标调用。把加载、输入准备和同步放在对应的计时边界外。多步采样可用 `schedule` 与 `prof.step()` 划分预热和正式窗口，保存活动窗口的 Chrome trace。权重形状、卷积步长等可以从 trace 参数或模型模块补齐。[PyTorch Profiler API](https://docs.pytorch.org/docs/stable/profiler.html)

1. **关联事件。** 从测量范围内的 CPU 算子出发，使用 trace 的关联 ID 或启动关联找到对应的 kernel、memcpy 和 memset。异步设备事件可在 CPU 标记结束后完成。CPU 区间用于定位调用，设备耗时取自设备事件的 duration。
2. **归属一次。** 对同一次卷积，将后端卷积 kernel 归到公开卷积调用。独立派发的拷贝和加法按选定口径单列。融合 kernel 归到融合调用。嵌套的同名 overload 按逻辑调用计数。视图只改元数据时记录调用数和独立设备耗时 0；布局转换实际触发的设备工作归到对应执行项。
3. **从汇总追到具体输入。** 明细按算子、各输入与权重的 shape/dtype、关键参数分组。卷积保留 stride、padding、dilation、groups，转置卷积增加 output_padding。矩阵乘保留 M/N/K、转置和布局。汇总保留调用数、设备事件数、累计设备耗时及占比，并按累计值降序排列。单次均值取组内累计值除以逻辑调用次数。
4. **核对总量。** 在相同的采集窗口、设备和 rank 内核对原始活动、明细和汇总的事件数与耗时。追踪未匹配事件后再标注归属。多 stream 的事件可重叠，设备工作量取各事件时长之和，端到端延迟取约定边界间的实测历时，两项分列。

用户要求进一步解释瓶颈时，才对占比高的具体 shape 采硬件指标。在 NVIDIA GPU 上可用 Nsight Compute 的 ComputeWorkloadAnalysis 和 MemoryWorkloadAnalysis 对照计算管线、访问量与带宽，并用时间线判断其对应用关键路径的影响。[NVIDIA Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
