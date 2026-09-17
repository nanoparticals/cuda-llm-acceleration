# 多 GPU、训练与基础设施

## 拓扑与关键路径

收集 rank 到 GPU、CPU socket/NUMA、NIC 的映射，节点内 NVLink/PCIe 与跨节点网络；区分物理 GPU、MIG、容器可见设备与 world size。使用环境支持的 `nvidia-smi topo -m`、`numactl --hardware` 等只读检查。

将迭代分成数据读取/tokenization、H2D、forward、backward、同步、optimizer、checkpoint。测最长 rank 和 critical path，不用平均掩盖 straggler。跨节点绝对时间戳需要时钟对齐。

## 通信诊断

| 观察 | 区分实验与方向 |
|---|---|
| NCCL 慢/hang/超时 | 先核查 rank/device、collective 顺序/shape 与错误，再查链路；正确性问题不当成带宽调优 |
| 小消息开销突出 | 测实际 message-size/collective；bucket/合并降低启动开销但推迟发送、影响 overlap |
| 大消息带宽差 | 单节点/跨节点、P2P/collective 对照；查 GPU-NIC locality、链路降级、RDMA 路径与资源竞争 |
| 通信与计算无重叠 | 按 rank 查依赖、stream、events 和 launch；非阻塞 API 本身不证明 overlap |
| MoE all-to-all 尾部高 | 看 expert token 分布与 dispatch/combine；评估 regroup、EP/拓扑，不静默丢 token/改路由 |
| rank 迭代差异大 | 检查长度/packing、CPU、I/O、硬件状态；调 NCCL 不解决计算不均 |

在已分配资源运行匹配 datatype、rank 数、消息大小的 nccl-tests；理解 algbw/busbw 定义，busbw 不是简单的网卡单链路速率。系统路径健康后再试 NCCL knobs，按版本核对并记录作用域、撤掉无效设置，不堆积全局环境变量。

## 训练、内存与数据管线

- 固定有效 global batch、tokens、sequence 分布、packing、precision、gradient accumulation、optimizer/scheduler 语义后比较 step time/tokens/s。改变这些可能改变收敛，不能伪装成纯性能对照。
- DDP bucket、累积与同步频率一起分析。no_sync 类优化须保证应同步的梯度仍同步；不悄悄改变有效 batch/loss scaling。
- FSDP/ZeRO 分片节约内存但增加 gather/reduce；看 materialization、prefetch 和峰值工作集，选择框架实际支持的策略。
- Activation checkpointing 用重计算换内存；检查 RNG/dropout/autograd 语义。空闲内存只有转成容量或有效工作量才有价值。
- 混合精度核查 loss scaling、overflow、master weights、optimizer states、归约 dtype。MFU 说明 FLOPs 模型、有效 tokens、GPU 数、dtype 峰值及是否计重计算，不与 HFU 混淆。
- CPU/I/O 查缓存、prefetch、格式、小文件、tokenization、worker 和过量线程；增加 worker 可能加剧争用。
- H2D overlap 需 pinned buffer、异步路径、正确 stream 依赖和生命周期；仅设置 non_blocking 不算验证。
- NUMA 考虑 first-touch/local allocation、affinity、线程数及 BLAS/OpenMP/tokenizer 线程池 oversubscription；调整后测整体关键路径。

## 扩展性与验收

强扩展固定总工作量：`S=T1/Tp; efficiency=S/p`。若最小可运行基线为 k 卡，用 `Tk/Tp` 和资源倍数 `p/k`，不能伪造单卡结果。弱扩展固定每设备工作量，单列总工作量增长。同时报告 GPU-seconds/step 或成本/token，防止吞吐上涨掩盖效率下降。

checkpoint/load 单列字节、存储吞吐、与计算竞争、持久化一致性及恢复可用性；异步返回不等于持久化完成。

最终在真实迭代/服务下覆盖正常与不均衡输入，交付 rank/topology/config、trace、计算通信证据及复现命令。通信 microbenchmark 和理论模型仅解释原因，不替代端到端结果。

原理见[本地书籍](local-library.md)的 ccNUMA、高效 MPI、混合并行和量化性能章节，实现见[官方 NCCL/PyTorch 资料](official-sources.md)。
