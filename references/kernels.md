# 算子、编译与 CUDA/Triton

## 根据证据选路线

确认 profiler 热点对应实际 dispatch、输入布局、autocast、图模式和 kernel。相同 API 可因 shape/dtype/mask 进入不同后端。

| 证据 | 候选实验 | 风险/反证 |
|---|---|---|
| 很多短 op、中间写回/launch 多 | compile/fusion、融合逐元素/归约、适用时图重放 | 寄存器/溢出、图 break、重编译、额外 graph memory |
| GEMM 路径/布局不佳 | 库算法、批量合并、padding、epilogue fusion | 转换/padding 成本、小矩阵、精度约束 |
| HBM 已接近可持续带宽 | 降读写、数据复用、融合，必要时精度压缩 | occupancy 调参不能突破流量下界；压缩需质量验收 |
| 非合并访问、利用率低 | mapping、layout/tiling、向量化 | 转换成本、alignment、tail 越界 |
| 原子争用/归约/skew | 分层/分片/warp 聚合、分阶段合并 | 临时存储、launch、浮点顺序和不同输入分布 |
| 寄存器/共享内存限制并发、spill | 缩 tile/stages、调 warp/block、缩 live range | 并发提高可能损失复用/ILP；必须测 |
| H2D/隐式同步多 | 数据常驻、合并传输、去掉不必要 item()/cpu() | pinned/nonblocking 仍需正确依赖和缓冲生命周期 |

## 设计契约

先列逻辑索引、物理 strides、shape/dtype、alias、广播、tail、归约恒等元、累加 dtype、同步范围；先做最小正确实现再调优。

- **GEMM/MLP**：明确 M/N/K、batch 合并、连续 K、布局/对齐、数据复用和 epilogue；split-K 增归约/临时内存并改变数值顺序。与实际 cuBLASLt/CUTLASS 路径对照。
- **Softmax/LayerNorm/RMSNorm**：按行宽/行数选 block 映射与归约层次；稳定 softmax 减最大值；累加精度、eps、全 masked 行语义与 reference 一致。
- **Attention**：明确 causal/padding/GQA/MQA/head dim/变长/dropout。分块在线 softmax 减少中间矩阵流量；prefill/decode 路径分开，数学等价不保证 bitwise 一致。
- **Embedding/gather/scatter/稀疏/MoE**：测重复索引、分布/skew、局部性；排序/重排要计预处理和逆置换成本，不丢 token 或改重复写语义。
- **Scan/reduction/stencil**：明确跨 block 依赖、边界与交换量；普通 kernel 不依赖无调度保证的跨 block 自旋等待。

## CUDA C++

分析 thread/warp/block 映射与 coalescing，共享内存同时看复用、bank conflicts 和资源预算。`__syncthreads()` 必须满足参与线程控制流要求；warp collective 的 active mask 与参与线程一致，不依赖旧架构隐含 lockstep。

检查 grid/block 限制、索引乘法溢出、地址宽度、alignment/vector tail、动态共享内存申请。异步拷贝、pipeline、Tensor Core、TMA/warp specialization 先核实设备能力、编译目标、资源和同步协议，不固化某代 GPU 的参数。

保存 ptxas 资源报告，必要时检查 PTX/SASS 确认指令路径/spill。足够并发隐藏延迟后，复用/ILP 可能比提高 occupancy 更有效。

## Triton

按真实 stride 寻址，对 load/store 和归约 tail 提供正确 mask/other，明确转换与累加精度。tile、num_warps、num_stages 共同影响资源与并发，使用小范围、有约束搜索。

autotune key 覆盖影响最优配置的维度。原地累加/计数器内核每次试跑需按当前 API 恢复输入或重置输出，避免 autotune 污染结果。constexpr/specialization 不能为每个变化值无节制产生变体；测编译次数/cache。

为不支持的 shape/dtype/device 保留 fallback，不静默截断。配置缓存考虑 GPU 架构和编译器版本，一台设备通过不证明跨设备可用。

## PyTorch 与集成

compile 前后检查 graph breaks、guards/recompilation、融合与 layout conversion；冷编译和稳定态分开。动态尺寸用真实分布验证，不只固定一个 shape。

自定义 op 按工程需要兼容 dispatcher、autograd、device/stream、dtype promotion、alias/mutation、fake/meta tensor 和 compile/export。无需建设无用框架，但 Python 单测通过不证明训练/编译链路可用。

整合后复测支持域、调用方和端到端；保留基线切换/fallback。用 profiler 确认机制变化，再用无 profiler 基准确认收益。原理回查[本地书籍](local-library.md)的内存/性能章节，API 回查[官方资料](official-sources.md)。
