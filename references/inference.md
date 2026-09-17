# 大模型推理与服务

## 负载与指标

记录模型/权重 revision、tokenizer/chat template、量化格式、KV dtype、attention backend、并行配置、prefix-cache 状态、采样参数、EOS/stop 策略。输入长度、实际输出长度、并发和到达率要有分布；覆盖短/长 prompt、短/长 generation 和混合负载。

- **TTFT**：请求进入定义好的边界到首 token；说明是否含 queue、网络、tokenization 和 prefill。
- **ITL**：相邻输出 token 时间间隔；**TPOT** 常按请求 `(E2E-TTFT)/(output_tokens-1)` 定义，需至少两个输出 token。区分 token 加权与请求加权分位数。
- **吞吐**：输出 tokens/s、总 tokens/s、requests/s 分开，注明测量窗口和未完成请求处理。**goodput** 只计满足预先设定 SLO 的有效请求/输出工作量。
- **容量/成本**：每卡峰值内存、OOM/preemption、GPU 数和 GPU-seconds/有效输出。权重体积下降不自动等于延迟下降。

闭环 concurrency 压测与开环 arrival-rate 压测回答不同问题。检查 load generator 的 CPU/网络瓶颈，记录错误、取消、重试、超时和队列增长。p99 需要足够请求/窗口，十几个样本不能证明尾延迟稳定。

## 从阶段找机制

prefill 较易形成大矩阵计算，低 batch decode 常受权重/KV 访存和 launch 影响；这只是初始假设。长上下文、GQA/MLA、MoE、大 batch、量化与互连都可能改变瓶颈。

| 证据 | 优先实验 | 同时观察 |
|---|---|---|
| TTFT 随到达率陡升、队列增长 | 排队/准入/调度、prefill 预算、额外副本 | SLO goodput、拒绝/超时率，不能只隐藏队列 |
| 长 prefill 干扰 decode | chunked prefill、token budget | prefill TTFT 与总体吞吐的代价 |
| 短 kernel 间 CPU 空洞 | compile/fusion、图覆盖、host 调度 | cold start、graph memory、动态 batch padding |
| decode 权重读取/小 GEMM 受限 | batching、合适量化和内核 | TPOT/ITL、任务质量、反量化开销 |
| 长上下文 KV 占用/读取大 | paged KV、attention 后端、KV dtype/布局 | 显存、质量、上下文与真实读流量 |
| 重复前缀比例高 | prefix caching、路由亲和性 | 命中、建立/淘汰成本，冷/热分开 |
| 多卡 decode 通信突出 | 降 TP、可容纳时加副本、拓扑内 TP | 单请求延迟、吞吐、每卡内存 |
| GPU 空闲但 CPU 输入处理饱和 | worker、线程池、NUMA、预处理/网络 | 资源竞争、公平性、CPU 成本 |

保留项目现有框架。vLLM、SGLang、TensorRT-LLM 参数按已装版本的 help/config schema 核对，不为调优强制迁移，也不照抄文档的示例默认值。

## 内存预算

普通 attention 且各层 KV heads/head dim 一致时：

`KV bytes ≈ 2 * layers * sum(cached_tokens_per_sequence) * kv_heads * head_dim * bytes_per_element`

2 表示 K/V；GQA/MQA 使用 **KV heads** 而非 query heads。分页取整、共享前缀、量化 metadata、allocator、对齐、暂存和 graph pool 另算。TP 下 KV 可能分片或复制，不直接全除以 TP；MLA、混合 attention/SSM、滑动窗口应按实际结构重建模型。

每卡预算包含权重、KV、激活/workspace、通信 buffer、graph pool 与余量。权重 bits/8 是主体下界，还需 scales/zeros/padding/反量化缓存。用目标长 prompt 与并发下的实测峰值校准。

## 进阶方案采用条件

- **FlashAttention 类路径**：减少 attention 中间搬运，不消除 dense attention 二次计算；确认 dtype/head dim/mask/变长组合实际进入该后端。
- **Paged KV / prefix cache**：前者改善内存管理，后者复用已算前缀；分页本身不证明每步 KV 读取减少。缓存基准记录命中率及建立成本。
- **量化**：区分 weight-only、activation、KV；匹配硬件/fused kernel，检查尺度/outlier、长上下文与任务质量，遵守约定的误差预算。
- **Speculative decoding**：测 draft、接受率、verification 和回退，分析低/高负载净收益。要求保持采样分布时验证接受/拒绝算法语义；贪心输出相同不证明采样等价。
- **Prefill/decode 分离**：仅在阶段干扰或独立扩展有证据时考虑，将 KV 传输、网络、路由、额外副本和排队计入成本。
- **并行**：TP 分权重但可能逐层通信，PP 有 bubbles，DP 受路由/缓存影响，EP 关注 all-to-all、路由 skew 和 expert capacity。优先满足内存/SLO 的简单组合，再实测。

## 验收

固定语义与负载后比较到达率/并发扫描下 TTFT、TPOT/ITL、E2E 分位数、吞吐/goodput、失败率和显存，覆盖单请求、混合流量及长上下文尾部。量化/近似单列质量结果；质量未验不能报告完整通过。

实现资料见[官方入口](official-sources.md)，旧 CUDA 教材只提供原理支持。
