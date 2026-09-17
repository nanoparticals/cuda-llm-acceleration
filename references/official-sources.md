# 现代实现与版本核验

2026-09-17 创建时核对以下入口。latest/stable/main 会变化：实施前读项目 lockfile、本机 help/源码及已装版本，再选对应文档并记录引用版本/日期。离线时明确待核验项，不编造 flags。

| 入口 | 用途 |
|---|---|
| [CUDA Best Practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/) | 访存、带宽、并发与优化原则；具体能力匹配 GPU 代际 |
| [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) | CPU/GPU/通信/拷贝时间线和关键路径 |
| [Nsight Compute](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) | kernel counters、重放与测量影响 |
| [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html) | 内存/同步检查与覆盖边界 |
| [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/index.html) | matmul、softmax、attention、autotune；main 不代表已装版本 |
| [PyTorch Benchmark](https://docs.pytorch.org/tutorials/recipes/recipes/benchmark) | 同步、热身和计时语义 |
| [PyTorch compiler troubleshooting](https://docs.pytorch.org/docs/stable/torch.compiler_troubleshooting.html) | graph breaks、guards、recompilation；stable 可能重定向 |
| [PyTorch distributed](https://docs.pytorch.org/docs/stable/distributed.html) | collectives、process group；沿匹配版本查 DDP/FSDP |
| [NCCL User Guide](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/) / [Troubleshooting](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting.html) | 系统/拓扑/传输路径先于参数调优 |
| [vLLM tuning](https://docs.vllm.ai/en/latest/configuration/optimization/) | preemption、prefill、并行/调度，参数从已装版本确认 |
| [SGLang tuning](https://docs.sglang.io/docs/advanced_features/hyperparameter_tuning) | KV pool、batch、graph、prefill 的取舍，示例数值不是通用默认 |
| [FlashAttention](https://arxiv.org/abs/2205.14135) | IO-aware attention 算法原理，不移植论文倍数为工程承诺 |
| [PagedAttention](https://arxiv.org/abs/2309.06180) | KV 分页管理的算法原理，与 prefix caching 区分 |

需要 CUTLASS、cuBLASLt、TensorRT-LLM 或特定 GPU 新特性时，从工程实际使用的官方仓库/文档查对应 release，不固定未经核验的参数表。

处理适用性冲突时依次核查目标工程行为/实测、匹配版本官方接口/硬件文档、论文算法机制、教材稳定原理。一次测量不推翻定义，先核对版本、计时边界与条件。
