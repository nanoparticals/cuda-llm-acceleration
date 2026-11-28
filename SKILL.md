---
name: cuda-llm-acceleration
description: "以可复现测量驱动 CUDA/C++、Triton、PyTorch 算子优化，以及大模型推理、训练和多 GPU 基础设施加速。用于 kernel 优化、GPU 性能分析、显存瓶颈、TTFT/TPOT/吞吐优化、编译与融合、NCCL 通信和并行扩展性问题。支持模型内算子耗时归属，以及依据实测 trace、CSV 和日志编写 Word 或 Markdown 测试报告。普通模型使用、无性能目标的训练或通用安装问题不必触发。"
license: "MIT for original code and documentation; books/ excluded (see NOTICE.md)"
---

# CUDA 与大模型性能优化

完成“问题定义 → 测量 → 瓶颈假设 → 最小实验 → 实现 → 验证”的工程闭环。均衡覆盖算子、推理和基础设施，由证据决定优先级。用户要求改代码时推进到可运行改动和验证，不停在技巧清单；要求咨询时给出有条件的建议与验证办法。

用户要求采集或整理结果时，以指定测量或测试文档为交付。已有数据的报告直接从原始记录编写，优化实验按用户目标启动。

## 接手任务

先读工程的 AGENTS.md、构建配置、已有测试、benchmark 和相关调用路径。能从工程获取的信息不反复问用户。缺少会改变方案的信息时，集中确认目标设备、负载、性能目标、精度和资源限制，同时继续独立检查。

建立最小任务契约：

- **目标**：latency、throughput、显存、SLO 下 goodput 或成本中哪个是主目标，哪些是约束。
- **负载**：算子的 shape/dtype/stride/layout；模型、权重和 tokenizer 版本；输入/输出长度、batch/concurrency/arrival rate、并行规模及真实频率分布。
- **语义**：输出契约、误差阈值、梯度要求、确定性、量化/近似是否允许；不得默默改变 attention mask、采样、输出长度或质量目标。
- **环境**：GPU、SM capability、显存、互连、CPU/NUMA、驱动、runtime/toolkit、框架/编译器/库版本。`nvidia-smi` 中的 CUDA version 不等于已安装 Toolkit 版本。
- **预算**：已有执行资源与测试时长。利用已授权环境；此技能不授权购买算力、连接未知集群或修改生产配置。

可用 `python scripts/probe_environment.py --output environment.json` 收集只读摘要；使用目标工程的 Python。加 `--torch` 才导入 PyTorch 并查询 CUDA。无 GPU/工具时仍可完成静态分析、补丁与复现命令，明确“未在目标 GPU 验证”。

## 按问题加载参考

按当前任务选读对应指南。

| 问题 | 参考 |
|---|---|
| 基线、计时、Roofline、误差、收益可信度 | [测量与验收](references/measurement.md) |
| 模型内 profiling、CUDA 事件归属、昇腾算子热点分析 | [从设备耗时定位算子](references/operator-profiling.md) |
| 用 trace、CSV 或日志整理测试文档，生成 Word 或 Markdown | [用实测结果编写测试报告](references/test-reports.md) |
| CUDA/Triton 内核、GEMM、归约、融合、编译 | [算子优化](references/kernels.md) |
| prefill/decode、KV cache、调度、量化 | [推理优化](references/inference.md) |
| NCCL、多卡/多机、训练、数据管线、NUMA | [基础设施优化](references/infrastructure.md) |
| 原理依据、算法推导、本地教材内容 | [本地书籍索引](references/local-library.md) |
| 新 GPU 能力、API、参数与兼容性 | [官方资料入口](references/official-sources.md) |

## 工作闭环

1. **基线**：复现现有正确性与性能，保存命令、提交/配置、环境、原始样本和输入。分别测冷启动与稳定态，不把 profiler 时间直接作为加速结果。
2. **定位**：从应用指标与系统时间线找关键路径，区分 CPU/队列、launch、算力、内存带宽、依赖延迟、容量、通信和 I/O。GPU utilization 单一数字不能确定瓶颈。
3. **假设**：列出现象、证据、机制、预期变化和反证条件。例如“短 kernel 间 CPU 空洞大 → dispatch 受限 → 验证编译/图重放”，不是“CUDA Graph 总会更快”。
4. **选择**：优先减少不必要工作、搬运/同步，检查已有库和框架路径；热点与缺口有证据时写自定义内核。用户明确要求内核实现时满足该目标，同时保留合理对照。
5. **实验**：记录假设、单项改动、同条件结果、正确性和结论；避免多个无法归因的变量，必要时补消融。拓扑、并行或精度变化需明确代价。
6. **验收**：覆盖实际支持域、边界、误差和必要的内存/同步检查；同时看代表性 shape、尾部负载、显存与端到端收益。
7. **整合**：保留有证据的改动、fallback 和适用范围。定位回归或恢复本次无效改动，不覆盖用户改动。达到目标或后续收益/成本不合理时交付，不无限调参。

## 决策约束

- 区分“实测”“估算”“待验证”；没跑出的数字不能作为结果。没有 profile 时给出可区分的候选假设和下一项测量，不假装根因已确定。
- 高 occupancy、更多线程/GPU、更大 batch、低比特量化都不是独立目标，必须改善用户指标。
- 硬件、精度、负载、工作量与计时边界须可比较。局部 speedup 不能当作应用 speedup，单一 shape 不能代表全部支持域。
- CUDA 编译目标、Tensor Core/异步拷贝/TMA、Triton 后端及推理参数须匹配设备与版本；先查本机 help/源码，再按需核对官方资料。
- 本地书籍用于稳定原理与算法，不作为现代 API/新 GPU 参数的最终依据。扫描页、缺失章节、OCR 错误和旧架构假设须明确。

## 工具与交付

脚本路径相对此技能目录；项目产物写入目标工程，不污染技能目录。

- `scripts/write_test_report.py report.json --output report.docx` 将实测 CSV 与测试设置排成可编辑的 Word 表格，扩展名 `.md` 输出 Markdown。报告正文写结果、测试条件与统计口径。
- `scripts/probe_environment.py`：标准库实现只读探测，可选 `--torch`。
- `scripts/library.py`：PDF 清单、书签/正文搜索、指定页文本/PNG。读 PDF 依赖 `pypdf`，渲染依赖 `pypdfium2` 和 Pillow；默认读取本技能的 `books/`，可用 `--root` 或 `CUDA_LLM_BOOKS_ROOT` 覆盖。不自动联网、OCR 或上传书籍。
- `scripts/compare_benchmarks.py baseline.json candidate.json --output comparison.json`：检查同一测试契约、case 集与正确性状态，报告中位数、IQR、speedup；格式和局限见[测量与验收](references/measurement.md)。不运行 GPU，不代替 SLO/质量验收。

优化交付说明改动原因、测试工况、复现命令、正确性和对照结果。实际优化交付代码/配置与 benchmark；诊断交付根因或候选假设与区分实验。没有收益也如实报告。

整理测试报告时，直接陈述测量结果，把硬件与版本、负载、采样次数、单位与计时口径放在测试设置或对应表格旁。对精度和显存测量写明各自的指标定义。引用书籍时标出文件和 1-based PDF 页码，书内页码另列。
