# CUDA & LLM Acceleration Skill

A measurement-driven engineering skill for CUDA/Triton operators, LLM inference,
and multi-GPU infrastructure. Includes Chinese engineering playbooks, local PDF
navigation, and reproducible benchmark comparison helpers.

面向实际工程的性能优化技能：从可复现基线出发，用 profile 和性能模型定位瓶颈，
实施改动后验证数值正确性、支持范围及端到端收益。按瓶颈选择优化方向。

## 覆盖范围

| 场景 | 能力 |
|---|---|
| 算子 | CUDA C++ / Triton、GEMM、归约、访存、融合、PyTorch 编译与自定义算子集成 |
| 推理 | prefill/decode、KV cache、continuous batching、量化、TTFT/TPOT/ITL、SLO goodput |
| Infra | NCCL、多卡/多机、DDP/FSDP/ZeRO、数据管线、NUMA、通信重叠与扩展性 |
| 验证 | 正确计时、冷/热分离、误差/边界检查、同条件基准、显存和端到端结果 |
| 算子测量与报告 | 模型内设备事件归属、华为昇腾算子分析方法和 CUDA 实现、由已有测量生成 Word / Markdown 测试报告 |

技能入口：[SKILL.md](SKILL.md)。专题指南位于 [references/](references/)。
辅助脚本不需要 GPU；实际优化和性能结论仍需在目标硬件与工程上验证。

## 安装

将整个仓库放入 Codex 的用户技能目录，保留文件夹名 `cuda-llm-acceleration`。
按[官方技能文档](https://learn.chatgpt.com/docs/build-skills)的用户目录示例：

macOS / Linux：

```bash
mkdir -p ~/.agents/skills
git clone https://github.com/nanoparticals/cuda-llm-acceleration.git ~/.agents/skills/cuda-llm-acceleration
```

Windows PowerShell：

```powershell
$skillsDir = Join-Path $env:USERPROFILE '.agents\skills'
New-Item -ItemType Directory -Force -Path $skillsDir | Out-Null
git clone https://github.com/nanoparticals/cuda-llm-acceleration.git (Join-Path $skillsDir 'cuda-llm-acceleration')
```

也可让 `$skill-installer` 从本仓库安装。若已有同名技能，先确认要更新的安装位置，
避免安装多份同名副本。新技能未出现时重启 Codex。仓库包含约 204 MiB 的 PDF 文件。

## 使用

在目标工程中发送：

```text
使用 $cuda-llm-acceleration 分析当前工程的性能瓶颈，建立基线，实施优化，
并验证正确性与端到端收益。优先优化实际关键路径。
```

```text
使用 $cuda-llm-acceleration 优化这个 Triton RMSNorm，覆盖非整除维度、
bf16 精度和非连续输入，并与现有实现做同条件对比。
```

```text
使用 $cuda-llm-acceleration 诊断推理服务的 TTFT 和 decode 尾延迟，
先区分排队、prefill 干扰、KV 访存、CPU 调度和多卡通信。
```

把已有 trace 和 CSV 整理成测试报告时可以这样调用。

```text
使用 $cuda-llm-acceleration 将本次测量整理成 Word 报告，按累计设备耗时列出算子，
说明热点输入形状、调用次数、测试设置和计时口径。
```

报告说明文件和命令见[测试报告指南](references/test-reports.md)。华为原文与 CUDA 采集方法见[算子性能分析指南](references/operator-profiling.md)。

## 辅助脚本

使用 Python 3.10+。环境探测、基准比较与 Markdown 报告都使用标准库。以下依赖支持 PDF 工具和 Word 报告。

```bash
python -m pip install -r requirements.txt
```

在仓库目录中运行：

```bash
python scripts/probe_environment.py --output environment.json
python scripts/probe_environment.py --torch --output environment.json
python scripts/library.py inventory --output inventory.json
python scripts/library.py search --query "Roofline Amdahl"
python scripts/library.py read --book "高性能计算知识汇总.pdf" --pages "6-8"
python scripts/compare_benchmarks.py baseline.json candidate.json --output comparison.json
```

默认书库为仓库的 `books/`。自有书库通过 `--root`（放在子命令前）或
`CUDA_LLM_BOOKS_ROOT` 指定。工具不会自动 OCR、联网或上传文件。
基准 JSON 格式和统计限制见[测量与验收](references/measurement.md)。

## 书籍与资料

[books/](books/) 包含 10 份原始 PDF；[书籍索引](references/local-library.md)
记录实际页数、扫描/编码限制、缺失章节和主题定位。页码使用 1-based PDF 物理页，
不同扫描版本的书内页码可能不同。旧教材支撑稳定原理，现代 API 与新 GPU 能力
以[匹配版本的官方资料](references/official-sources.md)为准。

## 验证与贡献

```bash
python -m unittest discover -s tests -v
```

测试覆盖 PDF 定位/渲染、越界与歧义处理、基准契约和正确性状态、环境探测超时等，
不依赖 CUDA，也不把脚本测试通过当作 GPU 性能验证。
提交优化建议时附目标环境、输入分布、复现命令和测量证据；不要提交密钥或私人日志。

## 许可证

原创技能代码与文档采用 [MIT](LICENSE)。`books/` 的第三方 PDF **不适用 MIT**，
保留原版权声明。完整边界见 [NOTICE.md](NOTICE.md)。
