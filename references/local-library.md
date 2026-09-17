# 本地书籍：主题索引与读取边界

默认根目录：技能目录内的 `books/`。可用 `--root` 或 `CUDA_LLM_BOOKS_ROOT` 指向其他书库；书库不可用时仍可基于工程证据和官方资料优化，并明确缺少本地来源。仓库所附 PDF 的版权说明见 [NOTICE.md](../NOTICE.md)。

2026-09-17 检查了 10 个 PDF 的实际页数、书签、代表页文本，并对若干目录/正文进行了视觉核验；**没有逐页通读或完整 OCR**。完整机器索引在 [library-inventory.json](library-inventory.json)，只需按文件/主题查找，不要默认整份加载。文字提取质量为抽样启发式，不能代替视觉审读。

## 文件与适用性

| 文件 | PDF 页数 | 状态与使用范围 |
|---|---:|---|
| CUDA并行程序设计 GPU编程指南(CUDA Programming A Developer's Guide to Parallel Computing with GPUs) 中文版.pdf | 66 | 抽样为扫描；书签描述原书 522 页，但本文件只到第 4 章开头，不能引用后续缺失章节。早期 CUDA 架构背景。 |
| 大规模并行处理器编程实战.pdf | 225 | 抽样为扫描；视觉读取目录 PDF 11–14、正文 PDF 16/95。适合映射、内存、性能和数值精度；旧架构规则需核验。 |
| 高性能科学与工程计算.pdf | 257 | 抽样为扫描，完整书签。视觉核对目录 16–18、正文 63–64；适合性能建模、访存、NUMA/MPI/OpenMP。 |
| 计算机体系结构：量化研究方法（第五版）.pdf | 612 | 抽样为扫描，完整书签；视觉核验 Amdahl PDF 53、Roofline PDF 229。量化分析、缓存、SIMD、GPU、线程/请求并行。 |
| 计算机系统结构量化研究方法第五版（中文版） (1).pdf | 612 | 与上一文件页数/书签对应，作为同版本候选副本，不算两份独立证据；未断言二进制相同。 |
| Hybrid MPI and OpenMP Parallel Programming.SC2013.slides.pdf | 175 | 文本可提取；2013 年教程，目录 PDF 174–175。混合并行、first touch、affinity、overlap 与失配分析。 |
| 高性能并行计算.pdf | 130 | 可提取文本中有明显编码映射错误；部分英文/代码可读，中文论断先渲染确认。 |
| 高性能计算知识汇总.pdf | 47 | 可提取文本，2015 年个人整理且自述可能有误；用于基准、集群/网络背景，不作为当前性能数值与系统配置权威。 |
| 并行算法设计与性能优化-试读.pdf | 31 | 试读/扫描为主，只使用实际存在的页；不得把完整书名当作全文可用。 |
| 国产CPU深度研究报告.pdf | 110 | 2021 年行业报告，文本可提取；不作为 CUDA kernel、现代推理参数或性能结论的主要来源。 |

本索引只覆盖仓库 `books/` 下的 10 份 PDF。

## 主题到页码

以下均为 **1-based PDF 物理页码**。书签/目录定位只说明该章节存在；提出具体论断前阅读相关正文，区别定位依据与正文证据。

| 工程问题 | 优先定位 |
|---|---|
| Amdahl、性能测量、基线可信度 | 《计算机体系结构》PDF 45（1.8 性能测量）、53（1.9.4 Amdahl）；《高性能科学与工程计算》44（剖析）、101（并行性基础） |
| Roofline、AI、带宽与数据复用 | 《计算机体系结构》229（4.3.2）；《高性能科学与工程计算》63–65（平衡分析、带宽模型、STREAM） |
| GPU 线程/分块/内存/性能 | 《大规模并行处理器编程实战》目录 11–13；第 4/5/6 章起点约 63/79/93，按书内页+14 推导，引用前核对正文 |
| 数值精度与归约次序 | 《大规模并行处理器编程实战》第 7 章约 PDF 119，目录列书内 105；先读目标小节 |
| 缓存、layout、稀疏访问 | 《高性能科学与工程计算》67（存储顺序）、71（转置）、79（稀疏矩阵向量乘）；《计算机体系结构》70（存储器层次） |
| CPU/NUMA、线程绑定 | 《高性能科学与工程计算》137（高效 OpenMP）、152（ccNUMA）；Hybrid slides 63、68–70、80–90 |
| 多卡/多机的通信与扩展性原理 | 《高性能科学与工程计算》189（高效 MPI）、208（混合并行）；Hybrid slides 15、91–101、109–117 |
| 基准不能替代应用指标 | 《高性能计算知识汇总》6–8；配合《计算机体系结构》1.8 的方法，具体旧硬件数值不外推 |
| LLM KV、动态调度、量化、新架构 | 本地教材不充分，转 [现代官方资料与论文](official-sources.md) |

## 读取方法

先书签/目录定位，再读少量相关正文。`--query` 以空格分隔 OR 关键词；中英文同义词分轮查找，如“归约 reduction”“带宽 bandwidth”“局部性 NUMA”。无命中不证明书中没有，扫描和乱码必须渲染。

下面命令在技能目录执行；Windows 可显式调用已发现的 Python 路径，不要求系统 `python` 可用。

```text
python scripts/library.py inventory --output inventory.json
python scripts/library.py search --query "Roofline Amdahl"
python scripts/library.py search --book "高性能科学与工程计算.pdf" --query "存储 NUMA"
python scripts/library.py search --book "Hybrid MPI" --query "affinity" --text --pages "80-90"
python scripts/library.py read --book "高性能计算知识汇总.pdf" --pages "6-8"
python scripts/library.py render --book "计算机体系结构：量化研究方法（第五版）.pdf" --pages "53,229" --out-dir rendered-pages
```

依赖：文本/目录用 `pypdf`；渲染用 `pypdfium2`（其 PNG 保存需 Pillow）。缺包时使用已有合适环境或安装这些最小依赖，不安装 GPU 栈来读书。截图用可用图像查看工具检查；可选本地 OCR 只做定位，公式、上下标、代码和同步语义回看原图。不主动上传整书到第三方。

引用记录采用“文件名；PDF 页；书内页（若核实）；原理；适用限制”。例如 Amdahl 已视觉核验于《计算机体系结构》PDF 53/书内 36；GPU 现代同步规则仍应回查设备和当前官方文档。技能中的工程流程是综合设计，不声称所有现代建议都出自这些旧书。
