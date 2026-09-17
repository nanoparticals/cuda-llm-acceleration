# 测量、性能模型与验收

## 比较契约

保存硬件/隔离状态、驱动/runtime、框架/编译器、提交、构建 flags、模型/数据版本、shape/dtype/stride、种子、并发、cache 状态和计时边界。记录温度/时钟/共享 GPU 干扰，不擅自改变系统功耗或时钟。参考实现用于语义检查，不一定是合理性能基线；保留现有工程实现和条件允许时的成熟库对照。

## 计时

- GPU 异步执行：CPU 只包围 launch 不表示完成时间。单 stream 局部计时用同 stream events；多 stream/通信需要显式等待依赖并定义覆盖范围，或正确同步的端到端 wall clock。
- 完成编译、autotune、分配与热身再测稳定态；另记加载、首次编译和图捕获成本。框架 benchmark 需确认同步、重复与分位数语义。
- 很短 kernel 可批量重复摊薄计时成本，但那是批次均值的分布，不是请求 p99。反复使用相同张量会形成 L2 热缓存，需匹配生产复用条件。
- 交替/随机顺序测基线与候选，使用独立窗口，报告样本数、中位数和离散度。差异接近噪声则有针对性重测或结论不确定，不只选最快一次。
- profiler 插桩/重放可能改变并发，用于解释原因；最终收益在无 profiler、正常 release 路径确认。
- 显存区分 framework allocated/reserved、进程与设备整体占用，写明峰值统计重置点和测量窗口。
- 服务计时说明 queue、tokenization、网络等边界；保持到达模型与成功/失败/超时统计，不丢慢请求来提高吞吐。

## 性能模型

| 公式 | 适用边界 |
|---|---|
| `AI=FLOPs/bytes; P<=min(P_compute,BW*AI)` | Roofline：bytes 说明是算法下界、L2 还是 HBM 实测；峰值对应 dtype/指令/稀疏条件。 |
| `t>=max(FLOPs/P_compute,bytes/BW)` | 理想局部下界，不含 launch/依赖/同步，不能当作可实现时间；优先测可持续上限。 |
| `S_total=1/((1-f)+f/S_part)` | Amdahl：f 是基线关键路径占比；重叠 kernel 的累计时间不能直接代入。 |
| `BW_effective=(read_bytes+write_bytes)/time` | 算法有效字节不同于实际 DRAM 流量；缓存、重复访问和压缩影响解释。统一 GB/GiB。 |
| GEMM `FLOPs=2*M*N*K` | FMA 计两次；稀疏、量化和额外融合操作另算。 |
| `T_comm≈steps*latency+transferred_bytes/effective_BW` | 仅解释趋势；系数依赖 collective、消息大小和拓扑。 |

低 HBM 带宽可能是小工作量、依赖链、低并发或原子争用，不能直接推断访问不合并。SM 和 HBM 吞吐都低时先查 grid、warp stall、launch 与 CPU 时间线。

## 正确性

先约定 reference、误差和支持域。检查最大绝对/相对误差，对接近零的 reference 采用合理尺度；平均误差可能掩盖坏点。核查 reference 的累加 dtype 和数值稳定性。

按契约覆盖 tile 尾部、很小/大尺寸、非连续 stride、alignment、空输入（若支持）、极值、NaN/Inf 语义、重复索引、alias/原地更新、多 stream/设备。masked 元素既不能越界，也不能错误参与归约。

训练检查 forward/backward、梯度累积和 optimizer 语义，适用时做 gradcheck/独立梯度对照。量化/近似需代表性任务质量和长上下文验证，单次输出相同不能证明质量不变。

自定义内存/同步逻辑用 Compute Sanitizer 的相关检查。memcheck/racecheck/synccheck 覆盖不同问题；racecheck 不能证明所有全局竞态不存在。检查 launch、API 返回值和异步错误，不把失败路径当高速路径。

## 工具入口

以下是待适配命令，脚本名代表目标工程入口。先用本机 help 检查平台支持和参数，再在 nsys 定位后让 ncu 只抓选定 kernel/迭代。

```text
nsys profile --trace=cuda,nvtx,osrt -o trace python bench.py
ncu --set basic -o kernel_report python bench.py
compute-sanitizer --tool memcheck python correctness_test.py
compute-sanitizer --tool racecheck python correctness_test.py
compute-sanitizer --tool synccheck python correctness_test.py
```

无 counters 权限时用事件计时、尺寸缩放与流量估计替代，明确证据分辨率。不要为了 profiling 修改未授权的系统权限。

## 对比脚本协议

`compare_benchmarks.py` 只分析相同硬件/负载/精度和计时边界的**延迟**样本。吞吐压测、硬件扩展或量化对比用独立报告，不强塞此格式。两份 JSON 各自为：

```json
{
  "schema_version": 1,
  "label": "baseline-commit-id",
  "context": {
    "hardware": "actual GPU and topology",
    "software": "driver, CUDA, framework, compiler versions",
    "workload": "immutable workload id",
    "precision": "input/output/accumulation policy",
    "timing_scope": "single-stream steady-state kernel",
    "cache_policy": "production-like warm reuse",
    "sampling_policy": "independent windows; warmup/repetitions fixed"
  },
  "cases": [{
    "id": "rmsnorm-b8-s2048-h4096",
    "contract": {"shape": [8, 2048, 4096], "dtype": "bf16", "stride": "contiguous"},
    "correctness": {"status": "pass", "evidence": "path/to/correctness-log"},
    "samples_ms": [0.12, 0.13, 0.12, 0.14, 0.13]
  }]
}
```

数字仅示格式，不是实测结果。两文件 label、样本和 correctness evidence 可变，context、case 集和 contract 须相同。实现/调参差异写 label 或实验记录；若目标本身是软件/精度变化，另建明确变量的实验，不篡改 context 绕过检查。

脚本给出 `baseline_median/candidate_median`，大于 1 表示中位数下降，并提示样本不足/高波动。它不读 correctness 日志内容、不做显著性检验、不平均不同 shape 的加速比。总收益用实际频率加权耗时或直接测端到端。
