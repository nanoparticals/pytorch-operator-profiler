# 从 trace 到一张可以复核的表

## 输入和运行

用 Python 3.10+ 从技能目录运行，先看 `traceEvents` 中 `cat=user_annotation` 的实际范围名。名称与 `record_function` 完全一致。把模型范围与 `ProfilerStep#...`、模块子范围区分开。一个文件对应一个进程、一种工作负载和一种缓存状态。

```bash
python scripts/analyze_trace.py profiles/normal/trace.json \
  --scope model.forward --expected 10 --out profiles/normal/stats
```

输出路径为新目录。脚本使用 Python 标准库在内存中读完整 JSON。事件格式为 Kineto Chrome trace，必须有 `ph=X` 的范围、`cpu_op` 和带唯一 CPU 归属的设备活动。分析多线程派发、多进程、多卡、CUDA Graph 重放或不同导出格式时，先另行确认关联字段和粒度。无法唯一关联的记录需要查明，保留原始事件避免猜测。

## 唯一归属

1. 同一进程和线程内，按开始时间与包含关系找到每个前向中的最外层 CPU 算子。用 CPU 的 `External id` 把后端调用映射到该算子。标量、权重、视图也记录。对仅暴露 `aten::pad` 的包装调用，子事件可揭示实际填充模式。
2. 只遍历一次 `kernel`、`gpu_memcpy`、`gpu_memset` 的完整记录。按关联 ID 回到 CPU 调用，设备时长直接读取 Chrome 事件的 `dur`，单位为 µs。GPU 异步执行可能超出 CPU 范围，按 GPU 时间戳硬切会丢失工作。保留每个 trace 数组下标作为活动标识。名称相同或执行时间相同的不同事件均应保留。
3. 例如 `conv2d → convolution → cudnn_convolution → 多个 kernel`，每个 kernel 只进入该次 conv2d。独立的 `to`、`clone`、`contiguous` 等按实际执行归属，父操作中的内部拷贝可在明细追溯。嵌套的 `view` 等也保留在 `aten_calls.csv`。没有独立事件时不使用 CPU 派发时间。一次调用可能发起多个 kernel。
4. 显式 `fft_rfftn`、`fft_irfftn`、频谱平移和复数乘法或收缩分别统计。核名中的 FFT 字样可能来自卷积后端。根据 `direct_op`、`operator`、`call_id` 和项目代码核对归属。需要拆出后端 FFT 时，用可确认的设备事件索引把相应时长从卷积中扣除，余量标作「卷积其余部分」。单列后端核的调用单位是设备活动，不能解释为模型级 FFT 次数。禁止将含 FFT 的卷积总量与这些子项再相加。
5. 比较公式统一为 **同轮 GPU 事件时长之和 = 同轮各次调用时长之和**。CSV 的汇总行和明细行是同一批工作的两种视角。设备活动时长可在不同 CUDA 流上重叠。端到端延迟需要单独测量。

## 识别参数

- 分组键包含算子、各实参的形状、类型、内存步幅和 trace 实际记录的参数值。按位置保留空值，`[]` 可能是零维张量或非张量参数，结合类型判断。卷积前 3 个位置分别是输入、权重、可选偏置。
- 卷积记录核大小、卷积步长、填充、膨胀率、分组和转置卷积的输出填充。内存步幅 input_strides 与卷积步长 stride 含义不同。逐元素操作看两边输入与广播，归一化看维度和修正参数，插值看模式和目标尺寸。FFT 记录轴、长度、归一化方式、实际实数和复数 dtype。复数收缩记录权重、保留频率数和公式。
- Kineto 的 `Concrete Inputs` 是参数值的部分记录。参数名未知时 `argN` 指原始第 N 个位置，从 0 计。空字符串、`TensorList`、隐藏的 Python 标量和未保存的配置不能推断成默认值。形状或 dtype 缺失时，优先核对项目调用点、配置或同轮旁路记录。补充的参数若能区分原本同组的调用，按 `call_id` 重分组后再出报告。无法证实的参数标明未记录。脚本只按在 trace 中可见的签名分组。

## 统计和审计

| 字段 | 计算 |
|---|---|
| calls / calls_by_forward | 所有正式轮的调用总数 / 每轮次数列表。按调用计数，包含无独立设备活动的调用 |
| mean_call_us | 该组全部轮次累计设备耗时除以调用总数 |
| median_call_us | 将该组每次调用对应的设备活动求和，再取调用中位数 |
| median_forward_us | 每轮对该组调用求和，缺席的轮次记 0，最后跨轮取中位数 |
| total_device_us / share_pct | 正式轮累计设备耗时 / 占全部组累计设备耗时的百分比 |
| gpu_events | 该组唯一归属的设备活动数 |

10 轮的中位数为排序后第 5 和第 6 项的平均值。举例说明频次，若某组每轮调用 4 次，那么 10 轮会有 40 个单次样本和 10 个轮次总量。整体前向中位数要从 `forward_samples.csv` 计算，各分组中位数通常无法直接相加。看到调用次数变化时，查缓存、动态分支和输入变化。

| 文件 | 用途 |
|---|---|
| audit.json | 正式轮数、范围外记录数、已归属活动数、总时长、整体中位数与缺形状的分组数 |
| forward_samples.csv | 每轮独立设备总量，查看离散和趋势 |
| operator_summary.csv | 算子类型排行 |
| operator_details.csv | 参数级排行，用 group_id 对应调用 |
| operator_calls.csv | 一行一次外层调用，按 call_id 对应两份追溯表 |
| aten_calls.csv | 所有 CPU 调用、直接关联的 GPU 活动数和原始参数，含后端与视图 |
| gpu_activities.csv | 每条设备活动、关联 CPU 算子、流、trace_index 和时长 |

核对范围外事件来源。对照原始记录，检查每轮活动数、每轮耗时与两个层次的总量，再检查几条热点调用。保留全精度统计，展示时再舍入。若有多条派发线程、同名嵌套范围、缺失关联或无真实设备工作，先解决采集问题。
