# PyTorch Operator Profiler

在一次完整的 PyTorch 前向中，找出 **哪些算子、哪些输入和权重尺寸占用了最多 GPU 时间**。这个 Codex 技能提供采集步骤、可独立运行的 trace 分析脚本和中文 Word 报告生成器。

A Codex skill for measuring GPU work inside PyTorch forwards. It attributes CUDA activities to model operations, groups recorded input signatures, and exports CSV tables and a Chinese Word report.

## 快速使用

在 Codex 中输入

```text
请用 $skill-installer 安装 https://github.com/nanoparticals/pytorch-operator-profiler/tree/main/skills/pytorch-operator-profiler
```

重新启动 Codex，在模型项目里输入

```text
使用 $pytorch-operator-profiler 采集一次完整模型前向中的算子耗时。
保持现有精度、配置和输入。单卡预热 1 次，正式 10 轮。
分开统计不同形状和参数的卷积。报告单次调用和每轮累计的中位数。
保存原始 trace、CSV 和一张用于汇报的 Word 瓶颈表。
```

已有测量数据时可以直接复算

```text
用 $pytorch-operator-profiler 检查现有 trace 中 FFT 的归属。
列出模型显式调用的正变换、逆变换和内部使用 FFT 的卷积。
按每轮设备活动总量核对，避免重复计时。只分析现有文件。
```

## 报告能回答哪些问题

| 问题 | 查看位置 |
|---|---|
| 一轮前向里哪类算子花的时间最多？ | operator_summary.csv 按累计设备耗时排序 |
| 同为 Conv2d，具体哪组输入和卷积核最慢？ | operator_details.csv 的输入、权重、类型、步长、填充和单次中位数 |
| 为什么单次很快，合计却很高？ | 对照每轮调用次数与每轮累计中位数 |
| 缓存是否跳过了某些运算？ | 在两份独立采集中比较调用次数、形状和设备活动 |
| 视图变换、拷贝和 FFT 究竟落在哪次调用？ | 通过 call_id 关联 aten_calls.csv、gpu_activities.csv 和 operator_calls.csv |
| 每轮 GPU 数字是否对得上？ | forward_samples.csv、audit.json 和原始 trace |

## 脚本独立使用

采集时在项目原有 PyTorch 环境中运行[接入示例](skills/pytorch-operator-profiler/references/capture.md)。分析已有 trace 仅需 Python 3.10+ 标准库，生成 Word 另需 python-docx。以下命令在仓库根目录执行。把路径、范围名、轮数和测试条件换成实测值。

```bash
scripts=skills/pytorch-operator-profiler/scripts

python "$scripts/analyze_trace.py" profiles/normal/trace.json \
  --scope model.forward --expected 10 --out profiles/normal/stats

python -m pip install 'python-docx>=1.1,<2'
python "$scripts/word_report.py" profiles/normal/stats \
  --setup '单张 GPU，FP32，测试集样本，训练权重，预热 1 次，缓存命中。' \
  --output profiles/normal/report.docx
```

分析器读取单卡、单进程、同线程派发的 PyTorch Kineto Chrome JSON。需要模型范围标记、CPU 调用，以及能通过 External id 关联的 CUDA 记录。原始记录保存在本机，脚本离线运行。重复处理时选择新的结果目录和文档名。

## 怎样读时间

- 设备时间取自 GPU kernel、内存传输和清零活动。一个卷积可能启动多个 kernel，每个活动只归属一次。各流的重叠区间按活动分别累计。端到端延迟需要单独测量。
- 单次中位数衡量典型一次调用的开销。每轮累计中位数先将同轮调用相加，再对各轮总量取中位数。占比使用全部正式轮的时间总和。
- 脚本按 trace 可见参数分组。遇到未记录的标量、张量列表元素类型或 FFT 归一化方式，结合项目配置和调用点核实。

更多细节见[技能入口](skills/pytorch-operator-profiler/SKILL.md)、[统计口径](skills/pytorch-operator-profiler/references/accounting.md)和[报告指南](skills/pytorch-operator-profiler/references/reporting.md)。

## 开源许可

[MIT](LICENSE) · 仅发布技能、说明和工具。数据集、模型权重、原始 trace 和本地报告由使用者保管。
