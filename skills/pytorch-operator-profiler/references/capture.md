# 在项目入口采集

找到真实推理代码，复用原有模型构造、数据加载、设备放置和 autocast 上下文。用项目环境运行。先确认 GPU 可用，输入、模型及主要输出在预期设备上。保留用户选择的编译模式。该示例适用于单卡 eager 前向。编译融合后的 kernel 仅在证据支持的粒度下统计。

## 最小接入示例

将下列片段放在完成输入准备的推理入口。把 `model(*args, **kwargs)` 换成该项目原有调用。每组指定一个新目录，保存配置摘要和 trace。例中预热总计 1 次，Profiler 的 warmup 同时预热模型。

```python
import json
from pathlib import Path
import torch
from torch.profiler import profile, ProfilerActivity, record_function, schedule

out = Path("profiles/normal")
out.mkdir(parents=True, exist_ok=False)
extra, warm, active = 0, 1, 10
model.eval()

# 常规路径保留缓存。需要系数重算时可改为 model.clear_coefficient_cache
reset = None
meta = dict(model=type(model).__name__, gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__), cuda=torch.version.cuda,
            extra_warmup=extra, profiler_warmup=warm, active=active,
            cache="normal" if reset is None else "recomputed")
(out / "workload.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

with torch.inference_mode():
    for _ in range(extra):
        if reset is not None:
            reset()
        model(*args, **kwargs)
    torch.cuda.synchronize()
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        schedule=schedule(wait=0, warmup=warm, active=active, repeat=1),
        on_trace_ready=lambda p: p.export_chrome_trace(str(out / "trace.json")),
    ) as prof:
        for _ in range(warm + active):
            if reset is not None:
                reset()
            with record_function("model.forward"):
                result = model(*args, **kwargs)
            torch.cuda.synchronize()
            # 在范围外检查项目预期的输出形状、类型和设备。
            del result
            prof.step()
```

- 若要求模型预热 10 次、Profiler 预热 2 次、正式 5 次，设置 `extra, warm, active = 10, 2, 5`。同一次预热不可重复计数。
- 把权重与输入来源、版本、输入签名、真实精度开关和模型关键配置写入 meta。必要时在原有模块入口只读取元数据，避免在计时范围里加入张量计算、打印、主机拷贝或同步。
- 对比缓存时保存两份独立 trace。重算组的 reset 放在范围外，让新系数在前向内生成。检查该组出现了预期的系数计算。预热产生的 CUDA 上下文、算法选择、FFT 计划与模型派生缓存是不同状态。清理显存分配器不能代替清理模型缓存。
- 第一次调用、缓存命中、每次重算分别说明。若输入依赖前一轮输出，照原流程记录初始状态和每步输入。按用户目标决定是否同步，逐轮同步适合独立单次测量，会改变重叠流水线。
- 数据读取、权重加载、外部归一化和结果验证放在范围之外。前向内真实执行的归一化、类型转换、临时拷贝计入。完整求解另设父级范围，避免把子范围时长再次加入。
- 采集后确认有正式轮标记、真实 CUDA 活动和有效参数。只有 CPU 活动时检查采集环境、CUDA 和 CUPTI，不能以 CPU 耗时补齐。
