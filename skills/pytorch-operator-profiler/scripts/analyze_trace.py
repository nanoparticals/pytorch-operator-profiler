#!/usr/bin/env python3
"""Account for GPU work in annotated forwards in a single Kineto Chrome trace."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import median

GPU = {"kernel", "gpu_memcpy", "gpu_memset"}
ZERO = Decimal(0)


def pack(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        rows = iter(rows)
        first = next(rows)
        writer = csv.DictWriter(f, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def end(event):
    return event["ts"] + event["dur"]


def thread(event):
    return event["pid"], event["tid"]


def external(event):
    return event.get("args", {}).get("External id")


def read_ranges(events, scope, expected):
    ranges = sorted((e for e in events if e.get("cat") == "user_annotation"
                     and e["name"] == scope), key=lambda e: e["ts"])
    if not ranges or (expected is not None and len(ranges) != expected):
        raise ValueError(f"found {len(ranges)} ranges named {scope!r}, expected {expected or 'at least one'}")
    if len({thread(e) for e in ranges}) != 1:
        raise ValueError("Select ranges from one dispatch thread")
    if any(end(a) > b["ts"] for a, b in zip(ranges, ranges[1:])):
        raise ValueError("Forward ranges overlap or nest")
    return ranges


def index_cpu(events, ranges):
    # UID -> (outermost CPU op, direct CPU op), or None for CPU work outside.
    owners, roots = {}, {}
    ops = sorted((e for e in events if e.get("cat") == "cpu_op"),
                 key=lambda e: (e["ts"], -e["dur"], e.get("args", {}).get("Ev Idx", 0)))
    step, root = 0, None
    for e in ops:
        uid = external(e)
        if uid is None or uid in owners:
            raise ValueError(f"Missing or ambiguous CPU External id {uid}")
        owners[uid] = None
        while step < len(ranges) and e["ts"] >= end(ranges[step]):
            step += 1
            root = None
        if step == len(ranges):
            continue
        window = ranges[step]
        if end(e) <= window["ts"]:
            continue
        if thread(e) != thread(window):
            raise ValueError("Concurrent CPU operator in selected range. Isolate one dispatch thread")
        if e["ts"] < window["ts"] or end(e) > end(window):
            raise ValueError(f"Operator crosses a forward boundary at External id {uid}")
        if root is None or e["ts"] >= end(root):
            root = e
            roots[uid] = dict(forward=step + 1, call_id=uid, operator=e["name"],
                              gpu_events=0, device_us=ZERO)
        if end(e) > end(root):
            raise ValueError(f"Overlapping CPU calls at External id {uid}")
        # F.pad hides the mode string. Its inner ATen op identifies the actual mode.
        if root["name"] == "aten::pad" and e["name"].startswith(
                ("aten::replication_pad", "aten::reflection_pad", "aten::constant_pad", "aten::_pad_circular")):
            roots[external(root)]["operator"] = e["name"]
        owners[uid] = (external(root), e)
    return roots, owners


def assign(device_events, roots, owners, count):
    activities = []
    outside = 0
    step_totals = [ZERO] * count
    devices = set()
    for index, e in device_events:
        uid = external(e)
        if uid not in owners:
            raise ValueError(f"GPU record {index} has no unique CPU owner (External id {uid})")
        if owners[uid] is None:
            outside += 1
            continue
        parent, op = owners[uid]
        call, info = roots[parent], e["args"]
        duration = Decimal(e["dur"])
        if not duration.is_finite() or duration < 0:
            raise ValueError(f"Invalid duration at record {index}")
        devices.add(info["device"])
        step = call["forward"]
        step_totals[step - 1] += duration
        call["device_us"] += duration
        call["gpu_events"] += 1
        activities.append(dict(trace_index=index, forward=step, call_id=parent,
                               operator=call["operator"], direct_op=op["name"], external_id=uid,
                               category=e["cat"], gpu_event=e["name"], device=info["device"],
                               stream=info.get("stream"), correlation=info.get("correlation"),
                               device_us=duration))
    if len(devices) != 1 or any(t <= 0 for t in step_totals):
        raise ValueError("Expected one GPU and positive GPU work in every selected forward")
    return activities, step_totals, outside


def inputs(e):
    a = e["args"]
    return (a.get("Input Dims"), a.get("Input type"), a.get("Input Strides"),
            a.get("Concrete Inputs"))


def parameters(name, values):
    # Keep all recorded non-empty values. Unknown overloads retain their argument index.
    if values is None:
        return None
    op = name.removeprefix("aten::")
    keys = {
        "pad": "x padding mode value",
        "upsample_nearest2d": "x output_size scales_h scales_w",
        "clamp_min": "x min",
        "flatten": "x start_dim end_dim",
        "slice": "x dim start end step",
        "select": "x dim index", "unsqueeze": "x dim", "permute": "x dims",
        "mul": "x other", "div": "x other rounding_mode", "std": "x dim",
        "repeat": "x repeats", "fft_fftshift": "x dim",
        "cat": "tensors dim",
        "add": "x other alpha", "sub": "x other alpha",
        "view": "x size", "reshape": "x shape",
    }.get(op, "")
    if op in ("conv1d", "conv2d", "conv3d"):
        keys = "x weight bias stride padding dilation groups"
    elif op in ("conv_transpose1d", "conv_transpose2d", "conv_transpose3d"):
        keys = "x weight bias stride padding output_padding groups dilation"
    elif op in ("convolution", "_convolution"):
        keys = "x weight bias stride padding dilation transposed output_padding groups"
    elif op in ("fft_rfftn", "fft_irfftn", "fft_fftn", "fft_ifftn",
                "fft_rfft2", "fft_irfft2", "fft_fft2", "fft_ifft2"):
        keys = "x size dim norm"
    elif op.startswith(("replication_pad", "reflection_pad", "constant_pad")):
        keys = "x padding value"
    names = keys.split()
    return {names[i] if i < len(names) else f"arg{i}": v
            for i, v in enumerate(values) if v is not None and v != ""}


def signature(call, event):
    dims, types, strides, values = inputs(event)
    return (call["operator"], pack(dims), pack(types), pack(strides),
            pack(parameters(event["name"], values)), pack(values))


def stats(group, n, total):
    counts, per_step = [0] * n, [ZERO] * n
    durations = []
    for c in group:
        i = c["forward"] - 1
        counts[i] += 1
        per_step[i] += c["device_us"]
        durations.append(c["device_us"])
    elapsed = sum(per_step)
    return dict(calls=len(group), calls_by_forward=pack(counts),
                mean_call_us=round(elapsed / len(group), 6), median_call_us=median(durations),
                median_forward_us=median(per_step), total_device_us=elapsed,
                share_pct=round(100 * elapsed / total, 6),
                gpu_events=sum(c["gpu_events"] for c in group))


def summarize(roots, owners, totals, activities):
    by_op, by_key, by_step = defaultdict(list), defaultdict(list), defaultdict(list)
    for uid, c in roots.items():
        by_op[c["operator"]].append(c)
        by_key[signature(c, owners[uid][1])].append(c)
        by_step[c["forward"]].append(c)
    total, n = sum(totals), len(totals)
    per_step = []
    for i, duration in enumerate(totals, 1):
        group = by_step[i]
        if sum(c["device_us"] for c in group) != duration:
            raise ValueError(f"GPU duration mismatch on forward {i}")
        per_step.append(dict(forward=i, device_us=duration, calls=len(group),
                             gpu_events=sum(c["gpu_events"] for c in group)))
    labels = ["operator", "input_shapes", "input_types", "input_strides",
              "parameters", "concrete_inputs"]
    details = []
    for gid, (key, group) in enumerate(by_key.items(), 1):
        for call in group:
            call["group_id"] = gid
        details.append(dict(group_id=gid, **dict(zip(labels, key)), **stats(group, n, total)))
    summary = [dict(operator=k, **stats(group, n, total)) for k, group in by_op.items()]
    for table, amount in ((summary, "total_device_us"), (details, "total_device_us"),
                          (per_step, "device_us")):
        if (sum(r["gpu_events"] for r in table) != len(activities)
                or sum(r["calls"] for r in table) != len(roots)
                or sum(r[amount] for r in table) != total):
            raise ValueError("Counts or amounts do not reconcile")
    for table in (summary, details):
        table.sort(key=lambda r: (-r["total_device_us"], r["operator"]))
    return per_step, summary, details


def cpu_log(owners, roots, activities):
    direct = Counter(row["external_id"] for row in activities)
    for uid, pair in owners.items():
        if pair is None:
            continue
        parent, e = pair
        dims, types, strides, values = inputs(e)
        yield dict(forward=roots[parent]["forward"], call_id=parent, external_id=uid,
                   name=e["name"], attributed_to=roots[parent]["operator"],
                   direct_gpu_events=direct[uid],
                   input_shapes=pack(dims), input_types=pack(types),
                   input_strides=pack(strides), concrete_inputs=pack(values))


def analyze(path, dest, scope, expected):
    trace = json.loads(path.read_bytes(), parse_float=Decimal)
    events = [(i, e) for i, e in enumerate(trace["traceEvents"]) if e.get("ph") == "X"]
    del trace
    cpu = [e for _, e in events if e.get("cat") in ("user_annotation", "cpu_op")]
    ranges = read_ranges(cpu, scope, expected)
    roots, owners = index_cpu(cpu, ranges)
    gpu = [(i, e) for i, e in events if e.get("cat") in GPU]
    activities, totals, outside = assign(gpu, roots, owners, len(ranges))
    samples, summary, details = summarize(roots, owners, totals, activities)
    audit = dict(scope=scope, forwards=len(totals), gpu_records=len(gpu),
                 attributed=len(activities), outside_scope=outside,
                 total_device_us=str(sum(totals)), median_forward_us=str(median(totals)),
                 groups=len(details), operator_types=len(summary),
                 groups_without_shapes=sum(r["input_shapes"] == "null" for r in details))
    dest.mkdir(parents=True, exist_ok=False)
    write_csv(dest / "gpu_activities.csv", activities)
    write_csv(dest / "operator_calls.csv", roots.values())
    write_csv(dest / "forward_samples.csv", samples)
    write_csv(dest / "operator_summary.csv", summary)
    write_csv(dest / "operator_details.csv", details)
    write_csv(dest / "aten_calls.csv", cpu_log(owners, roots, activities))
    (dest / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="PyTorch Chrome JSON with CPU and CUDA activities")
    parser.add_argument("--scope", default="model.forward", help="Exact record_function label")
    parser.add_argument("--expected", type=int, help="Require this many measured forwards")
    parser.add_argument("--out", type=Path, required=True, help="New results directory")
    args = parser.parse_args()
    try:
        audit = analyze(args.trace, args.out, args.scope, args.expected)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    print(pack(audit))


if __name__ == "__main__":
    main()
