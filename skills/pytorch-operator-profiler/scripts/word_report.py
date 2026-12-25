#!/usr/bin/env python3
"""Build one Chinese, parameter-level Word table from analyze_trace.py output."""
import argparse
import csv
import json
from decimal import Decimal
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor

TYPES = {"float": "FP32", "double": "FP64", "c10::Half": "FP16", "half": "FP16",
         "c10::BFloat16": "BF16", "c10::complex<float>": "complex64",
         "c10::complex<double>": "complex128", "long int": "int64", "TensorList": "列表元素类型未记录"}
LABELS = {"stride": "步长", "padding": "填充", "output_padding": "输出填充",
          "dilation": "膨胀率", "groups": "分组", "output_size": "目标尺寸",
          "dim": "维度", "size": "尺寸"}
HEAD = ("算子", "张量形状 shape", "类型 dtype", "关键参数", "总调用\n次数",
        "单次\n平均", "单次\n中位数", "每轮累计\n中位数", "全部轮次\n累计", "占比\n%")
WIDTHS = (32, 48, 24, 43, 16, 17, 18, 25, 26, 20)


def read(folder, name):
    with (folder / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def signatures(row):
    op = row["operator"].removeprefix("aten::")
    has_weight = op.startswith(("conv", "_convolution")) or op == "linear"
    shapes, dtypes = [], []
    dims = json.loads(row["input_shapes"]) or []
    types = json.loads(row["input_types"]) or []
    for i, dim in enumerate(dims):
        typ = types[i] if i < len(types) else ""
        if not dim and typ in ("", "Scalar", "ScalarList"):
            continue
        label = ("输入 ", "权重 ", "偏置 ")[i] if has_weight and i < 3 else ""
        shapes.append(label + json.dumps(dim, separators=(",", ":")))
        dtypes.append(TYPES.get(typ, typ or "未记录"))
    params = json.loads(row["parameters"])
    if params is None:
        text = "未记录"
    else:
        text = "，".join(f"{LABELS.get(k, k)} {v}" for k, v in params.items()) or "—"
    if len(set(dtypes)) == 1:
        dtypes = dtypes[:1]
    return op + "  #" + row["group_id"], "\n".join(shapes) or "—", "\n".join(dtypes) or "—", text


def number(value, places=3):
    x = Decimal(value)
    if 0 < x < Decimal(10) ** -places:
        return f"<{10 ** -places:.{places}f}"
    return f"{x:,.{places}f}"


def line(row):
    values = [number(row[k]) for k in
              ("mean_call_us", "median_call_us", "median_forward_us", "total_device_us")]
    if not int(row["gpu_events"]):
        values = ["—"] * 4
    return (*signatures(row), row["calls"], *values, number(row["share_pct"], 2))


def write_text(p, text, size, color, bold=False):
    fmt = p.paragraph_format
    fmt.space_before, fmt.space_after = Pt(2), Pt(2)
    fmt.line_spacing = 1.08
    run = p.add_run(text)
    run.bold = bold
    run.font.name = "Calibri"
    run.font.size = Pt(size)
    run.font.color.rgb = RGBColor.from_string(color)
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "微软雅黑")


def add_row(table, labels, band, heading=False, total=False):
    row = table.add_row()
    settings = row._tr.get_or_add_trPr()
    settings.append(OxmlElement("w:cantSplit"))
    if heading:
        settings.append(OxmlElement("w:tblHeader"))
    for col, (cell, value) in enumerate(zip(row.cells, labels)):
        cell.width = Mm(WIDTHS[col])
        bg = OxmlElement("w:shd")
        bg.set(qn("w:fill"), band)
        cell._tc.get_or_add_tcPr().append(bg)
        p = cell.paragraphs[0]
        if col >= 4:
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        ink = "FFFFFF" if heading else ("006C63" if col in (7, 9) else "193B51")
        write_text(p, value, 9, ink, heading or total or col in (0, 7, 9))


def build(args):
    audit = json.loads((args.folder / "audit.json").read_text(encoding="utf-8"))
    rows = read(args.folder, "operator_details.csv")
    types = read(args.folder, "operator_summary.csv")
    elapsed = Decimal(audit["total_device_us"])
    for data in (rows, types):
        if (sum(Decimal(r["total_device_us"]) for r in data) != elapsed
                or sum(int(r["gpu_events"]) for r in data) != audit["attributed"]):
            raise ValueError("Source CSV does not match audit.json")
    show = rows[:args.top]
    doc = Document()
    section = doc.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width, section.page_height = Mm(297), Mm(210)
    section.left_margin = section.right_margin = Mm(13)
    section.top_margin = section.bottom_margin = Mm(14)
    section.header_distance = section.footer_distance = Mm(6)
    doc.core_properties.title = args.title
    doc.core_properties.author = ""
    write_text(section.header.paragraphs[0], "PYTORCH   /   GPU 算子耗时", 9, "00786C", True)
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    write_text(footer, "GPU 设备活动累计时间  ·  微秒（µs）       ", 8, "415E71")
    page = OxmlElement("w:fldSimple")
    page.set(qn("w:instr"), "PAGE")
    footer._p.append(page)
    write_text(doc.add_paragraph(), args.title, 19, "153750", True)
    write_text(doc.add_paragraph(), args.setup, 10, "415E71")
    leader = types[0]
    name = leader["operator"].removeprefix("aten::")
    lead = (f"正式采集 {audit['forwards']} 轮，每轮 GPU 活动累计耗时中位数为 "
            f"{number(audit['median_forward_us'])} µs。{name} 累计耗时最高，"
            f"占全部设备耗时的 {number(leader['share_pct'], 2)}%。")
    write_text(doc.add_paragraph(), lead, 11, "006C63", True)
    note = (f"按累计耗时列出 {len(rows)} 组中的前 {len(show)} 组。"
            if len(show) < len(rows) else f"共 {len(rows)} 个参数组。")
    note += "编号对应 CSV 参数组。时间单位为 µs。单次按调用统计，每轮先求和再取中位数。时间栏的横线表示无独立 GPU 活动。"
    write_text(doc.add_paragraph(), note, 9, "415E71")
    table = doc.add_table(rows=0, cols=len(WIDTHS))
    table.autofit = False
    for col, width in zip(table.columns, WIDTHS):
        col.width = Mm(width)
    add_row(table, HEAD, "153750", heading=True)
    for i, row in enumerate(show):
        add_row(table, line(row), "EEF5F7" if i % 2 == 0 else "FFFFFF")
    count = sum(int(r["calls"]) for r in rows)
    add_row(table, ("全部算子", "含全部参数组", "", "", f"{count:,}", "", "",
                    number(audit["median_forward_us"]), number(elapsed), "100.00"),
            "D3EEE9", total=True)
    with args.output.open("xb") as f:
        doc.save(f)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Output folder from analyze_trace.py")
    parser.add_argument("--setup", required=True, help="Verified device, input, weights, precision, warmup and cache")
    parser.add_argument("--title", default="模型前向 GPU 算子耗时")
    parser.add_argument("--top", type=int, help="Limit rows while retaining the full denominator")
    parser.add_argument("--output", required=True, type=Path, help="New .docx file")
    args = parser.parse_args()
    if args.top is not None and args.top < 1:
        parser.error("--top must be positive")
    try:
        build(args)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    print(args.output)


if __name__ == "__main__":
    main()
