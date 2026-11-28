#!/usr/bin/env python3
"""Write a Chinese performance report from measured CSV tables and run settings."""
import argparse
import csv
import json
import re
import unicodedata
from decimal import Decimal, InvalidOperation
from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple


class Table(NamedTuple):
    title: str
    headers: list[str]
    rows: list[list[str]]
    note: str
    source: str


def load_table(folder, spec):
    path = folder / spec["csv"]
    columns = spec["columns"]
    if not isinstance(columns, dict) or not columns:
        raise ValueError(f"{path.name}: columns must map CSV fields to report headings")
    order = spec.get("sort_desc")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)):
            raise ValueError(f"{path.name}: duplicate CSV column names")
        needed = set(columns)
        if order:
            needed.add(order)
        missing = needed.difference(fields)
        if missing:
            raise ValueError(f"{path.name}: missing CSV columns {sorted(missing)}")
        records = []
        for record in reader:
            if None in record or None in record.values():
                raise ValueError(f"{path.name}: malformed record ending at line {reader.line_num}")
            records.append(record)
    if order:
        def number(record):
            value = record[order]
            try:
                parsed = Decimal(value)
            except InvalidOperation as exc:
                raise ValueError(f"{path.name}: expected numeric {order}, got {value!r}") from exc
            if not parsed.is_finite():
                raise ValueError(f"{path.name}: expected finite {order}, got {value!r}")
            return parsed
        records.sort(key=number, reverse=True)
    return Table(spec["title"], list(columns.values()),
                 [[r[k] for k in columns] for r in records], spec.get("note", ""), path.name)


def load_report(path):
    spec = json.loads(path.read_text(encoding="utf-8-sig"))
    settings = spec["settings"]
    if not isinstance(settings, dict) or not settings:
        raise ValueError("settings must contain the measured run conditions")
    tables = [load_table(path.parent, item) for item in spec["tables"]]
    if not tables:
        raise ValueError("tables must contain at least one result table")
    rows = [[k, "未记录" if v is None else str(v)] for k, v in settings.items()]
    tables.append(Table("测试设置", ["项目", "本次设置"], rows, "", ""))
    return spec["title"], spec["result"], tables


def write_markdown(path, title, result, tables):
    def row(values):
        cells = []
        for value in values:
            cell = re.sub(r"([\\|`*_\[\]~])", r"\\\1", escape(value, quote=False))
            cells.append("<br>".join(cell.splitlines()))
        return "| " + " | ".join(cells) + " |"

    lines = ["# " + title, "", result]
    for table in tables:
        lines.extend(["", "## " + table.title, "", row(table.headers),
                      row(["---"] * len(table.headers))])
        lines.extend(row(values) for values in table.rows)
        if table.note:
            lines.extend(["", table.note])
        if table.source:
            lines.extend(["", "数据文件　" + table.source])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_word(path, title, result, tables):
    from docx import Document
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Mm, Pt, RGBColor

    document = Document()
    document.core_properties.title = title
    sec = document.sections[0]
    sec.page_width, sec.page_height = Mm(210), Mm(297)
    sec.left_margin = sec.right_margin = Mm(20)
    for name in ("Normal", "Title", "Heading 1"):
        style = document.styles[name]
        style.font.name = "Calibri"
        style.element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "等线")
    document.styles["Normal"].font.size = Pt(10.5)
    document.add_heading(title, level=0)
    document.add_paragraph(result)
    for data in tables:
        document.add_heading(data.title, level=1)
        table = document.add_table(rows=0, cols=len(data.headers))
        table.style = "Light Shading Accent 1"
        table.autofit = False
        # Allow space for operator names and descriptions, including CJK glyphs.
        widths = []
        for values in zip(data.headers, *data.rows):
            longest = max(sum(2 if unicodedata.east_asian_width(c) in ("F", "W") else 1
                              for c in text) for text in values)
            widths.append(min(48, max(10, longest + 2)))
        for column, width in zip(table.columns, widths):
            column.width = Mm(170 * width / sum(widths))
        header = table.add_row()
        header._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for cell, text in zip(header.cells, data.headers):
            cell.text = text
        for values in data.rows:
            for cell, value in zip(table.add_row().cells, values):
                cell.text = value
        if data.note:
            document.add_paragraph(data.note)
        if data.source:
            run = document.add_paragraph().add_run("数据文件　" + data.source)
            run.font.size = Pt(9)
            run.font.color.rgb = RGBColor.from_string("54677A")
    document.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path, help="UTF-8 report JSON; CSV paths are relative to it")
    parser.add_argument("--output", type=Path, required=True, help="output .docx or .md")
    args = parser.parse_args()
    suffix = args.output.suffix.lower()
    if suffix not in (".docx", ".md"):
        parser.error("--output must end in .docx or .md")
    try:
        report = load_report(args.spec)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=args.output.parent, suffix=suffix, delete=False) as tmp:
            temporary = Path(tmp.name)
        try:
            writer = write_word if suffix == ".docx" else write_markdown
            writer(temporary, *report)
            temporary.replace(args.output)
        finally:
            temporary.unlink(missing_ok=True)
    except ModuleNotFoundError as exc:
        if exc.name != "docx":
            raise
        parser.exit(1, "Word output requires python-docx. Install it with python -m pip install python-docx\n")
    except (OSError, KeyError, ValueError, TypeError, csv.Error) as exc:
        parser.exit(1, f"Cannot write report: {exc}\n")


if __name__ == "__main__":
    main()
