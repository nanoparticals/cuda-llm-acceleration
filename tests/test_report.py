import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from docx import Document


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "write_test_report.py"


class TestReport(unittest.TestCase):
    def test_numeric_sort_original_precision_and_measured_zero_in_both_formats(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "ops.csv").write_text(
                "op,total\nview,0\na|b,2.010\nconv,10.000\n", encoding="utf-8-sig")
            spec = {"title": "设备计时", "result": "各算子按累计耗时排序。",
                    "settings": {"预热次数": 0, "后端版本": None},
                    "tables": [{"title": "算子", "csv": "ops.csv", "sort_desc": "total",
                                "columns": {"op": "名称", "total": "耗时（µs）"}}]}
            path = root / "report.json"
            path.write_text(json.dumps(spec), encoding="utf-8")
            for extension in (".docx", ".md"):
                subprocess.run([sys.executable, SCRIPT, path, "--output", root / ("out" + extension)],
                               check=True)
            tables = Document(root / "out.docx").tables
            self.assertEqual([[c.text for c in r.cells] for r in tables[0].rows[1:]],
                             [["conv", "10.000"], ["a|b", "2.010"], ["view", "0"]])
            self.assertEqual([r.cells[1].text for r in tables[1].rows[1:]], ["0", "未记录"])
            md = (root / "out.md").read_text(encoding="utf-8")
            self.assertLess(md.index("conv | 10.000"), md.index(r"a\|b | 2.010"))
            self.assertIn("view | 0", md)
