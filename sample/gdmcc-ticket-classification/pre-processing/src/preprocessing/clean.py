"""Filter a single-sheet .xls export, preserving the retained cells and their order."""

import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass
from importlib.resources import files
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory

import xlrd
from openpyxl import Workbook, load_workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.utils import get_column_letter

from .domain import EXCLUDED_DOMAINS, resolve_domain

REQUIRED = ("工单号", "标题", "工单描述")
REVIEWED_EXCLUSIONS = files(__package__).joinpath("reviewed_exclusions.json")
COLUMN_WIDTHS = {
    "工单号": 39, "标题": 62, "工单类型": 15, "提交人": 16, "提交人所属组织": 34,
    "当前处理人/组": 24, "当前处理人所属组织": 34, "当前流程任务": 18,
    "到达时间": 23, "系统类型": 25, "工单描述": 102, "建单时间": 23,
}


@dataclass(frozen=True)
class Summary:
    total: int
    kept: int
    excluded: dict[str, int]

    @property
    def removed(self) -> int:
        return self.total - self.kept


def _reviewed_exclusions(source_sha256: str, retained: int) -> dict[int, str]:
    review = json.loads(REVIEWED_EXCLUSIONS.read_text(encoding="utf-8"))
    if not isinstance(review, dict) or not isinstance(review.get("source_sha256"), str):
        raise ValueError("排除清单缺少原表 SHA-256")
    if review["source_sha256"] != source_sha256:
        return {}

    groups = review.get("excluded")
    if not isinstance(groups, dict) or groups.keys() != set(EXCLUDED_DOMAINS):
        raise ValueError("排除清单的业务域与原判规则不一致")
    reviewed = {}
    for domain, positions in groups.items():
        if not isinstance(positions, list):
            raise ValueError(f"排除清单中“{domain}”的序号必须为数组")
        for position in positions:
            if type(position) is not int or not 1 <= position <= retained:
                raise ValueError(f"排除清单序号必须为 1 至 {retained} 的整数")
            if position in reviewed:
                raise ValueError(f"排除清单序号重复：{position}")
            reviewed[position] = domain
    return reviewed


def _select(sheet, source_sha256: str) -> tuple[list[int], Summary]:
    if not sheet.nrows:
        raise ValueError("输入表为空，找不到表头")
    headers = sheet.row_values(0)
    for name in REQUIRED:
        if headers.count(name) != 1:
            raise ValueError(f"表头必须包含唯一的“{name}”列")
    columns = [headers.index(name) for name in REQUIRED]
    kept = [0]  # the original header
    excluded = Counter()
    for i in range(1, sheet.nrows):
        domain = resolve_domain(*(str(sheet.cell_value(i, c)) for c in columns))
        if domain in EXCLUDED_DOMAINS:
            excluded[domain] += 1
        else:
            kept.append(i)
    # Position 0 is the header. The review numbers only first-pass survivors.
    reviewed = _reviewed_exclusions(source_sha256, len(kept) - 1)
    if reviewed:
        excluded.update(reviewed.values())
        kept = [i for pos, i in enumerate(kept) if pos not in reviewed]
    counts = {domain: excluded[domain] for domain in EXCLUDED_DOMAINS}
    return kept, Summary(sheet.nrows - 1, len(kept) - 1, counts)


def _values(sheet, i):
    """Use original cells, never the stripped text used for domain matching."""
    for cell in sheet.row(i):
        if cell.ctype == xlrd.XL_CELL_DATE:
            yield xlrd.xldate_as_datetime(cell.value, sheet.book.datemode)
        elif cell.ctype == xlrd.XL_CELL_BOOLEAN:
            yield bool(cell.value)
        elif cell.ctype == xlrd.XL_CELL_ERROR:
            raise ValueError(f"原表第 {i + 1} 行含 Excel 错误值")
        else:
            yield cell.value


def _write(sheet, indices: list[int], path: Path) -> None:
    book = Workbook(write_only=True)
    output = book.create_sheet(sheet.name)
    for col, header in enumerate(sheet.row_values(0), start=1):
        output.column_dimensions[get_column_letter(col)].width = COLUMN_WIDTHS.get(header, 20)
    for i in indices:
        cells = []
        for col, value in enumerate(_values(sheet, i), start=1):
            if isinstance(value, str) and len(value) > 32767:
                raise ValueError(f"原表第 {i + 1} 行第 {col} 列超出 Excel 文本长度限制")
            cell = WriteOnlyCell(output, value=value)
            if isinstance(value, str):
                # Literal ticket text may start with '=' or look like an Excel error.
                cell.data_type = "s"
            cells.append(cell)
        output.append(cells)
    book.save(path)


def _comparable(value):
    if value is None:
        return ""
    # The initial Excel export converted Windows line endings to Excel line feeds.
    return value.replace("\r\n", "\n") if isinstance(value, str) else value


def _verify(sheet, indices: list[int], path: Path) -> None:
    book = load_workbook(path, read_only=True, data_only=False)
    try:
        if book.sheetnames != [sheet.name]:
            raise ValueError("输出工作表名称或数量不一致")
        rows = book.worksheets[0].iter_rows()
        for out_row, (index, actual) in enumerate(zip_longest(indices, rows), start=1):
            if index is None or actual is None:
                raise ValueError(f"输出行数不一致，首个差异在第 {out_row} 行")
            if len(actual) != sheet.ncols:
                raise ValueError(f"输出第 {out_row} 行列数不一致")
            for col, (value, cell) in enumerate(zip(_values(sheet, index), actual), start=1):
                if cell.data_type in ("f", "e") or _comparable(cell.value) != _comparable(value):
                    raise ValueError(f"原表第 {index + 1} 行与输出第 {out_row} 行第 {col} 列不一致")
    finally:
        book.close()


def clean_file(source: str | Path, output: str | Path, *, check: bool = False,
               force: bool = False) -> Summary:
    """Write and verify a filtered workbook, or only verify an existing workbook."""
    source, output = Path(source), Path(output)
    if check and force:
        raise ValueError("check 与 force 不能同时使用")
    if source.suffix.lower() != ".xls" or output.suffix.lower() != ".xlsx":
        raise ValueError("输入须为原始 .xls，输出须为 .xlsx")
    if output.exists() and source.samefile(output):
        raise ValueError("输入和输出不能指向同一文件")
    if not check and output.exists() and not force:
        raise FileExistsError(f"{output} 已存在。可用 --check 核验，或用 --force 重新生成")
    if check and not output.is_file():
        raise FileNotFoundError(f"待核验文件不存在：{output}")

    # Hash the same bytes xlrd parses, even if the path changes during a run.
    data = source.read_bytes()
    with xlrd.open_workbook(file_contents=data, on_demand=True) as book:
        if book.nsheets != 1:
            raise ValueError("原始导出应只有一个工作表，避免漏掉其他工作表")
        sheet = book.sheet_by_index(0)
        indices, summary = _select(sheet, hashlib.sha256(data).hexdigest())
        if check:
            _verify(sheet, indices, output)
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=output.parent) as tmp:
                staged = Path(tmp) / output.name
                _write(sheet, indices, staged)
                _verify(sheet, indices, staged)
                if force:
                    os.replace(staged, output)
                else:
                    # Publish atomically without overwriting a concurrent run.
                    os.link(staged, output)
        return summary
