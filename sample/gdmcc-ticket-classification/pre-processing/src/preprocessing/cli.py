"""Command-line interface for the local ticket export."""

import argparse
from pathlib import Path
from zipfile import BadZipFile

from xlrd.biffh import XLRDError

from .clean import clean_file

DEFAULT_SOURCE = Path(__file__).resolve().parents[3] / "data" / "ticket-data-raw.xls"


def main() -> None:
    parser = argparse.ArgumentParser(description="按杜明业务对象规则过滤原始工单，只删除排除项整行")
    parser.add_argument("--input", type=Path, default=DEFAULT_SOURCE, help="原始工单 .xls")
    parser.add_argument("--output", type=Path, help="默认在输入目录生成 ticket-data-clean.xlsx")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="只读核对现有结果的表头、行序及全部单元格")
    mode.add_argument("--force", action="store_true", help="核验新结果后替换已有输出")
    args = parser.parse_args()
    target = args.output or args.input.with_name("ticket-data-clean.xlsx")
    try:
        result = clean_file(args.input, target, check=args.check, force=args.force)
    except (OSError, ValueError, XLRDError, BadZipFile) as exc:
        parser.exit(1, f"处理失败：{exc}\n")
    print(f"原始 {result.total:,} 条，排除 {result.removed:,} 条，保留 {result.kept:,} 条")
    for domain, count in result.excluded.items():
        print(f"  {domain}  {count:,}")
    action = "核验通过" if args.check else "已生成并核验"
    print(f"{action}  {target}")
