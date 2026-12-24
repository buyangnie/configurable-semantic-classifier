"""Compare all final domains with the original ticket-route run, without its ZIP."""

import hashlib
from pathlib import Path

import xlrd

from preprocessing import resolve_domain


SOURCE = Path(__file__).resolve().parents[2] / "data" / "ticket-data-raw.xls"
SOURCE_SHA256 = "734e492f8734e1824ee4f85f0341e2cbe6006e3e7104cdc89d748bb0e915c3ff"
DOMAINS_SHA256 = "ba446f0db25034e0f50ab0c7d5c8119aa50924f519ae515e7772aa44e4e90c27"


def main():
    if not SOURCE.is_file() or hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise SystemExit("未找到基准批次或文件内容已变更。其他批次请使用 ticket-clean --check。")
    with xlrd.open_workbook(str(SOURCE), on_demand=True) as book:
        sheet = book.sheet_by_index(0)
        domains = [
            resolve_domain(sheet.cell_value(i, 0), sheet.cell_value(i, 1), sheet.cell_value(i, 10))
            for i in range(1, sheet.nrows)
        ]
    digest = hashlib.sha256("\n".join(domains).encode("utf-8")).hexdigest()
    if digest != DOMAINS_SHA256:
        raise SystemExit("业务对象序列与杜明原脚本不一致，请检查规则版本及判定顺序。")
    print(f"{len(domains):,} 条工单的业务对象序列与杜明原脚本一致")


if __name__ == "__main__":
    main()
