import hashlib
import json
import sys

import pytest
import xlwt
from openpyxl import load_workbook

from preprocessing import EXCLUDED_DOMAINS, clean, clean_file
from preprocessing.cli import main


def export_xls(tmp_path, rows, extra_sheet=False):
    path = tmp_path / "raw.xls"
    workbook = xlwt.Workbook()
    sheet = workbook.add_sheet("原工单")
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            sheet.write(i, j, value)
    if extra_sheet:
        workbook.add_sheet("另一批工单")
    workbook.save(str(path))
    return path


HEADER = ("标题", "工单号", "附加字段", "工单描述")
TICKET = ("=字面标题", "00042", 7, "  【工单号：宽带】补卡\r\n保留原文  ")


def install_review(monkeypatch, source, excluded):
    path = source.with_name("reviewed_exclusions.json")
    path.write_text(json.dumps({
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "excluded": dict(zip(EXCLUDED_DOMAINS, excluded, strict=True)),
    }), encoding="utf-8")
    monkeypatch.setattr(clean, "REVIEWED_EXCLUSIONS", path)


def test_review_uses_first_pass_positions_only_for_exact_source(tmp_path, monkeypatch):
    duplicate = ("同一内容", "B", 1, "补卡")
    rows = [HEADER, ("样例", "A", "", "充值"), duplicate, duplicate,
            ("样例", "C", "", "光猫故障"), TICKET, ("末条", "D", "", "套餐")]
    source = export_xls(tmp_path, rows)
    install_review(monkeypatch, source, ([4], [1], [3]))
    output = tmp_path / "clean.xlsx"
    result = clean_file(source, output)
    assert (result.total, result.kept) == (6, 1)
    assert result.excluded == {"集团/政企": 1, "家庭宽带/固网": 2, "缴费/账务/发票": 2}
    book = load_workbook(output)
    assert list(book.active.values) == [HEADER, duplicate]
    book.close()
    assert clean_file(source, output, check=True) == result

    # Same path, row count and decisions, different source bytes.
    rows[-1] = ("末条", "D", "改动", "套餐")
    export_xls(tmp_path, rows)
    assert clean_file(source, output, force=True).kept == 4


@pytest.mark.parametrize("excluded", [
    ([1, 1], [], []), ([1], [1], []), ([0], [], []),
    ([], [-1], []), ([], [], [2]), ([True], [], []), ([1.0], [], []),
])
def test_invalid_review_does_not_replace_output(tmp_path, monkeypatch, excluded):
    source = export_xls(tmp_path, [HEADER, ("样例", "A", "", "充值"), TICKET])
    install_review(monkeypatch, source, excluded)
    output = tmp_path / "clean.xlsx"
    output.write_bytes(b"previous")
    with pytest.raises(ValueError, match="排除清单"):
        clean_file(source, output, force=True)
    assert output.read_bytes() == b"previous"


def test_keep_original_rows_order_text_and_duplicates(tmp_path):
    keep = [TICKET, ("#N/A", "00002", "", "****"), TICKET, ("待补充", "00033", "", "")]
    source = export_xls(tmp_path, [
        HEADER, keep[0], ("样例", "EVENT_DICT01", "", "套餐"), keep[1],
        ("样例", "B", "", "光猫故障"), keep[2], ("样例", "C", "", "充值"), keep[3],
    ])
    original = source.read_bytes()
    output = tmp_path / "sub" / "clean.xlsx"
    result = clean_file(source, output)
    assert (result.total, result.kept, result.removed) == (7, 4, 3)
    assert result.excluded == {"集团/政企": 1, "家庭宽带/固网": 1, "缴费/账务/发票": 1}
    book = load_workbook(output)
    assert book.sheetnames == ["原工单"]
    sheet = book.active
    assert sheet["A2"].data_type == sheet["A3"].data_type == "s"
    def comparable(row):
        return tuple(v.replace("\r\n", "\n") if isinstance(v, str)
                     else "" if v is None else v for v in row)

    for row, expected in zip(sheet.values, [HEADER, *keep], strict=True):
        assert comparable(row) == comparable(expected)
    book.close()
    saved = output.read_bytes()
    assert clean_file(source, output, check=True) == result
    assert output.read_bytes() == saved
    assert source.read_bytes() == original


@pytest.mark.parametrize("cell", ["A2", "D2", "C2"])
def test_check_rejects_modified_contents_and_force_restores(tmp_path, cell):
    source = export_xls(tmp_path, [HEADER, TICKET])
    target = tmp_path / "test.xlsx"
    clean_file(source, target)
    book = load_workbook(target)
    book.active[cell] = "改动"
    book.save(target)
    book.close()
    with pytest.raises(ValueError, match="不一致"):
        clean_file(source, target, check=True)
    with pytest.raises(FileExistsError):
        clean_file(source, target)
    clean_file(source, target, force=True)
    assert clean_file(source, target, check=True).kept == 1


@pytest.mark.parametrize("headers, extra", [
    (("工单号", "工单描述"), False),
    (("工单号", "标题", "工单描述", "标题"), False),
    (HEADER, True),
])
def test_invalid_source_leaves_target_untouched(tmp_path, headers, extra):
    source = export_xls(tmp_path, [headers], extra)
    target = tmp_path / "clean.xlsx"
    target.write_bytes(b"previous")
    with pytest.raises(ValueError):
        clean_file(source, target, force=True)
    assert target.read_bytes() == b"previous"


def test_cli_all_excluded_keeps_only_header(tmp_path, monkeypatch, capsys):
    source = export_xls(tmp_path, [HEADER, ("标题内容", "001", "", "固话停机")])
    monkeypatch.setattr(sys, "argv", ["ticket-clean", "--input", str(source)])
    main()
    output = tmp_path / "ticket-data-clean.xlsx"
    assert clean_file(source, output, check=True).kept == 0
    log = capsys.readouterr().out
    assert "保留 0 条" in log
    assert "标题内容" not in log and "固话停机" not in log
