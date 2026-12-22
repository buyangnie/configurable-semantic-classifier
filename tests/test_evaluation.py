import pytest

from semantic_classifier.evaluation import read_cases


def test_xlsx_blank_label_updates_history_but_is_not_scored(tmp_path):
    excel = pytest.importorskip("openpyxl")
    book = excel.Workbook()
    sheet = book.active
    sheet.title = "单轮"
    sheet.append(["语料", "预期意图"])
    sheet.append(["plain", "A"])
    sheet.append(["next", "B"])
    turns = book.create_sheet("多轮")
    turns.append(["语料", "预期意图"])
    turns.append(["context", None])
    turns.append(["again", "A"])
    turns.append([None, None])
    turns.append(["again", "B"])
    path = tmp_path / "cases.xlsx"
    book.save(path)
    cases = list(read_cases(path))
    assert [(c.id, c.text, c.history, c.expected) for c in cases] == [
        ("S2", "plain", (), "A"),
        ("S3", "next", (), "B"),
        ("M3", "again", ("context",), "A"),
        ("M5", "again", (), "B"),
    ]
