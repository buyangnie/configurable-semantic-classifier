import io

import pytest
from openpyxl import load_workbook

from annotation_workbench.data import ProjectPaths
from annotation_workbench.store import WorkbenchStore


def test_real_test_set_matches_excel(real_tickets, real_taxonomy):
    assert len(real_tickets) == 1961
    assert len({t["id"] for t in real_tickets}) == 1961
    assert len(real_taxonomy["level1_list"]) == 33
    assert len(real_taxonomy["level2_labels"]) == 243
    assert all(t["ai_level1"] and t["ai_level2"] for t in real_tickets)
    for t in real_tickets:
        expected_l1 = real_taxonomy["level_map"].get(t["ai_level2"])
        assert expected_l1 == t["ai_level1"]


def test_metrics_and_filters_by_base(tmp_path, toy_data):
    tickets, taxonomy = toy_data
    store = WorkbenchStore(tmp_path / "wb.db", tickets, taxonomy)
    # T1: AI=B1, model top1=A1, B1 also in ranked #2 -> top1 miss, top5/10 hit, l1 miss
    store.save_prediction_ok("T1", {
        "choice_level2": "A1", "choice_level1": "A", "ranked_labels": ["A1", "B1"],
        "model_call_ms": 1200.0, "attempts": 1, "model": "m",
    })
    # T2: AI=A1, model top1=A1 -> all hit
    store.save_prediction_ok("T2", {
        "choice_level2": "A1", "choice_level1": "A", "ranked_labels": ["A1"],
        "model_call_ms": 1000.0, "attempts": 1, "model": "m",
    })
    store.save_prediction_error("T3", "timeout")

    m = store.metrics(base="ai_only")
    assert m["counts"]["total"] == 4
    assert m["counts"]["predicted_ok"] == 2
    assert m["counts"]["predicted_failed"] == 1
    assert m["counts"]["unpredicted"] == 1
    assert m["counts"]["scored"] == 2
    assert m["rates"]["top1"] == 50.0
    assert m["rates"]["top5"] == 100.0
    assert m["rates"]["top10"] == 100.0
    assert m["rates"]["level1_top1"] == 50.0
    assert m["filter_counts"]["top1_mismatch"] == 1
    assert m["filter_counts"]["top5_mismatch"] == 0
    assert m["filter_counts"]["top10_mismatch"] == 0
    assert m["filter_counts"]["failed"] == 1
    assert m["filter_counts"]["unpredicted"] == 1

    assert [r["id"] for r in store.list_tickets(filter_name="top1_mismatch")["items"]] == ["T1"]
    assert [r["id"] for r in store.list_tickets(filter_name="failed")["items"]] == ["T3"]
    assert [r["id"] for r in store.list_tickets(filter_name="unpredicted")["items"]] == ["T4"]

    # Human annotation: T1 labeled A1 (changes AI from B1 -> A1), T4 labeled A2 (= AI, no prediction)
    store.annotate("T1", "A1")
    store.annotate("T4", "A2")
    with pytest.raises(ValueError):
        store.annotate("T1", "不存在的分类")

    m_h = store.metrics(base="human_first")
    # T1 now hits top1 (A1 == A1), T2 hits -> 2/2
    assert m_h["rates"]["top1"] == 100.0
    assert m_h["counts"]["human_labeled"] == 2
    assert m_h["counts"]["human_changed"] == 1

    # human_only: only T1 has both human label and ok prediction -> scored=1, total=2
    m_ho = store.metrics(base="human_only")
    assert m_ho["counts"]["scored"] == 1
    assert m_ho["counts"]["total"] == 4
    assert m_ho["rates"]["top1"] == 100.0

    # level1 auto-derived when level2 given
    store.annotate("T1", "B1")
    detail = store.get_ticket("T1")
    assert detail["human"]["level1"] == "B"
    assert store.get_ticket("T1")["hit"]["top1"] is False

    store.annotate("T1", None, clear=True)
    assert store.get_ticket("T1")["human"] is None

    # level1/level2 filters are on AI labels
    assert store.list_tickets(level1="B")["total"] == 1
    assert store.list_tickets(level2="A1")["total"] == 1
    assert store.list_tickets(q="标题2")["total"] == 1

    # neighbors
    nb = store.neighbor_ids("T2", base="ai_only")
    assert nb == {"prev_id": "T1", "next_id": "T3", "index": 2, "total": 4}

    # persistence across store reload
    reopened = WorkbenchStore(tmp_path / "wb.db", tickets, taxonomy)
    assert reopened.get_ticket("T4")["human"]["level2"] == "A2"
    assert reopened.get_ticket("T1")["pred"]["status"] == "ok"


def test_import_jsonl_and_export(tmp_path, toy_data):
    tickets, taxonomy = toy_data
    store = WorkbenchStore(tmp_path / "wb.db", tickets, taxonomy)
    lines = [
        '{"id": "T1", "choice_level2": "A1", "choice_level1": "A", "ranked_labels": ["A1", "BAD_LABEL", "A2"]}',
        '{"id": "UNKNOWN", "choice_level2": "A1", "ranked_labels": ["A1"]}',
        'not json',
    ]
    res = store.import_jsonl("\n".join(lines))
    assert res == {"imported": 1, "skipped_unknown": 1, "invalid_lines": 1}
    pred = store.get_ticket("T1")["pred"]
    assert pred["ranked"] == ["A1", "A2"]

    data = store.export_xlsx(base="ai_only")
    wb = load_workbook(io.BytesIO(data))
    ws = wb.active
    assert ws.max_row == 5
    assert ws["B2"].value == "T1"
    assert ws["M2"].value == "A1"


def test_real_excel_default_paths_exist():
    paths = ProjectPaths()
    assert paths.excel_path.exists()
    assert paths.test_jsonl_path.exists()
    assert paths.rules_path.exists()
