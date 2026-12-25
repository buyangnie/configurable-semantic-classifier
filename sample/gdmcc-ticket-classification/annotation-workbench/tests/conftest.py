import pytest

from annotation_workbench.data import ProjectPaths, load_taxonomy, load_tickets


@pytest.fixture(scope="session")
def real_taxonomy():
    return load_taxonomy(ProjectPaths().rules_path)


@pytest.fixture(scope="session")
def real_tickets():
    return load_tickets(ProjectPaths().excel_path, ProjectPaths().test_jsonl_path)


@pytest.fixture
def toy_data():
    taxonomy = {
        "level1_list": ["A", "B"],
        "tree": {"A": ["A1", "A2"], "B": ["B1"]},
        "level2_labels": ["A1", "A2", "B1"],
        "level_map": {"A1": "A", "A2": "A", "B1": "B"},
    }
    tickets = [
        {
            "id": f"T{i}",
            "ai_level1": l1,
            "ai_level2": l2,
            "title": f"标题{i}",
            "description": f"描述{i}",
            "model_title": f"标题{i}",
            "model_description": f"描述{i}",
            "fields": {"工单号": f"T{i}", "标题": f"标题{i}", "系统类型": "CRM系统"},
        }
        for i, (l1, l2) in enumerate([("B", "B1"), ("A", "A1"), ("A", "A2"), ("A", "A2")], 1)
    ]
    return tickets, taxonomy
