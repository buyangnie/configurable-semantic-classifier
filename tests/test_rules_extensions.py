import copy
import json

import pytest

from semantic_classifier import Classifier


def minimal_spec():
    return {
        "instructions": "Choose one.",
        "options": [
            {"id": "A", "name": "Alpha", "definition": "Alpha meaning"},
            {"id": "B", "name": "Beta", "definition": "Beta meaning"},
        ],
    }


def test_omitted_extensions_keep_identical_payload_and_signature():
    data = minimal_spec()
    empty_global = minimal_spec()
    empty_global["global_rules"] = []
    empty_meta = minimal_spec()
    empty_meta["label_meta"] = {}
    c1, c2, c3 = Classifier(data), Classifier(empty_global), Classifier(empty_meta)
    assert c1.request("hi") == c2.request("hi") == c3.request("hi")
    assert c1.signature == c2.signature == c3.signature
    assert c1.label_meta == {}


def test_global_rules_render_into_instructions_in_order():
    spec = minimal_spec()
    spec["global_rules"] = [
        {
            "id": "G01",
            "title": "分类依据",
            "text": "以正文事实为主。",
            "examples": ["示例一", "示例二"],
        },
        {"title": "单一诉求", "text": "只选一个主类。"},
        {"text": "信息不足选兜底。"},
    ]
    original = copy.deepcopy(spec)
    classifier = Classifier(spec)
    question = classifier.request("工单")["questions"]["question"]
    assert question["instructions"] == (
        "Choose one.\n"
        "G01 分类依据 以正文事实为主。 E.g. 示例一 E.g. 示例二\n"
        "单一诉求 只选一个主类。\n"
        "信息不足选兜底。"
    )
    assert set(question) == {"type", "instructions", "criteria"}
    assert question["criteria"]["Alpha"] == "Alpha meaning"
    assert spec == original


@pytest.mark.parametrize(
    "global_rules",
    [
        "not a list",
        {"text": "dict instead of list"},
        ["string item"],
        [{"title": "missing text"}],
        [{"text": "   "}],
        [{"text": "ok", "extra": 1}],
        [{"id": "G1", "text": "one"}, {"id": "G1", "text": "two"}],
        [{"id": " "}],
        [{"text": "ok", "examples": "not a list"}],
        [{"text": "ok", "examples": ["ok", ""]}],
    ],
)
def test_invalid_global_rules_fail_before_network(global_rules):
    spec = minimal_spec()
    spec["global_rules"] = global_rules
    with pytest.raises(ValueError):
        Classifier(spec)


def test_label_meta_is_local_only_immutable_and_affects_signature():
    plain = Classifier(minimal_spec())
    spec = minimal_spec()
    spec["label_meta"] = {
        "A": {"level1": "SECRET_PARENT_A", "nested": [1, 2]},
        "B": {"level1": "SECRET_PARENT_B"},
    }
    classifier = Classifier(spec)
    wire = json.dumps(classifier.request("hi"), ensure_ascii=False)
    assert "SECRET_PARENT" not in wire and "label_meta" not in wire
    assert classifier.labels == ("A", "B")
    assert classifier.label_meta["A"]["level1"] == "SECRET_PARENT_A"
    assert classifier.signature != plain.signature

    fetched = classifier.label_meta
    fetched["A"]["level1"] = "MUTATED"
    fetched["C"] = {}
    assert classifier.label_meta["A"]["level1"] == "SECRET_PARENT_A"
    assert "C" not in classifier.label_meta

    spec["label_meta"] = {
        "B": {"level1": "SECRET_PARENT_B"},
        "A": {"level1": "SECRET_PARENT_A", "nested": [1, 2]},
    }
    assert Classifier(spec).signature == classifier.signature


@pytest.mark.parametrize(
    "bad",
    [
        [],
        None,
        "text",
        {"UNKNOWN": {}},
        {"A": ["not", "object"]},
        {"A": {"bad": float("nan")}},
        {"A": {"bad": {1, 2}}},
    ],
)
def test_label_meta_keys_must_be_label_codes_and_values_json_objects(bad):
    spec = minimal_spec()
    spec["label_meta"] = bad
    with pytest.raises(ValueError):
        Classifier(spec)


def test_mapping_input_matches_file_and_supports_runtime_subsets(tmp_path):
    spec = minimal_spec()
    spec["label_meta"] = {"A": {"level1": "P1"}, "B": {"level1": "P1"}}
    path = tmp_path / "rules.json"
    path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    from_file = Classifier(path)
    from_dict = Classifier(spec)
    assert from_file.request("工单") == from_dict.request("工单")
    assert from_file.signature == from_dict.signature

    options = spec["options"]
    subset_spec = {
        "instructions": spec["instructions"],
        "options": [options[1], options[0]],
    }
    stage = Classifier(subset_spec)
    assert stage.labels == ("B", "A")
    response = {
        "answers": {"question": {"type": "choice", "probabilities": {"Alpha": 0.2, "Beta": 0.8}}}
    }
    assert stage.rank(response).choice == "B"


@pytest.mark.parametrize(
    "bad",
    [
        None,
        ["question"],
        {"priority": {}},
        {"question": {}, "other": {}},
        {"question": {}, "label_meta": {}},
    ],
)
def test_invalid_mapping_input_is_rejected(bad):
    with pytest.raises(ValueError):
        Classifier(bad)
