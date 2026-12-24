import copy
import json

import pytest

from engine_llm.dataset import load_cases, select_cases
from engine_llm.errors import OutputParseError
from engine_llm.prompts import (
    RETRY_FEEDBACK,
    build_system_prompt,
    build_user_prompt,
    parse_label,
    parse_ranked_labels,
    prompt_fingerprint,
)
from engine_llm.rules import load_rules


@pytest.mark.parametrize(
    "text, expected",
    [
        ('{"label": "甲类异常"}', "甲类异常"),
        ('  ```json\n{"label": "乙类办理"}\n```  ', "乙类办理"),
        ('分析过程：先看 {foo} 再决定。\n最终答案：{"label": "others", "reason": "缺信息"} 以上。', "others"),
        ('{"result": {"a": [1, 2]}, "label": "其他乙项"} trailing', "其他乙项"),
        ('前言 {"broken": \n```json {"label": "乙类办理"}```', "乙类办理"),
    ],
)
def test_parse_label_accepts_wrapped_json(text, expected, rules):
    assert parse_label(text, rules.labels) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "没有任何 JSON",
        "[]",
        "[1, 2]",
        '{"label": "不在列表里的标签"}',
        '{"label": "redirect_to_human"}',
        '{"label": "甲类异常", }',
        '{"label": 123}',
        '{"label": ""}',
        '{"foo": "甲类异常"}',
        '{"label": ["甲类异常"]}',
        '{"broken": ',
    ],
)
def test_parse_label_rejects_invalid_outputs(text, rules):
    with pytest.raises(OutputParseError):
        parse_label(text, rules.labels)


def test_parse_label_takes_first_json_object_even_if_invalid_label(rules):
    text = '{"label": "错标签"} then {"label": "甲类异常"}'
    with pytest.raises(OutputParseError):
        parse_label(text, rules.labels)


def test_prompt_modes_and_privacy(rules, dataset_dir):
    cases = load_cases(dataset_dir, "test", label_levels=rules.level_map)
    case = cases[0]
    full = build_system_prompt(rules, "full")
    compact = build_system_prompt(rules, "compact")
    user = build_user_prompt(case)

    for label in rules.labels:
        assert label in full
        assert label in compact
    for field_text in ("甲类异常纳入条件甲", "甲类异常排除条件乙", "甲类异常样例丙"):
        assert field_text in full
        assert field_text not in compact
    assert "全局规则正文示例甲" in full
    assert "全局规则正文示例甲" not in compact
    assert '"labels"' in full
    assert '"labels"' in compact
    # v3：输出契约与首选裁决纪律放在候选列表之后，靠近用户消息
    assert full.index("## 输出契约") > full.rindex(f"### {len(rules.labels)}.")
    assert compact.index("## 输出契约") > compact.rindex(f"{len(rules.labels)}. ")
    assert "labels[0]" in full
    assert "redirect_to_human" not in rules.labels

    assert user == f"工单标题：{case.title}\n工单描述：{case.description}"
    for prompt in (full, compact, user):
        assert "CANARY_META_DISPATCH_7788" not in prompt
        assert "CANARY_CHANNEL_9911" not in prompt
        assert "CANARY_INPUT_EXTRA_5544" not in prompt

    with pytest.raises(ValueError):
        build_system_prompt(rules, "tiny")

    head1 = build_system_prompt(rules, "head1")
    assert head1.startswith(full.split("\n\n## 输出契约")[0])
    assert "## 头部高频易混场景边界复核" in head1
    assert head1.index("## 头部高频易混场景边界复核") < head1.rindex("## 输出契约与首选裁决规则")
    assert prompt_fingerprint(rules, "head1")["prompt_sha256"] != prompt_fingerprint(rules, "full")["prompt_sha256"]


def test_real_rules_frozen_full_hash_unchanged():
    from pathlib import Path

    real_rules_path = Path(__file__).resolve().parents[1] / "config" / "rules.json"
    real_rules = load_rules(real_rules_path)
    fp_full = prompt_fingerprint(real_rules, "full")
    assert fp_full["prompt_sha256"] == "1b2de7f9e3117ab968ad3e7ce01bf4245c22f19c9ccc48f7fec38cf0c278ddbe"
    assert fp_full["prompt_version"] == "3"


def test_prompt_fingerprint_stable_and_sensitive(rules, mutable_rules_doc, monkeypatch):
    fp1 = prompt_fingerprint(rules, "full")
    fp2 = prompt_fingerprint(rules, "full")
    assert fp1 == fp2
    assert prompt_fingerprint(rules, "compact")["prompt_sha256"] != fp1["prompt_sha256"]

    mutable_rules_doc["intent"]["global_rules"][0]["text"] = "修改后的全局规则"
    changed = load_rules(mutable_rules_doc)
    assert prompt_fingerprint(changed, "full")["prompt_sha256"] != fp1["prompt_sha256"]

    monkeypatch.setattr("engine_llm.prompts.RETRY_FEEDBACK", RETRY_FEEDBACK + "变更")
    assert prompt_fingerprint(rules, "full")["prompt_sha256"] != fp1["prompt_sha256"]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d["intent"]["options"].append(copy.deepcopy(d["intent"]["options"][0])),
        lambda d: d["label_meta"].pop("others"),
        lambda d: d["label_meta"].update({"多余标签": {"level1": "x", "type": "specific"}}),
        lambda d: d["intent"]["options"][0].update({"name": "redirect_to_human"}),
        lambda d: d["intent"]["options"][0].pop("definition"),
        lambda d: d["intent"].update({"global_rules": [{"id": "G1"}]}),
        lambda d: d.update({"intent": []}),
    ],
)
def test_rules_validation_rejects_bad_specs(mutable_rules_doc, mutate):
    mutate(mutable_rules_doc)
    with pytest.raises(ValueError):
        load_rules(mutable_rules_doc)


def test_rules_allow_different_id_and_name(mutable_rules_doc):
    mutable_rules_doc["intent"]["options"][0]["id"] = "CODE-1"
    r = load_rules(mutable_rules_doc)
    assert r.labels[0] == "甲类异常"
    assert r.level_map["甲类异常"] == "业务甲"
    assert r.fallbacks == ("others",)


def test_dataset_loading_and_sampling(dataset_dir, rules):
    with pytest.raises(ValueError):
        load_cases(dataset_dir, "bad/name", label_levels=rules.level_map)

    cases = load_cases(dataset_dir, "train", label_levels=rules.level_map)
    assert len(cases) == 12
    selected1 = select_cases(cases, 5, seed=7)
    selected2 = select_cases(cases, 5, seed=7)
    assert selected1 == selected2
    positions = [cases.index(c) for c in selected1]
    assert positions == sorted(positions)
    assert select_cases(cases, 99, seed=1) == cases
    with pytest.raises(ValueError):
        select_cases(cases, 0)

    import json
    from pathlib import Path

    bad_path = Path(dataset_dir) / "bad.jsonl"
    row = {
        "id": "dup",
        "input": {"title": "t", "description": "d"},
        "label": {"level1": "错误一级", "level2": "甲类异常"},
    }
    bad_path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="level1"):
        load_cases(dataset_dir, "bad", label_levels=rules.level_map)


def test_parse_ranked_labels_dedup_and_truncate(rules):
    pool = list(rules.labels)
    assert len(pool) == 4
    # 用合法候选构造 12 项（含重复），验证先全量校验白名单、去重保序、最多保留 10 项
    valid_pool = [
        "甲类异常", "乙类办理", "其他乙项", "others",
        "甲类异常", "乙类办理", "其他乙项", "others",
        "甲类异常", "乙类办理", "其他乙项", "others",
    ]
    text = json.dumps({"labels": valid_pool}, ensure_ascii=False)
    # 合成规则只有 4 个合法标签，去重后为 4 个
    assert parse_ranked_labels(text, rules.labels) == pool

    big_pool = [f"L{i}" for i in range(15)]
    text12 = json.dumps({"labels": big_pool[:12]}, ensure_ascii=False)
    assert parse_ranked_labels(text12, big_pool) == big_pool[:10]

    dup_mid = json.dumps({"labels": ["L0", "L0", "L1", "L2", "L1", "L3"]}, ensure_ascii=False)
    assert parse_ranked_labels(dup_mid, big_pool) == ["L0", "L1", "L2", "L3"]


def test_parse_ranked_labels_wrapped_and_invalid(rules):
    fenced = '```json\n{"labels": ["others", "甲类异常"]}\n```'
    assert parse_ranked_labels(fenced, rules.labels) == ["others", "甲类异常"]

    for bad in (
        '{"labels": []}',
        '{"labels": "甲类异常"}',
        '{"labels": [123]}',
        '{"labels": ["甲类异常", "非法标签"]}',
        '{"labels": ["redirect_to_human"]}',
        '{"labels": [] , "label": "甲类异常"}',
        '{"label": "甲类异常"}',
        '{"labels": ["甲类异常"], "bad": [}',
    ):
        with pytest.raises(OutputParseError):
            parse_ranked_labels(bad, rules.labels)

    # 即使非法标签出现在第 10 项之后，也拒绝整次输出
    eleven_plus_bad = ["甲类异常", "乙类办理", "其他乙项", "others"] * 3 + ["非法尾巴"]
    text = json.dumps({"labels": eleven_plus_bad}, ensure_ascii=False)
    with pytest.raises(OutputParseError):
        parse_ranked_labels(text, rules.labels)
