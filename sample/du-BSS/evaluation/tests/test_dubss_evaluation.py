"""Integration tests for checkpoints, metrics and pairing by case id."""

import json
from pathlib import Path

import pytest
from evaluation.evaluate import main

ROOT = Path(__file__).resolve().parents[2]


def test_resume_skips_success_and_rejects_changed_request(tmp_path, model_server):
    url, replies, requests = model_server
    models = tmp_path / "models.json"
    settings = json.loads((ROOT / "engine-llm/config/models.json").read_text())
    settings["splash"]["base_url"] = url
    models.write_text(json.dumps(settings))
    args = [
        "--run-dir",
        str(tmp_path),
        "--model",
        "qwen4",
        "--models",
        str(models),
        "--split",
        "uat",
        "--limit",
        "1",
    ]
    replies.append(
        {
            "model": "local",
            "usage": {"prompt_tokens": 35, "completion_tokens": 7},
            "choices": [{"message": {"content": '{"labels":["Remaining data"]}'}}],
        }
    )
    assert main(args) == 0
    assert main([*args, "--resume"]) == 0
    assert len(requests) == 1
    row = json.loads((tmp_path / "qwen4/uat/predictions.jsonl").read_text())
    assert row["choice"] == "SI_00077" and "text" not in row
    sample = json.loads((ROOT / "data/uat.jsonl").open().readline())
    assert requests[0][1]["messages"][1] == {"role": "user", "content": sample["text"]}
    settings["splash"]["temperature"] = 0.5
    models.write_text(json.dumps(settings))
    assert main([*args, "--resume"]) == 2
    assert len(requests) == 1


def test_comparison_rejects_incomplete_or_mismatched_pairs(tmp_path, model_server):
    from evaluation.compare import main as compare

    url, replies, _ = model_server
    models = tmp_path / "models.json"
    settings = json.loads((ROOT / "engine-llm/config/models.json").read_text())
    settings["splash"]["base_url"] = url
    models.write_text(json.dumps(settings))
    args = ["--run-dir", str(tmp_path), "--models", str(models), "--limit", "1"]
    for name in ("qwen4", "qwen4-base"):
        replies.extend(
            [
                {
                    "model": "local",
                    "choices": [{"message": {"content": '{"labels":["Remaining data"]}'}}],
                }
            ]
            * 2
        )
        assert main([*args, "--model", name]) == 0
    report_args = ["--run-dir", str(tmp_path), "--models", "qwen4-base", "qwen4"]
    path = tmp_path / "qwen4/uat/predictions.jsonl"
    record = path.read_text()
    for bad in [
        "",
        record * 2,
        record.rstrip(),
        json.dumps({**json.loads(record), "expected": "bad"}) + "\n",
    ]:
        path.write_text(bad)
        assert compare(report_args) == 2
        assert not (tmp_path / "comparison/summary.json").exists()
    path.write_text(record)
    assert compare(report_args) == 0
    assert (tmp_path / "comparison/uat-paired.csv").is_file()
    report = (tmp_path / "comparison/model-comparison.md").read_text()
    assert "91" in report
    assert "Qwen4" in report


def test_development_run_keeps_openings_together_and_excludes_checks():
    from evaluation.records import dataset

    dev = dataset("dev")
    uat = dataset("uat")
    ids = {c.id for c in dev}
    assert len(dev) == 208 and len(uat) == 585
    assert ids < {c.id for c in uat}
    assert not ids.intersection(c.id for c in dataset("checks"))
    openings = {c.text.split("\n")[0].strip().casefold() for c in dev}
    assert not openings.intersection(
        c.text.split("\n")[0].strip().casefold() for c in uat if c.id not in ids
    )


def test_resume_replays_only_failed_cases_and_includes_their_cost(tmp_path, model_server):
    url, replies, requests = model_server
    models = tmp_path / "models.json"
    settings = json.loads((ROOT / "engine-llm/config/models.json").read_text())
    settings["splash"]["base_url"] = url
    models.write_text(json.dumps(settings))
    argv = [
        "--run-dir",
        str(tmp_path),
        "--model",
        "qwen4",
        "--models",
        str(models),
        "--split",
        "uat",
        "--limit",
        "2",
    ]
    valid = {
        "model": "local",
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        "choices": [{"message": {"content": '{"labels":["Remaining data"]}'}}],
    }
    invalid = {**valid, "choices": [{"message": {"content": '{"labels":["unknown"]}'}}]}
    replies.extend([valid, invalid, invalid, valid])
    assert main(argv) == 1
    path = tmp_path / "qwen4/uat/summary.json"
    assert json.loads(path.read_text())["missing"] == 1
    assert main(argv + ["--resume"]) == 0
    stats = json.loads(path.read_text())
    assert stats["total"] == 2 and stats["missing"] == 0
    assert stats["resources"]["requests"] == 4
    assert stats["resources"]["input_tokens"]["total"] == 40
    assert len(requests) == 4
    assert requests[2][1]["messages"][1] == requests[3][1]["messages"][1]


def test_rejects_bad_duration_even_when_choice_is_valid(tmp_path, model_server):
    url, replies, _ = model_server
    models = tmp_path / "models.json"
    settings = json.loads((ROOT / "engine-llm/config/models.json").read_text())
    settings["splash"]["base_url"] = url
    models.write_text(json.dumps(settings))
    argv = [
        "--run-dir",
        str(tmp_path),
        "--model",
        "qwen4-base",
        "--models",
        str(models),
        "--split",
        "checks",
        "--limit",
        "1",
    ]
    replies.append({"choices": [{"message": {"content": '{"labels":["Remaining data"]}'}}]})
    assert main(argv) == 0
    path = tmp_path / "qwen4-base/checks/predictions.jsonl"
    row = json.loads(path.read_text())
    row["end_ns"] = row["start_ns"] - 1
    path.write_text(json.dumps(row) + "\n")
    assert main(argv + ["--resume"]) == 2


def test_evaluate_uses_selected_priority_rules_in_the_same_request(tmp_path, model_server):
    url, replies, requests = model_server
    models = tmp_path / "models.json"
    models.write_text(json.dumps({"ollama": {"base_url": url, "model": "d3:4b"}}))
    folder = ROOT / "engine-systemone/config"
    config = json.loads((folder / "rules.json").read_text())
    priority = tmp_path / "priority.json"
    priority.write_text(
        json.dumps(
            {
                "instructions": "Pass or refusal",
                "options": [
                    {"id": "PASS", "name": "Pass", "definition": "ordinary request"},
                    {"id": "BOT_REFUSAL", "name": "Refuse", "definition": "forbidden request"},
                ],
            }
        )
    )
    replies.append(
        {
            "answers": {
                "question": {
                    "type": "choice",
                    "probabilities": {
                        o["name"]: float(o["id"] == "SI_00077") for o in config["options"]
                    },
                },
                "priority": {"type": "choice", "probabilities": {"Pass": 0.1, "Refuse": 0.9}},
            }
        }
    )
    assert (
        main(
            [
                "--model",
                "d3",
                "--run-dir",
                str(tmp_path),
                "--models",
                str(models),
                "--no-policy",
                "--priority-rules",
                str(priority),
                "--split",
                "dev",
                "--limit",
                "1",
            ]
        )
        == 0
    )
    assert len(requests) == 1
    assert len(requests[0][1]["questions"]["question"]["criteria"]) == 91
    row = json.loads((tmp_path / "d3/dev/predictions.jsonl").read_text())
    assert row["choice"] == "BOT_REFUSAL" and row["main_ranking"][0] == "SI_00077"


def test_warmup_not_scored_or_repeated_on_completed_resume(tmp_path, model_server):
    url, replies, requests = model_server
    models = tmp_path / "models.json"
    options = json.loads((ROOT / "engine-llm/config/models.json").read_text())
    options["splash"]["base_url"] = url
    models.write_text(json.dumps(options))
    args = [
        "--run-dir",
        str(tmp_path),
        "--model",
        "qwen4",
        "--models",
        str(models),
        "--split",
        "uat",
        "--limit",
        "1",
        "--warmup",
    ]
    replies.extend([{"choices": [{"message": {"content": '{"labels":["Remaining data"]}'}}]}] * 2)
    assert main(args) == 0
    assert main(args + ["--resume"]) == 0
    assert len(requests) == 2
    assert requests[0][1]["messages"][1] != requests[1][1]["messages"][1]
    stats = json.loads((tmp_path / "qwen4/uat/summary.json").read_text())
    assert stats["resources"]["requests"] == 1


def test_comparison_preserves_three_model_defaults_and_adds_two_openrouter_runs(
    tmp_path, model_server, monkeypatch
):
    from dubss_systemone import DuBSSClassifier
    from evaluation.compare import main as compare

    url, replies, _ = model_server
    monkeypatch.setenv("TYPESAFE_API_KEY", "test-only")
    providers = {}
    for folder in ("engine-systemone", "engine-llm"):
        providers.update(json.loads((ROOT / folder / "config/models.json").read_text()))
    for setting in providers.values():
        setting["base_url"] = url
    models = tmp_path / "models.json"
    models.write_text(json.dumps(providers))
    cli = ["--run-dir", str(tmp_path)]
    questions = DuBSSClassifier().request("Hello")["questions"]
    answers = {}
    for key, spec in questions.items():
        names = list(spec["criteria"])
        answers[key] = {
            "type": "choice",
            "probabilities": {n: float(i == 0) for i, n in enumerate(names)},
        }
    for name in ("d3", "jev", "qwen4"):
        if name == "qwen4":
            replies.extend(
                [
                    {
                        "model": providers["splash"]["model"],
                        "choices": [{"message": {"content": '{"labels":["Remaining data"]}'}}],
                    }
                ]
                * 2
            )
        else:
            response_model = "jev-1.14.0" if name == "jev" else "d3:4b"
            replies.extend([{"model": response_model, "answers": answers}] * 2)
        assert main([*cli, "--model", name, "--models", str(models), "--limit", "1"]) == 0
    assert compare(cli) == 0
    result = json.loads((tmp_path / "comparison/summary.json").read_text())
    assert set(result["uat"]["models"]) == {"d3", "jev", "qwen4"}
    rendered = (tmp_path / "comparison/model-comparison.md").read_text()
    assert "时间戳" in rendered and "三模型错例" in rendered

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-only")
    replies.extend(
        [
            {
                "model": "qwen/qwen3.6-27b",
                "provider": "Example",
                "usage": {"cost": 0.0021, "prompt_tokens": 3500, "completion_tokens": 10},
                "choices": [{"message": {"content": '{"labels":["SMS balance"]}'}}],
            }
        ]
        * 2
    )
    assert main([*cli, "--model", "qwen36", "--models", str(models), "--limit", "1"]) == 0
    assert compare([*cli, "--models", "d3", "jev", "qwen4", "qwen36"]) == 0
    extended = json.loads((tmp_path / "comparison/summary.json").read_text())
    assert len(extended["checks"]["pairs"]) == 6
    assert extended["uat"]["choices"]["qwen36"] == {"S2": "SI_00093"}
    assert result["uat"]["models"]["qwen4"] == extended["uat"]["models"]["qwen4"]
    doc = (tmp_path / "comparison/model-comparison.md").read_text()
    assert "四模型错例" in doc and "三模型错例" not in doc
    assert "Qwen3.6-27B" in doc and "0.002100 credits" in doc
    intro = doc.split("## UAT")[0]
    assert "`qwen/qwen3.6-27b`" in intro and "远端 | OpenRouter" in intro
    assert "本地 | Splash" in intro and "本地 | Ollama" in intro
    assert providers["splash"]["model"] in intro and "GGUF 量化" in intro
    assert "`d3:4b`" in intro and "远端 | TypeSafe" in intro
    assert "`jev-1.14.0`（请求 `jev-latest`）" in intro
    assert url not in doc
    single = (tmp_path / "comparison/qwen36-evaluation.md").read_text().split("## UAT")[0]
    assert "`qwen/qwen3.6-27b`" in single and "远端 | OpenRouter" in single
    assert "服务端排队" in single and "Splash" not in single

    replies.extend(
        [
            {
                "model": "qwen/qwen3.5-9b",
                "provider": "Other route",
                "usage": {
                    "cost": 0.0003,
                    "prompt_tokens": 3500,
                    "completion_tokens": 15,
                    "completion_tokens_details": {"reasoning_tokens": 0},
                },
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": '{"labels":["Remaining data"]}'},
                    }
                ],
            }
        ]
        * 2
    )
    assert main([*cli, "--model", "qwen35", "--models", str(models), "--limit", "1"]) == 0
    assert compare([*cli, "--models", "d3", "jev", "qwen4", "qwen36", "qwen35"]) == 0
    five = json.loads((tmp_path / "comparison/summary.json").read_text())
    assert len(five["uat"]["pairs"]) == 10
    assert five["uat"]["runs"]["qwen35"]["requested"] == "qwen/qwen3.5-9b"
    assert five["uat"]["models"]["qwen36"] == extended["uat"]["models"]["qwen36"]
    doc = (tmp_path / "comparison/model-comparison.md").read_text()
    assert "五模型错例" in doc and "四模型错例" not in doc
    assert "恰有两种模型命中" in doc and "恰有三种模型命中" in doc
    assert doc.count("0.002100 credits") == doc.count("0.000300 credits") == 2
    assert (tmp_path / "comparison/qwen36-evaluation.md").read_text().split("## UAT")[0] == single
    single = (tmp_path / "comparison/qwen35-evaluation.md").read_text()
    assert "`qwen/qwen3.5-9b`" in single and "远端 | OpenRouter" in single
    assert "实际候选覆盖率" in single and "Other route" in single and "0.000300 credits" in single
    assert "Qwen3.6" not in single and "0.002100 credits" not in single
    assert "1/1 次请求回传了推理 token 数，均为 0" in single
    assert "`stop` 1 次" in single

    replies.extend(
        [
            {
                "model": "qwen/qwen3.6-27b",
                "provider": "Large without reasoning",
                "usage": {
                    "cost": 0.00120,
                    "prompt_tokens": 3500,
                    "completion_tokens": 15,
                    "completion_tokens_details": {"reasoning_tokens": 0},
                },
                "choices": [{"message": {"content": '{"labels":["Remaining data"]}'}}],
            }
        ]
        * 2
    )
    assert main([*cli, "--model", "qwen36-none", "--models", str(models), "--limit", "1"]) == 0
    assert compare([*cli, "--models", "d3", "jev", "qwen4", "qwen36", "qwen36-none", "qwen35"]) == 0
    full = json.loads((tmp_path / "comparison/summary.json").read_text())["uat"]
    assert len(full["pairs"]) == 15
    assert "qwen36/qwen36-none" in full["pairs"]
    assert set(full["overlap"]["only_correct"]) == {"d3", "jev", "qwen4", "qwen36-none", "qwen35"}
    assert full["runs"]["qwen36-none"]["request"] != full["runs"]["qwen36"]["request"]
    doc = (tmp_path / "comparison/model-comparison.md").read_text()
    assert "五模型错例" in doc and "本节 Qwen3.6-27B 只计无推理配置" in doc
    for label in ("Qwen3.5-9B（none）", "Qwen3.6-27B（low）", "Qwen3.6-27B（none）"):
        assert label in doc
    assert "专用判据" not in doc and "原判据" not in doc and "新判据" not in doc
    off_doc = (tmp_path / "comparison/qwen36-none-evaluation.md").read_text()
    assert "0.001200 credits" in off_doc and "0.002100 credits" not in off_doc
    assert "`reasoning.effort=none`" in off_doc and "`qwen/qwen3.6-27b`" in off_doc


@pytest.mark.parametrize(
    ("model", "provider", "expected_id", "effort"),
    [
        ("qwen36", "openrouter", "qwen/qwen3.6-27b", "low"),
        ("qwen35", "openrouter-qwen35", "qwen/qwen3.5-9b", "none"),
        ("qwen36-none", "openrouter-qwen36-none", "qwen/qwen3.6-27b", "none"),
        ("qwen35-tuned", "openrouter-qwen35", "qwen/qwen3.5-9b", "none"),
        ("qwen36-tuned", "openrouter-qwen36-none", "qwen/qwen3.6-27b", "none"),
    ],
)
def test_openrouter_usage_and_no_key_in_logs(
    tmp_path, model_server, monkeypatch, model, provider, expected_id, effort
):
    url, replies, requests = model_server
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret-fixture-value")
    models = tmp_path / "models.json"
    settings = json.loads((ROOT / "engine-llm/config/models.json").read_text())
    reasoning = 410 if effort == "low" else 0
    settings[provider]["base_url"] = url + "/api/v1"
    models.write_text(json.dumps(settings))
    replies.append(
        {
            "model": expected_id,
            "provider": "Example",
            "choices": [
                {"finish_reason": "stop", "message": {"content": '{"labels":["Remaining data"]}'}}
            ],
            "usage": {
                "cost": 0.0024,
                "prompt_tokens": 3691,
                "completion_tokens": 416,
                "completion_tokens_details": {"reasoning_tokens": reasoning},
            },
        }
    )
    assert (
        main(
            [
                "--model",
                model,
                "--models",
                str(models),
                "--run-dir",
                str(tmp_path),
                "--split",
                "uat",
                "--limit",
                "1",
            ]
        )
        == 0
    )
    folder = tmp_path / model / "uat"
    assert requests[0][0] == "/api/v1/chat/completions"
    assert requests[0][1]["model"] == expected_id
    assert requests[0][1]["reasoning"] == {"effort": effort}
    if model.endswith("-tuned"):
        from dubss_llm import TUNED_RULES, LLMClassifier

        engine = LLMClassifier(provider=provider, models=models, rules=TUNED_RULES[provider])
        assert requests[0][1] == engine.request(requests[0][1]["messages"][1]["content"])
    assert all("secret-fixture-value" not in p.read_text() for p in folder.iterdir())
    row = json.loads((folder / "predictions.jsonl").read_text())
    assert row["choice"] == "SI_00077"
    assert row["calls"][0]["provider"] == "Example"
    assert row["calls"][0]["finish_reason"] == "stop"
    assert row["calls"][0]["cost"] == 0.0024
    assert row["calls"][0]["reasoning_tokens"] == reasoning
