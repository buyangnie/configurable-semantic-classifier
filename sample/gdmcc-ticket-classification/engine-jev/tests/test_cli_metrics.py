import csv
import json

import pytest

from engine_jev.cli import main
from engine_jev.metrics import summarize


def test_metrics_pairwise_fallback_and_latency():
    records = [
        {
            "expected_level1": "L1",
            "expected_level2": "A",
            "choice_level1": "L1",
            "choice_level2": "A",
            "stage1_choice": "A",
            "stage1_top": [{"id": c, "score": 0.1} for c in ("A", "X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8", "B", "C")],
            "shortlist": ["A", "B"],
            "candidates": ["A", "B", "OTHER"],
            "stage2_scores": [{"id": c, "score": 0.1} for c in ("A", "X1", "X2", "X3", "B", "X4", "X5", "X6", "X7", "C", "OTHER")],
            "stage1_ms": 100.0,
            "stage2_ms": 40.0,
        },
        {
            "expected_level1": "LX",
            "expected_level2": "OTHER",
            "choice_level1": "L1",
            "choice_level2": "B",
            "stage1_choice": "B",
            "stage1_top": [{"id": c, "score": 0.1} for c in ("B", "X1", "X2", "X3", "X4", "X5", "OTHER", "X6", "X7", "X8", "A")],
            "shortlist": ["B", "A"],
            "candidates": ["B", "A", "OTHER"],
            "stage2_scores": [
                {"id": c, "score": 0.1}
                for c in ("B", "X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8", "X9", "OTHER")
            ],
            "stage1_ms": 200.0,
            "stage2_ms": 60.0,
        },
        {
            "expected_level1": "L1",
            "expected_level2": "A",
            "choice_level1": "L1",
            "choice_level2": "A",
            "stage1_choice": "B",
            "stage1_top": [{"id": c, "score": 0.1} for c in ("B", "A", "X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8")],
            "shortlist": ["B", "A"],
            "candidates": ["B", "A", "OTHER"],
            "stage2_scores": [{"id": c, "score": 0.1} for c in ("A", "B", "X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8", "OTHER")],
            "stage1_ms": 300.0,
            "stage2_ms": 50.0,
        },
    ]
    info = summarize(records, fallback_labels=["OTHER"], categories=["A", "B", "OTHER", "EMPTY"])
    assert info["top1"] == pytest.approx(2 / 3)
    assert info["level2_accuracy"] == info["top1"]
    assert info["top5"] == pytest.approx(2 / 3)
    assert info["top10"] == pytest.approx(2 / 3)
    assert info["candidate_pool_mean"] == pytest.approx(3.0)
    assert info["stage1_top1"] == pytest.approx(1 / 3)
    assert info["stage1_top5"] == pytest.approx(2 / 3)
    assert info["stage1_top10"] == pytest.approx(1.0)
    assert info["per_category"]["A"] == {
        "support": 2, "correct": 2, "predicted": 2, "accuracy": 1.0,
        "top1_correct": 2, "top1_accuracy": 1.0,
        "top5_correct": 2, "top5_accuracy": 1.0,
        "top10_correct": 2, "top10_accuracy": 1.0,
        "predicted_top1": 2,
    }
    # OTHER is at stage2 index 10 in record 2 -> Top-10 miss (index >= 10), Top-1 miss.
    other = info["per_category"]["OTHER"]
    assert other["top1_correct"] == 0 and other["top1_accuracy"] == 0.0
    assert other["top5_correct"] == 0 and other["top5_accuracy"] == 0.0
    assert other["top10_correct"] == 0 and other["top10_accuracy"] == 0.0
    assert other["predicted_top1"] == 0 and other["support"] == 1
    assert info["per_category"]["B"] == {
        "support": 0, "correct": 0, "predicted": 1, "accuracy": None,
        "top1_correct": 0, "top1_accuracy": None,
        "top5_correct": 0, "top5_accuracy": None,
        "top10_correct": 0, "top10_accuracy": None,
        "predicted_top1": 1,
    }
    assert info["per_category"]["EMPTY"]["accuracy"] is None
    assert info["categories_with_support"] == 2
    assert info["macro_category_accuracy"] == pytest.approx(0.5)
    assert info["categories_ge_90_top1"] == 1
    by_min = info["categories_ge_90_by_min_support"]
    assert by_min["1"] == {"eligible": 2, "met_90": 1, "ratio": 0.5}
    assert by_min["3"] == {"eligible": 0, "met_90": 0, "ratio": None}
    assert by_min["20"] == {"eligible": 0, "met_90": 0, "ratio": None}
    # 9/10 = 0.9 must count as >=90 despite float representation.
    ten_rows = [
        {
            "expected_level2": "B",
            "choice_level2": "B" if i < 9 else "A",
            "choice_level1": "L",
            "expected_level1": "L",
            "stage1_choice": "B",
            "shortlist": ["B"],
            "candidates": ["B", "A"],
            "stage2_scores": [{"id": "B", "score": 1.0}],
            "stage1_ms": 1.0,
            "stage2_ms": 1.0,
        }
        for i in range(10)
    ]
    ten_info = summarize(ten_rows, categories=["A", "B"])
    assert ten_info["categories_ge_90_top1"] == 1
    assert ten_info["categories_ge_90_by_min_support"]["10"] == {
        "eligible": 1, "met_90": 1, "ratio": 1.0,
    }
    assert "level1_accuracy" not in info
    assert "by_level1" not in info
    assert info["pairwise"] == {
        "both_correct": 1,
        "stage2_fixed": 1,
        "stage2_broke": 0,
        "both_wrong": 1,
    }
    assert info["fallbacks"]["OTHER"]["recall"] == 0.0
    assert info["fallbacks"]["OTHER"]["precision"] is None
    assert info["latency_ms"]["total_model"]["p50_ms"] == 260.0

    empty = summarize([], categories=["A"])
    assert empty["top1"] == 0.0 and empty["top5"] == 0.0 and empty["top10"] == 0.0
    assert empty["macro_category_accuracy"] is None
    assert empty["categories_with_support"] == 0
    assert empty["categories_ge_90_top1"] == 0
    assert empty["categories_ge_90_by_min_support"]["1"]["ratio"] is None


def test_cli_offline_end_to_end_with_cached_stage1(toy_env, tmp_path, monkeypatch, capsys):
    rules_path, models_path, _ = toy_env
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    rows = [
        {
            "id": "1",
            "input": {"title": "t", "description": "Alpha thing"},
            "label": {"level1": "L1", "level2": "A"},
        },
        {
            "id": "2",
            "input": {"title": "t", "description": "Beta thing"},
            "label": {"level1": "L1", "level2": "B"},
        },
    ]
    (dataset_dir / "train.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )

    calls = []

    def fake_decide(settings, payload):
        names = list(payload["questions"]["question"]["criteria"])
        calls.append(len(names))
        if len(names) == 4:
            probs = dict.fromkeys(names, 0.05)
            if "Alpha thing" in payload["state"]:
                probs["Alpha"] = 0.85
            else:
                probs["Beta"] = 0.85
        else:
            probs = {name: 0.1 for name in names}
            preferred = "Alpha" if "Alpha thing" in payload["state"] else "Beta"
            probs[preferred] = 0.8
            rest = sum(probs.values())
            probs = {k: v / rest for k, v in probs.items()}
        return {"answers": {"question": {"type": "choice", "probabilities": probs}}}, 5.0

    monkeypatch.setattr("semantic_classifier.classifier.decide", fake_decide)

    cache_dir = tmp_path / "s1-cache"
    assert main([
        "stage1", "--rules", str(rules_path), "--models", str(models_path),
        "--dataset", str(dataset_dir), "--split", "train", "--output", str(cache_dir),
    ]) == 0
    capsys.readouterr()
    assert calls and all(n == 4 for n in calls)

    calls.clear()
    run_dir = tmp_path / "run-k2"
    assert main([
        "run", "--rules", str(rules_path), "--models", str(models_path),
        "--dataset", str(dataset_dir), "--split", "train",
        "--candidate-k", "2", "--stage1-cache", str(cache_dir),
        "--output", str(run_dir),
    ]) == 0
    run_summary = json.loads(capsys.readouterr().out)
    assert run_summary["complete"] is True and run_summary["top1"] == 1.0
    assert len(run_summary["per_category"]) == 4
    assert run_summary["per_category"]["A"]["support"] == 1
    # Only Stage 2 HTTP calls happened (all subsets have < 4 options).
    assert calls and all(n < 4 for n in calls)

    assert main(["sweep-k", str(cache_dir), "--ks", "1,2"]) == 0
    swept = json.loads(capsys.readouterr().out)
    assert swept["stage1_top1"] == 1.0 and swept["total"] == 2

    assert main(["report", str(run_dir)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["top1"] == 1.0 and report["level2_accuracy"] == 1.0
    assert report["per_category"] == run_summary["per_category"]

    raw_csv = (run_dir / "per_category.csv").read_bytes()
    assert raw_csv.startswith(b"\xef\xbb\xbf")  # utf-8-sig for Excel
    with (run_dir / "per_category.csv").open(encoding="utf-8-sig", newline="") as stream:
        csv_rows = list(csv.reader(stream))
    assert csv_rows[0] == [
        "level2", "support", "correct", "predicted", "accuracy",
        "top1_correct", "top1_accuracy", "top5_correct", "top5_accuracy",
        "top10_correct", "top10_accuracy", "predicted_top1",
    ]
    assert len(csv_rows) == 5  # header + 4 toy categories
    by_label = {row[0]: row for row in csv_rows[1:]}
    assert by_label["A"][1:] == ["1", "1", "1", "1.0", "1", "1.0", "1", "1.0", "1", "1.0", "1"]
    assert by_label["B"][1:4] == ["1", "1", "1"]
    zero_support = [r for r in csv_rows[1:] if r[1] == "0"]
    assert all(r[4] == "" and r[6] == "" and r[8] == "" and r[10] == "" for r in zero_support)

    md_text = (run_dir / "per_category.md").read_text(encoding="utf-8")
    assert "| level2 | support | top1_correct | top1_accuracy |" in md_text
    assert "| A | 1 | 1 | 1.0000 | 1 | 1.0000 | 1 | 1.0000 | 1 |" in md_text

    from engine_jev.reporting import render_split_report_markdown

    doc = render_split_report_markdown(
        run_dir, title="Test", subtitle_lines=["- sample"]
    )
    assert "| A | 1 | 1 | 1.0000 | 1 | 1.0000 | 1 | 1.0000 | 1 |" in doc
    assert "| OTHER |" not in doc.split("## 逐二级类别 Top-1 / Top-5 / Top-10")[1]
    assert "level1_accuracy" not in doc

    # Old run.json without "categories" falls back to --rules and still writes CSV.
    run_manifest = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    run_manifest.pop("categories", None)
    (run_dir / "run.json").write_text(json.dumps(run_manifest), encoding="utf-8")
    (run_dir / "per_category.csv").unlink()
    assert main(["report", str(run_dir), "--rules", str(rules_path)]) == 0
    capsys.readouterr()
    with (run_dir / "per_category.csv").open(encoding="utf-8-sig", newline="") as stream:
        assert len(list(csv.reader(stream))) == 5

    assert main(["errors", str(run_dir), "--dataset", str(dataset_dir), "--mode", "wrong"]) == 0
    assert json.loads(capsys.readouterr().out) == []

    assert main(["validate", "--rules", str(rules_path), "--models", str(models_path)]) == 0
    val = json.loads(capsys.readouterr().out)
    assert val["labels"] == 4 and val["fallback_labels"] == ["OTHER"]


def test_cli_refuses_nonempty_output_without_resume(toy_env, tmp_path, capsys):
    rules_path, models_path, _ = toy_env
    out = tmp_path / "existing"
    out.mkdir()
    (out / "dummy.txt").write_text("x")
    code = main([
        "run", "--rules", str(rules_path), "--models", str(models_path),
        "--dataset", str(tmp_path), "--output", str(out),
    ])
    assert code == 2
    err = capsys.readouterr().err
    assert "not empty" in err or "No such file" in err


def test_cli_stage2_optional_manifest_keys(toy_env, tmp_path, monkeypatch, capsys):
    rules_path, models_path, _ = toy_env
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    rows = [
        {
            "id": "1",
            "input": {"title": "t", "description": "Alpha thing"},
            "label": {"level1": "L1", "level2": "A"},
        }
    ]
    (dataset_dir / "train.jsonl").write_text(
        json.dumps(rows[0], ensure_ascii=False) + "\n", encoding="utf-8"
    )

    s2_criteria_seen = []

    def fake_decide(settings, payload):
        q = payload["questions"]["question"]
        names = list(q["criteria"])
        if len(names) == 4:
            probs = {"Alpha": 0.6, "Beta": 0.2, "Gamma": 0.15, "Fallback": 0.05}
        else:
            s2_criteria_seen.append(q["criteria"])
            probs = {name: 1.0 / len(names) for name in names}
        return {"answers": {"question": {"type": "choice", "probabilities": probs}}}, 2.0

    monkeypatch.setattr("semantic_classifier.classifier.decide", fake_decide)

    cache_dir = tmp_path / "s1"
    assert main([
        "stage1", "--rules", str(rules_path), "--models", str(models_path),
        "--dataset", str(dataset_dir), "--split", "train", "--output", str(cache_dir),
    ]) == 0
    capsys.readouterr()

    default_dir = tmp_path / "default-run"
    assert main([
        "run", "--rules", str(rules_path), "--models", str(models_path),
        "--dataset", str(dataset_dir), "--split", "train", "--candidate-k", "2",
        "--stage1-cache", str(cache_dir), "--output", str(default_dir),
    ]) == 0
    capsys.readouterr()
    dm = json.loads((default_dir / "run.json").read_text(encoding="utf-8"))
    for key in ("stage2_instructions", "stage2_preserve_order", "fallback_max_rank", "stage2_fields"):
        assert key not in dm

    inst_file = tmp_path / "inst.txt"
    inst_file.write_text("自定义精排纪律。", encoding="utf-8")
    custom_dir = tmp_path / "custom-run"
    assert main([
        "run", "--rules", str(rules_path), "--models", str(models_path),
        "--dataset", str(dataset_dir), "--split", "train", "--candidate-k", "2",
        "--stage1-cache", str(cache_dir), "--output", str(custom_dir),
        "--stage2-instructions", f"@{inst_file}",
        "--stage2-preserve-order",
        "--fallback-max-rank", "2",
        "--stage2-fields", "definition,exclude",
    ]) == 0
    capsys.readouterr()
    cm = json.loads((custom_dir / "run.json").read_text(encoding="utf-8"))
    assert cm["stage2_instructions"] == "自定义精排纪律。"
    assert cm["stage2_preserve_order"] is True
    assert cm["fallback_max_rank"] == 2
    assert cm["stage2_fields"] == ["definition", "exclude"]
    assert s2_criteria_seen
    for text in s2_criteria_seen[-1].values():
        assert "Exclude " in text and "Include " not in text and "E.g. " not in text


def test_cli_bracket_run_manifest_and_checkpoint(toy_env, tmp_path, monkeypatch, capsys):
    rules_path, models_path, _ = toy_env
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    rows = [
        {
            "id": str(i),
            "input": {"title": "t", "description": f"case {i}"},
            "label": {"level1": "L1", "level2": "A"},
        }
        for i in range(3)
    ]
    (dataset_dir / "train.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )

    def fake_decide(settings, payload):
        names = list(payload["questions"]["question"]["criteria"])
        probs = {n: 1.0 / len(names) for n in names}
        probs[names[0]] = 0.7
        rest = (1 - probs[names[0]]) / (len(names) - 1)
        for n in names[1:]:
            probs[n] = rest
        return {"answers": {"question": {"type": "choice", "probabilities": probs}}}, 1.0

    monkeypatch.setattr("semantic_classifier.classifier.decide", fake_decide)
    cache_dir = tmp_path / "s1-b"
    assert main([
        "stage1", "--rules", str(rules_path), "--models", str(models_path),
        "--dataset", str(dataset_dir), "--split", "train", "--output", str(cache_dir),
    ]) == 0
    capsys.readouterr()

    out = tmp_path / "bracket-run"
    assert main([
        "run", "--rules", str(rules_path), "--models", str(models_path),
        "--dataset", str(dataset_dir), "--split", "train", "--candidate-k", "4",
        "--bracket-groups", "2", "--bracket-advance", "1",
        "--stage1-cache", str(cache_dir), "--output", str(out),
    ]) == 0
    capsys.readouterr()
    m = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert m["bracket_groups"] == 2 and m["bracket_advance"] == 1
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["complete"] is True and s["total"] == 3 and s["stage1_k_recall"] == 1.0
