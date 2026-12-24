import json
import shutil

import pytest
from conftest import make_rows, write_dataset_file

from engine_llm import cli


def ollama_reply(text, pt=50, ct=4):
    return 200, {
        "message": {"role": "assistant", "content": text},
        "model": "mock-gen-actual",
        "prompt_eval_count": pt,
        "eval_count": ct,
        "done": True,
    }


def title_of(request):
    user = request["json"]["messages"][1]["content"]
    return user.splitlines()[0].removeprefix("工单标题：")


def write_models(path, base_url, **extra):
    settings = {
        "backend": "ollama",
        "base_url": base_url,
        "model": "mock-gen",
        "temperature": 0,
        "num_predict": 64,
        "timeout": 10,
    }
    settings.update(extra)
    path.write_text(json.dumps({"local": settings}, ensure_ascii=False), encoding="utf-8")
    return path


@pytest.fixture
def mini_dataset(tmp_path):
    d = tmp_path / "mini_dataset"
    rows = make_rows(5)
    for split in ("train", "val", "test"):
        write_dataset_file(d / f"{split}.jsonl", rows)
    return d, rows


def run_args(rules_file, models_file, dataset_dir, out_dir, *extra):
    return [
        "run",
        "--rules",
        str(rules_file),
        "--models",
        str(models_file),
        "--provider",
        "local",
        "--dataset",
        str(dataset_dir),
        "--split",
        "test",
        "--output",
        str(out_dir),
        *extra,
    ]


def test_validate_and_preview_never_touch_network(
    monkeypatch, capsys, rules_file, models_file, dataset_dir
):
    def forbidden(*args, **kwargs):
        raise AssertionError("network call attempted during offline command")

    monkeypatch.setattr("engine_llm.client.post_json", forbidden)
    rc = cli.main(["validate", "--rules", str(rules_file), "--models", str(models_file)])
    assert rc == 0
    val_out = json.loads(capsys.readouterr().out)
    assert val_out["ok"] is True
    assert val_out["label_count"] == 4
    assert val_out["fallback_labels"] == ["others"]

    rc = cli.main(
        [
            "preview",
            "--rules",
            str(rules_file),
            "--dataset",
            str(dataset_dir),
            "--split",
            "train",
            "--mode",
            "full",
            "--limit",
            "2",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert out.count("--- SYSTEM ---") == 2
    assert "工单标题：标题00\n工单描述：描述正文00" in out
    assert "CANARY_META_DISPATCH_7788" not in out
    assert "CANARY_INPUT_EXTRA_5544" not in out
    assert "system_chars=" in out

    rc = cli.main(
        [
            "preview",
            "--rules",
            str(rules_file),
            "--dataset",
            str(dataset_dir),
            "--split",
            "train",
            "--id",
            "CASE-004",
            "--summary-only",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "id=CASE-004" in out
    assert "标题04" not in out

    assert (
        cli.main(
            [
                "preview",
                "--rules",
                str(rules_file),
                "--dataset",
                str(dataset_dir),
                "--id",
                "NO-SUCH-ID",
            ]
        )
        == 2
    )


def test_cli_run_end_to_end_privacy_metrics_and_report(
    http_server, tmp_path, capsys, monkeypatch, rules_file, mini_dataset
):
    dataset_dir, rows = mini_dataset
    models_file = write_models(tmp_path / "models.json", http_server.base_url)
    out_dir = tmp_path / "run-full"

    def responder(record, index):
        title = title_of(record)
        if title == "标题03":
            return ollama_reply('{"labels": ["未知标签"]}', pt=40, ct=3)
        if title == "标题02":
            return ollama_reply('前言 {"labels": ["乙类办理", "其他乙项"]} 后记')
        if title == "标题01":
            return ollama_reply('```json\n{"labels": ["乙类办理"]}\n```')
        label = rows[int(title[2:])]["label"]["level2"]
        return ollama_reply(json.dumps({"labels": [label]}, ensure_ascii=False))

    http_server.responder = responder
    rc = cli.main(
        run_args(
            rules_file,
            models_file,
            dataset_dir,
            out_dir,
            "--limit",
            "5",
            "--seed",
            "42",
            "--max-retries",
            "1",
            "--show-timings",
        )
    )
    assert rc == 1  # one sample failed after retries -> incomplete
    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert summary["total"] == 4
    assert summary["expected_total"] == 5
    assert summary["missing"] == 1
    assert summary["failed"] == 1
    assert summary["unattempted"] == 0
    assert summary["complete"] is False
    assert summary["level2_correct"] == 3
    assert summary["top1"] == 0.75
    assert summary["top5"] == 1.0  # CASE-002 的预期 其他乙项 排在第 2 位
    assert summary["top10"] == 1.0
    assert "level1_accuracy" not in summary
    assert "by_level1" not in summary
    assert len(summary["per_category"]) == 4
    assert summary["fallbacks"]["others"]["support"] == 0
    assert summary["fallbacks"]["others"]["recall"] is None
    assert summary["tokens"]["prompt_tokens"] is not None

    # With --show-timings every stderr line is a per-request JSON event
    stderr_lines = [line for line in captured.err.splitlines() if line.strip()]
    events = [json.loads(line) for line in stderr_lines]
    assert len(events) == 6
    assert all(e["event"] == "model_call" for e in events)
    failed_events = [e for e in events if not e["ok"]]
    assert len(failed_events) == 2

    assert len(http_server.requests) == 6
    for req in http_server.requests:
        raw = req["raw"].decode("utf-8")
        assert "CANARY_META_DISPATCH_7788" not in raw
        assert "CANARY_INPUT_EXTRA_5544" not in raw
        assert "CANARY_CHANNEL_9911" not in raw
        assert "业务甲" not in raw and "业务乙" not in raw and "兜底类" not in raw
        assert '"metadata"' not in raw
        assert req["json"]["stream"] is False
        assert req["json"]["messages"][0]["role"] == "system"

    pred_lines = (out_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(pred_lines) == 4
    for line in pred_lines:
        row = json.loads(line)
        assert row["choice_level1"] is not None
        assert row["attempts"] == 1
        for r in rows:
            assert r["input"]["title"] not in line
            assert r["input"]["description"] not in line

    err_rows = [
        json.loads(line)
        for line in (out_dir / "errors.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(err_rows) == 1
    assert err_rows[0]["id"] == "CASE-003"
    assert err_rows[0]["attempts"] == 2
    assert err_rows[0]["prompt_tokens"] == 80

    run_manifest = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    assert run_manifest["concurrency"] == 1
    assert run_manifest["max_retries"] == 1
    assert len(run_manifest["case_ids"]) == 5
    assert len(run_manifest["rules_sha256"]) == 64

    # Non-resume into non-empty directory is refused with exit code 2
    assert cli.main(run_args(rules_file, models_file, dataset_dir, out_dir, "--limit", "5")) == 2

    # report must recompute offline and update summary.json without network
    def forbidden(*args, **kwargs):
        raise AssertionError("report attempted network access")

    monkeypatch.setattr("engine_llm.client.post_json", forbidden)
    assert cli.main(["report", str(out_dir)]) == 1
    rep_out = capsys.readouterr().out
    saved_summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert json.loads(rep_out) == saved_summary
    assert cli.main(["report", str(out_dir), "--min-accuracy", "0.8"]) == 1

    # report rejects corrupted predictions
    with (out_dir / "predictions.jsonl").open("a", encoding="utf-8") as f:
        f.write(pred_lines[0] + "\n")
    assert cli.main(["report", str(out_dir)]) == 2


def test_resume_only_unsuccessful_and_strict_validation(
    http_server, tmp_path, capsys, rules_file, mini_dataset
):
    dataset_dir, rows = mini_dataset
    models_file = write_models(tmp_path / "models.json", http_server.base_url)
    out_dir = tmp_path / "resumable"
    fail_titles = {"标题01", "标题03"}

    def responder(record, index):
        title = title_of(record)
        if title in fail_titles:
            return ollama_reply('{"labels": ["坏标签"]}')
        label = rows[int(title[2:])]["label"]["level2"]
        return ollama_reply(json.dumps({"labels": [label]}, ensure_ascii=False))

    http_server.responder = responder
    base = run_args(rules_file, models_file, dataset_dir, out_dir, "--max-retries", "0")
    assert cli.main(base) == 1
    first_summary = json.loads(capsys.readouterr().out)
    assert (first_summary["total"], first_summary["failed"]) == (3, 2)
    done_titles = {
        r["input"]["title"]
        for r in rows
        if r["input"]["title"] not in fail_titles
    }
    initial_done_requests = [
        r for r in http_server.requests if title_of(r) in done_titles
    ]
    assert len(initial_done_requests) == 3

    # Resume with failures fixed: zero requests for completed IDs
    http_server.requests.clear()
    fail_titles.clear()
    assert cli.main(base + ["--resume"]) == 0
    resumed_summary = json.loads(capsys.readouterr().out)
    assert resumed_summary["complete"] is True
    assert resumed_summary["failed"] == 0
    assert {title_of(r) for r in http_server.requests} == {"标题01", "标题03"}

    # Resume with everything done: zero model requests at all
    http_server.requests.clear()
    assert cli.main(base + ["--resume"]) == 0
    assert json.loads(capsys.readouterr().out)["complete"] is True
    assert http_server.requests == []

    # Manifest mismatches are rejected before any request
    assert cli.main(base + ["--resume", "--mode", "compact"]) == 2
    assert cli.main(run_args(rules_file, models_file, dataset_dir, out_dir, "--max-retries", "1", "--resume")) == 2
    write_models(models_file, http_server.base_url, temperature=0.7)
    assert cli.main(base + ["--resume"]) == 2
    write_models(models_file, http_server.base_url)
    assert "manifest mismatch" in capsys.readouterr().err.lower()
    assert http_server.requests == []

    # Corrupted checkpoints are rejected without sending requests
    def corrupt_trailing(dir_path):
        with (dir_path / "predictions.jsonl").open("a", encoding="utf-8") as f:
            f.write('{"id": "CASE-00')

    def corrupt_duplicate(dir_path):
        lines = (dir_path / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
        with (dir_path / "predictions.jsonl").open("a", encoding="utf-8") as f:
            f.write(lines[0] + "\n")

    def corrupt_expected(dir_path):
        p = dir_path / "predictions.jsonl"
        lines = p.read_text(encoding="utf-8").splitlines()
        row = json.loads(lines[0])
        row["expected_level2"] = "乙类办理" if row["expected_level2"] != "乙类办理" else "甲类异常"
        lines[0] = json.dumps(row, ensure_ascii=False)
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def corrupt_choice(dir_path):
        p = dir_path / "predictions.jsonl"
        lines = p.read_text(encoding="utf-8").splitlines()
        row = json.loads(lines[0])
        row["choice_level2"] = "自造标签"
        lines[0] = json.dumps(row, ensure_ascii=False)
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def corrupt_errors_tail(dir_path):
        with (dir_path / "errors.jsonl").open("a", encoding="utf-8") as f:
            f.write('{"id": "CASE-001"')

    mutators = [
        corrupt_trailing,
        corrupt_duplicate,
        corrupt_expected,
        corrupt_choice,
        corrupt_errors_tail,
    ]
    for idx, mutate in enumerate(mutators):
        bad_dir = tmp_path / f"bad-resume-{idx}"
        shutil.copytree(out_dir, bad_dir)
        mutate(bad_dir)
        assert cli.main(base + ["--output", str(bad_dir), "--resume"]) == 2
    assert http_server.requests == []

    # Resume without run.json fails cleanly
    empty_dir = tmp_path / "empty-no-manifest"
    empty_dir.mkdir()
    assert cli.main(base + ["--output", str(empty_dir), "--resume"]) == 2


def test_consecutive_error_abort_and_resume(
    http_server, tmp_path, capsys, rules_file, mini_dataset
):
    dataset_dir, _ = mini_dataset
    models_file = write_models(tmp_path / "models.json", http_server.base_url)
    out_dir = tmp_path / "abort-run"
    always_bad = True

    def responder(record, index):
        if always_bad:
            return ollama_reply("完全不是 JSON")
        title = title_of(record)
        label = "甲类异常" if title != "标题02" else "其他乙项"
        return ollama_reply(json.dumps({"labels": [label]}, ensure_ascii=False))

    http_server.responder = responder
    base = run_args(rules_file, models_file, dataset_dir, out_dir, "--max-retries", "0")
    assert cli.main(base + ["--max-consecutive-errors", "3"]) == 1
    summary = json.loads(capsys.readouterr().out)
    assert summary["aborted"] is True
    assert summary["failed"] == 3
    assert summary["unattempted"] == 2
    assert summary["missing"] == 5
    assert summary["complete"] is False
    assert "consecutive" in summary["abort_reason"]
    assert len(http_server.requests) == 3

    always_bad = False
    http_server.requests.clear()
    assert cli.main(base + ["--resume"]) == 0
    recovered = json.loads(capsys.readouterr().out)
    assert recovered["complete"] is True
    assert recovered["total"] == 5
    assert recovered["failed"] == 0


def test_concurrency_and_min_accuracy(http_server, tmp_path, capsys, rules_file, mini_dataset):
    dataset_dir, rows = mini_dataset
    models_file = write_models(tmp_path / "models.json", http_server.base_url)
    correct = True

    def responder(record, index):
        title = title_of(record)
        label = rows[int(title[2:])]["label"]["level2"]
        if not correct and title == "标题00":
            label = "乙类办理"
        return ollama_reply(json.dumps({"labels": [label]}, ensure_ascii=False))

    http_server.responder = responder
    out_conc = tmp_path / "conc2"
    assert (
        cli.main(
            run_args(
                rules_file, models_file, dataset_dir, out_conc, "--concurrency", "2"
            )
        )
        == 0
    )
    conc_summary = json.loads(capsys.readouterr().out)
    assert conc_summary["concurrency"] == 2
    assert "concurrency_note" in conc_summary
    assert conc_summary["complete"] is True

    correct = False
    strict_dir = tmp_path / "strict-min"
    assert (
        cli.main(
            run_args(
                rules_file,
                models_file,
                dataset_dir,
                strict_dir,
                "--min-accuracy",
                "0.9",
            )
        )
        == 1
    )
    strict_summary = json.loads(capsys.readouterr().out)
    assert strict_summary["complete"] is True
    assert strict_summary["top1"] == 0.8
    assert (
        cli.main(
            run_args(
                rules_file,
                models_file,
                dataset_dir,
                tmp_path / "ok-min",
                "--min-accuracy",
                "0.8",
            )
        )
        == 0
    )


def test_models_config_errors_rejected_by_validate_and_run(
    tmp_path, rules_file, dataset_dir, http_server
):
    bad_models = tmp_path / "bad-models.json"
    bad_models.write_text(
        json.dumps(
            {
                "local": {
                    "backend": "openai",
                    "base_url": "http://remote.example.com/v1",
                    "model": "m",
                    "api_key_env": "SOME_KEY",
                }
            }
        ),
        encoding="utf-8",
    )
    assert (
        cli.main(
            ["validate", "--rules", str(rules_file), "--models", str(bad_models)]
        )
        == 2
    )
    assert (
        cli.main(
            run_args(rules_file, bad_models, dataset_dir, tmp_path / "never", "--limit", "1")
        )
        == 2
    )
    assert http_server.requests == []

    literal_key = tmp_path / "literal-key.json"
    literal_key.write_text(
        json.dumps(
            {
                "local": {
                    "backend": "ollama",
                    "base_url": "http://127.0.0.1:11434",
                    "model": "m",
                    "api_key": "secret-in-file",
                }
            }
        ),
        encoding="utf-8",
    )
    assert (
        cli.main(
            ["validate", "--rules", str(rules_file), "--models", str(literal_key)]
        )
        == 2
    )


def test_ids_file_selection_and_manifest(
    http_server, tmp_path, capsys, rules_file, mini_dataset
):
    dataset_dir, _ = mini_dataset
    models_file = write_models(tmp_path / "models.json", http_server.base_url)

    def responder(record, index):
        label = "others" if title_of(record) == "标题03" else "甲类异常"
        return ollama_reply(json.dumps({"labels": [label]}, ensure_ascii=False))

    http_server.responder = responder
    ids_jsonl = tmp_path / "selected.jsonl"
    # Intentionally out of dataset order; selection must restore dataset order
    ids_jsonl.write_text(
        '{"id": "CASE-004", "score": 1}\nCASE-001\nCASE-003\n', encoding="utf-8"
    )
    out_dir = tmp_path / "ids-run"
    base = run_args(
        rules_file, models_file, dataset_dir, out_dir, "--ids-file", str(ids_jsonl)
    )
    assert cli.main(base) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["complete"] is True
    manifest = json.loads((out_dir / "run.json").read_text(encoding="utf-8"))
    assert manifest["case_ids"] == ["CASE-001", "CASE-003", "CASE-004"]
    assert manifest["limit"] is None
    assert len(manifest["ids_file_sha256"]) == 64

    # Same ID content reordered in dataset selection still works on resume
    assert cli.main(base + ["--resume"]) == 0
    assert json.loads(capsys.readouterr().out)["complete"] is True

    # Changing ids file content changes manifest -> reject resume with zero requests
    http_server.requests.clear()
    ids_jsonl.write_text("CASE-001\n", encoding="utf-8")
    assert cli.main(base + ["--resume"]) == 2
    assert http_server.requests == []

    # Combining --limit with --ids-file is rejected
    assert cli.main(run_args(
        rules_file, models_file, dataset_dir, tmp_path / "conflict",
        "--ids-file", str(ids_jsonl), "--limit", "1",
    )) == 2

    # Unknown ID or duplicate ID in ids file -> exit 2 before any request
    missing_ids = tmp_path / "missing-ids.txt"
    missing_ids.write_text("NO-SUCH-TICKET\n", encoding="utf-8")
    assert cli.main(run_args(
        rules_file, models_file, dataset_dir, tmp_path / "missing-run",
        "--ids-file", str(missing_ids),
    )) == 2
    dup_ids = tmp_path / "dup-ids.txt"
    dup_ids.write_text("CASE-001\nCASE-001\n", encoding="utf-8")
    assert cli.main(run_args(
        rules_file, models_file, dataset_dir, tmp_path / "dup-run",
        "--ids-file", str(dup_ids),
    )) == 2
    assert http_server.requests == []


def test_report_rejects_legacy_single_label_rows_without_overwriting(
    http_server, tmp_path, rules_file, mini_dataset
):
    dataset_dir, rows = mini_dataset
    models_file = write_models(tmp_path / "models.json", http_server.base_url)
    out_dir = tmp_path / "legacy-guard"
    http_server.responder = lambda r, i: ollama_reply(
        json.dumps({"labels": ["甲类异常", "others"]}, ensure_ascii=False)
    )
    assert cli.main(run_args(rules_file, models_file, dataset_dir, out_dir, "--limit", "1")) == 0

    # Simulate a legacy v1-format log line lacking ranked_labels (and v1-style summary content)
    pred_path = out_dir / "predictions.jsonl"
    row = json.loads(pred_path.read_text(encoding="utf-8").strip())
    row.pop("ranked_labels")
    pred_path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    summary_path = out_dir / "summary.json"
    before = summary_path.read_bytes()
    summary_path.write_text('{"sentinel": "original-v1-summary"}\n', encoding="utf-8")
    sentinel = summary_path.read_bytes()

    assert cli.main(["report", str(out_dir)]) == 2
    assert summary_path.read_bytes() == sentinel
    assert before != sentinel


def test_per_category_csv_and_md_exports_on_run_and_report(
    http_server, tmp_path, monkeypatch, rules_file, rules, mini_dataset
):
    import csv

    dataset_dir, rows = mini_dataset
    models_file = write_models(tmp_path / "models.json", http_server.base_url)
    out_dir = tmp_path / "export-run"
    # 让部分类有 support，且至少一类预测错误
    http_server.responder = lambda r, i: ollama_reply('{"labels": ["乙类办理"]}')
    assert cli.main(run_args(rules_file, models_file, dataset_dir, out_dir, "--limit", "4")) == 0

    csv_path = out_dir / "per_category.csv"
    md_path = out_dir / "per_category.md"
    assert csv_path.exists() and md_path.exists()
    assert csv_path.read_bytes().startswith(b"\xef\xbb\xbf")

    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == [
            "level2", "support", "top1_correct", "top1_accuracy", "top5_correct",
            "top5_accuracy", "top10_correct", "top10_accuracy", "predicted_top1",
        ]
        csv_rows = list(reader)
    assert [r["level2"] for r in csv_rows] == list(rules.labels)  # 全部类别都在

    expected_supported = sum(1 for r in csv_rows if int(r["support"]) > 0)
    assert 0 < expected_supported < len(csv_rows)
    md_text = md_path.read_text(encoding="utf-8")
    md_table_rows = [
        line
        for line in md_text.splitlines()
        if line.startswith("| ") and not line.startswith(("| level2", "| ---"))
    ]
    assert len(md_table_rows) == expected_supported
    for label in rules.labels:
        support = int(next(r["support"] for r in csv_rows if r["level2"] == label))
        assert (f"| {label} |" in md_text) == (support > 0)

    # Offline report regenerates both files without network and matches values
    csv_path.unlink()
    md_path.unlink()

    def forbidden(*args, **kwargs):
        raise AssertionError("report must not access network")

    monkeypatch.setattr("engine_llm.client.post_json", forbidden)
    assert cli.main(["report", str(out_dir)]) == 0
    assert csv_path.exists() and md_path.exists()
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        assert len(list(csv.DictReader(f))) == len(rules.labels)
