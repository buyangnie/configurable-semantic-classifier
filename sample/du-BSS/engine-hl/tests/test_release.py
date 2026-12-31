"""A recipient can verify all new cases without a fitted model or any source data."""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_portable_recount_and_corruption_detection():
    # Make a minimal copy to rule out accidental imports or local result dependencies.
    (ROOT / "results").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "results") as tmp:
        dest = Path(tmp)
        research = dest / "research"
        research.mkdir()
        reports = dest / "reports"
        reports.mkdir()
        for source in [
            *ROOT.glob("reports/audit-*"),
            ROOT / "reports/pooled.json",
            ROOT / "reports/review.html",
            ROOT / "research/verify_results.py",
            *ROOT.glob("research/audit*/*.tsv"),
            *ROOT.glob("research/audit*/*.json"),
            ROOT / "research/experiments/semantic/release.json",
            ROOT / "research/experiments/ordering/sealed.json",
            ROOT / "research/experiments/scope/scope-freeze.json",
        ]:
            path = dest / source.relative_to(ROOT)
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, path)

        def run():
            return subprocess.run(
                [sys.executable, "-I", "-S", "-B", "research/verify_results.py", "--portable"],
                text=True,
                capture_output=True,
                cwd=dest,
            )

        result = run()
        assert result.returncode == 0, result.stderr
        assert "1002 unique cases" in result.stdout

        pooled = reports / "pooled.json"
        old = pooled.read_bytes()
        trials = json.loads(old)
        trials[-1]["prospective"] = "ABC"
        pooled.write_text(json.dumps(trials))
        assert "post-freeze rounds" in run().stderr
        pooled.write_bytes(old)

        record = reports / "audit-c.json"
        old = record.read_bytes()
        audit = json.loads(old)
        audit["new"]["subsets"]["all"]["metrics"]["scope"]["macro_f1"] = 0.95
        record.write_text(json.dumps(audit))
        assert "macro F1" in run().stderr
        record.write_bytes(old)

        cases = research / "audit_b/expression.tsv"
        lines = cases.read_text().splitlines()
        i = next(i for i, s in enumerate(lines) if s and not s.startswith("#"))
        group, _, text = lines[i].split("\t")
        lines[i] = "\t".join((group, "ALTERED", text))
        cases.write_text("\n".join(lines) + "\n")
        assert "expression.tsv" in run().stderr
