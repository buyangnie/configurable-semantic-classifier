"""Reproduce local non-neural coefficients in isolation, verify, then install missing files only."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HOME = Path(__file__).resolve().parent
ROOT = HOME.parent
DATA = ROOT.parent
PACKED = (
    "semantic-weights.json",
    "projection/design.jsonl",
    "projection/codes.json",
    "projection/study.json",
    "projection/selection.json",
    "projection/projection.f32",
    "projection/projection.json",
    "ordering/lexical/projection.f32",
    "ordering/lexical/projection.json",
    "ordering/coefficients.json",
    "ordering/selection.json",
)


def fork_workspace(tmp):
    base = tmp / "engine-hl"
    for name in ("data", "evaluation", "dubss"):
        (tmp / name).symlink_to(DATA / name, target_is_directory=True)
    for name in ("src", "config", "research"):
        shutil.copytree(
            ROOT / name, base / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
        )
    shutil.copy2(ROOT / "__main__.py", base)
    return base


def build(base, math_python):
    def call(cwd, *args, math=False, threads=3):
        runner = math_python if math else sys.executable
        env = dict(
            os.environ, VECLIB_MAXIMUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads)
        )
        env.pop("PYTHONPATH", None)
        completed = subprocess.run(
            [runner, "-B", *args], cwd=cwd, env=env, text=True, capture_output=True
        )
        if completed.returncode:
            raise RuntimeError(f"{args[0]} failed\n{completed.stderr[-2500:]}")
        return completed.stdout

    exp = base / "research/experiments"
    sem = exp / "semantic"
    proj = exp / "projection"
    rank = exp / "ordering"
    print("Building semantic model", flush=True)
    call(sem, ".", "--build")
    call(sem, "seal.py")
    print("Replaying held-source study", flush=True)
    call(proj, "prepare.py")
    call(proj, "numeric.py", math=True)
    call(proj, "selection.py")
    winner = json.loads((base / "results/projection/selection.json").read_text())
    args = [
        "compile_weights.py",
        "--recipe",
        winner["recipe"],
        "--penalty",
        str(winner["penalty"]),
        "--power",
        str(winner["power"]),
    ]
    if not winner["include_pairs"]:
        args.append("--omit-pairs")
    call(proj, *args, math=True)
    call(
        proj,
        "-c",
        "from pathlib import Path; from compile_weights import compile_linear; compile_linear('lexical',0.25,0,False,Path('../../../results/ordering/lexical'))",
        math=True,
    )
    print("Building ranking features and testing all calibration folds", flush=True)
    call(rank, "emit.py")
    call(rank, "optimize.py", math=True, threads=1)
    call(rank, "lock.py")
    call(base / "research/audit_b", "suite.py")


def install(base, verify_only):
    for name in PACKED:
        generated = base / "results" / name
        target = ROOT / "results" / name
        if target.exists() and generated.read_bytes() != target.read_bytes():
            raise ValueError(f"Local and rebuilt files differ: {name}. No files copied.")
    if not verify_only:
        for name in PACKED:
            target = ROOT / "results" / name
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(base / "results" / name, target)
    print(f"Verified {len(PACKED)} files. Original artifacts preserved.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--math-python",
        type=Path,
        default=Path(sys.executable),
        help="Python with NumPy and SciPy for the offline solves only",
    )
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    (ROOT / "results").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "results") as directory:
        scratch = fork_workspace(Path(directory))
        build(scratch, str(args.math_python.absolute()))
        install(scratch, args.verify_only)
