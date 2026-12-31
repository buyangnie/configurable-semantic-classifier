"""Locate the sample, its engines and its shared scoring modules from any cwd."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT.parent
sys.path[:0] = [str(ROOT / "src"), str(SAMPLE)]
