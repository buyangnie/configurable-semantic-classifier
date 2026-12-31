"""Run from the repo root or sample/du-BSS. Only import the local engine here."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT.parent)]


@pytest.fixture(scope="session")
def engine():
    from classifier import Classifier

    return Classifier()
