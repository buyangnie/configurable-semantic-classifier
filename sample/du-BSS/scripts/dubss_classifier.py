"""Compatibility entry point for callers using the original sample scripts."""

import sys
from pathlib import Path

from semantic_classifier.config import read_provider

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "engine-systemone/src", ROOT / "engine-llm/src"):
    sys.path.insert(0, str(path))

from dubss import format_input as format_input  # noqa: E402
from dubss_llm import LLMClassifier  # noqa: E402
from dubss_systemone import BASELINE_RULES as DEFAULT_RULES  # noqa: E402
from dubss_systemone import DEFAULT_PRIORITY as DEFAULT_PRIORITY  # noqa: E402
from dubss_systemone import DuBSSClassifier as SystemOneClassifier  # noqa: E402


def DuBSSClassifier(
    rules=DEFAULT_RULES, priority_rules=DEFAULT_PRIORITY, *, provider=None, models=None
):
    """Route legacy configuration to the two engines with its original defaults."""
    settings = read_provider(models, provider)
    options = {"provider": "main", "models": {"main": settings}}
    if settings["backend"] == "llm":
        if priority_rules is not None:
            raise ValueError("Priority fusion requires System One. Use priority_rules=None for LLM")
        return LLMClassifier(rules, max_retries=0, **options)
    return SystemOneClassifier(rules, priority_rules, policy_rules=None, **options)
