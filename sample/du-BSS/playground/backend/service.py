"""Reuse the 91 business rules with a fixed Top-5 output contract."""

import csv
import os
from pathlib import Path

from dubss.engine import ClassificationFailure
from dubss_llm import DEFAULT_MODELS, DEFAULT_RULES, LLMClassifier

from semantic_classifier.config import load_json, read_provider
from semantic_classifier.evaluation import read_cases

DATA = Path(__file__).resolve().parents[2] / "data"
MODEL = "qwen/qwen3.6-27b"
TOP_K = 5


class Playground:
    def __init__(self, *, models=DEFAULT_MODELS):
        spec = load_json(DEFAULT_RULES)
        settings = read_provider(models, "openrouter")
        if settings["model"] != MODEL:
            raise ValueError(f"Playground requires {MODEL}")
        settings.update(rank_limit=TOP_K, require_full_ranking=True)
        # Change the global ranking instruction in memory, leaving the evaluation unchanged.
        order = next(rule for rule in spec["global_rules"] if rule["id"] == "G7")
        order["text"] = (
            "Decide the single best label independently. Then add four different "
            "alternatives in descending order of relevance. Keep the first decision "
            "unchanged. Copy names literally including Chinese. Never repeat a label."
        )
        self.engine = LLMClassifier(
            rules=spec, provider="openrouter", models={"openrouter": settings}, retry_top1=False
        )
        self.rules = {o["id"]: o for o in spec["options"]}
        with (DATA / "intents.csv").open(encoding="utf-8-sig") as f:
            self.intents = {
                row["意图编码"]: {"label": row["中文含义"], "category": row["分类"]}
                for row in csv.DictReader(f)
                if row["绑定识别提示词"] == "是"
            }
        if tuple(self.intents) != self.engine.labels or len(self.rules) != 91:
            raise ValueError("The intent table and the 91 active rules must agree")
        self.examples = [
            {"id": c.id, "text": c.text, "expected": c.expected, "source": split}
            for split in ("uat", "checks")
            for c in read_cases(DATA / f"{split}.jsonl")
            if not c.id.startswith("M") and len(c.text.splitlines()) == 1
        ]

    def info(self):
        return {
            "model": MODEL,
            "ready": bool(os.getenv("OPENROUTER_API_KEY", "").strip()),
            "intents": self.intents,
            "examples": self.examples,
        }

    def classify(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("请输入一条待分类的消息。")
        if text.splitlines() != [text]:
            raise ValueError("仅支持单轮输入，请将消息放在一行。")
        try:
            result = self.engine.classify(text, top_k=TOP_K, capture=True)
            ranking = result["ranking"]
            calls = result["calls"]
            elapsed = result["model_call_ms"]
        except ClassificationFailure as exc:
            ranking = []
            calls = exc.calls
            elapsed = exc.model_call_ms
        return {
            "ranking": ranking,
            "rules": {code: self.rules[code] for code in ranking},
            "calls": calls,
            "model_call_ms": elapsed,
        }
