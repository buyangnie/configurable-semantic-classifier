"""Test competing strategies and component removals without loading any final split."""

import tomllib
from collections import Counter
from itertools import chain

from paths import ROOT  # isort: split

from algorithms.retrieval import normalize
from combinations import combinations
from evaluate import Classifier, development_sets, evaluate, score
from statistical import Bayes
from transforms import typos

from semantic_classifier.rules import read_rules


def study_groups():
    sets = development_sets()
    human = sets.pop("dev")
    probes = list(chain.from_iterable(sets.values()))
    partnered = list(chain.from_iterable(combinations().values()))
    return {
        "dev": human,
        "probes": probes,
        "paired": partnered,
        "typo": typos(human + probes),
    }


def similarity(c, data):
    config = ROOT / "config"
    labels = c.labels
    opts = read_rules(config / "rules.json").options
    phrases = tomllib.loads((config / "lexicon.toml").read_text())["phrases"]
    word = Bayes(opts, phrases)
    char = Bayes(opts, phrases, trigrams=True, smoothing=500)
    results = {}

    def rank(scores):
        return sorted(labels, key=lambda label: -scores[label])[:10]

    for r in data:
        q = normalize(r.text.split("\n")[-1])
        sparse = c.index.score(q)
        hints = c.phrases.score(q)
        evidence = c.terms.score(q)
        w = word.score(q)
        a = char.score(q)
        options = {
            "lexical": sparse,
            "phrase": hints,
            "nb-word": w,
            "nb-char": a,
            "nb-both": {label: w[label] + a[label] * 0.35 for label in labels},
            "rank": {label: hints[label] + 4 * sparse[label] for label in labels},
            "rank+rules": {
                label: hints[label] + 4 * sparse[label] + c.rule_weight * evidence[label]
                for label in labels
            },
            "rank+nb": {
                label: hints[label] + 4 * sparse[label] + 0.08 * w[label] + 0.025 * a[label]
                for label in labels
            },
        }
        results[r.id] = {k: rank(score) for k, score in options.items()}
    return {k: {cid: rr[k] for cid, rr in results.items()} for k in options}


def ablations():
    """Disable one pass, retaining the fixed vocabulary and all other channels."""
    for remove in (
        "dialogue",
        "relations",
        "guards",
        "actions",
        "phrases",
        "normalization",
        "spelling",
        "backoff",
    ):
        ab = Classifier()
        if remove == "backoff":
            ab.rule_weight = 0
            ab.min_score = float("inf")
        if remove == "spelling":
            ab.spelling = None
        if remove == "guards":
            ab.priority = ()
            ab.guards = ()
        if remove == "actions":
            ab.actions = ()
        if remove == "dialogue":
            ab.dialogue.transitions = []
            ab.dialogue.carry = []
            ab.dialogue.separator = None
            ab.dialogue.focus = []
        if remove == "relations":
            ab.relations.signals = {}
        if remove == "phrases":
            ab.phrases.score = lambda _: Counter()
        if remove == "normalization":
            ab.utterance.clean = lambda text: text
        yield remove, ab


def main():
    c = Classifier()
    for name, data in study_groups().items():
        if len(data) != len({r.id for r in data}):
            raise ValueError("Case ids collide")
        print(f"\n{name} ({len(data)}), hits@1/3/5/10")
        reports = similarity(c, data)
        reports["full"] = evaluate(c, data)[0]
        for which, ranked in reports.items():
            print(which, *score(data, ranked)["hits"].values())
        for remove, ab in ablations():
            ranks = evaluate(ab, data)[0]
            orig = reports["full"]
            fixed = sum(orig[r.id][0] == r.expected and ranks[r.id][0] != r.expected for r in data)
            broke = sum(orig[r.id][0] != r.expected and ranks[r.id][0] == r.expected for r in data)
            print("-" + remove, *score(data, ranks)["hits"].values(), f"full +{fixed} -{broke}")


if __name__ == "__main__":
    main()
