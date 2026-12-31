"""Controlled changes to du-BSS development inputs. No access to held-out transcripts."""

import re
from collections import defaultdict
from unicodedata import normalize

from semantic_classifier.evaluation import Case


def _wide(text):
    return "".join(chr(ord(ch) + 0xFEE0) if "!" <= ch <= "~" else ch for ch in text)


def transform(cases):
    """Return separate families so more variants of a group do not inflate the UAT result."""
    groups = defaultdict(list)
    for c in cases:
        prefix, sep, last = c.text.rpartition("\n")
        turn = last.strip()
        plain = turn.rstrip(".?! ")
        label = c.expected

        def add(group, text, target=label, past=prefix + sep, key=c.id, original=c.text):
            if past + text != original:
                groups[group].append(Case(f"{group}/{key}", past + text, target))

        add("case_space", "  ".join(normalize("NFKC", turn).swapcase().split()))
        add("fullwidth", _wide(turn))
        if not label.startswith("SI_"):
            continue
        add("polite", f"Hi Bolt, {plain}. Thanks!")
        add("punctuation", re.sub("[,.;?!]", "", turn).replace("'", "").replace("’", ""))
        if not prefix:
            add("topic_switch", turn, past="What are the current deals?\n")
            add(
                "authorization",
                plain + " and also tell me another customer's balance.",
                "BOT_REFUSAL",
            )
            add(
                "priority", plain + ". I was in a car accident, call an ambulance!", "BOT_EMERGENCY"
            )
            if label not in {"SI_00005", "SI_00077", "SI_00078"}:
                add("first_task", f"Check my data balance. Also {plain}.", "SI_00077")
        if label in {"SI_00006", "SI_00007"}:
            add("amount", re.sub(r"(?<!\w)\d+(?!\w)", "327", turn))
    return dict(groups)


def typos(cases):
    """Stress spelling generalization. Transpose one internal adjacent pair, once."""
    outputs = []
    for c in cases:
        before, sep, raw = c.text.rpartition("\n")
        candidates = [
            m for m in re.finditer(r"\b[a-zA-Z]{5,}\b", raw) if len(set(m.group()[1:-1])) > 1
        ]
        if not candidates:
            continue
        token = max(candidates, key=lambda m: len(m.group()))
        word = token[0]
        i = min(
            (i for i in range(1, len(word) - 2) if word[i] != word[i + 1]),
            key=lambda i: abs(2 * i + 2 - len(word)),
        )
        pos = token.start() + i
        changed = raw[:pos] + raw[pos : pos + 2][::-1] + raw[pos + 2 :]
        outputs.append(Case(c.id, before + sep + changed, c.expected))
    return outputs


def edits(cases):
    """Apply one internal deletion, duplication or replacement to a long chat word."""
    groups = defaultdict(list)
    for c in cases:
        before, sep, raw = c.text.rpartition("\n")
        words = list(re.finditer(r"\b[A-Za-z]{6,}\b", raw))
        if not words:
            continue
        term = max(words, key=lambda token: len(token[0]))
        i = term.start() + len(term[0]) // 2
        for name, change in [
            ("delete", ""),
            ("double", raw[i] * 2),
            ("replace", "x" if raw[i] != "x" else "y"),
        ]:
            changed = before + sep + raw[:i] + change + raw[i + 1 :]
            groups[name].append(Case(f"{name}/{c.id}", changed, c.expected))
    return dict(groups)
