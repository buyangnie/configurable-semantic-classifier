"""Single-edit correction without a dictionary outside the active configuration."""

import re
from collections import defaultdict

_WORD = re.compile(r"(?<![\w@./:])[a-z]{5,32}(?![\w@/])")
_LEXEME = re.compile(r"[a-z]{4,32}")


def _words(node):
    if isinstance(node, str):
        yield from _LEXEME.findall(node.casefold())
    elif isinstance(node, dict):
        for child in node.values():
            yield from _words(child)
    elif isinstance(node, (list, tuple)):
        for child in node:
            yield from _words(child)


def _one_edit(a, b):
    """Compare interiors with equal first and last characters and length delta <= 1."""
    if len(a) < len(b):
        a, b = b, a
    for i, ch in enumerate(b[1:], 1):
        if a[i] != ch:
            j = i + 1 if len(a) == len(b) else i
            return a[i + 1 :] == b[j:]
    return len(a) > len(b)


def _one_move(a, b):
    """A displaced character leaves the same string after one deletion on each side."""
    if len(a) != len(b) or len(a) < 7:
        return False
    first = next((i for i, ch in enumerate(a) if ch != b[i]), len(a))
    last = len(a) - 1
    while last >= first and a[last] == b[last]:
        last -= 1
    if first >= last:
        return False
    return (a[first] == b[last] and a[first + 1 : last + 1] == b[first:last]) or (
        a[last] == b[first] and a[first:last] == b[first + 1 : last + 1]
    )


class Spelling:
    def __init__(self, documents):
        self.words = set(_words(documents))
        actual = self.words.copy()
        for word in actual:
            stem = word.removesuffix("e")
            if not word.endswith(("s", "ed", "ing")):
                self.words.update((word + "s", stem + "ed", stem + "ing"))
            elif word.endswith("s"):
                self.words.add(word[:-1])
        self.buckets = defaultdict(list)
        for word in sorted(actual):
            if len(word) >= 5:
                self.buckets[word[0], word[-1], len(word)].append(word)

    def candidates(self, word):
        for size in (len(word), len(word) + 1, len(word) - 1):
            for other in self.buckets.get((word[0], word[-1], size), ()):
                if _one_edit(word, other) or _one_move(word, other):
                    yield other

    def alternatives(self, text):
        """Test one uncertain word only. Never combine speculation across a request."""
        for match in _WORD.finditer(text):
            token = match.group()
            if token not in self.words:
                options = list(self.candidates(token))
                if 1 <= len(options) <= 3:
                    for other in options:
                        yield text[: match.start()] + other + text[match.end() :]
                    return

    def replace(self, match):
        word = match.group()
        if word in self.words:
            return word
        swaps = set()
        for i in range(len(word) - 1):
            swapped = word[:i] + word[i + 1] + word[i] + word[i + 2 :]
            if swapped in self.words:
                swaps.add(swapped)
        if len(swaps) == 1:
            return swaps.pop()
        if len(word) < 6:
            return word
        options = self.candidates(word)
        best = next(options, word)
        return word if next(options, None) else best

    def correct(self, text):
        return _WORD.sub(self.replace, text)
