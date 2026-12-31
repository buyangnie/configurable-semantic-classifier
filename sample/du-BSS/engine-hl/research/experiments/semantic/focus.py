"""Resolve an omitted object by reclassifying a local counterfactual request."""

import re
import tomllib


class Focus:
    def __init__(self, compiler, source):
        with source.open("rb") as f:
            spec = tomllib.load(f)
        self.referents = {}
        for obj, labels in spec.get("referents", {}).items():
            for label in labels:
                if label in self.referents:
                    raise ValueError("Duplicate object for intent")
                self.referents[compiler.label(label)] = obj
        self.licenses = [
            (compiler.pattern(k), set(map(compiler.label, labels)))
            for k, labels in spec.get("actions", {}).items()
        ]
        self.clarifies = {
            compiler.label(k): set(map(compiler.label, v))
            for k, v in spec.get("clarifies", {}).items()
        }
        self.series = [
            (
                set(map(compiler.label, row["labels"])),
                re.compile(row["trigger"]),
                row["canonical"],
                compiler.pattern(row["reject"]),
            )
            for row in spec.get("series", [])
        ]
        options = spec["scope"]
        self.pronoun = re.compile(options["pronoun"])
        self.predicate = re.compile(options["predicate"])
        self.attribute = re.compile(options["property"])
        self.block = re.compile(options["block"])
        self.length = options["max_words"]
        self.properties = {
            name: compiler.pattern(value) for name, value in spec.get("properties", {}).items()
        }
        self.bindings = {}
        for code, rows in spec.get("bindings", {}).items():
            self.bindings[compiler.label(code)] = []
            for row in rows:
                prop, target = row.split()
                self.bindings[code].append(
                    (self.properties[prop], code if target == "=" else compiler.label(target))
                )

    def rewrite(self, origin, text):
        if (
            origin not in self.referents
            or len(text.split()) > self.length
            or self.block.fullmatch(text)
        ):
            return
        for labels, prefix, frame, veto in self.series:
            m = prefix.match(text)
            if origin in labels and m and not veto.search(text):
                suffix = text[m.end() :].strip(" ?!,.")
                if suffix:
                    yield frame.format(suffix)
        if (self.attribute.search(text) or self.predicate.match(text)) and self.pronoun.search(
            text
        ):
            yield self.pronoun.sub(self.referents[origin], text, count=1)

    def bind(self, origin, text):
        if (
            origin not in self.bindings
            or len(text.split()) > self.length
            or self.block.fullmatch(text)
        ):
            return
        if not (
            self.properties["selector"].search(text) or self.properties["reference"].search(text)
        ):
            return
        for property_, target in self.bindings.get(origin, ()):
            if property_.search(text):
                return target

    def propose(self, engine, prior, text):
        if prior is None:
            return None
        for action, allowed in self.licenses:
            if action.search(text) and prior not in allowed:
                return
        bound = self.bind(prior, text)
        if bound:
            return bound
        guesses = set()
        for expression in self.rewrite(prior, text):
            result = engine.classify(expression, top_k=1, explain=True)
            if result["reason"] in ("action", "topic", "priority", "guard", "relation"):
                guesses.add(result["choice"])
        if len(guesses) == 1:
            return guesses.pop()
