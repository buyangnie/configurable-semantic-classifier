"""Interpret a compact, configurable conjunction/disjunction grammar."""

import tomllib


class FrameSet:
    def __init__(self, signals, path, extras=(), group="frames"):
        with path.open("rb") as fp:
            schema = tomllib.load(fp)
        self.patterns = {
            name: signals.compiler.pattern(source) for name, source in schema["markers"].items()
        }
        self.rules = []
        vocab = set(self.patterns) | set(signals.patterns) | set(extras)
        for label, alternatives in schema[group].items():
            signals.compiler.label(label)
            if not isinstance(alternatives, list) or not alternatives:
                raise ValueError(f"Missing frame conditions for {label}")
            for condition in alternatives:
                positive = []
                negative = set()
                for field in condition.split():
                    terms = set(field.removeprefix("!").split("|"))
                    if not terms <= vocab:
                        raise ValueError(f"Unbound markers {terms - vocab}")
                    if field.startswith("!"):
                        negative.update(terms)
                    else:
                        positive.append(terms)
                if not positive or any(part <= negative for part in positive):
                    raise ValueError(f"Empty or contradictory rule {label!r}")
                self.rules.append((label, positive, negative))

    def match(self, q, observations):
        facts = {name for name, pat in self.patterns.items() if pat.search(q)}
        facts.update(observations)
        return facts, self.resolve(facts)

    def resolve(self, facts):
        matches = {}
        for code, positive, negative in self.rules:
            if not negative.isdisjoint(facts):
                continue
            if all(not group.isdisjoint(facts) for group in positive):
                matches[code] = max(matches.get(code, 0), len(positive))
        return matches
