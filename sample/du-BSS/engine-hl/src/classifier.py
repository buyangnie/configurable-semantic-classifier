"""Local heuristic ranking. The caller supplies one string or a list of previous turns."""

from algorithms.dialogue import Dialogue, Utterance
from algorithms.matching import Compiler, matches
from algorithms.phrases import PhraseIndex, RouteTerms
from algorithms.relations import Relations
from algorithms.retrieval import Index, normalize
from algorithms.spelling import Spelling
from configuration import CONFIG, Configuration
from dubss import format_input

from semantic_classifier.prediction import Prediction, validate_top_k


class Classifier:
    def __init__(self, config=CONFIG):
        data = Configuration(config)
        self.labels = data.labels
        compiler = Compiler(data.terms, self.labels)
        self.index = Index(data.options)
        self.phrases = PhraseIndex(data.phrases)
        self.relations = Relations(compiler, data.roles)
        self.spelling = (
            Spelling(data.vocabulary()) if data.normalization.get("correct_spelling") else None
        )
        self.priority = compiler.group(data.priority)
        self.guards = compiler.group(data.guards)
        self.actions = compiler.group(data.routes.get("actions", []))
        self.topics = compiler.group(data.routes.get("topics", []))
        self.unknown = compiler.group(data.routes.get("unknown", []))
        self.utterance = Utterance(data.normalization)
        self.dialogue = Dialogue(compiler, data.dialogue)
        settings = data.fallback
        self.default = settings.get("unknown")
        if self.default is not None:
            compiler.label(self.default)
        self.exclusive = set(map(compiler.label, settings.get("context_only", [])))
        self.without_topic = settings.get("without_topic", 4.0)
        self.with_topic = settings.get("with_topic", 6.0)
        self.rule_weight = settings.get("rule_weight", 0)
        self.min_score = settings.get("min_score", float("inf"))
        self.min_ratio = settings.get("min_ratio", 1.0)
        self.terms = RouteTerms((self.priority, self.guards, self.actions, self.topics))

    def _routes(self, previous, origin, text, hints=None):
        for code in matches(self.priority, text):
            yield code, "priority"
        parts = self.dialogue.parts(text)
        # Global priorities must see all the requests before any ordinary action wins.
        for code, clauses in self.guards:
            for clause in clauses:
                if clause.matches(parts[0]) or (
                    len(parts) > 1 and any(clause.matches(part) for part in parts[1:])
                ):
                    yield code, "guard"
                    break
        decisions = [tuple(self.relations.decide(part)) for part in parts]
        if any(decisions):
            high = set().union(*decisions)
            for code, _ in self.guards:
                if code in high:
                    yield code, "relation"
        if previous:
            followup = self.dialogue.followup(origin, previous, text)
            if followup is not None:
                yield followup, "dialogue"
        for part, decisions_here in zip(parts, decisions, strict=True):
            for code in decisions_here:
                yield code, "relation"
            for code in matches(self.actions, part):
                yield code, "action"
            if previous and self.dialogue.inherits(origin, part):
                yield origin, "carry"
            topics = list(matches(self.topics, part))
            evidence = hints if hints is not None and part == text else self.phrases.score(part)
            if evidence:
                best = max(evidence, key=evidence.get)
                if best not in self.exclusive and evidence[best] >= (
                    self.with_topic if topics else self.without_topic
                ):
                    yield best, "phrase"
            for code in topics:
                yield code, "topic"

    def _scores(self, query, hints):
        if hints is None:
            hints = self.phrases.score(query)
        lexical = self.index.score(query)
        terms = self.terms.score(query)
        return {
            code: hints[code] + 4 * lexical[code] + self.rule_weight * terms[code]
            for code in self.labels
            if code not in self.exclusive
        }

    def _rank_once(self, previous, origin, query, limit):
        hints = self.phrases.score(query) if limit > 1 else None
        choices = {}
        for code, source in self._routes(previous, origin, query, hints):
            choices.setdefault(code, source)
            if len(choices) == limit:
                return choices
        scores = self._scores(query, hints)
        ranked = sorted(scores, key=scores.get, reverse=True)
        if not choices:
            top = ranked[0]
            runner_up = scores[ranked[1]] if len(ranked) > 1 else 0
            if scores[top] >= self.min_score and scores[top] > self.min_ratio * runner_up:
                choices[top] = "partial"
            backup = next(matches(self.unknown, query), self.default)
            if backup is not None:
                choices.setdefault(backup, "default" if backup == self.default else "fallback")
        for code in ranked:
            if len(choices) >= limit or (scores[code] <= 0 and choices):
                break
            choices.setdefault(code, "retrieval")
        return choices

    def _ranking(self, previous, origin, query, limit):
        original = self._rank_once(previous, origin, query, limit)
        source = next(iter(original.values()))
        if not self.spelling or source not in ("default", "fallback", "topic", "partial", "phrase"):
            return original
        # A corrected token may activate a complete rule. Conflicting parses are a veto.
        proposals = {}
        for candidate in self.spelling.alternatives(query):
            ranked = self._rank_once(previous, origin, candidate, limit)
            code = next(iter(ranked))
            if ranked[code] in ("priority", "guard", "relation", "action", "dialogue", "carry"):
                proposals[code] = ranked
        if len(proposals) == 1:
            code, ranked = proposals.popitem()
            ranked[code] = "spelling_" + ranked[code]
            return ranked
        return original

    def classify(self, text, *, history=(), top_k=10, explain=False):
        """Classify the last line. No user text, session state or score cache is retained."""
        validate_top_k(top_k)
        turns = []
        for turn in format_input(text, history).split("\n"):
            if turn.strip():
                normalized = normalize(turn)
                if self.spelling:
                    normalized = self.spelling.correct(normalized)
                turns.append(self.utterance.clean(normalized))
        previous, origin = None, None
        for turn in turns[:-1]:
            origin = next(iter(self._ranking(previous, origin, turn, 1)))
            previous = turn
        choices = self._ranking(previous, origin, turns[-1], top_k or len(self.labels))
        result = Prediction(tuple(choices), label_count=len(self.labels)).to_dict(top_k)
        if explain:
            result["reason"] = choices[result["choice"]]
            result["sources"] = {code: choices[code] for code in result["ranking"]}
        return result
