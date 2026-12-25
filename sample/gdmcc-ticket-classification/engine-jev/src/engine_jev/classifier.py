"""Plan B: compact full-label shortlist followed by full-criteria reranking."""

from dataclasses import dataclass
from pathlib import Path

from semantic_classifier import Classifier, Prediction
from semantic_classifier.config import load_rules

from .dataset import TicketCase, format_ticket_text
from .rules import (
    core_rules,
    fallback_codes,
    label_levels,
    validate_stage2_fields,
)


@dataclass(frozen=True, slots=True)
class Stage1Result:
    choice: str
    scores: tuple[tuple[str, float], ...]
    model_call_ms: float


@dataclass(frozen=True, slots=True)
class PlanBResult:
    choice_level2: str
    choice_level1: str
    stage1_choice: str
    stage1_scores: tuple[tuple[str, float], ...]
    stage2_scores: tuple[tuple[str, float], ...]
    shortlist: tuple[str, ...]
    candidates: tuple[str, ...]
    stage1_ms: float
    stage2_ms: float


def _scores(result: Prediction) -> tuple[tuple[str, float], ...]:
    if result.probabilities is None:
        raise ValueError("Two-stage scoring requires a distribution")
    return tuple((code, result.probabilities[code]) for code in result.ranking)


class PlanBClassifier:
    def __init__(
        self,
        rules_path: str | Path,
        *,
        models_path: str | Path | None = None,
        provider: str = "ollama",
        candidate_k: int = 16,
        stage1_fields: tuple[str, ...] = ("definition",),
        stage2_instructions: str | None = None,
        stage2_preserve_order: bool = False,
        fallback_max_rank: int | None = None,
        stage2_fields: tuple[str, ...] | None = None,
        bracket_groups: int | None = None,
        bracket_advance: int = 2,
    ):
        if type(candidate_k) is not int or candidate_k < 2:
            raise ValueError("candidate_k must be an integer of at least 2")
        if bracket_groups is not None and (type(bracket_groups) is not int or bracket_groups < 1):
            raise ValueError("bracket_groups must be a positive integer or None")
        if bracket_groups is not None and candidate_k < 2 * bracket_groups:
            raise ValueError("candidate_k must be at least 2 * bracket_groups for bracket mode")
        if type(bracket_advance) is not int or bracket_advance < 1:
            raise ValueError("bracket_advance must be a positive integer")
        if stage2_instructions is not None and (
            not isinstance(stage2_instructions, str) or not stage2_instructions.strip()
        ):
            raise ValueError("stage2_instructions must be a nonempty string or None")
        if fallback_max_rank is not None and (
            type(fallback_max_rank) is not int or fallback_max_rank < 1
        ):
            raise ValueError("fallback_max_rank must be a positive integer or None")
        self.rules_path = Path(rules_path)
        self.models_path = models_path
        self.provider = provider
        self.candidate_k = candidate_k
        self.stage1_fields = tuple(stage1_fields)
        self.stage2_instructions = stage2_instructions
        self.stage2_preserve_order = bool(stage2_preserve_order)
        self.fallback_max_rank = fallback_max_rank
        self.stage2_fields = validate_stage2_fields(stage2_fields)
        self.bracket_groups = bracket_groups
        self.bracket_advance = bracket_advance

        spec = core_rules(load_rules(self.rules_path))
        full = Classifier(spec, provider=provider, models=models_path)
        if full.backend != "systemone":
            raise ValueError("engine-jev requires a System One provider")
        self.labels = full.labels
        self.full_signature = full.signature
        self.label_meta = full.label_meta
        ticket_rules = {"intent": spec, "label_meta": self.label_meta}
        self.level_map = label_levels(ticket_rules)
        self.fallbacks = fallback_codes(ticket_rules)
        self.settings = full.settings
        self._stage1 = full.project(fields=self.stage1_fields)
        self._stage2 = full
        if self.stage2_instructions is not None:
            self._stage2 = Classifier(
                {**spec, "instructions": self.stage2_instructions},
                provider=provider, models={provider: self.settings},
            )
        if self.stage2_fields is not None:
            self._stage2 = self._stage2.project(fields=self.stage2_fields)
        self.stage1_signature = self._stage1.signature

    def shortlist_text(self, text: str) -> Stage1Result:
        s1 = self._stage1.classify(text)
        return Stage1Result(
            choice=s1.choice,
            scores=_scores(s1),
            model_call_ms=s1.model_call_ms if s1.model_call_ms is not None else 0.0,
        )

    def _stage2_classifier(self, codes) -> Classifier:
        if not self.stage2_preserve_order:
            wanted = set(codes)
            codes = tuple(code for code in self.labels if code in wanted)
        return self._stage2.subset(codes)

    def rerank_text(self, text: str, stage1: Stage1Result) -> PlanBResult:
        shortlist = tuple(code for code, _ in stage1.scores[: self.candidate_k])
        short_set = set(shortlist)
        rank_of = {code: i + 1 for i, (code, _) in enumerate(stage1.scores)}

        if self.bracket_groups is not None:
            n = len(shortlist)
            g = self.bracket_groups
            base, rem = divmod(n, g)
            groups = []
            start = 0
            for i in range(g):
                size = base + (1 if i < rem else 0)
                if size < 2:
                    raise ValueError(
                        f"bracket group {i} would have {size} candidates (<2); lower bracket_groups or raise candidate_k"
                    )
                groups.append(shortlist[start : start + size])
                start += size
            winners: set[str] = set()
            s2_total_ms = 0.0
            for group_codes in groups:
                gs = self._stage2_classifier(group_codes).classify(text)
                s2_total_ms += gs.model_call_ms if gs.model_call_ms is not None else 0.0
                winners.update(gs.ranking[: self.bracket_advance])
            finalists = sorted(winners, key=lambda c: rank_of.get(c, 9999))
            extra = tuple(
                code
                for code in self.fallbacks
                if code not in set(finalists)
                and (
                    self.fallback_max_rank is None
                    or rank_of.get(code, len(stage1.scores) + 1) <= self.fallback_max_rank
                )
            )
            final_pool = tuple(finalists) + extra
            if len(final_pool) < 2:
                raise RuntimeError("bracket final pool has fewer than 2 candidates")
            s2 = self._stage2_classifier(final_pool).classify(text)
            s2_total_ms += s2.model_call_ms if s2.model_call_ms is not None else 0.0
            return PlanBResult(
                choice_level2=s2.choice,
                choice_level1=self.level_map[s2.choice],
                stage1_choice=stage1.choice,
                stage1_scores=stage1.scores,
                stage2_scores=_scores(s2),
                shortlist=shortlist,
                candidates=final_pool,
                stage1_ms=stage1.model_call_ms,
                stage2_ms=s2_total_ms,
            )
        extra = tuple(
            code
            for code in self.fallbacks
            if code not in short_set
            and (
                self.fallback_max_rank is None
                or rank_of.get(code, len(stage1.scores) + 1) <= self.fallback_max_rank
            )
        )
        candidates = shortlist + extra

        stage2 = self._stage2_classifier(candidates)
        s2 = stage2.classify(text)
        return PlanBResult(
            choice_level2=s2.choice,
            choice_level1=self.level_map[s2.choice],
            stage1_choice=stage1.choice,
            stage1_scores=stage1.scores,
            stage2_scores=_scores(s2),
            shortlist=shortlist,
            candidates=candidates,
            stage1_ms=stage1.model_call_ms,
            stage2_ms=s2.model_call_ms if s2.model_call_ms is not None else 0.0,
        )

    def predict_text(self, text: str) -> PlanBResult:
        return self.rerank_text(text, self.shortlist_text(text))

    def predict(self, case: TicketCase) -> PlanBResult:
        return self.rerank_text(case.text, self.shortlist(case))

    def shortlist(self, case: TicketCase) -> Stage1Result:
        return self.shortlist_text(format_ticket_text(case.title, case.description))

    def rerank(self, case: TicketCase, stage1: Stage1Result) -> PlanBResult:
        return self.rerank_text(case.text, stage1)
