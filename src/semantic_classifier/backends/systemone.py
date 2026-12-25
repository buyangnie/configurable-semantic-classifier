"""Compile one System One choice, keeping all business codes local."""

from ..client import DecisionError
from ..rules import Option, Rules


def _criterion(option: Option) -> str:
    return " ".join(
        [
            option.definition,
            *("Include " + v for v in option.include),
            *("Exclude " + v for v in option.exclude),
            *("E.g. " + v for v in option.samples),
        ]
    )


class SystemOne:
    def __init__(self, rules: Rules, settings: dict):
        if len(rules.options) > 255:
            raise ValueError("System One supports at most 255 labels per request")
        self.model = settings["model"]
        self.instructions = rules.instructions
        self.criteria = {opt.name: _criterion(opt) for opt in rules.options}
        self.codes = {opt.name: opt.id for opt in rules.options}
        self.rank_limit = len(self.codes)

    def request(self, text: str) -> dict:
        return {
            "model": self.model,
            "state": text,
            "questions": {
                "question": {
                    "type": "choice",
                    "instructions": self.instructions,
                    "criteria": self.criteria.copy(),
                }
            },
        }

    def parse(self, response: dict) -> tuple[tuple[str, ...], dict[str, float]]:
        answers = response.get("answers")
        answer = answers.get("question") if isinstance(answers, dict) else None
        if not isinstance(answer, dict) or answer.get("type") != "choice":
            raise DecisionError("Missing System One choice answer")
        probs = answer.get("probabilities")
        if not isinstance(probs, dict) or probs.keys() != self.codes.keys():
            raise DecisionError("Returned options differ from the requested criteria")
        if any(type(v) not in (int, float) or not 0 <= v <= 1 for v in probs.values()):
            raise DecisionError("Invalid System One probability")
        values = {code: probs[name] for name, code in self.codes.items()}
        ranking = tuple(sorted(values, key=values.__getitem__, reverse=True))
        return ranking, values
