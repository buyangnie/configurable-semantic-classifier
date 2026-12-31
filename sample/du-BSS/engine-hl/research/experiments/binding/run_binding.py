"""Local construction of the optional span-based candidate."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ordering"))
from ranker import Ranker  # noqa: E402

# isort: split
from binding import BoundClassifier  # noqa: E402


def create(*, located=True, base=None, config=HERE / "knowledge.toml"):
    engine = base or Ranker()
    return BoundClassifier(
        engine,
        engine.model.semantic.signals.compiler.terms,
        config,
        located=located,
        focus=engine.model.engine.dialogue.parts,
    )


if __name__ == "__main__":
    classifier = create()
    print(
        "Vocabulary",
        len(classifier.grammar.vocabulary),
        "predicates",
        len(classifier.grammar.routes),
    )
    print("Decisions", len({k for k, _, _ in classifier.grammar.routes}))
