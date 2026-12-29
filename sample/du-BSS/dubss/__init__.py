"""Shared du-BSS input contract for both engines and the UAT converter."""

from collections.abc import Iterable


def format_input(text: str, history: Iterable[str] = ()) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a nonempty string")
    if isinstance(history, (str, bytes)):
        raise ValueError("history must be an iterable of user turn strings")
    turns = list(history)
    if any(not isinstance(turn, str) or not turn.strip() for turn in turns):
        raise ValueError("each history turn must be a nonempty string")
    return "\n".join([*turns, text])
