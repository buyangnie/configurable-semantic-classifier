"""Ordered, bounded batch prediction over files and live input streams."""

import json
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from queue import SimpleQueue
from threading import Event, Semaphore, Thread
from typing import Protocol

from .client import DecisionError
from .config import unique_keys
from .prediction import validate_top_k


class Predictor(Protocol):
    def classify_dict(self, text: str, *, top_k: int | None = None) -> dict: ...


def _predict_line(classifier: Predictor, raw: str, top_k: int | None) -> dict:
    case_id = None
    try:
        if raw.lstrip().startswith("{"):
            data = json.loads(raw, object_pairs_hook=unique_keys)
            if "id" in data:
                if not isinstance(data["id"], str) or not data["id"].strip():
                    raise ValueError("id must be a nonempty string when present")
                case_id = data["id"]
            if "history" in data:
                raise ValueError("concatenate history into text before classification")
            text = data.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("text must be a nonempty string")
        else:
            text = raw.rstrip("\r\n")
    except (ValueError, RecursionError) as exc:
        return {"id": case_id, "error": f"invalid input line: {exc}"}
    try:
        return {"id": case_id, **classifier.classify_dict(text, top_k=top_k)}
    except (ValueError, DecisionError) as exc:
        return {"id": case_id, "error": str(exc)}


def iter_predictions(
    classifier: Predictor,
    lines: Iterable[str],
    *,
    top_k: int | None = None,
    concurrency: int = 4,
    fail_fast: bool = False,
) -> Iterator[dict]:
    """One result per nonblank line. Strict fail-fast never sends a later input."""
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    validate_top_k(top_k)
    inputs = (line for line in lines if line.strip())
    if concurrency == 1 or fail_fast:
        for line in inputs:
            result = _predict_line(classifier, line, top_k)
            yield result
            if fail_fast and "error" in result:
                return
        return

    # A live input can block on the next read even after the first response is ready.
    # Queue futures in input order and return a slot only when the consumer advances.
    pending: SimpleQueue[Future[dict] | BaseException | None] = SimpleQueue()
    slots = Semaphore(2 * concurrency)
    stopped = Event()
    pool = ThreadPoolExecutor(max_workers=concurrency)

    def produce() -> None:
        try:
            while not stopped.is_set():
                slots.acquire()
                if stopped.is_set():
                    break
                line = next(inputs, None)
                if line is None or stopped.is_set():
                    break
                pending.put(pool.submit(_predict_line, classifier, line, top_k))
        except BaseException as exc:
            pending.put(exc)
        finally:
            pending.put(None)

    reader = Thread(target=produce, daemon=True)
    reader.start()
    try:
        while (item := pending.get()) is not None:
            if isinstance(item, BaseException):
                raise item
            yield item.result()
            slots.release()
    finally:
        stopped.set()
        slots.release()
        pool.shutdown(wait=True, cancel_futures=True)
