"""engine-llm wrapper and background batch inference queue."""

import copy
import threading
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from engine_llm.classifier import LLMClassifier
from engine_llm.client import ChatClient
from engine_llm.config import load_json, provider_settings
from engine_llm.dataset import TicketCase
from engine_llm.rules import load_rules


class EngineService:
    def __init__(
        self,
        rules_path: Path | str,
        models_path: Path | str,
        store,
        *,
        provider: str = "splash",
        custom_predict: Callable[[dict], dict] | None = None,
    ):
        self.store = store
        self.provider = provider
        self._lock = threading.RLock()
        self.concurrency = 4
        self.max_retries = 1
        self._classifier: LLMClassifier | None = None
        self._custom_predict = custom_predict
        if custom_predict is not None:
            self.rules = None
            self.settings = {
                "backend": "openai",
                "base_url": "http://127.0.0.1:8000/v1",
                "model": "custom-predictor",
                "timeout": 300,
            }
            return
        self.rules = load_rules(rules_path)
        self.models_doc = load_json(models_path)
        self.settings = copy.deepcopy(provider_settings(self.models_doc, provider))
        self._rebuild_classifier()

    def _rebuild_classifier(self) -> None:
        client = ChatClient(self.settings, provider=self.provider, labels=self.rules.labels)
        self._classifier = LLMClassifier(
            self.rules, client, mode="full", max_retries=self.max_retries
        )

    def config_snapshot(self) -> dict:
        with self._lock:
            return {
                "provider": self.provider,
                "base_url": self.settings["base_url"],
                "model": self.settings["model"],
                "timeout": self.settings["timeout"],
                "concurrency": self.concurrency,
                "max_retries": self.max_retries,
                "custom": self._custom_predict is not None,
            }

    def configure(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        concurrency: int | None = None,
        max_retries: int | None = None,
    ) -> dict:
        with self._lock:
            settings = copy.deepcopy(self.settings)
            if base_url is not None:
                settings["base_url"] = base_url.strip()
            if model is not None:
                settings["model"] = model.strip()
            if timeout is not None:
                settings["timeout"] = timeout
            if concurrency is not None:
                if type(concurrency) is not int or not 1 <= concurrency <= 16:
                    raise ValueError("并发数必须是 1~16 的整数")
                self.concurrency = concurrency
            if max_retries is not None:
                if type(max_retries) is not int or not 0 <= max_retries <= 5:
                    raise ValueError("max_retries 必须是 0~5 的整数")
                self.max_retries = max_retries
            settings.setdefault("backend", "openai")
            settings.setdefault("temperature", 0)
            settings.setdefault("max_tokens", 2048)
            settings.setdefault("response_format", "label_enum")
            settings.setdefault("reasoning_effort", "low")
            if self._custom_predict is not None:
                self.settings = settings
            else:
                self.settings = provider_settings({self.provider: settings}, self.provider)
                self._rebuild_classifier()
            return self.config_snapshot()

    def check_status(self) -> dict:
        cfg = self.config_snapshot()
        url = cfg["base_url"].rstrip("/") + "/models"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=3) as resp:
                body = resp.read(4096).decode("utf-8", errors="replace")
                return {**cfg, "connected": True, "detail": body[:200]}
        except Exception as exc:
            return {
                **cfg,
                "connected": False,
                "detail": f"{type(exc).__name__}: {exc}"[:300],
            }

    def predict_one(self, ticket_id: str) -> dict:
        ticket = self.store.tickets.get(ticket_id)
        if ticket is None:
            raise KeyError(ticket_id)
        try:
            if self._custom_predict is not None:
                raw = self._custom_predict(ticket)
            else:
                case = TicketCase(
                    id=ticket_id,
                    title=ticket["model_title"],
                    description=ticket["model_description"],
                    level1="",
                    level2="",
                )
                raw = asdict(self._classifier.predict(case))
            self.store.save_prediction_ok(ticket_id, raw)
            return {"ok": True, "ticket_id": ticket_id, "prediction": self.store.get_ticket(ticket_id)["pred"]}
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            self.store.save_prediction_error(ticket_id, msg)
            return {"ok": False, "ticket_id": ticket_id, "error": msg}


class BatchJobRunner:
    """Runs queued ticket IDs on a bounded thread pool with pause/resume/cancel."""

    def __init__(self, engine: EngineService):
        self.engine = engine
        self._lock = threading.RLock()
        self._ids: list[str] = []
        self._cursor = 0
        self._active: set[str] = set()
        self._running = False
        self._pause_event = threading.Event()
        self._cancel_event = threading.Event()
        self._completed = 0
        self._failed = 0
        self._concurrency = 1
        self._started_at: str | None = None
        self._finished_at: str | None = None
        self._thread: threading.Thread | None = None

    def start(self, ticket_ids: list[str], concurrency: int | None = None) -> dict:
        ids = list(dict.fromkeys(tid for tid in ticket_ids if tid in self.engine.store.tickets))
        if not ids:
            raise ValueError("没有需要推理的工单")
        with self._lock:
            if self._running:
                raise ValueError("已有正在运行的批量推理任务，请等待完成或先取消")
            conc = concurrency if concurrency is not None else self.engine.concurrency
            if type(conc) is not int or not 1 <= conc <= 16:
                raise ValueError("并发数必须是 1~16 的整数")
            self._ids = ids
            self._cursor = 0
            self._active = set()
            self._running = True
            self._completed = 0
            self._failed = 0
            self._concurrency = conc
            self._pause_event.set()
            self._cancel_event.clear()
            self._started_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            self._finished_at = None
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
            return self.status()

    def _run(self) -> None:
        try:
            with ThreadPoolExecutor(max_workers=self._concurrency) as pool:
                futures = [pool.submit(self._worker_loop) for _ in range(self._concurrency)]
                for f in futures:
                    f.result()
        finally:
            with self._lock:
                self._running = False
                self._active.clear()
                self._finished_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    def _worker_loop(self) -> None:
        while True:
            if self._cancel_event.is_set():
                return
            if not self._pause_event.is_set():
                self._pause_event.wait(timeout=0.5)
                continue
            with self._lock:
                if self._cursor >= len(self._ids):
                    return
                tid = self._ids[self._cursor]
                self._cursor += 1
                self._active.add(tid)
            try:
                result = self.engine.predict_one(tid)
                with self._lock:
                    if result["ok"]:
                        self._completed += 1
                    else:
                        self._failed += 1
            finally:
                with self._lock:
                    self._active.discard(tid)

    def pause(self) -> dict:
        with self._lock:
            if self._running:
                self._pause_event.clear()
        return self.status()

    def resume(self) -> dict:
        with self._lock:
            if self._running:
                self._pause_event.set()
        return self.status()

    def cancel(self) -> dict:
        with self._lock:
            self._cancel_event.set()
            self._pause_event.set()
        return self.status()

    def status(self) -> dict:
        with self._lock:
            processed = self._completed + self._failed
            return {
                "running": self._running,
                "paused": self._running and not self._pause_event.is_set(),
                "cancelling": self._running and self._cancel_event.is_set(),
                "total": len(self._ids),
                "completed": self._completed,
                "failed": self._failed,
                "processed": processed,
                "remaining": max(0, len(self._ids) - self._cursor) if self._running else 0,
                "active_ids": sorted(self._active),
                "concurrency": self._concurrency,
                "started_at": self._started_at,
                "finished_at": self._finished_at,
            }
