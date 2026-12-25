"""Zero-framework HTTP server exposing JSON APIs and the single-page UI."""

import json
import mimetypes
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from .data import PROJECT_ROOT
from .engine import BatchJobRunner, EngineService
from .store import WorkbenchStore

STATIC_DIR = Path(__file__).resolve().parent / "static"
DEFAULT_PREDICTIONS = (
    PROJECT_ROOT / "results" / "engine-llm" / "test-official-v3-full" / "predictions.jsonl"
)


def _qs_first(qs: dict, key: str, default: str = "") -> str:
    vals = qs.get(key)
    return vals[0] if vals else default


def _qs_int(qs: dict, key: str, default: int) -> int:
    raw = _qs_first(qs, key, "")
    try:
        return int(raw) if raw != "" else default
    except ValueError:
        return default


class WorkbenchHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        store: WorkbenchStore,
        engine: EngineService,
        jobs: BatchJobRunner,
        paths_meta: dict,
    ):
        super().__init__(server_address, WorkbenchHandler)
        self.store = store
        self.engine = engine
        self.jobs = jobs
        self.paths_meta = paths_meta


class WorkbenchHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "AnnotationWorkbench/0.1"

    def log_message(self, format: str, *args) -> None:
        pass

    def _send_bytes(self, status: int, body: bytes, content_type: str, extra_headers: dict | None = None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_json(self, status: int, payload: dict | list) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, body, "application/json; charset=utf-8")

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        if not raw.strip():
            return {}
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("请求体必须是 JSON 对象")
        return data

    def _list_params(self, qs: dict) -> dict:
        return {
            "base": _qs_first(qs, "base", "human_first"),
            "filter_name": _qs_first(qs, "filter", "all"),
            "level1": _qs_first(qs, "level1"),
            "level2": _qs_first(qs, "level2"),
            "q": _qs_first(qs, "q"),
        }

    def do_GET(self) -> None:
        try:
            parts = urlsplit(self.path)
            path = unquote(parts.path)
            qs = parse_qs(parts.query)

            if path in ("/", "/index.html"):
                return self._serve_static("index.html")
            if path.startswith("/static/"):
                return self._serve_static(path[len("/static/") :])
            if path == "/api/health":
                return self._send_json(200, {"ok": True})
            if path == "/api/bootstrap":
                return self._send_json(
                    200,
                    {
                        "taxonomy": {
                            "level1_list": self.server.store.taxonomy["level1_list"],
                            "tree": self.server.store.taxonomy["tree"],
                        },
                        "engine": self.server.engine.config_snapshot(),
                        "paths": self.server.paths_meta,
                        "default_predictions_exists": DEFAULT_PREDICTIONS.exists(),
                    },
                )
            if path == "/api/engine/status":
                return self._send_json(200, self.server.engine.check_status())
            if path == "/api/metrics":
                params = self._list_params(qs)
                return self._send_json(200, self.server.store.metrics(**params))
            if path == "/api/tickets":
                params = self._list_params(qs)
                result = self.server.store.list_tickets(
                    **params,
                    page=_qs_int(qs, "page", 1),
                    page_size=_qs_int(qs, "page_size", 50),
                )
                return self._send_json(200, result)
            if path.startswith("/api/tickets/"):
                ticket_id = path[len("/api/tickets/") :]
                params = self._list_params(qs)
                detail = self.server.store.get_ticket(ticket_id, base=params["base"])
                neighbors = self.server.store.neighbor_ids(ticket_id, **params)
                return self._send_json(200, {"ticket": detail, "neighbors": neighbors})
            if path == "/api/jobs/status":
                return self._send_json(200, self.server.jobs.status())
            if path == "/api/export":
                base = _qs_first(qs, "base", "human_first")
                data = self.server.store.export_xlsx(base=base)
                return self._send_bytes(
                    200,
                    data,
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    {"Content-Disposition": 'attachment; filename="annotation-export.xlsx"'},
                )
            return self._send_json(404, {"error": f"Not found: {path}"})
        except KeyError as exc:
            return self._send_json(404, {"error": f"工单不存在: {exc}"})
        except ValueError as exc:
            return self._send_json(400, {"error": str(exc)})
        except Exception as exc:
            traceback.print_exc()
            return self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

    def _serve_static(self, rel: str) -> None:
        target = (STATIC_DIR / rel).resolve()
        if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
            return self._send_json(404, {"error": "Not found"})
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        if ctype.startswith("text/"):
            ctype += "; charset=utf-8"
        return self._send_bytes(200, target.read_bytes(), ctype)

    def do_POST(self) -> None:
        try:
            parts = urlsplit(self.path)
            path = unquote(parts.path)

            if path == "/api/engine/config":
                body = self._read_json()
                cfg = self.server.engine.configure(
                    base_url=body.get("base_url"),
                    model=body.get("model"),
                    timeout=body.get("timeout"),
                    concurrency=body.get("concurrency"),
                    max_retries=body.get("max_retries"),
                )
                status = self.server.engine.check_status() if body.get("check") else None
                return self._send_json(200, {"engine": cfg, "status": status})

            if path.startswith("/api/tickets/") and path.endswith("/annotate"):
                ticket_id = path[len("/api/tickets/") : -len("/annotate")]
                body = self._read_json()
                base = body.get("base", "human_first")
                ticket = self.server.store.annotate(
                    ticket_id,
                    body.get("level2"),
                    clear=bool(body.get("clear")),
                    base=base,
                )
                return self._send_json(200, {"ticket": ticket})

            if path == "/api/predict":
                body = self._read_json()
                ids = body.get("ticket_ids")
                if not isinstance(ids, list) or not all(isinstance(x, str) for x in ids):
                    raise ValueError("ticket_ids 必须是字符串数组")
                job = self.server.jobs.start(ids, concurrency=body.get("concurrency"))
                return self._send_json(200, job)

            if path == "/api/jobs/pause":
                return self._send_json(200, self.server.jobs.pause())
            if path == "/api/jobs/resume":
                return self._send_json(200, self.server.jobs.resume())
            if path == "/api/jobs/cancel":
                return self._send_json(200, self.server.jobs.cancel())

            if path == "/api/import-predictions":
                body = self._read_json()
                if body.get("default"):
                    if not DEFAULT_PREDICTIONS.exists():
                        return self._send_json(404, {"error": f"默认预测文件不存在: {DEFAULT_PREDICTIONS}"})
                    text = DEFAULT_PREDICTIONS.read_text(encoding="utf-8")
                elif isinstance(body.get("text"), str):
                    text = body["text"]
                elif isinstance(body.get("path"), str) and body["path"].strip():
                    p = Path(body["path"]).expanduser()
                    text = p.read_text(encoding="utf-8-sig")
                else:
                    raise ValueError("请提供预测文件内容、路径或 default=true")
                result = self.server.store.import_jsonl(text)
                return self._send_json(200, result)

            return self._send_json(404, {"error": f"Not found: {path}"})
        except KeyError as exc:
            return self._send_json(404, {"error": f"资源不存在: {exc}"})
        except (ValueError, OSError) as exc:
            return self._send_json(400, {"error": str(exc)})
        except Exception as exc:
            traceback.print_exc()
            return self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})


def create_server(
    host: str,
    port: int,
    store: WorkbenchStore,
    engine: EngineService,
    jobs: BatchJobRunner,
    paths_meta: dict | None = None,
) -> WorkbenchHTTPServer:
    return WorkbenchHTTPServer((host, port), store, engine, jobs, paths_meta or {})
