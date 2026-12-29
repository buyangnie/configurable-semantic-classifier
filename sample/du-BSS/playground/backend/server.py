"""Local-only HTTP adapter for the du-BSS playground."""

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

from semantic_classifier import DecisionError

from .service import Playground

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
    "/mark.svg": ("mark.svg", "image/svg+xml"),
}
MAX_BODY = 64 * 1024


def make_server(app: Playground, port: int = 8765, *, demo=None):
    busy = Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            # Requests and model output should never be written to access logs.
            pass

        def send_bytes(self, status, body, content_type):
            self.send_response(status)
            self.send_header("Content-Type", content_type + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; object-src 'none'; frame-ancestors 'none'; "
                "base-uri 'none'; form-action 'none'",
            )
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, status, value):
            raw = json.dumps(value, ensure_ascii=False, allow_nan=False)
            key = os.environ.get("OPENROUTER_API_KEY", "").strip()
            if key:
                raw = raw.replace(key, "[redacted]")
            self.send_bytes(status, raw.encode(), "application/json")

        def error(self, status, message):
            self.send_json(status, {"error": message})

        def allowed(self):
            host = self.headers.get("Host", "")
            port = self.server.server_port
            if host not in {f"localhost:{port}", f"127.0.0.1:{port}"}:
                return False
            if (
                self.command == "GET"
                and self.path == "/"
                and self.headers.get("Sec-Fetch-Mode") == "navigate"
            ):
                return True
            return self.headers.get("Origin") in (None, f"http://{host}") and self.headers.get(
                "Sec-Fetch-Site"
            ) not in {"cross-site", "same-site"}

        def do_GET(self):
            if not self.allowed():
                return self.error(403, "仅限本地访问。")
            if self.path == "/api/info":
                return self.send_json(200, {**app.info(), "demo": demo})
            asset = ASSETS.get(self.path.partition("?")[0])
            if not asset:
                return self.error(404, "未找到资源。")
            path, content_type = asset
            self.send_bytes(200, (FRONTEND / path).read_bytes(), content_type)

        def do_POST(self):
            if not self.allowed():
                return self.error(403, "仅接受本地同源请求。")
            if self.path != "/api/classify":
                return self.error(404, "未找到接口。")
            if self.headers.get_content_type() != "application/json":
                return self.error(415, "仅支持 JSON。")
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_BODY:
                    return self.error(413, "请输入一条简短的消息。")
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict) or set(body) not in ({"text"}, {"text", "model"}):
                    return self.error(400, "仅支持单条 text 输入。")
                if isinstance(body["text"], str):
                    body["text"].encode("utf-8")
            except (ValueError, RecursionError):
                return self.error(400, "请输入有效的 JSON。")
            if not os.environ.get("OPENROUTER_API_KEY", "").strip():
                return self.error(503, "请在服务端配置 OPENROUTER_API_KEY。")
            if not busy.acquire(blocking=False):
                return self.error(429, "还有一次分类正在运行，请稍后再试。")
            try:
                result = app.classify(**body)
            except ValueError as exc:
                return self.error(400, str(exc))
            except DecisionError:
                return self.error(502, "请求未发出，请检查服务端的 OpenRouter 配置。")
            finally:
                busy.release()
            self.send_json(200 if result["ranking"] else 502, result)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
