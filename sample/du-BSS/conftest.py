"""Expose both source trees when running the sample tests from the repository root."""

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

ROOT = Path(__file__).resolve().parent
for path in (ROOT, ROOT / "engine-systemone/src", ROOT / "engine-llm/src"):
    sys.path.insert(0, str(path))


@pytest.fixture
def model_server():
    """Supply the HTTP responses a real endpoint would send, in order."""
    replies, requests = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, payload))
            reply = replies.pop(0)
            status, reply = reply if isinstance(reply, tuple) else (200, reply)
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(reply).encode())

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", replies, requests
        finally:
            server.shutdown()
            thread.join()
