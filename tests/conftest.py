import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest


@pytest.fixture
def server(monkeypatch):
    # The test server only binds loopback. Avoid a reverse DNS lookup during bind.
    monkeypatch.setattr(socket, "getfqdn", lambda *args: "localhost")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            # Keep server access logs out of the CLI's stderr.
            pass

        def do_POST(self):
            self.server.received = (
                self.path,
                self.headers.get("Authorization"),
                json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
            )
            self.send_response(self.server.status)
            self.end_headers()
            self.wfile.write(self.server.body)

    with HTTPServer(("127.0.0.1", 0), Handler) as httpd:
        httpd.status = 200
        httpd.body = json.dumps(
            {"answers": {"intent": {"type": "choice", "probabilities": {"a": 0.3, "b": 0.7}}}}
        ).encode()
        thread = threading.Thread(target=httpd.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        try:
            yield httpd
        finally:
            httpd.shutdown()
            thread.join()
