"""A small in-process HTTP server that plays back scripted chat-completion replies."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


class FakeEndpoint:
    """Records every request and answers from a script.

    ``script`` holds one entry per expected request: a dict is sent as a 200
    JSON body, a ``(status, body, headers)`` tuple as given. When the script
    runs out, ``default`` decides the reply from the request body.
    """

    def __init__(self):
        self.requests = []
        self.script = []
        self.default = lambda body: chat_reply("ok")
        self.lock = threading.Lock()
        self.base_url = ""

    def next_reply(self, body, headers, path):
        with self.lock:
            self.requests.append({"body": body, "headers": headers, "path": path})
            if self.script:
                return self.script.pop(0)
        return self.default(body)


def chat_reply(content, **message):
    return {"choices": [{"message": {"role": "assistant", "content": content, **message}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7}}


@pytest.fixture
def endpoint(monkeypatch):
    fake = FakeEndpoint()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            reply = fake.next_reply(json.loads(raw), dict(self.headers), self.path)
            status, body, headers = reply if isinstance(reply, tuple) else (200, reply, {})
            data = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for key, value in headers.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):  # keep test output quiet
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    # Never route the loopback test server through a proxy.
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    fake.base_url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    try:
        yield fake
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
