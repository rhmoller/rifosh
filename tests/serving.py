"""
What the server's tests share (tests/test_server_toy.py on the toy family, and
tests/model/test_server.py on the models): a server process and its HTTP client with only the
standard library, and the checks that are the same for any model.
"""

import json
import os
import re
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request

FAILURES = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILURES.append(what)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, binary, port, model, draft, slots=None, env=None, context=4096,
                 args=()):
        self.base = f"http://127.0.0.1:{port}"
        self.port = port
        drafting = ["--draft", draft] if draft else []
        slotted = ["--slots", str(slots)] if slots else []
        self.proc = subprocess.Popen(
            [binary, "serve", model, *drafting, *slotted, "--port", str(port),
             *(["--context", str(context)] if context else []), *args],
            stderr=subprocess.PIPE, text=True, env=dict(os.environ, **(env or {})))
        # The log is read as it comes: a pipe holds 64 KiB, a few hundred requests' lines, and
        # a server that cannot write its log waits.
        self.log = []
        self.reader = threading.Thread(target=lambda: self.log.extend(self.proc.stderr),
                                       daemon=True)
        self.reader.start()
        deadline = time.time() + 120
        while time.time() < deadline:
            if self.proc.poll() is not None:
                self.reader.join()
                raise RuntimeError("the server exited: " + "".join(self.log))
            try:
                if self.get("/health")["status"] == "ok":
                    return
            except OSError:
                time.sleep(0.05)
        raise RuntimeError("the server did not come up")

    def request(self, method, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data, {"content-type": "application/json"},
                                     method=method)
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    def request_raw(self, path, text):
        """POSTs text as it is: a body the json module would not write."""
        req = urllib.request.Request(self.base + path, text.encode(),
                                     {"content-type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    def get(self, path):
        return json.loads(self.request("GET", path)[1])

    def post(self, path, body):
        status, text = self.request("POST", path, body)
        return status, json.loads(text)

    def stream(self, path, body):
        """The data of each server-sent event, as a client reads them."""
        status, text = self.request("POST", path, dict(body, stream=True))
        events = [e[len("data: "):] for e in text.split("\n\n") if e.startswith("data: ")]
        return status, events

    def stop(self, timeout=120):  # a sanitizer's exit report takes a while
        self.proc.send_signal(signal.SIGTERM)
        try:
            code = self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            code = None
        self.reader.join(timeout=60)
        return code, "".join(self.log)


TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather in a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"]}}}]


def test_endpoints(s):
    models = s.get("/v1/models")
    check(models["object"] == "list" and len(models["data"]) == 1, "/v1/models lists the model")
    status, _ = s.request("OPTIONS", "/v1/chat/completions")
    check(status == 204, "OPTIONS answers 204 (CORS preflight)")
    status, body = s.post("/v1/nope", {})
    check(status == 404 and "error" in body, "an unknown path is 404 with an error object")


def test_connections(s):
    """An idle keep-alive connection must not hold up another (HTTP clients pool them)."""
    port = int(s.base.rsplit(":", 1)[1])
    idle = socket.create_connection(("127.0.0.1", port))
    idle.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n")
    first = idle.recv(4096)
    start = time.time()
    status, _ = s.request("GET", "/v1/models")
    check(first.startswith(b"HTTP/1.1 200") and status == 200 and time.time() - start < 2,
          f"a second connection is answered while the first idles ({time.time() - start:.2f} s)")
    # two requests in one write, on the idle connection: both answered, in order
    idle.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\nGET /nope HTTP/1.1\r\nHost: x\r\n"
                 b"Connection: close\r\n\r\n")
    got = b""
    while True:
        piece = idle.recv(4096)
        if not piece:
            break
        got += piece
    idle.close()
    check(got.count(b"HTTP/1.1 ") == 2 and got.index(b"200 OK") < got.index(b"404"),
          "pipelined requests are answered in order, then the connection closes")


def test_errors(s):
    for body, what in [({"messages": [{"role": "user", "content": "x"}], "temperature": -1},
                        "a temperature out of range"),
                       ({"messages": [{"role": "user", "content": "x"}], "n": 2}, "n = 2"),
                       ({"messages": [{"role": "user", "content": [
                           {"type": "image_url", "image_url": {"url": "x"}}]}]}, "an image"),
                       ({"prompt": "x" * 40000}, "a prompt longer than the context")]:
        path = "/v1/completions" if "prompt" in body else "/v1/chat/completions"
        status, r = s.post(path, body)
        check(status == 400 and isinstance(r.get("error", {}).get("message"), str),
              what + " is refused with a message")
    status, text = s.request("POST", "/v1/chat/completions", None)
    check(status in (400, 411), "a POST without a body is refused")


def exchange(sock, method, path, body=None):
    """One request on an open connection: the status and the body, as JSON."""
    data = b"" if body is None else json.dumps(body).encode()
    sock.sendall(f"{method} {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                 f"Content-Length: {len(data)}\r\n\r\n".encode() + data)
    got = b""
    while b"\r\n\r\n" not in got:
        piece = sock.recv(65536)
        if not piece:
            return 0, {}
        got += piece
    head, _, rest = got.partition(b"\r\n\r\n")
    length = int(re.search(rb"(?i)content-length: *(\d+)", head).group(1))
    while len(rest) < length:
        piece = sock.recv(65536)
        if not piece:
            return 0, {}
        rest += piece
    return int(head.split()[1]), json.loads(rest)


def flood_without_reading(port):
    """A connection with thousands of pipelined requests on it, whose answers nobody takes."""
    deaf = socket.socket()
    deaf.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    deaf.connect(("127.0.0.1", port))
    flood = b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n" * 400000

    def send():
        try:
            deaf.sendall(flood)
        except OSError:
            pass
    threading.Thread(target=send, daemon=True).start()
    return deaf
