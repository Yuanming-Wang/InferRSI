"""One isolated, supported coding client. No API fallback and no account on the device."""
import http.client
import json
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlsplit
import os
import subprocess
import tempfile
from pathlib import Path

from prepare import encode, read, require, sha

MODEL = "glm-5.4"
ENDPOINT = "https://open.bigmodel.cn/api/anthropic"
CLIENT_SHA = "87e0cb6ae0f4775da388cd3043f4d8097ef961dcddbf55fe90bc61ffc3f57a30"
SYSTEM = ("You are a PyTorch inference engineer. Only solve the coding task in the user message. "
          "Use no tools. Return only the requested JSON.")
MAX_IN, MAX_OUT = 6000, 13000
OPTIONS = ["-p", "--bare", "--no-session-persistence", "--strict-mcp-config",
           "--setting-sources", "", "--tools", "", "--max-turns", "1", "--model", MODEL,
           "--system-prompt", SYSTEM, "--output-format", "stream-json", "--verbose",
           "--include-partial-messages"]
ENV = {
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "DISABLE_AUTOUPDATER": "1",
    "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(MAX_OUT), "CLAUDE_CODE_MAX_RETRIES": "0",
    "CLAUDE_CODE_MAX_TURNS": "1", "API_TIMEOUT_MS": "160000",
    **{"ANTHROPIC_DEFAULT_" + k + "_MODEL": MODEL for k in ("HAIKU", "SONNET", "OPUS")},
}


def invoke(cli, prompt, attempt, timeout, port, ticket):
    # No subscriber credentials enter the CLI sandbox or the loopback connection.
    url = f"http://127.0.0.1:{port}"
    token = ticket
    with tempfile.TemporaryDirectory() as tmp:
        env = {k: v for k, v in os.environ.items() if k.upper() in {
            "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PATH", "PATHEXT", "COMSPEC",
            "PROGRAMFILES", "PROGRAMFILES(X86)", "LANG", "OS",
        }}
        env.update(ENV, ANTHROPIC_BASE_URL=url, ANTHROPIC_AUTH_TOKEN=token, HOME=tmp,
                   USERPROFILE=tmp, APPDATA=tmp, LOCALAPPDATA=tmp, CLAUDE_CONFIG_DIR=tmp,
                   ANTHROPIC_CUSTOM_HEADERS="X-Client-Request-Id: " + attempt)
        subprocess.run([str(cli), *OPTIONS], cwd=tmp, env=env, input=prompt.encode(),
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout)


def from_stream(raw, request_id):
    """Use only the provider stream. A zero CLI aggregate on timeout is not a receipt."""
    events = [json.loads(line[5:]) for line in raw.splitlines() if line.startswith(b"data:")]
    starts = [e["message"] for e in events if e["type"] == "message_start"]
    ends = [e for e in events if e["type"] == "message_delta" and e["delta"].get("stop_reason")]
    require(request_id and len(starts) == len(ends) == 1 and events[-1]["type"] == "message_stop"
            and not any(e["type"] == "error" for e in events), "unsettled provider stream")
    msg, end = starts[0], ends[0]
    require(msg["model"] == MODEL and msg["id"], "wrong model or missing message ID")
    usage = dict(msg["usage"])
    usage.update(end["usage"])
    require("output_tokens" in end["usage"], "missing final output count")
    text = "".join(e["delta"]["text"] for e in events if e["type"] == "content_block_delta"
                   and e["delta"]["type"] == "text_delta")
    return dict(request_id=request_id, message_id=msg["id"], model=msg["model"],
                stop=end["delta"]["stop_reason"], text=text,
                usage={k: usage[k] for k in ("input_tokens", "cache_read_input_tokens",
                                             "cache_creation_input_tokens", "output_tokens")})


def check_envelope(body, prompt, counter):
    require(body["model"] == MODEL and body["stream"] is True and body["tools"] == []
            and type(body["max_tokens"]) is int and body["max_tokens"] == MAX_OUT,
            "unapproved model, tool or output limit")
    require(set(body) <= {"model", "stream", "max_tokens", "messages", "system", "tools",
                          "metadata", "thinking", "context_management", "output_config"},
            "unexpected CLI field")
    user, = body["messages"]
    require(user["role"] == "user" and len(user["content"]) == 1
            and user["content"][0]["text"] == prompt, "CLI changed the coding task")
    parts = body["system"] + user["content"]
    require(all(b["type"] == "text" and set(b) <= {"type", "text", "cache_control"}
                for b in parts) and len(parts) == 4 and body["system"][-1]["text"] == SYSTEM,
            "unexpected message structure")
    bound = counter(parts)
    require(type(bound) is int and 0 < bound <= MAX_IN, "unverified or excessive input")
    return bound


class Once(BaseHTTPRequestHandler):
    """A single Claude Code invocation, fixed path, fail closed before any extra POST."""
    def log_message(self, *args):
        pass

    def do_POST(self):
        s = self.server
        if (self.path != "/v1/messages?beta=true" or
                self.headers.get("Authorization") != "Bearer " + s.ticket or
                self.headers.get("X-Client-Request-Id") != s.attempt):
            self.send_error(403)
            return
        if s.consumed:
            s.denied += 1
            self.send_error(403)
            return
        s.consumed = True
        try:
            size = int(self.headers["Content-Length"])
            require(0 < size <= 131072 and not self.headers.get("Transfer-Encoding"), "bad body")
            data = self.rfile.read(size)
            require(len(data) == size, "incomplete body")
            bound = check_envelope(json.loads(data), s.prompt, s.counter)
            remaining = s.deadline - time.monotonic()
            require(remaining > 0, "deadline before dispatch")
            rid, response = s.send(self.headers, data, remaining)
            s.receipt = dict(from_stream(response, rid), input_bound=bound,
                             request_sha256=sha(data), response_sha256=sha(response))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(response)))
            self.send_header("request-id", rid)
            self.end_headers()
            self.wfile.write(response)
        except Exception as exc:
            s.error = type(exc).__name__
            self.send_error(403)


def single_call(cli, prompt, attempt, timeout, counter, send):
    with HTTPServer(("127.0.0.1", 0), Once) as server, ThreadPoolExecutor(1) as pool:
        server.timeout = .1
        server.ticket = secrets.token_hex(24)
        server.attempt, server.prompt, server.counter, server.send = attempt, prompt, counter, send
        server.receipt, server.consumed, server.denied, server.error = None, False, 0, None
        server.deadline = time.monotonic() + timeout
        job = pool.submit(invoke, cli, prompt, attempt, timeout, server.server_port, server.ticket)
        while not job.done():
            server.handle_request()
        if not server.receipt:
            raise ValueError("no authoritative receipt: " + (server.error or "client failure"))
        return dict(server.receipt, blocked_extra_posts=server.denied)


def forward(headers, data, remaining):
    # Only the validated CLI-generated request can reach this fixed provider route.
    # No redirects, SDK retries, secondary endpoint, prompt changes or default credentials.
    bearer = os.environ["GLM_CODING_TOKEN"]
    require(bearer and bearer.isascii() and not any(c.isspace() for c in bearer), "bad token")
    dest = urlsplit(ENDPOINT)
    h = {k: v for k, v in headers.items()
         if k.lower() not in {"authorization", "host", "connection", "accept-encoding", "content-length"}}
    h["Authorization"] = "Bearer " + bearer
    h["Accept-Encoding"] = "identity"
    conn = http.client.HTTPSConnection(dest.hostname, timeout=min(160., remaining))
    try:
        conn.request("POST", dest.path + "/v1/messages?beta=true", data, headers=h)
        resp = conn.getresponse()
        require(resp.status == 200 and resp.getheader("Content-Type","").startswith("text/event-stream"),
                "provider rejected the call")
        raw = resp.read(4 * 1024 * 1024)
        return resp.getheader("request-id") or resp.getheader("x-request-id"), raw
    finally:
        conn.close()
