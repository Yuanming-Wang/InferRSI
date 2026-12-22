"""Real pinned CLI with loopback-only fixtures, no account, network provider or GPU."""
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

from client import CLIENT_SHA, MODEL, single_call
from prepare import require, sha


def exercise(cli, reason="end_turn", bound=1000):
    requests = []

    def fake(headers, data, seconds):
        body = json.loads(data)
        requests.append((body["model"], body["max_tokens"], len(body["tools"]), headers["X-Client-Request-Id"]))
        if reason == "failure":
            raise TimeoutError
        text = '{"arm":"time-mod","edits":"AC","note":"Reuse timesteps"}'
        usage = {"input_tokens": 1000, "output_tokens": 0, "cache_creation_input_tokens": 0,
                 "cache_read_input_tokens": 0}
        msg = dict(id="msg_offline", model=MODEL, type="message", role="assistant", content=[],
                   stop_reason=None, stop_sequence=None, usage=usage)
        events = [
            dict(type="message_start", message=msg),
            dict(type="content_block_start", index=0, content_block=dict(type="text", text="")),
            dict(type="content_block_delta", index=0, delta=dict(type="text_delta", text=text)),
            dict(type="content_block_stop", index=0),
            dict(type="message_delta", delta=dict(stop_reason=reason, stop_sequence=None),
                 usage=dict(output_tokens=100)),
            dict(type="message_stop"),
        ]
        wire = "".join("event: " + e["type"] + "\ndata: " + json.dumps(e) + "\n\n" for e in events)
        return "req_offline", wire.encode()

    with patch.dict(os.environ, {"GLM_CODING_TOKEN": ""}), patch("http.client.HTTPSConnection",
                                                                  side_effect=AssertionError):
        try:
            receipt = single_call(cli, "Choose a PyTorch edit for time-mod.", "offline-1527", 25,
                                  lambda parts: bound, fake)
        except ValueError:
            if reason != "failure" and bound <= 6000:
                raise
            receipt = None
    print(reason, "input bound", bound, "mock upstream requests", requests,
          "extra locally denied", receipt and receipt["blocked_extra_posts"])
    assert requests == ([] if bound > 6000 else [(MODEL,13000,0,"offline-1527")])
    if bound > 6000 or reason == "failure":
        assert receipt is None
    else:
        assert receipt["request_id"] == "req_offline" and receipt["stop"] == reason
        assert receipt["usage"]["input_tokens"] == 1000 and receipt["usage"]["output_tokens"] == 100


if __name__ == "__main__":
    exe = Path(sys.argv[1]).resolve()
    require(sha(exe.read_bytes()) == CLIENT_SHA, "client version mismatch")
    exercise(exe)
    exercise(exe, "max_tokens")
    exercise(exe, "failure")
    exercise(exe, bound=6001)
