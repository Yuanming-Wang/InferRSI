"""Budget and durable receipts. A point is 100,000 integer units in all JSON records."""
import time
import uuid
from collections import Counter

from client import MAX_IN, MAX_OUT, MODEL
from prepare import require, save, sha

UNIT = 100_000
CAP = 24 * UNIT
SEARCH = 2 * CAP
ARM = 24 * SEARCH
TOTAL = 4 * ARM
UPPER = 46 * MAX_IN + 160 * MAX_OUT
KINDS = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens", "output_tokens")


def usage(receipt):
    u = receipt["usage"]
    require(all(type(u[k]) is int and u[k] >= 0 for k in KINDS), "invalid usage")
    x, y = sum(u[k] for k in KINDS[:3]), u["output_tokens"]
    return x, y, 46*x + 160*y


def remaining(spent, arm_spent, total, five_hour, week):
    # Only a single last request may draw on the reserve. Never lend it to another search.
    return min(SEARCH - spent, ARM - arm_spent, TOTAL - total, five_hour, week)


def can_send(spent, arm_spent, total, five_hour, week):
    return (all(type(n) is int and n >= 0 for n in (spent, arm_spent, total, five_hour, week))
            and spent < CAP and remaining(spent, arm_spent, total, five_hour, week) >= UPPER)


class Ledger:
    def __init__(self, root, limits):
        self.root, self.limits = root, limits
        self.arm, self.search = Counter(), Counter()
        self.total, self.calls, self.ids = 0, [], set()
        self.pending = None

    def balances(self, g, arm):
        now = time.time()
        require(self.limits["observed_at"] <= now < self.limits["expires_at"], "expired resource window")
        # Conservative: existing balance never replenished here. Only our settled calls age out.
        recent = sum(c["units"] for c in self.calls if now - c["settled_at"] < 18000)
        return (self.search[g, arm], self.arm[arm], self.total,
                self.limits["five_hour_units"] - recent, self.limits["weekly_units"] - self.total)

    def request(self, g, arm, n, retry, prompt, ask, deadline):
        require(self.pending is None, "unsettled request")
        balances = self.balances(g, arm)
        require(can_send(*balances), "no authorization or insufficient remaining budget")
        attempt = uuid.uuid4().hex
        folder = self.root / "requests" / attempt
        self.pending = attempt
        row = dict(group=g, arm=arm, round=n, retry=retry, attempt=attempt, started_at=time.time(),
                   prompt_sha256=sha(prompt.encode()), before=list(balances), remaining=remaining(*balances))
        save(folder / "intent.json", {**row, "prompt": prompt})
        timeout = min(180., deadline - time.monotonic(), self.limits["expires_at"] - time.time())
        require(timeout > 0, "expired before send")
        receipt = ask(prompt, attempt, timeout)
        # Keep the response private and inert, including a possible discarded program.
        save(folder / "receipt.json", receipt)
        rid = receipt["request_id"]
        require(isinstance(rid, str) and rid.strip() and rid not in self.ids, "missing or repeated receipt")
        require(receipt["model"] == MODEL and receipt["message_id"], "unverified model or message")
        x, y, units = usage(receipt)
        self.ids.add(rid)
        self.search[g, arm] += units
        self.arm[arm] += units
        self.total += units
        row.update(settled_at=time.time(), units=units, input=x, output=y, usage=receipt["usage"],
                   request_id_sha256=sha(rid.encode()), input_bound=receipt["input_bound"],
                   truncated=receipt["stop"] == "max_tokens", stop=receipt["stop"],
                   blocked_extra_posts=receipt.get("blocked_extra_posts", 0),
                   overrun=max(0, self.search[g, arm]-CAP), spent=self.search[g, arm],
                   arm_spent=self.arm[arm], total=self.total)
        self.calls.append(row)
        save(folder / "settled.json", row)
        require(units > 0 or receipt.get("confirmed_zero") is True, "ambiguous zero receipt")
        require(type(row["input_bound"]) is int and x <= row["input_bound"] <= MAX_IN
                and y <= MAX_OUT and units <= UPPER and units <= row["remaining"],
                "provider exceeded an attested bound")
        self.pending = None
        if row["overrun"] or row["truncated"] or row["stop"] != "end_turn":
            return None
        return receipt["text"]
