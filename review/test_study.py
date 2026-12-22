"""Synthetic receipts and measurements only. No SSH, model client or GPU."""
import json
import tempfile
import time
from pathlib import Path

from budget import CAP, TOTAL, UNIT, Ledger
from study import ARMS, order_for, search


def run(arm, events, gain=0.0):
    prompts, measured = [], []

    def ask(prompt, attempt, timeout):
        prompts.append(prompt)
        event = events[len(prompts)-1]
        if event == "timeout":
            raise TimeoutError
        menu = json.loads(prompt.split("\nCode:\n", 1)[0].splitlines()[-1])["offered"]
        direction = next(iter(menu))
        text = json.dumps(dict(arm=direction, edits=menu[direction]["legal"][0], note="offline"))
        x, y = {1:(400,510), 2:(800,1020), 23:(5200,12880), "cut":(400,510)}[event]
        return dict(model="glm-5.4", request_id=attempt, message_id=attempt, input_bound=6000,
                    stop="max_tokens" if event=="cut" else "end_turn", text=text,
                    usage=dict(input_tokens=x-100, cache_read_input_tokens=50,
                               cache_creation_input_tokens=50, output_tokens=y))

    def measure(tag, a, b, seed, mode, deadline):
        measured.append(mode)
        return dict(status="completed", gain=gain, ratio=1-gain, speedup=1/(1-gain))

    with tempfile.TemporaryDirectory() as tmp:
        limits = dict(observed_at=time.time()-1, expires_at=time.time()+300,
                      five_hour_units=TOTAL, weekly_units=TOTAL)
        ledger = Ledger(Path(tmp), limits)
        try:
            result = search(1, arm, .01, ledger, ask, measure, Path(tmp))
        except TimeoutError:
            assert ledger.pending and events[-1]=="timeout" and len(prompts)==len(events)
            assert len(ledger.calls)==len(events)-1 and "final" not in measured
            return None
        assert not ledger.pending and len(ledger.calls)==len(events)
        assert measured.count("search")==len(result["rows"]) and measured[-1]=="final"
        if events[0]=="cut":
            assert prompts[0]==prompts[1] and ledger.calls[0]["truncated"]
            assert ledger.calls[1]["retry"]==1 and ledger.calls[1]["round"]==1
        return result


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("enable assertions")
    for arm in ARMS:
        full = run(arm, ["cut"] + [1]*8)
        rows = full["rows"]
        kinds = [r["decision"]["kind"] for r in rows]
        expected = {"A":["agent_choice"]*8, "R":["rotation"]*8, "U":["uniform"]*8,
                    "B":["initialization"]*3+["score_based"]*5}
        assert kinds==expected[arm] and full["spent"]==9*UNIT and full["cost"]==CAP
        assert rows[0]["retries"]==1 and rows[0]["points"]==2
        if arm=="R":
            assert [r["direction"] for r in rows]==(order_for(1)*3)[:8]
        assert sum(r["score_based"] for r in rows)==(5 if arm=="B" else 0)
        assert len(run(arm, [23,1])["rows"])==2
        over = run(arm, [23,2])
        assert len(over["rows"])==1 and over["cost"]==CAP and over["spent"]==25*UNIT
        assert run(arm, [23,2], .31)["cost"]==23*UNIT
        assert run(arm, ["cut","cut"])["rows"]==[]
        assert run(arm, [1,"timeout"], .31) is None
    print("Synthetic A/R/U/B: retry, exposure, 8 admissions, cap, overrun, truncation and timeout OK")
