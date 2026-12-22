"""Paired searches. The model supplies choices of pre-reviewed edits, never executable text."""
import csv
import itertools
import json
import math
import sys
import time
from pathlib import Path

from budget import CAP, UNIT
from prepare import BUNDLE, INPUTS, encode, read, require, save, sha, snapshot

require(__debug__ and sha(encode(snapshot(INPUTS))) == BUNDLE, "run prepare.py; changed or missing inputs")
sys.dont_write_bytecode = True
sys.path.insert(0, str(INPUTS))
import edits
from inferrsi.harness.manager import _direction_policy as policy
sys.path.pop(0)
require(Path(policy.__file__).resolve().is_relative_to(INPUTS), "incorrect installed policy")
require(Path(edits.__file__).resolve().is_relative_to(INPUTS), "incorrect edit catalogue")
PLAN = read(INPUTS/"plan/common.json")
CK = read(INPUTS/"checkpoint.json")
START = CK["best"]
TARGET = PLAN["calibration_candidate"]
ARMS = "ARUB"
DIRECTIONS = PLAN["directions"]
with (INPUTS/"plan/paired-order.csv").open(encoding="ascii", newline="") as f:
    SCHEDULE = list(csv.DictReader(f))

PROMPT = """Optimize the supplied PyTorch BF16 denoiser on a MetaX C550. Reduce latency from the shared checkpoint by 30% early, then maximize speed within 24 points and 8 attempts. A request includes prefill, 8 Euler steps and trajectory outputs. The three measured shapes have 32+96,64+192,96+384 tokens, widths 256,384,512 and 2/3/4 layers. Speedup is the geometric mean of paired per-shape median ratios. All five cases must pass FP32 trajectory checks. Only measured gains strictly above epsilon replace the incumbent. Inputs and outputs including reasoning cost 4.6 and 16 standard points per 10000 tokens respectively.
Choose ONE offered direction and one listed legal string. It replaces only that direction's changes, preserving all others. You choose the edit program. A fixed compiler implements it. Reply only with a JSON object with arm (exact name), edits (legal string), and note (brief technical justification under 25 words)."""
MASKS = {"".join(letter for j, letter in enumerate("ABCD") if m & (1 << j)): m for m in range(1,16)}


def branch(epsilon):
    hit = policy.plateau({"plateau":{"window":3,"epsilon":epsilon}}, CK["rows"], "minimize")
    require(hit is not None and hit == {**CK["plateau"], "epsilon":epsilon}, "plateau moved")
    require(all(r["reference_epoch"] == PLAN["branch"]["epoch"] for r in CK["rows"]), "epoch changed")
    return hit


def config(order, epsilon, alpha=.02):
    return policy.freeze(policy.validate(dict(schema_version=1, id="ucb", attempt_cap=8, alpha=alpha,
        mechanisms=[dict(id=d, skills=[]) for d in order], plateau=dict(window=3, epsilon=epsilon))))


def order_for(g):
    return [DIRECTIONS[a] for a in SCHEDULE[g-1]["direction_order"]]


def decision(g, arm, rows, cfg, state, excluded=()):
    order = policy.order_of(cfg)
    n = len(rows)+1
    available = [a for a in order if a not in excluded]
    if not available:
        return None
    scores = {}
    if len(available) == 1:
        kind, offered = "singleton", available
    elif arm == "A":
        kind, offered = "agent_choice", available
    elif arm == "R":
        start = (order.index(rows[-1]["direction"])+1) % len(order) if rows else 0
        cycle = order[start:] + order[:start]
        kind, offered = "rotation", [next(a for a in cycle if a in available)]
    elif arm == "U":
        rng = policy.selection_stream(1527000+g, state["epoch"], n)
        kind, offered = "uniform", [rng.choice(available)]
    else:
        require(arm == "B", "unknown strategy")
        d = policy.decide(cfg, state, n, available=available)
        kind, offered, scores = d["kind"], [d["mechanism_id"]], d.get("scores", {})
    used = {(r["direction"], r["edits"]) for r in rows}
    menu = {a: dict(edits=dict(zip("ABCD", edits.FAMILIES[a], strict=True)),
                    legal=[m for m in MASKS if (a,m) not in used]) for a in offered}
    return dict(available=available, offered=offered, menu=menu, kind=kind, scores=scores,
                epoch=state["epoch"], prior_pulls={a:v["pulls"] for a,v in state["arms"].items()})


def prompt_for(rows, spent, relative, epsilon, offer, code):
    view = dict(round=len(rows)+1, attempts_left=8-len(rows), epsilon=epsilon,
                points_used=spent/UNIT, points_left=(CAP-spent)/UNIT, reduction=round(1-relative,6),
                checkpoint=[(r["change"],r["selection"]["outcome"]) for r in CK["rows"]],
                tried=[{k:r[k] for k in ("direction","edits","gain","outcome","points")} for r in rows],
                offered=offer["menu"])
    return PROMPT + "\n" + json.dumps(view, separators=(",",":"), allow_nan=False) + "\nCode:\n" + code.decode()


def parse(text, menu):
    if not isinstance(text, str):
        return None
    try:
        obj = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if not isinstance(obj,dict) or set(obj) != {"arm","edits","note"}:
        return None
    if not all(isinstance(v,str) for v in obj.values()) or not 0 < len(obj["note"].split()) < 25:
        return None
    a, m = obj["arm"], obj["edits"]
    return (a,m) if a in menu and m in menu[a]["legal"] else None


def program(spec):
    if spec == "calibration-target":
        return (INPUTS/"target.py").read_bytes()
    require(type(spec) is dict and set(spec) <= set(edits.ARMS)
            and all(type(m) is int and 0 < m <= 15 for m in spec.values()), "unreviewed edit")
    return edits.render(CK["adopted"],spec)


def search(g, arm, epsilon, ledger, ask, measure, root):
    begin = time.monotonic()
    deadline = begin + 1800
    cfg = config(order_for(g), epsilon)
    state = policy.initial(cfg, dict(reference_epoch=PLAN["branch"]["epoch"]), policy.ACTIVE)
    rows, settings = [], {}
    relative, hit = 1., None
    code = program(settings)
    require(sha(code) == START and not ledger.search[g,arm], "invalid start or repeated search")
    prefix = f"g{g:02d}-{arm}"
    folder = root/prefix
    folder.mkdir()
    base_seed = 200000000 + 100000*g
    reason = "attempt_cap"
    for n in range(1,9):
        start_spent = ledger.search[g,arm]
        if start_spent >= CAP or time.monotonic() >= deadline:
            reason = "points" if start_spent >= CAP else "time"
            break
        # Each direction has 15 legal masks and at most eight decisions. There is no
        # runtime feasibility detector. Never infer exclusion from a failed attempt.
        offer = decision(g, arm, rows, cfg, state)
        prompt = prompt_for(rows,start_spent,relative,epsilon,offer,code)
        choice = None
        for retry in range(2):
            text = ledger.request(g,arm,n,retry,prompt,ask,deadline)
            spent = ledger.search[g,arm]
            if spent > CAP or time.monotonic() >= deadline:
                reason = "overrun" if spent > CAP else "time"
                break
            choice = parse(text,offer["menu"])
            if choice or spent == CAP:
                break
        if choice is None:
            if reason == "attempt_cap":
                reason = "no_valid_response"
            break
        direction, letters = choice
        proposed = {**settings, direction: MASKS[letters]}
        row = dict(round=n, direction=direction, edits=letters, before=sha(code), seed=base_seed+(n-1)*10000,
                   decision=offer, new_direction=offer["prior_pulls"][direction] == 0,
                   score_based=offer["kind"] == "score_based", points=(spent-start_spent)/UNIT,
                   cumulative_units=spent, retries=retry)
        # Admission precedes rendering. A failed candidate still consumes a round.
        save(folder/f"admitted-{n}.json",row)
        trial = program(proposed)
        require(trial != code, "no-op edit")
        pair = measure(f"{prefix}-r{n}",settings,proposed,row["seed"],"search",deadline)
        require(time.monotonic() <= deadline, "search overrun")
        gain = pair.get("gain")
        valid = pair["status"] == "completed"
        require(valid or pair["status"] == "candidate_failure", "unsettled measurement")
        adopted = valid and gain > epsilon
        if adopted:
            relative *= pair["ratio"]
            settings, code = proposed, trial
        reward = gain if adopted else 0.
        policy.attribute(state,direction,reward)
        row.update(candidate=sha(trial), incumbent=sha(code), gain=gain, reward=reward,
                   outcome="adopted" if adopted else ("retained" if valid else "candidate_failure"),
                   relative=relative, elapsed=time.monotonic()-begin)
        rows.append(row)
        save(folder/f"round-{n}.json",row)
        if hit is None and relative <= .70:
            hit = (n,settings,spent)
    finish = time.monotonic()
    deadline = finish + 240
    confirm = None if hit is None else measure(prefix+"-confirm",{},hit[1],base_seed+80000,
                                               "confirmation",deadline)
    final = measure(prefix+"-final",{},settings,base_seed+90000,"final",deadline)
    require(final["status"] == "completed" and time.monotonic() <= deadline, "independent final missing")
    if confirm is not None:
        require(confirm["status"] in {"completed","candidate_failure"}, "unsettled confirmation")
    ok = bool(confirm and confirm["status"] == "completed" and confirm["ratio"] <= .70)
    result = dict(group=g, arm=arm, stop=reason, rows=rows, hit=hit[0] if ok else None,
                  locked_round=hit[0] if hit else None, confirmation=confirm, final=final,
                  final_sha256=sha(code), cost=hit[2] if ok else CAP, spent=ledger.search[g,arm],
                  search_seconds=finish-begin, total_seconds=time.monotonic()-begin)
    save(folder/"result.json",result)
    return result
