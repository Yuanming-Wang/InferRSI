"""InferRSI #1527 v2. Offline design only. Run from an empty working directory."""
from pathlib import Path
from hashlib import sha256
from difflib import unified_diff
from zipfile import ZipFile
from itertools import permutations
from random import Random
from collections import defaultdict
import csv, io, json, math, statistics, sys, subprocess, tempfile

if not __debug__ or len(sys.argv) not in (2, 3):
    raise SystemExit("python -I -B -S -X utf8 review1527.py metax-ucb-evidence.zip [epsilon]")
def digest(b):
    return sha256(b).hexdigest()

archive = Path(sys.argv[1])
assert digest(archive.read_bytes()) == "e249d02bb4caa6bfc6c8ebfb17c3f701998310b0d4a26e6099052027cf9217a3"
z = ZipFile(archive)
manifest = z.read("SHA256SUMS")
assert digest(manifest) == "28d53abce7500c7d21a383c332cf8f387484f27189e01d48c50577b4c9b2f455"
entries = [line.split("  ", 1) for line in manifest.decode().splitlines()]
assert len(entries) == 4234 and len(z.namelist()) == 4235
assert {f for _, f in entries} == set(z.namelist()) - {"SHA256SUMS"}
for h, f in entries:
    assert digest(z.read(f)) == h, f

def pilot(file):
    return z.read("ucb_pilot/" + file)

dst = Path("review-1527-v2")
dst.mkdir()
def write(name, data):
    if isinstance(data, dict):
        data = (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode()
    path = dst / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    print(digest(data), name)
    return digest(data)

base = 'src/inferrsi/benchmark/tasks/qwen21-denoise-npu/'
up = '8f57ac6f0388fb48448ef40d0a462af48454a938'
source = {p.split('/')[-1]:z.read(p) for p in z.namelist() if p.startswith('ucb_pilot/source/')}
old = source['task.json'].decode()
task = (old[:old.index('  "knowledge_delivery"')] + old[old.index('  "output"'):])
task = task.replace('"qwen21-denoise-npu-v1"', '"qwen21-denoise-metax-c550-v1"').replace('"ascend"', '"metax"')
task = task.replace('  "provenance": {', '  "provenance": {\n    "port": "External MetaX C550 review draft for InferRSI issue 1527. Changed device metadata and removed Ascend retrieval. No knowledge delivery.",')
task = task.encode()
assert json.loads(task)['backend']=='metax'
task_hash = write('task/task.json',task)
def diff(name, before, after):
    return ''.join(unified_diff(before.decode().splitlines(True), after.decode().splitlines(True),
                                'a/'+base+name, 'b/'+base+name)).encode()
up_bench = z.read('InferRSI/'+base+'benchmark.py')
patch = diff('benchmark.py', up_bench, source['benchmark.py']) + diff('task.json', old.encode(), task)
patch_hash = write('task/metax.patch',patch)
with tempfile.TemporaryDirectory() as t:
    d = Path(t)/base
    d.mkdir(parents=True)
    (d/'benchmark.py').write_bytes(z.read('InferRSI/'+base+'benchmark.py'))
    (d/'task.json').write_bytes(source['task.json'])
    subprocess.run(['git','-c','core.autocrlf=false','-c','apply.whitespace=nowarn','apply','-'],cwd=t,input=patch,check=True)
    assert (d/'benchmark.py').read_bytes()==source['benchmark.py'] and (d/'task.json').read_bytes()==task
write('task/LICENSE',source['LICENSE'])
write('task/NOTICE.md',source['NOTICE.md'])

rng = Random(1527)
cycles = ["A" + "".join(p) for p in permutations("RUB")]
rng.shuffle(cycles)
pairs = [("".join(d), s[k:] + s[:k]) for d, s in zip(permutations("TQM"), cycles, strict=True) for k in range(4)]
rng.shuffle(pairs)
schedule = "group,direction_order,planned_arm_order\n" + "".join(
    f"{i},{d},{a}\n" for i, (d, a) in enumerate(pairs, 1))
assert len(set(a for _, a in pairs)) == len(pairs) == 24
assert len({(d, i, a) for d, order in pairs for i, a in enumerate(order)}) == 96
schedule = write('plan/paired-order.csv',schedule.encode('ascii'))
policy_hash = sha256(z.read('InferRSI/src/inferrsi/harness/manager/_direction_policy.py')).hexdigest()
start = json.loads(z.read('ucb_pilot/checkpoint.json'))
rows = json.dumps(start['rows'],sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
common = {
  'campaign':'metax-c550-glm54-direction-v1','status':'proposed, offline design review only',
  'upstream_git':up,'runtime_driver_git':None, 'model':'GLM-5.4','hardware':'MetaX C550 x1, MACA 3.10.2.6',
  'task_sha256':task_hash,'port_patch_sha256':patch_hash,'policy_sha256':policy_hash,
  'source_files_sha256':{p:sha256(task if p=='task.json' else v).hexdigest() for p,v in source.items()},
  'edit_catalog_sha256':sha256(z.read('ucb_pilot/edits.py')).hexdigest(),
  'paired_order_sha256':schedule,'schedule_seed':1527,
  'directions':{'T':'time-mod','Q':'qk-rope','M':'mlp-residual'},
  'branch':{'checkpoint_sha256':sha256(z.read('ucb_pilot/checkpoint.json')).hexdigest(),
            'ordered_rows_sha256':sha256(rows).hexdigest(),'epoch':'original-v1','window':[5,6,7],
            'before':start['plateau']['incumbent_before_window_sha256'],'incumbent':start['best']},
  'calibration_candidate':json.loads(z.read('ucb_pilot/evidence/z1_online_final.json'))['request']['b'],
  'epsilon':'max(0.01, 19th ascending absolute relative error from 20 matched A/A pairs), stop on shifted plateau',
  'target_latency_reduction':0.30,'quality':'all five cases; original task tolerances',
  'cpu_threads':6,'warmups_pairs_samples':{'search':[2,4,3],'confirmation':[2,4,3],'final':[3,8,5]},
  'groups':24,'arm_order':'plan/paired-order.csv','input_seed':'200000000 + 100000*g + 10000*k; g=1..24, k=0..7 search, 8 confirmation, 9 final',
  'selection_seed':'1527000 + g','round_mode':'up_to','post_plateau_attempts':8,
  'retry_limit_per_round':1,'max_in_flight':1,'seconds_search':1800,'seconds_held_out':240,
  'cap_standard_points':24,'reserve_standard_points':24,
  'weights_per_100k':{'input_including_cached_once':46,'output_including_reasoning_once':160},
  'proposed_enforced_token_bounds':{'input_total':6000,'output_total':13000,'client_verified':False},
  'on_unsettled_usage':'stop campaign; no retry or admission; INCONCLUSIVE',
  'on_overrun':'settle in full; stop search before compilation; no retry, feedback, hit or final eligibility',
  'exclude':'verified infeasible only; spend decision, no attempt or exposure; prior costs remain',
  'primary':'mean C(A)-C(R); paired t, two-sided Holm over six pairs; all 24 groups'
}
common_hash = write('plan/common.json',common)
strategies = {
 'A':dict(selector='agent',menu='all available in declaration order'),
 'R':dict(selector='strict cyclic rotation',menu='one',advance='on admission only, skip verified excluded'),
 'U':dict(selector='selection_stream(1527000+g, epoch, round).choice(available)',menu='one',replace=True),
 'B':dict(selector='merged _direction_policy.decide',menu='one',id='ucb',alpha=0.02,attempt_cap=8,ties='declaration order')
}
for arm,fields in strategies.items():
    write('plan/'+arm+'.json',{'arm':arm,'common_sha256':common_hash,**fields})
assert common_hash == '33d6d74c0bb712e3896a738cdf7d0a69a8a436d84b4fdb057e665f3482dbd219'
branch = common['branch']
with tempfile.TemporaryDirectory() as tmp:
    for f in ("manager/_direction_policy.py", "records/artifact_primitives.py"):
        data = z.read("InferRSI/src/inferrsi/harness/" + f)
        path = Path(tmp) / "inferrsi/harness" / f
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    sys.path.insert(0, tmp)
    from inferrsi.harness.manager import _direction_policy as policy
    assert digest(Path(policy.__file__).read_bytes()) == common["policy_sha256"]
    sys.path.pop(0)
ck = start
rows = ck['rows']
assert all(row["reference_epoch"] == branch["epoch"] for row in rows)
for h in (branch["incumbent"], common["calibration_candidate"]):
    assert digest(pilot(f"candidates/{h}.py")) == h
pair = json.loads(pilot("evidence/z1_online_final.json"))["request"]
assert (pair["a"], pair["b"]) == (branch["incumbent"], common["calibration_candidate"])
noise = json.loads(pilot("plateau_noise.json"))
err = sorted(abs(r["cand_ms"] - r["ref_ms"]) / r["ref_ms"] for r in noise["samples"])
assert len(err) == 20 and abs(err[18] - noise["p95"]) < 1e-12
def replay(epsilon):
    hit = policy.plateau({"plateau": {"window": 3, "epsilon": epsilon}}, rows, "minimize")
    print("epsilon", epsilon, "earliest plateau:", hit)
    return hit

first = replay(max(.01, err[18]))
alternate = replay(.012)
assert first == ck["plateau"] and first["round"] == 7 and alternate["round"] == 5
assert alternate["best_sha256"] == first["best_sha256"] == branch["incumbent"]
assert first["incumbent_before_window_sha256"] == branch["before"]
assert branch["window"] == [5, 6, 7]
if len(sys.argv) == 3:
    epsilon = float(sys.argv[2])
    if not .01 <= epsilon < 1:
        raise SystemExit("STOP: invalid calibrated epsilon")
    h = replay(epsilon)
    if h is None or any(h[k] != first[k] for k in first if k != "epsilon"):
        raise SystemExit("STOP: replay identity changed; return to design review")


# Offline rule examples, not a live client's receipt implementation. Units = 1/100000 point.
CAP = 2400000
def can_send(spent, remaining, input_bound, output_bound, verified):
    if not verified or not (0 <= spent < CAP) or not (0 < input_bound <= 6000 and 0 < output_bound <= 13000):
        return False
    upper = 46 * input_bound + 160 * output_bound
    return upper <= min(CAP, remaining, 2 * CAP - spent)

def settle(spent, charge, receipt, prior_hit=None):
    if not receipt or type(charge) is not int or not 0 <= charge <= CAP:
        return "STOP_INCONCLUSIVE", None, None
    total = spent + charge
    if total > CAP:
        return "DISCARD_STOP", total, CAP if prior_hit is None else prior_hit
    return ("ELIGIBLE_LAST" if total == CAP else "ELIGIBLE"), total, prior_hit

def cost(call):
    u = call.get("usage")
    if u is None:
        return None
    assert all(type(v) is int and v >= 0 for v in u.values())
    return 46 * (u["input_tokens"] + u["cache_read_input_tokens"] + u["cache_creation_input_tokens"]) + 160 * u["output_tokens"]

assert can_send(2300000, 2400000, 6000, 13000, True)
assert not can_send(CAP, 2400000, 6000, 13000, True)
assert not can_send(0, 2400000, 6000, 13000, False)
assert not can_send(0, 2355999, 6000, 13000, True)
assert not can_send(0, 2400000, 6000, 13001, True)
assert settle(2300000, 200000, "sample") == ("DISCARD_STOP", 2500000, CAP)
assert settle(2300000, 200000, "sample", 900000) == ("DISCARD_STOP", 2500000, 900000)
assert settle(2300000, 100000, "sample") == ("ELIGIBLE_LAST", CAP, None)
assert settle(2300000, 0, "confirmed_zero") == ("ELIGIBLE", 2300000, None)
assert settle(2300000, 0, None)[0] == settle(2300000, None, "id")[0] == "STOP_INCONCLUSIVE"
calls = defaultdict(list)
for f in sorted(z.namelist()):
    if f.startswith("ucb_pilot/trials/z") and f.endswith("_model.json"):
        calls[Path(f).name.rsplit("_", 2)[0]].extend(json.loads(z.read(f))["calls"])
runs = {("z" + r["group"] + "_" + r["method"]): r for r in
        csv.DictReader(io.StringIO(pilot("agent_study_runs.csv").decode("utf-8-sig")))}
assert len(calls) == len(runs) == 40 and sum(map(len, calls.values())) == 168
missing = []
for key, attempts in calls.items():
    assert len(attempts) == int(runs[key]["calls"])
    for j, c in enumerate(attempts, 1):
        if cost(c) is None:
            assert c["error"] == "TimeoutExpired"
            assert settle(0, cost(c), c.get("request_id"))[0] == "STOP_INCONCLUSIVE"
            missing.append((key, j))
assert len(missing) == 10 and len(set(k for k, _ in missing)) == 8
assert sum(0 < int(runs[k]["target_calls"] or 0) < j for k, j in missing) == 8
assert [(k,j) for k,j in missing if runs[k]["method"] in ("online","agent")] == [
    ("z1_online",4), ("z1_online",5), ("z4_online",5)]
assert sum(cost(c) for c in calls["z1_online"] if "usage" in c) == 820718
observed = [c["usage"] for cs in calls.values() for c in cs if "usage" in c]
print("10/168 unresolved in 8/40 searches; 8 after a hit. Receipt and 23+1 / 23+2 fixtures OK.")
print("Pilot maxima (158 observed calls only):", max(sum(u[k] for k in
      ("input_tokens","cache_creation_input_tokens","cache_read_input_tokens")) for u in observed),
      max(u["output_tokens"] for u in observed))
def pilot_cost(g, m):
    k = f"z{g}_{m}"
    r = runs[k]
    if r["target_within_budget"] != "True":
        assert k == "z1_agent" and all(cost(c) is not None for c in calls[k])
        return CAP
    assert r["known_target"] == r["hit_confirmed"] == "True"
    prefix = calls[k][:int(r["target_calls"])]
    total = sum(cost(c) for c in prefix)
    assert total <= CAP and total == round(100000 * float(r["points_to_target"]))
    return total

x = [(pilot_cost(g, "agent") - pilot_cost(g, "online")) / 100000 for g in range(1, 9)]
assert x == [18.11824, 3.32598, 15.83492, -.12028, 8.16206, 2.04864, 13.724, 9.19416]
print("Paired differences:", x, "mean", statistics.mean(x), "SD", statistics.stdev(x))
print("7 shared hits, A / old online:", [sum(pilot_cost(g,m) for g in range(2,9))/1e5 for m in ("agent","online")])
# Enumerate counts instead of sampling. Sum integer multiplicities of ordered draws.
def exact(n, critical):
    y = [6 + math.sqrt(8/7) * (d - statistics.mean(x)) for d in x]
    factorial = list(map(math.factorial,range(n+1)))
    def visit(i, left, s, ss, denominator):
        v = y[i]
        if i == 7:
            total = s + left * v
            variance_term = n * (ss + left * v * v) - total * total
            if variance_term > 1e-8 and total > critical * math.sqrt(variance_term / (n-1)):
                return factorial[n] // (denominator * factorial[left])
            return 0
        return sum(visit(i+1, left-j, s+j*v, ss+j*v*v, denominator*factorial[j]) for j in range(left+1))
    return visit(0, n, 0., 0., 1) / 8**n

# Critical values: t.ppf(1-0.05/12, n-1). Paired cost test only.
for n, critical, expected in ((19,2.9627345093048953,81.89), (24,2.8862637830359623,93.81)):
    power = exact(n, critical)
    print(n, "groups, planning sensitivity", power)
    assert round(100*power, 2) == expected
print("All offline checks passed. The live driver and resources are unverified.")
