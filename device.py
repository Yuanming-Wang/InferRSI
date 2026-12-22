"""An SSH stdio worker and a verifier for a single owner-leased MetaX C550."""
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from prepare import INPUTS, encode, read, require, revision, save, sha
from study import PLAN, policy, program

RUNTIME = dict(torch="2.10.0+metax3.10.2.6", device="MetaX C550", tf32=False)
PLATFORM = dict(system="Linux", machine="x86_64", python="3.12.11", memory_MiB=65536,
                count=1, model="MetaX C550", driver="3.100.1", maca="3.10.2.6")
TASK = read(INPUTS/"task/task.json")
SSH = ["ssh", "-T", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes",
       "-oClearAllForwardings=yes", "-oForwardAgent=no", "-oConnectTimeout=15"]


def inventory():
    raw = subprocess.check_output(["mx-smi"], timeout=10, text=True)
    def value(pattern):
        return re.search(pattern,raw).group(1)
    return dict(system=platform.system(), machine=platform.machine(), python=platform.python_version(),
                model=value(r"(MetaX C550)\b"), count=int(value(r"Attached GPUs\s*:\s*(\d+)")),
                memory_MiB=int(value(r"\d+/\s*(\d+)\s*MiB")),
                driver=value(r"Kernel Mode Driver Version:\s*([0-9.]+)"),
                maca=value(r"MACA Version:\s*([0-9.]+)"))


def settings(mode, seed):
    warm, pairs, samples = PLAN["warmups_pairs_samples"][mode]
    return dict(warmups=warm, pairs=pairs, samples=samples, input_seed=seed, check_only=False)


def expected_files(a,b):
    return {**PLAN["source_files_sha256"], "baseline.py":sha(program(a)), "candidate.py":sha(program(b))}


def evaluate(job, cpu=False):
    """Fresh process for every comparison. CPU is correctness-only and cannot produce a score."""
    seed = job["seed"]
    require(type(seed) is int and 0 < seed < 2**31, "invalid input seed")
    p = settings(job["mode"],seed)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for tag in ("a","b"):
            (d/(tag+".py")).write_bytes(program(job[tag]))
        cmd = [sys.executable,"-B",str(INPUTS/"source/benchmark.py"),"--incumbent",str(d/"a.py"),
               "--candidate",str(d/"b.py"),"--output-dir",str(d/"pair"),"--device","cpu" if cpu else "metax",
               "--cpu-threads","6","--pairs",str(p["pairs"]),"--samples",str(p["samples"]),
               "--warmups",str(p["warmups"]),"--seed",str(seed)]
        if cpu:
            cmd.extend(["--check-only"])
        completed = subprocess.run(cmd,capture_output=True, timeout=job["timeout"])
        res = read(d/"pair/result.json")
        require(completed.returncode in (0,2) and (completed.returncode==0) == (res["status"]=="completed"),
                "unconfirmed device outcome")
        return dict(result=res,identity=read(d/"pair/identity.json"))


def verify(data, mode, seed, expected):
    require(data["identity"] == expected, "device evaluated different source")
    r = data["result"]
    p = settings(mode,seed)
    require(r["runtime"] == RUNTIME and r["protocol"] == p and r["round_consumed"] is True,
            "wrong runtime or protocol")
    require(r["selected_cases"] == [c["id"] for c in TASK["cases"]] and r["score_scope"]=="complete_task",
            "incomplete workload")
    if r["status"]=="candidate_failure":
        require(r["correctness"]=="FAIL" and r["speedup"] is None, "unproven rejection")
        return dict(status="candidate_failure")
    require(r["status"]=="completed" and r["phase"]=="completed" and r["correctness"]=="PASS"
            and r["engine_import_guard"]=="active throughout evaluation" and not r["forbidden_modules_loaded"],
            "not a valid full trajectory")
    it = iter(r["calls"])
    sizes = iter(r["cases"])
    speeds, refs, candidates = [],[],[]
    labels = ("baseline","candidate")
    for case in TASK["cases"]:
        expected_steps = len(case.get("sigmas",TASK["defaults"]["sigmas"]))-1
        sequence = [("correctness",None,None)] + [("warmup",None,None)] * p["warmups"]
        if case["measured"]:
            sequence.extend(("measurement",j//p["samples"],j) for j in range(p["pairs"]*p["samples"]))
        sequence.append(("weight_update",None,None))
        times = {k:[] for k in labels}
        for phase,block,index in sequence:
            for label in labels[::-1] if block is not None and block%2 else labels:
                call = next(it)
                require((call["case"],call["phase"],call["pair"],call["sample"],call["label"]) ==
                        (case["id"],phase,block,index,label), "case/order mismatch")
                elapsed = call["elapsed_ms"]
                require(0 < elapsed < math.inf and call["correctness"]=="PASS"
                        and len(call["step_nrmse"]) == expected_steps
                        and all(0 <= x <= .01 for x in call["step_nrmse"]), "invalid measurement")
                if phase=="measurement":
                    times[label].append(elapsed)
        if case["measured"]:
            summary = next(sizes)
            require(summary["id"]==case["id"] and summary["samples_ms"]==times, "sample mismatch")
            a,b = (statistics.median(times[k]) for k in labels)
            require(a==summary["baseline_median_ms"] and b==summary["candidate_median_ms"]
                    and math.isclose(a/b,summary["speedup"],rel_tol=1e-12), "case summary mismatch")
            refs.append(a)
            candidates.append(b)
            speeds.append(a/b)
    speed = statistics.geometric_mean(speeds)
    require(not list(it) and not list(sizes) and math.isclose(speed,r["speedup"],rel_tol=1e-12),
            "extra records or invalid speedup")
    ref, cand = statistics.geometric_mean(refs),statistics.geometric_mean(candidates)
    return dict(status="completed",speedup=speed,ratio=1/speed,ref_ms=ref,cand_ms=cand,
                gain=policy.improvement("minimize",ref,cand),
                device_ms=math.fsum(c["elapsed_ms"] for c in r["calls"]),calls=len(r["calls"]))


def remote(alias, commit, root, expires_at):
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,62}",alias), "use a preconfigured SSH alias")
    def measure(tag,a,b,seed,mode,deadline):
        timeout = min(deadline - time.monotonic(), expires_at - time.time())
        require(timeout > 15, "no measured time left")
        job = dict(a=a,b=b,seed=seed,mode=mode,revision=commit, timeout=min(600,int(timeout)-10))
        folder = root/"measurements"/tag
        folder.mkdir(parents=True)
        save(folder/"request.json",job)
        tick = time.monotonic()
        raw = subprocess.run([*SSH, alias, "cd c550-direction && bash inputs/maca.sh -B device.py"],
                             input=encode(job),capture_output=True,timeout=timeout,check=True)
        data = json.loads(raw.stdout)
        elapsed = time.monotonic()-tick
        save(folder/"receipt.json",dict(wall_seconds=elapsed,**data))
        require(data["job"]==job and data["platform"]==PLATFORM and elapsed <= timeout,
                "unexpected measurement identity or overrun")
        return {**verify(data,mode,seed,expected_files(a,b)), "wall_seconds":elapsed}
    return measure


if __name__ == "__main__":
    os.umask(0o077)
    job = json.load(sys.stdin)
    require(job["revision"] == revision() and type(job["timeout"]) is int and 0 < job["timeout"] <= 600,
            "unapproved revision or timeout")
    platform_record = inventory()
    require(platform_record==PLATFORM, "C550 environment mismatch")
    sys.stdout.buffer.write(encode(dict(platform=platform_record,job=job,**evaluate(job))))
