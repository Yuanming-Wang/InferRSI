"""Stage 1, no model. The names exported here also satisfy the pilot alpha replay."""
import argparse
import os
import re
import sys
import time

from device import PLATFORM, RUNTIME, remote
from prepare import BUNDLE, INPUTS, ROOT, read, require, revision, save, sha, snapshot, encode
from study import PLAN, START, TARGET, branch, config, edits, policy

CAP, ARMS = 8, edits.ARMS
CALIBRATION = ROOT/"out/plan/calibration"
SEEDS = [300_000_000 + j*10_000 for j in range(21)]
REFERENCE = "https://github.com/InferMatrixLab/InferRSI/issues/1527#issuecomment-"


def rule(eps, alpha):
    return config(ARMS, eps, alpha)


def authorization(url):
    require(url.startswith(REFERENCE) and re.fullmatch("[0-9]+",url[len(REFERENCE):])
            and int(url[len(REFERENCE):])>7937046326,
            "record a separate, manually verified post-design approval on issue 1527")


def noise_replay(noise):
    # Use the archived alpha replay, with this module providing its policy interface.
    before = sys.path.copy()
    try:
        sys.path.insert(0,str(INPUTS))
        import alpha
        return alpha.calibrate_alpha(noise)
    finally:
        sys.path[:] = before


def calibrate(measure, folder, deadline):
    pairs = []
    for i,seed in enumerate(SEEDS[:-1],1):
        pair = measure(f"aa-{i:02d}",{},{},seed,"search",deadline)
        require(pair["status"]=="completed" and time.monotonic()<deadline,"A/A failed")
        error = abs(pair["cand_ms"]-pair["ref_ms"])/pair["ref_ms"]
        pairs.append(dict(**pair,seed=seed,abs_diff_over_ref=error))
    p95 = sorted(p["abs_diff_over_ref"] for p in pairs)[18]
    noise = dict(samples=pairs,rank=19,p95=p95,epsilon=max(.01,p95),incumbent=START)
    save(folder/"noise.json",noise)
    hit = branch(noise["epsilon"])
    save(folder/"plateau.json",hit)
    target = measure("feasibility",{},"calibration-target",SEEDS[-1],"final",deadline)
    save(folder/"feasibility.json",dict(sha256=TARGET,seed=SEEDS[-1],pair=target))
    require(target["status"]=="completed" and target["ratio"]<=.70,"30% not demonstrated")
    diagnostic = noise_replay(noise)
    save(folder/"alpha.json",diagnostic)
    require(time.monotonic() < deadline,"calibration timed out")
    return dict(epsilon=noise["epsilon"],p95=p95,plateau=hit,ratio=target["ratio"],
                alpha_diagnostic=diagnostic["selected"],alpha_frozen=.02,
                state="AWAIT_REVIEW",model_requests=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approval",required=True,help="verified Dong calibration decision permalink")
    parser.add_argument("--lease-start",type=int,required=True,help="actual booking start in Unix seconds")
    parser.add_argument("--ssh",required=True,help="private key-auth SSH config alias")
    args = parser.parse_args()
    authorization(args.approval)
    left = args.lease_start+7200-time.time()
    require(0 < left <= 7200,"outside the 2 h calibration window")
    deadline = time.monotonic()+left
    commit = revision()
    os.umask(0o077)
    CALIBRATION.mkdir(parents=True)
    save(CALIBRATION/"run.json",dict(runtime_driver_git=commit,approval=args.approval,
         lease_start=args.lease_start,stop_at=args.lease_start+7200,platform=PLATFORM,runtime=RUNTIME,
         upstream=PLAN["upstream_git"],inputs=BUNDLE,seeds=SEEDS,model_requests=0))
    try:
        data = calibrate(remote(args.ssh,commit,CALIBRATION,args.lease_start+7200),CALIBRATION,deadline)
    except Exception as exc:
        save(CALIBRATION/"stop.json",dict(state="INCONCLUSIVE",failure=type(exc).__name__,at=time.time()))
        raise
    save(CALIBRATION/"review.json",dict(**data,finished_at=time.time(),files=snapshot(CALIBRATION)))
    print("Calibration for owner review, SHA-256",sha((CALIBRATION/"review.json").read_bytes()))


if __name__=="__main__":
    main()
