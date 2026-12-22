"""Replay old measurement bytes, never report these as a new calibration."""
import argparse
import json
import tempfile
import time
import zipfile
from pathlib import Path

from checkpoint import SEEDS, calibrate
from device import evaluate, verify
from prepare import PILOT, require, sha
from study import START, TARGET, branch, program


def test(archive, cpu):
    require(sha(archive.read_bytes())==PILOT, "unexpected pilot")
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory() as folder:
        seen = []

        def replay(tag,a,b,seed,mode,deadline):
            seen.append(seed)
            old = "plateau_noise_"+tag[-2:] if tag.startswith("aa-") else "z1_online_final"
            data = json.loads(z.read("ucb_pilot/evidence/"+old+".json"))
            ids = data["identity"]
            assert ids["baseline.py"]==sha(program(a))==START
            assert ids["candidate.py"]==sha(program(b))
            for f,h in ids.items():
                if f not in ("baseline.py","candidate.py"):
                    assert h == sha(z.read("ucb_pilot/source/"+f))
            result = verify(data,mode,data["request"]["seed"],ids)
            data["result"]["calls"][0]["step_nrmse"][0]=.011
            try:
                verify(data,mode,data["request"]["seed"],ids)
            except ValueError:
                return result
            raise AssertionError("bad trajectory accepted")

        record = calibrate(replay,Path(folder),time.monotonic()+120)
        assert seen == SEEDS and record["plateau"]["round"]==7 and record["epsilon"]==.01
        assert round(record["p95"]*100,5)==.47268 and record["alpha_diagnostic"]==.02
        assert record["state"]=="AWAIT_REVIEW" and record["model_requests"]==0
        assert round(100*(1-record["ratio"]),2)==42.96 and sha(program("calibration-target"))==TARGET
        try:
            branch(.012)
        except ValueError:
            pass
        else:
            raise AssertionError("moved window accepted")
        print("Historical only: 20 A/A + 1 feasibility, 21 corrupted traces and moved-window check OK")
    if cpu:
        for candidate in ({}, "calibration-target"):
            d = evaluate(dict(a={},b=candidate,seed=370000000,mode="search",timeout=180), cpu=True)
            r = d["result"]
            assert r["correctness"]=="PASS" and len(r["selected_cases"])==5 and r["speedup"] is None
            assert r["protocol"]["check_only"] and r["runtime"]["device"]=="cpu"
            print("CPU only",candidate,len(r["calls"]),"calls across all 5 cases OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    parser.add_argument("--cpu",action="store_true")
    args = parser.parse_args()
    test(args.archive,args.cpu)
