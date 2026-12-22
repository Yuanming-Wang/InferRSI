"""Rebuild the public review plan from a separate, pinned calibration checkout. Offline only."""
import inspect
import json
import runpy
import subprocess
import sys
import zipfile
from pathlib import Path

DRIVER = "e2623864585f9d02275d8a22faf6dfeb0c5bcbdf"
HERE = Path(__file__).resolve().parent

if not __debug__ or len(sys.argv) not in (3, 4):
    raise SystemExit("check_plan.py DRIVER_DIR PILOT_ZIP [NEW_OUTPUT_DIR]")
root, pilot = (Path(arg).resolve() for arg in sys.argv[1:3])
assert subprocess.check_output(["git", "-C", root, "rev-parse", "HEAD"]).strip().decode() == DRIVER
assert not subprocess.check_output(["git", "-C", root, "status", "--porcelain", "--untracked-files=all"])
sys.path.insert(0, str(root))
import budget
import checkpoint
import client
import device
import prepare
import study

assert prepare.ROOT == root and prepare.revision() == DRIVER
assert prepare.sha((HERE/"review1527.py").read_bytes()) == prepare.REPLAY
assert prepare.sha(pilot.read_bytes()) == prepare.PILOT
assert prepare.sha(prepare.encode(prepare.snapshot(prepare.INPUTS))) == prepare.BUNDLE
design = prepare.INPUTS/"plan"
assert prepare.sha((design/"common.json").read_bytes()) == prepare.COMMON

# The old device_wall field excludes setup, transport and cleanup. Never score it as a new run.
def history(archive, tags, mode, target):
    times = []
    expected = device.expected_files({}, target)
    for tag in tags:
        record = json.loads(archive.read("ucb_pilot/evidence/" + tag + ".json"))
        # The pilot still uses the old task metadata. All other identities must match.
        expected["task.json"] = prepare.sha(archive.read("ucb_pilot/source/task.json"))
        result = device.verify(record, mode, record["request"]["seed"], expected)
        assert result["status"] == "completed" and record["device_wall"] > 0
        times.append(record["device_wall"])
    cases = device.TASK["cases"]
    warm, blocks, samples = study.PLAN["warmups_pairs_samples"][mode]
    timed = 2 * sum(c["measured"] for c in cases) * blocks * samples
    total = timed + 2 * len(cases) * (warm + 2)
    return dict(pairs=len(times), timed_calls_per_pair=timed, all_calls_per_pair=total,
                device_wall_seconds=round(sum(times), 6), max_seconds=round(max(times), 6))


with zipfile.ZipFile(pilot) as archive:
    aa = history(archive, [f"plateau_noise_{n:02d}" for n in range(1, 21)], "search", {})
    final = history(archive, ["z1_online_final"], "final", "calibration-target")
assert (aa["all_calls_per_pair"], final["all_calls_per_pair"]) == (112, 290)
assert min(checkpoint.SEEDS) > 200_000_000 + 100_000*study.PLAN["groups"] + 90_000
assert budget.UPPER == 2_356_000 and (budget.SEARCH, budget.ARM, budget.TOTAL) == (
    48*budget.UNIT, 1152*budget.UNIT, 4608*budget.UNIT)
assert budget.can_send(23*budget.UNIT, 23*budget.UNIT, 23*budget.UNIT, budget.UPPER, budget.UPPER)
for balances in [(budget.CAP, 0, 0, budget.TOTAL, budget.TOTAL),
                 (0, budget.ARM-budget.UPPER+1, 0, budget.TOTAL, budget.TOTAL),
                 (0, 0, budget.TOTAL-budget.UPPER+1, budget.TOTAL, budget.TOTAL),
                 (0, 0, 0, budget.UPPER-1, budget.TOTAL), (0, 0, 0, budget.TOTAL, budget.UPPER-1)]:
    assert not budget.can_send(*balances)

common = dict(study.PLAN, status="calibration plan only; no execution or model grant",
              runtime_driver_git=DRIVER, design_common_sha256=prepare.COMMON,
              design_script_sha256=prepare.REPLAY, input_tree_sha256=prepare.BUNDLE,
              pilot_zip_sha256=prepare.PILOT,
              calibration=dict(platform=device.PLATFORM, runtime=device.RUNTIME, exclusive=True,
                               operator="Yuanming-Wang", lease_seconds=7200, model_requests=0,
                               seeds=checkpoint.SEEDS, aa_pairs=20, candidates=1,
                               historical_only=dict(aa=aa, final=final)),
              formal_search_preview=dict(
                  authorized=False, provider_bounds_verified=False, receipts_verified=False,
                  cli_sha256=client.CLIENT_SHA, cli_args=client.OPTIONS, cli_env=client.ENV,
                  endpoint=client.ENDPOINT, prompt=study.PROMPT,
                  prompt_builder_sha256=prepare.sha(inspect.getsource(study.prompt_for).encode()),
                  units_per_point=budget.UNIT, request_units=budget.UPPER, search_units=budget.SEARCH,
                  arm_units=budget.ARM, total_units=budget.TOTAL,
                  retry="same decision, before admission only; settle each request; no post-admission retry",
                  truncated="settle, count by arm, never compile",
                  remaining="min(search, arm, total, five-hour, weekly balances in integer units)"))


def encode(data):
    return (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


files = {"common.json": encode(common), "paired-order.csv": (design/"paired-order.csv").read_bytes()}
for arm in study.ARMS:
    spec = prepare.read(design/f"{arm}.json")
    assert spec["arm"] == arm and spec["common_sha256"] == prepare.COMMON
    spec["common_sha256"] = prepare.sha(files["common.json"])
    files[f"{arm}.json"] = encode(spec)

if len(sys.argv) == 4:
    output = Path(sys.argv[3])
    output.mkdir()
    for name, raw in files.items():
        (output/name).write_bytes(raw)
else:
    output = HERE.parent/"plan"
hashes = {name: prepare.sha(raw) for name, raw in files.items()}
assert prepare.snapshot(output) == hashes, "plan does not match the pinned driver and inputs"
for name, digest in hashes.items():
    print(digest, name)
print("Historical device seconds only", aa["device_wall_seconds"], final["device_wall_seconds"])
runpy.run_path(str(HERE/"test_study.py"), run_name="__main__")
