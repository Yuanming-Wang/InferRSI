"""Build the external study from the two public inputs already reviewed on issue 1527."""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUTS = ROOT / "inputs"
PILOT = "e249d02bb4caa6bfc6c8ebfb17c3f701998310b0d4a26e6099052027cf9217a3"
REPLAY = "db0460abb6669f2e179553c61de5fba0363548fe8ea642f8cc358322b854a536"
COMMON = "33d6d74c0bb712e3896a738cdf7d0a69a8a436d84b4fdb057e665f3482dbd219"
BUNDLE = "cfc83f224d4c330604a986bc3139dea527d062a7c824d2987813706c75d0fd39"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".writing")
    with temp.open("wb") as w:
        w.write(encode(value) + b"\n")
        w.flush()
        os.fsync(w.fileno())
    temp.replace(path)


def snapshot(directory):
    files = {}
    for p in sorted(directory.rglob("*")):
        require(not p.is_symlink(), "unexpected symlink")
        if p.is_file() and "__pycache__" not in p.parts:
            files[p.relative_to(directory).as_posix()] = sha(p.read_bytes())
    return files


def revision():
    def git(*args):
        return subprocess.check_output(["git", "-C", ROOT, *args]).decode().strip()
    require(not git("status", "--porcelain", "--untracked-files=all"), "uncommitted driver")
    return git("rev-parse", "--verify", "HEAD")


def prepare(archive, script):
    require(not INPUTS.exists(), "prepare in a fresh checkout; existing inputs were not changed")
    require(sha(archive.read_bytes()) == PILOT, "wrong public pilot")
    replay = script.read_bytes().replace(b"\r\n", b"\n").rstrip() + b"\n"
    require(sha(replay) == REPLAY, "reviewed script mismatch")
    with tempfile.TemporaryDirectory(dir=ROOT) as td, zipfile.ZipFile(archive) as z:
        tmp = Path(td)
        (tmp / "review1527.py").write_bytes(replay)
        subprocess.run([sys.executable, "-I", "-B", "-S", "-X", "utf8", "review1527.py",
                        str(archive.resolve())], check=True, cwd=tmp)
        d = tmp / "review-1527-v2"
        common = read(d / "plan/common.json")
        require(sha((d / "plan/common.json").read_bytes()) == COMMON, "plan changed")
        # Import only the reviewed evaluator, edit catalogue and two policy modules.
        for f in common["source_files_sha256"]:
            data = ((d / "task/task.json").read_bytes() if f == "task.json"
                    else z.read("ucb_pilot/source/" + f))
            require(sha(data) == common["source_files_sha256"][f], "evaluator changed")
            (d / "source").mkdir(exist_ok=True)
            (d / "source" / f).write_bytes(data)
        for f in ("edits.py", "checkpoint.json", "maca.sh", "alpha.py", "alpha.json"):
            (d / f).write_bytes(z.read("ucb_pilot/" + f))
        for f in ("manager/_direction_policy.py", "records/artifact_primitives.py"):
            target = d / "inferrsi/harness" / f
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(z.read("InferRSI/src/inferrsi/harness/" + f))
        (d / "direction_alpha_replay.py").write_bytes(z.read("InferRSI/tools/experiments/direction_alpha_replay.py"))
        for name, key in (("start.py", common["branch"]["incumbent"]),
                          ("target.py", common["calibration_candidate"])):
            code = z.read("ucb_pilot/candidates/" + key + ".py")
            require(sha(code) == key, "candidate mismatch")
            (d / name).write_bytes(code)
        digest = sha(encode(snapshot(d)))
        print("input tree SHA-256", digest)
        require(digest == BUNDLE, "unexpected input tree")
        d.rename(INPUTS)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("python -B prepare.py metax-ucb-evidence.zip review1527.py")
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
