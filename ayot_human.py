"""Host launcher. Send one candidate per disposable CPU container over stdin."""
import json
import subprocess
import sys
from pathlib import Path
from time import monotonic

from ayot_summary import ROOT, read, sha

IMAGE = "nvcr.io/nvidia/vllm:26.11-py3"
COMMAND = ["docker", "run", "--rm", "-i", "--network=none", "--read-only",
           "--cap-drop=ALL", "--security-opt=no-new-privileges", "--user=65534:65534",
           "--memory=512m", "--memory-swap=512m", "--pids-limit=16", "--cpus=1",
           "--log-driver=none", "-e", "NVIDIA_VISIBLE_DEVICES=void", "-w", "/tmp",
           "--entrypoint=/usr/bin/timeout", IMAGE, "-s", "KILL", "6",
           "python3", "-ISB", "-c", """
import sys, json, os
candidate, test = json.load(sys.stdin)
env = {"__name__": "candidate"}
try:
    exec(candidate, env)
    exec(test, env)
except AssertionError:
    os._exit(21)
except SyntaxError:
    os._exit(22)
except MemoryError:
    os._exit(23)
except BaseException:
    os._exit(24)
os._exit(20)
"""]


def run(candidate, test):
    proc = subprocess.run(COMMAND, input=json.dumps([candidate, test]).encode(),
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=40)
    reasons = {20: None, 21: "assertion", 22: "syntax", 23: "memory",
               24: "exception", 137: "time_or_memory"}
    if proc.returncode not in reasons:
        raise RuntimeError(f"runner exit {proc.returncode}")
    return reasons[proc.returncode]


def main(names):
    if run("def f(): return 1", "assert f() == 1") or run("pass", "assert False") != "assertion":
        raise RuntimeError("runner self-test failed")
    tests = read(ROOT / "tests.json")
    for name in names:
        if name in ("KD1", "KD2", "KD3"):
            folder = Path("output/g4_kd") / name
        elif name in ("FP16", "A", "B", "C"):
            folder = ROOT / name
        else:
            raise ValueError(name)
        rows = [r for p in sorted(folder.glob("humaneval-*.json")) for r in read(p)["records"]]
        if [r["id"] for r in rows] != read(ROOT / "protocol.json")["dev"]["humaneval"]:
            raise ValueError("generation incomplete")
        path = folder / "human_scores.json"
        cfg = dict(runner=sha(Path(__file__)), tests=sha(ROOT / "tests.json"),
                   inputs={p.name: sha(p) for p in folder.glob("humaneval-*.json")})
        data = read(path) if path.exists() else dict(config=cfg, scores={})
        if data["config"] != cfg:
            raise ValueError("stale scores")
        for row in rows:
            key = row["id"]
            if key in data["scores"]:
                continue
            start = monotonic()
            reason = row["reason"] if row["answer"] is None else run(row["answer"], tests[key])
            data["scores"][key] = dict(correct=reason is None, reason=reason, seconds=monotonic()-start)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2))
            tmp.replace(path)
        print(name, sum(r["correct"] for r in data["scores"].values()), len(rows), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
