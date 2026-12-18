"""Host orchestration and immutable evaluation inputs for steps 04 and 05."""
import json
import subprocess
from pathlib import Path
from time import monotonic, sleep

from ayot_human import run
from ayot_summary import read, sha
from g4_multi_report import LOW, PRIOR, compare, results

ROOT = Path("output/g4_multi")
SIZES = ("14B", "4B", "Llama", "8B")
METHODS = ("FP16", "KD1")


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def check_ids(protocol, plan):
    for task, expected in {"gsm8k": (32, 660), "humaneval": (16, 82), "mmlu": (285, 14042)}.items():
        dev, held = protocol["dev"][task], protocol["held_out"][task]
        if (len(plan[task]), len(held)) != expected or plan[task] != dev[:expected[0]]:
            raise ValueError(task)
        if len(set(dev+held)) != len(dev+held):
            raise ValueError("duplicate or overlapping IDs")


def freeze(verify=False):
    protocol = read(PRIOR/"protocol.json")
    check_ids(protocol, read(LOW/"plan.json")["ids"])
    files = [PRIOR/"protocol.json", LOW/"plan.json", LOW/"KD1/model.json",
             LOW/"inputs.json", LOW/"selection.json", ROOT/"development.json"]
    for size in SIZES[:-1]:
        base = ROOT/size
        files.extend(base/f for f in ("B/source.json", "B/conversion.json", "KD1/model.json",
                                      "KD1/inputs.json", "quick/KD1/quick.json"))
    files.extend(Path(name+".py") for name in (
        "g4_multi", "g4_multi_eval", "g4_multi_pipeline", "g4_multi_report", "g4_score",
        "ayot_tasks", "ayot_check", "ayot_eval", "ayot_human", "activation", "calibration_eval",
        "training_free", "calibrated_gptq", "ternary_geometry", "ayot_prepare"))
    frozen = dict(hashes={str(p): sha(p) for p in files}, models=list(SIZES),
                  limits=dict(gsm8k=768, humaneval=1024, mmlu=1), greedy=True,
                  conditions="FP16 and fixed B G4 token A8 KD1, LR 0.0001, 128 steps")
    path = ROOT/"freeze.json"
    if verify or path.exists():
        if read(path) != frozen:
            raise ValueError("frozen protocol changed")
    else:
        save(path, frozen)


def score_human(folder, tests, ids):
    rows = [r for p in sorted(folder.glob("humaneval-*.json")) for r in read(p)["records"]]
    if [r["id"] for r in rows] != ids:
        raise ValueError(folder)
    path = folder/"human_scores.json"
    data = read(path) if path.exists() else {"scores": {}}
    for row in rows:
        key = row["id"]
        if key in data["scores"]:
            continue
        start = monotonic()
        reason = row["reason"] if row["answer"] is None else run(row["answer"], tests[key])
        data["scores"][key] = dict(correct=reason is None, reason=reason, seconds=monotonic()-start)
        save(path, data)


def summarize(size, stage):
    root = ROOT/size/stage
    ids = read(LOW/"plan.json")["ids"] if stage == "quick" else read(PRIOR/"protocol.json")["held_out"]
    folders = [root/m for m in METHODS]
    if stage == "quick" and size == "8B":
        folders = [PRIOR/"FP16", LOW/"KD1"]
    else:
        tests = read((PRIOR if stage == "quick" else root)/"tests.json")
        for folder in folders:
            read(folder/f"{stage}.json")
            score_human(folder, tests, ids["humaneval"])
            if stage == "quick":
                for task in ("humaneval", "gsm8k"):
                    texts = [r["text"].strip() for p in folder.glob(task+"-*.json")
                             for r in read(p)["records"]]
                    if len(set(texts)-{""}) <= len(texts)//2:
                        raise ValueError(f"check template, repetition and EOS: {folder}/{task}")
    return {task: compare(*(results(folder, task, keys) for folder in folders))
            for task, keys in ids.items()}


def evaluate(stage, size):
    path = ROOT/size/stage/"KD1"/f"{stage}.json"
    if path.exists():
        return
    print(stage, size, flush=True)
    with Path(f"validation_multi_{stage}_{size}.log").open("a") as log:
        subprocess.run(["bash", "run_ayot.sh", "g4_multi.py", stage, size],
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    while not (ROOT/"Llama/KD1/model.json").exists():
        for stage in ("prepare", "convert", "kd"):
            path = Path(f"validation_llama_{stage}.log")
            if path.exists() and "Traceback (most recent call last)" in path.read_text():
                raise RuntimeError(path)
        sleep(30)
    if run("pass", "assert True") or run("pass", "assert False") != "assertion":
        raise RuntimeError("HumanEval runner self-test")
    evaluate("quick", "Llama")
    development = {s: summarize(s, "quick") for s in SIZES}
    save(ROOT/"development.json", development)
    freeze()
    subprocess.run(["python3", "g4_multi_report.py"], check=True)
    print("frozen", development, flush=True)
    for size in SIZES:
        freeze(verify=True)
        evaluate("final", size)
        summary = summarize(size, "final")
        save(ROOT/size/"final/summary.json", summary)
        print(size, summary, flush=True)
        subprocess.run(["python3", "g4_multi_report.py"], check=True)


if __name__ == "__main__":
    main()
