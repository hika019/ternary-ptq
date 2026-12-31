"""Summarize complete tasks, separating strict and supplemental scoring."""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from ayot_rescore import FORMAT_RULE, RULE, formatted, rescore

ROOT = Path("output/ayot")
RESULT = Path("results/ternary_layers/8B-g4-ayot.json")
NAMES = ("FP16", "A", "B", "C")
PAIRS = (("FP16", "A"), ("FP16", "B"), ("FP16", "C"),
         ("A", "B"), ("B", "C"), ("A", "C"))


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(base, rows):
    if not base or base.keys() != rows.keys():
        raise ValueError("incompatible IDs")
    both = sum(base[k]["correct"] and rows[k]["correct"] for k in base)
    lost = [k for k in base if base[k]["correct"] and not rows[k]["correct"]]
    gained = [k for k in base if not base[k]["correct"] and rows[k]["correct"]]
    n = both + len(lost)
    m = len(lost) + len(gained)
    tail = sum(math.comb(m, i) for i in range(min(len(lost), len(gained))+1))
    return dict(discordant=m, exact_p=min(1., 2*tail / (1 << m)), both=both, lost=lost, gained=gained, neither=len(base)-n-len(gained),
                delta_pp=100*(len(gained)-len(lost))/len(base),
                performance=(both+len(gained))/n if n else None,
                retention=both/n if n else None)


def summarize(rows):
    n = len(rows)
    hits = sum(r["correct"] for r in rows)
    stats = dict(n=n, correct=hits, accuracy=hits/n, tokens=sum(len(r["tokens"]) for r in rows),
                 failures=Counter(r["reason"] for r in rows if r["reason"]),
                 extracted=sum(r["answer"] is not None for r in rows)/n)
    if "limit" in rows[0]:
        stats["limit_rate"] = sum(r["limit"] for r in rows)/n
        stats["reached"] = sum(bool(r["final"]) and not r["limit"] for r in rows)/n
        stats["failure_at_limit"] = Counter(r["reason"] for r in rows if r["limit"] and r["reason"])
    return stats


def collect(folder, task, expected):
    paths = sorted(folder.glob("choice.json" if task == "choice" else f"{task}-*.json"))
    batches = [read(p) for p in paths]
    rows = [r for b in batches for r in b["records"]]
    if [r["id"] for r in rows] != expected[:len(rows)]:
        raise ValueError("development IDs differ")
    if len(rows) != len(expected):
        return
    times = dict(seconds=sum(b["seconds"] for b in batches))
    if task == "humaneval":
        path = folder / "human_scores.json"
        if not path.exists():
            return
        data = read(path)
        if data["config"]["inputs"] != {p.name: sha(p) for p in paths}:
            raise ValueError("HumanEval inputs changed")
        scores = data["scores"]
        if set(scores) != set(expected):
            return
        for row in rows:
            row.update(scores[row["id"]])
        times["test_seconds"] = sum(r["seconds"] for r in rows)
    if any(r["correct"] is None for r in rows):
        raise ValueError("unscored response")
    yield task, rows, times
    if task == "gsm8k":
        for key, scorer in (("rescored", rescore), ("formatted", formatted)):
            revised = [scorer(r) for r in rows]
            path = folder / (key + "_gsm8k.json")
            compact = [{k: r[k] for k in ("id", "answer", "reason", "correct")} for r in revised]
            path.write_text(json.dumps(compact, indent=2) + "\n")
            yield "gsm8k_" + key, revised, times


def artifacts():
    result = {}
    for name in NAMES:
        folder = ROOT / name
        result[name] = item = {}
        for key in ("validation", "calibration", "conversion"):
            path = folder / (key + ".json")
            if path.exists():
                item[key] = {k: v for k, v in read(path).items() if k != "diagnostics"}
        item["files"] = {p.name: sha(p) for p in sorted(folder.glob("*.json"))}
    return result


def main():
    protocol = read(ROOT / "protocol.json")
    config = {k: v for k, v in protocol.items() if k not in ("dev", "held_out", "chat")}
    paths = [*sorted(Path(".").glob("ayot*.py")), Path("run_ayot.sh")]
    prior_path = RESULT.with_name("8B-step-2-6.json")
    prior = read(prior_path)
    data = dict(status="in progress", config=config, protocol_sha256=sha(ROOT / "protocol.json"),
                check=read(ROOT / "check.json"), choice=read(ROOT / "choice_protocol.json"),
                tasks={}, comparisons={}, scoring=dict(rescored=RULE, formatted=FORMAT_RULE,
                reached="nonempty final response with EOS before truncation",
                humaneval="network none, read-only, 512 MiB, 1 CPU, timeout 6 s"),
                code={str(p): sha(p) for p in paths}, reference_sha256=sha(prior_path),
                reference_config=prior["config"], geometry=dict(group=4, block=4096, passes=1),
                teacher_seconds=sum(read(p)["seconds"] for p in (ROOT / "teacher").glob("*.json")))
    data["prior_validation"] = {
        name: {k: prior["rows"][key][k] for k in ("ppl", "kl", "top1")}
        for name, key in [("FP16", "original"), ("A", "p1_local_g4_b4096")]}
    for task in ("mmlu", "choice", "gsm8k", "humaneval"):
        expected = protocol["dev"]["mmlu" if task == "choice" else task]
        complete = {}
        for name in NAMES:
            for label, rows, times in collect(ROOT / name, task, expected):
                complete.setdefault(label, {})[name] = {r["id"]: r for r in rows}
                stats = dict(summarize(rows), **times)
                if "subject" in rows[0]:
                    stats["subjects"] = {s: summarize([r for r in rows if r["subject"] == s])
                                         for s in sorted({r["subject"] for r in rows})}
                data["tasks"].setdefault(label, {})[name] = stats
                print(label, name, stats["correct"], stats["n"])
        for label, models in complete.items():
            for a, b in PAIRS:
                if a in models and b in models:
                    data["comparisons"].setdefault(label, {})[f"{a}->{b}"] = compare(models[a], models[b])
    pilots = sorted((ROOT / "pilot").glob("code-*.json"))
    data["pilot"] = dict(request="Explain the algorithm briefly in 3 sentences, then give one complete concise Python solution in a fenced python block. Omit examples and tests.",
                         excluded=True, files={p.name: sha(p) for p in pilots},
                         seconds=sum(read(p)["seconds"] for p in pilots))
    data["artifacts"] = artifacts()
    data["commands"] = ["python3 ayot_fetch.py", "python3 ayot_download.py",
                        "bash run_ayot.sh ayot_check.py", "bash run_ayot.sh ayot_eval.py FP16 A",
                        "bash run_ayot.sh ayot_choice.py FP16 A", "bash run_ayot.sh ayot_score.py",
                        "python3 ayot_human.py FP16 A", "bash run_ayot.sh -m unittest -v",
                        "bash run_ayot.sh ayot_prepare.py", "bash run_ayot.sh ayot_convert.py",
                        "bash run_ayot.sh ayot_choice.py B C", "bash run_ayot.sh ayot_eval.py B C",
                        "python3 ayot_human.py B C", "python3 ayot_summary.py", "python3 ayot_report.py"]
    data["split_counts"] = {k: len(v) for k, v in protocol["dev"].items()}
    data["chat_sha256"] = hashlib.sha256(protocol["chat"].encode()).hexdigest()
    data["calibration_A"] = read(RESULT.with_name("8B-calibration.json"))
    data["paths"] = dict(root=str(ROOT), protocol="protocol.json", teacher="teacher/",
                         A=prior["rows"]["p1_local_g4_b4096"]["checkpoint"],
                         B=str(ROOT/"B/D"), C=str(ROOT/"C/D"))
    if (len(data["tasks"]) == 6 and all(len(t) == 4 for t in data["tasks"].values())
            and all("validation" in a for a in data["artifacts"].values())):
        data["status"] = "complete"
    RESULT.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
