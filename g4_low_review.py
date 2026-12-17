"""Review previous generations and freeze development prefixes before training."""
import json
import re
from collections import Counter
from pathlib import Path
from time import monotonic
from resource import getrusage, RUSAGE_SELF

from ayot_summary import ROOT, read, sha
from g4_score import parse

OLD = Path("output/g4_kd")
OUT = Path("output/g4_kd_low_lr")
METHODS = ("FP16", "B", "KD1", "KD2", "KD3")
SIZES = dict(gsm8k=32, mmlu=285, humaneval=16)


def classify(row):
    if row["correct"]:
        return "correct"
    if row["limit"]:
        return "limit"
    if re.search(r"(.{25,150}?)\1{2}", row["text"], re.S):
        return "repeat"
    if row["reason"] in ("wrong", "assertion", "exception", "syntax"):
        return "math_or_code"
    if row["reason"] in ("extraction", "conflict") and row["text"].strip():
        return "format"
    return "unknown"


def load_rows(task, method, ids):
    folder = (ROOT if method in METHODS[:2] else OLD) / method
    math = task == "gsm8k"
    scores = ({r["id"]: r for r in read(OLD/method/"scores.json")} if math
              else read(folder/"human_scores.json")["scores"])
    rows = {}
    for p in sorted(folder.glob(f"{task}-*.json")):
        for raw in read(p)["records"]:
            key = raw["id"]
            s = scores[key]
            if math:
                answer, reason = parse(raw)
                if answer != s["answer"] or s["correct"] != (answer is not None and answer == raw["gold"]):
                    raise ValueError(key)
            row = dict(text=raw["text"], tokens=len(raw["tokens"]), limit=raw["limit"],
                       answer=s.get("answer", raw["answer"]), correct=s["correct"],
                       reason=s["reason"], gold=raw.get("gold"))
            row["category"] = classify(row)
            rows[key] = row
    if list(rows) != ids:
        raise ValueError((task, method))
    return rows


def main():
    start = monotonic()
    OUT.mkdir(exist_ok=True)
    dev = read(ROOT/"protocol.json")["dev"]
    plan = dict(ids={k: dev[k][:v] for k, v in SIZES.items()}, lr=0.0001,
                min_gain=2, worst_allowed=-1, tie="mean retention then KD1",
                hashes={str(p): sha(p) for p in [ROOT/"protocol.json", Path("g4_score.py"),
                        Path("ayot_tasks.py"), ROOT/"tests.json", Path("ayot_human.py")]})
    stats = {}
    with (OUT/"generation_review.jsonl").open("w") as f:
        for task in ("gsm8k", "humaneval"):
            data = {m: load_rows(task, m, dev[task]) for m in METHODS}
            subset = []
            for key in dev[task]:
                rows = {m: data[m][key] for m in METHODS}
                if any(r["limit"] or r["answer"] is None or (rows["B"]["correct"] and not r["correct"])
                       for r in (rows[m] for m in METHODS[2:])):
                    subset.append(key)
                    print(json.dumps(dict(task=task, id=key, methods=rows), ensure_ascii=False), file=f)
            stats[task] = dict(selected=len(subset))
            for m, rows in data.items():
                examples = {rows[k]["category"]: k for k in subset}
                stats[task][m] = dict(categories=Counter(rows[k]["category"] for k in subset),
                    examples=examples, limit=sum(r["limit"] for r in rows.values()),
                    missing=sum(r["answer"] is None for r in rows.values()),
                    overlap=sum(r["limit"] and r["answer"] is None for r in rows.values()))
    (OUT/"plan.json").write_text(json.dumps(plan, indent=2))
    (OUT/"review.json").write_text(json.dumps(dict(tasks=stats, seconds=monotonic()-start,
        rss_kib=getrusage(RUSAGE_SELF).ru_maxrss), indent=2))
    print(stats)


if __name__ == "__main__":
    main()
