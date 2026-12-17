"""Advance the frozen QAT comparison one decision at a time."""
import subprocess
from fractions import Fraction
from pathlib import Path

from g4_low_report import OUT, ROOT, evaluate, parse, read, records, write

WORK = Path("output/g4_qat_ayot")
BASE = {"FP16": ROOT/"FP16", "B": ROOT/"B", "C": ROOT/"C", "KD1": OUT/"KD1"}


def quick_ids():
    return read(OUT/"plan.json")["ids"]


def full_ids():
    return read(ROOT/"protocol.json")["dev"]


def folder(name):
    return BASE.get(name, WORK/name)


def correct(name, task, keys, full):
    rows = records(folder(name), task, full)
    selected = set(keys)
    rows = [r for r in rows if r["id"] in selected]
    if task == "humaneval":
        scores = read(folder(name)/"human_scores.json")["scores"]
        for r in rows:
            r.update(scores[r["id"]])
    if task == "gsm8k":
        for r in rows:
            r["answer"], r["reason"] = parse(r)
            r["correct"] = r["answer"] is not None and r["answer"] == r["gold"]
    return {r["id"] for r in rows if r["correct"]}, rows


def compare(name, base, ids=None, rest=False):
    if ids is None:
        ids = quick_ids()
    result = {}
    for task, keys in ids.items():
        subset = keys[len(quick_ids()[task]):] if rest else keys
        if not subset:
            continue
        a, _ = correct("FP16", task, subset, keys)
        b, _ = correct(base, task, subset, keys)
        c, rows = correct(name, task, subset, keys)
        result[task] = dict(correct=len(c), n=len(rows), accuracy=len(c)/len(rows),
            retained=len(a & c), teacher=len(a), retention=len(a & c)/len(a) if a else None,
            gain=sorted((a & c)-b), loss=sorted((a & b)-c),
            limit=sum(bool(r.get("limit")) for r in rows),
            missing=sum(r["answer"] is None for r in rows),
            failed_ids=[r["id"] for r in rows if r["answer"] is None])
    return result


def eligible(table):
    delta = [len(r["gain"])-len(r["loss"]) for r in table.values()]
    return min(delta) >= -1 and max(delta) >= 2


def duration(name):
    path = folder(name)
    data = read(path/"steps.json")
    seconds = sum(r["seconds"] for r in (data if isinstance(data, list) else data["records"]))
    if name in ("repeat", "fresh"):
        seconds += duration(read(path/"initial.json")["parent"])
    return seconds


def choose(base, names):
    tables = {n: compare(n, base) for n in names}
    good = [n for n in names if eligible(tables[n])]
    def rank(n):
        return sum(Fraction(r["retained"], r["teacher"]) for r in tables[n].values()), -duration(n)
    winner = max(good, key=rank, default=base)
    print(base, names, winner, flush=True)
    return dict(base=base, winner=winner, results=tables)


def train(name, *args):
    if not (folder(name)/"model.json").exists():
        subprocess.run(["bash", "run_ayot.sh", "g4_qat.py", name, *args], check=True)
    evaluate(name, "quick", quick_ids(), WORK)


def main():
    if read(WORK/"plan.json")["ids"] != quick_ids():
        raise ValueError("plan")
    train("B_QAT")
    first = choose("KD1", ["B_QAT"])
    write(WORK/"first.json", first)
    c = "C_QAT" if first["winner"] == "B_QAT" else "C_fixed"
    train(c)
    second = choose(first["winner"], [c])
    second["vs_C"] = compare(c, "C")
    write(WORK/"second.json", second)
    parent = second["winner"]
    candidates = ["B_QAT", c]
    if parent == "KD1":
        parent = "B_fixed"
        if not (folder(parent)/"model.json").exists():
            subprocess.run(["bash", "run_ayot.sh", "g4_qat.py", parent], check=True)
        if not read(folder(parent)/"model.json")["matches_KD1"]:
            train(parent)
            candidates.append(parent)
    if not (WORK/"fresh_inputs.json").exists():
        subprocess.run(["bash", "run_ayot.sh", "g4_fresh.py"], check=True)
    for name in ("repeat", "fresh"):
        train(name, parent)
    third = choose("KD1" if parent == "B_fixed" and parent not in candidates else parent,
                   ["repeat", "fresh"])
    write(WORK/"third.json", third)
    selection = choose("KD1", candidates+["repeat", "fresh"])
    path = WORK/"selection.json"
    if path.exists() and read(path) != selection:
        raise ValueError("selection changed")
    write(path, selection)
    winner = selection["winner"]
    if winner != "KD1":
        evaluate(winner, "full", full_ids(), WORK)
    from g4_qat_report import report
    report()


if __name__ == "__main__":
    main()
