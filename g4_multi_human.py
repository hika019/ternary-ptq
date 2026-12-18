"""Score step 04 outputs in the existing isolated HumanEval runner."""
import json
from pathlib import Path

from ayot_human import run, ROOT, read
from g4_multi_report import LOW, compare, results


def main():
    tests = read(ROOT/"tests.json")
    plan = read(LOW/"plan.json")["ids"]
    if run("def f(): return 1", "assert f() == 1") or run("pass", "assert False") != "assertion":
        raise RuntimeError("runner self-test failed")
    for size in ("14B", "4B"):
        root = Path("output/g4_multi")/size/"quick"
        for method in ("FP16", "KD1"):
            folder = root/method
            rows = read(folder/"humaneval-0000.json")["records"]
            if [r["id"] for r in rows] != plan["humaneval"]:
                raise ValueError("unexpected IDs")
            path = folder/"human_scores.json"
            data = read(path) if path.exists() else {"scores": {}}
            for row in rows:
                key = row["id"]
                if key in data["scores"]:
                    continue
                reason = row["reason"] if row["answer"] is None else run(row["answer"], tests[key])
                data["scores"][key] = dict(correct=reason is None, reason=reason)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(data, indent=2))
                tmp.replace(path)
        for task, ids in plan.items():
            print(size, task, compare(*(results(root/m, task, ids) for m in ("FP16", "KD1"))))


if __name__ == "__main__":
    main()
