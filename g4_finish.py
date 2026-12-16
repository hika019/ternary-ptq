"""Host-side isolated HumanEval and paired development report."""
import json
from pathlib import Path
from time import monotonic

from ayot_human import run
from ayot_summary import read, sha
from g4_score import ROOT, PRIOR

RESULT = Path("results/ternary_layers/8B-g4-81.json")
FOLDER = ROOT / "B81"
NAMES = ("FP16", "B", "B81")


def batches(folder, task):
    return [read(p) for p in sorted(folder.glob(task + "-*.json"))]


def human():
    if run("def f(): return 1", "assert f() == 1") or run("pass", "assert False") != "assertion":
        raise RuntimeError("runner self-test failed")
    tests = read(PRIOR / "tests.json")
    rows = [r for batch in batches(FOLDER, "humaneval") for r in batch["records"]]
    if [r["id"] for r in rows] != read(PRIOR / "protocol.json")["dev"]["humaneval"]:
        raise ValueError("generation incomplete")
    scores = {}
    for r in rows:
        start = monotonic()
        reason = r["reason"] if r["answer"] is None else run(r["answer"], tests[r["id"]])
        scores[r["id"]] = dict(correct=reason is None, reason=reason, seconds=monotonic()-start)
    (FOLDER / "human_scores.json").write_text(json.dumps(dict(scores=scores), indent=2))


def report():
    protocol = read(PRIOR / "protocol.json")
    folders = dict(FP16=PRIOR / "FP16", B=PRIOR / "B", B81=FOLDER)
    conversion = read(FOLDER / "conversion.json")
    profile = conversion["diagnostics"]["first_layer"]
    data = dict(rescore=read(ROOT / "rescore.json"), tasks={}, model=protocol["model"],
                conversion={k: v for k, v in conversion.items() if k != "diagnostics"},
                first_layer=profile, paths={k: str(v) for k, v in folders.items()},
                validation={k: read(v / "validation.json") for k, v in folders.items()},
                commands=["bash run_g4_81.sh > validation_g4_81.log 2>&1"],
                code={p.name: sha(p) for p in [*Path(".").glob("*.py"), Path("run_g4_81.sh"), Path("run_ayot.sh")]},
                hashes={str(p): sha(p) for p in [PRIOR / "protocol.json", PRIOR / "tests.json",
                        PRIOR / "choice_protocol.json", *ROOT.glob("*/*.json")]},
                datasets=protocol["files"])
    lines = ["# Qwen3-8B G4 全探索の開発評価", "",
             "BとB81は同じ128窓で校正。GSM8Kは最終回答の一致を要求し、EOSなしの上限到達を除外した。",
             "再採点はFP16 621→621、A 438→437、B 556→556、C 553→553。Aの gsm8k/test/1021 は上限到達。",
             "", "|課題|方式|正解|正答率|対FP16 (pt)|維持率|上限|抽出失敗（上限除外）|",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    gains = []
    for task in ("gsm8k", "mmlu", "humaneval"):
        correct = {}
        info = data["tasks"][task] = {}
        for name, folder in folders.items():
            chunks = [read(folder / "choice.json")] if task == "mmlu" else batches(folder, task)
            rows = [r for batch in chunks for r in batch["records"]]
            ids = [r["id"] for r in rows]
            if ids != protocol["dev"][task]:
                raise ValueError(task)
            results = {r["id"]: r for r in rows}
            if task == "gsm8k":
                results = {r["id"]: r for r in read(ROOT / name / "scores.json")}
            if task == "humaneval":
                results = read(folder / "human_scores.json")["scores"]
            limits = {r["id"] for r in rows if r.get("limit")}
            failed = sum(results[k]["reason"] in ("conflict", "extraction", "no_final")
                         for k in ids if k not in limits)
            success = correct[name] = {k for k in ids if results[k]["correct"]}
            base = correct["FP16"]
            n = len(ids)
            rate = len(success)/n
            delta = 100*(len(success)-len(base))/n
            retained = len(success & base)/len(base)
            info[name] = dict(correct=len(success), total=n, accuracy=rate, delta_pp=delta,
                              retained=len(success & base), retention=retained, limits=len(limits),
                              extraction=failed, seconds=sum(x["seconds"] for x in chunks))
            lines.append(f"|{task}|{name}|{len(success)}/{n}|{rate:.2%}|{delta:+.2f}|{retained:.2%}|{len(limits)}|{failed}|")
        info["recovered"] = sorted((base & correct["B81"]) - correct["B"])
        info["lost"] = sorted((base & correct["B"]) - correct["B81"])
        gains.append(len(info["recovered"])-len(info["lost"]))
    lines += ["", "FP16正解内でのBからB81への変化", ""]
    for task, info in data["tasks"].items():
        lines.append(f"- {task} は回復 {len(info['recovered'])} 件、喪失 {len(info['lost'])} 件")
    decision = "採用保留" if min(gains) < 0 < max(gains) else "B維持"
    if min(gains) >= 0 and max(gains) > 0:
        decision = "維持率ではB81が候補。開発評価のみのため採用保留"
    data["decision"] = decision
    lines += ["", decision, "", "## WikiText-2 validation", ""]
    for name, row in data["validation"].items():
        lines.append(f"- {name} PPL {row['ppl']:.4f}、全語彙KL {row['kl']:.5f}、Top-1一致 {row['top1']:.2%}")
    lines += ["", "## 再現と検査", "", "実行 `bash run_g4_81.sh > validation_g4_81.log 2>&1`",
              f"先頭層 {profile['seconds']:.1f} 秒、最大割当 {profile['peak_allocated_bytes']/2**30:.2f} GiB、36層見積 {profile['estimated_seconds']:.0f} 秒、変換実測 {conversion['seconds']:.0f} 秒。",
              "単体テスト通過後に変換。読み戻しで252行列、回転符号、対象外147テンソルを検査。",
              f"校正 SHA256 `{conversion['sample']}`。",
              "問題別結果は `output/g4_81/*/scores.json` と `output/g4_81/B81/`、既存の生成文は `output/ayot/`。",
              f"コード・データのハッシュ、時間、回復・喪失IDは `{RESULT}` に収録。"]
    RESULT.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    Path("G4_81_REPORT.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    human()
    report()
