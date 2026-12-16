"""Collect development metrics, including partial training progress."""
import json
from collections import Counter
from pathlib import Path

from ayot_summary import read, sha
from g4_score import PRIOR, ROOT, score

OUT = Path("output/g4_kd")
RESULT = Path("results/ternary_layers/8B-g4-kd.json")
METHODS = ("KD1", "KD2", "KD3")


def tasks(folder):
    return {
        "GSM8K": {r["id"]: r for r in read(OUT/folder.name/"scores.json")},
        "MMLU": {r["id"]: r for r in read(folder/"choice.json")["records"]},
        "HumanEval": read(folder/"human_scores.json")["scores"],
    }


def correct(rows):
    return {key for key, row in rows.items() if row["correct"]}


def main():
    changes = {n: score(PRIOR/n, read(ROOT/n/"scores.json"), OUT) for n in ("FP16", "B")}
    teacher, base = (tasks(PRIOR/n) for n in ("FP16", "B"))
    commands = ["bash run_ayot.sh g4_kd.py KD1 KD2 KD3",
                "for m in KD1 KD2 KD3; do bash run_ayot.sh g4_kd_eval.py $m && python3 ayot_human.py $m; done",
                "python3 g4_kd_report.py"]
    files = [*Path(".").glob("g4_*.py"), Path("ayot_human.py"), Path("run_ayot.sh")]
    data = dict(rescore=changes, commands=commands, code={p.name: sha(p) for p in sorted(files)},
                inputs=read(OUT/"inputs.json"), training={}, evaluation={})
    lines = ["# Qwen3-8B G4 スケール蒸留（開発評価）", "",
             "GSM8Kの再採点による正誤変更数は " +
             "、".join(f"{n} {len(r['changes'])}件" for n, r in changes.items()) + "。", "",
             "|方式|課題|正解|正答率|FP16差 (pt)|正解維持率|回復|喪失|上限|抽出失敗|",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name in ("FP16", "B", *METHODS):
        folder = (OUT if name in METHODS else PRIOR)/name
        if not (folder/"human_scores.json").exists() or not (OUT/name/"scores.json").exists():
            continue
        rows = tasks(folder)
        if len(rows["HumanEval"]) != 82:
            continue
        ev = dict(validation=read(folder/"validation.json"))
        data["evaluation"][name] = ev
        for task, results in rows.items():
            if results.keys() != teacher[task].keys() or results.keys() != base[task].keys():
                raise ValueError(task)
            a, b, c = map(correct, (teacher[task], base[task], results))
            n = len(results)
            reasons = Counter(r.get("reason") for r in results.values())
            limit = reasons["limit"]
            fail = sum(reasons[k] for k in ("extraction", "no_final", "conflict"))
            r = dict(correct=len(c), total=n, accuracy=len(c)/n, delta=(len(c)-len(a))/n,
                     retention=len(a & c)/len(a), recovered=sorted((a & c)-b),
                     lost=sorted((a & b)-c), reasons={k:v for k,v in reasons.items() if k})
            ev[task] = r
            lines.append(f"|{name}|{task}|{len(c)}/{n}|{r['accuracy']:.2%}|{100*r['delta']:+.2f}|"
                         f"{r['retention']:.2%}|{len(r['recovered'])}|{len(r['lost'])}|{limit}|{fail}|")
    lines += ["", "回復・喪失はFP16正解に限定したB比。", "", "## WikiText-2 validation", ""]
    for name, ev in data["evaluation"].items():
        v = ev["validation"]
        lines.append(f"- {name}　KL {v['kl']:.5f}、Top-1 {v['top1']:.2%}、PPL {v['ppl']:.4f}")
    info = data["inputs"]
    lines += ["", "## 学習と検査", "", f"更新前の最大logits差 {info['max_diff']}、先頭予測 {info['first']}。",
              f"K₀、H₀ は {info['norms']}。", ""]
    for name in ("trial", *METHODS):
        folder = OUT/name
        if not (folder/"steps.json").exists():
            continue
        run = read(folder/"steps.json")
        data["training"][name] = run
        if (folder/"model.json").exists():
            run["model"] = read(folder/"model.json")
        rows = run["records"]
        lines.append(f"- {name}　{len(rows)}更新、損失 {rows[0]['loss']:.5f} → {rows[-1]['loss']:.5f}、"
                     f"最終勾配ノルム {rows[-1]['norm']:.5f}、{sum(r['seconds'] for r in rows):.1f}秒、"
                     f"ピーク {rows[-1]['peak_bytes']/2**30:.2f} GiB")
    data["status"] = "complete" if len(data["evaluation"]) == 5 else "partial"
    if data["status"] == "complete":
        lines += ["", "## 判断", "",
                  "現行Bを維持し、蒸留版の採用は保留する。KD2はHumanEvalで8問、KD3はMMLUで6問増えたが、"
                  "GSM8Kは全方式で45〜69問減り、抽出失敗もBの2件から34〜70件に増えた。",
                  "全方式でPPLは改善したが、教師とのTop-1一致率は低下した。",
                  "", "最初と最後の各32更新の平均（異なる窓、各分野8窓ずつ）", ""]
        for name in METHODS:
            rows = data["training"][name]["records"]
            means = {key: [sum(x[key] for x in part)/32 for part in (rows[:32], rows[-32:])]
                     for key in ("K", "H", "norm") if rows[0][key] is not None}
            data["training"][name]["first_last_32"] = means
            lines.append(f"- {name}　" + "、".join(f"{k} {a:.4f} → {b:.4f}" for k, (a,b) in means.items()))
        lines += ["", "学習時のKとクリップ前の勾配ノルムは全方式で低下し、KD2・KD3のHは上昇した。"
                  "比較窓が異なるため、次は同一窓で更新途中のK・Hを追い、学習率を下げた場合の抽出失敗と正解維持率を検証する。"
                  "今回の128更新だけでスケール学習の限界は判断できない。"]
    lines += ["", "全方式の開発評価が揃うまでBを維持する。" if data["status"] == "partial" else "",
              "", "各更新の損失、問題ID、検査値とSHA256は " + str(RESULT) + " に記録。", "",
              "~~~bash", *commands, "~~~"]
    RESULT.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    Path("G4_KD_REPORT.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
