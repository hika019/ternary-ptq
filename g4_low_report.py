"""Run the frozen development decision after both independent training runs."""
import json
import subprocess
import sys
from pathlib import Path
from fractions import Fraction
from time import monotonic

from ayot_human import run
from g4_low_review import OLD, OUT, ROOT, parse, read, sha

NEW = ("KD1", "KD2")
RESULT = Path("results/ternary_layers/8B-g4-kd-low-lr.json")


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def records(folder, task, keys):
    files = [folder/"choice.json"] if task == "mmlu" else sorted(folder.glob(f"{task}-*.json"))
    rows = [r for p in files for r in read(p)["records"]][:len(keys)]
    if [r["id"] for r in rows] != keys:
        raise ValueError((folder, task))
    return rows


def evaluate(method, stage, ids, root=OUT):
    folder = root/method
    if not (folder/f"{stage}.json").exists():
        subprocess.run(["bash", "run_ayot.sh", "g4_kd_eval.py", method, stage], check=True)
    if run("def f(): return 1", "assert f() == 1") or run("pass", "assert False") != "assertion":
        raise RuntimeError("runner")
    tests = read(ROOT/"tests.json")
    path = folder/"human_scores.json"
    scores = read(path)["scores"] if path.exists() else {}
    for row in records(folder, "humaneval", ids["humaneval"]):
        key = row["id"]
        if key not in scores:
            start = monotonic()
            reason = row["reason"] if row["answer"] is None else run(row["answer"], tests[key])
            scores[key] = dict(correct=reason is None, reason=reason, seconds=monotonic()-start)
            write(path, dict(scores=scores))


def metrics(ids, methods):
    result = {}
    folders = {"FP16": ROOT/"FP16", "B": ROOT/"B", **{"old"+m: OLD/m for m in NEW},
               **{m: OUT/m for m in methods}}
    for task, keys in ids.items():
        correct = {}
        for name, folder in folders.items():
            rows = records(folder, task, keys)
            if task == "humaneval":
                scores = read(folder/"human_scores.json")["scores"]
                for r in rows:
                    r.update(scores[r["id"]])
            if task == "gsm8k":
                for r in rows:
                    r["answer"], _ = parse(r)
                    r["correct"] = r["answer"] is not None and r["answer"] == r["gold"]
            c = correct[name] = {r["id"] for r in rows if r["correct"]}
            a = correct["FP16"]
            b = correct.get("B", a)
            result.setdefault(name, {})[task] = dict(correct=len(c), n=len(keys),
                accuracy=len(c)/len(keys), retained=len(a & c), teacher=len(a),
                retention=len(a & c)/len(a), gain=sorted((a & c)-b), loss=sorted((a & b)-c),
                limit=sum(r.get("limit", False) for r in rows),
                missing=sum(r["answer"] is None for r in rows))
        result["FP16"][task]["gain"] = sorted(correct["FP16"]-correct["B"])
    return result


def choose(table):
    candidates = {}
    for m in NEW:
        rows = table[m].values()
        delta = [len(r["gain"])-len(r["loss"]) for r in rows]
        if max(delta) >= 2 and min(delta) >= -1:
            candidates[m] = sum(Fraction(r["retained"], r["teacher"]) for r in rows)/3
    return max(candidates, key=candidates.get, default=None)


def full_decision(table, winner):
    diffs = [r[k]-table["B"][task][k] for task, r in table[winner].items()
             for k in ("retained", "correct")]
    if min(diffs) > 0:
        return f"{winner}を開発用に採用。3課題すべてでBの正答率とFP16正解維持率を上回った。"
    if max(diffs) <= 0:
        return "Bを維持。"
    return "採用保留。"


def summarize(data, lines):
    if "selection" in data:
        quick = data["selection"]
        means = {m: sum(r["retention"] for r in quick["metrics"][m].values())/3 for m in NEW}
        quick["mean_retention"] = means
        pos = lines.index("## 簡易評価")+1
        changes = []
        for m in NEW:
            delta = [quick["metrics"][m][t]["correct"]-quick["metrics"]["old"+m][t]["correct"]
                     for t in ("gsm8k", "mmlu", "humaneval")]
            changes.append(m+"は"+"、".join(f"{d:+d}問" for d in delta))
        detail = []
        for m in NEW:
            rows = quick["metrics"][m]
            gains = [len(rows[t]["gain"])-len(rows[t]["loss"]) for t in ("gsm8k", "mmlu", "humaneval")]
            eligible = max(gains) >= 2 and min(gains) >= -1
            detail.append(f'{m}の純増は {gains}、平均維持率は{means[m]:.2%}（{"候補" if eligible else "対象外"}）。')
        lines[pos:pos] = ["", "GSM8K、MMLU、HumanEvalの順に比較した。" + "".join(detail),
                          "候補のうち平均維持率が最も高い方式のみを全件評価に進める。", "",
                          "同じ順で学習率を下げたときの正解数の変化を見ると、"+"、".join(changes)+"。"
                          "HumanEvalは16問と少なく、方式間の比較には不確実性が残る。"]
    if "full" not in data:
        return
    winner = data["selection"]["winner"]
    table = data["full"]["metrics"]
    summary = ["", "## 開発データでの結論", "",
               f'**{data["full"]["decision"]}** 比較対象のBは蒸留前のG4モデル。'
               "維持率はFP16正解のうち各方式も正解した割合。回復と喪失はFP16正解内でBと比較した。", "",
               "|課題|B正答率|"+winner+"正答率|正解数差|正答率差 (pt)|維持率差 (pt)|FP16正解の純増|",
               "|---|---:|---:|---:|---:|---:|---:|"]
    for task, row in table[winner].items():
        b = table["B"][task]
        summary.append(f'|{task}|{b["accuracy"]:.2%}|{row["accuracy"]:.2%}|'
                       f'{row["correct"]-b["correct"]:+d}|{100*(row["accuracy"]-b["accuracy"]):+.2f}|'
                       f'{100*(row["retention"]-b["retention"]):+.2f}|{row["retained"]-b["retained"]:+d}|')
    summary.extend(["", "簡易評価の問題を含み、MMLUは公式devの四択285問を再利用した。"
                    "選外方式の低学習率での全件成績と、最終評価用データでの優劣は未確認。", "",
                    "## WikiText-2 validation 全文", "",
                    "|方式|FP16からのKL|Top-1一致率|PPL|", "|---|---:|---:|---:|"])
    validation = data["validation"] = {}
    for m, folder in [("FP16", ROOT/"FP16"), ("B", ROOT/"B"), (winner, OUT/winner)]:
        row = validation[m] = read(folder/"validation.json")
        summary.append(f'|{m}|{row["kl"]:.6f}|{row["top1"]:.2%}|{row["ppl"]:.4f}|')
    lines[1:1] = summary


def report():
    review = read(OUT/"review.json")
    plan = read(OUT/"plan.json")
    files = [*Path(".").glob("g4_low*.py"), Path("g4_kd.py"), Path("g4_kd_eval.py"), OUT/"plan.json",
             OUT/"generation_review.jsonl"]
    data = dict(review=review, hashes={str(p): sha(p) for p in files}, frozen=plan["hashes"],
                commands=["python3 g4_low_review.py", "bash run_ayot.sh g4_kd.py --low-lr",
                          "python3 g4_low_report.py run"], lr=plan["lr"], training={})
    lines = ["# Qwen3-8B G4 低学習率蒸留", "", "## 旧生成文の確認", "",
             "[前回](G4_KD_REPORT.md)のKD1〜KD3のいずれかで抽出失敗、上限到達、またはBの正解を失った問題の和集合を調べた。"
             "抽出不可は回答が得られなかった件数で、上限との重複を含む。", "",
             "分類は抽出対象内の自動判定。上限・抽出不可・重複の3列は開発全体。上限は生成ログから集計。", "",
             "|課題|方式|対象|正解|形式|数値・コード誤り|反復・途中終了|不明|上限|抽出不可|重複|",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for task, stats in review["tasks"].items():
        for m, r in stats.items():
            if m == "selected":
                continue
            c = r["categories"]
            values = [task, m, stats["selected"], c.get("correct", 0), c.get("format", 0),
                      c.get("math_or_code", 0), c.get("repeat", 0)+c.get("limit", 0),
                      c.get("unknown", 0), r["limit"], r["missing"], r["overlap"]]
            lines.append("|"+"|".join(map(str, values))+"|")
    lines.extend(["", "GSM8K 1001で旧KD1は正解2を2:00と表記。7では160を100と誤算した。"
                  "旧KD2の7は指定形式を欠き、数値も120と誤った。形式分類だけから能力低下は判断できない。"
                  "HumanEval 138で旧KD1はテスト不合格、旧KD2は途中終了。123の旧KD3は時間またはメモリ制限で原因不明。採点規則は維持した。",
                  "", "## 学習率0.0001での再検証", "",
                  "[実験計画](ternary_ptq_g4_kd_low_lr.md)に従い、旧方式（oldKD1・oldKD2）のAdamW学習率を0.001から0.0001に変更。"
                  "Bから独立に初期化し、同じ128窓（各2,048トークン）を同順で1巡した。"
                  "KD1は全語彙KLをK₀で割り、KD2はこれと36層の中間出力誤差H/H₀を等分した。"
                  "G4・回転幅4,096・INT8活性値とSTEを維持し、勾配ノルム上限1、重み減衰0でスケールのみ更新した。", "",
                  "以下の学習中KLはWikiText-2 validation冒頭の重複しない4窓の平均。候補選定には使わない。", "",
                  "FP16正解内の対B純増が1課題以上で2問以上、全課題で−1問以上なら候補。維持率の単純平均、同点時はKD1で選ぶ。"])
    if (OUT/"inputs.json").exists():
        inputs = data["inputs"] = read(OUT/"inputs.json")
        lines.append(f'\nB logits最大差 {inputs["max_diff"]}、K₀・H₀ {inputs["norms"]}。')
    for m in NEW:
        folder = OUT/m
        training = data["training"][m] = {}
        for key in ("probes", "model", "quick", "full", "validation"):
            if (folder/f"{key}.json").exists():
                training[key] = read(folder/f"{key}.json")
        if (folder/"steps.json").exists():
            steps = read(folder/"steps.json")["records"]
            training.update(updates=len(steps), seconds=sum(r["seconds"] for r in steps),
                            peak_bytes=max(r["peak_bytes"] for r in steps))
            lines.append(f'\n{m} {len(steps)}更新、学習 {training["seconds"]:.1f} 秒、GPU最大確保 {training["peak_bytes"]/2**30:.2f} GiB。')
            for r in training.get("probes", []):
                lines.append(f'\n- {r["step"]}更新後の平均KL {r["mean"]:.6f}')
    for key in ("selection", "full"):
        path = OUT/f"{key}.json"
        if not path.exists():
            continue
        stage = data[key] = read(path)
        lines.extend(["", "## "+("簡易評価" if key == "selection" else "全件評価"), "",
                      "|方式|課題|正解|維持率|回復|喪失|上限|抽出不可|", "|---|---|---|---|---|---|---|---|"])
        for name, tasks in stage["metrics"].items():
            for task, r in tasks.items():
                lines.append(f'|{name}|{task}|{r["correct"]}/{r["n"]}|{r["retention"]:.2%}|{len(r["gain"])}|{len(r["loss"])}|{r["limit"]}|{r["missing"]}|')
        if key == "selection":
            lines.append("\n"+stage["decision"])
        else:
            stage["decision"] = full_decision(stage["metrics"], data["selection"]["winner"])
    if "selection" not in data:
        lines.append("\n実行途中。全件評価の判断は未確定。")
    lines.extend(["", "## 検査と計測", ""])
    for m, record in data["training"].items():
        if "quick" in record:
            audit = record["quick"]["audit"]
            lines.append(f'- {m}は保存時に三値コードをBから引き継ぎ、回転符号はBと同じ幅別seedで生成し、全テンソルを読み戻して照合。'
                         f'正の有限なFP16スケール{record["model"]["scales"]:,}個、'
                         f'推論時に{audit["matrices"]}行列の読み込みと対象外{audit["unchanged"]}テンソルの不変性を検査。')
        for stage, label in [("quick", "簡易評価"), ("full", "追加評価（WikiText-2を含む）")]:
            if stage in record:
                r = record[stage]
                lines.append(f'- {m} {label}のGPU処理 {r["seconds"]:.1f} 秒、最大確保 {r["peak_bytes"]/2**30:.2f} GiB。')
    lines.extend(["", "## 再現手順", "", "~~~sh", *data["commands"], "~~~", "",
                  "保存先は `output/g4_kd_low_lr/`。比較は generation_review.jsonl、固定IDは plan.json、"
                  "各方式の steps.json、probes.json、D/rotated.safetensors に学習記録とモデルを保存。"
                  "検査値・ハッシュ・工程別計測は `results/ternary_layers/8B-g4-kd-low-lr.json` を参照。GPUピークは各プロセス内の累積値。"])
    summarize(data, lines)
    write(RESULT, data)
    Path("G4_KD_LOW_LR_REPORT.md").write_text("\n".join(lines)+"\n")


def main():
    plan = read(OUT/"plan.json")
    for path, digest in plan["hashes"].items():
        if sha(Path(path)) != digest:
            raise ValueError(path)
    for m in NEW:
        evaluate(m, "quick", plan["ids"])
    table = metrics(plan["ids"], NEW)
    winner = choose(table)
    write(OUT/"selection.json", dict(metrics=table, winner=winner,
          decision=f"{winner}が条件を満たし全件評価へ。" if winner else "条件を満たす方式なし。Bを維持。少数標本のため蒸留の限界は未確定。"))
    report()
    if winner:
        ids = read(ROOT/"protocol.json")["dev"]
        evaluate(winner, "full", ids)
        table = metrics(ids, [winner])
        decision = full_decision(table, winner)
        write(OUT/"full.json", dict(metrics=table, decision=decision))
        report()


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        main()
    else:
        report()
