"""Publish measured outcomes and the decision from frozen development IDs."""
from pathlib import Path

from ayot_summary import sha
from g4_qat_run import WORK, quick_ids, full_ids, compare, folder, read, write

RESULT = Path("results/ternary_layers/8B-g4-qat-ayot.json")
REPORT = Path("G4_QAT_AYOT_REPORT.md")


def decision(table, winner):
    if winner == "KD1":
        return "簡易評価で基準を満たす方式がなく、現行KD1を維持。追加の全件評価はなし。"
    changes = {k: [r[k]-table["KD1"][t][k] for t, r in table[winner].items()]
               for k in ("retained", "correct")}
    values = changes["retained"]+changes["correct"]
    if min(values) >= 0 and max(changes["retained"]) > 0:
        return f"{winner}を開発基準に採用。"
    if min(values) < 0 < max(values):
        return "課題・指標間で優劣が分かれたため採用保留。"
    return "採用条件を満たさず、現行KD1を維持。"


def table(lines, title, data):
    lines.extend(["", "### "+title, "", "| 方式 | 課題 | 正答率 | FP16正解維持率 | 回復 / 喪失 | 上限 / 抽出失敗 |",
                  "|---|---|---:|---:|---:|---:|"])
    for n, tasks in data.items():
        for t, r in tasks.items():
            lines.append(f"| {n} | {t} | {r['correct']}/{r['n']} ({r['accuracy']:.2%}) "
                         f"| {r['retained']}/{r['teacher']} ({r['retention']:.2%}) "
                         f"| {len(r['gain'])} / {len(r['loss'])} | {r['limit']} / {r['missing']} |")


def report():
    data = read(RESULT)
    stages = {k: read(WORK/(k+".json")) for k in ("first", "second", "third", "selection")}
    winner = stages["selection"]["winner"]
    names = list(stages["selection"]["results"])
    final = list(dict.fromkeys(["FP16", "KD1", winner]))
    quick = {n: compare(n, "KD1", quick_ids()) for n in ["FP16", "B", "C", "KD1"]+names}
    full = {n: compare(n, "KD1", full_ids()) for n in final}
    rest = {n: compare(n, "KD1", full_ids(), True) for n in final}
    wiki = {n: read(folder(n)/"validation.json") for n in final}
    result = decision(full, winner)
    data.update(status="complete", stage=3, through_step=256, stages=stages, quick=quick,
                full=full, remaining=rest, validation=wiki, decision=result,
                commands=["bash run_ayot.sh g4_qat_cache.py", "bash run_ayot.sh g4_qat.py",
                          "cp -n output/g4_kd_low_lr/plan.json output/g4_qat_ayot/",
                          "bash run_ayot.sh g4_kd_eval.py B_QAT quick", "python3 -u g4_qat_run.py"],
                hashes={p.name: sha(p) for p in [*Path(".").glob("g4_qat*.py"), Path("g4_fresh.py"),
                        Path("g4_kd_eval.py"), Path("g4_low_report.py"), WORK/"plan.json"]},
                fresh=read(WORK/"fresh_inputs.json"), runs={})
    intro = REPORT.read_text().split("## 判定結果")[0].replace("（途中経過）", "")
    intro = intro.replace("①のBからの学習に着手。採用判断は未実施。", "①〜③を完了。")
    intro = intro.replace("・簡易評価待ち", "").replace("課題別の維持率は未評価。", "")
    intro = intro.replace("、課題別の判定は未実施。", "。")
    lines = [intro.rstrip(), "", "## 判定結果", "", result, "",
             "各課題の維持数差が−1問以上で、少なくとも1課題が＋2問以上なら候補とした。"]
    for k, label in zip(stages, ("① 三値コード", "② 校正", "③ 学習量", "全件評価の選定")):
        stage = stages[k]
        lines.extend(["", f"**{label}**　基準 {stage['base']}、選択 {stage['winner']}。"])
        for n, tasks in stage["results"].items():
            delta = "、".join(f"{t} {len(r['gain'])-len(r['loss']):+d}" for t, r in tasks.items())
            lines.append(f"- {n} の維持数差は {delta}。")
    lines.extend(["", "### ① 三値コードの変化", "",
                  "開始時・直前との比較は全6,945,767,424個が分母。復帰率は前更新で変化した位置を分母とする。",
                  "", "| 更新 | 開始時から | 直前から | 前々回の値に復帰 |", "|---:|---:|---:|---:|"])
    for r in data["steps"]:
        if "rates" in r:
            a, b, c = r["rates"]
            lines.append(f"| {r['step']} | {r['from_start']:,} ({a:.6%}) | {r['last']:,} ({b:.6%}) "
                         f"| {r['reverted']:,}/{r['previous']:,} ({c:.2%}) |")
    lines.extend(["", "今回のQATは128更新、符号勾配の更新幅0.0001に限った結果である。"
                  "ほかの更新則や長期学習の効果は検証していない。", "",
                  "B_QATはBの三値コードとスケールを更新。C_fixedはCのスケールのみ更新。"
                  "B_fixedは再開用に現行KD1を再現したモデル。repeatはD₀を反復し、freshはD₁を使用。"
                  "延長条件は通算256更新、524,288入力トークンで終了。"])
    table(lines, "簡易評価（回復・喪失は現行KD1比）", quick)
    table(lines, "蒸留前のC比", {next(iter(stages["second"]["results"])): stages["second"]["vs_C"]})
    table(lines, "開発用全件（現行KD1比）", full)
    table(lines, "簡易評価に使わなかった開発問題（現行KD1比）", rest)
    lines.extend(["", "### WikiText-2 validation 全文", ""])
    for n, r in wiki.items():
        lines.append(f"- {n}　KL {r['kl']:.6f}、Top-1一致率 {r['top1']:.2%}、PPL {r['ppl']:.4f}")
    lines.extend(["", "### 学習記録", "",
                  "各方式の更新処理時間は検証・保存を除く。反復と増量は129更新目以降のみを集計。"])
    for n in dict.fromkeys(names+["B_fixed"]):
        root = folder(n)
        if not (root/"model.json").exists():
            continue
        run = data["runs"][n] = {p.stem: read(p) for p in root.glob("*.json")
                                  if p.stem in ("initial", "model", "steps", "probes", "quick", "full")}
        kl = "、".join(f"{r['step']}回 {r['mean']:.6f}" for r in run["probes"])
        seconds = sum(r["seconds"] for r in run["steps"])
        peak = max(r["peak_bytes"] for r in run["steps"])/2**30
        lines.append(f"- {n}　{seconds:.1f}秒、{peak:.2f} GiB。固定4窓KLは{kl}。")
        for stage in ("quick", "full"):
            if stage in run:
                e = run[stage]
                lines.append(f"  {stage} 評価は{e['seconds']:.1f}秒、{e['peak_bytes']/2**30:.2f} GiB。")
        if n == "B_fixed":
            lines.append(f"  既存KD1と異なるFP16スケールは{run['model']['different_scales']:,}個。")
    lines.extend(["", "両分岐の再開直後の4窓KLは再現モデルの128更新時と一致した。"
                  "再現時の数値差が生じた原因は特定できていない。", "", "D₁はD₀と同じ版・回答書式の未使用標本。正規化一致・単語3連続の重なりで類似を除外した。"
                  "意味の近い言い換えが残る可能性がある。各分岐は128更新時点の状態から独立に再開した。",
                  "", "継続実行は `python3 -u g4_qat_run.py` を使用。"
                  "回復・喪失ID、測定値、ハッシュは[測定記録]("+str(RESULT)+")を参照。"])
    write(RESULT, data)
    REPORT.write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    report()
