"""Paired accuracy on frozen development and held-out IDs."""
import json
from pathlib import Path

from ayot_summary import read, sha
from g4_score import parse

LOW = Path("output/g4_kd_low_lr")
PRIOR = Path("output/ayot")


def compare(fp, kd):
    if fp.keys() != kd.keys() or not fp:
        raise ValueError("unpaired IDs")
    a = {k for k in fp if fp[k]}
    b = {k for k in kd if kd[k]}
    return dict(n=len(fp), fp16=len(a), kd1=len(b), both=len(a & b),
                fp16_accuracy=len(a)/len(fp), kd1_accuracy=len(b)/len(fp),
                delta_pp=100*(len(b)-len(a))/len(fp),
                retention=len(a & b)/len(a) if a else None,
                lost=len(a-b), gained=len(b-a))


def results(folder, task, ids):
    paths = [folder/"choice.json"] if task == "mmlu" else sorted(folder.glob(task+"-*.json"))
    rows = [r for p in paths for r in read(p)["records"] if r["id"] in ids]
    if [r["id"] for r in rows] != ids:
        raise ValueError(folder)
    if task == "humaneval":
        scores = read(folder/"human_scores.json")["scores"]
        return {k: scores[k]["correct"] for k in ids}
    if task == "gsm8k":
        eos = (128001, 128008, 128009) if "Llama" in folder.parts else (151645, 151643)
        return {r["id"]: parse(r, eos)[0] == r["gold"] for r in rows}
    return {r["id"]: r["correct"] for r in rows}


def render(data):
    sizes = ("14B", "4B", "Llama", "8B")
    complete = len(data["final"]) == 4
    lines = ["# ④・⑤ 低学習率KD1 " + ("測定報告" if complete else "中間報告"), "",
             "差はKD1正答率からFP16正答率を引いた値。維持率は両方正解した数をFP16正解数で割る。"
             "未到達・抽出失敗も分母に含む。暫定目標は90%、理想は95%。", ""]
    for stage, title in (("development", "④ 開発用評価"), ("final", "⑤ 最終評価")):
        lines.extend(["## "+title, ""])
        if stage == "final":
            lines.extend(["温存分はGSM8K 660問、MMLU 14,042問、HumanEval 82問。開発用IDと重複なし。", ""])
        lines.extend(["|モデル|課題|FP16|KD1|差（ポイント）|維持率|失った正解|新規正解|",
                      "|---|---|---:|---:|---:|---:|---:|---:|"])
        missing = []
        for size in sizes:
            if stage == "final":
                summary = data["final"].get(size, {})
            elif size == "8B":
                summary = data["development_8B"]
            else:
                summary = data[size].get("development", {})
            if not summary:
                missing.append(size)
            for task, r in summary.items():
                rate = r["retention"]
                label = "定義不可" if rate is None else f"{rate:.2%}"
                lines.append(f"|{size}|{task}|{r['fp16']}/{r['n']} ({r['fp16_accuracy']:.2%})|"
                             f"{r['kd1']}/{r['n']} ({r['kd1_accuracy']:.2%})|{r['delta_pp']:+.2f}|"
                             f"{r['both']}/{r['fp16']} ({label})|{r['lost']}|{r['gained']}|")
        if missing:
            lines.append("\n未集計モデルは " + "、".join(missing) + "。④の採点・条件固定後に⑤を順次実施する。")
        lines.append("")
    if complete:
        rates = [r["retention"] for summary in data["final"].values()
                 for r in summary.values() if r["retention"] is not None]
        lines.append(f"最終評価12組のうち90%以上は{sum(r>=.9 for r in rates)}組、95%以上は{sum(r>=.95 for r in rates)}組。")
    lines.extend(["モデルごとに回転幅とFP16で正解した問題が異なる。差を規模や系列だけに帰属できない。", "",
                  "## 実行記録", "",
                  "14B・4B・8BはQwen3。LlamaはLlama-3.1-8B-Instruct。Qwen3の共通トークナイザーを照合し、"
                  "既存Bの128窓を再利用した。Llamaでは重複・類似除外後に同じ選定規則で再構成する。"
                  "一般文、日英対話、数学、コード各32窓。数学とコードには模範解答を使用。", "",
                  "14Bは教師27.5 GiB、生徒21.4 GiB、対数スケール・勾配・AdamW状態49.2 GiB、"
                  "展開重み最大24.6 GiBで共有メモリ121 GiBを超える。教師の最終隠れ状態を保存し、"
                  "固定LM Headで先頭窓のlogits一致を確認。14Bは逆伝播で層の中間活性を再計算した。"
                  "8Bは採用済みのKD1と開発回答を再利用した。", "",
                  "|モデル|行列数|回転幅|版|", "|---|---:|---:|---|"])
    for size in sizes:
        src = data[size].get("B/source")
        if size == "Llama" and not src:
            lines.append("|Llama|224|2048|"+data["llama"].split(":")[0]+"|")
        elif size == "8B":
            lines.append(f"|8B|252|4096|{data['baseline_revision']}|")
        elif src:
            lines.append(f"|{size}|{src['matrices']}|{src['block']}|{src['revision']}|")
    lines.extend(["", "|モデル|工程|秒|最大GPU割当（GiB）|", "|---|---|---:|---:|"])
    for size in sizes:
        for key, record in data[size].items():
            items = record.items() if key in ("quick", "final_runs") else [("", record)]
            for method, item in items:
                if "peak_bytes" in item:
                    lines.append(f"|{size}|{key} {method}|{item['seconds']:.1f}|{item['peak_bytes']/2**30:.2f}|")
    lines.extend(["", "MMLUはA〜Dの1トークン選択。GSM8Kは768トークンとg4_score.parse、"
                  "HumanEvalは1,024トークンと隔離環境でのpass@1。貪欲生成でQwen3の思考モードは無効。", "",
                  "データ版・コードのハッシュ・測定値は[測定JSON](results/ternary_layers/g4-kd1-04-05.json)に記録。"
                  "問題別出力は output/g4_multi/ 以下のモデル別 quick・final に保存。"
                  "既存8Bの開発回答は output/ayot/FP16 と output/g4_kd_low_lr/KD1。", "",
                  "## 実行コマンド", "", "```bash", *data["commands"], "```", ""])
    Path("G4_KD1_STEPS_04_05_REPORT.md").write_text("\n".join(lines))


def main():
    protocol = read(PRIOR/"protocol.json")
    report = {}
    for task, ids in read(LOW/"plan.json")["ids"].items():
        dev = protocol["dev"][task]
        held = protocol["held_out"][task]
        if ids != dev[:len(ids)] or set(dev) & set(held) or len(set(dev+held)) != len(dev+held):
            raise ValueError(task)
        report[task] = dict(compare(results(PRIOR/"FP16", task, ids),
                                    results(LOW/"KD1", task, ids)), held_out=len(held))
    calibration = read(PRIOR/"B/calibration.json")
    data = dict(calibration={k: calibration[k] for k in ("sources", "hashes", "sample")},
                development_8B=report, protocol=sha(PRIOR/"protocol.json"),
                plan=sha(LOW/"plan.json"), overlay=read(LOW/"KD1/model.json"),
                quick=read(LOW/"KD1/quick.json"), sources=protocol["sources"])
    data.update(base_commit="7890ff54ebf32fac9285719f152ac7602439914f",
                code={p.name: sha(p) for p in map(Path, (
                    "g4_multi.py", "g4_multi_report.py", "training_free.py", "g4_kd.py",
                    "activation.py", "calibrated_gptq.py", "calibration_eval.py",
                    "ternary_geometry.py", "g4_score.py", "ayot_prepare.py", "g4_multi_pipeline.py",
                    "g4_multi_eval.py", "g4_multi_human.py"))},
                baseline_revision=protocol["model"], final={},
                llama="0e9e39f249a16976918f6564b8830bc894c89659: verified four weight shards, 224 projections, widths 4096 and 14336, block 2048")
    data["commands"] = ["bash run_ayot.sh g4_multi.py prepare Llama"] + [
        f"bash run_ayot.sh g4_multi.py {action} {size}" for size in ("14B", "4B", "Llama")
        for action in ("convert", "distill", "quick") if size != "Llama" or action != "quick"
    ] + ["python3 g4_multi_human.py", "python3 -u g4_multi_pipeline.py", "python3 g4_multi_report.py"]
    frozen = Path("output/g4_multi/freeze.json")
    if frozen.exists():
        data["freeze"] = read(frozen)
    for size in ("14B", "4B", "Llama", "8B"):
        root = Path("output/g4_multi")/size
        data[size] = {}
        if size == "8B":
            data[size]["quick"] = {"KD1": data["quick"]}
        if (root/"final/summary.json").exists():
            data["final"][size] = read(root/"final/summary.json")
            data[size]["final_runs"] = {m: read(root/"final"/m/"final.json") for m in ("FP16", "KD1")}
        quick = root/"quick"
        if all((quick/m/"human_scores.json").exists() for m in ("FP16", "KD1")):
            data[size]["development"] = {
                task: compare(*(results(quick/m, task, ids) for m in ("FP16", "KD1")))
                for task, ids in read(LOW/"plan.json")["ids"].items()
            }
            data[size]["quick"] = {m: read(quick/m/"quick.json") for m in ("FP16", "KD1")}
        for key in ("B/source", "B/calibration", "B/conversion", "KD1/model"):
            record = root/(key+".json")
            if record.exists():
                data[size][key] = {k: v for k, v in read(record).items()
                                   if k not in ("diagnostics", "shapes")}
    path = Path("results/ternary_layers/g4-kd1-04-05.json")
    path.write_text(json.dumps(data, indent=2)+"\n")
    render(data)


if __name__ == "__main__":
    main()
