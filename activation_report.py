"""Render only completed full-test measurements, including signed differences."""
import json
from pathlib import Path

PATH = Path("results/ternary_layers/8B-activation-test.json")
LABEL = {"original": "元モデル", "C": "C", "D": "D", "bonsai": "OpenBonsai"}
ACT = {"fp16": "FP16", "token": "Per-Token", "group128": "Group128"}


def render(report):
    rows = report["metrics"]
    lines = [
        "# Qwen3-8B 三値重みとINT8活性値",
        "",
        f"全18条件のうち{len(rows)}条件で全文の採点を完了。"
        "数値は [未丸めの記録](results/ternary_layers/8B-activation-test.json) から算出。",
        "",
        "WikiText-2 raw test の299,077予測を窓長2,048、移動幅1,024の292窓で各1回採点。"
        "倍率は元モデルFP16比。KLは元モデルFP16から各条件への全語彙の平均値。Top-1は同じ基準との一致率。",
        "ΔPPLは重み固定では同じ重みのFP16との差、再校正では同じINT8方式の重み固定との差。負なら改善。",
        "",
        "|重み|方式|入力|PPL|倍率|KL|Top-1|ΔPPL|",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for key, row in rows.items():
        stage, name, mode = key.split("/")
        label = "固定" if stage == "fixed" else "再校正"
        ref = "fp16" if stage == "fixed" else mode
        delta = row["ppl"] - rows[f"fixed/{name}/{ref}"]["ppl"]
        diff = "—" if mode == "fp16" else f"{delta:+.6f}"
        lines.append(f"|{label}|{LABEL[name]}|{ACT[mode]}|{row['ppl']:.6f}|{row['ratio']:.6f}|"
                     f"{row['kl']:.6f}|{row['top1']:.4%}|{diff}|")
    if len(rows) < 18:
        missing = [f"{stage}/{n}/{a}" for stage in ("fixed", "aware") for n in LABEL for a in ACT
                   if (stage == "fixed" or (n != "original" and a != "fp16"))
                   and f"{stage}/{n}/{a}" not in rows]
        lines += ["", "順次実行のため未採点または採点中の条件", "", "、".join(missing)]
    lines += ["", "## 三値方式の比較", ""]
    baseline = rows["fixed/original/fp16"]["ppl"]
    for mode in ("token", "group128"):
        for stage, title in (("fixed", "固定"), ("aware", "再校正")):
            keys = {n: f"{stage}/{n}/{mode}" for n in ("C", "D", "bonsai")}
            if not all(k in rows for k in keys.values()):
                continue
            p = {n: rows[k]["ppl"] for n, k in keys.items()}
            best = min(p, key=p.get)
            before = rows["fixed/C/fp16"]["ppl"] - rows["fixed/D/fp16"]["ppl"]
            gap = p["C"] - p["D"]
            verdict = "逆転あり" if gap * before < 0 else "逆転なし"
            lines.append(f"- {ACT[mode]}・{title}のC−Dは{gap:+.6f}（FP16から{verdict}）。"
                         f"最良は{LABEL[best]}でPPL {p[best]:.6f}、元モデルFP16との差は{p[best]-baseline:+.6f}。")
    if len(rows) == 18:
        best = min((k for k in rows if "/original/" not in k and not k.endswith("/fp16")),
                   key=lambda k: rows[k]["ppl"])
        lines += ["", f"三値＋INT8全体の最良は {best} で元モデルFP16の{rows[best]['ratio']:.6f}倍。"]
    lines += ["", "## FP16経路の照合", "",
              f"小規模FP32で重み逆回転と入力回転の最大絶対差は {report['fp32_max_abs']:.9g}。",
              "前回の実測値を引いた差を示す。Top-1の単位はパーセントポイント。", "",
              "|方式|ΔPPL|ΔKL|ΔTop-1|", "|---|---:|---:|---:|"]
    for name, d in report["fp16_delta"].items():
        lines.append(f"|{LABEL[name]}|{d['ppl']:+.8f}|{d['kl']:+.8f}|{100*d['top1']:+.6f}|")
    lines += ["", "## 設定と再現", "",
              f"- Qwen/Qwen3-8B `{report['revision']}`、OpenBonsai `{report['openbonsai']}`。",
              f"- {report['gpu']}、Python {report['python']}、PyTorch {report['torch']}、"
              f"CUDA {report['cuda']}、Transformers {report['transformers']}、SDPA。",
              "- 36層のQ/K/V、O、gate/up、downの入力のみを処理。DとOpenBonsaiは幅4,096の符号付きHadamardを"
              "Linearと同じ型で適用。符号の乱数種は入力幅。動的対称AbsMaxをFP32で計算し、"
              "−127〜127に丸めて復元後にLinearの型へ戻す。評価はFP16。",
              "- 再校正は各条件で元モデルから開始。WikiText-2 raw train 128窓×2,048、バッチ4、"
              "上記の順に処理。復元入力の二次モーメントをFP32で集計し、再回転なし。自然列順、減衰1%。"
              "C/DはFP16・幅32のExact、OpenBonsaiはBF16・幅128の既存しきい値探索を使用。"
              "外部ソースの変更や蒸留は行わない。",
              f"- 校正サンプルSHA-256 `{report['sample_sha256']}`。test SHA-256 `{report['sha256']}`。",
              f"- 採点済み三値条件{len(report['audit'])}件で各252行列のコード範囲と正の有限FP16スケール、"
              "対象外147テンソルの一致を読み戻し時に検査。再校正したCは容量節約のため一時領域で採点後に解放。",
              "", "前回の校正済み重み、固定リビジョンのソースとデータを用意し、リポジトリ直下で実行する。"
              "既存の記録がある場合は元モデルを再照合し、採点済み条件をスキップする。", "",
              "```bash",
              "docker run --rm --gpus all --shm-size=12g --user $(id -u):$(id -g) -e HOME=/tmp -e HF_HOME=/work/.hf-cache -v \"$PWD:/work\" -w /work --entrypoint bash nvcr.io/nvidia/vllm:26.11-py3 run_activation.sh",
              "```", ""]
    return "\n".join(lines)


def update():
    text = render(json.loads(PATH.read_text()))
    tmp = Path("ACTIVATION_REPORT.tmp")
    tmp.write_text(text)
    tmp.replace("ACTIVATION_REPORT.md")


if __name__ == "__main__":
    update()
