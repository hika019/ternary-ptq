"""Separate report so step 0-2 results stay immutable."""
import json
from pathlib import Path


def render(data):
    config = data["config"]
    rows = data["rows"]
    times = {}
    lines = ["# 手順2.5　固定情報量での三値重み再最適化", ""]
    if "selected" in data:
        winner = data["selected"]
        row = rows[winner]
        lines += [f"手順3の採用条件は **{winner}**。validation PPL {row['ppl']:.6f}、"
                  f"手順2の1巡構成との差は {row['delta_ppl']:+.6f}。", ""]
    else:
        lines += ["採用構成は未確定。表にはvalidation全文の採点を終えた条件のみを掲載。", ""]
    lines += [f"WikiText-2 raw validationの{config['windows']}窓で{config['targets']:,}予測を各1回採点。"
              "倍率と全語彙KL、Top-1一致率の基準は元モデルFP16。ΔPPLは手順2の1巡構成との差。",
              "", "α=0では前段補正を計算してから係数0を掛け、再探索を行わない。"
              "pはスケールのみの再推定1回に続くコード探索の巡回数。weightedは初期スケールを入力二乗平均で重み付けし、"
              "localはブロック入口の隠れ状態を共有してブロック内だけを補償する。", "",
              "|条件|PPL|倍率|ΔPPL|KL|Top-1|変換分|評価分|",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in rows.items():
        if name.endswith("_seed1"):
            continue
        times[name] = r.get("conversion", {}).get("seconds", 0)/60
        diff = "—" if name == "original" else f"{r['delta_ppl']:+.6f}"
        lines.append(f"|{name}|{r['ppl']:.6f}|{r['ratio']:.6f}|{diff}|{r['kl']:.6f}|"
                     f"{r['top1']:.4%}|{times[name]:.1f}|{r['evaluation_seconds']/60:.1f}|")
    lines += ["", "## 照合と採否", ""]
    for name, desc in [("alpha0", "現行D"), ("p1", "手順2の1巡構成")]:
        if rows.get(name, {}).get("reproduced"):
            lines.append(f"- {name} は{desc}と全252行列のコード・FP16スケール、PPL、窓別損失が一致。")
    labels = dict(passes="巡回数", initial_scale="初期スケール", local="ブロック内補償", final="1巡との最終比較")
    for stage, info in data["decisions"].items():
        lines.append(f"- {labels[stage]}は {info['selected']} を採用。{info['reason']}。")
    lines += ["", "校正用の文章はseed 0で固定し、validation全文のPPL比で選定する。"
              "窓別損失差は参考値とし、僅差でも別標本での再測定は行わない。testは使用しない。"]
    if any(key.endswith("_seed1") for key in rows):
        lines += ["", "方針変更前に測定したseed 1の結果はJSONに参考記録として残し、選定から除外した。"]
    if data.get("interruptions"):
        lines += ["", "## 手順2.5.3　初期スケールの重み付け条件での停止と対応", "",
                  "2026年12月14日21時17分55秒（日本時間）、入力の二乗平均を初期スケールに反映した"
                  "8巡・seed 0（p8_weighted）の変換が、全36層のうち6層を完了した後、7層目で停止した。"
                  "例外は `ValueError: output error increased during sweep`。この試行は採点に至らず、"
                  "候補のPPL比較には含めていない。", "",
                  "各巡の前後で、FP16保存値を使った出力MSEの変化を出力行ごとに検査している。"
                  "初回の検査は非有限値の発生と、増加量が1e-5を超えた場合に同じ例外を返したため、"
                  "初回ログから両者を区別できない。行列名・巡回番号・増加量も初回は未記録。"
                  "手順3で発生したコレスキー分解の失敗とは異なる。", "",
                  "再実行では非有限値を別の例外で停止させる。有限の増加が従来の閾値を超えた場合は、"
                  "その更新で誤差が増えた全出力行について三値コードとFP16スケールを更新前に戻し、"
                  "同じ閾値で再検査する。先に完了した巡回数比較の結果は保持した。"]
        for key, row in rows.items():
            events = row.get("conversion", {}).get("diagnostics", {}).get("rejected_updates", [])
            if events:
                first = events[0]
                lines += ["", f"- {key} の再実行で更新を取り消した回数は{len(events)}回。"
                          f"最初の検出は `{first['update']}`。最大MSE増加量は {first['max_delta']:.9g}、"
                          f"取り消した出力行は{first['rows']}行。全件を結果JSONに記録した。"]
    for name, r in rows.items():
        probes = r.get("conversion", {}).get("diagnostics", {}).get("probes", {})
        if probes:
            lines += ["", f"## ブロック内の出力MSE（{name}）", "",
                      "同じ回転・INT8復元入力と元ブロックのFP16出力を使い、重みだけを交換して比較。"
                      "未使用の4窓はtrainから両校正標本と重ならないように抽出。層番号は0始まり。", "",
                      "|行列|標本|補償前|補償直後|三値化後|", "|---|---|---:|---:|---:|"]
            for key, pair in probes.items():
                for sample, mse in pair.items():
                    lines.append(f"|{key}|{sample}|{mse['before']:.8g}|{mse['corrected']:.8g}|{mse['ternary']:.8g}|")
    lines += ["", "## 再現", "",
              f"- Qwen/Qwen3-8B `{config['model']}`、基点 `{data['base_commit']}`。",
              f"- {config['gpu']}、PyTorch {config['torch']}、CUDA {config['cuda']}。",
              "- 符号付きHadamard幅4,096、符号seedは入力幅、グループ幅32、FP16スケール、減衰1%。"
              "回転後にPer-Token AbsMax INT8。校正はtrain 128窓×2,048、バッチ4、標準seed 0。",
              "- 保存後に三値コード、有限正FP16スケール、対象外147テンソルを確認。"
              "[設定・窓別損失・検査記録](results/ternary_layers/8B-step-2-5.json)を参照。",
              "", "手順2の測定結果と照合用チェックポイントを用意し、リポジトリ直下で実行する。"
              "完了済み条件は再利用する。", "", "```bash",
              'docker run --rm --gpus all --shm-size=12g --user $(id -u):$(id -g) -e HOME=/tmp -e HF_HOME=/work/.hf-cache -v "$PWD:/work" -w /work --entrypoint bash nvcr.io/nvidia/vllm:26.11-py3 run_step25.sh',
              "```", ""]
    return "\n".join(lines)


def write_report(data):
    target = Path("STEP_2_5_REPORT.md")
    tmp = target.with_suffix(".tmp")
    tmp.write_text(render(data))
    tmp.replace(target)


if __name__ == "__main__":
    write_report(json.loads(Path("results/ternary_layers/8B-step-2-5.json").read_text()))
