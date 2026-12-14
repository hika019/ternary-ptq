"""First report is written only once steps 0 through 2 have finished."""
import json
from pathlib import Path


def write_report(data):
    meta = data["validation_meta"]
    rows = data["validation"]
    decision = data["decision"]
    names = {"original": "元モデルFP16", "current": "現行D", "old": "旧D",
             "fp16_control": "入力回転・FP16校正", "compensate": "前段補償",
             "scale": "スケール再推定", "joint": "スケール＋コード探索",
             "compensate_scale": "前段補償＋スケール再推定",
             "compensate_joint": "前段補償＋スケール＋コード探索"}
    lines = [
        "# Qwen3-8B W1.58A8 追加学習なしの改善実験（手順0〜2）", "",
        f"次段階の採用構成は **{names[decision['selected']]}**。{decision['reason']}。",
        "候補比較にはWikiText-2 raw validationのみを使用。新候補の最終testは後続の構成確定後に行う。",
        "", "## 手順0　事前指定の対照実験", "",
        "WikiText-2 raw testの299,077予測を292窓で各1回採点。旧Dと現行Dは前回の測定を再利用。"
        "元モデルを再測定し前回との一致を検査。三値条件の推論はすべて入力回転後にPer-Token INT8を適用。", "",
        "|条件|PPL|元モデル比|KL|Top-1|", "|---|---:|---:|---:|---:|"]
    for key, row in data["control"].items():
        lines.append(f"|{names[key]}|{row['ppl']:.6f}|{row['ratio']:.6f}|{row['kl']:.6f}|{row['top1']:.4%}|")
    lines += ["", f"旧DからのPPL低下量は経路変更で {data['path_gain']:+.6f}、"
              f"INT8校正で {data['calibration_gain']:+.6f}。負値は悪化を表す。",
              f"追加対照の変換は{data['conversion_seconds']/60:.1f}分、元モデルを含む評価は{data['evaluation_seconds']/60:.1f}分。",
              "", "## 手順1〜2　validation全文", "",
              f"{meta['windows']}窓、{meta['targets']:,}予測。倍率は同じ分割の元モデル比。"
              "ΔPPLは標準標本の現行Dとの差。時間は変換と評価の合計で、既存の重みでは評価のみ。", "",
              "|条件|標本seed|PPL|倍率|ΔPPL|KL|Top-1|分|", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for key, r in rows.items():
        delta = f"{r['delta_ppl']:+.6f}" if "delta_ppl" in r else "—"
        elapsed = r.get("conversion_seconds", 0)+r["evaluation_seconds"]
        lines.append(f"|{names[key.removesuffix('_seed1')]}|{r.get('seed','—')}|{r['ppl']:.6f}|"
                     f"{r['ratio']:.6f}|{delta}|{r['kl']:.6f}|{r['top1']:.4%}|{elapsed/60:.1f}|")
    lines += ["", "単独の再最適化2案のうちPPL比の小さい方を前段補償と併用。"
              "首位との差が窓別の平均負対数尤度差の標準誤差の2倍以内なら、別標本でも順位を確認する。"
              "窓間で文脈が重なるため、これは再確認の目安である。", ""]
    for key, pair in decision["paired"].items():
        lines.append(f"- {names[decision['primary']]} が {names[key]} を上回った窓は "
                     f"{pair['wins']}/{meta['windows']}。損失差 {pair['loss_difference']:+.6f}、"
                     f"窓別差の標準誤差 {pair['paired_se']:.6f}。")
    for key in decision["candidates"]:
        row = rows[key]
        if row["mse_change"]:
            base = "compensate" if key.startswith("compensate_") else "current"
            changed = sum(v < 0 for v in row["mse_change"].values())
            lines.append(f"- {names[key]} は局所出力MSEが{changed}/252行列で減少。"
                         f"{names[base]}からのモデル全体のPPL変化は {row['ppl']-rows[base]['ppl']:+.6f}。")
    lines += ["", "## 方法と再現", "",
              "[GPTAQ](https://proceedings.mlr.press/v267/li25dn.html)の元モデル出力を目標にする考え方と"
              "[Qronos](https://arxiv.org/abs/2505.11695)の前段誤差補償を参考にした。"
              "今回は元モデルのFP16出力と回転・INT8復元入力による予測の差を使い、"
              "FP32で交差項を集計。対角平均の1%で正則化した最小二乗補正を三値GPTQの前に1回適用した。",
              "", "[JointQ](https://arxiv.org/abs/2611.20384)のコード候補ごとのスケール再推定と"
              "[SchurQuant](https://arxiv.org/abs/2608.15567)のグループ単位の離散最適化を参考にした。"
              "ここでは他グループを固定した逐次最小二乗を1巡し、探索条件では各列の三値候補をさらに1巡。"
              "FP16保存後の出力誤差が減少する変更のみ採用。各論文の解法全体の再実装ではない。",
              "", f"- Qwen/Qwen3-8B `{data['model']}`、基点 `{data['base']}`、OpenBonsai `{data['openbonsai']}`。",
              f"- {meta['gpu']}、PyTorch {meta['torch']}、CUDA {meta['cuda']}。窓長2,048、移動幅1,024。",
              "- WikiText-2 raw train 128窓×2,048、seed 0。符号seedは入力幅、回転幅4,096、重み幅32。"
              "Q/K/V、O、gate/up、downの順で更新。誤差補正は変換時のみ。",
              "- 各三値条件で保存後に252行列の三値制約・有限正FP16スケールと対象外147テンソルを検査。"
              "手順1〜2の新規候補は `output/training_free/` 以下に条件別で保存。",
              "- [全測定値と検査記録](results/ternary_layers/8B-training-free.json)にハッシュと窓別損失を収録。",
              "", "前回の成果物を用意し、リポジトリ直下で実行する。", "",
              "```bash",
              'docker run --rm --gpus all --shm-size=12g --user $(id -u):$(id -g) -e HOME=/tmp -e HF_HOME=/work/.hf-cache -v "$PWD:/work" -w /work --entrypoint bash nvcr.io/nvidia/vllm:26.11-py3 run_training_free.sh',
              "```", ""]
    Path("TRAINING_FREE_REPORT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    write_report(json.loads(Path("results/ternary_layers/8B-training-free.json").read_text()))
