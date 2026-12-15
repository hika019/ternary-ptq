"""Render the interim report for the completed step 2.6 and 3 validation sweep."""
import json
from pathlib import Path

RESULT = Path("results/ternary_layers/8B-step-2-6.json")


def render(data, old):
    baseline = old["p8_local"]["ppl"]
    rows = data.get("rows", {})
    n = data.get("passes")
    if (n != 1 or data.get("best_g32_plus") != "g32_b2048"
            or data.get("best_g16_below") != "g4_b4096" or len(rows) != 16):
        raise ValueError("Review conclusions before reporting a different or incomplete sweep")
    lines = ["# Qwen3-8B 三値化の巡回数・グループ幅・回転幅の比較（手順2.6・3）", ""]
    p1 = rows["p1_local_g32_b4096"]
    p8 = rows["p8_local_g32_b4096"]
    a, b = (f"p{n}_local_{data[k]}" for k in ("best_g32_plus", "best_g16_below"))
    regular, small = rows[a], rows[b]
    lines.extend([
        f"**次の実験には{n}巡・G{regular['audit']['group']}・B{regular['audit']['block']}を推奨する。** "
        "重みグループ幅Gを32以上に保ち、FP16スケールを重みあたり0.5 bit以下に抑えた候補の中で、"
        f"検証PPLが最小（{regular['ppl']:.4f}）だった。実タスクでの採否は保留する。",
        "",
        "## 主な結果",
        "",
        "Gは1個のスケールを共有する重み数、Bは符号付きHadamard回転のブロック幅。"
        "PPLと全語彙KLは低いほどよく、Top-1はFP16と次トークンの第1候補が一致した割合を示す。",
        "",
        "|1巡の候補|PPL ↓|FP16比|Top-1一致率 ↑|スケール bit/weight|差分 GB|全体概算 GB|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for key in dict.fromkeys([a, "p1_local_g32_b4096", "p1_local_g16_b4096",
                              "p1_local_g8_b4096", b]):
        r = rows[key]
        lines.append(f"|G{r['audit']['group']}・B{r['audit']['block']}|{r['ppl']:.4f}|"
                     f"{r['ratio']:.3f}|{r['top1']:.2%}|{r['scale_bits']:g}|"
                     f"{r['bytes']/1e9:.2f}|{(r['bytes']+2489935872)/1e9:.2f}|")
    lines.extend([
        "",
        "元モデルのBF16重み5ファイルは16,381,516,776バイト。全体概算は差分に対象外147テンソルの"
        "2,489,935,872バイトを加えた値（1 GB＝10⁹バイト）。単体モデルの実測値や推論時のメモリ量とは異なる。"
        "今回の読み込みには元モデルも必要。",
        "",
        f"- G32でB4096からB2048に変えると、差分の保存量は同じでPPLが{p1['ppl']-regular['ppl']:.4f}改善した。",
        f"- G16以下の最良候補はG{small['audit']['group']}・B{small['audit']['block']}。"
        f"G32以上の最良候補よりPPLが{regular['ppl']-small['ppl']:.4f}低く、"
        f"Top-1一致率が{100*(small['top1']-regular['top1']):.2f}ポイント高い。"
        f"差分は{(small['bytes']-regular['bytes'])/1e9:.2f} GB増える。",
        "- G64ではB2048がB4096を上回り、G4ではB4096が優位だった。全組み合わせの最適性は確認していない。",
        "",
        "## 巡回数と再現性",
        "",
        f"G32・B4096でスケールを1回再推定した後、全列を1巡すると8巡よりPPLが"
        f"{p1['ppl']/p8['ppl']-1:.3%}高く、変換時間は{p8['conversion_seconds']/60:.1f}分から"
        f"{p1['conversion_seconds']/60:.1f}分に短縮した。1%以内のため2巡と4巡は省略した。",
        "FP16と8巡のPPL・全256窓の損失は[手順2.5](STEP_2_5_REPORT.md)と一致した。"
        "8巡の保存テンソルも全252行列で一致した。",
    ])
    lines.extend([
        "",
        "WikiText-2 raw validation全文の測定が完了した行だけを掲載する。testは使用しない。",
        f"前回のp8_localのPPLは{baseline}。その1.01倍の{baseline*1.01}以下になる最少の巡回数を"
        "1、2、4の順に探し、該当しなければ8巡を使う。",
        f"探索は{n}巡。" if n else "探索の巡回数は未確定。",
        "",
        "## 全測定値（WikiText-2 raw validation、262,336予測）",
        "",
        "|構成|PPL|FP16比|全語彙KL|Top-1一致率（割合）|スケール bit/weight|保存バイト|変換秒|評価秒|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for key, row in rows.items():
        fields = ("ppl", "ratio", "kl", "top1", "scale_bits", "bytes",
                  "conversion_seconds", "evaluation_seconds")
        lines.append("|" + key + "|" + "|".join(str(row.get(f, "—")) for f in fields) + "|")
    lines.extend([
        "",
        "保存量は4ビットのGPTQ形式で三値コードを格納した差分ファイルの実測値。"
        "共通の元モデルを除き、符号、FP16スケール、固定ゼロ点とグループ番号を含む。",
        "各変換行は読み戻し時に252行列のコード範囲、スケールの形状と正の有限値、対象外147テンソルの一致を検査済み。",
        "",
        "## 選定",
        "",
        "GとBを独立に比較し、B4096以外で最良のBに、G4〜16とG64〜256の各最良Gを組み合わせる。",
    ])
    delta = regular["ppl"] - small["ppl"]
    lines.append(f"validation PPL最小はG32以上で{a}、G16以下で{b}。前者から後者へのPPL改善幅は{delta}。")
    lines.extend([
        "",
        "## 分解失敗",
        "",
        "旧実験のvalidation_geometry.logでは補償なし1巡のG32・B32、model.layers.16.mlp.down_projで"
        "先頭2265次の小行列が正定値でなく停止。旧ログからは失敗した分解の段階を特定できない。"
        "FP64で入力二次モーメントを再集計して分解すると完走した。旧成績は今回の選定に含めない。",
        "今回は減衰1%を維持し、FP32で失敗した場合にFP64分解、必要ならFP64再集計の順で再試行する。",
    ])
    lines.extend([
        "",
        "以下の3条件では減衰後の入力二次モーメントの分解に失敗した。いずれも非有限値はなく、"
        "FP64での分解だけでは回復せず、同じ入力からFP64で再集計して完走した。層番号は0始まり。",
        "",
        "|G|B|行列|分解精度|減衰量|",
        "|---:|---:|---|---|---:|",
    ])
    for key, row in rows.items():
        for event in row.get("diagnostics", {}).get("factor_failures", []):
            lines.append(f"|{event['group']}|{event['block']}|{event['matrix']}|"
                         f"{event['attempt'].upper()}|{event['damping']}|")
    if not data.get("failures"):
        lines.extend(["", "未解決の失敗条件はない。"])
    for key, failure in data.get("failures", {}).items():
        lines.append(f"- {key} 未解決 {failure['error']}")
    cfg = data.get("config", {})
    lines.extend([
        "",
        "## 実タスク",
        "",
        "GSM8K、MMLU、HumanEval、日本語指示追従の開発用評価は未測定。",
        "日本語は[japanese_instructions.py](japanese_instructions.py)の開発用12問と最終用12問を事前固定。"
        "前後の空白だけを除いて正解文字列と完全一致した場合に1点とする。"
        "問題数が少ないため1問で約8.33ポイント変動する。",
        "開発用SHA256は `93bfd50feaaa7ff295fb47479af05c13f0c6b1765e4dab218ad9f32027bbf1c7`、"
        "最終用は `33297908e179634966ee470d77837a76a2c653a2b1003a6fe74e8d169da00e08`。",
        "",
        "## 再測定",
        "",
        f"- Qwen/Qwen3-8B `{cfg.get('model')}`、OpenBonsai `{cfg.get('openbonsai')}`。",
        f"- {cfg.get('gpu')}、PyTorch {cfg.get('torch')}、CUDA {cfg.get('cuda')}。",
        f"- WikiText-2 raw train 校正標本 SHA256 `{cfg.get('train_sample')}`。",
        f"- validation SHA256 `{cfg.get('validation_sha256')}`。",
        "",
        "手順2.5と同じモデル・校正標本・コンテナを使用。seed 0、128窓×2048、符号seedは入力幅、"
        "ブロック内補償係数1、初期スケール重み付けなし、トークン単位AbsMax INT8。",
        f"基点は `{data.get('base', 'b41d60ff851b2e1a50e4181f49a1008d46fac2b5')}`。"
        f"[測定JSON]({RESULT})にコード・データのハッシュ、検査結果、窓別損失を記録する。",
        "",
        "",
        "報告書のみの再生成はリポジトリ直下で `python3 step26_report.py` を実行する。"
        "全条件を再測定する場合は別の作業コピーに手順2.5までの入力とp8_localの照合用チェックポイントを用意し、"
        "既存の8B-step-2-6.jsonをそのコピー内で退避する。既存結果がある場合は完了済みの候補を再利用する。",
        "",
        "```bash",
        'docker run --rm --gpus all --shm-size=12g --user $(id -u):$(id -g) -e HOME=/tmp '
        '-e HF_HOME=/work/.hf-cache -v "$PWD:/work" -w /work --entrypoint bash '
        'nvcr.io/nvidia/vllm:26.11-py3 run_step26.sh',
        "python3 step26_report.py",
        "```",
    ])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    prior = json.loads(RESULT.with_name("8B-step-2-5.json").read_text())
    data = json.loads(RESULT.read_text()) if RESULT.exists() else {}
    Path("STEP_2_6_REPORT.md").write_text(render(data, prior["rows"]))
