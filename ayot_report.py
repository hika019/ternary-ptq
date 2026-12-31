"""Render the Japanese report from the unrounded measurements."""
from pathlib import Path

from ayot_summary import NAMES, RESULT, read

LABELS = {
    "gsm8k_rescored": "GSM8K 改行対応",
    "choice": "MMLU 四択限定",
    "humaneval": "HumanEval pass@1",
    "gsm8k_formatted": "GSM8K 表記ゆれ対応",
    "gsm8k": "GSM8K 初回条件",
    "mmlu": "MMLU 初回条件",
}


def pct(x):
    return "算出不可" if x is None else f"{100*x:.2f}%"


def write():
    d = read(RESULT)
    tasks = d["tasks"]
    comps = d["comparisons"]
    complete = d["status"] == "complete"
    lines = ["# Qwen3-8Bの三値量子化と校正データの比較", ""]
    add = lines.append
    if complete:
        add("""2026年12月16日 ｜ 開発用評価報告書 ｜ [未丸めの集計値と再現設定](results/ternary_layers/8B-g4-ayot.json)

## 結論

**コード生成を重視するなら、元モデルの解答で校正したC（AYOT）が第一候補になる。** HumanEvalでは混合校正のBが52問、Cが64問に合格した。Cは元モデルが解けた70問のうち59問を維持した。数学と知識では三値モデルのうちBの正解数が最も多かったが、Cとの差は今回の開発用問題だけで優劣を決めるには小さい。

## 比較した条件

Qwen3-8Bの重みを−1、0、+1の三値に変換し、4個の重みで1個のスケールを共有した（G4）。活性値はトークンごとにINT8に量子化した。三値モデルはすべて同じ変換方法を使い、校正に使う文章を変えた。追加学習は行っていない。

| 条件 | 校正データ | 比較の目的 |
|---|---|---|
| FP16 | なし | 元モデルの基準値 |
| A 現行G4 | WikiText-2の一般文 | 三値化による低下を測る |
| B 混合校正 | 一般文・日英対話・数学・コードを各25% | 校正データを混ぜた効果を測る |
| C AYOT | Bと同じ問題で、数学とコードの模範解答をFP16の生成文に置換 | 元モデルの解答を使う効果を測る |

A・B・Cともに128窓×2,048トークン。BとCは数学335問、コード169問の問題と順序を揃えた。

## 主要結果

太字は三値モデル間の最高成績。括弧内は正解数または合格数。PPLは低いほど良い。

| 評価 | FP16 | A 現行G4 | B 混合校正 | C AYOT |
|---|---:|---:|---:|---:|""")
        primary = ("gsm8k_formatted", "choice", "humaneval")
        for task in primary:
            rows = tasks[task]
            best = max(rows[n]["correct"] for n in NAMES[1:])
            cells = []
            for n in NAMES:
                r = rows[n]
                value = f"{pct(r['accuracy'])}（{r['correct']}）"
                cells.append(f"**{value}**" if n != "FP16" and r["correct"] == best else value)
            add(f"| {LABELS[task]}・{rows['FP16']['n']}問 | " + " | ".join(cells) + " |")
        ppl = [d["artifacts"][n]["validation"]["ppl"] for n in NAMES]
        add("| WikiText-2 PPL | " + " | ".join(
            f"**{v:.3f}**" if i and v == min(ppl[1:]) else f"{v:.3f}"
            for i, v in enumerate(ppl)) + " |")
        add("""
**採点上の注意**　GSM8Kは数値の表記ゆれを許容し、MMLUは回答をA〜Dに限定した。どちらも開発用の出力を確認してから追加した補助評価である。初回条件の成績は後半に併記した。最終用の問題は採点していない。

### 元モデルの正解をどれだけ維持できたか

FP16が正解した問題に限り、同じ問題に正解できた割合を示す。新たに正解した問題は分子に含めない。

| 評価 | FP16の正解数 | A 現行G4 | B 混合校正 | C AYOT |
|---|---:|---:|---:|---:|""")
        for task in primary:
            cells = []
            for n in NAMES[1:]:
                c = comps[task]["FP16->" + n]
                cells.append(f"{pct(c['retention'])}（{c['both']}問）")
            add(f"| {LABELS[task]} | {tasks[task]['FP16']['correct']}問 | " + " | ".join(cells) + " |")
        add("""
### 条件ごとの正解数の増減

正解数の純増減を示す。例えばHumanEvalのBからCへの変化では、Bで解けなかった15問に合格し、Bで合格した3問を失った。

| 変更 | 数学 | 知識 | コード |
|---|---:|---:|---:|""")
        for key in ("FP16->A", "A->B", "B->C", "A->C"):
            values = [comps[t][key] for t in primary]
            add("| " + key.replace("->", " → ") + " | " + " | ".join(
                f"{len(v['gained'])-len(v['lost']):+d}問" for v in values) + " |")
        add("""
BとCはいずれもHumanEvalでAが合格した12問をすべて維持した。一方、WikiText-2のPPLはAが最も低く、実タスクの改善と傾向が異なる。一般文の次トークン予測を優先する用途ではAを維持する。

BからCに変えると、数学では38問改善・41問悪化、知識では29問改善・42問悪化した。両側の正確なMcNemar検定は数学 p=0.822、知識 p=0.154、コード p=0.00754だった。多重比較補正をしていない探索的な参考値である。数学とコードの校正回答を同時に置き換えたため、どちらがコード生成の改善に寄与したかは切り分けられない。

### 評価上の留意点

出力形式が成績に大きく影響した。GSM8KのBとCの差は改行対応だけだと80問、太字・単位などを許容すると3問。Cでは後者で正解が77問増えた。数値の不一致は両者とも101問で、抽出失敗はBが2問、Cが5問だった。Aの改行対応で残った抽出失敗178問のうち71問は上限到達。表記ゆれ対応でも76問は抽出できなかった。補助集計は開発用の出力を見て追加したため、未使用の問題での確認が必要になる。初回条件の結果も下表に残した。

HumanEvalでFP16の1問（HumanEval/39）は時間またはメモリ制限に達した。AとBの構文エラーはそれぞれ24問と1問、Cは0問。BとCは全82問でコードを抽出できた。各条件の失敗理由と生成上限との関係はJSONのfailuresとfailure_at_limitに記録した。

### 同じ問題での具体例

| 問題 | 正解・判定 | FP16 | A | B | C |
|---|---|---|---|---|---|
| gsm8k/test/1077 | 145 | 145 | 55 | 145 | 145 |
| gsm8k/test/1087 | 12 | 12 | 12 | 12 | 48 |
| gsm8k/test/1241 | 8 | 8 | 8 | 6 | 8 |
| mmlu/dev/4（抽象代数） | A | A | D | D | A |
| mmlu/dev/8（解剖学） | C | D | C | C | D |
| HumanEval/84 | テスト | 合格 | 期待値と不一致 | 期待値と不一致 | 合格 |
| HumanEval/46 | テスト | 合格 | 抽出失敗 | 合格 | 期待値と不一致 |

この判断は開発用の今回の標本とseed 0に限る。追加学習・校正量の増加・最終用問題の評価は対象外。予定した開発用タスクとWikiText-2 validationの未測定項目はない。
""")
    else:
        add("中間報告。未完了の条件は集計から除外し、採用判断は保留している。")
    add("""
## 詳細集計と採点方法

評価対象は開発用問題のみ。GSM8Kはmain testの行番号を含むID、HumanEvalはtask_idのSHA-256昇順の前半を使った独自分割。MMLUは公式dev全57分野。問題ごとの生成は1件で、抽出失敗も分母に含めた。開発用の出力を確認した後に補助条件を追加したため、初回条件も併記する。

| タスク | 条件 | 正解/総数 | 正答率 | FP16差 pt | 性能維持率 | 正解維持率 | 生成トークン計 | 上限率 | 回答到達率 | 抽出率 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|""")
    for task, label in LABELS.items():
        for name, row in tasks.get(task, {}).items():
            c = comps.get(task, {}).get("FP16->" + name)
            diffs = f"{c['delta_pp']:+.2f}|{pct(c['performance'])}|{pct(c['retention'])}" if c else "—|—|—"
            stop = f"{pct(row['limit_rate'])}|{pct(row['reached'])}" if "reached" in row else "対象外|対象外"
            add(f"|{label}|{name}|{row['correct']}/{row['n']}|{pct(row['accuracy'])}|{diffs}|{row['tokens']}|{stop}|{pct(row['extracted'])}|")
    add("""
性能維持率は正答率の比、正解維持率はFP16の正解のうち同じ問題に正解した割合。回答到達は思考部分を除く空でない出力がEOSで終了した割合で、回答形式の適合は抽出率で別に示す。四択限定は常に1トークン。GSM8Kの3種類の集計には同じ生成文を使っており、処理時間は重複して加算しない。

初回のGSM8Kは末尾1行の `#### 数値` を照合した。改行対応では区切りと数値の間の改行、重複した区切り、Answerラベルを許容した。表記ゆれ対応はさらに未抽出でEOS終了した末尾の回答欄で太字、単位、百分率記号、同じ回答の反復を許容した。複数の値が矛盾する場合や複合単位は推測しない。いずれも途中の計算から正解を探さない。MMLU初回は16トークン以内でA〜Dの1文字と任意の末尾ピリオドのみ受理した。FP16の283問が抽出失敗のため、同じプロンプトで先頭の出力をA〜Dに制限した補助結果も示す。各条件は同じ規則で比較する。

## 同一問題の正誤の変化

前者だけの正解が失った問題、後者だけの正解が回復した問題。例は開発用ID順の先頭。正誤が変化した全IDはJSONのcomparisonsに収録。

| タスク | 変化 | 差 pt | 両方正解 | 前者のみ | 後者のみ | 両方不正解 | 失った例 | 回復例 |
|---|---|---:|---:|---:|---:|---:|---|---|""")
    for task, label in LABELS.items():
        for key, c in comps.get(task, {}).items():
            loss = next(iter(c["lost"]), "—")
            gain = next(iter(c["gained"]), "—")
            add(f"|{label}|{key}|{c['delta_pp']:+.2f}|{c['both']}|{len(c['lost'])}|{len(c['gained'])}|{c['neither']}|{loss}|{gain}|")
    add("""
## WikiText-2 raw validation 全文

| 条件 | PPL | 全語彙KL（FP16から） | Top-1一致率 | 評価秒 |
|---|---:|---:|---:|---:|""")
    for name, info in d["artifacts"].items():
        row = info.get("validation", d["prior_validation"].get(name))
        if row:
            add(f"|{name}|{row['ppl']:.6f}|{row['kl']:.6f}|{pct(row['top1'])}|{round(row['seconds']) if 'seconds' in row else '前回値'}|")
    add("""
## 校正と監査

Qwen/Qwen3-8B の `b968826d9c46dd6066d109eabc6255188de91218` を使用。Aは従来のWikiText-2 raw train標本と既存の `output/step_2_6/p1_local_g4_b4096/D`。生成前に同じ入力でキャッシュなし・ありの先頭予測ID 32313の一致を確認した。全252行列で入力20トークンと続く1トークンずつ2回について、回転とA8のフックが1個で、変換後の値が各1回の計算と一致した。検査は17.18秒。

B・Cは一般文（WikiText-2 train）、対話（kunishou/databricks-dolly-15k-jaとdatabricks/databricks-dolly-15k各半分）、数学（GSM8K main train）、コード（nvidia/OpenCodeInstruct train先頭シャード）の順。各65,536トークンを連結して32窓に分割し、合計128×2,048トークン、パディングなし。seed 0で候補を並べ、英日対話は対応する原文と訳文の重複を避けるため行番号の偶奇で分けた。学習文と評価用の全区分をNFKC・小文字・数字の置換で正規化し、完全一致または単語3-gramが短い側の60%以上かつ3個以上共通なら除外した。意味の言い換えや翻訳の重複までは保証しない。

数学・コードではBの模範解答を変更せず、トークン数の部分和が予算と一致する組を選んだ。両条件の問題ID、順序、プロンプトは同一。Cは正解を入力せずFP16で生成し、説明の末尾だけを調整して説明を16トークン以上残し、最終数値とコードを保護する。正誤は選別に使わない。一般文・対話は共通の末尾を予算に合わせた。

| 条件 | 分野 | 件数 | 切り詰め件数 | 削除トークン |
|---|---|---:|---:|---:|""")
    for name, info in d["artifacts"].items():
        for domain, r in info.get("calibration", {}).get("stats", {}).items():
            add(f"|{name}|{domain}|{r['records']}|{r['cuts']}|{r['removed']}|")
    add("""
コード候補は先頭シャードの先頭10,000行から、データセットの平均テストスコアが1、問題が1,400文字以下、模範解答が500〜1,800文字の単一Pythonコードブロックのものを抽出した。最初に3文の説明を求めた試行はトークン不足のため除外し、約120語の説明を求めて再生成した。試行は `output/ayot/pilot/` に分離しており、集計のpilotに設定と時間を記録した。校正用FP16生成はThinking無効、greedy、バッチ32、数学384・コード640トークン上限。上限到達、最終回答やコードブロックが不完全、説明16トークン未満の候補は採用しなかった。部分和の探索は候補順、次に長さの差を優先し、採用後は元の順序に戻した。

各変換は元のFP16から開始。G4の正の有限FP16スケール、幅4096の符号付きHadamard回転（seedは入力幅）、回転後トークン単位AbsMax INT8復元を使用。ブロック内補償係数1、減衰1%、初期スケールの重み付けなし、スケール再推定1回と全列1巡。追加学習なし。読み戻しで全36層252行列の三値コード・スケール数と値・回転情報と、対象外147テンソルを検査し、A・B・Cともに合格した。FP16とAのvalidation PPLは前回値と一致した。

## 時間と保存先

| 条件 | 変換秒 | MMLU秒 | 四択秒 | GSM8K秒 | HumanEval生成秒 | テスト秒 |
|---|---:|---:|---:|---:|---:|---:|""")
    for name in NAMES:
        times = [d["artifacts"][name].get("conversion", {}).get("seconds")]
        times.extend(tasks.get(t, {}).get(name, {}).get("seconds")
                     for t in ("mmlu", "choice", "gsm8k", "humaneval"))
        times.append(tasks.get("humaneval", {}).get(name, {}).get("test_seconds"))
        add("|" + name + "|" + "|".join("—" if t is None else str(round(t, 1)) for t in times) + "|")
    add(f"\n校正用FP16生成は累計{d['teacher_seconds']:.1f}秒。除外したコード試行の生成は別途{d['pilot']['seconds']:.1f}秒。FP16とAの一部はGPUを共有した。")
    add("""
生成はThinking無効、左パディング、greedy、バッチ16、EOS 151645/151643、上限はMMLU 16、GSM8K 768、HumanEval 1024。HumanEvalは単一コードブロックを抽出し、各候補をネットワークなし・ホストマウントなし・読み取り専用Dockerで1回実行した。上限は6秒・512MiB・1 CPU。採点結果はhuman_scores.jsonを参照。生成ログのHumanEvalの0は未採点時の表示。

[未丸め集計と再現設定](results/ternary_layers/8B-g4-ayot.json) に分野別正答率、データ・コードのSHA-256、処理時間、失敗理由別件数を保存。ローカルの `output/ayot/` 下の `protocol.json` と `choice_protocol.json` にIDとプロンプト、`raw/` と `train/` に取得データ、`teacher/` にFP16生成と元の模範解答、`{FP16,A,B,C}/` に問題別生成・再採点・検査結果、`{B,C}/` に分野別ID・トークン列・校正標本と `D/rotated.safetensors` を保存。Aの標本は `output/calibration/train.safetensors`。最終用問題は計画どおり未採点。

```bash
python3 ayot_fetch.py
python3 ayot_download.py
bash run_ayot.sh ayot_check.py
bash run_ayot.sh ayot_eval.py FP16 A
bash run_ayot.sh ayot_choice.py FP16 A
bash run_ayot.sh ayot_score.py
python3 ayot_human.py FP16 A
bash run_ayot.sh -m unittest -v
bash run_ayot.sh ayot_prepare.py
bash run_ayot.sh ayot_convert.py
bash run_ayot.sh ayot_choice.py B C
bash run_ayot.sh ayot_eval.py B C
python3 ayot_human.py B C
```

保存済みの問題別結果から集計と報告書だけを再生成する場合は、`python3 ayot_summary.py`、`python3 ayot_report.py` の順に実行する。
""")
    Path("G4_AYOT_REPORT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    write()
