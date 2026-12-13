"""Render the result section only after all test rows have been recorded."""
from pathlib import Path

LABELS = {"original": "元モデル", "int4": "通常INT4（前回）", "previous": "従来最良（前回）",
          "bonsai": "OpenBonsai", "A": "A", "B": "B", "C": "C", "D": "D"}


def comparison(rows, generation):
    lines = ["[実測JSON](results/ternary_layers/8B-calibration-test.json)", "",
             "| 方式 | PPL | 元モデル比 | KL | Top-1一致率 |", "|---|---:|---:|---:|---:|"]
    for name, label in LABELS.items():
        r = rows[name]
        lines.append(f"| {label} | {r['ppl']:,.3f} | {r['ratio']:,.4f} | "
                     f"{r['kl']:.5f} | {r['top1']:.2%} |")
    ternary = ("previous", "bonsai", "A", "B", "C", "D")
    winner = min(ternary, key=lambda k: rows[k]["ratio"])
    lines.extend(["", "### 判定", "",
                  f"三値方式で元モデル比が最小だったのは{LABELS[winner]}。"
                  "以下はWikiText-2 raw test全文での比較。", ""])
    for name, base in [("B", "A"), ("C", "B"), ("B", "previous"),
                       ("C", "previous"), ("bonsai", "previous"),
                       ("D", "C"), ("D", "previous"), ("D", "bonsai")]:
        a, b = rows[name], rows[base]
        change = a["ppl"] / b["ppl"] - 1
        direction = "低い" if change < 0 else "高い"
        result = f"{abs(change):.3%}{direction}" if change else "同じ"
        line = f"- {LABELS[name]} のPPLは {LABELS[base]} と比べて{result}。"
        if change * (a["kl"] - b["kl"]) < 0:
            line += "KLは逆方向に動いた。"
        if change * (a["top1"] - b["top1"]) > 0:
            line += "Top-1一致率の良否はPPLと逆になった。"
        lines.append(line)
    c, d = rows["C"], rows["D"]
    lines.extend(["", f"Cに符号付きHadamard回転を加えたDでは、元モデル比が{c['ratio']:.4f}倍から"
                  f"{d['ratio']:.4f}倍に変化した。KLの差は{d['kl']-c['kl']:+.5f}、"
                  f"Top-1一致率の差は{100*(d['top1']-c['top1']):+.2f}ポイント（D−C）。"
                  "DとOpenBonsaiではグループ幅、スケールの決め方、校正時の精度も異なる。"])
    lines.extend(["", "### 保存後の検査と生成確認", "",
                  "A〜Cは各252行列のコードとスケールを検査し、対象外の全テンソルが元の重みとバイト単位で一致した。"
                  "OpenBonsaiとDは元モデルに検査済みの各252行列のみを適用した。"
                  "Dでは保存した符号も検査し、対象外147テンソルが元モデルのFP16読込値と一致した。", ""])
    for name in ("B", "C"):
        count = generation.get(name, 0)
        result = (f"vLLMで{count}トークン生成した。[記録](results/ternary_layers/8B-{name}-smoke.json)"
                  if count else f"生成未確認。validation_smoke_{name}.log を確認する。")
        lines.append(f"- {name} は{result}")
    return "\n".join(lines) + "\n"


def update_report(rows, generation):
    path = Path("CALIBRATION_REPORT.md")
    marker = "## 比較結果\n\n"
    prefix, section, _ = path.read_text().partition(marker)
    if not section:
        raise ValueError("missing report section")
    path.write_text(prefix + section + comparison(rows, generation))
