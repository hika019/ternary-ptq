# Qwen3-8B 三値GPTQ 初回検証と追加検証D

## 条件

- Qwen/Qwen3-8B の `b968826d9c46dd6066d109eabc6255188de91218` を使用。36層の Q/K/V/O と gate/up/down の計252行列を対象にする。Embedding、LM Head、Norm は保持する。
- WikiText-2 raw の train を空行区切りで連結し、特殊トークンなしで符号化。2,518,423トークンを先頭から2,048ずつ区切り、末尾の端数を除き、Python の `random.Random(0).sample` で128窓を非復元抽出した。順序とハッシュは [入力記録](results/ternary_layers/8B-calibration.json)、ID列は `output/calibration/train.safetensors` に保存した。
- A は従来の Exact。B/C/D は自然な列順で、入力の二次モーメントに対角平均の1%を加えて減衰させる。補償済みの32列ごとに Exact の最小二乗スケールを求め、FP16に丸めて列ごとの判定と誤差補償に使う。活性値はFP16、二次モーメントと補償はFP32、バッチは4窓。GPTQ v1の7・8・9に格納する。
- B は元の層の出力を次の層に渡す。C は Q/K/V → O → gate/up → down の各段階で更新済みの層を再実行する。設定は事前固定し、今回は候補選択やvalidationでの調整を行わない。
- OpenBonsai は `13dd7f32850921960de89a2268c9ac37717b81b3` の `quantize_model` を直接使用。BF16、SDPA、バッチ4、減衰0.01、符号のシードは入力幅、Hadamardブロック4096、グループ128。自己生成、refine、distill、両端の量子化を省く。保存した層ごとのコードとFP16スケール、符号から回転を含む重みを復元する。回転とグループ幅が異なるため、Cとの差を回転単独の効果とは解釈できない。
- 評価はFP16、WikiText-2 raw testの292窓、窓長2,048、移動幅1,024。先頭以外の299,077トークンを各1回採点する。通常INT4と従来最良（OのみAbsMean、残りExact）は[前回実測](results/ternary_layers/8B-final.json)を再利用する。KLは元モデルから各方式への向き。生成可否は予測品質と分ける。
- D はCの各段階で符号付きHadamard回転を加える。OpenBonsaiと同じ入力幅をシードとする符号、ブロック幅4,096を事前に固定。回転行列を R、入力の二次モーメントを H とし、W R と Rᵀ H R をFP32で求めてCと同じ三値GPTQを適用する。復元時はコードとスケールの積に右から Rᵀ を掛け、FP16に変換する。これは入力を回転する計算と数学的に等価で、復元した行列は評価時のメモリ上のみで使う。
- Dの保存先は `output/calibration/D/rotated.safetensors`。252行列のGPTQ v1形式のデータと入力幅ごとの符号を保存し、対象外の重みは元モデルから読む。回転に対応する必要があるため、通常のvLLM用チェックポイントと分けた。実タスク評価は計画書で次の検証とされている。

## 再現手順

READMEの手順で同一リビジョンの8Bと `output/wikitext.txt` を準備し、新規の出力先でリポジトリ直下から実行する。既存の層ファイルや変換済みディレクトリは再利用される。

```bash
mkdir -p output/calibration
git clone https://github.com/esokullu/openbonsai.git output/calibration/openbonsai
git -C output/calibration/openbonsai checkout 13dd7f32850921960de89a2268c9ac37717b81b3
curl -fLsS https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1/train-00000-of-00001.parquet -o output/calibration/train.parquet
docker run --rm --gpus all --shm-size=4g --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e HF_HOME=/work/.hf-cache -v "$PWD:/work" -w /work \
  --entrypoint bash nvcr.io/nvidia/vllm:26.11-py3 -c \
  'python3 -m pip install --target output/calibration/deps pyarrow==26.0.1 && bash run_calibration.sh'
```

初回の実測JSONとA〜Cがある場合、同じコンテナ環境で次の2コマンドによりDのみを追加できる。元モデルの全文評価を再実行し、初回の結果との一致を確認してからDを採点する。

```bash
export PYTHONPATH="$PWD/output/calibration/openbonsai" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=6
python3 -u calibrated_gptq.py D
python3 -u calibration_eval.py --add-d
```

## 比較結果

[実測JSON](results/ternary_layers/8B-calibration-test.json)

| 方式 | PPL | 元モデル比 | KL | Top-1一致率 |
|---|---:|---:|---:|---:|
| 元モデル | 8.678 | 1.0000 | 0.00000 | 100.00% |
| 通常INT4（前回） | 8.883 | 1.0237 | 0.07786 | 88.49% |
| 従来最良（前回） | 8,286.974 | 954.9934 | 7.22126 | 10.60% |
| OpenBonsai | 15.752 | 1.8153 | 0.85880 | 65.34% |
| A | 28,538.136 | 3,288.7434 | 8.47936 | 3.66% |
| B | 84.807 | 9.7731 | 2.54792 | 43.40% |
| C | 22.657 | 2.6110 | 1.23482 | 58.47% |
| D | 14.940 | 1.7217 | 0.79235 | 66.58% |

### 判定

三値方式で元モデル比が最小だったのはD。以下はWikiText-2 raw test全文での比較。

- B のPPLは A と比べて99.703%低い。
- C のPPLは B と比べて73.283%低い。
- B のPPLは 従来最良（前回） と比べて98.977%低い。
- C のPPLは 従来最良（前回） と比べて99.727%低い。
- OpenBonsai のPPLは 従来最良（前回） と比べて99.810%低い。
- D のPPLは C と比べて34.062%低い。
- D のPPLは 従来最良（前回） と比べて99.820%低い。
- D のPPLは OpenBonsai と比べて5.158%低い。

Cに符号付きHadamard回転を加えたDでは、元モデル比が2.6110倍から1.7217倍に変化した。KLの差は-0.44247、Top-1一致率の差は+8.12ポイント（D−C）。DとOpenBonsaiではグループ幅、スケールの決め方、校正時の精度も異なる。

### 保存後の検査と生成確認

A〜Cは各252行列のコードとスケールを検査し、対象外の全テンソルが元の重みとバイト単位で一致した。OpenBonsaiとDは元モデルに検査済みの各252行列のみを適用した。Dでは保存した符号も検査し、対象外147テンソルが元モデルのFP16読込値と一致した。

- B はvLLMで8トークン生成した。[記録](results/ternary_layers/8B-B-smoke.json)
- C はvLLMで8トークン生成した。[記録](results/ternary_layers/8B-C-smoke.json)
