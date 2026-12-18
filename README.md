# Qwen3-0.6B の三値化

`ternary_quantization_minimal.md` に従い、AbsMean と厳密最適化を順番に実行する。
変換には PyTorch、safetensors、自動ダウンロードには huggingface_hub が必要。
推論には GPU 対応の PyTorch と vLLM が必要。

## DGX Spark での実行

GPU を使用できる vLLM 環境で、プロジェクト直下から実行する。

```bash
bash run.sh
```

初回は Qwen/Qwen3-0.6B を Hugging Face から取得する。
取得済みなら、元の model.safetensors と設定・トークナイザー一式があるディレクトリを指定できる。

```bash
bash run.sh --source /path/to/Qwen3-0.6B
```

変換と推論で環境が異なる場合は PYTHON と VLLM_PYTHON にそれぞれ Python の絶対パスを設定する。
出力先は output/absmean と output/exact。既存の出力は上書きしない。
全工程を再実行する場合は `OUTPUT_DIR=output2 bash run.sh` のように保存先を変更する。

各方式で全対象のコードと復元値を保存後に照合し、別プロセスの vLLM で FP16 生成を行う。
成功時には各出力先の smoke.json に版、コマンド、固定入力、生成トークンを記録する。
失敗した段階で停止する。推論だけを再試行する場合と、次の方式を個別に実行する場合の例を示す。

```bash
python3 smoke.py output/absmean
python3 quantize.py exact output/exact
python3 smoke.py output/exact
```

## CPU テスト

`python3 -m unittest -v` で合成重みによる境界値、厳密解、パッキング、破損検出、保存と読み戻しを検証する。
実モデルでの生成確認には上記の GPU 実行が必要。

## DGX Spark の NVIDIA コンテナで実行する場合

プロジェクト直下から次を実行する。モデルのキャッシュは .hf-cache/ に保存する。
既に output/ に検証結果がある場合は、docker run に `-e OUTPUT_DIR=output2` を追加する。

```bash
docker run --rm --gpus all --shm-size=4g \
  --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/work/.hf-cache \
  -v "$PWD:/work" -w /work --entrypoint bash \
  nvcr.io/nvidia/vllm:26.11-py3 run.sh
```

## 実機検証記録（2026-12-13）

NVIDIA GB10 1台、上記 26.11-py3 コンテナ、vLLM 0.33.0+121396e7.dev、FP16 で実行した。
Qwen/Qwen3-0.6B のリビジョンは `c1899de289a04d12100db370d81485cdf75e47ca`。
両方式とも全196行列のコードと復元値が保存前後で一致した。残り115テンソル、量子化設定以外の設定、トークナイザーも元データと一致した。

固定入力は `The capital of Japan is`。各コマンドは run.sh が別プロセスで実行した。

| コマンド | 生成トークンID | vLLM の出力文字列 |
|---|---|---|
| `/usr/bin/python3 smoke.py output/absmean` | 250, 250, 250, 250, 250, 250, 249, 249 | 空文字列 |
| `/usr/bin/python3 smoke.py output/exact` | 220, 25, 12, 11, 323, 279, 374, 320 | ` :-, and the is (` |

どちらも8トークンを生成したが、この入力に対して意味のある回答は得られなかった。

## WikiText-2 の品質比較

測定条件と結果は [ternary_ptq_comparison.md](ternary_ptq_comparison.md) を参照。
元モデルのリビジョンとテストデータを固定し、同じプロジェクト直下で実行する。
準備には Python、PyArrow、Hugging Face CLI を使用する。取得済みのファイルを指定してもよい。

```bash
export HF_HOME="$PWD/.hf-cache"
hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca
test_file=$(hf download Salesforce/wikitext --repo-type dataset \
  --revision b08601e04326c79dfdd32d625aee71d232d685c3 \
  wikitext-2-raw-v1/test-00000-of-00001.parquet)
python3 prepare_wikitext.py "$test_file"

run_comparison() {
  docker run --rm --gpus all --shm-size=4g --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e HF_HOME=/work/.hf-cache -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=4 \
    -v "$PWD:/work" -w /work --entrypoint python3 nvcr.io/nvidia/vllm:26.11-py3 "$@"
}
model=/work/.hf-cache/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca
for method in int4 absmean exact; do
  if [ -f "output/$method/model.safetensors" ]; then continue; fi
  run_comparison quantize.py "$method" "output/$method" --source "$model" || exit 1
done
run_comparison evaluate.py "$model"
run_comparison layer_probe.py "$model"
```

既存の出力ディレクトリは再利用するため、元のリビジョンが異なる場合は別の作業ディレクトリで実行する。
通常の INT4 は最大絶対値の 1/7 をスケールとし、最近傍丸め（中間値は偶数側）で −7〜7 を使う。
全方式で保存済みの GPTQ 形式からコードとスケールを読み戻す。
重み誤差は保存スケールとコードの積を FP32 で求めて元の重みと比較する。
推論ではその積を FP16 にして元モデルの対応する Linear に設定し、全モデルを Transformers の SDPA で実行する。
全語彙で log_softmax と確率計算に FP32 を使い、トークンごとの結果を FP64 で累積する。

`output/comparison.json` は全文の集計結果、`output/layers.json` は補足調査の結果。
補足調査では全窓を8等分して各区間の中央付近の窓を選び、1ブロックだけを量子化した場合の PPL を測る。
配列の添字は0始まりのブロック番号。全文の PPL とは分けて、同じ8窓の baseline と比較する。

## 全層三値化の層別分析と規模別比較

[実験方針](ternary_ptq_layer_analysis.md) と [測定結果](LAYER_REPORT.md) を参照。
Qwen3-0.6B、1.7B、4B を順に評価する。以下はプロジェクト直下で、専用の空の `.hf-cache` と `output` を使って再現する手順。
ホストには Python 3、PyArrow、Hugging Face CLI、Docker、NVIDIA Container Toolkit が必要。
コンテナのタグとデータのリビジョンを固定する。各サイズのスナップショットは1つだけにする。
別のリビジョンや実装で作った変換済み重みを混ぜないこと。

```bash
set -eu
export HF_HOME="$PWD/.hf-cache"
hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca
hf download Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c
for split in validation test; do
  file=$(hf download Salesforce/wikitext --repo-type dataset \
    --revision b08601e04326c79dfdd32d625aee71d232d685c3 \
    "wikitext-2-raw-v1/$split-00000-of-00001.parquet")
  if [ "$split" = validation ]; then
    python3 prepare_validation.py "$file"
  else
    python3 prepare_wikitext.py "$file"
  fi
done
run_layer_experiment() {
  docker run --rm --gpus all --shm-size=4g --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e HF_HOME=/work/.hf-cache -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=4 \
    -v "$PWD:/work" -w /work --entrypoint python3 nvcr.io/nvidia/vllm:26.11-py3 -u "$@"
}
run_layer_experiment -m unittest -q
run_layer_experiment prepare_models.py 0.6B 1.7B 4B
run_layer_experiment layer_analysis.py
for size in 0.6B 1.7B 4B; do
  run_layer_experiment select_ternary.py "$size"
  run_layer_experiment verify_selection.py "$size"
  run_layer_experiment final_eval.py "$size"
done
```

`prepare_models.py` は既存の変換先を再利用する。0.6B の結果を `output/` 直下に、
他の規模の結果を `output/1.7B/` と `output/4B/` に保存する。
`selection.json` の `selected` が候補ディレクトリ名。混合方式の `recipe.json` は全対象行列の変換方法を示す。
`audit.json` は保存後のコード検査、`final.json` はテスト全文の結果。
0.6B の `replication.json` は既存の8窓での再測定、`diagnostics.json` は validation での層別診断を記録する。

### 8B・14B の追加検証

8B・14B は出力ヘッドが埋め込みと独立しているため、両方を保持する。0.6B の候補比較まで実行した後、同じシェルで次を実行する。大きなモデルは1つずつ評価する。全規模を保持する場合、ダウンロード済みモデル、変換用の中間ファイル、保存済み候補を合わせて100GBを超えるため、空き容量を事前に確認する。

```bash
hf download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218
hf download Qwen/Qwen3-14B --revision 40c069824f4251a91eefaf281ebe4c544efd3e18
for size in 8B 14B; do
  run_layer_experiment prepare_large.py "$size"
  run_layer_experiment large_eval.py "$size"
done
```

`prepare_large.py` は各層の格納値を `output/<規模>/projections/` にまとめ、各方式のスケールとコードを読み戻して検証する。RMS補正は Exact と同じコードを使う。
`large_eval.py` は validation で選んだモデルを独立した GPTQ 形式で保存し、再度読み込んで全対象コードを検査する。
元モデルを評価した際に、正解を予測する位置の最終隠れ状態を FP16 で保持する。比較モデルごとに変更のない出力ヘッドを適用して元の予測分布を再構成し、全語彙の KL と Top-1 一致率を計算する。
`progress.json` は集計途中の記録。完了時には `final.json` を出力する。

## Qwen3-8Bの三値化とINT8入力

[手順2.6・3の中間報告](STEP_2_6_REPORT.md)に、ブロック内補償を使った巡回数・グループ幅・Hadamard回転幅の比較と再測定方法をまとめた。
[測定JSON](results/ternary_layers/8B-step-2-6.json)から `python3 step26_report.py` で報告書を再生成できる。

## 蒸留済みG4モデルの保存とW1.58A8推論

`ternary_inference.py` の `export` は元モデルと変換済みGPTQから独立したモデル一式を作る。
`load` はそのディレクトリだけを使う。以下は既存のKD1成果物を使う実行例。
`export` には未作成の出力先を指定する。既に書き出したモデルは `load` から実行できる。

```bash
bash run_ayot.sh -m unittest -v test_ternary_inference
bash run_ayot.sh ternary_run.py export 4B output/ternary4
bash run_ayot.sh ternary_run.py load 4B output/ternary4
bash run_ayot.sh ternary_run.py check 4B output/ternary4
bash run_ayot.sh ternary_run.py bench 4B output/ternary4
```

`check` は既存の評価環境、元モデル、KD1差分と `output/validation.txt` を使う。
先頭16トークンで各層のA8と出力を検査し、先頭128トークンの旧logitsを
`output/ternary4.pt` に保存する。`bench` はこの記録を使い、測定結果を
`output/ternary4.json` に書き出す。別構造の確認には `Llama` と
`output/ternary_llama` を指定する。

PyTorch、Transformers、safetensorsがあればPythonから読み込める。
GPUの圧縮演算にはTritonも必要。

```python
import torch
from transformers import AutoTokenizer
from ternary_inference import load

folder = "output/ternary4"
tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
model = load(folder, backend="cuda", device="cuda")
ids = tokenizer("The capital of Japan is", return_tensors="pt").input_ids.cuda()
with torch.inference_mode():
    result = model.generate(ids, max_new_tokens=16, do_sample=False)
print(tokenizer.decode(result[0]))
```

| backend | 処理 |
|---|---|
| `reference`（既定） | 重みを参照型に復元し、回転とA8化の後に通常のLinearを実行 |
| `integer` | 小規模な照合用。各層を一時展開し、PyTorchで区間順に整数内積を計算 |
| `ordered` | GPU上で2bit重みを読み、スケール区間順にFP32加算 |
| `cuda` | G4・トークン単位A8ではDP4Aと並列加算を使用。他の形状は区間順のカーネルを使用 |

検証済みのモデル構造はQwen3とLlama。ロード時に構成から再作成するバッファは
RoPEに対応する。回転には保存した符号と正規化Hadamard行列を使用する。
本実装ではスケールを再量子化しない。G4・FP16スケールの場合、
対象行列の重みあたりの容量は行末の端数を除き保存時5.6bit、圧縮推論時6bit。

[GB10での測定記録](results/ternary_layers/4B-KD1-inference.json)では、
Qwen3-4B KD1のバッチ1、WikiText-2 validation先頭128トークンで、
参照経路からG4専用CUDA経路に切り替えると、常駐メモリは8.05 GBから3.55 GB、
Decode中央値は65.03 msから34.47 ms、Prefill中央値は78.62 msから188.07 msに変化した。
PPLは15.0545から15.0985に上がった。貪欲生成した8トークンは一致した。
短い入力での動作検証に限られるため、既定は参照経路とする。

[三値推論の検証報告と丸め位置による出力差の例](TERNARY_INFERENCE_REPORT.md)
