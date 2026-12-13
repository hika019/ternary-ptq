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
