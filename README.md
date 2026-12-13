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
