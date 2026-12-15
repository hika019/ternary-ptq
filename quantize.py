"""Qwen3 の Linear 重みを量子化して GPTQ v1 に格納する。"""
import argparse
from contextlib import ExitStack, contextmanager
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file

MODEL = "Qwen/Qwen3-0.6B"
PROJECTIONS = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
    "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
)
FILES = ("generation_config.json", "merges.txt", "tokenizer.json",
         "tokenizer_config.json", "vocab.json")
SHIFTS = torch.arange(8, dtype=torch.int32) * 4


@contextmanager
def source_tensors(source):
    """Map each tensor name to its open safetensors shard."""
    index = source / "model.safetensors.index.json"
    with ExitStack() as stack:
        if not index.exists():
            f = stack.enter_context(safe_open(source / "model.safetensors", framework="pt"))
            yield dict.fromkeys(f.keys(), f)
            return
        mapping = json.loads(index.read_text())["weight_map"]
        shards = {path: stack.enter_context(safe_open(source / path, framework="pt"))
                  for path in set(mapping.values())}
        yield {name: shards[path] for name, path in mapping.items()}


def quantize(weight, method):
    rows, width = weight.shape
    if width % 32:
        raise ValueError("K must be divisible by 32")
    w = weight.float().reshape(-1, 32)
    if not torch.isfinite(w).all():
        raise ValueError("non-finite weight")
    a = w.abs()
    rms = method in ("exact_rms", "absmean_rms")
    if rms:
        method = method.removesuffix("_rms")
    if method == "int4":
        s = a.amax(1, keepdim=True) / 7
    elif method == "absmean":
        s = a.mean(1, keepdim=True)
        selected = a > s / 2
    elif method == "exact":
        sorted_a, order = a.sort(dim=1, descending=True, stable=True)
        sums = sorted_a.cumsum(1)
        k = torch.arange(1, 33)
        best = (sums.square() / k).argmax(1, keepdim=True)
        s = sums.gather(1, best) / (best + 1)
        selected = torch.zeros_like(a, dtype=torch.bool)
        selected.scatter_(1, order, k <= best + 1)
    else:
        raise ValueError(method)
    if rms:
        # Preserve group energy, keeping the selected support and signs fixed.
        s = (w.square().sum(1, keepdim=True) / selected.sum(1, keepdim=True).clamp_min(1)).sqrt()
    s[a.amax(1) == 0] = 1
    scales = s.half().reshape(rows, -1).T.contiguous()
    if not (torch.isfinite(scales) & (scales > 0)).all():
        raise ValueError("scale is invalid in FP16")
    codes = (w / s).round().clamp(-7, 7) if method == "int4" else w.sign() * selected
    return codes.to(torch.int8).reshape_as(weight), scales


def pack(codes, scales, group=32):
    rows, width = codes.shape
    if group <= 0 or width % group or width % 8 or scales.shape != (width // group, rows):
        raise ValueError("invalid grouping or scale shape")
    if rows % 8:
        raise ValueError("output dimension must be divisible by 8")
    nibbles = codes.reshape(rows, -1, 8).int() + 8
    packed = (nibbles << SHIFTS).sum(2, dtype=torch.int32)
    return {
        "qweight": packed.T.contiguous(),
        "qzeros": torch.full((width // group, rows // 8), 0x77777777, dtype=torch.int32),
        "g_idx": torch.arange(width, dtype=torch.int32) // group,
        "scales": scales,
    }


def verify(path, expected, limit=1):
    with safe_open(path, framework="pt") as saved:
        for name, (codes, scales) in expected.items():
            qw, qz, idx, s = [saved.get_tensor(f"{name}.{key}")
                              for key in ("qweight", "qzeros", "g_idx", "scales")]
            rows, width = codes.shape
            if (qw.dtype != torch.int32 or qw.shape != (width // 8, rows)
                    or qz.dtype != torch.int32 or qz.shape != (width // 32, rows // 8)
                    or idx.dtype != torch.int32 or not torch.equal(idx, torch.arange(width) // 32)
                    or s.dtype != torch.float16 or not torch.equal(s, scales)):
                raise ValueError(f"{name}: invalid GPTQ tensors")
            zero = ((qz.unsqueeze(-1) >> SHIFTS) & 15).flatten(1) + 1
            values = ((qw.T.unsqueeze(-1) >> SHIFTS) & 15).flatten(1)
            restored = values - zero[idx].T
            if not ((zero == 8).all() and (restored.abs() <= limit).all()
                    and torch.equal(restored, codes)):
                raise ValueError(f"{name}: code mismatch")
            if not torch.equal(restored * s[idx].T, codes * scales.T.repeat_interleave(32, 1)):
                raise ValueError(f"{name}: dequantization mismatch")


def convert(source, output, method):
    config = json.loads((source / "config.json").read_text())
    if (config["model_type"] != "qwen3" or not config["tie_word_embeddings"]
            or "quantization_config" in config):
        raise ValueError(f"expected unquantized Qwen3 with tied embeddings")
    targets = {f"model.layers.{i}.{proj}.weight"
               for i in range(config["num_hidden_layers"]) for proj in PROJECTIONS}
    tensors, expected = {}, {}
    with source_tensors(source) as model:
        missing = targets.difference(model.keys())
        if missing:
            raise ValueError(f"missing weights: {sorted(missing)}")
        for key in model.keys():
            w = model[key].get_tensor(key)
            if key not in targets:
                tensors[key] = w
                continue
            name = key.removesuffix(".weight")
            codes, scales = quantize(w, method)
            expected[name] = codes, scales
            for suffix, value in pack(codes, scales).items():
                tensors[f"{name}.{suffix}"] = value

    config["quantization_config"] = dict(quant_method="gptq", bits=4, group_size=32,
                                          sym=True, desc_act=False, checkpoint_format="gptq")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        for filename in FILES:
            shutil.copyfile(source / filename, stage / filename)
        (stage / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        path = stage / "model.safetensors"
        save_file(tensors, path, metadata={"format": "pt"})
        verify(path, expected, 7 if method == "int4" else 1)
        stage.rename(output)
    print(f"{method}: verified {len(expected)} projections in {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["int4", "absmean", "exact", "exact_rms", "absmean_rms"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory")
    if args.source is None:
        from huggingface_hub import snapshot_download
        args.source = Path(snapshot_download(MODEL, allow_patterns=[
            *FILES, "config.json", "model.safetensors"]))
    convert(args.source, args.output, args.method)
