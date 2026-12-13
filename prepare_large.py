"""Disk-bounded preparation for untied Qwen3-8B and 14B."""
import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from layer_analysis import source_for
from prepare_models import folder
from quantize import PROJECTIONS, pack, quantize, source_tensors, verify

SIZES = ("8B", "14B")


def layer_file(size, i):
    return folder(size) / "projections" / f"{i:02}.safetensors"


def encode(w):
    data, expected = {}, {}
    for method in ("int4", "absmean", "exact"):
        codes, scales = quantize(w, method)
        expected[method] = (codes, scales)
        for k, t in pack(codes, scales).items():
            data[f"{method}.{k}"] = t
    # Exact and Exact RMS use the same codes, so only store a second scale.
    groups = w.float().reshape(-1, 32)
    count = codes.reshape(-1, 32).count_nonzero(dim=1)
    rms = (groups.square().sum(1)/count.clamp_min(1)).sqrt()
    rms[count == 0] = 1
    rms = rms.half().reshape(w.size(0), -1).T.contiguous()
    if not (torch.isfinite(rms) & (rms > 0)).all():
        raise ValueError("invalid RMS scale")
    data["exact_rms.scales"] = rms
    return data, expected


def prepare(size):
    source = source_for(size)
    cfg = json.loads((source / "config.json").read_text())
    depth = cfg["num_hidden_layers"]
    if cfg["model_type"] != "qwen3" or cfg["tie_word_embeddings"]:
        raise ValueError("expected independent LM head")
    layer_file(size, 0).parent.mkdir(parents=True, exist_ok=True)
    with source_tensors(source) as weights:
        if "lm_head.weight" not in weights:
            raise ValueError("missing LM head")
        for i in range(depth):
            path = layer_file(size, i)
            if path.exists():
                with safe_open(path, framework="pt") as f:
                    if f.metadata()["revision"] != source.name:
                        raise ValueError("checkpoint changed")
                continue
            data, ternary, int4 = {}, {}, {}
            for proj in PROJECTIONS:
                name = f"model.layers.{i}.{proj}"
                key = name + ".weight"
                tensors, expected = encode(weights[key].get_tensor(key))
                data.update({f"{name}.{k}": v for k, v in tensors.items()})
                for method, pair in expected.items():
                    group = int4 if method == "int4" else ternary
                    group[f"{name}.{method}"] = pair
            tmp = path.with_suffix(".tmp")
            save_file(data, tmp, metadata={"revision": source.name})
            verify(tmp, ternary)
            verify(tmp, int4, 7)
            with safe_open(tmp, framework="pt") as f:
                for k in data:
                    if k.endswith("exact_rms.scales") and not torch.equal(data[k], f.get_tensor(k)):
                        raise ValueError(k)
            tmp.replace(path)
            print(size, i+1, "/", depth, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("size", choices=SIZES)
    prepare(parser.parse_args().size)
