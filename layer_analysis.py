"""Qwen3-0.6B diagnostics. Test windows are used only for the replication."""
import hashlib
import json
from pathlib import Path

import torch

from evaluate import ROOT, load_variant, windows

TEST_WINDOWS = [18, 54, 91, 127, 164, 200, 237, 273]


def source_for(size):
    paths = list(Path(".hf-cache/hub").glob(f"models--Qwen--Qwen3-{size}/snapshots/*"))
    if len(paths) != 1:
        raise ValueError(f"expected one revision for {size}: {paths}")
    return paths[0]


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def original(source):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(
        source, dtype=torch.float16, attn_implementation="sdpa", local_files_only=True
    ).eval().cuda()


def token_ids(source, split):
    from transformers import AutoTokenizer
    raw = (ROOT / f"{split}.txt").read_bytes()
    tok = AutoTokenizer.from_pretrained(source, local_files_only=True)
    ids = tok.encode(raw.decode(), add_special_tokens=False, verbose=False)
    return ids, hashlib.sha256(raw).hexdigest()


def sample(source, split):
    ids, digest = token_ids(source, split)
    spans = list(windows(len(ids)))
    indices = TEST_WINDOWS if split == "wikitext" else [(2*i+1)*len(spans)//16 for i in range(8)]
    selected = [spans[i] for i in indices]
    x = torch.tensor([ids[a:b-1] for a, _, b in selected], device="cuda")
    y = torch.tensor([ids[k:b] for _, k, b in selected], device="cuda")
    return x, y, dict(split=split, sha256=digest, indices=indices, targets=y.numel())


def loss(model, x, y):
    h = model.model(input_ids=x, use_cache=False).last_hidden_state
    nll = torch.zeros((), device=x.device, dtype=torch.float64)
    for hidden, labels in zip(h, y):
        logits = model.lm_head(hidden[-len(labels):])
        lp = torch.log_softmax(logits, dim=-1, dtype=torch.float32)
        nll -= lp.gather(1, labels[:, None]).sum(dtype=torch.float64)
    return nll.item() / y.numel()


def replicate(base, exact, source):
    x, y, out = sample(source, "wikitext")
    out["original"] = loss(base, x, y)
    out["all"] = loss(exact, x, y)
    singles = []
    for i, layer in enumerate(exact.model.layers):
        saved = base.model.layers[i]
        try:
            base.model.layers[i] = layer
            singles.append(loss(base, x, y))
        finally:
            base.model.layers[i] = saved
    out["single"] = singles
    out["sum_delta"] = sum(v - out["original"] for v in singles)
    out["all_delta"] = out["all"] - out["original"]
    out["excess"] = out["all_delta"] - out["sum_delta"]
    print("replication", out, flush=True)
    return out


def residual_stats(ref, alt):
    # Mean of token-wise metrics on the same target-predicting positions.
    a, b = ref.float(), alt.float()
    norm = a.norm(dim=-1).clamp_min(1e-12)
    return dict(cos=torch.nn.functional.cosine_similarity(a, b, dim=-1).mean().item(),
                rms_ratio=(b.norm(dim=-1)/norm).mean().item(),
                relative_l2=((b-a).norm(dim=-1)/norm).mean().item())


def residuals(base, exact, x, y):
    # Capture inputs and the post-FFN residual (before final model normalization).
    def capture(model):
        calls = []
        def hook(module, args, kwargs, output):
            calls.append((args, kwargs, output))
        handles = [m.register_forward_hook(hook, with_kwargs=True) for m in model.model.layers]
        try:
            model.model(input_ids=x, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        return calls

    def compare(a, b):
        return residual_stats(a[:, -y.size(1):], b[:, -y.size(1):])

    result = []
    orig, quant = capture(base), capture(exact)
    for i, ((a, kw, oo), (b, opts, qq)) in enumerate(zip(orig, quant, strict=True)):
        oq = exact.model.layers[i](*a, **kw)
        qo = base.model.layers[i](*b, **opts)
        result.append(dict(layer=i, total=compare(oo, qq), propagated=compare(oo, qo),
                           local_clean=compare(oo, oq), local_shifted=compare(qo, qq)))
    return result


def sweep(base, exact, x, y, reverse):
    order = list(range(len(base.model.layers)))
    if reverse:
        order.reverse()
    prev = loss(base, x, y)
    rows = []
    saved = list(base.model.layers)
    try:
        for i in order:
            base.model.layers[i] = exact.model.layers[i]
            value = loss(base, x, y)
            rows.append(dict(layer=i, loss=value, delta=value-prev))
            print("reverse" if reverse else "forward", i, value, value-prev, flush=True)
            prev = value
    finally:
        for i, layer in enumerate(saved):
            base.model.layers[i] = layer
    return rows


@torch.inference_mode()
def main():
    source = source_for("0.6B")
    base = original(source)
    exact, _ = load_variant(base, source, "exact")
    path = ROOT / "replication.json"
    if not path.exists():
        save(path, replicate(base, exact, source))
    x, y, results = sample(source, "validation")
    results["revision"] = source.name
    results["original"] = loss(base, x, y)
    results["residuals"] = residuals(base, exact, x, y)
    def swap_attention():
        for left, right in zip(base.model.layers, exact.model.layers, strict=True):
            left.self_attn, right.self_attn = right.self_attn, left.self_attn

    swap_attention()
    try:
        results["self_attn"] = loss(base, x, y)
        results["mlp"] = loss(exact, x, y)
    finally:
        swap_attention()
    save(ROOT / "diagnostics.json", results)
    for direction in ("forward", "reverse"):
        results[direction] = sweep(base, exact, x, y, direction == "reverse")
        save(ROOT / "diagnostics.json", results)


if __name__ == "__main__":
    main()
