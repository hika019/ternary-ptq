"""Teacher-forced WikiText-2 comparison on one GPU."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open

from quantize import PROJECTIONS, SHIFTS, source_tensors

METHODS = ("original", "int4", "absmean", "exact")
ROOT = Path("output")


def windows(length):
    # (context start, first target, exclusive end), in absolute token positions
    first = 1
    for start in range(0, length, 1024):
        end = min(start + 2048, length)
        if first < end:
            yield start, first, end
        if end == length:
            break
        first = end


def restore(saved, name, limit=7, group=32):
    qw, qz, idx, scales = (saved.get_tensor(name + "." + key)
                            for key in ("qweight", "qzeros", "g_idx", "scales"))
    width, rows = qw.size(0)*8, qw.size(1)
    if (group <= 0 or width % group or scales.shape != (width // group, rows)
            or qz.shape != (width // group, rows // 8)):
        raise ValueError(f"invalid grouped shapes in {name}")
    if not torch.equal(idx, torch.arange(width) // group):
        raise ValueError(f"unexpected groups in {name}")
    if not (qz == 0x77777777).all() or scales.dtype != torch.float16:
        raise ValueError(f"unexpected zero point or scale format in {name}")
    codes = ((qw.T.unsqueeze(-1) >> SHIFTS) & 15) - 8
    if not (codes.abs() <= limit).all() or not (torch.isfinite(scales) & (scales > 0)).all():
        raise ValueError(f"invalid codes or scales in {name}")
    return (codes.reshape(*scales.T.shape, group) * scales.T.float().unsqueeze(-1)).flatten(1)


def load_variant(base, source, method, root=ROOT):
    model = copy.deepcopy(base)
    error = zeros = size = 0
    with source_tensors(source) as orig, \
         safe_open(root / method / "model.safetensors", framework="pt") as saved:
        for i in range(base.config.num_hidden_layers):
            for proj in PROJECTIONS:
                name = f"model.layers.{i}.{proj}"
                w = restore(saved, name, 7 if method == "int4" else 1)
                ref = orig[name + ".weight"].get_tensor(name + ".weight").float()
                error += (ref - w).square().sum(dtype=torch.float64).item()
                zeros += (w == 0).sum().item()
                size += w.numel()
                model.get_submodule(name).weight.copy_(w)
    return model, dict(mse=error / size, zero_rate=zeros / size, weights=size)


def scores(logp, labels, ref, prob, top):
    nll = -logp.gather(1, labels[:, None]).sum(dtype=torch.float64)
    if logp is ref:
        return torch.stack((nll, nll.new_zeros(()), nll.new_tensor(labels.numel())))
    kl = ((ref - logp) * prob).sum(1).sum(dtype=torch.float64)
    matches = (logp.argmax(1) == top).sum()
    return torch.stack((nll, kl, matches))


@torch.inference_mode()
def evaluate(models, tokens):
    totals = torch.zeros(len(models), 3, dtype=torch.float64, device=tokens.device)
    count = 0
    spans = list(windows(len(tokens)))
    for step, (start, first, end) in enumerate(spans, 1):
        # Last input token has no target in this window.
        x = tokens[None, start:end-1]
        for j, model in enumerate(models):
            h = model.model(input_ids=x, use_cache=False).last_hidden_state
            logits = model.lm_head(h[0, first-start-1:])
            logp = torch.log_softmax(logits, dim=-1, dtype=torch.float32)
            if j == 0:
                ref, prob, top = logp, logp.exp(), logp.argmax(1)
            totals[j] += scores(logp, tokens[first:end], ref, prob, top)
            del logits, logp
        del ref, prob, top
        count += end - first
        if step == 1 or step % 20 == 0 or step == len(spans):
            if not totals.isfinite().all().item():
                raise ArithmeticError(f"nonfinite scores at window {step}")
            print(f"{step}/{len(spans)} windows, {count} targets, PPL",
                  (totals[:, 0] / count).exp().tolist(), flush=True)
    if count != len(tokens) - 1 or not count:
        raise ValueError("incomplete coverage")
    ppl0 = math.exp(totals[0, 0].item() / count)
    for nll, kl, matches in totals.tolist():
        ppl = math.exp(nll / count)
        yield dict(ppl=ppl, ratio=ppl / ppl0, kl=kl / count,
                   top1=matches / count, matches=int(matches))


@torch.inference_mode()
def main(source):
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    text = (ROOT / "wikitext.txt").read_bytes()
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    ids = tokenizer.encode(text.decode(), add_special_tokens=False)
    tokens = torch.tensor(ids, device="cuda")
    results = dict(revision=source.name, torch=torch.__version__, transformers=transformers.__version__,
                   gpu=torch.cuda.get_device_name(), text_sha256=hashlib.sha256(text).hexdigest(),
                   tokens=len(ids), targets=len(ids)-1, windows=len(list(windows(len(ids)))))
    print(results, flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        source, dtype=torch.float16, attn_implementation="sdpa", local_files_only=True
    ).eval().cuda()
    results["original"] = dict(mse=0, zero_rate=None)
    models = [base]
    for method in METHODS[1:]:
        model, results[method] = load_variant(base, source, method)
        models.append(model)
        print(method, results[method], flush=True)
    for name, metrics in zip(METHODS, evaluate(models, tokens), strict=True):
        results[name].update(metrics)
    report = json.dumps(results, indent=2, allow_nan=False)
    print(report)
    (ROOT / "comparison.json").write_text(report + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    main(parser.parse_args().source)
