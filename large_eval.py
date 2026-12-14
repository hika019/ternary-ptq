"""Evaluate 8B/14B one model at a time, caching the reference's last hidden states."""
import argparse
import json
import math
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from evaluate import METHODS, ROOT, restore, scores, windows
from layer_analysis import original, sample, save, source_for, token_ids
from prepare_large import SIZES, layer_file
from prepare_models import folder
from quantize import FILES, PROJECTIONS, SHIFTS, source_tensors
from select_ternary import plan, validate

FIELDS = ("qweight", "scales", "qzeros", "g_idx")


def mapping(method, depth):
    if method == "int4":
        return dict.fromkeys(plan("exact", depth), method)
    return plan(method, depth)


def field(name, method, suffix):
    if method == "exact_rms" and suffix != "scales":
        method = "exact"
    return f"{name}.{method}.{suffix}"


def export(size, method, depth):
    """Build one standalone GPTQ model including the two independent embedding matrices."""
    source = source_for(size)
    root = folder(size)
    target = root / method
    recipe = mapping(method, depth)
    if target.exists():
        if json.loads((target / "recipe.json").read_text()) != recipe:
            raise ValueError("inconsistent recipe")
        return
    with TemporaryDirectory(dir=root) as tmp, source_tensors(source) as src:
        stage = Path(tmp)
        for f in FILES:
            shutil.copyfile(source / f, stage / f)
        cfg = json.loads((source / "config.json").read_text())
        cfg["quantization_config"] = dict(quant_method="gptq", bits=4, group_size=32,
                                          sym=True, desc_act=False, checkpoint_format="gptq",
                                          lm_head=False)
        save(stage / "config.json", cfg)
        save(stage / "recipe.json", recipe)
        tensors = {k: f.get_tensor(k) for k, f in src.items()
                   if k.removesuffix(".weight") not in recipe}
        for i in range(depth):
            with safe_open(layer_file(size, i), framework="pt") as f:
                for proj in PROJECTIONS:
                    name = f"model.layers.{i}.{proj}"
                    for k in FIELDS:
                        tensors[f"{name}.{k}"] = f.get_tensor(field(name, recipe[name], k))
        path = stage / "model.safetensors"
        save_file(tensors, path, metadata={"format": "pt"})
        with safe_open(path, framework="pt") as saved:
            if set(saved.keys()) != tensors.keys():
                raise ValueError("exported keys differ")
            for k, tensor in tensors.items():
                if not torch.equal(saved.get_tensor(k), tensor):
                    raise ValueError(f"export mismatch: {k}")
        stage.rename(target)


def switch(model, size, method, previous=None):
    """Replace all changed projections from packed on-disk layers in-place."""
    recipe = mapping(method, len(model.model.layers))
    shifts = SHIFTS.to(model.device)
    for i in range(len(model.model.layers)):
        with safe_open(layer_file(size, i), framework="pt") as f:
            for proj in PROJECTIONS:
                name = f"model.layers.{i}.{proj}"
                donor = recipe[name]
                if previous and previous[name] == donor:
                    continue
                qw = f.get_tensor(field(name, donor, "qweight")).to(model.device)
                scale = f.get_tensor(field(name, donor, "scales")).to(model.device)
                # GPTQ v1 symmetric zero=8, regular group order checked by prepare_large.
                q = ((qw.T.unsqueeze(-1) >> shifts) & 15) - 8
                w = q.reshape(*scale.T.shape, 32) * scale.T.float().unsqueeze(-1)
                model.get_submodule(name).weight.copy_(w.flatten(1))
    return recipe


def load_export(model, size, method):
    """Read the winner back, independently check every nibble and count codes."""
    root = folder(size)
    recipe = plan(method, len(model.model.layers))
    counts = torch.zeros(3, dtype=torch.int64)
    with safe_open(root / method / "model.safetensors", framework="pt") as f:
        if {k.removesuffix(".qweight") for k in f.keys() if k.endswith(".qweight")} != recipe.keys():
            raise ValueError("missing or extra packed weights")
        for name in recipe:
            w = restore(f, name, limit=1)
            counts[0] += (w < 0).sum()
            counts[1] += (w == 0).sum()
            counts[2] += (w > 0).sum()
            model.get_submodule(name).weight.copy_(w)
    save(root / "audit.json", dict(size=size, selected=method, matrices=len(recipe),
                                   codes=counts.sum().item(),
                                   histogram=dict(zip(("-1", "0", "+1"), counts.tolist(), strict=True))))


def choose(size, model, source):
    root = folder(size)
    x, y, report = sample(source, "validation")
    depth = len(model.model.layers)
    report.update(revision=source.name, depth=depth)
    metrics = {}
    metrics["original"], h = validate(model, x, y)
    reference = [torch.log_softmax(model.lm_head(row), dim=-1, dtype=torch.float32) for row in h]
    recipes = json.loads((ROOT / "selection.json").read_text())["transfer"]
    prev = None
    for recipe in recipes:
        prev = switch(model, size, recipe, prev)
        row, _ = validate(model, x, y, reference)
        row["ratio"] = row["ppl"]/metrics["original"]["ppl"]
        metrics[recipe] = row
        print(size, recipe, row, flush=True)
    best = min(recipes, key=lambda m: metrics[m]["loss"])
    export(size, best, depth)
    report.update(metrics=metrics, selected=best)
    save(root / "selection.json", report)
    print(size, "selected", best, flush=True)


def measure(model, tokens, cache, reference, *, window_losses=None):
    spans = list(windows(len(tokens)))
    total = torch.zeros(3, device=tokens.device, dtype=torch.float64)
    n = 0
    for j, (start, first, end) in enumerate(spans, 1):
        x = tokens[None, start:end-1]
        h = model.model(input_ids=x, use_cache=False).last_hidden_state[0, first-start-1:]
        lp = torch.log_softmax(model.lm_head(h), dim=-1, dtype=torch.float32)
        if reference:
            cache[first-1:end-1].copy_(h)
            ref = lp
        else:
            # The LM head is unchanged in every variant.
            ref = torch.log_softmax(model.lm_head(cache[first-1:end-1]), dim=-1, dtype=torch.float32)
        values = scores(lp, tokens[first:end], ref, ref.exp(), ref.argmax(1))
        total += values
        if window_losses is not None:
            window_losses.append(values[0].item() / (end-first))
        n += end-first
        if j == 1 or j % 40 == 0 or j == len(spans):
            if not total.isfinite().all().item():
                raise ValueError(f"nonfinite scores at {j}")
            print(j, "/", len(spans), "PPL", math.exp(total[0].item()/n), flush=True)
    if n != len(tokens)-1:
        raise ValueError("test coverage")
    nll, kl, hits = total.tolist()
    return dict(ppl=math.exp(nll/n), loss=nll/n, kl=kl/n, top1=hits/n, matches=int(hits))


@torch.inference_mode()
def main(size):
    source, root = source_for(size), folder(size)
    if not (root / "selection.json").exists():
        choose(size, original(source), source)
        torch.cuda.empty_cache()
    selection = json.loads((root / "selection.json").read_text())
    if selection["revision"] != source.name or selection["split"] != "validation":
        raise ValueError("validation selection must use the same checkpoint")
    best = selection["selected"]
    model = original(source)
    ids, digest = token_ids(source, "wikitext")
    tokens = torch.tensor(ids, device="cuda")
    cache = torch.empty((len(ids)-1, model.config.hidden_size), dtype=torch.float16, device="cuda")
    report = dict(size=size, revision=source.name, sha256=digest, selected=best,
                  targets=len(ids)-1, windows=len(list(windows(len(ids)))), metrics={})
    rows = report["metrics"]
    for name in dict.fromkeys([*METHODS, best]):
        print(size, "test", name, flush=True)
        if name == best:
            load_export(model, size, name)
        elif name != "original":
            switch(model, size, name)
        row = measure(model, tokens, cache, name == "original")
        rows[name] = row
        row["ratio"] = row["ppl"]/rows["original"]["ppl"]
        if name != "original":
            row.update(matrices=7*model.config.num_hidden_layers,
                       verified_code_limit=7 if name == "int4" else 1)
        save(root / "progress.json", report)
    report["ppl_reduction"] = 1-rows[best]["ppl"]/rows["exact"]["ppl"]
    save(root / "final.json", report)
    print(size, "finished", report["ppl_reduction"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("size", choices=SIZES)
    main(parser.parse_args().size)
