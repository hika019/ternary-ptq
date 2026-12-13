"""Choose all-ternary models on validation only, then persist the selected recipe."""
import argparse
import copy
import json
import math
import shutil
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from evaluate import ROOT, load_variant, scores
from layer_analysis import original, sample, save, source_for
from prepare_models import folder
from quantize import FILES, PROJECTIONS

BASIC = ("absmean", "exact", "exact_rms")


def plan(recipe, depth):
    """Return one ternary donor per matrix, never an original or INT4 weight."""
    def donor(i, proj):
        if recipe in BASIC:
            return recipe
        if recipe == "first3_exact":
            return "exact" if i < 3 else "absmean"
        if recipe == "first3_absmean":
            return "absmean" if i < 3 else "exact"
        if recipe == "rms_edges":
            return "exact_rms" if i < 12 or i >= depth-8 else "exact"
        if recipe == "rms_first":
            return "exact_rms" if i < 12 else "exact"
        if recipe == "rms_last":
            return "exact_rms" if i >= depth-8 else "exact"
        kind, _, target = recipe.partition("_on_")
        methods = {"abs": "absmean", "rms": "exact_rms"}
        if target in ("attn", "ffn"):
            use = proj.startswith("self_attn.") == (target == "attn")
        elif target.isdigit():
            use = i == int(target)
        elif target in PROJECTIONS:
            use = proj == target
        else:
            raise ValueError(recipe)
        return methods[kind] if use else "exact"
    return {f"model.layers.{i}.{p}": donor(i, p) for i in range(depth) for p in PROJECTIONS}


def candidates():
    diag = json.loads((ROOT / "diagnostics.json").read_text())
    peaks = sorted({max(diag[way], key=lambda r: r["delta"])["layer"]
                    for way in ("forward", "reverse")})
    return [*BASIC, "first3_exact", "first3_absmean", "rms_edges", "rms_first", "rms_last",
            "abs_on_attn", "abs_on_ffn", "rms_on_attn", "rms_on_ffn",
            *[f"abs_on_{i}" for i in peaks], *[f"abs_on_{p}" for p in PROJECTIONS],
            *[f"rms_on_{p}" for p in PROJECTIONS]]


def assemble(root, name, mapping):
    target = root / name
    if name in BASIC:
        return
    if target.exists():
        if json.loads((target / "recipe.json").read_text()) != mapping:
            raise ValueError(f"conflicting recipe: {target}")
        return
    with TemporaryDirectory(dir=root) as tmp, ExitStack() as stack:
        stage = Path(tmp)
        for f in (*FILES, "config.json"):
            shutil.copyfile(root / "exact" / f, stage / f)
        sources = {m: stack.enter_context(safe_open(root / m / "model.safetensors", framework="pt"))
                   for m in set(mapping.values()) | {"exact"}}
        tensors = {}
        for k in sources["exact"].keys():
            prefix, suffix = k.rsplit(".", 1)
            method = mapping[prefix] if suffix in ("qweight", "qzeros", "g_idx", "scales") else "exact"
            tensors[k] = sources[method].get_tensor(k)
        save_file(tensors, stage / "model.safetensors", metadata={"format": "pt"})
        save(stage / "recipe.json", mapping)
        stage.rename(target)


def validate(model, x, y, reference=None):
    hidden = model.model(input_ids=x, use_cache=False).last_hidden_state[:, -y.size(1):]
    total = torch.zeros(3, dtype=torch.float64, device=x.device)
    for j, labels in enumerate(y):
        lp = torch.log_softmax(model.lm_head(hidden[j]), dim=-1, dtype=torch.float32)
        ref = lp if reference is None else reference[j]
        total += scores(lp, labels, ref, ref.exp(), ref.argmax(1))
    nll, kl, hits = (total/y.numel()).tolist()
    return dict(loss=nll, ppl=math.exp(nll), kl=kl, top1=hits), hidden


@torch.inference_mode()
def main(size):
    root = folder(size)
    source = source_for(size)
    x, y, report = sample(source, "validation")
    base = original(source)
    depth = len(base.model.layers)
    report.update(revision=source.name, depth=depth)
    metrics = {}
    metrics["original"], h = validate(base, x, y)
    ref = [torch.log_softmax(base.lm_head(row), dim=-1, dtype=torch.float32) for row in h]
    pool = {}
    for m in BASIC:
        pool[m], _ = load_variant(base, source, m, root)
    if size == "0.6B":
        recipes = candidates()
    else:
        # Transfer all changes that beat Exact on 0.6B validation.
        recipes = json.loads((ROOT / "selection.json").read_text())["transfer"]
    scratch = copy.deepcopy(base)
    for recipe in recipes:
        mapping = plan(recipe, depth)
        for key, m in mapping.items():
            scratch.get_submodule(key).weight = pool[m].get_submodule(key).weight
        row, _ = validate(scratch, x, y, ref)
        row["ratio"] = row["ppl"]/metrics["original"]["ppl"]
        metrics[recipe] = row
        print(size, recipe, row, flush=True)
    best = min(recipes, key=lambda m: metrics[m]["loss"])
    if size == "0.6B":
        report["transfer"] = [m for m in recipes if m in BASIC or
                              metrics[m]["loss"] < metrics["exact"]["loss"]]
    assemble(root, best, plan(best, depth))
    report.update(metrics=metrics, selected=best)
    save(root / "selection.json", report)
    print(size, "selected", best, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("size", choices=["0.6B", "1.7B", "4B"])
    main(parser.parse_args().size)
