"""Run the frozen validation choice and baselines on every WikiText-2 test token."""
import argparse
import json
import math

import torch

from evaluate import METHODS, evaluate, load_variant, windows
from layer_analysis import original, save, source_for, token_ids
from prepare_models import folder


@torch.inference_mode()
def main(size):
    root, source = folder(size), source_for(size)
    selection = json.loads((root / "selection.json").read_text())
    if selection["revision"] != source.name or selection["split"] != "validation":
        raise ValueError("validation selection must use the same checkpoint")
    best = selection["selected"]
    names = list(dict.fromkeys([*METHODS, best]))
    ids, digest = token_ids(source, "wikitext")
    tokens = torch.tensor(ids, device="cuda")
    base = original(source)
    report = dict(size=size, revision=source.name, sha256=digest, selected=best,
                  targets=len(ids)-1, windows=len(list(windows(len(ids)))))
    rows = {"original": {}}
    models = [base]
    for name in names[1:]:
        variant, row = load_variant(base, source, name, root)
        models.append(variant)
        row["matrices"] = 7 * len(base.model.layers)
        row["verified_code_limit"] = 7 if name == "int4" else 1
        rows[name] = row
        print(size, name, row, flush=True)
    for name, values in zip(names, evaluate(models, tokens), strict=True):
        rows[name].update(values, loss=math.log(values["ppl"]))
    report["metrics"] = rows
    report["ppl_reduction"] = 1 - rows[best]["ppl"] / rows["exact"]["ppl"]
    save(root / "final.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("size", choices=["0.6B", "1.7B", "4B"])
    main(parser.parse_args().size)
