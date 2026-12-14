"""Validation-only selection at fixed W1.58A8 geometry."""
import json
from dataclasses import replace
from pathlib import Path
from time import monotonic

import torch

from activation import basis, inputs
from activation_eval import readback
from calibration_data import source
from evaluate import windows
from large_eval import measure
from layer_analysis import original, save, token_ids
from step25_convert import OUTPUT, Recipe, build
from step25_report import write_report
from training_control import RESULT, fingerprint, revision
from training_eval import paired


def select(candidates, evaluate):
    """Rank on the fixed seed-0 sample. Window differences are descriptive."""
    rows = {r: evaluate(r, 0) for r in candidates}
    best = min(rows, key=lambda r: rows[r]["ratio"])
    comparisons = {r.key: paired(rows[best], rows[r]) for r in rows if r != best}
    reason = "校正seed 0でvalidationのPPL比が最小"
    return best, dict(winner=best.key, selected=best.key, reason=reason, paired=comparisons,
                        candidates=[r.key for r in candidates])


def search(evaluate, decide):
    evaluate(Recipe(0), 0)
    baseline = Recipe(1)
    best = decide("passes", [Recipe(n) for n in (1, 2, 4, 8)])
    best = decide("initial_scale", [best, replace(best, weighted=True)])
    best = decide("local", [best, replace(best, local=True)])
    if best != baseline:
        best = decide("final", [baseline, best])
    return best


def verify(row, previous):
    if row["ppl"] != previous["ppl"] or row["window_loss"] != previous["window_loss"]:
        raise ValueError("validation reproduction failed, stop before selecting candidates")
    if not row["conversion"]["comparison"]["identical"]:
        raise ValueError("checkpoint reproduction failed")


@torch.inference_mode()
def main():
    prior = json.loads(RESULT.read_text())
    reference = prior["validation"]
    ids, sha = token_ids(source(), "validation")
    if sha != prior["validation_meta"]["sha256"] or len(ids)-1 != prior["validation_meta"]["targets"]:
        raise ValueError("unexpected validation data")
    files = ["step25_convert", "step25_eval", "training_free", "calibrated_gptq", "training_eval",
             "quantize", "activation", "activation_eval", "calibration_eval", "large_eval", "evaluate"]
    config = dict(previous=fingerprint(RESULT), model=source().name, split="validation", sha256=sha,
                  targets=len(ids)-1, windows=len(list(windows(len(ids)))), rotation=4096, group=32,
                  scale="FP16", damping=0.01, signs="width", activation="token", batch=4,
                  calibration=[128, 2048], calibration_seed=0, sample=prior["train_sample"], torch=str(torch.__version__),
                  gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                  code={f: fingerprint(Path(f+".py")) for f in files})
    data = json.loads(OUTPUT.read_text()) if OUTPUT.exists() else dict(
        config=config, rows={}, decisions={}, base_commit=revision("."), command="bash run_step25.sh")
    if data["config"] != config:
        raise ValueError("step 2.5 configuration changed")
    rows = data["rows"]
    tokens = torch.tensor(ids, device="cuda")
    cache = torch.empty(len(ids)-1, 4096, device="cuda", dtype=torch.float16)
    rotation = basis("cuda", torch.float16)

    def persist():
        save(OUTPUT, data)
        write_report(data)

    print("validation original", flush=True)
    losses = []
    start = monotonic()
    ref = measure(original(source()), tokens, cache, True, window_losses=losses)
    if losses != reference["original"]["window_loss"] or ref["ppl"] != reference["original"]["ppl"]:
        raise ValueError("validation reference mismatch")
    rows.setdefault("original", dict(ref, window_loss=losses, ratio=1.0,
                                     evaluation_seconds=monotonic()-start))
    persist()

    def evaluate(recipe, seed):
        if seed != 0:
            raise ValueError("step 2.5 uses calibration seed 0 only")
        key = recipe.key
        control = recipe in (Recipe(0), Recipe(1))
        if key not in rows:
            root, conversion = build(recipe, seed)
            print("validation", key, flush=True)
            start = monotonic()
            model = original(source())
            audit = readback(model, "D", root)
            if audit["matrices"] != 252 or audit["unchanged"] != 147:
                raise ValueError("incomplete D overlay")
            window_loss = []
            with inputs(model, "token", rotation):
                row = measure(model, tokens, cache, False, window_losses=window_loss)
            row.update(window_loss=window_loss, evaluation_seconds=monotonic()-start, audit=audit,
                       ratio=row["ppl"]/ref["ppl"], conversion=conversion, checkpoint=str(root / "D"),
                       delta_ppl=row["ppl"]-reference["joint"]["ppl"])
            rows[key] = row
            save(OUTPUT, data)
        if control:
            verify(rows[key], reference["current" if recipe.passes == 0 else "joint"])
            rows[key]["reproduced"] = True
        persist()
        return rows[key]

    def decide(stage, candidates):
        winner, details = select(candidates, evaluate)
        data["decisions"][stage] = details
        persist()
        print("decision", stage, details, flush=True)
        return winner

    winner = search(evaluate, decide)
    data["selected"] = winner.key
    persist()
    print("step 2.5 done", winner.key, flush=True)


if __name__ == "__main__":
    main()
