"""Steps 1-2. Compare only on validation, including paired window diagnostics."""
import json
import math
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import torch

from activation import basis, inputs
from activation_eval import readback
from calibration_data import RESULTS, calibration, digest, sample_windows, source
from evaluate import windows
from large_eval import measure
from layer_analysis import original, save, token_ids
from training_control import PREVIOUS, RESULT, WORK, fingerprint
from training_free import convert_candidate
from training_report import write_report

RECIPES = {"current": (False, None), "compensate": (True, None),
           "scale": (False, "scale"), "joint": (False, "joint"),
           "compensate_scale": (True, "scale"), "compensate_joint": (True, "joint")}


def paired(best, other):
    differences = [x-y for x, y in zip(best["window_loss"], other["window_loss"], strict=True)]
    se = statistics.stdev(differences) / math.sqrt(len(differences))
    gap = best["loss"] - other["loss"]
    return dict(loss_difference=gap, paired_se=se, wins=sum(d < 0 for d in differences),
                close=abs(gap) <= 2*se)


def alternate():
    manifest = json.loads((RESULTS / "8B-calibration.json").read_text())
    ids, sha = token_ids(source(), "train")
    if sha != manifest["sha256"]:
        raise ValueError("train changed")
    return sample_windows(ids, seed=1)[1]


@torch.inference_mode()
def main():
    data = json.loads(RESULT.read_text())
    if data["previous_sha256"] != fingerprint(PREVIOUS):
        raise ValueError("baseline record changed")
    ids, sha = token_ids(source(), "validation")
    train = calibration()
    if (sha != json.loads((RESULTS / "8B-selection.json").read_text())["sha256"]
            or digest(train) != data["train_sample"]):
        raise ValueError("validation or train changed")
    files = ["training_free.py", "training_eval.py", "large_eval.py", "activation.py",
             "calibrated_gptq.py", "calibration_eval.py", "activation_eval.py"]
    manifest = json.loads((RESULTS / "8B-calibration.json").read_text())
    meta = dict(sha256=sha, train_sha256=manifest["sha256"], train_parquet=manifest["parquet"],
                split="validation", targets=len(ids)-1, windows=len(list(windows(len(ids)))),
                code={f: fingerprint(Path(f)) for f in files}, torch=str(torch.__version__),
                gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda)
    if data.setdefault("validation_meta", meta) != meta:
        raise ValueError("validation configuration changed")
    rows = data.setdefault("validation", {})
    tokens = torch.tensor(ids, device="cuda")
    cache = torch.empty(len(ids)-1, 4096, device="cuda", dtype=torch.float16)
    rotation = basis("cuda", torch.float16)

    def score(name, model, root=None):
        start = monotonic()
        audit = readback(model, "D", root) if root else None
        losses = []
        with inputs(model, "token" if root else "fp16", rotation if root else None):
            metrics = measure(model, tokens, cache, root is None, window_losses=losses)
        metrics.update(window_loss=losses, evaluation_seconds=monotonic()-start,
                       ratio=metrics["ppl"]/rows["original"]["ppl"] if root else 1.0)
        if audit:
            metrics["audit"] = audit
        return metrics

    print("validation original")
    ref = score("original", original(source()))
    if "original" in rows and rows["original"]["window_loss"] != ref["window_loss"]:
        raise ValueError("validation reference changed")
    rows.setdefault("original", ref)
    save(RESULT, data)

    def evaluate(name, sample=train, seed=0):
        key = name if seed == 0 else f"{name}_seed{seed}"
        if key in rows:
            return
        print("validation", key, flush=True)
        if key == "current":
            root = Path("output/activation/token")
            elapsed, changes = 0.0, {}
        else:
            root = WORK / key
            config = dict(recipe=list(RECIPES[name]), sample=digest(sample), code=meta["code"])
            if not root.exists():
                with TemporaryDirectory(prefix=key+"-", dir=WORK) as tmp:
                    stage = Path(tmp)
                    start = monotonic()
                    changes = convert_candidate(stage / "D", sample, *RECIPES[name])
                    save(stage / "conversion.json", dict(config=config, mse_change=changes,
                                                          seconds=monotonic()-start))
                    stage.rename(root)
            saved = json.loads((root / "conversion.json").read_text())
            if saved["config"] != config:
                raise ValueError(f"incompatible saved conversion: {root}")
            elapsed, changes = saved["seconds"], saved["mse_change"]
        row = score(key, original(source()), root)
        row.update(conversion_seconds=elapsed, seed=seed, sample_sha256=digest(sample),
                   recipe=RECIPES[name], mse_change=changes, reused_weights=(key == "current"),
                   checkpoint=str(root / "D"), bytes=(root / "D/rotated.safetensors").stat().st_size)
        rows[key] = row
        row["delta_ppl"] = row["ppl"] - rows["current"]["ppl"]
        save(RESULT, data)

    candidates = ["current", "compensate", "scale", "joint"]
    for name in candidates:
        evaluate(name)
    best_refit = min(("scale", "joint"), key=lambda n: rows[n]["ratio"])
    combo = "compensate_" + best_refit
    candidates.append(combo)
    data["combination"] = combo
    save(RESULT, data)
    evaluate(combo)

    best = min(candidates, key=lambda n: rows[n]["ratio"])
    comparisons = {n: paired(rows[best], rows[n]) for n in candidates if n != best}
    close = [n for n, stats in comparisons.items() if stats["close"]]
    selected = best
    reason = "validationのPPL比が最小"
    if close:
        sample = alternate()
        for name in [best, *close]:
            evaluate(name, sample, 1)
        if any(rows[best+"_seed1"]["ratio"] >= rows[n+"_seed1"]["ratio"] for n in close):
            selected = "current"
            reason = "別の校正標本で首位が再現せず保留。現行Dを維持"
        else:
            reason += "。僅差の候補に対し別の校正標本でも首位"
    data["decision"] = dict(selected=selected, reason=reason, primary=best, paired=comparisons,
                            candidates=candidates, split="validation")
    data["disposition"] = {}
    for name in candidates:
        if name == selected:
            note = reason
        elif name == best or name in close:
            note = "僅差の再確認結果に基づき保留" if selected != best else "別標本でも首位に届かず"
        else:
            note = "validationのPPL比が首位より高い"
        data["disposition"][name] = dict(accepted=name == selected, reason=note)
    save(RESULT, data)
    write_report(data)
    print("steps 0-2 done", data["decision"])


if __name__ == "__main__":
    main()
