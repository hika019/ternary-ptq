"""Validation-only pass selection and local ternary geometry search."""
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import torch

from activation import basis, inputs
from activation_eval import unchanged
from calibration_data import BONSAI, ROOT, calibration, digest, source
from calibration_eval import load_gptq
from large_eval import measure
from layer_analysis import original, save, token_ids
from step25_convert import OUTPUT, compare_saved
from ternary_geometry import BLOCKS, GROUPS, Geometry
from training_control import fingerprint, revision
from training_free import convert_candidate

WORK = Path("output/step_2_6")
RESULT = OUTPUT.with_name("8B-step-2-6.json")
BASE = Geometry()


def choose_passes(evaluate, baseline):
    for n in (1, 2, 4):
        if evaluate(n, BASE)["ppl"] <= baseline * 1.01:
            return n
    return 8


def search(evaluate):
    rows = {}

    def score(g):
        if g not in rows:
            rows[g] = evaluate(g)
        return rows[g]["ppl"]

    for group in GROUPS:
        score(Geometry(group=group))
    for block in BLOCKS:
        score(Geometry(block))
    block = min((b for b in BLOCKS if b != BASE.block), key=lambda b: score(Geometry(b)))
    for groups in ((4, 8, 16), (64, 128, 256)):
        group = min(groups, key=lambda g: score(Geometry(group=g)))
        score(Geometry(block, group))
    return [min((g for g in rows if (g.group >= 32) == regular), key=score).name
            for regular in (True, False)]


@torch.inference_mode()
def main():
    prior = json.loads(OUTPUT.read_text())
    old = prior["rows"]
    sample = calibration()
    ids, sha = token_ids(source(), "validation")
    cfg = prior["config"]
    if (sha != cfg["sha256"] or len(ids)-1 != cfg["targets"] or digest(sample) != cfg["sample"]
            or revision(ROOT / "openbonsai") != BONSAI or source().name != cfg["model"]):
        raise ValueError("reference inputs changed")
    files = ("step26_eval", "training_free", "calibrated_gptq", "ternary_geometry", "quantize",
             "activation", "activation_eval", "calibration_eval", "large_eval", "evaluate",
             "calibration_data", "layer_analysis", "step25_convert")
    config = dict(previous=fingerprint(OUTPUT), model=source().name, openbonsai=BONSAI,
                  validation_sha256=sha, targets=len(ids)-1, train_sample=digest(sample),
                  seed=0, calibration=[128, 2048], batch=4, signs="width", alpha=1, local=True,
                  weighted=False, damping=.01, activation="token", scale="FP16",
                  gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
                  code={f: fingerprint(Path(f+".py")) for f in files})
    data = json.loads(RESULT.read_text()) if RESULT.exists() else dict(
        config=config, base=revision("."), command="bash run_step26.sh", rows={}, failures={})
    if data["config"] != config:
        raise ValueError("configuration changed")
    WORK.mkdir(exist_ok=True)
    rows = data["rows"]
    tokens = torch.tensor(ids, device="cuda")
    cache = torch.empty(len(ids)-1, 4096, device="cuda", dtype=torch.float16)
    start = monotonic()
    losses = []
    ref = measure(original(source()), tokens, cache, True, window_losses=losses)
    if losses != old["original"]["window_loss"] or ref["ppl"] != old["original"]["ppl"]:
        raise ValueError("FP16 mismatch")
    rows["original"] = dict(ref, window_loss=losses, ratio=1., evaluation_seconds=monotonic()-start)
    save(RESULT, data)

    def evaluate(n, g):
        key = f"p{n}_local_{g.name}"
        root = WORK / key
        path = root / "D/rotated.safetensors"
        if key in rows:
            if path.stat().st_size != rows[key]["bytes"]:
                raise ValueError(key)
            return rows[key]
        print("start", key, flush=True)
        diagnostics = {}
        try:
            if not root.exists():
                if shutil.disk_usage(WORK).free < (5 + 19/g.group) * 2**30:
                    raise OSError("insufficient disk space for " + key)
                with TemporaryDirectory(dir=WORK, prefix=key+"-") as tmp:
                    stage = Path(tmp)
                    start = monotonic()
                    convert_candidate(stage / "D", sample, True, "joint", passes=n, local=True,
                                      diagnostics=diagnostics, geometry=g)
                    save(stage / "conversion.json", dict(seconds=monotonic()-start,
                                                         diagnostics=diagnostics, config=config))
                    stage.rename(root)
            record = json.loads((root / "conversion.json").read_text())
            if record["config"] != config:
                raise ValueError("stale conversion")
            diagnostics = record["diagnostics"]
            start = monotonic()
            model = original(source())
            audit = load_gptq(model, "D", root=root, input_rotation=True, geometry=g)
            audit["unchanged"] = unchanged(model)
            if (audit["matrices"], audit["unchanged"]) != (252, 147):
                raise ValueError("incomplete audit")
            losses = []
            with inputs(model, "token", basis("cuda", torch.float16, g)):
                row = measure(model, tokens, cache, False, window_losses=losses)
            row.update(window_loss=losses, ratio=row["ppl"]/ref["ppl"], audit=audit, passes=n,
                       scale_bits=16/g.group, bytes=path.stat().st_size, checkpoint=str(path.parent),
                       conversion_seconds=record["seconds"], evaluation_seconds=monotonic()-start,
                       diagnostics=diagnostics)
            if n == 8 and g == BASE:
                control = old["p8_local"]
                row["comparison"] = compare_saved(path, Path(control["checkpoint"]) / path.name)
                if (not row["comparison"]["identical"] or losses != control["window_loss"]
                        or row["ppl"] != control["ppl"]):
                    raise ValueError("p8_local reproduction failed")
        except Exception as exc:
            data["failures"][key] = dict(error=repr(exc), diagnostics=diagnostics)
            save(RESULT, data)
            raise
        rows[key] = row
        data["failures"].pop(key, None)
        save(RESULT, data)
        print("completed", key, row["ppl"], flush=True)
        return row

    baseline = old["p8_local"]["ppl"]
    data["threshold"] = baseline * 1.01
    n = choose_passes(evaluate, baseline)
    data["passes"] = n
    data["reason"] = "First of 1, 2, 4 within 1% of p8_local, otherwise 8"
    save(RESULT, data)
    evaluate(8, BASE)
    regular, small = search(lambda g: evaluate(n, g))
    data.update(best_g32_plus=regular, best_g16_below=small,
                geometry_reason="Minimum validation PPL per scale budget")
    save(RESULT, data)


if __name__ == "__main__":
    main()
