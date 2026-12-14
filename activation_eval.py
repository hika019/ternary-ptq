"""Run the fixed-weight comparison and score independently recalibrated weights."""
import json
import platform
import subprocess

import torch
import transformers

from activation import basis, inputs, parity
from activation_report import PATH, update
from calibration_data import BONSAI, RESULTS, ROOT, REVISION, calibration, digest, source
from calibration_eval import NAMES, load_bonsai, load_gptq
from evaluate import windows
from large_eval import measure
from layer_analysis import original, save, token_ids
from quantize import source_tensors

MODES = ("original", "C", "D", "bonsai")
A8 = ("token", "group128")


def unchanged(model):
    with source_tensors(source()) as src:
        names = set(src) - {n + ".weight" for n in NAMES}
        for key in names:
            a = model.get_parameter(key)
            if not torch.equal(a, src[key].get_tensor(key).to(a)):
                raise ValueError(key)
    return len(names)


def readback(model, name, root):
    if name == "bonsai":
        audit = load_bonsai(model, root=root, input_rotation=True)
    else:
        audit = load_gptq(model, name, root=root, input_rotation=True)
    audit["unchanged"] = unchanged(model)
    return audit


@torch.inference_mode()
def run(recalibrate=None):
    rev = subprocess.check_output(["git", "-C", str(ROOT / "openbonsai"), "rev-parse", "HEAD"],
                                  text=True).strip()
    if rev != BONSAI:
        raise ValueError(rev)
    prev = json.loads((RESULTS / "8B-calibration-test.json").read_text())
    ids, sha = token_ids(source(), "wikitext")
    meta = dict(revision=REVISION, split="test", targets=len(ids)-1, sha256=sha,
                windows=len(list(windows(len(ids)))))
    if any(prev[k] != v for k, v in meta.items()) or (len(ids)-1, meta["windows"]) != (299077, 292):
        raise ValueError("test data changed")
    meta.update(openbonsai=rev, sample_sha256=digest(calibration()), fp32_max_abs=parity(),
                python=platform.python_version(), torch=str(torch.__version__), cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), transformers=transformers.__version__)
    print(meta)
    report = dict(meta, metrics={}, audit={}, fp16_delta={})
    if PATH.exists():
        report = json.loads(PATH.read_text())
        if any(report[k] != v for k, v in meta.items()):
            raise ValueError("incompatible run")
    rows = report["metrics"]
    model = original(source())
    tokens = torch.tensor(ids, device="cuda")
    cache = torch.empty(len(ids)-1, model.config.hidden_size, device="cuda", dtype=torch.float16)
    rotation = basis(model.device, model.dtype)

    def score(stage, name, mode, root):
        key = f"{stage}/{name}/{mode}"
        reference = key == "fixed/original/fp16"
        if key in rows and not reference:
            return
        print(key, flush=True)
        if name != "original":
            report["audit"][key] = readback(model, name, root)
        with inputs(model, mode, rotation if name in ("D", "bonsai") else None):
            row = measure(model, tokens, cache, reference)
        row["ratio"] = 1.0 if reference else row["ppl"] / rows["fixed/original/fp16"]["ppl"]
        if reference and key in rows and row != rows[key]:
            raise ValueError("reference changed")
        rows[key] = row
        if mode == "fp16":
            delta = {k: row[k] - prev["metrics"][name][k] for k in ("ppl", "kl", "top1")}
            report["fp16_delta"][name] = delta
            print("FP16 delta", delta)
        save(PATH, report)
        update()

    for name in MODES:
        score("fixed", name, "fp16", ROOT)
    # Restore the original before measuring the two activation-only controls.
    if any(f"fixed/original/{m}" not in rows for m in A8):
        model = original(source())
    for name in MODES:
        for mode in A8:
            score("fixed", name, mode, ROOT)
    if recalibrate:
        for name in MODES[1:]:
            for mode in A8:
                if f"aware/{name}/{mode}" not in rows:
                    with recalibrate(name, mode) as root:
                        score("aware", name, mode, root)


if __name__ == "__main__":
    from activation_calibration import recalibrate

    run(recalibrate)
