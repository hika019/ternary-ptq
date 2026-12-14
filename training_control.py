"""Predeclared test-only comparison of the three D calibration paths."""
import hashlib
import json
import subprocess
import time
from pathlib import Path

import torch

from activation import basis, inputs
from activation_calibration import convert
from activation_eval import readback
from calibration_data import RESULTS, REVISION, ROOT, BONSAI, calibration, digest, source
from evaluate import windows
from large_eval import measure
from layer_analysis import original, save, token_ids

WORK = Path("output/training_free")
RESULT = RESULTS / "8B-training-free.json"
PREVIOUS = RESULTS / "8B-activation-test.json"


def revision(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def main():
    if RESULT.exists():
        raise FileExistsError(RESULT)
    old = json.loads(PREVIOUS.read_text())
    sample = digest(calibration())
    ids, sha = token_ids(source(), "wikitext")
    if (sample != old["sample_sha256"] or sha != old["sha256"] or REVISION != old["revision"]
            or revision(ROOT / "openbonsai") != BONSAI or len(ids)-1 != 299077
            or len(list(windows(len(ids)))) != 292):
        raise ValueError("control inputs differ")
    record = dict(model=REVISION, openbonsai=BONSAI, base=revision("."),
                  previous_sha256=fingerprint(PREVIOUS), train_sample=sample,
                  rotation_seed="input width", train_seed=0, test_sha256=sha,
                  targets=len(ids)-1, windows=292, command="bash run_training_free.sh",
                  control_code=fingerprint(Path(__file__)))
    root = WORK / "fp16_control"
    root.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    print("control inputs verified", record)
    convert(root / "D", "D", "fp16")
    converted = time.monotonic()
    model = original(source())
    tokens = torch.tensor(ids, device=model.device)
    cache = torch.empty(len(ids)-1, model.config.hidden_size, device=model.device, dtype=model.dtype)
    print("test original")
    ref = measure(model, tokens, cache, True)
    if dict(ref, ratio=1.0) != old["metrics"]["fixed/original/fp16"]:
        raise ValueError("original reference changed")
    audited = readback(model, "D", root)
    print("test fp16 calibration, token inference")
    with inputs(model, "token", basis(model.device, model.dtype)):
        middle = measure(model, tokens, cache, False)
    middle["ratio"] = middle["ppl"] / ref["ppl"]
    rows = old["metrics"]
    control = dict(original=rows["fixed/original/fp16"], old=rows["fixed/D/token"],
                   fp16_control=middle, current=rows["aware/D/token"])
    record.update(control=control, reused=["old", "current"], audit={
        "old": old["audit"]["fixed/D/token"], "fp16_control": audited,
        "current": old["audit"]["aware/D/token"]},
        conversion_seconds=converted-start, evaluation_seconds=time.monotonic()-converted,
        path_gain=control["old"]["ppl"]-middle["ppl"],
        calibration_gain=middle["ppl"]-control["current"]["ppl"])
    save(RESULT, record)
    print("control done", record)


if __name__ == "__main__":
    main()
