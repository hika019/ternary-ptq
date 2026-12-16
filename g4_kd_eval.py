"""Evaluate only reloaded overlays on the previous development protocol."""
import sys
from pathlib import Path
from time import monotonic

import torch
from transformers import AutoTokenizer

from activation import basis, inputs
from ayot_check import G4, load
from ayot_convert import checksum
from ayot_eval import evaluate, prepare
from ayot_summary import read
from calibration_data import source
from g4_kd import OUT
from g4_run import choices
from g4_score import score
from large_eval import measure
from layer_analysis import original, save, token_ids


@torch.inference_mode()
def main(method):
    if method not in ("KD1", "KD2", "KD3"):
        raise ValueError(method)
    folder = OUT / method
    if checksum(folder/"D/rotated.safetensors") != read(folder/"model.json")["sha256"]:
        raise ValueError("overlay changed")
    prior = read(Path("results/ternary_layers/8B-g4-ayot.json"))
    ids, validation = token_ids(source(), "validation")
    cfg = prior["reference_config"]
    if source().name != cfg["model"] or validation != cfg["validation_sha256"]:
        raise ValueError("reference changed")
    tok = AutoTokenizer.from_pretrained(source(), local_files_only=True, padding_side="left")
    tasks = prepare(tok)
    start = monotonic()
    path = folder/"validation.json"
    if not path.exists():
        tokens = torch.tensor(ids, device="cuda")
        cache = torch.empty(len(ids)-1, 4096, dtype=torch.float16, device="cuda")
        measure(original(source()), tokens, cache, True)
    model = original(source())
    audit = load(model, folder)
    with inputs(model, "token", basis("cuda", torch.float16, G4)):
        if not path.exists():
            row = measure(model, tokens, cache, False)
            save(path, dict(row, audit=audit, seconds=monotonic()-start,
                            validation_sha256=validation))
            del cache
        if not (folder/"choice.json").exists():
            choices(model, tok, tasks["mmlu"], folder)
        for task in ("humaneval", "gsm8k"):
            evaluate(model, tok, task, tasks[task], folder)
        print(score(folder, root=OUT))


if __name__ == "__main__":
    main(sys.argv[1])
