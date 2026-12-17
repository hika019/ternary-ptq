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
def main(method, stage=None):
    qat = method in ("B_QAT_001", "B_QAT", "C_QAT", "C_fixed", "B_fixed", "repeat", "fresh")
    if method == "B_QAT_001" and stage != "quick":
        raise ValueError("quick evaluation only")
    if qat and not stage:
        raise ValueError("stage required")
    if not qat and method not in ("KD1", "KD2", "KD3"):
        raise ValueError(method)
    root = OUT
    if stage:
        if stage not in ("quick", "full") or method == "KD3":
            raise ValueError(stage)
        root = Path("output/g4_qat_ayot" if qat else "output/g4_kd_low_lr")
        if stage == "full" and read(root/"selection.json")["winner"] != method:
            raise ValueError("not selected")
    folder = root / method
    if checksum(folder/"D/rotated.safetensors") != read(folder/"model.json")["sha256"]:
        raise ValueError("overlay changed")
    prior = read(Path("results/ternary_layers/8B-g4-ayot.json"))
    ids, validation = token_ids(source(), "validation")
    cfg = prior["reference_config"]
    if source().name != cfg["model"] or validation != cfg["validation_sha256"]:
        raise ValueError("reference changed")
    tok = AutoTokenizer.from_pretrained(source(), local_files_only=True, padding_side="left")
    tasks = prepare(tok)
    if stage == "quick":
        for task, keys in read(root/"plan.json")["ids"].items():
            tasks[task] = tasks[task][:len(keys)]
            if [k for k, _ in tasks[task]] != keys:
                raise ValueError(task)
    torch.cuda.reset_peak_memory_stats()
    start = monotonic()
    path = folder/"validation.json"
    if stage != "quick" and not path.exists():
        tokens = torch.tensor(ids, device="cuda")
        cache = torch.empty(len(ids)-1, 4096, dtype=torch.float16, device="cuda")
        measure(original(source()), tokens, cache, True)
    model = original(source())
    audit = load(model, folder)
    rotation = basis("cuda", torch.float16, G4)
    if method == "B_QAT_001":
        from ayot_check import trace
        with trace(model, rotation) as calls:
            model(torch.tensor([ids[:16]], device="cuda"), use_cache=False)
        if len(calls) != 252 or any(lengths != [16] for lengths in calls.values()):
            raise ValueError("incomplete INT8 activation check")
        audit["verified_token_int8"] = len(calls)
    with inputs(model, "token", rotation):
        if stage != "quick" and not path.exists():
            row = measure(model, tokens, cache, False)
            save(path, dict(row, audit=audit, seconds=monotonic()-start,
                            validation_sha256=validation))
            del cache
        if not (folder/"choice.json").exists():
            choices(model, tok, tasks["mmlu"], folder)
        for task in ("humaneval", "gsm8k"):
            evaluate(model, tok, task, tasks[task], folder)
        if stage:
            save(folder/f"{stage}.json", dict(audit=audit, seconds=monotonic()-start,
                                               peak_bytes=torch.cuda.max_memory_allocated()))
        else:
            print(score(folder, root=OUT))


if __name__ == "__main__":
    main(*sys.argv[1:])
