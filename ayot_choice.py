"""Separate forced-choice diagnostic. Never overwrite unconstrained generations."""
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from time import monotonic

import torch
from transformers import AutoTokenizer

from activation import basis, inputs
from ayot_check import A, G4, ROOT, load, prompt
from ayot_eval import BATCH, prepare, score
from ayot_tasks import PROMPT, question
from calibration_data import source
from layer_analysis import original, save
from training_control import fingerprint


@torch.inference_mode()
def main(names):
    tok = AutoTokenizer.from_pretrained(source(), local_files_only=True, padding_side="left")
    pairs = prepare(tok)["mmlu"]
    indices = [tok.encode(c, add_special_tokens=False) for c in "ABCD"]
    if any(len(x) != 1 for x in indices):
        raise ValueError("expected single-token letters")
    choices = [x[0] for x in indices]
    path = ROOT / "choice_protocol.json"
    config = dict(protocol=fingerprint(ROOT / "protocol.json"), choices=choices,
                  decode="greedy restricted to ABCD, one token", code=fingerprint(Path(__file__)))
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("diagnostic changed")
    save(path, config)
    for name in names:
        folder = ROOT / name
        folder.mkdir(exist_ok=True)
        model = original(source())
        context = nullcontext()
        if name != "FP16":
            root = {"A": A, "B": ROOT / "B", "C": ROOT / "C"}[name]
            load(model, root)
            context = inputs(model, "token", basis("cuda", torch.float16, G4))
        records = []
        start = monotonic()
        with context:
            for i in range(0, len(pairs), BATCH):
                chunk = pairs[i:i+BATCH]
                texts = [prompt(tok, PROMPT["mmlu"].format(question("mmlu", r))) for _, r in chunk]
                batch = tok(texts, return_tensors="pt", padding=True).to("cuda")
                logits = model(**batch, use_cache=True, logits_to_keep=1).logits[:, -1, choices]
                for (key, row), j in zip(chunk, logits.argmax(-1).tolist()):
                    records.append(dict(id=key, tokens=[choices[j]], text="ABCD"[j],
                                        **score("mmlu", row, "ABCD"[j])))
        save(folder / "choice.json", dict(records=records, seconds=monotonic()-start))
        print(name, sum(r["correct"] for r in records), len(records))
        del model


if __name__ == "__main__":
    main(sys.argv[1:])
