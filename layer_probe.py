"""Supplementary sensitivity check on eight evenly spread WikiText windows."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluate import ROOT, load_variant, windows


@torch.inference_mode()
def main(source):
    report = json.loads((ROOT / "comparison.json").read_text())
    text = (ROOT / "wikitext.txt").read_bytes()
    if (report["text_sha256"] != hashlib.sha256(text).hexdigest()
            or report["revision"] != source.name):
        raise ValueError("source or test text differs from full evaluation")
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    ids = tokenizer.encode(text.decode(), add_special_tokens=False)
    spans = list(windows(len(ids)))
    # Use the midpoint of each eighth of the corpus. All have 1024 new targets.
    indices = [(2*i+1)*len(spans)//16 for i in range(8)]
    sample = [spans[i] for i in indices]
    inputs = torch.tensor([ids[a:b-1] for a, _, b in sample], device="cuda")
    labels = torch.tensor([ids[k:b] for _, k, b in sample], device="cuda")
    base = AutoModelForCausalLM.from_pretrained(
        source, dtype=torch.float16, attn_implementation="sdpa", local_files_only=True
    ).eval().cuda()

    def ppl():
        hidden = base.model(input_ids=inputs, use_cache=False).last_hidden_state
        loss = torch.zeros((), device="cuda", dtype=torch.float64)
        for h, y in zip(hidden, labels):
            logits = base.lm_head(h[-len(y):])
            lp = torch.log_softmax(logits, dim=-1, dtype=torch.float32)
            loss -= lp.gather(1, y[:, None]).sum(dtype=torch.float64)
        return math.exp(loss.item()/labels.numel())

    results = dict(window_indices=indices, targets=labels.numel(), baseline=ppl())
    print(results, flush=True)
    for method in ("int4", "absmean", "exact"):
        variant, _ = load_variant(base, source, method)
        values = []
        for i, layer in enumerate(variant.model.layers):
            original = base.model.layers[i]
            try:
                base.model.layers[i] = layer
                values.append(ppl())
            finally:
                base.model.layers[i] = original
            if i % 7 == 6:
                print(method, i, values[-7:], flush=True)
        results[method] = values
        del variant
    (ROOT / "layers.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    main(parser.parse_args().source)
