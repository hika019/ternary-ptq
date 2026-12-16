"""Generate resumable development outputs only. Host scores HumanEval separately."""
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from time import monotonic

import pyarrow.parquet as pq
import torch
import transformers
from transformers import AutoTokenizer

from activation import basis, inputs
from ayot_check import A, G4, ROOT, generate, load, prompt
from ayot_fetch import RAW, SOURCES
from ayot_tasks import LIMIT, PROMPT, RULES, extract, partition, question
from calibration_data import source
from layer_analysis import original, save
from training_control import fingerprint

BATCH = 16


def prepare(tok):
    tasks = {}
    config = dict(sources=SOURCES, model=source().name, prompts=PROMPT, rules=RULES,
                  chat=tok.chat_template, thinking=False, limits=LIMIT, batch=BATCH,
                  decode="greedy, cached, left padding", eos=[151645, 151643],
                  torch=str(torch.__version__), transformers=transformers.__version__,
                  split="MMLU dev, others first floor(N/2) by SHA256(UTF8(id))",
                  files={p.name: fingerprint(p) for p in sorted(RAW.glob("*.parquet"))},
                  code={p.name: fingerprint(p) for p in sorted(Path(".").glob("ayot*.py"))
                        if p.stem in ("ayot_check", "ayot_tasks", "ayot_eval", "ayot_fetch")},
                  dev={}, held_out={})
    for task in LIMIT:
        split = "dev" if task == "mmlu" else "test"
        rows = pq.read_table(RAW / f"{task}-{split}.parquet").to_pylist()
        if task == "mmlu":
            dev = [(f"mmlu/dev/{i}", r) for i, r in enumerate(rows)]
            final = [(f"mmlu/test/{i}", None) for i in range(
                pq.ParquetFile(RAW / "mmlu-test.parquet").metadata.num_rows)]
        else:
            dev, final = partition(task, rows)
        tasks[task] = dev
        config["dev"][task] = [k for k, _ in dev]
        config["held_out"][task] = [k for k, _ in final]
        if task == "gsm8k":
            for _, row in dev:
                if extract(task, row["answer"])[1] is None:
                    raise ValueError(row["answer"])
    path = ROOT / "protocol.json"
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(config)):
            raise ValueError("frozen protocol changed")
    else:
        save(path, config)
    print("protocol", fingerprint(path), {k: len(v) for k, v in tasks.items()})
    return tasks


def score(task, row, text):
    final, answer, reason = extract(task, text)
    result = dict(final=final, answer=answer, reason=reason, correct=False)
    if task == "humaneval":
        if not reason:
            result.update(correct=None, reason="pending_tests")
    else:
        if task == "mmlu":
            gold = "ABCD"[row["answer"]]
            result["subject"] = row["subject"]
        else:
            gold = extract(task, row["answer"])[1]
        result.update(gold=gold, correct=answer == gold)
        if not reason and answer != gold:
            result["reason"] = "wrong"
    return result


def evaluate(model, tok, task, pairs, folder):
    for i in range(0, len(pairs), BATCH):
        path = folder / f"{task}-{i:04}.json"
        if path.exists():
            continue
        start = monotonic()
        chunk = pairs[i:i+BATCH]
        prompts = [prompt(tok, PROMPT[task].format(question(task, row))) for _, row in chunk]
        batch = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        generated = generate(model, **batch, max_new_tokens=LIMIT[task])
        records = []
        for (key, row), ids in zip(chunk, generated[:, batch.input_ids.size(1):].tolist()):
            stop = next((j for j, t in enumerate(ids) if t in (151645, 151643)), len(ids))
            text = tok.decode(ids[:stop], skip_special_tokens=False)
            records.append(dict(id=key, text=text, tokens=ids[:stop+1], limit=stop == LIMIT[task],
                                **score(task, row, text)))
        save(path, dict(seconds=monotonic()-start, records=records))
        print(path, len(records), sum(r["correct"] is True for r in records))


@torch.inference_mode()
def main(names):
    check = json.loads((ROOT / "check.json").read_text())
    if check["reference"] != check["generated"][0] or check["projections"] != 252:
        raise ValueError("generation path")
    tok = AutoTokenizer.from_pretrained(source(), local_files_only=True, padding_side="left")
    tasks = prepare(tok)
    for name in names:
        folder = ROOT / name
        folder.mkdir(exist_ok=True)
        model = original(source())
        context = nullcontext()
        if name != "FP16":
            root = {"A": A, "B": ROOT / "B", "C": ROOT / "C"}[name]
            save(folder / "audit.json", load(model, root))
            context = inputs(model, "token", basis("cuda", torch.float16, G4))
        with context:
            for task, pairs in tasks.items():
                evaluate(model, tok, task, pairs, folder)
        del model


if __name__ == "__main__":
    main(sys.argv[1:])
