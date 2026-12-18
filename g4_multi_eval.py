"""Resumable per-batch development and frozen held-out evaluation."""
from pathlib import Path
from time import monotonic

import pyarrow.parquet as pq
import torch

from ayot_check import generate, prompt
from ayot_eval import BATCH, score
from ayot_fetch import RAW
from ayot_summary import read, sha
from ayot_tasks import LIMIT, PROMPT, partition, question
from g4_multi_report import LOW, PRIOR
from g4_score import parse
from layer_analysis import save


def tasks_for(stage, root):
    protocol = read(PRIOR/"protocol.json")
    ids = protocol["held_out"] if stage == "final" else read(LOW/"plan.json")["ids"]
    tasks = {}
    for task, keys in ids.items():
        split = "dev" if task == "mmlu" and stage == "quick" else "test"
        path = RAW/f"{task}-{split}.parquet"
        if sha(path) != protocol["files"][path.name]:
            raise ValueError(path)
        rows = pq.read_table(path).to_pylist()
        if task == "mmlu":
            pairs = [(f"mmlu/{split}/{i}", row) for i, row in enumerate(rows)]
        else:
            pairs = partition(task, rows)[stage == "final"]
        if stage == "quick":
            pairs = pairs[:len(keys)]
        if [k for k, _ in pairs] != keys:
            raise ValueError(task)
        tasks[task] = pairs
    if stage == "final":
        tests = {k: r["test"]+"\ncheck("+r["entry_point"]+")\n" for k, r in tasks["humaneval"]}
        path = root/"tests.json"
        if path.exists():
            if read(path) != tests:
                raise ValueError("changed tests")
        else:
            save(path, tests)
    return tasks


def batches(model, tok, tasks, folder, eos, llama_generate):
    llama = 128009 in eos
    choices = [tok.encode(c, add_special_tokens=False) for c in "ABCD"]
    if any(len(c) != 1 for c in choices):
        raise ValueError("not single-token choices")
    choices = [c[0] for c in choices]
    for task in ("mmlu", "humaneval", "gsm8k"):
        records = []
        pairs = tasks[task]
        for i in range(0, len(pairs), BATCH):
            chunk = pairs[i:i+BATCH]
            path = folder/f"{task}-{i:05}.json"
            if path.exists():
                saved = read(path)["records"]
                if [r["id"] for r in saved] != [k for k, _ in chunk]:
                    raise ValueError(path)
                records.extend(saved)
                continue
            start = monotonic()
            texts = [prompt(tok, PROMPT[task].format(question(task, r))) for _, r in chunk]
            batch = tok(texts, padding=True, return_tensors="pt", add_special_tokens=not llama).to("cuda")
            if task == "mmlu":
                logits = model(**batch, use_cache=True, logits_to_keep=1).logits[:, -1, choices]
                outputs = [[choices[j]] for j in logits.argmax(-1).tolist()]
            else:
                fn = llama_generate if llama else generate
                outputs = fn(model, **batch, max_new_tokens=LIMIT[task])[:, batch.input_ids.size(1):].tolist()
            rows = []
            for (key, row), tokens in zip(chunk, outputs, strict=True):
                stop = next((j for j, t in enumerate(tokens) if t in eos), len(tokens))
                text = tok.decode(tokens[:stop], skip_special_tokens=False)
                result = dict(id=key, text=text, tokens=tokens[:stop+1], limit=stop == LIMIT[task],
                              **score(task, row, text))
                if task == "gsm8k":
                    answer, reason = parse(result, eos)
                    correct = answer is not None and answer == result["gold"]
                    result.update(answer=answer, correct=correct, reason=reason or (None if correct else "wrong"))
                rows.append(result)
            save(path, dict(seconds=monotonic()-start, records=rows))
            print(path, len(rows))
            records.extend(rows)
        if task == "mmlu" and not (folder/"choice.json").exists():
            save(folder/"choice.json", dict(records=records))
