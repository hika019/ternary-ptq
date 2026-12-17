"""Construct disjoint reference-answer windows using the original data sources."""
import json
import random

import pyarrow.parquet as pq
import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer

from ayot_prepare import (ROOT, TRAIN, SOURCES, BUDGET, Overlap, benchmark,
                          candidates, encode, prompt, original, source, digest, save)
from ayot_summary import read
from g4_qat_cache import WORK, checksum


def exclusion(tok):
    texts = list(benchmark())
    used = set()
    for domain in ("general", "dialogue", "math", "code"):
        data = read(ROOT/"B"/(domain+".json"))
        start = 0
        for r in data["manifest"]:
            used.add(r["id"])
            end = start+r["length"]
            text = tok.decode(data["ids"][start:end])
            if domain == "general":
                texts.append(text)
            else:
                q, _, a = text.partition("<|im_end|>")
                texts.extend([q.split("<|im_start|>user\n")[-1],
                              a.split("<|im_start|>assistant\n")[-1].split("<|im_end|>")[0].strip()])
            start = end
        if start != BUDGET:
            raise ValueError(domain)
    return used, Overlap(texts)


def shared(language, overlap):
    if language == "wiki":
        rows = pq.read_table("output/calibration/train.parquet", columns=["text"])["text"].to_pylist()
    elif language == "ja":
        rows = read(TRAIN/"ja.jsonl")
    else:
        rows = [json.loads(line) for line in (TRAIN/"en.jsonl").read_text().splitlines()]
    order = list(range(len(rows)))
    random.Random(0).shuffle(order)
    for i in order:
        r = rows[i]
        if language == "wiki":
            q, a = r.strip(), ""
            if len(q) < 250:
                continue
        else:
            q = r["instruction"]
            a = r["output" if language == "ja" else "response"]
            if (r["input" if language == "ja" else "context"] or not a
                    or i % 2 != int(language == "en") or overlap.matches(a)):
                continue
        if not overlap.matches(q):
            yield dict(id=f"{language}/{i}", question=q, reference=a)


def complete(tok, rows, used):
    from ayot_pairs import choose
    pairs = []
    for row in rows:
        if row["id"] in used:
            continue
        tokens = encode(tok, prompt(tok, row["question"])) + encode(
            tok, row["reference"].strip()+"<|im_end|>\n")
        pairs.append(dict(B=tokens, C=tokens, capacity=0, row=row))
        if len(pairs) % 32 == 0:
            result = choose(pairs)
            if result:
                return [p["row"] for p in result[0]]
    raise ValueError("not enough complete examples")


def build(tok):
    used, overlap = exclusion(tok)
    all_ids, manifest = [], {}
    for domain in ("wiki", "ja", "en", "math", "code"):
        rows = (complete(tok, candidates(domain, overlap), used) if domain in ("math", "code")
                else shared(domain, overlap))
        left = BUDGET//2 if domain in ("ja", "en") else BUDGET
        manifest[domain] = []
        for row in rows:
            key = row["id"]
            if key in used:
                continue
            q, a = row["question"], row["reference"]
            if domain == "wiki":
                tokens = encode(tok, q+"\n\n")
            elif domain in ("math", "code"):
                tokens = encode(tok, prompt(tok, q))+encode(tok, a.strip()+"<|im_end|>\n")
            else:
                tokens = encode(tok, prompt(tok, q)+a+"<|im_end|>\n")
            tokens = tokens[:left]
            manifest[domain].append(dict(id=key, length=len(tokens), hash=digest(torch.tensor(tokens))))
            used.add(key)
            all_ids.extend(tokens)
            left -= len(tokens)
            if not left:
                break
        if left:
            raise ValueError((domain, left))
        print(domain, len(manifest[domain]))
    return torch.tensor(all_ids).view(128, 2048), manifest


@torch.no_grad()
def main():
    tok = AutoTokenizer.from_pretrained(source(), local_files_only=True)
    ids, manifest = build(tok)
    teacher = original(source()).requires_grad_(False)
    features = [teacher.model(row[None], use_cache=False).last_hidden_state.cpu() for row in ids.cuda()]
    path = WORK/"fresh.safetensors"
    save_file(dict(ids=ids, hidden=torch.cat(features)), path)
    save(WORK/"fresh_inputs.json", dict(manifest=manifest, sources=SOURCES,
         sample=digest(ids), sha256=checksum(path)))


if __name__ == "__main__":
    main()
