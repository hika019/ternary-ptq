"""Construct matched B/C calibration samples with an offline FP16 teacher."""
import json
import random
import re
from time import monotonic

import pyarrow.parquet as pq
import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer

from ayot_check import ROOT, generate, prompt
from ayot_download import ROOT as TRAIN, SOURCES
from ayot_fetch import RAW
from ayot_pairs import BUDGET, Overlap, choose, normalized, trim
from ayot_summary import sha
from calibration_data import source, digest
from layer_analysis import original, save

TEACHER = ROOT / "teacher"
REQUEST = {
    "math": "Show concise calculation steps in plain text. End with #### and the numeric answer on the last line.",
    "code": "First explain your solution in approximately 120 words. Describe the key idea, algorithm steps, why it works, edge cases and time complexity in plain English. Then give one complete concise Python solution in a single fenced python block. End immediately after the block. Omit examples and tests.",
}
LIMITS = {"math": 384, "code": 640}
BATCH = 32


def benchmark():
    for p in sorted(RAW.glob("*.parquet")):
        if "train" in p.name:
            continue
        for row in pq.read_table(p).to_pylist():
            if "prompt" in row:
                yield row["prompt"]
                parts = row["prompt"].split('"""')
                if len(parts) > 1:
                    yield parts[1].split(">>>")[0]
            else:
                yield row["question"]


def candidates(domain, overlap):
    if domain == "math":
        rows = pq.read_table(RAW / "gsm8k-train.parquet").to_pylist()
    else:
        rows = next(pq.ParquetFile(TRAIN / "code.parquet").iter_batches(10000)).to_pylist()
    indices = list(range(len(rows)))
    random.Random(0).shuffle(indices)
    seen = set()
    for i in indices:
        r = rows[i]
        if domain == "math":
            q, answer, key = r["question"], r["answer"], f"gsm8k/train/{i}"
        else:
            q, answer, key = r["input"], r["output"], r["id"]
            if (r["average_test_score"] != 1.0 or not answer.startswith("```python")
                    or not answer.rstrip().endswith("```") or answer.count("```") != 2
                    or not 500 <= len(answer) <= 1800 or len(q) > 1400):
                continue
        norm = normalized(q)
        if norm in seen or overlap.matches(q) or overlap.matches(answer):
            continue
        seen.add(norm)
        yield dict(id=key, question=q, reference=answer, index=i)


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False, verbose=False)


def pair(tok, domain, row, end_token="<|im_end|>\n"):
    output = row["output"].strip()
    if row["limit"]:
        return
    if domain == "code":
        if output.count("```") != 2 or not output.endswith("```") or "```python" not in output:
            return
        start = output.index("```python")
    else:
        match = re.search(r"####\s*\$?[+-]?[\d,.]+\s*\Z", output)
        if not match:
            return
        start = match.start()
    prefix = encode(tok, prompt(tok, row["question"]))
    explanation = encode(tok, output[:start].rstrip())
    if len(explanation) < 16:
        return
    final = encode(tok, "\n\n" + output[start:] + end_token)
    reference = encode(tok, row["reference"].strip() + end_token)
    return dict(id=row["id"], B=prefix+reference, C=prefix+explanation+final,
                capacity=len(explanation)-16, end=len(prefix)+len(explanation),
                prefix=len(prefix), protected=len(final))


def select(pairs):
    for shift in range(min(50, len(pairs))):
        result = choose(pairs[shift:])
        if result:
            return result
    # If raw teacher answers are systematically shorter or longer, select
    # by the length gap alone, without using the correctness of the answers.
    for key in (lambda p: len(p["B"])-len(p["C"]),
                lambda p: len(p["C"])-p["capacity"]-len(p["B"])):
        result = choose(sorted(pairs, key=key))
        if result:
            selected, excess = result
            keys = {p["id"] for p in selected}
            return [p for p in pairs if p["id"] in keys], excess


def paired(domain, tok, model, overlap, *, teacher=TEACHER, generate_fn=generate,
           eos=(151645, 151643), end_token="<|im_end|>\n"):
    pool = candidates(domain, overlap)
    pairs = []
    for idx in range(24):
        prefix = "code_detailed" if domain == "code" else domain
        path = teacher / f"{prefix}-{idx:03}.json"
        rows = [next(pool) for _ in range(BATCH)]
        if path.exists():
            cached = json.loads(path.read_text())["rows"]
            if [{k: r[k] for k in rows[0]} for r in cached] != rows:
                raise ValueError("teacher inputs changed")
            rows = cached
        else:
            start = monotonic()
            texts = [prompt(tok, REQUEST[domain] + "\n\n" + r["question"]) for r in rows]
            batch = tok(texts, padding=True, return_tensors="pt", add_special_tokens=end_token != "<|eot_id|>").to("cuda")
            ids = generate_fn(model, **batch, max_new_tokens=LIMITS[domain])
            for r, seq in zip(rows, ids[:, batch.input_ids.size(1):].tolist()):
                stop = next((j for j, t in enumerate(seq) if t in eos), len(seq))
                r.update(output=tok.decode(seq[:stop]), tokens=seq[:stop+1], limit=stop == LIMITS[domain])
            save(path, dict(rows=rows, seconds=monotonic()-start))
        pairs.extend(p for row in rows if (p := pair(tok, domain, row, end_token)))
        totals = [sum(len(p[k]) for p in pairs) for k in ("B", "C")]
        print(domain, idx, len(pairs), totals, "minimum C", totals[1]-sum(p["capacity"] for p in pairs))
        if totals[0] >= BUDGET:
            found = select(pairs)
            if found:
                return found
    raise ValueError("no feasible paired subset")


@torch.inference_mode()
def main():
    TEACHER.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained(source(), padding_side="left", local_files_only=True)
    overlap = Overlap(benchmark())
    model = original(source())
    for domain in ("math", "code"):
        selected, excess = paired(domain, tok, model, overlap)
        write_pairs(domain, selected, excess)
    shared(tok, overlap)
    assemble()


def write_pairs(domain, selected, excess):
    for name in ("B", "C"):
        folder = ROOT / name
        folder.mkdir(exist_ok=True)
        ids, manifest = [], []
        for p, (adjusted, cut) in zip(selected, trim(selected, excess)):
            tokens = p["B"] if name == "B" else adjusted
            ids.extend(tokens)
            manifest.append(dict(id=p["id"], length=len(tokens), prefix=p["prefix"],
                                 removed=cut if name == "C" else 0))
        if len(ids) != BUDGET:
            raise ValueError("budget")
        save(folder / (domain + ".json"), dict(ids=ids, manifest=manifest))


def shared(tok, overlap, *, root=ROOT, names=("B", "C"), end_token="<|im_end|>\n"):
    texts = pq.read_table("output/calibration/train.parquet", columns=["text"])["text"].to_pylist()
    ja = json.loads((TRAIN / "ja.jsonl").read_text())
    en = [json.loads(line) for line in (TRAIN / "en.jsonl").read_text().splitlines()]
    for domain, groups in (("general", [("wiki", texts)]), ("dialogue", [("ja", ja), ("en", en)])):
        ids, manifest = [], []
        for language, items in groups:
            left = BUDGET // len(groups)
            order = list(range(len(items)))
            random.Random(0).shuffle(order)
            for i in order:
                row = items[i]
                if language == "wiki":
                    text = row.strip()
                    if len(text) < 250 or overlap.matches(text):
                        continue
                    text += "\n\n"
                else:
                    question = row["instruction"]
                    answer = row["output" if language == "ja" else "response"]
                    context = row["input" if language == "ja" else "context"]
                    if (context or i % 2 != int(language == "en") or not answer
                            or overlap.matches(question) or overlap.matches(answer)):
                        continue
                    text = prompt(tok, question) + answer + end_token
                tokens = encode(tok, text)
                ids.extend(tokens[:left])
                manifest.append(dict(id=f"{language}/{i}", length=min(left, len(tokens)),
                                     removed=max(0, len(tokens)-left)))
                left -= min(left, len(tokens))
                if not left:
                    break
            if left:
                raise ValueError(language)
        for name in names:
            save(root / name / (domain + ".json"), dict(ids=ids, manifest=manifest))


def assemble():
    files = [TRAIN / k for k in SOURCES] + [RAW / "gsm8k-train.parquet", ROOT.parent / "calibration/train.parquet"]
    cfg = dict(sources=SOURCES, hashes={str(p): sha(p) for p in files}, model=source().name,
               seed=0, teacher=dict(request=REQUEST, limits=LIMITS, batch=BATCH,
               greedy=True, thinking=False, eos=[151645, 151643]),
               teacher_files={p.name: sha(p) for p in sorted(TEACHER.glob("*.json"))})
    for name in ("B", "C"):
        folder = ROOT / name
        ids, stats = [], {}
        for domain in ("general", "dialogue", "math", "code"):
            path = folder / (domain + ".json")
            record = json.loads(path.read_text())
            if len(record["ids"]) != BUDGET:
                raise ValueError(domain)
            ids.extend(record["ids"])
            cuts = [m["removed"] for m in record["manifest"] if m["removed"]]
            stats[domain] = dict(records=len(record["manifest"]), cuts=len(cuts),
                                 removed=sum(cuts), sha256=sha(path))
        x = torch.tensor(ids, dtype=torch.long).view(128, 2048)
        save_file({"ids": x}, folder / "calibration.safetensors")
        save(folder / "calibration.json", dict(cfg, stats=stats, sample=digest(x)))
        print(name, stats)


if __name__ == "__main__":
    main()
