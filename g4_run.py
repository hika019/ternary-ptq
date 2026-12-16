"""Convert B81, audit the saved weights and evaluate frozen development prompts."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import torch
from transformers import AutoTokenizer

from activation import basis, inputs
from ayot_check import G4, load, prompt
from ayot_convert import checksum, verify_samples
from ayot_eval import BATCH, evaluate, prepare, score
from ayot_summary import read
from ayot_tasks import PROMPT, question
from calibration_data import digest, source
from g4_score import ROOT, PRIOR, score as score_math
from large_eval import measure
from layer_analysis import original, save, token_ids
from training_free import convert_candidate

FOLDER = ROOT / "B81"


def convert(sample):
    FOLDER.mkdir(parents=True, exist_ok=True)
    path = FOLDER / "D/rotated.safetensors"
    record = FOLDER / "conversion.json"
    if not path.exists():
        with TemporaryDirectory(dir=FOLDER) as temporary:
            stage = Path(temporary) / "D"
            diagnostics = {}
            start = monotonic()
            convert_candidate(stage, sample, True, "joint81", alpha=1., passes=1,
                              weighted=False, local=True, diagnostics=diagnostics, geometry=G4)
            save(record, dict(seconds=monotonic()-start, diagnostics=diagnostics,
                              sample=digest(sample), sha256=checksum(stage / path.name)))
            stage.rename(path.parent)
    info = read(record)
    if info["sample"] != digest(sample) or checksum(path) != info["sha256"]:
        raise ValueError("stale overlay")


def choices(model, tok, pairs, folder=FOLDER):
    choices = read(PRIOR / "choice_protocol.json")["choices"]
    if [[j] for j in choices] != [tok.encode(c, add_special_tokens=False) for c in "ABCD"]:
        raise ValueError("choice tokens changed")
    records = []
    start = monotonic()
    for i in range(0, len(pairs), BATCH):
        chunk = pairs[i:i+BATCH]
        texts = [prompt(tok, PROMPT["mmlu"].format(question("mmlu", r))) for _, r in chunk]
        batch = tok(texts, return_tensors="pt", padding=True).to("cuda")
        logits = model(**batch, use_cache=True, logits_to_keep=1).logits[:, -1, choices]
        for (key, row), j in zip(chunk, logits.argmax(-1).tolist()):
            records.append(dict(id=key, tokens=[choices[j]], text="ABCD"[j],
                                **score("mmlu", row, "ABCD"[j])))
    save(folder / "choice.json", dict(records=records, seconds=monotonic()-start))


@torch.inference_mode()
def main():
    prior = read(Path("results/ternary_layers/8B-g4-ayot.json"))
    sample = verify_samples()["B"]
    print("B sample", digest(sample))
    if digest(sample) != prior["artifacts"]["B"]["calibration"]["sample"]:
        raise ValueError("wrong calibration")
    ids, validation = token_ids(source(), "validation")
    cfg = prior["reference_config"]
    if source().name != cfg["model"] or validation != cfg["validation_sha256"]:
        raise ValueError("reference changed")
    tok = AutoTokenizer.from_pretrained(source(), local_files_only=True, padding_side="left")
    tasks = prepare(tok)
    convert(sample)
    tokens = torch.tensor(ids, device="cuda")
    cache = torch.empty(len(ids)-1, 4096, dtype=torch.float16, device="cuda")
    start = monotonic()
    measure(original(source()), tokens, cache, True)
    model = original(source())
    audit = load(model, FOLDER)
    print(audit)
    with inputs(model, "token", basis("cuda", torch.float16, G4)):
        row = measure(model, tokens, cache, False)
        save(FOLDER / "validation.json", dict(row, audit=audit, seconds=monotonic()-start,
                                              validation_sha256=validation))
        del cache
        choices(model, tok, tasks["mmlu"])
        for task in ("humaneval", "gsm8k"):
            evaluate(model, tok, task, tasks[task], FOLDER)
        print(score_math(FOLDER))


if __name__ == "__main__":
    main()
