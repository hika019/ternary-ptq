"""One fixed step 2.6 conversion per calibration sample and validation readback."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import torch
from safetensors.torch import load_file

from activation import basis, inputs
from ayot_check import A, ROOT, G4, load
from ayot_summary import read, sha
from calibration_data import BONSAI, calibration, digest, source
from large_eval import measure
from layer_analysis import original, save, token_ids
from training_control import revision
from training_free import convert_candidate

PRIOR = Path("results/ternary_layers/8B-step-2-6.json")


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_samples():
    samples = {}
    for name in ("B", "C"):
        folder = ROOT / name
        sample = load_file(folder / "calibration.safetensors")["ids"]
        config = read(folder / "calibration.json")
        if sample.shape != (128, 2048) or sample.dtype != torch.long or digest(sample) != config["sample"]:
            raise ValueError(name)
        for i, domain in enumerate(("general", "dialogue", "math", "code")):
            path = folder / (domain + ".json")
            data = read(path)
            if (sha(path) != config["stats"][domain]["sha256"]
                    or sample[i*32:i*32+32].flatten().tolist() != data["ids"]):
                raise ValueError(domain)
            if domain in ("math", "code") and name == "C":
                ref = read(ROOT / "B" / path.name)
                x = y = 0
                for b, c in zip(ref["manifest"], data["manifest"], strict=True):
                    n = b["prefix"]
                    if (b["id"] != c["id"] or n != c["prefix"] or
                            ref["ids"][x:x+n] != data["ids"][y:y+n]):
                        raise ValueError("unpaired prompt")
                    x += b["length"]
                    y += c["length"]
                if x != y or y != 65536:
                    raise ValueError("paired totals")
        samples[name] = sample
    if not torch.equal(samples["B"][:64], samples["C"][:64]):
        raise ValueError("shared calibration differs")
    return samples


def convert(name, sample):
    folder = ROOT / name
    path = folder / "D/rotated.safetensors"
    record = folder / "conversion.json"
    if not path.exists():
        with TemporaryDirectory(dir=folder) as tmp:
            start = monotonic()
            diagnostics = {}
            stage = Path(tmp) / "D"
            convert_candidate(stage, sample, True, "joint", alpha=1., passes=1,
                              weighted=False, local=True, diagnostics=diagnostics, geometry=G4)
            save(record, dict(seconds=monotonic()-start, diagnostics=diagnostics,
                              sample=digest(sample), sha256=checksum(stage / path.name)))
            stage.rename(path.parent)
    info = read(record)
    if info["sample"] != digest(sample) or checksum(path) != info["sha256"]:
        raise ValueError("stale overlay")


@torch.inference_mode()
def main():
    prior = read(PRIOR)
    cfg = prior["config"]
    ids, validation = token_ids(source(), "validation")
    if (source().name != cfg["model"] or validation != cfg["validation_sha256"]
            or digest(calibration()) != cfg["train_sample"] or len(ids)-1 != cfg["targets"]
            or revision("output/calibration/openbonsai") != BONSAI):
        raise ValueError("reference inputs changed")
    for key, expected in cfg["code"].items():
        if sha(Path(key+".py")) != expected:
            raise ValueError(f"reference code changed: {key}")
    samples = verify_samples()
    for name, sample in samples.items():
        convert(name, sample)
    tokens = torch.tensor(ids, device="cuda")
    cache = torch.empty(len(ids)-1, 4096, dtype=torch.float16, device="cuda")
    for name in ("FP16", "A", "B", "C"):
        start = monotonic()
        model = original(source())
        if name == "FP16":
            row = measure(model, tokens, cache, True)
        else:
            folder = A if name == "A" else ROOT / name
            audit = load(model, folder)
            with inputs(model, "token", basis("cuda", torch.float16, G4)):
                row = measure(model, tokens, cache, False)
            row.update(audit=audit, overlay=checksum(folder / "D/rotated.safetensors"))
        row.update(seconds=monotonic()-start, targets=len(ids)-1, validation_sha256=validation)
        save(ROOT / name / "validation.json", row)
        print(name, row, flush=True)
        del model


if __name__ == "__main__":
    main()
