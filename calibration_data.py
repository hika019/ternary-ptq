"""Fixed WikiText-2 train sample and OpenBonsai decoder-only baseline."""
import hashlib
import json
import random
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from layer_analysis import save, source_for, token_ids

ROOT = Path("output/calibration")
RESULTS = Path("results/ternary_layers")
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
BONSAI = "13dd7f32850921960de89a2268c9ac37717b81b3"
TRAIN = "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7"


def source():
    path = source_for("8B")
    if path.name != REVISION:
        raise ValueError("unexpected Qwen3 revision")
    return path


def sample_windows(ids, seed=0, count=128, length=2048):
    starts = random.Random(seed).sample(range(0, len(ids)-length+1, length), count)
    return starts, torch.tensor([ids[i:i+length] for i in starts], dtype=torch.long)


def digest(tokens):
    return hashlib.sha256(tokens.numpy().tobytes()).hexdigest()


def prepare():
    import pyarrow.parquet as pq

    path = ROOT / "train.parquet"
    if hashlib.sha256(path.read_bytes()).hexdigest() != TRAIN:
        raise ValueError("unexpected train parquet")
    rows = pq.read_table(path, columns=["text"])["text"].to_pylist()
    if len(rows) != 36718:
        raise ValueError("unexpected train rows")
    Path("output/train.txt").write_bytes("\n\n".join(rows).encode())
    ids, sha = token_ids(source(), "train")
    starts, x = sample_windows(ids)
    manifest = dict(revision=REVISION, openbonsai=BONSAI, split="train", parquet=TRAIN,
                    sha256=sha, tokens=len(ids), seed=0, length=2048, starts=starts,
                    sample_sha256=digest(x))
    record = RESULTS / "8B-calibration.json"
    if record.exists() and json.loads(record.read_text()) != manifest:
        raise ValueError("calibration sample changed")
    save_file({"ids": x}, ROOT / "train.safetensors")
    save(record, manifest)
    print("train", len(ids), x.shape, digest(x))


def calibration():
    x = load_file(ROOT / "train.safetensors")["ids"]
    info = json.loads((RESULTS / "8B-calibration.json").read_text())
    if (x.shape != (128, 2048) or x.dtype != torch.long or info["split"] != "train"
            or info["revision"] != REVISION or digest(x) != info["sample_sha256"]):
        raise ValueError("invalid calibration input")
    return x


@torch.inference_mode()
def bonsai():
    from transformers import AutoModelForCausalLM
    from openbonsai.adapters import load_adapter
    from openbonsai.core.geometry import Geometry
    from openbonsai.core.hadamard import seeded_signs
    from openbonsai.stages.quantize import quantize_model

    adapter = load_adapter(str(source()), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        source(), dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
    ).eval().cuda()
    geo = Geometry((4096, 12288), 4096, 128, 4096)
    signs = {w: seeded_signs(w, w) for w in geo.widths}
    target = ROOT / "bonsai"
    target.mkdir(exist_ok=True)
    quantize_model(model, adapter, calibration(), signs, geo, batch=4, damp=0.01,
                   impl="dense", layers_dir=target)


if __name__ == "__main__":
    prepare()
    bonsai()
