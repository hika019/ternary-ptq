"""Pin both calibration overlays and cache FP16 teacher features for D0."""
import json
from pathlib import Path
from time import monotonic

import torch
from safetensors.torch import save_file

from ayot_convert import checksum, verify_samples
from g4_kd import ORDER, OUT, ROOT, digest, original, save, source
from layer_analysis import token_ids

WORK = Path("output/g4_qat_ayot")
K0 = 0.20934438332915306


def inputs():
    prior = json.loads(Path("results/ternary_layers/8B-g4-ayot.json").read_text())
    old = json.loads((OUT/"inputs.json").read_text())
    samples = verify_samples()
    tokens, validation = token_ids(source(), "validation")
    if (source().name != prior["config"]["model"] or old["order"] != ORDER
            or old["norms"][0] != K0 or old["B"] != prior["artifacts"]["B"]["conversion"]
            or validation != prior["reference_config"]["validation_sha256"]):
        raise ValueError("KD1 reference mismatch")
    refs = {}
    for name, ids in samples.items():
        ref = prior["artifacts"][name]["conversion"]
        path = ROOT/name/"D/rotated.safetensors"
        if digest(ids) != ref["sample"] or checksum(path) != ref["sha256"]:
            raise ValueError(name)
        refs[name] = {k: ref[k] for k in ("sample", "sha256")}
    print("verified", refs)
    return torch.cat([samples["B"], torch.tensor(tokens[:8192]).view(4, 2048)]), refs


@torch.no_grad()
def main():
    start = monotonic()
    ids, refs = inputs()
    WORK.mkdir(exist_ok=True)
    path = WORK/"teacher.safetensors"
    if path.exists():
        raise FileExistsError(path)
    teacher = original(source()).requires_grad_(False)
    features = []
    for i, row in enumerate(ids.cuda()):
        features.append(teacher.model(row[None], use_cache=False).last_hidden_state.cpu())
        if i % 16 == 0:
            print(i, monotonic()-start)
    save_file(dict(hidden=torch.cat(features), ids=ids), path)
    save(WORK/"inputs.json", dict(revision=source().name, refs=refs, order=ORDER,
         K0=K0, sha256=checksum(path), seconds=monotonic()-start,
         peak_bytes=torch.cuda.max_memory_allocated()))


if __name__ == "__main__":
    main()
