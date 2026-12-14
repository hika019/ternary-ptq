"""Rebuild fixed-geometry Qwen3-8B from the original, including the alpha-zero control."""
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import torch
from safetensors import safe_open

from calibration_data import BONSAI, RESULTS, REVISION, ROOT, calibration, digest, sample_windows, source
from calibration_eval import NAMES
from layer_analysis import save, token_ids
from training_control import RESULT, fingerprint, revision
from training_free import convert_candidate

WORK = Path("output/step_2_5")
OUTPUT = RESULTS / "8B-step-2-5.json"


@dataclass(frozen=True)
class Recipe:
    passes: int
    weighted: bool = False
    local: bool = False

    @property
    def key(self):
        if not self.passes:
            return "alpha0"
        return f"p{self.passes}" + ("_weighted" if self.weighted else "") + ("_local" if self.local else "")


def extra_windows():
    record = json.loads((RESULTS / "8B-calibration.json").read_text())
    ids, sha = token_ids(source(), "train")
    if sha != record["sha256"]:
        raise ValueError("train changed")
    used = set(record["starts"]) | set(sample_windows(ids, seed=1)[0])
    starts = [i for i in range(0, len(ids)-2048+1, 2048) if i not in used][:4]
    return starts, torch.tensor([ids[i:i+2048] for i in starts])


def compare_saved(actual, expected):
    with safe_open(actual, framework="pt") as a, safe_open(expected, framework="pt") as b:
        if set(a.keys()) != set(b.keys()) or a.metadata() != b.metadata():
            raise ValueError("overlay metadata or keys differ")
        errors = []
        for name in sorted(a.keys()):
            x, y = a.get_tensor(name), b.get_tensor(name)
            if x.dtype != y.dtype or x.shape != y.shape or not torch.equal(x, y):
                errors.append(name)
        for field in ("qweight", "scales"):
            if {n for n in a.keys() if n.endswith("."+field)} != {f"{n}.{field}" for n in NAMES}:
                raise ValueError("unexpected projection set")
        return dict(matrices=len(NAMES), different=errors, identical=not errors)


def build(recipe, seed=0):
    if revision(ROOT / "openbonsai") != BONSAI or source().name != REVISION:
        raise ValueError("source revision changed")
    prior = json.loads(RESULT.read_text())
    ids = calibration()
    if digest(ids) != prior["train_sample"]:
        raise ValueError("calibration mismatch")
    if seed == 1:
        from training_eval import alternate
        ids = alternate()
    elif seed != 0:
        raise ValueError(seed)
    name = recipe.key + ("_seed1" if seed else "")
    root = WORK / name
    WORK.mkdir(exist_ok=True)
    code = {f: fingerprint(Path(f+".py")) for f in (
        "step25_convert", "training_free", "calibrated_gptq", "quantize", "activation")}
    config = dict(recipe=asdict(recipe), seed=seed, sample=digest(ids), code=code,
                  revision=REVISION, openbonsai=BONSAI, previous=fingerprint(RESULT),
                  alpha=1 if recipe.local else 0, compensation=recipe.local or not recipe.passes)
    if not root.exists():
        print("converting", name, config, flush=True)
        diagnostics = {}
        heldout = None
        if recipe.local:
            starts, heldout = extra_windows()
            diagnostics.update(heldout_starts=starts, heldout_sha256=digest(heldout))
        with TemporaryDirectory(dir=WORK, prefix=name+"-") as tmp:
            stage = Path(tmp)
            start = monotonic()
            delta = convert_candidate(stage / "D", ids, config["compensation"],
                                      "joint" if recipe.passes else None,
                                      alpha=config["alpha"], passes=recipe.passes, weighted=recipe.weighted,
                                      local=recipe.local, heldout=heldout, diagnostics=diagnostics)
            save(stage / "conversion.json", dict(config=config, seconds=monotonic()-start,
                                                 mse_delta=delta, diagnostics=diagnostics))
            stage.rename(root)
    record = json.loads((root / "conversion.json").read_text())
    if record["config"] != config:
        raise ValueError(f"stale checkpoint {root}")
    if not seed and recipe in (Recipe(0), Recipe(1)):
        reference = prior["validation"]["current" if not recipe.passes else "joint"]
        match = compare_saved(root / "D/rotated.safetensors", Path(reference["checkpoint"]) / "rotated.safetensors")
        save(root / "comparison.json", match)
        print(name, "checkpoint comparison", match, flush=True)
        if not match["identical"]:
            raise ValueError(f"checkpoint mismatch: {match['different'][:5]}")
        record["comparison"] = match
    return root, record


if __name__ == "__main__":
    build(Recipe(0))
