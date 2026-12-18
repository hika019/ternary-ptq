"""Read back saved ternary artifacts before full-test scoring."""
import argparse
import json
import shutil

import torch
from safetensors import safe_open

from calibrated_gptq import rotations
from ternary_geometry import Geometry
from calibration_data import RESULTS, REVISION, ROOT, source
from calibration_report import update_report
from evaluate import restore, windows
from large_eval import FIELDS, measure
from layer_analysis import original, save, token_ids
from quantize import PROJECTIONS, source_tensors

NAMES = {f"model.layers.{i}.{p}" for i in range(36) for p in PROJECTIONS}


def load_gptq(model, mode, *, root=ROOT, input_rotation=False, geometry=Geometry(),
              names=NAMES, checkpoint=None):
    checkpoint = checkpoint or source()
    group = geometry.group
    rotated = mode == "D"
    path = root / mode / ("rotated.safetensors" if rotated else "model.safetensors")
    with safe_open(path, framework="pt") as f, source_tensors(checkpoint) as src:
        kept = set(src) - {n + ".weight" for n in names}
        expected = kept
        if rotated:
            if f.metadata() != geometry.metadata(checkpoint.name):
                raise ValueError("invalid D rotation metadata")
            signs, matrices = rotations(model.device, geometry)
            expected = {f"signs.{width}" for width in signs}
            for width, reference in signs.items():
                saved = f.get_tensor(f"signs.{width}")
                if saved.dtype != torch.int8 or not torch.equal(saved, reference):
                    raise ValueError("rotation signs differ")
        if set(f.keys()) != expected | {f"{n}.{k}" for n in names for k in FIELDS}:
            raise ValueError("unexpected GPTQ keys")
        for k in kept:
            b = src[k].get_tensor(k)
            if rotated:
                # D only replaces target matrices. Check the live FP16 base model.
                a = model.get_parameter(k)
                if not torch.equal(a, b.to(a.device, dtype=a.dtype)):
                    raise ValueError(f"changed base weight {k}")
                continue
            a = f.get_tensor(k)
            if a.dtype != b.dtype or not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                raise ValueError(f"changed weight {k}")
        for n in sorted(names):
            weight = model.get_submodule(n).weight
            rows, width = weight.shape
            shapes = dict(qweight=(width//8, rows), qzeros=(width//group, rows//8),
                          g_idx=(width,), scales=(width//group, rows))
            for field, shape in shapes.items():
                t = f.get_tensor(f"{n}.{field}")
                dtype = torch.float16 if field == "scales" else torch.int32
                if t.shape != shape or t.dtype != dtype:
                    raise ValueError(f"bad tensor {n}.{field}")
            deq = restore(f, n, limit=1, group=group)
            if rotated and not input_rotation:
                deq = deq.to(weight.device) @ matrices[width].T
            weight.copy_(deq)
    if rotated:
        return dict(matrices=len(names), unchanged=len(kept), group=group, code_limit=1,
                    overlay_only=True, block=geometry.block, seed="width",
                    basis="signed Hadamard")
    return dict(matrices=len(names), unchanged=len(kept), group=32, code_limit=1)


def load_bonsai(model, *, root=ROOT, input_rotation=False):
    from openbonsai.core.hadamard import seeded_signs
    from openbonsai.formats.state import load_state
    from openbonsai.core.ternary import dense_weight
    from openbonsai.core.gptq import dequantize

    seen = set()
    for i in range(36):
        state = load_state(root / "bonsai" / f"{i:04d}.safetensors").validate()
        if (state.group, state.block) != (128, 4096):
            raise ValueError("unexpected rotation geometry")
        for key, t, signs, block in state.records():
            name = "model." + key
            if name not in NAMES or name in seen or not name.startswith(f"model.layers.{i}."):
                raise ValueError(name)
            seen.add(name)
            w = model.get_submodule(name).weight
            if (t.scales.dtype != torch.float16 or w.shape != t.shape
                    or not torch.equal(seeded_signs(w.size(1), w.size(1)), signs)
                    or not ((t.codes >= -1) & (t.codes <= 1)).all()
                    or not (t.scales.isfinite() & (t.scales > 0)).all()):
                raise ValueError(f"invalid OpenBonsai state {name}")
            if input_rotation:
                w.copy_(dequantize(t.codes.to(w.device), t.scales.to(w.device)))
                continue
            w.copy_(dense_weight(t.codes, t.scales, signs, block, device=w.device, dtype=w.dtype))
    if seen != NAMES:
        raise ValueError("incomplete OpenBonsai overlay")
    return dict(matrices=len(seen), group=128, block=4096, code_limit=1, overlay_only=True)


def check_reference(reference, saved):
    # measure() returns raw scores. A saved report also has the derived PPL ratio.
    if dict(reference, ratio=1.0) != saved:
        raise ValueError("reference changed")


@torch.inference_mode()
def main(add_d=False):
    baseline = json.loads((RESULTS / "8B-final.json").read_text())
    ids, digest = token_ids(source(), "wikitext")
    if (baseline["revision"] != REVISION or digest != baseline["sha256"]
            or len(ids)-1 != baseline["targets"] or len(ids)-1 != 299077):
        raise ValueError("baseline mismatch")
    tokens = torch.tensor(ids, device="cuda")
    model = original(source())
    cache = torch.empty((len(ids)-1, model.config.hidden_size), device="cuda", dtype=torch.float16)
    previous = baseline["metrics"]
    rows = {"int4": previous["int4"], "previous": previous[baseline["selected"]]}
    report = dict(revision=REVISION, targets=len(ids)-1, sha256=digest, split="test",
                  windows=len(list(windows(len(ids)))), metrics=rows, audit={}, generation={},
                  reused=["int4", "previous"])
    path = RESULTS / "8B-calibration-test.json"
    if add_d:
        previous_run = json.loads(path.read_text())
        for key in ("revision", "targets", "sha256", "split", "windows"):
            if previous_run[key] != report[key]:
                raise ValueError(f"prior evaluation differs in {key}")
        report = previous_run
        rows = report["metrics"]
        if not {"original", "bonsai", "A", "B", "C"} <= rows.keys():
            raise ValueError("finish the initial comparison first")
        print("recomputing original for D", flush=True)
        reference = measure(model, tokens, cache, True)
        check_reference(reference, rows["original"])
    modes = ("D",) if add_d else ("original", "bonsai", "A", "B", "C", "D")
    for name in modes:
        print("evaluating", name, flush=True)
        if name == "bonsai":
            report["audit"][name] = load_bonsai(model)
        elif name != "original":
            report["audit"][name] = load_gptq(model, name)
            smoke = ROOT / name / "smoke.json"
            if smoke.exists():
                report["generation"][name] = len(json.loads(smoke.read_text())["token_ids"])
                shutil.copyfile(smoke, RESULTS / f"8B-{name}-smoke.json")
        rows[name] = measure(model, tokens, cache, name == "original")
        for row in rows.values():
            row["ratio"] = row["ppl"] / rows["original"]["ppl"]
    save(path, report)
    update_report(rows, report["generation"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--add-d", action="store_true")
    main(parser.parse_args().add_d)
