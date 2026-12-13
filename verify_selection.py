"""Independently check the serialized winner against its validation recipe."""
import argparse
import json
from contextlib import ExitStack

import torch
from safetensors import safe_open

from layer_analysis import save
from prepare_models import folder
from quantize import SHIFTS
from select_ternary import plan


def check(size):
    root = folder(size)
    report = json.loads((root / "selection.json").read_text())
    best = report["selected"]
    mapping = plan(best, report["depth"])
    counts = torch.zeros(3, dtype=torch.int64)
    with ExitStack() as stack:
        def read(name):
            return stack.enter_context(safe_open(root / name / "model.safetensors", framework="pt"))
        saved = read(best)
        donors = {m: read(m) for m in set(mapping.values())}
        packed_names = {k.removesuffix(".qweight") for k in saved.keys() if k.endswith(".qweight")}
        if packed_names != mapping.keys():
            raise ValueError("unexpected projection list")
        for name, donor in mapping.items():
            for suffix in ("qweight", "g_idx", "scales", "qzeros"):
                key = name + "." + suffix
                if not torch.equal(saved.get_tensor(key), donors[donor].get_tensor(key)):
                    raise ValueError(f"{key} differs from {donor}")
            if not (saved.get_tensor(name + ".qzeros") == 0x77777777).all():
                raise ValueError(f"{name}: invalid GPTQ zero")
            packed = saved.get_tensor(name + ".qweight")
            values = (packed.unsqueeze(-1) >> SHIFTS) & 15
            if values.min() < 7 or values.max() > 9:
                raise ValueError(f"{name}: invalid ternary code")
            counts[0] += (values == 7).sum()
            counts[1] += (values == 8).sum()
            counts[2] += (values == 9).sum()
    audit = dict(size=size, selected=best, matrices=len(mapping), codes=counts.sum().item(),
                 histogram=dict(zip(("-1", "0", "+1"), counts.tolist(), strict=True)))
    print(audit)
    save(root / "audit.json", audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sizes", nargs="+")
    for size in parser.parse_args().sizes:
        check(size)
