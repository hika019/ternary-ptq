"""Simultaneous G4 scale distillation on the frozen B calibration windows."""
import json
import math
import sys
from pathlib import Path
from time import monotonic

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from activation import absmax, basis, inputs, transform
from ayot_check import G4, ROOT, load
from ayot_convert import checksum
from calibration_data import digest, source
from calibration_eval import NAMES
from layer_analysis import original, save

OUT = Path("output/g4_kd")
BASE = ROOT / "B"
WEIGHTS = BASE / "D/rotated.safetensors"
ORDER = [32*d+i for i in range(32) for d in (range(4) if i%2 == 0 else reversed(range(4)))]
COUNT = 1736441856


def coefficient(method, step):
    return {"KD1": 1., "KD2": .5, "KD3": (step-1)/127}[method]


class ScaleLinear(torch.nn.Module):
    def __init__(self, weight, scales, rotation):
        super().__init__()
        self.codes = weight.sign().to(torch.int8).unflatten(1, (-1, 4))
        self.base = scales.T.contiguous()
        self.u = torch.nn.Parameter(torch.zeros_like(self.base, dtype=torch.float32))
        self.rotation = rotation

    def scales(self):
        return (self.base * self.u.exp()).half()

    def forward(self, x):
        y = transform(x, "fp16", self.rotation)
        a = absmax(y.detach(), "token") + (y - y.detach())
        return F.linear(a, (self.codes * self.scales().unsqueeze(-1)).flatten(1))


def outputs(model, ids, hidden):
    states = []

    def capture(module, args, output):
        tensor = output[0] if isinstance(output, tuple) else output
        states.append(tensor[:, :-1])

    hooks = [layer.register_forward_hook(capture) for layer in model.model.layers] if hidden else []
    try:
        logits = model(ids, use_cache=False).logits[:, :-1]
    finally:
        for hook in hooks:
            hook.remove()
    if hidden and len(states) != 36:
        raise ValueError("missing residual outputs")
    return logits, states


def losses(teacher, student, ids, hidden):
    with torch.no_grad():
        target, refs = outputs(teacher, ids, hidden)
    logits, states = outputs(student, ids, hidden)
    k = F.kl_div(logits.float().log_softmax(-1), target.float().log_softmax(-1),
                 reduction="sum", log_target=True) / logits.size(1)
    h = None
    if hidden:
        h = torch.stack([(x.float()-r.float()).square().mean() /
                         (r.float().square().mean()+1e-8)
                         for x, r in zip(states, refs, strict=True)]).mean()
    return k, h


def export(folder, modules, weights=WEIGHTS):
    path = folder / "D/rotated.safetensors"
    path.parent.mkdir()
    tensors = load_file(weights)
    with safe_open(weights, framework="pt") as f:
        metadata = f.metadata()
    for name, module in modules.items():
        value = module.scales().T.contiguous().cpu()
        if not (torch.isfinite(value) & (value > 0)).all():
            raise ValueError(name)
        tensors[name+".scales"] = value
    save_file(tensors, path, metadata=metadata)
    with safe_open(path, framework="pt") as f:
        if set(f.keys()) != set(tensors) or f.metadata() != metadata:
            raise ValueError("keys or metadata")
        for key, value in tensors.items():
            if not torch.equal(f.get_tensor(key), value):
                raise ValueError(key)
    return checksum(path)


def train(method, student, teacher, modules, data, norms, root=OUT, windows=None):
    trial = method == "trial"
    folder = root / method
    folder.mkdir(exist_ok=trial)
    params = [m.u for m in modules.values()]
    opt = torch.optim.AdamW(params, lr=.001 if windows is None else .0001, weight_decay=0, fused=True)
    records = []
    torch.cuda.reset_peak_memory_stats()
    probes = []

    @torch.no_grad()
    def probe(step):
        start = monotonic()
        values = [losses(teacher, student, w[None], False)[0].item() for w in windows]
        if not all(map(math.isfinite, values)):
            raise ValueError("invalid validation KL")
        probes.append(dict(step=step, windows=values, mean=sum(values)/4,
                           seconds=monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated()))
        save(folder/"probes.json", probes)
        print(method, probes[-1])

    if windows is not None:
        probe(0)
    for step, index in enumerate(ORDER[:1] if trial else ORDER, 1):
        start = monotonic()
        opt.zero_grad(set_to_none=True)
        t = coefficient("KD2" if trial else method, step)
        k, h = losses(teacher, student, data[index:index+1], method != "KD1")
        loss = t*k/norms[0]
        if h is not None:
            loss = loss + (1-t)*h/norms[1]
        if not torch.isfinite(loss):
            raise ValueError("nonfinite loss")
        loss.backward()
        if any(p.grad is None for p in params):
            raise ValueError("disconnected scale")
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        checks = {}
        if trial:
            for name, m in modules.items():
                if int(name.split(".")[2]) in (0, 18, 35):
                    grad = m.u.grad.norm().item()
                    changed = (m.scales().detach() != m.base).sum().item()
                    if not grad or not changed:
                        raise ValueError(name)
                    checks[name] = [grad, changed]
        torch.cuda.synchronize()
        row = dict(step=step, index=index, t=t, K=k.item(), H=None if h is None else h.item(),
                   loss=loss.item(), norm=norm.item(), seconds=monotonic()-start,
                   peak_bytes=torch.cuda.max_memory_allocated())
        records.append(row)
        print(method, row)
        if windows is not None and step in (8, 32, 64, 128):
            probe(step)
        save(folder/"steps.json", dict(records=records, checks=checks,
             estimate_seconds=128*sum(r["seconds"] for r in records[:3])/min(step, 3)))
    with torch.no_grad():
        if not trial:
            start = monotonic()
            save(folder/"model.json", dict(sha256=export(folder, modules), scales=COUNT,
                                          seconds=monotonic()-start,
                                          matrices=len(modules), readback=True))
        for p in params:
            p.zero_()
            p.grad = None


def main(methods):
    low = methods == ["--low-lr"]
    root = Path("output/g4_kd_low_lr") if low else OUT
    windows = None
    if low:
        from layer_analysis import token_ids
        old = json.loads((OUT/"inputs.json").read_text())
        tokens, validation = token_ids(source(), "validation")
        windows = torch.tensor(tokens[:8192], device="cuda").view(4, 2048)
        methods = ["KD1", "KD2"]
    prior = json.loads(Path("results/ternary_layers/8B-g4-ayot.json").read_text())
    ref = prior["artifacts"]["B"]["conversion"]
    ids = load_file(BASE/"calibration.safetensors")["ids"]
    if (ids.shape != (128, 2048) or ids.dtype != torch.long or digest(ids) != ref["sample"]
            or checksum(WEIGHTS) != ref["sha256"] or source().name != prior["config"]["model"]):
        raise ValueError("input mismatch")
    if low and (old["order"] != ORDER or old["B"] != ref or
                validation != prior["reference_config"]["validation_sha256"]):
        raise ValueError("previous run mismatch")
    root.mkdir(exist_ok=True)
    print("verified", ref)
    student = original(source()).requires_grad_(False)
    audit = load(student, BASE)
    data = ids.cuda()
    rotation = basis("cuda", torch.float16, G4)
    with inputs(student, "token", rotation):
        expected = outputs(student, data[:1], False)[0]
    modules = {}
    with safe_open(WEIGHTS, framework="pt") as f:
        for name in sorted(NAMES):
            mod = ScaleLinear(student.get_submodule(name).weight,
                              f.get_tensor(name+".scales").cuda(), rotation)
            student.set_submodule(name, mod)
            modules[name] = mod
    if sum(m.u.numel() for m in modules.values()) != COUNT:
        raise ValueError("scale count")
    teacher = original(source()).requires_grad_(False)
    with torch.no_grad():
        actual = outputs(student, data[:1], False)[0]
        diff = (expected-actual).abs().max().item()
        first = [x[0, 0].argmax().item() for x in (expected, actual)]
        print("parity", diff, first)
        if diff != 0:
            raise ValueError("B logits")
        del expected, actual
        values = [[v.item() for v in losses(teacher, student, data[i:i+1], True)] for i in ORDER[:4]]
        norms = [sum(x)/4 for x in zip(*values)]
        print("normalizers", norms)
        save(root/"inputs.json", dict(order=ORDER, revision=source().name, B=ref, audit=audit,
             first=first, max_diff=diff, values=values, norms=norms, code=checksum(Path(__file__))))
    for method in (methods if low else ["trial", *methods]):
        train(method, student, teacher, modules, data, norms, root, windows)


if __name__ == "__main__":
    main(sys.argv[1:])
