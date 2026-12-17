"""First-step diagnostics and frozen QAT boundary counts. No model writes."""
import gc
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from ayot_summary import read
from g4_kd import BASE, COUNT, ORDER, WEIGHTS, checksum, digest, original, outputs, save, source
from g4_qat import K0, WORK, initialize, prepare, transform, tuple_rotation

OLD = Path("output/g4_kd_low_lr")
EDGES = [0., .0001, .001, .005, .0128, .025, .05, .1, .2, .3, .4, .49, .5]


def record(key, result):
    print(key, result)
    save(WORK/f"diagnostic_{key}.json", result)


def diff(pairs):
    total = changed = 0
    peak = 0.
    for a, b in pairs:
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError("incompatible")
        d = (a.float()-b.float()).abs()
        if not torch.isfinite(d).all():
            raise ValueError("nonfinite")
        total += d.numel()
        changed += d.count_nonzero().item()
        peak = max(peak, d.max().item())
    return dict(total=total, changed=changed, max_abs=peak)


def first():
    meta = read(WORK/"inputs.json")
    path = WORK/"teacher.safetensors"
    cache = load_file(path)
    data = load_file(BASE/"calibration.safetensors")["ids"]
    if (digest(data) != meta["refs"]["B"]["sample"] or not torch.equal(cache["ids"][:128], data)
            or checksum(path) != meta["sha256"] or checksum(WEIGHTS) != meta["refs"]["B"]["sha256"]
            or meta["order"] != ORDER or meta["K0"] != K0 or source().name != meta["revision"]):
        raise ValueError("inputs")
    ids = data[ORDER[0]:ORDER[0]+1].cuda()
    torch.manual_seed(0)
    student, mods, _ = prepare(ids, BASE, False)
    params = [m.u for m in mods.values()]
    with torch.no_grad():
        teacher = original(source()).requires_grad_(False)
        live = outputs(teacher, ids, False)[0]
        cached = student.lm_head(cache["hidden"][:1].cuda())[:, :-1]
        del teacher
    result = dict(teacher=diff([(live, cached)]))
    print(result)
    torch.cuda.empty_cache()
    for label, target in (("old", live), ("new", cached), ("control", live)):
        torch.manual_seed(0)
        with torch.no_grad():
            for p in params:
                p.zero_()
                p.grad = None
        opt = torch.optim.AdamW(params, lr=.0001, weight_decay=0, fused=True)
        logits = outputs(student, ids, False)[0]
        k = F.kl_div(logits.float().log_softmax(-1), target.float().log_softmax(-1),
                     reduction="sum", log_target=True)/2047
        ((1.*k if label != "new" else k)/K0).backward()
        row = result[label] = dict(kl=k.item())
        if label == "old":
            baseline = [p.grad.cpu() for p in params]
            reference = logits.detach().cpu()
        else:
            row["student"] = diff([(reference, logits.detach().cpu())])
            row["grad"] = diff((g.cuda(), p.grad) for g, p in zip(baseline, params, strict=True))
        row["norm"] = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True).item()
        if label != "control":
            opt.step()
            with torch.no_grad():
                if label == "old":
                    scales = [m.scales().cpu() for m in mods.values()]
                else:
                    row["scales"] = diff((s.cuda(), m.scales()) for s, m in
                                         zip(scales, mods.values(), strict=True))
        del opt, logits, k
        print(label, row)
    record("first", result)


def saved():
    paths = [OLD/"KD1", WORK/"B_fixed"]
    files = [root/"D/rotated.safetensors" for root in paths]
    for root, path in zip(paths, files, strict=True):
        if checksum(path) != read(root/"model.json")["sha256"]:
            raise ValueError(path)
    n = read(paths[1]/"model.json")["different_scales"]
    errors = np.empty((2, n), dtype=np.float64)
    total = offset = 0
    with safe_open(files[0], framework="pt") as a, safe_open(files[1], framework="pt") as b:
        if set(a.keys()) != set(b.keys()):
            raise ValueError("keys")
        for key in a.keys():
            x, y = a.get_tensor(key), b.get_tensor(key)
            if not key.endswith(".scales"):
                if not torch.equal(x, y):
                    raise ValueError(key)
                continue
            total += x.numel()
            mask = x != y
            old = x[mask].double()
            delta = (old-y[mask].double()).abs()
            end = offset+delta.numel()
            errors[0, offset:end] = delta.numpy()
            errors[1, offset:end] = (delta/old).numpy()
            offset = end
    if offset != n or total != COUNT:
        raise ValueError("count")
    result = dict(changed=n, total=total)
    for key, arr in zip(("abs", "rel"), errors, strict=True):
        result[key] = dict(max=float(arr.max()), median=float(np.median(arr, overwrite_input=True)))
    record("saved", result)


@torch.no_grad()
def boundaries():
    ids = load_file(BASE/"calibration.safetensors")["ids"][:1].cuda()
    student, modules, _ = prepare(ids, BASE, False)
    teacher = original(source()).requires_grad_(False)
    rotation = tuple_rotation(next(iter(modules.values())).rotation)
    counts = torch.zeros(len(EDGES), dtype=torch.long, device="cuda")
    reset = changed = outside = 0
    with safe_open(WORK/"B_QAT/z.safetensors", framework="pt") as f:
        for key, m in modules.items():
            w = transform(teacher.get_submodule(key).weight.float(), "fp16", rotation)
            raw = (w.view_as(m.codes)/m.base.unsqueeze(-1)).clamp_(-1, 1)
            reset += (raw.round() != m.codes).sum().item()
            z = initialize(w, m.base, m.codes)
            if not torch.equal(z.round(), m.codes):
                raise ValueError(key)
            d = (z.abs()-.5).abs()
            for i, edge in enumerate(EDGES):
                counts[i] += (d <= edge).sum()
            flips = f.get_tensor(key).cuda().round() != m.codes
            changed += flips.sum().item()
            outside += (flips & (d > .0128)).sum().item()
    if counts[-1].item() != COUNT*4 or changed != 1682722:
        raise ValueError((counts, changed))
    record("boundary", dict(reset=reset, changed=changed, outside=outside,
                            edges=EDGES, cumulative=counts.tolist()))


if __name__ == "__main__":
    for check in (first, saved, boundaries):
        check()
        gc.collect()
        torch.cuda.empty_cache()
