"""G4 code and scale distillation. Each projection is used once per backward."""
import json
import sys
from pathlib import Path
from time import monotonic

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from activation import absmax, basis, inputs, transform
from g4_kd import (BASE, COUNT, G4, NAMES, ORDER, WEIGHTS, ScaleLinear, checksum,
                   load, original, outputs, save, source)
from g4_qat_cache import WORK, K0
from quantize import pack

STEPS = (8, 32, 64, 128, 192, 256)


def initialize(weight, scales, codes):
    z = (weight.float().reshape_as(codes) / scales.unsqueeze(-1)).clamp_(-1, 1)
    return torch.where(z.round() == codes, z, codes.float())


def update(m, grad):
    before = m.z.round().char()
    m.valid = torch.isfinite(grad).all()
    m.z.add_(grad.sign(), alpha=-m.code_lr).clamp_(-1, 1)
    if m.step in STEPS or m.step+1 in STEPS:
        now = m.z.round().char()
        if m.step in STEPS:
            changed = m.previous != before
            m.stats = torch.stack([(now != m.codes).sum(), (now != before).sum(),
                                   changed.sum(), (changed & (now == m.previous)).sum()])
            del m.previous
        else:
            m.previous = before


class Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, m):
        ctx.save_for_backward(x, scale)
        ctx.module = m
        return F.linear(x, (m.z.round().char()*scale.unsqueeze(-1)).flatten(1))

    @staticmethod
    def backward(ctx, dy):
        x, scale = ctx.saved_tensors
        m = ctx.module
        q = m.z.round().char()
        dx = dy @ (q*scale.unsqueeze(-1)).flatten(1)
        dw = (dy.flatten(0, -2).T @ x.flatten(0, -2)).view_as(q)
        ds = (dw*q).sum(-1)
        # Positive scale preserves sign of dL/dz. No other consumer of this z.
        update(m, dw)
        return dx, ds, None


class QATLinear(ScaleLinear):
    code_lr = .0001

    def forward(self, x):
        y = transform(x, "fp16", self.rotation)
        a = absmax(y.detach(), "token") + (y-y.detach())
        return Projection.apply(a, self.scales(), self)


@torch.no_grad()
def prepare(ids, base, qat):
    student = original(source()).requires_grad_(False)
    rotation = basis("cuda", torch.float16, G4)
    rotation32 = tuple_rotation(rotation)
    teacher = {n: student.get_submodule(n).weight.detach().clone() for n in NAMES} if qat else {}
    audit = load(student, base)
    with inputs(student, "token", rotation):
        expected = outputs(student, ids, False)[0]
    modules = {}
    with safe_open(base/"D/rotated.safetensors", framework="pt") as f:
        for name in sorted(NAMES):
            m = (QATLinear if qat else ScaleLinear)(student.get_submodule(name).weight,
                          f.get_tensor(name+".scales").cuda(), rotation)
            if qat:
                w = transform(teacher.pop(name).float(), "fp16", rotation32)
                m.z = initialize(w, m.base, m.codes)
                if not torch.equal(m.z.round(), m.codes):
                    raise ValueError(name)
            modules[name] = m
            student.set_submodule(name, m)
    actual = outputs(student, ids, False)[0]
    if not torch.equal(expected, actual) or sum(m.u.numel() for m in modules.values()) != COUNT:
        raise ValueError("initial parity")
    print("parity", audit)
    return student, modules, audit


def tuple_rotation(rotation):
    signs, h = rotation
    return {k: v.float() for k, v in signs.items()}, h.float()


@torch.no_grad()
def codes(m):
    return m.z.round().char() if hasattr(m, "z") else m.codes


@torch.no_grad()
def export(folder, modules, base):
    path = folder/"D/rotated.safetensors"
    path.parent.mkdir()
    with safe_open(base/"D/rotated.safetensors", framework="pt") as f:
        tensors = {k: f.get_tensor(k) for k in f.keys() if k.startswith("signs.")}
        for name, m in modules.items():
            for key, value in pack(codes(m).flatten(1).cpu(),
                                   m.scales().T.contiguous().cpu(), 4).items():
                tensors[name+"."+key] = value
        save_file(tensors, path, metadata=f.metadata())
    model = original(source()).requires_grad_(False)
    audit = load(model, folder)
    for name, m in modules.items():
        if not torch.equal(model.get_submodule(name).weight,
                           (codes(m)*m.scales().unsqueeze(-1)).flatten(1)):
            raise ValueError(name)
    result = dict(sha256=checksum(path), audit=audit, scales=COUNT)
    if folder.name == "B_fixed":
        old = Path("output/g4_kd_low_lr/KD1/D/rotated.safetensors")
        with safe_open(old, framework="pt") as f:
            result["different_scales"] = sum((f.get_tensor(k) != v).sum().item()
                                             for k, v in tensors.items() if k.endswith(".scales"))
            result["matches_KD1"] = result["different_scales"] == 0
    save(folder/"model.json", result)


def main(name="B_QAT", parent=None):
    variant_name = "B_QAT" if name == "B_QAT_001" else (parent or name)
    if variant_name not in ("B_QAT", "C_QAT", "B_fixed", "C_fixed"):
        raise ValueError(name)
    if parent and name not in ("repeat", "fresh"):
        raise ValueError(name)
    variant = variant_name[0]
    base = BASE.parent/variant
    qat = variant_name.endswith("_QAT")
    info = json.loads((WORK/"inputs.json").read_text())
    path = WORK/"teacher.safetensors"
    if (checksum(path) != info["sha256"] or checksum(base/"D/rotated.safetensors") != info["refs"][variant]["sha256"]
            or source().name != info["revision"] or info["order"] != ORDER or info["K0"] != K0):
        raise ValueError("cache mismatch")
    cache = load_file(path)
    ids = cache["ids"].cuda()
    if name == "fresh":
        fresh = WORK/"fresh.safetensors"
        if checksum(fresh) != json.loads((WORK/"fresh_inputs.json").read_text())["sha256"]:
            raise ValueError("fresh cache")
        new = load_file(fresh)
        ids[:128].copy_(new["ids"])
        cache["hidden"] = torch.cat([new["hidden"], cache["hidden"][128:]])
    folder = WORK/name
    folder.mkdir()
    student, modules, audit = prepare(ids[:1], base, qat)
    code_lr = .001 if name == "B_QAT_001" else .0001
    if qat:
        for m in modules.values():
            m.code_lr = code_lr
    save(folder/"initial.json", dict(code_lr=code_lr if qat else None, parent=parent, audit=audit, codes=4*COUNT, max_diff=0,
                                    code=checksum(Path(__file__))))
    params = [m.u for m in modules.values()]
    opt = torch.optim.AdamW(params, lr=.0001, weight_decay=0, fused=True)
    if parent:
        root = WORK/parent
        state = torch.load(root/"state.pt", map_location="cpu", weights_only=True, mmap=True)
        if state["order"] != ORDER or state["K0"] != K0 or state["step"] != 128:
            raise ValueError("resume")
        with torch.no_grad():
            for p, value in zip(params, state["u"], strict=True):
                p.copy_(value)
        opt.load_state_dict(state["optimizer"])
        if any(opt.state[p]["step"].item() != 128 for p in params):
            raise ValueError("optimizer step")
        del state
        if qat:
            with safe_open(root/"z.safetensors", framework="pt") as f:
                for key, m in modules.items():
                    m.z.copy_(f.get_tensor(key))
    records, probes = [], []

    def kl(i):
        target = student.lm_head(cache["hidden"][i:i+1].cuda())[:, :-1]
        logits = outputs(student, ids[i:i+1], False)[0]
        return F.kl_div(logits.float().log_softmax(-1), target.float().log_softmax(-1),
                        reduction="sum", log_target=True)/2047

    @torch.no_grad()
    def probe(step):
        values = [kl(i).item() for i in range(128, 132)]
        probes.append(dict(step=step, windows=values, mean=sum(values)/4))
        print(probes[-1])
        save(folder/"probes.json", probes)

    probe(128 if parent else 0)
    if parent or variant == "B":
        ref = WORK/parent if parent else Path("output/g4_kd_low_lr/KD1")
        baseline = json.loads((ref/"probes.json").read_text())[-1 if parent else 0]
        if max(abs(a-b) for a, b in zip(probes[0]["windows"], baseline["windows"], strict=True)) > 1e-6:
            raise ValueError("teacher or resume parity")
    for step, i in enumerate(ORDER, 129 if parent else 1):
        start = monotonic()
        opt.zero_grad(set_to_none=True)
        for m in modules.values():
            m.step = step
            m.valid = None
        k = kl(i)
        if not torch.isfinite(k):
            raise ValueError("KL")
        (k/K0).backward()
        if qat and not torch.stack([m.valid for m in modules.values()]).all():
            raise ValueError("code gradient")
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        torch.cuda.synchronize()
        row = dict(step=step, index=i, K=k.item(), norm=norm.item(),
                   seconds=monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated())
        if qat and step in STEPS:
            a, b, c, d = torch.stack([m.stats for m in modules.values()]).sum(0).tolist()
            row.update(total=4*COUNT, from_start=a, last=b, previous=c, reverted=d,
                       rates=[a/(4*COUNT), b/(4*COUNT), d/c if c else None])
        if step in STEPS:
            probe(step)
        print(row)
        records.append(row)
        save(folder/"steps.json", records)
    opt.zero_grad(set_to_none=True)
    if not parent:
        torch.save(dict(u=[p.detach() for p in params], optimizer=opt.state_dict(),
                        order=ORDER, K0=K0, step=128), folder/"state.pt")
        if qat:
            save_file({n: m.z.cpu() for n, m in modules.items()}, folder/"z.safetensors")
    del opt
    torch.cuda.empty_cache()
    export(folder, modules, base)


if __name__ == "__main__":
    main(*sys.argv[1:])
