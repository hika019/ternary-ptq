"""Asymmetric output targets and one-pass ternary refinement for D."""
from contextlib import ExitStack
from time import monotonic

import torch

from activation import basis, install, transform
from calibrated_gptq import GROUPS, collect, inverse_factor, rotations, save_checkpoint, ternary_gptq
from calibration_data import source
from layer_analysis import original
from quantize import pack


def compensate(weight, h, cross):
    system = h.clone()
    system.diagonal().add_(0.01 * h.diagonal().mean().clamp_min(1e-20))
    return weight + torch.cholesky_solve(cross, torch.linalg.cholesky(system)).T


def dense(codes, scales):
    return codes.float() * scales.T.float().repeat_interleave(32, dim=1)


def optimal(a, b, fallback):
    # Quadratic a*s² - 2*b*s. Compare the actual positive binary16 value.
    value = (b / a).clamp(2**-24, 65504).half().float()
    return torch.where(a > 0, value, fallback)


def sweep(codes, scales, h, target, search):
    """Block coordinate descent. target is Y.T @ X / N, including other groups."""
    q = dense(codes, scales)
    residual = target - q @ h
    choices = q.new_tensor([-1, 0, 1])
    for start in range(0, q.size(1), 32):
        end = start + 32
        block = slice(start, end)
        g = h[block, block].contiguous()
        old = q[:, block]
        p = residual[:, block] + old @ g
        c = codes[:, block].float()
        s = scales[start // 32].float()
        a = ((c @ g) * c).sum(1)
        b = (p * c).sum(1)
        best = optimal(a, b, s)
        s = torch.where((best - s) * ((best + s) * a - 2*b) < 0, best, s)
        if search:
            for j in range(32):
                delta = choices - c[:, j:j+1]
                # Recompute local products to avoid accumulating roundoff over the sweep.
                cg = c @ g
                a = (cg * c).sum(1, keepdim=True)
                b = (p * c).sum(1, keepdim=True)
                aa = a + delta * (2 * cg[:, j:j+1] + delta * g[j, j])
                bb = b + delta * p[:, j:j+1]
                t = optimal(aa, bb, s[:, None])
                change = (t-s[:, None]) * ((t+s[:, None])*a - 2*b)
                change += delta * t * (t*(2*cg[:, j:j+1] + delta*g[j, j]) - 2*p[:, j:j+1])
                gain, index = change.min(1)
                accept = gain < 0
                s = torch.where(accept, t.gather(1, index[:, None])[:, 0], s)
                c[:, j] = torch.where(accept, choices[index], c[:, j])
        new = c * s[:, None]
        # Independently check the whole update at stored precision.
        diff = new - old
        keep = (diff * ((new + old) @ g - 2*p)).sum(1) < 0
        codes[:, block] = torch.where(keep[:, None], c, codes[:, block]).to(torch.int8)
        scales[start // 32] = torch.where(keep, s, scales[start // 32])
        if end < q.size(1):
            residual[:, end:].addmm_(diff * keep[:, None], h[block, end:], alpha=-1)


def refine(weight, h, cross, codes, scales, method):
    # Omit the constant mean squared target norm. Differences are exact MSE
    # differences up to floating point arithmetic, with no damping penalty.
    target = weight @ h
    if cross is not None:
        target.add_(cross.T)
    before = dense(codes, scales)
    sweep(codes, scales, h, target, False)
    if method == "joint":
        sweep(codes, scales, h, target, True)
    after = dense(codes, scales)
    change = ((after-before) * ((after+before) @ h - 2*target)).sum(1)
    if not torch.isfinite(change).all() or change.max() > 1e-5:
        raise ValueError("refinement increased output error")
    return change.mean().item()


def reference_outputs(layer, batches, kwargs):
    # Retain only one layer's unmodified outputs. Run before installing any hooks.
    targets = {key: [] for group in GROUPS for key in group}
    with ExitStack() as stack:
        for key, values in targets.items():
            def capture(mod, args, output, values=values):
                values.append(output.detach().clone())
            stack.enter_context(layer.get_submodule(key).register_forward_hook(capture))
        outputs, _ = collect(layer, batches, kwargs, [])
    return targets, outputs


def statistics(layer, batches, kwargs, group, rotation, weights, targets):
    cross = {}
    index = 0

    def observe(x):
        nonlocal index
        xq = transform(x, "token", rotation)
        if targets is not None:
            z = xq.flatten(0, 1).float()
            for key in group:
                y = targets[key][index].flatten(0, 1).float()
                error = y.addmm(z, weights[key].T, alpha=-1)
                if key in cross:
                    cross[key].addmm_(z.T, error)
                else:
                    cross[key] = z.T @ error
            index += 1
        return xq

    _, moments = collect(layer, batches, kwargs, [group], observe)
    if targets is not None:
        if index != len(batches):
            raise ValueError("unaligned calibration batches")
        count = sum(x.shape[0]*x.shape[1] for x in batches)
        for key in group:
            cross[key].div_(count)
            del targets[key]
    return moments[group[0]], cross


@torch.inference_mode()
def convert_candidate(target, ids, asymmetric, method):
    from openbonsai.adapters import load_adapter
    from openbonsai.stages.quantize import capture_layer0_inputs, capture_layer_kwargs

    src = source()
    model = original(src)
    adapter = load_adapter(str(src), local_files_only=True)
    batches = capture_layer0_inputs(model, adapter, ids, 4, model.device)
    reference = batches
    kwargs = capture_layer_kwargs(model, adapter, ids[:4], model.device)
    signs, matrices = rotations(model.device)
    rotation = basis(model.device, model.dtype)
    tensors = {f"signs.{w}": s for w, s in signs.items()}
    changes = {}
    for i, layer in enumerate(model.model.layers):
        started = monotonic()
        targets = None
        if asymmetric:
            targets, reference = reference_outputs(layer, reference, kwargs[i])
        with ExitStack() as stack:
            for group in GROUPS:
                weights = {}
                for key in group:
                    w = layer.get_submodule(key).weight
                    weights[key] = w.float() @ matrices[w.size(1)]
                h, cross = statistics(layer, batches, kwargs[i], group, rotation, weights, targets)
                factor = inverse_factor(h)
                for key in group:
                    name = f"model.layers.{i}.{key}"
                    w = weights[key]
                    adjusted = compensate(w, h, cross[key]) if asymmetric else w
                    codes, scales = ternary_gptq(adjusted, factor)
                    if method:
                        changes[name] = refine(w, h, cross.get(key), codes, scales, method)
                    module = layer.get_submodule(key)
                    module.weight.copy_(dense(codes, scales))
                    stack.enter_context(install(module, "token", rotation))
                    for field, data in pack(codes.cpu(), scales.cpu()).items():
                        tensors[f"{name}.{field}"] = data
            batches, _ = collect(layer, batches, kwargs[i], [])
        print(target, i+1, "/ 36", round(monotonic()-started, 2), "s", flush=True)
    save_checkpoint(target, "D", tensors, src)
    return changes
