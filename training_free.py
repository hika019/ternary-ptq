"""Asymmetric output targets and iterative ternary refinement for D."""
from contextlib import ExitStack
from time import monotonic

import torch

from activation import basis, install, transform
from calibrated_gptq import GROUPS, collect, factors, rotations, save_checkpoint, ternary_gptq
from calibration_data import source
from layer_analysis import original
from quantize import pack
from ternary_geometry import Geometry


def compensate(weight, h, cross, alpha=1.0):
    system = h.clone()
    system.diagonal().add_(0.01 * h.diagonal().mean().clamp_min(1e-20))
    correction = torch.cholesky_solve(cross, torch.linalg.cholesky(system)).T
    return weight + alpha * correction


def dense(codes, scales):
    return codes.float() * scales.T.float().repeat_interleave(codes.size(1) // scales.size(0), dim=1)


def optimal(a, b, fallback):
    # Quadratic a*s² - 2*b*s. Compare the actual positive binary16 value.
    value = (b / a).clamp(2**-24, 65504).half().float()
    return torch.where(a > 0, value, fallback)


def sweep(codes, scales, h, target, search):
    """Block coordinate descent. target is Y.T @ X / N, including other groups."""
    q = dense(codes, scales)
    residual = target - q @ h
    choices = q.new_tensor([-1, 0, 1])
    group = q.size(1) // scales.size(0)
    if search == "joint81":
        if group != 4:
            raise ValueError("joint81 requires G4")
        candidates = torch.cartesian_prod(*([choices] * 4))
    for start in range(0, q.size(1), group):
        end = start + group
        block = slice(start, end)
        g = h[block, block].contiguous()
        old = q[:, block]
        p = residual[:, block] + old @ g
        c = codes[:, block].float()
        s = scales[start // group].float()
        a = ((c @ g) * c).sum(1)
        b = (p * c).sum(1)
        best = optimal(a, b, s)
        s = torch.where((best - s) * ((best + s) * a - 2*b) < 0, best, s)
        if search == "joint81":
            aa = ((candidates @ g) * candidates).sum(1)
            bb = p @ candidates.T
            t = optimal(aa, bb, scales[start // group].float()[:, None])
            index = (t * (aa * t - 2 * bb)).argmin(1)
            c = candidates[index]
            s = t.gather(1, index[:, None])[:, 0]
        elif search:
            for j in range(group):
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
        scales[start // group] = torch.where(keep, s, scales[start // group])
        if end < q.size(1):
            residual[:, end:].addmm_(diff * keep[:, None], h[block, end:], alpha=-1)


def check_update(prior_codes, prior_scales, codes, scales, h, target, label, events):
    """Reject an offending output row as a unit, including its FP16 scales."""
    old = dense(prior_codes, prior_scales)
    new = dense(codes, scales)
    delta = ((new-old) * ((new+old) @ h - 2*target)).sum(1)
    if not delta.isfinite().all():
        raise FloatingPointError(f"nonfinite output error: {label}")
    # Keep the original diagnostic threshold so already verified passes do
    # not change. On failure discard every positive row in that update.
    if delta.max() > 1e-5:
        bad = delta > 0
        event = dict(update=label, max_delta=delta.max().item(), rows=bad.sum().item())
        print("rejected row updates", event, flush=True)
        if events is not None:
            events.append(event)
        codes[bad] = prior_codes[bad]
        scales[:, bad] = prior_scales[:, bad]
        restored = dense(codes, scales)
        delta = ((restored-old) * ((restored+old) @ h - 2*target)).sum(1)
        if not delta.isfinite().all() or delta.max() > 1e-5:
            raise ValueError(f"output error after rollback: {label}")
    return delta.mean().item()


def refine(weight, h, cross, codes, scales, method, *, passes=1, history=None,
           name="matrix", events=None):
    # Omit the constant mean squared target norm. Differences are exact MSE
    # differences up to floating point arithmetic, with no damping penalty.
    target = weight @ h
    if cross is not None:
        target.add_(cross.T)
    initial = codes.clone(), scales.clone()
    sweep(codes, scales, h, target, False)
    if method in ("joint", "joint81"):
        for index in range(passes):
            if history is not None:
                prior = codes.clone(), scales.clone()
            sweep(codes, scales, h, target, method)
            if history is not None:
                history.append(check_update(*prior, codes, scales, h, target,
                                            f"{name} pass {index+1}", events))
    return check_update(*initial, codes, scales, h, target, f"{name} overall", events)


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


def statistics(layer, batches, kwargs, group, rotation, weights, targets, *, observed=None):
    cross = {}
    index = 0

    def observe(x):
        nonlocal index
        xq = transform(x, "token", rotation)
        if observed is not None:
            observed.append(xq)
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


def output_mse(xs, ys, weights):
    totals = torch.zeros(3, dtype=torch.float64, device=xs[0].device)
    count = 0
    for x, y in zip(xs, ys, strict=True):
        z = x.flatten(0, 1).float()
        goal = y.flatten(0, 1).float()
        for i, w in enumerate(weights):
            totals[i] += (z @ w.float().T - goal).square().sum(dtype=torch.float64)
        count += goal.numel()
    return dict(zip(("before", "corrected", "ternary"), (totals/count).tolist(), strict=True))


def robust_factors(h, recompute, events, geometry, label):
    for attempt in ("fp32", "fp64", "fp64_recomputed"):
        if attempt == "fp64":
            h = h.double()
        if attempt == "fp64_recomputed":
            h = recompute()
        try:
            lower, upper = factors(h)
            return h.float(), lower, upper.float()
        except (torch.linalg.LinAlgError, ValueError) as exc:
            details = getattr(exc, "details", dict(stage="moment", damping=None,
                                                   finite=h.isfinite().all().item()))
            event = dict(matrix=label, group=geometry.group, block=geometry.block,
                         attempt=attempt, error=str(exc), **details)
            events.append(event)
            print("factor failure", event, flush=True)
            if attempt == "fp64_recomputed" or not details["finite"]:
                raise


@torch.inference_mode()
def convert_candidate(target, ids, asymmetric, method, *, alpha=1.0, passes=1,
                      weighted=False, local=False, heldout=None, diagnostics=None,
                      geometry=Geometry(), src=None):
    from openbonsai.adapters import load_adapter
    from openbonsai.stages.quantize import capture_layer0_inputs, capture_layer_kwargs

    src = src or source()
    model = original(src)
    adapter = load_adapter(str(src), local_files_only=True)
    batches = capture_layer0_inputs(model, adapter, ids, 4, model.device)
    if local and not asymmetric:
        raise ValueError("block-local targets require compensation")
    if heldout is not None:
        if not local or diagnostics is None:
            raise ValueError("held-out probes require block-local targets and diagnostics")
        probe = capture_layer0_inputs(model, adapter, heldout, 4, model.device)
    reference = batches
    kwargs = capture_layer_kwargs(model, adapter, ids[:4], model.device)
    signs, matrices = rotations(model.device, geometry)
    rotation = basis(model.device, model.dtype, geometry)
    tensors = {f"signs.{w}": s for w, s in signs.items()}
    changes = {}
    for i, layer in enumerate(model.model.layers):
        if method == "joint81" and i == 0:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        started = monotonic()
        targets = None
        if asymmetric:
            targets, reference = reference_outputs(layer, batches if local else reference, kwargs[i])
        probing = heldout is not None and i in (0, 18, 35)
        if probing:
            extra, _ = reference_outputs(layer, probe, kwargs[i])
        with ExitStack() as stack:
            for group in GROUPS:
                weights = {}
                for key in group:
                    w = layer.get_submodule(key).weight
                    weights[key] = w.float() @ matrices[w.size(1)]
                inspect = probing and group[0] in ("self_attn.o_proj", "mlp.down_proj")
                observed = [] if inspect else None
                if inspect:
                    goal = targets[group[0]]
                    unseen = []
                    def capture(mod, args):
                        unseen.append(transform(args[0], "token", rotation))
                    with layer.get_submodule(group[0]).register_forward_pre_hook(capture):
                        collect(layer, probe, kwargs[i], [])
                h, cross = statistics(layer, batches, kwargs[i], group, rotation, weights, targets,
                                      observed=observed)
                def recompute():
                    _, moments = collect(layer, batches, kwargs[i], [group],
                                         lambda x: transform(x, "token", rotation),
                                         dtype=torch.float64)
                    return moments[group[0]]

                failures = diagnostics.setdefault("factor_failures", []) if diagnostics is not None else []
                h, lower, factor = robust_factors(h, recompute, failures, geometry,
                                                  f"model.layers.{i}.{group[0]}")
                for key in group:
                    name = f"model.layers.{i}.{key}"
                    w = weights[key]
                    adjusted = w
                    if asymmetric:
                        correction = torch.cholesky_solve(cross[key].to(lower.dtype), lower).T
                        adjusted = w + alpha * correction.float()
                        del correction
                    codes, scales = ternary_gptq(adjusted, factor, geometry.group,
                                                 importance=h.diagonal() if weighted else None)
                    if method:
                        history = events = None
                        if diagnostics is not None:
                            history = diagnostics.setdefault("passes", {}).setdefault(name, [])
                            events = diagnostics.setdefault("rejected_updates", [])
                        changes[name] = refine(w, h, cross.get(key), codes, scales, method,
                                               passes=passes, history=history, name=name, events=events)
                    if inspect:
                        versions = (w, adjusted, dense(codes, scales))
                        diagnostics.setdefault("probes", {})[name] = dict(
                            train=output_mse(observed, goal, versions),
                            heldout=output_mse(unseen, extra[key], versions))
                        del goal, unseen, versions
                    module = layer.get_submodule(key)
                    module.weight.copy_(dense(codes, scales))
                    stack.enter_context(install(module, "token", rotation))
                    for field, data in pack(codes.cpu(), scales.cpu(), geometry.group).items():
                        tensors[f"{name}.{field}"] = data
            if heldout is not None:
                probe, _ = collect(layer, probe, kwargs[i], [])
            batches, _ = collect(layer, batches, kwargs[i], [])
        if method == "joint81" and i == 0:
            torch.cuda.synchronize()
            seconds = monotonic() - started
            profile = dict(seconds=seconds, estimated_seconds=len(model.model.layers)*seconds,
                           peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                           peak_reserved_bytes=torch.cuda.max_memory_reserved())
            print(profile, flush=True)
            if diagnostics is not None:
                diagnostics["first_layer"] = profile
        print(target, i+1, "/", len(model.model.layers), round(monotonic()-started, 2), "s", flush=True)
    save_checkpoint(target, "D", tensors, src, geometry)
    return changes
