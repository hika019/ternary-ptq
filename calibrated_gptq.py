"""Qwen3-8B ternary GPTQ with original (B) or sequential (C/D) activations."""
import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file

from ternary_geometry import Geometry
from calibration_data import ROOT, calibration, source
from layer_analysis import original, save
from quantize import FILES, PROJECTIONS, pack, quantize, source_tensors

GROUPS = (PROJECTIONS[:3], PROJECTIONS[3:4], PROJECTIONS[4:6], PROJECTIONS[6:])


def inverse_factor(moment):
    return factors(moment.float())[1]


def factors(moment):
    h = moment.clone()
    if not torch.isfinite(h).all() or (h.diagonal() < 0).any():
        raise ValueError("invalid second moment")
    # A fully silent input has no information for compensation.
    damping = 0.01 * h.diagonal().mean().clamp_min(1e-20)
    h.diagonal().add_(damping)
    stage = "damped moment"
    try:
        lower = torch.linalg.cholesky(h)
        stage = "inverse"
        h = torch.cholesky_inverse(lower)
        upper = torch.linalg.cholesky(h, upper=True)
    except torch.linalg.LinAlgError as exc:
        exc.details = dict(stage=stage, damping=damping.item(), finite=h.isfinite().all().item())
        raise
    return lower, upper


def weighted_scale(block, importance):
    # A positive column weight changes the fitted mean but not the cutoff s/2.
    # Therefore the active set is a prefix ordered by descending magnitude.
    values, indices = block.abs().sort(dim=1, descending=True)
    weights = torch.where(importance.any(), importance, torch.ones_like(importance))
    ordered = weights[indices]
    mass = ordered.cumsum(1)
    sums = (ordered * values).cumsum(1)
    safe = torch.where(mass > 0, mass, torch.ones_like(mass))
    best = (sums.square() / safe).argmax(1, keepdim=True)
    return (sums.gather(1, best) / safe.gather(1, best)).flatten()


def ternary_gptq(weight, factor, group=32, *, importance=None):
    rows, width = weight.shape
    if group <= 0 or width % group or factor.shape != (width, width) or not torch.isfinite(weight).all():
        raise ValueError("invalid GPTQ input")
    if importance is not None and (importance.shape != (width,) or not importance.isfinite().all()
                                   or (importance < 0).any()):
        raise ValueError("invalid input importance")
    work = weight.float().clone()
    codes = torch.empty_like(weight, dtype=torch.int8)
    scales = torch.empty(width // group, rows, dtype=torch.float16, device=work.device)
    sizes = torch.arange(1, group + 1, device=work.device)
    for start in range(0, width, group):
        end = start + group
        block = work[:, start:end].contiguous()
        # Exact least-squares scale on the block after all earlier corrections.
        if importance is None:
            sums = block.abs().sort(dim=1, descending=True).values.cumsum(1)
            best = (sums.square() / sizes).argmax(1, keepdim=True)
            scale = (sums.gather(1, best) / (best + 1)).flatten()
        else:
            scale = weighted_scale(block, importance[start:end])
        scales[start // group] = torch.where(scale == 0, 1, scale)
        scale = scales[start // group].float()
        errors = torch.empty_like(block)
        for j in range(group):
            i = start + j
            col = block[:, j]
            code = col.sign() * (col.abs() > scale / 2)
            codes[:, i] = code
            errors[:, j] = (col - code * scale) / factor[i, i]
            block[:, j+1:] -= errors[:, j, None] * factor[i, i+1:end]
        if end < width:
            work[:, end:] -= errors @ factor[start:end, end:]
    if not (torch.isfinite(scales) & (scales > 0)).all():
        raise ValueError("invalid FP16 scale")
    return codes, scales


def collect(layer, batches, kwargs, groups, preprocess=None, *, dtype=torch.float32):
    """Only one hook is needed per set of projections sharing an input."""
    moments = {}
    handles = []

    def hook(name):
        def accumulate(module, args):
            x = args[0] if preprocess is None else preprocess(args[0])
            x = x.flatten(0, 1).to(dtype)
            if name in moments:
                moments[name].addmm_(x.T, x)
            else:
                moments[name] = x.T @ x
        return accumulate

    try:
        for group in groups:
            mod = layer.get_submodule(group[0])
            handles.append(mod.register_forward_pre_hook(hook(group[0])))
        outputs = []
        for x in batches:
            out = layer(x, **kwargs)
            outputs.append(out[0] if isinstance(out, tuple) else out)
    finally:
        for handle in handles:
            handle.remove()
    count = sum(x.shape[0] * x.shape[1] for x in batches)
    return outputs, {k: v.div_(count) for k, v in moments.items()}


def rotations(device, geometry=Geometry()):
    from openbonsai.core.hadamard import rotation_matrix, seeded_signs

    signs = {w: seeded_signs(w, w) for w in geometry.widths}
    return signs, {w: rotation_matrix(s, geometry.block, device) for w, s in signs.items()}


def process_layer(layer, batches, kwargs, mode, matrices=None):
    packed = {}
    if mode == "B":
        outputs, moments = collect(layer, batches, kwargs, GROUPS)
    for group in GROUPS:
        if mode in ("C", "D"):
            _, moments = collect(layer, batches, kwargs, [group])
        moment = moments.pop(group[0])
        rotation = matrices[moment.size(0)] if mode == "D" else None
        if rotation is not None:
            moment = rotation.T @ moment @ rotation
        factor = inverse_factor(moment)
        for name in group:
            w = layer.get_submodule(name).weight
            rotated = w.float() @ rotation if rotation is not None else w
            codes, scales = ternary_gptq(rotated, factor)
            if mode in ("C", "D"):
                deq = codes * scales.T.repeat_interleave(32, dim=1)
                w.copy_(deq.float() @ rotation.T if rotation is not None else deq)
            for field, data in pack(codes.cpu(), scales.cpu()).items():
                packed[f"{name}.{field}"] = data
    if mode in ("C", "D"):
        outputs, _ = collect(layer, batches, kwargs, [])
    return packed, outputs


@torch.inference_mode()
def convert(mode):
    from openbonsai.adapters import load_adapter
    from openbonsai.stages.quantize import capture_layer_kwargs, capture_layer0_inputs

    target = ROOT / mode
    if target.exists():
        raise FileExistsError(target)
    src = source()
    if mode == "A":
        tensors = {}
        with source_tensors(src) as weights:
            for i in range(36):
                for proj in PROJECTIONS:
                    name = f"model.layers.{i}.{proj}"
                    key = name + ".weight"
                    fields = pack(*quantize(weights[key].get_tensor(key), "exact"))
                    tensors.update({f"{name}.{k}": v for k, v in fields.items()})
                print(mode, "completed", i + 1, flush=True)
    else:
        model = original(src)
        ids = calibration()
        adapter = load_adapter(str(src), local_files_only=True)
        batches = capture_layer0_inputs(model, adapter, ids, 4, model.device)
        kwargs = capture_layer_kwargs(model, adapter, ids[:4], model.device)
        tensors = {}
        matrices = None
        if mode == "D":
            signs, matrices = rotations(model.device)
            tensors.update({f"signs.{width}": v for width, v in signs.items()})
        for i, layer in enumerate(model.model.layers):
            data, batches = process_layer(layer, batches, kwargs[i], mode, matrices)
            tensors.update({f"model.layers.{i}.{k}": v for k, v in data.items()})
            print(mode, "completed", i + 1, flush=True)

    save_checkpoint(target, mode, tensors, src)


def save_checkpoint(target, mode, tensors, src, geometry=Geometry()):
    with TemporaryDirectory(dir=target.parent) as tmp, source_tensors(src) as weights:
        stage = Path(tmp)
        if mode == "D":
            # An overlay on the pinned original. No vLLM config for rotated weights.
            save_file(tensors, stage / "rotated.safetensors",
                      metadata=geometry.metadata(src.name))
            stage.rename(target)
            return
        for name in FILES:
            shutil.copyfile(src / name, stage / name)
        config = json.loads((src / "config.json").read_text())
        config["quantization_config"] = dict(quant_method="gptq", bits=4, group_size=32,
                                             sym=True, desc_act=False, checkpoint_format="gptq",
                                             lm_head=False)
        save(stage / "config.json", config)
        for k, f in weights.items():
            if k.removesuffix(".weight") + ".qweight" not in tensors:
                tensors[k] = f.get_tensor(k)
        save_file(tensors, stage / "model.safetensors", metadata={"format": "pt"})
        stage.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("A", "B", "C", "D"))
    convert(parser.parse_args().mode)
