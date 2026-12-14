"""Sequential calibration using exactly the inputs consumed by the simulated linears."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from activation import basis, install, transform
from calibrated_gptq import (GROUPS, collect, inverse_factor, rotations, save_checkpoint,
                             ternary_gptq)
from calibration_data import calibration, source
from layer_analysis import original
from quantize import pack


def calibrate_layer(layer, batches, kwargs, name, mode, rotation, matrices):
    packed = {}
    handles = []

    def preprocess(x):
        return transform(x, mode, rotation)

    try:
        for group in GROUPS:
            # Observe only the first projection sharing this input. Unprocessed
            # projections still have their original weights and no input hook.
            _, moments = collect(layer, batches, kwargs, [group], preprocess)
            h = moments[group[0]]
            if name != "bonsai":
                factor = inverse_factor(h)
            for key in group:
                module = layer.get_submodule(key)
                w = module.weight
                weight = w.float() @ matrices[w.size(1)] if rotation is not None else w
                if name == "bonsai":
                    from openbonsai.core.gptq import dequantize, gptq_ternary
                    from openbonsai.formats.state import TernaryTensor

                    codes, scales = gptq_ternary(weight, h, group=128, damp=0.01)
                    scales = scales.half()
                    w.copy_(dequantize(codes, scales))
                    packed[key] = TernaryTensor(codes.cpu(), scales.cpu())
                else:
                    codes, scales = ternary_gptq(weight, factor)
                    w.copy_(codes * scales.T.repeat_interleave(32, dim=1))
                    for field, data in pack(codes.cpu(), scales.cpu()).items():
                        packed[f"{key}.{field}"] = data
                handles.append(install(module, mode, rotation))
        outputs, _ = collect(layer, batches, kwargs, [])
        return packed, outputs
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def convert(target, name, mode):
    from openbonsai.adapters import load_adapter
    from openbonsai.formats.state import TernaryState, save_state
    from openbonsai.stages.quantize import capture_layer0_inputs, capture_layer_kwargs
    from transformers import AutoModelForCausalLM

    src = source()
    ids = calibration()
    adapter = load_adapter(str(src), local_files_only=True)
    if name == "bonsai":
        model = AutoModelForCausalLM.from_pretrained(
            src, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        ).eval().cuda()
        target.mkdir()
    else:
        model = original(src)
    batches = capture_layer0_inputs(model, adapter, ids, 4, model.device)
    kwargs = capture_layer_kwargs(model, adapter, ids[:4], model.device)
    tensors = {}
    matrices = rotation = None
    if name != "C":
        signs, matrices = rotations(model.device)
        rotation = basis(model.device, model.dtype)
        if name == "D":
            tensors.update({f"signs.{w}": s for w, s in signs.items()})
    for i, layer in enumerate(model.model.layers):
        data, batches = calibrate_layer(layer, batches, kwargs[i], name, mode, rotation, matrices)
        if name == "bonsai":
            state = TernaryState({f"layers.{i}.{k}": v for k, v in data.items()},
                                 signs, 4096, 128, dict(activation=mode, damp=0.01))
            save_state(target / f"{i:04d}.safetensors", state)
        else:
            tensors.update({f"model.layers.{i}.{k}": v for k, v in data.items()})
        print("calibration", name, mode, i+1, "/ 36", flush=True)
    if name != "bonsai":
        save_checkpoint(target, name, tensors, src)


@contextmanager
def recalibrate(name, mode):
    if name == "C":
        # Keep the complete GPTQ checkpoint through readback and scoring.
        with TemporaryDirectory(dir="/dev/shm", prefix=f"C-{mode}-") as tmp:
            root = Path(tmp)
            convert(root / name, name, mode)
            yield root
    else:
        root = Path("output/activation") / mode
        root.mkdir(exist_ok=True, parents=True)
        target = root / name
        if not target.exists():
            with TemporaryDirectory(dir=root) as tmp:
                stage = Path(tmp) / name
                convert(stage, name, mode)
                stage.rename(target)
        yield root
