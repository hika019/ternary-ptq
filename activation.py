"""Input-side signed Hadamard and simulated symmetric A8 for Qwen3 projections."""
from contextlib import contextmanager

import torch

from calibration_eval import NAMES
from ternary_geometry import Geometry


def absmax(x, mode):
    if mode == "fp16":
        return x
    y = x.float()
    if mode == "group128":
        if x.size(-1) % 128:
            raise ValueError("incomplete activation group")
        y = y.unflatten(-1, (-1, 128))
    elif mode != "token":
        raise ValueError(mode)
    peak = y.abs().amax(-1, keepdim=True)
    scale = torch.where(peak == 0, torch.ones_like(peak), peak / 127)
    codes = (y / scale).round_().clamp_(-127, 127).to(torch.int8)
    return (codes.float() * scale).reshape_as(x).to(x.dtype)


def transform(x, mode, rotation):
    if rotation is not None:
        signs, h = rotation
        x = ((x * signs[x.size(-1)]).reshape(-1, h.size(0)) @ h).reshape_as(x)
    return absmax(x, mode)


def basis(device, dtype, geometry=Geometry()):
    from openbonsai.core.hadamard import hadamard_matrix

    return ({w: geometry.signs(w).to(device, dtype) for w in geometry.widths},
            hadamard_matrix(geometry.block, device).to(dtype))


def install(module, mode, rotation):
    def apply(mod, args):
        return (transform(args[0], mode, rotation), *args[1:])
    return module.register_forward_pre_hook(apply)


@contextmanager
def inputs(model, mode, rotation, names=NAMES):
    handles = []
    try:
        if rotation is not None or mode != "fp16":
            for name in sorted(names):
                handles.append(install(model.get_submodule(name), mode, rotation))
        yield
    finally:
        for handle in handles:
            handle.remove()


def parity():
    from openbonsai.core.hadamard import hadamard_matrix, rotation_matrix, seeded_signs

    signs = seeded_signs(32, 32)
    r = rotation_matrix(signs, 16)
    rng = torch.Generator().manual_seed(42)
    x = torch.randn(2, 7, 32, generator=rng)
    w = torch.randint(-1, 2, (12, 32), generator=rng) * torch.rand(12, 1, generator=rng)
    old = x @ (w @ r.T).T
    new = transform(x, "fp16", ({32: signs}, hadamard_matrix(16))) @ w.T
    torch.testing.assert_close(new, old, rtol=1e-5, atol=1e-5)
    return (new - old).abs().max().item()
