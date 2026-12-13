import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from calibrated_gptq import GROUPS, inverse_factor, process_layer, ternary_gptq
from calibration_data import sample_windows
from calibration_eval import check_reference
from evaluate import restore
from quantize import quantize


class CalibrationTests(unittest.TestCase):
    def test_reference_comparison(self):
        raw = dict(ppl=8.5, loss=2.14, kl=0.0, top1=1.0, matches=100)
        saved = dict(raw, ratio=1.0)
        check_reference(raw, saved)
        with self.assertRaises(ValueError):
            check_reference(dict(raw, matches=99), saved)
        with self.assertRaises(ValueError):
            check_reference(raw, dict(saved, ratio=1.1))

    def test_windows(self):
        ids = list(range(101))
        starts, x = sample_windows(ids, count=10, length=10)
        self.assertEqual(sorted(starts), list(range(0, 100, 10)))
        self.assertEqual(starts, sample_windows(ids, count=10, length=10)[0])
        self.assertEqual(x[:, 0].tolist(), starts)
        self.assertEqual(x.flatten().unique().numel(), 100)

    def test_diagonal_and_zero(self):
        w = torch.randn(8, 64, generator=torch.Generator().manual_seed(2))
        w[0] = 0
        codes, scales = ternary_gptq(w, inverse_factor(torch.zeros(64, 64)))
        expected, s = quantize(w, "exact")
        self.assertTrue(torch.equal(codes, expected))
        self.assertTrue(torch.equal(scales, s))
        self.assertTrue((scales[:, 0] == 1).all())

    def test_feedback_across_groups(self):
        weight = torch.ones(1, 64)
        weight[0, 31:33] = torch.tensor([0.4, 0.3])
        h = torch.eye(64)
        h[31, 32] = h[32, 31] = 0.9
        base, _ = ternary_gptq(weight, torch.eye(64))
        codes, _ = ternary_gptq(weight, inverse_factor(h))
        self.assertEqual(base[0, 32], 0)
        self.assertEqual(codes[0, 32], 1)

    def test_scale_underflow(self):
        with self.assertRaises(ValueError):
            ternary_gptq(torch.full((8, 32), 1e-10), torch.eye(32))

    @torch.inference_mode()
    def test_prefix(self):
        class Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = torch.nn.Module()
                self.mlp = torch.nn.Module()
                for group in GROUPS:
                    for name in group:
                        parent, child = name.split(".")
                        setattr(getattr(self, parent), child, torch.nn.Linear(32, 32, bias=False))

            def forward(self, x):
                for group in GROUPS:
                    x = sum(self.get_submodule(name)(x) for name in group)
                return x

        torch.manual_seed(5)
        layer = Layer()
        x = torch.randn(2, 64, 32)
        rotated_layer = copy.deepcopy(layer)
        identity_layer = copy.deepcopy(layer)
        ref = layer(x)
        b, original = process_layer(layer, [x], {}, "B")
        self.assertTrue(torch.equal(original[0], ref))
        self.assertTrue(torch.equal(layer(x), ref))
        c, sequential = process_layer(layer, [x], {}, "C")
        self.assertTrue(torch.equal(layer(x), sequential[0]))
        self.assertTrue(torch.equal(b["self_attn.q_proj.qweight"], c["self_attn.q_proj.qweight"]))
        self.assertFalse(torch.equal(b["self_attn.o_proj.qweight"], c["self_attn.o_proj.qweight"]))

        identity, _ = process_layer(identity_layer, [x], {}, "D", {32: torch.eye(32)})
        self.assertTrue(all(torch.equal(t, identity[k]) for k, t in c.items()))

        # Signed, non-symmetric Hadamard catches a missing transpose on readback.
        rotation = torch.ones(1, 1)
        for _ in range(5):
            rotation = torch.kron(rotation, torch.tensor([[1., 1.], [1., -1.]]))
        rotation /= 32 ** 0.5
        rotation[::2] *= -1
        d, outputs = process_layer(rotated_layer, [x], {}, "D", {32: rotation})
        self.assertTrue(torch.equal(outputs[0], rotated_layer(x)))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "rotated.safetensors"
            save_file(d, path)
            with safe_open(path, framework="pt") as f:
                for group in GROUPS:
                    for name in group:
                        deq = restore(f, name, limit=1)
                        live = rotated_layer.get_submodule(name).weight
                        torch.testing.assert_close(live, deq @ rotation.T)
                        torch.testing.assert_close(x @ live.T, (x @ rotation) @ deq.T)
