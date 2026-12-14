import importlib.util
import unittest

import torch

from activation import absmax, parity, transform
from activation_calibration import calibrate_layer
from calibrated_gptq import GROUPS, collect


class ActivationTests(unittest.TestCase):
    def test_dynamic_scales(self):
        x = torch.zeros(2, 3, 256, dtype=torch.float16)
        x[0, 1, :5] = torch.tensor([127, -127, 0.5, 1.5, -2.5])
        x[0, 1, 128] = 0.25
        x[1, 0, 0] = 0.125
        for mode in ("token", "group128"):
            result = absmax(x, mode)
            self.assertEqual(result.dtype, x.dtype)
            self.assertEqual(result[0, 1, :5].tolist(), [127, -127, 0, 2, -2])
            self.assertEqual(result[0, 1, 128], 0.25 if mode == "group128" else 0)
            self.assertEqual(result[1, 0, 0], 0.125)
            self.assertEqual(result[:, 2].count_nonzero(), 0)
        with self.assertRaises(ValueError):
            absmax(x[..., :129], "group128")

    @unittest.skipUnless(importlib.util.find_spec("openbonsai"), "requires OpenBonsai")
    def test_rotation(self):
        self.assertLess(parity(), 1e-5)

    def test_order_and_moment(self):
        x = torch.tensor([[[127., 0.4], [1., 2.]]])
        h = torch.tensor([[1., 1.], [1., -1.]]) / 2**0.5
        rotation = ({2: torch.tensor([-1., 1.])}, h)
        expected = absmax((x * rotation[0][2]) @ h, "token")
        layer = torch.nn.Sequential(torch.nn.Identity())
        out, moments = collect(layer, [x], {}, [["0"]], lambda y: transform(y, "token", rotation))
        torch.testing.assert_close(out[0], x)
        torch.testing.assert_close(moments["0"], expected[0].T @ expected[0] / 2)

    @torch.inference_mode()
    def test_sequential(self):
        class Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = torch.nn.Module()
                self.mlp = torch.nn.Module()
                for group in GROUPS:
                    for key in group:
                        parent, child = key.split(".")
                        setattr(getattr(self, parent), child, torch.nn.Linear(128, 128, bias=False))

            def forward(self, x, simulate=False):
                for group in GROUPS:
                    if simulate:
                        x = absmax(x, "token")
                    x = sum(self.get_submodule(k)(x) for k in group)
                return x

        torch.manual_seed(123)
        x = torch.randn(2, 80, 128)
        for name in ("C", "D", "bonsai"):
            if name == "bonsai" and not importlib.util.find_spec("openbonsai"):
                continue
            layer = Layer()
            r = None if name == "C" else ({128: torch.ones(128)}, torch.eye(128))
            data, out = calibrate_layer(layer, [x], {}, name, "token", r, {128: torch.eye(128)})
            self.assertEqual(len(data), 7 if name == "bonsai" else 28)
            torch.testing.assert_close(out[0], layer(x, simulate=True))
            self.assertFalse(torch.equal(out[0], layer(x)))
