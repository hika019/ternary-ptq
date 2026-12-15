import importlib.util
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from activation import basis, transform
from calibrated_gptq import inverse_factor, ternary_gptq
from evaluate import restore
from quantize import pack
from ternary_geometry import BLOCKS, GROUPS, Geometry
from training_free import dense, refine


class GeometryTests(unittest.TestCase):
    def test_group_roundtrip(self):
        rng = torch.Generator().manual_seed(2)
        w = torch.randn(8, 256, generator=rng)
        w[0] = 0
        x = torch.randn(320, 256, generator=rng)
        h = x.T @ x / len(x)
        factor = inverse_factor(h)
        with TemporaryDirectory() as tmp:
            for group in GROUPS:
                with self.subTest(group=group):
                    codes, scales = ternary_gptq(w, factor, group)
                    before = (x @ (w-dense(codes, scales)).T).square().mean()
                    refine(w, h, None, codes, scales, "joint")
                    expected = dense(codes, scales)
                    self.assertLessEqual((x @ (w-expected).T).square().mean(), before)
                    self.assertEqual(scales.shape, (256 // group, 8))
                    self.assertEqual(codes[0].count_nonzero(), 0)
                    path = Path(tmp) / f"{group}.safetensors"
                    tensors = pack(codes, scales, group)
                    save_file({"w."+k: t for k, t in tensors.items()}, path)
                    with safe_open(path, framework="pt") as reader:
                        actual = restore(reader, "w", 1, group)
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                        with self.assertRaises(ValueError):
                            restore(reader, "w", 1, 32 if group != 32 else 16)

    def test_metadata(self):
        self.assertEqual(Geometry().metadata("rev"), dict(revision="rev", block="4096", group="32"))
        with self.assertRaises(ValueError):
            Geometry(32, 3)

    @unittest.skipUnless(importlib.util.find_spec("openbonsai"), "requires OpenBonsai")
    def test_rotation_blocks_and_seeds(self):
        from openbonsai.core.hadamard import rotate
        x = torch.randn(2, 4096, generator=torch.Generator().manual_seed(42))
        for block in BLOCKS:
            geometry = Geometry(block)
            actual = transform(x, "fp16", basis("cpu", x.dtype, geometry))
            expected = rotate(x, geometry.signs(4096), block)
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_recompute(self):
        from training_free import robust_factors
        events = []
        h, lower, upper = robust_factors(torch.tensor([[1., 2.], [2., 1.]]),
                                         lambda: torch.eye(2).double(), events, Geometry(32), "down")
        self.assertEqual([e["attempt"] for e in events], ["fp32", "fp64"])
        self.assertEqual(events[0]["stage"], "damped moment")
        self.assertAlmostEqual(events[0]["damping"], .01)
        self.assertEqual(lower.dtype, torch.float64)
        torch.testing.assert_close(upper, inverse_factor(h))

    def test_pass_threshold(self):
        from step26_eval import choose_passes
        for winner in (1, 2, 4, 8):
            seen = []

            def evaluate(n, g):
                seen.append(n)
                return dict(ppl=10*1.01 if n == winner else 10.11)

            self.assertEqual(choose_passes(evaluate, 10), winner)
            self.assertEqual(seen, [n for n in (1, 2, 4) if n <= winner])

    def test_combinations(self):
        from step26_eval import search
        seen = []

        def evaluate(g):
            self.assertNotIn(g, seen)
            seen.append(g)
            return dict(ppl=g.group + g.block)

        self.assertEqual(search(evaluate), ["g32_b32", "g4_b32"])
        self.assertEqual(len(seen), 14)
