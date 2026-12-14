import unittest

import torch

from activation import transform
from calibrated_gptq import inverse_factor, ternary_gptq
from training_free import compensate, dense, refine, statistics, sweep


class TrainingFreeTests(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(19)
        self.x = torch.randn(192, 64, generator=g)
        self.w = torch.randn(8, 64, generator=g)
        self.h = self.x.T @ self.x / len(self.x)

    def test_zero_cross_matches_D(self):
        adjusted = compensate(self.w, self.h, torch.zeros_like(self.w.T))
        self.assertTrue(torch.equal(adjusted, self.w))
        factor = inverse_factor(self.h)
        for a, b in zip(ternary_gptq(self.w, factor), ternary_gptq(adjusted, factor)):
            self.assertTrue(torch.equal(a, b))

    def test_alignment_and_solve(self):
        layer = torch.nn.Sequential(torch.nn.Linear(64, 8, bias=False))
        batches = self.x.reshape(3, 2, 32, 64).unbind()
        y = self.x @ (self.w + 0.1).T
        targets = {"0": list(y.reshape(3, 2, 32, 8).unbind())}
        h, cross = statistics(layer, batches, {}, ["0"], None, {"0": self.w}, targets)
        z = transform(self.x, "token", None)
        torch.testing.assert_close(h, z.T @ z / len(z))
        torch.testing.assert_close(cross["0"], z.T @ (y-z @ self.w.T) / len(z))
        adjusted = compensate(self.w, h, cross["0"])
        lhs = h + torch.eye(64) * 0.01 * h.diagonal().mean()
        torch.testing.assert_close(lhs @ (adjusted-self.w).T, cross["0"])

    def test_refine_full_output_error(self):
        y = self.x @ (self.w + 0.1).T
        cross = self.x.T @ (y-self.x @ self.w.T) / len(self.x)
        codes, scales = ternary_gptq(self.w, inverse_factor(self.h))
        frozen = codes.clone()

        def error():
            return (y-self.x @ dense(codes, scales).T).square().mean(0)
        for method in ("scale", "joint"):
            before = error()
            change = refine(self.w, self.h, cross, codes, scales, method)
            self.assertTrue((error() <= before + 1e-5).all())
            self.assertLess(change, 0)
            self.assertAlmostEqual((error()-before).mean().item(), change, places=4)
            self.assertEqual(torch.equal(codes, frozen), method == "scale")
            self.assertTrue((codes.abs() <= 1).all())
            self.assertTrue(((scales > 0) & scales.isfinite()).all())

    def test_silent_group(self):
        c = torch.zeros_like(self.w, dtype=torch.int8)
        s = torch.ones(2, 8, dtype=torch.float16)
        sweep(c, s, torch.zeros_like(self.h), torch.zeros_like(self.w), True)
        self.assertEqual(c.count_nonzero(), 0)
        self.assertTrue((s == 1).all())
