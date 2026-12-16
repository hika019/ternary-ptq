import itertools
import unittest

import torch

from training_free import dense, sweep


class SearchTest(unittest.TestCase):
    def test_reference(self):
        x = torch.eye(8)
        x[0, 4] = .5
        x[2, 3] = -.25
        y = torch.tensor([[.73, -.66, .01, .71, .23, .01, -.28, 0],
                          [0.]*8, [.3333, 0, 0, 0, 0, 0, 0, 0]])
        codes = torch.ones_like(y, dtype=torch.int8)
        scales = torch.ones(2, 3, dtype=torch.float16)
        expected = dense(codes, scales)
        for start in (0, 4):
            block = slice(start, start+4)
            for row in range(3):
                best = (expected[row] @ x - y[row]).square().sum()
                fixed = expected[row].clone()
                fixed[block] = 0
                for pattern in itertools.product((-1., 0., 1.), repeat=4):
                    c = torch.tensor(pattern)
                    v = c @ x[block]
                    scale = 1.
                    if v.any():
                        scale = (((y[row]-fixed @ x) @ v)/(v @ v)).clamp(2**-24, 65504).half()
                    trial = fixed.clone()
                    trial[block] = c * scale
                    error = (trial @ x - y[row]).square().sum()
                    if error < best:
                        best = error
                        expected[row] = trial
        sweep(codes, scales, x @ x.T, y @ x.T, "joint81")
        self.assertTrue(torch.equal(dense(codes, scales), expected))

    def test_rounding(self):
        codes = torch.zeros(1, 4, dtype=torch.int8)
        scales = torch.ones(1, 1, dtype=torch.float16)
        sweep(codes, scales, torch.eye(4), torch.tensor([[.3333, 0, 0, 0]]), "joint81")
        self.assertEqual(scales.item(), torch.tensor(.3333).half().item())

    def test_zero(self):
        codes = torch.ones(1, 4, dtype=torch.int8)
        scales = torch.tensor([[.25]], dtype=torch.float16)
        sweep(codes, scales, torch.eye(4), torch.zeros(1, 4), "joint81")
        self.assertFalse(codes.any())
        self.assertEqual(scales.item(), .25)

    def test_tie(self):
        codes = torch.ones(1, 4, dtype=torch.int8)
        scales = torch.tensor([[.5]], dtype=torch.float16)
        sweep(codes, scales, torch.zeros(4, 4), torch.zeros(1, 4), "joint81")
        self.assertTrue((codes == 1).all())
        self.assertEqual(scales.item(), .5)
