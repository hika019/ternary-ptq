import unittest

import torch

from g4_kd import ORDER, ScaleLinear, coefficient


class DistillationTest(unittest.TestCase):
    def test_order_and_schedule(self):
        self.assertEqual(sorted(ORDER), list(range(128)))
        self.assertEqual(ORDER[:8], [0, 32, 64, 96, 97, 65, 33, 1])
        for name in ("KD2", "KD3"):
            self.assertAlmostEqual(sum(coefficient(name, i) for i in range(1, 129)), 64)
        self.assertEqual(coefficient("KD3", 1), 0)
        self.assertEqual(coefficient("KD3", 128), 1)

    def test_ste_and_fixed_codes(self):
        weight = torch.tensor([[2., -2., 0., 2.]], dtype=torch.float16)
        layer = ScaleLinear(weight, torch.tensor([[2.]], dtype=torch.float16), None)
        x = torch.ones_like(weight, requires_grad=True)
        y = layer(x)
        self.assertEqual(y.item(), 2)
        y.backward()
        self.assertTrue(torch.equal(x.grad, weight))
        self.assertEqual(layer.u.grad.item(), 2)
        self.assertEqual(list(dict(layer.named_parameters())), ["u"])
