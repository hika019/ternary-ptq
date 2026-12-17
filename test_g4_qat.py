import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import torch
from safetensors.torch import save_file, load_file

from g4_qat import Projection, QATLinear, initialize, update


class TestQAT(unittest.TestCase):
    def test_boundary_and_restore(self):
        w = torch.tensor([[.49995, .50005, -.49995, -.50005]])
        m = QATLinear(w.round(), torch.ones(1, 1), None)
        m.z = initialize(w, m.base, m.codes)
        m.step = 7
        x = torch.tensor([[-1., 2., 1., -1.]], requires_grad=True)
        Projection.apply(x, m.scales().float(), m).sum().backward()
        self.assertEqual(x.grad.tolist(), [[0, 1, 0, -1]])
        self.assertEqual(m.u.grad.item(), 3)
        self.assertEqual(m.z.round().tolist(), [[[1, 0, -1, 0]]])
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"z.safetensors"
            save_file({"z": m.z}, path)
            self.assertTrue(torch.equal(m.z, load_file(path)["z"]))
        m.step = 8
        Projection.apply(-x, m.scales().float(), m).sum().backward()
        self.assertEqual(m.stats.tolist(), [0, 4, 4, 4])

    def test_code_lr(self):
        w = torch.zeros(1, 4)
        for lr, expected in ((.0001, 0), (.001, 1)):
            m = QATLinear(w, torch.ones(1, 1), None)
            m.step = 1
            m.code_lr = lr
            m.z = torch.full_like(w, .4995)
            update(m, -torch.ones_like(w))
            self.assertEqual(m.z.round().tolist(), [[expected]*4])
            self.assertEqual(m.u.item(), 0.)

    def test_mismatch(self):
        codes = torch.tensor([[[0, 1, -1, 0]]])
        z = initialize(torch.tensor([[2., -1., 0., .25]]), torch.ones(1, 1), codes)
        self.assertEqual(z.tolist(), [[[0, 1, -1, .25]]])
