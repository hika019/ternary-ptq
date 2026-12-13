import math
import unittest
from types import SimpleNamespace

import torch

from evaluate import evaluate, restore, scores, windows
from quantize import pack, quantize


class ComparisonTests(unittest.TestCase):
    def test_int4(self):
        weight = torch.zeros(8, 64)
        weight[:, :8] = torch.tensor([-14., -9., -3., 0., 1., 4., 13., 14.])
        q, s = quantize(weight, "int4")
        self.assertEqual(q[0, :8].tolist(), [-7, -4, -2, 0, 0, 2, 6, 7])
        self.assertEqual(s[:, 0].tolist(), [2, 1])
        saved = pack(q, s)
        reader = SimpleNamespace(get_tensor=lambda key: saved[key.split(".")[-1]])
        restored = restore(reader, "proj")
        torch.testing.assert_close(restored, 2 * q.float())

    def test_windows(self):
        for n in (1, 2, 2047, 2048, 2049, 3072, 3073, 5000, 299078):
            targets = []
            for start, first, end in windows(n):
                self.assertLess(start, first)
                self.assertLessEqual(end - start, 2048)
                targets.extend(range(first, end))
            self.assertEqual(targets, list(range(1, n)))

    def test_forward_kl(self):
        ref = torch.tensor([[.75, .25], [.1, .9]])
        alt = torch.tensor([[.25, .75], [.2, .8]])
        nll, kl, matches = scores(alt.log(), torch.tensor([1, 0]),
                                  ref.log(), ref, ref.argmax(1))
        self.assertAlmostEqual(nll.item(), -math.log(.75 * .2), places=6)
        expected = .5 * math.log(3) + .1 * math.log(.5) + .9 * math.log(.9 / .8)
        self.assertAlmostEqual(kl.item(), expected, places=6)
        self.assertEqual(matches.item(), 1)

    def test_shift_and_partial_window(self):
        # Predict the opposite of the previous token, with probability 0.75.
        table = torch.tensor([[.25, .75], [.75, .25]]).log()
        model = SimpleNamespace(
            model=lambda input_ids, use_cache: SimpleNamespace(last_hidden_state=table[input_ids]),
            lm_head=lambda h: h)
        ids = torch.arange(3074) % 2
        ids[-1] = ids[-2]
        a, b = evaluate([model, model], ids)
        self.assertEqual(a, b)
        self.assertEqual(a["matches"], 3073)
        self.assertEqual(a["kl"], 0)
        self.assertAlmostEqual(a["ppl"], math.exp(-(3072*math.log(.75)+math.log(.25))/3073), places=6)
