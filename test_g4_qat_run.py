import unittest
from g4_qat_run import eligible


class DecisionTest(unittest.TestCase):
    def test_threshold(self):
        for delta, ok in [([2, -1, 0], True), ([2, -2, 0], False), ([1, 1, 1], False)]:
            table = {i: dict(gain=[1]*x, loss=[1]*(-x)) for i, x in enumerate(delta)}
            self.assertEqual(eligible(table), ok)
