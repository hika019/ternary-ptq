import unittest

from g4_low_report import choose
from g4_low_review import classify


class LowRateTest(unittest.TestCase):
    def test_gate(self):
        def rows(deltas):
            return {i: dict(gain=[1]*d, loss=[1]*(-d), retained=4+d, teacher=8)
                    for i, d in enumerate(deltas)}

        self.assertIsNone(choose(dict(KD1=rows([1, 1, 1]), KD2=rows([3, -2, 0]))))
        self.assertEqual(choose(dict(KD1=rows([2, -1, 0]), KD2=rows([0, 2, -1]))), "KD1")
        self.assertEqual(choose(dict(KD1=rows([2, -1, 0]), KD2=rows([0, 2, 0]))), "KD2")

    def test_limit_and_extraction(self):
        row = dict(text="unfinished", correct=False, limit=True, reason="extraction")
        self.assertEqual(classify(row), "limit")
        self.assertEqual(classify(dict(row, limit=False)), "format")
