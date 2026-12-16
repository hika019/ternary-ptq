import unittest

from ayot_tasks import extract, partition


class AyotTests(unittest.TestCase):
    def test_partition(self):
        rows = [{"task_id": str(i)} for i in range(5)]
        dev, final = partition("humaneval", rows)
        self.assertEqual(len(dev), 2)
        self.assertEqual(len(set(dict(dev)) | set(dict(final))), 5)
        self.assertEqual((dev, final), partition("humaneval", reversed(rows)))

    def test_numeric(self):
        self.assertEqual(extract("gsm8k", "#### 4\n#### $1,030.00")[1], "1.03E+3")
        self.assertEqual(extract("gsm8k", "#### -0.75")[1], "-0.75")
        self.assertEqual(extract("gsm8k", "#### 5,23")[2], "extraction")

    def test_thinking(self):
        self.assertEqual(extract("mmlu", "<think>A</think> B.")[1], "B")
        self.assertEqual(extract("mmlu", "<think>A")[2], "no_final")
        self.assertEqual(extract("mmlu", "A or B")[2], "extraction")

    def test_code(self):
        block = "```python\ndef f(): return 1\n```"
        self.assertEqual(extract("humaneval", block)[1], "def f(): return 1\n")
        self.assertEqual(extract("humaneval", block * 2)[2], "extraction")


class SummaryTests(unittest.TestCase):
    def test_retention(self):
        from ayot_summary import compare

        def answers(values):
            return {i: dict(correct=bool(v)) for i, v in enumerate(values)}

        stats = compare(answers([1, 1, 0, 0]), answers([1, 0, 1, 0]))
        self.assertEqual(stats["performance"], 1)
        self.assertEqual(stats["retention"], .5)
        self.assertEqual(stats["lost"], [1])
        self.assertEqual(stats["gained"], [2])
        stats = compare(answers([0]), answers([1]))
        self.assertIsNone(stats["performance"])
        self.assertIsNone(stats["retention"])


class RescoreTests(unittest.TestCase):
    def test_multiline(self):
        from ayot_rescore import parse

        for text in ("#### 145", "####  \n145", "#### 10\n####\n145",
                     "#### ####\n145", "####\n**Answer:**  \n145\n####", "####\n145  \n####"):
            self.assertEqual(parse(text), ("145", None))
        self.assertEqual(parse("####\n$1,230.50"), ("1230.5", None))

    def test_no_guessing(self):
        from ayot_rescore import parse

        for text in ("<think>#### 145</think>", "145", "####\n1,45",
                     "#### 145\nactually 6", "#### 145\n####\n12 or 13"):
            self.assertIsNone(parse(text)[0])


class CalibrationTests(unittest.TestCase):
    def test_pair_budget(self):
        from ayot_pairs import choose, trim

        pairs = [dict(B=list(range(n)), C=list(range(n+1)), end=n, capacity=1)
                 for n in (2, 3, 4)]
        selected, excess = choose(pairs, 6)
        self.assertEqual([len(p["B"]) for p in selected], [2, 4])
        self.assertEqual(list(trim(selected, excess)), [([0, 2], 1), ([0, 1, 2, 4], 1)])
        self.assertIsNone(choose(pairs, 10))
        self.assertIsNone(choose([dict(p, capacity=0) for p in pairs], 6))

    def test_overlap(self):
        from ayot_pairs import Overlap

        overlap = Overlap(["What is 17 times 2?", "a b c d e f g h i"])
        self.assertTrue(overlap.matches("What is 42 times 4"))
        self.assertTrue(overlap.matches("a b c d e f g h j"))
        self.assertFalse(overlap.matches("an unrelated question on integers"))

    def test_format(self):
        from ayot_rescore import formatted

        for text, answer in [("#### **12**", "12"), ("#### 12%","12"),
                             ("#### 12\n**Answer: 12 hours.**", "12"),
                             ("#### 12\nAnswer: 13", None),
                             ("#### 12 hours and 3 minutes", None)]:
            row = dict(final=text, text=text, gold="12", limit=False)
            self.assertEqual(formatted(row)["answer"], answer)
