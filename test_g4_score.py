import unittest

from g4_score import parse


class ScoreTest(unittest.TestCase):
    def test_fields(self):
        for text, expected in [
            ("#### Final Answer\n12\n#### 13", (None, "conflict")),
            ("#### Final Answer\n12\n#### 12.0", ("12", None)),
            ("#### Final Answer\n12", ("12", None)),
            ("#### Final Answer Explanation\n12 steps\n#### 13", ("13", None)),
            ("#### 3\n#### 4", (None, "conflict")),
            ("<think>#### 4</think>#### 3.0\n#### 3", ("3", None)),
            ("####\n**Answer:** $1,234 dollars.", ("1234", None)),
            ("#### Final Answer:\n$$\\boxed{3}$$\n#### 4", (None, "conflict")),
            ("#### Step 1: add 4\n#### \\$3.00\n#### 3", ("3", None)),
            ("3 + 4 = 7", (None, "extraction")),
            ("#### 3 + 4 = 7", (None, "extraction")),
        ]:
            self.assertEqual(parse(dict(text=text, tokens=[])), expected)

    def test_limit(self):
        for text in ("#### 3", "####\n3", "#### **3** miles"):
            tokens = [1]*768
            self.assertEqual(parse(dict(text=text, tokens=tokens)), (None, "limit"))
            tokens[-1] = 151645
            self.assertEqual(parse(dict(text=text, tokens=tokens)), ("3", None))
