import unittest

from g4_multi_report import compare


class ComparisonTests(unittest.TestCase):
    def test_gain_does_not_offset_lost_answer(self):
        row = compare({"a": True, "b": False}, {"a": False, "b": True})
        self.assertEqual((row["retention"], row["lost"], row["gained"]), (0, 1, 1))
        self.assertIsNone(compare({"a": False}, {"a": True})["retention"])

    def test_mismatched_ids(self):
        with self.assertRaises(ValueError):
            compare({"a": True}, {"b": True})

    def test_custom_widths(self):
        import torch
        from activation import basis, transform
        from ternary_geometry import Geometry

        rotation = basis("cpu", torch.float32, Geometry(32, 4, (64, 96)))
        for width in (64, 96):
            x = torch.randn(2, width)
            y = transform(x, "fp16", rotation)
            torch.testing.assert_close(x.norm(), y.norm())

    def test_llama_end_at_limit(self):
        from g4_score import parse
        row = dict(text="#### 42", tokens=[1]*767+[128009])
        self.assertEqual(parse(row, (128001, 128008, 128009)), ("42", None))
        self.assertEqual(parse(row), (None, "limit"))

    def test_overlap_rejected(self):
        from g4_multi_pipeline import check_ids
        plan = {"gsm8k": list(range(32)), "humaneval": list(range(16)), "mmlu": list(range(285))}
        held = {key: list(range(300, 300+n)) for key, n in
                (("gsm8k", 660), ("humaneval", 82), ("mmlu", 14042))}
        protocol = dict(dev=plan, held_out=held)
        check_ids(protocol, plan)
        held["gsm8k"][-1] = 0
        with self.assertRaises(ValueError):
            check_ids(protocol, plan)

    def test_resumable_batches(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        import torch
        from g4_multi_eval import batches
        from ayot_summary import read

        class Batch(dict):
            input_ids = torch.tensor([[128000]])

            def to(self, device):
                return self

        tok = Mock(return_value=Batch())
        tok.encode.side_effect = lambda letter, **kwargs: ["ABCD".index(letter)]
        tok.decode.side_effect = lambda tokens, **kwargs: "B" if tokens == [1] else "#### 42"
        model = Mock(return_value=SimpleNamespace(logits=torch.tensor([[[0., 1., 0., 0.]]])))
        generate = Mock(return_value=torch.tensor([[128000, 9, 128009, 128004]]))
        tasks = dict(mmlu=[("m", dict(question="q", choices=list("abcd"), subject="s", answer=1))],
                     gsm8k=[("g", dict(question="q", answer="#### 42"))], humaneval=[])
        with TemporaryDirectory() as tmp, patch("g4_multi_eval.prompt", return_value="p"):
            folder = Path(tmp)
            for _ in range(2):
                batches(model, tok, tasks, folder, [128009], generate)
            self.assertEqual(model.call_count, 1)
            self.assertEqual(generate.call_count, 1)
            row = read(folder/"gsm8k-00000.json")["records"][0]
            self.assertTrue(row["correct"])
            self.assertEqual(row["tokens"], [9, 128009])
            self.assertTrue(read(folder/"choice.json")["records"][0]["correct"])
