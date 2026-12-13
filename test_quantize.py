import itertools
import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from quantize import FILES, PROJECTIONS, convert, pack, quantize, verify


class TestQuantization(unittest.TestCase):
    def test_threshold_and_zeros(self):
        w = torch.zeros(1, 64)
        w[0, :32] = torch.tensor([1, -1, 3, -3] * 8)
        codes, scales = quantize(w, "absmean")
        self.assertEqual(codes[0, :4].tolist(), [0, 0, 1, -1])
        self.assertEqual(scales.tolist(), [[2], [1]])
        for method in ("int4", "absmean", "exact"):
            codes, scales = quantize(w, method)
            self.assertEqual(codes[0, 32:].count_nonzero(), 0)
            self.assertEqual(scales[1, 0], 1)
            for bad in (1e-10, 1e6, float("nan"), float("inf")):
                with self.assertRaises(ValueError):
                    quantize(torch.full((1, 32), bad), method)

    def test_exact_vs_exhaustive(self):
        # Enumerate every ternary assignment on six nonzero entries.
        w = torch.zeros(20, 32)
        w[:, :6] = torch.randn(20, 6, generator=torch.Generator().manual_seed(5))
        q, _ = quantize(w, "exact")
        x = w[:, :6].double()
        candidates = torch.tensor(list(itertools.product((-1, 0, 1), repeat=6))).double()
        s = (x @ candidates.T).clamp_min(0) / candidates.square().sum(1).clamp_min(1)
        loss = (x[:, None] - s[..., None] * candidates).square().sum(2)
        chosen = q[:, :6].double()
        optimal = (x * chosen).sum(1) / chosen.square().sum(1)
        torch.testing.assert_close((x - optimal[:, None] * chosen).square().sum(1),
                                   loss.amin(1))
        # Equal maxima at k=1 and k=4. The smaller k wins.
        w = torch.zeros(1, 32)
        w[0, :4] = torch.tensor([3, 1, 1, 1])
        codes, scales = quantize(w, "exact")
        self.assertEqual(codes.count_nonzero(), 1)
        self.assertEqual(scales.item(), 3)

    def test_layout_and_corruption(self):
        codes = torch.tensor([[-1, 0, 1, 0, -1, 0, 1, 1] * 4] * 8, dtype=torch.int8)
        scales = torch.ones(1, 8, dtype=torch.float16)
        data = pack(codes, scales)
        self.assertEqual(data["qweight"][0, 0].item() & 0xffffffff, 0x99878987)
        data["qweight"][0, 0] ^= 1
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "model.safetensors"
            save_file({"proj." + k: v for k, v in data.items()}, path)
            with self.assertRaisesRegex(ValueError, "code mismatch"):
                verify(path, {"proj": (codes, scales)})

    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            config = dict(model_type="qwen3", num_hidden_layers=2, tie_word_embeddings=True)
            (root / "config.json").write_text(json.dumps(config))
            for filename in FILES:
                (root / filename).write_text(filename)
            weights = {f"model.layers.{i}.{proj}.weight": torch.randn(16, 64).bfloat16()
                       for i in range(2) for proj in PROJECTIONS}
            weights["model.embed_tokens.weight"] = torch.randn(32, 64).bfloat16()
            weights["model.norm.weight"] = torch.ones(64)
            save_file(weights, root / "model.safetensors")
            for method in ("int4", "absmean", "exact"):
                out = root / method
                convert(root, out, method)
                saved = load_file(out / "model.safetensors")
                self.assertEqual(len(saved), 14 * 4 + 2)
                for key in ("model.embed_tokens.weight", "model.norm.weight"):
                    torch.testing.assert_close(saved[key], weights[key], rtol=0, atol=0)
                for filename in FILES:
                    self.assertEqual((out / filename).read_text(), filename)
                cfg = json.loads((out / "config.json").read_text())
                self.assertTrue(cfg["tie_word_embeddings"])
                self.assertEqual(cfg["quantization_config"]["group_size"], 32)
                self.assertNotIn("lm_head.weight", saved)
