import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

import large_eval
import prepare_large
from evaluate import evaluate
from quantize import FILES, PROJECTIONS, quantize


class LargeTests(unittest.TestCase):
    def test_cached_scores(self):
        rng = torch.Generator().manual_seed(10)
        models = []
        head = torch.randn(16, 32, generator=rng)
        for _ in range(2):
            h = torch.randn(32, 16, generator=rng).half()
            models.append(SimpleNamespace(
                model=lambda input_ids, use_cache, t=h: SimpleNamespace(last_hidden_state=t[input_ids]),
                lm_head=lambda z: z.float() @ head))
        ids = torch.randint(32, (3210,), generator=rng)
        cache = torch.empty(3209, 16, dtype=torch.float16)
        for i, expected in enumerate(evaluate(models, ids)):
            losses = []
            actual = large_eval.measure(models[i], ids, cache, i == 0, window_losses=losses)
            counts = [end-first for _, first, end in large_eval.windows(len(ids))]
            weighted = sum(n*v for n, v in zip(counts, losses, strict=True))
            self.assertAlmostEqual(weighted / (len(ids)-1), actual["loss"], places=10)
            for k in ("ppl", "kl", "top1", "matches"):
                self.assertAlmostEqual(actual[k], expected[k], places=6)

    def test_untied_export(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "config.json").write_text(json.dumps(
                dict(num_hidden_layers=1, model_type="qwen3", tie_word_embeddings=False)))
            for f in FILES:
                (root / f).write_text(f)
            keys = [f"model.layers.0.{p}" for p in PROJECTIONS]
            raw = {k+".weight": torch.randn(8, 64) for k in keys}
            raw.update({"lm_head.weight": torch.ones(16, 64),
                        "model.embed_tokens.weight": torch.zeros(16, 64)})
            save_file(raw, root / "model.safetensors")
            layers = {k: torch.nn.Linear(64, 8, bias=False).half() for k in keys}
            model = SimpleNamespace(device="cpu", model=SimpleNamespace(layers=[1]),
                                    get_submodule=layers.__getitem__)
            with patch.multiple(large_eval, folder=lambda _: root, source_for=lambda _: root), \
                 patch.multiple(prepare_large, folder=lambda _: root, source_for=lambda _: root), \
                 torch.inference_mode():
                prepare_large.prepare("8B")
                prev = None
                for method in ("int4", "absmean", "exact", "exact_rms", "abs_on_self_attn.o_proj"):
                    prev = large_eval.switch(model, "8B", method, prev)
                    for k in keys:
                        q, s = quantize(raw[k+".weight"], prev[k])
                        expected = q * s.repeat_interleave(32, 0).T
                        self.assertTrue(torch.equal(layers[k].weight, expected))
                large_eval.export("8B", method, 1)
                large_eval.load_export(model, "8B", method)
                result = load_file(root / method / "model.safetensors")
                for key in ("lm_head.weight", "model.embed_tokens.weight"):
                    self.assertTrue(torch.equal(raw[key], result[key]))
