import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from evaluate import restore
from layer_analysis import residual_stats
from quantize import FILES, PROJECTIONS, convert, quantize
from select_ternary import assemble, plan


class LayerAnalysisTests(unittest.TestCase):
    def test_scale_preserves_energy_and_codes(self):
        w = torch.randn(32, 96, generator=torch.Generator().manual_seed(11))
        w[0, :32] = 0
        for name in ("exact", "absmean"):
            q, s = quantize(w, name + "_rms")
            self.assertTrue(torch.equal(q, quantize(w, name)[0]))
            self.assertEqual(s[0, 0].item(), 1.)
            restored = q.reshape(-1, 32) * s.T.float().reshape(-1, 1)
            # Only the scale has been rounded to half precision.
            torch.testing.assert_close(restored.norm(dim=1), w.reshape(-1, 32).norm(dim=1),
                                       rtol=0.0005, atol=0)

    def test_residual_metrics(self):
        a = torch.tensor([[[3., 4.], [0., 1.]]])
        self.assertEqual(residual_stats(a, a*2),
                         dict(cos=1., rms_ratio=2., relative_l2=1.))
        b = torch.tensor([[[-4., 3.], [1., 0.]]])
        self.assertAlmostEqual(residual_stats(a, b)["cos"], 0., places=6)

    def test_all_matrix_plans(self):
        for depth in (28, 36):
            forward = plan("first3_exact", depth)
            reverse = plan("first3_absmean", depth)
            self.assertEqual(len(forward), depth*7)
            self.assertEqual(list(forward.values()).count("exact"), 21)
            self.assertTrue(all(forward[k] != reverse[k] for k in forward))
            for proj in PROJECTIONS:
                recipe = plan("abs_on_" + proj, depth)
                self.assertEqual(list(recipe.values()).count("absmean"), depth)
                self.assertEqual(list(recipe.values()).count("exact"), depth*6)

    def test_shards_and_assembly(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            config = dict(model_type="qwen3", num_hidden_layers=2, tie_word_embeddings=True)
            (root / "config.json").write_text(json.dumps(config))
            for name in FILES:
                (root / name).write_text(name)
            index = {}
            for i in range(2):
                weights = {f"model.layers.{i}.{p}.weight": torch.randn(8, 64)
                           for p in PROJECTIONS}
                shard = f"part{i}.safetensors"
                save_file(weights, root / shard)
                index.update(dict.fromkeys(weights, shard))
            (root / "model.safetensors.index.json").write_text(json.dumps(dict(weight_map=index)))
            for method in ("absmean", "exact"):
                convert(root, root / method, method)
            name = "abs_on_self_attn.o_proj"
            mapping = plan(name, 2)
            assemble(root, name, mapping)
            with safe_open(root / name / "model.safetensors", framework="pt") as selected:
                for key, donor in mapping.items():
                    with safe_open(root / donor / "model.safetensors", framework="pt") as src:
                        self.assertTrue(torch.equal(restore(selected, key, 1), restore(src, key, 1)))
