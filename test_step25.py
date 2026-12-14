import itertools
import unittest
from unittest.mock import patch

import torch

from calibrated_gptq import inverse_factor, ternary_gptq, weighted_scale
from step25_convert import Recipe
from step25_eval import search, select, verify
from training_free import compensate, dense, output_mse, refine


class Step25Tests(unittest.TestCase):
    def test_alpha_zero_solves_then_discards(self):
        w = torch.randn(8, 32)
        with patch("torch.cholesky_solve", wraps=torch.cholesky_solve) as solve:
            result = compensate(w, torch.eye(32), torch.ones(32, 8), 0)
            solve.assert_called_once()
        self.assertTrue(torch.equal(w, result))

    def test_weighted_optimum(self):
        w = torch.tensor([[0.8, -0.51, 0.4, 0.0], [-1., 0.25, 0.3, -0.1]])
        importance = torch.tensor([0.01, 4., 1., 0.])
        for row, scale in zip(w, weighted_scale(w, importance), strict=True):
            def error(q, s):
                return ((row-s*q).square()*importance).sum()
            q = row.sign() * (row.abs() > scale/2)
            best = float("inf")
            for values in itertools.product((-1., 0., 1.), repeat=4):
                candidate = torch.tensor(values)
                denom = (candidate.square()*importance).sum()
                if denom > 0:
                    s = ((candidate*row*importance).sum()/denom).clamp_min(0)
                    best = min(best, error(candidate, s).item())
            self.assertAlmostEqual(error(q, scale).item(), best, places=6)

    def test_zero_or_uniform_importance(self):
        w = torch.randn(8, 64)
        ref = ternary_gptq(w, torch.eye(64))
        for imp in (torch.zeros(64), torch.ones(64)):
            result = ternary_gptq(w, torch.eye(64), importance=imp)
            for value, expected in zip(result, ref, strict=True):
                self.assertTrue(torch.equal(value, expected))

    def test_sweep_history(self):
        x = torch.randn(128, 64)
        h = x.T @ x / len(x)
        w = torch.randn(8, 64)
        c, s = ternary_gptq(w, inverse_factor(h))
        history = []
        before = (x @ (w-dense(c, s)).T).square().mean()
        change = refine(w, h, None, c, s, "joint", passes=8, history=history)
        after = (x @ (w-dense(c, s)).T).square().mean()
        self.assertEqual(len(history), 8)
        self.assertTrue(all(v <= 1e-6 for v in history))
        self.assertAlmostEqual(change, (after-before).item(), places=4)

    def test_probe_same_inputs(self):
        x = [torch.ones(1, 4, 2), 2*torch.ones(1, 2, 2)]
        y = [2*z for z in x]
        mse = output_mse(x, y, [torch.eye(2)*s for s in (1, 2, 4)])
        self.assertEqual(mse, dict(before=2., corrected=0., ternary=8.))

    def test_gate_and_selection(self):
        with self.assertRaises(ValueError):
            verify(dict(ppl=1), dict(ppl=2))
        def evaluate(r, seed):
            loss = abs(4-r.passes) + 2 - r.weighted + r.local
            return dict(loss=loss, ratio=loss, window_loss=[loss, loss])
        def decide(stage, candidates):
            return select(candidates, evaluate)[0]
        self.assertEqual(search(evaluate, decide), Recipe(4, True))

    def test_close_comparison_uses_only_seed_zero(self):
        def evaluate(r, seed):
            self.assertEqual(seed, 0)
            if r.passes == 1:
                return dict(loss=1., ratio=1., window_loss=[1., 1.])
            loss = .99 + seed
            return dict(loss=loss, ratio=loss, window_loss=[loss-.1, loss+.1])
        chosen, info = select([Recipe(1), Recipe(2)], evaluate)
        self.assertEqual(chosen, Recipe(2))
        self.assertEqual(info["winner"], "p2")

    def test_rollback_restores_codes_and_scales_only_for_bad_rows(self):
        from training_free import check_update
        old = torch.ones(2, 32, dtype=torch.int8)
        scales = torch.ones(1, 2, dtype=torch.float16)
        c, s = -old, 2*scales
        target = torch.stack([old[0].float(), -2*old[1].float()])
        events = []
        delta = check_update(old, scales, c, s, torch.eye(32), target, "test", events)
        self.assertEqual(events[0]["rows"], 1)
        self.assertEqual(delta, -144.)
        self.assertTrue(torch.equal(dense(c, s), target))
        with self.assertRaises(FloatingPointError):
            check_update(old, scales, c, s, torch.eye(32), target * float("nan"), "test", [])
