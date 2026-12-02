"""Regressions for the score bound, ties, and the historical ablation."""
import unittest

import torch
import torch.nn.functional as F

from cached_baselines import score
from canonical_refresh import cache_labels, canonical_update, refresh_limits, reuse_labels
from reliability_adaptation import fit_correction
from final_round import set_threads


class CanonicalRefreshTest(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([[1., 0.], [.8, .6], [0., 1.], [.6, .8]])
        self.labels = torch.tensor([0, 0, 1, 1])
        self.head = {"kind": "linear", "scale": 10., "weight": torch.tensor([[.35, .15], [.15, .35]]),
                     "anchor": torch.eye(2), "trainable_parameters": 4}

    def test_canonical_update_matches_legacy_full_view_interface(self):
        views = torch.stack((self.x, self.x.flip(-1), -self.x), dim=1)
        old, _ = fit_correction("ungated_canonical", self.head, views, self.labels)
        result = canonical_update(self.head, views[:, :1], self.labels)
        torch.testing.assert_close(result["weight"], old["weight"], rtol=0, atol=5e-8)
        self.assertLessEqual(float((result["weight"]-self.head["weight"]).norm(dim=0).max()) * 10,
                             .600001)
        self.assertTrue(torch.equal(canonical_update(self.head, views[:, :1], self.labels, cap=0)["weight"],
                                    self.head["weight"]))

    def test_canonical_projection_matches_written_objective(self):
        scaled = (self.head["weight"] * self.head["scale"]).detach().requires_grad_(True)
        loss = F.cross_entropy(self.x @ scaled, self.labels) * scaled.shape[1]
        direction, = torch.autograd.grad(-8 * loss, scaled)
        projected = direction * (.6 / direction.norm(dim=0)).clamp(max=1)
        candidate = canonical_update(self.head, self.x[:, None], self.labels)
        torch.testing.assert_close(candidate["weight"] * self.head["scale"], scaled + projected)

    def test_refresh_exact_with_different_scales_and_close_margins(self):
        other = dict(self.head, scale=8., weight=torch.tensor([[.46, .14], [.25, .47]]))
        x = F.normalize(torch.cat((self.x.repeat(16, 1), torch.randn(2048, 2, generator=torch.Generator().manual_seed(2026)),
                                   torch.tensor([[1., 1.], [1., 1.0000001]]))))
        cache = cache_labels(self.head, x)
        limits = refresh_limits(self.head, other)
        actual, skipped = reuse_labels(other, x, cache, limits)
        self.assertTrue(torch.equal(actual, score(other, x).argmax(1)))
        self.assertGreater(skipped, 0)
        self.assertLess(skipped, len(x))
        self.assertLessEqual(float(cache.margin[-2]), 1e-7)

    def test_exact_refresh_with_zero_norm_limit_ambiguous_and_invalid_inputs(self):
        x = torch.tensor([[1., 0.], [0., 1.], [2**-.5, 2**-.5]])
        cache = cache_labels(self.head, x)
        y, skip = reuse_labels(self.head, x, cache, refresh_limits(self.head, self.head))
        self.assertEqual(skip, 2)
        self.assertTrue(torch.equal(y, score(self.head, x).argmax(1)))
        with self.assertRaises(ValueError):
            cache_labels(self.head, x * 2)
        with self.assertRaises(ValueError):
            refresh_limits(self.head, dict(self.head, weight=torch.full((2, 2), torch.nan)))


if __name__ == "__main__":
    set_threads()
    unittest.main()
