"""Regressions for exact parent fallback and support-only residual corrections."""
import unittest

import torch

from cached_baselines import score
from final_round import CPU, fit_one, set_threads
from reliability_adaptation import fit_correction, support_evidence
from src.train import FitData


class ReliabilityTests(unittest.TestCase):
    def setUp(self):
        self.labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
        self.text = torch.eye(2)
        self.aligned = self.text[self.labels]
        self.views = torch.stack((self.aligned, self.aligned, self.aligned.flip(1)), dim=1)
        self.parent = {"kind": "linear", "anchor": self.text, "weight": self.text * 0.7,
                       "residual": self.text * -0.3, "scale": 10.0, "trainable_parameters": 4}

    def test_reflection_and_crop_do_not_cancel(self):
        result = support_evidence(self.views, self.labels, 2)
        torch.testing.assert_close(result["view_trust"][:, 0], torch.ones(2))
        torch.testing.assert_close(result["view_trust"][:, 1], torch.zeros(2))
        self.assertTrue(bool((result["gate"] > 0).all()))

    def test_exact_fallback_with_ambiguous_support(self):
        flat = torch.tensor([0.6, 0.8]).expand_as(self.views).clone()
        predictor, diagnostic = fit_correction("complete", self.parent, flat, self.labels)
        self.assertTrue(torch.equal(score(predictor, flat[:, 0]), score(self.parent, flat[:, 0])))
        self.assertEqual(diagnostic["active_classes"], 0)

    def test_support_identity_is_excluded_from_all_views(self):
        # In-sample prototypes recognize each image. Same-class peers point in opposite directions.
        x = torch.tensor([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
        views = torch.stack((x, x, x), dim=1)
        result = support_evidence(views, torch.tensor([0, 0, 1, 1]), 2)
        self.assertTrue(bool((result["canonical_margin"] < 0).all()))
        self.assertEqual(result["gate"].count_nonzero().item(), 0)

    def test_bound_and_identical_score_path(self):
        for name in ("ungated_canonical", "trust_gate", "class_shrinkage", "transform_consistency", "complete"):
            predictor, diagnostic = fit_correction(name, self.parent, self.views, self.labels)
            delta = score(predictor, self.aligned) - score(self.parent, self.aligned)
            self.assertLessEqual(delta.abs().max().item(), 0.600001)
            self.assertEqual(predictor["weight"].numel(), self.parent["weight"].numel())
            self.assertTrue(torch.equal(predictor["anchor"], self.parent["anchor"]))
            self.assertEqual(predictor["scale"], self.parent["scale"])
            self.assertGreaterEqual(diagnostic["active_classes"], 0)
        without_bad_view = self.views.clone()
        without_bad_view[:, 2] = self.views[:, 1]
        complete, _ = fit_correction("complete", self.parent, self.views, self.labels)
        duplicate, _ = fit_correction("complete", self.parent, without_bad_view, self.labels)
        torch.testing.assert_close(complete["weight"], duplicate["weight"])

    def test_real_fit_trajectory_agrees_with_parent_entry_point(self):
        from reliability_adaptation import fit_reliability_methods
        data = FitData(self.views, self.labels, self.aligned, self.labels, self.text, 10.0)
        old, epoch, updates, checks = fit_one("residual_consistency", data, 201)
        heads, rows = fit_reliability_methods(data, 201, ("residual_consistency", "complete"))
        self.assertTrue(torch.equal(heads["residual_consistency"]["weight"], old["weight"]))
        self.assertEqual(tuple(rows[1][k] for k in ("epoch", "updates", "selection_checks")),
                         (epoch, updates, checks))
        self.assertTrue(torch.equal(score(old, data.val_x), score(heads["residual_consistency"], data.val_x)))


if __name__ == "__main__":
    set_threads()
    unittest.main()
