"""Property and boundary checks for exact category maintenance."""

import unittest

import numpy as np
import torch
import torch.nn.functional as F

from cached_baselines import score
from final_round import set_threads
from indexed_refresh import CategoryArchive, _head_bounds


def linear(weight, scale=1.):
    return {"kind": "linear", "weight": weight, "scale": scale,
            "class_order": tuple(range(weight.size(1)))}


class IndexedRefreshTest(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([[1., 0.], [0., 1.], [0., 1.], [0., 1.], [0., 1.]])
        self.parent = linear(torch.tensor([[.125, 0.], [.9, 0.]]))
        self.tie = linear(torch.tensor([[0., 0.], [.9, 0.]]))
        self.archive = CategoryArchive(self.x, (0, 1), batch_size=3)
        self.index = self.archive.build_index(self.parent)

    def check(self, archive, index, updated, method="centered"):
        result = archive.refresh(index, updated, method=method)
        self.assertTrue(torch.equal(result.labels, archive.rescore(updated)))
        return result

    def test_strict_threshold_old_and_new_ties(self):
        gaps = self.index._gaps
        limits = np.array([gaps[0], -np.inf])
        self.assertEqual(self.index._dirty(limits).tolist(), [0])
        limits[0] = np.nextafter(limits[0], -np.inf)
        self.assertEqual(self.index._dirty(limits).tolist(), [])
        result = self.check(self.archive, self.index, self.tie)
        self.assertEqual((result.dirty, result.sparse_rows, result.reference_rows), (1, 1, 3))
        self.assertEqual(result.labels[0].item(), 0)
        tied_index = self.archive.build_index(self.tie)
        self.assertEqual(self.check(self.archive, tied_index, self.tie).dirty, 1)
        self.assertEqual(self.check(self.archive, self.index, self.parent).dirty, 0)

    def test_immutable_bank_and_anchor_and_owner(self):
        initial = self.index.anchor_version
        self.x[:] = 0
        self.parent["weight"].zero_()
        self.assertEqual(self.index.anchor_version, initial)
        self.assertNotEqual(self.archive.build_index(self.parent).anchor_version, initial)
        result = self.check(self.archive, self.index, self.tie)
        self.assertEqual(result.dirty, 1)
        self.assertEqual(self.archive.rescore(linear(torch.eye(2))).tolist(), [0, 1, 1, 1, 1])
        result.labels.fill_(-1)
        self.check(self.archive, self.index, self.tie)
        other = CategoryArchive(self.x, (0, 1))
        self.assertEqual(self.check(other, self.index, self.tie).sparse_rows, 0)
        self.assertEqual(self.check(other, self.index, self.tie).reference_rows, len(self.x))

    def test_invalid_certificates_take_the_reference_route(self):
        for x in (self.x * 2, self.x.double(), self.x * torch.nan, self.x * torch.inf):
            archive = CategoryArchive(x, (0, 1))
            self.assertIsNone(archive.build_index(self.parent))
            self.assertEqual(self.check(archive, None, self.tie).reference_rows, len(x))
        for kwargs in ({"scale": 0.}, {"scale": 2. ** 33}, {"scale": torch.nan},
                       {"weight": self.tie["weight"] * torch.inf},
                       {"weight": self.tie["weight"] * 2. ** 41},
                       {"weight": self.tie["weight"].double()},
                       {"class_order": (1, 0)}, {"class_order": None}, {"class_order": 3},
                       {"weight": torch.ones(2, 3)}):
            target = {**self.tie, **kwargs}
            with self.subTest(keys=tuple(kwargs)):
                result = self.check(self.archive, self.index, target)
                self.assertEqual((result.sparse_rows, result.reference_rows), (0, len(self.x)))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            self.assertIsNone(self.archive.build_index(self.parent))
            self.assertEqual(self.check(self.archive, self.index, self.tie).reference_rows, len(self.x))

    def test_fixed_anchor_across_several_versions_with_rebuild(self):
        second = linear(self.tie["weight"].flip(1).contiguous(), scale=1.0000001)
        third = linear(torch.tensor([[.5, .125], [0., 10.]]), scale=10.)
        for target in (self.tie, second, self.parent, third):
            for method in ("centered", "pair"):
                self.check(self.archive, self.index, target, method)
        rebased = self.archive.build_index(second)
        self.assertNotEqual(rebased.anchor_version, self.index.anchor_version)
        self.check(self.archive, rebased, third)

    def test_property_across_scales_order_sizes_and_partitions(self):
        rng = torch.Generator().manual_seed(25237)
        for dim, classes, count in ((2, 2, 119), (48, 3, 46), (96, 17, 101), (513, 61, 179)):
            x = F.normalize(torch.randn(count, dim, generator=rng))
            x[0] = 0
            x[1, 0] = 2. ** -142
            w = torch.randn(dim, classes, generator=rng)
            parent = linear(w, 10.01)
            order = torch.randperm(count, generator=rng)
            for batch in (1, 17, count):
                archive = CategoryArchive(x[order], range(classes), batch_size=batch)
                index = archive.build_index(parent)
                self.assertIsNotNone(index)
                for shift, scale in ((0., 10.01), (.005, 10.01), (.12, 11.9), (.9, .35)):
                    changed = w + shift * torch.randn(w.shape, generator=rng)
                    target = linear(changed, scale)
                    for method in ("centered", "pair"):
                        self.check(archive, index, target, method)
                if batch == count:
                    self.assertTrue(torch.equal(archive.rescore(parent), score(parent, x[order]).argmax(1)))

    def test_sparse_near_tie_uses_the_exact_reference_batch(self):
        rng = torch.Generator().manual_seed(19037)
        x = F.normalize(torch.randn(570, 512, generator=rng))
        weights = torch.randn(512, 6, generator=rng)
        weights[:, 1] = weights[:, 0]
        weights[51, 1] = torch.nextafter(weights[51, 0], torch.tensor(torch.inf))
        weights[:, 2:] = -0.1 * x.mean(dim=0, keepdim=True).T
        target = linear(weights, 100.)
        archive = CategoryArchive(x, range(6), batch_size=570)
        index = archive.build_index(target)
        reference = archive.rescore(target)
        for row in (32, 103, 118, 222):
            # Batch-sensitive rows must use the reference kernel even when selected alone.
            actual = archive._apply(index._anchor, target, _head_bounds(target, 512, tuple(range(6))),
                                    np.array([row]), None)
            self.assertTrue(torch.equal(actual.labels, reference))
            self.assertEqual(actual.reference_rows, len(x))

    def test_empty_bank_and_no_winner_group(self):
        empty = CategoryArchive(self.x[:0], (0, 1))
        index = empty.build_index(self.parent)
        self.assertEqual(self.check(empty, index, self.tie).labels.numel(), 0)
        for method in ("centered", "pair"):
            self.assertEqual(self.check(self.archive, self.index, self.parent, method).certified, len(self.x))


if __name__ == "__main__":
    set_threads()
    unittest.main()
