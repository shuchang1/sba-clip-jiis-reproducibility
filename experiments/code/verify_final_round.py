"""Independently reconstruct the published fMoW top-1 matrix and paired intervals."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import t


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def verify(root):
    result = json.loads((root / "confirmation-result.json").read_text())
    role = json.loads((root / "fmow-role-receipt.json").read_text())
    row_scores = read_csv(root / "confirmation-per-seed.csv")
    country_scores = read_csv(root / "confirmation-country-paired.csv")
    aggregate = read_csv(root / "confirmation-summary.csv")
    comparison = read_csv(root / "confirmation-paired.csv")
    dev = read_csv(root / "development-per-seed.csv")
    sizes, groups = {}, {}
    seed_scores = {}
    candidate, comparator = result["candidate"], result["comparator"]
    shots, seeds, methods = result["shots"], result["complete_seed_list"], result["methods"]
    assert shots == [4, 8, 16] and seeds == list(range(201, 231)) and len(methods) == 16
    n_sites = result["test_sites"]
    assert role["role_counts"]["test"] == n_sites
    assert sum(result["class_counts"].values()) == n_sites
    expected = {(shot, seed, method) for shot in shots for seed in seeds for method in methods}
    for r in row_scores:
        key = int(r["shot"]), int(r["seed"]), r["method"]
        assert key not in seed_scores and int(r["sites"]) == n_sites
        assert 0 <= int(r["correct"]) <= n_sites
        seed_scores[key] = r
    assert len(seed_scores) == result["valid_cells"] and set(seed_scores) == expected
    assert result["missing_cells"] == result["nonfinite_cells"] == 0
    for r in country_scores:
        shot, seed, group = map(int, (r["shot"], r["seed"], r["country_block"]))
        key = shot, seed, group
        count = int(r["sites"])
        assert key not in groups and count > 0 and abs(int(r["paired_correct_difference"])) <= count
        assert sizes.setdefault(group, count) == count
        groups[key] = int(r["paired_correct_difference"])
    identifiers = sorted(sizes)
    assert sum(sizes.values()) == n_sites and len(sizes) == result["test_country_blocks"]
    assert len(groups) == len(shots) * len(seeds) * len(sizes)
    counts = np.array([sizes[g] for g in identifiers])
    effects = np.array([[[groups[sh, sd, group] for group in identifiers] for sd in seeds] for sh in shots])
    seed_differences = np.array([[int(seed_scores[shot, seed, candidate]["correct"])
                                  - int(seed_scores[shot, seed, comparator]["correct"])
                                  for seed in seeds] for shot in shots])
    np.testing.assert_equal(effects.sum(axis=2), seed_differences)

    resamples = np.random.default_rng(result["bootstrap_seed"]).multinomial(
        len(identifiers), np.full(len(identifiers), 1 / len(identifiers)), size=result["bootstrap_reps"])
    for selected in ([0, 1], [0], [1], [2]):
        primary = len(selected) != 1
        report = result["primary_low_shot_top1"] if primary else result["shots_matched_control"][str(shots[selected[0]])]
        totals = effects[selected].sum(axis=(0, 1))
        denominator = len(selected) * len(seeds)
        site_average = 100 * totals.sum() / (denominator * n_sites)
        samples = 100 * (resamples @ totals) / (denominator * (resamples @ counts))
        np.testing.assert_allclose(site_average, report["country_bootstrap"]["mean"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(np.quantile(samples, (0.025, 0.975)), report["country_bootstrap"]["ci95"],
                                   atol=1e-12, rtol=0)
        paired = 100 * seed_differences[selected].sum(axis=0) / (len(selected) * n_sites)
        mu = paired.mean()
        margin = t.ppf(0.975, df=len(seeds) - 1) * paired.std(ddof=1) / np.sqrt(len(seeds))
        np.testing.assert_allclose([mu, mu - margin, mu + margin],
                                   [report["paired_seeds"]["mean"], *report["paired_seeds"]["ci95"]],
                                   atol=1e-12, rtol=0)
        assert report["paired_seeds"]["wtl"] == [int(np.sum(paired > 0)), int(np.sum(paired == 0)),
                                                 int(np.sum(paired < 0))]

    detail = defaultdict(list)
    for (shot, _, method), entry in seed_scores.items():
        detail[shot, method].append(entry)
    for row in aggregate:
        shot, method = int(row["shot"]), row["method"]
        for field in ("correct", "macro_f1_pct", "class_map_pct", "reflect_correct", "crop_correct",
                      "reflect_changes", "crop_changes"):
            value = np.mean([float(r[field]) for r in detail[shot, method]])
            if field not in {"macro_f1_pct", "class_map_pct"}:
                value *= 100 / n_sites
            np.testing.assert_allclose(value, float(row[field]), atol=1e-12, rtol=0)
    assert len(aggregate) == len(shots) * len(methods)
    for row in comparison:
        shot, control = int(row["shot"]), row["control"]
        drifts = [int(seed_scores[shot, seed, candidate]["correct"]) -
                  int(seed_scores[shot, seed, control]["correct"]) for seed in seeds]
        np.testing.assert_allclose(100 * np.mean(drifts) / n_sites, float(row["delta_top1_pp"]), atol=1e-12, rtol=0)
        assert [int(row[k]) for k in ("win", "tie", "loss")] == [
            sum(x > 0 for x in drifts), drifts.count(0), sum(x < 0 for x in drifts)]
    assert len(comparison) == len(shots) * (len(methods) - 1)
    dev_ids = {(r["dataset"], int(r["shot"]), int(r["seed"]), r["method"]) for r in dev}
    assert len(dev) == len(dev_ids) == 3240 and {r[2] for r in dev_ids} == set(seeds)
    print(f"PASS: {len(dev)} development cells, {len(row_scores)} formal seed-method cells, "
          f"{len(country_scores)} anonymous country contrasts and complete accuracy/F1/mAP summaries.")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("finalization", type=Path)
    verify(args.parse_args().finalization)
