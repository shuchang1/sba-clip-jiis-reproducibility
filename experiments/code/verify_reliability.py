"""Independently recompute published paired counts and qualification from release tables."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.stats import t

from fmow_data import digest


def read_csv(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def read_json(path):
    return json.loads(path.read_text())


def verify(final):
    design_path = final/"flair-confirmation-lock.json"
    design = read_json(design_path)
    score_lock = read_json(final/"flair-score-lock.json")
    result = read_json(final/"flair-result.json")
    completed = final/"flair-score-complete.json"
    if (digest(design_path) != result["design_sha256"] or score_lock["design_sha256"] != result["design_sha256"]
            or digest(final/"PROTOCOL_LOCK.md") != design["protocol_sha256"]
            or digest(completed) != result["score_completion_sha256"]
            or digest(final/"flair-role-receipt.json") != design["role_receipt_sha256"]
            or digest(final/"flair-source.json") != design["source_spec_sha256"]):
        raise ValueError("Released FLAIR artifacts do not match the frozen identities.")
    with ZipFile(final/"reliability-development-per-seed.zip") as archive:
        for index, count in enumerate((4140, 1620, 1080, 720), 1):
            score = read_json(final/f"reliability-development-{index}-result.json")
            filename = f"development-{index}-per-seed.csv"
            rows = list(csv.DictReader(archive.read(filename).decode().splitlines()))
            lock_path = final / f"reliability-development-{index}-lock.json"
            locked = read_json(lock_path)
            identities = {(r["dataset"], int(r["shot"]), int(r["seed"]), r["method"]) for r in rows}
            expected = {(d, s, i, m) for d, s in locked["panels"] for i in locked["seeds"] for m in locked["methods"]}
            if len(rows) != count or identities != expected or digest(lock_path) != score["lock_sha256"]:
                raise ValueError("Released development rows or lock are incomplete.")
            for method, stats in score["fit_only_evaluation"].items():
                selected = [100*int(r["eval_correct"])/int(r["eval_size"])
                            for r in rows if r["method"] == method and int(r["shot"]) in {4, 8}]
                np.testing.assert_allclose(np.mean(selected), stats["low_top1"], atol=1e-9, rtol=0)
    methods, shots, seeds = (design[key] for key in ("methods", "shots", "seed_ids"))
    accuracy = {(int(r["shot"]), int(r["seed"]), r["method"]): int(r["correct"])
                for r in read_csv(final/"flair-per-seed.csv")}
    expected = {(shot, seed, method) for shot in shots for seed in seeds for method in methods}
    if set(accuracy) != expected or len(accuracy) != result["complete_cells"]:
        raise ValueError("Invalid FLAIR per-seed score matrix.")
    rows = read_csv(final/"flair-by-block.csv")
    sizes = np.array([int(r["sites"]) for r in rows if int(r["shot"]) == shots[0] and int(r["seed"]) == seeds[0]])
    if sizes.sum() != design["test_rows"] or len(sizes) != design["test_blocks"]:
        raise ValueError("Invalid FLAIR group sizes.")
    per_block = {(int(r["shot"]), int(r["seed"]), int(r["block"])): int(r["paired_difference"]) for r in rows}
    if len(per_block) != len(rows) or len(per_block) != len(shots) * len(seeds) * len(sizes):
        raise ValueError("Invalid FLAIR geographic matrix.")
    effects = np.array([[[per_block[shot, seed, g + 1] for g in range(len(sizes))]
                         for seed in seeds] for shot in shots])
    nominee, parent = design["nominee"], design["comparator"]
    individual = np.array([[accuracy[shot, seed, nominee] - accuracy[shot, seed, parent]
                            for seed in seeds] for shot in shots])
    np.testing.assert_array_equal(effects.sum(-1), individual)
    weights = np.random.default_rng(20261123).multinomial(len(sizes), np.repeat(1/len(sizes), len(sizes)), 20_000)
    for label, subset in zip(("4", "8", "16", "4/8"), ([0], [1], [2], [0, 1]), strict=True):
        reported = result["paired_top1"][label]
        sample = individual[subset].mean(axis=0) * (100/sizes.sum())
        span = t.ppf(.975, len(seeds)-1) * sample.std(ddof=1)/np.sqrt(len(seeds))
        np.testing.assert_allclose(reported["seed_interval"]["ci95"], [sample.mean()-span, sample.mean()+span],
                                   rtol=0, atol=1e-12)
        blocks = effects[subset].sum(axis=(0, 1))
        denominators = (weights @ sizes) * len(subset)*len(seeds)
        np.testing.assert_allclose(reported["site_bootstrap"]["ci95_pp"],
                                   np.percentile(100*(weights @ blocks)/denominators, (2.5, 97.5)),
                                   rtol=0, atol=1e-10)
        np.testing.assert_allclose(reported["site_bootstrap"]["mean_pp"], sample.mean(), rtol=0, atol=1e-12)
    return {"development_cells": 7560, "flair_cells": len(expected), "paired_spatial_rows": len(rows),
            "primary_rerendered": result["paired_top1"]["4/8"]["site_bootstrap"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("final", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.final), indent=2))
