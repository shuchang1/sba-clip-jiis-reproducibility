"""Aggregate the single sealed FLAIR cohort without refitting or rescoring."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from audit_development import SEEDS, sha
from final_round import csv_rows, write_csv, write_json
from flair_confirm import SHOTS, TIMING_ROUNDS, TIMING_SEEDS, pair_key
from fmow_analysis import score_metrics, top_count_interval
from fmow_data import json_value
from run_cached import load

BOOTSTRAP_SEED = 20261123
BOOTSTRAP_REPS = 20_000
WORST_GROUP_MIN_SITES = 8
PERCENT_METRICS = ("macro_f1_pct", "class_map_pct", "nll")
COUNT_METRICS = ("correct", "reflect_correct", "crop_correct", "reflect_changes", "crop_changes")


def pooled_effect(effect, sizes, weights):
    blocks = effect.mean(axis=(0, 1))
    n_sites = sizes.sum()
    resamples = 100 * (weights @ blocks) / (weights @ sizes)
    loo = 100 * (blocks.sum() - blocks) / (n_sites - sizes)
    return {"mean_pp": float(100 * blocks.sum() / n_sites),
            "ci95_pp": np.percentile(resamples, [2.5, 97.5]).tolist(),
            "leave_one_block_out_pp": [float(loo.min()), float(loo.max())],
            "block_wtl": [int(np.sum(fn(blocks, 0))) for fn in (np.greater, np.equal, np.less)]}


def timing_summary(path, candidate, parent):
    records = csv_rows(path)
    paired = defaultdict(dict)
    for row in records:
        key = tuple(int(row[k]) for k in ("repeat", "shot", "seed"))
        if row["method"] in paired[key]:
            raise ValueError("Duplicated timing measurement.")
        paired[key][row["method"]] = row
    expected = {(rep, shot, seed) for rep in range(TIMING_ROUNDS) for shot in SHOTS for seed in TIMING_SEEDS}
    if set(paired) != expected or any(set(b) != {candidate, parent} for b in paired.values()):
        raise ValueError("Incomplete timing pairs.")
    out = {}
    for field in ("fit_ms", "batch_us"):
        a = np.asarray([float(r[candidate][field]) for r in paired.values()])
        b = np.asarray([float(r[parent][field]) for r in paired.values()])
        first = np.asarray([r[candidate]["order"] == "1" for r in paired.values()])
        if any({r[candidate]["order"], r[parent]["order"]} != {"1", "2"} for r in paired.values()):
            raise ValueError("Paired timing order is incorrect.")
        out[field] = {"candidate_median": float(np.median(a)), "parent_median": float(np.median(b)),
                      "paired_median": float(np.median(a - b)), "IQR": np.percentile(a - b, [25, 75]).tolist(),
                      "range": [float((a - b).min()), float((a - b).max())],
                      "candidate_first_median": float(np.median((a-b)[first])),
                      "candidate_second_median": float(np.median((a-b)[~first])), "pairs": len(a)}
    return out


def inspect(args):
    run = args.run
    design_path = run / "flair-confirmation-lock.json"
    score_path = run / "flair-score-lock.json"
    complete_path = run / "flair-score-complete.json"
    test_path = run / "features-test.pt"
    design = json_value(design_path)
    score_lock, complete = (json_value(p) for p in (score_path, complete_path))
    if (complete["score_lock_sha256"] != sha(score_path) or score_lock["design_sha256"] != sha(design_path)
            or score_lock["analysis_sha256"] != sha(Path(__file__)) or score_lock["test_feature_cache_sha256"] != sha(test_path)):
        raise ValueError("Frozen analysis, score and feature identities did not match.")
    test = load(test_path)
    y = test["y"].numpy().astype(np.int64)
    n = len(y)
    classes = test["classes"]
    names = design["methods"]
    nominee, parent = design["nominee"], design["comparator"]
    candidate_index, parent_index = names.index(nominee), names.index(parent)
    crop_kept = np.asarray(test["crop_preserves_label"])
    groups, inverse, sizes = np.unique(test["groups"], return_inverse=True, return_counts=True)
    if (n != design["test_rows"] or len(sizes) != design["test_blocks"] or not crop_kept.any()
            or complete["valid_cells"] != len(names) * len(SHOTS) * len(SEEDS)):
        raise ValueError("Incomplete independent site or score cohort.")
    fit_path = run / "flair-fit-per-seed.csv"
    if json_value(run / "flair-heads-receipt.json")["fit_csv_sha256"] != sha(fit_path):
        raise ValueError("Changed paired fit tables.")
    summary_by = defaultdict(list)
    effect = np.zeros((len(SHOTS), len(SEEDS), len(sizes)), dtype=np.int64)
    test_rows, group_rows, class_rows = [], [], []
    counts_by_method = np.zeros((len(SHOTS), len(SEEDS), len(names)), dtype=np.int64)
    for j, shot in enumerate(SHOTS):
        for k, seed in enumerate(SEEDS):
            key = pair_key(shot, seed)
            path = run / f"flair-score-{key}.npy"
            if sha(path) != complete["scores"][key]:
                raise ValueError(f"Changed frozen score block {key}")
            scores = np.load(path, allow_pickle=False)
            if scores.shape != (len(names), 3, n, len(classes)) or not np.isfinite(scores).all():
                raise ValueError("Invalid score shape or values.")
            predicted = scores.argmax(-1)
            for m, name in enumerate(names):
                precision, correctness, f1, ap = score_metrics(scores[m, 0], predicted[m], y, len(classes))
                nll = torch.nn.functional.cross_entropy(torch.from_numpy(scores[m, 0]), torch.from_numpy(y)).item()
                block_correct = np.bincount(inverse, weights=correctness[0], minlength=len(sizes)).astype(np.int64)
                worst = float(100 * (block_correct[sizes >= WORST_GROUP_MIN_SITES]
                                     / sizes[sizes >= WORST_GROUP_MIN_SITES]).min())
                counts_by_method[j, k, m] = precision["correct"]
                stats = {"shot": shot, "seed": seed, "method": name, "sites": n, **precision,
                         "nll": nll, "crop_kept_correct": int(correctness[2][crop_kept].sum()),
                         "crop_kept_sites": int(crop_kept.sum()), "worst_block_top1_pct": worst}
                test_rows.append(stats)
                summary_by[shot, name].append(stats)
                if m in (candidate_index, parent_index):
                    for l, class_name in enumerate(classes):
                        members = y == l
                        class_rows.append({"shot": shot, "seed": seed, "method": name, "class": class_name,
                                           "sites": int(members.sum()), "correct": int(correctness[0][members].sum()),
                                           "crop_correct": int(correctness[2][members].sum()),
                                           "f1_pct": float(100*f1[l]), "ap_pct": float(100*ap[l])})
            correct = predicted[[candidate_index, parent_index], 0] == y
            delta = correct[0].astype(np.int64) - correct[1]
            block_diff = np.bincount(inverse, weights=delta, minlength=len(sizes)).astype(np.int64)
            effect[j, k] = block_diff
            for g, ds in enumerate(block_diff):
                group_rows.append({"shot": shot, "seed": seed, "block": g+1, "sites": int(sizes[g]),
                                   "paired_difference": int(ds)})
    difference = counts_by_method[:, :, candidate_index] - counts_by_method[:, :, parent_index]
    if not np.array_equal(effect.sum(-1), difference):
        raise ValueError("Geographic and seed effects do not conserve the paired correct counts.")
    weight = np.random.default_rng(BOOTSTRAP_SEED).multinomial(
        len(groups), np.full(len(groups), 1/len(groups)), size=BOOTSTRAP_REPS)
    labels = ("4", "8", "16", "4/8")
    select = [slice(i, i+1) for i in range(3)] + [slice(0, 2)]
    paired = {}
    for name, sl in zip(labels, select, strict=True):
        selected_shots = difference[sl]
        count = n * selected_shots.shape[0]
        paired[name] = {"site_bootstrap": pooled_effect(effect[sl], sizes, weight),
                        "seed_interval": top_count_interval(selected_shots.sum(0), count),
                        "nominee_top1_pct": float(100 * counts_by_method[sl, :, candidate_index].mean() / n),
                        "comparator_top1_pct": float(100 * counts_by_method[sl, :, parent_index].mean() / n)}
    summaries = []
    for (shot, method), rows in summary_by.items():
        metrics = {key: float(100*np.mean([r[key] for r in rows])/n) for key in COUNT_METRICS}
        metrics.update({key: float(np.mean([r[key] for r in rows]))
                        for key in (*PERCENT_METRICS, "worst_block_top1_pct")})
        metrics["crop_kept_top1_pct"] = float(100*np.mean([r["crop_kept_correct"] for r in rows]) / crop_kept.sum())
        method_index = names.index(method)
        diff = counts_by_method[SHOTS.index(shot), :, method_index] - counts_by_method[SHOTS.index(shot), :, parent_index]
        summaries.append({"shot": shot, "method": method, **metrics,
                          "seed_w": int((diff > 0).sum()), "seed_t": int((diff == 0).sum()),
                          "seed_l": int((diff < 0).sum())})
    ranking = sorted(names, key=lambda m: (-counts_by_method[:2, :, names.index(m)].sum(), m))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "flair-per-seed.csv", test_rows)
    write_csv(args.output / "flair-by-block.csv", group_rows)
    write_csv(args.output / "flair-class-per-seed.csv", class_rows)
    write_csv(args.output / "flair-summary.csv", summaries)
    timings = json_value(run / "flair-timing-receipt.json")
    if timings["csv_sha256"] != sha(run / "flair-paired-timing.csv"):
        raise ValueError("Timing evidence changed.")
    out = {"run_id": design["run_id"], "nominee": nominee, "comparator": parent, "method_ranking": ranking,
           "test_sites": n, "test_blocks": len(sizes), "complete_cells": len(test_rows),
           "crop_preserves_site_count": int(crop_kept.sum()), "worst_group_minimum_sites": WORST_GROUP_MIN_SITES,
           "paired_top1": paired, "timing": timing_summary(run/"flair-paired-timing.csv", nominee, parent),
           "score_completion_sha256": sha(complete_path), "fit_receipt_sha256": score_lock["heads_sha256"],
           "design_sha256": sha(design_path)}
    write_json(args.output / "flair-result.json", out)
    print("Verified score-cell and group conservation", len(test_rows), len(group_rows), flush=True)
    print("Primary top-1 contrast", paired["4/8"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    torch.set_num_threads(1)
    inspect(parser.parse_args())
