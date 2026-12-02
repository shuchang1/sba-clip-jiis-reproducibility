"""Compute reproducible seed, country and failure summaries for the frozen SBA-CLIP study."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import t

from final_round import SEEDS, csv_rows, sha, write_csv, write_json
from fmow_confirm import SHOTS, TIMING_SEEDS, pair_key
from fmow_data import json_value
from run_cached import load

REPS = 20_000
BOOTSTRAP_SEED = 20261122


def mean_t(values):
    values = np.asarray(values, dtype=np.float64)
    mean = float(values.mean())
    radius = float(t.ppf(.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))
    return {"mean": mean, "ci95": [mean - radius, mean + radius]}


def top_count_interval(deltas, n_sites):
    return {**mean_t(100.0 * np.asarray(deltas) / n_sites),
            "wtl": [int(np.sum(fn(deltas, 0))) for fn in (np.greater, np.equal, np.less)]}


def ap_by_class(scores, targets, classes):
    answer = []
    for c in range(classes):
        order = np.argsort(-scores[:, c], kind="stable")
        truth = targets[order] == c
        if not np.any(truth):
            raise ValueError("Macro AP needs at least one positive site in each class.")
        ordered = scores[order, c]
        ends = np.r_[np.flatnonzero(ordered[:-1] != ordered[1:]), len(ordered) - 1]
        found = np.cumsum(truth)[ends]
        precision = found / (ends + 1)
        recall = found / truth.sum()
        answer.append(float(np.dot(precision, np.diff(np.r_[0, recall]))))
    return np.array(answer)


def f1_by_class(predicted, targets, classes):
    cm = np.bincount(targets * classes + predicted, minlength=classes ** 2).reshape(classes, classes)
    den = cm.sum(0) + cm.sum(1)
    return np.divide(2 * cm.diagonal(), den, out=np.zeros(classes), where=den != 0)


def paired_for_development(path, output):
    records = csv_rows(path)
    columns = {}
    for r in records:
        cid = r["dataset"], int(r["shot"]), int(r["seed"]), r["method"]
        if cid in columns:
            raise ValueError("Duplicate development cell.")
        columns[cid] = r
    names = {key[3] for key in columns}
    candidates = {"reliability_shrinkage": "uniform_shrinkage", "view_shared_scale": "view_uniform_scale"}
    rows = []
    for ds in ("eurosat", "ucmerced", "overall"):
        for shot in (*SHOTS, 0):
            if (ds == "overall") != (shot == 0):
                continue
            panels = [(d, s) for d in ("eurosat", "ucmerced") for s in (4, 8)] if shot == 0 else [(ds, shot)]
            for candidate, ablation in candidates.items():
                for control in sorted(names - {candidate}) if shot == 0 else (
                        "sba", "per_view_sba", "residual_consistency", ablation):
                    deltas, val, selected = [], [], []
                    for seed in SEEDS:
                        delta, accuracy = [], []
                        for dataset, n_shot in panels:
                            a = columns[dataset, n_shot, seed, candidate]
                            c = columns[dataset, n_shot, seed, control]
                            if a["val_size"] != c["val_size"]:
                                raise ValueError("Unpaired development denominators.")
                            n = int(a["val_size"])
                            delta.append(100 * (int(a["val_correct"]) - int(c["val_correct"])) / n)
                            accuracy.append(100 * int(a["val_correct"]) / n)
                            if a["mean_shrink_factor"]:
                                selected.append(float(a["mean_shrink_factor"]))
                        deltas.append(np.mean(delta))
                        val.append(np.mean(accuracy))
                    interval = mean_t(deltas)
                    rows.append({"dataset": ds, "shot": shot or "4/8", "candidate": candidate, "control": control,
                                 "candidate_mean_pct": float(np.mean(val)), "delta_pp": interval["mean"],
                                 "seed_ci_low_pp": interval["ci95"][0], "seed_ci_high_pp": interval["ci95"][1],
                                 "win": int(np.sum(np.array(deltas) > 0)), "tie": int(np.sum(np.array(deltas) == 0)),
                                 "loss": int(np.sum(np.array(deltas) < 0)),
                                 "mean_shrink_factor": float(np.mean(selected)) if selected else ""})
    write_csv(output, rows)


def score_metrics(canonical, predictions, targets, classes):
    pred = predictions[0]
    f1 = f1_by_class(pred, targets, classes)
    ap = ap_by_class(canonical, targets, classes)
    correct = predictions == targets
    row = {"correct": int(correct[0].sum()), "macro_f1_pct": 100 * float(f1.mean()),
           "class_map_pct": 100 * float(ap.mean()), "reflect_correct": int(correct[1].sum()),
           "crop_correct": int(correct[2].sum()), "reflect_changes": int((predictions[1] != pred).sum()),
           "crop_changes": int((predictions[2] != pred).sum())}
    return row, correct, f1, ap


def bootstrap_groups(group_effects, group_sizes, weights, n_shots):
    effect = group_effects.sum(axis=(0, 1), dtype=np.int64)
    denom = n_shots * len(SEEDS)
    draws = 100 * (weights @ effect) / (denom * (weights @ group_sizes))
    sites = int(group_sizes.sum())
    loo = 100 * (effect.sum() - effect) / (denom * (sites - group_sizes))
    return {"mean": float(100 * effect.sum() / (denom * sites)),
            "ci95": np.percentile(draws, [2.5, 97.5]).tolist(),
            "leave_one_country_out_min_pp": float(loo.min()), "leave_one_country_out_max_pp": float(loo.max()),
            "country_win_tie_loss": [int(np.sum(fn(effect, 0))) for fn in (np.greater, np.equal, np.less)]}


def paired_timing(path, candidate, comparator):
    rows = csv_rows(path)
    keys = {(r["method"], int(r["shot"]), int(r["seed"])): r for r in rows}
    expected = {(m, s, seed) for s in SHOTS for seed in TIMING_SEEDS for m in (candidate, comparator)}
    if set(keys) != expected or len(keys) != len(rows):
        raise ValueError("Timing matrix is incomplete.")
    for _, shot, seed in expected:
        if {keys[candidate, shot, seed]["order"], keys[comparator, shot, seed]["order"]} != {"1", "2"}:
            raise ValueError("A timing pair lacks a distinct measurement order.")
    summary = {}
    for field in ("fit_ms", "batch_us"):
        a, b, order = zip(*[(float(keys[candidate, s, seed][field]), float(keys[comparator, s, seed][field]),
                             int(keys[candidate, s, seed]["order"])) for s in SHOTS for seed in TIMING_SEEDS])
        delta = np.array(a) - b
        first = np.array(order) == 1
        summary[field] = {"candidate_median": float(np.median(a)), "comparator_median": float(np.median(b)),
                          "paired_delta_median": float(np.median(delta)),
                          "paired_delta_range": [float(delta.min()), float(delta.max())],
                          "first_median_delta": float(np.median(delta[first])),
                          "second_median_delta": float(np.median(delta[~first])),
                          "pair_count": len(delta)}
    return summary


def assert_close_rows(lock, fit_rows, test_rows):
    expected = {(shot, seed, name) for shot in SHOTS for seed in SEEDS for name in lock["methods"]}
    for rows in (fit_rows, test_rows):
        identities = {(int(r["shot"]), int(r["seed"]), r["method"]) for r in rows}
        if identities != expected or len(rows) != len(expected):
            raise ValueError("Seed/method matrix is incomplete.")


def confirm(args):
    lock_path = args.run / "score-lock.json"
    lock, completed = json_value(lock_path), json_value(args.run / "score-complete.json")
    if completed["score_lock_sha256"] != sha(lock_path) or lock["test_cache_sha256"] != sha(args.raw / "features-test.pt"):
        raise ValueError("Analysis inputs do not match the frozen scoring identity.")
    if lock["analysis_code_sha256"] != sha(Path(__file__)):
        raise ValueError("Analysis code changed after scoring lock.")
    test = load(args.raw / "features-test.pt")
    labels = test["y"].numpy().astype(np.int64)
    classes = len(test["classes"])
    groups, group_id, group_sizes = np.unique(test["groups"], return_inverse=True, return_counts=True)
    n, n_groups = len(labels), len(groups)
    n_shot, n_seed = len(SHOTS), len(SEEDS)
    names = lock["methods"]
    candidate, comparator = lock["candidate"], lock["comparator"]
    chosen, reference = names.index(candidate), names.index(comparator)
    ground = np.bincount(labels, minlength=classes)
    if (ground == 0).any() or n != lock["test_sites"] or completed["valid_cells"] != n_shot * n_seed * len(names):
        raise ValueError("Invalid truth coverage or incomplete score cells.")
    n_methods = len(names)
    all_correct = np.empty((n_shot, n_seed, n_methods), dtype=np.int64)
    group_effects = np.empty((n_shot, n_seed, n_groups), dtype=np.int64)
    fit_rows = csv_rows(args.run / "fit-per-seed.csv")
    fits = {(int(r["shot"]), int(r["seed"]), r["method"]): r for r in fit_rows}
    test_rows, group_rows, failure_rows = [], [], []
    shaped_stats = Counter()
    failures_by_class = Counter()
    for j, shot in enumerate(SHOTS):
        for k, seed in enumerate(SEEDS):
            key = pair_key(shot, seed)
            score_path = args.run / f"score-{key}.npy"
            if sha(score_path) != completed["score_sha256"][key]:
                raise ValueError(f"Altered score array for {key}.")
            cell = np.load(score_path, allow_pickle=False)
            if cell.shape != (n_methods, 3, n, classes) or not np.isfinite(cell).all():
                raise ValueError(f"Invalid predictions for {key}.")
            labels_by_method = cell.argmax(axis=-1)
            for m, method in enumerate(names):
                row, correct, f1, ap = score_metrics(cell[m, 0], labels_by_method[m], labels, classes)
                all_correct[j, k, m] = row["correct"]
                meta = fits[shot, seed, method]
                row_fit = {a: meta[a] for a in (
                    "epoch", "updates", "selection_checks", "selection_labels", "support_labels",
                    "trainable_parameters", "score_parameters", "support_masked_fraction", "support_view_excess",
                    "fit_cpu_s")}
                test_rows.append({"shot": shot, "seed": seed, "method": method, "sites": n, **row, **row_fit})
                for c in range(classes):
                    shaped_stats[shot, method, c, "f1_total"] += f1[c]
                    shaped_stats[shot, method, c, "ap_total"] += ap[c]
            fitted = labels_by_method[chosen, 0]
            base = labels_by_method[reference, 0]
            delta = (fitted == labels).astype(np.int64) - (base == labels)
            group_effects[j, k] = np.bincount(group_id, weights=delta, minlength=n_groups).astype(np.int64)
            for group, diff in enumerate(group_effects[j, k]):
                group_rows.append({"shot": shot, "seed": seed, "country_block": group + 1,
                                   "sites": int(group_sizes[group]), "paired_correct_difference": int(diff)})
            for i in np.flatnonzero((delta != 0) | ((fitted != labels) & (base != labels))):
                case = "candidate_only" if delta[i] > 0 else "comparator_only" if delta[i] < 0 else "both_wrong"
                failures_by_class[shot, int(labels[i]), case, int(fitted[i]), int(base[i])] += 1
                failure_rows.append({"shot": shot, "seed": seed, "source_id": test["ids"][i],
                                     "truth": int(labels[i]), "candidate": int(fitted[i]),
                                     "comparator": int(base[i]), "case": case})
    assert_close_rows(lock, fit_rows, test_rows)
    if not np.array_equal(group_effects.sum(axis=2), all_correct[:, :, chosen] - all_correct[:, :, reference]):
        raise ValueError("Country totals disagree with the paired-seed effects.")
    args.output.mkdir(exist_ok=True, parents=True)
    write_csv(args.output / "confirmation-per-seed.csv", test_rows)
    write_csv(args.output / "confirmation-country-paired.csv", group_rows)
    write_csv(args.run / "site-cases-local.csv", failure_rows)

    weights = np.random.default_rng(BOOTSTRAP_SEED).multinomial(n_groups, np.full(n_groups, 1 / n_groups), size=REPS)
    primary_delta = all_correct[:2, :, chosen] - all_correct[:2, :, reference]
    primary = {
        "country_bootstrap": bootstrap_groups(group_effects[:2], group_sizes, weights, 2),
        "paired_seeds": top_count_interval(primary_delta.sum(axis=0), n * 2),
        "candidate_top1_pct": float(100 * all_correct[:2, :, chosen].mean() / n),
        "comparator_top1_pct": float(100 * all_correct[:2, :, reference].mean() / n),
    }
    by_shot = {}
    paired = []
    summaries = []
    numeric = ("correct", "macro_f1_pct", "class_map_pct", "reflect_correct", "crop_correct",
               "reflect_changes", "crop_changes")
    for i, shot in enumerate(SHOTS):
        delta = all_correct[i, :, chosen] - all_correct[i, :, reference]
        by_shot[str(shot)] = {"country_bootstrap": bootstrap_groups(group_effects[i:i + 1], group_sizes, weights, 1),
                              "paired_seeds": top_count_interval(delta, n)}
        method_rows = {}
        for method in names:
            kept = [r for r in test_rows if r["shot"] == shot and r["method"] == method]
            method_rows[method] = np.array([[float(r[col]) for col in numeric] for r in kept])
            averaged = method_rows[method].mean(axis=0)
            for col in (0, 3, 4, 5, 6):
                averaged[col] *= 100 / n
            summaries.append({"shot": shot, "method": method, **dict(zip(numeric, averaged.tolist()))})
        for j, method in enumerate(names):
            if method == candidate:
                continue
            diff = all_correct[i, :, chosen] - all_correct[i, :, j]
            stats = top_count_interval(diff, n)
            after = (method_rows[candidate] - method_rows[method]).mean(axis=0)
            for col in (0, 3, 4, 5, 6):
                after[col] *= 100 / n
            paired.append({
                "shot": shot, "candidate": candidate, "control": method, "delta_top1_pp": stats["mean"],
                "seed_ci_low_pp": stats["ci95"][0], "seed_ci_high_pp": stats["ci95"][1],
                "win": stats["wtl"][0], "tie": stats["wtl"][1], "loss": stats["wtl"][2],
                **{f"delta_{key}": float(after[idx]) for idx, key in enumerate(numeric) if idx != 0},
            })
    write_csv(args.output / "confirmation-summary.csv", summaries)
    write_csv(args.output / "confirmation-paired.csv", paired)
    write_csv(args.output / "confirmation-class-metrics.csv", [
        {"shot": shot, "method": method, "class": name, "test_sites": int(ground[c]),
         "mean_f1_pct": 100 * shaped_stats[shot, method, c, "f1_total"] / len(SEEDS),
         "mean_ap_pct": 100 * shaped_stats[shot, method, c, "ap_total"] / len(SEEDS)}
        for shot in SHOTS for method in names for c, name in enumerate(test["classes"])
    ])
    write_csv(args.output / "confirmation-failure-counts.csv", [
        {"shot": shot, "class": test["classes"][c], "case": case,
         "predicted_candidate": test["classes"][a], "predicted_comparator": test["classes"][b], "seed_site_cases": count}
        for (shot, c, case, a, b), count in sorted(failures_by_class.items())
    ])
    empirical_order = sorted(names, key=lambda name: (-all_correct[:2, :, names.index(name)].sum(), name))
    result = {
        "run_id": "fmow-20261122", "test_sites": n, "test_country_blocks": n_groups,
        "class_counts": dict(zip(test["classes"], ground.tolist())),
        "methods": lock["methods"], "shots": list(SHOTS), "complete_seed_list": lock["seeds"],
        "score_lock_sha256": sha(lock_path), "score_completion_sha256": sha(args.run / "score-complete.json"),
        "candidate": candidate, "comparator": comparator, "ablation": lock["ablation"],
        "primary_low_shot_top1": primary, "shots_matched_control": by_shot, "bootstrap_reps": REPS,
        "bootstrap_seed": BOOTSTRAP_SEED, "empirical_low_shot_top1_order_descriptive": empirical_order,
        "valid_cells": completed["valid_cells"], "missing_cells": completed["missing_cells"],
        "nonfinite_cells": completed["nonfinite_cells"], "test_score_wall_s": completed["wall_s"],
        "paired_timing": paired_timing(args.run / "paired-timing.csv", candidate, comparator),
    }
    write_json(args.output / "confirmation-result.json", result, new=True)
    print(result["primary_low_shot_top1"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--development-input", type=Path)
    args = parser.parse_args()
    if args.development_input:
        paired_for_development(args.development_input, args.output)
    elif args.raw and args.run:
        confirm(args)
    else:
        parser.error("Specify development input or both frozen confirmation paths.")


if __name__ == "__main__":
    main()
