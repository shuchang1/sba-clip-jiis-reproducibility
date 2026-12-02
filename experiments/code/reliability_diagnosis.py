"""Read the already exposed fMoW score/fit traces without selecting a new head."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from audit_development import SEEDS, sha
from final_round import set_threads, write_csv, write_json
from fmow_confirm import SHOTS, make_block, pair_key
from fmow_data import json_value
from reliability_adaptation import support_evidence
from run_cached import load
from src.models.modules import squared_logit_differences


def mean(row, key):
    return float(np.mean([r[key] for r in row]))


def exposed_fmow(args):
    lock_path = args.run / "score-lock.json"
    lock = json_value(lock_path)
    sealed = json_value(args.run / "score-complete.json")
    test_path = args.raw / "features-test.pt"
    if sha(lock_path) != sealed["score_lock_sha256"] or sha(test_path) != lock["test_cache_sha256"]:
        raise ValueError("Historical input does not match its score lock.")
    test = load(test_path)
    y = test["y"].numpy()
    names = lock["methods"]
    candidate, parent = (names.index(lock[k]) for k in ("candidate", "comparator"))
    group_codes, country = np.unique(test["groups"], return_inverse=True)
    classes, n_sites = test["classes"], len(y)
    categories = ("canonical", "reflection", "crop")
    by_group = Counter()
    by_case = Counter()
    support_metrics = defaultdict(list)
    heads = json_value(args.run / "heads-lock.json")
    records = heads["heads_sha256"]
    for shot in SHOTS:
        for seed in SEEDS:
            key = pair_key(shot, seed)
            path = args.run / f"score-{key}.npy"
            if sha(path) != sealed["score_sha256"][key]:
                raise ValueError(f"Changed historical score {key}")
            scores = np.load(path, allow_pickle=False)
            if scores.shape != (len(names), 3, n_sites, len(classes)) or not np.isfinite(scores).all():
                raise ValueError(f"Historical malformed score block {key}")
            predictions = scores[[candidate, parent]].argmax(axis=-1)
            for j, view in enumerate(categories):
                a, b = predictions[:, j]
                correct_a, correct_b = a == y, b == y
                for i in range(n_sites):
                    label = int(y[i])
                    increases_error = int(correct_b[i]) - int(correct_a[i])
                    group = shot, view, int(country[i]) + 1, label
                    by_group[group + ("n",)] += 1
                    by_group[group + ("delta",)] -= increases_error
                    by_group[group + ("candidate_success",)] += int(correct_a[i])
                    by_group[group + ("parent_success",)] += int(correct_b[i])
                    if increases_error:
                        by_case[shot, view, label, int(a[i]), int(b[i]), increases_error] += 1
            fit, _ = make_block(args.raw, seed, shot)
            fit_path = args.run / f"heads-{key}.pt"
            if sha(fit_path) != records[key]:
                raise ValueError(f"Changed historical head {key}")
            fitted = load(fit_path)
            stability = squared_logit_differences
            d = fit.views[:, 1:] - fit.views[:, :1]
            t = fit.text_features.T
            base = stability(d, t, fit.logit_scale).mean(-1)
            evidence = support_evidence(fit.views, fit.labels, len(classes))
            for name in ("sba", "view_shared_scale", "view_uniform_scale", "residual_consistency"):
                weights = fitted[name]["weight"]
                deviation = stability(d, weights, fit.logit_scale).mean(-1) - base
                opposite = deviation[:, 0] * deviation[:, 1] < 0
                masked = (deviation.sum(1) <= 1e-6) & (deviation.max(1).values > 1e-6)
                support_metrics[shot, name].append({
                    "opposite_sign_fraction": float(opposite.float().mean()),
                    "positive_view_hidden_fraction": float(masked.float().mean()),
                    "reflection_reference_energy": float(base[:, 0].mean()),
                    "crop_reference_energy": float(base[:, 1].mean()),
                    "reflection_signed_excess": float(deviation[:, 0].mean()),
                    "crop_signed_excess": float(deviation[:, 1].mean()),
                    "reference_denominator_cv": float((base.mean(-1).std() /
                        (base.mean(-1).mean() + base.mean(-1).median() + 1e-6))),
                    "canonical_margin_se": float(evidence["margin_se"].mean()),
                    "reflection_trust": float(evidence["view_trust"][:, 0].mean()),
                    "crop_trust": float(evidence["view_trust"][:, 1].mean()),
                })
    fields = ("n", "delta", "candidate_success", "parent_success")
    group_rows = [{"shot": shot, "view": view, "country_block": group, "class": classes[c],
                   **{field: by_group[shot, view, group, c, field] for field in fields}}
                  for shot, view, group, c in sorted({k[:-1] for k in by_group})]
    case_rows = [{"shot": shot, "view": view, "truth": classes[c], "candidate": classes[a],
                  "parent": classes[b], "winner": "parent" if sign > 0 else "candidate", "events": count}
                 for (shot, view, c, a, b, sign), count in sorted(by_case.items())]
    support_rows = [{"shot": shot, "method": name, **{k: mean(rows, k) for k in rows[0]}}
                    for (shot, name), rows in sorted(support_metrics.items())]
    view_rows = []
    for shot in SHOTS:
        for view in categories:
            subset = [row for row in group_rows if row["shot"] == shot and row["view"] == view]
            delta, total = (sum(row[key] for row in subset) for key in ("delta", "n"))
            countries = [sum(r["delta"] for r in subset if r["country_block"] == g + 1)
                         for g in range(len(group_codes))]
            view_rows.append({"shot": shot, "view": view, "paired_top1_pp": 100 * delta / total,
                              "country_wtl": [sum(d > 0 for d in countries), sum(d == 0 for d in countries),
                                              sum(d < 0 for d in countries)]})
    release = {"analysis_scope": "exposed historical; fixed scores and heads", "test_sites": n_sites,
               "country_blocks": len(group_codes), "source_score_lock_sha256": sha(lock_path),
               "source_score_completion_sha256": sha(args.run / "score-complete.json"),
               "support_statistics": support_rows, "view_statistics": view_rows}
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "fmow-exposed-strata.csv", group_rows)
    write_csv(args.output / "fmow-exposed-error-transitions.csv", case_rows)
    write_json(args.output / "fmow-exposed-diagnosis.json", release)
    print(f"Verified all {len(SHOTS)*len(SEEDS)} old pairs; wrote {len(group_rows)} grouped rows.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "raw", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    set_threads()
    exposed_fmow(parser.parse_args())
