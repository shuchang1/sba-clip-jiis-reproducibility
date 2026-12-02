"""Describe comparator and correction behavior from the already frozen score files."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from audit_development import SEEDS, sha
from final_round import write_json
from flair_analysis import BOOTSTRAP_REPS, BOOTSTRAP_SEED, pooled_effect
from fmow_analysis import top_count_interval
from fmow_confirm import SHOTS, pair_key
from fmow_data import json_value
from run_cached import load

METHODS = ("complete", "residual_consistency", "taskres", "ungated_canonical",
           "trust_gate", "class_shrinkage", "transform_consistency")


def compare(run, output):
    completed = json_value(run/"flair-score-complete.json")
    design = json_value(run/"flair-confirmation-lock.json")
    score_lock = run/"flair-score-lock.json"
    if completed["score_lock_sha256"] != sha(score_lock) or (
            json_value(score_lock)["test_feature_cache_sha256"] != sha(run/"features-test.pt")):
        raise ValueError("This diagnostic requires the sealed test scores and IDs.")
    source = load(run/"features-test.pt")
    targets = source["y"].numpy()
    _, group, sizes = np.unique(source["groups"], return_inverse=True, return_counts=True)
    lookup = {m: design["methods"].index(m) for m in METHODS}
    by_model = {m: np.empty((len(SHOTS), len(SEEDS), len(sizes)), dtype=np.int64) for m in METHODS}
    flips = defaultdict(lambda: {"both_correct": 0, "both_wrong": 0, "method_only": 0, "parent_only": 0})
    for i, shot in enumerate(SHOTS):
        for j, seed in enumerate(SEEDS):
            key = pair_key(shot, seed)
            path = run/f"flair-score-{key}.npy"
            if sha(path) != completed["scores"][key]:
                raise ValueError("A frozen predictor output changed.")
            raw = np.load(path, allow_pickle=False)
            correct = (raw[:, 0].argmax(-1) == targets)
            parent = correct[lookup["residual_consistency"]]
            for name, index in lookup.items():
                cell = correct[index]
                by_model[name][i,j] = np.bincount(group, weights=cell, minlength=len(sizes))
                counts = flips[name, shot]
                counts["both_correct"] += int((parent & cell).sum())
                counts["both_wrong"] += int((~parent & ~cell).sum())
                counts["method_only"] += int((~parent & cell).sum())
                counts["parent_only"] += int((parent & ~cell).sum())
    draws = np.random.default_rng(BOOTSTRAP_SEED).multinomial(
        len(sizes), np.full(len(sizes), 1/len(sizes)), size=BOOTSTRAP_REPS)
    results = {}
    for name, matrix in by_model.items():
        diff = by_model["complete"] - matrix
        results[name] = {"low_shot_accuracy_pct": float(100*matrix[:2].sum(-1).mean()/len(targets)),
                         "full_minus_method_spatial": pooled_effect(diff[:2], sizes, draws),
                         "full_minus_method_seed": top_count_interval(diff[:2].sum(axis=(0,2)), 2*len(targets)),
                         "correctness_events_vs_parent": {str(shot): flips[name,shot] for shot in SHOTS}}
    write_json(output, {"scope": "descriptive contrasts on already exposed fixed scores",
                        "score_completion_sha256": sha(run/"flair-score-complete.json"),
                        "contrasts": results})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare(args.run, args.output)
