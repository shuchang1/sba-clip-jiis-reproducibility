"""Fit-only sensitivity to uncertainty in the correction direction."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F

from audit_development import SEEDS, sha
from cached_baselines import score
from final_round import set_threads, stamp, write_csv, write_json
from fmow_data import json_value
from reliability_adaptation import EPS, GRADIENT_STEP, MAX_LOGIT_CHANGE, PARENT, fit_reliability_methods, support_evidence
from reliability_development import PANELS, development_data, lock_identity, summarize

METHODS = (PARENT, "complete", "direction_variance", "direction_and_support")


def directional_reliability(contributions):
    if len(contributions) < 2:
        raise ValueError("Direction uncertainty requires distinct support images.")
    estimate = contributions.mean(dim=0)
    noise = (contributions - estimate).square().sum(dim=(0, 1)) / (len(contributions)*(len(contributions)-1))
    scale = estimate.square().sum(dim=0)
    return (1 - noise / scale.clamp_min(EPS)).clamp(0, 1) * (scale > EPS)


@torch.no_grad()
def corrections(parent, views, labels):
    classes = parent["weight"].size(1)
    stats = support_evidence(views, labels, classes)
    weights = views.new_ones(views.shape[:2])
    weights[:, 1:] = stats["view_trust"][labels]
    weights /= weights.sum(dim=1, keepdim=True)
    probabilities = score(parent, views).softmax(-1)
    error = F.one_hot(labels, num_classes=classes).to(views)[:, None] - probabilities
    contributions = torch.einsum("nvd,nvc,nv->ndc", views, error, weights)
    reliability = directional_reliability(contributions)
    direction = GRADIENT_STEP * classes * contributions.mean(dim=0)
    clipped = direction * (MAX_LOGIT_CHANGE / direction.norm(dim=0).clamp_min(EPS)).clamp(max=1)
    factors = (reliability, reliability * stats["gate"] * stats["shrinkage"])
    return {name: ({**parent, "weight": parent["weight"] + clipped*(factor/parent["scale"])}, float(factor.mean()))
            for name, factor in zip(METHODS[2:], factors, strict=True)}


def block(args):
    dataset, shot, seed, archive, run, lock = args
    path = run/f"direction-{dataset}-{shot}-{seed}.json"
    if path.exists():
        previous = json_value(path)
        if previous["lock_sha"] != lock:
            raise ValueError("Changed fit-only direction checkpoint.")
        return previous["rows"]
    fit, x, y = development_data(archive, dataset, shot, seed)
    heads, _ = fit_reliability_methods(fit, seed, METHODS[:2])
    candidates = {m: (head, None) for m, head in heads.items()}
    candidates.update(corrections(heads[PARENT], fit.views, fit.labels))
    baseline = score(heads[PARENT], x).argmax(-1) == y
    rows = []
    for name, (head, shrink) in candidates.items():
        logits = score(head, x)
        right = logits.argmax(-1) == y
        rows.append({"dataset": dataset, "shot": shot, "seed": seed, "method": name,
                     "eval_size": len(y), "eval_correct": int(right.sum()), "eval_nll": float(F.cross_entropy(logits, y)),
                     "parent_only_correct": int((baseline & ~right).sum()),
                     "method_only_correct": int((~baseline & right).sum()), "mean_direction_weight": shrink})
    temp = path.with_suffix(".part")
    write_json(temp, {"lock_sha": lock, "rows": rows})
    temp.replace(path)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("initial", "additional", "run", "lock", "earlier"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    x = torch.ones((4, 2, 2))
    torch.testing.assert_close(directional_reliability(x), torch.ones(2))
    x[::2] = -x[::2]
    torch.testing.assert_close(directional_reliability(x), torch.zeros(2))
    args.run.mkdir(exist_ok=True, parents=True)
    identity = lock_identity(args.initial, args.additional, METHODS)
    identity["code_sha256"][Path(__file__).name] = sha(Path(__file__))
    identity["first_screen_sha256"] = sha(args.earlier)
    first = json_value(args.earlier)
    if identity["inputs_sha256"] != first["inputs_sha256"]:
        raise ValueError("The fit-only input identities differ from the first development comparison.")
    if args.lock.exists():
        if any(json_value(args.lock).get(k) != v for k,v in identity.items()):
            raise ValueError("The directional fit lock changed.")
    else:
        write_json(args.lock, {"frozen_utc": stamp(), **identity}, new=True)
    locked = sha(args.lock)
    tasks = [(d, shot, seed, args.initial if seed <= 215 else args.additional, args.run, locked)
             for d, shot in PANELS for seed in SEEDS]
    rows = []
    with ProcessPoolExecutor(max_workers=4, initializer=set_threads) as workers:
        for batch in workers.map(block,tasks):
            rows.extend(batch)
    write_csv(args.run/"per-seed.csv", rows)
    report = summarize(rows, METHODS)
    write_json(args.run/"decision.json", {"role": "fit-only development; no new confirmation",
                                          "lock_sha256": locked, "cells": len(rows), "fit_only_evaluation": report})
    print([(m, report[m]["low_top1"]) for m in METHODS], flush=True)


if __name__ == "__main__":
    main()
