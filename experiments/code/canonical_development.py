"""Reproduce the canonical update and isolate what it adds on frozen development data."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from audit_development import SEEDS, sha
from cached_baselines import score
from canonical_refresh import CANDIDATE, CONTINUATION, PARENT, TASKRES_UPDATE, cache_labels, fit_methods, refresh_limits, reuse_labels
from final_round import set_threads, stamp, write_csv, write_json
from fmow_analysis import ap_by_class, f1_by_class, mean_t
from reliability_development import PANELS, development_data, lock_identity

METHODS = (PARENT, "taskres", CANDIDATE, CONTINUATION, TASKRES_UPDATE, "legacy_canonical",
           "transform_consistency", "complete", "text_probe", "linear_probe", "view_uniform_scale")


def block(job):
    archive, dataset, shot, seed, run, lock = job
    path = run / f"pair-{dataset}-{shot:02d}-{seed}.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old["design_sha256"] != lock or [r["method"] for r in old["rows"]] != list(METHODS):
            raise ValueError("Existing development pair differs from its intent.")
        return old["rows"]
    data, x, y = development_data(archive, dataset, shot, seed)
    hypotheses, fits = fit_methods(data, seed, METHODS)
    torch.testing.assert_close(hypotheses[CANDIDATE]["weight"], hypotheses["legacy_canonical"]["weight"],
                               atol=2e-7, rtol=0)
    cache = cache_labels(hypotheses[PARENT], x)
    scores = {name: score(predictor, x) for name, predictor in hypotheses.items()}
    labels = {name: logits.argmax(1) for name, logits in scores.items()}
    if not torch.equal(labels[CANDIDATE], labels["legacy_canonical"]):
        raise ValueError("The canonical-only implementation changed historical predictions.")
    rows = []
    root_correct = labels[PARENT] == y
    for name in METHODS:
        predictor = hypotheses[name]
        update = refresh_limits(hypotheses[PARENT], predictor)
        y_cached, skipped = reuse_labels(predictor, x, cache, update)
        if not torch.equal(y_cached, labels[name]):
            raise ValueError(f"An incorrect cached label was retained in development: {name}.")
        estimated = labels[name] == y
        rows.append({"dataset": dataset, "shot": shot, "seed": seed, "method": name, **fits[name],
                     "queries": len(y), "correct": int(estimated.sum()), "nll": float(F.cross_entropy(scores[name], y)),
                     "macro_f1": 100 * float(f1_by_class(labels[name].numpy(), y.numpy(), scores[name].shape[-1]).mean()),
                     "class_query_map": 100 * float(ap_by_class(scores[name].numpy(), y.numpy(), scores[name].shape[-1]).mean()),
                     "reusable": skipped, "newly_correct": int((estimated & ~root_correct).sum()),
                     "newly_wrong": int((~estimated & root_correct).sum()),
                     "weight_sha256": hashlib.sha256(predictor["weight"].numpy().tobytes()).hexdigest()})
    tmp = path.with_suffix(".part")
    write_json(tmp, {"design_sha256": lock, "rows": rows})
    tmp.replace(path)
    return rows


def report(rows):
    by_method = defaultdict(list)
    by_cell = {}
    for row in rows:
        by_method[row["method"]].append(row)
        by_cell[row["dataset"], row["shot"], row["seed"], row["method"]] = row
    if len(by_cell) != len(rows) or len(rows) != len(METHODS)*len(SEEDS)*len(PANELS):
        raise ValueError("Incomplete or duplicated development outcomes.")
    scores, comparators = {}, {}
    panels = ((d, s) for d, s in PANELS if s in (4, 8))
    low = tuple(panels)
    for name, observed in by_method.items():
        subset = [row for row in observed if (row["dataset"],row["shot"]) in low]
        scores[name] = {"top1_pct": float(np.mean([100*r["correct"]/r["queries"] for r in subset])),
                        "reuse_pct": float(np.mean([100*r["reusable"]/r["queries"] for r in subset])),
                        "macro_f1_pct": float(np.mean([r["macro_f1"] for r in subset])),
                        "class_query_map_pct": float(np.mean([r["class_query_map"] for r in subset])),
                        "panels_pct": {f"{d}/{s}": float(np.mean([100*r["correct"]/r["queries"] for r in observed
                                                                 if (r["dataset"],r["shot"])==(d,s)]))
                                       for d, s in PANELS}}
        pair = []
        for seed in SEEDS:
            delta = []
            for dataset, shot in low:
                old = by_cell[dataset,shot,seed,name]
                new = by_cell[dataset,shot,seed,CANDIDATE]
                if old["queries"] != new["queries"]:
                    raise ValueError("An unmatched development comparator was supplied.")
                delta.append(100*(new["correct"]-old["correct"])/old["queries"])
            pair.append(np.mean(delta))
        comparators[name] = mean_t(pair)
    return {"methods": scores, "difference_candidate_minus": comparators, "cells": len(rows),
            "scope": "Reused development identities. Seed intervals condition on the available images."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("initial", "additional", "run", "lock"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.run.mkdir(exist_ok=True, parents=True)
    expected = lock_identity(args.initial, args.additional, METHODS)
    for p in (Path(__file__), Path(__file__).with_name("canonical_refresh.py")):
        expected["code_sha256"][p.name] = sha(p)
    if args.lock.exists():
        saved = json.loads(args.lock.read_text())
        if any(saved[key] != value for key, value in expected.items()):
            raise ValueError("Changed development design.")
    else:
        write_json(args.lock, {"frozen_utc": stamp(), **expected}, new=True)
    digest = sha(args.lock)
    jobs = [(args.initial if seed <= 215 else args.additional, dataset, shot, seed, args.run, digest)
            for dataset, shot in PANELS for seed in SEEDS]
    rows = []
    with ProcessPoolExecutor(args.workers, initializer=set_threads) as workers:
        for i, batch in enumerate(workers.map(block, jobs), 1):
            rows.extend(batch)
            if i % 30 == 0:
                print(f"{i}/{len(jobs)} complete development pairs", flush=True)
    write_csv(args.run/"per-seed.csv", rows)
    summary = report(rows)
    write_json(args.run/"result.json", {"lock_sha256": digest, **summary})
    print({m: {k: round(r[k],4) for k in ("top1_pct","reuse_pct")} for m,r in summary["methods"].items()})


if __name__ == "__main__":
    main()
