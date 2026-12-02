"""Screen corrections on disjoint per-draw fit-only development roles."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from audit_development import CPU, LOCKED_CODE, SEEDS, fit_inputs, sha
from cached_baselines import score
from final_round import set_threads, write_csv, write_json
from fmow_confirm import methods as historic_methods
from fmow_data import rank
from reliability_adaptation import ABLATIONS, PARENT, VARIANTS, fit_reliability_methods
from src.train import make_fit_data

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent / "finalization"
PANELS = tuple((dataset, shot) for dataset in ("eurosat", "ucmerced") for shot in (4, 8, 16))
CONTROLS = historic_methods({"candidate": "view_shared_scale", "ablation": "view_uniform_scale",
                             "comparator": PARENT})
PHASE1 = (*CONTROLS, *ABLATIONS, *VARIANTS)
EVAL_PER_CLASS = 12
DIAGNOSTICS = ("active_classes", "mean_gate", "mean_shrinkage", "reflection_trust", "crop_trust",
               "support_margin", "support_margin_se", "max_logit_bound")


def code_identity():
    names = (*LOCKED_CODE, "final_round.py", "fmow_confirm.py", "fmow_data.py",
             "reliability_adaptation.py", "reliability_development.py")
    return {name: sha(CODE / name) for name in names}


def lock_identity(initial, additional, names):
    prior = json.loads((ROOT / "development-lock.json").read_text())["input_sha256"]
    bindings = {}
    for role, path in (("initial", initial), ("additional", additional)):
        for dataset in ("eurosat", "ucmerced"):
            for member in (f"inputs/{dataset}-fit-roles.json", f"cache/{dataset}-b32-fit.pt"):
                key = f"{role}/{member}"
                bindings[key] = sha(path / member)
                if bindings[key] != prior[key]:
                    raise ValueError(f"Changed historical fit-only input: {key}")
    return {"inputs_sha256": bindings, "code_sha256": code_identity(), "seeds": list(SEEDS),
            "panels": [list(p) for p in PANELS], "methods": list(names), "torch": str(torch.__version__),
            "evaluation_per_class": EVAL_PER_CLASS, "ranking": "equal-panel 4/8-shot top-1, NLL, ID"}


@lru_cache(maxsize=4)
def data_source(archive, dataset):
    roles, features, index, _ = fit_inputs(archive, dataset, "b32")
    labels = features["y"]
    by_class = [[i for i, y in enumerate(labels.tolist()) if y == c]
                for c in range(len(features["text_features"]))]
    return roles, features, index, by_class


def development_data(archive, dataset, shot, seed):
    roles, cache, index, parts = data_source(archive, dataset)
    role = roles[str(seed)]
    support = [index[x] for x in role["support"][str(shot)]]
    checkpoint = [index[x] for x in role["selection"]]
    exclude = set(checkpoint + [index[x] for x in role["support"]["16"]])
    prefix = f"SBA-CLIP/reliability/dev/{dataset}/{seed}/"
    by_class = [sorted((i for i in p if i not in exclude), key=lambda j: rank(prefix + cache["ids"][j]))
                for p in parts]
    if any(len(group) < EVAL_PER_CLASS for group in by_class):
        raise ValueError("Incomplete disjoint development evaluation.")
    evaluation = [i for group in by_class for i in group[:EVAL_PER_CLASS]]
    split = {"train": support, "val": checkpoint, "test": []}
    fit = make_fit_data({**cache, "splits": {str(seed): split}}, seed, CPU)
    test_x = F.normalize(cache["x"][evaluation].float(), dim=-1)
    return fit, test_x, cache["y"][evaluation].long()


def development_block(task):
    archive, dataset, shot, seed, run, digest, names = task
    path = run / f"dev-{dataset}-{shot:02d}-{seed}.json"
    if path.exists():
        previous = json.loads(path.read_text())
        if previous["lock_sha256"] != digest or [r["method"] for r in previous["rows"]] != list(names):
            raise ValueError(f"Changed development receipt {path}")
        return previous["rows"]
    data, x, y = development_data(archive, dataset, shot, seed)
    heads, fits = fit_reliability_methods(data, seed, names)
    parent_correct = score(heads[PARENT], x).argmax(-1) == y
    rows = []
    for r in fits:
        logits = score(heads[r["method"]], x)
        correct = logits.argmax(-1) == y
        rows.append({"dataset": dataset, "shot": shot, "seed": seed,
                     **{k: r[k] for k in r if k not in DIAGNOSTICS},
                     **{k: r.get(k, "") for k in DIAGNOSTICS}, "eval_correct": int(correct.sum()),
                     "eval_size": len(y), "eval_nll": float(F.cross_entropy(logits, y)),
                     "parent_only_correct": int((~correct & parent_correct).sum()),
                     "method_only_correct": int((correct & ~parent_correct).sum())})
    part = path.with_suffix(".tmp")
    write_json(part, {"lock_sha256": digest, "rows": rows})
    part.replace(path)
    return rows


def summarize(rows, names):
    summary = {}
    for method in names:
        observed = [r for r in rows if r["method"] == method]
        if len(observed) != len(PANELS) * len(SEEDS):
            raise ValueError(f"Missing development rows for {method}.")
        panels = {}
        for dataset, shot in PANELS:
            panel = [r for r in observed if (r["dataset"], r["shot"]) == (dataset, shot)]
            panels[f"{dataset}/{shot}"] = {
                "top1": float(np.mean([100 * r["eval_correct"] / r["eval_size"] for r in panel])),
                "paired_parent_pp": float(np.mean([100 * (r["method_only_correct"] - r["parent_only_correct"])
                                                  / r["eval_size"] for r in panel]))}
        low = [r for r in observed if r["shot"] in (4, 8)]
        summary[method] = {"low_top1": float(np.mean([100 * r["eval_correct"] / r["eval_size"] for r in low])),
                           "low_nll": float(np.mean([r["eval_nll"] for r in low])),
                           "panels": panels}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("initial", "additional", "run", "lock"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--methods", nargs="+", default=list(PHASE1))
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    names = tuple(args.methods)
    identity = lock_identity(args.initial, args.additional, names)
    if args.lock.exists():
        previous = json.loads(args.lock.read_text())
        if any(previous.get(key) != val for key, val in identity.items()):
            raise ValueError("Development inputs changed. Keep the old run and use a new identity.")
    else:
        write_json(args.lock, {"frozen_utc": datetime.now(timezone.utc).isoformat(), **identity}, new=True)
    digest = sha(args.lock)
    # The original archive handoff is per draw, checked against both dataset manifests.
    jobs = [(args.initial if seed <= 215 else args.additional, dataset, shot, seed, args.run, digest, names)
            for dataset, shot in PANELS for seed in SEEDS]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=set_threads) as workers:
        for count, fitted in enumerate(workers.map(development_block, jobs), 1):
            rows.extend(fitted)
            if count % 30 == 0:
                print(f"{count}/{len(jobs)} complete development blocks", flush=True)
    write_csv(args.run / "per-seed.csv", rows)
    report = summarize(rows, names)
    order = sorted(names, key=lambda m: (-report[m]["low_top1"], report[m]["low_nll"], m))
    write_json(args.run / "decision.json", {"lock_sha256": digest, "cells": len(rows), "ranked": order,
                                           "fit_only_evaluation": report})
    print("ranked development scores", [(m, round(report[m]["low_top1"], 4)) for m in order], flush=True)


if __name__ == "__main__":
    main()
