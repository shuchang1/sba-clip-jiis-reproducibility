"""One frozen paired score of the support correction on independent airborne scenes."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gc
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from audit_development import CPU, SEEDS, sha
from cached_baselines import score
from final_round import set_threads, stamp, write_csv, write_json
from fmow_confirm import SHOTS, TIMING_BATCH, TIMING_REPEATS, TIMING_SEEDS, fit_cache, pair_key
from fmow_data import json_value, rank
from reliability_adaptation import ABLATIONS, PARENT
from reliability_development import CONTROLS, DIAGNOSTICS, code_identity
from reliability_reweight import fit_methods
from run_cached import load
from src.train import make_fit_data

CODE = Path(__file__).resolve().parent
FINAL = CODE.parent / "finalization"
NOMINEES = {
    "complete": (1, ABLATIONS),
    "ridge_complete": (2, ("ridge_canonical", "ridge_gate", "ridge_shrinkage", "ridge_views", "ridge_complete")),
    "reweight_complete": (3, ("reweight_uniform", "reweight_views", "reweight_gate", "reweight_complete")),
}
FIT_THREADS = 1
TIMING_ROUNDS = 2


def locked_code():
    names = ("flair_data.py", "flair_features.py", "flair_confirm.py", "flair_analysis.py",
             "fmow_analysis.py", "reliability_ridge.py", "reliability_reweight.py",
             "reliability_ridge_development.py", "reliability_reweight_development.py")
    return {**code_identity(), **{name: sha(CODE / name) for name in names}}


def nomination(run):
    paths = {i: run / f"development-{i}" / "decision.json" for i in (1, 2, 3)}
    development = {i: json_value(path)["fit_only_evaluation"] for i, path in paths.items()}
    ordering = lambda key, index: (-development[index][key]["low_top1"], development[index][key]["low_nll"], key)
    winner = min(NOMINEES, key=lambda key: ordering(key, NOMINEES[key][0]))
    comparator = min(CONTROLS, key=lambda key: ordering(key, 1))
    if comparator != PARENT:
        raise ValueError("This locked design assumes the reliability head's parent is the strongest development baseline.")
    return {"nominee": winner, "comparator": comparator, "methods": [*CONTROLS, *NOMINEES[winner][1]],
            "development_decisions_sha256": {str(i): sha(path) for i, path in paths.items()},
            "development_fit_locks_sha256": {str(i): sha(run / f"development-{i}-lock.json") for i in paths}}


def public_design(args):
    role_path = args.run / "flair-role-receipt.json"
    role = json_value(role_path)
    if sha(args.source) != role["source_spec_sha256"]:
        raise ValueError("The source plan differs from the geographic eligibility receipt.")
    protocol = args.protocol
    return {**nomination(args.run), "source_spec_sha256": sha(args.source), "code_sha256": locked_code(),
            "role_receipt_sha256": sha(role_path), "protocol_sha256": sha(protocol),
            "encoder_lock_sha256": sha(args.run / "flair-encoder-lock.json"),
            "seed_ids": list(SEEDS), "shots": list(SHOTS), "fit_torch": str(torch.__version__),
            "fit_threads_per_worker": FIT_THREADS, "test_rows": role["roles"]["test"]["rows"],
            "test_blocks": role["roles"]["test"]["cells"], "run_id": "flair-20261122-reliability"}


def check_design(args):
    path = args.run / "flair-confirmation-lock.json"
    design = json_value(path)
    if any(design.get(key) != val for key, val in public_design(args).items()):
        raise ValueError("The frozen confirmation design changed.")
    return path, design


def fit_sources(args):
    receipts = {}
    for role in ("support", "selection"):
        receipt_path = args.run / f"feature-{role}.json"
        receipt = json_value(receipt_path)
        if sha(args.run / f"features-{role}.pt") != receipt["feature_sha256"]:
            raise ValueError(f"Invalid cached fit features for {role}.")
        receipts[role] = sha(receipt_path)
    return receipts


def make_block(run, shot, seed):
    full, support_count = fit_cache(run)
    split = {}
    classes = len(full["text_features"])
    for role, indices, count in (("train", range(support_count), shot),
                                 ("val", range(support_count, len(full["ids"])), 4)):
        prefix = f"SBA-CLIP/FLAIR/20261122/draw/{role}/{seed}/"
        pool = [[i for i in indices if int(full["y"][i]) == c] for c in range(classes)]
        if any(len(p) < count for p in pool):
            raise ValueError(f"Insufficient per-class fit identities in {role}.")
        split[role] = [i for members in pool
                       for i in sorted(members, key=lambda j: rank(prefix + full["ids"][j]))[:count]]
    data = make_fit_data({**full, "splits": {str(seed): {**split, "test": []}}}, seed, CPU)
    return data, {r: [full["ids"][i] for i in split[r]] for r in split}


def fit_block(run, design_sha, sources, methods, pair):
    shot, seed = pair
    key = pair_key(shot, seed)
    path = run / f"flair-fit-{key}.json"
    artifact = run / f"flair-heads-{key}.pt"
    identity = {"design_sha256": design_sha, "fit_receipts": sources}
    if path.exists():
        row = json_value(path)
        if row["identity"] != identity or sha(artifact) != row["head_sha256"]:
            raise ValueError(f"Incompatible fitted checkpoint {key}.")
        return row
    data, identities = make_block(run, shot, seed)
    heads, fits = fit_methods(data, seed, methods)
    part = artifact.with_suffix(".part")
    torch.save(heads, part)
    part.replace(artifact)
    rows = [{"shot": shot, "seed": seed, **{k: r[k] for k in r if k not in DIAGNOSTICS},
             **{k: r.get(k, "") for k in DIAGNOSTICS}} for r in fits]
    row = {"head_sha256": sha(artifact), "identity": identity, "draw_sha256": {
        name: rank("\n".join(ids)) for name, ids in identities.items()}, "fit": rows, "pair": key}
    part = path.with_suffix(".part")
    write_json(part, row)
    part.replace(path)
    return row


def fit_all(args):
    lock, design = check_design(args)
    sources = fit_sources(args)
    complete = args.run / "flair-heads-receipt.json"
    if complete.exists():
        raise FileExistsError(complete)
    jobs = [(shot, seed) for shot in SHOTS for seed in SEEDS]
    worker = partial(fit_block, args.run, sha(lock), sources, tuple(design["methods"]))
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=set_threads) as pool:
        for count, record in enumerate(pool.map(worker, jobs), 1):
            rows.append(record)
            if count % len(SEEDS) == 0:
                print(f"{count}/{len(jobs)} completed frozen fit blocks", flush=True)
    csv_path = args.run / "flair-fit-per-seed.csv"
    write_csv(csv_path, [row for block in rows for row in block["fit"]])
    write_json(complete, {"design_sha256": sha(lock), "fit_sources": sources, "completed_utc": stamp(),
                          "fit_csv_sha256": sha(csv_path), "heads": {r["pair"]: r["head_sha256"] for r in rows},
                          "draw_hashes": {r["pair"]: r["draw_sha256"] for r in rows},
                          "fit_cells": len(rows) * len(design["methods"])}, new=True)


def score_identity(args, lock):
    heads = args.run / "flair-heads-receipt.json"
    receipt = json_value(heads)
    feature = args.run / "feature-test.json"
    encoded = json_value(feature)
    if receipt["design_sha256"] != sha(lock) or not (receipt["completed_utc"] < stamp()):
        raise ValueError("Head checkpoints require the matching confirmation design.")
    if encoded["feature_sha256"] != sha(args.run / "features-test.pt"):
        raise ValueError("A different held-out feature cache was supplied.")
    return {"design_sha256": sha(lock), "heads_sha256": sha(heads), "test_feature_receipt_sha256": sha(feature),
            "test_feature_cache_sha256": encoded["feature_sha256"], "analysis_sha256": sha(CODE / "flair_analysis.py")}


def score_all(args):
    lock, design = check_design(args)
    identity = score_identity(args, lock)
    path = args.run / "flair-score-lock.json"
    completion = args.run / "flair-score-complete.json"
    if completion.exists():
        raise FileExistsError(completion)
    if path.exists():
        if not args.resume or any(json_value(path).get(k) != val for k, val in identity.items()):
            raise ValueError("A technical resume requires the original unaltered score lock.")
    else:
        write_json(path, {**identity, "frozen_utc": stamp()}, new=True)
    test = load(args.run / "features-test.pt")
    fit, _ = fit_cache(args.run)
    roles = json_value(args.run / "flair-role-receipt.json")
    if (test["role"] != "test" or fit["logit_scale"] != test["logit_scale"]
            or set(test["ids"]) & set(fit["ids"]) or len(set(test["ids"])) != design["test_rows"]
            or len(set(test["groups"])) != design["test_blocks"]):
        raise ValueError("Held-out role does not agree with its declared cohort.")
    torch.testing.assert_close(fit["text_features"], test["text_features"], atol=0, rtol=0)
    if (test["views"].shape != (design["test_rows"], 3, 512) or not torch.isfinite(test["views"]).all()
            or (test["views"].float().norm(dim=-1) <= 0).any()):
        raise ValueError("Invalid frozen held-out descriptors.")
    for role in ("support", "selection", "test"):
        receipt = json_value(args.run / f"acquisition-{role}.json")
        if receipt["role_manifest_sha256"] != roles["role_hashes"][role]:
            raise ValueError("A different source image acquisition was used.")
    x = F.normalize(test["views"].float(), dim=-1).transpose(0, 1).contiguous()
    names = design["methods"]
    shape = (len(names), 3, design["test_rows"], len(test["classes"]))
    heads = json_value(args.run / "flair-heads-receipt.json")["heads"]
    scored = {}
    for shot in SHOTS:
        for seed in SEEDS:
            key = pair_key(shot, seed)
            score_path = args.run / f"flair-score-{key}.npy"
            receipt = score_path.with_suffix(".json")
            head_path = args.run / f"flair-heads-{key}.pt"
            if sha(head_path) != heads[key]:
                raise ValueError("A locked head changed.")
            if receipt.exists():
                old = json_value(receipt)
                if old != {"score_lock_sha256": sha(path), "sha256": sha(score_path)}:
                    raise ValueError("A score receipt changed.")
            else:
                predictors = load(head_path)
                values = np.stack([score(predictors[m], x.view(-1, 512)).reshape(shape[1:]).numpy() for m in names])
                if values.shape != shape or not np.isfinite(values).all():
                    raise FloatingPointError(f"Missing or nonfinite scores in {key}")
                tmp = score_path.with_suffix(".part")
                with tmp.open("wb") as output:
                    np.save(output, values, allow_pickle=False)
                tmp.replace(score_path)
                write_json(receipt, {"score_lock_sha256": sha(path), "sha256": sha(score_path)}, new=True)
            scored[key] = sha(score_path)
        print(f"Scored all {len(SEEDS)} frozen paired blocks at {shot} shots", flush=True)
    write_json(completion, {"score_lock_sha256": sha(path), "scores": scored, "completed_utc": stamp(),
                            "valid_cells": len(scored) * len(names), "missing_cells": 0,
                            "nonfinite_cells": 0}, new=True)


def warm_timing(args):
    lock, design = check_design(args)
    fit_sources(args)
    nominee = design["nominee"]
    if len(os.sched_getaffinity(0)) != 1:
        raise ValueError("Pin the paired timing command to one physical CPU under the shared timing lock.")
    rows = []
    for repeat in range(TIMING_ROUNDS):
        for shot in SHOTS:
            for i, seed in enumerate(TIMING_SEEDS):
                fit, _ = make_block(args.run, shot, seed)
                x = fit.val_x.repeat(math.ceil(TIMING_BATCH / len(fit.val_x)), 1)[:TIMING_BATCH]
                warm, _ = fit_methods(fit, seed, (PARENT, nominee))
                score(warm[nominee], x)
                gc.collect()
                order = [PARENT, nominee]
                if (repeat + i + shot // 4) % 2:
                    order.reverse()
                for position, method in enumerate(order, 1):
                    methods = (PARENT, nominee) if method == nominee else (PARENT,)
                    before = time.perf_counter_ns()
                    heads, summary = fit_methods(fit, seed, methods)
                    fit_ms = (time.perf_counter_ns() - before) / 1e6
                    with torch.inference_mode():
                        score(heads[method], x)
                        start = time.perf_counter_ns()
                        for _ in range(TIMING_REPEATS):
                            score(heads[method], x)
                    rows.append({"repeat": repeat, "shot": shot, "seed": seed, "method": method,
                                 "order": position, "fit_ms": fit_ms, "batch_size": len(x),
                                 "batch_us": (time.perf_counter_ns() - start) / (1000 * TIMING_REPEATS),
                                 "score_parameters": summary[-1]["score_parameters"]})
    write_csv(args.run / "flair-paired-timing.csv", rows)
    write_json(args.run / "flair-timing-receipt.json",
               {"design_sha256": sha(lock), "csv_sha256": sha(args.run / "flair-paired-timing.csv"),
                "rows": len(rows), "cpu": sorted(os.sched_getaffinity(0)), "finished_utc": stamp()}, new=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("lock", "fit", "score", "time"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=FINAL / "flair-source.json")
    parser.add_argument("--protocol", type=Path, default=FINAL / "PROTOCOL_LOCK.md")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.action == "fit":
        fit_all(args)
        return
    set_threads()
    if args.action == "lock":
        path = args.run / "flair-confirmation-lock.json"
        write_json(path, {**public_design(args), "frozen_utc": stamp()}, new=True)
        print(f"Frozen protocol and selected head: {sha(path)}", flush=True)
    elif args.action == "score":
        score_all(args)
    else:
        warm_timing(args)


if __name__ == "__main__":
    main()
