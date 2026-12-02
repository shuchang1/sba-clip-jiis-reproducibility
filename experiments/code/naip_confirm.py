"""Seal the NAIP comparison, fit on fit roles, and score the held-out bank once."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
import itertools
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from cached_baselines import score
from canonical_refresh import (
    CANDIDATE, CONTINUATION, TASKRES_UPDATE, cache_labels, fit_methods,
    refresh_limits, reuse_labels,
)
from final_round import CODE, CPU, LOCKED_CODE, SEEDS, set_threads, stamp, write_csv
from fmow_confirm import SHOTS, TIMING_SEEDS, fit_cache, pair_key
from fmow_data import digest, json_value, rank, save_json
from reliability_adaptation import GRADIENT_STEP, MAX_LOGIT_CHANGE, PARENT
from reliability_development import CONTROLS
from run_cached import load
from src.train import make_fit_data

METHODS = (*CONTROLS, CANDIDATE, CONTINUATION, TASKRES_UPDATE, "transform_consistency", "complete")
CACHE_METHODS = (CANDIDATE, CONTINUATION, "taskres", TASKRES_UPDATE, "complete", "transform_consistency")
PRIMARY_CONTROL = "taskres"
TIMING_ROUNDS = 2
TIMING_CALLS = 100
DRAW_PREFIX = "SBA-CLIP/NAIP/20261122/draw"
TIMING_CPU = 18
GEO_REPS = 20_000
GEO_SEED = 20261124
LOCK_FILES = (*LOCKED_CODE, "canonical_refresh.py", "reliability_adaptation.py",
              "reliability_development.py", "final_round.py", "fmow_data.py",
              "fmow_confirm.py", "fmow_analysis.py", "flair_analysis.py",
              "naip_source.py", "naip_features.py", "naip_confirm.py", "naip_analysis.py")


def design(args):
    run = args.run
    roles_file = run / "naip-role-receipt.json"
    roles = json_value(roles_file)
    source = run / "naip-source.json"
    if roles["source_sha256"] != digest(source):
        raise ValueError("The assigned cohort differs from the stated source.")
    paths = {
        "protocol": args.protocol, "source": source, "role_receipt": roles_file,
        "encoder": run / "naip-encoder-lock.json",
        "development_result": args.development / "result.json",
        "development_per_seed": args.development / "per-seed.csv",
        "development_lock": run / "canonical-development-lock.json",
    }
    identity = {f"{name}_sha256": digest(path) for name, path in paths.items()}
    if json_value(paths["encoder"])["source_sha256"] != identity["source_sha256"]:
        raise ValueError("The encoder was specified for a different export.")
    identity.update(
        run_id="naip-nlcd-2023-20261122", methods=list(METHODS), nominee=CANDIDATE,
        primary_control=PRIMARY_CONTROL, original_controls=list(CONTROLS),
        cache_methods=list(CACHE_METHODS), seeds=list(SEEDS), shots=list(SHOTS),
        primary_shots=list(SHOTS[:2]), step=GRADIENT_STEP, cap=MAX_LOGIT_CHANGE,
        step_objective="class count times mean support cross entropy",
        draw_prefix=DRAW_PREFIX, geography_reps=GEO_REPS, geography_seed=GEO_SEED,
        test_sites=roles["roles"]["test"]["sites"], test_blocks=roles["roles"]["test"]["groups"],
        selection_per_class=4, fit_torch=str(torch.__version__),
        timing_seeds=list(TIMING_SEEDS), timing_rounds=TIMING_ROUNDS,
        timing_calls=TIMING_CALLS, timing_cpu=TIMING_CPU,
        code_sha256={name: digest(CODE / name) for name in LOCK_FILES},
    )
    return identity


def lock(args):
    if ((args.run / "pixels").exists()
            or any(args.run.glob("features-*.pt"))):
        raise ValueError("This source must be frozen before imagery acquisition or encoding.")
    save_json(args.run / "naip-confirmation-lock.json", {**design(args), "frozen_utc": stamp()})


def check_design(args):
    path = args.run / "naip-confirmation-lock.json"
    sealed = json_value(path)
    if any(sealed.get(key) != value for key, value in design(args).items()):
        raise ValueError("A frozen confirmatory protocol input changed.")
    return sealed


def checked_features(run, roles):
    role_lock = json_value(run / "naip-role-receipt.json")
    receipts = {}
    for role in roles:
        receipt = json_value(run / f"feature-{role}.json")
        acquisition_path = run / f"acquisition-{role}.json"
        if (receipt["feature_sha256"] != digest(run / f"features-{role}.pt")
                or receipt["acquisition_sha256"] != digest(acquisition_path)
                or receipt["encoder_sha256"] != digest(run / "naip-encoder-lock.json")
                or json_value(acquisition_path)["role_sha256"] != role_lock["role_sha256"][role]
                or receipt["rows"] != role_lock["roles"][role]["sites"]):
            raise ValueError(f"Unbound frozen features for {role}.")
        receipts[role] = digest(run / f"feature-{role}.json")
    return receipts


def fit_data(run, shot, seed):
    full, support_count = fit_cache(run)
    split = {}
    for name, role, span, take in (("train", "support", range(support_count), shot),
                                   ("val", "selection", range(support_count, len(full["ids"])), 4)):
        entries = [[] for _ in full["text_features"]]
        for pos in span:
            entries[int(full["y"][pos])].append(pos)
        if any(len(part) < take for part in entries):
            raise ValueError(f"Insufficient {role} features for an assigned class.")
        prefix = f"{DRAW_PREFIX}/{role}/{seed}/"
        split[name] = [i for part in entries
                       for i in sorted(part, key=lambda j: rank(prefix + full["ids"][j]))[:take]]
    chosen = {r: [full["ids"][i] for i in split[r]] for r in split}
    data = make_fit_data({**full, "splits": {str(seed): {**split, "test": []}}}, seed, CPU)
    return data, chosen


def atomic_tensor(path, value):
    temporary = path.with_suffix(".part")
    torch.save(value, temporary)
    temporary.replace(path)


def fit_block(work):
    run, binding, shot, seed = work
    key = pair_key(shot, seed)
    weights = run / "heads" / f"{key}.pt"
    done = weights.with_suffix(".json")
    if done.exists():
        saved = json_value(done)
        if saved["fit_lock_sha256"] != binding or saved["head_sha256"] != digest(weights):
            raise ValueError(f"A fitted checkpoint changed for {key}.")
        return saved
    data, chosen = fit_data(run, shot, seed)
    heads, meta = fit_methods(data, seed, METHODS)
    atomic_tensor(weights, heads)
    receipt = {"shot": shot, "seed": seed, "fit_lock_sha256": binding,
               "fit_roles": chosen, "head_sha256": digest(weights), "fit": meta}
    save_json(done, receipt)
    return receipt


def fit(args):
    run = args.run
    output = run / "naip-heads-receipt.json"
    if (run / "features-test.pt").exists() or output.exists():
        raise FileExistsError("Heads are already frozen or held-out features are present.")
    identity = {"design_sha256": digest(run / "naip-confirmation-lock.json"),
                "feature_receipts": checked_features(run, ("support", "selection"))}
    checkpoint = run / "naip-fit-lock.json"
    if checkpoint.exists():
        if json_value(checkpoint) != identity:
            raise ValueError("Feature inputs changed after fitting began.")
    else:
        save_json(checkpoint, identity)
    (run / "heads").mkdir(exist_ok=True)
    keys = tuple(itertools.product(SHOTS, SEEDS))
    jobs = [(run, digest(checkpoint), shot, seed) for shot, seed in keys]
    started = time.perf_counter()
    histories = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=set_threads) as workers:
        for i, log in enumerate(workers.map(fit_block, jobs), start=1):
            histories.append(log)
            if i % 15 == 0:
                print(f"{i}/{len(keys)} head blocks fit", flush=True)
    table = [{"shot": log["shot"], "seed": log["seed"], "method": name, **log["fit"][name]}
             for log in histories for name in METHODS]
    table_path = run / "naip-fit-per-seed.csv"
    write_csv(table_path, table)
    save_json(output, {"sealed_utc": stamp(), "fit_lock_sha256": digest(checkpoint),
                       "fit_csv_sha256": digest(table_path), "cells": len(table),
                       "fit_wall_s": time.perf_counter() - started,
                       "heads_sha256": {pair_key(row["shot"],row["seed"]): row["head_sha256"]
                                        for row in histories},
                       "fit_receipt_sha256": {pair_key(s,d): digest(run/"heads"/f"{pair_key(s,d)}.json")
                                              for s,d in keys}})


def verify_score_inputs(run, design_record):
    if not (run / "naip-heads-receipt.json").exists():
        raise ValueError("Seal all heads before using the evaluation role.")
    heads = json_value(run / "naip-heads-receipt.json")
    if heads["cells"] != len(SHOTS) * len(SEEDS) * len(METHODS):
        raise ValueError("Incomplete fitted panel.")
    checked_features(run, ("support", "selection", "test"))
    test = load(run / "features-test.pt")
    support = load(run / "features-support.pt")
    valid = load(run / "features-selection.pt")
    if (test["role"] != "test" or len(test["ids"]) != design_record["test_sites"]
            or len(set(test["ids"])) != len(test["ids"])
            or len(set(test["groups"])) != design_record["test_blocks"]
            or set(test["ids"]) & set(support["ids"]+valid["ids"])
            or test["classes"] != support["classes"] or test["logit_scale"] != support["logit_scale"]):
        raise ValueError("Invalid isolation or identity of the held-out bank.")
    torch.testing.assert_close(support["text_features"], test["text_features"], rtol=0, atol=0)
    return test, heads


@torch.no_grad()
def score_all(args, design_record):
    set_threads()
    torch.set_float32_matmul_precision("highest")
    run = args.run
    completed = run / "naip-score-complete.json"
    if completed.exists():
        raise FileExistsError("The sealed geographic evaluation is complete.")
    test, sealed = verify_score_inputs(run, design_record)
    n, n_views, width = test["views"].shape
    classes = len(test["classes"])
    x = F.normalize(test["views"].float(), dim=-1).transpose(0, 1).contiguous()
    flat = x.reshape(n * n_views, width)
    score_lock_path = run / "naip-score-lock.json"
    identity = {"confirmation_lock_sha256": digest(run/"naip-confirmation-lock.json"),
                "heads_receipt_sha256": digest(run/"naip-heads-receipt.json"),
                "test_feature_sha256": digest(run/"features-test.pt")}
    if score_lock_path.exists():
        if json_value(score_lock_path) != identity:
            raise ValueError("Held-out inputs changed after scoring began.")
    else:
        save_json(score_lock_path, identity)
    (run / "scores").mkdir(exist_ok=True)
    hashes, reuse_rows = {}, []
    started = time.perf_counter()
    for shot, seed in itertools.product(SHOTS, SEEDS):
        key = pair_key(shot, seed)
        path = run / "scores" / f"{key}.npy"
        done = path.with_suffix(".json")
        if done.exists():
            row = json_value(done)
            if row["scores_sha256"] != digest(path) or row["lock_sha256"] != digest(score_lock_path):
                raise ValueError(f"Changed held-out checkpoint for {key}.")
        else:
            input_path = run / "heads" / f"{key}.pt"
            if digest(input_path) != sealed["heads_sha256"][key]:
                raise ValueError(f"Changed fitted head for {key}.")
            heads = load(input_path)
            logits = torch.stack([score(heads[name], flat).reshape(n_views, n, classes) for name in METHODS])
            if not torch.isfinite(logits).all():
                raise ValueError(f"A fitted head returned a nonfinite result for {key}.")
            old = cache_labels(heads[PARENT], x[0])
            reuse = {}
            for method in CACHE_METHODS:
                limit = refresh_limits(heads[PARENT], heads[method])
                cached, reused = reuse_labels(heads[method], x[0], old, limit)
                disagreement = int((cached != logits[METHODS.index(method), 0].argmax(1)).sum())
                if disagreement:
                    raise ValueError(f"A certificate failed exact category equivalence for {key} {method}.")
                reuse[method] = {"reused": reused, "mismatches": disagreement,
                                 "max_gap_bound": float(limit.max())}
            with path.with_suffix(".part").open("wb") as stream:
                np.save(stream, logits.numpy(), allow_pickle=False)
            path.with_suffix(".part").replace(path)
            row = {"scores_sha256": digest(path), "lock_sha256": digest(score_lock_path), "reuse": reuse}
            save_json(done, row)
        hashes[key] = row["scores_sha256"]
        reuse_rows.extend({"shot": shot, "seed": seed, "method": method, "sites": n, **details}
                          for method, details in row["reuse"].items())
    path = run / "naip-reuse-per-seed.csv"
    write_csv(path, reuse_rows)
    save_json(completed, {"finished_utc": stamp(), "score_lock_sha256": digest(score_lock_path),
                          "valid_cells": len(hashes) * len(METHODS), "missing_cells": 0,
                          "nonfinite_cells": 0, "scores_sha256": hashes,
                          "reuse_csv_sha256": digest(path), "score_wall_s": time.perf_counter()-started})


def average_us(callback, calls):
    begin = time.perf_counter_ns()
    for _ in range(calls):
        callback()
    return (time.perf_counter_ns()-begin) / (1e3*calls)


@torch.no_grad()
def measure_refresh(run, shot, seed, repeat, test, heads):
    x = F.normalize(test["views"][:, 0].float(), dim=-1).contiguous()
    old = cache_labels(heads[PARENT], x)
    prepare_us = average_us(lambda: cache_labels(heads[PARENT], x), TIMING_CALLS)
    rotate = (repeat + SHOTS.index(shot) + TIMING_SEEDS.index(seed)) % len(CACHE_METHODS)
    order = CACHE_METHODS[rotate:] + CACHE_METHODS[:rotate]
    for i, method in enumerate(order):
        head = heads[method]
        limits = refresh_limits(heads[PARENT], head)
        def full():
            return score(head, x).argmax(1)

        def refresh():
            return reuse_labels(head, x, old, limits)[0]

        def total():
            return reuse_labels(head, x, old, refresh_limits(heads[PARENT], head))[0]

        checked = full()
        if not torch.equal(checked, refresh()) or not torch.equal(checked, total()):
            raise ValueError("Warm measured routes produced a category mismatch.")
        methods = [(full, "fresh_us"), (refresh, "apply_us"), (total, "bound_and_apply_us")]
        if (repeat + i + TIMING_SEEDS.index(seed)) % 2:
            methods.reverse()
        for route, _ in methods:
            for _i in range(8):
                route()
        yield {"repeat": repeat, "shot": shot, "seed": seed, "method": method,
               "full_first": int(methods[0][1] == "fresh_us"),
               "bank_prepare_us": prepare_us, **{name: average_us(fn, TIMING_CALLS) for fn,name in methods}}


def measure_fit(run, shot, seed, repeat, fitted):
    data, _ = fit_data(run, shot, seed)
    names = [PARENT, PRIMARY_CONTROL]
    if (repeat + SHOTS.index(shot) + TIMING_SEEDS.index(seed)) % 2:
        names.reverse()
    for order, name in enumerate(names, 1):
        methods = (name, CANDIDATE) if name == PARENT else (name,)
        start = time.perf_counter_ns()
        fresh, _ = fit_methods(data, seed, methods)
        period = (time.perf_counter_ns()-start)/1e6
        report_name = methods[-1]
        torch.testing.assert_close(fresh[report_name]["weight"], fitted[report_name]["weight"], rtol=0, atol=0)
        yield {"repeat": repeat, "shot": shot, "seed": seed, "method": report_name,
               "order": order, "fit_wall_ms": period}


def timing(args, design_record):
    import os

    set_threads()
    torch.set_float32_matmul_precision("highest")
    run = args.run
    if os.sched_getaffinity(0) != {TIMING_CPU}:
        raise ValueError("Use the locked single-core benchmark affinity.")
    path = run / "naip-timing-receipt.json"
    if path.exists():
        raise FileExistsError(path)
    # This process is invoked under the shared exclusive CPU timing lock.
    test, sealed = verify_score_inputs(run, design_record)
    if not (run / "naip-score-complete.json").exists():
        raise ValueError("Measure the already scored descriptor bank.")
    started = time.perf_counter()
    bench_rows, fit_rows = [], []
    gc.collect()
    gc.disable()
    try:
        for repeat, shot, seed in itertools.product(range(TIMING_ROUNDS), SHOTS, TIMING_SEEDS):
            key = pair_key(shot, seed)
            weights = run / "heads" / f"{key}.pt"
            if digest(weights) != sealed["heads_sha256"][key]:
                raise ValueError("Timing inputs do not match the scored heads.")
            heads = load(weights)
            bench_rows.extend(measure_refresh(run, shot, seed, repeat, test, heads))
            fit_rows.extend(measure_fit(run, shot, seed, repeat, heads))
    finally:
        gc.enable()
    refresh_path, fit_path = (run / f"naip-{name}-timing.csv" for name in ("refresh", "fit"))
    write_csv(refresh_path, bench_rows)
    write_csv(fit_path, fit_rows)
    save_json(path, {"confirmation_sha256": digest(run / "naip-confirmation-lock.json"),
                     "score_complete_sha256": digest(run / "naip-score-complete.json"),
                     "affinity": sorted(os.sched_getaffinity(0)), "started_after_score": True,
                     "refresh_sha256": digest(refresh_path), "fit_sha256": digest(fit_path),
                     "refresh_rows": len(bench_rows), "fit_rows": len(fit_rows),
                     "elapsed_s": time.perf_counter()-started, "finished_utc": stamp()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("lock", "fit", "score", "timing"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=CODE.parent/"finalization"/"CANONICAL_PROTOCOL_LOCK.md")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.action == "lock":
        lock(args)
    else:
        record = check_design(args)
        if args.action == "fit":
            fit(args)
        elif args.action == "score":
            score_all(args, record)
        else:
            timing(args, record)


if __name__ == "__main__":
    main()
