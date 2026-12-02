"""Fit the frozen fMoW-RGB comparison and score the held-out country blocks once."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
from functools import cache
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as functional

from cached_baselines import score
from final_round import (
    ABLATIONS, CODE, CPU, LOCKED_CODE, METHODS, SEEDS, csv_rows,
    fit_methods, set_threads, sha, stamp, write_csv, write_json,
)
from fmow_data import json_value, rank
from run_cached import load
from src.train import make_fit_data

SHOTS = (4, 8, 16)
TIMING_SEEDS = (201, 206, 211, 216, 221, 226)
TIMING_BATCH = 256
TIMING_REPEATS = 200


def methods(decision):
    candidate = decision["candidate"]
    if candidate not in ABLATIONS or ABLATIONS[candidate] != decision["ablation"]:
        raise ValueError("Candidate and ablation do not match the two-route design.")
    if decision["comparator"] not in METHODS:
        raise ValueError("The strongest comparison was not chosen from the original controls.")
    return (*METHODS, candidate, decision["ablation"])


def content_hashes(paths):
    return {name: sha(path) for name, path in paths.items()}


def fit_identity(args):
    finalization = CODE.parent / "finalization"
    source = json_value(finalization / "fmow-source.json")
    decision_path = finalization / "development-decision.json"
    decision = json_value(decision_path)
    dev_lock = finalization / "development-lock.json"
    if decision["lock_sha256"] != sha(dev_lock) or decision["valid_cells"] != 3240:
        raise ValueError("Invalid development completion.")
    protocol = finalization / "PROTOCOL_LOCK.md"
    execution_path = finalization / "fmow-encoder-lock.json"
    execution = json_value(execution_path)
    roles = args.raw / "role-freeze.json"
    feature_receipts = {r: args.raw / f"feature-{r}.json" for r in ("support", "selection")}
    if sha(protocol) != source["protocol_sha256"]:
        raise ValueError("Formal protocol changed after the source freeze.")
    if execution["source_spec_sha256"] != sha(finalization / "fmow-source.json"):
        raise ValueError("The execution lock has an incorrect source binding.")
    if json_value(roles)["source_spec_sha256"] != sha(finalization / "fmow-source.json"):
        raise ValueError("Role freeze not bound to the provisional source lock.")
    for role, receipt in feature_receipts.items():
        meta = json_value(receipt)
        if (meta["device"] != execution["device"] or meta["device_precision"] != execution["precision"]
                or meta["cache_sha256"] != sha(args.raw / f"features-{role}.pt")
                or meta["role_manifest_sha256"] != json_value(roles)["role_manifest_sha256"][role]):
            raise ValueError(f"Role extraction receipt mismatch for {role}.")
    code_files = (*LOCKED_CODE, "final_round.py", "fmow_confirm.py", "fmow_data.py")
    return {
        "protocol_sha256": sha(protocol), "development_decision_sha256": sha(decision_path),
        "development_lock_sha256": sha(dev_lock), "source_spec_sha256": sha(finalization / "fmow-source.json"),
        "role_freeze_sha256": sha(roles), "acquisition_sha256": sha(args.raw / "images-freeze.json"),
        "encoder_execution_sha256": sha(execution_path), "encoder_device": execution["device"],
        "encoder_precision": execution["precision"],
        "code_sha256": content_hashes({key: CODE / key for key in code_files}),
        "fit_cache_sha256": {r: json_value(path)["cache_sha256"] for r, path in feature_receipts.items()},
        "test_role_sha256": json_value(roles)["role_manifest_sha256"]["test"],
        "methods": list(methods(decision)), "candidate": decision["candidate"],
        "ablation": decision["ablation"], "comparator": decision["comparator"],
        "seeds": list(SEEDS), "shots": list(SHOTS), "torch": str(torch.__version__),
        "support_rank": "SHA256(SBA-CLIP/fMoW/20261122/draw/<role>/<seed>/<source_id>)",
    }


def fit_lock(args):
    args.run.mkdir(exist_ok=True, parents=True)
    write_json(args.run / "fit-lock.json", {**fit_identity(args), "frozen_utc": stamp()}, new=True)


def checked_fit_lock(args):
    saved = json_value(args.run / "fit-lock.json")
    if any(saved.get(key) != value for key, value in fit_identity(args).items()):
        raise ValueError("The fitted head input differs from the frozen identity.")
    return saved


@cache
def fit_cache(raw):
    support = load(raw / "features-support.pt")
    valid = load(raw / "features-selection.pt")
    if "groups" in support or "groups" in valid or (support["role"], valid["role"]) != ("support", "selection"):
        raise ValueError("Head fitting received an incorrect data role.")
    ids = support["ids"] + valid["ids"]
    if len(set(ids)) != len(ids):
        raise ValueError("Source IDs overlap across support and validation roles.")
    if support["classes"] != valid["classes"] or support["logit_scale"] != valid["logit_scale"]:
        raise ValueError("Fit roles disagree about the text head.")
    torch.testing.assert_close(support["text_features"], valid["text_features"], rtol=0, atol=0)
    support_count = len(support["ids"])
    combined = {
        "x": torch.cat((support["views"][:, 0], valid["views"][:, 0]), dim=0),
        "y": torch.cat((support["y"], valid["y"])), "ids": ids,
        "aug_x": torch.cat((support["views"][:, 1:], support["views"].new_zeros((len(valid["ids"]), 2, 512)))),
        "aug_mask": torch.arange(len(ids)) < support_count,
        "text_features": support["text_features"], "logit_scale": support["logit_scale"],
    }
    return combined, support_count


def split_indices(full, support_count, seed, shot):
    result = {}
    for role, indices, count in (("support", range(support_count), shot),
                                 ("selection", range(support_count, len(full["ids"])), 4)):
        parts = [[] for _ in full["text_features"]]
        for i in indices:
            parts[int(full["y"][i])].append(i)
        if any(len(part) < count for part in parts):
            raise ValueError("Missing per-class fit identity.")
        prefix = f"SBA-CLIP/fMoW/20261122/draw/{role}/{seed}/"
        result[role] = [i for part in parts
                        for i in sorted(part, key=lambda j: rank(prefix + full["ids"][j]))[:count]]
    return {"train": result["support"], "val": result["selection"], "test": []}


def make_block(raw, seed, shot):
    full, support_count = fit_cache(raw)
    split = split_indices(full, support_count, seed, shot)
    data = make_fit_data({**full, "splits": {str(seed): split}}, seed, CPU)
    chosen = {r: [full["ids"][i] for i in split[r]] for r in ("train", "val")}
    return data, chosen


def pair_key(shot, seed):
    return f"{shot:02d}-{seed}"


def fit_block(job):
    raw, run, lock_sha, shot, seed, names = job
    key = pair_key(shot, seed)
    path = run / f"heads-{key}.pt"
    receipt_path = run / f"fit-{key}.json"
    if receipt_path.exists():
        receipt = json_value(receipt_path)
        if receipt["lock_sha256"] != lock_sha or receipt["heads_sha256"] != sha(path):
            raise ValueError(f"Changed fit receipt or head: {receipt_path}")
        return receipt
    data, chosen = make_block(raw, seed, shot)
    heads, cells = fit_methods(data, seed, names)
    part = path.with_suffix(".part")
    torch.save(heads, part)
    part.replace(path)
    receipt = {"shot": shot, "seed": seed, "chosen_roles": chosen, "heads_sha256": sha(path),
               "lock_sha256": lock_sha, "fits": cells}
    temporary = receipt_path.with_suffix(".part")
    write_json(temporary, receipt)
    temporary.replace(receipt_path)
    return receipt


def fit(args):
    lock = checked_fit_lock(args)
    lock_sha = sha(args.run / "fit-lock.json")
    work = [(args.raw, args.run, lock_sha, shot, seed, lock["methods"]) for shot in SHOTS for seed in SEEDS]
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        receipts = []
        for i, receipt in enumerate(executor.map(fit_block, work), 1):
            receipts.append(receipt)
            if i % 15 == 0:
                print(f"{i}/{len(work)} confirmation-fit blocks done", flush=True)
    rows = [{"shot": r["shot"], "seed": r["seed"], **row} for r in receipts for row in r["fits"]]
    expected = len(work) * len(lock["methods"])
    if len(rows) != expected:
        raise ValueError("Incomplete fitted method matrix.")
    if (args.run / "heads-lock.json").exists():
        raise FileExistsError("Fitted heads already locked.")
    write_csv(args.run / "fit-per-seed.csv", rows)
    write_json(args.run / "heads-lock.json", {
        "frozen_utc": stamp(), "fit_lock_sha256": lock_sha, "fit_cells": len(rows),
        "fit_csv_sha256": sha(args.run / "fit-per-seed.csv"), "fit_wall_s": time.perf_counter() - started,
        "fit_receipt_sha256": {pair_key(r["shot"], r["seed"]): sha(args.run / f"fit-{pair_key(r['shot'], r['seed'])}.json")
                               for r in receipts},
        "heads_sha256": {pair_key(r["shot"], r["seed"]): r["heads_sha256"] for r in receipts},
    }, new=True)


def scoring_identity(args):
    lock = checked_fit_lock(args)
    head_path = args.run / "heads-lock.json"
    head_lock = json_value(head_path)
    fit_sha = sha(args.run / "fit-lock.json")
    expected = len(SEEDS) * len(SHOTS) * len(lock["methods"])
    if head_lock["fit_lock_sha256"] != fit_sha or head_lock["fit_cells"] != expected:
        raise ValueError("The frozen head matrix is incomplete or foreign.")
    for shot in SHOTS:
        for seed in SEEDS:
            key = pair_key(shot, seed)
            if (sha(args.run / f"heads-{key}.pt") != head_lock["heads_sha256"].get(key)
                    or sha(args.run / f"fit-{key}.json") != head_lock["fit_receipt_sha256"].get(key)):
                raise ValueError("Fitted head checksum mismatch.")
    feature_path = args.raw / "feature-test.json"
    feature = json_value(feature_path)
    if (feature["role_manifest_sha256"] != lock["test_role_sha256"]
            or feature["device"] != lock["encoder_device"] or feature["device_precision"] != lock["encoder_precision"]
            or feature["cache_sha256"] != sha(args.raw / "features-test.pt")):
        raise ValueError("The scoring input differs from the frozen source roles.")
    return {
        "fit_lock_sha256": fit_sha, "heads_lock_sha256": sha(head_path),
        "test_cache_sha256": feature["cache_sha256"], "test_feature_receipt_sha256": sha(feature_path),
        "test_role_sha256": feature["role_manifest_sha256"], "test_views": feature["encoded_views"],
        "test_sites": feature["rows"], "score_cells": expected, "candidate": lock["candidate"],
        "comparator": lock["comparator"], "ablation": lock["ablation"],
        "methods": lock["methods"], "shots": list(SHOTS), "seeds": list(SEEDS), "score_code_sha256": sha(Path(__file__)),
        "analysis_code_sha256": sha(CODE / "fmow_analysis.py"),
    }


def score_lock(args):
    write_json(args.run / "score-lock.json", {**scoring_identity(args), "frozen_utc": stamp()}, new=True)


def score_all(args):
    lock_path = args.run / "score-lock.json"
    lock = json_value(lock_path)
    if any(lock.get(key) != val for key, val in scoring_identity(args).items()):
        raise ValueError("Test score would violate the frozen analysis or role identities.")
    completion = args.run / "score-complete.json"
    if completion.exists():
        raise FileExistsError("The frozen score already completed.")
    marker = args.run / ("score-restart.json" if args.resume else "score-start.json")
    if args.resume and not (args.run / "score-start.json").is_file():
        raise ValueError("A technical restart requires an earlier started score.")
    write_json(marker, {"utc": stamp(), "score_lock_sha256": sha(lock_path)}, new=True)
    test = load(args.raw / "features-test.pt")
    fit_text, _ = fit_cache(args.raw)
    torch.testing.assert_close(test["text_features"], fit_text["text_features"], rtol=0, atol=0)
    if (test["role"] != "test" or len(set(test["ids"])) != lock["test_sites"]
            or set(test["ids"]) & set(fit_text["ids"]) or len(test["groups"]) != lock["test_sites"]):
        raise ValueError("Held-out fit/test role or completeness check failed.")
    if test["logit_scale"] != fit_text["logit_scale"] or not torch.isfinite(test["views"]).all():
        raise FloatingPointError("Invalid test logit scale or descriptors.")
    x = functional.normalize(test["views"].float(), dim=-1).transpose(0, 1).contiguous()
    if x.size(0) != 3 or (x.norm(dim=-1) <= 0).any():
        raise ValueError("Incomplete test views.")
    n_classes = len(test["classes"])
    n_sites = lock["test_sites"]
    array_shape = (len(lock["methods"]), 3, n_sites, n_classes)
    started = time.perf_counter()
    written = {}
    with torch.inference_mode():
        for shot in SHOTS:
            for seed in SEEDS:
                key = pair_key(shot, seed)
                dest = args.run / f"score-{key}.npy"
                if dest.exists() and args.resume:
                    values = np.load(dest, allow_pickle=False)
                    if values.shape != array_shape or not np.isfinite(values).all():
                        raise ValueError(f"Incomplete resumed score block: {key}")
                else:
                    heads = load(args.run / f"heads-{key}.pt")
                    values = np.empty(array_shape, dtype=np.float32)
                    for i, method in enumerate(lock["methods"]):
                        logits = score(heads[method], x.reshape(-1, x.size(-1))).reshape(3, n_sites, n_classes)
                        if not torch.isfinite(logits).all():
                            raise FloatingPointError(f"Nonfinite score for {key}/{method}.")
                        values[i] = logits.numpy()
                    temp = dest.with_suffix(".part")
                    with temp.open("wb") as handle:
                        np.save(handle, values, allow_pickle=False)
                    temp.replace(dest)
                written[key] = sha(dest)
            print(f"Completed all {len(SEEDS)} paired score blocks at {shot} shots.", flush=True)
    if len(written) * len(lock["methods"]) != lock["score_cells"]:
        raise ValueError("Scoring matrix missing cells.")
    write_json(completion, {"finished_utc": stamp(), "wall_s": time.perf_counter() - started,
                            "score_lock_sha256": sha(lock_path), "score_sha256": written,
                            "valid_cells": lock["score_cells"], "test_sites": n_sites,
                            "missing_cells": 0, "nonfinite_cells": 0}, new=True)


def timing(args):
    lock = checked_fit_lock(args)
    numerator, denominator = lock["candidate"], lock["comparator"]
    rows = []
    for shot in SHOTS:
        for i, seed in enumerate(TIMING_SEEDS):
            data, _ = make_block(args.raw, seed, shot)
            x = data.val_x.repeat(math.ceil(TIMING_BATCH / len(data.val_x)), 1)[:TIMING_BATCH]
            order = [numerator, denominator] if (i + shot // 4) % 2 == 0 else [denominator, numerator]
            for position, method in enumerate(order, 1):
                gc.collect()
                fit_names = ("per_view_sba", method) if method == "reliability_shrinkage" else (method,)
                start = time.perf_counter_ns()
                heads, details = fit_methods(data, seed, fit_names)
                elapsed_ms = (time.perf_counter_ns() - start) / 1e6
                predictor = heads[method]
                with torch.inference_mode():
                    score(predictor, x)
                    started = time.perf_counter_ns()
                    for _ in range(TIMING_REPEATS):
                        score(predictor, x)
                    elapsed_batch_us = (time.perf_counter_ns() - started) / (TIMING_REPEATS * 1000)
                rows.append({"shot": shot, "seed": seed, "order": position, "method": method,
                             "fit_ms": elapsed_ms, "batch_us": elapsed_batch_us, "batch_size": len(x),
                             "head_parameters": details[-1]["score_parameters"], "repetitions": TIMING_REPEATS})
    write_csv(args.run / "paired-timing.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit-lock", "fit", "score-lock", "score", "time"))
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    set_threads()
    {"fit-lock": fit_lock, "fit": fit, "score-lock": score_lock,
     "score": score_all, "time": timing}[args.action](args)


if __name__ == "__main__":
    main()
