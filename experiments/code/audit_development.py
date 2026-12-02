"""Re-run the locked, support/selection-only per-view budget comparison."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime
from functools import cache
import hashlib
import json
from pathlib import Path
import time

import torch

from cached_baselines import fit_cosine_head, fit_proker, score
from common import P
from run_cached import load
from src.methods.baselines import validation_metrics
from src.models.modules import StabilityBudget
from src.train import GRADIENT_METHODS, fit_one_gradient_candidate, make_fit_data

CODE = Path(__file__).resolve().parent
PANELS = tuple((dataset, "b32", shot) for dataset in ("eurosat", "ucmerced") for shot in (4, 8, 16))
PANELS += (("ucmerced", "b16", 16),)
SEEDS = tuple(range(201, 231))
METHODS = ("per_view_sba", "sba", "residual_consistency", "linear_probe", "text_probe", "shared_threshold",
           "two_sided", "shared_denominator", "zeroshot", "taskres", "proker_fixed", "proker_grid",
           "clap_native", "clap_selected")
TUNED_ELSEWHERE = {"zeroshot", "clap_native", "proker_fixed"}
CPU = torch.device("cpu")
CFG = {"training": P["training"], "baselines": P["baselines"]}
LOCKED_CODE = (
    "audit_development.py", "cached_baselines.py", "common.py", "protocol.json", "run_cached.py",
    "src/train.py", "src/utils.py", "src/methods/baselines.py",
    "src/models/modules.py", "src/models/proposed_method.py",
)


@cache
def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def archive_inputs(initial, additional):
    inputs = {}
    for phase, archive in (("initial", initial), ("additional", additional)):
        for dataset, encoder in sorted({(d, e) for d, e, _ in PANELS}):
            inputs[f"{phase}/inputs/{dataset}-fit-roles.json"] = archive / "inputs" / f"{dataset}-fit-roles.json"
            inputs[f"{phase}/cache/{dataset}-{encoder}-fit.pt"] = archive / "cache" / f"{dataset}-{encoder}-fit.pt"
    return inputs


@cache
def fit_inputs(archive, dataset, encoder):
    roles = json.loads((archive / "inputs" / f"{dataset}-fit-roles.json").read_text())["seeds"]
    path = archive / "cache" / f"{dataset}-{encoder}-fit.pt"
    features = load(path)
    if "splits" in features or "test" in features:
        raise ValueError("Expected only support and selection features.")
    image_index = {image: i for i, image in enumerate(features["ids"])}
    if len(image_index) != len(features["ids"]):
        raise ValueError("Repeated IDs in the input feature cache.")
    expected = {image for split in roles.values() for image in split["support"]["16"] + split["selection"]}
    if not expected.issubset(image_index):
        raise ValueError(f"Feature cache does not cover roles for {dataset}/{encoder}.")
    return roles, features, image_index, sha(path)


def fit_method(method, data, seed):
    if method in GRADIENT_METHODS:
        cfg = CFG["training"]
        gamma = 0.0 if method in {"text_probe", "linear_probe"} else cfg["stability_gammas"][0]
        hp = {"isotropic_lambda": cfg["isotropic_lambda"], "gamma": gamma}
        predictor, selection, history = fit_one_gradient_candidate(method, data, CFG, hp, seed)
        return predictor, selection["best_epoch"], selection["epochs_executed"], len(history) + 1
    if method == "zeroshot":
        return {"kind": "linear", "weight": data.text_features.T, "scale": data.logit_scale}, 0, 0, 0
    if method.startswith("proker"):
        predictor, selection, _ = fit_proker(data, grid=method == "proker_grid")
        return predictor, "", 0, selection["candidate_count"] if method == "proker_grid" else 0
    predictor, selection, _ = fit_cosine_head(method, data, seed)
    return predictor, selection["best_epoch"], selection["optimizer_steps"], selection["candidate_count"]


@torch.no_grad()
def support_diagnostic(method, predictor, data):
    if method not in {"sba", "per_view_sba", "residual_consistency"}:
        return "", "", ""
    delta = data.views[:, 1:] - data.views[:, :1]
    budget = StabilityBudget(delta, data.text_features.T, data.logit_scale, per_view=True)
    normalized = budget.view_excess(delta, predictor["weight"], torch.arange(len(delta)))
    normalized = normalized / budget.denominator[:, None]
    pooled = normalized.mean(dim=1)
    masked = (normalized > 1e-6).any(dim=1) & (pooled <= 1e-6)
    return float(masked.float().mean()), float(normalized.relu().mean()), float(pooled.relu().mean())


def run_block(job):
    dataset, encoder, shot, seed, archive, destination, lock_sha = job
    block = destination / f"{dataset}-{encoder}-{shot:02d}-{seed}.json"
    if block.exists():
        saved = json.loads(block.read_text())
        if saved["lock_sha256"] != lock_sha:
            raise ValueError(f"Checkpoint from another lock: {block}")
        return saved["rows"]
    roles, features, image_index, cache_sha = fit_inputs(archive, dataset, encoder)
    role = roles[str(seed)]
    support = role["support"][str(shot)]
    validation = role["selection"]
    if set(support) & set(validation) or len(support) != len(features["classes"]) * shot:
        raise ValueError("Invalid support/validation identities or label count.")
    splits = {str(seed): {"train": [image_index[x] for x in support], "test": [],
                          "val": [image_index[x] for x in validation]}}
    data = make_fit_data({**features, "splits": splits}, seed, CPU)
    if (torch.bincount(data.labels, minlength=len(data.text_features)) != shot).any() or (
            torch.bincount(data.val_y, minlength=len(data.text_features)) != P["selection_shots"]).any():
        raise ValueError("Unexpected per-class support or validation label budget.")
    rows = []
    for method in METHODS:
        started = time.process_time()
        predictor, epoch, updates, selections = fit_method(method, data, seed)
        with torch.no_grad():
            logits = score(predictor, data.val_x)
            val = validation_metrics(logits, data.val_y)
            correct = int((logits.argmax(dim=-1) == data.val_y).sum())
        masked, per_view, pooled = support_diagnostic(method, predictor, data)
        rows.append({
            "dataset": dataset, "encoder": encoder, "shot": shot, "seed": seed, "method": method,
            "support_labels": 0 if method == "zeroshot" else len(support),
            "selection_labels": 0 if method in TUNED_ELSEWHERE else len(validation),
            "validation_images": len(validation), "validation_correct": correct,
            "validation_top1_pct": 100.0 * correct / len(validation), "validation_nll": val["nll"],
            "selected_epoch": epoch, "optimizer_updates": updates, "selection_checks": selections,
            "support_fraction_masked": masked, "support_viewwise_excess": per_view,
            "support_pooled_excess": pooled, "cpu_process_seconds": time.process_time() - started,
            "fit_cache_sha256": cache_sha, "lock_sha256": lock_sha,
        })
    part = block.with_suffix(".part")
    part.write_text(json.dumps({"lock_sha256": lock_sha, "rows": rows}, allow_nan=False))
    part.replace(block)
    return rows


def invariants():
    # Reference energies (1 and 4) cancel the new energies (4 and 1)
    # after pooling. The chosen weights change both energies in opposite ways.
    delta = torch.eye(2)[None]
    anchor = torch.tensor([[1.0, -1.0], [2.0, -2.0]])
    adapted = torch.tensor([[2.0, -2.0], [1.0, -1.0]], requires_grad=True)
    idx = torch.tensor([0])
    budget = StabilityBudget(delta, anchor, 1.0, per_view=True)
    old = budget(delta, adapted, adapted - anchor, idx, "sba")
    new = budget(delta, adapted, adapted - anchor, idx, "per_view_sba")
    assert old.item() == 0 and new.item() > 0
    assert budget(delta, anchor, anchor - anchor, idx, "per_view_sba").item() == 0
    shifted = adapted + torch.tensor([[3.0], [-7.0]])
    torch.testing.assert_close(budget(delta, shifted, shifted - anchor, idx, "per_view_sba"), new)
    single = delta[:, :1]
    one = StabilityBudget(single, anchor, 1.0, per_view=True)
    torch.testing.assert_close(one(single, adapted, adapted - anchor, idx, "per_view_sba"),
                               one(single, adapted, adapted - anchor, idx, "sba"))
    zero = StabilityBudget(torch.zeros_like(delta), anchor, 1.0, per_view=True)
    assert torch.isfinite(zero.denominator).all() and (zero.denominator > 0).all()
    new.backward()
    assert torch.isfinite(adapted.grad).all()
    print(f"Mechanism invariants passed. Pooled {old.item():.3f}, viewwise {new.item():.3f}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("invariants", "lock", "fit"))
    for name in ("initial", "additional", "protocol-notes", "lock", "output"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.action == "invariants":
        invariants()
        return
    for name in ("initial", "additional", "protocol_notes", "lock"):
        if getattr(args, name) is None:
            parser.error(f"--{name.replace('_', '-')} is required")
    inputs = archive_inputs(args.initial, args.additional)
    frozen = {
        "protocol_notes_sha256": sha(args.protocol_notes),
        "code_sha256": {name: sha(CODE / name) for name in LOCKED_CODE},
        "input_sha256": {name: sha(path) for name, path in inputs.items()},
        "methods": list(METHODS), "seeds": list(SEEDS), "panels": [list(x) for x in PANELS],
        "torch_version": str(torch.__version__), "torch_threads": CFG["training"]["cpu_threads"],
    }
    if args.action == "lock":
        with args.lock.open("x") as stream:
            json.dump({"frozen_utc": datetime.now().astimezone().isoformat(), **frozen}, stream, indent=2)
            stream.write("\n")
        return
    lock = json.loads(args.lock.read_text())
    if any(lock[key] != value for key, value in frozen.items()):
        raise ValueError("Development files or protocol differ from the lock.")
    if args.output is None or args.workers < 1:
        parser.error("--output and a positive --workers are required for fitting")
    torch.set_num_threads(CFG["training"]["cpu_threads"])
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [(dataset, encoder, shot, seed, args.initial if seed <= 215 else args.additional,
             args.output, sha(args.lock)) for dataset, encoder, shot in PANELS for seed in SEEDS]
    rows = []
    began = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for i, block in enumerate(executor.map(run_block, jobs), 1):
            rows.extend(block)
            if i % 30 == 0:
                print(f"{i}/{len(jobs)} fully fitted seed/panel blocks", flush=True)
    with (args.output / "development-per-seed.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} fits, {time.perf_counter() - began:.2f} seconds elapsed.", flush=True)


if __name__ == "__main__":
    main()
