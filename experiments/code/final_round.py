"""Development comparison and head fitting for the final two SBA-CLIP mechanisms."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
from fractions import Fraction
from functools import partial
import json
from pathlib import Path
import time

import torch

from audit_development import (
    CFG, CPU, LOCKED_CODE, METHODS, SEEDS, TUNED_ELSEWHERE, fit_inputs,
    fit_method as fit_original, sha, support_diagnostic,
)
from cached_baselines import score
from src.methods.baselines import validation_metrics
from src.models.modules import StabilityBudget, squared_logit_differences
from src.train import fit_one_gradient_candidate, make_fit_data

CODE = Path(__file__).resolve().parent
PANELS = tuple((dataset, shot) for dataset in ("eurosat", "ucmerced") for shot in (4, 8, 16))
ABLATIONS = {
    "reliability_shrinkage": "uniform_shrinkage",
    "view_shared_scale": "view_uniform_scale",
}
EXTRA = tuple(ABLATIONS) + tuple(ABLATIONS.values())
DEVELOPMENT_METHODS = METHODS + EXTRA


class SharedViewBudget(StabilityBudget):
    def __init__(self, train_delta, text_weight, logit_scale, epsilon, *, per_view, uniform):
        super().__init__(train_delta, text_weight, logit_scale, epsilon, per_view=per_view)
        if not per_view:
            raise ValueError("A shared view scale requires per-view reference energies.")
        reference = self.base_by_view
        floor = torch.quantile(reference.flatten(), 0.5).clamp_min(epsilon)
        scale = torch.quantile(reference, 0.5, dim=0) + floor + epsilon
        self.register_buffer("view_scale", scale.mean().expand_as(scale).clone() if uniform else scale)

    def forward(self, delta, weight, residual, indices, mode="per_view_sba"):
        if mode != "per_view_sba":
            raise ValueError("A shared view scale requires the per-view hinge.")
        return (self.view_excess(delta, weight, indices).relu() / self.view_scale).mean()


def reliability(data):
    support = data.views[:, 0]
    classes = len(data.text_features)
    if classes < 2:
        raise ValueError("Reliability shrinkage needs at least two classes.")
    count = torch.bincount(data.labels, minlength=classes)
    if (count < 2).any():
        raise ValueError("Reliability shrinkage needs at least two support descriptors per class.")
    means = support.new_zeros((classes, support.size(1)))
    means.index_add_(0, data.labels, support)
    means /= count[:, None]
    distances = (support - means[data.labels]).square().sum(dim=-1)
    variance = support.new_zeros(classes)
    variance.index_add_(0, data.labels, distances)
    variance /= count * (count - 1)
    other_means = (means.sum(dim=0) - means) / (classes - 1)
    signal = (means - other_means).square().sum(dim=-1)
    noise = variance + (variance.sum() - variance) / ((classes - 1) ** 2)
    return (1 - noise / (signal + CFG["training"]["budget_epsilon"])).clamp(0, 1)


def shrink(parent, multipliers):
    residual = parent["residual"] * multipliers
    return {**parent, "residual": residual, "weight": parent["anchor"] + residual}


def fit_one(method, data, seed):
    if method in {"view_shared_scale", "view_uniform_scale"}:
        config = CFG["training"]
        params = {"isotropic_lambda": config["isotropic_lambda"], "gamma": config["stability_gammas"][0]}
        budget = partial(SharedViewBudget, uniform=method == "view_uniform_scale")
        head, selection, history = fit_one_gradient_candidate(
            "per_view_sba", data, CFG, params, seed, budget_class=budget)
        return head, selection["best_epoch"], selection["epochs_executed"], len(history) + 1
    return fit_original(method, data, seed)


def set_threads():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def fit_methods(data, seed, methods):
    heads, fit_rows = {}, {}
    for method in methods:
        before = time.process_time()
        reliability_mean = ""
        if method in {"reliability_shrinkage", "uniform_shrinkage"}:
            parent = fit_rows["per_view_sba"]
            factors = reliability(data)
            if method == "uniform_shrinkage":
                factors = factors.mean()
            predictor = shrink(heads["per_view_sba"], factors)
            epoch, updates, checks = (parent[k] for k in ("epoch", "updates", "selection_checks"))
            reliability_mean = float(factors.mean())
        else:
            predictor, epoch, updates, checks = fit_one(method, data, seed)
        fitting_time = time.process_time() - before
        if method in {"reliability_shrinkage", "uniform_shrinkage"}:
            fitting_time += parent["fit_cpu_s"]
        with torch.no_grad():
            logits = score(predictor, data.val_x)
            if not torch.isfinite(logits).all():
                raise FloatingPointError(f"Nonfinite validation scores for {method}.")
            val = validation_metrics(logits, data.val_y)
            correct = int((logits.argmax(dim=-1) == data.val_y).sum())
            if predictor["kind"] == "linear":
                elements = predictor["weight"].numel()
            else:
                elements = sum(predictor[k].numel() for k in ("support", "coefficients", "text_weight"))
        diagnostic_name = "per_view_sba" if method in EXTRA else method
        masked, view_excess, pooled_excess = support_diagnostic(diagnostic_name, predictor, data)
        heads[method] = predictor
        fit_rows[method] = {
            "method": method, "epoch": epoch, "updates": updates, "selection_checks": checks,
            "support_labels": 0 if method == "zeroshot" else len(data.labels),
            "selection_labels": 0 if method in TUNED_ELSEWHERE else len(data.val_y),
            "val_correct": correct, "val_size": len(data.val_y), "val_nll": val["nll"],
            "trainable_parameters": predictor.get("trainable_parameters", 0), "score_parameters": elements,
            "fit_cpu_s": fitting_time, "mean_shrink_factor": reliability_mean,
            "support_masked_fraction": masked, "support_view_excess": view_excess,
            "support_pooled_excess": pooled_excess,
        }
    return heads, list(fit_rows.values())


def stamp():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value, *, new=False):
    with path.open("x" if new else "w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False, sort_keys=True)
        stream.write("\n")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        out = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        out.writeheader()
        out.writerows(rows)


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def development_lock(args):
    inputs = {}
    for phase, archive in (("initial", args.initial), ("additional", args.additional)):
        for dataset in ("eurosat", "ucmerced"):
            for part in (f"inputs/{dataset}-fit-roles.json", f"cache/{dataset}-b32-fit.pt"):
                inputs[f"{phase}/{part}"] = sha(archive / part)
    prior = json.loads(args.prior_lock.read_text())["input_sha256"]
    if any(prior.get(key) != value for key, value in inputs.items()):
        raise ValueError("The original fit-only input digests did not match.")
    return {
        "base_commit": "0d859cb7c43dd402af42b54b694158f99597910d",
        "protocol_sha256": sha(args.protocol),
        "code_sha256": {key: sha(CODE / key) for key in (*LOCKED_CODE, "final_round.py")},
        "input_sha256": inputs, "methods": list(DEVELOPMENT_METHODS), "seeds": list(SEEDS),
        "panels": [list(p) for p in PANELS], "torch": str(torch.__version__),
        "threads_per_worker": 1, "ranking": "exact mean validation top-1, mean validation NLL, method ID",
    }


def development_block(job):
    dataset, shot, seed, archive, out, lock = job
    receipt = out / f"{dataset}-{shot:02d}-{seed}.json"
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        if previous["lock_sha256"] != lock or [r["method"] for r in previous["rows"]] != list(DEVELOPMENT_METHODS):
            raise ValueError(f"Incompatible development receipt {receipt}")
        return previous["rows"]
    roles, features, index, _ = fit_inputs(archive, dataset, "b32")
    role = roles[str(seed)]
    support, validation = role["support"][str(shot)], role["selection"]
    split = {"train": [index[x] for x in support], "val": [index[x] for x in validation], "test": []}
    data = make_fit_data({**features, "splits": {str(seed): split}}, seed, CPU)
    classes = len(data.text_features)
    if (torch.bincount(data.labels, minlength=classes) != shot).any() or (
            torch.bincount(data.val_y, minlength=classes) != 4).any():
        raise ValueError("Development role does not meet the balanced label budget.")
    _, fits = fit_methods(data, seed, DEVELOPMENT_METHODS)
    rows = [{"dataset": dataset, "shot": shot, "seed": seed, **row} for row in fits]
    part = receipt.with_suffix(".part")
    write_json(part, {"lock_sha256": lock, "rows": rows})
    part.replace(receipt)
    return rows


def nominate(rows):
    means = {}
    for method in DEVELOPMENT_METHODS:
        selected = [r for r in rows if r["method"] == method and r["shot"] in (4, 8)]
        if len(selected) != 4 * len(SEEDS):
            raise ValueError(f"Missing development cells for {method}.")
        mean_accuracy = sum((Fraction(r["val_correct"], r["val_size"]) for r in selected), Fraction()) / len(selected)
        means[method] = (mean_accuracy, sum(r["val_nll"] for r in selected) / len(selected))
    def rank(names):
        return sorted(names, key=lambda name: (-means[name][0], means[name][1], name))
    candidates, controls = rank(ABLATIONS), rank(METHODS)
    return {
        "candidate": candidates[0], "ablation": ABLATIONS[candidates[0]], "comparator": controls[0],
        "candidate_order": candidates, "control_order": controls, "valid_cells": len(rows),
        "ranking_metrics": {key: {"top1_pct": float(acc * 100), "val_nll": nll}
                            for key, (acc, nll) in means.items()},
    }


def invariants():
    from audit_development import invariants as prior_invariants
    from src.train import FitData
    prior_invariants()
    delta = torch.tensor([[[1., 0.], [0., 2.]], [[1., 0.], [0., 2.]]])
    anchor = torch.tensor([[1., -1.], [2., -2.]])
    weights = anchor * 2
    indices = torch.arange(len(delta))
    budget = SharedViewBudget(delta, anchor, 1., 1e-6, per_view=True, uniform=False)
    uniform = SharedViewBudget(delta, anchor, 1., 1e-6, per_view=True, uniform=True)
    assert (budget.view_scale > 0).all()
    assert budget.view_scale[0] < budget.view_scale[1]
    torch.testing.assert_close(uniform.view_scale, budget.view_scale.mean().expand(2))
    assert budget(delta, anchor, anchor * 0, indices).item() == 0
    energy_increase = (squared_logit_differences(delta, weights, 1.).mean(-1)
                       - squared_logit_differences(delta, anchor, 1.).mean(-1))
    torch.testing.assert_close(budget(delta, weights, weights - anchor, indices),
                               (energy_increase / budget.view_scale).mean())
    zeros = SharedViewBudget(delta * 0, anchor, 1., 1e-6, per_view=True, uniform=False)
    assert torch.isfinite(zeros.view_scale).all() and (zeros.view_scale > 0).all()
    views = torch.tensor([[[1., 0.]], [[1., 0.]], [[0., 1.]], [[0., 1.]]])
    data = FitData(views, torch.tensor([0, 0, 1, 1]), views[:, 0], torch.tensor([0, 0, 1, 1]), anchor.T, 1.)
    torch.testing.assert_close(reliability(data), torch.ones(2))
    data.views = torch.tensor([[[1., 0.]], [[-1., 0.]], [[0., 1.]], [[0., -1.]]])
    torch.testing.assert_close(reliability(data), torch.zeros(2))
    predictor = {"anchor": anchor, "residual": anchor, "weight": anchor * 2}
    torch.testing.assert_close(shrink(predictor, torch.zeros(2))["weight"], anchor)
    print("PASS: shared-view scales, zero reference, balanced support uncertainty and anchor fallback.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("invariants", "lock", "fit"))
    for option in ("initial", "additional", "protocol", "prior-lock", "lock", "output"):
        parser.add_argument(f"--{option}", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    set_threads()
    if args.action == "invariants":
        invariants()
        return
    if any(getattr(args, key) is None for key in ("initial", "additional", "protocol", "prior_lock", "lock")):
        parser.error("Lock and fit commands require input archives, protocol and lock paths.")
    expected = development_lock(args)
    if args.action == "lock":
        write_json(args.lock, {**expected, "frozen_utc": stamp()}, new=True)
        return
    saved = json.loads(args.lock.read_text())
    if any(saved.get(key) != value for key, value in expected.items()):
        raise ValueError("Development code, input or protocol differs from the lock.")
    if args.output is None or args.workers < 1:
        parser.error("Fit requires an output directory and at least one worker.")
    lock = sha(args.lock)
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [(dataset, shot, seed, args.initial if seed <= 215 else args.additional, args.output, lock)
            for dataset, shot in PANELS for seed in SEEDS]
    started = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for n, block in enumerate(pool.map(development_block, jobs), 1):
            rows.extend(block)
            if n % 30 == 0:
                print(f"{n}/{len(jobs)} development blocks complete", flush=True)
    if len(rows) != len(jobs) * len(DEVELOPMENT_METHODS):
        raise ValueError("Incomplete paired development matrix.")
    write_csv(args.output / "development-per-seed.csv", rows)
    result = {**nominate(rows), "wall_s": time.perf_counter() - started, "lock_sha256": lock, "finished_utc": stamp()}
    write_json(args.output / "development-decision.json", result, new=True)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
