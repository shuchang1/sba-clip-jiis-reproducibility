"""Correct the influence of support views with weak leave-one-out label evidence."""
from __future__ import annotations

import time

import torch

from cached_baselines import score
from reliability_adaptation import EPS, GRADIENT_STEP, PARENT, gradient_direction, support_evidence
from reliability_ridge import fit_methods as fit_existing
from src.methods.baselines import validation_metrics

METHODS = ("reweight_uniform", "reweight_views", "reweight_gate", "reweight_complete", "reweight_small")
CAP = 1.2


@torch.no_grad()
def fit_reweight(method, parent, views, labels):
    if method not in METHODS or parent["kind"] != "linear":
        raise ValueError("Use a defined view reweighting variant and a linear parent.")
    classes = parent["weight"].shape[1]
    evidence = support_evidence(views, labels, classes)
    trust = evidence["view_trust"]
    gate = evidence["gate"]
    all_views = views.new_ones(views.shape[:2])
    weighted = all_views.clone()
    if method == "reweight_uniform":
        trust = trust.mean().expand_as(trust)
    weighted[:, 1:] = trust[labels]
    factors = gate if method in {"reweight_gate", "reweight_complete", "reweight_small"} else torch.ones_like(gate)
    if method in {"reweight_complete", "reweight_small"}:
        factors = factors * evidence["shrinkage"]
    direction = GRADIENT_STEP * (gradient_direction(parent, views, labels, weighted)
                                 - gradient_direction(parent, views, labels, all_views))
    cap = 0.6 if method == "reweight_small" else CAP
    change = direction * (cap / direction.norm(dim=0).clamp_min(EPS)).clamp(max=1) * factors
    if not torch.isfinite(change).all():
        raise FloatingPointError("Nonfinite support-view correction.")
    weight = parent["weight"] + change / parent["scale"]
    if not change.any():
        weight = parent["weight"]
    diagnostics = {"active_classes": int((change.norm(dim=0) > 0).sum()), "mean_gate": float(gate.mean()),
                   "mean_shrinkage": float(evidence["shrinkage"].mean()),
                   "reflection_trust": float(evidence["view_trust"][:, 0].mean()),
                   "crop_trust": float(evidence["view_trust"][:, 1].mean()),
                   "support_margin": float(evidence["canonical_margin"].mean()),
                   "support_margin_se": float(evidence["margin_se"].mean()),
                   "max_logit_bound": float(change.norm(dim=0).max())}
    return {**parent, "weight": weight, "residual": weight - parent["anchor"]}, diagnostics


def fit_methods(data, seed, names):
    shared = tuple(name for name in names if name not in METHODS)
    heads, fits = fit_existing(data, seed, shared)
    rows = {r["method"]: r for r in fits}
    for name in names:
        if name in rows:
            continue
        before = time.process_time()
        predictor, diagnostics = fit_reweight(name, heads[PARENT], data.views, data.labels)
        fitting_cpu_s = time.process_time() - before
        logits = score(predictor, data.val_x)
        previous = rows[PARENT]
        heads[name] = predictor
        rows[name] = {**previous, **diagnostics, "method": name, "fit_cpu_s": previous["fit_cpu_s"] + fitting_cpu_s,
                      "val_correct": int((logits.argmax(-1) == data.val_y).sum()),
                      "val_nll": validation_metrics(logits, data.val_y)["nll"]}
    return heads, [rows[name] for name in names]
