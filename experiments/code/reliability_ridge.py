"""Bounded, reliability-weighted ridge correction of a residual-consistency parent."""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from cached_baselines import score
from reliability_adaptation import EPS, PARENT, fit_reliability_methods, support_evidence
from src.methods.baselines import validation_metrics

RIDGE = 0.5
DESIRED_MARGIN = 3.0
RIDGE_CAP = 1.2
RIDGE_METHODS = ("ridge_canonical", "ridge_gate", "ridge_shrinkage", "ridge_views",
                 "ridge_complete", "ridge_complete_small", "ridge_boundary")


def ridge_direction(parent, carriers, labels, boundary):
    """Fit parent-relative, zero-sum score corrections in the support span."""
    logits = score(parent, carriers)
    indicator = F.one_hot(labels, num_classes=logits.size(-1)).to(logits)
    own = logits.gather(1, labels[:, None]).squeeze(1)
    rival_value, rival = logits.masked_fill(indicator.bool(), -torch.inf).max(-1)
    gap_deficit = (DESIRED_MARGIN - (own - rival_value)).clamp(0, 2 * DESIRED_MARGIN)
    if boundary:
        rivals = F.one_hot(rival, num_classes=logits.size(-1)).to(logits)
        target = (indicator - rivals) * (0.5 * gap_deficit[:, None])
    else:
        target = (indicator - (1 - indicator) / (logits.size(-1) - 1)) * gap_deficit[:, None]
    gram = carriers @ carriers.T
    gram.diagonal().add_(RIDGE)
    return carriers.T @ torch.linalg.solve(gram, target)


@torch.no_grad()
def ridge_correction(method, parent, views, labels):
    if method not in RIDGE_METHODS or parent["kind"] != "linear":
        raise ValueError("A fixed ridge variant and linear parent head are required.")
    classes = parent["weight"].shape[1]
    evidence = support_evidence(views, labels, classes)
    view_model = method in {"ridge_views", "ridge_complete", "ridge_complete_small", "ridge_boundary"}
    canonical = views[:, 0]
    if view_model:
        trust = evidence["view_trust"][labels]
        carriers = (canonical + (trust[:, :, None] * views[:, 1:]).sum(1)) / (1 + trust.sum(1, keepdim=True))
    else:
        carriers = canonical
    gate = evidence["gate"]
    factors = torch.ones_like(gate) if method in {"ridge_views", "ridge_canonical"} else gate
    if method in {"ridge_shrinkage", "ridge_complete", "ridge_complete_small", "ridge_boundary"}:
        factors = factors * evidence["shrinkage"]
    direction = ridge_direction(parent, carriers, labels, boundary=method == "ridge_boundary")
    cap = 0.6 if method == "ridge_complete_small" else RIDGE_CAP
    norm = direction.norm(dim=0)
    change = direction * (cap / norm.clamp_min(EPS)).clamp(max=1) * factors
    if not torch.isfinite(change).all():
        raise FloatingPointError("Nonfinite ridge correction.")
    weight = parent["weight"] + change / parent["scale"] if (factors > 0).any() else parent["weight"]
    diagnostics = {"active_classes": int((factors > 0).sum()), "mean_gate": float(gate.mean()),
                   "mean_shrinkage": float(evidence["shrinkage"].mean()),
                   "reflection_trust": float(evidence["view_trust"][:, 0].mean()),
                   "crop_trust": float(evidence["view_trust"][:, 1].mean()),
                   "support_margin": float(evidence["canonical_margin"].mean()),
                   "support_margin_se": float(evidence["margin_se"].mean()),
                   "max_logit_bound": float(change.norm(dim=0).max())}
    return {**parent, "weight": weight, "residual": weight - parent["anchor"]}, diagnostics


def fit_methods(data, seed, names):
    old = tuple(name for name in names if name not in RIDGE_METHODS)
    heads, fits = fit_reliability_methods(data, seed, old)
    rows = {r["method"]: r for r in fits}
    for name in names:
        if name in rows:
            continue
        start = time.process_time()
        predictor, diagnostic = ridge_correction(name, heads[PARENT], data.views, data.labels)
        fit_cpu = time.process_time() - start
        logits = score(predictor, data.val_x)
        previous = rows[PARENT]
        heads[name] = predictor
        rows[name] = {**previous, **diagnostic, "method": name, "fit_cpu_s": previous["fit_cpu_s"] + fit_cpu,
                      "val_correct": int((logits.argmax(-1) == data.val_y).sum()),
                      "val_nll": validation_metrics(logits, data.val_y)["nll"]}
    return heads, [rows[name] for name in names]
