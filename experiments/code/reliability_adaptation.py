"""Support-only, bounded corrections to the fitted residual-consistency head."""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from cached_baselines import score
from final_round import fit_one
from src.methods.baselines import validation_metrics

PARENT = "residual_consistency"
ABLATIONS = ("ungated_canonical", "trust_gate", "class_shrinkage", "transform_consistency", "complete")
VARIANTS = {"complete_low": 0.2, "complete_high": 1.2}
MAX_LOGIT_CHANGE = 0.6
GRADIENT_STEP = 8.0
EPS = 1e-8


def support_evidence(views, labels, classes):
    """Class margins of each view against centroids excluding that same sample."""
    counts = torch.bincount(labels, minlength=classes)
    if classes < 2 or (counts < 2).any():
        raise ValueError("Reliability requires at least two classes and two supports per class.")
    indicator = F.one_hot(labels, num_classes=classes).to(views)
    canonical = views[:, 0]
    sums = indicator.T @ canonical
    means = sums / counts[:, None]
    own_without_sample = (sums[labels] - canonical) / (counts[labels, None] - 1)
    similarities = views @ means.T
    rival = similarities.masked_fill(indicator[:, None].bool(), -torch.inf).amax(-1)
    margins = (views * own_without_sample[:, None]).sum(-1) - rival
    original_margin = margins[:, 0]
    average = indicator.T @ original_margin / counts
    dispersion = indicator.T @ (original_margin - average[labels]).square()
    standard_error = (dispersion / (counts * (counts - 1))).sqrt()
    typical_magnitude = indicator.T @ original_margin.abs() / counts
    gate = ((average - standard_error).clamp_min(0) /
            (typical_magnitude + standard_error).clamp_min(EPS)).clamp(0, 1)
    signal = average.clamp_min(0).square()
    shrinkage = signal / (signal + standard_error.square()).clamp_min(EPS)
    positive_margin = original_margin.clamp_min(0)
    retained = torch.minimum(positive_margin[:, None], margins[:, 1:].clamp_min(0))
    view_trust = (indicator.T @ retained) / (indicator.T @ positive_margin).clamp_min(EPS)[:, None]
    return {"gate": gate, "shrinkage": shrinkage, "view_trust": view_trust.clamp(0, 1),
            "canonical_margin": original_margin, "margin_se": standard_error,
            "view_margin": margins[:, 1:]}


def gradient_direction(parent, views, labels, view_weights):
    """Cross-entropy descent direction in logit-weight units, averaged over sources."""
    classes = parent["weight"].shape[1]
    indicator = F.one_hot(labels, num_classes=classes).to(views)
    probabilities = (float(parent["scale"]) * (views @ parent["weight"])).softmax(-1)
    error = indicator[:, None] - probabilities
    sample_weights = view_weights / view_weights.sum(dim=1, keepdim=True)
    return torch.einsum("nvd,nvc,nv->dc", views, error, sample_weights) * (classes / len(labels))


@torch.no_grad()
def fit_correction(method, parent, views, labels):
    if method not in ABLATIONS and method not in VARIANTS:
        raise ValueError(f"Unrecognized reliability correction: {method}")
    if parent["kind"] != "linear" or views.ndim != 3 or len(views) != len(labels):
        raise ValueError("Expected a linear parent and aligned original/augmented support views.")
    classes = parent["weight"].shape[1]
    evidence = support_evidence(views, labels, classes)
    gate = evidence["gate"]
    cap = VARIANTS.get(method, MAX_LOGIT_CHANGE)
    if method in {"ungated_canonical", "transform_consistency"}:
        factors = torch.ones_like(gate)
    else:
        factors = gate
    if method in {"class_shrinkage", "complete", *VARIANTS}:
        factors = factors * evidence["shrinkage"]
    weights = views.new_ones(views.shape[:2])
    if method in {"transform_consistency", "complete", *VARIANTS}:
        weights[:, 1:] = evidence["view_trust"][labels]
    else:
        weights[:, 1:] = 0
    direction = GRADIENT_STEP * gradient_direction(parent, views, labels, weights)
    norm = torch.linalg.vector_norm(direction, dim=0)
    delta = direction * (cap / norm.clamp_min(EPS)).clamp(max=1) * (factors / parent["scale"])
    if not torch.isfinite(delta).all():
        raise ValueError("The support correction contains nonfinite weights.")
    weight = parent["weight"] + delta
    if not (factors > 0).any():
        weight = parent["weight"]
    diagnostic = {"active_classes": int((factors > 0).sum()), "mean_gate": float(gate.mean()),
                  "mean_shrinkage": float(evidence["shrinkage"].mean()),
                  "reflection_trust": float(evidence["view_trust"][:, 0].mean()),
                  "crop_trust": float(evidence["view_trust"][:, 1].mean()),
                  "support_margin": float(evidence["canonical_margin"].mean()),
                  "support_margin_se": float(evidence["margin_se"].mean()),
                  "max_logit_bound": float((delta.norm(dim=0) * parent["scale"]).max())}
    return {**parent, "weight": weight, "residual": weight - parent["anchor"]}, diagnostic


def fit_reliability_methods(data, seed, methods):
    heads, rows = {}, {}
    for method in methods:
        start = time.process_time()
        diagnostic = {}
        if method in {*ABLATIONS, *VARIANTS}:
            predictor, diagnostic = fit_correction(method, heads[PARENT], data.views, data.labels)
            parent = rows[PARENT]
            epoch, updates, checks = (parent[k] for k in ("epoch", "updates", "selection_checks"))
            fit_cpu_s = parent["fit_cpu_s"] + time.process_time() - start
        else:
            predictor, epoch, updates, checks = fit_one(method, data, seed)
            fit_cpu_s = time.process_time() - start
        logits = score(predictor, data.val_x)
        val = validation_metrics(logits, data.val_y)
        keys = ("weight",) if predictor["kind"] == "linear" else ("support", "coefficients", "text_weight")
        heads[method] = predictor
        rows[method] = {"method": method, "epoch": epoch, "updates": updates, "selection_checks": checks,
                        "val_correct": int((logits.argmax(-1) == data.val_y).sum()), "val_size": len(data.val_y),
                        "val_nll": val["nll"], "fit_cpu_s": fit_cpu_s,
                        "trainable_parameters": predictor.get("trainable_parameters", 0),
                        "score_parameters": sum(predictor[key].numel() for key in keys), **diagnostic}
    return heads, list(rows.values())
