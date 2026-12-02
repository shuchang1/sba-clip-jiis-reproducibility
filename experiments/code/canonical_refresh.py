"""Bounded canonical support updates and exact refresh of cached category labels."""
from __future__ import annotations

from dataclasses import dataclass
import math
import time

import torch
import torch.nn.functional as F

from cached_baselines import score
from final_round import fit_one
from reliability_adaptation import EPS, GRADIENT_STEP, MAX_LOGIT_CHANGE, PARENT, fit_correction, gradient_direction

NORM_LIMIT = 1.00001
CANDIDATE = "canonical_update"
CONTINUATION = "all_view_update"
TASKRES_UPDATE = "taskres_canonical_update"
SOURCE_METHOD = {CANDIDATE: PARENT, CONTINUATION: PARENT, TASKRES_UPDATE: "taskres"}


@dataclass(frozen=True)
class ParentLabels:
    """Predictions and top-two margins attached to one fixed descriptor bank."""
    labels: torch.Tensor
    margin: torch.Tensor


def canonical_update(parent, views, labels, cap=MAX_LOGIT_CHANGE):
    """Use explicitly supplied views, with one pre-normalized unit descriptor per view."""
    if (parent.get("kind") != "linear" or views.ndim != 3 or len(views) != len(labels)
            or not math.isfinite(cap) or cap < 0):
        raise ValueError("Expected a linear head, aligned support views, and a nonnegative finite cap.")
    with torch.no_grad():
        weights = views.new_ones(views.shape[:2])
        change = GRADIENT_STEP * gradient_direction(parent, views, labels, weights)
        clipping = (cap / change.norm(dim=0).clamp_min(EPS)).clamp(max=1)
        weight = parent["weight"] + change * (clipping / float(parent["scale"]))
        if not torch.isfinite(weight).all():
            raise ValueError("The corrected head must have finite coefficients.")
        return {**parent, "weight": weight, **(
            {"residual": weight - parent["anchor"]} if "anchor" in parent else {})}


def fit_methods(data, seed, methods):
    heads, timings = {}, {}
    for method in methods:
        start = time.process_time()
        if method in SOURCE_METHOD:
            source = SOURCE_METHOD[method]
            previous = timings[source]
            views = data.views if method == CONTINUATION else data.views[:, :1]
            estimator = canonical_update(heads[source], views, data.labels)
            epoch, updates, checks = (previous[k] for k in ("epoch", "updates", "checks"))
            total = previous["fit_cpu_ms"] + 1000 * (time.process_time() - start)
        elif method in {"legacy_canonical", "transform_consistency", "complete"}:
            source = timings[PARENT]
            variant = "ungated_canonical" if method == "legacy_canonical" else method
            estimator, _ = fit_correction(variant, heads[PARENT], data.views, data.labels)
            epoch, updates, checks = (source[k] for k in ("epoch", "updates", "checks"))
            total = source["fit_cpu_ms"] + 1000 * (time.process_time() - start)
        else:
            estimator, epoch, updates, checks = fit_one(method, data, seed)
            total = 1000 * (time.process_time() - start)
        parameters = ("weight",) if estimator["kind"] == "linear" else ("support", "coefficients", "text_weight")
        heads[method] = estimator
        timings[method] = {"epoch": epoch, "updates": updates, "checks": checks, "fit_cpu_ms": total,
                           "score_coefficients": sum(estimator[k].numel() for k in parameters)}
    return heads, timings


@torch.no_grad()
def cache_labels(parent, x):
    if (x.ndim != 2 or x.dtype != torch.float32 or x.device.type != "cpu"
            or not torch.isfinite(x).all() or (x.double().norm(dim=1) > NORM_LIMIT).any()):
        raise ValueError("The archive requires finite CPU float32 descriptors within the declared norm bound.")
    logits = score(parent, x)
    if logits.shape[1] < 2 or not torch.isfinite(logits).all():
        raise ValueError("The parent must produce at least two finite logits per item.")
    pairs = logits.topk(2, dim=1).values.double()
    return ParentLabels(logits.argmax(1), pairs[:, 0] - pairs[:, 1])


def effective_weights(head):
    scale = float(head.get("scale", 0))
    weight = head.get("weight")
    if (head.get("kind") != "linear" or not isinstance(weight, torch.Tensor) or weight.ndim != 2
            or weight.dtype != torch.float32 or weight.device.type != "cpu"
            or not math.isfinite(scale) or scale <= 0 or not torch.isfinite(weight).all()):
        raise ValueError("Certificate requires a positive-scale CPU float32 linear head.")
    return weight.double() * scale


@torch.no_grad()
def refresh_limits(parent, updated):
    """Worst-case score-gap change and a float32 rounding allowance, by parent class."""
    old, new = effective_weights(parent), effective_weights(updated)
    if old.shape != new.shape or old.size(1) < 2:
        raise ValueError("The head must use the same descriptor and class bank.")
    # Work with the effective scale of both heads. The gamma allowance covers
    # rounded float32 products, sums and the outer scale for two logits at each head.
    count = 2 * old.size(0) + 4
    unit_roundoff = 2 ** -24
    gamma = count * unit_roundoff / (1 - count * unit_roundoff)
    error = (old.norm(dim=0) + new.norm(dim=0)) * gamma * NORM_LIMIT
    delta = (new - old).T.contiguous()
    pair = (delta[:, None] - delta[None, :]).norm(dim=2) * NORM_LIMIT
    bound = pair + error[:, None] + error[None, :] + 1e-10
    bound.fill_diagonal_(-torch.inf)
    return bound.amax(dim=1)


@torch.no_grad()
def reuse_labels(updated, x, cache, limits):
    """Refresh labels for the same descriptor bank used by cache_labels."""
    if len(x) != len(cache.labels) or cache.labels.shape != cache.margin.shape:
        raise ValueError("The cached labels and margins must match the descriptor bank.")
    uncertain = torch.where(cache.margin <= limits[cache.labels])[0]
    predicted = cache.labels.clone()
    if uncertain.numel():
        predicted[uncertain] = score(updated, x.index_select(0, uncertain)).argmax(1)
    return predicted, len(predicted) - len(uncertain)
