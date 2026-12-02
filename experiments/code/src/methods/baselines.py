"""Reimplemented baselines under one frozen-feature protocol.

ProKeR follows the released authors' coefficient convention exactly:
    A = solve(I + K/lambda, one_hot(y) - X T)
    scores = x T + K(x,X) A
See https://github.com/ybendou/ProKeR/blob/main/trainers/proker.py .
This is not claimed to reproduce the paper's published benchmark numbers.
"""
from __future__ import annotations
import time
import torch
import torch.nn.functional as F
from src.utils import check_deadline


def validation_metrics(scores: torch.Tensor, labels: torch.Tensor) -> dict:
    if scores.shape[0] != labels.numel() or not torch.isfinite(scores).all():
        raise ValueError("Invalid validation scores.")
    return {"accuracy": float((scores.argmax(-1) == labels).float().mean()),
            "nll": float(F.cross_entropy(scores.float(), labels))}


def selection_key(metrics: dict) -> tuple:
    """Primary validation accuracy, then NLL; deterministic first-candidate tie."""
    return (-metrics["accuracy"], metrics["nll"])


def rbf_kernel(x: torch.Tensor, support: torch.Tensor, beta: float) -> torch.Tensor:
    return torch.exp(-float(beta) * (1 - x.float() @ support.float().t()).clamp_min(0))


def predict_scores(predictor: dict, x: torch.Tensor) -> torch.Tensor:
    kind = predictor["kind"]
    device = x.device
    if kind == "linear":
        return float(predictor["scale"]) * (x.float() @ predictor["weight"].to(device).float())
    support = predictor["support"].to(device).float()
    text = predictor["text_weight"].to(device).float()
    kernel = rbf_kernel(x, support, predictor["beta"])
    if kind == "tip_adapter":
        return (float(predictor["scale"]) * (x.float() @ text) +
                float(predictor["alpha"]) * (kernel @ predictor["targets"].to(device)))
    if kind == "proker":
        return x.float() @ text + kernel @ predictor["coefficients"].to(device)
    raise ValueError(f"Unsupported predictor kind: {kind}")


@torch.no_grad()
def fit_cached_baseline(method: str, views: torch.Tensor, labels: torch.Tensor,
                        val_x: torch.Tensor, val_y: torch.Tensor,
                        text_features: torch.Tensor, logit_scale: float,
                        config: dict, deadline: float | None = None) -> tuple[dict, dict, list]:
    text = text_features.float().t().contiguous()
    if method == "zeroshot":
        predictor = {"kind": "linear", "weight": text.cpu(), "scale": float(logit_scale),
                     "trainable_parameters": 0, "extra_inference_parameters": 0}
        metrics = validation_metrics(predict_scores(predictor, val_x), val_y)
        return predictor, {"hyperparameters": {}, "validation": metrics}, []
    # Average views per ORIGINAL labeled image; augmentations are not extra shots.
    support = F.normalize(views.float().mean(1), dim=-1)
    targets = F.one_hot(labels, text.shape[1]).float()
    bcfg = config["baselines"]
    best = None
    trials = []
    if method == "tip_adapter":
        for beta in bcfg["tip_betas"]:
            check_deadline(deadline)
            kernel = rbf_kernel(val_x, support, beta)
            prior = float(logit_scale) * (val_x @ text)
            cache = kernel @ targets
            for alpha in bcfg["tip_alphas"]:
                metrics = validation_metrics(prior + float(alpha) * cache, val_y)
                hps = {"alpha": float(alpha), "beta": float(beta)}
                trials.append({"hyperparameters": hps, "validation": metrics})
                if best is None or selection_key(metrics) < selection_key(best[1]["validation"]):
                    predictor = {"kind": "tip_adapter", "support": support.cpu(),
                                 "targets": targets.cpu(), "text_weight": text.cpu(),
                                 "scale": float(logit_scale), **hps,
                                 "trainable_parameters": 0,
                                 "fitted_coefficients": 0,
                                 "cache_elements": support.numel() + targets.numel()}
                    best = (predictor, trials[-1])
    elif method == "proker":
        residual_targets = targets - support @ text
        for beta in bcfg["proker_betas"]:
            check_deadline(deadline)
            kernel_ss = rbf_kernel(support, support, beta)
            kernel_vs = rbf_kernel(val_x, support, beta)
            prior = val_x @ text
            identity = torch.eye(len(support), device=support.device, dtype=torch.float32)
            for lam in bcfg["proker_lambdas"]:
                check_deadline(deadline)
                if float(lam) <= 0:
                    raise ValueError("ProKeR lambda must be positive.")
                coefficients = torch.linalg.solve(identity + kernel_ss / float(lam), residual_targets)
                if not torch.isfinite(coefficients).all():
                    raise FloatingPointError("Non-finite ProKeR coefficients.")
                metrics = validation_metrics(prior + kernel_vs @ coefficients, val_y)
                hps = {"beta": float(beta), "lambda": float(lam)}
                trials.append({"hyperparameters": hps, "validation": metrics})
                if best is None or selection_key(metrics) < selection_key(best[1]["validation"]):
                    predictor = {"kind": "proker", "support": support.cpu(),
                                 "text_weight": text.cpu(), "coefficients": coefficients.cpu(),
                                 "beta": float(beta), "lambda": float(lam),
                                 "trainable_parameters": 0,
                                 "fitted_coefficients": coefficients.numel(),
                                 "cache_elements": support.numel() + coefficients.numel(),
                                 "score_convention": "authors_code_unscaled_cosine_prior"}
                    best = (predictor, trials[-1])
    else:
        raise ValueError(f"Unknown cached baseline: {method}")
    if best is None:
        raise ValueError(f"No hyperparameter candidates for {method}.")
    return best[0], best[1], trials
