"""Cached baseline fits with explicit candidate and view budgets."""
from __future__ import annotations

import math
import time

from common import P

import numpy as np
import torch
import torch.nn.functional as F
from src.methods.baselines import predict_scores, rbf_kernel, selection_key, validation_metrics


def official_rbf(x, support, beta):
    return (-beta * (1 - x.float() @ support.float().T)).exp()


def prior_scores(x, text):
    return torch.einsum("bd,cd->bc", x.float(), text.float().T)


def score(predictor, x):
    if predictor["kind"] == "proker_official":
        keys = predictor["support"].to(x.device)
        return (
            prior_scores(x, predictor["text_weight"].to(x.device))
            + official_rbf(x, keys, predictor["beta"]) @ predictor["coefficients"].to(x.device)
        )
    return predict_scores(predictor, x)


@torch.no_grad()
def fit_proker(data, grid):
    if grid:
        support = data.views.transpose(0, 1).reshape(-1, data.views.shape[-1])
        labels = data.labels.repeat(data.views.shape[1])
        betas = P["baselines"]["proker_grid_betas"]
        lambdas = P["baselines"]["proker_grid_lambdas"]
        kernel = official_rbf
        kind = "proker_official"
    else:
        support = F.normalize(data.views.float().mean(1), dim=-1)
        labels = data.labels
        betas = P["baselines"]["proker_betas"]
        lambdas = P["baselines"]["proker_lambdas"]
        kernel = rbf_kernel
        kind = "proker"
    text = data.text_features.T.contiguous()
    prior_support = prior_scores(support, text) if grid else support @ text
    residual = F.one_hot(labels, text.shape[1]).float() - prior_support
    identity = torch.eye(len(support), device=support.device)
    history = []
    best = None
    for beta in betas:
        kss = kernel(support, support, beta)
        if grid:
            k_val = kernel(data.val_x, support, beta)
            prior_val = prior_scores(data.val_x, text)
        for lam in lambdas:
            system = (1 / lam) * kss + identity if grid else identity + kss / lam
            coef = torch.linalg.solve(system, residual)
            if not torch.isfinite(coef).all():
                raise FloatingPointError("Nonfinite ProKeR solution")
            val = validation_metrics(prior_val + k_val @ coef, data.val_y) if grid else None
            detail = {"validation": val, "hyperparameters": {"beta": beta, "lambda": lam}}
            history.append(detail)
            if best is None or selection_key(val) < selection_key(best[1]["validation"]):
                best = coef, detail
    coefficients, selected = best
    predictor = {
        "kind": kind, "text_weight": text.cpu(), "support": support.cpu(), "coefficients": coefficients.cpu(),
        **selected["hyperparameters"], "fitted_coefficients": coefficients.numel(), "trainable_parameters": 0,
    }
    return predictor, {**selected, "optimizer_steps": 0, "candidate_count": len(history),
                       "selection_labels_used": len(data.val_y) if grid else 0,
                       "fitted_support_vectors": len(support)}, history


def cosine_logits(x, prototypes, scale):
    return F.normalize(x, dim=-1) @ F.normalize(prototypes, dim=-1).T * scale


def taskres_prototypes(anchor, residual, alpha):
    return anchor + alpha * residual


def clap_multipliers(labels, logits, classes):
    one_hot = F.one_hot(labels, classes)
    return torch.diag(torch.softmax(logits, dim=-1).T @ one_hot.float()) / one_hot.sum(0)


def clap_constraint(prototypes, anchor, multipliers):
    return ((prototypes - anchor).square().sum(dim=-1) * multipliers).mean()


def cosine_lr(epoch, count, lr, warmup_lr):
    if epoch == 1:
        return warmup_lr
    return lr * (1 + math.cos(math.pi * (epoch - 2) / count)) / 2


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def fit_cosine_head(method, data, seed):
    is_taskres = method == "taskres"
    selected = method != "clap_native"
    params = P["baselines"]["taskres" if is_taskres else "clap"]
    anchor = data.text_features
    count = params["epochs"]
    batch = params["batch_size"]
    n, view_count, d = data.views.shape
    n_batches = max(1, n // batch)
    scale = data.logit_scale
    random = np.random.RandomState(seed)
    history = []
    if is_taskres:
        trainable = torch.nn.Parameter(torch.zeros_like(anchor))
        optimizer = torch.optim.Adam([trainable], lr=params["lr"], weight_decay=params["weight_decay"],
                                     betas=tuple(params["betas"]), foreach=False)
        milestones = set(range(0, count + 1, params["eval_every"]))
    else:
        trainable = torch.nn.Parameter(anchor.clone())
        optimizer = torch.optim.SGD([trainable], lr=params["lr"], weight_decay=params["weight_decay"],
                                    momentum=params["momentum"], foreach=False)
        milestones = set(params["candidate_epochs"])
        pool = data.views.transpose(0, 1).reshape(-1, d)
        pool_labels = data.labels.repeat(view_count)
        multipliers = clap_multipliers(pool_labels, cosine_logits(pool, anchor, scale), len(anchor))
    device = data.views.device
    validation_seconds = 0.0

    def prototypes():
        return taskres_prototypes(anchor, trainable, params["alpha"]) if is_taskres else trainable

    @torch.no_grad()
    def assess(epoch, steps):
        nonlocal validation_seconds
        synchronize(device)
        start = time.perf_counter()
        val = validation_metrics(cosine_logits(data.val_x, prototypes(), scale), data.val_y)
        validation_seconds += time.perf_counter() - start
        item = {"epoch": epoch, "steps": steps, "validation": val}
        history.append(item)
        return item

    best = (prototypes().detach().clone(), assess(0, 0)) if selected else None
    steps = 0
    row = torch.arange(n, device=device)
    for epoch in range(1, count + 1):
        for group in optimizer.param_groups:
            group["lr"] = cosine_lr(epoch, count, params["lr"], params["warmup_lr"])
        if is_taskres:
            view_indices = torch.as_tensor(random.randint(view_count, size=n), device=device)
            examples, labels = data.views[row, view_indices], data.labels
            perm = random.permutation(n)
        else:
            examples, labels = pool, pool_labels
            perm = random.rand(len(pool)).argsort()
        ix = torch.as_tensor(perm[:n_batches * batch], device=device)
        for idx in ix.split(batch):
            optimizer.zero_grad(set_to_none=True)
            logits = cosine_logits(examples[idx], prototypes(), scale)
            loss = F.cross_entropy(logits, labels[idx])
            if not is_taskres:
                loss = loss + clap_constraint(trainable, anchor, multipliers)
            loss.backward()
            optimizer.step()
            steps += 1
        if selected and epoch in milestones:
            current = assess(epoch, steps)
            if selection_key(current["validation"]) < selection_key(best[1]["validation"]):
                best = (prototypes().detach().clone(), current)

    last = F.normalize(prototypes().detach(), dim=-1).T.contiguous().cpu()
    weights, choice = best if selected else (prototypes().detach(), {"epoch": count, "steps": steps, "validation": None})
    if not selected:
        history.append(choice)
    predictor = {
        "kind": "linear", "weight": F.normalize(weights, dim=-1).T.contiguous().cpu(), "scale": scale,
        "trainable_parameters": trainable.numel(), "score_convention": "cosine_normalized_weights",
    }
    elapsed_info = {
        "hyperparameters": params, "best_epoch": choice["epoch"], "best_step": choice["steps"],
        "validation": choice["validation"], "optimizer_steps": steps,
        "candidate_count": len(history) if selected else 0,
        "selection_labels_used": len(data.val_y) if selected else 0,
        "validation_eval_seconds": validation_seconds, "last_weight": last,
    }
    if not is_taskres:
        elapsed_info["class_multipliers"] = multipliers.detach().cpu().tolist()
    return predictor, elapsed_info, history
