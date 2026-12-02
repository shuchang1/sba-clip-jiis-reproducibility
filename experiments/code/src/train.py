"""Train using support and validation only; testing is a separate command."""
from __future__ import annotations
import copy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from src.models.proposed_method import ResidualClassifier
from src.models.modules import StabilityBudget
from src.methods.baselines import fit_cached_baseline, validation_metrics, selection_key
from src.utils import (StageTimer, apply_path_overrides, atomic_json, atomic_torch_save,
                       base_parser, check_deadline, environment_info, fingerprint,
                       load_config, resolve_device, seed_everything, source_digest, sync)


GRADIENT_METHODS = {"linear_probe", "text_probe", "sba", "full_consistency",
                    "residual_consistency", "global_budget", "normalized_global_budget",
                    "shared_threshold", "two_sided", "shared_denominator", "per_view_sba"}
STABILITY_METHODS = GRADIENT_METHODS - {"linear_probe", "text_probe"}


@dataclass
class FitData:
    """The fitting interface deliberately contains no test rows or test labels."""
    views: torch.Tensor
    labels: torch.Tensor
    val_x: torch.Tensor
    val_y: torch.Tensor
    text_features: torch.Tensor
    logit_scale: float


def make_fit_data(cache: dict, seed: int, device: torch.device) -> FitData:
    split = cache["splits"][str(seed)]
    train_idx = torch.as_tensor(split["train"], dtype=torch.long)
    val_idx = torch.as_tensor(split["val"], dtype=torch.long)
    test_idx = torch.as_tensor(split["test"], dtype=torch.long)
    for name, indices in [("train", train_idx), ("validation", val_idx), ("test", test_idx)]:
        if name == "test" and indices.ndim == 1 and not len(indices):
            continue  # A selection-only cache deliberately contains no test rows.
        if indices.ndim != 1 or not len(indices):
            raise ValueError(f"Empty or invalid {name} indices.")
        if int(indices.min()) < 0 or int(indices.max()) >= len(cache["x"]):
            raise ValueError(f"Out-of-range {name} indices.")
        if len(torch.unique(indices)) != len(indices):
            raise ValueError(f"Repeated {name} indices.")
    sets = [set(x.tolist()) for x in [train_idx, val_idx, test_idx]]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise ValueError("Train/validation/test index leakage detected.")
    if not bool(cache["aug_mask"][train_idx].all()):
        raise ValueError("Support augmentation cache is incomplete.")
    classes = cache["text_features"].shape[0]
    fit_labels = cache["y"][torch.cat([train_idx, val_idx])]
    if fit_labels.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError("Support/validation labels must have integer dtype; do not truncate labels.")
    if int(fit_labels.min()) < 0 or int(fit_labels.max()) >= classes:
        raise ValueError("Support/validation labels fall outside the text classifier classes.")
    for name, values in (("support", cache["x"][train_idx]),
                         ("support views", cache["aug_x"][train_idx]),
                         ("validation", cache["x"][val_idx]),
                         ("text", cache["text_features"])):
        if not torch.isfinite(values).all() or (values.float().norm(dim=-1) <= 0).any():
            raise ValueError(f"Nonfinite or zero-norm {name} features.")
    if not math.isfinite(float(cache["logit_scale"])) or float(cache["logit_scale"]) <= 0:
        raise ValueError("Cached logit_scale must be finite and positive.")
    canonical = F.normalize(cache["x"][train_idx].float(), dim=-1)
    augmented = F.normalize(cache["aug_x"][train_idx].float(), dim=-1)
    views = torch.cat([canonical[:, None], augmented], 1).to(device)
    return FitData(views=views, labels=cache["y"][train_idx].long().to(device),
                   val_x=F.normalize(cache["x"][val_idx].float(), dim=-1).to(device),
                   val_y=cache["y"][val_idx].long().to(device),
                   text_features=F.normalize(cache["text_features"].float(), dim=-1).to(device),
                   logit_scale=float(cache["logit_scale"]))


def experiment_identity(config: dict, cache: dict, dataset: str, seed: int) -> dict:
    # Method selection and path spelling do not change an individual experiment.
    return {"project": config["project"], "training": config["training"],
            "baselines": config["baselines"], "evaluation": config["evaluation"],
            "dataset": dataset, "seed": int(seed),
            "cache_metadata": cache["metadata"], "source_sha256": source_digest()}


def experiment_dir(config: dict, cache: dict, dataset: str, seed: int) -> Path:
    # The same run family spans seeds. Cache metadata contains all predetermined splits.
    identity = experiment_identity(config, cache, dataset, seed)
    identity.pop("seed")
    family = fingerprint(identity)[:16]
    return Path(config["paths"]["output_root"]) / f"run_{family}" / dataset / f"seed_{seed}"


def candidate_hyperparameters(method: str, config: dict) -> list[dict]:
    train = config["training"]
    if method in {"linear_probe", "text_probe"}:
        return [{"isotropic_lambda": float(x), "gamma": 0.0} for x in train["probe_lambdas"]]
    return [{"isotropic_lambda": float(train["isotropic_lambda"]), "gamma": float(g)}
            for g in train["stability_gammas"]]


def fit_one_gradient_candidate(method: str, data: FitData, config: dict,
                               hps: dict, seed: int,
                               deadline: float | None = None, *,
                               budget_class=StabilityBudget) -> tuple[dict, dict, list]:
    cfg = config["training"]
    for key in ("epochs", "batch_size", "eval_every", "patience"):
        if int(cfg[key]) <= 0:
            raise ValueError(f"training.{key} must be positive")
    device = data.views.device
    seed_everything(seed, cfg["deterministic"])
    model = ResidualClassifier(data.text_features, data.logit_scale,
                               text_initialized=method != "linear_probe").to(device)
    delta = data.views[:, 1:] - data.views[:, :1]
    budget = budget_class(delta, data.text_features.t(), data.logit_scale,
                          cfg["budget_epsilon"], per_view=method == "per_view_sba").to(device)
    optimizer = torch.optim.Adam([model.residual], lr=float(cfg["lr"]), weight_decay=0.0)
    amp = bool(cfg["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    # Defaults fit the whole support set for ALL methods. A configured smaller
    # batch is permitted except for the genuinely global-budget ablation.
    n = len(data.labels)
    batch_size = min(n, int(cfg["batch_size"]))
    if method in {"global_budget", "normalized_global_budget"} and batch_size != n:
        raise ValueError(f"{method} requires training.batch_size >= the support count; use the same full batch for all controls.")
    best_state = copy.deepcopy(model.state_dict())
    with torch.no_grad():
        best_metrics = validation_metrics(model(data.val_x), data.val_y)
    best_epoch, stale = 0, 0
    history = []
    best_key = selection_key(best_metrics)
    for epoch in range(1, int(cfg["epochs"]) + 1):
        check_deadline(deadline)
        order = torch.randperm(n, device=device)
        totals = {"loss": 0.0, "ce": 0.0, "stability": 0.0, "isotropic": 0.0}
        last_grad_norm = 0.0
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(data.views[idx].reshape(-1, data.views.shape[-1]))
                labels = data.labels[idx].repeat_interleave(data.views.shape[1])
                ce = F.cross_entropy(logits.float(), labels)
            isotropic = model.isotropic_penalty()
            stability = (budget(delta[idx], model.weight, model.residual, idx, method)
                         if method in STABILITY_METHODS else ce.new_zeros(()))
            loss = ce + hps["isotropic_lambda"] * isotropic + hps["gamma"] * stability
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss in {method}, epoch {epoch}.")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
            if not torch.isfinite(grad_norm):
                raise FloatingPointError("Non-finite gradient; reduce LR or disable AMP.")
            scaler.step(optimizer)
            scaler.update()
            last_grad_norm = float(grad_norm)
            for key, value in [("loss", loss), ("ce", ce), ("stability", stability), ("isotropic", isotropic)]:
                totals[key] += float(value.detach()) * len(idx) / n
        if epoch % int(cfg["eval_every"]) == 0 or epoch == int(cfg["epochs"]):
            with torch.no_grad():
                val = validation_metrics(model(data.val_x), data.val_y)
            history.append({"epoch": epoch, **totals, "gradient_norm": last_grad_norm, "validation": val})
            if selection_key(val) < best_key:
                best_key, best_metrics = selection_key(val), val
                best_state = copy.deepcopy(model.state_dict())
                best_epoch, stale = epoch, 0
            else:
                stale += 1
            if epoch >= int(cfg["min_epochs"]) and stale >= int(cfg["patience"]):
                break
    model.load_state_dict(best_state)
    with torch.no_grad():
        diag = budget.diagnostics(delta, model.weight, model.residual)
        diag["support_view_prediction_disagreement"] = float(
            (model(data.views[:, 1:]).argmax(-1) != model(data.views[:, :1]).argmax(-1)).float().mean())
    predictor = model.export_predictor()
    return predictor, {"hyperparameters": hps, "validation": best_metrics,
                       "best_epoch": best_epoch, "epochs_executed": epoch,
                       "initialization_selected": best_epoch == 0,
                       "identity_selected": best_epoch == 0 and method != "linear_probe",
                       "last_gradient_norm": last_grad_norm,
                       "diagnostics": diag,
                       "optimization_batch_size": batch_size}, history


def train_method(method: str, data: FitData, config: dict, seed: int,
                 out_dir: Path, identity: dict, deadline: float | None = None,
                 resume: bool = True) -> Path:
    target = out_dir / method
    target.mkdir(parents=True, exist_ok=True)
    checkpoint = target / "best_model.pt"
    expected = fingerprint({"identity": identity, "method": method})
    complete = target / "fit_complete.json"
    if resume and checkpoint.exists() and complete.exists():
        prior = json.loads(complete.read_text())
        if prior.get("fit_fingerprint") == expected:
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if saved.get("fit_fingerprint") != expected:
                raise RuntimeError(f"Checkpoint and completion marker disagree: {checkpoint}")
            print(f"REUSE {identity['dataset']} seed={seed} {method}", flush=True)
            return checkpoint
        raise RuntimeError(f"Refusing to reuse inconsistent checkpoint {checkpoint}")
    started = time.time()
    atomic_json(target / "run_config.json", {"config": config, "identity": identity,
                                           "method": method, "fit_fingerprint": expected,
                                           "environment": environment_info()})
    try:
        with StageTimer(data.views.device) as timer:
            if method in GRADIENT_METHODS:
                best = None
                all_trials = []
                candidates_reused = 0
                for number, hps in enumerate(candidate_hyperparameters(method, config)):
                    check_deadline(deadline)
                    candidate_path = target / f"candidate_{number:02d}.pt"
                    trial_fingerprint = fingerprint({"fit": expected, "hps": hps})
                    if resume and candidate_path.exists():
                        saved = torch.load(candidate_path, map_location="cpu", weights_only=False)
                        if saved["trial_fingerprint"] != trial_fingerprint:
                            raise RuntimeError("Candidate fingerprint mismatch.")
                        predictor, info, history = saved["predictor"], saved["info"], saved["history"]
                        candidates_reused += 1
                    else:
                        candidate_start = time.perf_counter()
                        predictor, info, history = fit_one_gradient_candidate(method, data, config, hps, seed, deadline)
                        sync(data.views.device)
                        info["fit_seconds"] = time.perf_counter() - candidate_start
                        atomic_torch_save(candidate_path, {"trial_fingerprint": trial_fingerprint,
                                                           "predictor": predictor, "info": info, "history": history})
                    all_trials.append(info)
                    atomic_json(target / f"history_{number:02d}.json", history)
                    if best is None or selection_key(info["validation"]) < selection_key(best[1]["validation"]):
                        best = predictor, info
                if best is None:
                    raise ValueError("Empty gradient search grid.")
                predictor, info = best
            else:
                predictor, info, all_trials = fit_cached_baseline(
                    method, data.views, data.labels, data.val_x, data.val_y,
                    data.text_features, data.logit_scale, config, deadline)
            atomic_torch_save(checkpoint, {"predictor": predictor, "selection": info,
                                          "fit_fingerprint": expected, "identity": identity,
                                          "method": method, "config": config})
        report = {"fit_fingerprint": expected, "method": method,
                  "dataset": identity["dataset"], "seed": seed,
                  "purpose": config["project"]["purpose"],
                  "selected": info, "all_trials": all_trials,
                  "search_candidates": len(all_trials), "timing": timer.metrics,
                  "timing_scope": "this_invocation_wall_time_including_reused_candidate_loads",
                  "candidate_compute_seconds_sum": (sum(t.get("fit_seconds", 0.0) for t in all_trials)
                                                    if method in GRADIENT_METHODS else timer.metrics["wall_seconds"]),
                  "candidates_reused": candidates_reused if method in GRADIENT_METHODS else 0,
                  "started_unix": started, "completed_unix": time.time(),
                  "test_labels_used_for_fitting": False}
        atomic_json(complete, report)
        print(f"FIT {identity['dataset']} seed={seed} {method}: val={info['validation']['accuracy']:.4f}", flush=True)
        return checkpoint
    except Exception as exc:
        atomic_json(target / f"failure_{int(time.time())}.json",
                    {"type": type(exc).__name__, "message": str(exc), "completed": False,
                     "started_unix": started, "time": time.time()})
        raise


def run_training(config: dict, dataset: str, device: torch.device, methods: list[str],
                 seeds: list[int] | None = None, deadline: float | None = None,
                 resume: bool = True) -> list[Path]:
    from src.extract_features import load_feature_cache, resolve_cache_path
    cache = load_feature_cache(resolve_cache_path(config["paths"]["cache_root"], dataset))
    # Guard against a 'latest' pointer from a differently scoped smoke/core run.
    from src.datasets.loader import validate_cache_protocol
    validate_cache_protocol(cache, config, dataset)
    torch.set_num_threads(int(config["training"]["cpu_threads"]))
    seeds = seeds or list(config["data"]["seeds"])
    checkpoints = []
    for seed in seeds:
        check_deadline(deadline)
        data = make_fit_data(cache, seed, device)
        identity = experiment_identity(config, cache, dataset, seed)
        out_dir = experiment_dir(config, cache, dataset, seed)
        for method in methods:
            check_deadline(deadline)
            checkpoints.append(train_method(method, data, config, seed, out_dir, identity, deadline, resume))
    return checkpoints


def main():
    parser = base_parser(__doc__)
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--deadline", type=float)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    config = apply_path_overrides(load_config(args.config), args)
    methods = args.methods or config["methods"]["core"]
    for dataset in ([args.dataset] if args.dataset else config["data"]["datasets"]):
        run_training(config, dataset, resolve_device(args.device), methods, args.seeds,
                     args.deadline, not args.no_resume)


if __name__ == "__main__":
    main()
