"""Per-support inherited sensitivity budgets; no test data enters this module."""
from __future__ import annotations
import torch
from torch import nn


def center_logits(logits: torch.Tensor) -> torch.Tensor:
    return logits - logits.mean(dim=-1, keepdim=True)


def squared_logit_differences(delta: torch.Tensor, weight: torch.Tensor,
                              logit_scale: float) -> torch.Tensor:
    with torch.autocast(device_type=delta.device.type, enabled=False):
        difference = float(logit_scale) * (delta.float() @ weight.float())
        return center_logits(difference).square()


def sensitivity(delta_features: torch.Tensor, weight: torch.Tensor,
                logit_scale: float) -> torch.Tensor:
    """Return q_i, one energy per original image, with shapes N,V,D and D,C.

    Always FP32: normalized features may be cached in FP16, but squared logit
    differences and subtraction of two energies should not use FP16 arithmetic.
    """
    return squared_logit_differences(delta_features, weight, logit_scale).mean(dim=(-1, -2))


class StabilityBudget(nn.Module):
    """Frozen global normalizer and per-image reference energies.

    Budget statistics are computed ONCE on the complete training support set.
    Validation/test samples and minibatch-dependent medians are never used.
    """
    def __init__(self, train_delta: torch.Tensor, text_weight: torch.Tensor,
                 logit_scale: float, epsilon: float = 1e-6, *, per_view: bool = False):
        super().__init__()
        if train_delta.ndim != 3 or train_delta.shape[1] < 1:
            raise ValueError("A stability budget requires at least one paired support view.")
        with torch.no_grad():
            squared = squared_logit_differences(train_delta, text_weight, logit_scale)
            base = squared.mean(dim=(-1, -2))
            # torch.quantile gives a conventional median for even sized support sets.
            floor = torch.quantile(base.float(), 0.5).clamp_min(float(epsilon))
            denominator = base + floor + float(epsilon)
        self.register_buffer("base", base)
        self.register_buffer("denominator", denominator)
        self.register_buffer("floor", floor)
        self.register_buffer("base_by_view", squared.mean(dim=-1) if per_view else None)
        self.logit_scale = float(logit_scale)

    def forward(self, delta: torch.Tensor, weight: torch.Tensor,
                residual: torch.Tensor, indices: torch.Tensor,
                mode: str = "sba") -> torch.Tensor:
        base = self.base[indices]
        denom = self.denominator[indices]
        if mode == "residual_consistency":
            return (sensitivity(delta, residual, self.logit_scale) / denom).mean()
        if mode == "per_view_sba":
            excess = self.view_excess(delta, weight, indices)
            return (excess.relu().mean(dim=-1) / denom).mean()
        current = sensitivity(delta, weight, self.logit_scale)
        if mode == "sba":
            return (torch.relu(current - base) / denom).mean()
        if mode == "shared_threshold":
            return (torch.relu(current - self.base.mean()) / denom).mean()
        if mode == "two_sided":
            return ((current - base).abs() / denom).mean()
        if mode == "shared_denominator":
            return torch.relu(current - base).mean() / self.denominator.mean()
        if mode == "full_consistency":
            return (current / denom).mean()
        if mode == "global_budget":
            # Training code uses a full support batch for this global ablation.
            return torch.relu(current.mean() - base.mean()) / denom.mean()
        if mode == "normalized_global_budget":
            # Retain SBA's per-image denominator; change only hinge placement.
            return torch.relu(((current - base) / denom).mean())
        raise ValueError(f"Unknown stability mode: {mode}")

    def view_excess(self, delta: torch.Tensor, weight: torch.Tensor,
                    indices: torch.Tensor) -> torch.Tensor:
        if self.base_by_view is None:
            raise ValueError("View excess requires a budget initialized with per_view=True.")
        current = squared_logit_differences(delta, weight, self.logit_scale).mean(dim=-1)
        return current - self.base_by_view[indices]

    @torch.no_grad()
    def diagnostics(self, delta: torch.Tensor, weight: torch.Tensor,
                    residual: torch.Tensor) -> dict:
        current = sensitivity(delta, weight, self.logit_scale)
        extra = (current - self.base) / self.denominator
        return {
            "support_reference_energy": float(self.base.mean()),
            "support_adapted_energy": float(current.mean()),
            "support_excess_positive_mean": float(extra.clamp_min(0).mean()),
            "support_budget_violation_fraction": float((extra > 1e-6).float().mean()),
            "support_residual_energy": float(sensitivity(delta, residual, self.logit_scale).mean()),
            "support_reference_median_floor": float(self.floor),
            "residual_frobenius": float(torch.linalg.vector_norm(residual)),
        }
