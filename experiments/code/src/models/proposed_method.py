"""SBA-CLIP uses an ordinary linear classifier at inference."""
from __future__ import annotations
import torch
from torch import nn


class ResidualClassifier(nn.Module):
    """Column weights T+U, deliberately NOT renormalized during training.

    Keeping the head linear preserves the stated convex training objective.
    Normalizing W every forward would define a different, nonconvex method.
    """
    def __init__(self, text_features: torch.Tensor, logit_scale: float,
                 text_initialized: bool = True):
        super().__init__()
        if text_features.ndim != 2:
            raise ValueError("Expected text features in C,D order.")
        weight = text_features.float().t().contiguous()
        self.register_buffer("anchor", weight if text_initialized else torch.zeros_like(weight))
        self.residual = nn.Parameter(torch.zeros_like(weight))
        self.logit_scale = float(logit_scale)

    @property
    def weight(self) -> torch.Tensor:
        return self.anchor + self.residual

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.logit_scale * (features @ self.weight)

    def isotropic_penalty(self) -> torch.Tensor:
        return self.residual.float().square().sum() / self.residual.shape[1]

    def export_predictor(self) -> dict:
        return {"kind": "linear", "weight": self.weight.detach().cpu(),
                "anchor": self.anchor.detach().cpu(),
                "residual": self.residual.detach().cpu(),
                "scale": self.logit_scale,
                "trainable_parameters": self.residual.numel(),
                "extra_inference_parameters": 0,
                "inference_note": "Merge T+U once; same matrix multiplication as the zero-shot head."}
