"""
Loss functions for paper-03 mammography fine-tuning.

Provides:
  - StandardCrossEntropy (baseline, via torch.nn.CrossEntropyLoss for parity)
  - StandardFocalLoss (Lin et al. 2017)
  - DensityAwareFocalLoss (proposed contribution, paper-03 H2)

The density-aware variant reads (alpha, gamma) from the BI-RADS density bin
of each sample rather than from the class label. An optional auxiliary
density classification head can be wired in via the aux_weight argument
(see methods_v1.md section 3.5).

References
----------
Lin TY et al. Focal Loss for Dense Object Detection. ICCV 2017.
methods_v1.md section 3.5 (Density-Aware Focal Loss).
research_proposal_v3.md section 6.2 (Stage 2 ablation lineup).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class StandardFocalLoss(nn.Module):
    """Focal loss for binary classification (Lin et al. 2017).

    L = -alpha_t * (1 - p_t)^gamma * log(p_t)
    where p_t is the model's estimated probability for the true class
    and alpha_t is alpha for the positive class, (1 - alpha) for negative.

    Args:
        alpha: positive-class weighting in [0, 1]. Default 0.25 per Lin 2017.
        gamma: focusing parameter, larger gamma down-weights easy examples.
            Default 2.0 per Lin 2017.
        reduction: 'mean' (default), 'sum', or 'none'.
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}")
        if gamma < 0:
            raise ValueError(f"gamma must be >= 0, got {gamma}")
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError(f"reduction must be mean/sum/none, got {reduction}")
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute focal loss.

        Args:
            logits: shape (B, 2) raw scores for binary classes.
            targets: shape (B,) integer class labels in {0, 1}.

        Returns:
            Scalar loss if reduction is mean/sum, else (B,) tensor.
        """
        if logits.dim() != 2 or logits.size(1) != 2:
            raise ValueError(f"expected logits (B, 2), got {tuple(logits.shape)}")
        targets = targets.long()

        log_p = F.log_softmax(logits, dim=-1)
        p = log_p.exp()
        log_p_t = log_p.gather(1, targets.unsqueeze(1)).squeeze(1)
        p_t = p.gather(1, targets.unsqueeze(1)).squeeze(1)

        alpha_t = self.alpha * targets.float() + (1.0 - self.alpha) * (1.0 - targets.float())
        focal = -alpha_t * (1.0 - p_t).pow(self.gamma) * log_p_t

        if self.reduction == "mean":
            return focal.mean()
        if self.reduction == "sum":
            return focal.sum()
        return focal


class DensityAwareFocalLoss(nn.Module):
    """Density-aware focal loss (paper-03 proposed contribution).

    Per-sample (alpha, gamma) are looked up from the BI-RADS density bin.
    Bins are 0..3, corresponding to BI-RADS A..D (1..4). This lets the
    loss focus harder on the dense-tissue minority subgroup (BI-RADS D)
    without over-down-weighting easy classes elsewhere.

    Optionally pairs with an auxiliary 4-class density head:
        L_total = L_main + aux_weight * L_aux_density

    Args:
        alpha_per_density: dict mapping density bin (0..3) to alpha in [0, 1].
            Defaults bias upward for D3 and D4 cells.
        gamma_per_density: dict mapping density bin (0..3) to gamma >= 0.
            Defaults are slightly higher for D3, D4 to focus more on hard
            minority cases.
        aux_weight: lambda for auxiliary density classification loss. 0 disables.
        reduction: 'mean' or 'sum' for the main loss term.
    """

    def __init__(
        self,
        alpha_per_density: Optional[dict] = None,
        gamma_per_density: Optional[dict] = None,
        aux_weight: float = 0.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.alpha_per_density = alpha_per_density or {0: 0.25, 1: 0.30, 2: 0.40, 3: 0.55}
        self.gamma_per_density = gamma_per_density or {0: 2.0, 1: 2.0, 2: 2.5, 3: 3.0}
        if set(self.alpha_per_density.keys()) != {0, 1, 2, 3}:
            raise ValueError("alpha_per_density must have keys 0..3 (BI-RADS A..D)")
        if set(self.gamma_per_density.keys()) != {0, 1, 2, 3}:
            raise ValueError("gamma_per_density must have keys 0..3 (BI-RADS A..D)")
        for v in self.alpha_per_density.values():
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"alpha_per_density values must be in [0, 1], got {v}")
        for v in self.gamma_per_density.values():
            if v < 0:
                raise ValueError(f"gamma_per_density values must be >= 0, got {v}")
        if aux_weight < 0:
            raise ValueError(f"aux_weight must be >= 0, got {aux_weight}")
        if reduction not in {"mean", "sum"}:
            raise ValueError(f"reduction must be mean/sum, got {reduction}")

        # Pre-bake lookup tensors of length 4 for fast indexing on device.
        self._alpha_lut = torch.tensor(
            [self.alpha_per_density[i] for i in range(4)], dtype=torch.float32
        )
        self._gamma_lut = torch.tensor(
            [self.gamma_per_density[i] for i in range(4)], dtype=torch.float32
        )
        self.aux_weight = float(aux_weight)
        self.reduction = reduction

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        density_bins: torch.Tensor,
        density_logits: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute density-aware focal loss with optional auxiliary head.

        Args:
            logits: shape (B, 2) cancer detection logits.
            targets: shape (B,) cancer label in {0, 1}.
            density_bins: shape (B,) BI-RADS density bin in {0, 1, 2, 3}.
            density_logits: shape (B, 4) auxiliary density head logits. Required
                when aux_weight > 0.

        Returns:
            Scalar loss tensor.
        """
        if logits.dim() != 2 or logits.size(1) != 2:
            raise ValueError(f"expected logits (B, 2), got {tuple(logits.shape)}")
        if density_bins.dim() != 1:
            raise ValueError(f"expected density_bins (B,), got {tuple(density_bins.shape)}")
        density_bins = density_bins.long()
        targets = targets.long()
        if (density_bins.min() < 0) or (density_bins.max() > 3):
            raise ValueError("density_bins must be in {0, 1, 2, 3}")

        device = logits.device
        alpha_lut = self._alpha_lut.to(device)
        gamma_lut = self._gamma_lut.to(device)

        alpha_d = alpha_lut[density_bins]
        gamma_d = gamma_lut[density_bins]
        # Combine density-conditional alpha with class direction.
        alpha_t = alpha_d * targets.float() + (1.0 - alpha_d) * (1.0 - targets.float())

        log_p = F.log_softmax(logits, dim=-1)
        p = log_p.exp()
        log_p_t = log_p.gather(1, targets.unsqueeze(1)).squeeze(1)
        p_t = p.gather(1, targets.unsqueeze(1)).squeeze(1)

        focal = -alpha_t * (1.0 - p_t).pow(gamma_d) * log_p_t
        loss_main = focal.mean() if self.reduction == "mean" else focal.sum()

        if self.aux_weight > 0.0:
            if density_logits is None:
                raise ValueError("aux_weight > 0 requires density_logits")
            if density_logits.dim() != 2 or density_logits.size(1) != 4:
                raise ValueError(
                    f"expected density_logits (B, 4), got {tuple(density_logits.shape)}"
                )
            loss_aux = F.cross_entropy(density_logits, density_bins, reduction=self.reduction)
            return loss_main + self.aux_weight * loss_aux
        return loss_main


def build_loss(loss_type: str, **kwargs) -> nn.Module:
    """Factory for the three loss types used in paper-03 ablation A1.

    Args:
        loss_type: one of 'ce', 'focal', 'daf'.
        **kwargs: forwarded to the respective loss constructor.

    Returns:
        Instantiated loss module.
    """
    loss_type = loss_type.lower()
    if loss_type == "ce":
        return nn.CrossEntropyLoss()
    if loss_type == "focal":
        return StandardFocalLoss(
            alpha=kwargs.get("alpha", 0.25),
            gamma=kwargs.get("gamma", 2.0),
        )
    if loss_type == "daf":
        return DensityAwareFocalLoss(
            alpha_per_density=kwargs.get("alpha_per_density"),
            gamma_per_density=kwargs.get("gamma_per_density"),
            aux_weight=kwargs.get("aux_weight", 0.0),
        )
    raise ValueError(f"unknown loss_type {loss_type!r} (choose ce / focal / daf)")


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(42)
    batch = 8
    logits = torch.randn(batch, 2)
    targets = torch.tensor([0, 1, 0, 1, 1, 0, 1, 0])
    density = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])

    ce = nn.CrossEntropyLoss()(logits, targets)
    focal = StandardFocalLoss()(logits, targets)
    daf = DensityAwareFocalLoss()(logits, targets, density)

    print(f"Standard CE        : {ce.item():.4f}")
    print(f"Standard Focal     : {focal.item():.4f}")
    print(f"Density-Aware Focal: {daf.item():.4f}")

    density_logits = torch.randn(batch, 4)
    daf_aux = DensityAwareFocalLoss(aux_weight=0.5)(
        logits, targets, density, density_logits
    )
    print(f"DAF + aux (lam=0.5): {daf_aux.item():.4f}")

    # Factory parity
    for name in ("ce", "focal", "daf"):
        module = build_loss(name)
        if name == "daf":
            value = module(logits, targets, density)
        elif name == "focal":
            value = module(logits, targets)
        else:
            value = module(logits, targets)
        print(f"factory[{name:>5}]   : {value.item():.4f}")
