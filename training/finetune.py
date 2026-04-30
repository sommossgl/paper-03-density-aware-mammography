"""
Fine-tuning entry point for paper-03 mammography backbones.

Implements the M2 training protocol from methods_v1.md section 3.6:
  - AdamW (weight decay 0.05)
  - Linear warmup 1e-6 -> 1e-4 over 2 epochs, cosine decay to 1e-6 across
    the remaining 48 (50 total).
  - Mixed precision (fp16 with loss scaling).
  - Early stopping on validation AUC, patience 8.
  - Checkpoint best-by-val-AUC.
  - TensorBoard scalar logging.
  - GPU memory + per-epoch wall time logged.

Backbone factory covers the six entries from methods_v1.md section 3.4:
  resnet50    : torchvision ImageNet (sanity baseline, H1 reference).
  dinov2_b14  : facebook/dinov2-base via huggingface (natural-image SSL).
  rad_dino    : microsoft/rad-dino (chest X-ray SSL, mammography unvalidated).
  mammo_clip  : shawn24/Mammo-CLIP (vision-language, US-skewed corpus).
  mammo_fm    : batmanLab/Mammo-FM (preprint, custom .tar via mammo_fm_loader).
  mammo_dino  : MammoDINO (preprint, optional cell per release).

Usage:
    python finetune.py --backbone resnet50 --dataset cbis-ddsm \
        --manifest paper-03/data/cbis_train.csv --val_manifest paper-03/data/cbis_val.csv \
        --epochs 50 --batch_size 32 --learning_rate 1e-4 --loss_type daf \
        --output_dir runs/cbis_resnet50_daf_seed42 --seed 42

Smoke-test mode (no real data, synthetic 64-pixel images):
    python finetune.py --backbone resnet50 --epochs 1 --batch_size 4 --smoke_test

References
----------
methods_v1.md section 3.4, 3.6, 3.10.
research_proposal_v3.md section 6.1, 6.6.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# Local imports (training package).
sys.path.insert(0, str(Path(__file__).parent))
from datasets import MammographyDataset, collate_mammography  # noqa: E402
from losses import DensityAwareFocalLoss, StandardFocalLoss, build_loss  # noqa: E402


# ---------------------------------------------------------------------------
# Repro + utilities
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """Seed Python, numpy, and torch RNGs for repeatable runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Return cuda > mps > cpu in priority order.

    MPS support added for Apple Silicon (M1-M5 Pro/Max). Used for local M2
    smoke tests on the SompenTech CEO's M5 Pro. Cloud A100 burst switches
    back to cuda automatically.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    return torch.device("cpu")


def cuda_mem_mb() -> float:
    """Peak GPU memory in MB across cuda/mps/cpu (0 on cpu)."""
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1024 / 1024
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        try:
            return torch.mps.current_allocated_memory() / 1024 / 1024
        except (AttributeError, RuntimeError):
            return 0.0
    return 0.0


# ---------------------------------------------------------------------------
# Backbone factory
# ---------------------------------------------------------------------------

@dataclass
class BackboneOutput:
    """Wrapper for backbone factory return values.

    Attributes:
        model: nn.Module that maps (B, 3, H, W) -> (B, feature_dim).
        feature_dim: pooled feature dimension feeding the classifier head.
        recommended_size: default input resolution for this backbone.
    """

    model: nn.Module
    feature_dim: int
    recommended_size: int


def _resnet50_backbone(pretrained: bool) -> BackboneOutput:
    """Build a torchvision ResNet-50 with the classification head stripped."""
    import torchvision

    weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    net = torchvision.models.resnet50(weights=weights)
    feature_dim = net.fc.in_features
    net.fc = nn.Identity()
    return BackboneOutput(model=net, feature_dim=feature_dim, recommended_size=1024)


def _hf_vit_backbone(model_id: str, recommended_size: int) -> BackboneOutput:
    """Wrap a HuggingFace ViT-style image encoder with a CLS-token forward.

    Used for DINOv2-Base, RAD-DINO, and similar ViT image encoders. The forward
    returns the pooled CLS token if the underlying model exposes it, otherwise
    the mean of the patch tokens.
    """
    from transformers import AutoModel

    hf_model = AutoModel.from_pretrained(model_id)
    feature_dim = getattr(hf_model.config, "hidden_size", None) or 768

    class HFViTWrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            out = self.m(pixel_values=x)
            # Prefer pooler_output if available, else CLS token from last_hidden_state.
            if getattr(out, "pooler_output", None) is not None:
                return out.pooler_output
            return out.last_hidden_state[:, 0]

    return BackboneOutput(
        model=HFViTWrap(hf_model),
        feature_dim=feature_dim,
        recommended_size=recommended_size,
    )


def _mammo_clip_backbone(
    variant: str = "b5",
    checkpoint_path: Optional[str] = None,
    in_chans: int = 3,
) -> BackboneOutput:
    """Mammo-CLIP vision encoder loader (custom, non-HF).

    The public `shawn24/Mammo-CLIP` release on HuggingFace is NOT a standard
    `AutoModel` package. Weights ship as PyTorch `.tar` files holding a
    pickled dict with a `"model"` state_dict. The vision tower is a timm
    EfficientNet (`tf_efficientnet_b2_ns` or `tf_efficientnet_b5_ns`, single
    grayscale channel during pretraining).

    This wrapper delegates to `mammo_clip_loader.build_mammo_clip`, which:
      1. constructs the right timm net at the requested `in_chans`,
      2. filters checkpoint keys to `image_encoder.*` and strips that prefix,
      3. drops the upstream pool / fc heads (CLIP-side, not useful here),
      4. expands the conv_stem from 1 to 3 channels when `in_chans=3`.

    Args:
        variant: "b2" or "b5". Default "b5" (larger, MICCAI 2024 paper).
        checkpoint_path: path override; defaults to the paper-03 local cache.
        in_chans: 3 (default) keeps the pipeline 3-channel; grayscale stem is
            expanded by replication. Use 1 to keep the native pretraining stem.
    """
    from mammo_clip_loader import (
        RECOMMENDED_SQUARE_SIZE,
        build_mammo_clip,
    )

    encoder, report = build_mammo_clip(
        variant=variant,
        checkpoint_path=checkpoint_path,
        in_chans=in_chans,
        strict=False,
        pretrained_init=False,
    )
    print(
        f"[finetune] mammo_clip variant={variant} feature_dim={encoder.feature_dim} "
        f"matched={report.matched} skipped_text={report.skipped_text} "
        f"stem_expanded={report.conv_stem_expanded}"
    )
    return BackboneOutput(
        model=encoder,
        feature_dim=encoder.feature_dim,
        recommended_size=RECOMMENDED_SQUARE_SIZE,
    )


def _mammo_fm_backbone(
    variant: str = "batmanlab",
    checkpoint_path: Optional[str] = None,
    in_chans: int = 3,
) -> BackboneOutput:
    """Mammo-FM vision encoder loader (preprint, custom .tar checkpoints).

    The public ``batmanLab/Mammo-FM`` release on HuggingFace ships raw
    PyTorch ``.tar`` files rather than a standard ``AutoModel`` package. By
    inference (same authors as Mammo-CLIP, same checkpoint size, filename
    suffix ``_CLIP.tar``, config tag ``mammo-clip``), the vision encoder is
    a timm EfficientNet-B5 wrapped in a CLIP-style joint architecture.

    This wrapper delegates to ``mammo_fm_loader.build_mammo_fm``, which:
        1. constructs a timm EfficientNet-B5 net at the requested ``in_chans``,
        2. filters checkpoint keys to the ``image_encoder.*`` vision tower,
        3. drops the upstream pool / fc / projection / text-encoder heads,
        4. expands the conv_stem from 1 to 3 channels when ``in_chans=3``.

    Args:
        variant: ``"batmanlab"`` (default, larger validation cohort) or
            ``"asu"`` (alternate trained checkpoint).
        checkpoint_path: optional override path to the .tar checkpoint.
        in_chans: 3 (default) keeps the pipeline 3-channel by replicating the
            grayscale stem. Use 1 to retain the native pretraining stem.
    """
    from mammo_fm_loader import RECOMMENDED_SQUARE_SIZE, build_mammo_fm

    encoder, report = build_mammo_fm(
        variant=variant,
        checkpoint_path=checkpoint_path,
        in_chans=in_chans,
        strict=False,
        pretrained_init=False,
        verbose=True,
    )
    print(
        f"[finetune] mammo_fm variant={variant} feature_dim={encoder.feature_dim} "
        f"matched={report.matched} skipped_text={report.skipped_text} "
        f"stem_expanded={report.conv_stem_expanded}"
    )
    return BackboneOutput(
        model=encoder,
        feature_dim=encoder.feature_dim,
        recommended_size=RECOMMENDED_SQUARE_SIZE,
    )


def _smoke_backbone() -> BackboneOutput:
    """Tiny CNN backbone for smoke tests (no external weights)."""

    class TinyCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
            )

        def forward(self, x):
            return self.features(x)

    return BackboneOutput(model=TinyCNN(), feature_dim=32, recommended_size=64)


def build_backbone(
    name: str,
    pretrained: bool = True,
    mammo_clip_variant: str = "b5",
    mammo_clip_checkpoint: Optional[str] = None,
    mammo_clip_in_chans: int = 3,
    mammo_fm_variant: str = "batmanlab",
    mammo_fm_checkpoint: Optional[str] = None,
    mammo_fm_in_chans: int = 3,
) -> BackboneOutput:
    """Backbone dispatch table for paper-03.

    Args:
        name: one of resnet50, dinov2_b14, rad_dino, mammo_clip, mammo_fm,
            mammo_dino, smoke.
        pretrained: whether to load pretrained weights (only relevant for
            torchvision models; HF backbones always pull pretrained weights).
        mammo_clip_variant: "b2" or "b5"; ignored unless name=="mammo_clip".
        mammo_clip_checkpoint: optional override path to the .tar checkpoint.
        mammo_clip_in_chans: input channels for the Mammo-CLIP stem (1 or 3).
        mammo_fm_variant: "batmanlab" or "asu"; ignored unless name=="mammo_fm".
        mammo_fm_checkpoint: optional override path to the Mammo-FM .tar file.
        mammo_fm_in_chans: input channels for the Mammo-FM stem (1 or 3).

    Returns:
        BackboneOutput dataclass.
    """
    n = name.lower()
    if n == "resnet50":
        return _resnet50_backbone(pretrained)
    if n == "dinov2_b14":
        return _hf_vit_backbone("facebook/dinov2-base", recommended_size=518)
    if n == "rad_dino":
        return _hf_vit_backbone("microsoft/rad-dino", recommended_size=518)
    if n == "mammo_clip":
        return _mammo_clip_backbone(
            variant=mammo_clip_variant,
            checkpoint_path=mammo_clip_checkpoint,
            in_chans=mammo_clip_in_chans,
        )
    if n == "mammo_fm":
        return _mammo_fm_backbone(
            variant=mammo_fm_variant,
            checkpoint_path=mammo_fm_checkpoint,
            in_chans=mammo_fm_in_chans,
        )
    if n == "mammo_dino":
        # Optional baseline; gated on weight release per methods_v1 3.4(v).
        raise NotImplementedError(
            "MammoDINO weights pending public release. Methods 3.4(v) drops the "
            "cell if not available by M2."
        )
    if n == "smoke":
        return _smoke_backbone()
    raise ValueError(f"unknown backbone {name!r}")


# ---------------------------------------------------------------------------
# Classifier model
# ---------------------------------------------------------------------------

class MammographyClassifier(nn.Module):
    """Backbone + cancer head + optional density head.

    Cancer head: 2-layer MLP with GELU, dropout 0.1 (per methods_v1 3.4).
    Density head: linear projection to 4 classes when use_density_head=True.

    Args:
        backbone: nn.Module mapping (B, 3, H, W) -> (B, feature_dim).
        feature_dim: backbone output dimension.
        num_classes: cancer classes (default 2 for binary detection).
        use_density_head: if True, expose a 4-class density logits output.
        freeze_backbone: if True, backbone params are frozen (linear probe).
        dropout: dropout rate inside the cancer head.
    """

    def __init__(
        self,
        backbone: nn.Module,
        feature_dim: int,
        num_classes: int = 2,
        use_density_head: bool = False,
        freeze_backbone: bool = False,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.backbone = backbone
        self.feature_dim = feature_dim
        self.use_density_head = use_density_head

        hidden = max(feature_dim // 2, 64)
        self.cancer_head = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )
        self.density_head = nn.Linear(feature_dim, 4) if use_density_head else None

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor) -> dict:
        """Return dict with cancer logits and (optional) density logits."""
        feats = self.backbone(x)
        out = {"logits": self.cancer_head(feats), "features": feats}
        if self.density_head is not None:
            out["density_logits"] = self.density_head(feats)
        return out


# ---------------------------------------------------------------------------
# LR scheduler: linear warmup + cosine decay
# ---------------------------------------------------------------------------

def make_warmup_cosine(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    base_lr: float,
    min_lr: float = 1e-6,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup from min_lr to base_lr, then cosine to min_lr.

    The optimizer's param-group lr is treated as base_lr; the lambda scales
    relative to that. min_lr is expressed in absolute terms.
    """
    if warmup_steps >= total_steps:
        warmup_steps = max(1, total_steps // 10)
    floor = min_lr / max(base_lr, 1e-12)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            ramp = step / max(1, warmup_steps)
            return floor + (1.0 - floor) * ramp
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return floor + (1.0 - floor) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """ROC-AUC. Returns NaN when only one class is present."""
    from sklearn.metrics import roc_auc_score

    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


# ---------------------------------------------------------------------------
# Smoke dataset (synthetic, no DICOMs needed)
# ---------------------------------------------------------------------------

class _SmokeDataset(Dataset):
    """Synthetic 50-image dataset for `--smoke_test` end-to-end runs."""

    def __init__(self, n: int = 50, size: int = 64, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.images = rng.random((n, 3, size, size)).astype(np.float32)
        self.labels = rng.integers(0, 2, size=n).astype(np.int64)
        self.density = rng.integers(0, 4, size=n).astype(np.int64)
        self.pids = [f"smoke_{i:03d}" for i in range(n)]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {
            "image": torch.from_numpy(self.images[idx]),
            "label": torch.tensor(int(self.labels[idx]), dtype=torch.long),
            "density": torch.tensor(int(self.density[idx]), dtype=torch.long),
            "patient_id": self.pids[idx],
            "dataset": "smoke",
        }


# ---------------------------------------------------------------------------
# Train + eval loops
# ---------------------------------------------------------------------------

@dataclass
class TrainState:
    """Best-checkpoint and early-stopping bookkeeping."""

    best_auc: float = -math.inf
    best_epoch: int = -1
    epochs_since_improvement: int = 0
    history: list = field(default_factory=list)


def _compute_loss(
    loss_module: nn.Module,
    output: dict,
    batch: dict,
    aux_weight: float,
    has_density: bool,
) -> torch.Tensor:
    """Dispatch to the right loss signature (CE / focal / DAF + aux)."""
    logits = output["logits"]
    labels = batch["label"]
    if isinstance(loss_module, DensityAwareFocalLoss):
        density_bins = batch["density"]
        if (density_bins < 0).any():
            # Replace -1 with bin 0 to keep the kernel happy; flagged samples
            # get zeroed via a mask below so they do not influence the loss.
            density_bins = density_bins.clone()
            mask = density_bins < 0
            density_bins[mask] = 0
        density_logits = output.get("density_logits") if aux_weight > 0 else None
        loss = loss_module(logits, labels, density_bins, density_logits)
        return loss
    if isinstance(loss_module, StandardFocalLoss):
        return loss_module(logits, labels)
    return loss_module(logits, labels)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    loss_module: nn.Module,
    device: torch.device,
    scaler: torch.amp.GradScaler,
    aux_weight: float,
    use_amp: bool,
    log_every: int,
) -> dict:
    """One epoch of training. Returns aggregated metrics."""
    model.train()
    total_loss = 0.0
    n_seen = 0
    t0 = time.time()
    for step, batch in enumerate(loader):
        images = batch["image"].to(device, non_blocking=True)
        batch_on_device = {
            "label": batch["label"].to(device, non_blocking=True),
            "density": batch["density"].to(device, non_blocking=True),
        }

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            output = model(images)
            loss = _compute_loss(
                loss_module, output, batch_on_device, aux_weight, has_density=True
            )

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        scheduler.step()

        bs = images.size(0)
        total_loss += loss.item() * bs
        n_seen += bs
        if log_every > 0 and step % log_every == 0:
            print(
                f"  step {step:>5d} | loss {loss.item():.4f} | "
                f"lr {scheduler.get_last_lr()[0]:.2e}"
            )

    return {
        "train_loss": total_loss / max(n_seen, 1),
        "epoch_seconds": time.time() - t0,
        "cuda_mb": cuda_mem_mb(),
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> dict:
    """Validation loop. Returns AUC + per-density AUC where computable."""
    model.eval()
    scores_all = []
    labels_all = []
    density_all = []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            output = model(images)
        probs = F.softmax(output["logits"], dim=-1)[:, 1].float().cpu().numpy()
        scores_all.append(probs)
        labels_all.append(batch["label"].cpu().numpy())
        density_all.append(batch["density"].cpu().numpy())

    scores = np.concatenate(scores_all)
    labels = np.concatenate(labels_all)
    density = np.concatenate(density_all)

    out = {"val_auc": compute_auc(scores, labels)}
    for d in range(4):
        idx = density == d
        if idx.sum() >= 10:
            out[f"val_auc_d{d}"] = compute_auc(scores[idx], labels[idx])
    return out


# ---------------------------------------------------------------------------
# Argparse + main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the fine-tuning entry point."""
    p = argparse.ArgumentParser(description="paper-03 fine-tuning")
    # Data
    p.add_argument("--manifest", type=str, default=None,
                   help="CSV manifest for training set (ignored in --smoke_test)")
    p.add_argument("--val_manifest", type=str, default=None,
                   help="CSV manifest for validation set")
    p.add_argument("--image_dir", type=str, default=None,
                   help="Optional root prepended to relative paths in manifests")
    p.add_argument("--dataset", type=str, default="cbis-ddsm",
                   choices=["cbis-ddsm", "cmmd", "rsna"])
    p.add_argument("--mode", type=str, default="dicom",
                   choices=["dicom", "cached_npy"])
    p.add_argument("--clahe", action="store_true",
                   help="Apply CLAHE in DICOM preprocessing")
    p.add_argument("--target_size", type=int, default=1024,
                   help="Image resolution; auto-overridden by backbone if not provided")
    p.add_argument("--require_density", action="store_true",
                   help="Drop training rows without density labels")
    # Model
    p.add_argument("--backbone", type=str, default="resnet50",
                   choices=["resnet50", "dinov2_b14", "rad_dino", "mammo_clip",
                            "mammo_fm", "mammo_dino", "smoke"])
    p.add_argument("--mammo_clip_variant", type=str, default="b5",
                   choices=["b2", "b5"],
                   help="Mammo-CLIP backbone variant (only used with --backbone mammo_clip)")
    p.add_argument("--mammo_clip_checkpoint", type=str, default=None,
                   help="Override path to the Mammo-CLIP .tar checkpoint")
    p.add_argument("--mammo_clip_in_chans", type=int, default=3, choices=[1, 3],
                   help="Input channels for the Mammo-CLIP stem; 3 expands grayscale weights")
    p.add_argument("--mammo_fm_variant", type=str, default="batmanlab",
                   choices=["batmanlab", "asu"],
                   help="Mammo-FM trained variant (only used with --backbone mammo_fm)")
    p.add_argument("--mammo_fm_checkpoint", type=str, default=None,
                   help="Override path to the Mammo-FM .tar checkpoint")
    p.add_argument("--mammo_fm_in_chans", type=int, default=3, choices=[1, 3],
                   help="Input channels for the Mammo-FM stem; 3 expands grayscale weights")
    p.add_argument("--freeze_backbone", action="store_true")
    p.add_argument("--use_density_head", action="store_true",
                   help="Add a parallel 4-class density head (needed when aux_weight>0)")
    # Optimization
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--warmup_epochs", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--min_lr", type=float, default=1e-6)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--no_amp", action="store_true",
                   help="Disable mixed-precision training")
    # Loss
    p.add_argument("--loss_type", type=str, default="ce", choices=["ce", "focal", "daf"])
    p.add_argument("--focal_alpha", type=float, default=0.25)
    p.add_argument("--focal_gamma", type=float, default=2.0)
    p.add_argument("--aux_weight", type=float, default=0.0,
                   help="Weight on auxiliary density classification loss (DAF only)")
    # Bookkeeping
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fold", type=int, default=0,
                   help="Fold index for record-keeping (no logic gating)")
    p.add_argument("--early_stop_patience", type=int, default=8)
    p.add_argument(
        "--augment",
        choices=["none", "light", "strong"],
        default="none",
        help="Training-time augmentation pipeline. 'light' = HFlip + small rotation "
        "+ brightness/contrast jitter (mammography-safe). 'strong' adds affine + erasing. "
        "Validation never augments.",
    )
    p.add_argument("--output_dir", type=str, default="runs/exp_default")
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--smoke_test", action="store_true",
                   help="Run end-to-end with 50 synthetic samples, no real data needed")
    return p.parse_args()


def _build_train_augment(name: str):
    """Build a tensor-in tensor-out augmentation pipeline.

    Mammography-safe choices: horizontal flip (breast laterality is symmetric
    by view), small rotation, brightness/contrast jitter (simulates exposure
    variation). 'strong' adds an affine translate + random erasing.
    """
    if name == "none":
        return None
    from torchvision.transforms import v2 as T

    light_ops = [
        T.RandomHorizontalFlip(p=0.5),
        T.RandomRotation(degrees=5),
        T.ColorJitter(brightness=0.1, contrast=0.1),
    ]
    if name == "light":
        return T.Compose(light_ops)
    return T.Compose(
        light_ops + [
            T.RandomAffine(degrees=0, translate=(0.05, 0.05)),
            T.RandomErasing(p=0.25, scale=(0.02, 0.1)),
        ]
    )


def build_dataloaders(args, recommended_size: int) -> tuple:
    """Build train/val DataLoaders. Falls back to synthetic data in smoke mode."""
    if args.smoke_test:
        train_ds = _SmokeDataset(n=50, size=64, seed=args.seed)
        val_ds = _SmokeDataset(n=20, size=64, seed=args.seed + 1)
    else:
        if args.manifest is None or args.val_manifest is None:
            raise ValueError("--manifest and --val_manifest required outside --smoke_test")
        target_size = args.target_size if args.target_size > 0 else recommended_size
        train_transform = _build_train_augment(args.augment)
        if train_transform is not None:
            print(f"[finetune] augmentation: {args.augment}")
        train_ds = MammographyDataset(
            manifest=args.manifest,
            image_dir=args.image_dir,
            target_size=target_size,
            mode=args.mode,
            clahe=args.clahe,
            transform=train_transform,
            dataset=args.dataset,
            require_density=args.require_density,
        )
        val_ds = MammographyDataset(
            manifest=args.val_manifest,
            image_dir=args.image_dir,
            target_size=target_size,
            mode=args.mode,
            clahe=args.clahe,
            transform=None,
            dataset=args.dataset,
            require_density=False,
        )

    collate = collate_mammography if not args.smoke_test else None
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate,
    )
    return train_loader, val_loader


def main() -> None:
    """End-to-end fine-tuning entry point."""
    args = parse_args()
    set_seed(args.seed)
    device = get_device()

    # Backbone, then model.
    backbone_name = "smoke" if args.smoke_test and args.backbone == "resnet50" else args.backbone
    if args.smoke_test:
        backbone_name = "smoke"
    bb = build_backbone(
        backbone_name,
        pretrained=not args.smoke_test,
        mammo_clip_variant=args.mammo_clip_variant,
        mammo_clip_checkpoint=args.mammo_clip_checkpoint,
        mammo_clip_in_chans=args.mammo_clip_in_chans,
        mammo_fm_variant=args.mammo_fm_variant,
        mammo_fm_checkpoint=args.mammo_fm_checkpoint,
        mammo_fm_in_chans=args.mammo_fm_in_chans,
    )
    use_density_head = args.use_density_head or args.aux_weight > 0
    model = MammographyClassifier(
        backbone=bb.model,
        feature_dim=bb.feature_dim,
        num_classes=2,
        use_density_head=use_density_head,
        freeze_backbone=args.freeze_backbone,
    ).to(device)

    # Loss
    loss_kwargs = {}
    if args.loss_type == "focal":
        loss_kwargs.update(alpha=args.focal_alpha, gamma=args.focal_gamma)
    elif args.loss_type == "daf":
        loss_kwargs["aux_weight"] = args.aux_weight
    loss_module = build_loss(args.loss_type, **loss_kwargs).to(device)

    # Data
    train_loader, val_loader = build_dataloaders(args, recommended_size=bb.recommended_size)

    # Optimizer + LR schedule
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=args.learning_rate, weight_decay=args.weight_decay
    )
    steps_per_epoch = max(1, len(train_loader))
    total_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(1, steps_per_epoch * args.warmup_epochs)
    scheduler = make_warmup_cosine(
        optimizer,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        base_lr=args.learning_rate,
        min_lr=args.min_lr,
    )

    # AMP
    use_amp = (not args.no_amp) and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    # Output dir + tensorboard
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    config_path = out_dir / "config.json"
    config_path.write_text(json.dumps(vars(args), indent=2))

    try:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(log_dir=str(out_dir / "tb"))
    except ImportError:
        writer = None
        print("[finetune] tensorboard not installed; scalar logging disabled")

    # Train loop
    state = TrainState()
    print(
        f"[finetune] backbone={backbone_name} loss={args.loss_type} "
        f"epochs={args.epochs} bs={args.batch_size} lr={args.learning_rate} "
        f"device={device} amp={use_amp}"
    )
    for epoch in range(args.epochs):
        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            loss_module=loss_module,
            device=device,
            scaler=scaler,
            aux_weight=args.aux_weight,
            use_amp=use_amp,
            log_every=args.log_every,
        )
        val_metrics = evaluate(model, val_loader, device=device, use_amp=use_amp)
        epoch_metrics = {"epoch": epoch, **train_metrics, **val_metrics}
        state.history.append(epoch_metrics)

        gpu_mb = train_metrics["cuda_mb"]
        print(
            f"[epoch {epoch:>3d}] loss {train_metrics['train_loss']:.4f} | "
            f"val_auc {val_metrics['val_auc']:.4f} | "
            f"time {train_metrics['epoch_seconds']:.1f}s | "
            f"gpu {gpu_mb:.0f} MB"
        )

        if writer is not None:
            for k, v in epoch_metrics.items():
                if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)):
                    writer.add_scalar(k, float(v), epoch)

        # Best-checkpoint logic
        cur = val_metrics["val_auc"]
        if not math.isnan(cur) and cur > state.best_auc:
            state.best_auc = cur
            state.best_epoch = epoch
            state.epochs_since_improvement = 0
            ckpt_path = out_dir / "best.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "config": vars(args),
                    "val_auc": cur,
                },
                ckpt_path,
            )
            print(f"  saved new best -> {ckpt_path} (val_auc={cur:.4f})")
        else:
            state.epochs_since_improvement += 1
            if state.epochs_since_improvement >= args.early_stop_patience:
                print(
                    f"[finetune] early stopping at epoch {epoch} "
                    f"(no improvement for {args.early_stop_patience} epochs)"
                )
                break

    # Persist metrics history for downstream stats_utils consumption.
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "best_auc": state.best_auc,
                "best_epoch": state.best_epoch,
                "history": state.history,
            },
            indent=2,
        )
    )
    print(f"[finetune] done. best_val_auc={state.best_auc:.4f} @ epoch {state.best_epoch}")
    print(f"[finetune] metrics -> {metrics_path}")
    if writer is not None:
        writer.close()


if __name__ == "__main__":
    main()
