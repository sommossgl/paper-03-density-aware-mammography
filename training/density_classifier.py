"""
density_classifier.py — Auxiliary BI-RADS density classifier (paper-03 §3.5).

🔬 Pod (Research Lead, BU3) — replaces dropped radiologist relabel plan.

Pipeline:
    train     — CBIS-DDSM, patient-disjoint, weighted CE + class-balanced sampler
    validate  — RSNA stratified subset, cross-population κ gate (≥ 0.80)
    apply     — CMMD / MIAS / DMID inference, sanity-check predicted density
                distribution against published cohort priors

Spec source: drafts/methods_3.5_density_classifier_v1.md (v1, 2026-04-29).

Design choices:
  - ResNet-50 ImageNet pretrain (parity with main H1 baseline backbone).
  - 518 × 518 input, fp16 (matches §3.3 main pipeline so the auxiliary
    classifier sees the same pixels the cancer classifier does).
  - Quadratic-weighted Cohen's κ as the headline ordinal metric;
    self-validation gate ≥ 0.80 on CBIS held-out, cross-population
    gate ≥ 0.80 on RSNA. Failing the second triggers §5.4 demotion.
  - Mixed precision via torch.amp (autocast + GradScaler). bf16 on cuda
    when available (Blackwell sm_120 supports it), fp16 otherwise.
  - WeightedRandomSampler stratifies batches across the four density bins.
    Pilot (see §3.5.3) shows sampler alone leaves D1/D4 under-fit and
    weighted CE alone overfits the minority bins on training; both together
    land cleanly.

Usage:
    # Train on CBIS-DDSM fold 0
    python density_classifier.py train \\
        --manifest data/processed/cbis_unified.parquet \\
        --splits data/processed/cbis_splits.json --fold 0 \\
        --epochs 30 --batch_size 32 --output_dir runs/density_clf_fold0

    # Smoke test (synthetic, no real data, ~10s on CPU)
    python density_classifier.py train --smoke_test \\
        --output_dir runs/density_clf_smoke

    # Cross-population validation on RSNA
    python density_classifier.py validate \\
        --checkpoint runs/density_clf_fold0/best.pt \\
        --rsna_manifest data/processed/rsna_stratified_15k.csv \\
        --output_dir runs/density_clf_rsna_val

    # Apply to CMMD (then MIAS / DMID with --target_dataset)
    python density_classifier.py apply \\
        --checkpoint runs/density_clf_fold0/best.pt \\
        --target_dataset cmmd \\
        --target_manifest data/processed/cmmd_manifest.csv \\
        --output data/processed/cmmd_density_pred.csv
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models

# Local package: keep the same sys.path trick used by finetune.py so the
# script runs from any CWD inside paper-03/training/.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from datasets import MammographyDataset, collate_mammography  # noqa: E402


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

NUM_CLASSES = 4
DEFAULT_TARGET_SIZE = 518

# Published cohort priors for the §3.5.5 sanity check. Ranges are the
# pre-registered tolerance from the methods draft (predicted D3+D4 share
# must land within these bands or the population-shift risk is flagged).
SANITY_PRIORS = {
    "cmmd": {"label": "Chinese (Boyd / Larsen / Asian-cohort lit)", "d3d4_lo": 0.40, "d3d4_hi": 0.55},
    "mias": {"label": "UK screening cohort",                          "d3d4_lo": 0.30, "d3d4_hi": 0.45},
    "dmid": {"label": "Indian cohort",                                 "d3d4_lo": 0.35, "d3d4_hi": 0.55},
}


# ---------------------------------------------------------------------------
# Reproducibility + device
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    """Seed Python, numpy, and torch RNGs for deterministic runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Return cuda > mps > cpu in priority order (matches finetune.py)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    return torch.device("cpu")


def amp_dtype(device: torch.device) -> torch.dtype:
    """bf16 on cuda Blackwell+ (sm_120 supports it natively), else fp16.

    MPS uses fp16. CPU disables AMP via the use_amp flag elsewhere.
    """
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


# ---------------------------------------------------------------------------
# Model + class weights
# ---------------------------------------------------------------------------

def build_model(pretrained: bool = True) -> nn.Module:
    """ResNet-50 ImageNet → 4-class linear head replacing fc."""
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    net = models.resnet50(weights=weights)
    net.fc = nn.Linear(net.fc.in_features, NUM_CLASSES)
    return net


def compute_class_weights(labels: np.ndarray) -> torch.Tensor:
    """Inverse-frequency class weights, normalized so the mean weight is 1.

    Args:
        labels: 1-D int array of training labels in {0, 1, 2, 3}.

    Returns:
        FloatTensor of shape (4,).
    """
    counts = np.bincount(labels, minlength=NUM_CLASSES).astype(np.float64)
    inv = 1.0 / (counts + 1e-6)
    inv = inv / inv.mean()  # mean weight = 1.0
    return torch.tensor(inv, dtype=torch.float32)


def compute_sampler_weights(labels: np.ndarray) -> np.ndarray:
    """Per-sample weights for WeightedRandomSampler (uniform over 4 bins)."""
    counts = np.bincount(labels, minlength=NUM_CLASSES).astype(np.float64)
    per_class = 1.0 / (counts + 1e-6)
    return per_class[labels]


# ---------------------------------------------------------------------------
# Cohen's quadratic-weighted κ (local helper; stats_utils does not export it)
# ---------------------------------------------------------------------------

def cohen_quadratic_kappa(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = NUM_CLASSES) -> float:
    """Quadratic-weighted Cohen's κ for ordinal labels (Cohen 1968).

    Penalizes off-by-one confusions less than off-by-three; the right behaviour
    for an ordinal density scale (D1..D4). Implemented locally because
    stats_utils.py focuses on AUC / Brier / ECE / DeLong / BCa and does not
    export a kappa function.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if len(y_true) == 0:
        return float("nan")

    # Confusion matrix (rows = true, cols = pred).
    O = np.zeros((n_classes, n_classes), dtype=np.float64)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < n_classes and 0 <= p < n_classes:
            O[t, p] += 1.0

    # Quadratic weight matrix.
    W = np.zeros((n_classes, n_classes), dtype=np.float64)
    for i in range(n_classes):
        for j in range(n_classes):
            W[i, j] = ((i - j) ** 2) / ((n_classes - 1) ** 2)

    # Expected matrix under independence.
    hist_true = O.sum(axis=1)
    hist_pred = O.sum(axis=0)
    n = O.sum()
    if n == 0:
        return float("nan")
    E = np.outer(hist_true, hist_pred) / n

    num = (W * O).sum()
    den = (W * E).sum()
    if den < 1e-12:
        return 1.0
    return float(1.0 - num / den)


def confusion_matrix_4x4(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """4 × 4 confusion matrix; rows = true, cols = pred."""
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for t, p in zip(y_true.astype(int), y_pred.astype(int)):
        if 0 <= t < NUM_CLASSES and 0 <= p < NUM_CLASSES:
            cm[t, p] += 1
    return cm


def per_class_precision_recall(cm: np.ndarray) -> dict:
    """Per-class precision and recall from a confusion matrix."""
    out = {"precision": [], "recall": []}
    for c in range(NUM_CLASSES):
        tp = float(cm[c, c])
        col_sum = float(cm[:, c].sum())
        row_sum = float(cm[c, :].sum())
        prec = tp / col_sum if col_sum > 0 else 0.0
        rec = tp / row_sum if row_sum > 0 else 0.0
        out["precision"].append(prec)
        out["recall"].append(rec)
    return out


# ---------------------------------------------------------------------------
# Synthetic smoke dataset
# ---------------------------------------------------------------------------

class _SmokeDensityDataset(Dataset):
    """Tiny synthetic dataset for end-to-end smoke tests (no DICOMs needed)."""

    def __init__(self, n: int = 64, size: int = 64, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.images = rng.random((n, 3, size, size)).astype(np.float32)
        # Roughly balanced across 4 bins for a clean smoke run.
        self.labels = (np.arange(n) % NUM_CLASSES).astype(np.int64)
        rng.shuffle(self.labels)
        self.pids = [f"smoke_{i:03d}" for i in range(n)]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {
            "image": torch.from_numpy(self.images[idx]),
            "label": torch.tensor(int(self.labels[idx]), dtype=torch.long),
            "density": torch.tensor(int(self.labels[idx]), dtype=torch.long),
            "patient_id": self.pids[idx],
            "dataset": "smoke",
        }


def _smoke_collate(batch: list) -> dict:
    """Collate function matching collate_mammography on the smoke dataset."""
    return {
        "image": torch.stack([b["image"] for b in batch], dim=0),
        "label": torch.stack([b["label"] for b in batch], dim=0),
        "density": torch.stack([b["density"] for b in batch], dim=0),
        "patient_id": [b["patient_id"] for b in batch],
        "dataset": [b["dataset"] for b in batch],
    }


# ---------------------------------------------------------------------------
# Manifest loading + split helpers
# ---------------------------------------------------------------------------

def _read_manifest(path: str | Path) -> pd.DataFrame:
    """Read a CSV or Parquet manifest into a DataFrame."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"manifest not found: {p}")
    if p.suffix.lower() == ".parquet":
        return pd.read_parquet(p)
    return pd.read_csv(p)


def _build_cbis_train_val(
    manifest_path: str,
    splits_path: str,
    fold: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load a CBIS unified manifest and split into train/val by fold.

    The splits JSON is expected to map ``fold_<N>`` → {train_patients,
    val_patients}, which is the convention emitted by
    preprocessing.build_cbis_ddsm_splits.
    """
    df = _read_manifest(manifest_path)

    # Coerce density to 0..3.
    if "density" not in df.columns:
        if "breast_density" in df.columns:
            df["density"] = df["breast_density"]
        else:
            raise KeyError("manifest needs a density / breast_density column")
    df["density"] = pd.to_numeric(df["density"], errors="coerce")
    # Accept either 1..4 (BI-RADS) or 0..3 (already zero-indexed).
    if df["density"].max() >= 4:
        df["density"] = df["density"] - 1
    df = df[df["density"].between(0, NUM_CLASSES - 1)].copy()
    df["density"] = df["density"].astype(int)

    if "patient_id" not in df.columns:
        raise KeyError("manifest needs a patient_id column")

    splits = json.loads(Path(splits_path).read_text())
    key = f"fold_{fold}"
    if key not in splits:
        raise KeyError(f"split file has no entry {key!r}; got {list(splits.keys())}")
    train_pids = set(map(str, splits[key].get("train_patients", [])))
    val_pids = set(map(str, splits[key].get("val_patients", [])))
    df["patient_id"] = df["patient_id"].astype(str)
    train_df = df[df["patient_id"].isin(train_pids)].reset_index(drop=True)
    val_df = df[df["patient_id"].isin(val_pids)].reset_index(drop=True)
    if len(train_df) == 0 or len(val_df) == 0:
        raise RuntimeError(
            f"empty split for fold {fold}: train={len(train_df)}, val={len(val_df)}"
        )
    return train_df, val_df


# ---------------------------------------------------------------------------
# Forward / eval
# ---------------------------------------------------------------------------

@torch.no_grad()
def _forward_density(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dt: torch.dtype,
    return_features: bool = False,
) -> dict:
    """Run a forward pass over a DataLoader, returning preds + probs + labels."""
    model.eval()
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_pids: list[str] = []
    n_skipped = 0
    for batch in loader:
        try:
            images = batch["image"].to(device, non_blocking=True)
            labels = batch["density"].to(device, non_blocking=True)
        except Exception as e:  # pragma: no cover
            print(f"[density_clf] WARN: batch transfer failed ({e}); skipping")
            n_skipped += 1
            continue

        with torch.amp.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dt):
            logits = model(images)
        all_logits.append(logits.detach().float().cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())
        all_pids.extend(batch.get("patient_id", []) or [])

    if not all_logits:
        return {"logits": np.zeros((0, NUM_CLASSES)), "labels": np.zeros(0, dtype=int),
                "patient_ids": [], "n_skipped": n_skipped}
    return {
        "logits": np.concatenate(all_logits, axis=0),
        "labels": np.concatenate(all_labels, axis=0),
        "patient_ids": all_pids,
        "n_skipped": n_skipped,
    }


def _metrics_block(labels: np.ndarray, preds: np.ndarray) -> dict:
    """Standard metric block: κ, accuracy, confusion matrix, per-class P/R."""
    if len(labels) == 0:
        return {"kappa_quadratic": float("nan"), "accuracy": float("nan"),
                "confusion_matrix": [[0] * NUM_CLASSES for _ in range(NUM_CLASSES)],
                "precision": [0.0] * NUM_CLASSES, "recall": [0.0] * NUM_CLASSES}
    cm = confusion_matrix_4x4(labels, preds)
    pr = per_class_precision_recall(cm)
    return {
        "kappa_quadratic": cohen_quadratic_kappa(labels, preds),
        "accuracy": float((labels == preds).mean()),
        "confusion_matrix": cm.tolist(),
        "precision": pr["precision"],
        "recall": pr["recall"],
    }


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------

def _build_dataset_from_df(
    df: pd.DataFrame,
    target_size: int,
    dataset_tag: str,
    image_dir: Optional[str] = None,
) -> MammographyDataset:
    """Wrap a DataFrame in MammographyDataset with density as the supervision."""
    # MammographyDataset normalizes per-cohort; we just guarantee the cols.
    if "dataset" not in df.columns:
        df = df.copy()
        df["dataset"] = dataset_tag
    if "label" not in df.columns:
        # Auxiliary classifier ignores cancer label; default to 0.
        df["label"] = 0
    return MammographyDataset(
        manifest=df,
        image_dir=image_dir,
        target_size=target_size,
        mode="dicom",
        clahe=False,
        dataset=dataset_tag,
        require_density=False,  # we already filtered to density in {0..3}
    )


def _make_loader(
    ds: Dataset,
    batch_size: int,
    sampler: Optional[WeightedRandomSampler],
    shuffle: bool,
    num_workers: int,
    is_smoke: bool,
) -> DataLoader:
    """Build a DataLoader that works for both real and smoke datasets."""
    return DataLoader(
        ds,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=shuffle and sampler is None,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=_smoke_collate if is_smoke else collate_mammography,
        drop_last=False,
    )


# ---------------------------------------------------------------------------
# Train command
# ---------------------------------------------------------------------------

def train_command(args: argparse.Namespace) -> None:
    """Train the auxiliary density classifier on CBIS-DDSM."""
    set_seed(args.seed)
    device = get_device()
    use_amp = device.type in ("cuda", "mps")
    amp_dt = amp_dtype(device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    # ---- data ----
    if args.smoke_test:
        print("[density_clf] SMOKE MODE: synthetic 64-sample dataset, 1 epoch, 4 batches")
        train_ds = _SmokeDensityDataset(n=64, size=64, seed=args.seed)
        val_ds = _SmokeDensityDataset(n=24, size=64, seed=args.seed + 1)
        train_labels = np.array([train_ds.labels[i] for i in range(len(train_ds))])
        is_smoke = True
        epochs = 1
    else:
        train_df, val_df = _build_cbis_train_val(args.manifest, args.splits, args.fold)
        print(f"[density_clf] CBIS fold {args.fold}: train={len(train_df)} val={len(val_df)}")
        train_ds = _build_dataset_from_df(train_df, args.target_size, "cbis-ddsm")
        val_ds = _build_dataset_from_df(val_df, args.target_size, "cbis-ddsm")
        train_labels = train_df["density"].to_numpy()
        is_smoke = False
        epochs = args.epochs

    # ---- class-balanced sampler + weighted CE (both per §3.5.3) ----
    sampler_w = compute_sampler_weights(train_labels)
    sampler = WeightedRandomSampler(
        weights=torch.from_numpy(sampler_w).double(),
        num_samples=len(sampler_w),
        replacement=True,
    )
    class_weights = compute_class_weights(train_labels).to(device)
    print(f"[density_clf] class weights = {class_weights.cpu().tolist()}")

    train_loader = _make_loader(train_ds, args.batch_size, sampler=sampler,
                                shuffle=False, num_workers=args.num_workers,
                                is_smoke=is_smoke)
    val_loader = _make_loader(val_ds, args.batch_size, sampler=None,
                              shuffle=False, num_workers=args.num_workers,
                              is_smoke=is_smoke)

    # ---- model + optimizer + schedule ----
    model = build_model(pretrained=not is_smoke).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs)
    )
    scaler = torch.amp.GradScaler(device.type, enabled=(use_amp and amp_dt == torch.float16))

    print(f"[density_clf] device={device} amp={use_amp} dtype={amp_dt} "
          f"epochs={epochs} bs={args.batch_size} lr={args.lr}")

    # ---- training loop ----
    best_kappa = -math.inf
    best_epoch = -1
    best_metrics: dict = {}
    history: list[dict] = []
    epochs_no_improve = 0

    for epoch in range(epochs):
        model.train()
        t0 = time.time()
        loss_sum = 0.0
        n_seen = 0
        for step, batch in enumerate(train_loader):
            if is_smoke and step >= 4:
                # Smoke test: only 4 batches per epoch.
                break
            try:
                images = batch["image"].to(device, non_blocking=True)
                labels = batch["density"].to(device, non_blocking=True)
            except Exception as e:  # pragma: no cover
                print(f"[density_clf] WARN: skipping batch (transfer failure: {e})")
                continue

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dt):
                logits = model(images)
                loss = criterion(logits, labels)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            bs = images.size(0)
            loss_sum += float(loss.item()) * bs
            n_seen += bs

            if step % max(1, args.log_every) == 0:
                with torch.no_grad():
                    preds = logits.detach().float().argmax(dim=1).cpu().numpy()
                    batch_kappa = cohen_quadratic_kappa(
                        labels.detach().cpu().numpy(), preds
                    )
                print(f"[density_clf] epoch {epoch} step {step:>4d} | "
                      f"loss {loss.item():.4f} | κ {batch_kappa:.4f}")

        scheduler.step()
        train_loss = loss_sum / max(1, n_seen)

        # ---- validate ----
        out = _forward_density(model, val_loader, device, use_amp, amp_dt)
        if len(out["labels"]) == 0:
            print(f"[density_clf] epoch {epoch}: validation produced no samples; skipping")
            continue
        val_preds = out["logits"].argmax(axis=1)
        metrics = _metrics_block(out["labels"], val_preds)
        elapsed = time.time() - t0

        print(
            f"[density_clf] epoch {epoch:>3d} | train_loss {train_loss:.4f} | "
            f"val κ {metrics['kappa_quadratic']:.4f} | "
            f"val acc {metrics['accuracy']:.4f} | "
            f"time {elapsed:.1f}s"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_kappa": metrics["kappa_quadratic"],
            "val_accuracy": metrics["accuracy"],
            "val_precision": metrics["precision"],
            "val_recall": metrics["recall"],
            "epoch_seconds": elapsed,
        })

        cur_kappa = metrics["kappa_quadratic"]
        if not math.isnan(cur_kappa) and cur_kappa > best_kappa:
            best_kappa = cur_kappa
            best_epoch = epoch
            best_metrics = metrics
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "config": vars(args),
                    "val_kappa": cur_kappa,
                    "class_weights": class_weights.cpu().tolist(),
                    "target_size": args.target_size,
                },
                out_dir / "best.pt",
            )
            print(f"[density_clf]   saved new best -> {out_dir / 'best.pt'} (κ={cur_kappa:.4f})")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.early_stop_patience:
                print(f"[density_clf] early stop at epoch {epoch} "
                      f"(patience {args.early_stop_patience} exhausted)")
                break

    # ---- persist metrics ----
    summary = {
        "best_val_kappa": best_kappa,
        "best_epoch": best_epoch,
        "best_metrics": best_metrics,
        "history": history,
        "self_validation_gate": "PASS" if best_kappa >= 0.80 else "FAIL",
        "smoke_test": is_smoke,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"[density_clf] done. best κ={best_kappa:.4f} at epoch {best_epoch} "
          f"({summary['self_validation_gate']} on κ ≥ 0.80 gate)")
    print(f"[density_clf] metrics -> {out_dir / 'metrics.json'}")


# ---------------------------------------------------------------------------
# Validate command (RSNA cross-population)
# ---------------------------------------------------------------------------

def _load_checkpoint(path: str, device: torch.device) -> tuple[nn.Module, dict]:
    """Load a saved checkpoint, return model and config dict."""
    ckpt = torch.load(path, map_location=device)
    model = build_model(pretrained=False)
    state = ckpt.get("model_state") or ckpt.get("state_dict")
    if state is None:
        raise KeyError(f"checkpoint at {path} has no model_state / state_dict")
    model.load_state_dict(state)
    model = model.to(device).eval()
    return model, ckpt.get("config", {})


def validate_command(args: argparse.Namespace) -> None:
    """RSNA cross-population validation with κ ≥ 0.80 gate."""
    device = get_device()
    use_amp = device.type in ("cuda", "mps")
    amp_dt = amp_dtype(device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = _read_manifest(args.rsna_manifest)
    if "density" not in df.columns:
        raise KeyError("RSNA manifest needs a 'density' column (A..D or 1..4)")
    # MammographyDataset normalizes A..D / 1..4 / 0..3 → 0..3 internally.
    val_ds = _build_dataset_from_df(df, args.target_size, "rsna")
    loader = _make_loader(val_ds, args.batch_size, sampler=None, shuffle=False,
                          num_workers=args.num_workers, is_smoke=False)

    model, _ = _load_checkpoint(args.checkpoint, device)

    out = _forward_density(model, loader, device, use_amp, amp_dt)
    if len(out["labels"]) == 0:
        raise RuntimeError("validate: forward pass produced no samples")
    preds = out["logits"].argmax(axis=1)
    labels = out["labels"]
    metrics = _metrics_block(labels, preds)

    # BCa bootstrap CI on κ (10K resamples per spec). We define a thin
    # statistic_fn so we can reuse stats_utils.bca_bootstrap; it expects a
    # signature (y_true, y_score) so we stuff preds into the score slot.
    try:
        from stats_utils import bca_bootstrap  # type: ignore

        def _kappa_stat(yt: np.ndarray, ys: np.ndarray) -> float:
            return cohen_quadratic_kappa(yt, ys)

        ci = bca_bootstrap(_kappa_stat, labels, preds, n_resamples=10000, alpha=0.05)
        kappa_ci = {"point": ci.point, "lo": ci.lo, "hi": ci.hi, "method": ci.method}
    except Exception as e:  # pragma: no cover
        print(f"[density_clf] BCa CI skipped ({e})")
        kappa_ci = {"point": metrics["kappa_quadratic"], "lo": None, "hi": None, "method": "skipped"}

    verdict = "PASS" if metrics["kappa_quadratic"] >= 0.80 else "FAIL"
    summary = {
        "n": int(len(labels)),
        "metrics": metrics,
        "kappa_ci_bca": kappa_ci,
        "rsna_gate": verdict,
        "demote_path_triggered": verdict == "FAIL",
        "checkpoint": args.checkpoint,
    }
    (out_dir / "val_metrics.json").write_text(json.dumps(summary, indent=2))

    print(f"[density_clf] RSNA cross-population: n={len(labels)} "
          f"κ={metrics['kappa_quadratic']:.4f} "
          f"acc={metrics['accuracy']:.4f} | gate={verdict}")
    if kappa_ci["lo"] is not None:
        print(f"[density_clf]   κ BCa 95% CI [{kappa_ci['lo']:.4f}, {kappa_ci['hi']:.4f}]")
    if verdict == "FAIL":
        print("[density_clf]   κ < 0.80 — §5.4 demotion path triggered "
              "(downgrade per-density CMMD/MIAS/DMID rows to secondary).")
    print(f"[density_clf] val metrics -> {out_dir / 'val_metrics.json'}")


# ---------------------------------------------------------------------------
# Apply command (CMMD / MIAS / DMID inference + sanity check)
# ---------------------------------------------------------------------------

def apply_command(args: argparse.Namespace) -> None:
    """Run inference on CMMD / MIAS / DMID and write per-case predictions."""
    device = get_device()
    use_amp = device.type in ("cuda", "mps")
    amp_dt = amp_dtype(device)

    df = _read_manifest(args.target_manifest)
    target_tag = "cmmd" if args.target_dataset == "cmmd" else "rsna"  # MammographyDataset only knows three cohorts; treat MIAS/DMID like CMMD path-wise.
    # For MIAS / DMID we keep the dataset-tag string distinct in the output CSV
    # but use 'cmmd' normalization in MammographyDataset (path + classification
    # column convention is generic enough). The label column is irrelevant
    # at apply time.
    if args.target_dataset != "cmmd":
        # Inject minimal columns so normalize_manifest('cmmd') succeeds.
        df = df.copy()
        if "classification" not in df.columns and "label" not in df.columns:
            df["label"] = 0

    apply_ds = _build_dataset_from_df(df, args.target_size, "cmmd")
    loader = _make_loader(apply_ds, args.batch_size, sampler=None, shuffle=False,
                          num_workers=args.num_workers, is_smoke=False)

    model, _ = _load_checkpoint(args.checkpoint, device)

    rows_out: list[dict] = []
    n_skipped = 0
    case_idx = 0
    df_reset = apply_ds.df.reset_index(drop=True)

    with torch.no_grad():
        for batch in loader:
            try:
                images = batch["image"].to(device, non_blocking=True)
            except Exception as e:
                print(f"[density_clf] WARN: skipping batch ({e})")
                n_skipped += images.size(0) if "images" in dir() else args.batch_size
                continue

            with torch.amp.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dt):
                logits = model(images)
            probs = F.softmax(logits.float(), dim=1).cpu().numpy()
            preds = probs.argmax(axis=1)

            pids = batch.get("patient_id", []) or []
            for i in range(images.size(0)):
                if case_idx >= len(df_reset):
                    break
                row = df_reset.iloc[case_idx]
                rows_out.append({
                    "case_id": pids[i] if i < len(pids) else str(row.get("patient_id", "")),
                    "image_path": str(row.get("path", "")),
                    "pred_density": int(preds[i]) + 1,  # 1..4 BI-RADS
                    "prob_d1": float(probs[i, 0]),
                    "prob_d2": float(probs[i, 1]),
                    "prob_d3": float(probs[i, 2]),
                    "prob_d4": float(probs[i, 3]),
                    "confidence": float(probs[i].max()),
                })
                case_idx += 1

    pred_df = pd.DataFrame.from_records(rows_out)
    if pred_df.empty:
        raise RuntimeError("apply: produced no predictions")

    # ---- distribution sanity check vs published priors ----
    prior = SANITY_PRIORS[args.target_dataset]
    d3d4_share = float(((pred_df["pred_density"] == 3) | (pred_df["pred_density"] == 4)).mean())
    sanity_pass = prior["d3d4_lo"] <= d3d4_share <= prior["d3d4_hi"]
    pred_df["sanity_check_pass"] = bool(sanity_pass)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(out_path, index=False)

    # Sidecar JSON with the population check + bin distribution.
    bin_counts = {f"d{c+1}": int((pred_df["pred_density"] == c + 1).sum())
                  for c in range(NUM_CLASSES)}
    sanity = {
        "target_dataset": args.target_dataset,
        "prior_label": prior["label"],
        "expected_d3d4_lo": prior["d3d4_lo"],
        "expected_d3d4_hi": prior["d3d4_hi"],
        "observed_d3d4_share": d3d4_share,
        "sanity_pass": sanity_pass,
        "bin_counts": bin_counts,
        "n_predictions": int(len(pred_df)),
        "n_skipped_batches": n_skipped,
        "checkpoint": args.checkpoint,
    }
    sidecar = out_path.with_suffix(".sanity.json")
    sidecar.write_text(json.dumps(sanity, indent=2))

    verdict = "PASS" if sanity_pass else "FLAG"
    print(f"[density_clf] {args.target_dataset.upper()}: n={len(pred_df)} "
          f"D3+D4={d3d4_share:.3f} (prior {prior['d3d4_lo']:.2f}–{prior['d3d4_hi']:.2f}) "
          f"-> {verdict}")
    print(f"[density_clf] predictions -> {out_path}")
    print(f"[density_clf] sanity      -> {sidecar}")
    if not sanity_pass:
        print(f"[density_clf]   distribution outside published {prior['label']} prior — "
              "flag in §3.5.5 limitations and re-check classifier transfer.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse CLI args for the train / validate / apply subcommands."""
    p = argparse.ArgumentParser(
        description="Auxiliary BI-RADS density classifier (paper-03 §3.5)"
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # ---- train ----
    pt = sub.add_parser("train", help="Train density classifier on CBIS-DDSM")
    pt.add_argument("--manifest", type=str, default="data/processed/cbis_unified.parquet")
    pt.add_argument("--splits", type=str, default="data/processed/cbis_splits.json")
    pt.add_argument("--fold", type=int, default=0)
    pt.add_argument("--epochs", type=int, default=30)
    pt.add_argument("--batch_size", type=int, default=32)
    pt.add_argument("--lr", type=float, default=1e-4)
    pt.add_argument("--target_size", type=int, default=DEFAULT_TARGET_SIZE)
    pt.add_argument("--num_workers", type=int, default=4)
    pt.add_argument("--early_stop_patience", type=int, default=8)
    pt.add_argument("--seed", type=int, default=42)
    pt.add_argument("--output_dir", type=str, default="runs/density_classifier")
    pt.add_argument("--log_every", type=int, default=20)
    pt.add_argument("--smoke_test", action="store_true",
                    help="Synthetic 64-sample run, 1 epoch, 4 batches")

    # ---- validate ----
    pv = sub.add_parser("validate", help="Cross-validate on RSNA (κ ≥ 0.80 gate)")
    pv.add_argument("--checkpoint", type=str, required=True)
    pv.add_argument("--rsna_manifest", type=str,
                    default="data/processed/rsna_stratified_15k.csv")
    pv.add_argument("--target_size", type=int, default=DEFAULT_TARGET_SIZE)
    pv.add_argument("--batch_size", type=int, default=32)
    pv.add_argument("--num_workers", type=int, default=4)
    pv.add_argument("--output_dir", type=str, default="runs/density_classifier_rsna_val")

    # ---- apply ----
    pa = sub.add_parser("apply", help="Apply classifier to CMMD / MIAS / DMID")
    pa.add_argument("--checkpoint", type=str, required=True)
    pa.add_argument("--target_dataset", choices=list(SANITY_PRIORS.keys()), required=True)
    pa.add_argument("--target_manifest", type=str, required=True)
    pa.add_argument("--target_size", type=int, default=DEFAULT_TARGET_SIZE)
    pa.add_argument("--batch_size", type=int, default=32)
    pa.add_argument("--num_workers", type=int, default=4)
    pa.add_argument("--output", type=str, required=True,
                    help="output CSV with predicted density per case")

    return p.parse_args()


def main() -> None:
    """Entry point dispatching to the requested subcommand."""
    args = parse_args()
    if args.cmd == "train":
        train_command(args)
    elif args.cmd == "validate":
        validate_command(args)
    elif args.cmd == "apply":
        apply_command(args)
    else:
        raise ValueError(f"unknown command {args.cmd!r}")


if __name__ == "__main__":
    main()
