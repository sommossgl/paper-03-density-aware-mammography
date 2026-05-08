"""Linear probing across foundation models on cached numpy data.

Frozen-backbone evaluation: measures the quality of pretrained
representations without fine-tuning bias. Standard practice in foundation
model papers (e.g., Caron et al. 2021, Radford et al. 2021).

Pipeline:
  1. For each backbone, extract pooled features on train + val sets.
  2. Fit sklearn LogisticRegression on train features.
  3. Predict on val, compute AUC with DeLong CI.
  4. Save features (npz) + classifier (joblib) + metrics (json).
  5. Emit a comparison markdown.

Runtime estimate on M5 Pro MPS:
  - ResNet-50: ~3 min (val 1k cases at 1024x1024)
  - DINOv2-Base / RAD-DINO: ~5 min each (518x518)
  - Mammo-CLIP B5 / Mammo-FM: ~7 min each (518x518, EfficientNet-B5)
  - Total: ~30 min for 5 backbones on CMMD val (~1k cases)

Usage:
    python linear_probe.py \
        --train_csv data/processed/cmmd_baseline_train.csv \
        --val_csv data/processed/cmmd_baseline_val.csv \
        --image_dir / \
        --dataset cmmd \
        --mode cached_npy \
        --backbones resnet50 dinov2_b14 rad_dino mammo_clip mammo_fm \
        --output_dir runs/linear_probe_cmmd
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from datasets import MammographyDataset, collate_mammography  # noqa: E402
from finetune import build_backbone, get_device  # noqa: E402
from stats_utils import delong_ci  # noqa: E402


@torch.no_grad()
def extract_features(
    backbone: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
    """Run frozen backbone over a loader and return features + labels.

    Returns:
        features: (N, feature_dim) float32
        labels: (N,) int64
        densities: (N,) int64 (-1 if missing)
        patient_ids: list[str]
    """
    backbone.eval()
    feats = []
    labels = []
    densities = []
    pids = []
    n_seen = 0
    t0 = time.time()
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        out = backbone(images)
        if isinstance(out, tuple):
            out = out[0]
        feats.append(out.cpu().numpy().astype(np.float32))
        labels.extend(batch["label"].cpu().numpy().tolist())
        densities.extend(batch["density"].cpu().numpy().tolist())
        pids.extend(batch.get("patient_id", ["?"] * out.shape[0]))
        n_seen += out.shape[0]
        if n_seen % 200 < out.shape[0]:
            print(f"    [features] {n_seen} done in {time.time()-t0:.1f}s", flush=True)
    return (
        np.concatenate(feats, axis=0),
        np.array(labels, dtype=np.int64),
        np.array(densities, dtype=np.int64),
        pids,
    )


def fit_linear_probe(
    train_X: np.ndarray,
    train_y: np.ndarray,
    val_X: np.ndarray,
    val_y: np.ndarray,
    *,
    Cs=(0.01, 0.1, 1.0, 10.0),
    seed: int = 42,
) -> dict:
    """Fit logistic regression with class_weight=balanced; pick best C on val.

    Returns dict with classifier, val_auc, val_auc_ci, best_C.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    train_Xs = scaler.fit_transform(train_X)
    val_Xs = scaler.transform(val_X)

    best = {"val_auc": -np.inf, "best_C": None, "clf": None, "auc_ci_low": None, "auc_ci_high": None}
    for C in Cs:
        clf = LogisticRegression(
            C=C,
            class_weight="balanced",
            max_iter=2000,
            solver="liblinear",
            random_state=seed,
        )
        clf.fit(train_Xs, train_y)
        val_score = clf.predict_proba(val_Xs)[:, 1]
        try:
            ci = delong_ci(val_y, val_score)
            if ci.estimate > best["val_auc"]:
                best.update(
                    val_auc=ci.estimate,
                    best_C=C,
                    clf=clf,
                    scaler=scaler,
                    val_score=val_score,
                    auc_ci_low=ci.ci_low,
                    auc_ci_high=ci.ci_high,
                )
        except Exception as e:
            print(f"    [linear] C={C} failed: {e}", flush=True)
    return best


def run_one_backbone(
    backbone_name: str,
    train_csv: Path,
    val_csv: Path,
    image_dir: Path,
    dataset: str,
    mode: str,
    target_size: int,
    output_dir: Path,
    batch_size: int,
    device: torch.device,
) -> dict:
    """End-to-end linear probe for one backbone."""
    print(f"\n{'='*60}", flush=True)
    print(f"[linear_probe] backbone = {backbone_name}", flush=True)
    print(f"{'='*60}", flush=True)
    out_dir = output_dir / f"linear_probe_{backbone_name}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build backbone
    bo = build_backbone(backbone_name)
    backbone = bo.model.to(device).eval()
    feat_dim = bo.feature_dim

    # Build loaders
    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    train_ds = MammographyDataset(
        df=train_df, image_dir=image_dir,
        dataset=dataset, mode=mode, target_size=target_size,
    )
    val_ds = MammographyDataset(
        df=val_df, image_dir=image_dir,
        dataset=dataset, mode=mode, target_size=target_size,
    )
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=False,
        num_workers=0, collate_fn=collate_mammography, pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=0, collate_fn=collate_mammography, pin_memory=False,
    )

    # Extract features
    print(f"  [feat] train extraction (n={len(train_ds)}) ...", flush=True)
    t0 = time.time()
    train_X, train_y, train_d, _ = extract_features(backbone, train_loader, device)
    print(f"  [feat] train done {train_X.shape} in {time.time()-t0:.1f}s", flush=True)

    print(f"  [feat] val extraction (n={len(val_ds)}) ...", flush=True)
    t0 = time.time()
    val_X, val_y, val_d, val_pids = extract_features(backbone, val_loader, device)
    print(f"  [feat] val done {val_X.shape} in {time.time()-t0:.1f}s", flush=True)

    # Save features
    feat_path = out_dir / "features.npz"
    np.savez_compressed(
        feat_path,
        train_X=train_X, train_y=train_y, train_d=train_d,
        val_X=val_X, val_y=val_y, val_d=val_d,
    )
    print(f"  [save] features -> {feat_path} ({feat_path.stat().st_size/1e6:.1f} MB)", flush=True)

    # Fit linear probe
    print(f"  [linear] fitting LogisticRegression ...", flush=True)
    t0 = time.time()
    best = fit_linear_probe(train_X, train_y, val_X, val_y)
    print(f"  [linear] best_C={best['best_C']} val_auc={best['val_auc']:.4f} "
          f"[{best['auc_ci_low']:.4f}, {best['auc_ci_high']:.4f}] "
          f"in {time.time()-t0:.1f}s", flush=True)

    metrics = {
        "backbone": backbone_name,
        "feature_dim": feat_dim,
        "n_train": int(train_X.shape[0]),
        "n_val": int(val_X.shape[0]),
        "n_train_pos": int(train_y.sum()),
        "n_val_pos": int(val_y.sum()),
        "best_C": float(best["best_C"]) if best["best_C"] else None,
        "val_auc": float(best["val_auc"]),
        "val_auc_ci_low": float(best["auc_ci_low"]),
        "val_auc_ci_high": float(best["auc_ci_high"]),
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--val_csv", required=True)
    parser.add_argument("--image_dir", default="/")
    parser.add_argument("--dataset", default="cmmd")
    parser.add_argument("--mode", default="cached_npy")
    parser.add_argument("--target_size", type=int, default=518)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument(
        "--backbones",
        nargs="+",
        default=["resnet50", "dinov2_b14", "rad_dino", "mammo_clip", "mammo_fm"],
    )
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    device = get_device()
    print(f"[linear_probe] device = {device}")
    print(f"[linear_probe] backbones = {args.backbones}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for backbone in args.backbones:
        try:
            m = run_one_backbone(
                backbone_name=backbone,
                train_csv=Path(args.train_csv),
                val_csv=Path(args.val_csv),
                image_dir=Path(args.image_dir),
                dataset=args.dataset,
                mode=args.mode,
                target_size=args.target_size,
                output_dir=out_dir,
                batch_size=args.batch_size,
                device=device,
            )
            summary.append(m)
        except Exception as e:
            import traceback
            print(f"[linear_probe] backbone={backbone} FAILED: {e}", flush=True)
            traceback.print_exc()
            summary.append({"backbone": backbone, "error": str(e)})

    # Comparison markdown
    md_lines = ["# Linear Probe Comparison\n",
                f"Dataset: {args.dataset} | mode: {args.mode}\n",
                f"Train: {args.train_csv} | Val: {args.val_csv}\n",
                "## Results\n",
                "| Backbone | Feature dim | Train n | Val n | Val AUC [95% CI] | Best C |",
                "|---|---|---|---|---|---|"]
    for m in summary:
        if "error" in m:
            md_lines.append(f"| {m['backbone']} | ERROR | | | {m['error'][:60]} | |")
        else:
            md_lines.append(
                f"| {m['backbone']} | {m['feature_dim']} | {m['n_train']} | {m['n_val']} | "
                f"{m['val_auc']:.4f} [{m['val_auc_ci_low']:.4f}, {m['val_auc_ci_high']:.4f}] | "
                f"{m['best_C']} |"
            )
    md = "\n".join(md_lines) + "\n"
    md_path = out_dir / "comparison.md"
    md_path.write_text(md)
    print(f"\n[linear_probe] wrote {md_path}", flush=True)
    print(md)


if __name__ == "__main__":
    main()
