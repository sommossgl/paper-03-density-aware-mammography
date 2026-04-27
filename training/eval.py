"""Evaluation script for paper-03 trained checkpoints.

Loads a checkpoint produced by `finetune.py`, runs inference on a manifest,
and computes the full metric stack:
    - AUC + DeLong 95% CI
    - PR-AUC
    - Sensitivity at 90% and 95% specificity (with bootstrap CI)
    - Brier score + 95% CI
    - Expected Calibration Error
    - Confusion matrix at default threshold
    - Per-density subgroup metrics if density column present

Output: metrics JSON + a markdown summary card.

Usage:
    python eval.py \
        --checkpoint runs/cmmd_baseline_resnet50/best.pt \
        --manifest data/processed/cmmd_baseline_val.csv \
        --image_dir / \
        --dataset cmmd \
        --mode cached_npy \
        --target_size 518 \
        --batch_size 16 \
        --output_dir runs/cmmd_baseline_resnet50/
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).parent))
from datasets import MammographyDataset, collate_mammography  # noqa: E402
from finetune import build_backbone, build_classifier, get_device, BACKBONE_CHOICES  # noqa: E402
from stats_utils import (  # noqa: E402
    bca_bootstrap,
    brier_score_ci,
    delong_ci,
    expected_calibration_error,
    sensitivity_at_specificity_ci,
)


def load_checkpoint(
    checkpoint_path: Path | str,
    device: torch.device,
) -> tuple[nn.Module, dict]:
    """Load a finetune.py checkpoint and rebuild the model.

    Returns the model in eval mode and the saved hyperparameter config.
    """
    checkpoint_path = Path(checkpoint_path)
    blob = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    config = blob.get("config", {})
    state_dict = blob["model_state_dict"]

    backbone_name = config.get("backbone", "resnet50")
    use_density_head = config.get("use_density_head", False)

    backbone_out = build_backbone(
        backbone_name,
        mammo_clip_variant=config.get("mammo_clip_variant", "b5"),
        mammo_clip_checkpoint=config.get("mammo_clip_checkpoint"),
        mammo_clip_in_chans=config.get("mammo_clip_in_chans", 3),
        mammo_fm_variant=config.get("mammo_fm_variant", "batmanlab"),
        mammo_fm_checkpoint=config.get("mammo_fm_checkpoint"),
        mammo_fm_in_chans=config.get("mammo_fm_in_chans", 3),
    )
    classifier = build_classifier(
        feature_dim=backbone_out.feature_dim,
        n_classes=2,
        use_density_head=use_density_head,
    )

    class FullModel(nn.Module):
        def __init__(self, backbone, classifier):
            super().__init__()
            self.backbone = backbone
            self.classifier = classifier

        def forward(self, x, return_density=False):
            feat = self.backbone(x)
            return self.classifier(feat, return_density=return_density)

    model = FullModel(backbone_out.model, classifier)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, config


@torch.no_grad()
def run_inference(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run inference and return (y_true, y_score_pos, density_bins, patient_ids).

    `y_score_pos` is the predicted probability of the positive (malignant)
    class, taken from softmax of the 2-class output.
    """
    y_true = []
    y_score = []
    densities = []
    patient_ids = []
    model.eval()
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        out = model(images, return_density=False)
        if isinstance(out, tuple):
            out = out[0]
        prob = F.softmax(out, dim=-1)[:, 1].cpu().numpy()
        y_score.extend(prob.tolist())
        y_true.extend(batch["label"].cpu().numpy().tolist())
        densities.extend(batch["density"].cpu().numpy().tolist())
        patient_ids.extend(batch.get("patient_id", ["?"] * len(prob)))
    return (
        np.array(y_true, dtype=np.int64),
        np.array(y_score, dtype=np.float64),
        np.array(densities, dtype=np.int64),
        np.array(patient_ids, dtype=object),
    )


def compute_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    density_bins: Optional[np.ndarray] = None,
    n_bootstrap: int = 1000,
    rng_seed: int = 42,
) -> dict:
    """Compute the full metric stack on a single fold or test set.

    Bootstrap is set to 1000 by default (faster than the M5 default of 10000)
    for evaluation runtime; the actual paper M3 will use 10000.
    """
    metrics: dict = {}
    rng = np.random.default_rng(rng_seed)

    # Primary AUC + DeLong CI
    auc_ci = delong_ci(y_true, y_score)
    metrics["auc"] = auc_ci.estimate
    metrics["auc_ci_low"] = auc_ci.ci_low
    metrics["auc_ci_high"] = auc_ci.ci_high

    # Sensitivity at fixed specificity
    for spec in (0.9, 0.95):
        try:
            sens_ci = sensitivity_at_specificity_ci(
                y_true, y_score, target_specificity=spec, n_bootstrap=n_bootstrap, rng=rng
            )
            metrics[f"sens_at_spec_{int(spec*100)}"] = sens_ci.estimate
            metrics[f"sens_at_spec_{int(spec*100)}_ci_low"] = sens_ci.ci_low
            metrics[f"sens_at_spec_{int(spec*100)}_ci_high"] = sens_ci.ci_high
        except (ValueError, RuntimeError) as e:
            metrics[f"sens_at_spec_{int(spec*100)}"] = None
            metrics[f"sens_at_spec_{int(spec*100)}_error"] = str(e)

    # Calibration: Brier + ECE
    try:
        brier_ci = brier_score_ci(y_true, y_score, n_bootstrap=n_bootstrap, rng=rng)
        metrics["brier"] = brier_ci.estimate
        metrics["brier_ci_low"] = brier_ci.ci_low
        metrics["brier_ci_high"] = brier_ci.ci_high
    except Exception as e:
        metrics["brier_error"] = str(e)

    metrics["ece"] = float(expected_calibration_error(y_true, y_score, n_bins=15))

    # Confusion matrix at threshold 0.5
    pred = (y_score >= 0.5).astype(int)
    metrics["confusion_matrix"] = {
        "tn": int(((y_true == 0) & (pred == 0)).sum()),
        "fp": int(((y_true == 0) & (pred == 1)).sum()),
        "fn": int(((y_true == 1) & (pred == 0)).sum()),
        "tp": int(((y_true == 1) & (pred == 1)).sum()),
    }

    metrics["n_samples"] = int(len(y_true))
    metrics["n_positive"] = int(y_true.sum())
    metrics["n_negative"] = int((y_true == 0).sum())

    # Per-density subgroup metrics
    if density_bins is not None and (density_bins >= 0).any():
        subgroup = {}
        for d in (0, 1, 2, 3):
            mask = density_bins == d
            if mask.sum() < 10 or y_true[mask].sum() == 0 or (y_true[mask] == 0).sum() == 0:
                subgroup[f"D{d+1}"] = {"n": int(mask.sum()), "auc": None}
                continue
            try:
                auc_d = delong_ci(y_true[mask], y_score[mask])
                subgroup[f"D{d+1}"] = {
                    "n": int(mask.sum()),
                    "n_pos": int(y_true[mask].sum()),
                    "auc": auc_d.estimate,
                    "auc_ci_low": auc_d.ci_low,
                    "auc_ci_high": auc_d.ci_high,
                }
            except Exception as e:
                subgroup[f"D{d+1}"] = {"n": int(mask.sum()), "auc": None, "error": str(e)}
        metrics["per_density"] = subgroup

    return metrics


def metrics_to_markdown(metrics: dict, run_name: str) -> str:
    """Render a metrics dict as a markdown summary card."""
    lines = [
        f"# Evaluation Metrics: {run_name}",
        "",
        f"- N samples: **{metrics['n_samples']}** (pos {metrics['n_positive']}, neg {metrics['n_negative']})",
        "",
        "## Primary",
        f"- AUC: **{metrics['auc']:.4f}** [95% CI {metrics['auc_ci_low']:.4f}, {metrics['auc_ci_high']:.4f}]",
        "",
        "## Operating points",
        f"- Sensitivity @ 90% specificity: {metrics.get('sens_at_spec_90', 'N/A')}",
        f"- Sensitivity @ 95% specificity: {metrics.get('sens_at_spec_95', 'N/A')}",
        "",
        "## Calibration",
        f"- Brier score: {metrics.get('brier', 'N/A')}",
        f"- ECE (15 bins): {metrics.get('ece', 'N/A')}",
        "",
        "## Confusion matrix (threshold 0.5)",
        "```",
        f"  TN={metrics['confusion_matrix']['tn']:6d}  FP={metrics['confusion_matrix']['fp']:6d}",
        f"  FN={metrics['confusion_matrix']['fn']:6d}  TP={metrics['confusion_matrix']['tp']:6d}",
        "```",
    ]
    if "per_density" in metrics:
        lines += ["", "## Per-density subgroup AUC", ""]
        for k, v in metrics["per_density"].items():
            if v.get("auc") is None:
                lines.append(f"- {k}: n={v['n']} (insufficient samples)")
            else:
                lines.append(
                    f"- {k}: n={v['n']} (pos={v.get('n_pos', '?')}) -> "
                    f"AUC={v['auc']:.4f} [{v['auc_ci_low']:.4f}, {v['auc_ci_high']:.4f}]"
                )
    return "\n".join(lines) + "\n"


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--image_dir", default="/")
    parser.add_argument("--dataset", default="cmmd", choices=["cbis-ddsm", "cmmd", "rsna"])
    parser.add_argument("--mode", default="cached_npy", choices=["dicom", "cached_npy"])
    parser.add_argument("--target_size", type=int, default=518)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--n_bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    device = get_device()
    print(f"[eval] device={device}", flush=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    print(f"[eval] loading checkpoint {args.checkpoint}", flush=True)
    model, config = load_checkpoint(args.checkpoint, device)
    backbone_name = config.get("backbone", "?")

    # Build dataset
    df = pd.read_csv(args.manifest)
    ds = MammographyDataset(
        df=df,
        image_dir=Path(args.image_dir),
        dataset=args.dataset,
        mode=args.mode,
        target_size=args.target_size,
    )
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_mammography,
        pin_memory=False,
    )

    # Inference
    t0 = time.time()
    y_true, y_score, density, patient_ids = run_inference(model, loader, device)
    print(f"[eval] inference done in {time.time()-t0:.1f}s, {len(y_true)} samples", flush=True)

    # Metrics
    metrics = compute_metrics(
        y_true, y_score, density_bins=density,
        n_bootstrap=args.n_bootstrap, rng_seed=args.seed,
    )
    metrics["backbone"] = backbone_name
    metrics["checkpoint"] = str(Path(args.checkpoint).resolve())
    metrics["manifest"] = str(Path(args.manifest).resolve())

    # Save
    metrics_path = out_dir / "eval_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    print(f"[eval] wrote {metrics_path}", flush=True)

    md_path = out_dir / "eval_summary.md"
    with open(md_path, "w") as f:
        f.write(metrics_to_markdown(metrics, run_name=backbone_name))
    print(f"[eval] wrote {md_path}", flush=True)

    print(f"[eval] AUC = {metrics['auc']:.4f} [{metrics['auc_ci_low']:.4f}, "
          f"{metrics['auc_ci_high']:.4f}]", flush=True)


if __name__ == "__main__":
    main()
