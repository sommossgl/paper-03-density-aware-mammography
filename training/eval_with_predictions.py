"""Per-checkpoint inference + per-density subgroup analysis + calibration.

Loads a finetune.py best.pt checkpoint, runs inference on a manifest, then:
  - saves per-sample predictions CSV (label, density, score, patient_id)
  - computes overall AUC + DeLong CI
  - computes per-density (BIRADS bin) subgroup AUC + sample sizes
  - computes calibration: Brier score + ECE + reliability bins
  - saves metrics JSON

Output CSV is the input substrate for downstream paired-DeLong analysis
across runs (which `aggregate_predictions.py` consumes).

Usage:
    python eval_with_predictions.py \
        --checkpoint runs/cbis_resnet50_aug_s42_e10/best.pt \
        --manifest C:/paper-03/data/processed/cbis_baseline_val_cached_server.csv \
        --dataset cbis-ddsm --mode cached_npy --target_size 518 \
        --output_dir runs/cbis_resnet50_aug_s42_e10/eval

Owner: 🔬 Pod (Research Lead, BU3)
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
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from datasets import MammographyDataset, collate_mammography  # noqa: E402
from finetune import build_backbone, MammographyClassifier, get_device  # noqa: E402
from stats_utils import delong_ci, brier_score_ci, expected_calibration_error  # noqa: E402


def load_model(checkpoint_path: Path, device: torch.device):
    blob = torch.load(str(checkpoint_path), map_location=device, weights_only=False)
    config = blob.get("config") or blob.get("args") or {}
    state_dict = blob["model_state"]

    backbone_name = config.get("backbone", "resnet50")
    backbone_out = build_backbone(
        backbone_name,
        mammo_clip_variant=config.get("mammo_clip_variant", "b5"),
        mammo_clip_checkpoint=config.get("mammo_clip_checkpoint"),
        mammo_clip_in_chans=config.get("mammo_clip_in_chans", 3),
        mammo_fm_variant=config.get("mammo_fm_variant", "batmanlab"),
        mammo_fm_checkpoint=config.get("mammo_fm_checkpoint"),
        mammo_fm_in_chans=config.get("mammo_fm_in_chans", 3),
    )
    model = MammographyClassifier(
        backbone=backbone_out.model,
        feature_dim=backbone_out.feature_dim,
        num_classes=2,
        use_density_head=config.get("use_density_head", False),
        freeze_backbone=False,
        dropout=0.1,
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, config


@torch.no_grad()
def run_inference(model, loader, device):
    rows = []
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        out = model(images)
        logits = out["logits"] if isinstance(out, dict) else out
        probs = F.softmax(logits, dim=-1)[:, 1].cpu().numpy().tolist()
        labels = batch["label"].cpu().numpy().tolist()
        densities = batch["density"].cpu().numpy().tolist()
        pids = batch.get("patient_id", ["?"] * len(probs))
        for prob, lbl, dens, pid in zip(probs, labels, densities, pids):
            rows.append({
                "patient_id": str(pid),
                "label": int(lbl),
                "density_bin": int(dens),
                "score": float(prob),
            })
    return pd.DataFrame(rows)


def per_density_metrics(df: pd.DataFrame) -> list[dict]:
    out = []
    for d in sorted(df["density_bin"].unique()):
        sub = df[df["density_bin"] == d]
        if len(sub) < 10 or sub["label"].nunique() < 2:
            out.append({
                "density_bin": int(d),
                "n": int(len(sub)),
                "n_pos": int(sub["label"].sum()),
                "auc": None, "auc_ci_low": None, "auc_ci_high": None,
                "brier": None, "ece": None,
                "skip_reason": "insufficient samples or no positives",
            })
            continue
        y = sub["label"].to_numpy().astype(int)
        s = sub["score"].to_numpy().astype(float)
        try:
            ac = delong_ci(y, s)
            auc, ci_lo, ci_hi = ac.estimate, ac.ci_low, ac.ci_high
        except Exception as e:
            auc, ci_lo, ci_hi = None, None, None
        try:
            br = brier_score_ci(y, s, n_bootstrap=300, rng=np.random.default_rng(42))
            brier = br.estimate
        except Exception:
            brier = None
        try:
            ece = expected_calibration_error(y, s, n_bins=10)
            if hasattr(ece, "estimate"):
                ece = ece.estimate
        except Exception:
            ece = None
        out.append({
            "density_bin": int(d),
            "n": int(len(sub)),
            "n_pos": int(sub["label"].sum()),
            "auc": auc, "auc_ci_low": ci_lo, "auc_ci_high": ci_hi,
            "brier": brier, "ece": ece,
        })
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--dataset", default="cbis-ddsm", choices=["cbis-ddsm", "cmmd", "rsna"])
    p.add_argument("--mode", default="cached_npy", choices=["dicom", "cached_npy"])
    p.add_argument("--target_size", type=int, default=518)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()

    device = get_device()
    print(f"[eval] device={device}", flush=True)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[eval] loading checkpoint {args.checkpoint}", flush=True)
    model, config = load_model(Path(args.checkpoint), device)

    df = pd.read_csv(args.manifest)
    ds = MammographyDataset(
        manifest=df,
        target_size=args.target_size,
        mode=args.mode,
        dataset=args.dataset,
    )
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=collate_mammography,
        pin_memory=False,
    )

    t0 = time.time()
    pred_df = run_inference(model, loader, device)
    print(f"[eval] inference done in {time.time()-t0:.1f}s, {len(pred_df)} samples", flush=True)

    pred_csv = out_dir / "val_predictions.csv"
    pred_df.to_csv(pred_csv, index=False)
    print(f"[eval] predictions -> {pred_csv}", flush=True)

    y = pred_df["label"].to_numpy().astype(int)
    s = pred_df["score"].to_numpy().astype(float)

    metrics = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "manifest": str(Path(args.manifest).resolve()),
        "dataset": args.dataset,
        "n_total": int(len(pred_df)),
        "n_pos": int(pred_df["label"].sum()),
        "n_neg": int((pred_df["label"] == 0).sum()),
        "config_backbone": config.get("backbone"),
        "config_loss_type": config.get("loss_type"),
        "config_aux_weight": config.get("aux_weight"),
        "config_seed": config.get("seed"),
    }

    try:
        ac = delong_ci(y, s)
        metrics["auc"] = ac.estimate
        metrics["auc_ci_low"] = ac.ci_low
        metrics["auc_ci_high"] = ac.ci_high
    except Exception as e:
        metrics["auc_error"] = str(e)

    try:
        br = brier_score_ci(y, s, n_bootstrap=1000, rng=np.random.default_rng(42))
        metrics["brier"] = br.estimate
        metrics["brier_ci_low"] = br.ci_low
        metrics["brier_ci_high"] = br.ci_high
    except Exception as e:
        metrics["brier_error"] = str(e)

    try:
        ece = expected_calibration_error(y, s, n_bins=10)
        if hasattr(ece, "estimate"):
            metrics["ece"] = ece.estimate
        else:
            metrics["ece"] = float(ece)
    except Exception as e:
        metrics["ece_error"] = str(e)

    metrics["per_density"] = per_density_metrics(pred_df)

    metrics_path = out_dir / "eval_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    print(f"[eval] metrics -> {metrics_path}", flush=True)
    print(f"[eval] AUC overall: {metrics.get('auc')}", flush=True)
    for d in metrics["per_density"]:
        print(f"[eval]   density={d['density_bin']} n={d['n']} auc={d.get('auc')}", flush=True)


if __name__ == "__main__":
    main()
