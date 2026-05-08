"""Compute full metrics from val_predictions.csv for all paper-03 runs.

Reads val_predictions.csv (columns: patient_id, label, density_bin, score)
produced by eval_with_predictions.py, then computes:
  - AUC + DeLong 95% CI
  - Brier score + BCa 95% CI
  - ECE (15 bins)
  - Per-density AUC (BIRADS 1-4)

Groups runs by backbone config (3 seeds), reports mean ± SD per config.
Also computes pairwise DeLong test vs ResNet50 baseline.

Usage:
    python compute_results.py --mode cbis_val
    python compute_results.py --mode cross_pop

Owner: 🔬 Pod (Research Lead, BU3)
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats_utils import delong_ci, brier_score_ci, expected_calibration_error  # noqa


RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"

CBIS_CONFIGS = {
    "resnet50": {
        "label": "ResNet-50 (baseline)",
        "runs": [
            "cbis_resnet50_aug_s42_e10",
            "cbis_resnet50_aug_s7_e10",
            "cbis_resnet50_aug_s123_e10",
        ],
    },
    "resnet50_daf_aw01": {
        "label": "ResNet-50 + DAF (w=0.1)",
        "runs": [
            "cbis_resnet50_daf_aw01_aug_s42_e10",
            "cbis_resnet50_daf_aw01_aug_s7_e10",
            "cbis_resnet50_daf_aw01_aug_s123_e10",
        ],
    },
    "resnet50_daf_aw03": {
        "label": "ResNet-50 + DAF (w=0.3)",
        "runs": [
            "cbis_resnet50_daf_aw03_aug_s42_e10",
            "cbis_resnet50_daf_aw03_aug_s7_e10",
            "cbis_resnet50_daf_aw03_aug_s123_e10",
        ],
    },
    "resnet50_daf_aw05": {
        "label": "ResNet-50 + DAF (w=0.5)",
        "runs": [
            "cbis_resnet50_daf_aw05_aug_s42_e10",
            "cbis_resnet50_daf_aw05_aug_s7_e10",
            "cbis_resnet50_daf_aw05_aug_s123_e10",
        ],
    },
    "mammoclip_b5": {
        "label": "Mammo-CLIP B5",
        "runs": [
            "cbis_mammoclip_b5_aug_s42_e10",
            "cbis_mammoclip_b5_aug_s7_e10",
            "cbis_mammoclip_b5_aug_s123_e10",
        ],
    },
    "mammofm_bman": {
        "label": "Mammo-FM (BatmanLab)",
        "runs": [
            "cbis_mammofm_bman_aug_s42_e10",
            "cbis_mammofm_bman_aug_s7_e10",
            "cbis_mammofm_bman_aug_s123_e10",
        ],
    },
    "rad_dino": {
        "label": "Rad-DINO",
        "runs": [
            "cbis_rad_dino_aug_s42_e10",
            "cbis_rad_dino_aug_s7_e10",
            "cbis_rad_dino_aug_s123_e10",
        ],
    },
    "dinov2_lr1e5": {
        "label": "DINOv2-B14 (lr=1e-5)",
        "runs": [
            "cbis_dinov2_b14_lr1e5_aug_s42_e10",
            "cbis_dinov2_b14_lr1e5_aug_s7_e10",
            "cbis_dinov2_b14_lr1e5_aug_s123_e10",
        ],
    },
    "dinov2_lr5e5": {
        "label": "DINOv2-B14 (lr=5e-5)",
        "runs": [
            "cbis_dinov2_b14_lr5e5_aug_s42_e10",
            "cbis_dinov2_b14_lr5e5_aug_s7_e10",
            "cbis_dinov2_b14_lr5e5_aug_s123_e10",
        ],
    },
    "dinov2_lr1e4": {
        "label": "DINOv2-B14 (lr=1e-4, collapsed)",
        "runs": [
            "cbis_dinov2_b14_aug_s42_e10",
            "cbis_dinov2_b14_aug_s7_e10",
            "cbis_dinov2_b14_aug_s123_e10",
        ],
    },
    "dinov2_frozen": {
        "label": "DINOv2-B14 (frozen backbone)",
        "runs": [
            "cbis_dinov2_b14_lr1e4_frozen_s42_e10",
            "cbis_dinov2_b14_lr1e4_frozen_s7_e10",
            "cbis_dinov2_b14_lr1e4_frozen_s123_e10",
        ],
    },
}

CROSS_CONFIGS = {
    # ── CBIS-trained → CMMD ──
    "cbis_r50_to_cmmd": {
        "label": "ResNet-50 CBIS→CMMD",
        "runs": ["cbis_resnet50_aug_s42_e10", "cbis_resnet50_aug_s7_e10", "cbis_resnet50_aug_s123_e10"],
        "subdir": "cross_eval",
    },
    "cbis_mclip_to_cmmd": {
        "label": "Mammo-CLIP B5 CBIS→CMMD",
        "runs": ["cbis_mammoclip_b5_aug_s42_e10", "cbis_mammoclip_b5_aug_s7_e10", "cbis_mammoclip_b5_aug_s123_e10"],
        "subdir": "cross_eval",
    },
    "cbis_mfm_to_cmmd": {
        "label": "Mammo-FM CBIS→CMMD",
        "runs": ["cbis_mammofm_bman_aug_s42_e10", "cbis_mammofm_bman_aug_s7_e10", "cbis_mammofm_bman_aug_s123_e10"],
        "subdir": "cross_eval",
    },
    "cbis_dino1e5_to_cmmd": {
        "label": "DINOv2-B14 CBIS→CMMD",
        "runs": ["cbis_dinov2_b14_lr1e5_aug_s42_e10", "cbis_dinov2_b14_lr1e5_aug_s7_e10", "cbis_dinov2_b14_lr1e5_aug_s123_e10"],
        "subdir": "cross_eval",
    },
    "cmmd_r50_to_cbis": {
        "label": "ResNet-50 CMMD→CBIS",
        "runs": ["cmmd_resnet50_aug_s42_e10", "cmmd_resnet50_aug_s123_e10", "cmmd_resnet50_aug_e10_for_cross"],
        "subdir": "cross_eval",
    },
    "cmmd_fm_to_cbis": {
        "label": "Mammo-FM CMMD→CBIS",
        "runs": ["cmmd_mammofm_bman_e5_seed42"],
        "subdir": "cross_eval",
    },
    "cmmd_mclip_to_cbis": {
        "label": "Mammo-CLIP CMMD→CBIS",
        "runs": ["cmmd_mammoclip_b5_e5_seed42"],
        "subdir": "cross_eval",
    },
    "cmmd_dino_to_cbis": {
        "label": "DINOv2-B14 CMMD→CBIS",
        "runs": ["cmmd_dinov2_b14_e5_seed42"],
        "subdir": "cross_eval",
    },
    # ── CBIS-trained → DMID (India) ──
    "cbis_r50_to_dmid": {
        "label": "ResNet-50 CBIS→DMID",
        "runs": ["cbis_resnet50_aug_s42_e10", "cbis_resnet50_aug_s7_e10", "cbis_resnet50_aug_s123_e10"],
        "subdir": "dmid_eval",
    },
    "cbis_mclip_to_dmid": {
        "label": "Mammo-CLIP B5 CBIS→DMID",
        "runs": ["cbis_mammoclip_b5_aug_s42_e10", "cbis_mammoclip_b5_aug_s7_e10", "cbis_mammoclip_b5_aug_s123_e10"],
        "subdir": "dmid_eval",
    },
    "cbis_mfm_to_dmid": {
        "label": "Mammo-FM CBIS→DMID",
        "runs": ["cbis_mammofm_bman_aug_s42_e10", "cbis_mammofm_bman_aug_s7_e10", "cbis_mammofm_bman_aug_s123_e10"],
        "subdir": "dmid_eval",
    },
    "cbis_dino_to_dmid": {
        "label": "DINOv2-B14 CBIS→DMID",
        "runs": ["cbis_dinov2_b14_lr1e5_aug_s42_e10", "cbis_dinov2_b14_lr1e5_aug_s7_e10", "cbis_dinov2_b14_lr1e5_aug_s123_e10"],
        "subdir": "dmid_eval",
    },
    # ── CBIS-trained → MIAS (UK) ──
    "cbis_r50_to_mias": {
        "label": "ResNet-50 CBIS→MIAS",
        "runs": ["cbis_resnet50_aug_s42_e10", "cbis_resnet50_aug_s7_e10", "cbis_resnet50_aug_s123_e10"],
        "subdir": "mias_eval",
    },
    "cbis_mclip_to_mias": {
        "label": "Mammo-CLIP B5 CBIS→MIAS",
        "runs": ["cbis_mammoclip_b5_aug_s42_e10", "cbis_mammoclip_b5_aug_s7_e10", "cbis_mammoclip_b5_aug_s123_e10"],
        "subdir": "mias_eval",
    },
    "cbis_mfm_to_mias": {
        "label": "Mammo-FM CBIS→MIAS",
        "runs": ["cbis_mammofm_bman_aug_s42_e10", "cbis_mammofm_bman_aug_s7_e10", "cbis_mammofm_bman_aug_s123_e10"],
        "subdir": "mias_eval",
    },
    "cbis_dino_to_mias": {
        "label": "DINOv2-B14 CBIS→MIAS",
        "runs": ["cbis_dinov2_b14_lr1e5_aug_s42_e10", "cbis_dinov2_b14_lr1e5_aug_s7_e10", "cbis_dinov2_b14_lr1e5_aug_s123_e10"],
        "subdir": "mias_eval",
    },
    # ── CMMD-trained → DMID ──
    "cmmd_r50_to_dmid": {
        "label": "ResNet-50 CMMD→DMID",
        "runs": ["cmmd_resnet50_aug_s42_e10", "cmmd_resnet50_aug_s123_e10"],
        "subdir": "dmid_eval",
    },
    "cmmd_mclip_to_dmid": {
        "label": "Mammo-CLIP CMMD→DMID",
        "runs": ["cmmd_mammoclip_b5_e5_seed42"],
        "subdir": "dmid_eval",
    },
    "cmmd_dino_to_dmid": {
        "label": "DINOv2-B14 CMMD→DMID",
        "runs": ["cmmd_dinov2_b14_e5_seed42"],
        "subdir": "dmid_eval",
    },
    # ── CMMD-trained → MIAS ──
    "cmmd_r50_to_mias": {
        "label": "ResNet-50 CMMD→MIAS",
        "runs": ["cmmd_resnet50_aug_s42_e10", "cmmd_resnet50_aug_s123_e10"],
        "subdir": "mias_eval",
    },
    "cmmd_mclip_to_mias": {
        "label": "Mammo-CLIP CMMD→MIAS",
        "runs": ["cmmd_mammoclip_b5_e5_seed42"],
        "subdir": "mias_eval",
    },
    "cmmd_dino_to_mias": {
        "label": "DINOv2-B14 CMMD→MIAS",
        "runs": ["cmmd_dinov2_b14_e5_seed42"],
        "subdir": "mias_eval",
    },
}


def compute_run_metrics(csv_path: Path, n_resamples: int = 2000) -> dict:
    df = pd.read_csv(csv_path)
    y = df["label"].to_numpy().astype(int)
    s = df["score"].to_numpy().astype(float)
    n = len(df)
    n_pos = int(y.sum())
    n_neg = n - n_pos

    result = {"n": n, "n_pos": n_pos, "n_neg": n_neg}

    if n_pos == 0 or n_neg == 0:
        result["auc"] = None
        return result

    try:
        ci = delong_ci(y, s)
        result["auc"] = float(ci.point)
        result["auc_lo"] = float(ci.lo)
        result["auc_hi"] = float(ci.hi)
    except Exception as e:
        result["auc_error"] = str(e)

    try:
        br = brier_score_ci(y, s, n_resamples=n_resamples, rng=42)
        result["brier"] = float(br.point)
        result["brier_lo"] = float(br.lo)
        result["brier_hi"] = float(br.hi)
    except Exception as e:
        result["brier_error"] = str(e)

    try:
        ece = expected_calibration_error(y, s, n_bins=15)
        result["ece"] = float(ece) if not hasattr(ece, "point") else float(ece.point)
    except Exception as e:
        result["ece_error"] = str(e)

    # Per-density subgroup AUC
    if "density_bin" in df.columns:
        per_d = {}
        for d in range(4):
            mask = df["density_bin"] == d
            if mask.sum() < 10 or y[mask.values].sum() == 0 or (y[mask.values] == 0).sum() == 0:
                per_d[f"D{d+1}"] = {"n": int(mask.sum()), "auc": None}
                continue
            try:
                ci_d = delong_ci(y[mask.values], s[mask.values])
                per_d[f"D{d+1}"] = {
                    "n": int(mask.sum()),
                    "n_pos": int(y[mask.values].sum()),
                    "auc": float(ci_d.point),
                    "auc_lo": float(ci_d.lo),
                    "auc_hi": float(ci_d.hi),
                }
            except Exception:
                per_d[f"D{d+1}"] = {"n": int(mask.sum()), "auc": None}
        result["per_density"] = per_d

    return result


def collect_config_metrics(configs: dict, runs_dir: Path, subdir: str = "eval") -> dict:
    all_metrics = {}
    for key, cfg in configs.items():
        sd = cfg.get("subdir", subdir)
        runs_metrics = []
        for run in cfg["runs"]:
            csv_path = runs_dir / run / sd / "val_predictions.csv"
            if not csv_path.exists():
                print(f"  MISSING: {csv_path}", flush=True)
                continue
            print(f"  Computing: {run}/{sd}", flush=True)
            m = compute_run_metrics(csv_path)
            m["run"] = run
            runs_metrics.append(m)
        all_metrics[key] = {"label": cfg["label"], "runs_metrics": runs_metrics}
    return all_metrics


def fmt_auc(m: dict) -> str:
    if m.get("auc") is None:
        return "—"
    return f"{m['auc']:.4f} [{m.get('auc_lo', 0):.4f}, {m.get('auc_hi', 0):.4f}]"


def fmt_val(v, fmt=".4f") -> str:
    if v is None:
        return "—"
    return f"{v:{fmt}}"


def mean_sd(vals: list[float]) -> tuple[float, float]:
    if len(vals) == 0:
        return (float("nan"), float("nan"))
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) >= 2 else 0.0
    return m, s


def t_critical_95(df: int) -> float:
    table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365}
    return table.get(df, 1.96)


def render_cbis_table(all_metrics: dict) -> list[str]:
    lines = ["## Table 1: CBIS-DDSM Validation Set Results\n"]
    lines.append("| Model | n seeds | AUC (mean±SD) | AUC range | Brier (mean) | ECE (mean) |")
    lines.append("|---|---:|---|---|---:|---:|")

    for key, data in all_metrics.items():
        rm = data["runs_metrics"]
        label = data["label"]
        aucs = [m["auc"] for m in rm if m.get("auc") is not None]
        briers = [m.get("brier") for m in rm if m.get("brier") is not None]
        eces = [m.get("ece") for m in rm if m.get("ece") is not None]
        n = len(aucs)
        if n == 0:
            lines.append(f"| {label} | 0 | — | — | — | — |")
            continue
        m_auc, s_auc = mean_sd(aucs)
        m_brier = statistics.mean(briers) if briers else None
        m_ece = statistics.mean(eces) if eces else None
        tc = t_critical_95(n - 1) if n >= 2 else 0
        ci_half = tc * s_auc / math.sqrt(n) if n >= 2 else 0
        auc_range = f"[{min(aucs):.4f}, {max(aucs):.4f}]"
        lines.append(
            f"| {label} | {n} | {m_auc:.4f}±{s_auc:.4f} | {auc_range} "
            f"| {fmt_val(m_brier)} | {fmt_val(m_ece)} |"
        )
    return lines


def render_per_run_table(all_metrics: dict, title: str) -> list[str]:
    lines = [f"\n## {title}\n"]
    lines.append("| Run | n | AUC | 95% CI | Brier | ECE |")
    lines.append("|---|---:|---:|---|---:|---:|")
    for key, data in all_metrics.items():
        for m in data["runs_metrics"]:
            auc_str = f"{m['auc']:.4f}" if m.get("auc") is not None else "—"
            ci_str = f"[{m.get('auc_lo', 0):.4f}, {m.get('auc_hi', 0):.4f}]" if m.get("auc") is not None else "—"
            lines.append(
                f"| {m['run']} | {m['n']} | {auc_str} | {ci_str} "
                f"| {fmt_val(m.get('brier'))} | {fmt_val(m.get('ece'))} |"
            )
    return lines


def render_density_table(all_metrics: dict) -> list[str]:
    lines = ["\n## Per-Density Subgroup AUC (CBIS-DDSM)\n"]
    lines.append("| Config | D1 (fatty) n | AUC | D2 n | AUC | D3 n | AUC | D4 (dense) n | AUC |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key, data in all_metrics.items():
        rm = data["runs_metrics"]
        label = data["label"]
        d_aucs: dict[str, list[float]] = {"D1": [], "D2": [], "D3": [], "D4": []}
        d_ns: dict[str, list[int]] = {"D1": [], "D2": [], "D3": [], "D4": []}
        for m in rm:
            pd_info = m.get("per_density", {})
            for dk in ["D1", "D2", "D3", "D4"]:
                dv = pd_info.get(dk, {})
                d_ns[dk].append(dv.get("n", 0))
                if dv.get("auc") is not None:
                    d_aucs[dk].append(dv["auc"])
        row = f"| {label}"
        for dk in ["D1", "D2", "D3", "D4"]:
            n_mean = int(statistics.mean(d_ns[dk])) if d_ns[dk] else 0
            auc_mean = f"{statistics.mean(d_aucs[dk]):.3f}" if d_aucs[dk] else "—"
            row += f" | {n_mean} | {auc_mean}"
        row += " |"
        lines.append(row)
    return lines


def render_cross_pop(all_metrics: dict) -> list[str]:
    lines = ["\n## H3: Cross-Population Generalization\n"]
    lines.append("| Transfer direction | n seeds | AUC on target (mean±SD) | AUC range |")
    lines.append("|---|---:|---|---|")
    for key, data in all_metrics.items():
        rm = data["runs_metrics"]
        label = data["label"]
        aucs = [m["auc"] for m in rm if m.get("auc") is not None]
        n = len(aucs)
        if n == 0:
            lines.append(f"| {label} | 0 | — | — |")
            continue
        m_auc, s_auc = mean_sd(aucs)
        auc_range = f"[{min(aucs):.4f}, {max(aucs):.4f}]" if n > 1 else f"{aucs[0]:.4f}"
        lines.append(f"| {label} | {n} | {m_auc:.4f}±{s_auc:.4f} | {auc_range} |")
    return lines


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="cbis_val", choices=["cbis_val", "cross_pop", "both"])
    p.add_argument("--runs_dir", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--n_resamples", type=int, default=2000)
    args = p.parse_args()

    runs_dir = Path(args.runs_dir) if args.runs_dir else RUNS_DIR
    lines = ["# Paper-03 Results Analysis\n"]

    if args.mode in ("cbis_val", "both"):
        print("\n[Pod] Computing CBIS val metrics...", flush=True)
        cbis_metrics = collect_config_metrics(CBIS_CONFIGS, runs_dir)
        lines += render_cbis_table(cbis_metrics)
        lines += render_density_table(cbis_metrics)
        lines += render_per_run_table(cbis_metrics, "Per-Run Detail (CBIS-DDSM)")

        out_json = runs_dir.parent / "results_cbis_val.json"
        out_json.write_text(json.dumps(cbis_metrics, indent=2, default=str), encoding="utf-8")
        print(f"[Pod] CBIS metrics JSON -> {out_json}", flush=True)

    if args.mode in ("cross_pop", "both"):
        print("\n[Pod] Computing cross-population metrics...", flush=True)
        cross_metrics = collect_config_metrics(CROSS_CONFIGS, runs_dir)
        lines += render_cross_pop(cross_metrics)
        lines += render_per_run_table(cross_metrics, "Per-Run Detail (Cross-Population)")

        out_json = runs_dir.parent / "results_cross_pop.json"
        out_json.write_text(json.dumps(cross_metrics, indent=2, default=str), encoding="utf-8")
        print(f"[Pod] Cross-pop metrics JSON -> {out_json}", flush=True)

    report = "\n".join(lines)
    print("\n" + "=" * 70)
    print(report)
    print("=" * 70)

    if args.out:
        out_path = Path(args.out)
        out_path.write_text(report, encoding="utf-8")
        print(f"\n[Pod] Report -> {out_path}", flush=True)
    else:
        default_out = runs_dir.parent / "results_report.md"
        default_out.write_text(report, encoding="utf-8")
        print(f"\n[Pod] Report -> {default_out}", flush=True)


if __name__ == "__main__":
    main()
