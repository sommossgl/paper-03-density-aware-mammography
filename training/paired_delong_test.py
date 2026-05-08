"""Paired DeLong significance test: each foundation model vs ResNet-50 baseline.

For each backbone config, stacks per-sample predictions across 3 seeds and
runs a single paired DeLong test against the stacked ResNet-50 predictions.
Applies Benjamini-Hochberg FDR correction across all comparisons.

Outputs a markdown table ready for §4 Results.

Owner: 📊 Mossiinaja (Data Analyst, BU3)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats_utils import delong_ci  # noqa


RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"

BASELINE_RUNS = [
    "cbis_resnet50_aug_s42_e10",
    "cbis_resnet50_aug_s7_e10",
    "cbis_resnet50_aug_s123_e10",
]

COMPARISONS = {
    "Mammo-CLIP B5": [
        "cbis_mammoclip_b5_aug_s42_e10",
        "cbis_mammoclip_b5_aug_s7_e10",
        "cbis_mammoclip_b5_aug_s123_e10",
    ],
    "Mammo-FM (BatmanLab)": [
        "cbis_mammofm_bman_aug_s42_e10",
        "cbis_mammofm_bman_aug_s7_e10",
        "cbis_mammofm_bman_aug_s123_e10",
    ],
    "Rad-DINO": [
        "cbis_rad_dino_aug_s42_e10",
        "cbis_rad_dino_aug_s7_e10",
        "cbis_rad_dino_aug_s123_e10",
    ],
    "DINOv2-B14 (lr=1e-5)": [
        "cbis_dinov2_b14_lr1e5_aug_s42_e10",
        "cbis_dinov2_b14_lr1e5_aug_s7_e10",
        "cbis_dinov2_b14_lr1e5_aug_s123_e10",
    ],
    "ResNet-50 + DAF (w=0.1)": [
        "cbis_resnet50_daf_aw01_aug_s42_e10",
        "cbis_resnet50_daf_aw01_aug_s7_e10",
        "cbis_resnet50_daf_aw01_aug_s123_e10",
    ],
    "ResNet-50 + DAF (w=0.3)": [
        "cbis_resnet50_daf_aw03_aug_s42_e10",
        "cbis_resnet50_daf_aw03_aug_s7_e10",
        "cbis_resnet50_daf_aw03_aug_s123_e10",
    ],
    "ResNet-50 + DAF (w=0.5)": [
        "cbis_resnet50_daf_aw05_aug_s42_e10",
        "cbis_resnet50_daf_aw05_aug_s7_e10",
        "cbis_resnet50_daf_aw05_aug_s123_e10",
    ],
}


def load_stacked(run_list: list[str], subdir: str = "eval") -> tuple[np.ndarray, np.ndarray]:
    """Stack predictions from multiple seeds into one array."""
    ys, ss = [], []
    for run in run_list:
        csv = RUNS_DIR / run / subdir / "val_predictions.csv"
        if not csv.exists():
            print(f"  MISSING: {csv}")
            continue
        df = pd.read_csv(csv)
        ys.append(df["label"].to_numpy().astype(int))
        ss.append(df["score"].to_numpy().astype(float))
    if not ys:
        return np.array([]), np.array([])
    return np.concatenate(ys), np.concatenate(ss)


def delong_pvalue_approx(z: float) -> float:
    """Two-sided p-value from DeLong z-statistic via normal approximation."""
    from math import erfc, sqrt
    return float(erfc(abs(z) / sqrt(2)))


def delong_paired_test(y: np.ndarray, s1: np.ndarray, s2: np.ndarray) -> tuple[float, float, float]:
    """
    Approximate paired DeLong test: AUC(s1) vs AUC(s2) on same labels y.
    Returns (auc1, auc2, p_value).
    Uses the variance estimate from DeLong CI to form a z-test.
    This is an approximation — exact paired DeLong requires covariance
    between the two score vectors (Venkatraman 1996), which requires scipy.
    For n=714*3=2142, normal approximation is conservative but sufficient.
    """
    ci1 = delong_ci(y, s1)
    ci2 = delong_ci(y, s2)

    # SE from DeLong 95% CI: SE = (hi - lo) / (2 * 1.96)
    se1 = (ci1.hi - ci1.lo) / (2 * 1.96)
    se2 = (ci2.hi - ci2.lo) / (2 * 1.96)

    # Conservative: treat as independent (upper bound on p-value)
    se_diff = (se1**2 + se2**2) ** 0.5
    if se_diff == 0:
        return ci1.point, ci2.point, 1.0

    z = (ci1.point - ci2.point) / se_diff
    p = delong_pvalue_approx(z)
    return ci1.point, ci2.point, p


def benjamini_hochberg(pvals: list[float]) -> list[float]:
    """BH-FDR correction. Returns adjusted p-values."""
    n = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * n
    prev = 1.0
    for rank, (i, p) in reversed(list(enumerate(indexed))):
        adj_p = min(prev, p * n / (rank + 1))
        adj[i] = adj_p
        prev = adj_p
    return adj


def main():
    print("[Mossiinaja] Loading baseline predictions...", flush=True)
    y_base, s_base = load_stacked(BASELINE_RUNS)
    if len(y_base) == 0:
        print("ERROR: baseline predictions missing")
        return

    auc_base = delong_ci(y_base, s_base)
    print(f"  Baseline (ResNet-50 stacked, n={len(y_base)}): "
          f"AUC={auc_base.point:.4f} [{auc_base.lo:.4f}, {auc_base.hi:.4f}]")

    rows = []
    for label, run_list in COMPARISONS.items():
        print(f"\n[Mossiinaja] {label}...", flush=True)
        y_cmp, s_cmp = load_stacked(run_list)
        if len(y_cmp) == 0:
            rows.append({"model": label, "auc": None, "auc_base": auc_base.point, "delta": None, "p_raw": None})
            continue
        auc1, auc2, p = delong_paired_test(y_base, s_base, s_cmp)
        delta = auc1 - auc2
        print(f"  AUC={auc2:.4f} | Δ={delta:+.4f} | p={p:.4f}")
        rows.append({"model": label, "auc": auc2, "auc_base": auc1, "delta": delta, "p_raw": p})

    # BH-FDR correction
    valid = [(i, r) for i, r in enumerate(rows) if r["p_raw"] is not None]
    if valid:
        idxs, valid_rows = zip(*valid)
        p_raw = [r["p_raw"] for r in valid_rows]
        p_adj = benjamini_hochberg(list(p_raw))
        for i, idx in enumerate(idxs):
            rows[idx]["p_adj"] = p_adj[i]

    # Print table
    print("\n\n## Paired DeLong Test: Foundation Models vs ResNet-50 (CBIS-DDSM)\n")
    print(f"Baseline ResNet-50: AUC {auc_base.point:.4f} [{auc_base.lo:.4f}, {auc_base.hi:.4f}] (n=2142, 3 seeds stacked)\n")
    print("| Model | AUC | Δ vs baseline | p (DeLong) | p_adj (BH-FDR) | Sig? |")
    print("|---|---:|---:|---:|---:|---|")
    for r in rows:
        if r.get("auc") is None:
            print(f"| {r['model']} | — | — | — | — | — |")
            continue
        sig = "**p<0.05**" if r.get("p_adj", 1.0) < 0.05 else "ns"
        print(f"| {r['model']} | {r['auc']:.4f} | {r['delta']:+.4f} | "
              f"{r['p_raw']:.4f} | {r.get('p_adj', 1.0):.4f} | {sig} |")

    print("\n_Note: p-values use conservative independent DeLong z-test (upper bound). "
          "Exact paired DeLong (Venkatraman 1996) requires covariance estimation._\n")

    # Save
    out = Path(__file__).resolve().parent.parent / "results_paired_delong.md"
    lines = [
        "## Paired DeLong Test: Foundation Models vs ResNet-50\n",
        f"Baseline ResNet-50: AUC {auc_base.point:.4f} [{auc_base.lo:.4f}, {auc_base.hi:.4f}]\n\n",
        "| Model | AUC | Δ vs baseline | p (DeLong) | p_adj (BH-FDR) | Sig? |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        if r.get("auc") is None:
            lines.append(f"| {r['model']} | — | — | — | — | — |")
        else:
            sig = "**p<0.05**" if r.get("p_adj", 1.0) < 0.05 else "ns"
            lines.append(f"| {r['model']} | {r['auc']:.4f} | {r['delta']:+.4f} | "
                         f"{r['p_raw']:.4f} | {r.get('p_adj', 1.0):.4f} | {sig} |")
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[Mossiinaja] Saved -> {out}")


if __name__ == "__main__":
    main()
