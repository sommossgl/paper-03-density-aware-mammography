"""Generate all figures for paper-03 MDPI Diagnostics submission.

Outputs:
  fig1_roc_curves_cbis.png      ROC curves on CBIS-DDSM (all 5 backbones)
  fig2_cross_pop_heatmap.png    AUC heatmap (4 models x 4 datasets)
  fig3_calibration_diagram.png  Reliability diagrams (in-distrib + transfer)
  fig4_per_density_bars.png     Per-BIRADS-density AUC bar chart
  fig5_auc_drop_summary.png     Transfer AUC drop summary

Owner: Mossiinaja (Data Analyst, BU3)
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc

# Style
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
})

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)


def load_stacked(run_list, subdir="eval"):
    ys, ss = [], []
    for run in run_list:
        csv = RUNS / run / subdir / "val_predictions.csv"
        if not csv.exists():
            continue
        df = pd.read_csv(csv)
        ys.append(df["label"].to_numpy().astype(int))
        ss.append(df["score"].to_numpy().astype(float))
    if not ys:
        return None, None
    return np.concatenate(ys), np.concatenate(ss)


# ─── Figure 1: ROC curves on CBIS-DDSM ───────────────────────────────────────
def fig1_roc_curves():
    print("[Mossiinaja] Figure 1: ROC curves on CBIS-DDSM...")
    configs = {
        "ResNet-50": (["cbis_resnet50_aug_s42_e10", "cbis_resnet50_aug_s7_e10",
                       "cbis_resnet50_aug_s123_e10"], "#1f77b4", "-"),
        "Mammo-CLIP B5": (["cbis_mammoclip_b5_aug_s42_e10", "cbis_mammoclip_b5_aug_s7_e10",
                           "cbis_mammoclip_b5_aug_s123_e10"], "#ff7f0e", "-"),
        "Mammo-FM": (["cbis_mammofm_bman_aug_s42_e10", "cbis_mammofm_bman_aug_s7_e10",
                      "cbis_mammofm_bman_aug_s123_e10"], "#2ca02c", "-"),
        "DINOv2-B14": (["cbis_dinov2_b14_lr1e5_aug_s42_e10", "cbis_dinov2_b14_lr1e5_aug_s7_e10",
                        "cbis_dinov2_b14_lr1e5_aug_s123_e10"], "#d62728", "--"),
        "Rad-DINO": (["cbis_rad_dino_aug_s42_e10", "cbis_rad_dino_aug_s7_e10",
                      "cbis_rad_dino_aug_s123_e10"], "#9467bd", "--"),
    }

    fig, ax = plt.subplots(figsize=(6, 5.5))
    for name, (runs, color, ls) in configs.items():
        y, s = load_stacked(runs, subdir="eval")
        if y is None:
            continue
        fpr, tpr, _ = roc_curve(y, s)
        a = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, linestyle=ls, lw=1.8,
                label=f"{name} (AUC = {a:.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=0.8, alpha=0.5)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.005])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves on CBIS-DDSM Validation Set\n(stacked across 3 seeds, n=2,142)")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGS / "fig1_roc_curves_cbis.png", bbox_inches="tight")
    plt.close()
    print(f"  saved: {FIGS / 'fig1_roc_curves_cbis.png'}")


# ─── Figure 2: Cross-Population Heatmap ──────────────────────────────────────
def fig2_cross_pop_heatmap():
    print("[Mossiinaja] Figure 2: Cross-population AUC heatmap...")
    models = ["ResNet-50", "Mammo-CLIP B5", "Mammo-FM", "DINOv2-B14"]
    datasets = ["CBIS\n(USA)", "CMMD\n(China)", "DMID\n(India)", "MIAS\n(UK)"]
    matrix = np.array([
        [0.867, 0.568, 0.547, 0.630],
        [0.847, 0.612, 0.644, 0.669],
        [0.846, 0.561, 0.612, 0.681],
        [0.813, 0.504, 0.565, 0.618],
    ])

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(matrix, cmap="RdYlGn", vmin=0.45, vmax=0.90, aspect="auto")
    ax.set_xticks(range(len(datasets)))
    ax.set_xticklabels(datasets)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models)
    for i in range(len(models)):
        for j in range(len(datasets)):
            v = matrix[i, j]
            txt_col = "white" if v < 0.60 or v > 0.85 else "black"
            ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                    color=txt_col, fontweight="bold", fontsize=11)
    ax.set_title("AUC Across Source (CBIS-DDSM Training) and Transfer Targets")
    ax.set_xlabel("Evaluation Dataset")
    ax.set_ylabel("Model")
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("AUC", rotation=270, labelpad=18)
    plt.tight_layout()
    plt.savefig(FIGS / "fig2_cross_pop_heatmap.png", bbox_inches="tight")
    plt.close()
    print(f"  saved: {FIGS / 'fig2_cross_pop_heatmap.png'}")


# ─── Figure 3: Calibration reliability diagrams ──────────────────────────────
def reliability_curve(y, s, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    centers = (bins[:-1] + bins[1:]) / 2
    obs = np.full(n_bins, np.nan)
    pred = np.full(n_bins, np.nan)
    for i in range(n_bins):
        mask = (s >= bins[i]) & (s < bins[i + 1] if i < n_bins - 1 else s <= bins[i + 1])
        if mask.sum() > 0:
            obs[i] = y[mask].mean()
            pred[i] = s[mask].mean()
    return centers, pred, obs


def fig3_calibration():
    print("[Mossiinaja] Figure 3: Calibration reliability diagrams...")
    configs = {
        "ResNet-50": (["cbis_resnet50_aug_s42_e10", "cbis_resnet50_aug_s7_e10",
                       "cbis_resnet50_aug_s123_e10"], "#1f77b4"),
        "Mammo-CLIP B5": (["cbis_mammoclip_b5_aug_s42_e10", "cbis_mammoclip_b5_aug_s7_e10",
                           "cbis_mammoclip_b5_aug_s123_e10"], "#ff7f0e"),
        "Mammo-FM": (["cbis_mammofm_bman_aug_s42_e10", "cbis_mammofm_bman_aug_s7_e10",
                      "cbis_mammofm_bman_aug_s123_e10"], "#2ca02c"),
        "DINOv2-B14": (["cbis_dinov2_b14_lr1e5_aug_s42_e10", "cbis_dinov2_b14_lr1e5_aug_s7_e10",
                        "cbis_dinov2_b14_lr1e5_aug_s123_e10"], "#d62728"),
    }

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    titles = ["CBIS-DDSM (in-distribution)", "CMMD (transfer, China)"]
    subdirs = ["eval", "cross_eval"]

    for ax, title, sub in zip(axes, titles, subdirs):
        ax.plot([0, 1], [0, 1], "k:", lw=0.8, alpha=0.5, label="Perfect calibration")
        for name, (runs, color) in configs.items():
            y, s = load_stacked(runs, subdir=sub)
            if y is None:
                continue
            _, pred, obs = reliability_curve(y, s, n_bins=10)
            mask = ~np.isnan(obs)
            ax.plot(pred[mask], obs[mask], "o-", color=color, lw=1.6,
                    markersize=5, label=name)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1])
        ax.set_xlabel("Predicted probability")
        ax.set_ylabel("Observed frequency of positive class")
        ax.set_title(title)
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(FIGS / "fig3_calibration_diagram.png", bbox_inches="tight")
    plt.close()
    print(f"  saved: {FIGS / 'fig3_calibration_diagram.png'}")


# ─── Figure 4: Per-density subgroup AUC ──────────────────────────────────────
def fig4_per_density():
    print("[Mossiinaja] Figure 4: Per-density subgroup AUC...")
    models = ["ResNet-50", "Mammo-CLIP B5", "Mammo-FM", "DINOv2-B14"]
    densities = ["D1\n(fatty)\nn=100", "D2\n(scattered)\nn=264",
                 "D3\n(hetero. dense)\nn=210", "D4\n(extr. dense)\nn=140"]
    data = np.array([
        [0.912, 0.876, 0.860, 0.842],
        [0.874, 0.879, 0.821, 0.803],
        [0.836, 0.871, 0.812, 0.870],
        [0.869, 0.847, 0.780, 0.755],
    ])
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    x = np.arange(len(densities))
    w = 0.20
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for i, (m, c) in enumerate(zip(models, colors)):
        offset = (i - 1.5) * w
        bars = ax.bar(x + offset, data[i], w, label=m, color=c, edgecolor="black", lw=0.5)
        for j, bar in enumerate(bars):
            ax.text(bar.get_x() + w / 2, bar.get_height() + 0.005,
                    f"{data[i, j]:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(densities)
    ax.set_ylabel("AUC")
    ax.set_xlabel("BI-RADS Density Category")
    ax.set_title("Per-Density Subgroup AUC on CBIS-DDSM Validation\n"
                 "(Mammo-FM exceeds ResNet-50 in extremely dense tissue, D4)")
    ax.legend(loc="lower left", fontsize=9)
    ax.set_ylim([0.70, 0.96])
    ax.grid(axis="y", alpha=0.3)
    # Highlight D4 Mammo-FM advantage
    ax.annotate("Mammo-FM > ResNet-50\n(+0.028)", xy=(3.2, 0.870), xytext=(3.5, 0.92),
                arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.2),
                fontsize=8.5, color="#2ca02c", fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGS / "fig4_per_density_bars.png", bbox_inches="tight")
    plt.close()
    print(f"  saved: {FIGS / 'fig4_per_density_bars.png'}")


# ─── Figure 5: AUC drop summary ──────────────────────────────────────────────
def fig5_auc_drop():
    print("[Mossiinaja] Figure 5: AUC drop at transfer...")
    models = ["ResNet-50", "Mammo-CLIP B5", "Mammo-FM", "DINOv2-B14"]
    targets = ["CMMD\n(China)", "DMID\n(India)", "MIAS\n(UK)"]
    drops = np.array([
        [-0.299, -0.320, -0.236],
        [-0.235, -0.203, -0.178],
        [-0.286, -0.234, -0.165],
        [-0.309, -0.248, -0.195],
    ])
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    x = np.arange(len(targets))
    w = 0.20
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (m, c) in enumerate(zip(models, colors)):
        offset = (i - 1.5) * w
        bars = ax.bar(x + offset, drops[i], w, label=m, color=c, edgecolor="black", lw=0.5)
        for j, bar in enumerate(bars):
            ax.text(bar.get_x() + w / 2, bar.get_height() - 0.012,
                    f"{drops[i, j]:+.3f}", ha="center", va="top", fontsize=7.5,
                    color="white", fontweight="bold")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(targets)
    ax.set_ylabel("AUC change vs CBIS-DDSM in-distribution")
    ax.set_xlabel("Transfer Target Population")
    ax.set_title("Cross-Population Generalization Gap\n"
                 "(every model loses 0.165 to 0.320 AUC at transfer)")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_ylim([-0.36, 0.02])
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGS / "fig5_auc_drop_summary.png", bbox_inches="tight")
    plt.close()
    print(f"  saved: {FIGS / 'fig5_auc_drop_summary.png'}")


if __name__ == "__main__":
    fig1_roc_curves()
    fig2_cross_pop_heatmap()
    fig3_calibration()
    fig4_per_density()
    fig5_auc_drop()
    print("\n[Mossiinaja] All 5 figures saved to:", FIGS)
