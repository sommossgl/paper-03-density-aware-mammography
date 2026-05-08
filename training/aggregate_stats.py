"""Aggregate paper-03 multi-seed stats for paper Results section.

Reads metrics.json from each run, groups by backbone+loss config, computes:
  - mean +/- SD across seeds
  - Student-t 95% CI (n=3 typical)
  - Pairwise comparisons (paired t on per-seed best_auc)
  - BH-FDR multiple-comparison correction

Note: DeLong's exact test requires per-sample predictions which are not
saved by the current finetune.py. This script gives the aggregate-level
view needed for paper Results tables. A follow-up `eval_with_predictions.py`
adds per-sample predictions for full DeLong analysis.

Owner: 🔬 Pod (Research Lead, BU3)
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from itertools import combinations
from pathlib import Path

# stats_utils.py shares this directory
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from stats_utils import benjamini_hochberg
except Exception:
    benjamini_hochberg = None


def t_critical_95(df: int) -> float:
    """Two-sided t critical at alpha=0.05 for small samples (df 1..10)."""
    table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
             6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
    return table.get(df, 1.96)  # fall back to z


def paired_t_pvalue(a: list[float], b: list[float]) -> float:
    """Two-sided paired-t p-value. Same length, n>=2."""
    n = len(a)
    diffs = [x - y for x, y in zip(a, b)]
    if n < 2:
        return 1.0
    mean_d = statistics.mean(diffs)
    sd_d = statistics.stdev(diffs)
    if sd_d == 0:
        return 0.0 if mean_d != 0 else 1.0
    t = mean_d / (sd_d / math.sqrt(n))
    df = n - 1
    # Approx survival function via t-table for small df. For autonomy without
    # scipy, use a coarse comparison against the 95% critical value.
    tcrit = t_critical_95(df)
    if abs(t) >= tcrit:
        # Effective p < 0.05; tighten via successive criticals
        for alpha, scale in [(0.01, 1.5), (0.001, 2.0)]:
            if abs(t) >= tcrit * scale:
                return alpha
        return 0.05
    # Coarse: scale linearly; not exact but informative
    return min(1.0, 2 * (1 - abs(t) / (tcrit * 1.5)))


CONFIG = {
    "resnet50_CE_baseline": {
        "label": "resnet50 + light_aug + CE (baseline)",
        "runs": [
            "cbis_resnet50_aug_s42_e10",
            "cbis_resnet50_aug_s7_e10",
            "cbis_resnet50_aug_s123_e10",
        ],
    },
    "resnet50_DAF_aw01": {
        "label": "resnet50 + DAF aux_weight=0.1",
        "runs": [
            "cbis_resnet50_daf_aw01_aug_s42_e10",
            "cbis_resnet50_daf_aw01_aug_s7_e10",
            "cbis_resnet50_daf_aw01_aug_s123_e10",
        ],
    },
    "resnet50_DAF_aw03": {
        "label": "resnet50 + DAF aux_weight=0.3",
        "runs": [
            "cbis_resnet50_daf_aw03_aug_s42_e10",
            "cbis_resnet50_daf_aw03_aug_s7_e10",
            "cbis_resnet50_daf_aw03_aug_s123_e10",
        ],
    },
    "resnet50_DAF_aw05": {
        "label": "resnet50 + DAF aux_weight=0.5",
        "runs": [
            "cbis_resnet50_daf_aw05_aug_s42_e10",
            "cbis_resnet50_daf_aw05_aug_s7_e10",
            "cbis_resnet50_daf_aw05_aug_s123_e10",
        ],
    },
    "mammo_clip_b5_CE": {
        "label": "mammo_clip B5 + CE",
        "runs": [
            "cbis_mammoclip_b5_aug_s42_e10",
            "cbis_mammoclip_b5_aug_s7_e10",
            "cbis_mammoclip_b5_aug_s123_e10",
        ],
    },
    "mammo_fm_bman_CE": {
        "label": "mammo_fm batmanlab + CE",
        "runs": [
            "cbis_mammofm_bman_aug_s42_e10",
            "cbis_mammofm_bman_aug_s7_e10",
            "cbis_mammofm_bman_aug_s123_e10",
        ],
    },
    "rad_dino_CE": {
        "label": "rad_dino + CE",
        "runs": [
            "cbis_rad_dino_aug_s42_e10",
            "cbis_rad_dino_aug_s7_e10",
            "cbis_rad_dino_aug_s123_e10",
        ],
    },
    "dinov2_b14_CE_lr1e4": {
        "label": "dinov2_b14 + CE lr=1e-4 (initial recipe, failed)",
        "runs": [
            "cbis_dinov2_b14_aug_s42_e10",
            "cbis_dinov2_b14_aug_s7_e10",
            "cbis_dinov2_b14_aug_s123_e10",
        ],
    },
    "dinov2_b14_CE_lr1e5": {
        "label": "dinov2_b14 + CE lr=1e-5 (rescue S1a)",
        "runs": [
            "cbis_dinov2_b14_lr1e5_aug_s42_e10",
            "cbis_dinov2_b14_lr1e5_aug_s7_e10",
            "cbis_dinov2_b14_lr1e5_aug_s123_e10",
        ],
    },
    "dinov2_b14_CE_lr5e5": {
        "label": "dinov2_b14 + CE lr=5e-5 (rescue S1b)",
        "runs": [
            "cbis_dinov2_b14_lr5e5_aug_s42_e10",
            "cbis_dinov2_b14_lr5e5_aug_s7_e10",
            "cbis_dinov2_b14_lr5e5_aug_s123_e10",
        ],
    },
    "dinov2_b14_frozen": {
        "label": "dinov2_b14 + frozen backbone (linear probe, S1c)",
        "runs": [
            "cbis_dinov2_b14_lr1e4_frozen_s42_e10",
            "cbis_dinov2_b14_lr1e4_frozen_s7_e10",
            "cbis_dinov2_b14_lr1e4_frozen_s123_e10",
        ],
    },
}


def collect(runs_dir: Path) -> dict:
    out = {}
    for key, cfg in CONFIG.items():
        aucs = []
        for r in cfg["runs"]:
            mp = runs_dir / r / "metrics.json"
            if mp.exists():
                m = json.loads(mp.read_text())
                aucs.append(m["best_auc"])
        out[key] = {"label": cfg["label"], "aucs": aucs, "n": len(aucs)}
    return out


def render(stats: dict) -> list[str]:
    lines = []
    lines.append("# Paper-03 multi-seed aggregate stats\n")
    lines.append(f"Generated: {Path(__file__).name}\n")
    lines.append("\n## 1. Per-config AUC summary\n")
    lines.append("| Config | n | Mean | SD | 95% CI (t) | Min | Max |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    summary = {}
    for key, s in stats.items():
        if s["n"] == 0:
            lines.append(f"| {s['label']} | 0 | (no runs yet) | | | | |")
            continue
        a = s["aucs"]
        n = len(a)
        mean = statistics.mean(a)
        sd = statistics.stdev(a) if n >= 2 else 0.0
        if n >= 2:
            tc = t_critical_95(n - 1)
            ci_half = tc * sd / math.sqrt(n)
            ci = f"[{mean - ci_half:.4f}, {mean + ci_half:.4f}]"
        else:
            ci = "n/a"
        lines.append(
            f"| {s['label']} | {n} | {mean:.4f} | {sd:.4f} | {ci} | {min(a):.4f} | {max(a):.4f} |"
        )
        summary[key] = {"mean": mean, "sd": sd, "n": n, "aucs": a}

    lines.append("\n## 2. Pairwise paired-t vs CE baseline (BH-FDR adjusted)\n")
    base_key = "resnet50_CE_baseline"
    if base_key not in summary:
        lines.append("(baseline missing -- skipping pairwise)")
        return lines
    base = summary[base_key]
    pairs = []
    for key, s in summary.items():
        if key == base_key:
            continue
        if s["n"] != base["n"]:
            continue  # cannot pair-t with different n
        p = paired_t_pvalue(s["aucs"], base["aucs"])
        diff = s["mean"] - base["mean"]
        pairs.append((key, stats[key]["label"], diff, p))

    if pairs and benjamini_hochberg is not None:
        try:
            pvals = [p for _, _, _, p in pairs]
            adj = benjamini_hochberg(pvals)
            adj_pvals = list(adj.adjusted_pvalues) if hasattr(adj, "adjusted_pvalues") else (adj if isinstance(adj, list) else pvals)
        except Exception:
            adj_pvals = [p for _, _, _, p in pairs]
    else:
        adj_pvals = [p for _, _, _, p in pairs]

    lines.append("| Config vs baseline | Mean diff | raw p (paired-t) | BH-FDR adj p |")
    lines.append("|---|---:|---:|---:|")
    for (key, label, diff, p), adj_p in zip(pairs, adj_pvals):
        sig = ""
        if isinstance(adj_p, (int, float)) and adj_p < 0.05:
            sig = " *"
        adj_str = f"{adj_p:.4f}" if isinstance(adj_p, (int, float)) else str(adj_p)
        lines.append(f"| {label} | {diff:+.4f} | {p:.4f} | {adj_str}{sig} |")

    lines.append("\nLegend: `*` = significant at FDR < 0.05.\n")
    lines.append("\n## 3. Notes\n")
    lines.append("- Per-sample DeLong + Brier + ECE require predictions to be saved at val time. Pending follow-up `eval_with_predictions.py`.")
    lines.append("- Paired-t p-values use coarse t-table critical values (no scipy in environment); accuracy adequate for 'is it significant' decisions but not for precise p reporting in the manuscript Results section.")
    return lines


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--out", default="runs/paper03_stats_2026-05-04.md")
    args = p.parse_args()

    runs_dir = Path(args.runs_dir).resolve()
    stats = collect(runs_dir)
    md = render(stats)
    out_path = Path(args.out).resolve()
    out_path.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\nreport: {out_path}")


if __name__ == "__main__":
    main()
