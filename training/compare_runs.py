"""Compare multiple finetune.py runs side-by-side.

Reads metrics.json from each run directory and produces:
  - A markdown summary table (best val_auc, best epoch, total epochs trained,
    overfit flag, time per epoch, peak GPU MB).
  - Two PNG plots: train loss curves and val AUC curves overlaid across runs.
  - Optional: writes a comparison.md file in the parent directory.

Usage:
    python training/compare_runs.py runs/cmmd_resnet50_pilot_seed42 \
                                    runs/cmmd_resnet50_e10_seed42 \
                                    runs/cmmd_mammoclip_b5_e5_seed42 \
                                    --out comparison_2026-04-30.md

Each run directory must contain metrics.json with this schema:
    {
      "best_auc": float,
      "best_epoch": int,
      "history": [
        {"epoch": int, "train_loss": float, "val_auc": float,
         "epoch_seconds": float, "cuda_mb": float},
        ...
      ]
    }

Owner: 🔬 Pod (Research Lead, BU3)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless / no display required
import matplotlib.pyplot as plt


def load_run(run_dir: Path) -> dict:
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        return {"name": run_dir.name, "error": f"no metrics.json at {metrics_path}"}
    with open(metrics_path) as f:
        m = json.load(f)
    return {
        "name": run_dir.name,
        "best_auc": m.get("best_auc"),
        "best_epoch": m.get("best_epoch"),
        "history": m.get("history", []),
    }


def overfit_flag(history: list) -> str:
    """Heuristic: best_epoch < 50% of total + train loss collapse > 0.3."""
    if not history:
        return "?"
    best = max(range(len(history)), key=lambda i: history[i]["val_auc"])
    if best < len(history) // 2 and len(history) >= 4:
        last_loss = history[-1]["train_loss"]
        best_loss = history[best]["train_loss"]
        if best_loss - last_loss > 0.3:
            return "🔴 strong"
        if best_loss - last_loss > 0.1:
            return "🟡 mild"
    return "🟢 ok"


def render_table(runs: list) -> str:
    lines = [
        "| Run | Best val_auc | Best epoch | Epochs trained | Overfit | Avg time / epoch | Peak GPU |",
        "|---|---:|---:|---:|---|---:|---:|",
    ]
    for r in runs:
        if "error" in r:
            lines.append(f"| {r['name']} | (load error) | | | | | |")
            continue
        h = r["history"]
        n_epochs = len(h)
        avg_t = sum(e["epoch_seconds"] for e in h) / max(n_epochs, 1)
        peak_gpu = max((e.get("cuda_mb") or 0) for e in h) if h else 0
        lines.append(
            f"| {r['name']} | {r['best_auc']:.4f} | {r['best_epoch']} | {n_epochs} | "
            f"{overfit_flag(h)} | {avg_t:.1f}s | {peak_gpu:.0f} MB |"
        )
    return "\n".join(lines)


def render_curves(runs: list, out_dir: Path) -> tuple[Path, Path]:
    loss_png = out_dir / "comparison_loss.png"
    auc_png = out_dir / "comparison_val_auc.png"

    fig, ax = plt.subplots(figsize=(9, 5))
    for r in runs:
        if "error" in r or not r["history"]:
            continue
        epochs = [e["epoch"] for e in r["history"]]
        losses = [e["train_loss"] for e in r["history"]]
        ax.plot(epochs, losses, marker="o", label=r["name"])
    ax.set_xlabel("epoch")
    ax.set_ylabel("train loss")
    ax.set_title("Train loss across runs")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(loss_png, dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for r in runs:
        if "error" in r or not r["history"]:
            continue
        epochs = [e["epoch"] for e in r["history"]]
        aucs = [e["val_auc"] for e in r["history"]]
        ax.plot(epochs, aucs, marker="o", label=r["name"])
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=0.8, label="random (0.5)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("val AUC")
    ax.set_title("Validation AUC across runs")
    ax.set_ylim(0.4, 1.0)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(auc_png, dpi=120)
    plt.close(fig)

    return loss_png, auc_png


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+", help="One or more run directories.")
    p.add_argument("--out", type=str, default="comparison.md", help="Output markdown path.")
    p.add_argument("--no-plots", action="store_true", help="Skip PNG generation.")
    args = p.parse_args()

    runs = [load_run(Path(d)) for d in args.run_dirs]
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    table = render_table(runs)
    print(table)

    plot_md = ""
    if not args.no_plots:
        loss_png, auc_png = render_curves(runs, out_path.parent)
        plot_md = (
            f"\n\n## Plots\n\n"
            f"![train loss]({loss_png.name})\n\n"
            f"![val AUC]({auc_png.name})\n"
        )
        print(f"\nplots: {loss_png}, {auc_png}")

    with open(out_path, "w") as f:
        f.write("# Run comparison\n\n")
        f.write("Generated by `training/compare_runs.py`. Owner: 🔬 Pod (Research Lead, BU3)\n\n")
        f.write(f"Runs analysed: {len(runs)}\n\n")
        f.write(table)
        f.write(plot_md)
    print(f"\nreport: {out_path}")


if __name__ == "__main__":
    sys.exit(main())
