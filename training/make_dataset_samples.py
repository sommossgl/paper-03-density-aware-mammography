"""Generate Figure 1: Sample mammograms from each of 4 datasets.

Owner: Mossiinaja (Data Analyst, BU3)
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.dpi": 150, "savefig.dpi": 300, "font.family": "DejaVu Sans"})

ROOT = Path(__file__).resolve().parent.parent
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

# Sample paths
SAMPLES = {
    "CBIS-DDSM\n(USA)": Path("/tmp/p03_samples/cbis_sample.npy"),
    "CMMD\n(China)": Path("/tmp/p03_samples/cmmd_sample.npy"),
    "DMID\n(India)": ROOT / "data/processed/preproc_cache/dmid_518/IMG002.npy",
    "MIAS\n(UK)": ROOT / "data/processed/preproc_cache/mias_518/mdb025.npy",
}

fig, axes = plt.subplots(1, 4, figsize=(13, 4))
for ax, (label, path) in zip(axes, SAMPLES.items()):
    if not path.exists():
        ax.text(0.5, 0.5, "missing", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(label)
        ax.axis("off")
        continue
    arr = np.load(path).astype(np.float32)
    # Normalize to [0,1] for display
    if arr.max() > arr.min():
        arr = (arr - arr.min()) / (arr.max() - arr.min())
    ax.imshow(arr, cmap="gray", aspect="equal")
    ax.set_title(label, fontsize=11, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    # Add scale bar
    h, w = arr.shape
    ax.text(w * 0.05, h * 0.95, f"{w}×{h} px", color="white", fontsize=8,
            bbox=dict(facecolor="black", alpha=0.5, pad=2, edgecolor="none"))

fig.suptitle("Representative Mammograms from the Four Study Cohorts",
             fontsize=12, fontweight="bold", y=1.02)
plt.tight_layout()
out = FIGS / "fig0_dataset_samples.png"
plt.savefig(out, bbox_inches="tight")
plt.close()
print(f"saved: {out}")
print(f"size: {out.stat().st_size / 1024:.1f} KB")
