# Mammography Foundation Model Benchmark — Cross-Population Generalization

Code repository accompanying the paper:

> **Mammography Foundation Models Do Not Generalize Across Populations: A Controlled Four-Country Benchmark of Five Backbones with Statistical Significance Testing and Density-Aware Loss Ablation.** Gabbualoy, S.; Phasukkit, P.; Tungjitkusolmun, S. KMITL, 2026. *Manuscript submitted to MDPI Diagnostics, Special Issue "Frontline of Breast Imaging".*

## What this codebase does

Fine-tunes five publicly released backbone architectures on mammography classification under a single shared protocol:

- ResNet-50 (ImageNet, torchvision)
- DINOv2-Base (Meta)
- RAD-DINO (Microsoft, chest X-ray pretraining)
- Mammo-CLIP B5 (Stanford / batmanLab, MICCAI 2024)
- Mammo-FM batmanlab (batmanLab, 2025)

Then evaluates all trained models on three external transfer cohorts (China / India / UK) and reports per-population, per-density, and calibration metrics.

The repository also includes:
- A density-aware focal loss ablation across three auxiliary weights (cross-entropy baseline + DAF at w ∈ {0.1, 0.3, 0.5})
- Auxiliary 4-class BI-RADS density classifier (used to assign density bins to cohorts that do not ship native labels)
- Full statistical analysis stack: DeLong 95% CI, paired DeLong z-test, Benjamini-Hochberg FDR, Brier score, ECE, sensitivity at fixed specificity, temperature scaling
- Six publication-ready figures (ROC, cross-population heatmap, calibration diagrams, per-density bars, AUC-drop summary, dataset samples)
- MDPI Diagnostics manuscript builder (python-docx based, preserves all 15 official MDPI paragraph styles)

## Datasets

This repository **does not** ship the data. Download the public datasets yourself and place them under your local `data/raw/` directory:

| Dataset | Country | Source | Cases (val) | License |
|---|---|---|---|---|
| CBIS-DDSM | USA | TCIA: https://www.cancerimagingarchive.net/collection/cbis-ddsm/ | 714 (3,103 total) | CC BY 3.0 |
| CMMD | China | TCIA: https://www.cancerimagingarchive.net/collection/cmmd/ | 1,032 | CC BY 4.0 |
| DMID | India | https://figshare.com/articles/dataset/_b_Digital_mammography_Dataset_for_Breast_Cancer_Diagnosis_Research_DMID_with_Breast_Mass_Segmentation_Analysis_b_b_b_/24522883 | 509 | CC BY 4.0 |
| MIAS | UK | http://peipa.essex.ac.uk/info/mias.html | 322 | Research-only |

For TCIA datasets, install the NBIA Data Retriever and open the `.tcia` manifest file. DMID downloads as a single ZIP from Figshare. MIAS is a small archive available directly from Essex.

CBIS-DDSM is the only training source. CMMD, DMID, and MIAS are held-out transfer evaluation targets only — never seen during training or hyperparameter tuning.

## Pretrained weights

The five backbones load from public sources. Default search paths match `pretrained_weights/<org>__<model>/`:

- ResNet-50: torchvision `IMAGENET1K_V2` (built-in)
- DINOv2-Base: `facebook/dinov2-base` (HuggingFace)
- RAD-DINO: `microsoft/rad-dino` (HuggingFace)
- Mammo-CLIP B5: `shawn24/Mammo-CLIP` (HuggingFace)
- Mammo-FM batmanlab: `batmanLab/Mammo-FM` (HuggingFace)

The Mammo-CLIP and Mammo-FM loaders unwrap raw PyTorch `.tar` checkpoints into a 3-channel image encoder and drop the upstream CLIP pool and projection heads. See `mammo_clip_loader.py` and `mammo_fm_loader.py`.

## Repository structure

```
training/
├── preprocessing.py              DICOM read, breast-region crop, 518×518 resize.
├── datasets.py                   Unified MammographyDataset across 4 cohorts.
├── losses.py                     StandardFocalLoss, DensityAwareFocalLoss.
├── stats_utils.py                DeLong CI, BCa bootstrap, BH-FDR, ECE, sens@spec.
├── test_stats_utils.py           pytest suite (33/33 pass).
├── finetune.py                   5-backbone fine-tuning entrypoint, MPS-aware.
├── eval.py                       Metric-only evaluation.
├── eval_with_predictions.py      Per-image prediction CSV writer (for DeLong).
├── density_classifier.py         4-class BI-RADS density classifier (auxiliary).
├── mammo_clip_loader.py          lukemelas-based Mammo-CLIP loader.
├── mammo_fm_loader.py            lukemelas-based Mammo-FM loader.
├── linear_probe.py               Frozen-backbone linear probe (DINOv2 rescue).
│
├── compute_results.py            Aggregate metrics across runs (CBIS + transfer).
├── paired_delong_test.py         Paired DeLong + BH-FDR vs ResNet-50 baseline.
├── aggregate_stats.py            Multi-seed mean ± SD across {42, 7, 123}.
│
├── make_figures.py               Generate Fig 1-5 from val_predictions.csv.
├── make_dataset_samples.py       Generate Fig 0 (representative mammograms).
├── build_mdpi_manuscript.py      Populate MDPI Diagnostics .dotx template.
│
├── _run_cross_eval.bat           Server-side launcher: 18 CBIS↔CMMD evals.
├── _run_dmid_mias_eval.bat       Server-side launcher: 32 DMID + MIAS evals.
└── configs/                      Hydra-style ablation YAMLs.

figures/                          6 publication figures (PNG, 300 dpi).
results_*.json / results_*.md     Auto-generated metrics outputs.
```

## Quick start

Smoke test (synthetic data, no downloads required):

```bash
cd training
python finetune.py --backbone smoke --smoke_test --epochs 1 --batch_size 4 \
    --output_dir /tmp/finetune_smoke
```

Statistical utilities tests:

```bash
python -m pytest test_stats_utils.py -v
```

Multi-seed ResNet-50 baseline on CBIS-DDSM (after downloading data):

```bash
python finetune.py --backbone resnet50 --augment light --epochs 10 \
    --batch_size 32 --seed 42 --output_dir runs/cbis_resnet50_aug_s42_e10
# Repeat for seed=7 and seed=123 to reproduce 0.867 ± 0.006 SD
```

Cross-population transfer evaluation:

```bash
python eval_with_predictions.py --checkpoint runs/cbis_resnet50_aug_s42_e10/best.pt \
    --val_csv data/processed/cmmd_val.csv \
    --output_dir runs/cbis_resnet50_aug_s42_e10/cross_eval
```

End-to-end results aggregation (after all runs):

```bash
python compute_results.py --mode all --n_resamples 1000
python paired_delong_test.py
python make_figures.py
python make_dataset_samples.py
```

## Key results (paper v4)

In-distribution AUC on CBIS-DDSM (n=714 validation, mean ± SD across 3 seeds):

| Model | AUC | Sens@95%Spec | ECE |
|---|---|---|---|
| **ResNet-50** | **0.867 ± 0.006** | **0.465** | **0.055** |
| Mammo-CLIP B5 | 0.847 ± 0.007 | 0.413 | 0.105 |
| Mammo-FM | 0.846 ± 0.006 | 0.414 | 0.096 |
| DINOv2-B14 | 0.813 ± 0.028 | 0.310 | 0.083 |
| Rad-DINO | 0.703 ± 0.047 | 0.140 | 0.060 |

Cross-population transfer (mean AUC drop ± SD):

| Model | CBIS→CMMD | CBIS→DMID | CBIS→MIAS |
|---|---|---|---|
| ResNet-50 | 0.568 (Δ−0.299) | 0.547 (Δ−0.320) | 0.630 (Δ−0.236) |
| Mammo-CLIP B5 | 0.612 (Δ−0.235) | 0.644 (Δ−0.203) | 0.669 (Δ−0.178) |
| Mammo-FM | 0.561 (Δ−0.286) | 0.612 (Δ−0.234) | 0.681 (Δ−0.165) |
| DINOv2-B14 | 0.504 (Δ−0.309) | 0.565 (Δ−0.248) | 0.618 (Δ−0.195) |

Mammo-FM exceeds ResNet-50 in the extremely dense subgroup on CBIS (D4, AUC 0.870 vs 0.842), the only cell where domain-specific pretraining showed a directional advantage.

All paired DeLong comparisons against ResNet-50 baseline survive Benjamini-Hochberg FDR correction at α = 0.05 (see `results_paired_delong.md`).

## Compute

Trained on a single RTX 5070 Ti (16 GB GDDR7, sm_120 Blackwell, CUDA 12.8, PyTorch nightly cu128). No distributed training was used. Apple Silicon MPS is supported for local development and smoke tests but not for full training runs.

Approximate wall-clock cost on one RTX 5070 Ti:
- Per-backbone fine-tune (10 epochs, batch 16-32, CBIS 3,101 train images, .npy cache): 9-25 minutes
- 5 backbones × 3 seeds = 15 runs ≈ 4-5 hours
- DAF ablation (3 weights × 3 seeds = 9 runs): ~3 hours
- Cross-population evaluation (12 transfer cells × 3 seeds = 36 evals): ~1 hour

## Statistical analysis stack

`stats_utils.py` implements:

- DeLong CI for single AUC (Sun and Xu 2014, midrank fast algorithm)
- Paired DeLong z-test for AUC differences
- BCa bootstrap with bias correction and acceleration
- Benjamini-Hochberg FDR for multi-comparison correction
- Brier score and ECE with bootstrap CIs
- Sensitivity at fixed specificity (90% and 95% operating points)
- Pairwise McNemar test with continuity correction

All 33 unit tests pass against synthetic data and sklearn references.

## Citation

A peer-reviewed paper is in preparation. Citation will be updated when the paper is accepted. For now, please cite this repository directly:

```
Gabbualoy, S., Phasukkit, P., Tungjitkusolmun, S. (2026).
Mammography Foundation Models Do Not Generalize Across Populations:
A Controlled Four-Country Benchmark.
https://github.com/sommossgl/paper-03-density-aware-mammography
```

## License

MIT (see LICENSE).

## Contact

KMITL (King Mongkut's Institute of Technology Ladkrabang) and SompenTech Co., Ltd. For collaboration inquiries, open a GitHub issue or contact the corresponding author at pattarapong.ph@kmitl.ac.th.
