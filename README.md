# Density-Aware Mammography Foundation Model Benchmark

Code repository for SompenTech BU3 paper-03. Benchmarks public foundation
models on mammography with a density-aware focal loss and cross-population
validation.

## What this codebase does

Fine-tunes 5 publicly released foundation models on mammography classification:

- ResNet-50 (ImageNet, torchvision)
- DINOv2-Base (Meta)
- RAD-DINO (Microsoft, chest X-ray)
- Mammo-CLIP B2 / B5 (Stanford / batmanLab, MICCAI 2024)
- Mammo-FM batmanlab / ASU (batmanLab, 2025)

It supports three loss variants (cross-entropy, focal, density-aware focal),
six controlled ablations (A1 through A6), a cross-population transfer matrix,
and a full statistical analysis stack (DeLong CI, BCa bootstrap,
Benjamini-Hochberg FDR, Brier score, ECE, sensitivity at fixed specificity).

## Datasets

This repository **does not** ship the data. Download the public datasets
yourself and place them under your local `data/raw/` directory:

| Dataset | Source | Cases | Format | License |
|---|---|---|---|---|
| CBIS-DDSM | TCIA: https://www.cancerimagingarchive.net/collection/cbis-ddsm/ | 3,103 (1,566 patients) | DICOM | CC BY 3.0 |
| CMMD (Chinese Mammography Database) | TCIA: https://www.cancerimagingarchive.net/collection/cmmd/ | 1,775 patients | DICOM | CC BY 4.0 |
| RSNA Screening Mammography 2023 | Kaggle: https://www.kaggle.com/competitions/rsna-breast-cancer-detection (or HF mirror: shawn24/RSNA-Breast-Cancer-detection-from-mammograms-PNG, CC BY 4.0) | ~54K images (use ~15K stratified subset) | DICOM (Kaggle) or PNG (HF) | Competition terms / CC BY 4.0 |
| INbreast (optional) | Email request to medicalresearch@inegi.up.pt | 115 cases | DICOM | Research-only |

For TCIA datasets, install the NBIA Data Retriever and open the `.tcia`
manifest file. For Kaggle, install `kaggle` CLI and accept competition rules
first. For the HF RSNA mirror, use `huggingface_hub.hf_hub_download`.

## Pretrained weights

The 5 foundation models are loaded from public sources. Default search paths
match `pretrained_weights/<org>__<model>/`. The Mammo-CLIP and Mammo-FM
loaders pull from HuggingFace `shawn24/Mammo-CLIP` and `batmanLab/Mammo-FM`
respectively. RAD-DINO is at `microsoft/rad-dino`. DINOv2-Base is at
`facebook/dinov2-base`. ResNet-50 ships with torchvision.

## Repository structure

```
training/
├── preprocessing.py             DICOM read, breast-region crop, resize, CLAHE.
├── datasets.py                  Unified MammographyDataset across 3 cohorts.
├── losses.py                    StandardFocalLoss, DensityAwareFocalLoss.
├── stats_utils.py               DeLong CI, BCa bootstrap, BH-FDR, ECE, etc.
├── test_stats_utils.py          pytest suite, 33/33 pass.
├── density_classifier.py        4-class BI-RADS density classifier (M2 aux).
├── density_classifier_README.md
├── finetune.py                  6-backbone fine-tuning entrypoint, MPS-aware.
├── mammo_clip_loader.py         lukemelas-based Mammo-CLIP loader.
├── mammo_clip_loader_README.md
├── mammo_fm_loader.py           lukemelas-based Mammo-FM loader.
├── mammo_fm_loader_README.md
└── configs/                     Hydra-style ablation YAMLs.
    ├── base.yaml
    ├── a1_backbones.yaml
    ├── a2_loss.yaml
    ├── a3_aux_weight.yaml
    ├── a4_resolution.yaml
    ├── a5_mass_calc.yaml
    ├── a6_pretrain_domain.yaml
    ├── cross_population.yaml
    ├── dispatch.py              Emits python finetune.py ... commands.
    └── README.md
```

## Setup

Tested on macOS (Apple Silicon) and Linux with CUDA. Python 3.10+.

```bash
pip install torch torchvision transformers timm
pip install pydicom opencv-python pandas openpyxl
pip install efficientnet-pytorch omegaconf
pip install tensorboard pytest scikit-learn
pip install huggingface_hub kaggle
```

## Quick start

Smoke test (synthetic data, no downloads required):

```bash
cd training
python finetune.py --backbone smoke --smoke_test --epochs 1 --batch_size 4 \
    --output_dir /tmp/finetune_smoke
```

Real backbone smoke test (requires foundation model weights cached locally):

```bash
python mammo_clip_loader.py    # Loads B2 + B5, runs forward pass.
python mammo_fm_loader.py      # Loads batmanlab + ASU variants.
```

Statistical utilities tests:

```bash
python -m pytest test_stats_utils.py -v
```

Ablation dispatch (A1 backbone benchmark example):

```bash
python configs/dispatch.py --config configs/a1_backbones.yaml --print
```

## Statistical analysis stack

`stats_utils.py` implements:

- DeLong CI for single AUC (Sun and Xu 2014, midrank fast algorithm)
- DeLong paired test for AUC differences
- BCa bootstrap with bias correction and acceleration
- Benjamini-Hochberg FDR for the 288-cell subgroup table
- Holm-Bonferroni FWER for pairwise H1 contrasts
- Brier score and ECE with bootstrap CIs
- Sensitivity at fixed specificity (90 percent and 95 percent operating points)
- Pairwise McNemar test with continuity correction

All 33 unit tests pass against synthetic data and sklearn references.

## Compute

Local development on Apple Silicon uses MPS automatically (`get_device()`
returns `mps` when CUDA is unavailable but MPS is built). The cloud burst
plan targets 4 x A100 80 GB for ablation sweeps; total 186 runs, ~238
single-A100 hours, approximately 60 cluster hours when running 4-way
parallel.

## Citation

A peer-reviewed paper is in preparation. Citation will be updated when the
paper is accepted. For now, please cite this repository directly:

```
SompenTech Co., Ltd. (2026). Density-Aware Mammography Foundation Model
Benchmark. https://github.com/sommossgl/paper-03-density-aware-mammography
```

## License

MIT (see LICENSE).

## Contact

SompenTech Co., Ltd. + KMITL (King Mongkut's Institute of Technology
Ladkrabang). For collaboration inquiries, open a GitHub issue or contact
the corresponding author.
