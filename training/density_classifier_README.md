# Density Classifier (paper-03 auxiliary task)

> Owner: Mossiinaja (Data Analyst, BU3) | Milestone: M2 deliverable | Addresses: review point C1 (CMMD missing density labels)

---

## Why we need this

CMMD ships no per-image BI-RADS density label in its metadata (only ID1, LeftRight, Age, abnormality, classification, subtype). The paper-03 hypothesis H2 (density-aware focal loss benefit) and the per-density subgroup tables in the cross-population transfer matrix both need a density tag for every CMMD case. CBIS-DDSM, in contrast, carries BI-RADS 1 through 4 in every description CSV.

The workaround follows research_proposal_v3.md §5 and methods_v1.md §3.5: train a 4-class density classifier on CBIS-DDSM, apply it to CMMD, validate on a 100-case CMMD subset that a KMITL Faculty of Medicine radiologist co-author relabels. Cohen's quadratic-weighted kappa must clear 0.7 before any CMMD per-density number is reported as primary; cells that fail the gate are reported as exploratory only.

This module is the entry point Mossiinaja owns end to end.

---

## How to use

Three sub-commands, all driven by `density_classifier.py`.

### 1. Train on CBIS-DDSM

```
python density_classifier.py train \
    --cbis_csv_dir paper-03/data/raw/cbis-ddsm/ \
    --cbis_image_dir paper-03/data/raw/cbis-ddsm/images/ \
    --output_dir paper-03/training/density_ckpts/ \
    --epochs 30
```

Outputs:
- `paper-03/training/density_ckpts/best.pt` (weights + class weights + config)
- `paper-03/training/density_ckpts/training_summary.json` (metrics + confusion matrix)
- `paper-03/training/density_ckpts/training_log.txt` (per-epoch log)

### 2. Predict CMMD density

```
python density_classifier.py predict \
    --checkpoint paper-03/training/density_ckpts/best.pt \
    --cmmd_image_dir paper-03/data/raw/cmmd/images/ \
    --output_csv paper-03/data/processed/cmmd_density_predictions.csv
```

Output CSV columns: `patient_id, image_path, predicted_density (1..4), confidence, prob_d1..prob_d4`.

### 3. Validate against radiologist relabels

```
python density_classifier.py validate \
    --predictions paper-03/data/processed/cmmd_density_predictions.csv \
    --ground_truth_csv path/to/100_case_radiologist_relabel.csv \
    --output_metrics paper-03/data/processed/density_classifier_kappa.md
```

The ground-truth CSV must contain a merge key (`patient_id` or `ID1` or `image_path`) and a density column (`radiologist_density`, `density`, `BI-RADS`, or `birads_density`). The output is a Markdown report with unweighted, linear, and quadratic kappa; a 4x4 confusion matrix; and a per-class precision/recall/F1 table.

### Smoke test (no DICOM tree required)

```
python density_classifier.py train --smoke_test
```

Runs on 100 synthetic rows for 2 epochs. Completes in roughly 5 minutes on CPU. Useful for CI and for verifying the pipeline before pulling the full ~1.5 TB CBIS-DDSM image set onto a node.

### Forward-pass unit test

```
python density_classifier.py
```

Calls the in-file `_self_test()` which builds the model, runs a 2x3x224x224 random tensor through it, and asserts the output shape is `(2, 4)`. Also checks the inverse-frequency class weights and the patient-disjoint split logic.

---

## Training details (defaults)

| Knob | Value | Reason |
|---|---|---|
| Backbone | ResNet-50 (torchvision IMAGENET1K_V2) | Light enough for an auxiliary head; matches methods_v1.md §3.5 |
| Head | Linear(2048, 4) | 4 BI-RADS bins |
| Loss | Weighted cross-entropy | Class weights inverse to CBIS density frequencies (D1=536, D2=1373, D3=988, D4=554) |
| Optimizer | AdamW, lr=1e-4, weight_decay=0.05 | Same recipe as the main classification heads |
| Scheduler | Cosine annealing, T_max = epochs | Matches main pipeline |
| Augmentation | Horizontal flip (p=0.5), rotation +/- 10 deg, random crop 90% | Mammo-aware (no vertical flip) |
| Validation | 20% patient-disjoint split via `build_cbis_ddsm_splits` fold 0 | No patient leakage |
| Early stop | Patience 8 on validation macro-F1 | Macro-F1 is class-balanced; classes are imbalanced |
| Image size | 224 x 224 | ResNet-50 native; auxiliary task does not need 1024 |
| Batch size | 32 | Single-GPU friendly |
| Epochs | 30 | Standard; smoke test runs 2 |

---

## Expected outputs and validation criteria

| Artifact | Path | Purpose |
|---|---|---|
| `best.pt` | `density_ckpts/best.pt` | Best macro-F1 checkpoint, used by `predict` |
| `training_summary.json` | `density_ckpts/training_summary.json` | Per-class precision, recall, F1; confusion matrix; top-2 accuracy |
| `cmmd_density_predictions.csv` | `data/processed/cmmd_density_predictions.csv` | Per-image density labels for CMMD |
| `density_classifier_kappa.md` | `data/processed/density_classifier_kappa.md` | Validation report against the 100-case relabel set |

Pass/fail criterion at M2: quadratic-weighted Cohen's kappa on the 100-case CMMD relabel subset must be at least 0.7. If it lands below, the CMMD per-density columns in §3 of the manuscript are demoted from primary to exploratory and the §3.5 caveat is reinforced (per methods_v1.md commitment).

---

## Known limitations

1. **Label provenance.** CBIS-DDSM density labels are radiologist-assigned at acquisition time, not biopsy ground truth. The classifier therefore learns the labeling distribution of US radiologists circa CBIS, not a tissue-density physical measurement.

2. **Population shift.** Asian breast tissue (mean Chinese age ~47 in CMMD vs typical US screening ~55-65) skews denser than the US training distribution. A US-fitted density prior may pull predictions toward higher-density bins on CMMD, biasing the per-density subgroup analysis. Mitigation: the 100-case radiologist relabel of CMMD by a KMITL co-author provides a ground-truth check on a representative slice; if quadratic kappa < 0.7 we flag every CMMD per-density cell as exploratory.

3. **Adjacent-bin ambiguity.** D2 vs D3 is visually subtle even for trained radiologists. We therefore report top-2 accuracy alongside macro-F1 and treat the quadratic-weighted kappa (which penalizes off-by-one less than off-by-three) as the most clinically meaningful summary.

4. **Acquisition-era confound.** CBIS is film-digitized, CMMD is full-field digital. Texture statistics differ. Banerjee 2022 documents that acquisition-parameter signals leak into CNN features in mammography. We do not attempt to correct for this here; we rely on percentile normalization, breast-region cropping, and the radiologist relabel gate as the joint mitigation.

5. **Auxiliary, not primary.** This classifier exists to fill a CMMD metadata gap. It is not part of the headline H1 backbone benchmark, and its weights are not released as a foundation model. Predictions feed downstream subgroup tables and the density-aware focal loss at evaluation time only.

---

## Mitigation summary

The 100-case radiologist-relabeled CMMD subset is the safety check. Every CMMD per-density number reported in the manuscript carries a footnote pointing at the kappa value reported here. If the kappa gate fails, paper-03 still has CBIS-DDSM and RSNA per-density tables as primary; the CMMD per-density slice gets a "directional" label and the §3.5 caveat ("auto-derived under uncertainty budget") is reinforced in the discussion.

---

## File map

- `density_classifier.py` ~ 950 lines, three sub-commands (train, predict, validate), self-test on no-arg invocation.
- `density_classifier_README.md` (this file)
- `preprocessing.py` (sibling) provides `preprocess_dicom` and `build_cbis_ddsm_splits`, both used here.
