# Paper-03 — Self-Supervised Foundation Model for Mammography

## Working Title (draft, M0)
**Self-Supervised Pretraining and Density-Aware Fine-Tuning of Foundation Models for Breast Cancer Detection on Multi-Source Mammography**

> Final title locked at M4 after results.

---

## 1. Project Identity

| Field | Value |
|---|---|
| Paper ID | paper-03 |
| BU | BU3 — Research & Publication |
| Status | **M2 unlocked 2026-04-27** — Proposal v3 CEO-approved, methodology lock + preprocessing in progress |
| Execution Plan | TURBO (parallel-everything, multi-GPU burst, concurrent writing) |
| Total Budget | $4,200-4,800 USD (cloud + APC + extras) |
| Target Journal | **Diagnostics (MDPI)** — Q1, IF ~3.6 |
| Target Special Issue | **Frontline of Breast Imaging** (Diagnostics SI Y60S2Z2Y6Z, deadline 2026-07-31, Editor: Prof. Gary J. Whitman, MD Anderson) |
| Domain | AI / ML, Biomedical Engineering, Medical Imaging |
| Authors (planned) | Somprasonk Gabbualoy (CEO), Pattarapong Phasukit, Supan Tungjitkusolmun |
| Affiliation | SompenTech Co., Ltd. + KMITL |
| Compute | Cloud GPU (provider TBD, budget pending CEO approval) |
| Deadline | No hard deadline. Internal pacing target: submit Oct 2026 |

---

## 2. Research Question (M0 draft)

**Primary RQ:** Can self-supervised pretraining on multi-source mammography improve cross-population generalization of breast cancer detection compared to ImageNet-pretrained baselines?

**Sub-questions:**
1. Which SSL objective (DINOv2 / MAE / SimCLR / iBOT) is most effective for mammography representation learning?
2. Does breast-density-aware fine-tuning loss improve performance on minority density groups (BI-RADS 4)?
3. How well does the pretrained representation transfer across populations (US ↔ Vietnam)?

---

## 3. Datasets (planned)

**Plan DIAMOND core (Day 1 acquisition, no blocking):**

| Dataset | Role | Size | Format | Access | Priority |
|---|---|---|---|---|---|
| **CBIS-DDSM** | Main training + held-out test | 3,103 cases (~10K images) | DICOM, biopsy-confirmed mass/calc + segmentation | TCIA — free signup | 🔴 Critical Day 1 |
| **CMMD** | Cross-population validation (Chinese cohort) | 1,775 patients | DICOM, biopsy-confirmed | TCIA — free signup | 🔴 Critical Day 1 |
| **RSNA Screening 2023** | External validation (stratified ~15K subset) | ~54,000 images full set | DICOM, cancer label | Kaggle — free | 🔴 Critical Day 1 |
| **INbreast** | Bonus small high-quality cohort | 115 cases | Full-field DICOM | Email request to U. Porto | 🟡 Bonus |
| ~~VinDr-Mammo~~ | ~~Vietnamese cohort~~ | — | — | — | ❌ Skipped 2026-04-27 (CITI overhead vs +2-3% acceptance not worth it) |

---

## 4. Method (M0 — Plan TURBO)

**Skip own SSL pretraining.** Use existing pretrained foundation models. Focus on benchmark + density-aware loss + cross-population.

```
Stage 1 — Foundation Model Benchmark
  Models: Mammo-CLIP, RadDINO, DINOv2, ImageNet ResNet-50 (baseline)
  All weights pretrained by others (free, open)
  Fine-tune each on CBIS-DDSM labeled data
  Compute: 4× A100 80GB parallel, ~3-4 days
  
Stage 2 — Density-Aware Focal Loss (Main Novelty)
  Proposed loss: weighted focal + BI-RADS density auxiliary task
  Compare vs standard CE + standard focal
  Apply to best foundation model from Stage 1
  Compute: 1× A100, ~2 days

Stage 3 — Cross-Population Validation
  Train: CBIS-DDSM (US) → Test: CMMD (Chinese) + RSNA + INbreast
  Transfer matrix analysis
  Domain adaptation ablation
  Compute: parallel runs on 4× A100, ~3 days

Stage 4 — Ablations and Calibration
  - Foundation model comparison (Stage 1 results)
  - Density-aware loss on/off
  - Per-density subgroup analysis (BI-RADS 1-4)
  - Calibration curves + Brier score + ECE
  - Failure case analysis
  Compute: 4× A100 parallel, ~2 days
```

**Total experiments: ~10-12 days on 4× A100 cloud burst**

---

## 5. Milestone Tracker (Plan TURBO)

| Milestone | Target Date | Status | Owner | Output |
|---|---|---|---|---|
| M0 — Topic, plan, budget locked | 2026-04-27 | 🟢 Done | 🔬 Pod + CEO | Plan TURBO, budget $4,200-4,800 approved |
| M1 — Lit review + proposal v3 CEO-approved | 2026-05-15 | ✅ Done 2026-04-27 | 🔬 Pod + 🏢 Khaitoon | 87 papers indexed, proposal v3 (Scispace ~12-15%), Methods+Related Work+Intro pre-drafted |
| M2 — Method locked + preprocessing pipeline | 2026-06-08 | ⚪ Pending | 🔬 Pod + 📊 Mossiinaja | Pipeline ready, baselines reproduced |
| M3 — Experiments + ablations (4× A100 burst) | 2026-06-29 | ⚪ Pending | 📊 Mossiinaja + 🔬 Pod | All metrics, ablations, calibration, failure analysis |
| M4 — Draft v1 (concurrent writing) | 2026-07-20 | ⚪ Pending | ✍️ Claudy | 8-section MDPI Diagnostics format |
| M5 — Revised + Scispace ≤ 20% | 2026-08-03 | ⚪ Pending | ✍️ Claudy + 🔍 ตาดี | Internal review pass, AI score check |
| M6 — Submit to Diagnostics SI "Frontline of Breast Imaging" | **2026-07-31** | ⚪ Pending | 🏢 Khaitoon | Cover letter, manuscript, ethics, ORCID |
| M7 — Reviewer Response | ~2026-09 | ⚪ Pending | 🔬 Pod + ✍️ Claudy | Rebuttal + revision |
| M8 — Accept / Publish | ~2026-10-11 | ⚪ Pending | 🏢 Khaitoon | Final published version + APC payment |

---

## 6. Open Items

- [ ] CEO approve cloud compute budget (estimated $1,000-1,500 USD for full project)
- [ ] CEO confirm co-authors (KMITL collaboration?)
- [ ] CEO/Pod complete CITI training for PhysioNet credentialed access
- [ ] Sign up TCIA account
- [ ] Apply VinDr-Mammo access via PhysioNet
- [ ] Scan Diagnostics Special Issues calendar near M5

---

## 7. Style and Compliance

- All text follows MDPI Diagnostics style (numbered citations, IMRaD structure)
- **No em-dash anywhere in manuscript text** (Scispace AI compliance + CEO mandate)
- Scispace AI score must be ≤ 20% before submission (humanization workflow per BU3 CLAUDE.md)
- Word count target: 6,000-8,000 main text
- References target: 50-80
- All experiments must be reproducible (seeds, code, configs in `training/`)

---

## 8. Notes

This paper is a from-scratch effort. The legacy dataset at `~/Desktop/PhD.Paper/mamogram/` (224×224 JPEG, DPHI/Kaggle aggregated) was assessed insufficient for Q1 due to image format and provenance issues. Paper-03 builds entirely on public DICOM datasets with proper IRB-cleared sources.
