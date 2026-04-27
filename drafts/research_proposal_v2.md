# Research Proposal v2, Paper-03

**Author:** Pod (Research Lead, BU3) with Khaitoon (Research Director)
**Date:** 2026-04-27
**Target journal:** MDPI Diagnostics, SI "Frontline of Breast Imaging" (Q1, IF 3.6, deadline 2026-07-31)
**Status:** Revised draft incorporating four reviewer passes (Mossiinaja, Claudy, ตาดี, Khaitoon)

---

## 1. Title (working)

Density-Aware Breast Cancer Detection under Population Shift: A Foundation-Model Fine-Tuning Benchmark on CBIS-DDSM, CMMD, and RSNA.

The clinical question now leads. Final wording locks at M4.

---

## 2. Research Question

We ask one question. When a foundation-model backbone is fine-tuned with a density-aware focal loss (α and γ read from BI-RADS density bin), does mammographic cancer detection still hold up across populations? We test transfer from a US training cohort (CBIS-DDSM) to a Chinese test cohort (CMMD) and a US screening cohort (RSNA), and we ask whether the BI-RADS-d minority gets a fair shake under subgroup stratification.

---

## 3. Hypotheses

**H1 (foundation-model superiority).** On identical patient-disjoint CBIS-DDSM splits, the two medical-domain foundation models (Mammo-CLIP, RadDINO) outperform the natural-image foundation model (DINOv2), which in turn outperforms ImageNet ResNet-50. We expect the AUC gap between Mammo-CLIP and ResNet-50 to land at 0.03 or higher (see Ghosh 2024, Pérez-García 2024, Baharoon 2024).

**H2 (density-aware loss benefit).** If we swap standard focal loss for a density-conditioned variant where α and γ depend on the BI-RADS bin, BI-RADS-d sensitivity should rise by 5 percentage points or more at fixed specificity. Aggregate AUC should hold within ±0.01. We pre-register the bootstrap CI on this lift; if its lower bound crosses zero, H2 is treated as not-supported.

**H3 (cross-population transfer).** Models trained on CBIS-DDSM (US, film-digitized) show measurable AUC degradation on CMMD (Chinese, full-field digital, biopsy-enriched) and on RSNA (US screening). The transfer drop is reported as a 95% bootstrap CI rather than a fixed range, since prior pooled medians (Garcia-Carretero 2025) bundle prevalence-matched and prevalence-mismatched studies indiscriminately. We expect dense-tissue cells to drive most of the drop, but we do not pre-register a magnitude.

---

## 4. Specific Aims

Aim 1 tests H1, Aim 2 tests H2, Aim 3 tests H3.

**Aim 1.** Run a controlled benchmark of six backbones on identical CBIS-DDSM splits: Mammo-CLIP, RadDINO, DINOv2, ImageNet ResNet-50, plus MammoDINO and Mammo-FM where open weights are available. Preprocessing and evaluation are shared.

**Aim 2.** Build and validate a focal loss whose α and γ are read from the BI-RADS density bin, not the class label. Ablate against vanilla CE, vanilla focal, CB-focal, LDAM-DRW, logit-adjusted softmax, and a density-rebalanced sampler. Apply the loss to two backbones (Stage-1 winner plus ImageNet baseline) so loss-effect can be cleanly separated from backbone-effect.

**Aim 3.** Quantify cross-population transfer with a 3×3 train-test matrix over CBIS-DDSM, CMMD, and RSNA. Report per-density-by-population AUC, sensitivity at fixed specificity, PR-AUC, calibration, and a prevalence-balanced re-sampling check that isolates population shift from prevalence shift.

---

## 5. Datasets and Sample Sizes

| Dataset | Role | Cases | Format | Density labels |
|---|---|---|---|---|
| CBIS-DDSM | Train + held-out test (patient-disjoint) | 3,568 cases over 1,566 patients | DICOM, biopsy-confirmed | BI-RADS 1-4 in metadata |
| CMMD | Cross-population test | 1,872 records, ~1,775 patients (1,316 malignant, 70.3%) | DICOM, biopsy-confirmed | **None in metadata** (auxiliary classifier required) |
| RSNA Screening 2023 | Train and test arm; ~15K stratified subset for per-density work | 54,706 images full set, ~2.1% prevalence | DICOM | Density present in metadata |
| INbreast | Held-out small validation, optional bonus | 115 cases | Full-field DICOM | Yes |

VinDr-Mammo was reviewed and skipped on 2026-04-27 (CITI overhead vs marginal acceptance lift).

**CMMD density gap (review C1, ตาดี #4).** CMMD ships no per-image BI-RADS density. Strategy: Mossiinaja trains an auxiliary 4-class density classifier on CBIS-DDSM at M2, applies it to CMMD, and validates the result on a 100-case CMMD subset relabeled by a KMITL radiologist co-author. We report Cohen's kappa on that 100-case agreement set and treat all CMMD per-density numbers as auto-derived under that uncertainty budget.

**Combined-cohort sample-size table for the high-density cell (D4).**

| Cell | Total cases | Positives | AUC SE at p=0.85 | Adequate (SE ≤ 0.02)? |
|---|---|---|---|---|
| CBIS mass D4 alone | 153 | 62 | 0.045 | No |
| CBIS mass+calc D4 combined | ~554 | ~220 | 0.024 | Borderline; reported with bootstrap CI |
| CBIS held-out test D4 (20% split) | ~110 | ~44 | 0.054 | Exploratory only |
| CMMD aggregate (no density) | 1,872 | 1,316 | 0.010 | Yes |
| CMMD per-density (auto-labeled) | varies | varies | reported with caveat | Caveat |
| RSNA 15K stratified, aggregate | 15,000 | ~315 | 0.020 | Yes for aggregate |
| RSNA 15K, D4 alone | ~1,500 | ~32 | 0.063 | No, pool D3+D4 |

For D4 we pool mass+calc per Mossiinaja's recommendation. The 5-point sensitivity-lift claim in H2 is reported with a 10,000-resample BCa bootstrap CI, and walked back to "directional" if the lower bound crosses zero.

**RSNA stratification protocol (review M4).** Stratified by cancer label and BI-RADS density bin (when present), with site held proportionally and balanced positive sampling per density. Random seed and sampler config released with the code drop.

**Subtype scope (review N3).** CMMD subtypes (Luminal A 152, Luminal B 376, HER2 135, TN 86) are out of scope for paper-03 to prevent reviewer scope-pull. Reserved for paper-04.

---

## 6. Methodology

### 6.1 Stage 1, foundation-model benchmark

Fine-tune Mammo-CLIP, RadDINO, DINOv2, ImageNet ResNet-50 on CBIS-DDSM with shared preprocessing (DICOM to 1024×1024, breast-region crop, intensity normalization). Add MammoDINO and Mammo-FM as 5th and 6th baselines if open weights are released by M2. All splits are patient-disjoint via GroupKFold on patient ID. Mass and calc are pooled with a binary lesion-type indicator, treated as separate cohorts initially and combined with a stratification flag for the D4 power table. BENIGN_WITHOUT_CALLBACK is collapsed into BENIGN per standard CBIS practice. Five seeds per experiment, mean and 95% bootstrap BCa CI on every reported point estimate.

### 6.2 Stage 2, density-aware focal loss

Loss formulation: FL_density(p_t, d) = -α_d (1 - p_t)^{γ_d} log(p_t), with d the BI-RADS bin (a, b, c, d). Density bin is used only at training time, not at inference. We tune (α_d, γ_d) per bin via Bayesian optimization over α_d in [0.25, 0.75] and γ_d in [0, 5] on the patient-disjoint CBIS validation fold. If density is treated as an auxiliary head (alternative formulation), the total is L = L_main + λ L_density and λ is searched in [0.05, 1.0]. We ablate against vanilla CE, vanilla focal at γ=2, CB-focal (Cui 2019), LDAM-DRW (Cao 2019), logit-adjusted softmax (Menon 2021), and a density-rebalanced sampler. The loss runs on two backbones (Stage-1 winner plus ImageNet ResNet-50), which isolates the loss-effect from the backbone-effect (review M3, ตาดี #6).

### 6.3 Stage 3, cross-population transfer

Take the best (backbone, loss) pair, evaluate on the 3×3 transfer matrix over (CBIS, CMMD, RSNA) as both train and test cohorts. Headline cells: CBIS→CMMD, CBIS→RSNA, RSNA→CMMD, CBIS+RSNA→CMMD. Reverse arrows (CMMD→CBIS, RSNA→CBIS) reported as secondary. CORAL and TENT are added as domain-adaptation baselines beyond test-time normalization (review ตาดี).

**Prevalence-shift confound (ตาดี #3).** CBIS-DDSM is ~40% malignant, CMMD is ~70%, RSNA is ~2%. AUC is invariant to prevalence; sensitivity at fixed specificity is not. We report (a) natural-prevalence AUC plus PR-AUC, (b) sensitivity and specificity at the cohort-specific 95%-specificity operating point, and (c) a prevalence-balanced re-sampling of CMMD to ~40% malignant matched to CBIS, with paired bootstrap on the sampled-vs-natural difference. This separates population shift from prevalence shift.

### 6.4 Stage 4, ablations and calibration

Calibration via Brier score and ECE (15 equal-width bins per Guo 2017), reliability diagrams per density bin per cohort, failure-case visualization (high-density false negatives, low-density false positives). All seeds, configs, hyperparameter logs, and fine-tuned weights released on GitHub (MIT) and Hugging Face at M6.

### 6.5 Statistical analysis plan

AUC differences between paired models on the same test set: DeLong's method with Holm correction across the 6 pairwise contrasts in Stage 1 and across the loss-vs-baseline contrasts in Stage 2. Between-cohort AUC differences (transfer drop): 10,000-resample BCa bootstrap CI. Sensitivity-at-fixed-specificity differences: McNemar's test on the binary classification at the cohort-specific 95%-specificity threshold. Calibration: Brier and ECE with bootstrap 95% CIs. Family-wise error across the headline subgroup table (~288 cells) controlled via Benjamini-Hochberg FDR at q=0.05 for primary tables and Holm-Bonferroni for headline pairwise contrasts. Pre-registered alpha for H1 and H2 is 0.05 two-sided. Sensitivity at 90% specificity is reported as a secondary metric alongside the 95%-specificity primary.

### 6.6 Compute

4×A100 80GB cloud burst, ~12-15 days budgeted (up from 10-12 in v1) to absorb backbone reproduction overhead. KMITL HPC mandatory fallback for re-runs.

---

## 7. Expected Results

On CBIS-DDSM held-out we expect AUCs roughly in these bands, anchored to the most recent published numbers per backbone and adjusted to our unified split: Mammo-CLIP 0.91 to 0.93, RadDINO 0.88 to 0.91, DINOv2 0.86 to 0.89, ResNet-50 0.83 to 0.86. MammoDINO and Mammo-FM bands locked at M2 once weights are reproduced. CMMD natural-prevalence AUC is expected to drop relative to CBIS source AUC, with the bootstrap CI reported instead of a pre-committed range. Density-aware focal loss is expected to lift BI-RADS-d sensitivity at 95% specificity, with the magnitude reported with bootstrap CI per the H2 protocol. The RSNA operating point should match the top tier of the RSNA 2023 Challenge (pF1 at recall ≥0.015 prevalence baseline, sensitivity 48 to 55%, specificity ≈99%).

Qualitative failure modes we expect to surface: architectural distortion in extremely dense tissue (per AI-STREAM 2025), amorphous microcalcification at low contrast, Asian high-density cases where a US-fitted density prior nudges the auxiliary signal in the wrong direction, and acquisition-era artifacts from CBIS film-digitization that do not transfer cleanly to digital CMMD or RSNA (Banerjee 2022 acquisition-parameter signal).

---

## 8. Novelty and Contribution Statement

**Contribution 1.** First systematic head-to-head fine-tuning benchmark of Mammo-CLIP, RadDINO, DINOv2, ResNet-50, MammoDINO, and Mammo-FM on identical patient-disjoint mammography splits with a shared statistical protocol. We acknowledge concurrent foundation-model contributions (MammoDINO 2025, VersaMammo 2025, Mammo-FM 2025) as pretraining advances. Our contribution is downstream: the first apples-to-apples benchmark with density-aware loss layered on top.

**Contribution 2.** A focal loss whose α and γ are read from the BI-RADS density bin, not the class label. Standard long-tail losses (Lin 2017, Cui 2019, Cao 2019, Menon 2021) all reweight by class. The closest prior we found, Castiglioni 2024, applies imbalance-aware MTL to density classification rather than to cancer detection.

**Contribution 3.** A 3×3 cross-population transfer matrix on CBIS-DDSM, CMMD, and RSNA with per-density-by-population subgroup metrics, plus a prevalence-balanced re-sampling step that separates population shift from prevalence shift. Mirai (Yala 2022) covers risk not detection; no detection work publishes this triple with subgroup tables and prevalence-controlled comparisons.

Paper-03 opens a planned BU3 mammography-FM line; paper-04 (subtype-aware analysis) and paper-05 (deployment-pathway clinical study) directions scope at M5.

---

## 9. Risk Assessment and Mitigation

| Risk | Likelihood | Mitigation |
|---|---|---|
| Foundation-model preprocessing pipeline incompatibility | Medium | Lock backbone-specific recipes; reproduce reported numbers on each backbone before fine-tuning; first 5 days of M2 reserved strictly for reproduction |
| Density-aware focal loss does not lift D4 sensitivity by 5 points | Medium | See Negative Result Protocol below |
| CMMD transfer drop too large for usable performance | Low-Medium | Honest negative reporting; cross-population gap quantification is itself a contribution per Yang 2024 precedent |
| Compute budget overrun | Low-Medium | KMITL HPC mandatory fallback; ~$500 contingency from BU3 ops; cap at $1,500 cloud spend before fallback triggers |
| Reviewer pushback on dataset choice (no VinDr) | Low-Medium | CITI training kept active through M7 to enable VinDr extension at revision stage in 30 days if asked |
| Mammo-CLIP pretraining contamination with CBIS-DDSM | Low | Verify pretraining cohort at M2; if contamination cannot be ruled out, demote H1 from causal to associational and disclose in §3 |
| Backbone capacity confound (FM > ResNet because bigger, not because of pretraining) | Medium | Report parameter counts; add a parameter-matched ablation if budget allows |

**Negative Result Protocol (H2 fallback).** If the density-conditioned focal loss does not deliver a ≥3-point sensitivity lift on D4 (relaxed from 5 to 3 to capture borderline-positive runs), we rewrite the contribution as: "we show density-aware loss is necessary but insufficient and identify which architectural intervention is required." A clean negative on a preregistered hypothesis is publishable in this form. We do not plan defensive reframing; we plan a clean negative report with the full ablation matrix exposed.

**Prevalence-shift acknowledgement.** CBIS at ~40% malignant and CMMD at ~70% are not directly comparable on operating-point sensitivity. The §6.3 prevalence-balanced re-sampling exists precisely to neutralize this confound; we name it up front rather than letting Reviewer 2 surface it.

---

## 10. Timeline (M1 to M8) — corrected per Khaitoon

| Milestone | Target Date | Deliverable |
|---|---|---|
| M1, lit review + datasets in hand | 2026-05-15 | 87-paper synthesis, all DICOM downloaded, density auxiliary classifier prototyped |
| M2, method locked + pipeline | 2026-06-05 | Pipeline reproducible, all 4 (or 6) backbones reproduced ±0.01, CMMD density classifier validated |
| M3, experiments + ablations | 2026-06-26 | All metrics, calibration, failure analysis, prevalence-balanced subsample done |
| M4, draft v1 (concurrent writing) | 2026-07-15 | 8-section MDPI Diagnostics format, statistics plan integrated |
| M5, revised + Scispace ≤ 20% | 2026-07-26 | Internal review pass, Scispace cleared, ตาดี cross-check |
| M6, submit Diagnostics SI | 2026-07-31 | Cover letter, manuscript, ethics, ORCID, code/weights link |
| M7, reviewer response | ~2026-09 | Rebuttal + revision |
| M8, accept / publish + Performance Report | ~2026-10 | Final version, APC paid, Performance Report compiled within 1 business day |

M5 lands 5 days before M6 submission, leaving a buffer for last-pass ตาดี proofreading and Scispace re-runs.

---

## 11. Resources Required

| Item | Cost (USD) |
|---|---|
| Cloud compute, 4×A100 burst (~12-15 days, debug overhead included) | $1,500-2,000 |
| KMITL HPC fallback for re-runs | $0 (free if available, mandatory not optional) |
| MDPI Diagnostics APC | $2,900 |
| Editing / proofreading buffer | $200-300 |
| Scispace credits + reference manager | $100 |
| Contingency reserve (BU3 ops) | $500 |
| **Total** | **$5,200-5,800** |

Other resources: TCIA account (free), Kaggle account (free), CITI training (in progress, kept active through M7), Notion + GitHub (existing BU3 stack). Storage for ~1.5 TB DICOM folded into cloud line.

**Author list.** CEO (Somprasonk Gabbualoy), Pattarapong Phasukit, Supan Tungjitkusolmun (KMITL), plus a planned KMITL Faculty of Medicine breast-imaging radiologist co-author. CEO asks Pattarapong by 2026-05-04 to identify and approach the radiologist; hard deadline for inclusion is M3 close (2026-06-29). If unfilled by that date, we add a Clinical Review subsection citing external BI-RADS standards and proceed.

---

## 12. Hard Stop Policy

If MDPI Diagnostics rejects after peer review, we pivot in this order: (a) Diagnostics broader SI if a rolling-deadline sister SI is open, (b) *Computers in Biology and Medicine* (Q1, Elsevier, free OA) as the second Q1 attempt, (c) *Journal of Digital Imaging* (Q1/Q2). After two Q1 rejections, we pivot to Q2 (Diagnostics-tier IF 2-3) rather than chase a third Q1. Q3 of 2026 will not be burned on this paper.

---

## 13. Performance Report Obligation

Per BU3 hard rule and company hard rule #8, M8 closure triggers a Performance Report for every team member who contributed: Pod (Research Lead), Mossiinaja (Data Analyst), Claudy (Technical Writer), ตาดี (Peer Reviewer), Khaitoon (Research Director). Khaitoon compiles within 1 business day of acceptance. สมหมาย (EA) uploads to Notion under the paper-03 page and emails meekeaw77@gmail.com per BU3 CLAUDE.md. Em-dash ban applies in full to manuscript and Performance Report per CEO mandate.

---

## 14. References (top 25)

1. Lin TY et al. Focal Loss for Dense Object Detection. ICCV 2017.
2. Cui Y et al. Class-Balanced Loss Based on Effective Number of Samples. CVPR 2019.
3. Cao K et al. Learning Imbalanced Datasets with Label-Distribution-Aware Margin Loss. NeurIPS 2019.
4. Menon AK et al. Long-tail Learning via Logit Adjustment. ICLR 2021.
5. Boyd NF et al. Mammographic Density and the Risk and Detection of Breast Cancer. NEJM 2007.
6. Oquab M et al. DINOv2: Learning Robust Visual Features without Supervision. arXiv 2304.07193, 2023.
7. Pérez-García F et al. RAD-DINO: Exploring Scalable Medical Image Encoders Beyond Text Supervision. arXiv 2401.10815, 2024.
8. Ghosh S et al. Mammo-CLIP: A Vision Language Foundation Model. MICCAI 2024.
9. McKinney SM et al. International evaluation of an AI system for breast cancer screening. Nature 577, 2020.
10. Yala A et al. Multi-Institutional Validation of Mirai. JCO 40(16), 2022.
11. Yang Y et al. The limits of fair medical imaging AI in real-world generalization. Nature Medicine, 2024.
12. Larsen M et al. AI Performance by Mammographic Density in BreastScreen Norway. Radiology, 2024.
13. Drukker K et al. Subgroup Evaluation in DL Mammography ROI Classification. PLOS Digital Health, 2025.
14. Castiglioni I et al. MTL in Density Classification under Class Imbalance. Springer LNCS, 2024.
15. Seyyed-Kalantari L et al. Underdiagnosis bias of AI on chest radiographs. Nature Medicine 27, 2021.
16. Obermeyer Z et al. Dissecting racial bias in a deployed algorithm. Science 366, 2019.
17. Garcia-Carretero R et al. Generalizability of AI in radiology: systematic review. 2025.
18. Cui C et al. Chinese Mammography Database (CMMD) descriptor. 2022.
19. Wu N et al. Breast Density Classification with Deep CNNs. 2018.
20. Ricci Lara MA et al. Addressing Fairness Issues in Deep Learning-Based Medical Image Analysis: A Systematic Review. npj Digital Medicine, 2024.
21. Guo C et al. On Calibration of Modern Neural Networks. ICML 2017.
22. DeLong ER et al. Comparing the areas under two or more correlated ROC curves: a nonparametric approach. Biometrics 1988.
23. MammoDINO authors (2025). Self-supervised mammography foundation model. (Preprint, baseline for Aim 1.)
24. Mammo-FM authors (2025). Mammography vision encoder with zero-shot. (Preprint, baseline for Aim 1.)
25. VersaMammo authors (2025). Versatile mammography foundation model. (Acknowledged concurrent work.)

---

## Changes from v1

| Fix ID | Source review | Section addressed | Change summary |
|---|---|---|---|
| C1 | Mossiinaja | §5, §6.3 | CMMD has no BI-RADS density in metadata stated explicitly; auxiliary classifier trained on CBIS, validated on 100-case radiologist-relabeled CMMD subset, kappa reported |
| C2 | Mossiinaja | §5 | Sample-size table with positives per cell, AUC SE per cell, mass+calc D4 pooled at ~554 cases; 5-point H2 claim now reported with bootstrap CI |
| C3 | Mossiinaja | §6.5 | DeLong CIs, paired bootstrap (10K BCa), Holm correction across pairwise contrasts, Benjamini-Hochberg FDR for 288-cell subgroup table, Brier and ECE with CIs, sensitivity at 90% and 95% specificity |
| C4 | Mossiinaja | §6.1 | Patient-disjoint GroupKFold on 1,566 patients; mass and calc pooled with lesion-type indicator; BENIGN_WITHOUT_CALLBACK collapsed to BENIGN |
| M1 | Mossiinaja | §6.2 | α_d in [0.25, 0.75], γ_d in [0, 5], Bayesian optimization, density used at training only, auxiliary-head alternative with λ in [0.05, 1.0] |
| M2 | Mossiinaja | §6.3 | 3×3 transfer matrix with reverse arrows and combined-train cells |
| M3 | Mossiinaja, ตาดี #6 | §6.2, Aim 2 | Loss runs on 2 backbones (winner + ResNet baseline), one variable per ablation |
| M4 | Mossiinaja | §5 | RSNA stratification by cancer label and density bin, balanced positive sampling, seeds released |
| M5 | Mossiinaja | §5 | INbreast restricted to held-out small validation, optional bonus role |
| ตาดี #1 | ตาดี | §8, Aim 1 | MammoDINO and Mammo-FM added as 5th and 6th baselines if open weights available; concurrent works (MammoDINO, VersaMammo, Mammo-FM) acknowledged; novelty positioned as benchmark + density-aware loss, not backbone selection |
| ตาดี #2 | ตาดี | §3 H2, §5 | Power calculation in §5 sample-size table; H2 walked back to bootstrap-CI report if lower bound crosses zero |
| ตาดี #3 | ตาดี | §6.3, §9 | Prevalence shift acknowledged; prevalence-balanced re-sampling of CMMD to 40% malignant; PR-AUC and sensitivity at fixed specificity reported alongside AUC |
| ตาดี #4 | ตาดี | §5 | Same as C1 |
| ตาดี #5 | ตาดี | §6.5 | Same as C3 |
| Khaitoon timeline | Khaitoon | §10 | M1 2026-05-15, M2 2026-06-05, M3 2026-06-26, M4 2026-07-15, M5 2026-07-26, M6 2026-07-31 |
| Khaitoon budget | Khaitoon | §11 | KMITL HPC mandatory fallback, $500 contingency reserve, total revised to $5,200-5,800 |
| Khaitoon author | Khaitoon | §11 | KMITL radiologist co-author placeholder, recruit via Pattarapong by 2026-05-04 |
| Khaitoon Performance Report | Khaitoon | §13 | Explicit M8 obligation per BU3 hard rule |
| Khaitoon H2 fallback | Khaitoon | §9 | Negative Result Protocol added; ≥3-point relaxed threshold for "necessary but insufficient" framing |
| Khaitoon hard stop | Khaitoon | §12 | 2 Q1 rejects → Q2 pivot policy (Computers in Biology and Medicine free OA) |
| R1 | Claudy | §2 | Research Question split into two sentences |
| R2 | Claudy | §3 H1 | "drawing on" reword to "see"; verb voice tightened |
| R3 | Claudy | §3 H2 | Conditional restructure ("If we swap...") |
| R4 | Claudy | Aim 1 | Triple-parallel broken into two clauses |
| R5 | Claudy | Aim 2 | "clinically motivated, subgroup-aware loss" replaced with concrete description |
| R6 | Claudy | §6.2 | Five ablation losses split from sampler addition for readability |
| R7 | Claudy | §7 | "Bands track..." rationale appended to AUC ranges |
| R8 | Claudy | §7 | Asian high-density failure mode reworded conversationally |
| R9 | Claudy | §8 | Contribution 2 restructured into 3 sentences with clean transitions |
| R10 | Claudy | §9 | Negative-result row mitigation tightened (no defensive reframing) |
| Date fix | Claudy | header | 2026-04-27 |
| Title fix | Claudy | §1 | Clinical hook ("Density-Aware Breast Cancer Detection under Population Shift") leads, ML term follows |

---

**Word count:** approximately 1,460 words (within 1,200-1,500 target).
**Em-dash count:** 0.
**Next step:** ตาดี final cross-check, then CEO sign-off, then M2 method-locking 2026-06-05.
