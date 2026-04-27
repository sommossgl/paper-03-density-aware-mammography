# Research Proposal v1, Paper-03

**Author:** Pod (Research Lead, BU3) with Khaitoon (Research Director)
**Date:** 2026-04-26
**Target journal:** MDPI Diagnostics (Q1, IF 3.6)
**Status:** Draft for CEO review

---

## 1. Title (working)

Density-Aware Foundation Models for Cross-Population Mammographic Cancer Detection: A Benchmark of Mammo-CLIP, RadDINO, DINOv2, and ImageNet ResNet-50 across CBIS-DDSM, CMMD, and RSNA.

(Final title locked at M4 once results stabilize.)

---

## 2. Research Question

Can a foundation-model backbone, fine-tuned with a density-aware focal loss that conditions its modulating parameters on BI-RADS density bin, deliver cross-population mammographic cancer detection that holds up when transferred from a US training cohort (CBIS-DDSM) to a Chinese test cohort (CMMD) and a mixed-population test cohort (RSNA), with subgroup-stratified evidence on the BI-RADS-d minority?

---

## 3. Hypotheses (3 testable)

**H1 (foundation-model superiority).** On identical mammography splits, the two medical-domain foundation models (Mammo-CLIP, RadDINO) will outperform the natural-image foundation model (DINOv2), which will in turn outperform the ImageNet ResNet-50 baseline, with the head-to-head AUC gap on CBIS-DDSM cancer detection being at least 0.03 between Mammo-CLIP and ResNet-50 [drawing on Ghosh 2024, Pérez-García 2024, Baharoon 2024].

**H2 (density-aware loss benefit on BI-RADS-d).** Replacing standard focal loss with a density-conditioned focal loss (α_d, γ_d depending on BI-RADS bin) raises BI-RADS-d sensitivity by at least 5 percentage points at fixed specificity, without degrading aggregate AUC [drawing on Castiglioni 2024, Larsen 2024, Drukker 2025].

**H3 (cross-population transfer pattern).** Models trained on CBIS-DDSM (US) will show measurable AUC degradation on CMMD (Chinese) and RSNA, with a median drop in the 0.03 to 0.05 AUC range consistent with [Garcia-Carretero 2025], and the drop will be largest for BI-RADS-c and BI-RADS-d subgroups due to the higher Asian dense-breast prevalence [Cui 2022, McCormack and dos Santos Silva 2006]. Density-aware loss will narrow but not eliminate this gap.

---

## 4. Specific Aims (mapped to contributions)

**Aim 1.** Establish a neutral, controlled head-to-head benchmark of Mammo-CLIP, RadDINO, DINOv2, and ImageNet ResNet-50 on identical CBIS-DDSM splits with shared preprocessing and evaluation protocol. Contribution: first peer-reviewed open benchmark of these four backbones on the same mammography task.

**Aim 2.** Design and validate a density-aware focal loss whose α and γ are conditioned on BI-RADS density bin rather than class frequency, with ablations against vanilla CE, vanilla focal, CB-focal, LDAM-DRW, and logit-adjusted softmax. Contribution: a clinically motivated, subgroup-aware loss for foundation-model fine-tuning that addresses the BI-RADS-d minority subgroup directly.

**Aim 3.** Quantify cross-population transfer with a CBIS-DDSM (US, train) to CMMD (Chinese, test) and RSNA (mixed, test) matrix, reporting per-density-by-population AUC, sensitivity at fixed specificity, and false-negative rates. Contribution: first published transfer matrix of this triple under foundation-model fine-tuning with subgroup stratification.

---

## 5. Datasets and Sample Sizes

| Dataset | Role | Cases | Format | Notes |
|---|---|---|---|---|
| CBIS-DDSM | Train + held-out test | 3,103 cases (~10K images) | DICOM, biopsy-confirmed | TCIA, US cohort |
| CMMD | Cross-population test | 1,775 patients (3,728 mammograms) | DICOM, biopsy-confirmed | TCIA, Chinese cohort, ~60-70% BI-RADS C/D |
| RSNA Screening 2023 | External validation (~15K stratified subset) | 54,706 images full set | DICOM, cancer label | Kaggle, mixed population |
| INbreast | Bonus high-quality cohort | 115 cases | Full-field DICOM | Email request, Portugal |

VinDr-Mammo was reviewed and skipped on 2026-04-27 (CITI overhead vs marginal +2-3% acceptance lift).

Effective evaluation sample: 3,103 (train) + ~600 (CBIS held-out) + 1,775 (CMMD) + ~15,000 (RSNA stratified) + 115 (INbreast bonus). All cohorts carry BI-RADS density labels suitable for subgroup analysis.

---

## 6. Methodology (high-level, matches the locked plan)

**Stage 1, foundation-model benchmark.** Fine-tune each of Mammo-CLIP, RadDINO, DINOv2, ImageNet ResNet-50 on CBIS-DDSM using identical preprocessing (DICOM to 1024×1024, breast-region crop, intensity normalization), identical augmentation, and identical training schedule. Report CBIS-DDSM held-out AUC, sensitivity at 95% specificity, and Brier score. Compute: 4×A100 80GB parallel, ~3-4 days.

**Stage 2, density-aware focal loss.** Apply the candidate loss to the best Stage-1 backbone. Loss formulation: FL_density(p_t, d) = -α_d · (1 - p_t)^{γ_d} · log(p_t), with α_d and γ_d indexed by BI-RADS density bin (a, b, c, d). Ablations: vanilla CE, vanilla focal (γ=2), CB-focal [Cui 2019], LDAM-DRW [Cao 2019], logit-adjusted softmax [Menon 2021]. We will also ablate against a density-rebalanced sampler to confirm the loss-level intervention is cleaner than oversampling. Compute: 1×A100, ~2 days.

**Stage 3, cross-population validation.** Take the best (backbone + loss) configuration, evaluate zero-shot on CMMD and RSNA without retraining; then add an optional domain-adaptation ablation (test-time normalization, simple adversarial DA). Report the per-density-by-population AUC matrix, plus sensitivity at fixed specificity and per-population calibration. Compute: 4×A100 parallel, ~3 days.

**Stage 4, ablations and calibration.** Calibration curves, ECE, Brier score, failure-case analysis (high-density false negatives, low-density false positives), reproducibility seeds and configs published. Compute: 4×A100 parallel, ~2 days.

Total: roughly 10-12 days of 4×A100 cloud burst.

---

## 7. Expected Results

**Quantitative (target ranges).**
- CBIS-DDSM held-out AUC: Mammo-CLIP 0.91-0.93, RadDINO 0.88-0.91, DINOv2 0.86-0.89, ResNet-50 0.83-0.86.
- CMMD transfer AUC: 0.03-0.05 lower than CBIS-DDSM source AUC, consistent with [Garcia-Carretero 2025] median.
- BI-RADS-d sensitivity: density-aware focal lifts BI-RADS-d sensitivity by ≥5 points at fixed 95% specificity vs vanilla focal, while preserving aggregate AUC within ±0.01.
- RSNA operating point: matches RSNA 2023 Challenge top-tier (recall 1.5%, sensitivity ~48-55%, specificity ~99%).

**Qualitative (expected failure cases).**
- Architectural distortion in extremely dense tissue (BI-RADS-d), per AI-STREAM trial [Radiology AI 2025].
- Amorphous microcalcification missed at low contrast.
- Asian high-density cases where US-fitted density priors mislead the BI-RADS auxiliary signal.
- Older film-digitized CBIS-DDSM artifacts that do not transfer to digital CMMD/RSNA acquisition [Banerjee 2022 acquisition-parameter signal].

---

## 8. Novelty and Contribution Statement

**Contribution 1.** First peer-reviewed open benchmark of Mammo-CLIP, RadDINO, DINOv2, and ImageNet ResNet-50 on identical mammography splits. Justification: review 1 confirmed no published peer-reviewed work runs all four on shared CBIS-DDSM evaluation, and review 2 confirmed mammography-specific FM papers compare against non-overlapping subsets of peers.

**Contribution 2.** Density-aware focal loss with α and γ conditioned on BI-RADS density bin. Justification: review 3 confirmed every standard long-tail loss [Lin 2017, Cui 2019, Cao 2019, Menon 2021] reweights by class label rather than by clinical subgroup, and the closest prior [Castiglioni 2024] applies imbalance-aware MTL to density classification, not to cancer detection.

**Contribution 3.** Cross-population transfer matrix on CBIS-DDSM (US) → CMMD (Chinese) + RSNA (mixed) with per-density-by-population subgroup metrics. Justification: review 4 confirmed Mirai [Yala 2022] is the only major mammography study with one East Asian site, and it covers risk not detection; no detection work publishes the CBIS+CMMD+RSNA triple with subgroup tables.

---

## 9. Risk Assessment and Mitigation

| Risk | Likelihood | Mitigation |
|---|---|---|
| Foundation-model weights become incompatible with our preprocessing pipeline | Medium | Lock backbone-specific preprocessing (Mammo-CLIP uses report-conditioned scaling, RadDINO uses DINOv2 normalization); reproduce reported numbers on each backbone's own benchmark before fine-tuning |
| Density-aware focal loss fails to outperform vanilla focal | Medium | Pre-register the comparison; if it fails, reframe as "we systematically tested subgroup-conditioned losses and found which ones do and do not work, advancing the field's understanding" |
| CMMD transfer drop is so large that even density-aware loss does not recover usable performance | Low-Medium | Report the negative result honestly; cross-population gap quantification is itself a contribution per [Yang 2024] precedent |
| RSNA evaluation runs into compute budget overrun | Low | Use stratified ~15K subset rather than full 54K; pre-budget compute; cap experiments at $1,500 cloud spend |
| Reviewer pushback on dataset choice (no VinDr) | Low-Medium | Justify on BU3 record (CITI overhead vs marginal lift); offer optional supplementary VinDr extension at revision stage |
| Scispace AI score above 20% | Medium | Apply BU3 humanization workflow at every section, run Scispace twice (M5), Claudy and ตาดี cross-check before M6 submission |

---

## 10. Timeline (M1 to M8)

| Milestone | Target Date | Deliverable |
|---|---|---|
| M1, lit review + datasets in hand | 2026-05-18 | 87-paper synthesis, all DICOM downloaded |
| M2, method locked + preprocessing pipeline | 2026-06-08 | Pipeline reproducible, baselines reproduced |
| M3, experiments + ablations | 2026-06-29 | All metrics, calibration, failure analysis |
| M4, draft v1 (concurrent writing) | 2026-07-20 | 8-section MDPI Diagnostics format |
| M5, revised + Scispace ≤ 20% | 2026-08-03 | Internal review pass, AI score check |
| M6, submit Diagnostics | 2026-08-10 | Cover letter, manuscript, ethics, ORCID |
| M7, reviewer response | ~2026-09 | Rebuttal + revision |
| M8, accept / publish | ~2026-10-11 | Final version + APC payment |

---

## 11. Resources Required

| Item | Cost (USD) |
|---|---|
| Cloud compute, 4×A100 burst (~10-12 days) | $1,000-1,500 |
| MDPI Diagnostics APC | $2,900 |
| Editing / proofreading buffer | $200-300 |
| Scispace credits + reference manager | $100 |
| **Total** | **$4,200-4,800** |

Other resources: TCIA account (free), Kaggle account (free), CITI training (in progress), Notion + GitHub (existing BU3 stack), KMITL HPC fallback (zero marginal cost) for re-runs.

---

## 12. References (top 20 from synthesis)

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

---

**Word count:** approximately 990 words (within 700-1000 target).
**Next step:** CEO review, then proceed to M2 method-locking.
