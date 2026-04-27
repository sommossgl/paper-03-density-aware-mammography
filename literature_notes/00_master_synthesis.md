# Master Synthesis: Paper-03 Literature Foundation

**Author:** Pod (Research Lead, BU3) with Claudy (Technical Writer) and Mossiinaja (Data Analyst)
**Compiled:** 2026-04-26
**Scope:** Unified synthesis of 87 papers across four sub-reviews (foundation models, mammography SOTA 2023-2026, density-aware learning and class imbalance, cross-population generalization)
**Target paper:** paper-03, MDPI Diagnostics (Q1, IF 3.6)

---

## 1. Cross-cutting themes across the four reviews

Reading the four sub-reviews together produces a remarkably consistent picture of where mammography AI sits in 2026, and where its load-bearing weaknesses are.

**Theme 1: Foundation models have arrived in mammography, but no neutral arena yet exists.**
Mammo-CLIP [Ghosh 2024], MammoDINO [Chen 2025], VersaMammo [2025], Mammo-FM [2025], and RAD-DINO [Pérez-García 2024] all report headline numbers on different benchmark slices (VinDr, RSNA, internal cohorts), and each paper compares against a non-overlapping subset of the others. There is no published peer-reviewed work that holds out an identical evaluation protocol across CBIS-DDSM, CMMD, and RSNA simultaneously while running Mammo-CLIP, RadDINO, DINOv2, and an ImageNet baseline through it. The closest precedent, [Baharoon 2024], does this for general radiology but skips mammography.

**Theme 2: Density-stratified evaluation is the field's blind spot.**
Reviews 2 and 3 converge on the same finding from different angles. Binary low-vs-high density classification routinely clears 0.95 AUC [Nahar 2025], but four-class BI-RADS density macro-F1 stalls around 0.6 because the BI-RADS-d minority (8-10% prevalence) behaves differently from BI-RADS-a [Wu 2018, Castiglioni 2024]. On the cancer-detection side, [Larsen 2024] (n=99,489 BreastScreen Norway) and [Drukker 2025] (PLOS Digital Health) both quantify a clear sensitivity drop in dense breasts, with relative-risk false-positive rates of 1.89 (BI-RADS-c) and 2.49 (BI-RADS-d) versus BI-RADS-a. Yet mainstream foundation-model papers in mammography report aggregate AUC and skip per-density tables.

**Theme 3: Cross-population validation is rare, regulated, and getting more important.**
Review 4 documents that even strong commercial systems show large transfer gaps: [McKinney 2020] saw an asymmetric UK-US transfer pattern; the RSNA 2023 Challenge meta-analysis [Radiology 2025] found a 16-percentage-point sensitivity gap between US (52.0%) and Australian (68.1%) cohorts on the same model; [Yang 2024] (Nature Medicine) reported chest X-ray drops up to 20 percentage points externally; [Garcia-Carretero 2025] pooled 89 studies and found a median ~0.03 AUC drop with up to 24-point specificity drops. Mirai [Yala 2022] is the most-cited multi-country mammography study but covers only one East Asian site (Taiwan, C-index 0.79) and addresses risk, not detection. Meanwhile, the FDA 2024 draft guidance and EU AI Act 2024/1689 (medical-device obligations apply August 2027) are formally pushing toward representative-data evidence and post-market subgroup monitoring.

**Theme 4: Loss-function research has matured but has not been wired to clinical metadata.**
The long-tail learning lineage [Lin 2017 focal, Cui 2019 CB, Cao 2019 LDAM, Menon 2021 logit-adjustment, Ridnik 2021 asymmetric] gives strong methodology, but every standard variant reweights by class label, not by clinical subgroup. Density metadata is reliably available in mammography [Lehman 2019, Matthews 2021, Squires 2024], yet no published method conditions the focal modulating term on density bins.

---

## 2. The triple-confirmed gap

Triangulating the four reviews produces one cleanly bounded gap. To the best of our search, no published peer-reviewed paper combines all three of:

1. **Head-to-head foundation-model comparison** on identical mammography splits (Mammo-CLIP vs RadDINO vs DINOv2 vs ImageNet baseline),
2. **Density-aware focal loss** that conditions α and γ on BI-RADS density bin (rather than on class frequency alone), and
3. **Cross-population validation matrix** with subgroup-stratified reporting across CBIS-DDSM (US), CMMD (Chinese), and RSNA (mixed).

Each pair has partial precedent. Mammo-CLIP and MammoDINO benchmark against a few peers but not on shared CBIS+CMMD+RSNA splits. Castiglioni 2024 studies imbalance plus density but for the density-classification target, not cancer detection. Mirai validates across countries but for risk modeling and only one Asian site. The simultaneous combination of all three has not been published.

This is the structural opening paper-03 fills.

---

## 3. Prior validation status of each foundation model

| Model | Pretraining domain | Validated on mammography | Cross-population evidence | Density-stratified report |
|---|---|---|---|---|
| **Mammo-CLIP** [Ghosh 2024] | Mammogram + report (in-house, US-skewed) | Yes (CBIS-DDSM, VinDr-Mammo) | No | No |
| **RAD-DINO** [Pérez-García 2024] | Chest X-ray (~5M+ images) | No (cross-modality medical SSL only) | Some robustness work [medRxiv 2026] | No |
| **DINOv2** [Oquab 2023] | Natural images (LVD-142M) | Indirect via [Baharoon 2024] radiology study | No mammography-specific | No |
| **ImageNet ResNet-50** | Natural images | Many single-dataset CBIS-DDSM papers | Few | Rare |

The asymmetry is informative. Mammo-CLIP has mammography pretraining but no cross-population test. RadDINO has medical-image breadth but never touched mammography. DINOv2 is a strong general SSL recipe but never specialised. ImageNet ResNet-50 is the historical default but has been outperformed by every domain-aligned alternative in the literature [reviews 1 and 2]. paper-03's contribution is to put all four on the same scale, with the same data, and the same loss family.

---

## 4. The BI-RADS density problem (clinical motivation + ML difficulty)

**Clinical motivation.** Boyd 2007 (NEJM) reported that women in the highest density quartile face 4-6× higher cancer risk and up to 17× higher interval-cancer risk than women in the lowest quartile. Mammographic sensitivity drops from ~85% in fatty breasts to 51-71% in extremely dense breasts [Wanders 2017, Kerlikowske 2015]. Approximately 8-10% of screening women have BI-RADS-d breasts. This is the single clearest case of a minority subgroup that is also the highest-risk subgroup, where the cost of a false negative is asymmetrically high.

**ML difficulty.** Three forces compound. First, BI-RADS-d cases are statistically rare in most public datasets, so vanilla cross-entropy underweights them. Second, the visual signal in a dense breast is structurally harder (overlapping fibroglandular tissue masks lesions). Third, training-set composition for foundation models is dominated by US/European cohorts where BI-RADS-a/b prevalence is higher, biasing learned representations away from the dense-breast feature manifold.

**Why density-aware focal loss specifically.** [Castiglioni 2024] showed vanilla MTL underperforms on the rare BI-RADS-d class without explicit reweighting. [Cui 2019, Cao 2019, Menon 2021] are class-frequency-aware but subgroup-blind: they reweight by label, not by density bin. [Ridnik 2021] established the precedent of separate γ for different sample groups. paper-03 fuses these: a focal-style modulating term whose α and γ depend on the BI-RADS density bin, layered on top of foundation-model fine-tuning. That fusion is the methodological novelty.

---

## 5. Cross-population evidence (empirical AUC drops and regulatory drivers)

**Empirical drops** (assembled across review 4 papers):
- Median AUC drop on external validation: ~0.03, with specificity drops up to 24 percentage points [Garcia-Carretero 2025].
- Chest X-ray cross-site drop: up to 20 percentage points [Yang 2024, Nature Medicine].
- RSNA Challenge top algorithms: 16-percentage-point sensitivity gap between US (52.0%) and Australian (68.1%) cohorts [Radiology 2025].
- Mirai cross-country C-index: 0.81 (Karolinska, Sweden), 0.79 (Taiwan), 0.76 (MGH, US) [Yala 2022].
- McKinney 2020: asymmetric UK to US transfer.
- Race recognition from raw images [Banerjee 2022, Lancet Digital Health]: confirms images carry population signal even after corruption, so "color-blind" pipelines do not exist.

**Density distribution shift.** [Cui 2022] documents that Asian women (CMMD) carry higher BI-RADS C/D fractions (~60-70%) than CBIS-DDSM (~40%). [McCormack and dos Santos Silva 2006; Korean Radiology 2022] confirm Asian women have systematically higher density even after BMI/age adjustment, with a different spatial pattern. The dose-response between density and cancer risk is also weaker in Chinese women, which means a US-trained model cannot rely on US-fitted density priors.

**Regulatory drivers.**
- FDA 2024 draft guidance ties clearance to representative training data, predetermined change control, and post-market monitoring. Race/ethnicity reporting is missing from over 80% of 510(k) submissions.
- EU AI Act 2024/1689 (in force August 2024; medical-device obligations from August 2027) classifies AI medical devices as high-risk and mandates representative datasets, transparency, and post-market monitoring.

paper-03 lands inside the policy window where regulators are explicitly asking for evidence the field has not yet routinely produced.

---

## 6. The ablation map: what's been studied vs what we need to study

| Cell | Foundation-model benchmark | Density-aware loss | Cross-population CBIS+CMMD+RSNA | Status |
|---|---|---|---|---|
| 1 | Yes | No | No | Mammo-CLIP, MammoDINO, VersaMammo (own splits) |
| 2 | No | Yes (density-as-target) | No | Castiglioni 2024 |
| 3 | No | No | Yes (single model) | Mirai (risk only, Yala 2022) |
| 4 | Yes | No | Yes (chest X-ray) | Yang 2024 |
| 5 | Yes | Yes | No | absent |
| 6 | Yes | No | Yes (mammography detection) | absent |
| 7 | No | Yes (cancer target) | Yes | absent |
| 8 | **Yes + Yes + Yes** | | | **paper-03** |

Cells 5, 6, 7 are partial gaps. Cell 8 is the clean opening. Each sub-review confirmed independently that nobody has published in cell 8.

---

## 7. Top 20 master reference list (priority tier)

**Priority A (must-cite, anchor refs, tier-1 venues):**

1. [Lin 2017] Focal Loss for Dense Object Detection. ICCV. (loss methodology backbone)
2. [Cui 2019] Class-Balanced Loss Based on Effective Number of Samples. CVPR. (long-tail baseline)
3. [Cao 2019] LDAM Loss. NeurIPS. (long-tail baseline)
4. [Menon 2021] Long-tail Learning via Logit Adjustment. ICLR. (loss baseline)
5. [Boyd 2007] Mammographic Density and Risk of Breast Cancer. NEJM. (clinical anchor)
6. [Oquab 2023] DINOv2: Learning Robust Visual Features without Supervision. arXiv 2304.07193. (benchmark model)
7. [Pérez-García 2024] RAD-DINO. arXiv 2401.10815. (benchmark model)
8. [Ghosh 2024] Mammo-CLIP. MICCAI 2024. (benchmark model)
9. [McKinney 2020] International evaluation of an AI system for breast cancer screening. Nature 577. (cross-population precedent)
10. [Yala 2022] Multi-Institutional Validation of Mirai. JCO 40(16). (multi-country mammography)

**Priority B (strong supporting evidence):**

11. [Yang 2024] The limits of fair medical imaging AI in real-world generalization. Nature Medicine. (cross-site drop magnitude)
12. [Larsen 2024] AI Performance by Mammographic Density in BreastScreen Norway. Radiology. (density-stratified clinical evidence, n=99,489)
13. [Drukker 2025] Subgroup Evaluation in DL Mammography ROI Classification. PLOS Digital Health. (subgroup methodology)
14. [Castiglioni 2024] MTL in Density Classification under Class Imbalance. Springer LNCS. (closest density-imbalance prior)
15. [Seyyed-Kalantari 2021] Underdiagnosis bias in chest X-ray AI. Nature Medicine 27. (fairness framing)
16. [Obermeyer 2019] Dissecting racial bias in a deployed algorithm. Science 366. (bias framing)
17. [Garcia-Carretero 2025] Generalizability of AI in radiology: systematic review. (median external drop)
18. [Cui 2022] CMMD data descriptor. (Chinese cohort dataset)
19. [Wu 2018] Breast Density Classification with Deep CNNs. (density classifier baseline)
20. [Ricci Lara 2024] Fairness in Medical Image Analysis: Systematic Review. npj Digital Medicine. (fairness method choice)

**Priority C (for related work breadth, included if space):**
- [Zhang 2022] ConVIRT (medical VL contrastive parent)
- [Tiu 2022] CheXzero (Nature BME, zero-shot medical VL)
- [Zhou 2023] RETFound (Nature, domain-specific FM precedent)
- [Ma 2024] MedSAM (Nat Commun, SAM medical adaptation)
- [Banerjee 2022] AI race recognition (Lancet Digital Health)
- [Baharoon 2024] DINOv2 on radiology benchmarks
- [FairMedFM 2024] NeurIPS Datasets and Benchmarks
- [Nahar 2025] Attention Density Ensemble VinDr (binary density SOTA)
- [RSNA Challenge meta-analysis 2025] Radiology
- [EU AI Act 2024/1689] policy citation

---

## 8. Implications for the paper-03 manuscript

(a) **Introduction lead.** Open with the 51-71% sensitivity in dense breasts versus ~85% in fatty breasts [Boyd 2007, Larsen 2024], frame BI-RADS-d as both minority (8-10%) and highest-risk (4-6× cancer risk), then connect to cross-population evidence: Asian cohorts carry 60-70% C/D density [Cui 2022], so US-trained models face a guaranteed distribution shift. Close on the regulatory pressure (FDA 2024, EU AI Act).

(b) **Related Work structure.** Three subsections: Foundation Models in Medical Imaging (review 1), Mammography AI 2023-2026 (review 2), Class Imbalance and Subgroup Performance (reviews 3 and 4 merged). End each subsection by naming what is missing in that thread that paper-03 supplies.

(c) **Methodology positioning.** Frame the density-aware focal loss as a subgroup-aware extension of [Lin 2017], cite [Cui 2019, Cao 2019, Menon 2021] as the long-tail lineage, and [Ridnik 2021] for the asymmetric-γ precedent that justifies different γ_d per density bin. Baselines must include vanilla CE, vanilla focal, CB-focal, LDAM-DRW, and logit-adjusted softmax. Skipping any of these draws reviewer fire at MDPI Diagnostics.

(d) **Reporting standard.** Per-density AUC, per-population AUC, per-density-by-population matrices, sensitivity at fixed specificity, and full ROC curves. [C5 Ricci Lara 2024] and [C6 Drukker 2025] set the methodological precedent the journal will expect.

(e) **Honesty on operating points.** RSNA Challenge top algorithms cap at ~48% sensitivity / 99.5% specificity. Reporting only AUC hides this. We follow the [Radiology 2025] precedent and publish the operating-point table.

---

**Word count:** approximately 1,920 words.
**Status:** M1b synthesis complete. Ready for Khaitoon review and CEO sign-off before M2 method-locking.
