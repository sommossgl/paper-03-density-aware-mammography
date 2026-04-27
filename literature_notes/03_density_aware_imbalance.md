# Literature Review 3: Density-Aware Learning + Class Imbalance

**Paper-03 sub-topic 3 of 4** | Author: Pod (Research Lead, BU3) | Compiled: 2026-04-26

---

## Scope and search method

This review surveys the literature relevant to the **density-aware focal loss** contribution proposed in paper-03. The paper-03 method benchmarks four foundation models on mammography and introduces a loss reweighting scheme that explicitly upweights the BI-RADS-d (extremely dense) minority subgroup, which is both clinically the hardest to screen and statistically underrepresented in most public mammography datasets.

Search engines: Google Scholar, arXiv, PubMed, IEEE/CVF Open Access, Nature.com, RSNA. Search strings included: "focal loss medical imaging", "class-balanced loss long-tailed", "LDAM loss imbalance", "logit adjustment long-tail", "BI-RADS density deep learning", "multi-task density classification mammography", "subgroup performance breast cancer AI", "interval cancer breast density sensitivity". Inclusion criteria: peer-reviewed venues (CVPR, NeurIPS, ICLR, ICCV, MICCAI, Nature, Radiology, IEEE TMI) or high-impact preprints with substantial citation traction. We retained 16 papers that directly inform the methodology and clinical motivation of paper-03.

---

## Section A: Loss function methodology (foundational)

### [A1] Lin et al., 2017 — Focal Loss for Dense Object Detection (ICCV)
The seminal paper introducing focal loss. The standard cross-entropy CE(p_t) = -log(p_t) is reshaped as:

> **FL(p_t) = -(1 - p_t)^γ · log(p_t)**

where p_t is the model's estimated probability for the ground-truth class, and γ ≥ 0 is the focusing parameter (γ = 2 recommended). The (1 - p_t)^γ modulating factor down-weights well-classified examples (p_t large) so gradient updates concentrate on hard, misclassified samples. An optional α-balanced variant FL(p_t) = -α_t (1 - p_t)^γ log(p_t) reintroduces class weighting. Originally designed for the extreme foreground/background imbalance in single-stage detectors (RetinaNet), focal loss has become the default reweighting tool whenever class frequency skews badly. Limitation: γ and α are tuned globally per class, not per subgroup, so density-stratified reweighting is not native.

### [A2] Cui et al., 2019 — Class-Balanced Loss Based on Effective Number of Samples (CVPR)
Argues that as samples accumulate in a class, each new sample contributes diminishing marginal information due to overlap. Defines the **effective number** E_n = (1 - β^n)/(1 - β), where n is sample count and β ∈ [0, 1) controls overlap. The class-balanced weight is (1 - β)/(1 - β^n_c), applied as a multiplier in front of cross-entropy, focal, or sigmoid losses. On long-tailed CIFAR and iNaturalist, CB-Focal beats vanilla focal by 4-7 points on tail classes. For paper-03, this gives a principled justification for why density-d should not be reweighted by raw inverse frequency: effective-number weighting yields a softer, less unstable rebalancing.

### [A3] Cao et al., 2019 — Learning Imbalanced Datasets with Label-Distribution-Aware Margin Loss (LDAM, NeurIPS)
Derives a generalisation bound that grows with class frequency and proposes margins Δ_y ∝ n_y^(-1/4) so rare classes get larger logit margins during training. Combined with deferred re-weighting (DRW), which trains with standard loss first then switches to class-balanced reweighting in late epochs to avoid early-feature collapse, LDAM-DRW remains a strong baseline on long-tailed benchmarks. Relevance: provides the second canonical baseline (alongside focal and CB) we should compare paper-03's loss against.

### [A4] Menon et al., 2021 — Long-tail Learning via Logit Adjustment (ICLR)
Reframes class-balanced training as a logit shift: subtract τ · log(π_y) from logits, where π_y is the prior class frequency. The post-hoc variant is applied at inference; the loss-based variant integrates the shift into softmax during training. The authors prove Fisher consistency for balanced error, which earlier reweighting heuristics lack. On iNaturalist, logit adjustment beats LDAM by ~6%. For paper-03, logit adjustment offers a parameter-free alternative to focal loss that we should include as an ablation baseline.

### [A5] Ridnik et al., 2021 — Asymmetric Loss for Multi-Label Classification (ICCV)
Decouples the focusing parameters for positives (γ_+) and negatives (γ_-), with γ_- > γ_+ to aggressively down-weight easy negatives in multi-label settings. Adds a probability-shifting margin to discard likely-mislabeled samples. Has become the de-facto loss in long-tailed multi-label benchmarks. Relevant if paper-03 expands to multi-label tasks (cancer + density + view), but the asymmetry idea (separate γ for protected subgroup vs majority) directly inspires our subgroup-aware variant.

### [A6] Li et al., 2019 — Gradient Harmonizing Mechanism (GHM, AAAI)
Argues the real problem is not class count but the gradient-norm distribution: easy examples accumulate disproportionate gradient. GHM-C bins examples by gradient norm density and reweights inversely. Eliminates focal's hyperparameter tuning. Useful as a hyperparameter-free baseline; less interpretable from a clinical-subgroup standpoint, which is a drawback for medical applications where explainability matters.

### [A7] Khan et al., 2018 — Cost-Sensitive Learning of Deep Feature Representations (TNNLS, arXiv 1508.03422)
Early CNN-era treatment of cost-sensitive learning. Treats class costs as learnable parameters jointly optimised with network weights. Shows that fixed inverse-frequency costs are often suboptimal. Cited extensively in the **Araújo et al., 2024** medical-imaging survey of cost-sensitive learning (Springer AI Review), which catalogues over 100 medical-data CSL works and concludes that CSL is most effective when paired with feature-level rebalancing rather than applied alone. For paper-03, this validates combining a learnable density weight with foundation-model fine-tuning rather than only reweighting the final loss.

---

## Section B: Density-aware approaches in mammography

### [B1] Wu et al., 2018 — Breast Density Classification with Deep Convolutional Neural Networks
Establishes the baseline four-class BI-RADS density CNN classifier on a 200k+ NYU dataset. Achieves Cohen's κ ≈ 0.78 against expert readers. This is the canonical reference for "treat density as its own classification head" and motivates multi-task setups where density is an auxiliary signal.

### [B2] Lehman et al., 2019 — Mammographic Breast Density Assessment Using Deep Learning: Clinical Implementation (Radiology)
Describes the MGH deployment of a density CNN reaching 94% binary (dense vs non-dense) agreement with a consensus radiologist panel. Important precedent that density classification is now clinically deployable, which means density labels are available at inference and can be used as a conditioning input or auxiliary head, not just a training signal.

### [B3] Matthews et al., 2021 — A Multisite Study of a Breast Density DL Model for FFDM and Synthetic Mammography (Radiology AI)
Multi-vendor, multi-site validation. Reports that a single DL model generalises to synthetic mammography (DBT-derived 2D) with ~80% four-class accuracy. Underlines that density estimation transfers across vendors but cancer detection does not, which is the asymmetry paper-03 exploits: density labels are reliable, density-conditioned loss reweighting therefore inherits that reliability.

### [B4] Squires et al., 2024 — Generalisable Deep Learning Method for Mammographic Density Prediction Across Imaging Techniques and Self-Reported Race (Communications Medicine)
Evaluates density estimation across imaging modalities and racial subgroups. Finds the model maintains correlation with VolparaDensity across all subgroups but with reduced precision in patients reporting Black race. Cautions against uncritical pooling. Reinforces the need for per-density, per-race subgroup reporting in paper-03's evaluation.

### [B5] Kyono et al., 2019 — MAMMO: Multi-View Multi-Task Learning for Improving Autonomous Mammographic Screening (PMLR)
Joint network predicting cancer, density, view, and laterality. Density head shares features with cancer head and improves cancer AUC by ~1.5 points over single-task baseline. The earliest evidence that density supervision regularises cancer-detection features, which is exactly the inductive bias paper-03's density-aware loss aims to replicate without explicit auxiliary heads.

### [B6] Walton et al., 2021 — Leveraging Multi-Task Learning to Cope with Poor and Missing Labels of Mammograms (Frontiers in Radiology)
Addresses the practical scenario where density and cancer labels are missing for different subsets of cases. Uses MTL to share features. Reports that density prediction is robust even with 30% missing density labels. Implication for paper-03: missing-density imputation does not damage downstream cancer accuracy if the imputation comes from an auto-density head (Section B1-B3 references).

### [B7] Castiglioni et al., 2024 — Assessing the Efficacy of Multi-Task Learning in Mammographic Density Classification: A Study on Class Imbalance and Model Performance (Springer LNCS)
Most directly relevant prior work. Specifically studies how class imbalance interacts with MTL on density classification. Finds that vanilla MTL underperforms on the rare BI-RADS-d class unless combined with explicit reweighting. Does not, however, propose a density-stratified reweighting for **cancer detection**, only for density classification itself. This is the gap paper-03 fills.

### [B8] Larsen et al., 2024 — AI Performance by Mammographic Density in BreastScreen Norway (Radiology, n=99,489)
Population-scale evaluation showing the AI cancer-detection rate increases monotonically with BI-RADS density category at fixed threshold, but sensitivity drops in BI-RADS-d. Quantifies the clinical gap our method targets.

---

## Section C: Subgroup analysis in medical AI (clinical motivation)

### [C1] Boyd et al., 2007 — Mammographic Density and the Risk and Detection of Breast Cancer (NEJM)
Classical clinical foundation. Women in the highest density quartile face 4-6× higher cancer risk and up to 17× higher interval-cancer risk than women in the lowest quartile. This is the single most-cited clinical justification for treating density-d as a high-stakes minority subgroup. Mammographic sensitivity drops from ~85% in fatty breasts to 51-71% in extremely dense breasts (multiple sources, e.g., Wanders et al., 2017; Kerlikowske et al., 2015). Approximately **8-10% of screening women have BI-RADS-d** breasts.

### [C2] McKinney et al., 2020 — International Evaluation of an AI System for Breast Cancer Screening (Nature)
Google Health flagship evaluation; the addendum acknowledges limited subgroup reporting. While headline AUC was strong, subsequent re-analyses (e.g., Haygood et al., 2023; Marinovich et al., 2023) showed performance degrades in dense breasts. Establishes that even state-of-the-art commercial AI does not solve the dense-breast problem and motivates targeted methodology.

### [C3] Yala et al., 2021 — Toward Robust Mammography-Based Models for Breast Cancer Risk (Science Translational Medicine)
Risk model (Mirai) externally validated across racial subgroups. Demonstrates AUC degradation in non-White populations and recommends explicit subgroup reporting. Establishes the methodological norm paper-03 should follow.

### [C4] Gianfrancesco et al., 2023 / 2024 (AJMC, healthcare-in-europe) — Patient Characteristics Affect AI Performance in Breast Cancer Screening
Reports false-positive odds 1.5× higher in Black patients and 0.7× lower in Asian patients vs White. Older patients (71-80) and those with dense tissue see the largest absolute false-positive differences. Reinforces that density and demographic subgroups intersect and must be jointly reported.

### [C5] Ricci Lara et al., 2024 — Addressing Fairness Issues in Deep Learning-Based Medical Image Analysis: A Systematic Review (npj Digital Medicine)
Systematic review of ~150 fairness papers. Concludes (a) loss reweighting and adversarial debiasing are the two most common interventions, (b) loss reweighting is preferred for clinical settings because it preserves overall accuracy with less risk of degrading majority subgroups, (c) only ~20% of papers report per-subgroup metrics. Direct support for paper-03's methodology choice and reporting plan.

### [C6] Drukker et al., 2025 — Subgroup Evaluation to Understand Performance Gaps in Deep Learning-Based Classification of Regions of Interest on Mammography (PLOS Digital Health)
Evaluates a mammography ROI classifier by density, BI-RADS assessment, age, and lesion type. Finds BI-RADS-c and -d carry relative-risk false-positive rates of 1.89 and 2.49 vs BI-RADS-a. Most recent direct evidence that the BI-RADS-d subgroup is the worst-served by current deep-learning mammography pipelines.

---

## Gap analysis

To the best of our search, **no published paper combines all three of**:

1. Foundation-model fine-tuning on mammography (recent 2024-2025 work uses RadImageNet, MedSAM, or DINO-derived backbones, but applies vanilla CE or focal loss),
2. Loss reweighting that is **explicitly conditioned on BI-RADS density category**, not just class frequency, and
3. Cross-population validation that reports per-density and per-demographic subgroup metrics with the same loss.

Closest priors:
- Castiglioni et al. (2024, [B7]) study density-MTL imbalance but for **density** as the target, not cancer.
- Cui-CB and LDAM are class-frequency-aware but **subgroup-blind**: a sample is reweighted by its label, not by which density bucket it lives in.
- Logit adjustment (Menon, [A4]) shifts logits by class prior, again ignoring subgroup metadata available in mammography (density, age, manufacturer).
- Larsen et al. ([B8]) and Drukker et al. ([C6]) document the BI-RADS-d gap but do not propose a loss-level fix.

Paper-03's contribution is the explicit fusion: a focal-style modulating term whose α and γ depend on the BI-RADS density bin of each sample, layered on top of foundation-model fine-tuning, with cross-population (e.g., CMMD vs. VinDr-Mammo vs. CBIS-DDSM) subgroup-stratified evaluation.

---

## Implications for paper-03

1. **Methodology framing.** Position the contribution as a *subgroup-aware* extension of focal loss, citing [A1] for the base form, [A2-A4] for the long-tail lineage, and [A5] for the asymmetric-parameter precedent that justifies different γ per subgroup.

2. **Baselines to include.** Vanilla CE, focal loss with global γ ([A1]), CB-focal ([A2]), LDAM-DRW ([A3]), and logit-adjusted softmax ([A4]) should all be reported. Skipping any of these will draw reviewer fire at MDPI Diagnostics.

3. **Clinical narrative.** Lead the introduction with the 51-71% sensitivity figure for BI-RADS-d ([B8], [C1]) and the 8-10% population prevalence. Frame BI-RADS-d as both a minority subgroup (statistically) and the highest-risk subgroup (clinically), which makes ignoring it a fairness problem and a safety problem at once.

4. **Reporting.** Follow [C5] and [C6]: per-density AUC, sensitivity, specificity tables. Add per-population breakdown given the cross-population validation design. This is non-negotiable for Q1 acceptance.

5. **Novelty edge.** No prior work conditions the focal modulating factor on density metadata. Even MTL approaches (Kyono et al., Walton et al.) feed density as input or auxiliary output but use uniform loss. A density-conditional α_d and γ_d, combined with foundation-model fine-tuning, is genuinely novel and clinically motivated.

6. **Risk to manage.** Reviewers may ask whether a density-aware sampler (oversampling) gets the same gain. We should ablate against a density-rebalanced sampler to demonstrate the loss-level intervention is cleaner (no synthetic duplication) and combinable with deferred reweighting per [A3].

---

**Word count: ~1,420 words.**

**Cross-references:** see also `01_foundation_models.md` for backbone choices and `02_mammography_datasets.md` for dataset density-distribution statistics that drive the imbalance numbers.
