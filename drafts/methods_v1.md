# 3. Materials and Methods

## 3.1 Datasets

We work with three public mammography cohorts and reserve a fourth for optional held-out validation. The training spine is CBIS-DDSM [18], a US film-digitized collection of 3,568 biopsy-confirmed cases drawn from 1,566 unique patients. Metadata splits cleanly into mass (1,696 cases) and calcification (1,872 cases) subsets shipped in train and test CSVs. Pathology labels are MALIGNANT (1,457, 40.8%), BENIGN (1,429, 40.1%), and BENIGN\_WITHOUT\_CALLBACK (682, 19.1%). Per standard CBIS practice we collapse BENIGN\_WITHOUT\_CALLBACK into BENIGN, leaving a roughly 60/40 benign-to-malignant balance. BI-RADS density bins (1 through 4) are present for every CBIS case.

The cross-population test cohort is CMMD [18], a Chinese biopsy-confirmed dataset with 1,872 records over roughly 1,775 patients. CMMD skews heavily malignant (1,316 cases, 70.3%) because it was assembled as a cancer-enriched series rather than a screening cohort. Patient ages range from 17 to 87 (mean 47.4, median 46), well below typical US screening age. Critically, CMMD ships no per-image BI-RADS density, so we treat density as a derived attribute (Section 3.5) and validate the auxiliary classifier on a 100-case radiologist-relabeled subset.

The third cohort is the RSNA Screening Mammography 2023 release of 54,706 images at roughly 2.1% cancer prevalence. We use a 15,000-image stratified subset for per-density work, balanced on cancer label and density bin where present, with site held proportionally. Random seeds and sampler configuration ship with the code drop.

INbreast (115 full-field cases with density labels) is reserved for an optional held-out pass and is not part of the headline statistics.

All three primary datasets are publicly available through TCIA or Kaggle under their respective data-use agreements (CC BY for CBIS-DDSM and CMMD, RSNA Challenge terms for RSNA). Our use is limited to retrospective de-identified imaging analysis, which does not require additional IRB review at our institution. VinDr-Mammo was reviewed and excluded after weighing CITI training overhead against marginal acceptance lift; CITI status remains active through M7 in case a reviewer asks for a VinDr extension at revision.

**Table 1.** Dataset summary.

| Dataset | Patients | Cases / images | Prevalence | Density labels | Role |
|---|---|---|---|---|---|
| CBIS-DDSM | 1,566 | 3,568 | ~40% malignant after BWC collapse | Yes (BI-RADS 1-4) | Training + held-out test |
| CMMD | ~1,775 | 1,872 | 70.3% malignant | No (auxiliary classifier) | External cross-population |
| RSNA 2023 | screening cohort | 54,706 (15K stratified) | ~2.1% | Yes | External screening |
| INbreast | small | 115 | mixed | Yes | Optional held-out bonus |

## 3.2 Data Preprocessing

DICOM files are read with pydicom (v2.4). Each image is converted to single-channel float32, intensity-normalized to the modality LUT, and percentile-clipped at the 1st and 99th values to suppress outlier pixel intensities. A connected-component breast-region crop removes the background black, the patient-orientation tags, and the small machine-burn-in artifacts that survive in roughly 2-3% of CBIS scans. Two output resolutions are kept side by side: 518 × 518 for Mammo-CLIP fine-tuning (matching its pretraining recipe) and 1024 × 1024 for every other backbone. CLAHE (clip limit 2.0, tile 8 × 8) is an optional augmentation toggled per backbone and reported in the ablation table.

Mass and calcification cases are pooled with a binary lesion-type indicator that flows in alongside the image. Treating them as separate cohorts at first lets us audit per-lesion-type performance; we then combine them with a stratification flag for the D4 power table per Mossiinaja's recommendation. CBIS BENIGN\_WITHOUT\_CALLBACK is collapsed into BENIGN before any split. No pixel-level mask is required because our task is image-level classification.

## 3.3 Train/Validation/Test Splits

CBIS-DDSM is split via patient-disjoint GroupKFold on the 1,566 unique patient IDs, five folds. This rules out the multi-lesion-per-patient leakage that catches several published CBIS results. Mass and calcification are folded separately at first, then re-pooled with the stratification flag for combined-cohort runs (mass + calc D4 reaches roughly 554 cases, powering the D4 subgroup analysis). One fold is held out as the final CBIS test partition; the remaining four feed the train and validation rotation. CMMD and RSNA are external held-out cohorts: no patient or site from either touches training. INbreast is held out end-to-end.

## 3.4 Foundation Models (Backbones Compared)

We benchmark six backbones spanning natural-image, general-medical, and mammography-specific pretraining. Each is fine-tuned with a single classification head (two FC layers, GELU, dropout 0.1).

(i) **ImageNet ResNet-50** (torchvision). Roughly 25.6 M parameters, 224 × 224 native input (we upsample). Included as a sanity baseline because it is still the most-cited mammography baseline in the literature.

(ii) **DINOv2 ViT-B/14** [6]. About 86 M parameters, pretrained on 142 M curated natural images with self-distillation. Public ViT-B/14 weights, 518 × 518 for the high-resolution path and 1024 × 1024 with the patch-14 grid otherwise.

(iii) **RAD-DINO** [7]. ViT-B/14, 86 M parameters, pretrained on roughly 5 M chest X-ray images by Microsoft. Public weights via Hugging Face. This backbone has not been validated on mammography in any peer-reviewed work to our knowledge, which is part of why we want it on the bench.

(iv) **Mammo-CLIP** [8]. Vision-language pretrained on a US-skewed mammogram-and-report corpus. Vision encoder is roughly 87 M parameters at 518 × 518. We use the public release and verify reproduction of the published CBIS-DDSM number to within ±0.01 AUC at M2 before any fine-tuning.

(v) **MammoDINO** [23]. Self-supervised mammography foundation model (preprint). Included as a 5th baseline if open weights are released by M2; otherwise the cell is dropped and disclosed in §4.

(vi) **Mammo-FM** [24]. Mammography vision encoder with zero-shot pathway (preprint). Same release-conditional rule.

For (iv) we audit pretraining overlap with CBIS-DDSM at M2; if contamination cannot be ruled out, H1 is demoted from causal to associational and disclosed in §4.

## 3.5 Density-Aware Focal Loss (Proposed Contribution)

The headline methodological contribution is a focal loss whose modulating constants α and γ are read from the BI-RADS density bin rather than the class label. Standard focal loss [1] uses

L_focal(p_t) = -α (1 - p_t)^γ log(p_t),

with α and γ shared across all samples. Density-aware focal loss replaces the shared (α, γ) with bin-specific (α_d, γ_d):

L_density(p_t, d) = -α_d (1 - p_t)^{γ_d} log(p_t),  d ∈ {a, b, c, d}.

Density is consumed at training time only and is not required at inference; the auxiliary head is detached at deployment.

We also support an auxiliary-task variant in which a 4-class density head runs in parallel with the cancer head, contributing an auxiliary cross-entropy loss:

L_total = L_main + λ · L_aux\_density,  λ ∈ [0.05, 1.0].

(α\_d, γ\_d) are tuned per bin via Bayesian optimization over α\_d ∈ [0.25, 0.75] and γ\_d ∈ [0, 5], on the patient-disjoint CBIS validation fold. We also run a coarse grid search (α ∈ {0.1, 0.25, 0.5, 0.75, 0.9}, γ ∈ {0.5, 1, 2, 3, 5}) to seed the BO and to sanity-check that the surface is not multimodal. Tuning is performed on validation only; the final test fold sees a single locked configuration.

For CMMD, where density is missing in metadata, Mossiinaja trains a 4-class density classifier on CBIS-DDSM (ResNet-50 backbone, cross-entropy, identical preprocessing) and applies it to CMMD. Validation runs on a 100-case CMMD subset that a KMITL radiologist co-author relabels; we report Cohen's kappa on that 100-case agreement set and require κ ≥ 0.7 before any CMMD per-density number is treated as primary. Cells that fail the κ threshold are reported as exploratory only.

## 3.6 Training Protocol

Optimizer is AdamW, weight decay 0.05. Learning rate warms from 1e-6 to a peak of 1e-4 over the first 2 epochs, then follows a cosine schedule down to 1e-6 across the remaining 48 epochs (50 total). Batch size is 32 per GPU on 4 × A100 80 GB, effective batch size 128. Mixed-precision training (fp16 with loss scaling) is on throughout. Early stopping triggers when validation AUC fails to improve for 8 consecutive epochs; we restore the best checkpoint by validation AUC.

Training-time augmentations: random horizontal flip (p = 0.5), random affine rotation in [-15°, +15°], random crop to 92% of the image then resize back to native, brightness and contrast jitter (±0.1), plus the optional CLAHE pass from §3.2. No mixup or cutmix; both interact poorly with focal-style loss surfaces in our pilot runs.

Each cell runs with three random seeds {42, 123, 7}; we report mean and 95% bootstrap BCa CI on every point estimate.

## 3.7 Evaluation Metrics

Primary metric is AUC-ROC. Secondary metrics are PR-AUC (which we lean on for prevalence-shift analysis), sensitivity at 90% and at 95% specificity, the Brier score, and Expected Calibration Error (ECE) computed with 15 equal-width bins per Guo et al. [21]. Per-density subgroup metrics are reported for D1, D2, D3, and D4 separately, and per-population subgroups are reported for CBIS, CMMD, and RSNA. Reliability diagrams accompany the ECE numbers. Sensitivity-at-fixed-specificity is computed at the cohort-specific 95%-specificity operating point so that prevalence does not contaminate the comparison.

DeLong's method [22] supplies AUC confidence intervals and paired AUC comparisons. We use 10,000-resample BCa bootstrap for AUC differences across cohorts and for sensitivity-lift CIs. Family-wise error across the 288-cell headline subgroup table (6 backbones × 4 density bins × 3 cohorts × 4 metrics) is controlled by Benjamini-Hochberg FDR at q = 0.05; pairwise headline contrasts use Holm-Bonferroni at α = 0.05 two-sided.

## 3.8 Cross-Population Transfer Protocol

The transfer evaluation is a 3 × 3 matrix over (CBIS, CMMD, RSNA) as both train and test cohorts. Headline cells: CBIS → CMMD, CBIS → RSNA, RSNA → CMMD, CBIS+RSNA → CMMD. Reverse arrows (CMMD → CBIS, RSNA → CBIS) are reported as secondary. CORAL and TENT are added as domain-adaptation baselines beyond simple test-time normalization.

The biggest confound is prevalence shift. CBIS sits at roughly 40% malignant, CMMD at 70%, RSNA at 2%. AUC is invariant to prevalence; sensitivity at fixed specificity is not. To separate population shift from prevalence shift we report three views: (a) natural-prevalence AUC and PR-AUC, (b) sensitivity and specificity at the cohort-specific 95%-specificity operating point, (c) a prevalence-balanced re-sampling of CMMD down to roughly 40% malignant matched to CBIS. View (c) is computed with paired bootstrap on the sampled-versus-natural difference, which gives a direct test of the population-shift component once prevalence is controlled.

## 3.9 Ablation Studies

We run six controlled ablations, each isolating exactly one variable. The "one variable per ablation" rule (per ตาดี #6) keeps reviewer interpretation clean.

**A1. Loss family.** Density-aware focal vs vanilla CE vs vanilla focal at γ = 2 vs CB-focal [2] vs LDAM-DRW [3] vs logit-adjusted softmax [4] vs density-rebalanced sampler. Run on two backbones (Stage-1 winner and ImageNet ResNet-50) so the loss effect can be cleanly separated from the backbone effect.

**A2. Auxiliary task weight λ.** λ ∈ {0, 0.1, 0.5, 1.0}, on the Stage-1 winning backbone, density-aware loss locked.

**A3. Backbone size.** Where ViT variants exist (DINOv2 S vs B vs L; Mammo-CLIP if released in multiple sizes), we run all three to see whether capacity drives the gap.

**A4. Input resolution.** 518 × 518 vs 1024 × 1024 on Mammo-CLIP and DINOv2.

**A5. Lesion-type pooling.** Mass-only vs Mass + Calc combined for the D4 subgroup, since mass D4 alone has only 153 CBIS cases and may be underpowered.

**A6. Pretraining domain.** Natural-image SSL (DINOv2) vs general-medical SSL (RAD-DINO) vs mammography SSL or VLM (Mammo-CLIP, MammoDINO, Mammo-FM), holding loss fixed.

## 3.10 Implementation Details

Training runs on 4 × NVIDIA A100 80 GB rented as a cloud burst on RunPod for 12-15 days; KMITL HPC is the mandatory fallback for re-runs and for the second-pass density classifier. Software stack: PyTorch 2.x, timm, HuggingFace transformers, MONAI for medical-image augmentation, scikit-learn for calibration utilities, pingouin for bootstrap statistics. CUDA 12.1, cuDNN 8.9. We pin every dependency in a pip-freeze and ship the exact Docker image hash so anyone can reproduce a single cell.

Code, fine-tuned weights, hyperparameter logs, and the random-seed manifest are released on GitHub and Hugging Face under MIT license at acceptance. Pre-print release happens at submission time. The reproducibility bundle includes patient-ID-level fold splits as CSV so a re-running team does not need to re-derive them.

## 3.11 Statistical Analysis Plan (Pre-registered)

We pre-register three hypotheses and the tests that adjudicate them.

**H1 (foundation-model superiority).** Best foundation model AUC on CBIS held-out exceeds the ImageNet ResNet-50 baseline by ≥ 0.03. Test: DeLong [22] paired AUC comparison at α = 0.05 two-sided, Holm correction across the 6 backbone-vs-baseline contrasts.

**H2 (density-aware loss benefit).** Density-aware focal loss raises BI-RADS-d sensitivity at 95% specificity by ≥ 3 percentage points over vanilla focal at γ = 2, on the Stage-1 winning backbone. Test: paired 10,000-resample BCa bootstrap on the sensitivity difference; H2 is supported only if the lower CI bound exceeds zero. The 5-point claim from §3 of the proposal is reported but not pre-registered as the decision threshold; 3 points is the registered threshold per Khaitoon's negative-result protocol.

**H3 (cross-population transfer).** Cross-population AUC drop CBIS → CMMD with our method is smaller than the drop suffered by ImageNet ResNet-50 under the same protocol. Test: Wilcoxon signed-rank on per-fold AUC drops, α = 0.05.

**Power calculation.** For SE(AUC) ≤ 0.02 we need at least 200 positives per cell at p ≈ 0.85. CBIS mass + calc D4 reaches roughly 554 cases with 220 positives, clearing the threshold (SE ≈ 0.024, reported with bootstrap CI). CMMD aggregate has 1,316 positives (SE ≈ 0.010, ample). CMMD D4 (auto-labeled) is estimated at 200-300 positives, adequate after the auxiliary classifier passes the κ ≥ 0.7 gate. RSNA D4 in the 15K stratified subset lands around 80-150 positives, which is borderline; we report wider CIs and mark D4 RSNA cells as exploratory if per-cell SE exceeds 0.04.

Any test not listed above is post-hoc and labeled exploratory in the manuscript.
