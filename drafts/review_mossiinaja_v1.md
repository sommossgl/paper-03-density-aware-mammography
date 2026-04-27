# Statistical/Data Review of research_proposal_v1.md
**Reviewer:** 📊 Mossiinaja (Data Analyst, BU3)
**Date:** 2026-04-27
**Target:** `papers/paper-03/drafts/research_proposal_v1.md`

---

## Verdict
**Revise & resubmit** before CEO sign-off. The scientific framing is solid and the gap (cell 8 in the master synthesis) is genuinely open. However, the proposal in its current form has several load-bearing statistical and data-protocol gaps that, if left unaddressed, will draw direct fire from a Diagnostics statistical reviewer and could derail the paper at M5 or M6. None of the gaps are fatal. All are fixable in v2 with concrete additions to Sections 5, 6, and 7.

---

## Critical issues (must fix before CEO sign-off)

### C1. Hidden assumption: CMMD has no BI-RADS density labels (proposal §5 contradicts §6 and §7)

Proposal §5 line 55 states: "All cohorts carry BI-RADS density labels suitable for subgroup analysis." This is **factually wrong**. Per `label_analysis.md` line 97 and 102, CMMD metadata has **no BI-RADS density field** (columns are: ID1, LeftRight, Age, number, abnormality, classification, subtype). Yet H3 (proposal lines 30-31) and Aim 3 (line 40) and Section 7 line 78 all promise per-density CMMD reporting (BI-RADS-c and BI-RADS-d transfer drop). This is a silent, unfunded promise.

**Why this is critical:** the entire H3 subgroup claim collapses if CMMD density is unavailable. Section 6 stage 3 also assumes per-density CMMD evaluation without explaining how density is obtained.

**Required fix in v2:** decide explicitly between (a) drop CMMD per-density claims and run only aggregate CMMD AUC + age-stratified CMMD, or (b) generate CMMD density labels via a pre-trained density classifier (Wu 2018, Squires 2024) trained/calibrated on CBIS-DDSM, with explicit noise budget (cite Castiglioni 2024 4-class macro-F1 ~0.6 as the realistic upper bound on auto-density quality). If (b), state the auto-classifier becomes a methodological dependency that requires its own sensitivity analysis.

### C2. Sample-size adequacy not justified for the per-density-by-population matrix

The proposal targets AUC differences of 0.03 (H1) and a sensitivity lift of 5 points at fixed specificity (H2). To detect those reliably the per-cell positive count matters, not just totals.

Rule-of-thumb for AUC SE around 0.02 (which is what you need for a 0.03 between-arm contrast at α=0.05, two-sided): roughly 200 positives per cell. Applying that to the proposal:

| Cell | Estimated positives | Adequate for AUC SE 0.02? |
|---|---|---|
| CBIS mass D4 (full set) | 62 malignant | **No, severely underpowered** |
| CBIS mass+calc D4 combined | ~554 cases (label_analysis L78); est. ~220 malignant | Borderline, OK for aggregate but not for held-out test split |
| CBIS held-out test, mass D4 only | 44 total cases (label_analysis L84) | **No, far too small** |
| CMMD per-density (if auto-labeled) D4 subgroup | unknown until labels generated | unclear, assume small given Asian young cohort skew |
| RSNA cancer-positive in 15K stratified subset | RSNA full set has ~2.1% cancer prevalence → ~315 positives total | aggregate OK, but per-density subgroup will dilute fast |

**Required fix in v2:** add a sample-size table to Section 5 listing positives per cell for each subgroup × population × split. For cells with fewer than 100 positives, the proposal should pre-commit to one of: (a) pool mass+calc, (b) pool D3+D4 as "high-density" binary, (c) report the cell with explicit "underpowered, exploratory" labeling, or (d) widen confidence intervals via bootstrap and report them. Promising "BI-RADS-d sensitivity ≥5pp lift" without a power statement is a reviewer red flag.

### C3. Statistical methodology under-specified (proposal §6 and §7 are silent on this)

The proposal lists metrics (AUC, sensitivity at 95% specificity, Brier, ECE, calibration curves) but does **not** specify:

1. **Confidence interval method for AUC.** DeLong is the standard for paired comparisons on the same test set. Bootstrap (2,000-10,000 resamples, BCa) is standard for between-population AUC differences. The proposal mentions neither.
2. **Hypothesis test for the H1 0.03 AUC gap.** DeLong test for paired ROC, with Bonferroni or Holm correction across the 6 pairwise model comparisons (4 backbones choose 2).
3. **Multiple-testing correction.** With 4 backbones × 6 loss variants × 3 populations × 4 density bins = 288 cells, the family-wise error rate balloons. Even restricted to headline subgroup contrasts, FWER control is needed. Cite Benjamini-Hochberg FDR or hierarchical testing.
4. **Calibration test.** Brier and ECE are listed as point estimates only. Hosmer-Lemeshow or spiegelhalter z-test with bootstrap CI is the journal-grade reporting standard.
5. **Sensitivity-at-fixed-specificity test.** The H2 sensitivity comparison needs a McNemar-like paired binary test or bootstrap CI on the difference, not just a point-estimate gap.

**Required fix in v2:** add a "Statistical Analysis" subsection to §6 listing the test for each metric, the CI method, the multiplicity correction strategy, and the pre-registered alpha. Diagnostics' statistical reviewers expect this paragraph by paragraph.

### C4. Train/test split protocol does not address patient-level leakage

CBIS-DDSM has 3,568 cases across 1,566 unique patients (label_analysis L59), so **2.28 cases per patient on average**. Splitting by case (the default if you load the four CSVs naively) leaks patient information across train and test, inflating CBIS held-out AUC. The proposal §6 does not mention patient-level grouping, GroupKFold, or patient-disjoint splits.

Additionally, mass and calc are in separate CSVs (label_analysis L52-58). The proposal must state whether (a) a single model is trained on combined mass+calc, (b) two models are trained, or (c) mass+calc is added as an auxiliary task. Each choice changes the loss formulation and the per-density count tables.

**Required fix in v2:** §6 Stage 1 must state "all splits are patient-disjoint via GroupKFold on patient ID" and "mass and calc cases are pooled into a single training set with lesion-type indicator as input feature" (or whichever choice is made). Document that BENIGN_WITHOUT_CALLBACK is collapsed into BENIGN per standard practice (label_analysis L115).

---

## Major issues (should fix in v2)

### M1. Density-aware focal loss math is under-specified

Proposal §6 line 63 gives FL_density(p_t, d) = -α_d · (1-p_t)^{γ_d} · log(p_t), but does not specify:

1. **How α_d and γ_d are tuned.** Grid search ranges? Bayesian optimization? Held-out validation set? Constraint α_d sums to 1, or free? The current form implies 8 free hyperparameters (4 α_d + 4 γ_d), which is a lot to tune on a small validation set without regularization.
2. **Auxiliary task balance.** The synthesis suggests density may be predicted as an auxiliary head (Castiglioni 2024 angle), but the loss formula as written is a single-task loss with density used only as an indicator into α/γ. If density is auxiliary, the total loss is L = L_main + λ · L_density and λ needs a tuning protocol. The proposal does not commit either way.
3. **Density at inference time.** At test time on CMMD, if density is unavailable (issue C1), can the loss still be evaluated? The current form requires d at inference for α_d, γ_d. Clarify: density is only a training-time conditioner, and inference uses the trained logits as-is.

**Suggested fix:** add a half-page methodology block to §6 Stage 2 explicitly stating: "Density bin d is used only during training to select (α_d, γ_d). At inference, the network outputs are used as-is. We tune (α_d, γ_d) per bin via Bayesian optimization on the CBIS train/val split, with α_d ∈ [0.25, 0.75] and γ_d ∈ [0, 5], and report the searched configurations in the supplementary."

### M2. Cross-population transfer matrix is incomplete

§3 H3 and §6 Stage 3 specify CBIS → CMMD and CBIS → RSNA only. They omit:

1. **CMMD → CBIS reverse direction.** Without the reverse arrow you cannot distinguish "CBIS is harder" from "CBIS-trained models do not transfer." Mirai (Yala 2022) is criticized for this exact asymmetry.
2. **RSNA → CBIS and RSNA → CMMD.** RSNA at 54K is the largest cohort; if it is only used as a test set, you waste its training value. At minimum, run a "trained on RSNA, tested on CBIS+CMMD" arm as a sensitivity analysis.
3. **Combined-train, single-test.** Train on CBIS+RSNA, test on CMMD. This is the cleanest test of "more data, more population diversity."

**Suggested fix:** redraw the transfer matrix in §6 as a 3×3 table (rows = train cohort, columns = test cohort) and pre-commit to which cells will be reported as primary, which as secondary, and which as out-of-scope with justification.

### M3. Ablation design conflates two variables in Stage 2

§6 Stage 2 says "Apply the candidate loss to the best Stage-1 backbone." This means the ablation runs on **only one backbone**. If Mammo-CLIP is the Stage-1 winner and density-aware focal works on it, you cannot tell whether the loss benefit is backbone-specific or general. A reviewer will ask exactly this.

**Suggested fix:** in §6 Stage 2, run the loss ablation on at minimum two backbones (the best and the ImageNet baseline) so the loss-effect can be cleanly attributed. Document that the full 4-backbone × 6-loss grid is out of compute budget but the 2-backbone × 6-loss subset isolates the variable.

### M4. RSNA stratified ~15K subset selection criterion is unstated

§5 line 50 promises "~15K stratified subset" but does not state the stratification keys. Stratify by what: cancer label, density (if available), site, view (CC/MLO), age?

**Suggested fix:** §5 must state "stratified by cancer label and laterality, with site held proportionally" or similar. Without this, the 15K subset is not reproducible and a reviewer will reject the external-validation claim.

### M5. INbreast (n=115) is included as bonus but no role specified

§5 line 51 lists INbreast as "Bonus high-quality cohort." 115 cases is too small for primary AUC reporting (positive count likely 50-60). Either commit it to a specific narrow role (e.g., calibration sanity check, or qualitative failure-case visualization) or drop it from §5 to avoid scope creep.

**Suggested fix:** state INbreast is reserved for qualitative failure-case visualization on European cohort, not included in any AUC table.

---

## Minor issues (nice to have)

### N1. Reproducibility statement absent

The proposal does not list random seeds, hyperparameter ranges, code release plan, or weight release. MDPI Diagnostics now requires a reproducibility statement. Add a half-paragraph to §6 Stage 4 committing to: 5 seeds per experiment with mean and 95% bootstrap CI, full hyperparameter table in supplementary, code on GitHub under MIT or Apache-2.0, fine-tuned weights on Hugging Face.

### N2. Brier score and ECE are listed but not defined

§6 Stage 4 mentions Brier and ECE without operational definitions. Specify ECE binning (15 equal-width bins is the standard, see Guo 2017). Specify Brier on the held-out test set with 95% bootstrap CI.

### N3. Subtype-aware analysis flagged in label_analysis but not in proposal

`label_analysis.md` lines 25-32 and 119 flag CMMD subtype data (Luminal A 152, Luminal B 376, HER2 135, TN 86) as a bonus opportunity. The proposal does not mention this. If included, Triple Negative at n=86 is underpowered for standalone AUC; collapse to "luminal vs non-luminal" for power. If excluded, state explicitly that subtype is out of scope for paper-03 to prevent reviewer scope-pull.

### N4. Risk table in §9 omits the C1 hidden assumption

§9 should add a row: "CMMD has no BI-RADS density in metadata, blocking H3 per-density CMMD claim." Mitigation: pre-trained density classifier or drop per-density CMMD claim.

### N5. Class-balance handling of CMMD's 70% malignant skew is unaddressed

CMMD is biopsy-confirmed cancer-enriched at 70.3% malignant (label_analysis L20-23). This is a different test distribution from CBIS (~40% malignant) and RSNA (~2% malignant). AUC is invariant to prevalence but operating-point sensitivity at 95% specificity is not. The proposal must clarify whether sensitivity-at-95% is computed per cohort using cohort-specific thresholds (recommended) or a single CBIS-derived threshold (more honest about real-world deployment but degrades CMMD numbers).

### N6. Age stratification on CMMD missed

CMMD median age is 46 (label_analysis L40), well below typical US screening age. An age-stratified secondary analysis is cheap and addresses the population-shift narrative more directly than density alone.

---

## What's strong (keep)

1. The triple-confirmed gap framing in §8 is well-justified and the master synthesis cell-8 argument is genuinely defensible. This is publishable territory if executed cleanly.
2. The H1 quantitative target ranges (CBIS AUC 0.83 to 0.93, proposal §7) match the literature within reason and avoid unrealistic claims.
3. The risk table in §9 captures the right operational risks (compute overrun, Scispace, dataset choice). Good practice.
4. Compute budget at $1,000-$1,500 is realistic for the listed scope.
5. Including CB-focal, LDAM-DRW, and logit-adjusted softmax as ablations preempts the obvious reviewer ask. Good.
6. The Mirai-as-counterexample framing (one Asian site, risk not detection) is the right way to position cell 8.
7. Pre-registering H2 as falsifiable ("≥5 pp lift") with explicit fallback in §9 (negative-result reframing) is mature research design.

---

## Specific suggested edits

### Edit 1 (proposal line 55, §5)

> **Quote:** "All cohorts carry BI-RADS density labels suitable for subgroup analysis."

**Replace with:** "CBIS-DDSM provides BI-RADS density labels (1-4) for both mass and calc cases. RSNA Screening 2023 metadata includes density. CMMD does not include BI-RADS density in its metadata; we will derive density labels for CMMD using a pre-trained 4-class density classifier calibrated on CBIS-DDSM, with the resulting density estimates treated as noisy and flagged as such in subgroup tables. Sensitivity to density-classifier error is reported in the supplementary."

### Edit 2 (proposal §6 Stage 1, line 61)

> **Quote:** "Fine-tune each of Mammo-CLIP, RadDINO, DINOv2, ImageNet ResNet-50 on CBIS-DDSM using identical preprocessing..."

**Insert after this sentence:** "All train/validation/test splits are patient-disjoint via GroupKFold on patient ID (CBIS has 1,566 unique patients across 3,568 cases, average 2.28 cases per patient). Mass and calc CSVs are pooled with a binary lesion-type indicator. BENIGN_WITHOUT_CALLBACK is collapsed into BENIGN per standard CBIS practice. Each experiment runs 5 seeds; mean and 95% bootstrap CI (10,000 resamples, BCa) are reported."

### Edit 3 (proposal §6, after Stage 4)

**Add a new Stage 5: Statistical analysis plan.**

"AUC differences between paired models on the same test set are tested via DeLong's method with Holm correction across the 6 pairwise contrasts. AUC differences between cohorts (transfer drop) use 10,000-resample BCa bootstrap CIs. Sensitivity-at-fixed-specificity differences use McNemar's test on the binary classification at the cohort-specific 95%-specificity threshold. Brier and ECE are reported with bootstrap 95% CIs; ECE uses 15 equal-width bins per Guo 2017. Family-wise error across the headline subgroup table (4 densities × 3 populations) is controlled via Benjamini-Hochberg FDR at q=0.05. Pre-registered alpha for H1 and H2 is 0.05 two-sided."

### Edit 4 (proposal §5, append)

**Add a sample-size table:**

| Subgroup × cohort | Total cases | Positives (est.) | Adequate (≥200 pos)? |
|---|---|---|---|
| CBIS mass D4 train+test | 153 | 62 | No, pool with calc |
| CBIS mass+calc D4 combined | 554 | ~220 | Yes |
| CBIS held-out test D4 (mass+calc, 20% split) | ~110 | ~44 | No, exploratory only |
| CMMD aggregate (no density) | 1,872 | 1,316 | Yes for aggregate |
| CMMD per-density (auto-labeled, est.) | varies | varies | report with caveat |
| RSNA 15K subset, aggregate | 15,000 | ~315 | Yes for aggregate |
| RSNA 15K, per-density per-D4 | ~1,500 | ~32 | No, pool D3+D4 |

### Edit 5 (proposal §3 H3, line 30)

> **Quote:** "the drop will be largest for BI-RADS-c and BI-RADS-d subgroups due to the higher Asian dense-breast prevalence"

**Replace with:** "the drop will be most visible at higher density bins on cohorts where density is reliably labeled, with the CMMD subgroup analysis reported under the explicit caveat that CMMD density is auto-derived rather than radiologist-assigned."

---

## Recommended next actions

1. **Pod (Research Lead)** rewrites §5 to clarify CMMD density status (C1) and add the sample-size table (C2). Owner: Pod, due before CEO sign-off.
2. **Pod + Mossiinaja** add the Statistical Analysis subsection to §6 (C3). Owner: joint, due before CEO sign-off.
3. **Pod** updates §6 Stage 1 with patient-disjoint split language and BWC handling (C4). Owner: Pod, due before CEO sign-off.
4. **Pod + Khaitoon** decide the loss-ablation backbone scope (M3): single best backbone or 2-backbone subset. Owner: joint.
5. **Mossiinaja** prototypes the auto-density classifier on CBIS to estimate noise budget for CMMD (C1 fallback path). Owner: Mossiinaja, can begin now in parallel.
6. **Khaitoon** confirms whether subtype-aware analysis (N3) is in or out of scope for paper-03 vs paper-04. Owner: Khaitoon.
7. **ตาดี (Peer Reviewer)** does final cross-check on v2 against this review before CEO sign-off. Owner: ตาดี, after v2 lands.
8. **CEO** approves v2 (with all critical issues closed) before M2 method-locking starts.

---

**Sign-off:** 📊 Mossiinaja (Data Analyst, BU3), 2026-04-27.
**Status:** review delivered, awaiting v2 from Pod + Khaitoon.
