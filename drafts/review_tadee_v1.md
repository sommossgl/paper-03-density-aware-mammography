# Adversarial Peer Review of research_proposal_v1.md
**Reviewer:** 🔍 ตาดี (Peer Reviewer, BU3, simulating MDPI Diagnostics Reviewer 2)
**Date:** 2026-04-27
**Reviewer profile assumed:** Clinical radiologist with breast imaging fellowship plus medical AI publications. Has run AI tools on her own reading list. Sits on the editorial board for at least one breast imaging journal. Reviews aggressively because she has seen too many "another benchmark paper" submissions clog the literature.

---

## Verdict
**Major revision** (leaning toward Reject if the cross-population framing and statistical plan are not tightened). The proposal has a defensible structural gap and a sensible workplan, but at least four of the central claims are not as novel as the authors believe, the subgroup sample sizes do not support the BI-RADS-d sensitivity claims as currently stated, and the cross-population design conflates distribution shift with population shift in a way that will draw heavy fire.

---

## Top 5 most damaging concerns

1. **Novelty is overstated relative to MammoDINO, Mammo-FM, and Mammo-Bench.** The authors' own literature notes (02_mammography_sota.md, item 1 and item 13) acknowledge that MammoDINO already reports VinDr+RSNA+CMMD numbers and Mammo-Bench already aggregates seven datasets including CBIS-DDSM, INbreast, and CMMD. Yet neither of these is included as a baseline in the proposal. Claiming "first peer-reviewed open benchmark of these four backbones" is a narrow technicality that a hostile reviewer will read as cherry-picking the comparator set so that the gap survives.

2. **BI-RADS-d subgroup sample size cannot support a 5-percentage-point sensitivity claim with statistical confidence.** CBIS-DDSM has only 153 BI-RADS 4 mass cases (per the standard CBIS distribution that the team already knows about). Stratifying further by density bin within CBIS-DDSM leaves cell counts in the low double digits. A 5-point sensitivity difference at fixed 95% specificity in a cell of n=30 to n=80 will have a 95% confidence interval of roughly plus or minus 12 to 15 percentage points. The H2 effect size is below the noise floor.

3. **Cross-population design conflates distribution shift with population shift, and CMMD's 70% biopsy-enrichment makes the comparison unfair.** Training on CBIS-DDSM (US, biopsy-enriched, ~30% malignant) and testing on CMMD (Chinese, biopsy-enriched, ~70% malignant) measures at least three confounded effects simultaneously: ethnicity, scanner vendor distribution, and prevalence. The proposal cannot disentangle these without prevalence-matched subsampling or an explicit stratified bootstrap. Reporting "AUC drop from CBIS to CMMD" in this design is not a generalization claim, it is a confounded measurement.

4. **Density-stratified analysis on CMMD is not feasible as proposed.** CMMD's public TCIA release does not ship per-image BI-RADS density labels in the metadata (it ships ACR-derived approximations only when present, and the official descriptor in [Cui 2022] does not guarantee BI-RADS-d coverage at the patient level). The proposal repeatedly asserts "all cohorts carry BI-RADS density labels suitable for subgroup analysis" but provides no plan B if CMMD density labels are missing for a meaningful fraction of cases. This is a verifiable factual claim that a CMMD-experienced reviewer will check in 60 seconds and flag.

5. **No DeLong CIs, no multiple-testing correction, no bootstrap protocol described.** The proposal lists target AUC ranges to two decimals across four backbones, three populations, four density bins, and six losses. That is roughly 4 × 3 × 4 × 6 = 288 cells with point estimates. Reporting these without DeLong CIs, paired bootstrap for AUC differences, and Bonferroni or Holm correction for the family of comparisons is a methodological red flag that any statistically literate Reviewer 2 will catch immediately.

---

## Specific weaknesses (with quotes from proposal)

1. *"first peer-reviewed open benchmark of these four backbones on the same mammography task"* (Section 8, Contribution 1).
   Problem: this is a definitionally airtight claim because the authors picked the exact four. Add MammoDINO and Mammo-FM as baselines and the claim collapses. Reviewer 2 will demand: why are MammoDINO and Mammo-FM excluded when both are mammography-specific foundation models that predate this proposal and both already report on CMMD or RSNA?

2. *"BI-RADS-d sensitivity by at least 5 percentage points at fixed specificity, without degrading aggregate AUC"* (H2).
   Problem: pre-registered effect size with no power analysis. What is the smallest effect the study can detect at alpha=0.05, power=0.8, given the BI-RADS-d cell counts after density stratification on CBIS-DDSM held-out? Show the calculation. If the minimum detectable effect is 8 to 12 points, then a 5-point claim is structurally untestable.

3. *"Median drop in the 0.03 to 0.05 AUC range consistent with [Garcia-Carretero 2025]"* (H3).
   Problem: Garcia-Carretero pools 89 heterogeneous studies. Using a pooled median to anchor a specific study's expected drop is a category error. The drop on CBIS to CMMD specifically depends on scanner type distribution, image-acquisition era (CBIS-DDSM is film-digitized), and prevalence ratio. Pre-registering a specific range based on a meta-analytic median is statistically incoherent.

4. *"3,103 cases (~10K images)"* for CBIS-DDSM (Section 5).
   Problem: ~10K images is the mass-only subset count. CBIS-DDSM total image count is closer to 6,775 ROI images for masses plus 3,568 for calcifications. The proposal does not specify whether masses, calcifications, or both are the detection target. "Cancer detection" is ambiguous: image-level binary cancer vs. lesion-level localization vs. ROI patch classification. This must be locked at M2 or earlier.

5. *"~60-70% BI-RADS C/D"* for CMMD (Section 5).
   Problem: this number comes from density classification in the [Cui 2022] descriptor, but CMMD's BI-RADS density labels are not consistently provided per case in the public release. The 60-70% figure is for ACR-equivalent automated density on a subset, not a verified per-image BI-RADS d label. Verify and cite the exact CMMD-V2 metadata field used.

6. *"Apply the candidate loss to the best Stage-1 backbone"* (Section 6, Stage 2).
   Problem: this confounds backbone effect with loss effect. If Mammo-CLIP wins Stage 1 and you apply density-aware focal only to Mammo-CLIP, you cannot distinguish whether the loss generalizes or whether it interacts specifically with Mammo-CLIP's pretraining. Reviewer 2 will ask for the loss applied to all four backbones, not just the winner.

7. *"~15K stratified subset"* of RSNA (Section 5).
   Problem: stratification criteria not stated. Stratified by what: BI-RADS density, age, vendor, malignancy prevalence? Different stratifications produce different transfer estimates. Pre-register the stratification protocol.

8. *"Total: roughly 10-12 days of 4×A100 cloud burst"* (Section 6).
   Problem: optimistic. Reproducing Mammo-CLIP and RadDINO baselines alone is typically 3 to 5 days each because of preprocessing-pipeline reconciliation and reported-number reproduction. Then four backbones × six losses × three populations × four density bins runs into the hundreds of training and evaluation runs. The compute budget is undersized by at least 2x.

9. **Ethics statement is missing entirely.** No mention of IRB exemption letters, no statement that public datasets carry their own consent provenance (CBIS-DDSM, CMMD via TCIA license; RSNA via Kaggle competition license), no data-sharing protocol, no statement on whether predictions on identifiable patient images can be made public. MDPI Diagnostics requires a Declaration of Ethics section.

10. **No reproducibility commitment.** No mention of code release, weights release, hyperparameter sweep logs, or random seed counts. State up front whether the artifact is going to GitHub under an OSI license.

11. **No clinical-impact section that survives "so what" questioning.** The proposal stops at AUC numbers and false-negative analysis. What is the actionable change for a radiologist? Triage queue reordering? Recall rate threshold tuning? Standalone screening replacement? Secondary read? Without a deployment pathway claim, "AUC went up by 0.03 on CMMD" is a benchmark exercise, not a clinical contribution. MDPI Diagnostics Reviewer 2 lives in a clinic.

12. *"Mammo-CLIP 0.91-0.93"* on CBIS-DDSM (Section 7).
   Problem: the 0.91 figure for Mammo-CLIP in the literature is reported on RSNA zero-shot, not CBIS-DDSM fine-tuned. The expected-results table mixes datasets and inference modes. Reviewer 2 will read this as either careless or optimistic.

---

## Comparisons that are missing

- **MammoDINO comparison:** absent. MammoDINO (2025) is the most direct mammography-specific DINOv2 successor and reports VinDr-Mammo cancer AUC 0.918 plus CMMD BI-RADS F1 0.762 plus RSNA density numbers. Excluding MammoDINO from a head-to-head benchmark on mammography foundation models is indefensible. The authors' own SOTA notes flag MammoDINO as "Most directly relevant baseline." If the excuse is "not yet peer-reviewed," include it as a supplementary baseline anyway.
- **Mammo-FM comparison:** absent. Mammo-FM (2025) is a dedicated mammography vision encoder that supports zero-shot. It must be either included or explicitly excluded with reasons (preferably both: include it as a zero-shot baseline, and footnote any reproduction-difficulty reasons separately).
- **Mammo-CLIP zero-shot:** the proposal fine-tunes Mammo-CLIP but does not evaluate Mammo-CLIP zero-shot on CMMD and RSNA. Zero-shot transfer of a mammography VLM to CMMD is itself a clinically interesting result, and skipping it leaves a question Reviewer 2 will ask.
- **VersaMammo comparison:** absent. The literature notes flag VersaMammo (2025) as a mammography FM peer. It must be handled like Mammo-FM: either included or explicitly excluded with reasons.
- **MammoBench cross-dataset training comparison:** absent. The proposal does not test the alternative hypothesis that joint training on multiple datasets (Mammo-Bench style) outperforms the proposed single-source-plus-transfer design.
- **Domain adaptation baselines beyond test-time normalization:** the proposal mentions "simple adversarial DA" as an ablation. CORAL, TENT, and MMD-based DA are the standard mammography DA baselines. Skipping these leaves the cross-population narrative weaker than it needs to be.

---

## Alternative explanations for expected results

If H1 confirms (Mammo-CLIP > RadDINO > DINOv2 > ResNet-50 on CBIS-DDSM), alternative explanations the authors must rule out:
- Mammo-CLIP was pretrained on data overlapping with CBIS-DDSM at the patient level. Verify the Mammo-CLIP pretraining cohort and confirm no CBIS-DDSM contamination. If contamination cannot be ruled out, the H1 result is uninterpretable.
- Backbone capacity differences: ResNet-50 has 25M params, DINOv2-base has 86M, RadDINO has 86M, Mammo-CLIP encoder is a separate architecture entirely. If the gap is monotonic with parameter count, the result is "bigger is better," not "domain pretraining is better."
- Preprocessing-pipeline favoritism: each foundation model has a recommended preprocessing recipe. Forcing identical preprocessing across all four may handicap the natural-image baselines and inflate the apparent FM win. Run an ablation with each backbone's native preprocessing too.

If H2 confirms (density-aware focal lifts BI-RADS-d sensitivity by 5 pts), alternative explanations:
- Hyperparameter advantage: density-aware focal has more tunable parameters (α_a, α_b, α_c, α_d, γ_a, γ_b, γ_c, γ_d) than vanilla focal (α, γ). A like-for-like comparison must control for hyperparameter search budget. Otherwise the gain is from search, not from the loss form.
- Effective resampling: density-conditioned reweighting at the loss level is mathematically close to density-stratified oversampling. Without the explicit oversampling baseline (which the proposal does mention as an ablation, good), the loss-vs-sampler distinction is not clean.
- Calibration shift: BI-RADS-d sensitivity at fixed 95% specificity might rise simply because the loss shifts the operating threshold, with no actual ranking improvement. Report Brier score and reliability diagrams per density bin, not just sensitivity.

If H3 confirms (CBIS to CMMD AUC drop in 0.03-0.05 range):
- Prevalence shift accounts for a large fraction of the apparent AUC drop in any biopsy-enriched cohort comparison. The Garcia-Carretero meta-analytic median bundles prevalence-matched and prevalence-mismatched studies indiscriminately.
- Acquisition-era shift: CBIS-DDSM is film-digitized; CMMD is full-field digital. Image-quality shift alone causes large AUC drops independent of population.
- Annotation-protocol shift: CBIS-DDSM uses pathology-confirmed labels with one labeling protocol; CMMD uses Chinese clinical labels that may follow different BI-RADS assessment thresholds.

---

## Questions reviewer 2 will absolutely ask in revision

1. Why are MammoDINO, Mammo-FM, and VersaMammo excluded as baselines?
2. What is the minimum detectable effect for the BI-RADS-d sensitivity comparison given your stratified sample sizes? Show power calculations.
3. How will you statistically compare AUCs? Specify DeLong test, paired bootstrap, or both. State the multiple-testing correction.
4. CMMD does not consistently ship per-case BI-RADS density labels in its public release. Show the specific metadata field and the per-density per-cohort cell counts before claiming density-stratified analysis on CMMD is feasible.
5. How do you separate population shift (US vs. Chinese ethnicity, density distribution) from distribution shift (scanner vendor, acquisition era, prevalence)?
6. Was Mammo-CLIP's pretraining cohort verified to contain no CBIS-DDSM patients?
7. What is the operating-point performance? Sensitivity at recall 1.5%? False-positive rate at 95% sensitivity?
8. What is the IRB and data-use approval chain for this work?
9. Will weights, code, hyperparameters, and trained checkpoints be released under a permissive license?
10. Why is the loss applied only to the Stage-1 winning backbone? How does it generalize across backbones?
11. Are the AUC ranges in the Expected Results section a true pre-registration, and if results fall outside these ranges, will the paper still be submitted?
12. Why is RSNA used as a "mixed population" test set when RSNA is predominantly US-cohort, just from a different US health system than CBIS-DDSM? Calling RSNA "mixed population" overstates its diversity.
13. What is the clinical deployment scenario? Triage, second-read, standalone? At what operating point?
14. What is the false-positive rate on CMMD at the operating point that would be deployed?
15. How is the model fairness audited beyond density bins? Age, race (where available), tumor subtype?

---

## What would convince Reviewer 2 to accept

Concrete additions that would flip "major revision" toward acceptance:

1. Add MammoDINO and Mammo-FM as primary baselines (not optional, primary). Re-write Contribution 1 around the three-pop transfer matrix rather than the four-backbone selection.
2. Replace H2's 5-point absolute claim with a relative effect plus a power analysis. Pre-register the minimum detectable effect.
3. Run a prevalence-matched re-sampling of CMMD to a 30% malignant prevalence (matching CBIS-DDSM), report both prevalence-natural and prevalence-matched transfer AUCs. This separates prevalence shift from true population shift.
4. Verify CMMD per-case BI-RADS density label availability before submission. If labels are missing for a fraction, state the exact fraction and propose either an automated density classifier (with disclosed error rate) or restrict density-stratified claims to CBIS-DDSM and RSNA.
5. Add the full statistical protocol section: DeLong test for AUC pairs, paired bootstrap with 2,000 resamples, Holm-Bonferroni correction across the comparison family, 95% CIs on every reported point estimate, reliability-diagram calibration per density bin.
6. Pre-register code, weights, and hyperparameter release on a public anonymized link. State the license.
7. Add a Clinical Implications subsection that names a deployment scenario, an operating point, the false-positive rate at that point, and the radiologist-workflow change implied. This single subsection moves the paper from "benchmark exercise" to "clinically situated benchmark."
8. Add an Ethics subsection: TCIA license attribution, RSNA Kaggle license attribution, statement that public datasets carry source-IRB consent, statement of no patient re-identification attempts, conflict-of-interest declarations, funding declarations.
9. Apply the candidate loss to all four backbones, not just the Stage-1 winner. Otherwise the loss-vs-backbone confound is unresolved.
10. Replace "Mammo-CLIP 0.91-0.93 on CBIS-DDSM" with a literature-grounded prediction. Show the source for every predicted AUC range.

---

## Honest assessment of acceptance odds

**As is: 18%.** The proposal would land at MDPI Diagnostics Reviewer 2's desk and trigger a "major revision required, re-review" decision with at least eight of the concerns above flagged. About one third of major-revision papers at MDPI Diagnostics survive the second round, and this one would survive only if Pod and Khaitoon engage every concern in the rebuttal letter.

**With recommended fixes: 62%.** Adding MammoDINO and Mammo-FM as baselines, locking the statistical protocol with DeLong plus paired bootstrap plus Holm correction, fixing the CMMD density-label question with hard counts, separating prevalence shift from population shift via prevalence-matched resampling, and adding the Clinical Implications subsection together address the structural objections. The novelty claim survives if it reframes around the cross-population transfer matrix with subgroup stratification under a density-aware loss, rather than around the four-backbone selection. The remaining 38% gap is unavoidable Reviewer 2 friction that no proposal can fully eliminate ahead of submission.

**Fatal-flaw vs. minor-improvement classification:**
- Fatal if unaddressed: concerns 1, 2, 3, 4, 5 (top 5).
- Major but addressable: missing comparisons (MammoDINO, Mammo-FM, VersaMammo), absence of statistical protocol, ethics section, clinical implications.
- Minor: word choices, dataset-count clarifications, RSNA stratification protocol, Mammo-CLIP AUC range source citation.

The proposal can become a strong submission. It is not one yet.
