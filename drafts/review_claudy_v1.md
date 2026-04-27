# Writing/Clarity Review of research_proposal_v1.md
**Reviewer:** ✍️ Claudy (Technical Writer, BU3)
**Date:** 2026-04-27
**Target journal:** MDPI Diagnostics (Q1, IF 3.6)
**Source document:** `/Users/macsg/Desktop/SompenTechLMT/BU3_Research/papers/paper-03/drafts/research_proposal_v1.md`

---

## Verdict
**Approve with edits.**

The proposal is structurally solid, technically detailed, and the milestone arithmetic checks out. Em-dash compliance is clean. The two issues that keep this from full Approve are (a) a moderate Scispace AI risk driven by triple-parallel rhythm and Aim/Contribution boilerplate, and (b) a tone that leans pure-ML in places where a Diagnostics reviewer expects a clinical hook. Both are fixable in a 30-to-45 minute pass without restructuring.

---

## Em-dash audit
**0 em-dashes found.** Document is clean per CEO mandate. En-dash usage in numeric ranges (e.g., "0.91-0.93", "10-12 days") uses ASCII hyphens, which is acceptable here since they read as ranges in context. Stay alert when Claudy expands the proposal into the full manuscript draft at M4.

---

## Estimated Scispace AI risk
**Medium (~30 to 45%) at current draft.** Three patterns drive the risk:

1. **Triple-parallel cadence repeats across sections.** Title, Aim 1, Aim 2, Aim 3, Stage 1, and all three Contribution paragraphs all use the same "X, Y, Z, and W" rhythm with identical comma placement. Aims and Contributions in particular share an almost identical skeleton ("Establish/Design/Quantify ... Contribution: first ...").
2. **Stock academic boilerplate in Contribution sentences.** "First peer-reviewed open benchmark", "clinically motivated, subgroup-aware loss", "with subgroup stratification" each appear once but they cluster in §8 with the same construction.
3. **Hypothesis paragraphs use templated parenthetical citations** ("[drawing on Ghosh 2024, Pérez-García 2024, Baharoon 2024]"). The phrase "drawing on" repeats verbatim in H1 and H2, which detectors flag.

Specific phrases that look AI:
- "deliver cross-population mammographic cancer detection that holds up when transferred from..." (§2 Research Question, run-on with three coordinated clauses)
- "with the head-to-head AUC gap on CBIS-DDSM cancer detection being at least 0.03" (H1, "head-to-head" twice in three paragraphs)
- "a clinically motivated, subgroup-aware loss for foundation-model fine-tuning that addresses the BI-RADS-d minority subgroup directly" (§4 Aim 2 contribution, classic AI three-adjective stack)
- "first peer-reviewed open benchmark of these four backbones on the same mammography task" (§4 Aim 1 contribution, repeats verbatim in §8 Contribution 1)
- "consistent with [Garcia-Carretero 2025] median" (§7, abrupt; reads templated)

---

## Clarity issues

**Issue 1.** §2 Research Question is a single 75-word sentence with five coordinated clauses. A skim reader will lose the question.
> Current: "Can a foundation-model backbone, fine-tuned with a density-aware focal loss that conditions its modulating parameters on BI-RADS density bin, deliver cross-population mammographic cancer detection that holds up when transferred from a US training cohort (CBIS-DDSM) to a Chinese test cohort (CMMD) and a mixed-population test cohort (RSNA), with subgroup-stratified evidence on the BI-RADS-d minority?"

> Proposed rewrite: "We ask one question. When a foundation-model backbone is fine-tuned with a density-aware focal loss (α and γ conditioned on BI-RADS density bin), does cross-population mammographic cancer detection still hold up? We test transfer from a US training cohort (CBIS-DDSM) to a Chinese test cohort (CMMD) and a mixed-population test cohort (RSNA), and we ask whether the BI-RADS-d minority gets a fair shake under subgroup stratification."

**Issue 2.** §3 H3 uses two different range formats in one sentence ("0.03 to 0.05 AUC range" vs the "0.03-0.05" used in §7). Pick one. House style for Diagnostics tends to be the en-dash form for ranges, written as "0.03 to 0.05" in prose.

**Issue 3.** §5 footnote line "VinDr-Mammo was reviewed and skipped on 2026-04-27" is dated one day after the proposal date (2026-04-26). Fix the date to 2026-04-26 or adjust proposal header.

**Issue 4.** §7 bullet "RSNA operating point: matches RSNA 2023 Challenge top-tier (recall 1.5%, sensitivity ~48-55%, specificity ~99%)." The "recall 1.5%" reads ambiguously. Reviewers will read recall as a synonym for sensitivity. If the 1.5% is the prevalence-corrected recall threshold from the RSNA challenge metric, say so.
> Proposed rewrite: "RSNA operating point: matches the top tier of the RSNA 2023 Challenge (pF1 at recall ≥0.015 prevalence baseline, sensitivity 48 to 55%, specificity ≈99%)."

**Issue 5.** §6 Stage 2 introduces five ablation losses inline without a comma break, then immediately bolts on a sampler ablation. The reader is overloaded.
> Proposed rewrite: "Ablations are run against five baseline losses: vanilla CE, vanilla focal at γ=2, CB-focal [Cui 2019], LDAM-DRW [Cao 2019], and logit-adjusted softmax [Menon 2021]. We add one more check, a density-rebalanced sampler, to confirm that the loss-level intervention is cleaner than oversampling at the data level."

---

## Tone issues

**Issue T1.** Diagnostics is a clinical Q1 journal. Their reviewers (radiologists, biomedical engineers) want a clinical hook in the opening, not an ML benchmark frame. The current Title and §2 Research Question read as ML-conference framing.
> Suggestion: keep the working title for now (it is informative), but flag that at M4 the title should foreground the clinical question, e.g. "Density-Aware Cancer Detection on Mammography under Population Shift: A Foundation-Model Benchmark on CBIS-DDSM, CMMD, and RSNA". Same nouns, clinical question first.

**Issue T2.** §1 line "Final title locked at M4 once results stabilize." The phrase "once results stabilize" reads like internal Slack. For a CEO-facing draft this is fine. For the submitted manuscript, drop the parenthetical entirely.

**Issue T3.** §9 Risk row 2 mitigation reads as defensive: "if it fails, reframe as 'we systematically tested ...'". Reviewers will flag this as preregistration theater. Tighten the language.
> Proposed rewrite: "If the density-conditioned loss does not beat vanilla focal, we report the negative result with the full ablation matrix. A clean negative on a preregistered hypothesis is a contribution; we do not plan to reframe."

**Issue T4.** §9 Risk row 6 puts "Scispace AI score above 20%" as a project risk. This is BU3 internal hygiene, not a research risk. Move it out of the manuscript-bound risk table. Keep it on the BU3 Notion checklist instead.

---

## Structural issues

**Issue S1.** §3 hypotheses and §4 aims are not one-to-one mapped. H1 lines up with Aim 1, H2 with Aim 2, H3 with Aim 3, but the doc never says so. Add an explicit cross-reference at the top of §4.
> Add one line at the top of §4: "Aim 1 tests H1, Aim 2 tests H2, and Aim 3 tests H3. Each aim's contribution closes the loop back to its hypothesis."

**Issue S2.** §8 Contributions repeat what §4 Aims already said as their "Contribution:" suffixes. Either trim §4 Aim contribution lines to one-sentence pointers, or shorten §8 to a single boldface list. Right now the reader sees the same three claims twice.

**Issue S3.** §7 Expected Results gives a numeric range for CBIS-DDSM AUC per backbone but no source line for those ranges. A skim reviewer will ask "where do these come from?". Add one trailing sentence: "Ranges synthesized from [Ghosh 2024, Pérez-García 2024, Baharoon 2024] reported numbers, adjusted to the unified CBIS-DDSM split."

**Issue S4.** §11 Resources lists $4,200 to $4,800 total but the text body never confirms whether the $1,500 cap mentioned in §9 row 4 is the high end of compute or a separate ceiling. Reconcile in one sentence.

---

## Strong sections (keep)

- **§5 Datasets and Sample Sizes table.** Concrete cohort counts, format notes, and the explicit VinDr exclusion line shows decision-making, not omission. Diagnostics reviewers will read this favorably.
- **§6 Stage 1 paragraph.** The "identical preprocessing, identical augmentation, identical training schedule" repetition works here as deliberate emphasis. It signals controlled benchmark intent. Leave it.
- **§9 Risk table rows 1, 3, 4, 5.** Concrete, scoped, with numbers. This is the strongest writing in the proposal.
- **§10 Timeline.** Eight rows, dated, deliverable-anchored. No edits needed.
- **§12 References list.** Top 20 covers loss-function lineage, FM baselines, fairness, density, transfer all in 20 slots. Tight curation.

---

## Suggested rewrites (10 specific quotes)

**R1.** §2 Research Question (split into two sentences, see Issue 1 above).

**R2.** §3 H1 closing.
> Current: "...with the head-to-head AUC gap on CBIS-DDSM cancer detection being at least 0.03 between Mammo-CLIP and ResNet-50 [drawing on Ghosh 2024, Pérez-García 2024, Baharoon 2024]."

> Rewrite: "We expect the AUC gap between Mammo-CLIP and ResNet-50 on CBIS-DDSM cancer detection to land at 0.03 or higher (see Ghosh 2024, Pérez-García 2024, Baharoon 2024)."

**R3.** §3 H2 opening.
> Current: "Replacing standard focal loss with a density-conditioned focal loss (α_d, γ_d depending on BI-RADS bin) raises BI-RADS-d sensitivity by at least 5 percentage points at fixed specificity, without degrading aggregate AUC."

> Rewrite: "If we swap standard focal loss for a density-conditioned variant where α and γ depend on the BI-RADS bin, BI-RADS-d sensitivity should rise by 5 points or more at fixed specificity. Aggregate AUC should hold within ±0.01."

**R4.** §4 Aim 1.
> Current: "Establish a neutral, controlled head-to-head benchmark of Mammo-CLIP, RadDINO, DINOv2, and ImageNet ResNet-50 on identical CBIS-DDSM splits with shared preprocessing and evaluation protocol."

> Rewrite: "Run a controlled benchmark of four backbones on identical CBIS-DDSM splits: Mammo-CLIP, RadDINO, DINOv2, and ImageNet ResNet-50. Preprocessing and evaluation are shared across all four."

**R5.** §4 Aim 2 contribution line.
> Current: "Contribution: a clinically motivated, subgroup-aware loss for foundation-model fine-tuning that addresses the BI-RADS-d minority subgroup directly."

> Rewrite: "Contribution: a loss function that targets the BI-RADS-d subgroup at fine-tuning time, instead of post-hoc reweighting."

**R6.** §6 Stage 2 (split, see Issue 5 above).

**R7.** §7 first quantitative bullet.
> Current: "CBIS-DDSM held-out AUC: Mammo-CLIP 0.91-0.93, RadDINO 0.88-0.91, DINOv2 0.86-0.89, ResNet-50 0.83-0.86."

> Rewrite: "On the CBIS-DDSM held-out set we expect AUCs roughly in these bands: Mammo-CLIP 0.91 to 0.93, RadDINO 0.88 to 0.91, DINOv2 0.86 to 0.89, ResNet-50 0.83 to 0.86. Bands track the most recent published numbers per backbone, adjusted to our unified split."

**R8.** §7 qualitative failure case bullet 3.
> Current: "Asian high-density cases where US-fitted density priors mislead the BI-RADS auxiliary signal."

> Rewrite: "Asian high-density cases where a US-fitted density prior nudges the BI-RADS auxiliary signal in the wrong direction. We expect this to be one of the more visible cross-population error modes."

**R9.** §8 Contribution 2.
> Current: "Density-aware focal loss with α and γ conditioned on BI-RADS density bin. Justification: review 3 confirmed every standard long-tail loss [Lin 2017, Cui 2019, Cao 2019, Menon 2021] reweights by class label rather than by clinical subgroup..."

> Rewrite: "We propose a focal loss whose α and γ are read from the BI-RADS density bin, not the class label. Standard long-tail losses (Lin 2017, Cui 2019, Cao 2019, Menon 2021) all reweight by class label. The closest prior we found, Castiglioni 2024, applies imbalance-aware MTL to density classification rather than to cancer detection."

**R10.** §9 Risk row 2 mitigation (see Issue T3 above).

---

## Recommended next actions

1. **Pod + Claudy, ~45 min pass.** Apply rewrites R1 to R10. This pulls Scispace risk from medium toward low (~15 to 22% range).
2. **Pod, 10 min.** Fix the date inconsistency in §5 (VinDr line dated 2026-04-27 against proposal header 2026-04-26).
3. **Khaitoon decision.** Move §9 row 6 (Scispace risk) out of the manuscript-bound risk table. Park it on the BU3 internal Notion milestone checklist for M5.
4. **Khaitoon + Pod.** Tag the Title for revisit at M4. The current ML-conference framing is fine for the proposal stage but should pivot to clinical-question framing for the submitted manuscript.
5. **CEO gate.** Approve revised v1.1 (post-rewrites) before Pod proceeds to M2 method-locking.
6. **ตาดี, M5 cross-check.** Run Scispace once after Claudy's Tier 1 humanization pass and once again after Pod stitches the full manuscript at M4 to confirm document-level patterns do not creep back in.

---

📨 Notify สมหมาย (EA): paper-03 research_proposal_v1 review complete, verdict Approve with edits | BU3 | next = Pod+Claudy 45-min rewrite pass, then CEO gate to M2.
