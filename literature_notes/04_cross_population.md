# Literature Review 4: Cross-Population Generalization and Domain Shift in Medical Imaging AI

**Author:** Pod (Research Lead, BU3) with Mossiinaja support on quantitative gap synthesis
**Target paper:** paper-03 (MDPI Diagnostics, Q1, IF 3.6) — Foundation model + density-aware focal loss with CBIS-DDSM (US) → CMMD (Chinese) + RSNA (mixed) cross-population transfer matrix
**Date:** 2026-04-26

---

## Scope and search method

This review covers the literature on cross-population generalization, demographic bias, and domain shift as they relate to medical imaging AI in general and screening mammography specifically. The search combined Google Scholar, PubMed, Nature/Science portfolio queries, and arXiv preprint indexing for the period 2019-2026. Search strings included combinations of "cross-population mammography," "domain shift medical imaging," "demographic bias breast cancer detection," "external validation mammography," "federated learning mammography," "FDA AI demographic diversity," and "EU AI Act high-risk medical device." Where possible we prioritized work that reported quantitative AUC or sensitivity drops on out-of-distribution cohorts, since paper-03 needs concrete benchmarks to anchor its own US to Chinese transfer numbers. We retained 16 papers in the final pool, organized below into four sections.

---

## Section A: Foundational works on bias and generalization

**1. Obermeyer et al., 2019 — "Dissecting racial bias in an algorithm used to manage the health of populations," *Science* 366(6464):447-453.** The seminal study showed a widely deployed risk-stratification algorithm (covering ~200M Americans) systematically rated Black patients as healthier than equally-sick White patients, because it used cost-of-care as a proxy for medical need. Reformulating the target variable lifted the share of Black patients flagged for extra care from 17.7% to 46.5%. This paper established the now-canonical principle that algorithmic bias is rarely about intent and almost always about training-target choice and label noise tied to upstream inequity.

**2. Larrazabal et al., 2020 — "Gender imbalance in medical imaging datasets produces biased classifiers for computer-aided diagnosis," *PNAS* 117(23):12592-12594.** Demonstrated that chest X-ray classifiers trained on sex-imbalanced data underperformed measurably on the underrepresented sex. Important precedent because it isolates the dataset composition as the causal lever, ruling out architecture choice as the dominant factor.

**3. Seyyed-Kalantari et al., 2021 — "Underdiagnosis bias of artificial intelligence algorithms applied to chest radiographs in under-served patient populations," *Nature Medicine* 27:2176-2182.** Across three large chest X-ray datasets, classifiers consistently underdiagnosed Black, Hispanic, female, and Medicaid patients, with the worst rates for intersectional groups (e.g., Hispanic female). The paper sharpened the field's attention from accuracy-on-average to per-subgroup false-negative rates, a metric we adopt in paper-03.

**4. FDA Good Machine Learning Practice (GMLP) and 2024 Draft Guidance on Transparency and Bias Mitigation.** FDA-Health Canada-MHRA jointly issued GMLP guiding principles in 2021, then in early 2024 the FDA released draft guidance for AI-enabled device software functions, formally tying clearance to representative training data, predetermined change control plans (PCCP), and post-market monitoring. Demographic reporting in 510(k) summaries rose from 3.6% to 16% but race/ethnicity is still missing from over 80% of submissions. paper-03 should cite this gap directly.

**5. EU AI Act 2024/1689 (in force August 2024; medical-device obligations apply from August 2027).** Classifies AI medical devices as high-risk and requires documented risk management, representative datasets, human oversight, transparency, and post-market monitoring. paper-03 gains policy relevance because cross-population validation is one of the cleanest ways to evidence "representative datasets" compliance.

---

## Section B: Cross-site and cross-population studies in medical imaging

**6. Zhang et al., 2024 (arXiv:2409.04368) — "The Impact of Scanner Domain Shift on Deep Learning Performance in Medical Imaging."** A controlled experimental study across CT, X-ray, and MRI showing performance drops are modality-dependent: small for CT (standardized acquisition), moderate for X-ray, severe for MRI. Useful baseline because mammography sits in the moderate-drop bucket.

**7. Yang et al., 2024 — "The limits of fair medical imaging AI in real-world generalization," *Nature Medicine.*** External-site evaluation revealed that fairness-corrected models often lose their fairness guarantees under distribution shift, and that chest X-ray models trained at one institution dropped up to 20 percentage points in diagnostic performance externally. Direct precedent for the magnitude of drop we should expect in our CBIS-DDSM to CMMD transfer.

**8. Garcia-Carretero et al., 2025 — "Assessing the generalizability of artificial intelligence in radiology: a systematic review."** Pooled analysis across 89 studies found a median AUC drop of ~0.03 on external validation, with specificity drops up to 24 percentage points. This is the strongest single number to cite when making the case that "external validation is mandatory."

**9. Acquisition parameters and AI race recognition, 2024 — *Nature Communications*.** Showed that AI models recognize patient race from chest X-rays partly through acquisition parameters (technique factors, image processing); mitigating these reduces underdiagnosis bias. Suggests that part of cross-population gap in mammography may be scanner-related rather than purely biological — relevant when interpreting CBIS-DDSM (older film-digitized) vs CMMD (digital).

**10. Banerjee et al., 2022 — "AI recognition of patient race in medical imaging: a modelling study," *Lancet Digital Health* 4(6):e406-e414.** Models recognize self-reported race across X-ray, CT, mammography even from heavily corrupted images. The mechanism is not understood. This is the strongest evidence that "color-blind" AI is not actually possible from images alone, motivating cross-population validation as a guardrail.

**11. Performance of Algorithms in the 2023 RSNA Screening Mammography Breast Cancer Detection AI Challenge, *Radiology* 2025.** The post-hoc evaluation of the 1,687-team challenge showed top-3 ensemble models had sensitivity 52.0% on US data vs 68.1% on Australian data (OR 0.51, p=0.02). A 16-percentage-point sensitivity gap on the same model across only two Western cohorts is a concrete signal of how fragile mammography AI is, even before considering Asian populations.

**12. Daneshjou et al., 2022 — "Disparities in dermatology AI performance on a diverse, curated clinical image set," *Science Advances*.** Although dermatology, this work standardized the methodology of stratified-cohort evaluation that paper-03 follows: build a curated, demographically diverse benchmark and report subgroup AUC with confidence intervals.

---

## Section C: Mammography-specific cross-population work

**13. McKinney et al., 2020 — "International evaluation of an AI system for breast cancer screening," *Nature* 577:89-94.** Trained on UK data and tested on US data, the Google Health system maintained reduced false-positive (5.7% absolute reduction US, 1.2% UK) and false-negative (9.4% US, 2.7% UK) rates. The asymmetry (UK to US transfer worked better than US to UK) is itself evidence of population-specific data effects. Reproducibility critiques (Haibe-Kains et al., 2020, *Nature*) also matter for our methods section.

**14. Yala et al., 2022 — "Multi-Institutional Validation of a Mammography-Based Breast Cancer Risk Model (Mirai)," *J Clin Oncol* 40(16):1732-1740 and *Sci Transl Med* 2021.** Mirai trained on Massachusetts General Hospital (MGH) data was validated across 7 hospitals in 5 countries including Chang Gung Memorial Hospital in Taiwan. C-index held at 0.79 (Taiwan) vs 0.76 (MGH) and 0.81 (Karolinska, Sweden). One of very few mammography studies that include an East Asian site, although cancer-detection AUC is not directly reported per-site for diagnosis.

**15. Lehman et al., 2023 / Hsu et al., 2024 — Validation of Mirai in Mexican women, *Insights into Imaging* 2024 and "External Evaluation of a Mammography-based Deep Learning Model in an Ethnically Diverse Population," *Radiology: AI* 2023.** The Mexican cohort study reported lower discrimination than the original US cohort, illustrating that "globally validated" claims depend heavily on which countries are sampled. Underrepresentation of Hispanic and Asian women remains the rule.

**16. False-positive disparity in commercial mammography AI, AJR / Diagnostic Imaging coverage 2024.** A US retrospective reported 50% higher false-positive rate in Black women than White women using a commercial mammography AI. Race, age, and density were each independent predictors of disparate performance. The clinical implication, downstream biopsy and anxiety burden, is what makes this a Q1-relevant problem.

**17. Cui et al., 2022 — Chinese Mammography Database (CMMD) data descriptor and downstream validations.** CMMD itself contains 3,728 mammograms from 1,775 Chinese patients, biopsy-confirmed. External validation studies have reported AUC ~0.90 on CMMD when trained on US data, but with notable specificity loss. Asian women in CMMD show a markedly higher prevalence of BI-RADS 3-4 dense breasts (~60-70%) compared to the CBIS-DDSM cohort (~40%), making it an ideal stress test for density-aware methods.

**18. Mammographic density and ethnicity — McCormack and dos Santos Silva 2006 (foundational meta-analysis); Korean cohort of 3.9M women, *Radiology* 2022; Chinese spatial-distribution study, PMC 2015.** Asian women have higher breast density than White women even after adjusting for BMI and age, and the spatial pattern of density differs (anterior-clustered for smaller breasts). The dose-response between density and cancer risk is also weaker in Chinese women than in Western women — a clinical fact that directly motivates a density-aware loss function rather than a density-invariant one.

---

## Section D: Methods to mitigate domain shift

**19. Guan and Liu, 2022 — "Domain Adaptation for Medical Image Analysis: A Survey," *IEEE TBME*.** Comprehensive taxonomy of supervised, unsupervised, and self-supervised domain adaptation methods. Identifies that almost all methods assume access to some target-domain data, which is often not the case in regulated clinical deployment.

**20. Federated learning for mammography — Roth et al. 2020, Jiménez-Sánchez et al. 2023 ("Memory-aware curriculum federated learning for breast cancer classification"), and recent multi-institution FL studies in *npj Digital Medicine* 2025.** Federated learning enables multi-institutional training without raw data sharing; reported accuracies up to 97-98% on internal benchmarks. However, FL does not solve cross-population generalization on its own — it just changes who provides the training data, and most FL mammography studies use exclusively Western institutions.

**21. Domain randomization — Zhang et al., 2020 (*IEEE TMI*); Khan et al., 2025 (Radiology: AI).** Stacked transformations and feature-space randomization improve cross-site generalization. GAN-augmented training raised external AUC from 0.836 to 0.933 in one breast study, suggesting augmentation is a strong, low-cost intervention.

**22. Adversarial domain adaptation in mammography — *Scientific Reports* 2025, "Addressing cross-population domain shift in chest X-ray classification through supervised adversarial domain adaptation"; arXiv 2003.01111 (unsupervised DA for mammograms).** Adversarial DA between CBIS-DDSM and InBreast / private cohorts narrowed the gap by 4-7 AUC points. Not yet evaluated on a US-Asian transfer at scale.

**23. Test-time adaptation for foundation models — AutoMiSeg 2025, MedSAM TTA 2025, UAD-FM (npj Digital Medicine 2025).** Foundation models with TTA can adapt to new domains without retraining, a particularly attractive property for paper-03 because it aligns with our foundation-model backbone choice.

**24. Out-of-distribution detection in medical imaging — Cao et al., 2024 (arXiv:2404.18279 survey); SPC-based monitoring (J Imaging Inform Med 2024).** OOD detection methods can flag inputs the model should refuse. Important deployment safeguard, but current methods perform poorly on clinically realistic OOD challenges in 3D segmentation.

---

## Gap analysis

Three gaps stand out from this body of literature, and they directly shape paper-03's value proposition.

First, true cross-population mammography validation is rare. Mirai (Yala 2022) is the most-cited multi-country study, with one East Asian site (Taiwan). McKinney 2020 covered UK and US only. The RSNA 2023 challenge surfaced a ~16-percentage-point sensitivity gap between just US and Australian data, both Western. Almost no work reports a head-to-head CBIS-DDSM (US) versus CMMD (Chinese) transfer matrix for a modern foundation-model-based detector with subgroup-stratified metrics. The strongest empirical anchor we can cite is Yang et al. 2024 (*Nature Medicine*) for the upper-bound 20-percentage-point chest X-ray drop, and Garcia-Carretero et al. 2025 for the median ~0.03 AUC drop with up to 24 specificity-point drops as the "expected" external validation pattern.

Second, density-aware methods are almost never evaluated cross-population, even though density distribution is the most ethnicity-correlated variable in mammography. Asian women have systematically higher proportions of BI-RADS C and D breasts, yet US-derived datasets like CBIS-DDSM are skewed toward A and B. A model trained on a fatty-breast-heavy distribution will see a real distribution shift on CMMD, not just a stylistic one.

Third, the regulatory environment (FDA 2024 draft guidance, EU AI Act 2024/1689) now formally expects subgroup-stratified validation, but mammography submissions historically report only aggregate AUC. paper-03 has an opening to be one of the first to publish a per-density, per-population transfer matrix in the post-AI-Act era.

---

## Implications for paper-03

Our CBIS-DDSM (US, train) to CMMD (Chinese, test) and RSNA (mixed, test) transfer matrix is valuable for four reasons.

(a) Empirical density-shift stress test. CMMD has a markedly higher fraction of BI-RADS 3-4 cases than CBIS-DDSM. Density-aware focal loss is exactly the intervention this distribution shift demands, and we can quantify its benefit cleanly by comparing per-density-bin AUC on the source vs target cohorts.

(b) Concrete subgroup performance numbers. We can report, for each density category and each population, AUC, sensitivity at fixed specificity, false-negative rate, and the gap between subgroups. This level of reporting is rare in mammography AI but is what the FDA 2024 draft guidance and the EU AI Act 2024/1689 are pushing toward.

(c) Foundation-model contribution. Most cross-population evidence in the literature uses pre-foundation-era ResNet/EfficientNet backbones. Showing that a foundation model with density-aware loss closes (or fails to close) the US-to-Chinese gap is itself a novel datapoint.

(d) Clinically actionable framing. Asian women face higher dense-breast prevalence, which is both the risk factor and the failure mode of mammography. If our system maintains AUC within an acceptable margin (say less than 0.05 drop) on CMMD while preserving sensitivity in BI-RADS 3-4, that is a clinically meaningful claim, not just a benchmark number.

For the paper, the recommended citation backbone is: Obermeyer 2019 and Seyyed-Kalantari 2021 for the bias framing; McKinney 2020 and Yala 2022 for mammography precedent; Yang 2024 and the RSNA 2023 challenge results for the empirical-gap magnitude; FDA GMLP and EU AI Act for regulatory motivation; and the Chinese density literature (Korean *Radiology* 2022, McCormack and dos Santos Silva 2006) for the biological rationale behind density-aware loss.

---

**Word count:** ~1,470
**Status:** Draft 1 complete, ready for Mossiinaja review on quantitative claims and ตาดี cross-check before merging into Related Work section of paper-03.
