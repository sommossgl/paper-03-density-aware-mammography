# Introduction

## 1. Clinical Motivation

Breast cancer is the most frequently diagnosed cancer in women worldwide, with the WHO reporting 2.3 million new cases and 670,000 deaths in 2022 [21]. Mammographic screening has cut breast-cancer mortality by roughly 20 to 40 percent in age-eligible cohorts [22], yet its sensitivity is far from uniform across the screening population. Around 40 percent of women aged 40 to 74 carry heterogeneously dense or extremely dense breast tissue [23], and in this group the visual signal that radiologists rely on becomes much harder to read. Reported sensitivity falls from about 85 percent in fatty breasts to between 51 and 71 percent in extremely dense breasts [5, 12]. The clinical consequence is twofold. Women with BI-RADS density category C or D face a 4 to 6 times higher lifetime risk of developing breast cancer [5], and once a cancer is present they are also the group most likely to have it missed at screening. This is the dense-breast paradox: the highest-risk subgroup is also the hardest to image.

## 2. Technical Context and Prior Work

Mammography AI has moved through several phases over the past decade. Early CNN-based detectors trained on CBIS-DDSM and INbreast established baseline performance in the 0.80 to 0.85 AUC range [19]. A second wave brought self-supervised learning into the picture. DINOv2 [6] and MAE [24] pushed natural-image representations forward, while RAD-DINO [7] and MedSAM [25] adapted these recipes to general medical imaging. The current wave is mammography-specific. Mammo-CLIP [8] paired mammograms with radiology reports for vision-language pretraining in 2024, and was followed in 2025 by MammoDINO [26], VersaMammo [27], and Mammo-FM [28]. Each new foundation model has reported strong headline numbers, but on different splits. Mammo-CLIP evaluates on internal CBIS plus VinDr-Mammo subsets, MammoDINO uses its own held-out set, VersaMammo tests on a proprietary cohort. There is, to our knowledge, no published peer-reviewed study that places these backbones on the same scale, the same data, and the same protocol.

Two structural problems show up alongside the architecture race. First, the BI-RADS-d minority class is underrepresented in nearly every public training set. Our analysis of CBIS-DDSM finds that mass cases in BI-RADS density bin 4 account for only 9.0 percent of the cohort (153 of 1,696 cases), even though this is the subgroup where false negatives carry the highest cost. Second, model training is heavily skewed toward Caucasian-majority cohorts. Yang et al. [11] reported AUC drops of up to 20 percentage points when chest X-ray models trained on US data were evaluated externally, and Garcia-Carretero et al. [17] pooled 89 radiology AI studies and observed a median external-validation AUC drop near 0.03 with specificity drops as large as 24 points. Mirai [10] remains the most-cited multi-country mammography study, but it covers risk modelling rather than detection, and includes only one East Asian site.

## 3. Knowledge Gap and Research Questions

Triangulating the foundation-model literature, the long-tail learning literature, and the cross-population generalization literature exposes a clean three-way gap that no single paper currently fills. To the best of our search, no published peer-reviewed work simultaneously delivers (1) a head-to-head benchmark of multiple foundation-model backbones on identical mammography splits, (2) a density-aware loss that conditions its modulating parameters on BI-RADS density bin rather than on class frequency alone, and (3) a cross-population evaluation matrix spanning a US training cohort, a Chinese test cohort, and a mixed-population test cohort with subgroup-stratified reporting. We organize this work around three research questions:

**RQ1.** On identical CBIS-DDSM splits, how do mammography-pretrained foundation models (Mammo-CLIP, RadDINO) compare against a natural-image foundation model (DINOv2) and an ImageNet ResNet-50 baseline for cancer detection?

**RQ2.** Does a density-conditioned focal loss, with α and γ indexed by BI-RADS density bin, raise BI-RADS-d sensitivity at fixed specificity without sacrificing aggregate AUC, when compared with vanilla focal, CB-focal, LDAM-DRW, and logit-adjusted softmax?

**RQ3.** When the best (backbone + loss) configuration trained on CBIS-DDSM is transferred zero-shot to CMMD (Chinese cohort, n = 1,775 patients) and RSNA (mixed cohort), how large is the AUC drop, and is the drop concentrated in the dense-breast subgroup as Asian density-prevalence data would predict?

This work also lands in a regulatory window where evidence of this exact shape is being requested. The FDA 2024 draft guidance on Good Machine Learning Practice ties clearance to representative training data and post-market subgroup monitoring, and the EU AI Act 2024/1689 brings analogous obligations into force for high-risk medical AI in August 2027.

## 4. Contributions and Roadmap

In this paper, we present a controlled three-stage study that closes the gap above. Our contributions are:

1. **A neutral foundation-model benchmark.** We fine-tune Mammo-CLIP, RadDINO, DINOv2, and ImageNet ResNet-50 on identical CBIS-DDSM splits with shared preprocessing, augmentation, and training schedule, and report CBIS-DDSM AUC, sensitivity at 95 percent specificity, and Brier score for each. To our knowledge this is the first peer-reviewed open benchmark of these four backbones on shared mammography data.

2. **A density-aware focal loss.** We introduce a loss whose α and γ are conditioned on BI-RADS density bin (a, b, c, d), motivated by the observation that the BI-RADS-d minority is both clinically highest-risk and statistically rare in training data. We ablate it against vanilla CE, vanilla focal, CB-focal [2], LDAM-DRW [3], and logit-adjusted softmax [4], and against a density-rebalanced sampler to confirm that the loss-level intervention is cleaner than oversampling.

3. **A cross-population transfer matrix.** Taking the best backbone-and-loss pair, we report a CBIS-DDSM (US, train) to CMMD (Chinese, test) and RSNA (mixed, test) evaluation matrix with per-density-by-population AUC, sensitivity at fixed specificity, and false-negative rate. To our knowledge this is the first published transfer matrix of this triple under foundation-model fine-tuning with subgroup stratification.

The remainder of the paper is structured as follows. Section 2 reviews related work in mammography AI, foundation models, density-aware learning, and cross-population validation. Section 3 describes the datasets, preprocessing pipeline, model configurations, and the density-aware loss formulation. Section 4 reports benchmark results, ablation studies, and the cross-population transfer matrix. Section 5 discusses subgroup-level findings, calibration behaviour, failure cases, and regulatory implications. Section 6 concludes and outlines future work.
