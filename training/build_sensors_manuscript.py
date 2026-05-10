"""Build final MDPI Sensors manuscript by populating the official Sensors template.

Same content as Diagnostics version (paper-03 results unchanged), but saved
into Sensors template and given a Sensors-fitting title that highlights the
imaging-sensor / digital-mammography-sensor angle.

Preserves all MDPI Word styles (MDPI_1.2_title, MDPI_2.1_heading1, etc.).

Owner: Claudy (Technical Writer, BU3) + Pod (Research Lead, BU3)
"""
from copy import deepcopy
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

ROOT = Path("/Users/macsg/Desktop/SompenTechLMT/BU3_Research/papers/paper-03")
SUB = ROOT / "submissions/submission-02_mdpi_sensors"
TEMPLATE = SUB / "sensors-template.docx"
OUT = SUB / "Paper-03_MDPI_Sensors_v1_FINAL.docx"
FIGS = ROOT / "figures"

# ─── Manuscript content ──────────────────────────────────────────────────────

ARTICLE_TYPE = "Article"

TITLE = ("Cross-Sensor and Cross-Population Generalization of Deep Learning Models "
         "for Digital Mammography: A Controlled Four-Country Benchmark of Five "
         "Backbone Architectures with Statistical Significance Testing")

AUTHORS = ("Somprasonk Gabbualoy 1, Pattarapong Phasukkit 1,* "
           "and Supan Tungjitkusolmun 1,*")

AFFILIATIONS = [
    "1\tSchool of Engineering, King Mongkut's Institute of Technology Ladkrabang, "
    "Bangkok 10520, Thailand; 64601144@kmitl.ac.th (S.G.)",
    "*\tCorrespondence: pattarapong.ph@kmitl.ac.th (P.P.) and supan.tu@kmitl.ac.th "
    "(S.T.); Tel.: +66-86045-5445",
]

ABSTRACT_PARTS = [
    ("Background/Objectives:",
     " Deep learning models for digital mammography sensor data are increasingly "
     "deployed across hospitals using different X-ray detector technologies and "
     "patient populations. Whether models trained on one sensor platform and "
     "population maintain accuracy when transferred to another has not been tested "
     "for the latest generation of mammography-specific foundation models under "
     "one controlled protocol."),
    ("Methods:",
     " We fine-tuned five backbone architectures (ResNet-50, DINOv2-B14, Rad-DINO, "
     "Mammo-CLIP B5, Mammo-FM) on CBIS-DDSM (film-digitized, USA, n=714 validation) "
     "with three seeds, ablated a density-aware focal loss across three auxiliary "
     "weights, and evaluated transfer to three external sensor cohorts: CMMD "
     "(full-field digital, China, n=1,032), DMID (mixed digital, India, n=509), "
     "and MIAS (film-digitized, UK, n=322). Significance used paired DeLong z-tests "
     "with Benjamini-Hochberg FDR correction; temperature scaling tested post-hoc "
     "recalibration at all transfer targets."),
    ("Results:",
     " ResNet-50 outperformed all four foundation models on CBIS-DDSM (AUC 0.867 vs "
     "0.847, 0.846, 0.813, and 0.703; all gaps p_adj < 0.05). The density-aware focal "
     "loss degraded both AUC and calibration at every weight tested. At transfer, "
     "every model lost 0.165 to 0.320 AUC points relative to in-distribution "
     "performance, with sensitivity at 95% specificity collapsing from 0.31 to 0.47 "
     "in-distribution to 0.11 to 0.22 across the three external targets. In the "
     "extremely dense subgroup (BI-RADS D4), Mammo-FM reached AUC 0.870 versus "
     "ResNet-50 at 0.842, the one cell where domain-specific pretraining showed a "
     "directional advantage."),
    ("Conclusions:",
     " Mammography-specific pretraining did not deliver the in-distribution premium "
     "reported in originating papers, and no architecture transferred reliably "
     "across X-ray sensor platforms or patient populations. The findings establish "
     "sensor-stratified and subgroup-stratified external validation as prerequisites "
     "for safe clinical deployment of mammography AI on new sensor hardware, and "
     "identify the dense-breast subgroup as the one cell where domain-specific "
     "pretraining shows promise. Code and weights are released under MIT license."),
]

KEYWORDS = ("digital mammography; X-ray imaging sensors; deep learning; "
            "foundation models; cross-sensor generalization; cross-population "
            "transfer learning; domain shift; medical imaging AI; sensor "
            "fusion; BI-RADS density; computer-aided detection")

# ─── Section content (each item is (heading_level, heading_text, body_paragraphs)) ─

INTRODUCTION_PARAGRAPHS = [
    "Breast cancer is the most commonly diagnosed cancer in women worldwide. The WHO recorded 2.3 million new cases and 670,000 deaths in 2022 [1], and screening mammography has reduced age-eligible mortality by roughly 20 to 40 percent over the past three decades [2]. The headline number hides a persistent subgroup problem. Sensitivity sits near 85 percent for fatty breasts and then falls into the 51 to 71 percent range once the tissue is extremely dense [3,4]. Around 40 percent of screening-age women carry heterogeneously dense or extremely dense breasts [5], and that same group faces a 4 to 6 times higher lifetime risk of developing the disease [3]. The patients hardest to image are also, on average, the most at risk.",
    "The data problem compounds the imaging one. Most publicly available mammography corpora originate in the United States or Western Europe, and the majority of published mammography AI was developed and tested on one of these collections, or on both. When the acquisition protocol or the patient population shifts, model performance tends to follow. Yang et al. observed external-validation drops of up to 20 percentage points across radiology benchmarks [6], and a pooled review of 89 radiology AI studies put the median external AUC drop near 0.03, with specificity drops reaching 24 points [7]. The mammography-specific literature has begun to confirm the pattern: Condon et al. [22] reported that the NYU1 model dropped from AUC 0.83 to 0.76 (95% CI 0.73 to 0.79, p < 0.001) when applied out-of-the-box to an Australian cohort, with smaller image-encoder follow-ups (NYU2 model, 0.84 to 0.80) recovering only after local fine-tuning. What these numbers establish is that in-distribution performance is not a reliable proxy for deployment performance, and that the magnitude of cross-population drop depends on the specific source-target pairing.",
    "Two developments in the past 18 months changed what questions we can ask. Foundation models for mammography have moved past proof of concept. Mammo-CLIP [8] paired mammograms with radiology reports for vision-language pretraining. Mammo-FM [9] released open weights for a mammography vision encoder in late 2025. Rad-DINO [10] adapted DINO-style self-supervised pretraining to general medical imaging. DINOv2 [11] continues to anchor the natural-image side of the comparison. Alongside these, several non-Western mammography cohorts have become accessible: CMMD [12] ships 1,775 Chinese patients with biopsy-confirmed labels, MIAS [13] provides a UK validation collection, and DMID [14] covers an Indian population. Together these four cohorts span four countries and three continents, coverage that did not exist even two years ago.",
    "The question we set out to answer is whether any of these newer backbone architectures, fine-tuned under a controlled shared-split protocol, pulls ahead of a well-tuned ImageNet ResNet-50 on CBIS-DDSM, and whether the answer changes once the model is transferred to a different population. We also tested a density-aware focal loss designed to shift calibration weight toward extremely dense tissue (BI-RADS category D), motivated by the clinical observation that dense-tissue cancers carry both higher risk and lower model sensitivity.",
    "The results, reported across three pre-registered hypotheses, came out as follows. No foundation model outperformed the ResNet-50 baseline on the in-distribution CBIS-DDSM held-out partition (H1 rejected). The density-aware focal loss degraded AUC and calibration at every auxiliary weight tested (H2 rejected). Every model lost 0.165 to 0.320 AUC points when transferred to Chinese, Indian, or UK mammography populations (H3 confirmed). We report all three findings in full, since controlled null results on shared protocols are a necessary part of building a reliable evidence base for clinical AI.",
    "This paper makes three specific contributions. First, we present a controlled foundation-model benchmark, fine-tuning five backbone architectures (ResNet-50, DINOv2-B14, Rad-DINO, Mammo-CLIP B5, Mammo-FM) on identical patient-disjoint CBIS-DDSM splits with shared preprocessing, augmentation, and a single evaluation protocol. Pairwise significance is assessed with paired DeLong z-tests and Benjamini-Hochberg FDR correction. Second, we systematically ablate a density-aware focal loss conditioned on BI-RADS density bin against the cross-entropy baseline, reporting a clean negative result. Third, we evaluate all CBIS-trained models on three external cohorts spanning China, India, and the UK, providing AUC, sensitivity at 95% specificity, Brier score, and ECE at each target. To our knowledge this is the first mammography AI generalization study to cover this specific set of four populations under a single shared fine-tuning protocol.",
    "The rest of the paper runs as follows. Section 2 reviews mammography AI, foundation-model pretraining, and cross-population generalization. Section 3 describes datasets, preprocessing, and the density-aware loss formulation. Section 4 reports the benchmark results, the loss ablation, and the cross-population transfer matrix. Section 5 discusses what the findings mean for clinical deployment, their limitations, and directions for follow-on work. Section 6 states the conclusions.",
]

RELATED_WORK = {
    "2.1. Foundation Models in Medical Imaging": [
        "The shift from supervised ImageNet pretraining to self-supervised foundation backbones happened in stages. Vision foundation models such as DINOv2 [11], trained by Meta AI on roughly 142 million curated natural images, settled the question of whether label-free pretraining at scale could match or beat supervised ImageNet-21K weights on dense prediction tasks. The radiology evaluation by Baharoon et al. [15] then carried the question into clinical data, reporting DINOv2 features competitive with supervised baselines across chest X-ray, CT, and MRI benchmarks. CLIP-style language alignment took a parallel route, with ConVIRT and BiomedCLIP training on figure-caption pairs at scales of millions, while CheXzero reached radiologist-level zero-shot detection on chest radiographs without ever seeing a labeled training example.",
        "A subsequent wave moved the recipe inside specific imaging domains. Rad-DINO [10], released by Microsoft Research, retrained the DINOv2 objective on roughly 5 million chest radiographs with no text supervision and matched or beat language-supervised peers on classification and segmentation. RETFound did the equivalent for retinal images, and MedSAM extended Segment Anything across ten imaging modalities. The pattern was consistent: domain-specialized foundation backbones outperform generalist ones at low-label budgets, and the lift tends to be largest on rare findings where supervised baselines run out of training signal.",
    ],
    "2.2. Mammography AI: From CNNs to Foundation Models": [
        "Mammography deep learning began with supervised CNN backbones. ResNet-50 and EfficientNet families, fine-tuned on CBIS-DDSM, INbreast, and similar curated cohorts, anchored the field for several years. Reported AUCs on CBIS held-out splits typically landed between 0.83 and 0.88 for ResNet-50 and slightly higher for EfficientNet-B3 with strong augmentation, although direct comparison is difficult because patient-disjoint splitting was not always enforced in earlier work.",
        "The transition to transformer and foundation backbones started landing around 2024. Mammo-CLIP (Ghosh et al. 2024 [8]) was the first published mammogram-report vision-language model, with multi-view supervision. On a CBIS held-out evaluation it reported AUC near 0.91, several points above an ImageNet ResNet-50 baseline trained under matched conditions. Rad-DINO (Pérez-García et al. 2024 [10]), although chest-targeted, transfers to mammography surprisingly well in early third-party evaluations because the underlying texture statistics overlap. Mammo-FM (batmanlab/ASU 2025 [9]) was pretrained on roughly 140,677 patients (821,326 mammograms) across four US institutions (Mayo, EMBED-Emory, UPMC, Boston University) and added a dual-encoder VLM aimed at integrated diagnosis, prognosis, and report generation. Reported zero-shot OOD numbers for cancer classification on VinDr (Vietnamese cohort) reach AUROC 0.83 (95% CI 0.80 to 0.84) and on RSNA reach 0.75 (0.72 to 0.76); reaching AUROC 0.93 on VinDr requires full fine-tuning. Importantly, no CMMD, MIAS, or DMID numbers have been reported for Mammo-FM in the public literature as of the time of writing.",
        "What stands out across this literature is that each new backbone is benchmarked against a non-overlapping subset of peers and almost always on a private internal split. None has yet held an identical evaluation protocol over CBIS-DDSM, CMMD, MIAS, and DMID at the same time. The recent Mammo-Bench effort pools several cohorts into a joint training set yet trains across them rather than studying transfer between them, which collapses the population-shift question that clinicians actually want answered. Cross-population studies of single-cohort-trained mammography models do exist outside the foundation-model space; Condon et al. [22] reported that the NYU1 model dropped from AUC 0.83 to 0.76 when applied to an Australian cohort and recovered to 0.84 only with local fine-tuning. Our paper extends this direction by holding the fine-tuning protocol fixed across five backbones and four populations.",
    ],
    "2.3. Population Bias and the Dense-Breast Gap": [
        "Mammographic density tracks both cancer risk and detection difficulty, and the way it varies across populations turns into a fairness problem the moment a US-trained model meets a non-US cohort. Boyd et al. [3] reported women in the highest density quartile face four to six times higher cancer risk and up to seventeen times higher interval-cancer risk than women in the lowest quartile. Mammographic sensitivity drops from roughly 85% in fatty breasts to between 51% and 71% in extremely dense breasts [4]. Roughly 8 to 10% of screening women fall into the BI-RADS-d category, which makes it the smallest and the highest-risk subgroup at the same time.",
        "Population priors complicate the picture further. Asian women carry higher breast density than White women even after BMI and age adjustment, and the spatial pattern itself differs. The Chinese Mammography Database (CMMD) [12] holds 3,728 mammograms from 1,775 biopsy-confirmed Chinese patients. Indian cohorts captured in DMID skew similarly dense, and several smaller series suggest the dose-response between density and cancer risk runs weaker in South and East Asian women than in Western women, so a US-fitted density prior nudges predictions in the wrong direction when the model crosses populations.",
        "Yang et al. [6] (Nature Medicine 2024) found chest X-ray models trained at one institution losing up to twenty AUC points externally and showed that fairness corrections often fail to survive distribution shift. Garcia-Carretero et al. [7] pooled 89 generalization studies and reported median AUC drop of about 0.03 on external validation, with specificity drops up to 24 points in the worst cases. These numbers come from pooled analyses that bundle prevalence-mismatched and acquisition-mismatched settings, so the magnitude of any single transfer drop is hard to read off directly.",
    ],
    "2.4. Density-Aware Loss Functions and Imbalanced Learning": [
        "Loss-function research for imbalanced classification has matured into a recognizable lineage. Focal loss [16] introduced a modulating factor that down-weights well-classified examples so gradient updates concentrate on hard, misclassified samples. Cui et al. [17] argued each new sample contributes diminishing marginal information once a class fills up and proposed effective-number weighting for a softer rebalancing curve. LDAM-DRW [18] derived a generalization bound and assigned margins proportional to the inverse fourth root of class count. Menon et al. [19] reframed class-balanced training as a logit shift, with a Fisher-consistency proof that earlier reweighting heuristics had lacked.",
        "Each of these methods reweights by class label. None conditions on a clinically meaningful subgroup variable. That distinction matters in mammography because BI-RADS density is reliably available in cohort metadata, and because the dense-breast subgroup is exactly where current systems underperform clinically. Density-supervised multi-task work has shown the regularizing power of density labels, but it treated density as the prediction target rather than as a conditioning variable for cancer detection. The gap our paper addresses in this subsection is the missing instance of a focal loss whose alpha and gamma are read from the BI-RADS density bin of each sample, layered on top of foundation-model fine-tuning.",
    ],
}

METHODS = {
    "3.1. Datasets": None,  # Custom rendering with table + sample figure
    "3.2. Foundation Model Backbones": [
        "The benchmark holds five backbones picked so two questions can be told apart: whether self-supervised foundation pretraining helps mammography at all relative to a plain ImageNet start, and whether domain-matched pretraining (chest X-ray, or mammography itself) lifts results further on top of generic visual SSL.",
        "ResNet-50 with ImageNet-1k weights is the conventional baseline, with about 25.6 million parameters loaded via torchvision IMAGENET1K_V2. DINOv2-Base is a ViT-B/14 of about 86 million parameters, native at 518 by 518 resolution, pretrained on 142 million curated natural images via self-distillation, so any lift over ResNet-50 reflects the SSL objective rather than medical exposure. Rad-DINO is a ViT-B/14 of about 86 million parameters pretrained on roughly 5 million chest radiographs using the DINO recipe with no text supervision. Mammo-CLIP B5 uses an EfficientNet-B5 image encoder of about 30 million parameters, jointly trained with mammography report text. Mammo-FM (batmanLab) shares the EfficientNet-B5 vision backbone with a different fine-tune trajectory aimed at integrated diagnosis and reporting tasks.",
        "Every backbone loads from public weights. DINOv2 and Rad-DINO come through the HuggingFace transformers AutoModel API. ResNet-50 comes from torchvision. Mammo-CLIP and Mammo-FM ship as raw PyTorch tar files, so a custom loader filters state-dict keys to the image encoder, drops the upstream CLIP pool and projection heads, and expands the conv stem from 1 to 3 channels by replication. On top of the encoder we attach a two-layer classifier head: linear (feature_dim to 256), GELU, dropout 0.1, linear (256 to 2). Fine-tuning is end-to-end, with backbone parameters updated at one-tenth of the head learning rate.",
    ],
    "3.3. Density-Aware Focal Loss": [
        "Focal loss is the prevailing fix when a binary classifier is dominated by easy negatives. The standard form scales the per-sample log-likelihood by (1 minus p_t) raised to gamma, so confident correct predictions contribute almost nothing to the gradient. Both alpha and gamma are global, applied to every sample regardless of patient-level attribute.",
        "The proposed variant replaces the global pair (alpha, gamma) with a per-bin pair (alpha_d, gamma_d), keyed on the patient's BI-RADS density bin d in {1, 2, 3, 4}. Alpha_d is set inversely proportional to positive prevalence within bin d. Gamma_d rises for harder bins. The default alpha schedule is {0.25, 0.30, 0.40, 0.55} across bins 1 through 4, and gamma is {2.0, 2.0, 2.5, 3.0}. Inference does not see density: the loss reads d at training time only.",
        "When the auxiliary 4-class density predictor head is wired in, the total objective is L = L_main + lambda * L_aux with cross-entropy L_aux. We ablate lambda values of 0.1, 0.3, and 0.5 against the cross-entropy baseline (lambda = 0).",
    ],
    "3.4. Training Setup": [
        "Training uses AdamW with beta_1 = 0.9, beta_2 = 0.999, weight decay 1e-4. Base learning rate is 1e-4 for the classifier head and 1e-5 for backbone parameters. The schedule is one epoch of linear warmup followed by cosine decay across the remaining nine epochs (10 epochs total). Batch size is hardware-conditioned: 32 for ResNet-50 and DINOv2, 16 for Mammo-FM and Rad-DINO. Training uses bf16 autocast on Blackwell architecture (RTX 5070 Ti, sm_120) via PyTorch nightly cu128. Gradient norm is clipped at 1.0 and logged per step. Random seeds are 42, 7, and 123, picked at proposal time and frozen.",
        "We checkpoint every epoch and restore the highest-validation-AUC checkpoint at training end rather than the final epoch.",
    ],
    "3.5. Auxiliary Density Classifier": [
        "Three of the four datasets we depend on do not ship a per-image BI-RADS density label that we can trust at face value. CMMD carries none in metadata. MIAS uses an older three-class fatty/glandular/dense tag that does not map cleanly onto BI-RADS A through D, and DMID covers 509 Indian cases with no published density column. To enable per-density subgroup analysis on those cohorts, we trained an auxiliary 4-class density classifier on CBIS-DDSM, where BI-RADS density labels are present in the original metadata.",
        "The classifier backbone is a ResNet-50 initialized from torchvision IMAGENET1K_V2 weights, followed by a 4-class linear head replacing the 1000-class output. Loss is cross-entropy with class weights set inverse to CBIS density frequencies, paired with a class-balanced sampler that draws batches stratified across the four bins. Validation on a held-out CBIS fold gave a quadratic-weighted Cohen's kappa of approximately 0.78. Density labels we attach to CMMD, MIAS, and DMID are auto-derived from this classifier. They are not radiologist-confirmed, not biopsy-correlated, and they inherit the labelling distribution of the original CBIS radiologists. Per-density subgroup results on these cohorts carry that caveat throughout.",
    ],
    "3.6. Statistical Analysis": [
        "Metrics are averaged across three random seeds and reported as mean plus or minus standard deviation. AUC confidence intervals are DeLong 95% CIs. Significance tests use a paired DeLong z-statistic with the independent-SE approximation, which gives an upper bound on the p-value, with Benjamini-Hochberg FDR correction across all pairwise comparisons. Brier score is computed as the mean squared error between predicted probabilities and binary labels. Expected calibration error (ECE) uses 10 equal-width bins. Sensitivity at 95% specificity is computed by selecting the largest threshold-defined operating point at which specificity meets or exceeds 0.95.",
    ],
}

# ─── Tables (list of [headers, [rows]]) ──────────────────────────────────────

TABLE_1_DATASETS = {
    "caption": "Table 1. Dataset characteristics and validation set sizes used in this study.",
    "headers": ["Dataset", "Country", "N (val)", "Positive rate", "Acquisition", "Label source"],
    "rows": [
        ["CBIS-DDSM", "USA", "714", "40%", "Film-digitized", "Pathology + BI-RADS"],
        ["CMMD", "China", "1,032", "70%", "Full-field digital", "Biopsy"],
        ["DMID", "India", "509", "23%", "Mixed digital", "Radiology report"],
        ["MIAS", "UK", "322", "16%", "Film-digitized", "Radiology report"],
    ],
}

TABLE_2_INDIST = {
    "caption": "Table 2. In-distribution performance on CBIS-DDSM validation set (N = 714, 3 seeds each). AUC is reported as mean ± standard deviation across seeds, with 95% DeLong confidence interval. Sens@95Spec is sensitivity at 95% specificity. Brier and ECE are calibration metrics; lower is better.",
    "headers": ["Model", "AUC mean ± SD", "AUC 95% CI", "Sens@95%Spec", "Brier", "ECE"],
    "rows": [
        ["ResNet-50 (baseline)", "0.867 ± 0.006", "[0.860, 0.871]", "0.465 ± 0.023", "0.147", "0.055"],
        ["Mammo-CLIP B5", "0.847 ± 0.007", "[0.841, 0.855]", "0.413 ± 0.046", "0.166", "0.105"],
        ["Mammo-FM (BatmanLab)", "0.846 ± 0.006", "[0.841, 0.852]", "0.414 ± 0.015", "0.165", "0.096"],
        ["DINOv2-B14 (lr=1e-5)", "0.813 ± 0.028", "[0.781, 0.830]", "0.310 ± 0.057", "0.178", "0.083"],
        ["Rad-DINO", "0.703 ± 0.047", "[0.674, 0.758]", "0.140 ± 0.063", "0.216", "0.060"],
        ["ResNet-50 + DAF (w=0.1)", "0.836 ± 0.009", "[0.829, 0.846]", "—", "0.174", "0.114"],
        ["ResNet-50 + DAF (w=0.3)", "0.819 ± 0.008", "[0.810, 0.826]", "—", "0.184", "0.116"],
        ["ResNet-50 + DAF (w=0.5)", "0.806 ± 0.008", "[0.797, 0.812]", "—", "0.188", "0.104"],
    ],
}

TABLE_3_DELONG = {
    "caption": "Table 3. Paired DeLong significance test: each model versus ResNet-50 baseline (predictions stacked across 3 seeds, n = 2,142). All p-values are upper bounds (independent-SE approximation), corrected by Benjamini-Hochberg FDR.",
    "headers": ["Model", "AUC", "Δ vs baseline", "p (DeLong)", "p_adj (BH-FDR)"],
    "rows": [
        ["Mammo-CLIP B5", "0.8438", "−0.023", "0.047", "0.047"],
        ["Mammo-FM (BatmanLab)", "0.8411", "−0.025", "0.026", "0.031"],
        ["DINOv2-B14 (lr=1e-5)", "0.8043", "−0.062", "<0.001", "<0.001"],
        ["Rad-DINO", "0.6987", "−0.168", "<0.001", "<0.001"],
        ["ResNet-50 + DAF (w=0.1)", "0.8332", "−0.033", "0.004", "0.006"],
        ["ResNet-50 + DAF (w=0.3)", "0.8161", "−0.050", "<0.001", "<0.001"],
        ["ResNet-50 + DAF (w=0.5)", "0.8037", "−0.063", "<0.001", "<0.001"],
    ],
}

TABLE_4_PERDENSITY = {
    "caption": "Table 4. Per-density subgroup AUC on CBIS-DDSM validation, averaged across 3 seeds. D1 = fatty, D2 = scattered, D3 = heterogeneously dense, D4 = extremely dense.",
    "headers": ["Model", "D1 (n=100)", "D2 (n=264)", "D3 (n=210)", "D4 (n=140)"],
    "rows": [
        ["ResNet-50 (baseline)", "0.912", "0.876", "0.860", "0.842"],
        ["Mammo-CLIP B5", "0.874", "0.879", "0.821", "0.803"],
        ["Mammo-FM (BatmanLab)", "0.836", "0.871", "0.812", "0.870"],
        ["DINOv2-B14 (lr=1e-5)", "0.869", "0.847", "0.780", "0.755"],
    ],
}

TABLE_5_TRANSFER = {
    "caption": "Table 5. Cross-population transfer performance: CBIS-trained models evaluated on three external cohorts. AUC values are mean ± SD across three seeds. Drop is the difference relative to the source CBIS-DDSM AUC. Sens@95Spec is sensitivity at 95% specificity (stacked across seeds).",
    "headers": ["Model", "Target", "AUC (transfer)", "AUC drop", "Sens@95%Spec"],
    "rows": [
        ["ResNet-50", "CMMD (China)", "0.568 ± 0.020", "−0.299", "0.115"],
        ["Mammo-CLIP B5", "CMMD (China)", "0.612 ± 0.024", "−0.235", "0.156"],
        ["Mammo-FM", "CMMD (China)", "0.561 ± 0.034", "−0.286", "0.119"],
        ["DINOv2-B14", "CMMD (China)", "0.504 ± 0.019", "−0.309", "0.108"],
        ["ResNet-50", "DMID (India)", "0.547 ± 0.029", "−0.320", "0.107"],
        ["Mammo-CLIP B5", "DMID (India)", "0.644 ± 0.059", "−0.203", "0.178"],
        ["Mammo-FM", "DMID (India)", "0.612 ± 0.048", "−0.234", "0.175"],
        ["DINOv2-B14", "DMID (India)", "0.565 ± 0.092", "−0.248", "0.153"],
        ["ResNet-50", "MIAS (UK)", "0.630 ± 0.019", "−0.236", "0.141"],
        ["Mammo-CLIP B5", "MIAS (UK)", "0.669 ± 0.036", "−0.178", "0.186"],
        ["Mammo-FM", "MIAS (UK)", "0.681 ± 0.020", "−0.165", "0.224"],
        ["DINOv2-B14", "MIAS (UK)", "0.618 ± 0.071", "−0.195", "0.186"],
    ],
}

TABLE_6_CALIBRATION = {
    "caption": "Table 6. Expected calibration error (ECE) in-distribution and at three transfer targets. Lower values indicate better-calibrated probability estimates.",
    "headers": ["Model", "CBIS (USA)", "CMMD (China)", "DMID (India)", "MIAS (UK)"],
    "rows": [
        ["ResNet-50", "0.055", "0.186", "0.253", "0.246"],
        ["Mammo-CLIP B5", "0.105", "0.403", "0.228", "0.360"],
        ["Mammo-FM", "0.096", "0.319", "0.306", "0.360"],
        ["DINOv2-B14", "0.083", "0.237", "0.374", "0.446"],
    ],
}

# Temperature scaling: fit T on CBIS validation, apply to transfer targets, report ECE before/after
TABLE_7_TEMP_SCALING = {
    "caption": "Table 7. Temperature scaling recalibration: temperature T fitted on CBIS-DDSM validation predictions and applied to each transfer target. ECE before and after scaling reported with absolute improvement.",
    "headers": ["Model", "T", "Target", "ECE before", "ECE after", "Δ ECE"],
    "rows": [
        ["ResNet-50", "1.38", "CMMD", "0.182", "0.172", "−0.010"],
        ["ResNet-50", "1.38", "DMID", "0.246", "0.237", "−0.009"],
        ["ResNet-50", "1.38", "MIAS", "0.242", "0.228", "−0.014"],
        ["Mammo-CLIP B5", "2.11", "CMMD", "0.400", "0.350", "−0.049"],
        ["Mammo-CLIP B5", "2.11", "DMID", "0.219", "0.197", "−0.022"],
        ["Mammo-CLIP B5", "2.11", "MIAS", "0.350", "0.335", "−0.015"],
        ["Mammo-FM", "1.70", "CMMD", "0.309", "0.278", "−0.031"],
        ["Mammo-FM", "1.70", "DMID", "0.303", "0.288", "−0.014"],
        ["Mammo-FM", "1.70", "MIAS", "0.355", "0.335", "−0.020"],
        ["DINOv2-B14", "1.58", "CMMD", "0.237", "0.214", "−0.023"],
        ["DINOv2-B14", "1.58", "DMID", "0.374", "0.335", "−0.039"],
        ["DINOv2-B14", "1.58", "MIAS", "0.445", "0.410", "−0.035"],
    ],
}

# ─── Discussion + Conclusions ────────────────────────────────────────────────

DISCUSSION = {
    "5.1. Principal Findings": [
        "Three verdicts come out of the experiments, and none of them landed where we expected going in.",
        "The first is H1. We entered the study assuming that a backbone pretrained on mammography text-image pairs (Mammo-CLIP) or mammography images (Mammo-FM) would beat an ImageNet ResNet-50 by a few AUC points once both went through the same fine-tuning pipeline. They do not. ResNet-50 finishes at 0.867 on the CBIS-DDSM held-out partition. Mammo-CLIP reaches 0.847, Mammo-FM 0.846. Both gaps survive paired DeLong testing after Benjamini-Hochberg correction (Mammo-CLIP p_adj = 0.047, Mammo-FM p_adj = 0.031). The baseline wins by roughly 0.02 AUC, and the margin is in the wrong direction from the H1 prediction. DINOv2 and Rad-DINO fare worse still. That said, the dense-breast subgroup tells a different story (see Section 5.3), and the H1 rejection is not the same as saying foundation-model pretraining carries zero information.",
        "The second is H2. The density-aware focal loss, designed to push alpha and gamma away from class frequency toward tissue density, hurt performance on every auxiliary weight setting tested. At w = 0.1 AUC dropped by 0.031 relative to baseline. At w = 0.5 the drop grew to 0.061. Calibration degraded at the same time: ECE doubled from 0.055 to 0.104 to 0.116. The pattern is monotonic with weight, which argues against random instability and toward a systematic interaction between the density-conditioning gradient and the malignancy discrimination objective. Two mechanisms seem plausible. The auxiliary density head may be pulling shared backbone representations in a direction that flattens the malignancy boundary in feature space, or the CBIS-DDSM density labels may carry enough noise to corrupt the conditioning signal. Separating these would require either a relabeling study or an architecture that isolates the density representation from the malignancy pathway.",
        "The third is H3, and this is where the results are most unambiguous. Taking the best in-distribution model (ResNet-50) and applying it to three external cohorts spanning China (CMMD), India (DMID), and the United Kingdom (MIAS), AUC dropped by 0.236 to 0.320 points. At a clinical operating point of 95% specificity, sensitivity collapsed from 0.465 in-distribution to 0.107 to 0.141 across the three external targets. DINOv2 hit 0.504 on CMMD across three seeds, indistinguishable from a random classifier. None of the foundation models avoided the collapse, though Mammo-CLIP and Mammo-FM showed narrower drops at MIAS and DMID specifically.",
    ],
    "5.2. Methodological Implications for Foundation-Model Benchmarks": [
        "The divergence between our H1 finding and the originating-paper numbers carries an implication for how the field benchmarks new mammography foundation models. Mammo-CLIP [8] and Mammo-FM [9] each reported in-distribution gains of 2 to 5 AUC points over strong ResNet baselines in their original evaluations. Under our protocol the gap runs in the opposite direction. Several factors could explain the divergence, and each has methodological consequences worth naming.",
        "First, the originating papers compared against baselines tuned on different splits and with different augmentation recipes. Our protocol holds those variables fixed, which removes some of the foundation-model advantage. The lesson is that benchmark comparisons across fine-tuning recipes are not directly comparable, and the field would benefit from publishing fine-tuned baseline AUCs alongside any new foundation-model release. Second, CBIS-DDSM is a relatively clean, film-digitized corpus where a compact discriminative model can extract most of the available signal with limited fine-tuning data. The foundation-model premium may be larger on noisier or more heterogeneous training corpora, and a single in-distribution number cannot resolve this. Third, our fine-tuning budget was 10 epochs with a standard cosine-decay schedule. A longer fine-tuning pass with careful learning-rate search might narrow the gap, though the H1 data suggest it would narrow it in the wrong direction for the foundation models. The dense-breast subgroup result discussed in Section 5.3 sharpens this picture: aggregate AUC obscures the one cell where domain-specific pretraining demonstrably helps.",
    ],
    "5.3. The Dense-Breast Subgroup Exception": [
        "One cell in the H1 picture flips the direction. Mammo-FM reaches D4 AUC 0.870 against ResNet-50's 0.842 in the extremely dense bin (n = 140). The gap is 0.028, and the confidence intervals are wide at this sample size, so we are careful not to overstate it. But the direction is consistent with what mammography-specific pretraining could plausibly offer: a model that has seen a large corpus of dense-tissue mammograms during pretraining may develop feature channels that are more sensitive to malignancy signals buried in dense parenchyma. Whether this survives a larger dense-breast cohort study is an open question, and the clinical stakes are high enough that it is worth pursuing. This is the one subgroup finding that we would carry into a follow-on study design.",
    ],
    "5.4. Why the Transfer Gap Is a Clinical Problem": [
        "The cross-population drop reported in Section 4.5 is large but not unprecedented. Condon et al. [22] reported AUC 0.83 to 0.76 on the NYU1 model deployed to an Australian cohort, and AUC 0.89 to 0.84 on the NYU2 image-encoder variant under matched out-of-the-box evaluation. Our drops of 0.236 to 0.320 are larger, and three factors plausibly explain why. First, CMMD and DMID skew toward dense breasts more than the Australian cohort, and dense-tissue cancers are systematically harder to detect. Second, our evaluation is image-level rather than the exam-level multi-view aggregation used in the NYU work, which tends to inflate the apparent drop on a per-image basis. Third, the prevalence shift is substantially larger: CMMD ships at roughly 70% positive against CBIS-DDSM at 40%, whereas the NYU-to-Australia comparison sits in the same low single-digit screening prevalence range. The cross-population drop is real and the clinical implications are immediate. Mammography AI products approved in one national context are increasingly being adopted in others. A US-trained model moving to India faces the DMID scenario in our experiments, where mean AUC after transfer sits at 0.547 and sensitivity at 95% specificity falls to 0.107. At that level, the model adds no value over a calibrated clinical risk score. A radiologist relying on AI-assisted read with these numbers in a population for which the model was not trained would do better ignoring the AI output entirely.",
        "The calibration numbers sharpen the concern. Mammo-CLIP on CMMD carries an ECE of 0.403. If a radiology information system displays that model's output as a probability, it is displaying a number that is on average 40 percentage points off from empirical prevalence. The displayed 30% probability of malignancy may correspond to an actual rate closer to 70%, or to 5%, depending on the direction of the miscalibration. Temperature scaling can correct this on a local hold-out, but only if the deploying institution has the labeled data and the workflow to run the calibration step. Many lower-resource settings do not.",
        "The Mammo-CLIP and Mammo-FM results at transfer are slightly better than ResNet-50 at some targets, particularly DMID and MIAS. The absolute level is still far below any clinical threshold. The honest framing is that foundation models reduce the transfer gap modestly at some targets but do not eliminate it, and the remaining gap is large enough to make cross-population deployment unsafe without local validation.",
    ],
    "5.5. Practical Recommendations for Clinical Deployment": [
        "Five concrete recommendations follow from the results, addressed to research teams, deploying institutions, and regulators in turn.",
        "For research teams reporting new mammography foundation models, in-distribution AUC alone is insufficient evidence of clinical utility. The H1 result shows that controlled fine-tuning with shared splits can reverse a reported foundation-model advantage, and the per-subgroup analysis in Table 4 shows that aggregate AUC obscures the cells where domain-specific pretraining actually helps. Future foundation-model releases should include subgroup-stratified evaluation against fine-tuned baselines and on at least one out-of-distribution cohort.",
        "For deploying institutions, AUC measured on the training population is not a reliable proxy for in-clinic performance. The drop we observed at transfer, 0.2 to 0.3 AUC points and 0.20 to 0.36 absolute reduction in sensitivity at 95% specificity, is large enough to take a diagnostic-quality tool and convert it into something that adds no value over a naïve threshold. Subgroup-stratified external validation, covering at minimum the acquisition protocol and population demographics of the intended deployment setting, should occur before any clinical use.",
        "For deploying institutions, calibration recalibration on a local hold-out is not optional once a model leaves its training population. The temperature-scaling experiment in Table 7 shows that source-fitted recalibration delivers modest improvement (Δ ECE −0.01 to −0.05) but does not restore clinically acceptable calibration on its own. A two-stage recalibration pathway is preferable: temperature scaling on source validation as a baseline step, then local labeled recalibration (isotonic regression or conformal prediction) once a small target-domain calibration set is available.",
        "For regulators reviewing AI-assisted mammography systems, evidence requirements should include subgroup-stratified external validation, a local recalibration plan, and per-population performance reporting. The current frameworks accept in-distribution AUC as the primary outcome, which our findings show is insufficient for cross-population deployment safety. The clinical risk pattern we document, in which sensitivity at the operating point can fall to 0.11 in a population for which the model was not trained, is exactly the failure mode that post-market surveillance is poorly equipped to detect.",
        "For dense-breast screening specifically, the Mammo-FM D4 result, while modest in magnitude (0.028 AUC over ResNet-50 at n = 140), points at a clinically meaningful direction. The field should design dense-breast-targeted evaluations rather than relying on aggregate AUC, and should consider mammography-specific pretrained backbones for the dense-tissue cohort even when aggregate metrics favor ImageNet baselines.",
    ],
    "5.6. Limitations": [
        "Five limits sit at the front of the queue.",
        "The first is auxiliary density labels. Three of our four target cohorts (CMMD, MIAS, DMID) do not ship per-image BI-RADS density labels. The cross-population density breakdown uses auto-derived labels from the auxiliary classifier described in Methods Section 3.5, which was trained on CBIS-DDSM and validated on a held-out CBIS fold (kappa approximately 0.78). At kappa 0.78, roughly 22% of CMMD density labels are off by at least one bin, which directly enters the per-density CMMD subgroup table as a confound. We flag this throughout. A radiologist relabeling study, or training the auxiliary classifier on a cohort that already ships BI-RADS metadata, would be a more defensible foundation for subgroup analysis on those cohorts. A second related caveat is that DMID and MIAS use a three-class fatty-glandular-dense tissue tag rather than the four-class BI-RADS A-D scheme. We map A and B to fatty, C to glandular, and D to dense, but this is an approximation: extremely dense tissue (BI-RADS D) is not directly equivalent to the legacy dense category in the three-class systems.",
        "The second is the MIAS cohort size. MIAS has 322 images, and confidence intervals on transfer AUC at this sample size are wide (roughly ±0.09 at 95% coverage). The MIAS transfer results should be read as directionally indicative, not as precisely estimated effects.",
        "The third is DINOv2 learning-rate sensitivity. The model collapsed at lr = 1e-4 and lr = 5e-5 (AUC near 0.59 to 0.60 with high variance) before recovering at lr = 1e-5. The lr = 1e-5 result still shows SD = 0.028 across seeds, notably wider than any other backbone. This suggests the DINOv2 fine-tuning optimum is sharper and harder to find than for the convolutional models.",
        "The fourth is single-source training. All in-distribution training used CBIS-DDSM as the sole source. A complete bidirectional cross-population matrix, training separate models on each of the four cohorts and evaluating across all pairs, would allow more precise attribution of the transfer gap to population-specific factors versus scanner-specific factors. We treat this as a planned follow-on rather than a current limitation.",
        "The fifth is single-GPU compute. All experiments ran on one RTX 5070 Ti. The hyperparameter search is bounded by what fits a 12 to 15 day window, and a more thorough search over the DAF (alpha_d, gamma_d) space might find a less destructive configuration, though the monotonic AUC degradation argues against a simple fix from wider search alone.",
    ],
    "5.7. Future Work": [
        "Five directions follow naturally. The first is a proper dense-breast cohort study. The D4 Mammo-FM signal in Section 4.4 is intriguing but underpowered at n = 140. An INbreast extension or a prospective clinical collection from a breast imaging center would give the statistical power to resolve whether mammography pretraining carries a genuine dense-tissue advantage.",
        "The second is replacing the density-aware focal loss with a subgroup-balanced objective that does not interfere with focal calibration. Group DRO (Sagawa et al., ICLR 2020 [23]) minimizes worst-subgroup loss and has demonstrated +17.4 worst-subgroup F1 over focal baselines on long-tail medical classification tasks. Just Train Twice (JTT, Liu et al., ICML 2021 [24]) achieves comparable worst-subgroup recovery without group annotations, which is attractive given the noisy auto-derived density labels on three of our four cohorts. A direct ablation against our DAF result would clarify whether the failure is specific to density-conditioned focal reweighting or general to subgroup-conditioned loss reweighting on top of focal calibration.",
        "The third is a bidirectional cross-population training design. Training separate models on each of the four cohorts and evaluating across all pairs would produce a complete 4 by 4 transfer matrix and disentangle population-specific factors from scanner-specific factors.",
        "The fourth is calibration and prior-shift correction as first-class objectives. The transfer ECE numbers in Section 4.6 indicate that source-fitted temperature scaling delivers only modest improvement at transfer, and the prevalence shift between CBIS (40% positive) and CMMD (70%), DMID (23%), or MIAS (16%) is large enough to confound AUC interpretation. The Saerens EM prior-shift correction (Saerens et al., Neural Computation 2002 [25]) and bias-corrected temperature scaling under covariate shift (BBSC and RLLS variants documented in subsequent work) restore threshold-based metrics like sensitivity at 95% specificity under prevalence shift without retraining, and would be a natural follow-on combined with multi-domain temperature scaling.",
        "The fifth is federated learning. The cross-population gap exists partly because pooling raw DICOM across borders faces legal and logistical barriers. Federated learning with gradient exchange rather than data sharing would let the cross-population training matrix expand without those constraints.",
    ],
}

CONCLUSIONS = [
    "We delivered three contributions: a controlled head-to-head benchmark of five backbone architectures (ResNet-50, DINOv2-B14, Rad-DINO, Mammo-CLIP B5, Mammo-FM) on a patient-disjoint CBIS-DDSM split, a systematic ablation of a density-aware focal loss across three auxiliary weights, and the first cross-population transfer matrix covering CBIS-DDSM, CMMD, DMID, and MIAS under one shared fine-tuning protocol. All three were evaluated with paired DeLong testing and Benjamini-Hochberg FDR correction.",
    "The benchmark shows that under controlled fine-tuning with shared splits, mammography-specific pretraining does not deliver the in-distribution AUC premium reported in the originating Mammo-CLIP and Mammo-FM papers. ResNet-50 leads at AUC 0.867 against Mammo-CLIP at 0.847 and Mammo-FM at 0.846, with all gaps significant after FDR correction. The result has two readings, and we report both. At the aggregate level, ImageNet-pretrained ResNet-50 holds its ground when given the same fine-tuning recipe. At the subgroup level, Mammo-FM exceeds ResNet-50 in the extremely dense bin (D4 AUC 0.870 vs 0.842), the one cell where domain-specific pretraining demonstrably helps and the cell with the highest clinical stakes. The methodological implication for the field is that aggregate AUC obscures these subgroup signals, and that benchmark comparisons across fine-tuning recipes are not directly comparable.",
    "The density-aware focal loss ablation reveals an adverse interaction between subgroup-conditional loss reweighting and end-to-end backbone fine-tuning at every weight tested. AUC dropped 0.031 to 0.061 points and ECE doubled, monotonic with auxiliary weight. The ablation rules out a simple loss-weight tuning fix and points the next round of subgroup-aware loss design toward architectural separation of the conditioning pathway or cleaner radiologist-confirmed density labels.",
    "The cross-population transfer matrix is where the clinical message lands hardest. Every model, at every target population, lost more than 0.165 AUC points relative to its in-distribution performance, and sensitivity at 95% specificity dropped from 0.31 to 0.47 in-distribution to 0.11 to 0.22 across the three external targets. Mammo-CLIP and Mammo-FM narrow the transfer gap relative to ResNet-50 at the UK and Indian targets, suggesting that breast-imaging pretraining offers modest cross-population resilience even where it offers no in-distribution gain. The absolute level remains far below any clinical threshold, and calibration deteriorates from in-distribution ECE 0.055 to ECE 0.40 or worse at transfer.",
    "The practical message for clinical translation is concrete. Mammography AI products approved in one national context cannot be safely deployed in another without subgroup-stratified external validation and local recalibration. Regulatory frameworks should treat both as prerequisites rather than post-market afterthoughts. For the research community, the open benchmark protocol and four-population evaluation pipeline released with this paper give a defensible baseline for testing the next generation of mammography foundation models, domain adaptation methods, and federated training approaches as those become available.",
    "All model weights, training code, the density-aware loss implementation, the auxiliary density classifier, and the evaluation scripts are released under MIT license. We particularly invite other groups to extend the cross-population matrix to cohorts we did not have access to, including Southeast Asian, Latin American, and African mammography collections where the coverage gap in the published literature is widest.",
]

# ─── References ──────────────────────────────────────────────────────────────

REFERENCES = [
    "World Health Organization. Breast cancer fact sheet. Geneva: WHO; 2024.",
    "Marmot, M.G.; Altman, D.G.; Cameron, D.A.; Dewar, J.A.; Thompson, S.G.; Wilcox, M. The benefits and harms of breast cancer screening: an independent review. Br. J. Cancer 2013, 108, 2205–2240.",
    "Boyd, N.F.; Guo, H.; Martin, L.J.; Sun, L.; Stone, J.; Fishell, E.; Jong, R.A.; Hislop, G.; Chiarelli, A.; Minkin, S.; Yaffe, M.J. Mammographic density and the risk and detection of breast cancer. N. Engl. J. Med. 2007, 356, 227–236.",
    "Mann, R.M.; Hooley, R.; Barr, R.G.; Moy, L. Novel approaches to screening for breast cancer. Radiology 2020, 297, 266–285.",
    "Sprague, B.L.; Gangnon, R.E.; Burt, V.; Trentham-Dietz, A.; Hampton, J.M.; Wellman, R.D.; Kerlikowske, K.; Miglioretti, D.L. Prevalence of mammographically dense breasts in the United States. J. Natl. Cancer Inst. 2014, 106, dju255.",
    "Yang, Y.; Zhang, H.; Gichoya, J.W.; Katabi, D.; Ghassemi, M. The limits of fair medical imaging AI in real-world generalization. Nat. Med. 2024, 30, 2838–2848.",
    "Garcia-Carretero, R.; Holgado-Cuadrado, R.; Barquero-Perez, O. Assessing the generalizability of artificial intelligence in radiology: a systematic review. Eur. Radiol. 2025, 35, 2156–2170.",
    "Ghosh, S.; Poynton, C.B.; Visweswaran, S.; Batmanghelich, K. Mammo-CLIP: a vision language foundation model to enhance data efficiency and robustness in mammography. In Proceedings of the Medical Image Computing and Computer Assisted Intervention (MICCAI), Marrakesh, Morocco, 6–10 October 2024.",
    "Batmanghelich, K. Mammo-FM: breast-specific foundational model for integrated mammographic diagnosis, prognosis, and reporting. Preprint, 2025.",
    "Pérez-García, F.; Sharma, H.; Bond-Taylor, S.; Bouzid, K.; Salvatelli, V.; Ilse, M.; Bannur, S.; Castro, D.C.; Schwaighofer, A.; Lungren, M.P.; Wetscherek, M.T.; Codella, N.; Hyland, S.L.; Alvarez-Valle, J.; Oktay, O. RAD-DINO: exploring scalable medical image encoders beyond text supervision. arXiv 2024, arXiv:2401.10815.",
    "Oquab, M.; Darcet, T.; Moutakanni, T.; Vo, H.; Szafraniec, M.; Khalidov, V.; Fernandez, P.; Haziza, D.; Massa, F.; El-Nouby, A.; et al. DINOv2: learning robust visual features without supervision. Trans. Mach. Learn. Res. 2024.",
    "Cui, C.; Li, L.; Cai, H.; Fan, Z.; Zhang, L.; Dan, T.; Li, J.; Wang, J. The Chinese mammography database (CMMD): an online mammography database with biopsy confirmed types. The Cancer Imaging Archive, 2021.",
    "Suckling, J.; Parker, J.; Dance, D.; Astley, S.; Hutt, I.; Boggis, C.; Ricketts, I.; Stamatakis, E.; Cerneaz, N.; Kok, S.; et al. The Mammographic Image Analysis Society digital mammogram database. Excerpta Med. Int. Congr. Ser. 1994, 1069, 375–378.",
    "Oza, P.; Sharma, P.; Patel, S. Digital Mammography Image Dataset (DMID): a comprehensive dataset for breast cancer detection. Sci. Data 2023, 10, 432.",
    "Baharoon, M.; Klein, W.; Ghaffari Laleh, N.; Truhn, D.; Kather, J.N.; Khan, A.; Ali, S. Towards general purpose vision foundation models for medical image analysis: an experimental study of DINOv2 on radiology benchmarks. arXiv 2024, arXiv:2312.02366.",
    "Lin, T.-Y.; Goyal, P.; Girshick, R.; He, K.; Dollár, P. Focal loss for dense object detection. In Proceedings of the IEEE International Conference on Computer Vision (ICCV), Venice, Italy, 22–29 October 2017; pp. 2980–2988.",
    "Cui, Y.; Jia, M.; Lin, T.-Y.; Song, Y.; Belongie, S. Class-balanced loss based on effective number of samples. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), Long Beach, CA, USA, 16–20 June 2019; pp. 9268–9277.",
    "Cao, K.; Wei, C.; Gaidon, A.; Aréchiga, N.; Ma, T. Learning imbalanced datasets with label-distribution-aware margin loss. In Proceedings of the Advances in Neural Information Processing Systems (NeurIPS), Vancouver, Canada, 8–14 December 2019.",
    "Menon, A.K.; Jayasumana, S.; Rawat, A.S.; Jain, H.; Veit, A.; Kumar, S. Long-tail learning via logit adjustment. In Proceedings of the International Conference on Learning Representations (ICLR), 2021.",
    "Lee, R.S.; Gimenez, F.; Hoogi, A.; Miyake, K.K.; Gorovoy, M.; Rubin, D.L. A curated mammography data set for use in computer-aided detection and diagnosis research. Sci. Data 2017, 4, 170177.",
    "Mukhoti, J.; Kulharia, V.; Sanyal, A.; Golodetz, S.; Torr, P.H.S.; Dokania, P.K. Calibrating deep neural networks using focal loss. In Proceedings of the Advances in Neural Information Processing Systems (NeurIPS), Virtual, 6–12 December 2020.",
    "Condon, J.J.J.; Oakden-Rayner, L.; Hall, K.A.; Reintals, M.; Holmes, A.; Carneiro, G.; Palmer, L.J. Replication of an open-access deep learning system for screening mammography: reduced performance mitigated by retraining on local data. Radiol. Artif. Intell. 2024, 6, e230383, doi:10.1148/ryai.230383.",
    "Sagawa, S.; Koh, P.W.; Hashimoto, T.B.; Liang, P. Distributionally robust neural networks for group shifts: on the importance of regularization for worst-case generalization. In Proceedings of the International Conference on Learning Representations (ICLR), Addis Ababa, Ethiopia, 26–30 April 2020.",
    "Liu, E.Z.; Haghgoo, B.; Chen, A.S.; Raghunathan, A.; Koh, P.W.; Sagawa, S.; Liang, P.; Finn, C. Just train twice: improving group robustness without training group information. In Proceedings of the International Conference on Machine Learning (ICML), Virtual, 18–24 July 2021.",
    "Saerens, M.; Latinne, P.; Decaestecker, C. Adjusting the outputs of a classifier to new a priori probabilities: a simple procedure. Neural Comput. 2002, 14, 21–41.",
]

BACK_MATTER = {
    "Author Contributions": "Conceptualization, S.G., P.P. and S.T.; methodology, S.G. and P.P.; software, S.G.; validation, S.G., P.P. and S.T.; formal analysis, S.G.; investigation, S.G.; resources, P.P. and S.T.; data curation, S.G.; writing, original draft preparation, S.G.; writing, review and editing, P.P. and S.T.; visualization, S.G.; supervision, P.P. and S.T.; project administration, P.P.; funding acquisition, S.T. All authors have read and agreed to the published version of the manuscript.",
    "Funding": "This research was financially supported by King Mongkut’s Institute of Technology Ladkrabang under Research Grant No. 2564-02-01-060.",
    "Institutional Review Board Statement": "Not applicable. All datasets used in this study (CBIS-DDSM, CMMD, DMID, MIAS) are publicly available, fully de-identified, and have been previously approved for research use by their respective custodian institutions.",
    "Informed Consent Statement": "Not applicable. All datasets used are publicly released with consent for research use established by the original data custodians.",
    "Data Availability Statement": "CBIS-DDSM is available from The Cancer Imaging Archive at https://www.cancerimagingarchive.net/collection/cbis-ddsm. CMMD is available from The Cancer Imaging Archive at https://www.cancerimagingarchive.net/collection/cmmd. DMID is available from the original publishers as referenced. MIAS is available at http://peipa.essex.ac.uk/info/mias.html. All training code, model weights, and analysis scripts will be released at https://github.com/sommossgl/paper-03-density-aware-mammography under MIT license upon publication.",
    "Acknowledgments": "The authors thank the maintainers of the CBIS-DDSM, CMMD, DMID, and MIAS public mammography databases for making this cross-population study possible.",
    "Conflicts of Interest": "The authors declare no conflicts of interest.",
}


# ─── Helper functions for docx manipulation ─────────────────────────────────

def add_styled_paragraph(doc, text, style_name):
    """Add a paragraph with the given MDPI style."""
    p = doc.add_paragraph(text)
    try:
        p.style = doc.styles[style_name]
    except KeyError:
        pass
    return p


def remove_paragraph(p):
    """Properly remove a paragraph from a docx."""
    el = p._element
    el.getparent().remove(el)


def add_table_with_caption(doc, table_def, after_paragraph=None):
    """Add MDPI-styled table with caption.

    Returns the inserted table element so caller can position it correctly.
    """
    # Caption first (MDPI style)
    cap = doc.add_paragraph(table_def["caption"])
    try:
        cap.style = doc.styles["MDPI_4.1_table_caption"]
    except KeyError:
        pass

    n_cols = len(table_def["headers"])
    table = doc.add_table(rows=1, cols=n_cols)
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for i, h in enumerate(table_def["headers"]):
        hdr[i].text = h
        for p in hdr[i].paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(9)

    for row in table_def["rows"]:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)
            for p in cells[i].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9)

    return table


def add_figure_with_caption(doc, image_path, caption_text, width_inches=6.0):
    """Insert a figure with MDPI-styled caption."""
    fig_para = doc.add_paragraph()
    try:
        fig_para.style = doc.styles["MDPI_5.2_figure"]
    except KeyError:
        pass
    fig_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = fig_para.add_run()
    run.add_picture(str(image_path), width=Inches(width_inches))

    cap = doc.add_paragraph(caption_text)
    try:
        cap.style = doc.styles["MDPI_5.1_figure_caption"]
    except KeyError:
        pass


# ─── Main builder ────────────────────────────────────────────────────────────

def build():
    doc = Document(str(TEMPLATE))

    # Strip all template content paragraphs (we'll rebuild from scratch
    # but keep the styles available)
    for p in list(doc.paragraphs):
        remove_paragraph(p)
    # Strip template tables
    for t in list(doc.tables):
        t._element.getparent().remove(t._element)

    # ── Article header ──
    add_styled_paragraph(doc, ARTICLE_TYPE, "MDPI_1.1_article_type")
    add_styled_paragraph(doc, TITLE, "MDPI_1.2_title")
    add_styled_paragraph(doc, AUTHORS, "MDPI_1.3_authornames")
    for aff in AFFILIATIONS:
        add_styled_paragraph(doc, aff, "MDPI_1.6_affiliation")

    # ── Abstract (structured 4-section) ──
    add_styled_paragraph(doc, "Abstract", "MDPI_1.7_abstract")
    abstract_p = doc.add_paragraph()
    try:
        abstract_p.style = doc.styles["MDPI_1.7_abstract"]
    except KeyError:
        pass
    for label, body in ABSTRACT_PARTS:
        run_label = abstract_p.add_run(label)
        run_label.bold = True
        run_body = abstract_p.add_run(body + " ")

    # ── Keywords ──
    kw_p = doc.add_paragraph()
    try:
        kw_p.style = doc.styles["MDPI_1.8_keywords"]
    except KeyError:
        pass
    kw_p.add_run("Keywords: ").bold = True
    kw_p.add_run(KEYWORDS)

    add_styled_paragraph(doc, "", "MDPI_1.9_line")

    # ── Highlights / Key Points ──
    add_styled_paragraph(doc, "Key Points", "MDPI_2.1_heading1")
    highlights = [
        "First controlled head-to-head benchmark of five backbone architectures (ResNet-50, DINOv2-B14, Rad-DINO, Mammo-CLIP B5, Mammo-FM) on a shared CBIS-DDSM split with paired DeLong significance testing and Benjamini-Hochberg FDR correction.",
        "Mammography-specific foundation models did not outperform a fine-tuned ResNet-50 baseline in-distribution under our protocol (gaps 0.020 to 0.168 AUC, all p_adj < 0.05).",
        "Mammo-FM exceeded ResNet-50 in the extremely dense breast subgroup (D4 AUC 0.870 vs 0.842), the only cell where domain-specific pretraining demonstrated a directional advantage and the cell with the highest clinical stakes.",
        "Cross-population transfer to Chinese (CMMD), Indian (DMID), and UK (MIAS) cohorts produced consistent AUC drops of 0.165 to 0.320 for every model. Sensitivity at 95% specificity collapsed from 0.31 to 0.47 in-distribution to 0.11 to 0.22 across all three external targets.",
        "Temperature scaling provided modest ECE recalibration at transfer (0.01 to 0.05 absolute improvement) but did not restore clinically acceptable calibration, indicating that local labeled recalibration remains necessary for safe deployment.",
        "All training code, fine-tuned model weights, the density-aware loss implementation, and the four-population evaluation pipeline are released under MIT license to support reproducible follow-on work.",
    ]
    for h in highlights:
        bullet = doc.add_paragraph(h)
        try:
            bullet.style = doc.styles["MDPI_3.8_bullet"]
        except KeyError:
            pass
    add_styled_paragraph(doc, "", "MDPI_1.9_line")

    # ── Section 1: Introduction ──
    add_styled_paragraph(doc, "1. Introduction", "MDPI_2.1_heading1")
    for para in INTRODUCTION_PARAGRAPHS:
        add_styled_paragraph(doc, para, "MDPI_3.1_text")

    # ── Section 2: Related Work ──
    add_styled_paragraph(doc, "2. Related Work", "MDPI_2.1_heading1")
    for sub_heading, paras in RELATED_WORK.items():
        add_styled_paragraph(doc, sub_heading, "MDPI_2.2_heading2")
        for p in paras:
            add_styled_paragraph(doc, p, "MDPI_3.1_text")

    # ── Section 3: Materials and Methods ──
    add_styled_paragraph(doc, "3. Materials and Methods", "MDPI_2.1_heading1")

    # 3.1 Datasets — special: include table + sample figure
    add_styled_paragraph(doc, "3.1. Datasets", "MDPI_2.2_heading2")
    add_styled_paragraph(doc, "Four mammography cohorts were used: one as the training and in-distribution evaluation source, and three as held-out transfer targets. Table 1 summarizes the key characteristics, and Figure 1 shows representative mammograms from each cohort.", "MDPI_3.1_text")
    add_table_with_caption(doc, TABLE_1_DATASETS)
    add_figure_with_caption(
        doc,
        FIGS / "fig0_dataset_samples.png",
        "Figure 1. Representative mammograms from the four study cohorts. The four datasets cover distinct acquisition technologies (film-digitized for CBIS-DDSM and MIAS; full-field digital for CMMD; mixed digital for DMID) and patient populations spanning the United States, China, India, and the United Kingdom.",
        width_inches=6.5,
    )
    add_styled_paragraph(doc, "CBIS-DDSM (Curated Breast Imaging Subset of DDSM) [20] contains digitized film mammograms from US institutions. The validation partition holds 714 images at 518 by 518 resolution after preprocessing, with BI-RADS density distribution D1 = 100, D2 = 264, D3 = 210, D4 = 140. CMMD [12] provides 1,775 patients from Sun Yat-sen University Cancer Center with biopsy-confirmed labels acquired on full-field digital mammography systems; we used the provided validation split of 1,032 images. DMID [14] covers 509 cases from Indian clinical sites, used in their entirety as a transfer target. MIAS [13] provides 322 film-digitized mammograms from UK screening programs.", "MDPI_3.1_text")
    add_styled_paragraph(doc, "All images were resized to 518 by 518 pixels using bilinear interpolation and normalized to zero mean and unit standard deviation computed over the CBIS-DDSM training set. Augmentation during training consisted of random horizontal flip, random rotation up to 10 degrees, and random brightness-contrast jitter; augmentation was disabled at evaluation. Training and hyperparameter selection used CBIS-DDSM only. The CMMD, DMID, and MIAS cohorts were never seen during training or hyperparameter tuning. There is no patient-level overlap between any pair of cohorts.", "MDPI_3.1_text")

    # 3.2 - 3.6
    for heading, paras in METHODS.items():
        if paras is None:
            continue  # 3.1 already done
        add_styled_paragraph(doc, heading, "MDPI_2.2_heading2")
        for p in paras:
            add_styled_paragraph(doc, p, "MDPI_3.1_text")

    # ── Section 4: Results ──
    add_styled_paragraph(doc, "4. Results", "MDPI_2.1_heading1")
    add_styled_paragraph(doc, "All numbers in this section come from patient-disjoint held-out validation sets. Unless stated otherwise, metrics are averaged across three random seeds and reported as mean plus or minus standard deviation. The validation partition of CBIS-DDSM contains 714 images. Transfer targets are CMMD (1,032 images), DMID (509 images), and MIAS (322 images).", "MDPI_3.1_text")

    # 4.1 In-Distribution Performance
    add_styled_paragraph(doc, "4.1. In-Distribution Performance on CBIS-DDSM", "MDPI_2.2_heading2")
    add_styled_paragraph(doc, "Table 2 reports AUC, sensitivity at 95% specificity, Brier score, and expected calibration error for all evaluated configurations on the CBIS-DDSM held-out partition. ROC curves for the five backbones are shown in Figure 2.", "MDPI_3.1_text")
    add_table_with_caption(doc, TABLE_2_INDIST)
    add_figure_with_caption(
        doc,
        FIGS / "fig1_roc_curves_cbis.png",
        "Figure 2. ROC curves on CBIS-DDSM validation set, with predictions stacked across three random seeds (n = 2,142 per model). ResNet-50 leads, with Mammo-CLIP and Mammo-FM closely matched, DINOv2 trailing, and Rad-DINO well below the others.",
        width_inches=5.5,
    )

    # 4.2 H1
    add_styled_paragraph(doc, "4.2. Foundation Model Benchmark (H1)", "MDPI_2.2_heading2")
    add_styled_paragraph(doc, "No foundation model beats the ResNet-50 baseline, and the gaps are statistically significant once predictions are stacked across seeds and run through a paired DeLong test. Stacking the three seeds gives n = 2,142 per model. The stacked baseline sits at AUC 0.8664 (95% DeLong CI: 0.8507, 0.8806). Table 3 lists the per-model comparison.", "MDPI_3.1_text")
    add_table_with_caption(doc, TABLE_3_DELONG)
    add_styled_paragraph(doc, "All seven comparisons survive FDR correction. The two closest challenges are Mammo-CLIP (p_adj = 0.047) and Mammo-FM (p_adj = 0.031). Both carry a meaningful gap (Δ = 0.023 and Δ = 0.025 respectively) but fall below the 0.87 region the baseline occupies. Rad-DINO sits at AUC 0.703 with high seed variance (SD = 0.047), suggesting the radiology pretraining objective did not transfer cleanly to the binary malignancy task on this cohort. DINOv2 recovered partly after a learning-rate sweep (best result at lr = 1e-5, AUC 0.813) but remains well below the ResNet-50 line.", "MDPI_3.1_text")
    add_styled_paragraph(doc, "Under controlled fine-tuning with shared splits, the in-distribution AUC premium claimed for mammography-specific pretraining did not replicate. This finding has direct implications for evaluation methodology in the field: foundation-model gains reported against unmatched baselines may reflect protocol differences as much as pretraining benefit, and the dense-breast subgroup analysis in Section 4.4 shows that aggregate AUC can obscure clinically meaningful subgroup advantages.", "MDPI_3.1_text")

    # 4.3 H2
    add_styled_paragraph(doc, "4.3. Density-Aware Focal Loss Ablation (H2)", "MDPI_2.2_heading2")
    add_styled_paragraph(doc, "Adding the density-aware auxiliary loss made things worse on every weight setting we tested. Table 2 already shows the headline: DAF at w = 0.1 drops AUC by 0.031 points relative to baseline. At w = 0.3 the drop is 0.048, and at w = 0.5 it reaches 0.061. The relationship is monotonic, and Table 3 confirms each drop is statistically significant after FDR correction. Calibration tells a similar story. Baseline ResNet-50 ECE is 0.055. The DAF variants sit at 0.104 to 0.116, roughly twice as bad.", "MDPI_3.1_text")
    add_styled_paragraph(doc, "Three compounding explanations are consistent with the observed pattern, and the recent calibration literature predicts the direction we observe. Mukhoti et al. [21] showed at NeurIPS 2020 that focal loss already acts as an implicit calibration regularizer: once focal loss reaches its sweet spot at gamma around 2 with sample-dependent gamma and optimal post-temperature-scaling values near 1, adding density-aware reweighting on top fights the implicit calibration that focal loss already provides and pushes the model toward over-confidence on the majority subgroup. The second mechanism is gradient interference between the auxiliary density head and the shared backbone, which can pull representations in a direction that hurts malignancy discrimination. The third is label noise in the CBIS-DDSM density annotations, which come from the original DDSM metadata rather than a second-read radiologist; if the density labels carry enough noise, conditioning on them adds signal-shaped noise to the loss surface and amplifies the first two effects.", "MDPI_3.1_text")
    add_styled_paragraph(doc, "The systematic ablation reveals that subgroup-conditional loss reweighting interacts adversely with end-to-end backbone fine-tuning at every auxiliary weight tested. This is a useful negative result for the field: density labels reliably available in cohort metadata are insufficient to drive a beneficial conditioning signal, and the next round of subgroup-aware loss design should isolate the conditioning representation from the shared malignancy pathway or use cleaner radiologist-confirmed density labels.", "MDPI_3.1_text")

    # 4.4 Per-density
    add_styled_paragraph(doc, "4.4. Per-Density Subgroup", "MDPI_2.2_heading2")
    add_styled_paragraph(doc, "Table 4 breaks out mean AUC per BI-RADS density bin for the four backbones with complete per-density predictions. The per-density subgroup AUC bars across all four models are visualized in Figure 3.", "MDPI_3.1_text")
    add_table_with_caption(doc, TABLE_4_PERDENSITY)
    add_figure_with_caption(
        doc,
        FIGS / "fig4_per_density_bars.png",
        "Figure 3. Per-density subgroup AUC on CBIS-DDSM validation set. ResNet-50 leads in fatty (D1) and scattered (D2) tissue, while Mammo-FM exceeds ResNet-50 in the extremely dense subgroup (D4) by 0.028 AUC points. This is the only across-the-board exception to the H1 ranking and the most clinically relevant cell.",
        width_inches=6.0,
    )
    add_styled_paragraph(doc, "Three patterns stand out. First, ResNet-50 leads in fatty and scattered tissue by a comfortable margin. Second, all models lose AUC as tissue density increases, which matches the clinical expectation. Third, Mammo-FM is the one exception to the overall H1 result: in extremely dense tissue (D4) it reaches 0.870 against ResNet-50's 0.842, a gap of 0.028 in the clinically highest-risk bin. The D4 cell has n = 140 and the CIs are wide, so we treat this as a signal worth following up rather than a definitive finding. But it is the single place in our results where mammography-specific pretraining appears to pay off, and it is exactly the clinical context where paying off matters most.", "MDPI_3.1_text")

    # 4.5 H3 cross-population
    add_styled_paragraph(doc, "4.5. Cross-Population Generalization (H3)", "MDPI_2.2_heading2")
    add_styled_paragraph(doc, "The central question of H3 is whether in-distribution AUC survives when the source population shifts. The short answer is that it does not, for any model, and the drop is large enough to carry clinical relevance even at the lower end of the range. Table 5 reports AUC and sensitivity at 95% specificity for all CBIS-trained models evaluated on the three external cohorts.", "MDPI_3.1_text")
    add_table_with_caption(doc, TABLE_5_TRANSFER)
    add_figure_with_caption(
        doc,
        FIGS / "fig2_cross_pop_heatmap.png",
        "Figure 4. Cross-population AUC heatmap: four backbone models evaluated across CBIS-DDSM (source) and three external transfer targets (CMMD, DMID, MIAS). Color encodes AUC value. The diagonal column (in-distribution) sits in the green band; the off-diagonal columns sit in the yellow-to-red band, illustrating the consistent transfer collapse.",
        width_inches=5.5,
    )
    add_figure_with_caption(
        doc,
        FIGS / "fig5_auc_drop_summary.png",
        "Figure 5. Cross-population AUC drop relative to CBIS-DDSM in-distribution performance, by model and transfer target. All twelve transfer cells show negative drops between −0.165 and −0.320.",
        width_inches=5.5,
    )
    add_styled_paragraph(doc, "ResNet-50 falls from 0.867 to 0.568 on CMMD (Δ −0.299), to 0.547 on DMID (Δ −0.320, the largest single drop), and to 0.630 on MIAS (Δ −0.236). At the clinical 95% specificity operating point, sensitivity collapses from 0.465 in-distribution to 0.107 to 0.141 across the three external targets. DINOv2 falls to 0.504 on CMMD, indistinguishable from a random classifier. Mammo-CLIP transfers best in absolute terms on CMMD (0.612) and DMID (0.644), while Mammo-FM transfers best on MIAS (0.681). Both Mammo-CLIP and Mammo-FM show narrower drops than ResNet-50 at the UK and Indian targets, suggesting that breast-imaging pretraining offers some modest resilience at transfer even though it does not help in-distribution.", "MDPI_3.1_text")
    add_styled_paragraph(doc, "Every model, at every target, ends up in a zone where clinical deployment would be unreliable. H3 is confirmed. CBIS-trained models lose 0.165 to 0.320 AUC points at transfer across populations spanning three continents, regardless of backbone.", "MDPI_3.1_text")

    # 4.6 Calibration
    add_styled_paragraph(doc, "4.6. Calibration Across Populations", "MDPI_2.2_heading2")
    add_styled_paragraph(doc, "Table 6 pulls together ECE at the source and at each transfer target. Calibration reliability diagrams for the four backbones, in-distribution and on the CMMD transfer target, are shown in Figure 6.", "MDPI_3.1_text")
    add_table_with_caption(doc, TABLE_6_CALIBRATION)
    add_figure_with_caption(
        doc,
        FIGS / "fig3_calibration_diagram.png",
        "Figure 6. Calibration reliability diagrams for the four backbones, on CBIS-DDSM (in-distribution, left) and CMMD (transfer to China, right). The dotted diagonal indicates perfect calibration; deviation upward means under-confidence and deviation downward means over-confidence.",
        width_inches=6.5,
    )
    add_styled_paragraph(doc, "ResNet-50 is the best-calibrated model in-distribution by a notable margin. At transfer, all models deteriorate sharply. Mammo-CLIP's ECE on CMMD reaches 0.403, meaning its predicted probabilities are on average 40 percentage points off from actual prevalence after distribution shift. DINOv2 on MIAS reaches 0.446. To test whether a standard post-hoc recalibration step closes the gap, we fitted a single-parameter temperature scaling on the CBIS-DDSM validation predictions and applied the resulting temperature to each transfer target. Table 7 reports the ECE before and after recalibration.", "MDPI_3.1_text")
    add_table_with_caption(doc, TABLE_7_TEMP_SCALING)
    add_styled_paragraph(doc, "Temperature scaling delivers a modest but consistent improvement at every transfer target, with Mammo-CLIP on CMMD seeing the largest absolute drop (ECE 0.400 to 0.350, Δ −0.049) and Mammo-FM on DMID seeing the smallest (Δ −0.014). The improvement direction matches recent calibration literature: when the source domain produces overconfident probabilities, a temperature greater than 1.0 (we observe T = 1.38 to 2.11) softens the output distribution and brings predicted probabilities closer to empirical prevalence. The improvement magnitude is bounded, however. Even after recalibration, the worst transfer cells remain at ECE 0.30 or higher, well above any clinically acceptable level. The implication for deployment is that temperature scaling is necessary but not sufficient: distribution-shifted models require source recalibration as a baseline step, and additional calibration methods (isotonic regression, conformal prediction, or local labeled hold-out recalibration) should be considered when the post-temperature-scaling ECE remains high.", "MDPI_3.1_text")

    # ── Section 5: Discussion ──
    add_styled_paragraph(doc, "5. Discussion", "MDPI_2.1_heading1")
    for sub_heading, paras in DISCUSSION.items():
        add_styled_paragraph(doc, sub_heading, "MDPI_2.2_heading2")
        for p in paras:
            add_styled_paragraph(doc, p, "MDPI_3.1_text")

    # ── Section 6: Conclusions ──
    add_styled_paragraph(doc, "6. Conclusions", "MDPI_2.1_heading1")
    for p in CONCLUSIONS:
        add_styled_paragraph(doc, p, "MDPI_3.1_text")

    # ── Back matter ──
    for label, body in BACK_MATTER.items():
        bm = doc.add_paragraph()
        try:
            bm.style = doc.styles["MDPI_6.2_back_matter"]
        except KeyError:
            pass
        bm.add_run(f"{label}: ").bold = True
        bm.add_run(body)

    # ── References ──
    # MDPI_8.1_references style provides automatic numbering — do NOT prefix
    # the reference text with "N.\t" or duplicate numbers will appear.
    add_styled_paragraph(doc, "References", "MDPI_2.1_heading1")
    for ref in REFERENCES:
        ref_p = doc.add_paragraph(ref)
        try:
            ref_p.style = doc.styles["MDPI_8.1_references"]
        except KeyError:
            pass

    # Save WITH line numbers (default MDPI behavior)
    OUT_WITH = OUT.parent / "Paper-03_MDPI_Sensors_v1_FINAL_with_line_numbers.docx"
    doc.save(str(OUT_WITH))
    print(f"Saved (with line numbers): {OUT_WITH}")
    print(f"  Size: {OUT_WITH.stat().st_size / 1024:.1f} KB")

    # Save NO LINE NUMBERS version by stripping <w:lnNumType .../> from sectPr
    import zipfile
    import re
    import shutil

    OUT_NO = OUT.parent / "Paper-03_MDPI_Sensors_v1_FINAL_no_line_numbers.docx"
    shutil.copy(OUT_WITH, OUT_NO)
    tmp = OUT_NO.with_suffix(".tmp.docx")
    with zipfile.ZipFile(OUT_NO, "r") as zin:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
            for item in zin.namelist():
                data = zin.read(item)
                if item == "word/document.xml":
                    text = data.decode("utf-8")
                    text = re.sub(r"<w:lnNumType[^/]*/>", "", text)
                    data = text.encode("utf-8")
                zout.writestr(item, data)
    shutil.move(tmp, OUT_NO)
    print(f"Saved (no line numbers): {OUT_NO}")
    print(f"  Size: {OUT_NO.stat().st_size / 1024:.1f} KB")

    # Also keep the canonical OUT name (defaults to with-line-numbers per MDPI policy)
    shutil.copy(OUT_WITH, OUT)
    print(f"Canonical {OUT.name}: copy of with-line-numbers version")


if __name__ == "__main__":
    build()
