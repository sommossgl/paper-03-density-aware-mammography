# 2. Related Work

## 2.1 Foundation Models for Medical Imaging

The path to mammography-specific foundation models has run through three overlapping waves, and each one resolved a problem the previous wave had left open.

The first wave (2020 to 2022) carried general self-supervised learning recipes from natural images into clinical data. SimCLR [1], MoCo [2], and BYOL [3] established contrastive pretraining as a label-efficient alternative to supervised ImageNet weights. Masked image modeling followed soon after. MAE [4] showed that reconstructing 75% of masked patches yields strong transfer features, and iBOT [5] folded a learned tokenizer into the masking objective. Together these methods set the SSL toolbox that medical imaging would adapt for years afterward.

The second wave brought domain alignment. ConVIRT [6] paired chest radiographs with their reports under a contrastive objective and cut the labels needed for downstream tasks by roughly 10x. GLoRIA [7] added local region-to-word attention. MedCLIP [8] decoupled the image-text pair assumption so unpaired clinical archives could be used. CheXzero [9] reached radiologist-level zero-shot detection on chest X-rays, and BiomedCLIP [10] scaled the same idea to 15M PubMed figure-caption pairs. RETFound [11] in retina and MedSAM [12] across ten modalities established the precedent that disease-area-specific foundation models outperform general-purpose backbones at low-label budgets. Around the same time DINOv2 [13] arrived, trained on 142M curated natural images, and an extensive radiology evaluation by Baharoon et al. [14] found it competitive with ImageNet-21K supervised pretraining on chest X-ray, CT, and MRI tasks. RAD-DINO [15] then trained the DINOv2 recipe on 5M+ chest radiographs without any text supervision and matched or beat language-supervised peers on classification and segmentation.

The third wave, which is still landing as of early 2026, consists of mammography-specific foundation models. Mammo-CLIP [16] (MICCAI 2024, top 11%) was the first published mammogram-report VLM, with Multi-View Supervision and a sentence-level attribution module called Mammo-FActOR. MammoDINO [17] adapted DINOv2 with breast-tissue-aware crop sampling on roughly 1.4M images and reported VinDr-Mammo cancer-detection AUC of 0.918, several points above ResNet50 and Mammo-CLIP on the same internal split. VersaMammo [18] aggregated 706,239 mammograms from 21 sources, ran a 92-task benchmark, and finished first on 50 of 68 internal tasks. Mammo-FM [19] added a dual-encoder VLM targeting integrated diagnosis, prognosis, and report generation.

Each of these papers compares itself against a non-overlapping subset of peers. None of them holds an identical evaluation protocol over CBIS-DDSM, CMMD, and RSNA simultaneously while running Mammo-CLIP, RAD-DINO, DINOv2, and an ImageNet ResNet-50 baseline through it. The closest precedent, Baharoon et al. [14], does this for general radiology but skips mammography entirely. FairMedFM [20] (NeurIPS 2024 Datasets and Benchmarks) covers fairness across modalities yet does not target mammography density subgroups. The neutral arena is missing, and that is the first opening this study addresses.


## 2.2 Deep Learning for Breast Cancer Detection on Mammography

Mammography AI for cancer detection has matured along two threads, classifier-style screening models and detector-style mass and microcalcification localization, and both have shifted recently toward transformer or hybrid architectures.

On the screening side, McKinney et al. [21] (Nature 2020) reported the Google Health system trained on UK data with a 5.7-percentage-point absolute false-positive reduction on a US cohort and a 9.4-point false-negative reduction. Reproducibility critiques followed [22], but the result anchored the field. Mirai [23], a multi-time-point risk model, was later validated across seven hospitals in five countries with a C-index of 0.81 at Karolinska, 0.79 at Chang Gung Memorial Hospital in Taiwan, and 0.76 at Massachusetts General Hospital. Hsu et al. [24] then evaluated Mirai in a Mexican cohort and found discrimination lower than in the original US population, a reminder that "globally validated" claims depend on which countries are sampled. The 2023 RSNA Screening Mammography Challenge attracted 1,687 teams; the post-hoc analysis [25] reported top-algorithm sensitivity of 52.0% on US data and 68.1% on Australian data at fixed specificity, a 16-percentage-point gap on the same model across only two Western cohorts.

Single-dataset benchmarks have also kept moving. A multi-stage segmentation-plus-classification cascade reached 0.957 AUC on CBIS-DDSM [26]. ConvNeXt and EfficientNet head-to-head studies on RSNA [27, 28] put the AUC ceiling around 0.94 for ConvNeXt and 0.92 for EfficientNet. Mammo-Bench [29] aggregated DDSM, CBIS-DDSM, INbreast, KAU-BCMD, CDD-CESM, CMMD, and DMID into one pool, but trained jointly rather than studying population shift. Detector-style work has converged on transformer or YOLO-family heads. A recent comparative study [30] benchmarked Cascade R-CNN, YOLOv12 variants, RTMDet-X, and RT-DETR-X across four datasets, and YOLO-v8 reached mAP@50 of 0.921 for microcalcifications [31], beating Mask R-CNN by a wide margin.

A few prospective studies have surfaced the failure modes that aggregate AUC numbers tend to hide. The AI-STREAM trial [32] catalogued the cancers commercial AI-CAD missed in real screening, and the misses concentrated in dense breasts, architectural distortion, and amorphous microcalcification. A retrospective audit [33] put the miss rate at 14% on invasive cancers, again with dense-breast cases overrepresented. These findings make the case that headline AUC, even when high, papers over a clinically important subgroup gap.

What remains uncovered is a peer-reviewed, head-to-head benchmark of mammography foundation models on shared CBIS-DDSM, CMMD, and RSNA splits, with per-subgroup reporting. Existing reports either compare on private internal data (MammoDINO, VersaMammo) or stop short of cross-population evaluation (Mammo-CLIP).


## 2.3 Class Imbalance and Density-Aware Methods

Loss-function research for imbalanced classification has matured into a recognizable lineage, and BI-RADS density gives mammography a particularly clean instance of the problem.

Focal loss [34] introduced the modulating factor (1 - p_t)^γ that down-weights well-classified examples, so gradient updates concentrate on hard, misclassified samples. The framework was originally built for the foreground-background imbalance of dense object detection, but its α-balanced variant became the default reweighting tool whenever class frequency skews badly. Cui et al. [35] then argued each new sample contributes diminishing marginal information once a class fills up, and proposed the effective-number weighting (1 - β) / (1 - β^n_c) that gave a softer rebalancing curve. LDAM [36] derived a generalization bound and assigned margins Δ_y proportional to n_y^(-1/4) so rare classes received larger logit margins, paired with deferred reweighting to avoid early-epoch feature collapse. Menon et al. [37] reframed class-balanced training as a logit shift, subtracting τ · log(π_y) from logits, with a Fisher-consistency proof that earlier reweighting heuristics lacked. Ridnik et al. [38] decoupled the focusing parameter into γ_+ and γ_- for asymmetric multi-label settings, which is the precedent for letting γ vary across subgroups rather than just classes. GHM [39] sidestepped hyperparameter tuning by binning examples by gradient-norm density.

Density-specific work in mammography has run on a parallel track. Wu et al. [40] established the canonical four-class BI-RADS density CNN on a 200K+ NYU dataset with Cohen's κ around 0.78. Lehman et al. [41] deployed a density model clinically at MGH with 94% binary agreement against a consensus radiologist panel, and Matthews et al. [42] extended that to multi-vendor and multi-site validation including synthetic mammography. Squires et al. [43] then evaluated density estimation across imaging modalities and self-reported race, finding the model preserved correlation with VolparaDensity across all subgroups but with reduced precision in patients reporting Black race. Multi-task setups by Kyono et al. [44] and Walton et al. [45] showed density supervision regularizes cancer features, lifting cancer AUC by roughly 1.5 points over single-task baselines. The most directly relevant prior is Castiglioni et al. [46], which studied how class imbalance interacts with multi-task density classification and found vanilla MTL underperforms on rare BI-RADS-d cases unless combined with explicit reweighting. That paper, however, treated density as the target rather than as a conditioning variable for cancer detection.

The clinical motivation for treating BI-RADS-d as a high-stakes minority is well established. Boyd et al. [47] (NEJM) reported women in the highest density quartile face 4 to 6x higher cancer risk and up to 17x higher interval-cancer risk than women in the lowest quartile. Mammographic sensitivity drops from roughly 85% in fatty breasts to between 51% and 71% in extremely dense breasts [48, 49]. Approximately 8 to 10% of screening women fall in BI-RADS-d. Larsen et al. [50] (n=99,489 in BreastScreen Norway) confirmed at population scale that AI sensitivity tracks density, and Drukker et al. [51] reported relative-risk false-positive rates of 1.89 for BI-RADS-c and 2.49 for BI-RADS-d compared with BI-RADS-a. The picture is consistent: the smallest subgroup is also the riskiest, and current systems serve it least well.

What has not yet been published is a focal-style loss whose α and γ depend on the BI-RADS density bin of each sample, layered on top of foundation-model fine-tuning. Standard variants (CB-focal, LDAM-DRW, logit-adjusted softmax) reweight by class label, not by clinical subgroup, even when density metadata is reliably available [40, 41, 42].


## 2.4 Cross-Population Validation in Medical AI

Bias and generalization research in medical AI has grown into a substantial literature, but mammography has not yet absorbed its lessons fully.

The framing texts came first. Obermeyer et al. [52] (Science 2019) showed a deployed risk-stratification algorithm covering roughly 200M Americans systematically rated Black patients as healthier than equally sick White patients because cost-of-care was used as a proxy for medical need. Larrazabal et al. [53] established that sex imbalance in chest X-ray training data produces classifiers that underperform on the underrepresented sex, isolating dataset composition rather than architecture as the causal lever. Seyyed-Kalantari et al. [54] (Nature Medicine 2021) sharpened attention to per-subgroup false-negative rates after finding consistent underdiagnosis of Black, Hispanic, female, and Medicaid patients across three large chest X-ray datasets. Banerjee et al. [55] (Lancet Digital Health) then showed AI models can recognize self-reported race even from heavily corrupted images, which closed the door on "color-blind" pipelines as a serious mitigation strategy.

The empirical generalization picture has hardened in the last two years. Yang et al. [56] (Nature Medicine 2024) reported chest X-ray models trained at one institution dropping up to 20 percentage points externally, and showed fairness corrections often fail to survive distribution shift. Garcia-Carretero et al. [57] pooled 89 studies and found a median AUC drop of about 0.03 on external validation, with specificity drops up to 24 points in the worst cases. Daneshjou et al. [58] standardized stratified-cohort evaluation in dermatology AI, providing a methodological template that the mammography community has only partially adopted. For mammography itself, the McKinney UK-to-US transfer [21] showed an asymmetric pattern (UK to US transferred better than the reverse), and the RSNA 2023 Challenge meta-analysis [25] put a 16-percentage-point sensitivity gap between US and Australian cohorts on the same model. A US retrospective study reported a 50% higher false-positive rate in Black women than White women using a commercial mammography AI [59], with race, age, and density each acting as independent predictors.

The biology adds a second axis. Asian women carry higher breast density than White women even after BMI and age adjustment, and the spatial pattern differs as well [60, 61]. The Chinese Mammography Database (CMMD) [62] contains 3,728 mammograms from 1,775 biopsy-confirmed Chinese patients, with roughly 60 to 70% of cases falling in BI-RADS C or D, compared with about 40% in CBIS-DDSM. The dose-response between density and cancer risk also runs weaker in Chinese women than in Western women, so a US-trained model cannot rely on US-fitted density priors when it crosses to a Chinese cohort.

Regulators have begun pushing in the same direction. The FDA 2024 draft guidance on AI-enabled device software functions [63] ties clearance to representative training data, predetermined change control, and post-market monitoring; race or ethnicity reporting is still missing from over 80% of 510(k) submissions. The EU AI Act 2024/1689 [64] (in force August 2024, with medical-device obligations applying from August 2027) classifies AI medical devices as high-risk and requires representative datasets, human oversight, transparency, and post-market subgroup monitoring. Ricci Lara et al. [65] (npj Digital Medicine 2024) reviewed roughly 150 fairness papers and concluded loss reweighting is the preferred clinical intervention because it preserves accuracy with less risk of degrading majority subgroups, while only about 20% of papers report per-subgroup metrics.

In summary, no prior work combines all three of (i) a head-to-head foundation-model benchmark on identical mammography splits, (ii) density-aware focal loss that conditions α and γ on BI-RADS bin rather than only on class frequency, and (iii) cross-population validation across CBIS-DDSM, CMMD, and RSNA with subgroup-stratified reporting. Each pair has partial precedent. The simultaneous combination has not been published. The present study addresses this gap.


---

## References

[1] T. Chen, S. Kornblith, M. Norouzi, G. Hinton, "A Simple Framework for Contrastive Learning of Visual Representations," *Proc. ICML*, 2020.

[2] K. He, H. Fan, Y. Wu, S. Xie, R. Girshick, "Momentum Contrast for Unsupervised Visual Representation Learning," *Proc. CVPR*, 2020.

[3] J.-B. Grill, F. Strub, F. Altché, et al., "Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning," *Proc. NeurIPS*, 2020.

[4] K. He, X. Chen, S. Xie, Y. Li, P. Dollár, R. Girshick, "Masked Autoencoders Are Scalable Vision Learners," *Proc. CVPR*, 2022.

[5] J. Zhou, C. Wei, H. Wang, et al., "iBOT: Image BERT Pre-Training with Online Tokenizer," *Proc. ICLR*, 2022.

[6] Y. Zhang, H. Jiang, Y. Miura, C. D. Manning, C. P. Langlotz, "Contrastive Learning of Medical Visual Representations from Paired Images and Text," *Proc. MLHC (PMLR 182)*, 2022.

[7] S.-C. Huang, L. Shen, M. P. Lungren, S. Yeung, "GLoRIA: A Multimodal Global-Local Representation Learning Framework for Label-Efficient Medical Image Recognition," *Proc. ICCV*, 2021.

[8] Z. Wang, Z. Wu, D. Agarwal, J. Sun, "MedCLIP: Contrastive Learning from Unpaired Medical Images and Text," *Proc. EMNLP*, 2022.

[9] E. Tiu, E. Talius, P. Patel, C. P. Langlotz, A. Y. Ng, P. Rajpurkar, "Expert-level Detection of Pathologies from Unannotated Chest X-ray Images via Self-supervised Learning," *Nature Biomedical Engineering*, vol. 6, pp. 1399-1406, 2022.

[10] S. Zhang, Y. Xu, N. Usuyama, et al., "BiomedCLIP: A Multimodal Biomedical Foundation Model Pretrained from Fifteen Million Scientific Image-Text Pairs," *NEJM AI*, 2024 (arXiv:2303.00915).

[11] Y. Zhou, M. A. Chia, S. K. Wagner, et al., "A Foundation Model for Generalizable Disease Detection from Retinal Images," *Nature*, vol. 622, pp. 156-163, 2023.

[12] J. Ma, Y. He, F. Li, L. Han, C. You, B. Wang, "Segment Anything in Medical Images," *Nature Communications*, vol. 15, art. 654, 2024.

[13] M. Oquab, T. Darcet, T. Moutakanni, et al., "DINOv2: Learning Robust Visual Features without Supervision," arXiv:2304.07193, 2023.

[14] M. Baharoon et al., "Towards General Purpose Vision Foundation Models for Medical Image Analysis: An Experimental Study of DINOv2 on Radiology Benchmarks," arXiv:2312.02366, 2024.

[15] F. Pérez-García et al., "RAD-DINO: Exploring Scalable Medical Image Encoders Beyond Text Supervision," arXiv:2401.10815, 2024.

[16] S. Ghosh, C. B. Poynton, S. Visweswaran, K. Batmanghelich, "Mammo-CLIP: A Vision Language Foundation Model to Enhance Data Efficiency and Robustness in Mammography," *Proc. MICCAI*, 2024 (arXiv:2405.12255).

[17] Chen et al., "MammoDINO: an Anatomically-Aware Vision Foundation Model for Mammography," GE HealthCare research, 2025.

[18] Anonymous (preprint authors), "VersaMammo: A Versatile Foundation Model for AI-enabled Mammogram Interpretation," arXiv:2509.20271, 2025.

[19] Anonymous (preprint authors), "Mammo-FM: Breast-specific Foundational Model for Integrated Mammographic Diagnosis, Prognosis, and Reporting," arXiv:2512.00198, 2025.

[20] FairMedFM Authors, "FairMedFM: Fairness Benchmarking for Medical Imaging Foundation Models," *NeurIPS Datasets and Benchmarks Track*, 2024.

[21] S. M. McKinney, M. Sieniek, V. Godbole, et al., "International evaluation of an AI system for breast cancer screening," *Nature*, vol. 577, pp. 89-94, 2020.

[22] B. Haibe-Kains, G. A. Adam, A. Hosny, et al., "Transparency and reproducibility in artificial intelligence," *Nature*, vol. 586, E14-E16, 2020.

[23] A. Yala, P. G. Mikhael, F. Strand, et al., "Multi-Institutional Validation of a Mammography-Based Breast Cancer Risk Model," *J. Clin. Oncol.*, vol. 40, no. 16, pp. 1732-1740, 2022.

[24] W. W. Hsu et al., "External Evaluation of a Mammography-based Deep Learning Model in an Ethnically Diverse Population," *Radiology: AI*, 2023; *Insights into Imaging*, 2024.

[25] Authors of the RSNA Mammography Challenge analysis, "Performance of Algorithms in the 2023 RSNA Screening Mammography Breast Cancer Detection AI Challenge," *Radiology*, 2025.

[26] Authors, "Multi-Stage Deep Learning Model for Mammography Mass Detection on CBIS-DDSM," *Scientific Reports*, 2025.

[27] Authors, "ConvNeXt vs. EfficientNet for Mammography Cancer Detection," arXiv:2505.18725, 2025.

[28] Authors, "CNN vs. ViT Comparative Study on Mammography," *Discover Artificial Intelligence*, 2025.

[29] Authors, "Mammo-Bench: A Unified Mammography Benchmark," medRxiv, 2025.

[30] Authors, "Comprehensive Detector Evaluation on Four Mammography Datasets," 2025.

[31] Authors, "YOLO-v8 for Microcalcification Detection in Mammography," *Diagnostics (MDPI)*, vol. 14, 2024.

[32] AI-STREAM Investigators, "Breast Cancers Detected and Missed by AI-CAD: A Prospective Cohort Study," *Radiology: AI*, 2025.

[33] Authors, "Invasive Breast Cancers Missed by AI Screening," *Radiology*, 2025.

[34] T.-Y. Lin, P. Goyal, R. Girshick, K. He, P. Dollár, "Focal Loss for Dense Object Detection," *Proc. ICCV*, 2017.

[35] Y. Cui, M. Jia, T.-Y. Lin, Y. Song, S. Belongie, "Class-Balanced Loss Based on Effective Number of Samples," *Proc. CVPR*, 2019.

[36] K. Cao, C. Wei, A. Gaidon, N. Aréchiga, T. Ma, "Learning Imbalanced Datasets with Label-Distribution-Aware Margin Loss," *Proc. NeurIPS*, 2019.

[37] A. K. Menon, S. Jayasumana, A. S. Rawat, H. Jain, A. Veit, S. Kumar, "Long-tail Learning via Logit Adjustment," *Proc. ICLR*, 2021.

[38] T. Ridnik, E. Ben-Baruch, N. Zamir, et al., "Asymmetric Loss for Multi-Label Classification," *Proc. ICCV*, 2021.

[39] B. Li, Y. Liu, X. Wang, "Gradient Harmonized Single-stage Detector," *Proc. AAAI*, 2019.

[40] N. Wu, K. J. Geras, Y. Shen, et al., "Breast Density Classification with Deep Convolutional Neural Networks," arXiv:1711.03674, 2018.

[41] C. D. Lehman, A. Yala, T. Schuster, et al., "Mammographic Breast Density Assessment Using Deep Learning: Clinical Implementation," *Radiology*, vol. 290, no. 1, pp. 52-58, 2019.

[42] T. P. Matthews et al., "A Multisite Study of a Breast Density Deep Learning Model for Full-Field Digital Mammography and Synthetic Mammography," *Radiology: AI*, vol. 3, no. 1, e200015, 2021.

[43] S. Squires et al., "Generalisable Deep Learning Method for Mammographic Density Prediction Across Imaging Techniques and Self-Reported Race," *Communications Medicine*, 2024.

[44] T. Kyono, F. J. Gilbert, M. van der Schaar, "MAMMO: Multi-View Multi-Task Learning for Improving Autonomous Mammographic Screening," *Proc. PMLR (Machine Learning for Healthcare)*, 2019.

[45] L. Walton et al., "Leveraging Multi-Task Learning to Cope with Poor and Missing Labels of Mammograms," *Frontiers in Radiology*, 2021.

[46] I. Castiglioni et al., "Assessing the Efficacy of Multi-Task Learning in Mammographic Density Classification: A Study on Class Imbalance and Model Performance," *Springer LNCS*, 2024.

[47] N. F. Boyd, H. Guo, L. J. Martin, et al., "Mammographic Density and the Risk and Detection of Breast Cancer," *New England Journal of Medicine*, vol. 356, pp. 227-236, 2007.

[48] R. M. Mann, N. Hooley, R. M. Barr, L. Moy, "Breast Cancer Screening in Women with Extremely Dense Breasts: Recommendations of the European Society of Breast Imaging," *European Radiology*, 2017 (also Wanders et al., 2017).

[49] K. Kerlikowske et al., "Identifying Women with Dense Breasts at High Risk for Interval Cancer," *Annals of Internal Medicine*, vol. 162, pp. 673-681, 2015.

[50] M. Larsen et al., "AI Performance by Mammographic Density in BreastScreen Norway: A Population-Based Study (n=99,489)," *Radiology*, 2024.

[51] K. Drukker et al., "Subgroup Evaluation to Understand Performance Gaps in Deep Learning-Based Classification of Regions of Interest on Mammography," *PLOS Digital Health*, 2025.

[52] Z. Obermeyer, B. Powers, C. Vogeli, S. Mullainathan, "Dissecting Racial Bias in an Algorithm Used to Manage the Health of Populations," *Science*, vol. 366, no. 6464, pp. 447-453, 2019.

[53] A. J. Larrazabal, N. Nieto, V. Peterson, D. H. Milone, E. Ferrante, "Gender Imbalance in Medical Imaging Datasets Produces Biased Classifiers for Computer-Aided Diagnosis," *PNAS*, vol. 117, no. 23, pp. 12592-12594, 2020.

[54] L. Seyyed-Kalantari, H. Zhang, M. B. A. McDermott, I. Y. Chen, M. Ghassemi, "Underdiagnosis Bias of Artificial Intelligence Algorithms Applied to Chest Radiographs in Under-Served Patient Populations," *Nature Medicine*, vol. 27, pp. 2176-2182, 2021.

[55] I. Banerjee et al., "AI Recognition of Patient Race in Medical Imaging: A Modelling Study," *Lancet Digital Health*, vol. 4, no. 6, pp. e406-e414, 2022.

[56] Y. Yang et al., "The Limits of Fair Medical Imaging AI in Real-World Generalization," *Nature Medicine*, 2024.

[57] H. Garcia-Carretero et al., "Assessing the Generalizability of Artificial Intelligence in Radiology: A Systematic Review," 2025.

[58] R. Daneshjou et al., "Disparities in Dermatology AI Performance on a Diverse, Curated Clinical Image Set," *Science Advances*, 2022.

[59] Authors, "Disparate False-Positive Rates in Commercial Mammography AI by Patient Race," *AJR / Diagnostic Imaging*, 2024.

[60] V. A. McCormack and I. dos Santos Silva, "Breast Density and Parenchymal Patterns as Markers of Breast Cancer Risk: A Meta-analysis," *Cancer Epidemiology, Biomarkers & Prevention*, vol. 15, pp. 1159-1169, 2006.

[61] Authors, "Breast Density Distribution in a Korean Cohort of 3.9 Million Women," *Radiology*, 2022.

[62] C. Cui et al., "Chinese Mammography Database (CMMD): An Online Mammography Database with Biopsy Confirmed Types," The Cancer Imaging Archive, 2022.

[63] U.S. Food and Drug Administration, "Draft Guidance: Marketing Submission Recommendations for a Predetermined Change Control Plan for AI-Enabled Device Software Functions," 2024.

[64] European Parliament and Council, "Regulation (EU) 2024/1689 (Artificial Intelligence Act)," *Official Journal of the European Union*, in force August 2024 (medical-device obligations from August 2027).

[65] M. A. Ricci Lara, R. Echeveste, E. Ferrante, "Addressing Fairness Issues in Deep Learning-Based Medical Image Analysis: A Systematic Review," *npj Digital Medicine*, 2024.
