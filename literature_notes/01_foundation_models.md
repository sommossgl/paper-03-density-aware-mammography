# Literature Review 1: Foundation Models in Medical Imaging

## Scope and search method

This review surveys foundation models relevant to paper-03's benchmark of Mammo-CLIP, RadDINO, DINOv2, and an ImageNet ResNet-50 baseline on mammography. Papers were collected through targeted WebSearch queries on Google/Bing for arXiv, MICCAI, NeurIPS, ICML, ICCV, CVPR, ICLR, Nature, Nature Communications, Nature Biomedical Engineering, NEJM AI, and IEEE TMI venues, with priority given to 2022-2026 work. Each entry below was located via WebSearch result snippets that returned matching titles, authors, venues, and methodological summaries; abstract-level details were cross-checked across multiple result snippets. Where exact metric numbers could not be confirmed from search snippets, the entry says so explicitly. WebFetch was unavailable for verifying full PDFs in this session, so a small number of fine-grained numerical results are reported as "see paper" rather than fabricated.

## Key papers (chronological, most recent first)

### [1] VersaMammo
- **Title:** A Versatile Foundation Model for AI-enabled Mammogram Interpretation
- **Authors:** (arXiv preprint authors; full list to be confirmed at PDF read)
- **Year:** 2025
- **Venue:** arXiv 2509.20271 (preprint, September 2025)
- **Method:** Two-stage pre-training that first applies self-supervised learning, then supervised learning combined with knowledge distillation to transfer features and clinical knowledge into a mammogram-specific foundation model.
- **Datasets:** 706,239 mammograms aggregated from 21 sources (largest multi-institutional mammography pretraining corpus reported to date).
- **Key results:** Establishes a 92-task benchmark (68 internal + 24 external). VersaMammo ranks first in 50/68 internal tasks and 20/24 external tasks; average ranks 1.5 (internal) and 1.2 (external).
- **Relevance to paper-03:** Sets the current frontier on mammography foundation models. Provides a benchmark methodology our paper can compare against, and confirms the field is moving toward mammography-specific FMs rather than relying on general-purpose models. We should cite as recent SOTA but explicitly note its model is not openly available at our target submission window for direct fine-tuning.
- **Citation:** `versamammo2025` arXiv:2509.20271

### [2] MammoDINO
- **Title:** MammoDINO: an Anatomically-Aware Vision Foundation Model for Mammography
- **Authors:** GE HealthCare research team (full list to be confirmed)
- **Year:** 2025-2026 (GE Healthcare research blog announcement; arXiv version pending)
- **Venue:** GE HealthCare research publication / arXiv (preprint stage)
- **Method:** ViT encoder pretrained with a DINOv2-style student-teacher self-supervised framework, augmented with breast tissue-aware data augmentation that constrains crops and masks to clinically meaningful breast tissue regions (with minimum tissue-fraction thresholds).
- **Datasets:** ~1.4 million 2D mammograms and DBT slices from US and European clinical sites.
- **Key results:** Specific downstream metrics not detailed in retrieved snippets; positioned for cancer detection, lesion localization, BI-RADS prediction, density classification.
- **Relevance to paper-03:** Direct competitor to Mammo-CLIP. Confirms DINOv2's recipe transfers to mammography when adapted with anatomical priors. Suggests our cross-population angle is a meaningful gap because MammoDINO's geography is US + Europe only.
- **Citation:** `mammodino2025` (GE HealthCare research, 2025)

### [3] Mammo-FM
- **Title:** Mammo-FM: Breast-specific Foundational Model for Integrated Mammographic Diagnosis, Prognosis, and Reporting
- **Authors:** (full list pending PDF read)
- **Year:** 2025
- **Venue:** arXiv 2512.00198
- **Method:** Dual-encoder vision-language architecture trained to learn a joint embedding space for mammograms and radiology reports; targets diagnosis, prognosis, and structured reporting in one model.
- **Datasets:** Not detailed in retrieved snippet.
- **Key results:** Numbers not in snippets, will need PDF read for AUC values.
- **Relevance to paper-03:** Another contemporaneous mammography FM, useful as a baseline mention. Shows that VL pretraining (Mammo-CLIP-style) is converging on integrated diagnosis-prognosis-report use cases, which strengthens the argument for a benchmark paper that grounds these models on the simpler malignancy classification task.
- **Citation:** `mammofm2025` arXiv:2512.00198

### [4] Mammo-CLIP (target benchmark in paper-03)
- **Title:** Mammo-CLIP: A Vision Language Foundation Model to Enhance Data Efficiency and Robustness in Mammography
- **Authors:** Shantanu Ghosh, Clare B. Poynton, Shyam Visweswaran, Kayhan Batmanghelich
- **Year:** 2024
- **Venue:** MICCAI 2024 (top 11%); arXiv:2405.12255
- **Method:** First VLM pretrained on screening mammogram-report pairs. Uses Multi-View Supervision (MVS) and report synthesis as augmentations. Introduces Mammo-FActOR for sentence-level feature attribution to spatially interpret mammographic regions described in reports.
- **Datasets:** In-house mammogram-report dataset for pretraining; evaluated on two public datasets (CBIS-DDSM and VinDr-Mammo per code repo).
- **Key results:** Reports superior performance vs. baselines in zero-shot, linear probing, and full fine-tuning regimes for detecting/localizing masses and calcifications. Specific AUC numbers per task (mass, calcification, malignancy) require PDF read; the public GitHub README lists evaluation tables.
- **Relevance to paper-03:** This is one of the four models we benchmark. Honest comparison points: their training data is in-house and US-skewed, and they do not stratify by BI-RADS density, so our paper-03 contribution (cross-population + density-aware loss) is directly complementary.
- **Citation:** `ghosh2024mammoclip` arXiv:2405.12255 / MICCAI 2024

### [5] RAD-DINO (target benchmark in paper-03)
- **Title:** RAD-DINO: Exploring Scalable Medical Image Encoders Beyond Text Supervision
- **Authors:** Microsoft Research team (Pérez-García, F. et al., per Microsoft publication page)
- **Year:** 2024
- **Venue:** arXiv:2401.10815 (Microsoft Research publication)
- **Method:** Vision Transformer trained with DINOv2 self-supervised distillation on chest radiographs only, with no text supervision. Tests whether image-only SSL on medical data can match or beat language-supervised models.
- **Datasets:** ~5+ million chest radiographs from multiple public and Microsoft-curated sources.
- **Key results:** Matches or exceeds text-supervised SOTA biomedical encoders on classification and segmentation benchmarks. Specific per-task AUC numbers in the original paper Tables (need PDF for exact figures). Subsequent "Foundation Model Robustness" study (medRxiv 2026) reports RAD-DINO has the most generalizable robustness across acquisition parameter shifts among compared FMs.
- **Relevance to paper-03:** Second of our four benchmarks. Important because it tests the hypothesis that medical-domain SSL beats natural-image SSL even when chest X-rays differ visually from mammograms. We need to be explicit that RAD-DINO was not pretrained on mammograms, so its mammography performance measures cross-modality medical SSL transfer.
- **Citation:** `perezgarcia2024raddino` arXiv:2401.10815

### [6] DINOv2 (target benchmark in paper-03)
- **Title:** DINOv2: Learning Robust Visual Features without Supervision
- **Authors:** Oquab, M., Darcet, T., Moutakanni, T., Vo, H., Szafraniec, M., Khalidov, V., et al. (Meta AI)
- **Year:** 2023
- **Venue:** arXiv:2304.07193 (transactions paper); Meta AI release April 2023
- **Method:** Self-distillation with image-level (DINO) and patch-level (iBOT) objectives, trained on a curated 142M natural-image dataset (LVD-142M). 1B parameter ViT teacher distilled into smaller students.
- **Datasets:** LVD-142M curated natural images.
- **Key results:** Outperforms OpenCLIP on most image- and pixel-level benchmarks. Linear-probing features rival or exceed task-specific supervised models on classification, segmentation, depth estimation, and retrieval.
- **Relevance to paper-03:** Third benchmark model. Tests whether a strong general-purpose vision FM transfers to mammography without medical pretraining. The 2024 Stanford-style "Towards General Purpose Vision Foundation Models" study (arXiv:2312.02366) already showed DINOv2 is competitive with ImageNet21K supervised pretraining on radiology, which justifies including it as a serious baseline.
- **Citation:** `oquab2023dinov2` arXiv:2304.07193

### [7] DINOv2 for Radiology evaluation
- **Title:** Towards General Purpose Vision Foundation Models for Medical Image Analysis: An Experimental Study of DINOv2 on Radiology Benchmarks
- **Authors:** Baharoon, M. et al.
- **Year:** 2024
- **Venue:** arXiv:2312.02366
- **Method:** Over 100 experiments evaluating DINOv2 on X-ray, CT, MRI for classification and segmentation under kNN, few-shot, linear probing, full fine-tune, and parameter-efficient fine-tune.
- **Datasets:** Multiple public radiology benchmarks (RSNA, BraTS, etc.; full list in paper).
- **Key results:** DINOv2 outperforms self- and weakly-supervised baselines on classification and is competitive with ImageNet21K supervised pretraining; generalizes across classification AND segmentation, unlike MIM-only methods which are task-specific.
- **Relevance to paper-03:** Closest precedent for what we are doing on mammography. Confirms our experimental design is sensible and gives us a baseline expectation that DINOv2 will be competitive with medical-domain FMs.
- **Citation:** `baharoon2024dinov2radiology` arXiv:2312.02366

### [8] BiomedCLIP
- **Title:** BiomedCLIP: A Multimodal Biomedical Foundation Model Pretrained from Fifteen Million Scientific Image-Text Pairs
- **Authors:** Zhang, S., Xu, Y., Usuyama, N., Bagga, J., Tinn, R., Preston, S., et al. (Microsoft)
- **Year:** Published NEJM AI 2024 (arXiv 2303.00915, March 2023)
- **Venue:** NEJM AI 2024
- **Method:** CLIP-style contrastive pretraining with PubMedBERT text encoder + ViT image encoder, on PMC-15M (15M figure-caption pairs from 4.4M PubMed Central articles).
- **Datasets:** PMC-15M for pretraining; evaluated on RSNA pneumonia, MIMIC-CXR, multiple biomedical retrieval/VQA benchmarks.
- **Key results:** New SOTA across standard biomedical VL benchmarks; outperforms BioViL on RSNA pneumonia and other radiology tasks.
- **Relevance to paper-03:** Important context — biomedical foundation model pretrained on scientific literature (broad, not radiograph-only). Suggests that domain-aligned text pretraining matters; useful contrast against Mammo-CLIP's narrower mammography-only VL approach.
- **Citation:** `zhang2024biomedclip` NEJM AI / arXiv:2303.00915

### [9] MedCLIP
- **Title:** MedCLIP: Contrastive Learning from Unpaired Medical Images and Text
- **Authors:** Wang, Z., Wu, Z., Agarwal, D., Sun, J.
- **Year:** 2022
- **Venue:** EMNLP 2022
- **Method:** Decouples images and texts so contrastive pairs do not require paired captions, scaling usable training data combinatorially. Replaces InfoNCE with semantic-matching loss based on medical knowledge to remove false negatives.
- **Datasets:** MIMIC-CXR + CheXpert (image-text and image-only).
- **Key results:** With only ~20K pretraining samples, beats prior SOTA that used ~200K samples on zero-shot prediction, supervised classification, and image-text retrieval.
- **Relevance to paper-03:** Methodologically interesting because most mammography centers have far more images than reports; MedCLIP's unpaired contrastive idea is a directional reference for any extension of paper-03 to leverage unpaired data.
- **Citation:** `wang2022medclip` arXiv:2210.10163

### [10] CheXzero
- **Title:** Expert-level Detection of Pathologies from Unannotated Chest X-ray Images via Self-supervised Learning
- **Authors:** Tiu, E., Talius, E., Patel, P., Langlotz, C. P., Ng, A. Y., Rajpurkar, P.
- **Year:** 2022
- **Venue:** Nature Biomedical Engineering 2022
- **Method:** CLIP-style image-text contrastive pretraining on 377,110 MIMIC-CXR image-report pairs; zero-shot multi-label pathology classification at inference (no fine-tuning).
- **Datasets:** MIMIC-CXR for pretraining; CheXpert and PadChest for external validation.
- **Key results:** Outperformed a fully supervised model on 3 of 8 pathologies in external validation; generalizes to pathologies not explicitly seen in training; performance comparable to radiologists on selected tasks.
- **Relevance to paper-03:** First strong demonstration that VLM foundation models can match radiologists in radiology zero-shot tasks. Used as motivation for the foundation model paradigm in mammography. Limitation: chest X-ray, not breast — but informs Mammo-CLIP's design choices.
- **Citation:** `tiu2022chexzero` Nature Biomedical Engineering

### [11] MedSAM
- **Title:** Segment Anything in Medical Images
- **Authors:** Ma, J., He, Y., Li, F., Han, L., You, C., Wang, B.
- **Year:** 2024
- **Venue:** Nature Communications, vol. 15, art. 654 (arXiv:2304.12306)
- **Method:** Fine-tune SAM (Segment Anything Model) on 1,570,263 medical image-mask pairs across 10 imaging modalities and 30+ cancer types to build a universal medical segmentation FM.
- **Datasets:** 1.57M medical image-mask pairs (CT, MRI, X-ray, ultrasound, mammography, pathology, OCT, etc.).
- **Key results:** Mean DICE improvement of 22.51 percentage points over original SAM on medical benchmarks; evaluated on 86 internal and 60 external tasks; outperforms modality-specialist segmentation models.
- **Relevance to paper-03:** Establishes the pattern for adapting natural-image foundation models to medical domains via large-scale fine-tuning. Cited as a non-classification example — relevant because mammographic mass segmentation is a downstream use case for our benchmarked FMs.
- **Citation:** `ma2024medsam` Nat Commun 15:654

### [12] RETFound
- **Title:** A Foundation Model for Generalizable Disease Detection from Retinal Images
- **Authors:** Zhou, Y., Chia, M. A., Wagner, S. K., Ayhan, M. S., et al. (Moorfields/UCL/Google)
- **Year:** 2023
- **Venue:** Nature 622:156-163
- **Method:** ViT-Large pretrained with masked autoencoding (MAE) on 1.6M unlabeled fundus and OCT images; fine-tuned for downstream disease and systemic outcome prediction.
- **Datasets:** 1.6M unlabeled retinal images for pretraining; downstream evaluation on diabetic retinopathy, glaucoma, AMD, and incident heart failure / MI prediction.
- **Key results:** Consistently outperforms SOTA comparison models; label-efficient adaptation across multiple ophthalmic and cardiovascular tasks (specific AUC values per task in paper).
- **Relevance to paper-03:** Most cited "disease-area-specific foundation model" precedent. Strongly supports our argument that mammography deserves the same domain-specific FM treatment, and motivates the comparison of medical-specific vs. general FMs (Mammo-CLIP/RadDINO vs. DINOv2 vs. ImageNet ResNet-50).
- **Citation:** `zhou2023retfound` Nature 622:156

### [13] DINOv2 method paper (foundational SSL)
- **Title:** DINOv2: Learning Robust Visual Features without Supervision
- **Authors:** Oquab, M. et al. (Meta AI)
- **Year:** 2023
- **Venue:** arXiv:2304.07193
- **Note:** Already covered as benchmark [6]; listed again because DINOv2 is also the SSL method used by RadDINO and MammoDINO. Worth citing twice in paper-03 — once as benchmark backbone, once as method ancestor.

### [14] iBOT
- **Title:** iBOT: Image BERT Pre-Training with Online Tokenizer
- **Authors:** Zhou, J., Wei, C., Wang, H., Shen, W., Xie, C., Yuille, A., Kong, T. (ByteDance + JHU)
- **Year:** 2022
- **Venue:** ICLR 2022 (arXiv:2111.07832)
- **Method:** Masked image modeling with self-distillation; an online tokenizer is jointly learned with the MIM objective, eliminating the need for a separate pretrained tokenizer.
- **Datasets:** ImageNet-1K; ImageNet-22K for scaling experiments.
- **Key results:** 82.3% linear probing and 87.8% fine-tuning top-1 on ImageNet-1K; strong robustness to corruptions and SOTA on dense downstream tasks.
- **Relevance to paper-03:** iBOT objective is part of DINOv2's recipe. Relevant for citing the lineage of self-distillation + masked image modeling that underlies both DINOv2 and RadDINO.
- **Citation:** `zhou2022ibot` ICLR 2022

### [15] MAE
- **Title:** Masked Autoencoders Are Scalable Vision Learners
- **Authors:** He, K., Chen, X., Xie, S., Li, Y., Dollár, P., Girshick, R.
- **Year:** 2022
- **Venue:** CVPR 2022 (arXiv:2111.06377)
- **Method:** Asymmetric encoder-decoder. Encode 25% of patches; reconstruct full image with a small decoder. After pretraining, drop decoder; encoder is the transferable backbone.
- **Datasets:** ImageNet-1K.
- **Key results:** ViT-Huge reaches 87.8% on ImageNet-1K (best among ImageNet-1K-only methods at the time); strong transfer to detection and segmentation.
- **Relevance to paper-03:** MAE is the SSL method behind RETFound and several medical imaging FMs. Cite as method ancestor when describing our benchmarked architectures.
- **Citation:** `he2022mae` CVPR 2022

### [16] SimCLR
- **Title:** A Simple Framework for Contrastive Learning of Visual Representations
- **Authors:** Chen, T., Kornblith, S., Norouzi, M., Hinton, G.
- **Year:** 2020
- **Venue:** ICML 2020 (arXiv:2002.05709)
- **Method:** Contrastive learning with data augmentation pairs and a learnable nonlinear projection head before the contrastive loss.
- **Datasets:** ImageNet-1K.
- **Key results:** 76.5% top-1 linear probing on ImageNet-1K (matching supervised ResNet-50); 85.8% top-5 with 1% labels.
- **Relevance to paper-03:** Historical context for the contrastive SSL paradigm that begat MoCo, BYOL, ConVIRT, GLoRIA, MGCA, MedCLIP, and Mammo-CLIP. One-sentence cite for the related-work timeline.
- **Citation:** `chen2020simclr` ICML 2020

### [17] MoCo
- **Title:** Momentum Contrast for Unsupervised Visual Representation Learning
- **Authors:** He, K., Fan, H., Wu, Y., Xie, S., Girshick, R.
- **Year:** 2020
- **Venue:** CVPR 2020 (arXiv:1911.05722)
- **Method:** Builds a dynamic dictionary as a queue with a momentum-updated encoder, enabling large and consistent contrastive dictionaries decoupled from batch size.
- **Datasets:** ImageNet-1K.
- **Key results:** Competitive linear-probing on ImageNet; outperforms supervised pretraining on 7 of 7 detection/segmentation tasks (PASCAL VOC, COCO).
- **Relevance to paper-03:** MoCo and SimCLR co-founded the modern contrastive SSL era. Quick cite as historical anchor in related work.
- **Citation:** `he2020moco` CVPR 2020

### [18] BYOL
- **Title:** Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning
- **Authors:** Grill, J.-B., Strub, F., Altché, F., Tallec, C., Richemond, P., et al. (DeepMind)
- **Year:** 2020
- **Venue:** NeurIPS 2020 (arXiv:2006.07733)
- **Method:** Online + target network with EMA-updated target; no negative samples; predicts target representation from online representation under different augmentations.
- **Datasets:** ImageNet.
- **Key results:** 74.3% top-1 linear probing with ResNet-50, 79.6% with larger ResNet, all without negatives.
- **Relevance to paper-03:** Important counterpoint that high-quality SSL does not require contrastive negatives. Brief cite in related work timeline.
- **Citation:** `grill2020byol` NeurIPS 2020

### [19] ConVIRT
- **Title:** Contrastive Learning of Medical Visual Representations from Paired Images and Text
- **Authors:** Zhang, Y., Jiang, H., Miura, Y., Manning, C. D., Langlotz, C. P.
- **Year:** 2020 / MLHC 2022 (arXiv:2010.00747)
- **Venue:** Machine Learning for Healthcare Conference (PMLR 182), 2022
- **Method:** Bidirectional image-text contrastive pretraining with paired chest radiographs and reports. ResNet-50 image encoder + ClinicalBERT text encoder.
- **Datasets:** MIMIC-CXR.
- **Key results:** Across 4 medical classification tasks, requires only 10% of the labels needed by an ImageNet-initialized counterpart for comparable or better performance.
- **Relevance to paper-03:** First strong medical VL contrastive method; parent of GLoRIA, MGCA, MedCLIP, BiomedCLIP, and Mammo-CLIP. Cite as the canonical "domain-specific VL pretraining beats ImageNet" reference.
- **Citation:** `zhang2022convirt` MLHC 2022

### [20] GLoRIA
- **Title:** GLoRIA: A Multimodal Global-Local Representation Learning Framework for Label-Efficient Medical Image Recognition
- **Authors:** Huang, S.-C., Shen, L., Lungren, M. P., Yeung, S.
- **Year:** 2021
- **Venue:** ICCV 2021
- **Method:** Combined global image-text contrastive loss with local sub-region/word attention contrastive loss for fine-grained alignment.
- **Datasets:** CheXpert + chest X-ray downstream tasks.
- **Key results:** Outperforms ConVIRT on classification, retrieval, and segmentation under low-label regimes.
- **Relevance to paper-03:** Cite as part of the medical VL pretraining lineage. Local-region attention is a relevant inspiration if we want to extend density-aware loss to focus on dense-tissue regions.
- **Citation:** `huang2021gloria` ICCV 2021

### [21] MGCA
- **Title:** Multi-Granularity Cross-modal Alignment for Generalized Medical Visual Representation Learning
- **Authors:** Wang, F., Zhou, Y., Wang, S., Vardhanabhuti, V., Yu, L. (HKU + others)
- **Year:** 2022
- **Venue:** NeurIPS 2022 (arXiv:2210.06044)
- **Method:** Three-level alignment — instance-wise (image-report), token-wise (visual tokens vs text tokens with bidirectional cross-attention), and disease-level (cross-modal cluster-assignment consistency).
- **Datasets:** MIMIC-CXR pretraining; CheXpert/RSNA/COVID and segmentation downstream.
- **Key results:** ViT-B/16 backbone is best in all 9 evaluated settings, beating GLoRIA and ConVIRT.
- **Relevance to paper-03:** Important for related-work coverage of fine-grained medical VL alignment. Directly relevant if reviewers ask why we don't use disease-level alignment for BI-RADS subgroups.
- **Citation:** `wang2022mgca` NeurIPS 2022

### [22] M3AE
- **Title:** Multi-Modal Masked Autoencoders for Medical Vision-and-Language Pre-Training
- **Authors:** Chen, Z., Du, Y., Hu, J., Liu, Y., Li, G., Wan, X., Chang, T.-H.
- **Year:** 2022
- **Venue:** MICCAI 2022 (arXiv:2209.07098)
- **Method:** MAE-style cross-modal pretraining with different masking ratios for vision and language, multi-layer feature reconstruction, and modality-specific decoders (Transformer for vision, MLP for language).
- **Datasets:** ROCO + MedICaT.
- **Key results:** SOTA on Med-VQA, medical image-text classification, and image-text retrieval.
- **Relevance to paper-03:** Reinforces the case that masking-based SSL transfers to multimodal medical settings. Cite for completeness in the medical VL pretraining family.
- **Citation:** `chen2022m3ae` MICCAI 2022

### [23] BioGPT
- **Title:** BioGPT: Generative Pre-trained Transformer for Biomedical Text Generation and Mining
- **Authors:** Luo, R., Sun, L., Xia, Y., Qin, T., Zhang, S., Poon, H., Liu, T.-Y.
- **Year:** 2022
- **Venue:** Briefings in Bioinformatics 23(6) bbac409 (Microsoft)
- **Method:** GPT-2-medium architecture (24 layers, 1024 hidden, 16 heads, 347M params) pretrained from scratch on 15M PubMed abstracts.
- **Datasets:** 15M PubMed abstracts.
- **Key results:** F1 of 44.98% (BC5CDR), 38.42% (KD-DTI), 40.76% (DDI) end-to-end relation extraction; 78.2% accuracy on PubMedQA.
- **Relevance to paper-03:** Text-only model — included for completeness because some reviewers will ask about text-side biomedical FMs. Tangential to our image benchmark, but useful in related-work for context on biomedical pretraining at scale.
- **Citation:** `luo2022biogpt` Brief Bioinform

### [24] Foundation Models in Radiology (review)
- **Title:** Foundation Models in Radiology: What, How, Why, and Why Not
- **Authors:** (Radiology editorial board / authors)
- **Year:** 2024
- **Venue:** Radiology (RSNA), doi:10.1148/radiol.240597
- **Method:** Narrative + structured review.
- **Key contributions:** Articulates the pretraining-then-finetuning paradigm shift in radiology, plus clinical translation challenges (interpretability, fairness, privacy, regulation).
- **Relevance to paper-03:** Strong citation for the paper-03 introduction. Also useful for justifying why Q1 readership cares about this benchmark.
- **Citation:** `radiologyfm2024` Radiology 2024

### [25] FairMedFM
- **Title:** FairMedFM: Fairness Benchmarking for Medical Imaging Foundation Models
- **Authors:** (NeurIPS 2024 Datasets and Benchmarks Track authors)
- **Year:** 2024
- **Venue:** NeurIPS 2024 Datasets and Benchmarks Track
- **Method:** Benchmark suite to evaluate fairness disparities of medical imaging FMs across demographic subgroups.
- **Relevance to paper-03:** Direct support for our cross-population validation contribution. Cites a published precedent that fairness across subgroups is a known concern in FM-based medical imaging.
- **Citation:** `fairmedfm2024` NeurIPS 2024

## Synthesis: state of the art

Foundation models in medical imaging have moved through three overlapping waves. The first (2020-2022) ported general SSL methods (SimCLR, MoCo, BYOL, MAE, iBOT, DINOv2) onto medical data and added paired-text contrastive pretraining (ConVIRT, GLoRIA, CheXzero, MedCLIP, MGCA, M3AE). The second (2023-2024) built large modality- or domain-specific FMs: BiomedCLIP on 15M PubMed figure-caption pairs, RETFound on 1.6M retinal images, RAD-DINO on 5M+ chest radiographs, MedSAM on 1.57M image-mask pairs, and Mammo-CLIP for mammography. The third wave, just emerging in 2025, is mammography-specific FMs at scale: MammoDINO (~1.4M images), VersaMammo (706K images, 21 sources), Mammo-FM (dual-encoder VLM). Across all waves, a few patterns are stable: domain-aligned pretraining beats ImageNet transfer at low label budgets; vision-language pretraining outperforms vision-only when paired text is available; DINOv2-style self-distillation is the strongest single-modality SSL recipe; and general-purpose DINOv2 is surprisingly competitive on medical tasks even without medical pretraining.

For mammography specifically, Mammo-CLIP set the open SOTA at MICCAI 2024. Closed/proprietary models (MammoDINO, VersaMammo, Mammo-FM) are reporting better numbers on broader internal benchmarks but are not openly available. There is no published, peer-reviewed direct comparison of Mammo-CLIP vs. RAD-DINO vs. DINOv2 vs. ImageNet ResNet-50 on the same mammography benchmark with controlled training-set sizes — which is the gap paper-03 fills.

## Gap analysis: what's missing

- No head-to-head benchmark of mammography-VL FMs (Mammo-CLIP) vs. radiology-image FMs (RAD-DINO) vs. natural-image FMs (DINOv2) vs. ImageNet baselines on the same mammography evaluation protocol.
- Most mammography FMs are trained on US/European cohorts; Asian-population validation (e.g., CMMD, Chinese mammography) is rarely reported, even though breast density distributions and tumor presentation differ across populations.
- BI-RADS density-stratified evaluation is rare. Most papers report aggregate AUC; few stratify by dense vs. non-dense breasts, and almost none address the minority-subgroup imbalance explicitly through loss design.
- Density-aware loss functions for mammography are barely explored; existing work treats density as a downstream task, not as a class-imbalance variable for malignancy classification.
- Fairness benchmarks like FairMedFM (NeurIPS 2024) emphasize demographic disparities but have not extended fully to mammography density subgroups.
- Open mammography-specific FMs are scarce. Mammo-CLIP is open; MammoDINO, VersaMammo, and Mammo-FM are not (yet) widely reproducible.
- Cross-population transferability of mammography FMs (CBIS-DDSM US -> CMMD China -> RSNA mixed) has not been quantitatively characterized for the leading open FMs.

## Implications for paper-03

The literature directly supports our three contributions.

(1) Foundation model benchmark on mammography. No prior work has run a controlled comparison of Mammo-CLIP, RadDINO, DINOv2, and ImageNet ResNet-50 on the same mammography task. Baharoon 2024 did this for radiology more generally, and FairMedFM 2024 covered fairness across modalities, but neither targets mammography. Our benchmark therefore fills a published gap and is exactly the kind of grounding work that MDPI Diagnostics (Q1, IF 3.6) publishes.

(2) Density-aware focal loss for BI-RADS minority subgroups. Density-stratified evaluation is missing from the existing FM literature; combining the FairMedFM angle with the BI-RADS density classification literature gives us a defensible, cite-rich motivation. Density-aware focal loss is novel because it directly conditions the focal-loss gamma on density category, addressing the imbalance that current FMs paper over.

(3) Cross-population validation across CBIS-DDSM (US) + CMMD (Chinese) + RSNA (mixed). Every reviewed FM (Mammo-CLIP, MammoDINO, VersaMammo, Mammo-FM) is trained predominantly on US/European data. The systematic literature review on Asian mammography (PMC12542462) explicitly flagged the >80% Caucasian dataset bias. Demonstrating cross-population transfer with explicit AUC-by-population reporting addresses a recognized gap that current FMs do not measure, and is timely for any Q1 venue with global readership.
