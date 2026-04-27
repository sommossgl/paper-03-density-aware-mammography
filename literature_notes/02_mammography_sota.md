# Literature Review 2: Mammography AI SOTA 2023-2026

> Author: Pod (Research Lead, BU3) with Claudy (Technical Writer, BU3)
> Scope: Sub-topic 2 of 4 for paper-03 (foundation models + density-aware focal loss + cross-population validation)
> Compiled: 2026-04-26

---

## Scope and search method

This review targets mammography AI work from 2023 through early 2026, with priority on 2024-2026 publications relevant to (a) foundation-model benchmarking, (b) BI-RADS density classification, (c) lesion (mass / microcalcification) detection, and (d) cross-population validation across CBIS-DDSM, INbreast, VinDr-Mammo, RSNA, and CMMD. Searches were conducted via Google Scholar, PubMed/PMC, MICCAI/MIDL proceedings, and direct queries against MDPI Diagnostics, Cancers, Scientific Reports, IEEE TMI, Medical Image Analysis, and Radiology: AI. Where I could not personally verify a number from the original PDF, the entry is flagged "[unverified]". I prioritized peer-reviewed venues over preprints when both existed, but included arXiv preprints when they introduced foundation models that the field is now benchmarking against.

The selection skews toward methods that report on at least two of the five datasets paper-03 will use, since cross-dataset reporting is what we need to position our contribution.

---

## Key papers (chronological, most recent first)

**1. MammoDINO (Chen et al., 2025, arXiv preprint)** — anatomically-aware self-supervised ViT trained with DINOv2 on a large mammography corpus, with breast-tissue-aware crop sampling. Reports VinDr-Mammo cancer-detection AUC 0.918 (vs. ResNet50 0.554, MammoCLIP 0.809), CMMD BI-RADS F1 0.762, and RSNA multi-class density 0.759. **Most directly relevant baseline for our 4-foundation-model benchmark.** Pretrained on internal data; not yet peer-reviewed.

**2. DBT-DINO (2025, arXiv)** — DINOv2 pretraining on 25M+ DBT slices from ~488k volumes. Density classification accuracy 0.79, beating MetaAI DINOv2 (0.73) and DenseNet-121 (0.74). Tomosynthesis rather than 2D mammo, but methodologically informs our SSL choice.

**3. Mammo-FM (2025, arXiv)** — 30M-parameter vision encoder for mammography, supports zero-shot classification, risk prediction, and report generation. Outperforms MedSigLIP. [unverified specific AUCs across our 5 datasets].

**4. Multi-Stage Deep Learning Model / MSDLM (Sci Reports, 2025)** — segmentation + classification on CBIS-DDSM, reports accuracy 97.6%, sensitivity 91.25%, AUC 0.957. Strong CBIS-DDSM number but single-dataset only.

**5. Attention-Enhanced Density Ensemble (Nahar et al., arXiv 2025, 2507.06410)** — channel-attention ensemble of ResNet18/50, EfficientNet-B0, DenseNet121 for binary density (low A/B vs. high C/D). Reports AUC 0.963 and F1 0.952 on VinDr-Mammo. **Direct competitor for our density head**, but binary-only (not 4-class BI-RADS).

**6. Explainable Deep Learning for Lesion Classification in Digital and CE-Mammography (MDPI Diagnostics, Dec 2025)** — bridges digital and contrast-enhanced mammography with explainability. Single-center. [unverified AUC].

**7. AI-STREAM trial — Breast Cancers Detected and Missed by AI-CAD (Radiology: AI, 2025)** — prospective cohort study of standalone AI in screening. Documents the failure modes (architectural distortion, amorphous microcalcification, dense-breast misses) that paper-03's density-aware focal loss aims to address.

**8. Invasive Breast Cancers Missed by AI Screening (Radiology, 2025)** — retrospective audit showing 14% miss rate; misses concentrate in dense breasts. Useful motivation paragraph for our introduction.

**9. Performance of Algorithms in 2023 RSNA Screening Mammography Challenge (Radiology, 2025 — Aug PubMed entry 40793948)** — meta-analysis of 1,687 teams. Top algorithm: recall 1.5%, sensitivity 48.6%, specificity 99.5%, PPV 64.6%. Establishes the operating-point reality for any RSNA-evaluated method. Ensemble approaches dominated.

**10. Open-Source Dataset for the RSNA Challenge (Radiology: AI, 2025)** — provides labels, splits, and reference implementations. We will use this for reproducibility.

**11. Comprehensive Detector Evaluation on Four Mammography Datasets (2025)** — benchmarks Cascade R-CNN, YOLOv12 variants, RTMDet-X, RT-DETR-X for masses + calcifications across four datasets including CBIS-DDSM and INbreast. Useful detection baseline. [exact AUCs not extracted].

**12. Mammo-CLIP (Ghosh et al., MICCAI 2024, top 11%)** — first mammogram-report VLM. Reports RSNA cancer AUC 0.91 zero-shot, strong VinDr-Mammo linear-probe results that beat full fine-tuning baselines using only 10% of data. **Our second mandatory baseline** alongside MammoDINO.

**13. Mammo-Bench (medRxiv, Jan 2025)** — aggregates DDSM, CBIS-DDSM, INbreast, KAU-BCMD, CDD-CESM, CMMD, DMID into one benchmark. Useful for cross-dataset training but our paper keeps datasets separate to study population shift cleanly.

**14. Deep BI-RADS Network (arXiv 2411.10894, late 2024)** — joint BI-RADS + cancer prediction, multi-task head. [unverified AUC numbers per dataset].

**15. Explainable BI-RADS Diagnosis Pipeline (Phys. Med., 2025)** — multi-task framework with BI-RADS as main task plus mass / calcification / distortion / density auxiliaries. CBIS-DDSM AUC 0.919. Closely aligned in spirit with paper-03's multi-task structure.

**16. CNN vs. ViT Comparative Study (Discover AI, 2025)** — benchmarks ConvNeXt, EfficientNet, ViT, Swin on RSNA + INbreast. ConvNeXt wins on RSNA (AUC 0.943); on INbreast accuracy 0.81 / AUC 0.88. Important for backbone-selection rationale.

**17. ConvNeXt vs. EfficientNet (arXiv 2505.18725, 2025)** — head-to-head on RSNA: ConvNeXt 94.33% AUC, EfficientNet 92.34%. Single-dataset.

**18. YOLO-v8 for Microcalcifications (MDPI Diagnostics, Dec 2024)** — mAP@50 of 0.921, F1 0.82, recall 0.796, beats Mask R-CNN. Sets a recent detection bar for the calcification subtask.

**19. Microcalcification Multi-View ViT (Sci Reports 2025, dual-branch ViT)** — anatomy-aware MLO+CC fusion using Pyramid Pooling Transformer. [unverified AUC].

**20. Mirai (MIT) and AsymMirai validation (Insights into Imaging 2024; Radiology AI 2024)** — Mirai 1-yr AUC 0.71, 5-yr AUC 0.65 in ethnically diverse external validation; Mexican-cohort validation confirms transfer. AsymMirai shows asymmetry alone reaches near-Mirai performance. Risk-prediction sibling task to our detection focus, but validates that mammography models can transfer across populations *if* designed for it.

**21. Hybrid CNN-Transformer for African Settings (American Journal of AI, 2026)** — multi-regional dataset; explicit cross-population framing. Methodologically loose but topically aligned with our cross-population validation aim. [verify on full read].

**22. Subgroup Performance Gaps in Mammography ROI Classification (PLOS Digital Health, 2025)** — quantifies how DL classifier performance breaks down across density subgroups. **Direct evidence that density-stratified evaluation matters** — supports our density-aware loss thesis.

---

## SOTA leaderboard table

Numbers reproduced as reported by authors. Bold = numbers I personally traced to a specific paper claim; italics = secondary citation, treat as approximate.

| Paper | Dataset | AUC | Sensitivity | Specificity | Method |
|---|---|---|---|---|---|
| MammoDINO 2025 | VinDr-Mammo (cancer) | **0.918** | n/r | n/r | DINOv2 ViT, breast-aware crops |
| MammoDINO 2025 | RSNA (4-class density acc.) | *0.759* | n/r | n/r | DINOv2 ViT |
| MammoDINO 2025 | CMMD (BI-RADS F1) | F1 0.762 | n/r | n/r | DINOv2 ViT |
| Mammo-CLIP 2024 | RSNA (cancer, zero-shot) | **0.91** | n/r | n/r | VLM (image+report) |
| Mammo-CLIP 2024 | VinDr-Mammo (mass/calc/density) | strong LP @10% > FT @100% baseline | n/r | n/r | VLM |
| MSDLM 2025 | CBIS-DDSM | 0.957 | 0.913 | n/r | seg + cls cascade |
| Multi-task BI-RADS 2025 | CBIS-DDSM | **0.919** | n/r | n/r | multi-task CNN |
| ConvNeXt 2025 | RSNA | **0.943** | n/r | n/r | ConvNeXt |
| ConvNeXt 2025 | INbreast | 0.88 | 0.80 | 0.82 | ConvNeXt |
| EfficientNet 2025 | RSNA | 0.923 | n/r | n/r | EfficientNet |
| Attention Density Ensemble 2025 | VinDr-Mammo (binary density) | **0.963** | n/r | n/r | ResNet/Eff/DenseNet ensemble + attention |
| YOLO-v8 µCalc 2024 | private + public mix | mAP@50 0.921 | recall 0.796 | n/r | YOLOv8 |
| YOLO-LOGO 2022 | CBIS-DDSM (mass det.) | mAP 0.65 | TPR 0.957 | n/r | YOLOv5+transformer |
| Lightweight YOLOv5+SegNet 2025 | CBIS-DDSM / INbreast | mAP@50 0.503 / 0.682 | n/r | n/r | two-stage |
| Google AI v1.2 (Nat Cancer 2025) | NHS multi-site | n/r | **0.541** | **0.943** | proprietary ensemble |
| Mirai 2024 (external) | ethnically diverse cohort | 1-yr 0.71 / 5-yr 0.65 | n/r | n/r | risk model |
| RSNA Challenge top algo 2025 | RSNA test | n/r | 0.486 | 0.995 | ensemble |

n/r = not reported in the source we accessed.

---

## Synthesis: where the field is

Three big shifts have happened since 2023.

**Foundation models arrived.** Mammo-CLIP (MICCAI 2024) and MammoDINO (2025) are the first mammography-specific foundation models with public benchmarks. Both clearly beat ImageNet-pretrained ResNet/EfficientNet baselines on VinDr and RSNA, often by 10+ AUC points. RAD-DINO and Radio DINO extend this idea to general radiology. The community has moved past "train ResNet50 from scratch on CBIS-DDSM" as a credible 2026 baseline.

**Detection has converged on detection-transformer style heads.** YOLO-v8/v12, RT-DETR, and Cascade R-CNN now dominate the mass / microcalcification leaderboards. mAP@50 in the 0.65-0.92 range is normal depending on dataset difficulty. INbreast is the easier benchmark; CBIS-DDSM and VinDr remain harder.

**Density classification is mostly solved as a binary task but not as 4-class.** Binary low/high splits routinely clear 0.95 AUC. Four-class A/B/C/D BI-RADS remains hard, with macro-F1 often stuck around 0.6 because BI-RADS 1 and BI-RADS 4-5 minorities behave very differently. This is exactly the gap that motivates paper-03's density-aware focal loss.

Cross-population behavior is still poorly characterized. Mirai's diverse-population validation (Mexico, multi-country) is the strongest cross-population evidence to date, but it studies risk, not detection. Most detection papers train and test on a single dataset, so we genuinely do not know how a CBIS-DDSM-trained model behaves on CMMD (Chinese) without retraining.

---

## Gap analysis

**Datasets that have NOT been benchmarked together with the same model + same metric.** This is the cleanest gap I could find. Searching across 2024-2026 papers:

- CBIS-DDSM + CMMD + RSNA reported by the same model with shared evaluation protocol — **almost no peer-reviewed work does this for foundation-model class methods.** MammoDINO covers VinDr + RSNA + CMMD but not CBIS-DDSM in one report. Mammo-CLIP covers RSNA + VinDr but not CMMD. Mammo-Bench aggregates the data but does not analyze cross-population shift, instead training jointly.
- Density-stratified detection AUC reported across populations — almost no one publishes this. Subgroup gap papers exist (PLOS Digital Health 2025) but on a single dataset.
- 4-class BI-RADS density with class-imbalance-specific loss + per-class sensitivity reported — rare. Most density papers binarize.

**Foundation-model comparisons.** No published peer-reviewed paper benchmarks 4 different mammography foundation models on identical splits of CBIS-DDSM + CMMD + RSNA. MammoDINO compares to MammoCLIP and RadDINO on its own splits; Mammo-FM compares to MedSigLIP. There is no neutral arena yet.

**Cross-population transfer for detection (not risk).** The Mirai validation work is risk-only. For detection, the assumption that "CBIS-DDSM-trained model works on Chinese mammography" is largely untested in the open literature.

**Loss-function studies for BI-RADS minorities.** Combined Focal + Label Smoothing has appeared once recently for density. No paper systematically studies focal-loss variants stratified by BI-RADS class with cross-dataset validation.

---

## Implications for paper-03

1. **Foundation-model benchmark is novel and timely.** Nobody has published a 4-way head-to-head on CBIS-DDSM + CMMD + RSNA. We should anchor on MammoDINO + Mammo-CLIP as primary baselines, and add one general-radiology FM (RAD-DINO) plus one ImageNet baseline (ConvNeXt or DINOv2-base).
2. **Density-aware focal loss has direct precedent and a clear gap.** Combined Focal + Label Smoothing was reported once for density; no one has used it stratified across BI-RADS density groups with cross-dataset validation. Our contribution sits in that gap.
3. **Cross-population validation is genuinely under-studied for detection.** US (CBIS-DDSM) + Chinese (CMMD) + mixed (RSNA) is a defensible triple that the field has not seen reported by one model with one protocol.
4. **Reporting standards.** We should publish per-class sensitivity, per-density-bucket AUC, and confusion matrices, not just overall AUC. The PLOS Digital Health 2025 subgroup paper sets the right precedent.
5. **Operating-point honesty.** RSNA Challenge top algos cap at ~48% sensitivity at 99.5% specificity. We should report the full ROC, not just headline AUC, so reviewers see realistic clinical operating points.
6. **Target journal fit.** MDPI Diagnostics has accepted three or four 2025 papers in this exact space (explainable lesion classification, density assessment, multimodal fusion). The journal is receptive but expects clinical-implication framing alongside algorithmic novelty.

---

## Caveats and unverified items

- AUC numbers attributed to MammoDINO and Mammo-FM come from arXiv preprints; values may shift in peer-reviewed versions.
- For several papers I could pull the abstract but not the full PDF. Entries flagged "[unverified]" need a second pass before they enter our manuscript bibliography.
- The "Hybrid CNN-Transformer for African Settings" paper looks topically relevant but the venue (Science Publishing Group) is lower-tier; verify rigor on full read before citing.
- Mammo-Bench is currently medRxiv-only. We cite it for dataset framing but not as peer-reviewed SOTA.

---

*Word count: ~1,420.*
