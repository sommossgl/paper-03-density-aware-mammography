# library.bib README

**Author:** Claudy (Technical Writer, BU3)
**Generated:** 2026-04-27
**Source pool:** 87 papers across four literature reviews under `paper-03/literature_notes/`
**Final selection:** 62 entries

---

## Purpose

This bibliography is the unified citation source for paper-03 (Density-Aware Breast Cancer Detection under Population Shift, MDPI Diagnostics target). Every paper cited inline in `[n]` form across `introduction_v1.md`, `related_work_v1.md`, `methods_v1.md`, `discussion_v1.md`, or `conclusions_v1.md` must resolve to an entry here.

---

## File structure

The `.bib` file is organised into four thematic sections that mirror the four sub-reviews:

1. **Foundation Models for Medical Imaging** (17 entries) -- DINOv2, RAD-DINO, Mammo-CLIP, MammoDINO, VersaMammo, Mammo-FM, BiomedCLIP, MedCLIP, CheXzero, MedSAM, RETFound, MAE, SimCLR, ConVIRT, Radiology FM review, FairMedFM. Source: `01_foundation_models.md`.

2. **Mammography AI SOTA 2023-2026** (14 entries) -- DBT-DINO, MSDLM, Attention Density Ensemble, RSNA Challenge meta-analysis, RSNA open dataset, AI-STREAM, missed cancers audit, Deep BI-RADS, explainable BI-RADS, CNN vs ViT, ConvNeXt vs EfficientNet, YOLOv8 microcalcification, multi-view ViT microcalcification, Mammo-Bench, Drukker subgroup paper. Source: `02_mammography_sota.md`.

3. **Density-Aware Learning and Class Imbalance** (14 entries) -- Lin focal, Cui CB, Cao LDAM, Menon logit-adjustment, Ridnik asymmetric, Li GHM, Khan cost-sensitive, Wu density CNN, Lehman density clinical, Matthews multi-site density, Squires generalisable density, Kyono MAMMO, Walton MTL, Castiglioni MTL imbalance, Larsen Norway. Source: `03_density_aware_imbalance.md`.

4. **Cross-Population Generalization** (17 entries) -- Boyd NEJM density, Obermeyer racial bias, Larrazabal gender imbalance, Seyyed-Kalantari underdiagnosis, FDA 2024 guidance, EU AI Act 2024/1689, Zhang scanner shift, Yang fair-AI limits, Garcia-Carretero generalizability, Banerjee race recognition, Daneshjou dermatology, McKinney international, Yala JCO Mirai, Yala STM Mirai, Hsu Mexican Mirai, Cui CMMD, McCormack density meta-analysis, Ricci Lara fairness review. Source: `04_cross_population.md`.

---

## Priority tiers

Each entry carries a `tier:` token in its `note` field:

- **priority_1 (24 entries)** -- definite citations. Anchor references for the introduction, methodology, and discussion. Cannot be omitted without weakening the manuscript. Examples: Lin focal loss, Boyd NEJM, Mammo-CLIP, RAD-DINO, DINOv2, McKinney 2020, Yala 2022 Mirai, Larsen 2024 Norway, FDA 2024, EU AI Act.

- **priority_2 (24 entries)** -- likely citations. Strong supporting evidence for related work and discussion. Used when the paper-03 argument needs a secondary anchor. Examples: BiomedCLIP, RETFound, Drukker 2025, Wu density CNN, Banerjee race recognition.

- **priority_3 (14 entries)** -- supporting context. Cited if space and topical fit allow, otherwise dropped. Examples: SimCLR, MoCo lineage, GHM loss, Cost-sensitive Khan 2018, dermatology fairness work.

---

## How to filter

```bash
# All priority_1 entries
grep -B1 "tier: priority_1" library.bib

# All foundation-model entries
grep -B1 "topic: foundation_models" library.bib

# All entries from cross-population review
grep -B1 "source: lit_review_04" library.bib

# Count entries per tier
grep -c "tier: priority_1" library.bib
grep -c "tier: priority_2" library.bib
grep -c "tier: priority_3" library.bib

# Count entries per topic
grep -c "topic: foundation_models" library.bib
grep -c "topic: mammography_sota" library.bib
grep -c "topic: density_imbalance" library.bib
grep -c "topic: cross_population" library.bib
```

---

## Unverified entries

Eight entries are marked with a `% UNVERIFIED` comment block above the BibTeX record. These come from arXiv preprints or conference announcements where the lit review notes flagged the author list, full title, or specific metrics as not directly traceable to a verified PDF. Before submission, ตาดี (Peer Reviewer) must:

1. Pull each preprint PDF and confirm the full author list.
2. Cross-check DOI / arXiv ID resolution.
3. Replace the `{Authors}` placeholder if the preprint has now been peer-reviewed.

Currently flagged: MammoDINO, VersaMammo, Mammo-FM, DBT-DINO, MSDLM, Mammo-Bench, Deep BI-RADS, AI-STREAM, plus the explainable BI-RADS, CNN-vs-ViT, ConvNeXt-vs-EfficientNet, YOLOv8 microcalcification, and multi-view ViT preprints which retain `{Authors}` placeholders pending PDF verification.

---

## Citation key convention

Pattern: `firstauthor_year_keyword`

- `lin_2017_focal` -- single anchor word
- `boyd_2007_density_nejm` -- venue tag added when the paper is a clinical anchor citation
- `cui_2022_cmmd` -- dataset name as keyword for data-descriptor papers
- `seyyed_kalantari_2021_underdiagnosis` -- hyphenated last names use underscores

For papers without a verified first author, the convention uses a project or model token (e.g., `versamammo_2025`, `eu_ai_act_2024`, `fda_2024_aiml_guidance`).

---

## Maintenance rules

- Every new citation added to a `_v1.md` draft section must land in `library.bib` the same day.
- No em-dash characters in entry values (CEO mandate, AI-detection compliance).
- Use `{Title Case}` braces around acronyms and proper nouns to lock capitalisation in BibTeX styles that lowercase by default.
- En-dash (`--`) for page ranges and number ranges is permitted.
- When a `% UNVERIFIED` flag is cleared, remove the comment line and add the verified DOI plus full author list.

---

## Coverage check (paper-03)

At M4 (full draft), run:

```bash
# Extract all [n] citation indices from drafts
grep -oE '\[[0-9]+\]' drafts/*_v1.md | sort -u
```

Then map each `[n]` to its corresponding BibTeX key in this library and confirm one-to-one coverage. ตาดี runs this check before M5 (revised draft submission gate).
