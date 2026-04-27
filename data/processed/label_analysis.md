# Label Analysis — Paper-03 Datasets

> Generated 2026-04-27 from CSVs/XLSX (DICOM not yet downloaded; analysis based on metadata only).

---

## CMMD (Chinese Mammography Database)

**File:** `data/raw/cmmd/CMMD_clinicaldata_revision.xlsx`

| Field | Value |
|---|---|
| Records | 1,872 |
| Unique patients (estimate) | ~1,775 |
| Columns | ID1, LeftRight, Age, number, abnormality, classification, subtype |

### Pathology distribution
| Class | Count | % |
|---|---|---|
| Malignant | 1,316 | 70.3% |
| Benign | 556 | 29.7% |

> **Important:** CMMD is a **biopsy-confirmed cancer-enriched cohort**, not a screening dataset. Heavy malignant skew (~70%) reflects this. Different from CBIS-DDSM (~50% balanced).

### Cancer subtype (biopsy-confirmed) — Bonus Analysis Opportunity
| Subtype | Count |
|---|---|
| Luminal B | 376 |
| Luminal A | 152 |
| HER2-enriched | 135 |
| Triple negative | 86 |

> Note: subtype-aware analysis could be a bonus contribution beyond planned 3.

### Demographics
| Stat | Value |
|---|---|
| Age — mean | 47.4 years |
| Age — median | 46 |
| Age — range | 17-87 |
| Age — IQR | 40-54 |
| Left breast | 988 |
| Right breast | 884 |

> Chinese cohort skews younger than typical US screening (~55-65). Affects density distribution (younger → denser).

---

## CBIS-DDSM (US, biopsy-confirmed)

**Files:** 4 CSVs (mass × {train, test} + calc × {train, test})

| Subset | Cases | Unique patients | Notes |
|---|---|---|---|
| mass_train | 1,318 | — | |
| mass_test | 378 | — | |
| calc_train | 1,546 | — | |
| calc_test | 326 | — | |
| **Total combined** | **3,568** | **1,566** | (multiple lesions per patient) |

### Pathology overall
| Class | Count | % |
|---|---|---|
| MALIGNANT | 1,457 | 40.8% |
| BENIGN | 1,429 | 40.1% |
| BENIGN_WITHOUT_CALLBACK | 682 | 19.1% |

> Effectively ~60/40 benign/malignant when collapsing the 2 benign categories.

### BI-RADS density × pathology (mass cases only — 1,696 cases)
| Density | BENIGN | BWC | MALIGNANT | All |
|---|---|---|---|---|
| 1 | 127 | 51 | 159 | 337 (19.9%) |
| 2 | 339 | 60 | 358 | 757 (44.6%) |
| 3 | 220 | 24 | 205 | 449 (26.5%) |
| 4 | 85 | 6 | 62 | 153 (9.0%) ⚠️ |

> ⚠️ **BI-RADS 4 (extremely dense) = only 9% of mass cases** — confirms class imbalance problem that motivates density-aware focal loss. Reviewer concern: 153 cases in mass D4 may be small for confident subgroup claims. **Mitigation:** combine with calc D4 (331 train + 70 test = 401 calc D4) → total D4 ≈ 554 cases when mass+calc combined. Acceptable stat power.

### BI-RADS density distribution per subset
| Subset | D1 | D2 | D3 | D4 |
|---|---|---|---|---|
| mass_train | 287 | 585 | 337 | 109 |
| mass_test | 50 | 172 | 112 | 44 |
| calc_train | 175 | 501 | 539 | 331 |
| calc_test | 24 | 115 | 115 | 70 |

---

## Comparison: CMMD vs CBIS-DDSM

| Aspect | CMMD | CBIS-DDSM |
|---|---|---|
| Population | Chinese | US |
| Cohort design | Cancer-enriched (70% malignant) | Mixed screening + diagnostic (~40% malignant) |
| Sample size | 1,775 patients | 1,566 patients |
| BI-RADS density | not labeled in metadata | Labeled (BI-RADS 1-4) |
| Lesion type | Mass + calc combined | Mass + calc separate CSVs |
| Subtype info | Yes (Luminal A/B, HER2, TN) | No |
| Age info | Yes (mean 47) | Limited |

> **Cross-population angle:** US (CBIS) has BI-RADS density labels. CMMD does not in metadata. **Implication:** Density-aware loss is trained/tested on CBIS-DDSM. CMMD evaluates "does the foundation model still work without using density as input?" — solid angle for cross-population transfer matrix.

---

## Implications for Method Design

### Confirmed
1. ✅ Density-aware focal loss is well-motivated — D4 in CBIS-DDSM mass = 9% (severe imbalance)
2. ✅ Cross-population transfer is meaningful — CMMD (Chinese, malignant-skewed, no density labels) vs CBIS (US, balanced, with density)
3. ✅ Sufficient sample size when mass+calc combined for D4 subgroup analysis (~554 cases)

### To address in methodology
1. ⚠️ CMMD has no BI-RADS labels in metadata — need to either (a) skip CMMD in density-aware analysis, or (b) extract density via DICOM tags or auto-classifier
2. ⚠️ BENIGN_WITHOUT_CALLBACK in CBIS-DDSM (682 cases, 19%) — decide: collapse with BENIGN, or treat separately. Standard practice = collapse.
3. ⚠️ Multiple lesions per patient in CBIS — split by patient, not by case, to avoid leakage in train/test

### Bonus Opportunities (consider adding to paper)
1. **Subtype-aware analysis on CMMD** — Luminal A vs B vs HER2 vs TN, do foundation models perform differently? (4-class subgroup)
2. **Age-stratified analysis on CMMD** — under 40 vs 40-55 vs 55+, given Asian women screen earlier
3. **Calcification vs mass** — separate AUC reporting (CBIS has explicit split)
