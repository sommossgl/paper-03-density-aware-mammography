# stats_utils.py

Statistical analysis utilities for paper-03 (Density-Aware Breast Cancer Detection under Population Shift).

**Owner:** Mossiinaja (Data Analyst, BU3)
**Spec source:** `research_proposal_v2.md` §6.5 + `review_mossiinaja_v1.md` C3.
**Dependencies:** numpy, scipy, scikit-learn. No PyTorch.
**Python:** 3.10+ (uses `int | None` union syntax and `from __future__ import annotations`).

---

## What is implemented

| Capability | Function | CI method | Reference |
|---|---|---|---|
| AUC with CI on a single model | `delong_ci` | DeLong logit-CI | Sun and Xu 2014 |
| Paired AUC difference test | `delong_paired_test` | DeLong z + Wald CI | DeLong 1988, Sun and Xu 2014 |
| Generic metric CI | `bca_bootstrap` | BCa, 10K resamples default | Efron 1987 |
| Brier score with CI | `brier_score_ci` | BCa | Brier 1950 |
| Expected Calibration Error | `expected_calibration_error`, `ece_ci` | BCa | Guo et al. 2017 |
| Sensitivity at fixed specificity | `sensitivity_at_specificity`, `sensitivity_at_specificity_ci` | BCa | standard ROC analysis |
| Pairwise McNemar | `mcnemar_test` | chi-square or exact binomial | McNemar 1947 |
| FDR correction (per §6.5) | `benjamini_hochberg` | Benjamini-Hochberg | Benjamini and Hochberg 1995 |
| FWER correction (per §6.5) | `holm_bonferroni` | Holm step-down | Holm 1979 |

All metric functions return either a float or a `CIResult` dataclass (`point`, `lo`, `hi`, `method`, `alpha`).
`delong_paired_test` returns a `DeLongPairedResult` (AUCs, diff, SE, z, p, CI).

---

## Function signatures (key entry points)

```python
delong_ci(y_true, y_score, alpha=0.05) -> CIResult
delong_paired_test(y_true, y_score_a, y_score_b, alpha=0.05) -> DeLongPairedResult
bca_bootstrap(statistic_fn, y_true, y_score, n_resamples=10000, alpha=0.05, rng=0) -> CIResult
brier_score_ci(y_true, y_score, n_resamples=10000, alpha=0.05, rng=0) -> CIResult
expected_calibration_error(y_true, y_score, n_bins=15) -> float
ece_ci(y_true, y_score, n_bins=15, n_resamples=10000, alpha=0.05, rng=0) -> CIResult
sensitivity_at_specificity(y_true, y_score, target_specificity=0.95) -> tuple[float, float]
sensitivity_at_specificity_ci(y_true, y_score, target_specificity=0.95, ...) -> CIResult
mcnemar_test(y_true, y_pred_a, y_pred_b, use_continuity=True) -> tuple[float, float]
benjamini_hochberg(p_values, q=0.05) -> tuple[np.ndarray, np.ndarray]
holm_bonferroni(p_values, alpha=0.05) -> tuple[np.ndarray, np.ndarray]
```

---

## Usage example: evaluating one model

```python
import numpy as np
from stats_utils import (
    delong_ci, brier_score_ci, ece_ci, sensitivity_at_specificity_ci
)

# y_true: binary cancer label, p_score: model probability output
y_true = np.load("y_true.npy")
p_score = np.load("p_score_mammoclip.npy")

auc = delong_ci(y_true, p_score)
print(f"AUC = {auc.point:.3f}  95% CI [{auc.lo:.3f}, {auc.hi:.3f}]  ({auc.method})")

br = brier_score_ci(y_true, p_score)
print(f"Brier = {br.point:.4f}  95% CI [{br.lo:.4f}, {br.hi:.4f}]")

ece = ece_ci(y_true, p_score, n_bins=15)
print(f"ECE   = {ece.point:.4f}  95% CI [{ece.lo:.4f}, {ece.hi:.4f}]")

sens95 = sensitivity_at_specificity_ci(y_true, p_score, target_specificity=0.95)
sens90 = sensitivity_at_specificity_ci(y_true, p_score, target_specificity=0.90)
print(f"Sens@95spec = {sens95.point:.3f}  CI [{sens95.lo:.3f}, {sens95.hi:.3f}]")
print(f"Sens@90spec = {sens90.point:.3f}  CI [{sens90.lo:.3f}, {sens90.hi:.3f}]")
```

---

## Usage example: paired comparison of two models (Stage 1 H1 contrast)

```python
import numpy as np
from stats_utils import (
    delong_paired_test, holm_bonferroni, benjamini_hochberg
)

y_true = np.load("y_true.npy")
score_models = {
    "Mammo-CLIP": np.load("score_mammoclip.npy"),
    "RadDINO":    np.load("score_raddino.npy"),
    "DINOv2":     np.load("score_dinov2.npy"),
    "ResNet-50":  np.load("score_resnet50.npy"),
}

# all 6 pairwise contrasts
names = list(score_models.keys())
pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
results = []
for a, b in pairs:
    r = delong_paired_test(y_true, score_models[a], score_models[b])
    results.append((a, b, r))
    print(f"{a} vs {b}: diff={r.diff:+.4f} (p={r.p_value:.4g})")

# Holm correction across the 6 pairwise H1 contrasts
raw_p = [r.p_value for _, _, r in results]
adj_p, reject = holm_bonferroni(raw_p, alpha=0.05)
for (a, b, _), padj, rej in zip(results, adj_p, reject):
    flag = "REJECT H0" if rej else "fail to reject"
    print(f"{a} vs {b}: Holm-adjusted p = {padj:.4g}  ->  {flag}")
```

For the larger 288-cell subgroup matrix in Stage 3, swap `holm_bonferroni`
for `benjamini_hochberg(raw_p, q=0.05)` per §6.5.

---

## Sensitivity at fixed specificity, paired comparison

For H2 sensitivity-lift contrasts at the cohort-specific 95%-specificity
operating point, build binary predictions at that threshold and run McNemar:

```python
from stats_utils import sensitivity_at_specificity, mcnemar_test

_, thr_a = sensitivity_at_specificity(y_true, score_a, 0.95)
_, thr_b = sensitivity_at_specificity(y_true, score_b, 0.95)
pred_a = (score_a >= thr_a).astype(int)
pred_b = (score_b >= thr_b).astype(int)
stat, p = mcnemar_test(y_true, pred_a, pred_b)
```

The H2 5-percentage-point lift is reported with a BCa bootstrap CI on
`sensitivity_a - sensitivity_b` rather than a McNemar p alone, per §6.5
and the H2 fallback protocol in §9.

---

## Tests

```
pytest test_stats_utils.py -v
```

Coverage includes:
- DeLong CI matches sklearn AUC point estimate to 1e-9.
- Paired DeLong returns zero diff and p~1 on identical scores.
- Paired DeLong rejects H0 on clearly different scores.
- BCa Brier point matches sklearn `brier_score_loss`.
- BH-FDR matches the textbook ordering and is monotone.
- Holm is at least as conservative as BH on the same input.
- Tied scores, perfect separation, and tiny-n edge cases.

---

## Caveats

1. **DeLong O(n log n) is fine for our scale.** CBIS held-out is ~700 cases,
   CMMD aggregate ~1,872, RSNA stratified subset ~15K. Even at 15K the inner
   `_midrank` runs in milliseconds. For a future deployment-scale study (n
   above 1e6), wrap `_midrank` in cython or numba.

2. **BCa with 10K resamples plus jackknife is O(n_resamples + n).** The
   jackknife pass is O(n) statistic evaluations. For metrics with O(n log n)
   per call (AUC, sensitivity at fixed specificity), full BCa on RSNA-15K
   takes roughly 30-60 seconds per cell. Plan compute accordingly when you
   scale across 288 cells.

3. **ECE** uses equal-width binning per Guo et al. 2017. Equal-mass
   (quantile) binning is also reported in some calibration literature; if a
   reviewer asks, swap `np.linspace` for `np.quantile`-based edges.

4. **McNemar** falls back to an exact binomial when discordant counts < 25.
   The Yates continuity correction is on by default.

5. **Reproducibility.** All bootstrap functions accept `rng` (int seed or
   `np.random.Generator`). Default seed is 0. For final paper figures, use
   the same seed as the rest of the training pipeline (5 seeds total per
   §6.1).

---

## References

1. DeLong ER, DeLong DM, Clarke-Pearson DL. Comparing the areas under two or
   more correlated receiver operating characteristic curves: a nonparametric
   approach. Biometrics 1988; 44(3): 837 to 845.
2. Sun X, Xu W. Fast implementation of DeLong's algorithm for comparing the
   areas under correlated receiver operating characteristic curves. IEEE
   Signal Processing Letters 2014; 21(11): 1389 to 1393.
3. Efron B. Better bootstrap confidence intervals. JASA 1987; 82(397): 171
   to 185.
4. Benjamini Y, Hochberg Y. Controlling the false discovery rate: a
   practical and powerful approach to multiple testing. JRSS B 1995; 57(1):
   289 to 300.
5. Holm S. A simple sequentially rejective multiple test procedure. Scand J
   Stat 1979; 6(2): 65 to 70.
6. Brier GW. Verification of forecasts expressed in terms of probability.
   Mon Weather Rev 1950; 78(1): 1 to 3.
7. Guo C, Pleiss G, Sun Y, Weinberger KQ. On calibration of modern neural
   networks. ICML 2017.
8. McNemar Q. Note on the sampling error of the difference between
   correlated proportions or percentages. Psychometrika 1947; 12(2): 153 to
   157.
